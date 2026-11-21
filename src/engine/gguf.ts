import { ggmlTensorByteSize } from './dequant.ts';
import {
  GGMLType,
  type ControlVectorData,
  type GGUFMetadataValue,
  type GGUFModelInfo,
  type GGUFTensorInfo,
  type LoadedGGUF,
  type ModelConfig,
  type PatchMetadata,
  type RopeType,
  type SteeringChannel,
} from './types.ts';

export const GGUF_MAGIC = 0x46554747; // "GGUF" little-endian
export const GGUF_DEFAULT_ALIGNMENT = 32;

export const SUPPORTED_ARCHITECTURES = [
  'qwen3',
  'llama',
  'smollm3',
  'qwen2',
] as const;

export function isSupportedArchitecture(arch: string): boolean {
  return (SUPPORTED_ARCHITECTURES as readonly string[]).includes(
    arch.toLowerCase(),
  );
}

export enum GGUFValueType {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
}

const textDecoder = new TextDecoder('utf-8');
const textEncoder = new TextEncoder();

function alignUp(offset: number, alignment: number): number {
  const rem = offset % alignment;
  return rem === 0 ? offset : offset + (alignment - rem);
}

class BinaryReader {
  private view: DataView;
  private bytes: Uint8Array;
  public offset: number;

  constructor(buffer: ArrayBufferLike, byteOffset = 0, byteLength = buffer.byteLength) {
    this.view = new DataView(buffer, byteOffset, byteLength);
    this.bytes = new Uint8Array(buffer, byteOffset, byteLength);
    this.offset = 0;
  }

  readU8(): number {
    const v = this.view.getUint8(this.offset);
    this.offset += 1;
    return v;
  }

  readI8(): number {
    const v = this.view.getInt8(this.offset);
    this.offset += 1;
    return v;
  }

  readU16(): number {
    const v = this.view.getUint16(this.offset, true);
    this.offset += 2;
    return v;
  }

  readI16(): number {
    const v = this.view.getInt16(this.offset, true);
    this.offset += 2;
    return v;
  }

  readU32(): number {
    const v = this.view.getUint32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readI32(): number {
    const v = this.view.getInt32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readF32(): number {
    const v = this.view.getFloat32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readF64(): number {
    const v = this.view.getFloat64(this.offset, true);
    this.offset += 8;
    return v;
  }

  readU64BigInt(): bigint {
    const v = this.view.getBigUint64(this.offset, true);
    this.offset += 8;
    return v;
  }

  readI64BigInt(): bigint {
    const v = this.view.getBigInt64(this.offset, true);
    this.offset += 8;
    return v;
  }

  readU64Number(): number {
    const v = this.readU64BigInt();
    return Number(v);
  }

  readString(): string {
    const len = this.readU64Number();
    const slice = this.bytes.subarray(this.offset, this.offset + len);
    this.offset += len;
    return textDecoder.decode(slice);
  }

  readValue(type: GGUFValueType): GGUFMetadataValue {
    switch (type) {
      case GGUFValueType.UINT8:
        return this.readU8();
      case GGUFValueType.INT8:
        return this.readI8();
      case GGUFValueType.UINT16:
        return this.readU16();
      case GGUFValueType.INT16:
        return this.readI16();
      case GGUFValueType.UINT32:
        return this.readU32();
      case GGUFValueType.INT32:
        return this.readI32();
      case GGUFValueType.FLOAT32:
        return this.readF32();
      case GGUFValueType.BOOL:
        return this.readU8() !== 0;
      case GGUFValueType.STRING:
        return this.readString();
      case GGUFValueType.UINT64:
        return this.readU64BigInt();
      case GGUFValueType.INT64:
        return this.readI64BigInt();
      case GGUFValueType.FLOAT64:
        return this.readF64();
      case GGUFValueType.ARRAY: {
        const elemType = this.readU32() as GGUFValueType;
        const count = this.readU64Number();
        const arr: GGUFMetadataValue[] = new Array(count);
        for (let i = 0; i < count; i++) {
          arr[i] = this.readValue(elemType);
        }
        return arr;
      }
      default:
        throw new Error(`Unknown GGUF metadata value type: ${type}`);
    }
  }
}

function asNumber(v: GGUFMetadataValue | undefined, fallback?: number): number {
  if (typeof v === 'number') return v;
  if (typeof v === 'bigint') return Number(v);
  if (fallback !== undefined) return fallback;
  throw new Error('Expected numeric GGUF metadata value');
}

function asString(v: GGUFMetadataValue | undefined, fallback = ''): string {
  return typeof v === 'string' ? v : fallback;
}

export function extractModelConfig(
  metadata: Record<string, GGUFMetadataValue>,
  tensorMap: Record<string, GGUFTensorInfo>,
): ModelConfig {
  const architecture = asString(metadata['general.architecture'], 'llama');
  const p = architecture;

  const nEmbd = asNumber(metadata[`${p}.embedding_length`], 0);
  const nLayer = asNumber(metadata[`${p}.block_count`], 0);
  const nHead = asNumber(metadata[`${p}.attention.head_count`], 1);
  const nHeadKv = asNumber(metadata[`${p}.attention.head_count_kv`], nHead);
  const nFf = asNumber(metadata[`${p}.feed_forward_length`], 0);

  const tokensMeta = metadata['tokenizer.ggml.tokens'];
  const embdTensor = tensorMap['token_embd.weight'];
  const inferredVocab = Array.isArray(tokensMeta)
    ? tokensMeta.length
    : embdTensor && embdTensor.dims.length >= 2
      ? embdTensor.dims[1]
      : 0;
  const nVocab = asNumber(metadata[`${p}.vocab_size`], inferredVocab);

  const headDim = asNumber(
    metadata[`${p}.attention.key_length`],
    nHead > 0 ? Math.floor(nEmbd / nHead) : 0,
  );
  const rmsNormEps = asNumber(
    metadata[`${p}.attention.layer_norm_rms_epsilon`],
    1e-5,
  );
  const ropeFreqBase = asNumber(metadata[`${p}.rope.freq_base`], 10000);

  // Llama / SmolLM2 / SmolLM3 use interleaved 'norm' RoPE in GGUF; Qwen2/Qwen3 use split-half 'neox'.
  const ropeType: RopeType =
    architecture === 'qwen2' || architecture === 'qwen3' ? 'neox' : 'norm';

  // SmolLM3 skips RoPE (NoPE) on every 4th layer (indices 3, 7, 11, ...).
  const noRopeLayerInterval = asNumber(
    metadata[`${p}.rope.no_rope_layer_step`],
    architecture === 'smollm3' ? 4 : 0,
  );

  const tieWordEmbeddings = !('output.weight' in tensorMap);
  const hasQkvBias = 'blk.0.attn_q.bias' in tensorMap;
  const hasQkNorm = 'blk.0.attn_q_norm.weight' in tensorMap;
  const contextLength = asNumber(metadata[`${p}.context_length`], 2048);
  const bosTokenId = asNumber(metadata['tokenizer.ggml.bos_token_id'], 1);
  const eosTokenId = asNumber(metadata['tokenizer.ggml.eos_token_id'], 2);
  const chatTemplate =
    typeof metadata['tokenizer.chat_template'] === 'string'
      ? metadata['tokenizer.chat_template']
      : undefined;

  return {
    architecture,
    nEmbd,
    nLayer,
    nHead,
    nHeadKv,
    headDim,
    nFf,
    nVocab,
    rmsNormEps,
    ropeFreqBase,
    ropeType,
    ...(noRopeLayerInterval > 0 ? { noRopeLayerInterval } : {}),
    tieWordEmbeddings,
    hasQkvBias,
    hasQkNorm,
    contextLength,
    bosTokenId,
    eosTokenId,
    chatTemplate,
  };
}

export function parseGGUFHeader(
  input: ArrayBuffer | Uint8Array,
): GGUFModelInfo {
  const buf = input instanceof Uint8Array ? input.buffer : input;
  const byteOffset = input instanceof Uint8Array ? input.byteOffset : 0;
  const byteLength = input instanceof Uint8Array ? input.byteLength : input.byteLength;
  const reader = new BinaryReader(buf, byteOffset, byteLength);

  const magic = reader.readU32();
  if (magic !== GGUF_MAGIC) {
    throw new Error(`Invalid GGUF magic: 0x${magic.toString(16)}`);
  }

  const version = reader.readU32();
  if (version !== 2 && version !== 3) {
    throw new Error(`Unsupported GGUF version: ${version}`);
  }

  const tensorCount = reader.readU64Number();
  const kvCount = reader.readU64Number();

  const metadata: Record<string, GGUFMetadataValue> = {};
  for (let i = 0; i < kvCount; i++) {
    const key = reader.readString();
    const valType = reader.readU32() as GGUFValueType;
    metadata[key] = reader.readValue(valType);
  }

  const alignment = asNumber(
    metadata['general.alignment'],
    GGUF_DEFAULT_ALIGNMENT,
  );

  const tensors: GGUFTensorInfo[] = new Array(tensorCount);
  const tensorMap: Record<string, GGUFTensorInfo> = {};

  for (let i = 0; i < tensorCount; i++) {
    const name = reader.readString();
    const nDims = reader.readU32();
    const dims: number[] = new Array(nDims);
    let numElements = 1;
    for (let d = 0; d < nDims; d++) {
      const dim = reader.readU64Number();
      dims[d] = dim;
      numElements *= dim;
    }
    const type = reader.readU32() as GGMLType;
    const offset = reader.readU64Number();
    let byteLength = 0;
    try {
      byteLength = ggmlTensorByteSize(type, numElements);
    } catch {
      // Allow inspection of headers containing tensor types we don't compute with.
      byteLength = 0;
    }

    const info: GGUFTensorInfo = {
      name,
      nDims,
      dims,
      type,
      offset,
      numElements,
      byteLength,
    };
    tensors[i] = info;
    tensorMap[name] = info;
  }

  const dataOffset = alignUp(reader.offset, alignment);
  const config = extractModelConfig(metadata, tensorMap);

  return {
    version,
    tensorCount,
    kvCount,
    alignment,
    dataOffset,
    metadata,
    tensors,
    tensorMap,
    config,
  };
}

export function loadGGUFBuffer(buffer: ArrayBuffer): LoadedGGUF {
  const info = parseGGUFHeader(buffer);
  return {
    info,
    buffer,
    getTensorBytes(name: string): Uint8Array | null {
      const t = info.tensorMap[name];
      if (!t) return null;
      const start = info.dataOffset + t.offset;
      const len =
        t.byteLength > 0 ? t.byteLength : ggmlTensorByteSize(t.type, t.numElements);
      if (start + len > buffer.byteLength) {
        throw new Error(
          `Tensor "${name}" exceeds buffer bounds (${start + len} > ${buffer.byteLength})`,
        );
      }
      return new Uint8Array(buffer, start, len);
    },
  };
}

// ---------------------------------------------------------------------------
// Generic GGUF v3 writer (used for Control Vectors and synthetic test models)
// ---------------------------------------------------------------------------

export interface GGUFWriteKV {
  key: string;
  type: GGUFValueType;
  value: GGUFMetadataValue;
  arrayElementType?: GGUFValueType;
}

export interface GGUFWriteTensor {
  name: string;
  dims: number[];
  type: GGMLType;
  data: Uint8Array;
}

class BinaryWriter {
  private chunks: Uint8Array[] = [];
  private totalLength = 0;

  get length(): number {
    return this.totalLength;
  }

  writeBytes(bytes: Uint8Array): void {
    this.chunks.push(bytes);
    this.totalLength += bytes.byteLength;
  }

  writeU8(v: number): void {
    this.writeBytes(new Uint8Array([v & 0xff]));
  }

  writeI8(v: number): void {
    const b = new Uint8Array(1);
    new DataView(b.buffer).setInt8(0, v);
    this.writeBytes(b);
  }

  writeU16(v: number): void {
    const b = new Uint8Array(2);
    new DataView(b.buffer).setUint16(0, v, true);
    this.writeBytes(b);
  }

  writeI16(v: number): void {
    const b = new Uint8Array(2);
    new DataView(b.buffer).setInt16(0, v, true);
    this.writeBytes(b);
  }

  writeU32(v: number): void {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v, true);
    this.writeBytes(b);
  }

  writeI32(v: number): void {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setInt32(0, v, true);
    this.writeBytes(b);
  }

  writeF32(v: number): void {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setFloat32(0, v, true);
    this.writeBytes(b);
  }

  writeF64(v: number): void {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setFloat64(0, v, true);
    this.writeBytes(b);
  }

  writeU64(v: number | bigint): void {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setBigUint64(0, BigInt(v), true);
    this.writeBytes(b);
  }

  writeI64(v: number | bigint): void {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setBigInt64(0, BigInt(v), true);
    this.writeBytes(b);
  }

  writeString(s: string): void {
    const encoded = textEncoder.encode(s);
    this.writeU64(encoded.byteLength);
    this.writeBytes(encoded);
  }

  writePadTo(alignment: number): void {
    const target = alignUp(this.totalLength, alignment);
    if (target > this.totalLength) {
      this.writeBytes(new Uint8Array(target - this.totalLength));
    }
  }

  writeValue(
    type: GGUFValueType,
    value: GGUFMetadataValue,
    arrayElementType?: GGUFValueType,
  ): void {
    switch (type) {
      case GGUFValueType.UINT8:
        this.writeU8(Number(value));
        break;
      case GGUFValueType.INT8:
        this.writeI8(Number(value));
        break;
      case GGUFValueType.UINT16:
        this.writeU16(Number(value));
        break;
      case GGUFValueType.INT16:
        this.writeI16(Number(value));
        break;
      case GGUFValueType.UINT32:
        this.writeU32(Number(value));
        break;
      case GGUFValueType.INT32:
        this.writeI32(Number(value));
        break;
      case GGUFValueType.FLOAT32:
        this.writeF32(Number(value));
        break;
      case GGUFValueType.BOOL:
        this.writeU8(value ? 1 : 0);
        break;
      case GGUFValueType.STRING:
        this.writeString(String(value));
        break;
      case GGUFValueType.UINT64:
        this.writeU64(value as number | bigint);
        break;
      case GGUFValueType.INT64:
        this.writeI64(value as number | bigint);
        break;
      case GGUFValueType.FLOAT64:
        this.writeF64(Number(value));
        break;
      case GGUFValueType.ARRAY: {
        const arr = value as GGUFMetadataValue[];
        const elemType = arrayElementType ?? GGUFValueType.STRING;
        this.writeU32(elemType);
        this.writeU64(arr.length);
        for (const item of arr) {
          this.writeValue(elemType, item);
        }
        break;
      }
    }
  }

  toUint8Array(): Uint8Array {
    const out = new Uint8Array(this.totalLength);
    let pos = 0;
    for (const chunk of this.chunks) {
      out.set(chunk, pos);
      pos += chunk.byteLength;
    }
    return out;
  }
}

export function writeGGUFv3(
  kvs: GGUFWriteKV[],
  tensors: GGUFWriteTensor[],
  alignment = GGUF_DEFAULT_ALIGNMENT,
): Uint8Array {
  const writer = new BinaryWriter();
  writer.writeU32(GGUF_MAGIC);
  writer.writeU32(3);
  writer.writeU64(tensors.length);
  writer.writeU64(kvs.length);

  for (const kv of kvs) {
    writer.writeString(kv.key);
    writer.writeU32(kv.type);
    writer.writeValue(kv.type, kv.value, kv.arrayElementType);
  }

  // Compute aligned relative offsets for each tensor.
  const offsets: number[] = new Array(tensors.length);
  let relOffset = 0;
  for (let i = 0; i < tensors.length; i++) {
    relOffset = alignUp(relOffset, alignment);
    offsets[i] = relOffset;
    relOffset += tensors[i].data.byteLength;
  }

  for (let i = 0; i < tensors.length; i++) {
    const t = tensors[i];
    writer.writeString(t.name);
    writer.writeU32(t.dims.length);
    for (const dim of t.dims) {
      writer.writeU64(dim);
    }
    writer.writeU32(t.type);
    writer.writeU64(offsets[i]);
  }

  writer.writePadTo(alignment);
  const dataStart = writer.length;

  for (let i = 0; i < tensors.length; i++) {
    const targetAbs = dataStart + offsets[i];
    if (targetAbs > writer.length) {
      writer.writeBytes(new Uint8Array(targetAbs - writer.length));
    }
    writer.writeBytes(tensors[i].data);
  }

  return writer.toUint8Array();
}

// ---------------------------------------------------------------------------
// llama.cpp Control Vector GGUF v3 exporter & importer
// ---------------------------------------------------------------------------

export function exportControlVectorGGUF(
  vectors: Float32Array[],
  modelHint: string,
  options?: { name?: string; layerStart?: number; layerEnd?: number },
): Uint8Array {
  if (vectors.length === 0) {
    throw new Error('Cannot export empty control vector');
  }
  const nEmbd = vectors[0].length;
  const layerCount = vectors.length;
  const layerStart = options?.layerStart ?? 0;
  const layerEnd = options?.layerEnd ?? layerCount - 1;

  const kvs: GGUFWriteKV[] = [
    {
      key: 'general.architecture',
      type: GGUFValueType.STRING,
      value: 'controlvector',
    },
    {
      key: 'general.alignment',
      type: GGUFValueType.UINT32,
      value: GGUF_DEFAULT_ALIGNMENT,
    },
    {
      key: 'controlvector.model_hint',
      type: GGUFValueType.STRING,
      value: modelHint,
    },
    {
      key: 'controlvector.layer_count',
      type: GGUFValueType.UINT32,
      value: layerCount,
    },
  ];
  if (options?.name) {
    kvs.push({
      key: 'general.name',
      type: GGUFValueType.STRING,
      value: options.name,
    });
  }

  const tensors: GGUFWriteTensor[] = [];
  for (let l = 0; l < layerCount; l++) {
    const vec =
      l >= layerStart && l <= layerEnd ? vectors[l] : new Float32Array(nEmbd);
    if (vec.length !== nEmbd) {
      throw new Error(`Layer ${l} vector length ${vec.length} != ${nEmbd}`);
    }
    const bytes = new Uint8Array(nEmbd * 4);
    const dv = new DataView(bytes.buffer);
    for (let i = 0; i < nEmbd; i++) {
      dv.setFloat32(i * 4, vec[i], true);
    }
    tensors.push({
      name: `direction.${l + 1}`,
      dims: [nEmbd],
      type: GGMLType.F32,
      data: bytes,
    });
  }

  return writeGGUFv3(kvs, tensors, GGUF_DEFAULT_ALIGNMENT);
}

export function parseControlVectorGGUF(
  input: Uint8Array | ArrayBuffer,
): ControlVectorData {
  const bytes =
    input instanceof Uint8Array ? input : new Uint8Array(input);
  const info = parseGGUFHeader(bytes);

  const arch = asString(info.metadata['general.architecture']);
  if (arch !== 'controlvector') {
    throw new Error(
      `Expected general.architecture="controlvector", got "${arch}"`,
    );
  }

  const modelHint = asString(
    info.metadata['controlvector.model_hint'],
    'llama',
  );
  const name =
    typeof info.metadata['general.name'] === 'string'
      ? info.metadata['general.name']
      : undefined;

  let maxLayer = asNumber(info.metadata['controlvector.layer_count'], 0);
  let nEmbd = 0;
  for (const t of info.tensors) {
    const m = /^direction\.(\d+)$/.exec(t.name);
    if (m) {
      const idx = Number(m[1]);
      if (idx > maxLayer) maxLayer = idx;
      if (nEmbd === 0 && t.dims.length >= 1) nEmbd = t.dims[0];
    }
  }

  if (maxLayer <= 0 || nEmbd <= 0) {
    throw new Error('Control vector GGUF contains no direction.<L> tensors');
  }

  const vectors: Float32Array[] = Array.from(
    { length: maxLayer },
    () => new Float32Array(nEmbd),
  );

  for (const t of info.tensors) {
    const m = /^direction\.(\d+)$/.exec(t.name);
    if (!m) continue;
    const layerIdx = Number(m[1]) - 1;
    if (layerIdx < 0 || layerIdx >= maxLayer) continue;
    if (t.type !== GGMLType.F32) {
      throw new Error(
        `Control vector tensor ${t.name} must be F32, got type ${t.type}`,
      );
    }
    const start = bytes.byteOffset + info.dataOffset + t.offset;
    const dv = new DataView(bytes.buffer, start, nEmbd * 4);
    const dst = vectors[layerIdx];
    for (let i = 0; i < nEmbd; i++) {
      dst[i] = dv.getFloat32(i * 4, true);
    }
  }

  return {
    modelHint,
    layerCount: maxLayer,
    nEmbd,
    vectors,
    name,
  };
}

// ---------------------------------------------------------------------------
// Compact shareable patch codec (int8 + per-layer scale + base64url)
// ---------------------------------------------------------------------------

const PATCH_MAGIC = 0x4d4c5031; // "MLP1"

function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function base64UrlToBytes(str: string): Uint8Array {
  const padded =
    str.replace(/-/g, '+').replace(/_/g, '/') +
    '==='.slice((str.length + 3) % 4);
  const binary = atob(padded);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

export function encodePatch(
  channel: Pick<
    SteeringChannel,
    | 'id'
    | 'label'
    | 'leftLabel'
    | 'rightLabel'
    | 'alpha'
    | 'mode'
    | 'layerStart'
    | 'layerEnd'
    | 'normPreserve'
    | 'vectors'
  >,
  modelHint?: string,
): string {
  const nLayer = channel.vectors.length;
  if (nLayer === 0) throw new Error('Cannot encode patch with no layers');
  const nEmbd = channel.vectors[0].length;
  const start = Math.max(0, Math.min(channel.layerStart, nLayer - 1));
  const end = Math.max(start, Math.min(channel.layerEnd, nLayer - 1));
  const activeCount = end - start + 1;

  const meta: PatchMetadata = {
    id: channel.id,
    label: channel.label,
    leftLabel: channel.leftLabel,
    rightLabel: channel.rightLabel,
    alpha: channel.alpha,
    mode: channel.mode,
    layerStart: start,
    layerEnd: end,
    normPreserve: channel.normPreserve,
    modelHint,
    nLayer,
    nEmbd,
  };
  const metaBytes = textEncoder.encode(JSON.stringify(meta));

  // Layout: [4B magic][4B metaLen][metaBytes][activeCount * (4B f32 scale + nEmbd * 1B i8)]
  const layerStride = 4 + nEmbd;
  const totalBytes = 8 + metaBytes.byteLength + activeCount * layerStride;
  const buf = new Uint8Array(totalBytes);
  const dv = new DataView(buf.buffer);

  dv.setUint32(0, PATCH_MAGIC, true);
  dv.setUint32(4, metaBytes.byteLength, true);
  buf.set(metaBytes, 8);

  let pos = 8 + metaBytes.byteLength;
  for (let l = start; l <= end; l++) {
    const v = channel.vectors[l];
    let maxAbs = 0;
    for (let i = 0; i < nEmbd; i++) {
      const a = Math.abs(v[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs / 127;
    const invScale = maxAbs > 0 ? 127 / maxAbs : 0;
    dv.setFloat32(pos, scale, true);
    pos += 4;
    for (let i = 0; i < nEmbd; i++) {
      let q = Math.round(v[i] * invScale);
      if (q > 127) q = 127;
      else if (q < -127) q = -127;
      buf[pos + i] = q & 0xff;
    }
    pos += nEmbd;
  }

  return bytesToBase64Url(buf);
}

export function decodePatch(encoded: string): {
  channel: SteeringChannel;
  modelHint?: string;
} {
  const bytes = base64UrlToBytes(encoded.trim());
  if (bytes.byteLength < 8) {
    throw new Error('Invalid patch: too short');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== PATCH_MAGIC) {
    throw new Error(`Invalid patch magic: 0x${magic.toString(16)}`);
  }
  const metaLen = dv.getUint32(4, true);
  if (8 + metaLen > bytes.byteLength) {
    throw new Error('Invalid patch: corrupted metadata length');
  }
  const meta = JSON.parse(
    textDecoder.decode(bytes.subarray(8, 8 + metaLen)),
  ) as PatchMetadata;

  const activeCount = meta.layerEnd - meta.layerStart + 1;
  const expectedLen = 8 + metaLen + activeCount * (4 + meta.nEmbd);
  if (bytes.byteLength !== expectedLen) {
    throw new Error(
      `Invalid patch payload length: expected ${expectedLen}, got ${bytes.byteLength}`,
    );
  }

  const vectors: Float32Array[] = Array.from(
    { length: meta.nLayer },
    () => new Float32Array(meta.nEmbd),
  );

  let pos = 8 + metaLen;
  for (let l = meta.layerStart; l <= meta.layerEnd; l++) {
    const scale = dv.getFloat32(pos, true);
    pos += 4;
    const dst = vectors[l];
    for (let i = 0; i < meta.nEmbd; i++) {
      const q = (bytes[pos + i] << 24) >> 24;
      dst[i] = q * scale;
    }
    pos += meta.nEmbd;
  }

  return {
    modelHint: meta.modelHint,
    channel: {
      id: meta.id,
      label: meta.label,
      leftLabel: meta.leftLabel,
      rightLabel: meta.rightLabel,
      alpha: meta.alpha,
      mode: meta.mode,
      layerStart: meta.layerStart,
      layerEnd: meta.layerEnd,
      normPreserve: meta.normPreserve,
      vectors,
      separability: new Array(meta.nLayer).fill(0),
      source: 'imported',
    },
  };
}
