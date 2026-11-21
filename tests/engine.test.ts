/// <reference types="vite/client" />
import { describe, expect, it } from 'vitest';
import { GUIDE_TOPIC_MAP, GUIDE_TOPICS } from '../src/content/guide.ts';
import {
  BUILTIN_TRAITS,
  GGMLType,
  GGUFValueType,
  MODEL_PRESETS,
  ReferenceModel,
  Tokenizer,
  WGSL_SHADERS,
  bf16ToF32,
  buildLayerSchedule,
  buildWordLogitBias,
  classifyGGUFQuant,
  computeDialMeters,
  computeFisherSeparability,
  computeSteeringFromActivations,
  cosineSimilarity,
  createLoRAAdapter,
  decodePatch,
  dequantize,
  dequantizeAlignedQ8Row,
  deserializeSteeringChannels,
  encodeMutedHeadMasks,
  encodePatch,
  exportControlVectorGGUF,
  exportLoRASafetensors,
  extractSteeringVector,
  f16ToF32,
  f32ToBf16,
  f32ToF16,
  l2Norm,
  loadGGUFBuffer,
  parseControlVectorGGUF,
  parseGGUFHeader,
  parseHuggingFaceInput,
  parseSafetensors,
  q8MatvecCPU,
  repackToAlignedQ8,
  rmsnormCPU,
  ropeCPU,
  sampleTokenAdvanced,
  selectOptimalLayerBand,
  serializeSteeringChannels,
  serializeWorkspaceSnapshot,
  deserializeWorkspaceSnapshot,
  steerResidualCPU,
  swigluCPU,
  trainLoRAStream,
  writeGGUFv3,
  type GGUFWriteKV,
  type GGUFWriteTensor,
  type SteeringChannel,
  type SurgeryConfig,
  type WorkspaceSnapshot,
} from '../src/engine/index.ts';

// ---------------------------------------------------------------------------
// Helpers to build deterministic synthetic GGUF models for end-to-end tests
// ---------------------------------------------------------------------------

function makeDeterministicF32Bytes(
  length: number,
  seed: number,
  scale = 0.25,
): Uint8Array {
  const arr = new Float32Array(length);
  let s = seed >>> 0;
  for (let i = 0; i < length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    arr[i] = ((s / 4294967296) * 2 - 1) * scale;
  }
  return new Uint8Array(arr.buffer);
}

function makeOnesF32Bytes(length: number): Uint8Array {
  const arr = new Float32Array(length).fill(1);
  return new Uint8Array(arr.buffer);
}

function buildMiniTransformerGGUF(options: {
  architecture?: 'llama' | 'qwen2' | 'qwen3' | 'smollm3' | 'qwen35';
  nEmbd?: number;
  nLayer?: number;
  nHead?: number;
  nHeadKv?: number;
  headDim?: number;
  nFf?: number;
  nVocab?: number;
  tieWordEmbeddings?: boolean;
  hasQkvBias?: boolean;
  hasQkNorm?: boolean;
  seed?: number;
} = {}): ArrayBuffer {
  const arch = options.architecture ?? 'llama';
  const nEmbd = options.nEmbd ?? 32;
  const nLayer = options.nLayer ?? 3;
  const nHead = options.nHead ?? 4;
  const nHeadKv = options.nHeadKv ?? 2;
  const headDim = options.headDim ?? nEmbd / nHead;
  const nFf = options.nFf ?? 64;
  const nVocab = options.nVocab ?? 16;
  const tie = options.tieWordEmbeddings ?? true;
  const hasBias = options.hasQkvBias ?? arch === 'qwen2';
  const hasQkNorm = options.hasQkNorm ?? arch === 'qwen3';
  let seed = options.seed ?? 1337;

  const tokens = [
    '<|endoftext|>',
    '<|im_start|>',
    '<|im_end|>',
    'hello',
    'Ġworld',
    'Ġyes',
    'Ġno',
    'Ġdirect',
    'Ġcautious',
    'Ġfast',
    'Ġslow',
    'a',
    'b',
    'c',
    'd',
    '\n',
  ].slice(0, nVocab);
  const tokenTypes = tokens.map((t) => (t.startsWith('<|') ? 3 : 1));

  const kvs: GGUFWriteKV[] = [
    { key: 'general.architecture', type: GGUFValueType.STRING, value: arch },
    { key: 'general.alignment', type: GGUFValueType.UINT32, value: 32 },
    { key: `${arch}.embedding_length`, type: GGUFValueType.UINT32, value: nEmbd },
    { key: `${arch}.block_count`, type: GGUFValueType.UINT32, value: nLayer },
    { key: `${arch}.attention.head_count`, type: GGUFValueType.UINT32, value: nHead },
    { key: `${arch}.attention.head_count_kv`, type: GGUFValueType.UINT32, value: nHeadKv },
    { key: `${arch}.attention.key_length`, type: GGUFValueType.UINT32, value: headDim },
    { key: `${arch}.feed_forward_length`, type: GGUFValueType.UINT32, value: nFf },
    { key: `${arch}.context_length`, type: GGUFValueType.UINT32, value: 128 },
    { key: `${arch}.attention.layer_norm_rms_epsilon`, type: GGUFValueType.FLOAT32, value: 1e-5 },
    { key: `${arch}.rope.freq_base`, type: GGUFValueType.FLOAT32, value: 10000 },
    { key: 'tokenizer.ggml.model', type: GGUFValueType.STRING, value: 'gpt2' },
    {
      key: 'tokenizer.ggml.tokens',
      type: GGUFValueType.ARRAY,
      arrayElementType: GGUFValueType.STRING,
      value: tokens,
    },
    {
      key: 'tokenizer.ggml.token_type',
      type: GGUFValueType.ARRAY,
      arrayElementType: GGUFValueType.INT32,
      value: tokenTypes,
    },
    {
      key: 'tokenizer.ggml.merges',
      type: GGUFValueType.ARRAY,
      arrayElementType: GGUFValueType.STRING,
      value: [
        'h e',
        'he l',
        'hel l',
        'hell o',
        'Ġ d',
        'Ġd i',
        'Ġdi r',
        'Ġdir e',
        'Ġdire c',
        'Ġdirec t',
      ],
    },
    { key: 'tokenizer.ggml.bos_token_id', type: GGUFValueType.UINT32, value: 1 },
    { key: 'tokenizer.ggml.eos_token_id', type: GGUFValueType.UINT32, value: 0 },
  ];

  const qDim = nHead * headDim;
  const kvDim = nHeadKv * headDim;
  const tensors: GGUFWriteTensor[] = [
    {
      name: 'token_embd.weight',
      dims: [nEmbd, nVocab],
      type: GGMLType.F32,
      data: makeDeterministicF32Bytes(nVocab * nEmbd, ++seed, 0.5),
    },
    {
      name: 'output_norm.weight',
      dims: [nEmbd],
      type: GGMLType.F32,
      data: makeOnesF32Bytes(nEmbd),
    },
  ];

  if (!tie) {
    tensors.push({
      name: 'output.weight',
      dims: [nEmbd, nVocab],
      type: GGMLType.F32,
      data: makeDeterministicF32Bytes(nVocab * nEmbd, ++seed, 0.4),
    });
  }

  for (let l = 0; l < nLayer; l++) {
    const p = `blk.${l}`;
    tensors.push(
      {
        name: `${p}.attn_norm.weight`,
        dims: [nEmbd],
        type: GGMLType.F32,
        data: makeOnesF32Bytes(nEmbd),
      },
      {
        name: `${p}.attn_q.weight`,
        dims: [nEmbd, qDim],
        type: GGMLType.F32,
        data: makeDeterministicF32Bytes(qDim * nEmbd, ++seed, 0.2),
      },
      {
        name: `${p}.attn_k.weight`,
        dims: [nEmbd, kvDim],
        type: GGMLType.F32,
        data: makeDeterministicF32Bytes(kvDim * nEmbd, ++seed, 0.2),
      },
      {
        name: `${p}.attn_v.weight`,
        dims: [nEmbd, kvDim],
        type: GGMLType.F32,
        data: makeDeterministicF32Bytes(kvDim * nEmbd, ++seed, 0.2),
      },
      {
        name: `${p}.attn_output.weight`,
        dims: [qDim, nEmbd],
        type: GGMLType.F32,
        data: makeDeterministicF32Bytes(nEmbd * qDim, ++seed, 0.2),
      },
      {
        name: `${p}.ffn_norm.weight`,
        dims: [nEmbd],
        type: GGMLType.F32,
        data: makeOnesF32Bytes(nEmbd),
      },
      {
        name: `${p}.ffn_gate.weight`,
        dims: [nEmbd, nFf],
        type: GGMLType.F32,
        data: makeDeterministicF32Bytes(nFf * nEmbd, ++seed, 0.2),
      },
      {
        name: `${p}.ffn_up.weight`,
        dims: [nEmbd, nFf],
        type: GGMLType.F32,
        data: makeDeterministicF32Bytes(nFf * nEmbd, ++seed, 0.2),
      },
      {
        name: `${p}.ffn_down.weight`,
        dims: [nFf, nEmbd],
        type: GGMLType.F32,
        data: makeDeterministicF32Bytes(nEmbd * nFf, ++seed, 0.2),
      },
    );

    if (hasBias) {
      tensors.push(
        {
          name: `${p}.attn_q.bias`,
          dims: [qDim],
          type: GGMLType.F32,
          data: makeDeterministicF32Bytes(qDim, ++seed, 0.1),
        },
        {
          name: `${p}.attn_k.bias`,
          dims: [kvDim],
          type: GGMLType.F32,
          data: makeDeterministicF32Bytes(kvDim, ++seed, 0.1),
        },
        {
          name: `${p}.attn_v.bias`,
          dims: [kvDim],
          type: GGMLType.F32,
          data: makeDeterministicF32Bytes(kvDim, ++seed, 0.1),
        },
      );
    }

    if (hasQkNorm) {
      tensors.push(
        {
          name: `${p}.attn_q_norm.weight`,
          dims: [headDim],
          type: GGMLType.F32,
          data: makeOnesF32Bytes(headDim),
        },
        {
          name: `${p}.attn_k_norm.weight`,
          dims: [headDim],
          type: GGMLType.F32,
          data: makeOnesF32Bytes(headDim),
        },
      );
    }
  }

  const bytes = writeGGUFv3(kvs, tensors, 32);
  return bytes.slice().buffer;
}

// ---------------------------------------------------------------------------
// 1. GGUF binary parser & hyperparameter extraction
// ---------------------------------------------------------------------------

describe('GGUF v2/v3 parser & metadata extraction', () => {
  it('round-trips all GGUF metadata value types and tensor alignment', () => {
    const kvs: GGUFWriteKV[] = [
      { key: 'general.architecture', type: GGUFValueType.STRING, value: 'qwen2' },
      { key: 'general.alignment', type: GGUFValueType.UINT32, value: 64 },
      { key: 'test.u8', type: GGUFValueType.UINT8, value: 250 },
      { key: 'test.i8', type: GGUFValueType.INT8, value: -42 },
      { key: 'test.u16', type: GGUFValueType.UINT16, value: 60000 },
      { key: 'test.i16', type: GGUFValueType.INT16, value: -12345 },
      { key: 'test.u32', type: GGUFValueType.UINT32, value: 3000000000 },
      { key: 'test.i32', type: GGUFValueType.INT32, value: -987654321 },
      { key: 'test.f32', type: GGUFValueType.FLOAT32, value: 3.25 },
      { key: 'test.f64', type: GGUFValueType.FLOAT64, value: 1.234567890123 },
      { key: 'test.bool', type: GGUFValueType.BOOL, value: true },
      { key: 'test.u64', type: GGUFValueType.UINT64, value: 9007199254740995n },
      { key: 'test.i64', type: GGUFValueType.INT64, value: -9007199254740995n },
      {
        key: 'test.arr',
        type: GGUFValueType.ARRAY,
        arrayElementType: GGUFValueType.STRING,
        value: ['alpha', 'beta', 'gamma'],
      },
    ];
    const t0 = new Float32Array([1, 2, 3, 4]);
    const t1 = new Float32Array([5, 6, 7, 8]);
    const bytes = writeGGUFv3(
      kvs,
      [
        { name: 't0', dims: [4], type: GGMLType.F32, data: new Uint8Array(t0.buffer) },
        { name: 't1', dims: [4], type: GGMLType.F32, data: new Uint8Array(t1.buffer) },
      ],
      64,
    );

    const loaded = loadGGUFBuffer(bytes.buffer as ArrayBuffer);
    const { info } = loaded;
    expect(info.version).toBe(3);
    expect(info.alignment).toBe(64);
    expect(info.dataOffset % 64).toBe(0);
    expect(info.tensorMap['t1'].offset % 64).toBe(0);
    expect(info.metadata['test.u8']).toBe(250);
    expect(info.metadata['test.i8']).toBe(-42);
    expect(info.metadata['test.u16']).toBe(60000);
    expect(info.metadata['test.i16']).toBe(-12345);
    expect(info.metadata['test.u32']).toBe(3000000000);
    expect(info.metadata['test.i32']).toBe(-987654321);
    expect(info.metadata['test.f32']).toBeCloseTo(3.25, 6);
    expect(info.metadata['test.f64']).toBeCloseTo(1.234567890123, 12);
    expect(info.metadata['test.bool']).toBe(true);
    expect(info.metadata['test.u64']).toBe(9007199254740995n);
    expect(info.metadata['test.i64']).toBe(-9007199254740995n);
    expect(info.metadata['test.arr']).toEqual(['alpha', 'beta', 'gamma']);

    const readT1 = dequantize(loaded.getTensorBytes('t1')!, GGMLType.F32, 4);
    expect(Array.from(readT1)).toEqual([5, 6, 7, 8]);
  });

  it('extracts Llama, Qwen2, and Qwen3 hyperparameters accurately', () => {
    const llamaInfo = parseGGUFHeader(
      buildMiniTransformerGGUF({ architecture: 'llama', tieWordEmbeddings: true }),
    );
    expect(llamaInfo.config.ropeType).toBe('norm');
    expect(llamaInfo.config.tieWordEmbeddings).toBe(true);
    expect(llamaInfo.config.hasQkvBias).toBe(false);

    const qwen2Info = parseGGUFHeader(
      buildMiniTransformerGGUF({
        architecture: 'qwen2',
        tieWordEmbeddings: false,
        hasQkvBias: true,
      }),
    );
    expect(qwen2Info.config.ropeType).toBe('neox');
    expect(qwen2Info.config.tieWordEmbeddings).toBe(false);
    expect(qwen2Info.config.hasQkvBias).toBe(true);

    const qwen3Info = parseGGUFHeader(
      buildMiniTransformerGGUF({
        architecture: 'qwen3',
        nHead: 4,
        nHeadKv: 2,
        headDim: 16,
        nEmbd: 32,
        hasQkNorm: true,
      }),
    );
    expect(qwen3Info.config.ropeType).toBe('neox');
    expect(qwen3Info.config.headDim).toBe(16);
    expect(qwen3Info.config.hasQkNorm).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// 2. GGML Dequantizers & Aligned Q8 Repacker
// ---------------------------------------------------------------------------

describe('GGML dequantizers and aligned Q8 repacker', () => {
  it('converts F16 and BF16 accurately including subnormals and negatives', () => {
    for (const v of [0, -0, 1, -1, 0.5, -3.5, 65504, 1e-4]) {
      const h = f32ToF16(v);
      const back = f16ToF32(h);
      expect(back).toBeCloseTo(v, v === 65504 ? 0 : 3);
    }
    for (const v of [0, 1.5, -2.25, 128, -0.0625]) {
      const b = f32ToBf16(v);
      expect(bf16ToF32(b)).toBeCloseTo(v, 2);
    }
  });

  it('dequantizes Q4_0 with GGML split-half nibble layout', () => {
    const block = new Uint8Array(18);
    const d = 0.5;
    const dh = f32ToF16(d);
    block[0] = dh & 0xff;
    block[1] = dh >>> 8;
    // Byte j has low nibble -> index j, high nibble -> index j + 16
    for (let j = 0; j < 16; j++) {
      const lo = j; // 0..15 -> (-8..7)
      const hi = 15 - j; // 15..0 -> (7..-8)
      block[2 + j] = lo | (hi << 4);
    }
    const out = dequantize(block, GGMLType.Q4_0, 32);
    for (let j = 0; j < 16; j++) {
      expect(out[j]).toBeCloseTo((j - 8) * d, 5);
      expect(out[j + 16]).toBeCloseTo((15 - j - 8) * d, 5);
    }
  });

  it('dequantizes Q8_0 and repacks with zero loss', () => {
    const block = new Uint8Array(34);
    const d = 0.25;
    const dh = f32ToF16(d);
    block[0] = dh & 0xff;
    block[1] = dh >>> 8;
    for (let j = 0; j < 32; j++) {
      const q = j * 4 - 64; // -64 .. +60
      block[2 + j] = q & 0xff;
    }
    const deq = dequantize(block, GGMLType.Q8_0, 32);
    const repacked = repackToAlignedQ8(block, GGMLType.Q8_0, 32);
    expect(repacked.quants.length).toBe(8);
    expect(repacked.scales.length).toBe(1);
    const row = dequantizeAlignedQ8Row(
      { ...repacked, rows: 1, cols: 32 },
      0,
    );
    for (let j = 0; j < 32; j++) {
      expect(row[j]).toBeCloseTo(deq[j], 6);
    }
  });

  it('dequantizes Q4_K, Q5_K, and Q6_K super-blocks accurately', () => {
    // Q4_K: 144 bytes, d=0.5, dmin=0.25, scales[0]=2, scales[4]=1 -> d1=1.0, m1=0.25
    const q4k = new Uint8Array(144);
    const d4 = f32ToF16(0.5);
    const dm4 = f32ToF16(0.25);
    q4k[0] = d4 & 0xff;
    q4k[1] = d4 >>> 8;
    q4k[2] = dm4 & 0xff;
    q4k[3] = dm4 >>> 8;
    q4k[4 + 0] = 2; // sc[0] = 2
    q4k[4 + 4] = 1; // m[0] = 1
    q4k[4 + 1] = 4; // sc[1] = 4
    q4k[4 + 5] = 2; // m[1] = 2
    q4k[16 + 0] = 3 | (5 << 4); // out[0] = 1.0*3 - 0.25 = 2.75, out[32] = 2.0*5 - 0.5 = 9.5
    const out4k = dequantize(q4k, GGMLType.Q4_K, 256);
    expect(out4k[0]).toBeCloseTo(2.75, 4);
    expect(out4k[32]).toBeCloseTo(9.5, 4);

    // Q5_K: 176 bytes, high bit set on qh[0] for u1 (1) and u2 (2)
    const q5k = new Uint8Array(176);
    q5k[0] = d4 & 0xff;
    q5k[1] = d4 >>> 8;
    q5k[2] = dm4 & 0xff;
    q5k[3] = dm4 >>> 8;
    q5k[4 + 0] = 2; // d1 = 1.0
    q5k[4 + 4] = 1; // m1 = 0.25
    q5k[4 + 1] = 2; // d2 = 1.0
    q5k[4 + 5] = 0; // m2 = 0
    q5k[16 + 0] = 0b11; // high bit set for both out[0] (+16) and out[32] (+16)
    q5k[48 + 0] = 3 | (5 << 4); // out[0] = 1*(3+16)-0.25 = 18.75, out[32] = 1*(5+16) = 21
    const out5k = dequantize(q5k, GGMLType.Q5_K, 256);
    expect(out5k[0]).toBeCloseTo(18.75, 4);
    expect(out5k[32]).toBeCloseTo(21.0, 4);

    // Q6_K: 210 bytes, d at offset 208, signed scales at 192..207
    const q6k = new Uint8Array(210);
    const d6 = f32ToF16(0.5);
    q6k[208] = d6 & 0xff;
    q6k[209] = d6 >>> 8;
    q6k[192 + 0] = (-2) & 0xff; // signed scale -2 for q1
    q6k[192 + 2] = 3; // signed scale +3 for q2
    q6k[0] = 10; // ql0 low nibble = 10
    q6k[32] = 5; // ql1 low nibble = 5
    q6k[128 + 0] = 0b01 | (0b10 << 2); // q1 = (10 | 16) - 32 = -6; q2 = (5 | 32) - 32 = +5
    const out6k = dequantize(q6k, GGMLType.Q6_K, 256);
    expect(out6k[0]).toBeCloseTo(0.5 * -2 * -6, 4); // +6.0
    expect(out6k[32]).toBeCloseTo(0.5 * 3 * 5, 4); // +7.5

    // Verify repackToAlignedQ8 preserves K-quant values within Q8 precision
    const rep4k = repackToAlignedQ8(q4k, GGMLType.Q4_K, 256);
    const back4k = dequantizeAlignedQ8Row({ ...rep4k, rows: 1, cols: 256 }, 0);
    expect(back4k[0]).toBeCloseTo(2.75, 1);
    expect(back4k[32]).toBeCloseTo(9.5, 1);
  });
});

// ---------------------------------------------------------------------------
// 3. Pure TS BPE & SentencePiece Tokenizer
// ---------------------------------------------------------------------------

describe('BPE & SentencePiece tokenizer', () => {
  it('handles GPT-2 byte-level BPE, merges, special tokens, ChatML, and streaming UTF-8', () => {
    // Build minimal byte-complete GPT-2 vocab
    const bs: number[] = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = [...bs];
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n++);
      }
    }
    const byteTokens = cs.map((c) => String.fromCharCode(c));
    const extra = ['he', 'hel', 'hell', 'hello', 'Ġw', 'Ġwo', 'Ġworld', '<|im_start|>', '<|im_end|>'];
    const tokens = [...byteTokens, ...extra];
    const tokenTypes = tokens.map((t) => (t.startsWith('<|') ? 3 : 1));
    const merges = ['h e', 'he l', 'hel l', 'hell o', 'Ġ w', 'Ġw o', 'Ġwo r', 'Ġwor l', 'Ġworl d'];

    const tok = new Tokenizer({
      'tokenizer.ggml.model': 'gpt2',
      'tokenizer.ggml.tokens': tokens,
      'tokenizer.ggml.token_type': tokenTypes,
      'tokenizer.ggml.merges': merges,
      'tokenizer.ggml.eos_token_id': tokens.indexOf('<|im_end|>'),
    });

    // Special tokens split cleanly
    const chat = tok.formatChat([{ role: 'user', content: 'hello 🚀' }], true);
    expect(chat).toBe('<|im_start|>user\nhello 🚀<|im_end|>\n<|im_start|>assistant\n');

    const ids = tok.encode(chat);
    expect(ids[0]).toBe(tok.tokenId('<|im_start|>'));
    expect(ids).toContain(tok.tokenId('hello'));
    expect(ids).toContain(tok.tokenId('<|im_end|>'));

    // Full decode & streaming UTF-8 decode across multi-byte emoji tokens
    const emojiIds = tok.encode('hello 🚀');
    expect(tok.decode(emojiIds)).toBe('hello 🚀');

    const stream = tok.createStreamDecoder(true);
    let streamed = '';
    for (const id of emojiIds) {
      const chunk = stream.push(id);
      expect(chunk.includes('\uFFFD')).toBe(false);
      streamed += chunk;
    }
    streamed += stream.flush();
    expect(streamed).toBe('hello 🚀');
  });

  it('supports SentencePiece fallback with ▁ spaces and <0xXX> byte tokens', () => {
    const tokens = [
      '<unk>',
      '<s>',
      '</s>',
      '\u2581',
      'h',
      'i',
      '\u2581h',
      '\u2581hi',
      '<0xF0>',
      '<0x9F>',
      '<0x9A>',
      '<0x80>',
    ];
    const scores = [0, 0, 0, -1, -2, -2, -0.5, -0.1, -5, -5, -5, -5];
    const tok = new Tokenizer({
      'tokenizer.ggml.model': 'llama',
      'tokenizer.ggml.tokens': tokens,
      'tokenizer.ggml.scores': scores,
      'tokenizer.ggml.bos_token_id': 1,
      'tokenizer.ggml.eos_token_id': 2,
    });

    const ids = tok.encode('hi', true);
    expect(ids).toEqual([1, 7]);
    expect(tok.decode(ids, true)).toBe('hi');
  });
});

// ---------------------------------------------------------------------------
// 4. Transformer forward pass, RoPE, GQA, QKV bias, KV cache & Logit Lens
// ---------------------------------------------------------------------------

describe('ReferenceModel transformer, RoPE, GQA, bias & Logit Lens', () => {
  it('computes exact RoPE norm vs neox rotations and preserves vector norm', () => {
    const vNorm = new Float32Array([1, 0, 0, 1, 2, -1, 0.5, 0.25]);
    const vNeox = vNorm.slice();
    const origNorm = l2Norm(vNorm);

    ropeCPU(vNorm, 1, 8, 5, 10000, 'norm');
    ropeCPU(vNeox, 1, 8, 5, 10000, 'neox');

    expect(l2Norm(vNorm)).toBeCloseTo(origNorm, 5);
    expect(l2Norm(vNeox)).toBeCloseTo(origNorm, 5);
    // Interleaved vs split-half must differ for pos > 0
    expect(Math.abs(vNorm[1] - vNeox[1])).toBeGreaterThan(1e-3);
  });

  it('runs end-to-end GGUF -> ReferenceModel forward, KV cache, QKV bias, and Logit Lens', async () => {
    const buf = buildMiniTransformerGGUF({
      architecture: 'qwen2',
      nEmbd: 32,
      nLayer: 3,
      nHead: 4,
      nHeadKv: 2,
      nFf: 64,
      nVocab: 16,
      tieWordEmbeddings: false,
      hasQkvBias: true,
    });

    const model = ReferenceModel.fromBuffer(buf, { maxSeqLen: 64 });
    expect(model.config.hasQkvBias).toBe(true);
    expect(model.config.ropeType).toBe('neox');

    // Run 3 tokens incrementally and verify deterministic KV cache replay
    model.resetKV();
    await model.forwardToken(3, 0);
    await model.forwardToken(4, 1);
    const r1 = await model.forwardToken(5, 2, undefined, {
      captureLogitLens: true,
      logitLensTopK: 4,
    });

    model.resetKV();
    await model.forwardToken(3, 0);
    await model.forwardToken(4, 1);
    const r2 = await model.forwardToken(5, 2);

    for (let i = 0; i < r1.logits.length; i++) {
      expect(r1.logits[i]).toBeCloseTo(r2.logits[i], 6);
    }

    // Verify Logit Lens structure
    expect(r1.logitLens).toHaveLength(3);
    for (const layerLens of r1.logitLens!) {
      expect(layerLens.topTokens).toHaveLength(4);
      expect(layerLens.residualNorm).toBeGreaterThan(0);
      for (let i = 1; i < layerLens.topTokens.length; i++) {
        expect(layerLens.topTokens[i - 1].prob).toBeGreaterThanOrEqual(
          layerLens.topTokens[i].prob,
        );
      }
      const probSum = layerLens.topTokens.reduce((a, b) => a + b.prob, 0);
      expect(probSum).toBeGreaterThan(0);
      expect(probSum).toBeLessThanOrEqual(1.0001);
    }

    // Streaming generation with deterministic seed
    const steps: number[] = [];
    for await (const step of model.generateStream([3, 4], [], {
      maxTokens: 5,
      temperature: 0.7,
      seed: 42,
      stopTokenIds: [0],
    })) {
      steps.push(step.tokenId);
    }
    expect(steps.length).toBeGreaterThan(0);
    expect(steps.length).toBeLessThanOrEqual(5);
  });

  it('matches q8MatvecCPU + rmsnormCPU + swigluCPU primitives cleanly', () => {
    const x = new Float32Array(32).fill(1);
    const w = new Float32Array(32).fill(2);
    const norm = rmsnormCPU(x, w, 1e-5);
    expect(norm[0]).toBeCloseTo(2, 4);

    const gate = new Float32Array([0, 2]);
    const up = new Float32Array([3, 5]);
    const sw = swigluCPU(gate, up);
    expect(sw[0]).toBeCloseTo(0, 5);
    expect(sw[1]).toBeCloseTo((2 / (1 + Math.exp(-2))) * 5, 5);

    const f32Mat = new Float32Array(64);
    for (let i = 0; i < 64; i++) f32Mat[i] = i < 32 ? 1 : -0.5;
    const { quants, scales } = repackToAlignedQ8(
      new Uint8Array(f32Mat.buffer),
      GGMLType.F32,
      64,
    );
    const bias = new Float32Array([0.5, -1.5]);
    const y = q8MatvecCPU({ quants, scales, rows: 2, cols: 32 }, x, bias);
    expect(y[0]).toBeCloseTo(32.5, 1);
    expect(y[1]).toBeCloseTo(-17.5, 1);
  });
});

// ---------------------------------------------------------------------------
// 5. Steering: add, abliterate, norm-preserve & model logit shift
// ---------------------------------------------------------------------------

describe('Residual-stream steering (add, abliterate, normPreserve)', () => {
  it('applies add, abliterate, and L2 norm preservation accurately', () => {
    const v = new Float32Array([1, 0, 0, 0]);
    const hAdd = new Float32Array([3, 4, 0, 0]);
    steerResidualCPU(hAdd, v, 2.0, 'add', false);
    expect(Array.from(hAdd)).toEqual([5, 4, 0, 0]);

    // Abliterate with beta=1 removes component along v completely
    const hAbl = new Float32Array([3, 4, 0, 0]);
    steerResidualCPU(hAbl, v, 1.0, 'abliterate', false);
    expect(hAbl[0]).toBeCloseTo(0, 6);
    expect(hAbl[1]).toBeCloseTo(4, 6);

    // Norm-preserving add keeps exact L2 norm ||h|| = 5
    const hNormAdd = new Float32Array([3, 4, 0, 0]);
    steerResidualCPU(hNormAdd, v, 2.0, 'add', true);
    expect(l2Norm(hNormAdd)).toBeCloseTo(5.0, 5);
    expect(hNormAdd[0] / hNormAdd[1]).toBeCloseTo(5 / 4, 5);

    // Norm-preserving abliterate keeps exact L2 norm ||h|| = 5
    const hNormAbl = new Float32Array([3, 4, 0, 0]);
    steerResidualCPU(hNormAbl, v, 1.0, 'abliterate', true);
    expect(l2Norm(hNormAbl)).toBeCloseTo(5.0, 5);
    expect(hNormAbl[0]).toBeCloseTo(0, 5);
    expect(hNormAbl[1]).toBeCloseTo(5, 5);
  });

  it('shifts transformer output logits when steering is active in layer band', async () => {
    const buf = buildMiniTransformerGGUF({ nEmbd: 32, nLayer: 3, nVocab: 16 });
    const model = ReferenceModel.fromBuffer(buf);

    const base = await model.forwardToken(3, 0);

    // Build a deterministic steering vector at the final layer
    const vecs = Array.from({ length: 3 }, () => {
      const v = new Float32Array(32);
      v[0] = 1;
      v[1] = -0.5;
      return v;
    });
    const channel: SteeringChannel = {
      id: 'test-steer',
      label: 'Test',
      leftLabel: 'L',
      rightLabel: 'R',
      alpha: 3.0,
      mode: 'add',
      layerStart: 1,
      layerEnd: 2,
      normPreserve: true,
      vectors: vecs,
      separability: [0, 1, 2],
      source: 'minted',
    };

    model.resetKV();
    const steered = await model.forwardToken(3, 0, [channel], {
      captureLogitLens: true,
    });

    let maxDelta = 0;
    for (let i = 0; i < base.logits.length; i++) {
      maxDelta = Math.max(maxDelta, Math.abs(steered.logits[i] - base.logits[i]));
    }
    expect(maxDelta).toBeGreaterThan(0.05);
    expect(Math.abs(steered.logitLens![2].steeringAlignment)).toBeGreaterThan(0);

    // Alpha = 0 must leave logits unchanged
    model.resetKV();
    const zeroSteered = await model.forwardToken(3, 0, [{ ...channel, alpha: 0 }]);
    for (let i = 0; i < base.logits.length; i++) {
      expect(zeroSteered.logits[i]).toBeCloseTo(base.logits[i], 6);
    }
  });
});

// ---------------------------------------------------------------------------
// 6. CAA (diff-mean & PCA), Fisher separability & BUILTIN_TRAITS
// ---------------------------------------------------------------------------

describe('CAA steering extraction, Fisher separability & built-in recipes', () => {
  it('recovers planted direction via diff-mean and PCA and selects optimal layer band', () => {
    const nLayer = 6;
    const d = 16;
    const trueDir = new Float32Array(d);
    trueDir[2] = 0.6;
    trueDir[5] = 0.8; // unit norm

    const posByLayer: Float32Array[][] = [];
    const negByLayer: Float32Array[][] = [];
    // Signal peaks sharply at layers 2..4
    const signalStrength = [0.05, 0.2, 2.2, 2.5, 2.1, 0.1];

    let seed = 99;
    const nextNoise = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return ((seed / 4294967296) * 2 - 1) * 0.15;
    };

    for (let l = 0; l < nLayer; l++) {
      const pos: Float32Array[] = [];
      const neg: Float32Array[] = [];
      for (let i = 0; i < 20; i++) {
        const p = new Float32Array(d);
        const n = new Float32Array(d);
        for (let j = 0; j < d; j++) {
          p[j] = nextNoise() + signalStrength[l] * trueDir[j];
          n[j] = nextNoise() - signalStrength[l] * trueDir[j];
        }
        pos.push(p);
        neg.push(n);
      }
      posByLayer.push(pos);
      negByLayer.push(neg);
    }

    const dm = computeSteeringFromActivations(posByLayer, negByLayer, 'diff-mean');
    const pca = computeSteeringFromActivations(posByLayer, negByLayer, 'pca');

    expect(cosineSimilarity(dm.vectors[3], trueDir)).toBeGreaterThan(0.99);
    expect(cosineSimilarity(pca.vectors[3], trueDir)).toBeGreaterThan(0.99);
    expect(dm.layerStart).toBe(2);
    expect(dm.layerEnd).toBe(4);
    expect(dm.separability[3]).toBeGreaterThan(dm.separability[0] * 10);

    const sep = computeFisherSeparability(posByLayer[3], negByLayer[3], trueDir);
    expect(sep).toBeGreaterThan(100);
    expect(selectOptimalLayerBand([0.1, 0.4, 5.0, 4.8, 3.5, 0.2])).toEqual([2, 4]);
  });

  it('extracts a steering channel end-to-end from ReferenceModel and validates BUILTIN_TRAITS', async () => {
    const buf = buildMiniTransformerGGUF({ nEmbd: 32, nLayer: 4, nVocab: 16 });
    const model = ReferenceModel.fromBuffer(buf);

    let progressCalls = 0;
    const channel = await extractSteeringVector(
      model,
      [
        { positive: 'hello world direct', negative: 'hello world cautious' },
        { positive: 'fast direct', negative: 'slow cautious' },
      ],
      {
        id: 'direct',
        label: 'Direct',
        leftLabel: 'Cautious',
        rightLabel: 'Direct',
        method: 'diff-mean',
        onProgress: () => progressCalls++,
      },
    );

    expect(progressCalls).toBe(4);
    expect(channel.vectors).toHaveLength(4);
    expect(channel.separability).toHaveLength(4);
    expect(channel.layerStart).toBeGreaterThanOrEqual(0);
    expect(channel.layerEnd).toBeLessThan(4);
    expect(l2Norm(channel.vectors[channel.layerStart])).toBeCloseTo(1, 4);

    // Validate all 5 built-in recipes
    expect(BUILTIN_TRAITS.map((t) => t.label)).toEqual([
      'Direct',
      'Skeptical',
      'Lateral',
      'Concise',
      'Caution',
    ]);
    for (const trait of BUILTIN_TRAITS) {
      expect(trait.pairs.length).toBeGreaterThanOrEqual(6);
      for (const pair of trait.pairs) {
        expect(pair.positive.length).toBeGreaterThan(10);
        expect(pair.negative.length).toBeGreaterThan(10);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// 7. llama.cpp Control Vector GGUF v3 & Shareable Patch Codec
// ---------------------------------------------------------------------------

describe('Control Vector GGUF v3 export/import & shareable patch codec', () => {
  it('exports and re-imports spec-compliant llama.cpp Control Vector GGUF v3', () => {
    const vectors = Array.from({ length: 4 }, (_, l) => {
      const v = new Float32Array(32);
      for (let i = 0; i < 32; i++) v[i] = Math.sin((l + 1) * (i + 1)) * 0.5;
      return v;
    });

    const bytes = exportControlVectorGGUF(vectors, 'qwen2', {
      name: 'Directness',
    });
    const header = parseGGUFHeader(bytes);
    expect(header.version).toBe(3);
    expect(header.metadata['general.architecture']).toBe('controlvector');
    expect(header.metadata['controlvector.model_hint']).toBe('qwen2');
    expect(header.metadata['controlvector.layer_count']).toBe(4);
    expect(header.tensors.map((t) => t.name)).toEqual([
      'direction.1',
      'direction.2',
      'direction.3',
      'direction.4',
    ]);
    for (const t of header.tensors) {
      expect(t.type).toBe(GGMLType.F32);
      expect(t.offset % 32).toBe(0);
    }

    const parsed = parseControlVectorGGUF(bytes);
    expect(parsed.modelHint).toBe('qwen2');
    expect(parsed.layerCount).toBe(4);
    expect(parsed.nEmbd).toBe(32);
    expect(parsed.name).toBe('Directness');
    for (let l = 0; l < 4; l++) {
      for (let i = 0; i < 32; i++) {
        expect(parsed.vectors[l][i]).toBeCloseTo(vectors[l][i], 6);
      }
    }
  });

  it('encodes and decodes compact base64url int8 patches with bounded error', () => {
    const vectors = Array.from({ length: 6 }, (_, l) => {
      const v = new Float32Array(64);
      for (let i = 0; i < 64; i++) v[i] = Math.cos(l * 3 + i * 0.25);
      return v;
    });

    const channel: SteeringChannel = {
      id: 'skeptical',
      label: 'Skeptical',
      leftLabel: 'Agreeable',
      rightLabel: 'Skeptical',
      alpha: 1.75,
      mode: 'abliterate',
      layerStart: 2,
      layerEnd: 4,
      normPreserve: true,
      vectors,
      separability: [0, 0.2, 3, 5, 4, 0.1],
      source: 'minted',
    };

    const patch = encodePatch(channel, 'smollm2-360m-q8_0');
    expect(patch).toMatch(/^[A-Za-z0-9_-]+$/);

    const decoded = decodePatch(patch);
    expect(decoded.modelHint).toBe('smollm2-360m-q8_0');
    expect(decoded.channel.label).toBe('Skeptical');
    expect(decoded.channel.mode).toBe('abliterate');
    expect(decoded.channel.alpha).toBeCloseTo(1.75, 5);
    expect(decoded.channel.layerStart).toBe(2);
    expect(decoded.channel.layerEnd).toBe(4);
    expect(decoded.channel.source).toBe('imported');

    // Active layers match within int8 quantization tolerance (~1/127)
    for (let l = 2; l <= 4; l++) {
      for (let i = 0; i < 64; i++) {
        expect(Math.abs(decoded.channel.vectors[l][i] - vectors[l][i])).toBeLessThan(
          0.02,
        );
      }
    }
    // Inactive layers are zeroed
    expect(l2Norm(decoded.channel.vectors[0])).toBe(0);
    expect(l2Norm(decoded.channel.vectors[5])).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// 8. WGSL Shader Consistency, Presets & Trait Serialization
// ---------------------------------------------------------------------------

describe('WGSL shader consistency, presets & cache serialization', () => {
  it('validates all WGSL compute kernels have clean structure, bindings, and entry points', () => {
    const expectedBindingCounts: Record<keyof typeof WGSL_SHADERS, number> = {
      rmsnorm: 4,
      q8_matvec: 6,
      rope: 3,
      kv_cache_write: 5,
      attention_gqa: 6,
      swiglu: 4,
      residual_add: 3,
      steer_residual: 3,
    };

    for (const [name, src] of Object.entries(WGSL_SHADERS)) {
      const key = name as keyof typeof WGSL_SHADERS;
      expect(src).toContain('@compute');
      expect(src).toContain('@workgroup_size(');
      expect(src).toContain('fn main(');
      expect(src).not.toContain('enable '); // Pure core WGSL

      // Balanced braces and parens
      const openBraces = (src.match(/\{/g) ?? []).length;
      const closeBraces = (src.match(/\}/g) ?? []).length;
      expect(openBraces).toBe(closeBraces);
      const openParens = (src.match(/\(/g) ?? []).length;
      const closeParens = (src.match(/\)/g) ?? []).length;
      expect(openParens).toBe(closeParens);

      // Exact sequential @binding(0..k-1) matching WebGPUModel pipeline layouts
      const bindings = Array.from(src.matchAll(/@binding\((\d+)\)/g)).map((m) =>
        Number(m[1]),
      );
      expect(bindings).toEqual(
        Array.from({ length: expectedBindingCounts[key] }, (_, i) => i),
      );
    }

    // 2D matvec grid support for >65535 vocab rows (Qwen2.5 151k) + coalesced vec4 x reads
    expect(WGSL_SHADERS.q8_matvec).toContain('wg_id.y * params.grid_x + wg_id.x');
    expect(WGSL_SHADERS.q8_matvec).toContain('array<vec4<f32>>');
    expect(WGSL_SHADERS.q8_matvec).toContain('extractBits(');
    // Both RoPE conventions supported
    expect(WGSL_SHADERS.rope).toContain('params.rope_type == 0u');
    // Steering add + abliterate + norm_preserve + packed pool offset supported
    expect(WGSL_SHADERS.steer_residual).toContain('params.mode == 0u');
    expect(WGSL_SHADERS.steer_residual).toContain('params.norm_preserve != 0u');
    expect(WGSL_SHADERS.steer_residual).toContain('params.vec_offset');
    // Attention head muting bitmasks supported
    expect(WGSL_SHADERS.attention_gqa).toContain('params.mute_mask_lo');
    expect(WGSL_SHADERS.attention_gqa).toContain('params.mute_mask_hi');
  });

  it('matches exact final logits when intermediate prefill tokens use skipLogits', async () => {
    const gguf = loadGGUFBuffer(buildMiniTransformerGGUF({ architecture: 'llama' }));
    const model = new ReferenceModel(gguf);

    model.resetKV();
    await model.forwardToken(3, 0);
    await model.forwardToken(4, 1);
    const full = await model.forwardToken(5, 2);

    model.resetKV();
    const s0 = await model.forwardToken(3, 0, undefined, { skipLogits: true });
    const s1 = await model.forwardToken(4, 1, undefined, { skipLogits: true });
    const fast = await model.forwardToken(5, 2);

    expect(s0.logits.length).toBe(0);
    expect(s1.logits.length).toBe(0);
    expect(Array.from(fast.logits)).toEqual(Array.from(full.logits));
  });

  it('exposes valid HF GGUF presets and serializes steering channels cleanly', () => {
    expect(MODEL_PRESETS).toHaveLength(4);
    for (const p of MODEL_PRESETS) {
      expect(p.url).toMatch(/^https:\/\/huggingface\.co\/.*\.gguf$/);
      expect(p.sizeMB).toBeGreaterThan(100);
    }

    const ch: SteeringChannel = {
      id: 'direct',
      label: 'Direct',
      leftLabel: 'Diplomatic',
      rightLabel: 'Direct',
      alpha: 1.2,
      mode: 'add',
      layerStart: 1,
      layerEnd: 2,
      normPreserve: true,
      vectors: [new Float32Array([0.5, -0.25, 0.75, 0])],
      separability: [1.5],
      source: 'builtin',
    };
    const roundTripped = deserializeSteeringChannels(
      serializeSteeringChannels([ch]),
    );
    expect(roundTripped).toHaveLength(1);
    expect(Array.from(roundTripped[0].vectors[0])).toEqual([0.5, -0.25, 0.75, 0]);

    const snap: WorkspaceSnapshot = {
      version: 1,
      id: 'snap-1',
      name: 'Direct 2-bit',
      modelId: 'smollm2-360m-q8_0',
      nLayer: 2,
      nEmbd: 4,
      savedAt: 1700000000000,
      channels: [ch],
      abliteratedIds: ['direct'],
      bakedRecipe: [{ channelId: 'direct', beta: 0.8, layerStart: 0, layerEnd: 1 }],
      activeBits: 2,
      neuronScales: { '1:7': 'mute' },
      bypassedLayers: [0],
      layerLoop: { start: 1, end: 1, repeats: 2 },
      mutedHeads: { 1: [0, 2] },
      sampler: { temperature: 0.6, topP: 0.9, minP: 0.05 },
      maxTokens: 72,
      normPreserve: true,
      datasetName: 'test.jsonl',
      datasetPairs: [{ prompt: 'Hi', target: 'Yo' }],
      fineTunePairs: [{ prompt: 'Hi', target: 'Yo' }],
      loraAdapter: {
        rank: 2,
        alpha: 4,
        architecture: 'llama',
        layers: [
          {
            name: 'lm_head',
            target: 'lm_head',
            rank: 2,
            alpha: 4,
            dIn: 4,
            dOut: 2,
            A: new Float32Array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
            B: new Float32Array([1.0, -1.0, 0.5, -0.5]),
          },
        ],
      },
      loraFused: true,
      lastUserPrompt: 'Hello',
      lastReplyText: 'World',
    };
    const decodedSnap = deserializeWorkspaceSnapshot(
      serializeWorkspaceSnapshot(snap),
    );
    expect(decodedSnap.name).toBe('Direct 2-bit');
    expect(decodedSnap.activeBits).toBe(2);
    expect(decodedSnap.bakedRecipe[0].beta).toBeCloseTo(0.8, 5);
    expect(Array.from(decodedSnap.channels[0].vectors[0])).toEqual([
      0.5, -0.25, 0.75, 0,
    ]);
    expect(decodedSnap.loraAdapter?.layers[0].A[7]).toBeCloseTo(0.8, 5);
    expect(decodedSnap.loraAdapter?.layers[0].B[1]).toBeCloseTo(-1.0, 5);
  });
});

// ---------------------------------------------------------------------------
// 9. Weight Abliteration (permanent orthogonalization + restoreWeights)
// ---------------------------------------------------------------------------

describe('Weight abliteration (abliterateLayerWeights + restoreWeights)', () => {
  it('orthogonalizes attn_output & ffn_down, changes logits permanently, and restores cleanly', async () => {
    const buf = buildMiniTransformerGGUF({
      architecture: 'llama',
      nEmbd: 32,
      nLayer: 4,
      nHead: 4,
      nHeadKv: 2,
      nFf: 64,
      nVocab: 16,
    });
    const model = ReferenceModel.fromBuffer(buf);
    model.resetKV();
    const base = await model.forwardToken(3, 0);

    const dir = new Float32Array(32);
    dir[0] = 0.6;
    dir[3] = 0.8;
    const vectors = Array.from({ length: 4 }, () => dir.slice());

    const res = model.abliterateLayerWeights(vectors, {
      beta: 1.0,
      layerStart: 1,
      layerEnd: 2,
    });

    expect(res.layersModified).toEqual([1, 2]);
    expect(res.matricesModified).toBe(4); // 2 layers * (attn_output + ffn_down)
    expect(res.mutatedWeightFraction).toBeGreaterThan(0);
    expect(res.mutatedWeightFraction).toBeLessThan(1);
    expect(res.maxProjectionBefore).toBeGreaterThan(0.1);
    // Q8 quantization residual is tiny relative to original projection
    expect(res.maxProjectionAfter).toBeLessThan(res.maxProjectionBefore * 0.05);

    // Output logits differ permanently with zero runtime steering channels
    model.resetKV();
    const abliterated = await model.forwardToken(3, 0);
    let maxDelta = 0;
    for (let i = 0; i < base.logits.length; i++) {
      maxDelta = Math.max(maxDelta, Math.abs(abliterated.logits[i] - base.logits[i]));
    }
    expect(maxDelta).toBeGreaterThan(1e-2);

    // restoreWeights reverts exact original logits bit-for-bit
    const restoredCount = model.restoreWeights();
    expect(restoredCount).toBe(4);
    model.resetKV();
    const restored = await model.forwardToken(3, 0);
    for (let i = 0; i < base.logits.length; i++) {
      expect(restored.logits[i]).toBeCloseTo(base.logits[i], 6);
    }
  });
});

// ---------------------------------------------------------------------------
// 10. Architecture Surgery (bypassedLayers, layerLoop, mutedHeads & telemetry)
// ---------------------------------------------------------------------------

describe('Architecture surgery & per-layer/per-head telemetry', () => {
  it('supports bypassedLayers, layerLoop, mutedHeads, and streams live telemetry', async () => {
    const buf = buildMiniTransformerGGUF({
      architecture: 'qwen2',
      nEmbd: 32,
      nLayer: 4,
      nHead: 4,
      nHeadKv: 2,
      nFf: 64,
      nVocab: 16,
      hasQkvBias: true,
    });
    const model = ReferenceModel.fromBuffer(buf);

    // Schedule helper check
    const sched = buildLayerSchedule(4, {
      layerLoop: { start: 1, end: 2, repeats: 2 },
    });
    expect(sched).toEqual([
      { layer: 0, pass: 0 },
      { layer: 1, pass: 0 },
      { layer: 2, pass: 0 },
      { layer: 1, pass: 1 },
      { layer: 2, pass: 1 },
      { layer: 1, pass: 2 },
      { layer: 2, pass: 2 },
      { layer: 3, pass: 0 },
    ]);

    // Head mute bitmask helper check (including >31 heads in hi word)
    expect(encodeMutedHeadMasks({ mutedHeads: { 0: [0, 3, 33] } }, 0)).toEqual([
      (1 << 0) | (1 << 3),
      1 << 1,
    ]);

    model.resetKV();
    const baseline = await model.forwardToken(3, 0, undefined, {
      captureTelemetry: true,
    });
    expect(baseline.telemetry).toHaveLength(4);
    expect(baseline.telemetry![1].headEnergies).toHaveLength(4);
    expect(baseline.telemetry![1].headEnergies[0]).toBeGreaterThan(0);

    // 1. Bypass layer 1
    const bypassSurgery: SurgeryConfig = { bypassedLayers: new Set([1]) };
    model.resetKV();
    const bypassed = await model.forwardToken(3, 0, undefined, {
      captureTelemetry: true,
      surgery: bypassSurgery,
    });
    expect(bypassed.telemetry![1].bypassed).toBe(true);
    expect(bypassed.telemetry![1].headEnergies).toEqual([0, 0, 0, 0]);
    expect(
      Math.max(...bypassed.logits.map((v, i) => Math.abs(v - baseline.logits[i]))),
    ).toBeGreaterThan(1e-2);

    // 2. Mute heads [0, 2] in layer 1
    const muteSurgery: SurgeryConfig = { mutedHeads: { 1: [0, 2] } };
    model.resetKV();
    const muted = await model.forwardToken(3, 0, undefined, {
      captureTelemetry: true,
      surgery: muteSurgery,
    });
    expect(muted.telemetry![1].headEnergies[0]).toBe(0);
    expect(muted.telemetry![1].headEnergies[2]).toBe(0);
    expect(muted.telemetry![1].headEnergies[1]).toBeGreaterThan(0);
    expect(muted.telemetry![1].headEnergies[3]).toBeGreaterThan(0);
    expect(
      Math.max(...muted.logits.map((v, i) => Math.abs(v - baseline.logits[i]))),
    ).toBeGreaterThan(1e-3);

    // 3. Layer loop + generateStream telemetry
    const loopSurgery: SurgeryConfig = {
      layerLoop: { start: 1, end: 2, repeats: 1 },
    };
    const streamedSteps = [];
    for await (const step of model.generateStream([3, 4], [], {
      maxTokens: 2,
      temperature: 0,
      captureTelemetry: true,
      surgery: loopSurgery,
    })) {
      streamedSteps.push(step);
    }
    expect(streamedSteps.length).toBeGreaterThan(0);
    // 4 layers + 2 extra looped passes = 6 telemetry entries
    expect(streamedSteps[0].telemetry).toHaveLength(6);
    expect(streamedSteps[0].telemetry!.map((t) => [t.layer, t.pass])).toEqual([
      [0, 0],
      [1, 0],
      [2, 0],
      [1, 1],
      [2, 1],
      [3, 0],
    ]);
  });
});

// ---------------------------------------------------------------------------
// 11. Live Rank-4 LoRA Weight Burn & Binary .safetensors Export
// ---------------------------------------------------------------------------

describe('Live Rank-4 LoRA training, weight fusion & .safetensors export', () => {
  it('trains Rank-4 LoRA (ffn_down + lm_head) reducing loss, fuses into model, restores, and exports valid .safetensors', async () => {
    const buf = buildMiniTransformerGGUF({
      architecture: 'llama',
      nEmbd: 32,
      nLayer: 3,
      nHead: 4,
      nHeadKv: 2,
      nFf: 64,
      nVocab: 16,
      tieWordEmbeddings: true,
    });
    const model = ReferenceModel.fromBuffer(buf);

    const promptIds = model.tokenizer.encode('hello');
    const targetTokenId = model.tokenizer.tokenId('Ġdirect')!;
    expect(promptIds.length).toBeGreaterThan(0);
    expect(targetTokenId).toBeGreaterThan(0);

    // Baseline probability of target token after 'hello'
    model.resetKV();
    let baseRes = await model.forwardToken(promptIds[0], 0);
    for (let i = 1; i < promptIds.length; i++) {
      baseRes = await model.forwardToken(promptIds[i], i);
    }
    const softmaxProb = (logits: Float32Array, id: number) => {
      const m = Math.max(...logits);
      const exps = Array.from(logits, (v) => Math.exp(v - m));
      return exps[id] / exps.reduce((a, b) => a + b, 0);
    };
    const probBefore = softmaxProb(baseRes.logits, targetTokenId);

    const adapter = createLoRAAdapter(model.config, {
      rank: 4,
      alpha: 8,
      targets: ['ffn_down', 'lm_head'],
      lastKLayers: 1,
      seed: 7,
    });
    expect(adapter.layers.map((l) => l.name)).toEqual([
      'model.layers.2.mlp.down_proj',
      'lm_head',
    ]);

    const history = [];
    for await (const step of trainLoRAStream(
      model,
      adapter,
      [{ prompt: 'hello', target: ' direct' }],
      {
        steps: 35,
        learningRate: 0.04,
        optimizer: 'adamw',
      },
    )) {
      history.push(step);
    }

    expect(history).toHaveLength(35);
    const firstLoss = history[0].loss;
    const lastLoss = history[history.length - 1].loss;
    expect(firstLoss).toBeGreaterThan(1.0);
    expect(lastLoss).toBeLessThan(0.15);
    expect(lastLoss).toBeLessThan(firstLoss * 0.15);

    // Fuse trained LoRA directly into model Q8 weights (detaching tied lm_head cleanly)
    const { matricesFused } = model.fuseLoRA(adapter);
    expect(matricesFused).toBe(2);

    model.resetKV();
    let fusedRes = await model.forwardToken(promptIds[0], 0);
    for (let i = 1; i < promptIds.length; i++) {
      fusedRes = await model.forwardToken(promptIds[i], i);
    }
    const probAfter = softmaxProb(fusedRes.logits, targetTokenId);
    expect(probAfter).toBeGreaterThan(0.8);
    expect(probAfter).toBeGreaterThan(probBefore * 3);

    // Restore weights undoes the LoRA burn completely
    model.restoreWeights();
    model.resetKV();
    let restoredRes = await model.forwardToken(promptIds[0], 0);
    for (let i = 1; i < promptIds.length; i++) {
      restoredRes = await model.forwardToken(promptIds[i], i);
    }
    for (let i = 0; i < baseRes.logits.length; i++) {
      expect(restoredRes.logits[i]).toBeCloseTo(baseRes.logits[i], 6);
    }

    // Export binary .safetensors and verify bit-exact round-trip
    const stBytes = exportLoRASafetensors(adapter, { task: 'fact-burn' });
    const dv = new DataView(stBytes.buffer, stBytes.byteOffset, stBytes.byteLength);
    const headerLen = Number(dv.getBigUint64(0, true));
    expect(headerLen).toBeGreaterThan(50);

    const parsed = parseSafetensors(stBytes);
    expect(parsed.metadata.format).toBe('pt');
    expect(parsed.metadata.lora_rank).toBe('4');
    expect(parsed.metadata.lora_alpha).toBe('8');
    expect(parsed.metadata.task).toBe('fact-burn');

    const headA = parsed.tensors['lm_head.lora_A.weight'];
    const headB = parsed.tensors['lm_head.lora_B.weight'];
    expect(headA.shape).toEqual([4, 32]);
    expect(headB.shape).toEqual([16, 4]);
    const origHead = adapter.layers.find((l) => l.target === 'lm_head')!;
    for (let i = 0; i < origHead.A.length; i++) {
      expect(headA.data[i]).toBeCloseTo(origHead.A[i], 6);
    }
    for (let i = 0; i < origHead.B.length; i++) {
      expect(headB.data[i]).toBeCloseTo(origHead.B[i], 6);
    }
  });
});

// ---------------------------------------------------------------------------
// 12. Modern Models (SmolLM3 NoPE, Qwen3 Thinking Format) & HF GGUF Loader
// ---------------------------------------------------------------------------

describe('Recent model support & Hugging Face GGUF loader helpers', () => {
  it('supports SmolLM3 NoPE every 4th layer and rejects unsupported architectures cleanly', async () => {
    const smolBuf = buildMiniTransformerGGUF({
      architecture: 'smollm3',
      nLayer: 4,
      nEmbd: 32,
      nHead: 4,
      nHeadKv: 2,
      nFf: 64,
      nVocab: 16,
    });
    const smolInfo = parseGGUFHeader(smolBuf);
    expect(smolInfo.config.ropeType).toBe('norm');
    expect(smolInfo.config.noRopeLayerInterval).toBe(4);

    // Same weights as llama (with RoPE on layer 3) vs smollm3 (NoPE on layer 3) must diverge at pos > 0
    const llamaBuf = buildMiniTransformerGGUF({
      architecture: 'llama',
      nLayer: 4,
      nEmbd: 32,
      nHead: 4,
      nHeadKv: 2,
      nFf: 64,
      nVocab: 16,
    });
    const smolModel = ReferenceModel.fromBuffer(smolBuf);
    const llamaModel = ReferenceModel.fromBuffer(llamaBuf);
    await smolModel.forwardToken(3, 0);
    await llamaModel.forwardToken(3, 0);
    const smolPos1 = await smolModel.forwardToken(4, 1);
    const llamaPos1 = await llamaModel.forwardToken(4, 1);
    const maxDiff = Math.max(
      ...Array.from(smolPos1.logits, (v, i) => Math.abs(v - llamaPos1.logits[i])),
    );
    expect(maxDiff).toBeGreaterThan(1e-4);

    const unsupportedBuf = buildMiniTransformerGGUF({
      architecture: 'qwen35',
      nLayer: 2,
      nEmbd: 32,
      nHead: 4,
      nHeadKv: 2,
      nFf: 64,
      nVocab: 16,
    });
    expect(() => ReferenceModel.fromBuffer(unsupportedBuf)).toThrow(
      /Unsupported GGUF architecture "qwen35"/,
    );
  });

  it('closes empty <think> block for hybrid-thinking ChatML models (Qwen3/SmolLM3) only', () => {
    const thinkingTok = new Tokenizer({
      'tokenizer.ggml.model': 'gpt2',
      'tokenizer.ggml.tokens': [
        '<|im_start|>',
        '<|im_end|>',
        '<think>',
        '</think>',
        'hi',
      ],
      'tokenizer.ggml.token_type': [3, 3, 3, 3, 1],
      'tokenizer.chat_template':
        '{% if enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}',
    });
    expect(
      thinkingTok.formatChat([{ role: 'user', content: 'hi' }], true),
    ).toBe('<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n');

    const plainChatML = new Tokenizer({
      'tokenizer.ggml.model': 'gpt2',
      'tokenizer.ggml.tokens': ['<|im_start|>', '<|im_end|>', 'hi'],
      'tokenizer.ggml.token_type': [3, 3, 1],
    });
    expect(
      plainChatML.formatChat([{ role: 'user', content: 'hi' }], true),
    ).toBe('<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n');
  });

  it('parses Hugging Face inputs and classifies GGUF quant compatibility', () => {
    expect(parseHuggingFaceInput('unsloth/Qwen3-0.6B-GGUF')).toEqual({
      kind: 'repo',
      repo: 'unsloth/Qwen3-0.6B-GGUF',
    });
    expect(
      parseHuggingFaceInput('https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF'),
    ).toEqual({
      kind: 'repo',
      repo: 'bartowski/Llama-3.2-1B-Instruct-GGUF',
    });
    expect(
      parseHuggingFaceInput(
        'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q8_0.gguf',
      ),
    ).toMatchObject({
      kind: 'direct-url',
      repo: 'Qwen/Qwen3-0.6B-GGUF',
      filename: 'Qwen3-0.6B-Q8_0.gguf',
      url: 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf',
    });
    expect(parseHuggingFaceInput('Qwen3 1.7B')).toEqual({
      kind: 'search',
      query: 'Qwen3 1.7B',
    });

    expect(classifyGGUFQuant('Qwen3-0.6B-Q4_K_M.gguf').supported).toBe(true);
    expect(classifyGGUFQuant('Qwen3-0.6B-Q8_0.gguf').supported).toBe(true);
    expect(classifyGGUFQuant('Llama-3.2-1B-Instruct-Q6_K_L.gguf').supported).toBe(true);
    expect(classifyGGUFQuant('Qwen3-0.6B-UD-Q6_K_XL.gguf').supported).toBe(false);
    expect(classifyGGUFQuant('Qwen3-0.6B-IQ4_XS.gguf').supported).toBe(false);
    expect(classifyGGUFQuant('Qwen3-0.6B-Q3_K_M.gguf').supported).toBe(false);
    expect(classifyGGUFQuant('mmproj-BF16.gguf').supported).toBe(false);
    expect(classifyGGUFQuant('model-00001-of-00002.gguf').supported).toBe(false);

    expect(MODEL_PRESETS.map((p) => p.family)).toEqual([
      'qwen3',
      'llama',
      'qwen3',
      'smollm3',
    ]);
  });

  it('resolves every InfoTip topic in src/ to a complete ELI5 Learn entry', () => {
    const sources = import.meta.glob('../src/**/*.tsx', {
      query: '?raw',
      import: 'default',
      eager: true,
    }) as Record<string, string>;

    const referencedTopics: string[] = [];
    for (const text of Object.values(sources)) {
      for (const m of text.matchAll(/<InfoTip\s+[^>]*topic="([^"]+)"/g)) {
        referencedTopics.push(m[1]);
      }
    }

    expect(referencedTopics.length).toBeGreaterThanOrEqual(40);
    for (const id of referencedTopics) {
      expect(GUIDE_TOPIC_MAP[id], `Missing guide topic "${id}"`).toBeDefined();
    }

    const ids = new Set<string>();
    for (const t of GUIDE_TOPICS) {
      expect(ids.has(t.id), `Duplicate guide topic "${t.id}"`).toBe(false);
      ids.add(t.id);
      expect(t.short.trim().length).toBeGreaterThan(10);
      expect(t.eli5.trim().length).toBeGreaterThan(20);
      expect(t.analogy.trim().length).toBeGreaterThan(10);
      expect(t.tryThis.trim().length).toBeGreaterThan(10);
    }
  });

  it('supports creative handles: logitBias, RoPE time-warp, thought fever, think mode, topAlts & dialMeters', async () => {
    const buf = buildMiniTransformerGGUF({
      architecture: 'qwen2',
      nEmbd: 32,
      nLayer: 4,
      nHead: 4,
      nHeadKv: 2,
      nFf: 64,
      nVocab: 16,
    });
    const model = ReferenceModel.fromBuffer(buf);

    // 1. Word Ban & Magnet (logitBias)
    const tok = new Tokenizer({
      'tokenizer.ggml.model': 'llama',
      'tokenizer.ggml.tokens': [
        '<unk>',
        '<|im_start|>',
        '<|im_end|>',
        '<think>',
        '</think>',
        '\u2581',
        'h',
        'i',
        'g',
        'o',
        '\u2581h',
        '\u2581hi',
        '\u2581g',
        '\u2581go',
      ],
      'tokenizer.ggml.scores': [
        0, 0, 0, 0, 0, -3, -3, -3, -3, -3, -0.5, -0.1, -0.5, -0.1,
      ],
      'tokenizer.ggml.token_type': [3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1],
      'tokenizer.chat_template':
        '{% if enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}',
    });
    const hiId = tok.tokenId('\u2581hi')!;
    const goId = tok.tokenId('\u2581go')!;
    const thinkOpenId = tok.tokenId('<think>')!;
    const thinkCloseId = tok.tokenId('</think>')!;

    const bias = buildWordLogitBias(tok, ['hi'], ['go'], 6.0);
    expect(bias).toBeDefined();
    expect(bias![hiId]).toBe(-100);
    expect(bias![goId]).toBe(6.0);

    const logits = new Float32Array(14);
    logits[hiId] = 5.0;
    logits[goId] = 0.5;
    const sampled = sampleTokenAdvanced(
      logits,
      { temperature: 0, logitBias: bias },
      [],
    );
    expect(sampled.tokenId).toBe(goId);

    // 2. Think Mode toggle & preserveThinkTags decoder
    expect(tok.supportsThinking).toBe(true);
    expect(
      tok.formatChat([{ role: 'user', content: 'hi' }], true, {
        enableThinking: true,
      }),
    ).toBe('<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n');
    const dec = tok.createStreamDecoder(true, true);
    const out =
      dec.push(thinkOpenId) +
      dec.push(hiId) +
      dec.push(thinkCloseId) +
      dec.flush();
    expect(out).toBe('<think> hi</think>');

    // 3. RoPE time-warp & Thought fever diverge cleanly from baseline
    model.resetKV();
    await model.forwardToken(3, 0);
    const base = await model.forwardToken(4, 1);

    model.resetKV();
    await model.forwardToken(3, 0, undefined, { surgery: { ropeScale: 2.5 } });
    const warped = await model.forwardToken(4, 1, undefined, {
      surgery: { ropeScale: 2.5 },
    });
    const warpDiff = Math.max(
      ...Array.from(base.logits, (v, i) => Math.abs(v - warped.logits[i])),
    );
    expect(warpDiff).toBeGreaterThan(1e-4);

    model.resetKV();
    await model.forwardToken(3, 0, undefined, { surgery: { noiseSigma: 0.4 } });
    const noisy = await model.forwardToken(4, 1, undefined, {
      surgery: { noiseSigma: 0.4 },
    });
    const noiseDiff = Math.max(
      ...Array.from(base.logits, (v, i) => Math.abs(v - noisy.logits[i])),
    );
    expect(noiseDiff).toBeGreaterThan(1e-4);

    // 4. Token Multiverse (topAlts) & Mood Stethoscope (dialMeters)
    const probeVecs = Array.from({ length: 4 }, () => {
      const v = new Float32Array(32);
      v[0] = 1;
      return v;
    });
    const probeCh: SteeringChannel = {
      id: 'meter-ch',
      label: 'Meter',
      leftLabel: 'L',
      rightLabel: 'R',
      alpha: 0,
      mode: 'add',
      layerStart: 1,
      layerEnd: 2,
      normPreserve: true,
      vectors: probeVecs,
      separability: [0, 1, 1, 0],
      source: 'builtin',
    };
    const directMeters = computeDialMeters(probeVecs[2], 2, [probeCh]);
    expect(directMeters?.['meter-ch']).toBeCloseTo(1.0, 4);

    let sawAlts = false;
    let sawMeter = false;
    for await (const step of model.generateStream([3, 4], [], {
      maxTokens: 2,
      temperature: 0.7,
      seed: 7,
      captureTopAlts: 5,
      probeChannels: [probeCh],
    })) {
      if (step.topAlts && step.topAlts.length === 5) sawAlts = true;
      if (step.dialMeters && typeof step.dialMeters['meter-ch'] === 'number') {
        sawMeter = true;
      }
    }
    expect(sawAlts).toBe(true);
    expect(sawMeter).toBe(true);
  });
});
