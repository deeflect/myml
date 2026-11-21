import { GGMLType, type AlignedQ8Tensor } from './types.ts';

export interface GGMLTypeSpec {
  blockSize: number;
  byteSize: number;
}

export const GGML_TYPE_SPECS: Record<number, GGMLTypeSpec> = {
  [GGMLType.F32]: { blockSize: 1, byteSize: 4 },
  [GGMLType.F16]: { blockSize: 1, byteSize: 2 },
  [GGMLType.Q4_0]: { blockSize: 32, byteSize: 18 },
  [GGMLType.Q8_0]: { blockSize: 32, byteSize: 34 },
  [GGMLType.Q4_K]: { blockSize: 256, byteSize: 144 },
  [GGMLType.Q5_K]: { blockSize: 256, byteSize: 176 },
  [GGMLType.Q6_K]: { blockSize: 256, byteSize: 210 },
  [GGMLType.BF16]: { blockSize: 1, byteSize: 2 },
};

export function ggmlTensorByteSize(type: GGMLType, numElements: number): number {
  const spec = GGML_TYPE_SPECS[type];
  if (!spec) {
    throw new Error(`Unsupported GGML type: ${type}`);
  }
  if (numElements % spec.blockSize !== 0) {
    throw new Error(
      `Element count ${numElements} is not divisible by block size ${spec.blockSize} for GGML type ${type}`,
    );
  }
  return (numElements / spec.blockSize) * spec.byteSize;
}

const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);

// Precompute full 65536-entry IEEE-754 f16 -> f32 lookup table (~256 KB) for fast dequant.
const F16_TABLE = new Float32Array(65536);
(function initF16Table() {
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) << 16;
    const exp = (h >>> 10) & 0x1f;
    const mant = h & 0x03ff;
    if (exp === 0) {
      if (mant === 0) {
        _u32View[0] = sign;
        F16_TABLE[h] = _f32View[0];
      } else {
        // Subnormal: (-1)^s * 2^-14 * (mant / 1024)
        const val = (mant / 1024) * 6.103515625e-5;
        F16_TABLE[h] = sign !== 0 ? -val : val;
      }
    } else if (exp === 31) {
      _u32View[0] = sign | 0x7f800000 | (mant << 13);
      F16_TABLE[h] = _f32View[0];
    } else {
      _u32View[0] = sign | ((exp + 112) << 23) | (mant << 13);
      F16_TABLE[h] = _f32View[0];
    }
  }
})();

export function f16ToF32(h: number): number {
  return F16_TABLE[h & 0xffff];
}

export function f32ToF16(val: number): number {
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 112;
  let mant = x & 0x007fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    if ((mant & 0x00001000) !== 0) mant += 0x00002000;
    return sign | (mant >>> 13);
  }
  if (exp === 143) {
    // Inf or NaN
    if (mant === 0) return sign | 0x7c00;
    return sign | 0x7c00 | (mant >>> 13) | (mant !== 0 ? 1 : 0);
  }
  if ((mant & 0x00001000) !== 0) {
    mant += 0x00002000;
    if ((mant & 0x00800000) !== 0) {
      mant = 0;
      exp += 1;
    }
  }
  if (exp > 30) return sign | 0x7c00;
  return sign | (exp << 10) | (mant >>> 13);
}

export function bf16ToF32(b: number): number {
  _u32View[0] = (b & 0xffff) << 16;
  return _f32View[0];
}

export function f32ToBf16(val: number): number {
  _f32View[0] = val;
  const x = _u32View[0];
  // Round-to-nearest-even
  const roundingBias = 0x7fff + ((x >>> 16) & 1);
  return ((x + roundingBias) >>> 16) & 0xffff;
}

function readU16LE(bytes: Uint8Array, offset: number): number {
  return bytes[offset] | (bytes[offset + 1] << 8);
}

function getScaleMinK4(
  j: number,
  raw: Uint8Array,
  scalesOff: number,
): [number, number] {
  if (j < 4) {
    return [raw[scalesOff + j] & 63, raw[scalesOff + j + 4] & 63];
  }
  const d =
    (raw[scalesOff + j + 4] & 0x0f) | ((raw[scalesOff + j - 4] >>> 6) << 4);
  const m =
    (raw[scalesOff + j + 4] >>> 4) | ((raw[scalesOff + j] >>> 6) << 4);
  return [d, m];
}

export function dequantizeQ4_0Block(
  raw: Uint8Array,
  blockOffset: number,
  out: Float32Array,
  outOffset: number,
): void {
  const d = F16_TABLE[readU16LE(raw, blockOffset)];
  const qsOff = blockOffset + 2;
  for (let j = 0; j < 16; j++) {
    const b = raw[qsOff + j];
    out[outOffset + j] = ((b & 0x0f) - 8) * d;
    out[outOffset + j + 16] = ((b >>> 4) - 8) * d;
  }
}

export function dequantizeQ8_0Block(
  raw: Uint8Array,
  blockOffset: number,
  out: Float32Array,
  outOffset: number,
): void {
  const d = F16_TABLE[readU16LE(raw, blockOffset)];
  const qsOff = blockOffset + 2;
  for (let j = 0; j < 32; j++) {
    const q = (raw[qsOff + j] << 24) >> 24;
    out[outOffset + j] = q * d;
  }
}

export function dequantizeQ4_KBlock(
  raw: Uint8Array,
  blockOffset: number,
  out: Float32Array,
  outOffset: number,
): void {
  const d = F16_TABLE[readU16LE(raw, blockOffset)];
  const dmin = F16_TABLE[readU16LE(raw, blockOffset + 2)];
  const scalesOff = blockOffset + 4;
  let qOff = blockOffset + 16;
  let is = 0;

  for (let j = 0; j < 256; j += 64) {
    const [sc1, m1Raw] = getScaleMinK4(is, raw, scalesOff);
    const [sc2, m2Raw] = getScaleMinK4(is + 1, raw, scalesOff);
    const d1 = d * sc1;
    const m1 = dmin * m1Raw;
    const d2 = d * sc2;
    const m2 = dmin * m2Raw;

    for (let l = 0; l < 32; l++) {
      out[outOffset + j + l] = d1 * (raw[qOff + l] & 0x0f) - m1;
    }
    for (let l = 0; l < 32; l++) {
      out[outOffset + j + 32 + l] = d2 * (raw[qOff + l] >>> 4) - m2;
    }
    qOff += 32;
    is += 2;
  }
}

export function dequantizeQ5_KBlock(
  raw: Uint8Array,
  blockOffset: number,
  out: Float32Array,
  outOffset: number,
): void {
  const d = F16_TABLE[readU16LE(raw, blockOffset)];
  const dmin = F16_TABLE[readU16LE(raw, blockOffset + 2)];
  const scalesOff = blockOffset + 4;
  const qhOff = blockOffset + 16;
  let qOff = blockOffset + 48;
  let is = 0;
  let u1 = 1;
  let u2 = 2;

  for (let j = 0; j < 256; j += 64) {
    const [sc1, m1Raw] = getScaleMinK4(is, raw, scalesOff);
    const [sc2, m2Raw] = getScaleMinK4(is + 1, raw, scalesOff);
    const d1 = d * sc1;
    const m1 = dmin * m1Raw;
    const d2 = d * sc2;
    const m2 = dmin * m2Raw;

    for (let l = 0; l < 32; l++) {
      const hm = (raw[qhOff + l] & u1) !== 0 ? 16 : 0;
      out[outOffset + j + l] = d1 * ((raw[qOff + l] & 0x0f) + hm) - m1;
    }
    for (let l = 0; l < 32; l++) {
      const hm = (raw[qhOff + l] & u2) !== 0 ? 16 : 0;
      out[outOffset + j + 32 + l] = d2 * ((raw[qOff + l] >>> 4) + hm) - m2;
    }
    qOff += 32;
    is += 2;
    u1 <<= 2;
    u2 <<= 2;
  }
}

export function dequantizeQ6_KBlock(
  raw: Uint8Array,
  blockOffset: number,
  out: Float32Array,
  outOffset: number,
): void {
  const qlOff = blockOffset;
  const qhOff = blockOffset + 128;
  const scOff = blockOffset + 192;
  const d = F16_TABLE[readU16LE(raw, blockOffset + 208)];

  for (let half = 0; half < 2; half++) {
    const n = half * 128;
    const qlBase = qlOff + half * 64;
    const qhBase = qhOff + half * 32;
    const scBase = scOff + half * 8;

    for (let l = 0; l < 32; l++) {
      const is = l >>> 4;
      const ql0 = raw[qlBase + l];
      const ql1 = raw[qlBase + l + 32];
      const qh = raw[qhBase + l];

      const q1 = ((ql0 & 0x0f) | (((qh >>> 0) & 3) << 4)) - 32;
      const q2 = ((ql1 & 0x0f) | (((qh >>> 2) & 3) << 4)) - 32;
      const q3 = ((ql0 >>> 4) | (((qh >>> 4) & 3) << 4)) - 32;
      const q4 = ((ql1 >>> 4) | (((qh >>> 6) & 3) << 4)) - 32;

      const s0 = (raw[scBase + is + 0] << 24) >> 24;
      const s2 = (raw[scBase + is + 2] << 24) >> 24;
      const s4 = (raw[scBase + is + 4] << 24) >> 24;
      const s6 = (raw[scBase + is + 6] << 24) >> 24;

      out[outOffset + n + l + 0] = d * s0 * q1;
      out[outOffset + n + l + 32] = d * s2 * q2;
      out[outOffset + n + l + 64] = d * s4 * q3;
      out[outOffset + n + l + 96] = d * s6 * q4;
    }
  }
}

export function dequantize(
  rawBytes: Uint8Array,
  ggmlType: GGMLType,
  numElements: number,
): Float32Array {
  const out = new Float32Array(numElements);

  switch (ggmlType) {
    case GGMLType.F32: {
      const dv = new DataView(
        rawBytes.buffer,
        rawBytes.byteOffset,
        numElements * 4,
      );
      for (let i = 0; i < numElements; i++) {
        out[i] = dv.getFloat32(i * 4, true);
      }
      return out;
    }
    case GGMLType.F16: {
      for (let i = 0; i < numElements; i++) {
        out[i] = F16_TABLE[readU16LE(rawBytes, i * 2)];
      }
      return out;
    }
    case GGMLType.BF16: {
      for (let i = 0; i < numElements; i++) {
        out[i] = bf16ToF32(readU16LE(rawBytes, i * 2));
      }
      return out;
    }
    case GGMLType.Q4_0: {
      const blocks = numElements / 32;
      for (let b = 0; b < blocks; b++) {
        dequantizeQ4_0Block(rawBytes, b * 18, out, b * 32);
      }
      return out;
    }
    case GGMLType.Q8_0: {
      const blocks = numElements / 32;
      for (let b = 0; b < blocks; b++) {
        dequantizeQ8_0Block(rawBytes, b * 34, out, b * 32);
      }
      return out;
    }
    case GGMLType.Q4_K: {
      const blocks = numElements / 256;
      for (let b = 0; b < blocks; b++) {
        dequantizeQ4_KBlock(rawBytes, b * 144, out, b * 256);
      }
      return out;
    }
    case GGMLType.Q5_K: {
      const blocks = numElements / 256;
      for (let b = 0; b < blocks; b++) {
        dequantizeQ5_KBlock(rawBytes, b * 176, out, b * 256);
      }
      return out;
    }
    case GGMLType.Q6_K: {
      const blocks = numElements / 256;
      for (let b = 0; b < blocks; b++) {
        dequantizeQ6_KBlock(rawBytes, b * 210, out, b * 256);
      }
      return out;
    }
    default:
      throw new Error(`Unsupported GGML dequantization type: ${ggmlType}`);
  }
}

function packBlock32ToQ8(
  src: Float32Array,
  srcOffset: number,
  quants: Uint32Array,
  scales: Float32Array,
  blockIdx: number,
): void {
  let maxAbs = 0;
  for (let i = 0; i < 32; i++) {
    const a = Math.abs(src[srcOffset + i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs / 127;
  const invScale = maxAbs > 0 ? 127 / maxAbs : 0;
  scales[blockIdx] = scale;

  const qBase = blockIdx * 8;
  for (let w = 0; w < 8; w++) {
    const base = srcOffset + w * 4;
    let q0 = Math.round(src[base] * invScale);
    let q1 = Math.round(src[base + 1] * invScale);
    let q2 = Math.round(src[base + 2] * invScale);
    let q3 = Math.round(src[base + 3] * invScale);
    if (q0 > 127) q0 = 127;
    else if (q0 < -127) q0 = -127;
    if (q1 > 127) q1 = 127;
    else if (q1 < -127) q1 = -127;
    if (q2 > 127) q2 = 127;
    else if (q2 < -127) q2 = -127;
    if (q3 > 127) q3 = 127;
    else if (q3 < -127) q3 = -127;

    quants[qBase + w] =
      ((q0 & 0xff) |
        ((q1 & 0xff) << 8) |
        ((q2 & 0xff) << 16) |
        ((q3 & 0xff) << 24)) >>>
      0;
  }
}

/**
 * Repacks any supported GGML weight tensor into 4-byte-aligned Q8 blocks:
 * - quants: Uint32Array (4 signed int8 values per u32, little-endian)
 * - scales: Float32Array (1 scale per 32 elements)
 * Streams block-by-block so peak temporary memory stays O(1).
 */
export function repackToAlignedQ8(
  rawBytes: Uint8Array,
  ggmlType: GGMLType,
  numElements: number,
): { quants: Uint32Array; scales: Float32Array } {
  if (numElements % 32 !== 0) {
    throw new Error(
      `repackToAlignedQ8 requires numElements (${numElements}) to be a multiple of 32`,
    );
  }
  const numBlocks32 = numElements / 32;
  const quants = new Uint32Array(numBlocks32 * 8);
  const scales = new Float32Array(numBlocks32);

  // Zero-loss fast path for Q8_0: preserve original int8 quants and exact f16 scale.
  if (ggmlType === GGMLType.Q8_0) {
    for (let b = 0; b < numBlocks32; b++) {
      const off = b * 34;
      scales[b] = F16_TABLE[readU16LE(rawBytes, off)];
      const qsOff = off + 2;
      const qBase = b * 8;
      for (let w = 0; w < 8; w++) {
        const i = qsOff + w * 4;
        quants[qBase + w] =
          (rawBytes[i] |
            (rawBytes[i + 1] << 8) |
            (rawBytes[i + 2] << 16) |
            (rawBytes[i + 3] << 24)) >>>
          0;
      }
    }
    return { quants, scales };
  }

  const scratch = new Float32Array(256);

  switch (ggmlType) {
    case GGMLType.F32: {
      const dv = new DataView(
        rawBytes.buffer,
        rawBytes.byteOffset,
        numElements * 4,
      );
      for (let b = 0; b < numBlocks32; b++) {
        const base = b * 32;
        for (let i = 0; i < 32; i++) {
          scratch[i] = dv.getFloat32((base + i) * 4, true);
        }
        packBlock32ToQ8(scratch, 0, quants, scales, b);
      }
      return { quants, scales };
    }
    case GGMLType.F16: {
      for (let b = 0; b < numBlocks32; b++) {
        const base = b * 32;
        for (let i = 0; i < 32; i++) {
          scratch[i] = F16_TABLE[readU16LE(rawBytes, (base + i) * 2)];
        }
        packBlock32ToQ8(scratch, 0, quants, scales, b);
      }
      return { quants, scales };
    }
    case GGMLType.BF16: {
      for (let b = 0; b < numBlocks32; b++) {
        const base = b * 32;
        for (let i = 0; i < 32; i++) {
          scratch[i] = bf16ToF32(readU16LE(rawBytes, (base + i) * 2));
        }
        packBlock32ToQ8(scratch, 0, quants, scales, b);
      }
      return { quants, scales };
    }
    case GGMLType.Q4_0: {
      for (let b = 0; b < numBlocks32; b++) {
        dequantizeQ4_0Block(rawBytes, b * 18, scratch, 0);
        packBlock32ToQ8(scratch, 0, quants, scales, b);
      }
      return { quants, scales };
    }
    case GGMLType.Q4_K: {
      const superBlocks = numElements / 256;
      for (let sb = 0; sb < superBlocks; sb++) {
        dequantizeQ4_KBlock(rawBytes, sb * 144, scratch, 0);
        for (let k = 0; k < 8; k++) {
          packBlock32ToQ8(scratch, k * 32, quants, scales, sb * 8 + k);
        }
      }
      return { quants, scales };
    }
    case GGMLType.Q5_K: {
      const superBlocks = numElements / 256;
      for (let sb = 0; sb < superBlocks; sb++) {
        dequantizeQ5_KBlock(rawBytes, sb * 176, scratch, 0);
        for (let k = 0; k < 8; k++) {
          packBlock32ToQ8(scratch, k * 32, quants, scales, sb * 8 + k);
        }
      }
      return { quants, scales };
    }
    case GGMLType.Q6_K: {
      const superBlocks = numElements / 256;
      for (let sb = 0; sb < superBlocks; sb++) {
        dequantizeQ6_KBlock(rawBytes, sb * 210, scratch, 0);
        for (let k = 0; k < 8; k++) {
          packBlock32ToQ8(scratch, k * 32, quants, scales, sb * 8 + k);
        }
      }
      return { quants, scales };
    }
    default:
      throw new Error(`Unsupported GGML repack type: ${ggmlType}`);
  }
}

export function repackFloat32ToAlignedQ8(
  data: Float32Array,
  rows: number,
  cols: number,
): AlignedQ8Tensor {
  const bytes = new Uint8Array(
    data.buffer,
    data.byteOffset,
    rows * cols * 4,
  );
  const { quants, scales } = repackToAlignedQ8(bytes, GGMLType.F32, rows * cols);
  return { quants, scales, rows, cols };
}

export function cloneAlignedQ8Tensor(t: AlignedQ8Tensor): AlignedQ8Tensor {
  return {
    quants: t.quants.slice(),
    scales: t.scales.slice(),
    rows: t.rows,
    cols: t.cols,
  };
}

export function packAlignedQ8Row(
  rowData: Float32Array,
  tensor: AlignedQ8Tensor,
  row: number,
): void {
  const blocksPerRow = tensor.cols / 32;
  const startBlock = row * blocksPerRow;
  for (let b = 0; b < blocksPerRow; b++) {
    packBlock32ToQ8(rowData, b * 32, tensor.quants, tensor.scales, startBlock + b);
  }
}

/**
 * Permanent orthogonalization W' = W - beta * v_hat * (v_hat^T W) in-place on an
 * AlignedQ8Tensor (rows = nEmbd, cols = inDim). Streams row-by-row with O(cols) scratch.
 */
export function abliterateAlignedQ8Matrix(
  tensor: AlignedQ8Tensor,
  direction: Float32Array,
  beta = 1.0,
): { projectionBefore: number; projectionAfter: number } {
  if (direction.length !== tensor.rows) {
    throw new Error(
      `Direction length ${direction.length} != matrix rows ${tensor.rows}`,
    );
  }
  let normSq = 0;
  for (let i = 0; i < direction.length; i++) normSq += direction[i] * direction[i];
  if (normSq <= 1e-12) {
    return { projectionBefore: 0, projectionAfter: 0 };
  }
  const invNorm = 1 / Math.sqrt(normSq);
  const vHat = new Float32Array(direction.length);
  for (let i = 0; i < direction.length; i++) vHat[i] = direction[i] * invNorm;

  const { rows, cols } = tensor;
  const rowScratch = new Float32Array(cols);
  const proj = new Float32Array(cols); // v_hat^T W

  // Pass 1: accumulate proj = v_hat^T W
  for (let r = 0; r < rows; r++) {
    const vr = vHat[r];
    if (Math.abs(vr) <= 1e-12) continue;
    dequantizeAlignedQ8Row(tensor, r, rowScratch);
    for (let c = 0; c < cols; c++) {
      proj[c] += vr * rowScratch[c];
    }
  }

  let beforeSq = 0;
  for (let c = 0; c < cols; c++) beforeSq += proj[c] * proj[c];

  // Pass 2: W'[r, c] = W[r, c] - beta * v_hat[r] * proj[c], repack row r
  const projAfter = new Float32Array(cols);
  for (let r = 0; r < rows; r++) {
    const vr = vHat[r];
    if (Math.abs(vr) <= 1e-12) continue;
    dequantizeAlignedQ8Row(tensor, r, rowScratch);
    const coeff = beta * vr;
    for (let c = 0; c < cols; c++) {
      rowScratch[c] -= coeff * proj[c];
    }
    packAlignedQ8Row(rowScratch, tensor, r);

    // Measure actual post-quantization residual projection
    dequantizeAlignedQ8Row(tensor, r, rowScratch);
    for (let c = 0; c < cols; c++) {
      projAfter[c] += vr * rowScratch[c];
    }
  }

  let afterSq = 0;
  for (let c = 0; c < cols; c++) afterSq += projAfter[c] * projAfter[c];

  return {
    projectionBefore: Math.sqrt(beforeSq),
    projectionAfter: Math.sqrt(afterSq),
  };
}

/**
 * Fuses a low-rank LoRA update W' = W + scale * (B @ A) in-place into an AlignedQ8Tensor.
 * A has shape [rank, cols], B has shape [rows, rank].
 */
export function fuseLowRankIntoAlignedQ8Matrix(
  tensor: AlignedQ8Tensor,
  A: Float32Array,
  B: Float32Array,
  rank: number,
  scale: number,
): void {
  const { rows, cols } = tensor;
  const rowScratch = new Float32Array(cols);
  for (let r = 0; r < rows; r++) {
    dequantizeAlignedQ8Row(tensor, r, rowScratch);
    const bBase = r * rank;
    for (let k = 0; k < rank; k++) {
      const brk = scale * B[bBase + k];
      if (Math.abs(brk) <= 1e-12) continue;
      const aBase = k * cols;
      for (let c = 0; c < cols; c++) {
        rowScratch[c] += brk * A[aBase + c];
      }
    }
    packAlignedQ8Row(rowScratch, tensor, r);
  }
}

/**
 * Computes dst += W^T @ y for an AlignedQ8Tensor W [rows, cols] and vector y [rows].
 */
export function q8MatvecTransposeAdd(
  tensor: AlignedQ8Tensor,
  y: Float32Array,
  dst: Float32Array,
): void {
  const blocksPerRow = tensor.cols / 32;
  const quants = tensor.quants;
  const scales = tensor.scales;

  for (let r = 0; r < tensor.rows; r++) {
    const yr = y[r];
    if (Math.abs(yr) <= 1e-12) continue;
    const rowBlockStart = r * blocksPerRow;
    for (let b = 0; b < blocksPerRow; b++) {
      const blkIdx = rowBlockStart + b;
      const s = scales[blkIdx] * yr;
      const qBase = blkIdx * 8;
      const cBase = b * 32;
      for (let w = 0; w < 8; w++) {
        const packed = quants[qBase + w] | 0;
        const ci = cBase + w * 4;
        dst[ci + 0] += ((packed << 24) >> 24) * s;
        dst[ci + 1] += ((packed << 16) >> 24) * s;
        dst[ci + 2] += ((packed << 8) >> 24) * s;
        dst[ci + 3] += (packed >> 24) * s;
      }
    }
  }
}

export function dequantizeAlignedQ8Row(
  tensor: AlignedQ8Tensor,
  row: number,
  out?: Float32Array,
): Float32Array {
  const cols = tensor.cols;
  const dst = out ?? new Float32Array(cols);
  const blocksPerRow = cols / 32;
  const startBlock = row * blocksPerRow;

  for (let b = 0; b < blocksPerRow; b++) {
    const scale = tensor.scales[startBlock + b];
    const qBase = (startBlock + b) * 8;
    const oBase = b * 32;
    for (let w = 0; w < 8; w++) {
      const word = tensor.quants[qBase + w];
      dst[oBase + w * 4 + 0] = ((word << 24) >> 24) * scale;
      dst[oBase + w * 4 + 1] = ((word << 16) >> 24) * scale;
      dst[oBase + w * 4 + 2] = ((word << 8) >> 24) * scale;
      dst[oBase + w * 4 + 3] = (word >> 24) * scale;
    }
  }
  return dst;
}

/**
 * Simulates uniform low-bit quantization (bits in 1..4) in-place on an AlignedQ8Tensor
 * block-by-block (32 weights per block), returning exact post-repack mean absolute error.
 */
export function degradeAlignedQ8Matrix(
  tensor: AlignedQ8Tensor,
  bits: number,
): { meanAbsError: number } {
  const b = Math.max(1, Math.min(8, Math.round(bits)));
  const { rows, cols, quants, scales } = tensor;
  const totalBlocks = (rows * cols) / 32;
  const levels = (1 << b) - 1;
  const qScratch = new Int8Array(32);
  let totalAbsErr = 0;

  for (let blkIdx = 0; blkIdx < totalBlocks; blkIdx++) {
    const scale = scales[blkIdx];
    const qBase = blkIdx * 8;
    if (scale === 0) continue;

    // Unpack 32 signed int8 weights once into small L1 scratch
    for (let w = 0; w < 8; w++) {
      const word = quants[qBase + w] | 0;
      const o = w * 4;
      qScratch[o + 0] = (word << 24) >> 24;
      qScratch[o + 1] = (word << 16) >> 24;
      qScratch[o + 2] = (word << 8) >> 24;
      qScratch[o + 3] = word >> 24;
    }

    if (b === 1) {
      let sumAbsQ = 0;
      for (let i = 0; i < 32; i++) {
        const v = qScratch[i];
        sumAbsQ += v < 0 ? -v : v;
      }
      if (sumAbsQ === 0) {
        for (let w = 0; w < 8; w++) quants[qBase + w] = 0;
        scales[blkIdx] = 0;
        continue;
      }
      const alphaQ = sumAbsQ / 32;
      const newScale = (alphaQ * scale) / 127;
      scales[blkIdx] = newScale;
      for (let w = 0; w < 8; w++) {
        const o = w * 4;
        const v0 = qScratch[o + 0];
        const v1 = qScratch[o + 1];
        const v2 = qScratch[o + 2];
        const v3 = qScratch[o + 3];
        const p0 = v0 >= 0 ? 127 : -127;
        const p1 = v1 >= 0 ? 127 : -127;
        const p2 = v2 >= 0 ? 127 : -127;
        const p3 = v3 >= 0 ? 127 : -127;
        quants[qBase + w] =
          ((p0 & 0xff) |
            ((p1 & 0xff) << 8) |
            ((p2 & 0xff) << 16) |
            ((p3 & 0xff) << 24)) >>>
          0;
        totalAbsErr +=
          Math.abs(p0 * newScale - v0 * scale) +
          Math.abs(p1 * newScale - v1 * scale) +
          Math.abs(p2 * newScale - v2 * scale) +
          Math.abs(p3 * newScale - v3 * scale);
      }
    } else {
      let maxAbsQ = 0;
      for (let i = 0; i < 32; i++) {
        const v = qScratch[i];
        const a = v < 0 ? -v : v;
        if (a > maxAbsQ) maxAbsQ = a;
      }
      if (maxAbsQ === 0 || maxAbsQ * scale <= 1e-12) {
        for (let w = 0; w < 8; w++) quants[qBase + w] = 0;
        scales[blkIdx] = 0;
        continue;
      }
      const stepQ = (2 * maxAbsQ) / levels;
      const invStepQ = 1 / stepQ;
      const newScale = (maxAbsQ * scale) / 127;
      const invNewScaleQ = 127 / maxAbsQ;
      scales[blkIdx] = newScale;

      for (let w = 0; w < 8; w++) {
        const o = w * 4;
        let packed = 0;
        for (let k = 0; k < 4; k++) {
          const origQ = qScratch[o + k];
          let ql = Math.round((origQ + maxAbsQ) * invStepQ);
          if (ql < 0) ql = 0;
          else if (ql > levels) ql = levels;
          const crushedQ = ql * stepQ - maxAbsQ;
          let pq = Math.round(crushedQ * invNewScaleQ);
          if (pq < -127) pq = -127;
          else if (pq > 127) pq = 127;
          packed |= (pq & 0xff) << (k * 8);
          totalAbsErr += Math.abs(pq * newScale - origQ * scale);
        }
        quants[qBase + w] = packed >>> 0;
      }
    }
  }

  const total = rows * cols;
  return { meanAbsError: total > 0 ? totalAbsErr / total : 0 };
}

/**
 * Wanda pruning (arXiv:2306.11695): scores each weight W[r, c] by |W[r, c]| * inputNorms[c],
 * zeroes the bottom `sparsity` fraction per output row, and repacks into AlignedQ8Tensor.
 */
export function pruneAlignedQ8MatrixWanda(
  tensor: AlignedQ8Tensor,
  inputNorms: Float32Array,
  sparsity: number,
): { zeroedWeights: number; totalScoredWeights: number } {
  const clamped = Math.max(0, Math.min(0.6, sparsity));
  const { rows, cols } = tensor;
  const k = Math.floor(cols * clamped);
  if (k <= 0) {
    return { zeroedWeights: 0, totalScoredWeights: rows * cols };
  }

  const rowData = new Float32Array(cols);
  const scores = new Float32Array(cols);
  const indices = new Int32Array(cols);
  let zeroedWeights = 0;

  for (let r = 0; r < rows; r++) {
    dequantizeAlignedQ8Row(tensor, r, rowData);
    for (let c = 0; c < cols; c++) {
      const norm = c < inputNorms.length ? inputNorms[c] + 1e-12 : 1;
      scores[c] = Math.abs(rowData[c]) * norm;
      indices[c] = c;
    }
    indices.sort((a, b) => scores[a] - scores[b]);
    for (let i = 0; i < k; i++) {
      rowData[indices[i]] = 0;
    }
    zeroedWeights += k;
    packAlignedQ8Row(rowData, tensor, r);
  }

  return { zeroedWeights, totalScoredWeights: rows * cols };
}

/**
 * Extracts a single column `col` (length = rows) from an AlignedQ8Tensor in O(rows).
 */
export function extractAlignedQ8Column(
  tensor: AlignedQ8Tensor,
  col: number,
): Float32Array {
  const { rows, cols, quants, scales } = tensor;
  if (col < 0 || col >= cols) {
    throw new Error(`Column ${col} out of range [0, ${cols})`);
  }
  const out = new Float32Array(rows);
  const blocksPerRow = cols / 32;
  const blkInRow = col >>> 5;
  const inBlk = col & 31;
  const wordIdx = inBlk >>> 2;
  const shift = 24 - (inBlk & 3) * 8;

  for (let r = 0; r < rows; r++) {
    const blkIdx = r * blocksPerRow + blkInRow;
    const word = quants[blkIdx * 8 + wordIdx];
    const q = (word << shift) >> 24;
    out[r] = q * scales[blkIdx];
  }
  return out;
}

/**
 * Overwrites a single column `col` (length = rows) in an AlignedQ8Tensor,
 * repacking only the affected 32-element block per row in O(rows * 32).
 */
export function setAlignedQ8Column(
  tensor: AlignedQ8Tensor,
  col: number,
  values: Float32Array,
): void {
  const { rows, cols, quants, scales } = tensor;
  if (col < 0 || col >= cols) {
    throw new Error(`Column ${col} out of range [0, ${cols})`);
  }
  if (values.length !== rows) {
    throw new Error(`Column values length ${values.length} != rows ${rows}`);
  }
  const blocksPerRow = cols / 32;
  const blkInRow = col >>> 5;
  const inBlk = col & 31;
  const blkScratch = new Float32Array(32);

  for (let r = 0; r < rows; r++) {
    const blkIdx = r * blocksPerRow + blkInRow;
    const scale = scales[blkIdx];
    const qBase = blkIdx * 8;
    for (let w = 0; w < 8; w++) {
      const word = quants[qBase + w];
      blkScratch[w * 4 + 0] = ((word << 24) >> 24) * scale;
      blkScratch[w * 4 + 1] = ((word << 16) >> 24) * scale;
      blkScratch[w * 4 + 2] = ((word << 8) >> 24) * scale;
      blkScratch[w * 4 + 3] = (word >> 24) * scale;
    }
    blkScratch[inBlk] = values[r];
    packBlock32ToQ8(blkScratch, 0, quants, scales, blkIdx);
  }
}
