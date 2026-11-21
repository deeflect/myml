import {
  abliterateAlignedQ8Matrix,
  cloneAlignedQ8Tensor,
  degradeAlignedQ8Matrix,
  dequantize,
  dequantizeAlignedQ8Row,
  extractAlignedQ8Column,
  fuseLowRankIntoAlignedQ8Matrix,
  pruneAlignedQ8MatrixWanda,
  repackToAlignedQ8,
  setAlignedQ8Column,
} from './dequant.ts';
import {
  isSupportedArchitecture,
  loadGGUFBuffer,
  SUPPORTED_ARCHITECTURES,
} from './gguf.ts';
import { computeEntropyMetrics, sampleTokenAdvanced } from './sampler.ts';
import { Tokenizer } from './tokenizer.ts';
import type {
  AlignedQ8Tensor,
  DLAEntry,
  ForwardOptions,
  ForwardResult,
  GenerationOptions,
  GenerationStep,
  LayerTelemetry,
  LoadedGGUF,
  LogitLensLayer,
  LogitLensToken,
  LoRAAdapter,
  ModelConfig,
  RopeType,
  SteeringChannel,
  SteeringModelLike,
  SurgeryConfig,
  WandaPruneOptions,
  WandaPruneResult,
  WeightAbliterationOptions,
  WeightAbliterationResult,
  WeightDegradeOptions,
  WeightDegradeResult,
} from './types.ts';

// ---------------------------------------------------------------------------
// Standalone CPU math primitives (exact mirror of WGSL kernels)
// ---------------------------------------------------------------------------

export function rmsnormCPU(
  x: Float32Array,
  weight: Float32Array,
  eps: number,
  out?: Float32Array,
  headDim = x.length,
  numHeads = 1,
): Float32Array {
  const dst = out ?? new Float32Array(x.length);
  for (let h = 0; h < numHeads; h++) {
    const base = h * headDim;
    let sumSq = 0;
    for (let i = 0; i < headDim; i++) {
      const v = x[base + i];
      sumSq += v * v;
    }
    const invRms = 1 / Math.sqrt(sumSq / headDim + eps);
    for (let i = 0; i < headDim; i++) {
      dst[base + i] = x[base + i] * invRms * weight[i];
    }
  }
  return dst;
}

export function q8MatvecCPU(
  w: AlignedQ8Tensor,
  x: Float32Array,
  bias?: Float32Array | null,
  out?: Float32Array,
): Float32Array {
  const dst = out ?? new Float32Array(w.rows);
  const blocksPerRow = w.cols / 32;
  const quants = w.quants;
  const scales = w.scales;

  for (let r = 0; r < w.rows; r++) {
    const rowBlockStart = r * blocksPerRow;
    let acc = 0;
    for (let b = 0; b < blocksPerRow; b++) {
      const blkIdx = rowBlockStart + b;
      const scale = scales[blkIdx];
      const qBase = blkIdx * 8;
      const xBase = b * 32;
      let blkDot = 0;
      for (let wi = 0; wi < 8; wi++) {
        const packed = quants[qBase + wi] | 0;
        const q0 = (packed << 24) >> 24;
        const q1 = (packed << 16) >> 24;
        const q2 = (packed << 8) >> 24;
        const q3 = packed >> 24;
        const xi = xBase + wi * 4;
        blkDot +=
          q0 * x[xi] +
          q1 * x[xi + 1] +
          q2 * x[xi + 2] +
          q3 * x[xi + 3];
      }
      acc += blkDot * scale;
    }
    dst[r] = bias ? acc + bias[r] : acc;
  }
  return dst;
}

export function ropeCPU(
  vec: Float32Array,
  nHead: number,
  headDim: number,
  pos: number,
  freqBase: number,
  ropeType: RopeType,
  posScale = 1.0,
): void {
  const halfDim = headDim >>> 1;
  const scaledPos = pos * posScale;
  for (let h = 0; h < nHead; h++) {
    const base = h * headDim;
    for (let i = 0; i < halfDim; i++) {
      const freq = 1 / Math.pow(freqBase, (2 * i) / headDim);
      const angle = scaledPos * freq;
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      const i0 = ropeType === 'norm' ? base + 2 * i : base + i;
      const i1 = ropeType === 'norm' ? i0 + 1 : base + i + halfDim;
      const x0 = vec[i0];
      const x1 = vec[i1];
      vec[i0] = x0 * c - x1 * s;
      vec[i1] = x0 * s + x1 * c;
    }
  }
}

export function attentionGqaCPU(
  q: Float32Array,
  kCache: Float32Array,
  vCache: Float32Array,
  layerKvOffset: number,
  seqLen: number,
  nHead: number,
  nHeadKv: number,
  headDim: number,
  out?: Float32Array,
  mutedHeads?: ReadonlySet<number>,
): Float32Array {
  const dst = out ?? new Float32Array(nHead * headDim);
  const kvGroup = Math.floor(nHead / nHeadKv);
  const kvDim = nHeadKv * headDim;
  const invSqrtD = 1 / Math.sqrt(headDim);
  const scores = new Float32Array(seqLen);

  for (let qh = 0; qh < nHead; qh++) {
    const qBase = qh * headDim;
    if (mutedHeads?.has(qh)) {
      dst.fill(0, qBase, qBase + headDim);
      continue;
    }

    const kvh = Math.floor(qh / kvGroup);

    let maxScore = -Infinity;
    for (let t = 0; t < seqLen; t++) {
      const kBase = layerKvOffset + t * kvDim + kvh * headDim;
      let dot = 0;
      for (let d = 0; d < headDim; d++) {
        dot += q[qBase + d] * kCache[kBase + d];
      }
      const s = dot * invSqrtD;
      scores[t] = s;
      if (s > maxScore) maxScore = s;
    }

    let sumExp = 0;
    for (let t = 0; t < seqLen; t++) {
      const e = Math.exp(scores[t] - maxScore);
      scores[t] = e;
      sumExp += e;
    }
    const invSum = 1 / Math.max(sumExp, 1e-12);

    for (let d = 0; d < headDim; d++) {
      let acc = 0;
      for (let t = 0; t < seqLen; t++) {
        const vIdx = layerKvOffset + t * kvDim + kvh * headDim + d;
        acc += scores[t] * invSum * vCache[vIdx];
      }
      dst[qBase + d] = acc;
    }
  }
  return dst;
}

export interface LayerScheduleEntry {
  layer: number;
  pass: number;
}

export function buildLayerSchedule(
  nLayer: number,
  surgery?: SurgeryConfig,
): LayerScheduleEntry[] {
  const loop = surgery?.layerLoop;
  if (!loop || loop.repeats <= 0 || nLayer === 0) {
    return Array.from({ length: nLayer }, (_, layer) => ({ layer, pass: 0 }));
  }
  const start = Math.max(0, Math.min(Math.floor(loop.start), nLayer - 1));
  const end = Math.max(start, Math.min(Math.floor(loop.end), nLayer - 1));
  const repeats = Math.max(0, Math.floor(loop.repeats));

  const schedule: LayerScheduleEntry[] = [];
  for (let l = 0; l < start; l++) schedule.push({ layer: l, pass: 0 });
  for (let p = 0; p <= repeats; p++) {
    for (let l = start; l <= end; l++) schedule.push({ layer: l, pass: p });
  }
  for (let l = end + 1; l < nLayer; l++) schedule.push({ layer: l, pass: 0 });
  return schedule;
}

export function isLayerBypassed(
  surgery: SurgeryConfig | undefined,
  layer: number,
): boolean {
  const bp = surgery?.bypassedLayers;
  if (!bp) return false;
  return bp instanceof Set ? bp.has(layer) : bp.includes(layer);
}

export function getMutedHeadSet(
  surgery: SurgeryConfig | undefined,
  layer: number,
): Set<number> | undefined {
  const list = surgery?.mutedHeads?.[layer];
  return list && list.length > 0 ? new Set(list) : undefined;
}

export function encodeMutedHeadMasks(
  surgery: SurgeryConfig | undefined,
  layer: number,
): [number, number] {
  const list = surgery?.mutedHeads?.[layer];
  if (!list || list.length === 0) return [0, 0];
  let lo = 0;
  let hi = 0;
  for (const h of list) {
    if (h >= 0 && h < 32) lo = (lo | (1 << h)) >>> 0;
    else if (h >= 32 && h < 64) hi = (hi | (1 << (h - 32))) >>> 0;
  }
  return [lo, hi];
}

export function computeHeadEnergies(
  attnOut: Float32Array,
  nHead: number,
  headDim: number,
): number[] {
  const energies = new Array<number>(nHead);
  for (let h = 0; h < nHead; h++) {
    const base = h * headDim;
    let sumSq = 0;
    for (let d = 0; d < headDim; d++) {
      const v = attnOut[base + d];
      sumSq += v * v;
    }
    energies[h] = Math.sqrt(sumSq);
  }
  return energies;
}

export function countTotalModelParameters(
  weights: ModelWeightsRepacked,
): number {
  let total = weights.tokenEmbd.rows * weights.tokenEmbd.cols;
  total += weights.outputNorm.length;
  if (weights.outputWeight !== weights.tokenEmbd) {
    total += weights.outputWeight.rows * weights.outputWeight.cols;
  }
  for (const l of weights.layers) {
    total += l.attnNorm.length + l.ffnNorm.length;
    total += l.attnQ.rows * l.attnQ.cols;
    total += l.attnK.rows * l.attnK.cols;
    total += l.attnV.rows * l.attnV.cols;
    total += l.attnOutput.rows * l.attnOutput.cols;
    total += l.ffnGate.rows * l.ffnGate.cols;
    total += l.ffnUp.rows * l.ffnUp.cols;
    total += l.ffnDown.rows * l.ffnDown.cols;
    if (l.attnQBias) total += l.attnQBias.length;
    if (l.attnKBias) total += l.attnKBias.length;
    if (l.attnVBias) total += l.attnVBias.length;
    if (l.attnQNorm) total += l.attnQNorm.length;
    if (l.attnKNorm) total += l.attnKNorm.length;
  }
  return total;
}

export function swigluCPU(
  gate: Float32Array,
  up: Float32Array,
  out?: Float32Array,
): Float32Array {
  const dst = out ?? new Float32Array(gate.length);
  for (let i = 0; i < gate.length; i++) {
    const g = gate[i];
    dst[i] = (g / (1 + Math.exp(-g))) * up[i];
  }
  return dst;
}

export function residualAddCPU(dst: Float32Array, addend: Float32Array): void {
  for (let i = 0; i < dst.length; i++) {
    dst[i] += addend[i];
  }
}

export function steerResidualCPU(
  h: Float32Array,
  v: Float32Array,
  alpha: number,
  mode: 'add' | 'abliterate',
  normPreserve: boolean,
): void {
  const n = h.length;
  let hNormSq = 0;
  let vNormSq = 0;
  let dotHV = 0;
  for (let i = 0; i < n; i++) {
    hNormSq += h[i] * h[i];
    vNormSq += v[i] * v[i];
    dotHV += h[i] * v[i];
  }

  const projCoeff = vNormSq > 1e-12 ? dotHV / vNormSq : 0;
  let newNormSq = 0;
  for (let i = 0; i < n; i++) {
    const nh =
      mode === 'add' ? h[i] + alpha * v[i] : h[i] - alpha * projCoeff * v[i];
    h[i] = nh;
    newNormSq += nh * nh;
  }

  if (normPreserve && newNormSq > 1e-12 && hNormSq > 1e-12) {
    const scale = Math.sqrt(hNormSq / newNormSq);
    for (let i = 0; i < n; i++) {
      h[i] *= scale;
    }
  }
}

export function l2Norm(v: Float32Array): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na * nb);
  return denom > 1e-12 ? dot / denom : 0;
}

export function shouldApplyChannelAtLayer(
  h: Float32Array,
  ch: SteeringChannel,
  layer: number,
): boolean {
  if (
    layer < ch.layerStart ||
    layer > ch.layerEnd ||
    Math.abs(ch.alpha) <= 1e-7 ||
    !ch.vectors[layer]
  ) {
    return false;
  }
  const condVec = ch.conditionVectors?.[layer];
  if (condVec && ch.conditionThreshold !== undefined) {
    return cosineSimilarity(h, condVec) >= ch.conditionThreshold;
  }
  return true;
}

export function computeDLAFromDeltas(
  attnDeltas: Array<Float32Array | null>,
  mlpDeltas: Array<Float32Array | null>,
  finalHidden: Float32Array,
  outputNorm: Float32Array,
  outputWeight: AlignedQ8Tensor,
  tokenId: number,
  rmsNormEps: number,
): DLAEntry[] {
  const nEmbd = finalHidden.length;
  let sumSq = 0;
  for (let i = 0; i < nEmbd; i++) sumSq += finalHidden[i] * finalHidden[i];
  const invRms = 1 / Math.sqrt(sumSq / nEmbd + rmsNormEps);

  const wOutRow = dequantizeAlignedQ8Row(outputWeight, tokenId);
  const effUnembed = new Float32Array(nEmbd);
  for (let i = 0; i < nEmbd; i++) {
    effUnembed[i] = invRms * outputNorm[i] * wOutRow[i];
  }

  const nLayer = attnDeltas.length;
  const entries: DLAEntry[] = new Array(nLayer);
  for (let l = 0; l < nLayer; l++) {
    const ad = attnDeltas[l];
    const md = mlpDeltas[l];
    let attnContribution = 0;
    let mlpContribution = 0;
    if (ad) {
      for (let i = 0; i < nEmbd; i++) attnContribution += effUnembed[i] * ad[i];
    }
    if (md) {
      for (let i = 0; i < nEmbd; i++) mlpContribution += effUnembed[i] * md[i];
    }
    entries[l] = {
      layer: l,
      attnContribution,
      mlpContribution,
      total: attnContribution + mlpContribution,
    };
  }
  return entries;
}

export function computeDialMeters(
  h: Float32Array,
  layer: number,
  channels?: SteeringChannel[],
): Record<string, number> | undefined {
  if (!channels || channels.length === 0) return undefined;
  const out: Record<string, number> = {};
  for (const ch of channels) {
    const vec = ch.vectors[layer] ?? ch.vectors[Math.floor(ch.vectors.length / 2)];
    if (vec && vec.length === h.length) {
      out[ch.id] = cosineSimilarity(h, vec);
    }
  }
  return Object.keys(out).length > 0 ? out : undefined;
}

export function makeGaussianNoiseVector(
  dim: number,
  seed: number,
): Float32Array {
  const rng = createRng(seed);
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i += 2) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    out[i] = r * Math.cos(theta);
    if (i + 1 < dim) out[i + 1] = r * Math.sin(theta);
  }
  return out;
}

export function computeSteeringAlignment(
  h: Float32Array,
  layer: number,
  channels?: SteeringChannel[],
): number {
  if (!channels || channels.length === 0) return 0;
  const combined = new Float32Array(h.length);
  let hasAny = false;
  for (const ch of channels) {
    if (shouldApplyChannelAtLayer(h, ch, layer)) {
      const vec = ch.vectors[layer];
      const sign = ch.mode === 'abliterate' ? -Math.sign(ch.alpha) : Math.sign(ch.alpha);
      for (let i = 0; i < h.length; i++) {
        combined[i] += sign * Math.abs(ch.alpha) * vec[i];
      }
      hasAny = true;
    }
  }
  return hasAny ? cosineSimilarity(h, combined) : 0;
}

export function topKTokensFromLogits(
  logits: Float32Array,
  k: number,
  tokenizer: Pick<Tokenizer, 'decodeTokenDisplay'>,
): LogitLensToken[] {
  const n = logits.length;
  const topK = Math.min(k, n);
  let maxLogit = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }
  let sumExp = 0;
  for (let i = 0; i < n; i++) {
    sumExp += Math.exp(logits[i] - maxLogit);
  }

  // Keep a small sorted array of topK indices without sorting entire vocab.
  const bestIds: number[] = [];
  const bestVals: number[] = [];
  for (let i = 0; i < n; i++) {
    const val = logits[i];
    if (bestIds.length < topK || val > bestVals[bestVals.length - 1]) {
      let pos = bestVals.length;
      while (pos > 0 && val > bestVals[pos - 1]) pos--;
      bestIds.splice(pos, 0, i);
      bestVals.splice(pos, 0, val);
      if (bestIds.length > topK) {
        bestIds.pop();
        bestVals.pop();
      }
    }
  }

  return bestIds.map((id, idx) => ({
    id,
    text: tokenizer.decodeTokenDisplay(id),
    prob: Math.exp(bestVals[idx] - maxLogit) / sumExp,
  }));
}

export function createRng(seed?: number): () => number {
  if (seed === undefined) return Math.random;
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function sampleToken(
  logits: Float32Array,
  options: {
    temperature?: number;
    topK?: number;
    topP?: number;
    rng?: () => number;
  } = {},
): { tokenId: number; logprob: number } {
  const n = logits.length;
  const temperature = options.temperature ?? 0.7;

  if (temperature <= 0) {
    let bestId = 0;
    let bestVal = logits[0];
    let maxVal = logits[0];
    for (let i = 1; i < n; i++) {
      if (logits[i] > bestVal) {
        bestVal = logits[i];
        bestId = i;
      }
      if (logits[i] > maxVal) maxVal = logits[i];
    }
    let sumExp = 0;
    for (let i = 0; i < n; i++) sumExp += Math.exp(logits[i] - maxVal);
    const logprob = bestVal - maxVal - Math.log(sumExp);
    return { tokenId: bestId, logprob };
  }

  const invTemp = 1 / temperature;
  const topK = options.topK && options.topK > 0 ? Math.min(options.topK, n) : n;
  const topP = options.topP ?? 0.95;

  // Find candidate indices (topK if constrained, else all).
  const indices: number[] = [];
  const scaled: number[] = [];
  if (topK < n) {
    for (let i = 0; i < n; i++) {
      const v = logits[i] * invTemp;
      if (indices.length < topK || v > scaled[scaled.length - 1]) {
        let pos = scaled.length;
        while (pos > 0 && v > scaled[pos - 1]) pos--;
        indices.splice(pos, 0, i);
        scaled.splice(pos, 0, v);
        if (indices.length > topK) {
          indices.pop();
          scaled.pop();
        }
      }
    }
  } else {
    const pairs = Array.from({ length: n }, (_, i) => i);
    pairs.sort((a, b) => logits[b] - logits[a]);
    for (let i = 0; i < n; i++) {
      indices.push(pairs[i]);
      scaled.push(logits[pairs[i]] * invTemp);
    }
  }

  const maxScaled = scaled[0];
  let sumExp = 0;
  const probs = new Float32Array(indices.length);
  for (let i = 0; i < indices.length; i++) {
    const e = Math.exp(scaled[i] - maxScaled);
    probs[i] = e;
    sumExp += e;
  }

  let cutoff = indices.length;
  let cumProb = 0;
  for (let i = 0; i < indices.length; i++) {
    probs[i] /= sumExp;
    cumProb += probs[i];
    if (cumProb >= topP && i > 0) {
      cutoff = i + 1;
      break;
    }
  }

  let normSum = 0;
  for (let i = 0; i < cutoff; i++) normSum += probs[i];
  const r = (options.rng ?? Math.random)() * normSum;
  let acc = 0;
  for (let i = 0; i < cutoff; i++) {
    acc += probs[i];
    if (r <= acc || i === cutoff - 1) {
      const p = probs[i] / normSum;
      return { tokenId: indices[i], logprob: Math.log(Math.max(p, 1e-12)) };
    }
  }
  return { tokenId: indices[0], logprob: 0 };
}

// ---------------------------------------------------------------------------
// Shared weight loader (repacks any GGUF quant into AlignedQ8 + f32 norms/biases)
// ---------------------------------------------------------------------------

export interface LayerWeightsCPU {
  attnNorm: Float32Array;
  attnQ: AlignedQ8Tensor;
  attnK: AlignedQ8Tensor;
  attnV: AlignedQ8Tensor;
  attnOutput: AlignedQ8Tensor;
  attnQBias?: Float32Array;
  attnKBias?: Float32Array;
  attnVBias?: Float32Array;
  attnQNorm?: Float32Array;
  attnKNorm?: Float32Array;
  ffnNorm: Float32Array;
  ffnGate: AlignedQ8Tensor;
  ffnUp: AlignedQ8Tensor;
  ffnDown: AlignedQ8Tensor;
}

export interface ModelWeightsRepacked {
  tokenEmbd: AlignedQ8Tensor;
  outputNorm: Float32Array;
  outputWeight: AlignedQ8Tensor;
  layers: LayerWeightsCPU[];
}

export function loadRepackedWeights(
  gguf: LoadedGGUF,
  onProgress?: (loaded: number, total: number) => void,
): ModelWeightsRepacked {
  const { info } = gguf;
  const cfg = info.config;

  if (!isSupportedArchitecture(cfg.architecture)) {
    throw new Error(
      `Unsupported GGUF architecture "${cfg.architecture}". MyML supports dense ${SUPPORTED_ARCHITECTURES.join(', ')} models.`,
    );
  }

  const loadQ8 = (
    name: string,
    expectedRows: number,
    expectedCols: number,
  ): AlignedQ8Tensor => {
    const tInfo = info.tensorMap[name];
    const raw = gguf.getTensorBytes(name);
    if (!tInfo || !raw) {
      throw new Error(`Missing required weight tensor: ${name}`);
    }
    const { quants, scales } = repackToAlignedQ8(
      raw,
      tInfo.type,
      tInfo.numElements,
    );
    return { quants, scales, rows: expectedRows, cols: expectedCols };
  };

  const loadF32 = (name: string): Float32Array => {
    const tInfo = info.tensorMap[name];
    const raw = gguf.getTensorBytes(name);
    if (!tInfo || !raw) {
      throw new Error(`Missing required f32 tensor: ${name}`);
    }
    return dequantize(raw, tInfo.type, tInfo.numElements);
  };

  const loadOptionalF32 = (name: string): Float32Array | undefined => {
    const tInfo = info.tensorMap[name];
    const raw = gguf.getTensorBytes(name);
    if (!tInfo || !raw) return undefined;
    return dequantize(raw, tInfo.type, tInfo.numElements);
  };

  const totalSteps = cfg.nLayer + 2;
  let doneSteps = 0;

  const tokenEmbd = loadQ8('token_embd.weight', cfg.nVocab, cfg.nEmbd);
  doneSteps++;
  onProgress?.(doneSteps, totalSteps);

  const outputNorm = loadF32('output_norm.weight');
  const outputWeight = cfg.tieWordEmbeddings
    ? tokenEmbd
    : loadQ8('output.weight', cfg.nVocab, cfg.nEmbd);
  doneSteps++;
  onProgress?.(doneSteps, totalSteps);

  const qDim = cfg.nHead * cfg.headDim;
  const kvDim = cfg.nHeadKv * cfg.headDim;
  const layers: LayerWeightsCPU[] = new Array(cfg.nLayer);

  for (let l = 0; l < cfg.nLayer; l++) {
    const p = `blk.${l}`;
    layers[l] = {
      attnNorm: loadF32(`${p}.attn_norm.weight`),
      attnQ: loadQ8(`${p}.attn_q.weight`, qDim, cfg.nEmbd),
      attnK: loadQ8(`${p}.attn_k.weight`, kvDim, cfg.nEmbd),
      attnV: loadQ8(`${p}.attn_v.weight`, kvDim, cfg.nEmbd),
      attnOutput: loadQ8(`${p}.attn_output.weight`, cfg.nEmbd, qDim),
      attnQBias: loadOptionalF32(`${p}.attn_q.bias`),
      attnKBias: loadOptionalF32(`${p}.attn_k.bias`),
      attnVBias: loadOptionalF32(`${p}.attn_v.bias`),
      attnQNorm: loadOptionalF32(`${p}.attn_q_norm.weight`),
      attnKNorm: loadOptionalF32(`${p}.attn_k_norm.weight`),
      ffnNorm: loadF32(`${p}.ffn_norm.weight`),
      ffnGate: loadQ8(`${p}.ffn_gate.weight`, cfg.nFf, cfg.nEmbd),
      ffnUp: loadQ8(`${p}.ffn_up.weight`, cfg.nFf, cfg.nEmbd),
      ffnDown: loadQ8(`${p}.ffn_down.weight`, cfg.nEmbd, cfg.nFf),
    };
    doneSteps++;
    onProgress?.(doneSteps, totalSteps);
  }

  return { tokenEmbd, outputNorm, outputWeight, layers };
}

// ---------------------------------------------------------------------------
// ReferenceModel: pure-TS CPU transformer + steering + logit lens
// ---------------------------------------------------------------------------

export class ReferenceModel implements SteeringModelLike {
  public readonly config: ModelConfig;
  public readonly tokenizer: Tokenizer;
  public readonly maxSeqLen: number;

  private readonly weights: ModelWeightsRepacked;
  private readonly weightBackups = new Map<string, AlignedQ8Tensor>();
  private readonly totalModelParams: number;
  private outputWeightDetached = false;
  private readonly kCache: Float32Array;
  private readonly vCache: Float32Array;
  private readonly kvLayerStride: number;

  // Reusable activation buffers
  private readonly x: Float32Array;
  private readonly xNorm: Float32Array;
  private readonly q: Float32Array;
  private readonly k: Float32Array;
  private readonly v: Float32Array;
  private readonly attnOut: Float32Array;
  private readonly attnProj: Float32Array;
  private readonly gate: Float32Array;
  private readonly up: Float32Array;
  private readonly ffnMid: Float32Array;
  private readonly ffnOut: Float32Array;
  private readonly lensNorm: Float32Array;
  private readonly lensLogits: Float32Array;

  constructor(
    gguf: LoadedGGUF,
    options?: {
      maxSeqLen?: number;
      onProgress?: (loaded: number, total: number) => void;
    },
  ) {
    this.config = gguf.info.config;
    this.tokenizer = new Tokenizer(gguf.info.metadata);
    this.maxSeqLen = Math.min(
      options?.maxSeqLen ?? 2048,
      this.config.contextLength,
    );
    this.weights = loadRepackedWeights(gguf, options?.onProgress);
    this.totalModelParams = countTotalModelParameters(this.weights);

    const cfg = this.config;
    const qDim = cfg.nHead * cfg.headDim;
    const kvDim = cfg.nHeadKv * cfg.headDim;
    this.kvLayerStride = this.maxSeqLen * kvDim;
    this.kCache = new Float32Array(cfg.nLayer * this.kvLayerStride);
    this.vCache = new Float32Array(cfg.nLayer * this.kvLayerStride);

    this.x = new Float32Array(cfg.nEmbd);
    this.xNorm = new Float32Array(cfg.nEmbd);
    this.q = new Float32Array(qDim);
    this.k = new Float32Array(kvDim);
    this.v = new Float32Array(kvDim);
    this.attnOut = new Float32Array(qDim);
    this.attnProj = new Float32Array(cfg.nEmbd);
    this.gate = new Float32Array(cfg.nFf);
    this.up = new Float32Array(cfg.nFf);
    this.ffnMid = new Float32Array(cfg.nFf);
    this.ffnOut = new Float32Array(cfg.nEmbd);
    this.lensNorm = new Float32Array(cfg.nEmbd);
    this.lensLogits = new Float32Array(cfg.nVocab);
  }

  static fromBuffer(
    buffer: ArrayBuffer,
    options?: {
      maxSeqLen?: number;
      onProgress?: (loaded: number, total: number) => void;
    },
  ): ReferenceModel {
    return new ReferenceModel(loadGGUFBuffer(buffer), options);
  }

  resetKV(): void {
    this.kCache.fill(0);
    this.vCache.fill(0);
  }

  private backupMatrix(key: string, tensor: AlignedQ8Tensor): void {
    if (!this.weightBackups.has(key)) {
      this.weightBackups.set(key, cloneAlignedQ8Tensor(tensor));
    }
  }

  abliterateLayerWeights(
    vectors: Float32Array[],
    options: WeightAbliterationOptions = {},
  ): WeightAbliterationResult {
    const beta = options.beta ?? 1.0;
    const targets = options.targets ?? ['attn_output', 'ffn_down'];
    const start = Math.max(0, options.layerStart ?? 0);
    const end = Math.min(
      this.config.nLayer - 1,
      options.layerEnd ?? this.config.nLayer - 1,
    );

    const layersModified: number[] = [];
    let matricesModified = 0;
    let mutatedElements = 0;
    let maxProjectionBefore = 0;
    let maxProjectionAfter = 0;

    for (let l = start; l <= end; l++) {
      const vec = vectors[l];
      if (!vec || l2Norm(vec) <= 1e-12) continue;
      const layer = this.weights.layers[l];
      let touched = false;

      if (targets.includes('attn_output')) {
        this.backupMatrix(`blk.${l}.attn_output`, layer.attnOutput);
        const res = abliterateAlignedQ8Matrix(layer.attnOutput, vec, beta);
        maxProjectionBefore = Math.max(maxProjectionBefore, res.projectionBefore);
        maxProjectionAfter = Math.max(maxProjectionAfter, res.projectionAfter);
        mutatedElements += layer.attnOutput.rows * layer.attnOutput.cols;
        matricesModified++;
        touched = true;
      }

      if (targets.includes('ffn_down')) {
        this.backupMatrix(`blk.${l}.ffn_down`, layer.ffnDown);
        const res = abliterateAlignedQ8Matrix(layer.ffnDown, vec, beta);
        maxProjectionBefore = Math.max(maxProjectionBefore, res.projectionBefore);
        maxProjectionAfter = Math.max(maxProjectionAfter, res.projectionAfter);
        mutatedElements += layer.ffnDown.rows * layer.ffnDown.cols;
        matricesModified++;
        touched = true;
      }

      if (touched) layersModified.push(l);
    }

    return {
      layersModified,
      matricesModified,
      mutatedWeightFraction:
        this.totalModelParams > 0 ? mutatedElements / this.totalModelParams : 0,
      maxProjectionBefore,
      maxProjectionAfter,
    };
  }

  fuseLoRA(adapter: LoRAAdapter): { matricesFused: number } {
    let matricesFused = 0;
    for (const layer of adapter.layers) {
      const scale = layer.alpha / layer.rank;
      if (layer.target === 'ffn_down' && layer.layer !== undefined) {
        const target = this.weights.layers[layer.layer]?.ffnDown;
        if (!target) continue;
        this.backupMatrix(`blk.${layer.layer}.ffn_down`, target);
        fuseLowRankIntoAlignedQ8Matrix(
          target,
          layer.A,
          layer.B,
          layer.rank,
          scale,
        );
        matricesFused++;
      } else if (layer.target === 'lm_head') {
        if (this.weights.outputWeight === this.weights.tokenEmbd) {
          this.weights.outputWeight = cloneAlignedQ8Tensor(
            this.weights.tokenEmbd,
          );
          this.outputWeightDetached = true;
        }
        this.backupMatrix('output.weight', this.weights.outputWeight);
        fuseLowRankIntoAlignedQ8Matrix(
          this.weights.outputWeight,
          layer.A,
          layer.B,
          layer.rank,
          scale,
        );
        matricesFused++;
      }
    }
    return { matricesFused };
  }

  private getLayerMatrixByKey(
    layerIdx: number,
    name: string,
  ): AlignedQ8Tensor | null {
    const lw = this.weights.layers[layerIdx];
    if (!lw) return null;
    switch (name) {
      case 'attn_q':
        return lw.attnQ;
      case 'attn_k':
        return lw.attnK;
      case 'attn_v':
        return lw.attnV;
      case 'attn_output':
        return lw.attnOutput;
      case 'ffn_gate':
        return lw.ffnGate;
      case 'ffn_up':
        return lw.ffnUp;
      case 'ffn_down':
        return lw.ffnDown;
      default:
        return null;
    }
  }

  private restoreMatrixFromBackup(key: string, tensor: AlignedQ8Tensor): void {
    const orig = this.weightBackups.get(key);
    if (orig) {
      tensor.quants.set(orig.quants);
      tensor.scales.set(orig.scales);
    }
  }

  degradeLayerWeights(
    bits: number,
    options: WeightDegradeOptions = {},
  ): WeightDegradeResult {
    const clampedBits = Math.max(1, Math.min(4, Math.round(bits)));
    const start = Math.max(0, options.layerStart ?? 0);
    const end = Math.min(
      this.config.nLayer - 1,
      options.layerEnd ?? this.config.nLayer - 1,
    );
    const matrixKeys = [
      'attn_q',
      'attn_k',
      'attn_v',
      'attn_output',
      'ffn_gate',
      'ffn_up',
      'ffn_down',
    ] as const;

    let layersModified = 0;
    let mutatedElements = 0;
    let totalAbsErr = 0;

    for (let l = start; l <= end; l++) {
      let touched = false;
      for (const mk of matrixKeys) {
        const mat = this.getLayerMatrixByKey(l, mk);
        if (!mat) continue;
        const key = `blk.${l}.${mk}`;
        this.backupMatrix(key, mat);
        this.restoreMatrixFromBackup(key, mat);
        const { meanAbsError } = degradeAlignedQ8Matrix(mat, clampedBits);
        const elems = mat.rows * mat.cols;
        mutatedElements += elems;
        totalAbsErr += meanAbsError * elems;
        touched = true;
      }
      if (touched) layersModified++;
    }

    return {
      bits: clampedBits,
      layersModified,
      mutatedWeightFraction:
        this.totalModelParams > 0 ? mutatedElements / this.totalModelParams : 0,
      meanAbsError: mutatedElements > 0 ? totalAbsErr / mutatedElements : 0,
    };
  }

  pruneWeightsWanda(
    attnInputNorms: Float32Array[],
    ffnInputNorms: Float32Array[],
    options: WandaPruneOptions,
  ): WandaPruneResult {
    const targetSparsity = Math.max(0, Math.min(0.6, options.sparsity));
    const start = Math.max(0, options.layerStart ?? 0);
    const end = Math.min(
      this.config.nLayer - 1,
      options.layerEnd ?? this.config.nLayer - 1,
    );

    let layersModified = 0;
    let zeroedWeights = 0;
    let totalScoredWeights = 0;

    for (let l = start; l <= end; l++) {
      const lw = this.weights.layers[l];
      if (!lw) continue;

      const attnKey = `blk.${l}.attn_output`;
      this.backupMatrix(attnKey, lw.attnOutput);
      this.restoreMatrixFromBackup(attnKey, lw.attnOutput);
      const rAttn = pruneAlignedQ8MatrixWanda(
        lw.attnOutput,
        attnInputNorms[l] ?? new Float32Array(lw.attnOutput.cols).fill(1),
        targetSparsity,
      );
      zeroedWeights += rAttn.zeroedWeights;
      totalScoredWeights += rAttn.totalScoredWeights;

      const ffnKey = `blk.${l}.ffn_down`;
      this.backupMatrix(ffnKey, lw.ffnDown);
      this.restoreMatrixFromBackup(ffnKey, lw.ffnDown);
      const rFfn = pruneAlignedQ8MatrixWanda(
        lw.ffnDown,
        ffnInputNorms[l] ?? new Float32Array(lw.ffnDown.cols).fill(1),
        targetSparsity,
      );
      zeroedWeights += rFfn.zeroedWeights;
      totalScoredWeights += rFfn.totalScoredWeights;

      layersModified++;
    }

    return {
      targetSparsity,
      actualSparsity:
        totalScoredWeights > 0 ? zeroedWeights / totalScoredWeights : 0,
      layersModified,
      zeroedWeights,
      totalScoredWeights,
    };
  }

  restoreWeights(): number {
    let restored = 0;
    for (const [key, orig] of this.weightBackups.entries()) {
      if (key === 'output.weight') {
        if (this.outputWeightDetached) {
          this.weights.outputWeight = this.weights.tokenEmbd;
          this.outputWeightDetached = false;
        } else {
          this.weights.outputWeight.quants.set(orig.quants);
          this.weights.outputWeight.scales.set(orig.scales);
        }
        restored++;
        continue;
      }
      const m =
        /^blk\.(\d+)\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)$/.exec(
          key,
        );
      if (!m) continue;
      const dst = this.getLayerMatrixByKey(Number(m[1]), m[2]);
      if (!dst) continue;
      dst.quants.set(orig.quants);
      dst.scales.set(orig.scales);
      restored++;
    }
    this.weightBackups.clear();
    return restored;
  }

  getTokenEmbeddingRow(tokenId: number): Float32Array {
    return dequantizeAlignedQ8Row(this.weights.tokenEmbd, tokenId);
  }

  getTokenEmbdWeight(): AlignedQ8Tensor {
    return this.weights.tokenEmbd;
  }

  scaleMlpNeuron(layer: number, neuronIndex: number, scale: number): void {
    const lw = this.weights.layers[layer];
    if (!lw) {
      throw new Error(`Layer ${layer} out of range [0, ${this.config.nLayer})`);
    }
    if (neuronIndex < 0 || neuronIndex >= lw.ffnDown.cols) {
      throw new Error(
        `Neuron index ${neuronIndex} out of range [0, ${lw.ffnDown.cols})`,
      );
    }
    const key = `blk.${layer}.ffn_down`;
    this.backupMatrix(key, lw.ffnDown);
    const orig = this.weightBackups.get(key)!;
    const col = extractAlignedQ8Column(orig, neuronIndex);
    for (let i = 0; i < col.length; i++) col[i] *= scale;
    setAlignedQ8Column(lw.ffnDown, neuronIndex, col);
  }

  getLoRABaseWeights(): {
    outputNorm: Float32Array;
    outputWeight: AlignedQ8Tensor;
    layerFfnDowns: AlignedQ8Tensor[];
  } {
    return {
      outputNorm: this.weights.outputNorm,
      outputWeight: this.weights.outputWeight,
      layerFfnDowns: this.weights.layers.map((l) => l.ffnDown),
    };
  }

  async forwardToken(
    tokenId: number,
    pos: number,
    channels?: SteeringChannel[],
    options?: ForwardOptions,
  ): Promise<ForwardResult> {
    if (pos < 0 || pos >= this.maxSeqLen) {
      throw new Error(`Position ${pos} out of range [0, ${this.maxSeqLen})`);
    }
    const cfg = this.config;
    const kvDim = cfg.nHeadKv * cfg.headDim;

    dequantizeAlignedQ8Row(this.weights.tokenEmbd, tokenId, this.x);

    const logitLens: LogitLensLayer[] | undefined = options?.captureLogitLens
      ? []
      : undefined;
    const hiddenStates: Float32Array[] | undefined = options?.captureHiddenStates
      ? []
      : undefined;
    const telemetry: LayerTelemetry[] | undefined = options?.captureTelemetry
      ? []
      : undefined;
    const ffnMids: Float32Array[] | undefined = options?.captureFfnMids
      ? new Array(cfg.nLayer)
      : undefined;
    const attnOuts: Float32Array[] | undefined = options?.captureAttnOuts
      ? new Array(cfg.nLayer)
      : undefined;
    const captureDLA = Boolean(options?.captureDLA);
    const dlaAttnDeltas: Array<Float32Array | null> | undefined = captureDLA
      ? new Array(cfg.nLayer).fill(null)
      : undefined;
    const dlaMlpDeltas: Array<Float32Array | null> | undefined = captureDLA
      ? new Array(cfg.nLayer).fill(null)
      : undefined;
    const patchResidual = options?.patchResidual;
    const lensTopK = options?.logitLensTopK ?? 5;
    const surgery = options?.surgery;
    const schedule = buildLayerSchedule(cfg.nLayer, surgery);
    let probeHidden: Float32Array | undefined;

    for (const { layer: l, pass } of schedule) {
      if (isLayerBypassed(surgery, l)) {
        if (ffnMids) ffnMids[l] = new Float32Array(cfg.nFf);
        if (attnOuts) attnOuts[l] = new Float32Array(cfg.nHead * cfg.headDim);
        if (patchResidual?.has(l)) {
          this.x.set(patchResidual.get(l)!);
        }
        if (hiddenStates && pass === 0) hiddenStates.push(this.x.slice());
        if (telemetry) {
          telemetry.push({
            layer: l,
            pass,
            bypassed: true,
            activationEnergy: l2Norm(this.x),
            headEnergies: new Array(cfg.nHead).fill(0),
          });
        }
        if (logitLens) {
          rmsnormCPU(
            this.x,
            this.weights.outputNorm,
            cfg.rmsNormEps,
            this.lensNorm,
          );
          q8MatvecCPU(
            this.weights.outputWeight,
            this.lensNorm,
            null,
            this.lensLogits,
          );
          logitLens.push({
            layer: l,
            topTokens: topKTokensFromLogits(
              this.lensLogits,
              lensTopK,
              this.tokenizer,
            ),
            residualNorm: l2Norm(this.x),
            steeringAlignment: computeSteeringAlignment(this.x, l, channels),
          });
        }
        continue;
      }

      const layer = this.weights.layers[l];

      rmsnormCPU(this.x, layer.attnNorm, cfg.rmsNormEps, this.xNorm);
      q8MatvecCPU(layer.attnQ, this.xNorm, layer.attnQBias, this.q);
      q8MatvecCPU(layer.attnK, this.xNorm, layer.attnKBias, this.k);
      q8MatvecCPU(layer.attnV, this.xNorm, layer.attnVBias, this.v);

      if (layer.attnQNorm) {
        rmsnormCPU(
          this.q,
          layer.attnQNorm,
          cfg.rmsNormEps,
          this.q,
          cfg.headDim,
          cfg.nHead,
        );
      }
      if (layer.attnKNorm) {
        rmsnormCPU(
          this.k,
          layer.attnKNorm,
          cfg.rmsNormEps,
          this.k,
          cfg.headDim,
          cfg.nHeadKv,
        );
      }

      const skipRope =
        (cfg.noRopeLayerInterval ?? 0) > 0 &&
        (l + 1) % cfg.noRopeLayerInterval! === 0;
      const ropeScale = surgery?.ropeScale ?? 1.0;
      if (!skipRope) {
        ropeCPU(
          this.q,
          cfg.nHead,
          cfg.headDim,
          pos,
          cfg.ropeFreqBase,
          cfg.ropeType,
          ropeScale,
        );
        ropeCPU(
          this.k,
          cfg.nHeadKv,
          cfg.headDim,
          pos,
          cfg.ropeFreqBase,
          cfg.ropeType,
          ropeScale,
        );
      }

      const layerOffset = l * this.kvLayerStride;
      const cachePos = layerOffset + pos * kvDim;
      this.kCache.set(this.k, cachePos);
      this.vCache.set(this.v, cachePos);

      const mutedHeads = getMutedHeadSet(surgery, l);
      attentionGqaCPU(
        this.q,
        this.kCache,
        this.vCache,
        layerOffset,
        pos + 1,
        cfg.nHead,
        cfg.nHeadKv,
        cfg.headDim,
        this.attnOut,
        mutedHeads,
      );

      if (attnOuts) attnOuts[l] = this.attnOut.slice();

      const headEnergies = telemetry
        ? computeHeadEnergies(this.attnOut, cfg.nHead, cfg.headDim)
        : null;

      q8MatvecCPU(layer.attnOutput, this.attnOut, null, this.attnProj);
      residualAddCPU(this.x, this.attnProj);
      if (dlaAttnDeltas) {
        const prev = dlaAttnDeltas[l];
        if (!prev) {
          dlaAttnDeltas[l] = this.attnProj.slice();
        } else {
          residualAddCPU(prev, this.attnProj);
        }
      }

      rmsnormCPU(this.x, layer.ffnNorm, cfg.rmsNormEps, this.xNorm);
      q8MatvecCPU(layer.ffnGate, this.xNorm, null, this.gate);
      q8MatvecCPU(layer.ffnUp, this.xNorm, null, this.up);
      swigluCPU(this.gate, this.up, this.ffnMid);
      if (ffnMids) ffnMids[l] = this.ffnMid.slice();
      q8MatvecCPU(layer.ffnDown, this.ffnMid, null, this.ffnOut);
      residualAddCPU(this.x, this.ffnOut);
      if (dlaMlpDeltas) {
        const prev = dlaMlpDeltas[l];
        if (!prev) {
          dlaMlpDeltas[l] = this.ffnOut.slice();
        } else {
          residualAddCPU(prev, this.ffnOut);
        }
      }

      // Apply residual-stream steering channels active at layer l (with optional CAST gating)
      if (channels) {
        for (const ch of channels) {
          if (shouldApplyChannelAtLayer(this.x, ch, l)) {
            steerResidualCPU(
              this.x,
              ch.vectors[l],
              ch.alpha,
              ch.mode,
              ch.normPreserve,
            );
          }
        }
      }

      // Optional Thought Fever (Gaussian activation perturbation in middle layer band)
      const noiseSigma = surgery?.noiseSigma ?? 0;
      if (noiseSigma > 1e-6) {
        const noiseLo = Math.floor(cfg.nLayer * 0.25);
        const noiseHi = Math.max(noiseLo, Math.floor(cfg.nLayer * 0.75));
        if (l >= noiseLo && l <= noiseHi) {
          const noiseVec = makeGaussianNoiseVector(
            cfg.nEmbd,
            ((pos + 1) * 2654435761 + l * 40503 + tokenId * 97) >>> 0,
          );
          steerResidualCPU(this.x, noiseVec, noiseSigma, 'add', true);
        }
      }

      // Optional activation patching: overwrite residual stream at layer l
      if (patchResidual?.has(l)) {
        this.x.set(patchResidual.get(l)!);
      }

      if (options?.probeLayer === l) {
        probeHidden = this.x.slice();
      }

      if (hiddenStates) {
        hiddenStates.push(this.x.slice());
      }

      if (telemetry && headEnergies) {
        telemetry.push({
          layer: l,
          pass,
          bypassed: false,
          activationEnergy: l2Norm(this.x),
          headEnergies,
        });
      }

      if (logitLens) {
        rmsnormCPU(
          this.x,
          this.weights.outputNorm,
          cfg.rmsNormEps,
          this.lensNorm,
        );
        q8MatvecCPU(
          this.weights.outputWeight,
          this.lensNorm,
          null,
          this.lensLogits,
        );
        logitLens.push({
          layer: l,
          topTokens: topKTokensFromLogits(
            this.lensLogits,
            lensTopK,
            this.tokenizer,
          ),
          residualNorm: l2Norm(this.x),
          steeringAlignment: computeSteeringAlignment(this.x, l, channels),
        });
      }
    }

    const preOutputNorm =
      options?.captureFfnMids || options?.captureHiddenStates || captureDLA
        ? this.x.slice()
        : undefined;

    if (options?.skipLogits) {
      return {
        logits: new Float32Array(0),
        logitLens,
        hiddenStates,
        telemetry,
        ffnMids,
        attnOuts,
        preOutputNorm,
        dla: undefined,
      };
    }

    rmsnormCPU(this.x, this.weights.outputNorm, cfg.rmsNormEps, this.xNorm);
    const logits = q8MatvecCPU(this.weights.outputWeight, this.xNorm);

    let dla: DLAEntry[] | undefined;
    if (captureDLA && dlaAttnDeltas && dlaMlpDeltas) {
      let targetId = options?.dlaTokenId;
      if (targetId === undefined) {
        targetId = 0;
        let best = logits[0];
        for (let i = 1; i < logits.length; i++) {
          if (logits[i] > best) {
            best = logits[i];
            targetId = i;
          }
        }
      }
      dla = computeDLAFromDeltas(
        dlaAttnDeltas,
        dlaMlpDeltas,
        this.x,
        this.weights.outputNorm,
        this.weights.outputWeight,
        targetId,
        cfg.rmsNormEps,
      );
    }

    return {
      logits,
      logitLens,
      hiddenStates,
      telemetry,
      ffnMids,
      attnOuts,
      preOutputNorm,
      probeHidden,
      dla,
    };
  }

  async extractHiddenStates(tokenIds: number[]): Promise<Float32Array[]> {
    if (tokenIds.length === 0) {
      throw new Error('Cannot extract hidden states from empty token sequence');
    }
    this.resetKV();
    let states: Float32Array[] = [];
    for (let i = 0; i < tokenIds.length; i++) {
      const isLast = i === tokenIds.length - 1;
      const res = await this.forwardToken(tokenIds[i], i, undefined, {
        skipLogits: !isLast,
        captureHiddenStates: isLast,
      });
      if (isLast && res.hiddenStates) {
        states = res.hiddenStates;
      }
    }
    return states;
  }

  async *generateStream(
    promptTokens: number[],
    channels: SteeringChannel[] = [],
    options: GenerationOptions = {},
  ): AsyncGenerator<GenerationStep> {
    if (promptTokens.length === 0) {
      throw new Error('promptTokens must not be empty');
    }
    const maxTokens = options.maxTokens ?? 128;
    const rng = createRng(options.seed);
    const stopIds = new Set<number>(
      options.stopTokenIds ?? this.tokenizer.stopTokenIds,
    );
    const decoder = this.tokenizer.createStreamDecoder(
      true,
      Boolean(options.preserveThinkTags),
    );
    const probeLayer =
      options.probeChannels && options.probeChannels.length > 0
        ? Math.floor(this.config.nLayer * 0.55)
        : undefined;

    this.resetKV();
    let pos = 0;
    let lastResult: ForwardResult | null = null;

    // Prefill prompt tokens
    const recentTokens = [...promptTokens];
    for (let i = 0; i < promptTokens.length; i++) {
      if (options.signal?.aborted) return;
      const isLastPrompt = i === promptTokens.length - 1;
      lastResult = await this.forwardToken(promptTokens[i], pos, channels, {
        skipLogits: !isLastPrompt,
        captureLogitLens: isLastPrompt && Boolean(options.captureLogitLens),
        logitLensTopK: options.logitLensTopK,
        captureTelemetry: isLastPrompt && Boolean(options.captureTelemetry),
        captureDLA: isLastPrompt && Boolean(options.captureDLA),
        probeLayer: isLastPrompt ? probeLayer : undefined,
        surgery: options.surgery,
      });
      pos++;
    }

    const startTime = performance.now();
    for (let step = 0; step < maxTokens; step++) {
      if (options.signal?.aborted || !lastResult || pos >= this.maxSeqLen) {
        break;
      }

      const topAlts =
        options.captureTopAlts && options.captureTopAlts > 0
          ? topKTokensFromLogits(
              lastResult.logits,
              options.captureTopAlts,
              this.tokenizer,
            )
          : undefined;
      const dialMeters =
        probeLayer !== undefined && lastResult.probeHidden
          ? computeDialMeters(
              lastResult.probeHidden,
              probeLayer,
              options.probeChannels,
            )
          : undefined;

      let tokenId: number;
      let logprob: number;
      let entropy;
      if (options.sampler) {
        const res = sampleTokenAdvanced(
          lastResult.logits,
          {
            temperature: options.temperature,
            topK: options.topK,
            topP: options.topP,
            ...options.sampler,
          },
          recentTokens,
          rng,
        );
        tokenId = res.tokenId;
        logprob = res.logprob;
        entropy = res.entropy;
      } else {
        const res = sampleToken(lastResult.logits, {
          temperature: options.temperature,
          topK: options.topK,
          topP: options.topP,
          rng,
        });
        tokenId = res.tokenId;
        logprob = res.logprob;
        entropy = computeEntropyMetrics(
          lastResult.logits,
          options.temperature ?? 0.7,
        );
      }

      recentTokens.push(tokenId);

      const isStop = stopIds.has(tokenId) || step === maxTokens - 1;
      const piece = isStop && stopIds.has(tokenId)
        ? decoder.flush()
        : decoder.push(tokenId) + (step === maxTokens - 1 ? decoder.flush() : '');

      const elapsedSec = Math.max((performance.now() - startTime) / 1000, 1e-4);
      yield {
        tokenId,
        text: piece,
        logprob,
        done: isStop,
        tokenIndex: step,
        tokPerSec: (step + 1) / elapsedSec,
        logitLens: lastResult.logitLens,
        telemetry: lastResult.telemetry,
        entropy,
        dla: lastResult.dla,
        topAlts,
        dialMeters,
      };

      if (isStop) break;

      lastResult = await this.forwardToken(tokenId, pos, channels, {
        captureLogitLens: Boolean(options.captureLogitLens),
        logitLensTopK: options.logitLensTopK,
        captureTelemetry: Boolean(options.captureTelemetry),
        captureDLA: Boolean(options.captureDLA),
        probeLayer,
        surgery: options.surgery,
      });
      pos++;
    }
  }

  destroy(): void {
    this.resetKV();
  }
}
