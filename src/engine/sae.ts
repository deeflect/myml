import { parseSafetensors } from './lora.ts';
import { createRng } from './reference.ts';
import type { SAEConfig, SAEFeatureActivation } from './types.ts';

export interface SAEPreset {
  id: string;
  name: string;
  modelFamily: string;
  layer: number;
  dIn: number;
  dSae: number;
  topK: number;
  sizeMB: number;
  repo: string;
  filename: string;
  url: string;
  neuronpediaModelId?: string;
  neuronpediaSaeId?: string;
}

export const SAE_PRESETS: SAEPreset[] = [
  {
    id: 'qwen2.5-0.5b-l19-topk-8x',
    name: 'Qwen2.5-0.5B L19 TopK 8×',
    modelFamily: 'qwen2',
    layer: 19,
    dIn: 896,
    dSae: 7168,
    topK: 32,
    sizeMB: 25.7,
    repo: 'KathirKs/qwen2.5-0.5b-l19-sae-topk-8x',
    filename: 'sae_weights.safetensors',
    url: 'https://huggingface.co/KathirKs/qwen2.5-0.5b-l19-sae-topk-8x/resolve/main/sae_weights.safetensors',
    neuronpediaModelId: 'qwen2.5-0.5b',
    neuronpediaSaeId: '19-topk-8x',
  },
];

function transpose2D(
  src: Float32Array,
  rows: number,
  cols: number,
): Float32Array {
  const dst = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const rBase = r * cols;
    for (let c = 0; c < cols; c++) {
      dst[c * rows + r] = src[rBase + c];
    }
  }
  return dst;
}

export class SparseAutoencoder {
  public readonly config: SAEConfig;
  /** Row-major [dSae, dIn] */
  public readonly W_enc: Float32Array;
  /** Length [dSae] */
  public readonly b_enc: Float32Array;
  /** Row-major [dIn, dSae] */
  public readonly W_dec: Float32Array;
  /** Length [dIn] */
  public readonly b_dec: Float32Array;
  /** Optional JumpReLU threshold [dSae] */
  public readonly threshold?: Float32Array;

  constructor(params: {
    config: SAEConfig;
    W_enc: Float32Array;
    b_enc: Float32Array;
    W_dec: Float32Array;
    b_dec: Float32Array;
    threshold?: Float32Array;
  }) {
    const { config, W_enc, b_enc, W_dec, b_dec, threshold } = params;
    if (W_enc.length !== config.dSae * config.dIn) {
      throw new Error(
        `W_enc length ${W_enc.length} != dSae*dIn (${config.dSae * config.dIn})`,
      );
    }
    if (W_dec.length !== config.dIn * config.dSae) {
      throw new Error(
        `W_dec length ${W_dec.length} != dIn*dSae (${config.dIn * config.dSae})`,
      );
    }
    if (b_enc.length !== config.dSae) {
      throw new Error(`b_enc length ${b_enc.length} != dSae (${config.dSae})`);
    }
    if (b_dec.length !== config.dIn) {
      throw new Error(`b_dec length ${b_dec.length} != dIn (${config.dIn})`);
    }
    this.config = config;
    this.W_enc = W_enc;
    this.b_enc = b_enc;
    this.W_dec = W_dec;
    this.b_dec = b_dec;
    this.threshold = threshold;
  }

  /**
   * Encodes a residual stream vector h [dIn] into top active SAE features
   * sorted descending by activation magnitude.
   */
  encode(h: Float32Array): SAEFeatureActivation[] {
    const { dIn, dSae, topK } = this.config;
    if (h.length !== dIn) {
      throw new Error(`Input vector length ${h.length} != dIn (${dIn})`);
    }

    const centered = new Float32Array(dIn);
    for (let i = 0; i < dIn; i++) {
      centered[i] = h[i] - this.b_dec[i];
    }

    const active: SAEFeatureActivation[] = [];
    for (let f = 0; f < dSae; f++) {
      const rowBase = f * dIn;
      let acc = this.b_enc[f];
      for (let i = 0; i < dIn; i++) {
        acc += this.W_enc[rowBase + i] * centered[i];
      }
      const thresh = this.threshold ? this.threshold[f] : 0;
      if (acc > thresh) {
        active.push({ index: f, activation: acc });
      }
    }

    active.sort((a, b) => b.activation - a.activation);
    return topK > 0 && active.length > topK ? active.slice(0, topK) : active;
  }

  /**
   * Reconstructs residual vector from sparse feature activations: b_dec + sum_f act_f * W_dec[:, f].
   */
  decode(features: SAEFeatureActivation[]): Float32Array {
    const { dIn, dSae } = this.config;
    const out = this.b_dec.slice();
    for (const { index, activation } of features) {
      if (index < 0 || index >= dSae || activation === 0) continue;
      for (let i = 0; i < dIn; i++) {
        out[i] += activation * this.W_dec[i * dSae + index];
      }
    }
    return out;
  }

  /**
   * Builds a residual-stream delta vector that clamps specified SAE feature indices
   * to target activation levels relative to their current activation on h.
   */
  buildSteeringVector(
    h: Float32Array,
    clamps: Map<number, number>,
  ): Float32Array {
    const { dIn, dSae } = this.config;
    const delta = new Float32Array(dIn);
    if (clamps.size === 0) return delta;

    const current = new Map<number, number>();
    for (const feat of this.encode(h)) {
      current.set(feat.index, feat.activation);
    }

    for (const [featureIdx, targetVal] of clamps.entries()) {
      if (featureIdx < 0 || featureIdx >= dSae) continue;
      const diff = targetVal - (current.get(featureIdx) ?? 0);
      if (Math.abs(diff) <= 1e-12) continue;
      for (let i = 0; i < dIn; i++) {
        delta[i] += diff * this.W_dec[i * dSae + featureIdx];
      }
    }
    return delta;
  }
}

function findTensor(
  tensors: Record<string, { shape: number[]; data: Float32Array }>,
  candidates: string[],
): { shape: number[]; data: Float32Array } | undefined {
  for (const name of candidates) {
    if (tensors[name]) return tensors[name];
  }
  const lowerMap = new Map(
    Object.entries(tensors).map(([k, v]) => [k.toLowerCase(), v]),
  );
  for (const name of candidates) {
    const found = lowerMap.get(name.toLowerCase());
    if (found) return found;
  }
  return undefined;
}

/**
 * Loads a SparseAutoencoder from a `.safetensors` binary (F32, F16, or BF16),
 * handling SAELens and PyTorch key conventions and automatically transposing
 * W_enc / W_dec if their 2D shapes are swapped.
 */
export function loadSAEFromSafetensors(
  bytes: Uint8Array | ArrayBuffer,
  config: Partial<SAEConfig> = {},
): SparseAutoencoder {
  const parsed = parseSafetensors(bytes);
  const { tensors } = parsed;

  const wEncRaw = findTensor(tensors, [
    'W_enc',
    'encoder.weight',
    'enc.weight',
    'w_enc',
  ]);
  const wDecRaw = findTensor(tensors, [
    'W_dec',
    'decoder.weight',
    'dec.weight',
    'w_dec',
  ]);
  if (!wEncRaw || !wDecRaw) {
    throw new Error(
      `Safetensors missing W_enc/encoder.weight or W_dec/decoder.weight (found: ${Object.keys(tensors).join(', ')})`,
    );
  }
  if (wEncRaw.shape.length !== 2 || wDecRaw.shape.length !== 2) {
    throw new Error('SAE W_enc and W_dec must be 2D tensors');
  }

  const bEncRaw = findTensor(tensors, [
    'b_enc',
    'encoder.bias',
    'enc.bias',
  ]);
  const bDecRaw = findTensor(tensors, [
    'b_dec',
    'decoder.bias',
    'dec.bias',
  ]);
  const threshRaw = findTensor(tensors, [
    'threshold',
    'jumprelu.threshold',
    'log_threshold',
  ]);

  let dIn = config.dIn ?? bDecRaw?.shape[0];
  let dSae = config.dSae ?? bEncRaw?.shape[0];

  const [e0, e1] = wEncRaw.shape;
  if (dIn === undefined && dSae === undefined) {
    // Conventionally dSae >= dIn in overcomplete SAEs
    dSae = Math.max(e0, e1);
    dIn = Math.min(e0, e1);
  } else if (dIn !== undefined && dSae === undefined) {
    dSae = e0 === dIn ? e1 : e0;
  } else if (dSae !== undefined && dIn === undefined) {
    dIn = e0 === dSae ? e1 : e0;
  }

  const finalDIn = dIn!;
  const finalDSae = dSae!;

  // Normalize W_enc to [dSae, dIn]
  let W_enc: Float32Array;
  if (wEncRaw.shape[0] === finalDSae && wEncRaw.shape[1] === finalDIn) {
    W_enc = wEncRaw.data;
  } else if (wEncRaw.shape[0] === finalDIn && wEncRaw.shape[1] === finalDSae) {
    W_enc = transpose2D(wEncRaw.data, finalDIn, finalDSae);
  } else {
    throw new Error(
      `Incompatible W_enc shape [${wEncRaw.shape.join(', ')}] for dIn=${finalDIn}, dSae=${finalDSae}`,
    );
  }

  // Normalize W_dec to [dIn, dSae]
  let W_dec: Float32Array;
  if (wDecRaw.shape[0] === finalDIn && wDecRaw.shape[1] === finalDSae) {
    W_dec = wDecRaw.data;
  } else if (wDecRaw.shape[0] === finalDSae && wDecRaw.shape[1] === finalDIn) {
    W_dec = transpose2D(wDecRaw.data, finalDSae, finalDIn);
  } else {
    throw new Error(
      `Incompatible W_dec shape [${wDecRaw.shape.join(', ')}] for dIn=${finalDIn}, dSae=${finalDSae}`,
    );
  }

  const b_enc = bEncRaw ? bEncRaw.data : new Float32Array(finalDSae);
  const b_dec = bDecRaw ? bDecRaw.data : new Float32Array(finalDIn);
  const threshold = threshRaw?.data;

  return new SparseAutoencoder({
    config: {
      layer: config.layer ?? 0,
      dIn: finalDIn,
      dSae: finalDSae,
      topK: config.topK ?? 32,
      name: config.name ?? parsed.metadata.name ?? 'Imported SAE',
    },
    W_enc,
    b_enc,
    W_dec,
    b_dec,
    threshold,
  });
}

/**
 * Deterministic unit-norm dictionary SAE for unit tests and offline demo fallback.
 */
export function createSyntheticSAE(
  dIn: number,
  dSae: number,
  layer = 0,
  topK = 8,
  seed = 42,
): SparseAutoencoder {
  const rng = createRng(seed);
  const W_enc = new Float32Array(dSae * dIn);
  const W_dec = new Float32Array(dIn * dSae);
  const b_enc = new Float32Array(dSae);
  const b_dec = new Float32Array(dIn);

  for (let f = 0; f < dSae; f++) {
    let normSq = 0;
    const col = new Float32Array(dIn);
    for (let i = 0; i < dIn; i++) {
      const v = rng() * 2 - 1;
      col[i] = v;
      normSq += v * v;
    }
    const inv = normSq > 1e-12 ? 1 / Math.sqrt(normSq) : 1;
    for (let i = 0; i < dIn; i++) {
      const u = col[i] * inv;
      W_enc[f * dIn + i] = u;
      W_dec[i * dSae + f] = u;
    }
  }

  return new SparseAutoencoder({
    config: {
      layer,
      dIn,
      dSae,
      topK,
      name: `Synthetic SAE L${layer} (${dSae}×)`,
    },
    W_enc,
    b_enc,
    W_dec,
    b_dec,
  });
}

/**
 * Safely fetches a human-readable Neuronpedia feature explanation with short timeout.
 * Always returns null on network error, timeout, or missing explanation.
 */
export async function fetchNeuronpediaFeatureLabel(
  modelId: string,
  saeId: string,
  index: number,
  timeoutMs = 4000,
): Promise<string | null> {
  if (typeof fetch !== 'function') return null;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const url = `https://www.neuronpedia.org/api/feature/${encodeURIComponent(modelId)}/${encodeURIComponent(saeId)}/${index}`;
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) return null;
    const json = (await res.json()) as {
      explanations?: Array<{ description?: string }>;
    };
    const desc = json.explanations?.[0]?.description?.trim();
    return desc && desc.length > 0 ? desc : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}
