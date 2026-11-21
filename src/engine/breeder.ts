import { createRng, l2Norm } from './reference.ts';
import type {
  LoRAAdapter,
  LoRAAdapterLayer,
  SteeringChannel,
} from './types.ts';

function slerpPair(
  a: Float32Array,
  b: Float32Array,
  t: number,
): Float32Array {
  const n = a.length;
  const out = new Float32Array(n);
  const na = l2Norm(a);
  const nb = l2Norm(b);

  if (na <= 1e-12 && nb <= 1e-12) return out;
  if (na <= 1e-12) {
    for (let i = 0; i < n; i++) out[i] = t * b[i];
    return out;
  }
  if (nb <= 1e-12) {
    for (let i = 0; i < n; i++) out[i] = (1 - t) * a[i];
    return out;
  }

  let dot = 0;
  const invA = 1 / na;
  const invB = 1 / nb;
  for (let i = 0; i < n; i++) {
    dot += a[i] * invA * (b[i] * invB);
  }
  dot = Math.max(-1, Math.min(1, dot));

  const targetMag = (1 - t) * na + t * nb;

  // Nearly collinear vectors: fall back to normalized lerp
  if (Math.abs(dot) > 0.9995) {
    for (let i = 0; i < n; i++) {
      out[i] = (1 - t) * a[i] * invA + t * b[i] * invB;
    }
    const norm = l2Norm(out);
    if (norm > 1e-12) {
      const s = targetMag / norm;
      for (let i = 0; i < n; i++) out[i] *= s;
    }
    return out;
  }

  const omega = Math.acos(dot);
  const sinOmega = Math.sin(omega);
  const c0 = Math.sin((1 - t) * omega) / sinOmega;
  const c1 = Math.sin(t * omega) / sinOmega;

  for (let i = 0; i < n; i++) {
    out[i] = targetMag * (c0 * a[i] * invA + c1 * b[i] * invB);
  }
  return out;
}

/**
 * Blends 1..N SteeringChannels using exact spherical linear interpolation ('slerp')
 * or weighted linear combination ('linear').
 */
export function blendSteeringChannels(
  channels: SteeringChannel[],
  weights: number[],
  method: 'linear' | 'slerp' = 'slerp',
): SteeringChannel {
  if (channels.length === 0) {
    throw new Error('blendSteeringChannels requires at least one channel');
  }
  if (weights.length !== channels.length) {
    throw new Error(
      `weights length (${weights.length}) must match channels length (${channels.length})`,
    );
  }

  const nLayer = channels[0].vectors.length;
  const d = channels[0].vectors[0]?.length ?? 0;

  let weightSum = 0;
  for (const w of weights) weightSum += Math.abs(w);
  const normWeights =
    weightSum > 1e-12
      ? weights.map((w) => w / weightSum)
      : weights.map(() => 1 / channels.length);

  const vectors: Float32Array[] = new Array(nLayer);
  const separability: number[] = new Array(nLayer).fill(0);

  for (let l = 0; l < nLayer; l++) {
    if (method === 'linear') {
      const acc = new Float32Array(d);
      for (let c = 0; c < channels.length; c++) {
        const v = channels[c].vectors[l];
        const w = normWeights[c];
        if (!v) continue;
        for (let i = 0; i < d; i++) acc[i] += w * v[i];
      }
      vectors[l] = acc;
    } else {
      // Multi-vector normalized SLERP: exact SLERP for 2 channels, smooth iterative SLERP for N > 2
      let acc: Float32Array | null = null;
      let accW = 0;
      for (let c = 0; c < channels.length; c++) {
        const w = Math.max(0, normWeights[c]);
        const v = channels[c].vectors[l];
        if (!v || w <= 1e-12) continue;
        if (!acc) {
          acc = v.slice();
          accW = w;
        } else {
          const t = w / (accW + w);
          acc = slerpPair(acc, v, t);
          accW += w;
        }
      }
      vectors[l] = acc ?? new Float32Array(d);
    }

    let sep = 0;
    for (let c = 0; c < channels.length; c++) {
      sep += Math.abs(normWeights[c]) * (channels[c].separability[l] ?? 0);
    }
    separability[l] = sep;
  }

  let layerStart = channels[0].layerStart;
  let layerEnd = channels[0].layerEnd;
  let alpha = 0;
  for (let c = 0; c < channels.length; c++) {
    layerStart = Math.min(layerStart, channels[c].layerStart);
    layerEnd = Math.max(layerEnd, channels[c].layerEnd);
    alpha += normWeights[c] * channels[c].alpha;
  }

  return {
    id: `blend-${channels.map((c) => c.id).join('+')}`,
    label: channels.map((c) => c.label).join(' × '),
    leftLabel: channels[0].leftLabel,
    rightLabel: channels.map((c) => c.rightLabel).join(' / '),
    alpha,
    mode: channels[0].mode,
    layerStart,
    layerEnd,
    normPreserve: channels[0].normPreserve,
    vectors,
    separability,
    source: 'minted',
  };
}

function trimByMagnitude(src: Float32Array, density: number): Float32Array {
  const n = src.length;
  const out = new Float32Array(n);
  if (density >= 1) {
    out.set(src);
    return out;
  }
  const keepCount = Math.max(1, Math.ceil(n * density));
  const indices = new Int32Array(n);
  for (let i = 0; i < n; i++) indices[i] = i;
  indices.sort((a, b) => Math.abs(src[b]) - Math.abs(src[a]));
  for (let i = 0; i < keepCount; i++) {
    const idx = indices[i];
    out[idx] = src[idx];
  }
  return out;
}

function mergeTensorList(
  tensors: Float32Array[],
  weights: number[],
  method: 'linear' | 'ties' | 'dare',
  density: number,
  rng: () => number,
): Float32Array {
  const n = tensors[0].length;
  const out = new Float32Array(n);

  if (method === 'linear') {
    for (let k = 0; k < tensors.length; k++) {
      const t = tensors[k];
      const w = weights[k];
      for (let i = 0; i < n; i++) out[i] += w * t[i];
    }
    return out;
  }

  if (method === 'ties') {
    // 1. Trim bottom (1 - density) magnitudes per adapter
    const trimmed = tensors.map((t) => trimByMagnitude(t, density));

    // 2. Elect dominant sign & 3. Disjoint weighted mean across sign-agreeing adapters
    for (let i = 0; i < n; i++) {
      let signedSum = 0;
      for (let k = 0; k < trimmed.length; k++) {
        signedSum += weights[k] * trimmed[k][i];
      }
      if (Math.abs(signedSum) <= 1e-12) continue;
      const electedSign = signedSum > 0 ? 1 : -1;

      let num = 0;
      let den = 0;
      for (let k = 0; k < trimmed.length; k++) {
        const val = trimmed[k][i];
        const weightedVal = weights[k] * val;
        if (val !== 0 && (weightedVal > 0 ? 1 : -1) === electedSign) {
          num += weightedVal;
          den += Math.abs(weights[k]);
        }
      }
      out[i] = den > 0 ? num / den : 0;
    }
    return out;
  }

  // DARE: Drop with probability (1 - density) and rescale kept entries by 1 / density
  const invDensity = 1 / density;
  for (let k = 0; k < tensors.length; k++) {
    const t = tensors[k];
    const w = weights[k];
    for (let i = 0; i < n; i++) {
      if (rng() < density) {
        out[i] += w * t[i] * invDensity;
      }
    }
  }
  return out;
}

/**
 * Merges 1..N compatible LoRAAdapters using linear, TIES (arXiv:2306.01708),
 * or DARE (arXiv:2311.03099) merging over low-rank A and B tensors.
 */
export function mergeLoRAAdapters(
  adapters: LoRAAdapter[],
  weights: number[],
  method: 'linear' | 'ties' | 'dare' = 'linear',
  options: { density?: number; seed?: number } = {},
): LoRAAdapter {
  if (adapters.length === 0) {
    throw new Error('mergeLoRAAdapters requires at least one adapter');
  }
  if (weights.length !== adapters.length) {
    throw new Error(
      `weights length (${weights.length}) must match adapters length (${adapters.length})`,
    );
  }

  const density = Math.max(0.01, Math.min(1.0, options.density ?? 0.5));
  const rng = createRng(options.seed ?? 1337);
  const base = adapters[0];

  const mergedLayers: LoRAAdapterLayer[] = [];
  for (const baseLayer of base.layers) {
    const matching: LoRAAdapterLayer[] = [];
    const matchingWeights: number[] = [];

    for (let k = 0; k < adapters.length; k++) {
      const found = adapters[k].layers.find((l) => l.name === baseLayer.name);
      if (
        found &&
        found.A.length === baseLayer.A.length &&
        found.B.length === baseLayer.B.length
      ) {
        matching.push(found);
        matchingWeights.push(weights[k]);
      }
    }

    const mergedA = mergeTensorList(
      matching.map((m) => m.A),
      matchingWeights,
      method,
      density,
      rng,
    );
    const mergedB = mergeTensorList(
      matching.map((m) => m.B),
      matchingWeights,
      method,
      density,
      rng,
    );

    mergedLayers.push({
      name: baseLayer.name,
      target: baseLayer.target,
      layer: baseLayer.layer,
      rank: baseLayer.rank,
      alpha: baseLayer.alpha,
      dIn: baseLayer.dIn,
      dOut: baseLayer.dOut,
      A: mergedA,
      B: mergedB,
    });
  }

  return {
    rank: base.rank,
    alpha: base.alpha,
    architecture: base.architecture,
    layers: mergedLayers,
  };
}
