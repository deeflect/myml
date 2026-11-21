import type { EntropyMetrics, SamplerConfig } from './types.ts';

const INV_LN2 = 1 / Math.LN2;
const ENTROPY_THRESHOLD = 1.0; // bits
const VARENTROPY_THRESHOLD = 0.8; // bits^2

/**
 * Computes exact Shannon entropy H (bits), varentropy V (bits^2),
 * Entropix 4-state regime classification, adaptive temperature, and top probability.
 */
export function computeEntropyMetrics(
  logits: Float32Array,
  baseTemp = 0.7,
): EntropyMetrics {
  const n = logits.length;
  if (n === 0) {
    return {
      entropy: 0,
      varentropy: 0,
      state: 'flowing',
      effectiveTemp: baseTemp,
      topProb: 1,
    };
  }

  let maxLogit = -Infinity;
  for (let i = 0; i < n; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }

  // Single-pass exp computation using shifted logits d = logit - maxLogit <= 0:
  // log p_i = d_i - log(Z), so H = (log(Z) - E[d]) / ln2 and V = (E[d^2] - E[d]^2) / ln2^2.
  let sumExp = 0;
  let sumED = 0;
  let sumED2 = 0;
  for (let i = 0; i < n; i++) {
    const d = logits[i] - maxLogit;
    if (d < -30) continue; // exp(-30) < 1e-13 contributes nothing to H or V
    const e = Math.exp(d);
    sumExp += e;
    sumED += e * d;
    sumED2 += e * d * d;
  }

  const invZ = 1 / Math.max(sumExp, 1e-30);
  const meanD = sumED * invZ;
  const meanD2 = sumED2 * invZ;
  const logZ = Math.log(Math.max(sumExp, 1e-30));
  const entropy = Math.max(0, (logZ - meanD) * INV_LN2);
  const varentropy = Math.max(0, (meanD2 - meanD * meanD) * INV_LN2 * INV_LN2);
  const topProb = invZ;

  const highH = entropy >= ENTROPY_THRESHOLD;
  const highV = varentropy >= VARENTROPY_THRESHOLD;

  let state: EntropyMetrics['state'];
  let effectiveTemp: number;
  if (!highH && !highV) {
    state = 'flowing';
    effectiveTemp = baseTemp <= 0 ? 0 : Math.max(0.05, baseTemp * 0.55);
  } else if (!highH && highV) {
    state = 'branching';
    effectiveTemp = Math.min(2.0, Math.max(baseTemp, 0.2) * 1.2 + 0.1);
  } else if (highH && !highV) {
    state = 'uncertain';
    effectiveTemp = baseTemp <= 0 ? 0 : Math.max(0.1, baseTemp * 0.8);
  } else {
    state = 'resampling';
    effectiveTemp = Math.min(2.0, Math.max(baseTemp, 0.25) * 1.4 + 0.2);
  }

  return {
    entropy,
    varentropy,
    state,
    effectiveTemp,
    topProb,
  };
}

/**
 * Advanced token sampler supporting:
 * - DRY n-gram repetition penalty over `recentTokens`
 * - Entropix adaptive temperature/topP
 * - Top-nσ truncation (arXiv:2411.07641)
 * - Min-P truncation (arXiv:2407.01082)
 * - XTC (Exclude Top Choices)
 * - Top-K, Top-P, Temperature sampling
 */
export function sampleTokenAdvanced(
  logits: Float32Array,
  config: SamplerConfig = {},
  recentTokens?: number[],
  rng: () => number = Math.random,
): { tokenId: number; logprob: number; entropy: EntropyMetrics } {
  const n = logits.length;
  if (n === 0) {
    throw new Error('Cannot sample from empty logits');
  }

  const baseTemp = config.temperature ?? 0.7;

  // 0. Explicit logit bias (Word Ban & Magnet)
  let work: Float32Array = logits;
  const logitBias = config.logitBias;
  if (logitBias) {
    const entries = Object.entries(logitBias);
    if (entries.length > 0) {
      work = new Float32Array(logits);
      for (const [idStr, bias] of entries) {
        const id = Number(idStr);
        if (id >= 0 && id < n && Number.isFinite(bias)) {
          work[id] += bias;
        }
      }
    }
  }

  const entropy = computeEntropyMetrics(work, baseTemp);

  // 1. DRY n-gram repetition penalty (only copy logits buffer when penalties actually apply)
  const dryMult = config.dryMultiplier ?? 0;
  if (dryMult > 0 && recentTokens && recentTokens.length >= 2) {
    const dryBase = config.dryBase ?? 1.75;
    const dryAllowed = Math.max(1, config.dryAllowedLength ?? 2);
    const L = recentTokens.length;
    const lastTok = recentTokens[L - 1];
    const maxMatchByNext = new Map<number, number>();

    for (let i = 0; i < L - 1; i++) {
      if (recentTokens[i] !== lastTok) continue;
      let matchLen = 1;
      while (
        i - matchLen >= 0 &&
        L - 1 - matchLen >= 0 &&
        recentTokens[i - matchLen] === recentTokens[L - 1 - matchLen]
      ) {
        matchLen++;
      }
      if (matchLen >= dryAllowed) {
        const nextTok = recentTokens[i + 1];
        const prev = maxMatchByNext.get(nextTok) ?? 0;
        if (matchLen > prev) maxMatchByNext.set(nextTok, matchLen);
      }
    }

    if (maxMatchByNext.size > 0) {
      if (work === logits) work = new Float32Array(logits);
      for (const [tok, matchLen] of maxMatchByNext.entries()) {
        if (tok >= 0 && tok < n) {
          work[tok] -= dryMult * Math.pow(dryBase, matchLen - dryAllowed);
        }
      }
    }
  }

  // 2. Entropix adaptive temperature & topP
  let temperature = baseTemp;
  let topP = config.topP ?? 0.95;
  if (config.entropixEnabled) {
    temperature = entropy.effectiveTemp;
    if (entropy.state === 'flowing') topP = Math.min(topP, 0.85);
    else if (entropy.state === 'uncertain') topP = Math.min(topP, 0.9);
  }

  const xtcProb = config.xtcProbability ?? 0;
  const xtcThreshold = config.xtcThreshold ?? 0.1;

  // Greedy fast path when no stochastic XTC exclusion is active
  if (temperature <= 0 && xtcProb <= 0) {
    let bestId = 0;
    let bestVal = work[0];
    for (let i = 1; i < n; i++) {
      if (work[i] > bestVal) {
        bestVal = work[i];
        bestId = i;
      }
    }
    let sumExp = 0;
    for (let i = 0; i < n; i++) {
      const d = work[i] - bestVal;
      if (d > -30) sumExp += Math.exp(d);
    }
    return {
      tokenId: bestId,
      logprob: -Math.log(Math.max(sumExp, 1e-30)),
      entropy,
    };
  }

  // O(V) max + exact threshold filtering (avoids sorting 50k–152k vocab every token)
  let bestId = 0;
  let maxLogit = work[0];
  let sum = work[0];
  for (let i = 1; i < n; i++) {
    const v = work[i];
    if (v > maxLogit) {
      maxLogit = v;
      bestId = i;
    }
    sum += v;
  }

  let logitCutoff = -Infinity;

  // 3. Top-nσ truncation: keep logit >= maxLogit - n * sigma
  if (config.topNSigma !== undefined && config.topNSigma > 0) {
    const mean = sum / n;
    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const d = work[i] - mean;
      varSum += d * d;
    }
    const sigma = Math.sqrt(varSum / n);
    logitCutoff = Math.max(logitCutoff, maxLogit - config.topNSigma * sigma);
  }

  // 4. Min-P truncation: p_i >= minP * p_max <=> logit_i >= maxLogit + ln(minP)
  if (config.minP !== undefined && config.minP > 0) {
    const minPVal = Math.min(config.minP, 1.0);
    logitCutoff = Math.max(logitCutoff, maxLogit + Math.log(minPVal));
  }

  // Collect surviving candidates in O(V) and only sort the small candidate pool
  let candidates: number[] = [];
  if (logitCutoff > -Infinity) {
    for (let i = 0; i < n; i++) {
      if (work[i] >= logitCutoff) candidates.push(i);
    }
    if (candidates.length === 0) candidates.push(bestId);
    candidates.sort((a, b) => work[b] - work[a]);
  } else if (n <= 512) {
    candidates = Array.from({ length: n }, (_, i) => i);
    candidates.sort((a, b) => work[b] - work[a]);
  } else {
    const wantK =
      config.topK !== undefined && config.topK > 0 && xtcProb <= 0
        ? Math.min(config.topK, n)
        : Math.min(n, Math.max(config.topK ?? 0, 256));
    const floor = maxLogit - 24 * Math.max(temperature, 1);
    for (let i = 0; i < n; i++) {
      if (work[i] >= floor) candidates.push(i);
    }
    if (candidates.length === 0) candidates.push(bestId);
    if (candidates.length > wantK * 4) {
      // Partial top-K scan when floor kept too many flat logits
      const bestIds: number[] = [];
      const bestVals: number[] = [];
      for (let idx = 0; idx < candidates.length; idx++) {
        const id = candidates[idx];
        const v = work[id];
        if (bestIds.length < wantK || v > bestVals[bestVals.length - 1]) {
          let pos = bestVals.length;
          while (pos > 0 && v > bestVals[pos - 1]) pos--;
          bestIds.splice(pos, 0, id);
          bestVals.splice(pos, 0, v);
          if (bestIds.length > wantK) {
            bestIds.pop();
            bestVals.pop();
          }
        }
      }
      candidates = bestIds;
    } else {
      candidates.sort((a, b) => work[b] - work[a]);
    }
  }

  // 5. XTC (Exclude Top Choices above xtcThreshold with probability xtcProbability)
  if (xtcProb > 0 && candidates.length > 1 && rng() < xtcProb) {
    const cMax = work[candidates[0]];
    let sumExp = 0;
    const probs = new Float32Array(candidates.length);
    for (let i = 0; i < candidates.length; i++) {
      const e = Math.exp(work[candidates[i]] - cMax);
      probs[i] = e;
      sumExp += e;
    }
    const below: number[] = [];
    const above: number[] = [];
    for (let i = 0; i < candidates.length; i++) {
      if (probs[i] / Math.max(sumExp, 1e-30) >= xtcThreshold) {
        above.push(candidates[i]);
      } else {
        below.push(candidates[i]);
      }
    }
    if (above.length > 0) {
      if (below.length > 0) {
        candidates = below;
      } else {
        // Every candidate exceeded threshold; keep the least probable one so >= 1 remains
        candidates = [above[above.length - 1]];
      }
    }
  }

  // 6. Top-K
  if (config.topK !== undefined && config.topK > 0 && config.topK < candidates.length) {
    candidates = candidates.slice(0, config.topK);
  }

  // Greedy pick if temperature <= 0 after filtering (e.g. XTC + temp 0)
  if (temperature <= 0) {
    return { tokenId: candidates[0], logprob: 0, entropy };
  }

  // 7. Temperature scaling + Top-P nucleus + categorical draw
  const invTemp = 1 / temperature;
  const maxScaled = work[candidates[0]] * invTemp;
  const probs = new Float32Array(candidates.length);
  let sumExp = 0;
  for (let i = 0; i < candidates.length; i++) {
    const e = Math.exp(work[candidates[i]] * invTemp - maxScaled);
    probs[i] = e;
    sumExp += e;
  }

  let cutoff = candidates.length;
  let cumProb = 0;
  for (let i = 0; i < candidates.length; i++) {
    probs[i] /= Math.max(sumExp, 1e-30);
    cumProb += probs[i];
    if (cumProb >= topP && i >= 0) {
      cutoff = i + 1;
      break;
    }
  }

  let normSum = 0;
  for (let i = 0; i < cutoff; i++) normSum += probs[i];
  const r = rng() * normSum;
  let acc = 0;
  for (let i = 0; i < cutoff; i++) {
    acc += probs[i];
    if (r <= acc || i === cutoff - 1) {
      const p = probs[i] / Math.max(normSum, 1e-30);
      return {
        tokenId: candidates[i],
        logprob: Math.log(Math.max(p, 1e-12)),
        entropy,
      };
    }
  }

  return { tokenId: candidates[0], logprob: 0, entropy };
}

/**
 * Builds a token-level logitBias table from human word lists (ban = -100, magnet = +boost).
 * Encodes bare, leading-space, and capitalized variants so BPE word boundaries match cleanly.
 */
export function buildWordLogitBias(
  tokenizer: { encode(text: string, addBos?: boolean): number[] },
  banWords: string[],
  magnetWords: string[],
  magnetBoost = 4.0,
): Record<number, number> | undefined {
  const bias: Record<number, number> = {};
  const collectIds = (raw: string): number[] => {
    const w = raw.trim();
    if (!w) return [];
    const cap = w[0].toUpperCase() + w.slice(1);
    const low = w.toLowerCase();
    const variants = new Set([w, ` ${w}`, low, ` ${low}`, cap, ` ${cap}`]);
    const ids = new Set<number>();
    for (const v of variants) {
      const toks = tokenizer.encode(v, false);
      if (toks.length === 1) {
        ids.add(toks[0]);
      } else if (toks.length > 1 && v.startsWith(' ')) {
        // Also target the leading subword when banning multi-subword words.
        ids.add(toks[0]);
      }
    }
    return Array.from(ids);
  };

  for (const w of magnetWords) {
    for (const id of collectIds(w)) bias[id] = magnetBoost;
  }
  for (const w of banWords) {
    for (const id of collectIds(w)) bias[id] = -100;
  }
  return Object.keys(bias).length > 0 ? bias : undefined;
}
