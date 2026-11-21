import {
  dequantizeAlignedQ8Row,
  extractAlignedQ8Column,
  q8MatvecTransposeAdd,
} from './dequant.ts';
import {
  createRng,
  l2Norm,
  q8MatvecCPU,
  rmsnormCPU,
} from './reference.ts';
import type {
  AlignedQ8Tensor,
  ModelConfig,
  SteeringChannel,
} from './types.ts';

export interface AutopsyModelLike {
  readonly config: ModelConfig;
  readonly tokenizer: {
    encode(text: string, addBos?: boolean): number[];
    decodeTokenDisplay(id: number): string;
  };
  getLoRABaseWeights(): {
    outputNorm: Float32Array;
    outputWeight: AlignedQ8Tensor;
    layerFfnDowns: AlignedQ8Tensor[];
  };
  getTokenEmbdWeight(): AlignedQ8Tensor;
  scaleMlpNeuron(layer: number, neuronIndex: number, scale: number): void;
}

export interface ConceptNeuron {
  layer: number;
  neuronIndex: number;
  score: number;
  norm: number;
  promotedTokens: string[];
  suppressedTokens: string[];
  vector: Float32Array;
}

export interface SVDAxis {
  axisIndex: number;
  singularValue: number;
  positiveWords: string[];
  negativeWords: string[];
  vector: Float32Array;
}

export interface EmbeddingNeighbor {
  tokenId: number;
  text: string;
  similarity: number;
}

function projectDirectionToVocabWords(
  vec: Float32Array,
  outputNorm: Float32Array,
  outputWeight: AlignedQ8Tensor,
  rmsNormEps: number,
  tokenizer: { decodeTokenDisplay(id: number): string },
  topCount: number,
  bottomCount: number,
): { promoted: string[]; suppressed: string[] } {
  const normed = rmsnormCPU(vec, outputNorm, rmsNormEps);
  const logits = q8MatvecCPU(outputWeight, normed);
  const n = logits.length;

  const topIds: number[] = [];
  const topVals: number[] = [];
  const botIds: number[] = [];
  const botVals: number[] = [];

  for (let i = 0; i < n; i++) {
    const v = logits[i];
    if (topIds.length < topCount || v > topVals[topVals.length - 1]) {
      let pos = topVals.length;
      while (pos > 0 && v > topVals[pos - 1]) pos--;
      topIds.splice(pos, 0, i);
      topVals.splice(pos, 0, v);
      if (topIds.length > topCount) {
        topIds.pop();
        topVals.pop();
      }
    }
    if (botIds.length < bottomCount || v < botVals[botVals.length - 1]) {
      let pos = botVals.length;
      while (pos > 0 && v < botVals[pos - 1]) pos--;
      botIds.splice(pos, 0, i);
      botVals.splice(pos, 0, v);
      if (botIds.length > bottomCount) {
        botIds.pop();
        botVals.pop();
      }
    }
  }

  return {
    promoted: topIds.map((id) => tokenizer.decodeTokenDisplay(id)),
    suppressed: botIds.map((id) => tokenizer.decodeTokenDisplay(id)),
  };
}

/**
 * Searches real MLP `ffn_down` neurons directly from the model's weights by scoring
 * `W_down^T · w_q` against the unembedding row(s) for `queryText`, then reading out
 * each top neuron's promoted and suppressed vocabulary words.
 */
export function searchConceptNeurons(
  model: AutopsyModelLike,
  queryText: string,
  options: {
    topK?: number;
    layerStart?: number;
    layerEnd?: number;
    vocabTopK?: number;
  } = {},
): ConceptNeuron[] {
  const cfg = model.config;
  const topK = Math.max(1, options.topK ?? 12);
  const vocabTopK = Math.max(1, options.vocabTopK ?? 6);
  const layerStart = Math.max(0, options.layerStart ?? 0);
  const layerEnd = Math.min(cfg.nLayer - 1, options.layerEnd ?? cfg.nLayer - 1);

  const tokenIds = model.tokenizer.encode(queryText, false);
  if (tokenIds.length === 0) return [];

  const { outputNorm, outputWeight, layerFfnDowns } = model.getLoRABaseWeights();
  const wq = new Float32Array(cfg.nEmbd);
  const rowScratch = new Float32Array(cfg.nEmbd);
  for (const tid of tokenIds) {
    dequantizeAlignedQ8Row(outputWeight, tid, rowScratch);
    for (let i = 0; i < cfg.nEmbd; i++) wq[i] += rowScratch[i];
  }
  const invTok = 1 / tokenIds.length;
  for (let i = 0; i < cfg.nEmbd; i++) wq[i] *= invTok;
  // Normalize query vector and pre-select top raw dot candidates, then re-rank by
  // true cosine similarity so high-norm generic glue neurons don't drown out real concept neurons.
  const wqNorm = l2Norm(wq);
  if (wqNorm > 1e-12) {
    const invWq = 1 / wqNorm;
    for (let i = 0; i < cfg.nEmbd; i++) wq[i] *= invWq;
  }

  const poolSize = Math.max(topK * 8, 48);
  const pool: Array<{ layer: number; neuronIndex: number; rawDot: number }> = [];
  const scores = new Float32Array(cfg.nFf);

  for (let l = layerStart; l <= layerEnd; l++) {
    const ffnDown = layerFfnDowns[l];
    if (!ffnDown) continue;
    scores.fill(0);
    q8MatvecTransposeAdd(ffnDown, wq, scores);

    for (let j = 0; j < ffnDown.cols; j++) {
      const s = scores[j];
      if (pool.length < poolSize || s > pool[pool.length - 1].rawDot) {
        let pos = pool.length;
        while (pos > 0 && s > pool[pos - 1].rawDot) pos--;
        pool.splice(pos, 0, { layer: l, neuronIndex: j, rawDot: s });
        if (pool.length > poolSize) pool.pop();
      }
    }
  }

  const reranked = pool
    .map(({ layer, neuronIndex, rawDot }) => {
      const col = extractAlignedQ8Column(layerFfnDowns[layer], neuronIndex);
      const norm = l2Norm(col);
      const cosine = norm > 1e-12 ? rawDot / norm : 0;
      return { layer, neuronIndex, score: cosine, norm, col };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);

  return reranked.map(({ layer, neuronIndex, score, norm, col }) => {
    const vec = new Float32Array(col.length);
    if (norm > 1e-12) {
      const inv = 1 / norm;
      for (let i = 0; i < col.length; i++) vec[i] = col[i] * inv;
    }
    const { promoted, suppressed } = projectDirectionToVocabWords(
      vec,
      outputNorm,
      outputWeight,
      cfg.rmsNormEps,
      model.tokenizer,
      vocabTopK,
      4,
    );
    return {
      layer,
      neuronIndex,
      score,
      norm,
      promotedTokens: promoted,
      suppressedTokens: suppressed,
      vector: vec,
    };
  });
}

/**
 * Exact symmetric Jacobi eigensolver on a small p x p matrix (for Rayleigh-Ritz SVD).
 * Returns eigenvalues sorted descending and corresponding eigenvector columns.
 */
function jacobiEigenSymmetric(
  A: Float64Array,
  p: number,
): { values: Float64Array; vectors: Float64Array } {
  const M = A.slice();
  const V = new Float64Array(p * p);
  for (let i = 0; i < p; i++) V[i * p + i] = 1;

  for (let sweep = 0; sweep < 32; sweep++) {
    let maxOff = 0;
    for (let i = 0; i < p; i++) {
      for (let j = i + 1; j < p; j++) {
        const aij = M[i * p + j];
        if (Math.abs(aij) > maxOff) maxOff = Math.abs(aij);
        if (Math.abs(aij) < 1e-12) continue;

        const aii = M[i * p + i];
        const ajj = M[j * p + j];
        const tau = (ajj - aii) / (2 * aij);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        M[i * p + i] = aii - t * aij;
        M[j * p + j] = ajj + t * aij;
        M[i * p + j] = 0;
        M[j * p + i] = 0;

        for (let k = 0; k < p; k++) {
          if (k === i || k === j) continue;
          const mik = M[k * p + i];
          const mjk = M[k * p + j];
          const newI = c * mik - s * mjk;
          const newJ = s * mik + c * mjk;
          M[k * p + i] = newI;
          M[i * p + k] = newI;
          M[k * p + j] = newJ;
          M[j * p + k] = newJ;
        }
        for (let k = 0; k < p; k++) {
          const vki = V[k * p + i];
          const vkj = V[k * p + j];
          V[k * p + i] = c * vki - s * vkj;
          V[k * p + j] = s * vki + c * vkj;
        }
      }
    }
    if (maxOff < 1e-11) break;
  }

  const order = Array.from({ length: p }, (_, i) => i).sort(
    (a, b) => M[b * p + b] - M[a * p + a],
  );
  const values = new Float64Array(p);
  const vectors = new Float64Array(p * p);
  for (let col = 0; col < p; col++) {
    const srcCol = order[col];
    values[col] = Math.max(0, M[srcCol * p + srcCol]);
    for (let row = 0; row < p; row++) {
      vectors[row * p + col] = V[row * p + srcCol];
    }
  }
  return { values, vectors };
}

/**
 * Runs deterministic randomized subspace iteration + Rayleigh-Ritz SVD on `ffn_down`
 * of `layer` to extract the top-K orthogonal intrinsic singular directions and auto-label
 * each axis's +pole and -pole vocabulary words.
 */
export function extractWeightSVDAxes(
  model: AutopsyModelLike,
  layer: number,
  numAxes = 4,
): SVDAxis[] {
  const cfg = model.config;
  const { outputNorm, outputWeight, layerFfnDowns } = model.getLoRABaseWeights();
  const ffnDown = layerFfnDowns[layer];
  if (!ffnDown) {
    throw new Error(`Layer ${layer} out of range [0, ${cfg.nLayer})`);
  }

  const kMax = Math.max(1, Math.min(numAxes, cfg.nEmbd, ffnDown.cols));
  const p = Math.min(kMax + 4, cfg.nEmbd, ffnDown.cols);
  const rng = createRng(1009 + layer * 97);

  const orthonormalize = (cols: Float32Array[]) => {
    for (let j = 0; j < cols.length; j++) {
      const col = cols[j];
      for (let pass = 0; pass < 2; pass++) {
        for (let prev = 0; prev < j; prev++) {
          const q = cols[prev];
          let dot = 0;
          for (let i = 0; i < col.length; i++) dot += col[i] * q[i];
          for (let i = 0; i < col.length; i++) col[i] -= dot * q[i];
        }
      }
      const norm = l2Norm(col);
      if (norm > 1e-12) {
        const inv = 1 / norm;
        for (let i = 0; i < col.length; i++) col[i] *= inv;
      }
    }
  };

  const Q: Float32Array[] = Array.from({ length: p }, () => {
    const v = new Float32Array(cfg.nEmbd);
    for (let i = 0; i < cfg.nEmbd; i++) v[i] = rng() * 2 - 1;
    return v;
  });
  orthonormalize(Q);

  const vBuf = new Float32Array(ffnDown.cols);
  const uNext = new Float32Array(cfg.nEmbd);

  // Subspace iteration on W W^T
  for (let iter = 0; iter < 16; iter++) {
    for (let j = 0; j < p; j++) {
      vBuf.fill(0);
      q8MatvecTransposeAdd(ffnDown, Q[j], vBuf);
      q8MatvecCPU(ffnDown, vBuf, null, uNext);
      Q[j].set(uNext);
    }
    orthonormalize(Q);
  }

  // Rayleigh-Ritz projection: B_j = W^T Q_j, Gram matrix G[a, b] = B_a · B_b
  const B: Float32Array[] = Q.map((q) => {
    const b = new Float32Array(ffnDown.cols);
    q8MatvecTransposeAdd(ffnDown, q, b);
    return b;
  });

  const gram = new Float64Array(p * p);
  for (let a = 0; a < p; a++) {
    for (let b = a; b < p; b++) {
      let dot = 0;
      const ba = B[a];
      const bb = B[b];
      for (let i = 0; i < ba.length; i++) dot += ba[i] * bb[i];
      gram[a * p + b] = dot;
      gram[b * p + a] = dot;
    }
  }

  const { values, vectors } = jacobiEigenSymmetric(gram, p);
  const axes: SVDAxis[] = [];

  for (let axisIndex = 0; axisIndex < kMax; axisIndex++) {
    const u = new Float32Array(cfg.nEmbd);
    for (let r = 0; r < p; r++) {
      const coeff = vectors[r * p + axisIndex];
      const qr = Q[r];
      for (let i = 0; i < cfg.nEmbd; i++) u[i] += coeff * qr[i];
    }
    const norm = l2Norm(u);
    if (norm > 1e-12) {
      const inv = 1 / norm;
      for (let i = 0; i < cfg.nEmbd; i++) u[i] *= inv;
    }

    const singularValue = Math.sqrt(values[axisIndex]);
    const { promoted, suppressed } = projectDirectionToVocabWords(
      u,
      outputNorm,
      outputWeight,
      cfg.rmsNormEps,
      model.tokenizer,
      6,
      6,
    );

    axes.push({
      axisIndex,
      singularValue,
      positiveWords: promoted,
      negativeWords: suppressed,
      vector: u,
    });
  }

  return axes;
}

/**
 * Performs embedding-space vector arithmetic `sum(e(pos)) - sum(e(neg))` on `token_embd`
 * and returns top-K nearest vocabulary neighbors by cosine similarity.
 */
export function probeEmbeddingGeometry(
  model: AutopsyModelLike,
  positiveWords: string[],
  negativeWords: string[] = [],
  topK = 10,
): EmbeddingNeighbor[] {
  const tokenEmbd = model.getTokenEmbdWeight();
  const nEmbd = tokenEmbd.cols;
  const nVocab = tokenEmbd.rows;
  const query = new Float32Array(nEmbd);
  const rowScratch = new Float32Array(nEmbd);

  const accumulateWord = (word: string, sign: number) => {
    const ids = model.tokenizer.encode(word, false);
    if (ids.length === 0) return;
    const wordVec = new Float32Array(nEmbd);
    for (const id of ids) {
      dequantizeAlignedQ8Row(tokenEmbd, id, rowScratch);
      for (let i = 0; i < nEmbd; i++) wordVec[i] += rowScratch[i];
    }
    const norm = l2Norm(wordVec);
    if (norm <= 1e-12) return;
    const scale = sign / norm;
    for (let i = 0; i < nEmbd; i++) query[i] += wordVec[i] * scale;
  };

  for (const w of positiveWords) accumulateWord(w, 1);
  for (const w of negativeWords) accumulateWord(w, -1);

  const qNorm = l2Norm(query);
  if (qNorm <= 1e-12) return [];
  const invQ = 1 / qNorm;
  for (let i = 0; i < nEmbd; i++) query[i] *= invQ;

  const k = Math.max(1, Math.min(topK, nVocab));
  const best: EmbeddingNeighbor[] = [];

  for (let id = 0; id < nVocab; id++) {
    dequantizeAlignedQ8Row(tokenEmbd, id, rowScratch);
    let dot = 0;
    let rSq = 0;
    for (let i = 0; i < nEmbd; i++) {
      dot += query[i] * rowScratch[i];
      rSq += rowScratch[i] * rowScratch[i];
    }
    const sim = rSq > 1e-12 ? dot / Math.sqrt(rSq) : 0;

    if (best.length < k || sim > best[best.length - 1].similarity) {
      let pos = best.length;
      while (pos > 0 && sim > best[pos - 1].similarity) pos--;
      best.splice(pos, 0, {
        tokenId: id,
        text: model.tokenizer.decodeTokenDisplay(id),
        similarity: sim,
      });
      if (best.length > k) best.pop();
    }
  }

  return best;
}

/**
 * Converts an intrinsic ConceptNeuron into a ready-to-mount SteeringChannel.
 */
export function neuronToSteeringChannel(
  neuron: ConceptNeuron,
  nLayer: number,
): SteeringChannel {
  const d = neuron.vector.length;
  const vectors: Float32Array[] = Array.from({ length: nLayer }, (_, l) =>
    l === neuron.layer ? neuron.vector.slice() : new Float32Array(d),
  );
  const separability = new Array<number>(nLayer).fill(0);
  if (neuron.layer >= 0 && neuron.layer < nLayer) {
    separability[neuron.layer] = Math.abs(neuron.score);
  }
  const topWord = neuron.promotedTokens[0]?.trim() || `N${neuron.neuronIndex}`;
  const oppWord = neuron.suppressedTokens[0]?.trim() || 'Suppress';
  return {
    id: `neuron-L${neuron.layer}-${neuron.neuronIndex}`,
    label: `L${neuron.layer}·N${neuron.neuronIndex} (${topWord})`,
    leftLabel: oppWord,
    rightLabel: topWord,
    alpha: 1.5,
    mode: 'add',
    layerStart: neuron.layer,
    layerEnd: neuron.layer,
    normPreserve: true,
    vectors,
    separability,
    source: 'minted',
  };
}

/**
 * Converts an intrinsic weight SVD axis into a ready-to-mount SteeringChannel.
 */
export function svdAxisToSteeringChannel(
  axis: SVDAxis,
  layer: number,
  nLayer: number,
): SteeringChannel {
  const d = axis.vector.length;
  const vectors: Float32Array[] = Array.from({ length: nLayer }, (_, l) =>
    l === layer ? axis.vector.slice() : new Float32Array(d),
  );
  const separability = new Array<number>(nLayer).fill(0);
  if (layer >= 0 && layer < nLayer) {
    separability[layer] = axis.singularValue;
  }
  const posWord = axis.positiveWords[0]?.trim() || `+Axis ${axis.axisIndex}`;
  const negWord = axis.negativeWords[0]?.trim() || `-Axis ${axis.axisIndex}`;
  return {
    id: `svd-L${layer}-${axis.axisIndex}`,
    label: `L${layer}·SVD#${axis.axisIndex} (${posWord})`,
    leftLabel: negWord,
    rightLabel: posWord,
    alpha: 1.5,
    mode: 'add',
    layerStart: layer,
    layerEnd: layer,
    normPreserve: true,
    vectors,
    separability,
    source: 'minted',
  };
}
