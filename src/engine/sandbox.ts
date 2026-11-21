import {
  degradeAlignedQ8Matrix,
  dequantizeAlignedQ8Row,
  pruneAlignedQ8MatrixWanda,
} from './dequant.ts';
import {
  computeDLAFromDeltas,
  shouldApplyChannelAtLayer,
  topKTokensFromLogits,
} from './reference.ts';
import type {
  ActivationPatchResult,
  AlignedQ8Tensor,
  DLAEntry,
  ForwardOptions,
  ForwardResult,
  ModelConfig,
  SteeringChannel,
  SurgeryConfig,
  WandaPruneOptions,
  WandaPruneResult,
} from './types.ts';

export {
  computeDLAFromDeltas,
  degradeAlignedQ8Matrix,
  pruneAlignedQ8MatrixWanda,
  shouldApplyChannelAtLayer,
};

export interface SandboxModelLike {
  readonly config: ModelConfig;
  readonly tokenizer: {
    decodeTokenDisplay(id: number): string;
  };
  resetKV(): void;
  forwardToken(
    tokenId: number,
    pos: number,
    channels?: SteeringChannel[],
    options?: ForwardOptions,
  ): Promise<ForwardResult>;
  extractHiddenStates(tokenIds: number[]): Promise<Float32Array[]>;
  getLoRABaseWeights(): {
    outputNorm: Float32Array;
    outputWeight: AlignedQ8Tensor;
    layerFfnDowns: AlignedQ8Tensor[];
  };
  getTokenEmbeddingRow?(tokenId: number): Float32Array;
  pruneWeightsWanda(
    attnInputNorms: Float32Array[],
    ffnInputNorms: Float32Array[],
    options: WandaPruneOptions,
  ): WandaPruneResult;
}

/**
 * Activation Patching (Prompt A -> Prompt B causal residual transplant):
 * Extracts per-layer residual states on Prompt A, runs Prompt B unpatched for
 * baseline top-5 logits, then runs Prompt B patching residual states for layers
 * [patchStart, patchEnd] on the final token position.
 */
export async function runActivationPatch(
  model: SandboxModelLike,
  promptATokens: number[],
  promptBTokens: number[],
  options: {
    patchStart: number;
    patchEnd: number;
    targetTokenId?: number;
  },
): Promise<ActivationPatchResult> {
  if (promptATokens.length === 0 || promptBTokens.length === 0) {
    throw new Error('Prompt A and Prompt B token sequences must be non-empty');
  }

  const nLayer = model.config.nLayer;
  const patchStart = Math.max(0, Math.min(nLayer - 1, options.patchStart));
  const patchEnd = Math.max(patchStart, Math.min(nLayer - 1, options.patchEnd));

  // 1. Run Prompt A to extract per-layer hidden states and Prompt A's top token
  model.resetKV();
  let statesA: Float32Array[] = [];
  let logitsA: Float32Array | null = null;
  for (let i = 0; i < promptATokens.length; i++) {
    const isLast = i === promptATokens.length - 1;
    const res = await model.forwardToken(promptATokens[i], i, undefined, {
      skipLogits: !isLast,
      captureHiddenStates: isLast,
    });
    if (isLast) {
      statesA = res.hiddenStates ?? [];
      logitsA = res.logits;
    }
  }
  if (statesA.length === 0) {
    statesA = await model.extractHiddenStates(promptATokens);
  }

  const patchMap = new Map<number, Float32Array>();
  for (let l = patchStart; l <= patchEnd; l++) {
    if (statesA[l]) patchMap.set(l, statesA[l]);
  }

  // 2. Run Prompt B unpatched (baseline)
  model.resetKV();
  let baseLogits: Float32Array | null = null;
  for (let i = 0; i < promptBTokens.length; i++) {
    const isLast = i === promptBTokens.length - 1;
    const res = await model.forwardToken(promptBTokens[i], i, undefined, {
      skipLogits: !isLast,
    });
    if (isLast) baseLogits = res.logits;
  }
  if (!baseLogits) {
    throw new Error('Failed to obtain baseline logits for Prompt B');
  }

  // 3. Run Prompt B patched at [patchStart, patchEnd] on final token position
  model.resetKV();
  let patchedLogits: Float32Array | null = null;
  for (let i = 0; i < promptBTokens.length; i++) {
    const isLast = i === promptBTokens.length - 1;
    const res = await model.forwardToken(
      promptBTokens[i],
      i,
      undefined,
      isLast ? { patchResidual: patchMap } : { skipLogits: true },
    );
    if (isLast) patchedLogits = res.logits;
  }
  if (!patchedLogits) {
    throw new Error('Failed to obtain patched logits for Prompt B');
  }

  let targetId = options.targetTokenId;
  if (targetId === undefined) {
    const refLogits = logitsA ?? patchedLogits;
    targetId = 0;
    let best = refLogits[0];
    for (let i = 1; i < refLogits.length; i++) {
      if (refLogits[i] > best) {
        best = refLogits[i];
        targetId = i;
      }
    }
  }

  return {
    promptBBaseTop: topKTokensFromLogits(baseLogits, 5, model.tokenizer),
    promptBPatchedTop: topKTokensFromLogits(patchedLogits, 5, model.tokenizer),
    targetDeltaLogit: patchedLogits[targetId] - baseLogits[targetId],
    patchStart,
    patchEnd,
  };
}

/**
 * Direct Logit Attribution (DLA): decomposes the final logit for `tokenId`
 * (defaults to argmax token) into per-layer attention and MLP contributions
 * dotted with the RMSNorm-scaled unembedding row W_out[tokenId].
 */
export async function computeDirectLogitAttribution(
  model: SandboxModelLike,
  tokenIds: number[],
  options: {
    tokenId?: number;
    channels?: SteeringChannel[];
    surgery?: SurgeryConfig;
  } = {},
): Promise<{
  tokenId: number;
  tokenText: string;
  targetLogit: number;
  embedContribution: number;
  entries: DLAEntry[];
}> {
  if (tokenIds.length === 0) {
    throw new Error('tokenIds must not be empty');
  }

  model.resetKV();
  let lastRes: ForwardResult | null = null;
  for (let i = 0; i < tokenIds.length; i++) {
    const isLast = i === tokenIds.length - 1;
    lastRes = await model.forwardToken(tokenIds[i], i, options.channels, {
      skipLogits: !isLast,
      captureDLA: isLast,
      dlaTokenId: options.tokenId,
      surgery: options.surgery,
    });
  }
  if (!lastRes || !lastRes.dla) {
    throw new Error('Model did not return DLA entries');
  }

  let targetId = options.tokenId;
  if (targetId === undefined) {
    targetId = 0;
    let best = lastRes.logits[0];
    for (let i = 1; i < lastRes.logits.length; i++) {
      if (lastRes.logits[i] > best) {
        best = lastRes.logits[i];
        targetId = i;
      }
    }
  }

  const targetLogit = lastRes.logits[targetId];
  let embedContribution = 0;

  if (model.getTokenEmbeddingRow && lastRes.preOutputNorm) {
    const hEmbed = model.getTokenEmbeddingRow(tokenIds[tokenIds.length - 1]);
    const hFinal = lastRes.preOutputNorm;
    const { outputNorm, outputWeight } = model.getLoRABaseWeights();
    const nEmbd = hFinal.length;
    let sumSq = 0;
    for (let i = 0; i < nEmbd; i++) sumSq += hFinal[i] * hFinal[i];
    const invRms = 1 / Math.sqrt(sumSq / nEmbd + model.config.rmsNormEps);
    const wOutRow = dequantizeAlignedQ8Row(outputWeight, targetId);
    for (let i = 0; i < nEmbd; i++) {
      embedContribution += invRms * outputNorm[i] * wOutRow[i] * hEmbed[i];
    }
  } else {
    let layerSum = 0;
    for (const e of lastRes.dla) layerSum += e.total;
    embedContribution = targetLogit - layerSum;
  }

  return {
    tokenId: targetId,
    tokenText: model.tokenizer.decodeTokenDisplay(targetId),
    targetLogit,
    embedContribution,
    entries: lastRes.dla,
  };
}

/**
 * Runs calibration tokens through the model to accumulate per-channel input L2 norms
 * ||X_j||_2 on attn_output and ffn_down inputs, then prunes bottom `sparsity` fraction
 * (clamped 0..0.6) per row by Wanda score |W_{ij}| * ||X_j||_2.
 */
export async function pruneModelWeightsWanda(
  model: SandboxModelLike,
  calibrationTokens: number[],
  options: WandaPruneOptions,
): Promise<WandaPruneResult> {
  if (calibrationTokens.length === 0) {
    throw new Error('calibrationTokens must not be empty');
  }

  const cfg = model.config;
  const qDim = cfg.nHead * cfg.headDim;
  const attnSq = Array.from({ length: cfg.nLayer }, () => new Float64Array(qDim));
  const ffnSq = Array.from(
    { length: cfg.nLayer },
    () => new Float64Array(cfg.nFf),
  );

  model.resetKV();
  for (let i = 0; i < calibrationTokens.length; i++) {
    const res = await model.forwardToken(calibrationTokens[i], i, undefined, {
      skipLogits: true,
      captureAttnOuts: true,
      captureFfnMids: true,
    });
    for (let l = 0; l < cfg.nLayer; l++) {
      const aIn = res.attnOuts?.[l] ?? res.hiddenStates?.[l];
      if (aIn) {
        const len = Math.min(qDim, aIn.length);
        for (let j = 0; j < len; j++) attnSq[l][j] += aIn[j] * aIn[j];
      }
      const fIn = res.ffnMids?.[l];
      if (fIn) {
        const len = Math.min(cfg.nFf, fIn.length);
        for (let j = 0; j < len; j++) ffnSq[l][j] += fIn[j] * fIn[j];
      }
    }
  }

  const attnNorms = attnSq.map((sq) => {
    const out = new Float32Array(sq.length);
    for (let j = 0; j < sq.length; j++) out[j] = Math.sqrt(sq[j]);
    return out;
  });
  const ffnNorms = ffnSq.map((sq) => {
    const out = new Float32Array(sq.length);
    for (let j = 0; j < sq.length; j++) out[j] = Math.sqrt(sq[j]);
    return out;
  });

  return model.pruneWeightsWanda(attnNorms, ffnNorms, options);
}
