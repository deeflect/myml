import { describe, expect, it } from 'vitest';
import {
  GGMLType,
  GGUFValueType,
  ReferenceModel,
  SAE_PRESETS,
  SparseAutoencoder,
  blendSteeringChannels,
  computeDirectLogitAttribution,
  computeEntropyMetrics,
  computeSurpriseHeatmap,
  cosineSimilarity,
  createLoRAAdapter,
  createRng,
  createSyntheticSAE,
  degradeAlignedQ8Matrix,
  evaluateDatasetPairs,
  extractAlignedQ8Column,
  extractWeightSVDAxes,
  f32ToBf16,
  f32ToF16,
  fetchNeuronpediaFeatureLabel,
  l2Norm,
  loadSAEFromSafetensors,
  mergeLoRAAdapters,
  neuronToSteeringChannel,
  parseDatasetText,
  parseSafetensors,
  probeEmbeddingGeometry,
  pruneModelWeightsWanda,
  repackFloat32ToAlignedQ8,
  runActivationPatch,
  sampleTokenAdvanced,
  searchConceptNeurons,
  svdAxisToSteeringChannel,
  writeGGUFv3,
  type GGUFWriteKV,
  type GGUFWriteTensor,
  type SteeringChannel,
} from '../src/engine/index.ts';

// ---------------------------------------------------------------------------
// Deterministic synthetic GGUF fixture builder
// ---------------------------------------------------------------------------

function makeDeterministicF32(
  length: number,
  seed: number,
  scale = 0.25,
): Float32Array {
  const arr = new Float32Array(length);
  let s = seed >>> 0;
  for (let i = 0; i < length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    arr[i] = ((s / 4294967296) * 2 - 1) * scale;
  }
  return arr;
}

function f32Bytes(arr: Float32Array): Uint8Array {
  return new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
}

function buildMiniModel(options: {
  nEmbd?: number;
  nLayer?: number;
  nHead?: number;
  nHeadKv?: number;
  nFf?: number;
  seed?: number;
  customTokenEmbd?: Float32Array;
  customFfnDown?: Record<number, Float32Array>;
} = {}): ReferenceModel {
  const arch = 'llama';
  const nEmbd = options.nEmbd ?? 32;
  const nLayer = options.nLayer ?? 3;
  const nHead = options.nHead ?? 4;
  const nHeadKv = options.nHeadKv ?? 2;
  const headDim = nEmbd / nHead;
  const nFf = options.nFf ?? 64;
  const tokens = [
    '<|endoftext|>',
    '<|im_start|>',
    '<|im_end|>',
    'hello',
    'Ġworld',
    'Ġking',
    'Ġqueen',
    'Ġman',
    'Ġwoman',
    'Ġparis',
    'Ġfrance',
    'a',
    'b',
    'c',
    'd',
    '\n',
  ];
  const nVocab = tokens.length;
  const tokenTypes = tokens.map((t) => (t.startsWith('<|') ? 3 : 1));
  let seed = options.seed ?? 4242;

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
        'h e', 'he l', 'hel l', 'hell o',
        'Ġ w', 'Ġw o', 'Ġwo r', 'Ġwor l', 'Ġworl d',
        'Ġ k', 'Ġk i', 'Ġki n', 'Ġkin g',
        'Ġ q', 'Ġq u', 'Ġqu e', 'Ġque e', 'Ġquee n',
        'Ġ m', 'Ġm a', 'Ġma n',
        'Ġwo m', 'Ġwom a', 'Ġwoma n',
        'Ġ p', 'Ġp a', 'Ġpa r', 'Ġpar i', 'Ġpari s',
        'Ġ f', 'Ġf r', 'Ġfr a', 'Ġfra n', 'Ġfran c', 'Ġfranc e',
      ],
    },
    { key: 'tokenizer.ggml.bos_token_id', type: GGUFValueType.UINT32, value: 1 },
    { key: 'tokenizer.ggml.eos_token_id', type: GGUFValueType.UINT32, value: 0 },
  ];

  const qDim = nHead * headDim;
  const kvDim = nHeadKv * headDim;
  const embdData =
    options.customTokenEmbd ?? makeDeterministicF32(nVocab * nEmbd, ++seed, 0.5);

  const tensors: GGUFWriteTensor[] = [
    {
      name: 'token_embd.weight',
      dims: [nEmbd, nVocab],
      type: GGMLType.F32,
      data: f32Bytes(embdData),
    },
    {
      name: 'output_norm.weight',
      dims: [nEmbd],
      type: GGMLType.F32,
      data: f32Bytes(new Float32Array(nEmbd).fill(1)),
    },
  ];

  for (let l = 0; l < nLayer; l++) {
    const p = `blk.${l}`;
    const ffnDown =
      options.customFfnDown?.[l] ??
      makeDeterministicF32(nEmbd * nFf, ++seed, 0.25);
    tensors.push(
      {
        name: `${p}.attn_norm.weight`,
        dims: [nEmbd],
        type: GGMLType.F32,
        data: f32Bytes(new Float32Array(nEmbd).fill(1)),
      },
      {
        name: `${p}.attn_q.weight`,
        dims: [nEmbd, qDim],
        type: GGMLType.F32,
        data: f32Bytes(makeDeterministicF32(qDim * nEmbd, ++seed, 0.25)),
      },
      {
        name: `${p}.attn_k.weight`,
        dims: [nEmbd, kvDim],
        type: GGMLType.F32,
        data: f32Bytes(makeDeterministicF32(kvDim * nEmbd, ++seed, 0.25)),
      },
      {
        name: `${p}.attn_v.weight`,
        dims: [nEmbd, kvDim],
        type: GGMLType.F32,
        data: f32Bytes(makeDeterministicF32(kvDim * nEmbd, ++seed, 0.25)),
      },
      {
        name: `${p}.attn_output.weight`,
        dims: [qDim, nEmbd],
        type: GGMLType.F32,
        data: f32Bytes(makeDeterministicF32(nEmbd * qDim, ++seed, 0.25)),
      },
      {
        name: `${p}.ffn_norm.weight`,
        dims: [nEmbd],
        type: GGMLType.F32,
        data: f32Bytes(new Float32Array(nEmbd).fill(1)),
      },
      {
        name: `${p}.ffn_gate.weight`,
        dims: [nEmbd, nFf],
        type: GGMLType.F32,
        data: f32Bytes(makeDeterministicF32(nFf * nEmbd, ++seed, 0.25)),
      },
      {
        name: `${p}.ffn_up.weight`,
        dims: [nEmbd, nFf],
        type: GGMLType.F32,
        data: f32Bytes(makeDeterministicF32(nFf * nEmbd, ++seed, 0.25)),
      },
      {
        name: `${p}.ffn_down.weight`,
        dims: [nFf, nEmbd],
        type: GGMLType.F32,
        data: f32Bytes(ffnDown),
      },
    );
  }

  const buf = writeGGUFv3(kvs, tensors);
  return ReferenceModel.fromBuffer(
    buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer,
  );
}

function buildSafetensorsBinary(
  specs: Array<{
    name: string;
    dtype: 'F32' | 'F16' | 'BF16';
    shape: number[];
    values: Float32Array;
  }>,
  metadata: Record<string, string> = {},
): Uint8Array {
  const header: Record<string, unknown> = { __metadata__: metadata };
  const chunks: Uint8Array[] = [];
  let offset = 0;

  for (const s of specs) {
    let raw: Uint8Array;
    if (s.dtype === 'F32') {
      raw = new Uint8Array(s.values.length * 4);
      const dv = new DataView(raw.buffer);
      for (let i = 0; i < s.values.length; i++) dv.setFloat32(i * 4, s.values[i], true);
    } else if (s.dtype === 'F16') {
      raw = new Uint8Array(s.values.length * 2);
      const dv = new DataView(raw.buffer);
      for (let i = 0; i < s.values.length; i++) dv.setUint16(i * 2, f32ToF16(s.values[i]), true);
    } else {
      raw = new Uint8Array(s.values.length * 2);
      const dv = new DataView(raw.buffer);
      for (let i = 0; i < s.values.length; i++) dv.setUint16(i * 2, f32ToBf16(s.values[i]), true);
    }
    header[s.name] = {
      dtype: s.dtype,
      shape: s.shape,
      data_offsets: [offset, offset + raw.byteLength],
    };
    chunks.push(raw);
    offset += raw.byteLength;
  }

  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + headerBytes.byteLength + offset);
  const dv = new DataView(out.buffer);
  dv.setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);
  let cursor = 8 + headerBytes.byteLength;
  for (const c of chunks) {
    out.set(c, cursor);
    cursor += c.byteLength;
  }
  return out;
}

// ---------------------------------------------------------------------------
// 1. Sampler Lab + Entropix
// ---------------------------------------------------------------------------

describe('Entropix entropy metrics & advanced sampler', () => {
  it('classifies all 4 Entropix regimes accurately (flowing, branching, uncertain, resampling)', () => {
    // 1. Sharp peak -> low H, low V -> flowing
    const flowingLogits = new Float32Array([12, 0, 0, 0, 0, 0, 0, 0]);
    const mFlow = computeEntropyMetrics(flowingLogits);
    expect(mFlow.state).toBe('flowing');
    expect(mFlow.topProb).toBeGreaterThan(0.99);
    expect(mFlow.entropy).toBeLessThan(0.1);

    // 2. Confident peak + thin tail -> low H (<1 bit), high V (>=0.8) -> branching
    const pBranch = [0.9, ...new Array(20).fill(0.005)];
    const branchingLogits = Float32Array.from(pBranch.map((p) => Math.log(p)));
    const mBranch = computeEntropyMetrics(branchingLogits);
    expect(mBranch.state).toBe('branching');
    expect(mBranch.entropy).toBeLessThan(1.0);
    expect(mBranch.varentropy).toBeGreaterThanOrEqual(0.8);

    // 3. Uniform over 8 tokens -> H = 3.0 bits, V = 0 -> uncertain
    const uniformLogits = new Float32Array(8).fill(0);
    const mUncertain = computeEntropyMetrics(uniformLogits);
    expect(mUncertain.state).toBe('uncertain');
    expect(mUncertain.entropy).toBeCloseTo(3.0, 4);
    expect(mUncertain.varentropy).toBeCloseTo(0, 4);

    // 4. Two competing peaks + long tail -> high H, high V -> resampling
    const pResample = [0.45, 0.35, ...new Array(20).fill(0.01)];
    const resampleLogits = Float32Array.from(pResample.map((p) => Math.log(p)));
    const mResample = computeEntropyMetrics(resampleLogits);
    expect(mResample.state).toBe('resampling');
    expect(mResample.entropy).toBeGreaterThanOrEqual(1.0);
    expect(mResample.varentropy).toBeGreaterThanOrEqual(0.8);
  });

  it('enforces Min-P, Top-nσ, DRY repetition penalty, and XTC exclusion', () => {
    // Min-P: p = [0.7, 0.2, 0.05, 0.05]; minP = 0.2 -> threshold 0.14 keeps only tokens 0 & 1
    const logitsMinP = Float32Array.from([0.7, 0.2, 0.05, 0.05].map((p) => Math.log(p)));
    const rng = createRng(7);
    const seenMinP = new Set<number>();
    for (let i = 0; i < 60; i++) {
      const { tokenId } = sampleTokenAdvanced(
        logitsMinP,
        { temperature: 1.0, topP: 1.0, minP: 0.2 },
        undefined,
        rng,
      );
      seenMinP.add(tokenId);
    }
    expect([...seenMinP].every((t) => t === 0 || t === 1)).toBe(true);

    // Top-nσ: one strong outlier + cluster of low logits -> only top token survives small n
    const logitsSigma = new Float32Array([10, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    for (let i = 0; i < 20; i++) {
      const { tokenId } = sampleTokenAdvanced(
        logitsSigma,
        { temperature: 2.0, topP: 1.0, topNSigma: 1.0 },
        undefined,
        rng,
      );
      expect(tokenId).toBe(0);
    }

    // DRY: repeating sequence [1, 2, 3, 1, 2, 3] penalizes token 1 strongly
    const logitsDry = new Float32Array([0, 5.0, 4.5, 0]);
    const recent = [1, 2, 3, 1, 2, 3];
    const withoutDry = sampleTokenAdvanced(
      logitsDry,
      { temperature: 0 },
      recent,
      rng,
    );
    expect(withoutDry.tokenId).toBe(1);
    const withDry = sampleTokenAdvanced(
      logitsDry,
      { temperature: 0, dryMultiplier: 2.0, dryBase: 1.75, dryAllowedLength: 2 },
      recent,
      rng,
    );
    expect(withDry.tokenId).toBe(2);

    // XTC: excludes top choice above xtcThreshold with prob 1.0 while keeping >= 1 token
    const logitsXtc = Float32Array.from([0.8, 0.15, 0.05].map((p) => Math.log(p)));
    for (let i = 0; i < 20; i++) {
      const { tokenId } = sampleTokenAdvanced(
        logitsXtc,
        { temperature: 1.0, topP: 1.0, xtcProbability: 1.0, xtcThreshold: 0.5 },
        undefined,
        rng,
      );
      expect(tokenId).not.toBe(0);
    }
  });

  it('populates step.entropy and honors options.sampler in ReferenceModel.generateStream', async () => {
    const model = buildMiniModel();
    const steps = [];
    for await (const s of model.generateStream([3, 4], [], {
      maxTokens: 4,
      seed: 11,
      sampler: { temperature: 0.8, minP: 0.05, entropixEnabled: true },
    })) {
      steps.push(s);
    }
    expect(steps.length).toBeGreaterThan(0);
    for (const s of steps) {
      expect(s.entropy).toBeDefined();
      expect(s.entropy!.entropy).toBeGreaterThanOrEqual(0);
      expect(['flowing', 'branching', 'uncertain', 'resampling']).toContain(
        s.entropy!.state,
      );
    }
  });
});

// ---------------------------------------------------------------------------
// 2. CAST conditional steering, Activation Patching, DLA, Lobotomy, Wanda
// ---------------------------------------------------------------------------

describe('Sandbox causal & weight surgery capabilities', () => {
  it('CAST conditional steering fires only when cosine(h_l, conditionVec) >= threshold', async () => {
    const model = buildMiniModel();
    const states = await model.extractHiddenStates([3, 4]);
    const h1 = states[1];
    const d = h1.length;

    const steerVec = new Float32Array(d);
    steerVec[0] = 1;
    const negH1 = Float32Array.from(h1, (v) => -v);

    model.resetKV();
    const baseRes = await model.forwardToken(3, 0);
    const baseRes2 = await model.forwardToken(4, 1);

    // Condition vector aligned with h1 (cosine == 1.0 >= 0.5) -> fires!
    const chFires: SteeringChannel = {
      id: 'cast-on',
      label: 'CAST On',
      leftLabel: 'Off',
      rightLabel: 'On',
      alpha: 3.0,
      mode: 'add',
      layerStart: 1,
      layerEnd: 1,
      normPreserve: false,
      vectors: [new Float32Array(d), steerVec, new Float32Array(d)],
      separability: [0, 1, 0],
      source: 'minted',
      conditionVectors: [new Float32Array(d), h1, new Float32Array(d)],
      conditionThreshold: 0.5,
    };

    // Condition vector opposite to h1 (cosine == -1.0 < 0.5) -> blocked!
    const chBlocked: SteeringChannel = {
      ...chFires,
      id: 'cast-off',
      conditionVectors: [new Float32Array(d), negH1, new Float32Array(d)],
      conditionThreshold: 0.5,
    };

    model.resetKV();
    await model.forwardToken(3, 0, [chBlocked]);
    const blockedRes = await model.forwardToken(4, 1, [chBlocked]);

    model.resetKV();
    await model.forwardToken(3, 0, [chFires]);
    const firedRes = await model.forwardToken(4, 1, [chFires]);

    // Blocked must match base exactly
    expect(baseRes.logits.length).toBe(blockedRes.logits.length);
    for (let i = 0; i < baseRes2.logits.length; i++) {
      expect(blockedRes.logits[i]).toBeCloseTo(baseRes2.logits[i], 5);
    }

    // Fired must diverge significantly from base
    let maxDiff = 0;
    for (let i = 0; i < baseRes2.logits.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(firedRes.logits[i] - baseRes2.logits[i]));
    }
    expect(maxDiff).toBeGreaterThan(0.05);
  });

  it('Activation Patching transplants Prompt A residual into Prompt B shifting logits toward A', async () => {
    const model = buildMiniModel();
    const promptA = [3, 5, 9];
    const promptB = [4, 7, 11];

    // Capture Prompt A's exact top token
    model.resetKV();
    let logitsA!: Float32Array;
    for (let i = 0; i < promptA.length; i++) {
      logitsA = (await model.forwardToken(promptA[i], i)).logits;
    }
    let topA = 0;
    for (let i = 1; i < logitsA.length; i++) {
      if (logitsA[i] > logitsA[topA]) topA = i;
    }

    // Patching final layer (layer 2) makes Prompt B's final residual identical to Prompt A's
    const fullPatch = await runActivationPatch(model, promptA, promptB, {
      patchStart: 0,
      patchEnd: 2,
      targetTokenId: topA,
    });
    expect(fullPatch.promptBBaseTop.length).toBe(5);
    expect(fullPatch.promptBPatchedTop.length).toBe(5);
    expect(fullPatch.promptBPatchedTop[0].id).toBe(topA);
    expect(fullPatch.patchStart).toBe(0);
    expect(fullPatch.patchEnd).toBe(2);

    // Partial middle-layer patch also measurably alters Prompt B logits
    const midPatch = await runActivationPatch(model, promptA, promptB, {
      patchStart: 1,
      patchEnd: 1,
      targetTokenId: topA,
    });
    expect(Math.abs(midPatch.targetDeltaLogit)).toBeGreaterThan(1e-4);
  });

  it('Direct Logit Attribution sums cleanly to final logit and identifies dominant layer', async () => {
    // Boost layer 1's ffn_down to make it the clearly dominant contributor
    const boostedDown = makeDeterministicF32(32 * 64, 999, 2.5);
    const model = buildMiniModel({ customFfnDown: { 1: boostedDown } });

    const dla = await computeDirectLogitAttribution(model, [3, 4, 5]);
    expect(dla.entries.length).toBe(3);

    const layerSum = dla.entries.reduce((s, e) => s + e.total, 0);
    expect(dla.embedContribution + layerSum).toBeCloseTo(dla.targetLogit, 3);

    for (const e of dla.entries) {
      expect(e.total).toBeCloseTo(e.attnContribution + e.mlpContribution, 5);
    }

    // Layer 1 has the largest absolute contribution due to boosted ffn_down
    const dominant = dla.entries.reduce((best, cur) =>
      Math.abs(cur.total) > Math.abs(best.total) ? cur : best,
    );
    expect(dominant.layer).toBe(1);
  });

  it('Live Lobotomy bit-degradation degrades 2-bit more than 4-bit and restores 100% cleanly', async () => {
    const model = buildMiniModel();
    model.resetKV();
    const origLogits = (await model.forwardToken(3, 0)).logits.slice();

    const r4 = model.degradeLayerWeights(4);
    expect(r4.bits).toBe(4);
    expect(r4.layersModified).toBe(3);
    expect(r4.mutatedWeightFraction).toBeGreaterThan(0);

    const r2 = model.degradeLayerWeights(2);
    expect(r2.bits).toBe(2);
    expect(r2.meanAbsError).toBeGreaterThan(r4.meanAbsError);

    model.resetKV();
    const degradedLogits = (await model.forwardToken(3, 0)).logits;
    let diff = 0;
    for (let i = 0; i < origLogits.length; i++) {
      diff = Math.max(diff, Math.abs(degradedLogits[i] - origLogits[i]));
    }
    expect(diff).toBeGreaterThan(1e-3);

    // Direct matrix check for 1-bit vs 4-bit
    const mat = repackFloat32ToAlignedQ8(makeDeterministicF32(32 * 32, 77, 1.0), 32, 32);
    const { meanAbsError: err1 } = degradeAlignedQ8Matrix(mat, 1);
    expect(err1).toBeGreaterThan(0.1);

    // Restore weights must revert logits identically
    const restoredCount = model.restoreWeights();
    expect(restoredCount).toBe(3 * 7);
    model.resetKV();
    const afterRestore = (await model.forwardToken(3, 0)).logits;
    for (let i = 0; i < origLogits.length; i++) {
      expect(afterRestore[i]).toBeCloseTo(origLogits[i], 6);
    }
  });

  it('Wanda pruning hits target sparsity on attn_output & ffn_down and restores cleanly', async () => {
    const model = buildMiniModel();
    model.resetKV();
    const origLogits = (await model.forwardToken(3, 0)).logits.slice();

    const res = await pruneModelWeightsWanda(model, [3, 4, 5, 6], {
      sparsity: 0.5,
      layerStart: 0,
      layerEnd: 2,
    });
    expect(res.targetSparsity).toBeCloseTo(0.5, 5);
    expect(res.actualSparsity).toBeCloseTo(0.5, 2);
    expect(res.layersModified).toBe(3);
    expect(res.zeroedWeights).toBeGreaterThan(0);
    expect(res.totalScoredWeights).toBeGreaterThan(res.zeroedWeights);

    model.resetKV();
    const prunedLogits = (await model.forwardToken(3, 0)).logits;
    let maxDiff = 0;
    for (let i = 0; i < origLogits.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(prunedLogits[i] - origLogits[i]));
    }
    expect(maxDiff).toBeGreaterThan(1e-3);

    // Sparsity clamping at 0.6
    const clamped = await pruneModelWeightsWanda(model, [3, 4], { sparsity: 0.95 });
    expect(clamped.targetSparsity).toBeCloseTo(0.6, 5);

    // Exact restoration
    expect(model.restoreWeights()).toBe(6);
    model.resetKV();
    const restoredLogits = (await model.forwardToken(3, 0)).logits;
    for (let i = 0; i < origLogits.length; i++) {
      expect(restoredLogits[i]).toBeCloseTo(origLogits[i], 6);
    }
  });
});

// ---------------------------------------------------------------------------
// 3. Dataset parser, Surprise Heatmap, and Eval Harness
// ---------------------------------------------------------------------------

describe('Dataset parser, Surprise Heatmap & Baseline-vs-Sculpted Eval', () => {
  it('parses JSONL (all schemas), CSV (with quotes), and TXT', () => {
    const jsonl = [
      JSON.stringify({ prompt: 'Q1', target: 'A1' }),
      JSON.stringify({ input: 'Q2', output: 'A2' }),
      JSON.stringify({ instruction: 'Summarize', input: 'doc', output: 'short' }),
      JSON.stringify({
        messages: [
          { role: 'user', content: 'Hi' },
          { role: 'assistant', content: 'Hello!' },
        ],
      }),
      JSON.stringify({ text: 'Raw passage only.' }),
    ].join('\n');
    const parsedJsonl = parseDatasetText(jsonl, 'train.jsonl');
    expect(parsedJsonl.format).toBe('jsonl');
    expect(parsedJsonl.pairs).toHaveLength(4);
    expect(parsedJsonl.pairs[2]).toEqual({
      prompt: 'Summarize\ndoc',
      target: 'short',
    });
    expect(parsedJsonl.pairs[3]).toEqual({ prompt: 'Hi', target: 'Hello!' });
    expect(parsedJsonl.rawTexts).toHaveLength(5);

    const csv = 'prompt,target\n"Hello, world","Yes, indeed"\n"Foo","Bar"';
    const parsedCsv = parseDatasetText(csv, 'eval.csv');
    expect(parsedCsv.format).toBe('csv');
    expect(parsedCsv.pairs).toEqual([
      { prompt: 'Hello, world', target: 'Yes, indeed' },
      { prompt: 'Foo', target: 'Bar' },
    ]);

    const txt = 'Paragraph one.\n\nParagraph two.';
    const parsedTxt = parseDatasetText(txt, 'corpus.txt');
    expect(parsedTxt.format).toBe('txt');
    expect(parsedTxt.rawTexts).toEqual(['Paragraph one.', 'Paragraph two.']);
  });

  it('computes exact Surprise Heatmap NLL, PPL, rank, and bits-per-byte', async () => {
    const model = buildMiniModel();
    const report = await computeSurpriseHeatmap(model, 'hello world king queen');
    expect(report.tokens.length).toBeGreaterThan(0);

    const manualMean =
      report.tokens.reduce((s, t) => s + t.nll, 0) / report.tokens.length;
    expect(report.meanNll).toBeCloseTo(manualMean, 6);
    expect(report.perplexity).toBeCloseTo(Math.exp(manualMean), 5);
    expect(report.bitsPerByte).toBeGreaterThan(0);

    for (const tok of report.tokens) {
      expect(tok.prob).toBeGreaterThan(0);
      expect(tok.prob).toBeLessThanOrEqual(1);
      expect(tok.nll).toBeCloseTo(-Math.log(Math.max(tok.prob, 1e-12)), 5);
      expect(tok.rank).toBeGreaterThanOrEqual(0);
      expect(tok.topAltProb).toBeGreaterThan(0);
    }
  });

  it('evaluates Baseline vs Sculpted pairs accurately', async () => {
    const model = buildMiniModel();
    const d = model.config.nEmbd;
    const vec = new Float32Array(d);
    vec[0] = 1;
    const channel: SteeringChannel = {
      id: 'test-steer',
      label: 'Test',
      leftLabel: 'L',
      rightLabel: 'R',
      alpha: 2.5,
      mode: 'add',
      layerStart: 0,
      layerEnd: 2,
      normPreserve: false,
      vectors: [vec, vec, vec],
      separability: [1, 1, 1],
      source: 'minted',
    };

    const pairs = [
      { prompt: 'hello', target: ' world' },
      { prompt: 'hello king', target: ' queen' },
    ];
    let progressCalls = 0;
    const report = await evaluateDatasetPairs(model, pairs, {
      channels: [channel],
      onProgress: () => {
        progressCalls++;
      },
    });
    expect(progressCalls).toBe(2);
    expect(report.items).toHaveLength(2);
    expect(report.deltaPpl).toBeCloseTo(
      report.sculptedMeanPpl - report.baseMeanPpl,
      5,
    );
    expect(Math.abs(report.deltaPpl)).toBeGreaterThan(1e-4);
    expect(report.winRate).toBeGreaterThanOrEqual(0);
    expect(report.winRate).toBeLessThanOrEqual(1);
  });
});

// ---------------------------------------------------------------------------
// 4. F16/BF16 safetensors, SLERP vector blending, TIES & DARE LoRA merging
// ---------------------------------------------------------------------------

describe('F16/BF16 safetensors & Breeder (SLERP, TIES, DARE)', () => {
  it('decodes F32, F16, and BF16 tensors in parseSafetensors', () => {
    const vals = new Float32Array([0.5, -1.25, 3.0, 0.0]);
    const bin = buildSafetensorsBinary([
      { name: 't_f32', dtype: 'F32', shape: [2, 2], values: vals },
      { name: 't_f16', dtype: 'F16', shape: [2, 2], values: vals },
      { name: 't_bf16', dtype: 'BF16', shape: [2, 2], values: vals },
    ]);
    const parsed = parseSafetensors(bin);
    for (const key of ['t_f32', 't_f16', 't_bf16']) {
      expect(parsed.tensors[key].shape).toEqual([2, 2]);
      for (let i = 0; i < vals.length; i++) {
        expect(parsed.tensors[key].data[i]).toBeCloseTo(vals[i], 2);
      }
    }
  });

  it('blends steering channels with exact unit-norm SLERP vs linear', () => {
    const makeChannel = (id: string, v: number[]): SteeringChannel => ({
      id,
      label: id,
      leftLabel: 'L',
      rightLabel: 'R',
      alpha: 1.0,
      mode: 'add',
      layerStart: 0,
      layerEnd: 0,
      normPreserve: true,
      vectors: [new Float32Array(v)],
      separability: [1.0],
      source: 'minted',
    });

    const cA = makeChannel('a', [1, 0, 0, 0]);
    const cB = makeChannel('b', [0, 1, 0, 0]);

    const slerped = blendSteeringChannels([cA, cB], [0.5, 0.5], 'slerp');
    const linear = blendSteeringChannels([cA, cB], [0.5, 0.5], 'linear');

    // Orthogonal unit vectors at 50/50: SLERP stays on unit circle (norm=1), linear shrinks to 0.707
    expect(l2Norm(slerped.vectors[0])).toBeCloseTo(1.0, 5);
    expect(slerped.vectors[0][0]).toBeCloseTo(Math.SQRT1_2, 5);
    expect(slerped.vectors[0][1]).toBeCloseTo(Math.SQRT1_2, 5);

    expect(l2Norm(linear.vectors[0])).toBeCloseTo(Math.SQRT1_2, 5);
    expect(linear.vectors[0][0]).toBeCloseTo(0.5, 5);
  });

  it('merges LoRA adapters with linear, TIES (trim + sign-elect + disjoint mean), and DARE', () => {
    const model = buildMiniModel();
    const a1 = createLoRAAdapter(model.config, { rank: 2, targets: ['ffn_down'], lastKLayers: 1, seed: 1 });
    const a2 = createLoRAAdapter(model.config, { rank: 2, targets: ['ffn_down'], lastKLayers: 1, seed: 2 });
    const a3 = createLoRAAdapter(model.config, { rank: 2, targets: ['ffn_down'], lastKLayers: 1, seed: 3 });

    // Plant controlled values in B so TIES sign-election & trimming are verifiable
    a1.layers[0].B.fill(0.01);
    a2.layers[0].B.fill(0.01);
    a3.layers[0].B.fill(0.01);
    // Index 0: two agree (+4, +2), one disagrees (-1) -> TIES elects + and averages only (+4, +2) = +3
    a1.layers[0].B[0] = 4.0;
    a2.layers[0].B[0] = 2.0;
    a3.layers[0].B[0] = -1.0;

    const ties = mergeLoRAAdapters([a1, a2, a3], [1, 1, 1], 'ties', { density: 0.25 });
    expect(ties.layers[0].B[0]).toBeCloseTo(3.0, 4);
    // Trimmed low-magnitude entries become 0
    const zeroCount = ties.layers[0].B.filter((v) => v === 0).length;
    expect(zeroCount).toBeGreaterThan(ties.layers[0].B.length * 0.5);

    // DARE drops ~50% and rescales survivors by 1/density = 2x
    a1.layers[0].B.fill(1.0);
    const dare = mergeLoRAAdapters([a1], [1.0], 'dare', { density: 0.5, seed: 99 });
    const zeros = dare.layers[0].B.filter((v) => v === 0).length;
    const rescaled = dare.layers[0].B.filter((v) => Math.abs(v - 2.0) < 1e-5).length;
    expect(zeros + rescaled).toBe(dare.layers[0].B.length);
    expect(zeros).toBeGreaterThan(0);
    expect(rescaled).toBeGreaterThan(0);
  });
});

// ---------------------------------------------------------------------------
// 5. Sparse Autoencoder (SAE)
// ---------------------------------------------------------------------------

describe('SparseAutoencoder (safetensors F16/BF16/F32, TopK encode, steering clamp)', () => {
  it('loads SAELens & PyTorch safetensors with F16/BF16 auto-transposition and computes TopK + clamp delta', () => {
    expect(SAE_PRESETS.length).toBeGreaterThan(0);
    const dIn = 8;
    const dSae = 16;
    const syn = createSyntheticSAE(dIn, dSae, 2, 4, 123);

    // Pack transposed SAELens layout W_enc: [dIn, dSae] in F16, W_dec: [dSae, dIn] in BF16
    const wEncT = new Float32Array(dIn * dSae);
    for (let f = 0; f < dSae; f++) {
      for (let i = 0; i < dIn; i++) wEncT[i * dSae + f] = syn.W_enc[f * dIn + i];
    }
    const wDecT = new Float32Array(dSae * dIn);
    for (let i = 0; i < dIn; i++) {
      for (let f = 0; f < dSae; f++) wDecT[f * dIn + i] = syn.W_dec[i * dSae + f];
    }

    const bin = buildSafetensorsBinary([
      { name: 'W_enc', dtype: 'F16', shape: [dIn, dSae], values: wEncT },
      { name: 'b_enc', dtype: 'F32', shape: [dSae], values: syn.b_enc },
      { name: 'W_dec', dtype: 'BF16', shape: [dSae, dIn], values: wDecT },
      { name: 'b_dec', dtype: 'F32', shape: [dIn], values: syn.b_dec },
    ]);

    const loaded = loadSAEFromSafetensors(bin, { layer: 2, topK: 4, name: 'TestSAE' });
    expect(loaded).toBeInstanceOf(SparseAutoencoder);
    expect(loaded.config.dIn).toBe(dIn);
    expect(loaded.config.dSae).toBe(dSae);

    // Feed decoder column 3 as input h -> feature 3 must be top active feature!
    const h = new Float32Array(dIn);
    for (let i = 0; i < dIn; i++) h[i] = loaded.W_dec[i * dSae + 3] * 2.0;

    const feats = loaded.encode(h);
    expect(feats.length).toBeLessThanOrEqual(4);
    expect(feats[0].index).toBe(3);
    expect(feats[0].activation).toBeCloseTo(2.0, 1);

    // Steering clamp: clamping feature 3 to its current activation produces ~0 delta;
    // clamping feature 5 to +4.0 produces delta aligned with W_dec[:, 5]
    const zeroDelta = loaded.buildSteeringVector(
      h,
      new Map([[3, feats[0].activation]]),
    );
    expect(l2Norm(zeroDelta)).toBeLessThan(1e-5);

    const clampDelta = loaded.buildSteeringVector(h, new Map([[5, 4.0]]));
    const col5 = new Float32Array(dIn);
    for (let i = 0; i < dIn; i++) col5[i] = loaded.W_dec[i * dSae + 5];
    expect(cosineSimilarity(clampDelta, col5)).toBeGreaterThan(0.99);
  });

  it('fetchNeuronpediaFeatureLabel degrades gracefully to null on unreachable host', async () => {
    const label = await fetchNeuronpediaFeatureLabel('nonexistent-model', '0-sae', 0, 50);
    expect(label === null || typeof label === 'string').toBe(true);
  });
});

// ---------------------------------------------------------------------------
// 6. Intrinsic Brain Autopsy (autopsy.ts)
// ---------------------------------------------------------------------------

describe('Intrinsic Brain Autopsy (concept neurons, SVD axes, embedding geometry)', () => {
  it('finds planted concept neuron, scales/kills it with scaleMlpNeuron, and restores cleanly', async () => {
    const nEmbd = 32;
    const nFf = 64;
    const nVocab = 16;
    const embd = makeDeterministicF32(nVocab * nEmbd, 555, 0.5);

    // Plant neuron j=7 in layer 1 directly aligned with token 5 ('Ġking')
    const ffnDown1 = makeDeterministicF32(nEmbd * nFf, 777, 0.05);
    for (let r = 0; r < nEmbd; r++) {
      ffnDown1[r * nFf + 7] = embd[5 * nEmbd + r] * 5.0;
    }

    const model = buildMiniModel({
      nEmbd,
      nFf,
      customTokenEmbd: embd,
      customFfnDown: { 1: ffnDown1 },
    });

    const hits = searchConceptNeurons(model, ' king', { topK: 5, vocabTopK: 6 });
    expect(hits.length).toBe(5);
    expect(hits[0].layer).toBe(1);
    expect(hits[0].neuronIndex).toBe(7);
    expect(hits[0].promotedTokens[0]).toContain('king');
    expect(hits[0].suppressedTokens.length).toBe(4);
    expect(l2Norm(hits[0].vector)).toBeCloseTo(1.0, 4);

    // Mount as steering channel
    const ch = neuronToSteeringChannel(hits[0], model.config.nLayer);
    expect(ch.layerStart).toBe(1);
    expect(ch.layerEnd).toBe(1);
    expect(l2Norm(ch.vectors[1])).toBeCloseTo(1.0, 4);

    // Kill neuron 7 with scaleMlpNeuron(1, 7, 0) -> column norm becomes 0
    const origCol = extractAlignedQ8Column(model.getLoRABaseWeights().layerFfnDowns[1], 7);
    expect(l2Norm(origCol)).toBeGreaterThan(1.0);

    model.scaleMlpNeuron(1, 7, 0);
    const zeroedCol = extractAlignedQ8Column(model.getLoRABaseWeights().layerFfnDowns[1], 7);
    expect(l2Norm(zeroedCol)).toBeLessThan(1e-5);

    // Amplify neuron 7 from backup (even after killing it!) -> 2.0x original norm
    model.scaleMlpNeuron(1, 7, 2.0);
    const ampCol = extractAlignedQ8Column(model.getLoRABaseWeights().layerFfnDowns[1], 7);
    expect(l2Norm(ampCol)).toBeCloseTo(l2Norm(origCol) * 2.0, 1);

    // Restore weights -> exact original column restored
    expect(model.restoreWeights()).toBe(1);
    const restoredCol = extractAlignedQ8Column(model.getLoRABaseWeights().layerFfnDowns[1], 7);
    expect(l2Norm(restoredCol)).toBeCloseTo(l2Norm(origCol), 4);
  });

  it('extracts orthogonal descending SVD axes with positive/negative vocab poles', () => {
    const model = buildMiniModel();
    const axes = extractWeightSVDAxes(model, 1, 4);
    expect(axes).toHaveLength(4);

    // Singular values are positive and monotonically non-increasing
    for (let i = 0; i < axes.length; i++) {
      expect(axes[i].singularValue).toBeGreaterThan(0);
      expect(l2Norm(axes[i].vector)).toBeCloseTo(1.0, 4);
      expect(axes[i].positiveWords.length).toBe(6);
      expect(axes[i].negativeWords.length).toBe(6);
      if (i > 0) {
        expect(axes[i - 1].singularValue).toBeGreaterThanOrEqual(
          axes[i].singularValue - 1e-3,
        );
      }
    }

    // Mutually orthogonal unit axes
    for (let i = 0; i < axes.length; i++) {
      for (let j = i + 1; j < axes.length; j++) {
        expect(Math.abs(cosineSimilarity(axes[i].vector, axes[j].vector))).toBeLessThan(1e-3);
      }
    }

    const ch = svdAxisToSteeringChannel(axes[0], 1, model.config.nLayer);
    expect(ch.layerStart).toBe(1);
    expect(ch.rightLabel).toBe(axes[0].positiveWords[0].trim());
  });

  it('solves embedding analogy king - man + woman = queen via probeEmbeddingGeometry', () => {
    const nEmbd = 32;
    const nVocab = 16;
    const embd = makeDeterministicF32(nVocab * nEmbd, 888, 0.3);

    // Plant orthogonal basis directions:
    // token 5 ('Ġking') = royalty + male
    // token 7 ('Ġman')  = male
    // token 8 ('Ġwoman') = female
    // token 6 ('Ġqueen') = royalty + female = king - man + woman!
    const setRow = (id: number, fn: (i: number) => number) => {
      for (let i = 0; i < nEmbd; i++) embd[id * nEmbd + i] = fn(i);
    };
    setRow(5, (i) => (i === 0 ? 1 : i === 1 ? 1 : 0)); // king
    setRow(7, (i) => (i === 1 ? 1 : 0)); // man
    setRow(8, (i) => (i === 2 ? 1 : 0)); // woman
    setRow(6, (i) => (i === 0 ? 1 : i === 2 ? 1 : 0)); // queen

    const model = buildMiniModel({ nEmbd, customTokenEmbd: embd });
    const neighbors = probeEmbeddingGeometry(model, [' king', ' woman'], [' man'], 5);
    expect(neighbors.length).toBe(5);
    expect(neighbors[0].tokenId).toBe(6);
    expect(neighbors[0].text).toContain('queen');
    expect(neighbors[0].similarity).toBeGreaterThan(0.95);
  });
});
