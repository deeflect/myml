import { bf16ToF32, f16ToF32, q8MatvecTransposeAdd } from './dequant.ts';
import { createRng, q8MatvecCPU, rmsnormCPU } from './reference.ts';
import type {
  AlignedQ8Tensor,
  ChatMessage,
  ForwardOptions,
  ForwardResult,
  LoRAAdapter,
  LoRAAdapterLayer,
  LoRATrainOptions,
  LoRATrainPair,
  LoRATrainStep,
  ModelConfig,
  SteeringChannel,
} from './types.ts';

export interface LoRAModelLike {
  readonly config: ModelConfig;
  readonly tokenizer: {
    encode(text: string, addBos?: boolean): number[];
    formatChat(messages: ChatMessage[], addGenerationPrompt?: boolean): string;
  };
  resetKV(): void;
  forwardToken(
    tokenId: number,
    pos: number,
    channels?: SteeringChannel[],
    options?: ForwardOptions,
  ): Promise<ForwardResult>;
  getLoRABaseWeights(): {
    outputNorm: Float32Array;
    outputWeight: AlignedQ8Tensor;
    layerFfnDowns: AlignedQ8Tensor[];
  };
  fuseLoRA(adapter: LoRAAdapter): { matricesFused: number };
}

function boxMullerNormal(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function createLoRAAdapter(
  config: ModelConfig,
  options: Pick<
    LoRATrainOptions,
    'rank' | 'alpha' | 'targets' | 'lastKLayers' | 'seed'
  > = {},
): LoRAAdapter {
  const rank = options.rank ?? 4;
  const alpha = options.alpha ?? rank * 2;
  const targets = options.targets ?? ['ffn_down', 'lm_head'];
  const lastK = Math.max(1, Math.min(options.lastKLayers ?? 1, config.nLayer));
  const rng = createRng(options.seed ?? 42);

  const layers: LoRAAdapterLayer[] = [];

  if (targets.includes('ffn_down')) {
    const startLayer = Math.max(0, config.nLayer - lastK);
    const std = 1 / Math.sqrt(config.nFf);
    for (let l = startLayer; l < config.nLayer; l++) {
      const A = new Float32Array(rank * config.nFf);
      for (let i = 0; i < A.length; i++) A[i] = boxMullerNormal(rng) * std;
      const B = new Float32Array(config.nEmbd * rank); // zero init => identity at step 0
      layers.push({
        name: `model.layers.${l}.mlp.down_proj`,
        target: 'ffn_down',
        layer: l,
        rank,
        alpha,
        dIn: config.nFf,
        dOut: config.nEmbd,
        A,
        B,
      });
    }
  }

  if (targets.includes('lm_head')) {
    const std = 1 / Math.sqrt(config.nEmbd);
    const A = new Float32Array(rank * config.nEmbd);
    for (let i = 0; i < A.length; i++) A[i] = boxMullerNormal(rng) * std;
    const B = new Float32Array(config.nVocab * rank); // zero init => identity at step 0
    layers.push({
      name: 'lm_head',
      target: 'lm_head',
      rank,
      alpha,
      dIn: config.nEmbd,
      dOut: config.nVocab,
      A,
      B,
    });
  }

  if (layers.length === 0) {
    throw new Error('LoRA adapter must target at least one of ffn_down or lm_head');
  }

  return {
    rank,
    alpha,
    architecture: config.architecture,
    layers,
  };
}

interface CapturedExample {
  targetTokenId: number;
  preOutputNorm: Float32Array;
  baseNormHidden: Float32Array;
  baseLogits: Float32Array;
  ffnMids: Map<number, Float32Array>;
}

interface AdamMoments {
  mA: Float32Array;
  vA: Float32Array;
  mB: Float32Array;
  vB: Float32Array;
}

/**
 * Live Rank-4 LoRA training loop performing exact forward + cross-entropy loss +
 * analytical backpropagation (through lm_head, RMSNorm, and adapted ffn_down layers)
 * with AdamW or SGD. Yields step-by-step loss telemetry for real-time UI streaming.
 */
export async function* trainLoRAStream(
  model: LoRAModelLike,
  adapter: LoRAAdapter,
  pairs: LoRATrainPair[],
  options: LoRATrainOptions = {},
): AsyncGenerator<LoRATrainStep> {
  if (pairs.length === 0) {
    throw new Error('At least one (prompt, target) training pair is required');
  }

  const cfg = model.config;
  const baseWeights = model.getLoRABaseWeights();
  const steps = options.steps ?? 30;
  const lr = options.learningRate ?? 0.03;
  const optimizer = options.optimizer ?? 'adamw';
  const weightDecay = options.weightDecay ?? 0.0;
  const maxGradNorm = options.maxGradNorm ?? 5.0;
  const useChatFormat = options.useChatFormat ?? false;

  const ffnLayers = adapter.layers.filter((l) => l.target === 'ffn_down');
  const headLayer = adapter.layers.find((l) => l.target === 'lm_head');
  const needFfnMids = ffnLayers.length > 0;

  // 1. Capture base activations & logits for every supervised target token
  const examples: CapturedExample[] = [];
  for (const pair of pairs) {
    const promptText = useChatFormat
      ? model.tokenizer.formatChat([{ role: 'user', content: pair.prompt }], true)
      : pair.prompt;
    const promptIds = model.tokenizer.encode(promptText, false);
    const targetIds = model.tokenizer.encode(pair.target, false);
    if (promptIds.length === 0 || targetIds.length === 0) continue;

    const fullIds = [...promptIds, ...targetIds];
    model.resetKV();
    for (let i = 0; i < fullIds.length - 1; i++) {
      if (options.signal?.aborted) return;
      const isTargetPos = i >= promptIds.length - 1;
      const res = await model.forwardToken(fullIds[i], i, undefined, {
        captureFfnMids: isTargetPos && needFfnMids,
        captureHiddenStates: isTargetPos && !needFfnMids,
      });
      if (!isTargetPos) continue;

      const preOutputNorm =
        res.preOutputNorm ??
        res.hiddenStates?.[res.hiddenStates.length - 1];
      if (!preOutputNorm) {
        throw new Error('Model failed to capture preOutputNorm hidden state');
      }
      const baseNormHidden = rmsnormCPU(
        preOutputNorm,
        baseWeights.outputNorm,
        cfg.rmsNormEps,
      );
      const ffnMap = new Map<number, Float32Array>();
      if (needFfnMids && res.ffnMids) {
        for (const fl of ffnLayers) {
          if (fl.layer !== undefined && res.ffnMids[fl.layer]) {
            ffnMap.set(fl.layer, res.ffnMids[fl.layer]);
          }
        }
      }

      examples.push({
        targetTokenId: fullIds[i + 1],
        preOutputNorm,
        baseNormHidden,
        baseLogits: res.logits,
        ffnMids: ffnMap,
      });
    }
  }

  if (examples.length === 0) {
    throw new Error('Training pairs produced zero supervised target tokens');
  }

  // Allocate gradient & AdamW state buffers per LoRA layer
  const gradsA = adapter.layers.map((l) => new Float32Array(l.A.length));
  const gradsB = adapter.layers.map((l) => new Float32Array(l.B.length));
  const adam: AdamMoments[] = adapter.layers.map((l) => ({
    mA: new Float32Array(l.A.length),
    vA: new Float32Array(l.A.length),
    mB: new Float32Array(l.B.length),
    vB: new Float32Array(l.B.length),
  }));

  const invExamples = 1 / examples.length;
  const hScratch = new Float32Array(cfg.nEmbd);
  const hNormScratch = new Float32Array(cfg.nEmbd);
  const deltaNormScratch = new Float32Array(cfg.nEmbd);
  const deltaLogitsScratch = new Float32Array(cfg.nVocab);
  const logitsScratch = new Float32Array(cfg.nVocab);
  const dLogitsScratch = new Float32Array(cfg.nVocab);
  const dhNormScratch = new Float32Array(cfg.nEmbd);
  const dhScratch = new Float32Array(cfg.nEmbd);

  const ffnIndices = adapter.layers
    .map((l, idx) => (l.target === 'ffn_down' ? idx : -1))
    .filter((idx) => idx >= 0);
  const headIdx = adapter.layers.findIndex((l) => l.target === 'lm_head');

  const zCache = adapter.layers.map((l) => new Float32Array(l.rank));
  const dzScratch = adapter.layers.map((l) => new Float32Array(l.rank));

  const beta1 = 0.9;
  const beta2 = 0.999;
  const adamEps = 1e-8;
  const tStart = performance.now();

  for (let step = 1; step <= steps; step++) {
    if (options.signal?.aborted) return;

    for (let i = 0; i < adapter.layers.length; i++) {
      gradsA[i].fill(0);
      gradsB[i].fill(0);
    }

    let totalLoss = 0;

    for (const ex of examples) {
      let invRms = 1;
      let hNorm: Float32Array;

      if (needFfnMids) {
        // 1. Forward through adapted ffn_down residual updates
        hScratch.set(ex.preOutputNorm);
        for (const li of ffnIndices) {
          const layer = adapter.layers[li];
          const u = ex.ffnMids.get(layer.layer!);
          if (!u) continue;
          const z = zCache[li];
          const r = layer.rank;
          const scale = layer.alpha / r;

          // z = A @ u
          for (let k = 0; k < r; k++) {
            const aBase = k * layer.dIn;
            let s = 0;
            for (let j = 0; j < layer.dIn; j++) s += layer.A[aBase + j] * u[j];
            z[k] = s;
          }
          // h += scale * (B @ z)
          for (let i = 0; i < layer.dOut; i++) {
            const bBase = i * r;
            let s = 0;
            for (let k = 0; k < r; k++) s += layer.B[bBase + k] * z[k];
            hScratch[i] += scale * s;
          }
        }

        // 2. Differentiable RMSNorm
        let sumSq = 0;
        for (let i = 0; i < cfg.nEmbd; i++) sumSq += hScratch[i] * hScratch[i];
        invRms = 1 / Math.sqrt(sumSq / cfg.nEmbd + cfg.rmsNormEps);
        for (let i = 0; i < cfg.nEmbd; i++) {
          hNormScratch[i] = hScratch[i] * invRms * baseWeights.outputNorm[i];
          deltaNormScratch[i] = hNormScratch[i] - ex.baseNormHidden[i];
        }
        hNorm = hNormScratch;

        // 3. Base LM head linear delta: W_out @ (hNorm - baseNormHidden)
        q8MatvecCPU(
          baseWeights.outputWeight,
          deltaNormScratch,
          null,
          deltaLogitsScratch,
        );
        for (let v = 0; v < cfg.nVocab; v++) {
          logitsScratch[v] = ex.baseLogits[v] + deltaLogitsScratch[v];
        }
      } else {
        hNorm = ex.baseNormHidden;
        logitsScratch.set(ex.baseLogits);
      }

      // 4. Optional lm_head LoRA forward
      if (headLayer && headIdx >= 0) {
        const z = zCache[headIdx];
        const r = headLayer.rank;
        const scale = headLayer.alpha / r;
        for (let k = 0; k < r; k++) {
          const aBase = k * headLayer.dIn;
          let s = 0;
          for (let j = 0; j < headLayer.dIn; j++) {
            s += headLayer.A[aBase + j] * hNorm[j];
          }
          z[k] = s;
        }
        for (let v = 0; v < cfg.nVocab; v++) {
          const bBase = v * r;
          let s = 0;
          for (let k = 0; k < r; k++) s += headLayer.B[bBase + k] * z[k];
          logitsScratch[v] += scale * s;
        }
      }

      // 5. Numerically stable softmax + cross-entropy loss & dL/dLogits
      let maxLogit = -Infinity;
      for (let v = 0; v < cfg.nVocab; v++) {
        if (logitsScratch[v] > maxLogit) maxLogit = logitsScratch[v];
      }
      let sumExp = 0;
      for (let v = 0; v < cfg.nVocab; v++) {
        const e = Math.exp(logitsScratch[v] - maxLogit);
        dLogitsScratch[v] = e;
        sumExp += e;
      }
      const invSum = 1 / Math.max(sumExp, 1e-12);
      const targetProb = dLogitsScratch[ex.targetTokenId] * invSum;
      totalLoss += -Math.log(Math.max(targetProb, 1e-12));

      for (let v = 0; v < cfg.nVocab; v++) {
        dLogitsScratch[v] = dLogitsScratch[v] * invSum * invExamples;
      }
      dLogitsScratch[ex.targetTokenId] -= invExamples;

      dhNormScratch.fill(0);

      // 6. Backprop through lm_head LoRA
      if (headLayer && headIdx >= 0) {
        const r = headLayer.rank;
        const scale = headLayer.alpha / r;
        const z = zCache[headIdx];
        const dz = dzScratch[headIdx];
        const gA = gradsA[headIdx];
        const gB = gradsB[headIdx];
        dz.fill(0);

        for (let v = 0; v < cfg.nVocab; v++) {
          const dl = dLogitsScratch[v];
          if (Math.abs(dl) <= 1e-12) continue;
          const sdl = scale * dl;
          const bBase = v * r;
          for (let k = 0; k < r; k++) {
            gB[bBase + k] += sdl * z[k];
            dz[k] += sdl * headLayer.B[bBase + k];
          }
        }
        for (let k = 0; k < r; k++) {
          const dzk = dz[k];
          const aBase = k * headLayer.dIn;
          for (let j = 0; j < headLayer.dIn; j++) {
            gA[aBase + j] += dzk * hNorm[j];
            if (needFfnMids) {
              dhNormScratch[j] += dzk * headLayer.A[aBase + j];
            }
          }
        }
      }

      // 7. Backprop through base W_out + RMSNorm + ffn_down LoRAs
      if (needFfnMids) {
        q8MatvecTransposeAdd(
          baseWeights.outputWeight,
          dLogitsScratch,
          dhNormScratch,
        );

        // Exact RMSNorm backward
        let dotGH = 0;
        for (let i = 0; i < cfg.nEmbd; i++) {
          const gi = dhNormScratch[i] * baseWeights.outputNorm[i];
          dhScratch[i] = gi;
          dotGH += gi * hScratch[i];
        }
        const coeff = ((invRms * invRms) / cfg.nEmbd) * dotGH;
        for (let i = 0; i < cfg.nEmbd; i++) {
          dhScratch[i] = invRms * (dhScratch[i] - hScratch[i] * coeff);
        }

        for (const li of ffnIndices) {
          const layer = adapter.layers[li];
          const u = ex.ffnMids.get(layer.layer!);
          if (!u) continue;
          const r = layer.rank;
          const scale = layer.alpha / r;
          const z = zCache[li];
          const dz = dzScratch[li];
          const gA = gradsA[li];
          const gB = gradsB[li];
          dz.fill(0);

          for (let i = 0; i < layer.dOut; i++) {
            const dhi = dhScratch[i];
            const sdhi = scale * dhi;
            const bBase = i * r;
            for (let k = 0; k < r; k++) {
              gB[bBase + k] += sdhi * z[k];
              dz[k] += sdhi * layer.B[bBase + k];
            }
          }
          for (let k = 0; k < r; k++) {
            const dzk = dz[k];
            const aBase = k * layer.dIn;
            for (let j = 0; j < layer.dIn; j++) {
              gA[aBase + j] += dzk * u[j];
            }
          }
        }
      }
    }

    // 8. Global gradient norm & clipping
    let gradSq = 0;
    for (let i = 0; i < adapter.layers.length; i++) {
      const gA = gradsA[i];
      const gB = gradsB[i];
      for (let j = 0; j < gA.length; j++) gradSq += gA[j] * gA[j];
      for (let j = 0; j < gB.length; j++) gradSq += gB[j] * gB[j];
    }
    const gradNorm = Math.sqrt(gradSq);
    const clip =
      maxGradNorm > 0 && gradNorm > maxGradNorm ? maxGradNorm / gradNorm : 1;

    // 9. Optimizer parameter update (AdamW or SGD)
    const biasCorr1 = 1 - Math.pow(beta1, step);
    const biasCorr2 = 1 - Math.pow(beta2, step);

    for (let i = 0; i < adapter.layers.length; i++) {
      const layer = adapter.layers[i];
      const gA = gradsA[i];
      const gB = gradsB[i];
      const st = adam[i];

      if (optimizer === 'sgd') {
        for (let j = 0; j < layer.A.length; j++) {
          layer.A[j] -= lr * (gA[j] * clip + weightDecay * layer.A[j]);
        }
        for (let j = 0; j < layer.B.length; j++) {
          layer.B[j] -= lr * (gB[j] * clip + weightDecay * layer.B[j]);
        }
      } else {
        for (let j = 0; j < layer.A.length; j++) {
          const g = gA[j] * clip;
          st.mA[j] = beta1 * st.mA[j] + (1 - beta1) * g;
          st.vA[j] = beta2 * st.vA[j] + (1 - beta2) * g * g;
          const mHat = st.mA[j] / biasCorr1;
          const vHat = st.vA[j] / biasCorr2;
          layer.A[j] -=
            lr * (mHat / (Math.sqrt(vHat) + adamEps) + weightDecay * layer.A[j]);
        }
        for (let j = 0; j < layer.B.length; j++) {
          const g = gB[j] * clip;
          st.mB[j] = beta1 * st.mB[j] + (1 - beta1) * g;
          st.vB[j] = beta2 * st.vB[j] + (1 - beta2) * g * g;
          const mHat = st.mB[j] / biasCorr1;
          const vHat = st.vB[j] / biasCorr2;
          layer.B[j] -=
            lr * (mHat / (Math.sqrt(vHat) + adamEps) + weightDecay * layer.B[j]);
        }
      }
    }

    yield {
      step,
      totalSteps: steps,
      loss: totalLoss * invExamples,
      gradNorm,
      lr,
      elapsedMs: performance.now() - tStart,
    };
  }
}

// ---------------------------------------------------------------------------
// Spec-compliant binary Hugging Face .safetensors exporter & parser
// ---------------------------------------------------------------------------

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8');

export interface SafetensorsEntry {
  dtype: 'F32' | 'F16' | 'BF16' | string;
  shape: number[];
  data_offsets: [number, number];
}

export interface ParsedSafetensors {
  metadata: Record<string, string>;
  tensors: Record<string, { shape: number[]; data: Float32Array }>;
}

/**
 * Exports a trained LoRA adapter into a spec-compliant Hugging Face `.safetensors`
 * binary file (8-byte LE uint64 header length + UTF-8 JSON header + raw F32 bytes).
 */
export function exportLoRASafetensors(
  adapter: LoRAAdapter,
  extraMetadata?: Record<string, string>,
): Uint8Array {
  const header: Record<string, SafetensorsEntry | Record<string, string>> = {
    __metadata__: {
      format: 'pt',
      generator: 'myml',
      architecture: adapter.architecture,
      lora_rank: String(adapter.rank),
      lora_alpha: String(adapter.alpha),
      ...(extraMetadata ?? {}),
    },
  };

  const payloadChunks: Uint8Array[] = [];
  let offset = 0;

  const pushTensor = (name: string, shape: number[], data: Float32Array) => {
    const byteLen = data.length * 4;
    const raw = new Uint8Array(byteLen);
    const dv = new DataView(raw.buffer);
    for (let i = 0; i < data.length; i++) {
      dv.setFloat32(i * 4, data[i], true);
    }
    header[name] = {
      dtype: 'F32',
      shape,
      data_offsets: [offset, offset + byteLen],
    };
    payloadChunks.push(raw);
    offset += byteLen;
  };

  for (const layer of adapter.layers) {
    pushTensor(`${layer.name}.lora_A.weight`, [layer.rank, layer.dIn], layer.A);
    pushTensor(`${layer.name}.lora_B.weight`, [layer.dOut, layer.rank], layer.B);
  }

  const headerBytes = textEncoder.encode(JSON.stringify(header));
  const totalBytes = 8 + headerBytes.byteLength + offset;
  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);
  dv.setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);

  let cursor = 8 + headerBytes.byteLength;
  for (const chunk of payloadChunks) {
    out.set(chunk, cursor);
    cursor += chunk.byteLength;
  }

  return out;
}

export function parseSafetensors(
  input: Uint8Array | ArrayBuffer,
): ParsedSafetensors {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < 8) {
    throw new Error('Invalid safetensors file: shorter than 8-byte header');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = Number(dv.getBigUint64(0, true));
  const dataStart = 8 + headerLen;
  if (dataStart > bytes.byteLength) {
    throw new Error('Invalid safetensors header length');
  }

  const rawHeader = JSON.parse(
    textDecoder.decode(bytes.subarray(8, dataStart)),
  ) as Record<string, SafetensorsEntry | Record<string, string>>;

  const metadata: Record<string, string> = {};
  const tensors: Record<string, { shape: number[]; data: Float32Array }> = {};

  for (const [key, val] of Object.entries(rawHeader)) {
    if (key === '__metadata__') {
      Object.assign(metadata, val as Record<string, string>);
      continue;
    }
    const entry = val as SafetensorsEntry;
    const [begin, end] = entry.data_offsets;
    const byteLen = end - begin;
    if (begin < 0 || end < begin || dataStart + end > bytes.byteLength) {
      throw new Error(`Invalid safetensors data_offsets [${begin}, ${end}] for ${key}`);
    }
    const tdv = new DataView(
      bytes.buffer,
      bytes.byteOffset + dataStart + begin,
      byteLen,
    );

    let data: Float32Array;
    if (entry.dtype === 'F32') {
      const count = byteLen / 4;
      data = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        data[i] = tdv.getFloat32(i * 4, true);
      }
    } else if (entry.dtype === 'F16') {
      const count = byteLen / 2;
      data = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        data[i] = f16ToF32(tdv.getUint16(i * 2, true));
      }
    } else if (entry.dtype === 'BF16') {
      const count = byteLen / 2;
      data = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        data[i] = bf16ToF32(tdv.getUint16(i * 2, true));
      }
    } else {
      throw new Error(`Unsupported safetensors dtype "${entry.dtype}" for ${key}`);
    }
    tensors[key] = { shape: entry.shape, data };
  }

  return { metadata, tensors };
}
