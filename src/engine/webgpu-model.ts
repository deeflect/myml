import {
  abliterateAlignedQ8Matrix,
  cloneAlignedQ8Tensor,
  degradeAlignedQ8Matrix,
  dequantizeAlignedQ8Row,
  extractAlignedQ8Column,
  fuseLowRankIntoAlignedQ8Matrix,
  pruneAlignedQ8MatrixWanda,
  setAlignedQ8Column,
} from './dequant.ts';
import { loadGGUFBuffer } from './gguf.ts';
import {
  buildLayerSchedule,
  computeDialMeters,
  computeDLAFromDeltas,
  computeHeadEnergies,
  computeSteeringAlignment,
  countTotalModelParameters,
  createRng,
  encodeMutedHeadMasks,
  isLayerBypassed,
  l2Norm,
  loadRepackedWeights,
  makeGaussianNoiseVector,
  residualAddCPU,
  sampleToken,
  shouldApplyChannelAtLayer,
  topKTokensFromLogits,
  type ModelWeightsRepacked,
} from './reference.ts';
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
  LoRAAdapter,
  ModelConfig,
  SteeringChannel,
  SteeringModelLike,
  WandaPruneOptions,
  WandaPruneResult,
  WeightAbliterationOptions,
  WeightAbliterationResult,
  WeightDegradeOptions,
  WeightDegradeResult,
} from './types.ts';
import {
  WGSL_ATTENTION_GQA,
  WGSL_KV_CACHE_WRITE,
  WGSL_Q8_MATVEC,
  WGSL_RESIDUAL_ADD,
  WGSL_RMSNORM,
  WGSL_ROPE,
  WGSL_STEER_RESIDUAL,
  WGSL_SWIGLU,
} from './wgsl.ts';

const UNIFORM_ALIGN = 256;
const MAX_WG_X = 65535;
const EMPTY_F32 = new Float32Array(0);

interface GPUQ8Matrix {
  quants: GPUBuffer;
  scales: GPUBuffer;
  rows: number;
  cols: number;
}

interface GPULayerWeights {
  attnNorm: GPUBuffer;
  attnQ: GPUQ8Matrix;
  attnK: GPUQ8Matrix;
  attnV: GPUQ8Matrix;
  attnOutput: GPUQ8Matrix;
  attnQBias?: GPUBuffer;
  attnKBias?: GPUBuffer;
  attnVBias?: GPUBuffer;
  attnQNorm?: GPUBuffer;
  attnKNorm?: GPUBuffer;
  ffnNorm: GPUBuffer;
  ffnGate: GPUQ8Matrix;
  ffnUp: GPUQ8Matrix;
  ffnDown: GPUQ8Matrix;
}

interface GPULayerBindGroups {
  attnNorm: GPUBindGroup;
  attnQ: GPUBindGroup;
  attnK: GPUBindGroup;
  attnV: GPUBindGroup;
  attnQNorm?: GPUBindGroup;
  attnKNorm?: GPUBindGroup;
  attnOut: GPUBindGroup;
  ffnNorm: GPUBindGroup;
  ffnGate: GPUBindGroup;
  ffnUp: GPUBindGroup;
  ffnDown: GPUBindGroup;
}

type TraceCopyOp =
  | { kind: 'attnOut'; layer: number; pass: number; byteOffset: number; count: number }
  | { kind: 'dlaAttn'; layer: number; byteOffset: number; count: number }
  | { kind: 'ffnMid'; layer: number; byteOffset: number; count: number }
  | { kind: 'dlaMlp'; layer: number; byteOffset: number; count: number }
  | {
      kind: 'hidden';
      layer: number;
      pass: number;
      bypassed: boolean;
      byteOffset: number;
      count: number;
    }
  | { kind: 'lensLogits'; layer: number; pass: number; byteOffset: number; count: number }
  | { kind: 'preOutputNorm'; byteOffset: number; count: number }
  | { kind: 'logits'; byteOffset: number; count: number };

export class WebGPUModel implements SteeringModelLike {
  public readonly config: ModelConfig;
  public readonly tokenizer: Tokenizer;
  public readonly maxSeqLen: number;

  private readonly device: GPUDevice;
  private readonly weightsCPU: ModelWeightsRepacked;
  private readonly weightBackups = new Map<string, AlignedQ8Tensor>();
  private readonly totalModelParams: number;
  private outputWeightDetached = false;
  private readonly outputNorm: GPUBuffer;
  private readonly outputWeight: GPUQ8Matrix;
  private readonly layers: GPULayerWeights[];
  private readonly dummyBias: GPUBuffer;

  // Activation & KV buffers
  private readonly xBuf: GPUBuffer;
  private readonly xNormBuf: GPUBuffer;
  private readonly qBuf: GPUBuffer;
  private readonly kBuf: GPUBuffer;
  private readonly vBuf: GPUBuffer;
  private readonly qkScratchBuf?: GPUBuffer;
  private readonly attnOutBuf: GPUBuffer;
  private readonly attnProjBuf: GPUBuffer;
  private readonly gateBuf: GPUBuffer;
  private readonly upBuf: GPUBuffer;
  private readonly ffnMidBuf: GPUBuffer;
  private readonly ffnOutBuf: GPUBuffer;
  private readonly logitsBuf: GPUBuffer;
  private readonly scoresBuf: GPUBuffer;
  private readonly kCacheBuf: GPUBuffer;
  private readonly vCacheBuf: GPUBuffer;
  private steerPoolBuf: GPUBuffer;
  private steerPoolCapacity: number;
  private steerPoolStaging: Float32Array;
  private readonly readbackLogitsBuf: GPUBuffer;
  private readonly readbackHiddenBuf: GPUBuffer;
  private traceStagingBuf: GPUBuffer | null = null;
  private traceStagingSize = 0;

  // Dynamic uniform staging pool (prevents multi-pass writeBuffer clobbering)
  private readonly uniformPoolBuf: GPUBuffer;
  private readonly uniformStaging: ArrayBuffer;
  private readonly uniformU32: Uint32Array;
  private readonly uniformF32: Float32Array;
  private uniformSlot = 0;
  private readonly maxUniformSlots: number;

  // Compute pipelines & cached static bind groups
  private readonly rmsnormPipeline: GPUComputePipeline;
  private readonly matvecPipeline: GPUComputePipeline;
  private readonly ropePipeline: GPUComputePipeline;
  private readonly kvWritePipeline: GPUComputePipeline;
  private readonly attentionPipeline: GPUComputePipeline;
  private readonly swigluPipeline: GPUComputePipeline;
  private readonly residualAddPipeline: GPUComputePipeline;
  private readonly steerPipeline: GPUComputePipeline;

  private readonly layerBGs: GPULayerBindGroups[];
  private readonly ropeBG: GPUBindGroup;
  private readonly kvWriteBG: GPUBindGroup;
  private readonly attentionBG: GPUBindGroup;
  private readonly res1BG: GPUBindGroup;
  private readonly swigluBG: GPUBindGroup;
  private readonly res2BG: GPUBindGroup;
  private readonly outNormBG: GPUBindGroup;
  private readonly lmHeadBG: GPUBindGroup;
  private steerBG: GPUBindGroup;

  private readonly allBuffers: GPUBuffer[] = [];
  private readonly embedRowScratch: Float32Array;
  private readonly kvLayerStride: number;

  private constructor(
    device: GPUDevice,
    gguf: LoadedGGUF,
    maxSeqLen: number,
    onProgress?: (loaded: number, total: number) => void,
  ) {
    this.device = device;
    this.config = gguf.info.config;
    this.tokenizer = new Tokenizer(gguf.info.metadata);
    this.maxSeqLen = Math.min(maxSeqLen, this.config.contextLength);

    const cfg = this.config;
    const weights = loadRepackedWeights(gguf, onProgress);
    this.weightsCPU = weights;
    this.totalModelParams = countTotalModelParameters(weights);
    this.embedRowScratch = new Float32Array(cfg.nEmbd);

    this.dummyBias = this.createStorageFromData(new Float32Array(1));
    this.outputNorm = this.createStorageFromData(weights.outputNorm);
    this.outputWeight = this.uploadQ8Matrix(weights.outputWeight);

    this.layers = weights.layers.map((lw) => ({
      attnNorm: this.createStorageFromData(lw.attnNorm),
      attnQ: this.uploadQ8Matrix(lw.attnQ),
      attnK: this.uploadQ8Matrix(lw.attnK),
      attnV: this.uploadQ8Matrix(lw.attnV),
      attnOutput: this.uploadQ8Matrix(lw.attnOutput),
      attnQBias: lw.attnQBias
        ? this.createStorageFromData(lw.attnQBias)
        : undefined,
      attnKBias: lw.attnKBias
        ? this.createStorageFromData(lw.attnKBias)
        : undefined,
      attnVBias: lw.attnVBias
        ? this.createStorageFromData(lw.attnVBias)
        : undefined,
      attnQNorm: lw.attnQNorm
        ? this.createStorageFromData(lw.attnQNorm)
        : undefined,
      attnKNorm: lw.attnKNorm
        ? this.createStorageFromData(lw.attnKNorm)
        : undefined,
      ffnNorm: this.createStorageFromData(lw.ffnNorm),
      ffnGate: this.uploadQ8Matrix(lw.ffnGate),
      ffnUp: this.uploadQ8Matrix(lw.ffnUp),
      ffnDown: this.uploadQ8Matrix(lw.ffnDown),
    }));

    const qDim = cfg.nHead * cfg.headDim;
    const kvDim = cfg.nHeadKv * cfg.headDim;
    this.kvLayerStride = this.maxSeqLen * kvDim;

    const storageRW =
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST;

    this.xBuf = this.allocBuffer(cfg.nEmbd * 4, storageRW);
    this.xNormBuf = this.allocBuffer(cfg.nEmbd * 4, storageRW);
    this.qBuf = this.allocBuffer(qDim * 4, storageRW);
    this.kBuf = this.allocBuffer(kvDim * 4, storageRW);
    this.vBuf = this.allocBuffer(kvDim * 4, storageRW);
    this.attnOutBuf = this.allocBuffer(qDim * 4, storageRW);
    this.attnProjBuf = this.allocBuffer(cfg.nEmbd * 4, storageRW);
    this.gateBuf = this.allocBuffer(cfg.nFf * 4, storageRW);
    this.upBuf = this.allocBuffer(cfg.nFf * 4, storageRW);
    this.ffnMidBuf = this.allocBuffer(cfg.nFf * 4, storageRW);
    this.ffnOutBuf = this.allocBuffer(cfg.nEmbd * 4, storageRW);
    this.logitsBuf = this.allocBuffer(cfg.nVocab * 4, storageRW);
    this.scoresBuf = this.allocBuffer(cfg.nHead * this.maxSeqLen * 4, storageRW);
    this.kCacheBuf = this.allocBuffer(
      cfg.nLayer * this.kvLayerStride * 4,
      storageRW,
    );
    this.vCacheBuf = this.allocBuffer(
      cfg.nLayer * this.kvLayerStride * 4,
      storageRW,
    );
    if (cfg.hasQkNorm) {
      this.qkScratchBuf = this.allocBuffer(
        Math.max(qDim, kvDim) * 4,
        storageRW,
      );
    }

    this.steerPoolCapacity = Math.max(64, cfg.nLayer * 4);
    this.steerPoolStaging = new Float32Array(
      this.steerPoolCapacity * cfg.nEmbd,
    );
    this.steerPoolBuf = this.allocBuffer(
      this.steerPoolStaging.byteLength,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );

    this.readbackLogitsBuf = this.allocBuffer(
      cfg.nVocab * 4,
      GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    );
    this.readbackHiddenBuf = this.allocBuffer(
      cfg.nEmbd * 4,
      GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    );

    // Reserve enough uniform slots for looped layers + steering + logit lens in one token pass.
    this.maxUniformSlots = Math.max(1024, cfg.nLayer * 48 + 128);
    this.uniformStaging = new ArrayBuffer(this.maxUniformSlots * UNIFORM_ALIGN);
    this.uniformU32 = new Uint32Array(this.uniformStaging);
    this.uniformF32 = new Float32Array(this.uniformStaging);
    this.uniformPoolBuf = this.allocBuffer(
      this.uniformStaging.byteLength,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    );

    // Compile all pipelines with explicit dynamic-offset uniform binding at @binding(0).
    this.rmsnormPipeline = this.makePipeline(WGSL_RMSNORM, [
      'uniform',
      'read-only-storage',
      'read-only-storage',
      'storage',
    ]);
    this.matvecPipeline = this.makePipeline(WGSL_Q8_MATVEC, [
      'uniform',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'storage',
    ]);
    this.ropePipeline = this.makePipeline(WGSL_ROPE, [
      'uniform',
      'storage',
      'storage',
    ]);
    this.kvWritePipeline = this.makePipeline(WGSL_KV_CACHE_WRITE, [
      'uniform',
      'read-only-storage',
      'read-only-storage',
      'storage',
      'storage',
    ]);
    this.attentionPipeline = this.makePipeline(WGSL_ATTENTION_GQA, [
      'uniform',
      'read-only-storage',
      'read-only-storage',
      'read-only-storage',
      'storage',
      'storage',
    ]);
    this.swigluPipeline = this.makePipeline(WGSL_SWIGLU, [
      'uniform',
      'read-only-storage',
      'read-only-storage',
      'storage',
    ]);
    this.residualAddPipeline = this.makePipeline(WGSL_RESIDUAL_ADD, [
      'uniform',
      'storage',
      'read-only-storage',
    ]);
    this.steerPipeline = this.makePipeline(WGSL_STEER_RESIDUAL, [
      'uniform',
      'storage',
      'read-only-storage',
    ]);

    // Pre-create all static bind groups once so inference does 0 bind-group allocations/token.
    this.layerBGs = this.layers.map((layer) => ({
      attnNorm: this.makeBindGroup(this.rmsnormPipeline, [
        this.xBuf,
        layer.attnNorm,
        this.xNormBuf,
      ]),
      attnQ: this.makeBindGroup(this.matvecPipeline, [
        layer.attnQ.quants,
        layer.attnQ.scales,
        this.xNormBuf,
        layer.attnQBias ?? this.dummyBias,
        this.qBuf,
      ]),
      attnK: this.makeBindGroup(this.matvecPipeline, [
        layer.attnK.quants,
        layer.attnK.scales,
        this.xNormBuf,
        layer.attnKBias ?? this.dummyBias,
        this.kBuf,
      ]),
      attnV: this.makeBindGroup(this.matvecPipeline, [
        layer.attnV.quants,
        layer.attnV.scales,
        this.xNormBuf,
        layer.attnVBias ?? this.dummyBias,
        this.vBuf,
      ]),
      attnQNorm:
        layer.attnQNorm && this.qkScratchBuf
          ? this.makeBindGroup(this.rmsnormPipeline, [
              this.qBuf,
              layer.attnQNorm,
              this.qkScratchBuf,
            ])
          : undefined,
      attnKNorm:
        layer.attnKNorm && this.qkScratchBuf
          ? this.makeBindGroup(this.rmsnormPipeline, [
              this.kBuf,
              layer.attnKNorm,
              this.qkScratchBuf,
            ])
          : undefined,
      attnOut: this.makeBindGroup(this.matvecPipeline, [
        layer.attnOutput.quants,
        layer.attnOutput.scales,
        this.attnOutBuf,
        this.dummyBias,
        this.attnProjBuf,
      ]),
      ffnNorm: this.makeBindGroup(this.rmsnormPipeline, [
        this.xBuf,
        layer.ffnNorm,
        this.xNormBuf,
      ]),
      ffnGate: this.makeBindGroup(this.matvecPipeline, [
        layer.ffnGate.quants,
        layer.ffnGate.scales,
        this.xNormBuf,
        this.dummyBias,
        this.gateBuf,
      ]),
      ffnUp: this.makeBindGroup(this.matvecPipeline, [
        layer.ffnUp.quants,
        layer.ffnUp.scales,
        this.xNormBuf,
        this.dummyBias,
        this.upBuf,
      ]),
      ffnDown: this.makeBindGroup(this.matvecPipeline, [
        layer.ffnDown.quants,
        layer.ffnDown.scales,
        this.ffnMidBuf,
        this.dummyBias,
        this.ffnOutBuf,
      ]),
    }));

    this.ropeBG = this.makeBindGroup(this.ropePipeline, [this.qBuf, this.kBuf]);
    this.kvWriteBG = this.makeBindGroup(this.kvWritePipeline, [
      this.kBuf,
      this.vBuf,
      this.kCacheBuf,
      this.vCacheBuf,
    ]);
    this.attentionBG = this.makeBindGroup(this.attentionPipeline, [
      this.qBuf,
      this.kCacheBuf,
      this.vCacheBuf,
      this.scoresBuf,
      this.attnOutBuf,
    ]);
    this.res1BG = this.makeBindGroup(this.residualAddPipeline, [
      this.xBuf,
      this.attnProjBuf,
    ]);
    this.swigluBG = this.makeBindGroup(this.swigluPipeline, [
      this.gateBuf,
      this.upBuf,
      this.ffnMidBuf,
    ]);
    this.res2BG = this.makeBindGroup(this.residualAddPipeline, [
      this.xBuf,
      this.ffnOutBuf,
    ]);
    this.outNormBG = this.makeBindGroup(this.rmsnormPipeline, [
      this.xBuf,
      this.outputNorm,
      this.xNormBuf,
    ]);
    this.lmHeadBG = this.makeBindGroup(this.matvecPipeline, [
      this.outputWeight.quants,
      this.outputWeight.scales,
      this.xNormBuf,
      this.dummyBias,
      this.logitsBuf,
    ]);
    this.steerBG = this.makeBindGroup(this.steerPipeline, [
      this.xBuf,
      this.steerPoolBuf,
    ]);
  }

  static isAvailable(): boolean {
    return typeof navigator !== 'undefined' && 'gpu' in navigator && !!navigator.gpu;
  }

  static async create(
    buffer: ArrayBuffer,
    options?: {
      maxSeqLen?: number;
      onProgress?: (loaded: number, total: number) => void;
    },
  ): Promise<WebGPUModel> {
    if (!WebGPUModel.isAvailable()) {
      throw new Error('WebGPU is not available in this environment');
    }
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    if (!adapter) {
      throw new Error('Failed to acquire WebGPU adapter');
    }

    const device = await adapter.requestDevice({
      requiredLimits: {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxComputeWorkgroupStorageSize:
          adapter.limits.maxComputeWorkgroupStorageSize,
      },
    });

    const gguf = loadGGUFBuffer(buffer);
    return new WebGPUModel(
      device,
      gguf,
      options?.maxSeqLen ?? 2048,
      options?.onProgress,
    );
  }

  private allocBuffer(size: number, usage: GPUBufferUsageFlags): GPUBuffer {
    const aligned = Math.max(4, Math.ceil(size / 4) * 4);
    const buf = this.device.createBuffer({ size: aligned, usage });
    this.allBuffers.push(buf);
    return buf;
  }

  private createStorageFromData(
    data: Float32Array | Uint32Array,
  ): GPUBuffer {
    const buf = this.allocBuffer(
      data.byteLength,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    this.device.queue.writeBuffer(
      buf,
      0,
      data.buffer,
      data.byteOffset,
      data.byteLength,
    );
    return buf;
  }

  private uploadQ8Matrix(mat: AlignedQ8Tensor): GPUQ8Matrix {
    return {
      quants: this.createStorageFromData(mat.quants),
      scales: this.createStorageFromData(mat.scales),
      rows: mat.rows,
      cols: mat.cols,
    };
  }

  private writeQ8MatrixToGPU(src: AlignedQ8Tensor, dst: GPUQ8Matrix): void {
    this.device.queue.writeBuffer(
      dst.quants,
      0,
      src.quants.buffer,
      src.quants.byteOffset,
      src.quants.byteLength,
    );
    this.device.queue.writeBuffer(
      dst.scales,
      0,
      src.scales.buffer,
      src.scales.byteOffset,
      src.scales.byteLength,
    );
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
      const cpuLayer = this.weightsCPU.layers[l];
      const gpuLayer = this.layers[l];
      let touched = false;

      if (targets.includes('attn_output')) {
        this.backupMatrix(`blk.${l}.attn_output`, cpuLayer.attnOutput);
        const res = abliterateAlignedQ8Matrix(cpuLayer.attnOutput, vec, beta);
        this.writeQ8MatrixToGPU(cpuLayer.attnOutput, gpuLayer.attnOutput);
        maxProjectionBefore = Math.max(maxProjectionBefore, res.projectionBefore);
        maxProjectionAfter = Math.max(maxProjectionAfter, res.projectionAfter);
        mutatedElements += cpuLayer.attnOutput.rows * cpuLayer.attnOutput.cols;
        matricesModified++;
        touched = true;
      }

      if (targets.includes('ffn_down')) {
        this.backupMatrix(`blk.${l}.ffn_down`, cpuLayer.ffnDown);
        const res = abliterateAlignedQ8Matrix(cpuLayer.ffnDown, vec, beta);
        this.writeQ8MatrixToGPU(cpuLayer.ffnDown, gpuLayer.ffnDown);
        maxProjectionBefore = Math.max(maxProjectionBefore, res.projectionBefore);
        maxProjectionAfter = Math.max(maxProjectionAfter, res.projectionAfter);
        mutatedElements += cpuLayer.ffnDown.rows * cpuLayer.ffnDown.cols;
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
        const cpuTarget = this.weightsCPU.layers[layer.layer]?.ffnDown;
        const gpuTarget = this.layers[layer.layer]?.ffnDown;
        if (!cpuTarget || !gpuTarget) continue;
        this.backupMatrix(`blk.${layer.layer}.ffn_down`, cpuTarget);
        fuseLowRankIntoAlignedQ8Matrix(
          cpuTarget,
          layer.A,
          layer.B,
          layer.rank,
          scale,
        );
        this.writeQ8MatrixToGPU(cpuTarget, gpuTarget);
        matricesFused++;
      } else if (layer.target === 'lm_head') {
        if (this.weightsCPU.outputWeight === this.weightsCPU.tokenEmbd) {
          this.weightsCPU.outputWeight = cloneAlignedQ8Tensor(
            this.weightsCPU.tokenEmbd,
          );
          this.outputWeightDetached = true;
        }
        this.backupMatrix('output.weight', this.weightsCPU.outputWeight);
        fuseLowRankIntoAlignedQ8Matrix(
          this.weightsCPU.outputWeight,
          layer.A,
          layer.B,
          layer.rank,
          scale,
        );
        this.writeQ8MatrixToGPU(this.weightsCPU.outputWeight, this.outputWeight);
        matricesFused++;
      }
    }
    return { matricesFused };
  }

  private getLayerMatricesByKey(
    layerIdx: number,
    name: string,
  ): { cpu: AlignedQ8Tensor; gpu: GPUQ8Matrix } | null {
    const cpuLayer = this.weightsCPU.layers[layerIdx];
    const gpuLayer = this.layers[layerIdx];
    if (!cpuLayer || !gpuLayer) return null;
    switch (name) {
      case 'attn_q':
        return { cpu: cpuLayer.attnQ, gpu: gpuLayer.attnQ };
      case 'attn_k':
        return { cpu: cpuLayer.attnK, gpu: gpuLayer.attnK };
      case 'attn_v':
        return { cpu: cpuLayer.attnV, gpu: gpuLayer.attnV };
      case 'attn_output':
        return { cpu: cpuLayer.attnOutput, gpu: gpuLayer.attnOutput };
      case 'ffn_gate':
        return { cpu: cpuLayer.ffnGate, gpu: gpuLayer.ffnGate };
      case 'ffn_up':
        return { cpu: cpuLayer.ffnUp, gpu: gpuLayer.ffnUp };
      case 'ffn_down':
        return { cpu: cpuLayer.ffnDown, gpu: gpuLayer.ffnDown };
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
        const pair = this.getLayerMatricesByKey(l, mk);
        if (!pair) continue;
        const key = `blk.${l}.${mk}`;
        this.backupMatrix(key, pair.cpu);
        this.restoreMatrixFromBackup(key, pair.cpu);
        const { meanAbsError } = degradeAlignedQ8Matrix(pair.cpu, clampedBits);
        this.writeQ8MatrixToGPU(pair.cpu, pair.gpu);
        const elems = pair.cpu.rows * pair.cpu.cols;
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
      const cpuLayer = this.weightsCPU.layers[l];
      const gpuLayer = this.layers[l];
      if (!cpuLayer || !gpuLayer) continue;

      const attnKey = `blk.${l}.attn_output`;
      this.backupMatrix(attnKey, cpuLayer.attnOutput);
      this.restoreMatrixFromBackup(attnKey, cpuLayer.attnOutput);
      const rAttn = pruneAlignedQ8MatrixWanda(
        cpuLayer.attnOutput,
        attnInputNorms[l] ?? new Float32Array(cpuLayer.attnOutput.cols).fill(1),
        targetSparsity,
      );
      this.writeQ8MatrixToGPU(cpuLayer.attnOutput, gpuLayer.attnOutput);
      zeroedWeights += rAttn.zeroedWeights;
      totalScoredWeights += rAttn.totalScoredWeights;

      const ffnKey = `blk.${l}.ffn_down`;
      this.backupMatrix(ffnKey, cpuLayer.ffnDown);
      this.restoreMatrixFromBackup(ffnKey, cpuLayer.ffnDown);
      const rFfn = pruneAlignedQ8MatrixWanda(
        cpuLayer.ffnDown,
        ffnInputNorms[l] ?? new Float32Array(cpuLayer.ffnDown.cols).fill(1),
        targetSparsity,
      );
      this.writeQ8MatrixToGPU(cpuLayer.ffnDown, gpuLayer.ffnDown);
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

  scaleMlpNeuron(layer: number, neuronIndex: number, scale: number): void {
    const cpuLayer = this.weightsCPU.layers[layer];
    const gpuLayer = this.layers[layer];
    if (!cpuLayer || !gpuLayer) {
      throw new Error(`Layer ${layer} out of range [0, ${this.config.nLayer})`);
    }
    if (neuronIndex < 0 || neuronIndex >= cpuLayer.ffnDown.cols) {
      throw new Error(
        `Neuron index ${neuronIndex} out of range [0, ${cpuLayer.ffnDown.cols})`,
      );
    }
    const key = `blk.${layer}.ffn_down`;
    this.backupMatrix(key, cpuLayer.ffnDown);
    const orig = this.weightBackups.get(key)!;
    const col = extractAlignedQ8Column(orig, neuronIndex);
    for (let i = 0; i < col.length; i++) col[i] *= scale;
    setAlignedQ8Column(cpuLayer.ffnDown, neuronIndex, col);
    this.writeQ8MatrixToGPU(cpuLayer.ffnDown, gpuLayer.ffnDown);
  }

  restoreWeights(): number {
    let restored = 0;
    for (const [key, orig] of this.weightBackups.entries()) {
      if (key === 'output.weight') {
        if (this.outputWeightDetached) {
          this.weightsCPU.outputWeight = this.weightsCPU.tokenEmbd;
          this.outputWeightDetached = false;
        } else {
          this.weightsCPU.outputWeight.quants.set(orig.quants);
          this.weightsCPU.outputWeight.scales.set(orig.scales);
        }
        this.writeQ8MatrixToGPU(this.weightsCPU.outputWeight, this.outputWeight);
        restored++;
        continue;
      }
      const m =
        /^blk\.(\d+)\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)$/.exec(
          key,
        );
      if (!m) continue;
      const pair = this.getLayerMatricesByKey(Number(m[1]), m[2]);
      if (!pair) continue;
      pair.cpu.quants.set(orig.quants);
      pair.cpu.scales.set(orig.scales);
      this.writeQ8MatrixToGPU(pair.cpu, pair.gpu);
      restored++;
    }
    this.weightBackups.clear();
    return restored;
  }

  getTokenEmbeddingRow(tokenId: number): Float32Array {
    return dequantizeAlignedQ8Row(this.weightsCPU.tokenEmbd, tokenId);
  }

  getTokenEmbdWeight(): AlignedQ8Tensor {
    return this.weightsCPU.tokenEmbd;
  }

  getLoRABaseWeights(): {
    outputNorm: Float32Array;
    outputWeight: AlignedQ8Tensor;
    layerFfnDowns: AlignedQ8Tensor[];
  } {
    return {
      outputNorm: this.weightsCPU.outputNorm,
      outputWeight: this.weightsCPU.outputWeight,
      layerFfnDowns: this.weightsCPU.layers.map((l) => l.ffnDown),
    };
  }

  private makePipeline(
    code: string,
    bindingTypes: Array<'uniform' | 'read-only-storage' | 'storage'>,
  ): GPUComputePipeline {
    const module = this.device.createShaderModule({ code });
    const entries: GPUBindGroupLayoutEntry[] = bindingTypes.map((type, idx) => ({
      binding: idx,
      visibility: GPUShaderStage.COMPUTE,
      buffer: {
        type,
        hasDynamicOffset: type === 'uniform',
      },
    }));
    const bindGroupLayout = this.device.createBindGroupLayout({ entries });
    const layout = this.device.createPipelineLayout({
      bindGroupLayouts: [bindGroupLayout],
    });
    return this.device.createComputePipeline({
      layout,
      compute: { module, entryPoint: 'main' },
    });
  }

  private makeBindGroup(
    pipeline: GPUComputePipeline,
    buffers: GPUBuffer[],
  ): GPUBindGroup {
    const entries: GPUBindGroupEntry[] = [
      {
        binding: 0,
        resource: {
          buffer: this.uniformPoolBuf,
          offset: 0,
          size: 48,
        },
      },
      ...buffers.map((buffer, idx) => ({
        binding: idx + 1,
        resource: { buffer },
      })),
    ];
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    });
  }

  private ensureSteerPool(neededVectors: number): void {
    if (neededVectors <= this.steerPoolCapacity) return;
    const nextCap = Math.max(neededVectors, this.steerPoolCapacity * 2);
    const oldBuf = this.steerPoolBuf;
    const idx = this.allBuffers.indexOf(oldBuf);
    if (idx >= 0) this.allBuffers.splice(idx, 1);
    oldBuf.destroy();

    this.steerPoolCapacity = nextCap;
    this.steerPoolStaging = new Float32Array(nextCap * this.config.nEmbd);
    this.steerPoolBuf = this.allocBuffer(
      this.steerPoolStaging.byteLength,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    );
    this.steerBG = this.makeBindGroup(this.steerPipeline, [
      this.xBuf,
      this.steerPoolBuf,
    ]);
  }

  private ensureTraceStaging(byteLength: number): GPUBuffer {
    const aligned = Math.max(4, Math.ceil(byteLength / 4) * 4);
    if (this.traceStagingBuf && this.traceStagingSize >= aligned) {
      return this.traceStagingBuf;
    }
    if (this.traceStagingBuf) {
      const idx = this.allBuffers.indexOf(this.traceStagingBuf);
      if (idx >= 0) this.allBuffers.splice(idx, 1);
      this.traceStagingBuf.destroy();
    }
    this.traceStagingSize = aligned;
    this.traceStagingBuf = this.allocBuffer(
      aligned,
      GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    );
    return this.traceStagingBuf;
  }

  private allocUniformSlot(
    fill: (u32: Uint32Array, f32: Float32Array, base: number) => void,
  ): number {
    if (this.uniformSlot >= this.maxUniformSlots) {
      throw new Error('Uniform pool exhausted');
    }
    const byteOffset = this.uniformSlot * UNIFORM_ALIGN;
    const wordBase = byteOffset >>> 2;
    fill(this.uniformU32, this.uniformF32, wordBase);
    this.uniformSlot++;
    return byteOffset;
  }

  private flushUniforms(): void {
    if (this.uniformSlot === 0) return;
    this.device.queue.writeBuffer(
      this.uniformPoolBuf,
      0,
      this.uniformStaging,
      0,
      this.uniformSlot * UNIFORM_ALIGN,
    );
  }

  private encodeRmsNorm(
    pass: GPUComputePassEncoder,
    bg: GPUBindGroup,
    headDim: number,
    numHeads = 1,
  ): void {
    const off = this.allocUniformSlot((u32, f32, b) => {
      u32[b + 0] = headDim * numHeads;
      f32[b + 1] = this.config.rmsNormEps;
      u32[b + 2] = headDim;
      u32[b + 3] = numHeads;
    });
    pass.setPipeline(this.rmsnormPipeline);
    pass.setBindGroup(0, bg, [off]);
    pass.dispatchWorkgroups(numHeads, 1, 1);
  }

  private encodeMatvec(
    pass: GPUComputePassEncoder,
    bg: GPUBindGroup,
    w: GPUQ8Matrix,
    hasBias = false,
  ): void {
    const totalWGs = Math.ceil(w.rows / 4);
    const gridX = Math.min(totalWGs, MAX_WG_X);
    const gridY = Math.ceil(totalWGs / gridX);
    const off = this.allocUniformSlot((u32, _f32, b) => {
      u32[b + 0] = w.rows;
      u32[b + 1] = w.cols;
      u32[b + 2] = hasBias ? 1 : 0;
      u32[b + 3] = gridX;
    });
    pass.setPipeline(this.matvecPipeline);
    pass.setBindGroup(0, bg, [off]);
    pass.dispatchWorkgroups(gridX, gridY, 1);
  }

  private async readBufferF32(
    src: GPUBuffer,
    staging: GPUBuffer,
    count: number,
  ): Promise<Float32Array> {
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(src, 0, staging, 0, count * 4);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(staging.getMappedRange(0, count * 4)).slice();
    staging.unmap();
    return copy;
  }

  resetKV(): void {
    const encoder = this.device.createCommandEncoder();
    encoder.clearBuffer(this.kCacheBuf);
    encoder.clearBuffer(this.vCacheBuf);
    this.device.queue.submit([encoder.finish()]);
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
    const qDim = cfg.nHead * cfg.headDim;

    // Upload initial token embedding vector
    dequantizeAlignedQ8Row(
      this.weightsCPU.tokenEmbd,
      tokenId,
      this.embedRowScratch,
    );
    this.device.queue.writeBuffer(
      this.xBuf,
      0,
      this.embedRowScratch.buffer,
      this.embedRowScratch.byteOffset,
      this.embedRowScratch.byteLength,
    );

    const skipLogits = Boolean(options?.skipLogits);
    const captureLens = Boolean(options?.captureLogitLens);
    const lensLayerSet = options?.logitLensLayers
      ? new Set(options.logitLensLayers)
      : null;
    const captureHidden = Boolean(options?.captureHiddenStates);
    const captureTelemetry = Boolean(options?.captureTelemetry);
    const captureFfnMids = Boolean(options?.captureFfnMids);
    const captureAttnOuts = Boolean(options?.captureAttnOuts);
    const captureDLA = Boolean(options?.captureDLA);
    const patchResidual = options?.patchResidual;
    const probeLayer = options?.probeLayer;
    const lensTopK = options?.logitLensTopK ?? 5;
    const surgery = options?.surgery;
    const schedule = buildLayerSchedule(cfg.nLayer, surgery);
    const ropeScale = surgery?.ropeScale ?? 1.0;
    const noiseSigma = surgery?.noiseSigma ?? 0;
    const noiseLo = Math.floor(cfg.nLayer * 0.25);
    const noiseHi = Math.max(noiseLo, Math.floor(cfg.nLayer * 0.75));
    const hasNoise = noiseSigma > 1e-6;

    const hasTracing =
      captureLens ||
      captureHidden ||
      captureTelemetry ||
      captureFfnMids ||
      captureAttnOuts ||
      captureDLA;

    // Pre-pack all active steering vectors (+ optional Thought Fever noise vectors)
    // across layers in ONE writeBuffer so everything runs inside the single compute pass.
    const steerOffsets = new Map<string, number>();
    const noiseOffsets = new Map<number, number>();
    let packedSteerSlots = 0;
    {
      let needed = 0;
      if (channels && channels.length > 0) {
        for (let ci = 0; ci < channels.length; ci++) {
          const ch = channels[ci];
          if (Math.abs(ch.alpha) <= 1e-7 || ch.vectors.length === 0) continue;
          const lo = Math.max(0, ch.layerStart);
          const hi = Math.min(cfg.nLayer - 1, ch.layerEnd);
          for (let l = lo; l <= hi; l++) {
            if (ch.vectors[l]) needed++;
          }
        }
      }
      if (hasNoise) {
        needed += noiseHi - noiseLo + 1;
      }
      if (needed > 0) {
        this.ensureSteerPool(needed);
        if (channels && channels.length > 0) {
          for (let ci = 0; ci < channels.length; ci++) {
            const ch = channels[ci];
            if (Math.abs(ch.alpha) <= 1e-7 || ch.vectors.length === 0) continue;
            const lo = Math.max(0, ch.layerStart);
            const hi = Math.min(cfg.nLayer - 1, ch.layerEnd);
            for (let l = lo; l <= hi; l++) {
              const vec = ch.vectors[l];
              if (!vec) continue;
              const elemOff = packedSteerSlots * cfg.nEmbd;
              this.steerPoolStaging.set(vec, elemOff);
              steerOffsets.set(`${l}:${ci}`, elemOff);
              packedSteerSlots++;
            }
          }
        }
        if (hasNoise) {
          for (let l = noiseLo; l <= noiseHi; l++) {
            const noiseVec = makeGaussianNoiseVector(
              cfg.nEmbd,
              ((pos + 1) * 2654435761 + l * 40503 + tokenId * 97) >>> 0,
            );
            const elemOff = packedSteerSlots * cfg.nEmbd;
            this.steerPoolStaging.set(noiseVec, elemOff);
            noiseOffsets.set(l, elemOff);
            packedSteerSlots++;
          }
        }
        this.device.queue.writeBuffer(
          this.steerPoolBuf,
          0,
          this.steerPoolStaging.buffer,
          this.steerPoolStaging.byteOffset,
          packedSteerSlots * cfg.nEmbd * 4,
        );
      }
    }

    // Lazily size batched readback buffer when any tracing/capture flag is active.
    let traceBuf: GPUBuffer | null = null;
    let traceByteOffset = 0;
    const traceOps: TraceCopyOp[] = [];
    if (hasTracing) {
      let maxBytes = 0;
      for (const { layer: l } of schedule) {
        const bypassed = isLayerBypassed(surgery, l);
        if (!bypassed) {
          if (captureTelemetry || captureAttnOuts) maxBytes += qDim * 4;
          if (captureDLA) maxBytes += cfg.nEmbd * 4 * 2;
          if (captureFfnMids) maxBytes += cfg.nFf * 4;
        }
        if (captureHidden || captureTelemetry || captureLens) {
          maxBytes += cfg.nEmbd * 4;
        }
        if (captureLens && (!lensLayerSet || lensLayerSet.has(l))) {
          maxBytes += cfg.nVocab * 4;
        }
      }
      if (captureFfnMids || captureHidden || captureDLA) {
        maxBytes += cfg.nEmbd * 4;
      }
      if (!skipLogits) {
        maxBytes += cfg.nVocab * 4;
      }
      traceBuf = this.ensureTraceStaging(maxBytes);
    }

    let encoder = this.device.createCommandEncoder();
    let activePass: GPUComputePassEncoder | null = null;
    this.uniformSlot = 0;

    const ensurePass = (): GPUComputePassEncoder => {
      if (!activePass) {
        activePass = encoder.beginComputePass();
      }
      return activePass;
    };

    const endPass = (): void => {
      if (activePass) {
        activePass.end();
        activePass = null;
      }
    };

    const submitBatch = (): void => {
      endPass();
      this.flushUniforms();
      this.device.queue.submit([encoder.finish()]);
      this.uniformSlot = 0;
      encoder = this.device.createCommandEncoder();
    };

    const recordTraceCopy = (
      src: GPUBuffer,
      count: number,
      makeOp: (byteOffset: number) => TraceCopyOp,
    ): void => {
      if (!traceBuf) return;
      endPass();
      const byteOffset = traceByteOffset;
      encoder.copyBufferToBuffer(src, 0, traceBuf, byteOffset, count * 4);
      traceOps.push(makeOp(byteOffset));
      traceByteOffset += count * 4;
    };

    const ffnMids: Float32Array[] | undefined = captureFfnMids
      ? new Array(cfg.nLayer)
      : undefined;
    const attnOuts: Float32Array[] | undefined = captureAttnOuts
      ? new Array(cfg.nLayer)
      : undefined;

    for (const { layer: l, pass: layerPass } of schedule) {
      if (isLayerBypassed(surgery, l)) {
        if (ffnMids) ffnMids[l] = new Float32Array(cfg.nFf);
        if (attnOuts) attnOuts[l] = new Float32Array(qDim);
        if (patchResidual?.has(l)) {
          submitBatch();
          const pVec = patchResidual.get(l)!;
          this.device.queue.writeBuffer(
            this.xBuf,
            0,
            pVec.buffer,
            pVec.byteOffset,
            pVec.byteLength,
          );
        }
        if (captureHidden || captureTelemetry || captureLens) {
          recordTraceCopy(this.xBuf, cfg.nEmbd, (byteOffset) => ({
            kind: 'hidden',
            layer: l,
            pass: layerPass,
            bypassed: true,
            byteOffset,
            count: cfg.nEmbd,
          }));
          if (captureLens && (!lensLayerSet || lensLayerSet.has(l))) {
            const p = ensurePass();
            this.encodeRmsNorm(p, this.outNormBG, cfg.nEmbd);
            this.encodeMatvec(p, this.lmHeadBG, this.outputWeight);
            recordTraceCopy(this.logitsBuf, cfg.nVocab, (byteOffset) => ({
              kind: 'lensLogits',
              layer: l,
              pass: layerPass,
              byteOffset,
              count: cfg.nVocab,
            }));
          }
        }
        continue;
      }

      const layer = this.layers[l];
      const bg = this.layerBGs[l];

      const p0 = ensurePass();
      this.encodeRmsNorm(p0, bg.attnNorm, cfg.nEmbd);
      this.encodeMatvec(p0, bg.attnQ, layer.attnQ, Boolean(layer.attnQBias));
      this.encodeMatvec(p0, bg.attnK, layer.attnK, Boolean(layer.attnKBias));
      this.encodeMatvec(p0, bg.attnV, layer.attnV, Boolean(layer.attnVBias));

      if (bg.attnQNorm && this.qkScratchBuf) {
        this.encodeRmsNorm(p0, bg.attnQNorm, cfg.headDim, cfg.nHead);
        endPass();
        encoder.copyBufferToBuffer(this.qkScratchBuf, 0, this.qBuf, 0, qDim * 4);
      }
      if (bg.attnKNorm && this.qkScratchBuf) {
        this.encodeRmsNorm(ensurePass(), bg.attnKNorm, cfg.headDim, cfg.nHeadKv);
        endPass();
        encoder.copyBufferToBuffer(this.qkScratchBuf, 0, this.kBuf, 0, kvDim * 4);
      }

      const p1 = ensurePass();

      // RoPE (skipped on NoPE layers, e.g. SmolLM3 every 4th layer)
      const skipRope =
        (cfg.noRopeLayerInterval ?? 0) > 0 &&
        (l + 1) % cfg.noRopeLayerInterval! === 0;
      if (!skipRope) {
        const ropeOff = this.allocUniformSlot((u32, f32, b) => {
          u32[b + 0] = cfg.nHead;
          u32[b + 1] = cfg.nHeadKv;
          u32[b + 2] = cfg.headDim;
          u32[b + 3] = pos;
          f32[b + 4] = cfg.ropeFreqBase;
          u32[b + 5] = cfg.ropeType === 'neox' ? 1 : 0;
          f32[b + 6] = ropeScale;
          u32[b + 7] = 0;
        });
        const totalRopePairs = (cfg.nHead + cfg.nHeadKv) * (cfg.headDim >>> 1);
        p1.setPipeline(this.ropePipeline);
        p1.setBindGroup(0, this.ropeBG, [ropeOff]);
        p1.dispatchWorkgroups(Math.ceil(totalRopePairs / 64), 1, 1);
      }

      // Write K/V to cache
      const layerOffset = l * this.kvLayerStride;
      const kvOff = this.allocUniformSlot((u32, _f32, b) => {
        u32[b + 0] = kvDim;
        u32[b + 1] = layerOffset;
        u32[b + 2] = pos;
        u32[b + 3] = 0;
      });
      p1.setPipeline(this.kvWritePipeline);
      p1.setBindGroup(0, this.kvWriteBG, [kvOff]);
      p1.dispatchWorkgroups(Math.ceil(kvDim / 64), 1, 1);

      // GQA attention with optional head muting bitmask
      const [muteLo, muteHi] = encodeMutedHeadMasks(surgery, l);
      const attnOff = this.allocUniformSlot((u32, f32, b) => {
        u32[b + 0] = cfg.nHead;
        u32[b + 1] = cfg.nHeadKv;
        u32[b + 2] = cfg.headDim;
        u32[b + 3] = pos + 1;
        u32[b + 4] = this.maxSeqLen;
        u32[b + 5] = layerOffset;
        f32[b + 6] = 1 / Math.sqrt(cfg.headDim);
        u32[b + 7] = muteLo;
        u32[b + 8] = muteHi;
        u32[b + 9] = 0;
        u32[b + 10] = 0;
        u32[b + 11] = 0;
      });
      p1.setPipeline(this.attentionPipeline);
      p1.setBindGroup(0, this.attentionBG, [attnOff]);
      p1.dispatchWorkgroups(cfg.nHead, 1, 1);

      if (captureTelemetry || captureAttnOuts) {
        recordTraceCopy(this.attnOutBuf, qDim, (byteOffset) => ({
          kind: 'attnOut',
          layer: l,
          pass: layerPass,
          byteOffset,
          count: qDim,
        }));
      }

      const p2 = ensurePass();
      this.encodeMatvec(p2, bg.attnOut, layer.attnOutput);

      const res1Off = this.allocUniformSlot((u32, _f32, b) => {
        u32[b + 0] = cfg.nEmbd;
      });
      p2.setPipeline(this.residualAddPipeline);
      p2.setBindGroup(0, this.res1BG, [res1Off]);
      p2.dispatchWorkgroups(Math.ceil(cfg.nEmbd / 256), 1, 1);

      if (captureDLA) {
        recordTraceCopy(this.attnProjBuf, cfg.nEmbd, (byteOffset) => ({
          kind: 'dlaAttn',
          layer: l,
          byteOffset,
          count: cfg.nEmbd,
        }));
      }

      const p3 = ensurePass();
      this.encodeRmsNorm(p3, bg.ffnNorm, cfg.nEmbd);
      this.encodeMatvec(p3, bg.ffnGate, layer.ffnGate);
      this.encodeMatvec(p3, bg.ffnUp, layer.ffnUp);

      const swiOff = this.allocUniformSlot((u32, _f32, b) => {
        u32[b + 0] = cfg.nFf;
      });
      p3.setPipeline(this.swigluPipeline);
      p3.setBindGroup(0, this.swigluBG, [swiOff]);
      p3.dispatchWorkgroups(Math.ceil(cfg.nFf / 256), 1, 1);

      if (captureFfnMids) {
        recordTraceCopy(this.ffnMidBuf, cfg.nFf, (byteOffset) => ({
          kind: 'ffnMid',
          layer: l,
          byteOffset,
          count: cfg.nFf,
        }));
      }

      const p4 = ensurePass();
      this.encodeMatvec(p4, bg.ffnDown, layer.ffnDown);

      const res2Off = this.allocUniformSlot((u32, _f32, b) => {
        u32[b + 0] = cfg.nEmbd;
      });
      p4.setPipeline(this.residualAddPipeline);
      p4.setBindGroup(0, this.res2BG, [res2Off]);
      p4.dispatchWorkgroups(Math.ceil(cfg.nEmbd / 256), 1, 1);

      if (captureDLA) {
        recordTraceCopy(this.ffnOutBuf, cfg.nEmbd, (byteOffset) => ({
          kind: 'dlaMlp',
          layer: l,
          byteOffset,
          count: cfg.nEmbd,
        }));
      }

      // Apply residual-stream steering channels active at this layer
      if (channels && channels.length > 0 && packedSteerSlots > 0) {
        let hasCastAtLayer = false;
        const activeIdx: number[] = [];
        for (let ci = 0; ci < channels.length; ci++) {
          const ch = channels[ci];
          if (
            l >= ch.layerStart &&
            l <= ch.layerEnd &&
            Math.abs(ch.alpha) > 1e-7 &&
            ch.vectors[l]
          ) {
            activeIdx.push(ci);
            if (
              Boolean(ch.conditionVectors?.[l]) &&
              ch.conditionThreshold !== undefined
            ) {
              hasCastAtLayer = true;
            }
          }
        }

        if (activeIdx.length > 0) {
          if (!hasCastAtLayer) {
            // Fast path: dispatch all active steering vectors directly inside the current compute pass!
            const ps = ensurePass();
            ps.setPipeline(this.steerPipeline);
            for (const ci of activeIdx) {
              const ch = channels[ci];
              const vecOff = steerOffsets.get(`${l}:${ci}`) ?? 0;
              const steerOff = this.allocUniformSlot((u32, f32, b) => {
                u32[b + 0] = cfg.nEmbd;
                f32[b + 1] = ch.alpha;
                u32[b + 2] = ch.mode === 'abliterate' ? 1 : 0;
                u32[b + 3] = ch.normPreserve ? 1 : 0;
                u32[b + 4] = vecOff;
                u32[b + 5] = 0;
                u32[b + 6] = 0;
                u32[b + 7] = 0;
              });
              ps.setBindGroup(0, this.steerBG, [steerOff]);
              ps.dispatchWorkgroups(1, 1, 1);
            }
          } else {
            // CAST path: conditionally gate each channel against live hidden state
            submitBatch();
            let currentH = await this.readBufferF32(
              this.xBuf,
              this.readbackHiddenBuf,
              cfg.nEmbd,
            );
            for (const ci of activeIdx) {
              const ch = channels[ci];
              if (!shouldApplyChannelAtLayer(currentH, ch, l)) continue;
              const vecOff = steerOffsets.get(`${l}:${ci}`) ?? 0;
              const steerOff = this.allocUniformSlot((u32, f32, b) => {
                u32[b + 0] = cfg.nEmbd;
                f32[b + 1] = ch.alpha;
                u32[b + 2] = ch.mode === 'abliterate' ? 1 : 0;
                u32[b + 3] = ch.normPreserve ? 1 : 0;
                u32[b + 4] = vecOff;
                u32[b + 5] = 0;
                u32[b + 6] = 0;
                u32[b + 7] = 0;
              });
              const ps = ensurePass();
              ps.setPipeline(this.steerPipeline);
              ps.setBindGroup(0, this.steerBG, [steerOff]);
              ps.dispatchWorkgroups(1, 1, 1);
              submitBatch();
              currentH = await this.readBufferF32(
                this.xBuf,
                this.readbackHiddenBuf,
                cfg.nEmbd,
              );
            }
          }
        }
      }

      // Optional Thought Fever (Gaussian activation perturbation in middle layer band)
      if (hasNoise && noiseOffsets.has(l)) {
        const vecOff = noiseOffsets.get(l)!;
        const ps = ensurePass();
        ps.setPipeline(this.steerPipeline);
        const noiseOff = this.allocUniformSlot((u32, f32, b) => {
          u32[b + 0] = cfg.nEmbd;
          f32[b + 1] = noiseSigma;
          u32[b + 2] = 0; // add
          u32[b + 3] = 1; // normPreserve
          u32[b + 4] = vecOff;
          u32[b + 5] = 0;
          u32[b + 6] = 0;
          u32[b + 7] = 0;
        });
        ps.setBindGroup(0, this.steerBG, [noiseOff]);
        ps.dispatchWorkgroups(1, 1, 1);
      }

      if (patchResidual?.has(l)) {
        submitBatch();
        const pVec = patchResidual.get(l)!;
        this.device.queue.writeBuffer(
          this.xBuf,
          0,
          pVec.buffer,
          pVec.byteOffset,
          pVec.byteLength,
        );
      }

      // Passive live mood stethoscope: copy one layer's residual vector into readbackHiddenBuf (4 KB)
      if (!hasTracing && !skipLogits && probeLayer === l) {
        endPass();
        encoder.copyBufferToBuffer(
          this.xBuf,
          0,
          this.readbackHiddenBuf,
          0,
          cfg.nEmbd * 4,
        );
      }

      if (captureHidden || captureLens || captureTelemetry) {
        recordTraceCopy(this.xBuf, cfg.nEmbd, (byteOffset) => ({
          kind: 'hidden',
          layer: l,
          pass: layerPass,
          bypassed: false,
          byteOffset,
          count: cfg.nEmbd,
        }));
        if (captureLens && (!lensLayerSet || lensLayerSet.has(l))) {
          const pl = ensurePass();
          this.encodeRmsNorm(pl, this.outNormBG, cfg.nEmbd);
          this.encodeMatvec(pl, this.lmHeadBG, this.outputWeight);
          recordTraceCopy(this.logitsBuf, cfg.nVocab, (byteOffset) => ({
            kind: 'lensLogits',
            layer: l,
            pass: layerPass,
            byteOffset,
            count: cfg.nVocab,
          }));
        }
      }
    }

    if (captureFfnMids || captureHidden || captureDLA) {
      recordTraceCopy(this.xBuf, cfg.nEmbd, (byteOffset) => ({
        kind: 'preOutputNorm',
        byteOffset,
        count: cfg.nEmbd,
      }));
    }

    // Fast path: no tracing requested
    if (!hasTracing) {
      if (skipLogits) {
        // Pipelined prefill: submit and return immediately without stalling on GPU readback!
        endPass();
        this.flushUniforms();
        this.device.queue.submit([encoder.finish()]);
        return { logits: EMPTY_F32 };
      }

      const pf = ensurePass();
      this.encodeRmsNorm(pf, this.outNormBG, cfg.nEmbd);
      this.encodeMatvec(pf, this.lmHeadBG, this.outputWeight);
      endPass();
      encoder.copyBufferToBuffer(
        this.logitsBuf,
        0,
        this.readbackLogitsBuf,
        0,
        cfg.nVocab * 4,
      );
      this.flushUniforms();
      this.device.queue.submit([encoder.finish()]);

      const captureProbe =
        probeLayer !== undefined &&
        probeLayer >= 0 &&
        probeLayer < cfg.nLayer;
      if (captureProbe) {
        await Promise.all([
          this.readbackLogitsBuf.mapAsync(GPUMapMode.READ),
          this.readbackHiddenBuf.mapAsync(GPUMapMode.READ),
        ]);
        const logits = new Float32Array(
          this.readbackLogitsBuf.getMappedRange(0, cfg.nVocab * 4),
        ).slice();
        const probeHidden = new Float32Array(
          this.readbackHiddenBuf.getMappedRange(0, cfg.nEmbd * 4),
        ).slice();
        this.readbackLogitsBuf.unmap();
        this.readbackHiddenBuf.unmap();
        return { logits, probeHidden };
      }

      await this.readbackLogitsBuf.mapAsync(GPUMapMode.READ);
      const logits = new Float32Array(
        this.readbackLogitsBuf.getMappedRange(0, cfg.nVocab * 4),
      ).slice();
      this.readbackLogitsBuf.unmap();
      return { logits };
    }

    // Batched trace path: finish final LM head (unless skipLogits) and do ONE mapAsync!
    if (!skipLogits) {
      const pf = ensurePass();
      this.encodeRmsNorm(pf, this.outNormBG, cfg.nEmbd);
      this.encodeMatvec(pf, this.lmHeadBG, this.outputWeight);
      recordTraceCopy(this.logitsBuf, cfg.nVocab, (byteOffset) => ({
        kind: 'logits',
        byteOffset,
        count: cfg.nVocab,
      }));
    }

    endPass();
    this.flushUniforms();
    this.device.queue.submit([encoder.finish()]);

    const logitLens: LogitLensLayer[] | undefined = captureLens ? [] : undefined;
    const hiddenStates: Float32Array[] | undefined = captureHidden
      ? []
      : undefined;
    const telemetry: LayerTelemetry[] | undefined = captureTelemetry
      ? []
      : undefined;
    const dlaAttnDeltas: Array<Float32Array | null> | undefined = captureDLA
      ? new Array(cfg.nLayer).fill(null)
      : undefined;
    const dlaMlpDeltas: Array<Float32Array | null> | undefined = captureDLA
      ? new Array(cfg.nLayer).fill(null)
      : undefined;

    let logits: Float32Array = EMPTY_F32;
    let preOutputNorm: Float32Array | undefined;

    if (traceBuf && traceByteOffset > 0) {
      await traceBuf.mapAsync(GPUMapMode.READ, 0, traceByteOffset);
      const mapped = traceBuf.getMappedRange(0, traceByteOffset);
      const headEnergyMap = new Map<string, number[]>();
      const hiddenMap = new Map<string, Float32Array>();

      for (const op of traceOps) {
        const view = new Float32Array(mapped, op.byteOffset, op.count);
        switch (op.kind) {
          case 'attnOut': {
            const copy = captureAttnOuts ? view.slice() : null;
            if (attnOuts && copy) attnOuts[op.layer] = copy;
            if (captureTelemetry) {
              headEnergyMap.set(
                `${op.layer}:${op.pass}`,
                computeHeadEnergies(view, cfg.nHead, cfg.headDim),
              );
            }
            break;
          }
          case 'dlaAttn': {
            if (dlaAttnDeltas) {
              const prev = dlaAttnDeltas[op.layer];
              if (!prev) dlaAttnDeltas[op.layer] = view.slice();
              else residualAddCPU(prev, view);
            }
            break;
          }
          case 'ffnMid': {
            if (ffnMids) ffnMids[op.layer] = view.slice();
            break;
          }
          case 'dlaMlp': {
            if (dlaMlpDeltas) {
              const prev = dlaMlpDeltas[op.layer];
              if (!prev) dlaMlpDeltas[op.layer] = view.slice();
              else residualAddCPU(prev, view);
            }
            break;
          }
          case 'hidden': {
            const hCopy = view.slice();
            hiddenMap.set(`${op.layer}:${op.pass}`, hCopy);
            if (hiddenStates && op.pass === 0) hiddenStates.push(hCopy);
            if (telemetry) {
              const headEnergies = op.bypassed
                ? new Array(cfg.nHead).fill(0)
                : (headEnergyMap.get(`${op.layer}:${op.pass}`) ??
                  new Array(cfg.nHead).fill(0));
              telemetry.push({
                layer: op.layer,
                pass: op.pass,
                bypassed: op.bypassed,
                activationEnergy: l2Norm(hCopy),
                headEnergies,
              });
            }
            break;
          }
          case 'lensLogits': {
            if (logitLens) {
              const hCopy = hiddenMap.get(`${op.layer}:${op.pass}`);
              logitLens.push({
                layer: op.layer,
                topTokens: topKTokensFromLogits(view, lensTopK, this.tokenizer),
                residualNorm: hCopy ? l2Norm(hCopy) : 0,
                steeringAlignment: hCopy
                  ? computeSteeringAlignment(hCopy, op.layer, channels)
                  : 0,
              });
            }
            break;
          }
          case 'preOutputNorm': {
            preOutputNorm = view.slice();
            break;
          }
          case 'logits': {
            logits = view.slice();
            break;
          }
        }
      }
      traceBuf.unmap();
    }

    let dla: DLAEntry[] | undefined;
    if (captureDLA && dlaAttnDeltas && dlaMlpDeltas && preOutputNorm) {
      let targetId = options?.dlaTokenId;
      if (targetId === undefined && logits.length > 0) {
        targetId = 0;
        let best = logits[0];
        for (let i = 1; i < logits.length; i++) {
          if (logits[i] > best) {
            best = logits[i];
            targetId = i;
          }
        }
      }
      if (targetId !== undefined) {
        dla = computeDLAFromDeltas(
          dlaAttnDeltas,
          dlaMlpDeltas,
          preOutputNorm,
          this.weightsCPU.outputNorm,
          this.weightsCPU.outputWeight,
          targetId,
          cfg.rmsNormEps,
        );
      }
    }

    return {
      logits,
      logitLens,
      hiddenStates,
      telemetry,
      ffnMids,
      attnOuts,
      preOutputNorm,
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
        skipLogits: true,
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

    const recentTokens = [...promptTokens];
    for (let i = 0; i < promptTokens.length; i++) {
      if (options.signal?.aborted) return;
      const isLastPrompt = i === promptTokens.length - 1;
      lastResult = await this.forwardToken(promptTokens[i], pos, channels, {
        skipLogits: !isLastPrompt,
        captureLogitLens: isLastPrompt && Boolean(options.captureLogitLens),
        logitLensTopK: options.logitLensTopK,
        logitLensLayers: options.logitLensLayers,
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
      const piece =
        isStop && stopIds.has(tokenId)
          ? decoder.flush()
          : decoder.push(tokenId) +
            (step === maxTokens - 1 ? decoder.flush() : '');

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
        logitLensLayers: options.logitLensLayers,
        captureTelemetry: Boolean(options.captureTelemetry),
        captureDLA: Boolean(options.captureDLA),
        probeLayer,
        surgery: options.surgery,
      });
      pos++;
    }
  }

  destroy(): void {
    for (const buf of this.allBuffers) {
      buf.destroy();
    }
    this.allBuffers.length = 0;
  }
}
