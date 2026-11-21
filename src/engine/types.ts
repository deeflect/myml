export enum GGMLType {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q8_0 = 8,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  BF16 = 30,
}

export type RopeType = 'norm' | 'neox';

export interface ModelConfig {
  architecture: string;
  nEmbd: number;
  nLayer: number;
  nHead: number;
  nHeadKv: number;
  headDim: number;
  nFf: number;
  nVocab: number;
  rmsNormEps: number;
  ropeFreqBase: number;
  ropeType: RopeType;
  noRopeLayerInterval?: number;
  tieWordEmbeddings: boolean;
  hasQkvBias: boolean;
  hasQkNorm: boolean;
  contextLength: number;
  bosTokenId: number;
  eosTokenId: number;
  chatTemplate?: string;
}

export type GGUFMetadataValue =
  | number
  | bigint
  | boolean
  | string
  | GGUFMetadataValue[];

export interface GGUFTensorInfo {
  name: string;
  nDims: number;
  dims: number[];
  type: GGMLType;
  offset: number;
  numElements: number;
  byteLength: number;
}

export interface GGUFModelInfo {
  version: number;
  tensorCount: number;
  kvCount: number;
  alignment: number;
  dataOffset: number;
  metadata: Record<string, GGUFMetadataValue>;
  tensors: GGUFTensorInfo[];
  tensorMap: Record<string, GGUFTensorInfo>;
  config: ModelConfig;
}

export interface LoadedGGUF {
  info: GGUFModelInfo;
  buffer: ArrayBuffer;
  getTensorBytes(name: string): Uint8Array | null;
}

export interface AlignedQ8Tensor {
  quants: Uint32Array;
  scales: Float32Array;
  rows: number;
  cols: number;
}

export type SteeringMode = 'add' | 'abliterate';
export type SteeringSource = 'builtin' | 'minted' | 'imported';

export interface SteeringChannel {
  id: string;
  label: string;
  leftLabel: string;
  rightLabel: string;
  alpha: number;
  mode: SteeringMode;
  layerStart: number;
  layerEnd: number;
  normPreserve: boolean;
  vectors: Float32Array[];
  separability: number[];
  source: SteeringSource;
  conditionVectors?: Float32Array[];
  conditionThreshold?: number;
  conditionChannelId?: string;
}

export interface LogitLensToken {
  id: number;
  text: string;
  prob: number;
}

export interface LogitLensLayer {
  layer: number;
  topTokens: LogitLensToken[];
  residualNorm: number;
  steeringAlignment: number;
}

export interface LayerLoopConfig {
  start: number;
  end: number;
  repeats: number;
}

export interface SurgeryConfig {
  bypassedLayers?: Set<number> | number[];
  layerLoop?: LayerLoopConfig | null;
  mutedHeads?: Record<number, number[]>;
  ropeScale?: number;
  noiseSigma?: number;
}

export interface LayerTelemetry {
  layer: number;
  pass: number;
  bypassed: boolean;
  activationEnergy: number;
  headEnergies: number[];
}

export interface WeightAbliterationOptions {
  beta?: number;
  layerStart?: number;
  layerEnd?: number;
  targets?: Array<'attn_output' | 'ffn_down'>;
}

export interface WeightAbliterationResult {
  layersModified: number[];
  matricesModified: number;
  mutatedWeightFraction: number;
  maxProjectionBefore: number;
  maxProjectionAfter: number;
}

export type LoRATargetKind = 'ffn_down' | 'lm_head';

export interface LoRAAdapterLayer {
  name: string;
  target: LoRATargetKind;
  layer?: number;
  rank: number;
  alpha: number;
  dIn: number;
  dOut: number;
  A: Float32Array; // [rank, dIn] row-major
  B: Float32Array; // [dOut, rank] row-major
}

export interface LoRAAdapter {
  rank: number;
  alpha: number;
  architecture: string;
  layers: LoRAAdapterLayer[];
}

export interface LoRATrainPair {
  prompt: string;
  target: string;
}

export interface LoRATrainOptions {
  rank?: number;
  alpha?: number;
  targets?: LoRATargetKind[];
  lastKLayers?: number;
  steps?: number;
  learningRate?: number;
  optimizer?: 'adamw' | 'sgd';
  weightDecay?: number;
  maxGradNorm?: number;
  seed?: number;
  useChatFormat?: boolean;
  signal?: AbortSignal;
}

export interface LoRATrainStep {
  step: number;
  totalSteps: number;
  loss: number;
  gradNorm: number;
  lr: number;
  elapsedMs: number;
}

export interface SamplerConfig {
  temperature?: number;
  topK?: number;
  topP?: number;
  minP?: number;
  topNSigma?: number;
  dryMultiplier?: number;
  dryBase?: number;
  dryAllowedLength?: number;
  xtcProbability?: number;
  xtcThreshold?: number;
  entropixEnabled?: boolean;
  logitBias?: Record<number, number>;
}

export interface EntropyMetrics {
  entropy: number;
  varentropy: number;
  state: 'flowing' | 'branching' | 'uncertain' | 'resampling';
  effectiveTemp: number;
  topProb: number;
}

export interface DLAEntry {
  layer: number;
  attnContribution: number;
  mlpContribution: number;
  total: number;
}

export interface ActivationPatchResult {
  promptBBaseTop: LogitLensToken[];
  promptBPatchedTop: LogitLensToken[];
  targetDeltaLogit: number;
  patchStart: number;
  patchEnd: number;
}

export interface WeightDegradeOptions {
  layerStart?: number;
  layerEnd?: number;
}

export interface WeightDegradeResult {
  bits: number;
  layersModified: number;
  mutatedWeightFraction: number;
  meanAbsError: number;
}

export interface WandaPruneOptions {
  sparsity: number;
  layerStart?: number;
  layerEnd?: number;
}

export interface WandaPruneResult {
  targetSparsity: number;
  actualSparsity: number;
  layersModified: number;
  zeroedWeights: number;
  totalScoredWeights: number;
}

export interface SurpriseToken {
  tokenId: number;
  text: string;
  nll: number;
  prob: number;
  topAlt: string;
  topAltProb: number;
  rank: number;
}

export interface SurpriseReport {
  tokens: SurpriseToken[];
  meanNll: number;
  perplexity: number;
  bitsPerByte: number;
}

export interface EvalItemResult {
  prompt: string;
  target: string;
  baseNll: number;
  sculptedNll: number;
  basePpl: number;
  sculptedPpl: number;
  improved: boolean;
}

export interface EvalReport {
  items: EvalItemResult[];
  baseMeanPpl: number;
  sculptedMeanPpl: number;
  deltaPpl: number;
  winRate: number;
}

export interface SAEFeatureActivation {
  index: number;
  activation: number;
  label?: string;
}

export interface SAEConfig {
  layer: number;
  dIn: number;
  dSae: number;
  topK: number;
  name: string;
}

export interface GenerationStep {
  tokenId: number;
  text: string;
  logprob?: number;
  done: boolean;
  tokenIndex: number;
  tokPerSec: number;
  logitLens?: LogitLensLayer[];
  telemetry?: LayerTelemetry[];
  entropy?: EntropyMetrics;
  dla?: DLAEntry[];
  topAlts?: LogitLensToken[];
  dialMeters?: Record<string, number>;
}

export interface GenerationOptions {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  seed?: number;
  stopTokenIds?: number[];
  captureLogitLens?: boolean;
  logitLensTopK?: number;
  logitLensLayers?: number[];
  captureTelemetry?: boolean;
  captureDLA?: boolean;
  captureTopAlts?: number;
  probeChannels?: SteeringChannel[];
  preserveThinkTags?: boolean;
  surgery?: SurgeryConfig;
  sampler?: SamplerConfig;
  signal?: AbortSignal;
}

export interface ForwardOptions {
  skipLogits?: boolean;
  captureLogitLens?: boolean;
  logitLensTopK?: number;
  logitLensLayers?: number[];
  captureHiddenStates?: boolean;
  captureTelemetry?: boolean;
  captureFfnMids?: boolean;
  captureAttnOuts?: boolean;
  captureDLA?: boolean;
  dlaTokenId?: number;
  probeLayer?: number;
  patchResidual?: Map<number, Float32Array>;
  surgery?: SurgeryConfig;
}

export interface ForwardResult {
  logits: Float32Array;
  logitLens?: LogitLensLayer[];
  hiddenStates?: Float32Array[];
  telemetry?: LayerTelemetry[];
  ffnMids?: Float32Array[];
  attnOuts?: Float32Array[];
  preOutputNorm?: Float32Array;
  probeHidden?: Float32Array;
  dla?: DLAEntry[];
}

export interface ModelPreset {
  id: string;
  name: string;
  family: string;
  quant: string;
  sizeMB: number;
  repo: string;
  filename: string;
  url: string;
  description: string;
  defaultContext: number;
}

export type EngineStatus =
  | 'idle'
  | 'downloading'
  | 'loading'
  | 'ready'
  | 'generating'
  | 'extracting'
  | 'error';

export interface EngineState {
  status: EngineStatus;
  backend: 'webgpu' | 'cpu' | null;
  modelName: string | null;
  progress?: {
    loaded: number;
    total: number;
    phase: string;
  };
  error?: string;
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ContrastPair {
  positive: string;
  negative: string;
}

export interface TraitRecipe {
  id: string;
  label: string;
  leftLabel: string;
  rightLabel: string;
  description: string;
  pairs: ContrastPair[];
}

export type ExtractionMethod = 'diff-mean' | 'pca';

export interface ExtractionOptions {
  method?: ExtractionMethod;
  id?: string;
  label?: string;
  leftLabel?: string;
  rightLabel?: string;
  source?: SteeringSource;
  useChatFormat?: boolean;
  onProgress?: (completed: number, total: number) => void;
}

export interface SteeringModelLike {
  readonly config: ModelConfig;
  readonly tokenizer: {
    encode(text: string, addSpecial?: boolean): number[];
    formatChat(messages: ChatMessage[], addGenerationPrompt?: boolean): string;
  };
  extractHiddenStates(tokenIds: number[]): Promise<Float32Array[]>;
}

export interface ControlVectorData {
  modelHint: string;
  layerCount: number;
  nEmbd: number;
  vectors: Float32Array[];
  name?: string;
}

export interface PatchMetadata {
  id: string;
  label: string;
  leftLabel: string;
  rightLabel: string;
  alpha: number;
  mode: SteeringMode;
  layerStart: number;
  layerEnd: number;
  normPreserve: boolean;
  modelHint?: string;
  nLayer: number;
  nEmbd: number;
}
