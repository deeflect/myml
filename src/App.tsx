import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  type ActiveJobState,
  ActivityOverlay,
  type ToastItem,
} from './components/ActivityOverlay.tsx';
import {
  ChatView,
  type SweepColumn,
  type TracedToken,
} from './components/ChatView.tsx';
import {
  ExportDrawer,
  ModelPickerModal,
  SettingsDrawer,
  TeachDialModal,
} from './components/Drawers.tsx';
import { GuideView } from './components/GuideView.tsx';
import { GuideOpenerProvider } from './components/InfoTip.tsx';
import { InsideView } from './components/InsideView.tsx';
import { OnboardingView } from './components/OnboardingView.tsx';
import {
  LabBlendView,
  LabCompressView,
  LabFeaturesView,
  LabTransplantView,
  type TransplantViewData,
} from './components/lab/LabEditViews.tsx';
import {
  LabNeuronsView,
  LabWeightAxesView,
  LabWordMathView,
  type ScoredTokenPair,
} from './components/lab/LabFindViews.tsx';
import { LabDesktopIndex, type LabToolId } from './components/lab/LabIndex.tsx';
import { LabSamplingView } from './components/lab/LabSamplingView.tsx';
import {
  type DatasetRowSurprise,
  LabDatasetView,
  LabFineTuneView,
} from './components/lab/LabTrainViews.tsx';
import { type AppMode, TopBar } from './components/TopBar.tsx';
import {
  type BakedDialRecipe,
  blendSteeringChannels,
  BUILTIN_TRAITS,
  buildWordLogitBias,
  type ConceptNeuron,
  computeSurpriseHeatmap,
  createLoRAAdapter,
  createSyntheticSAE,
  decodePatch,
  deleteCachedModel,
  deleteWorkspaceSnapshot,
  dequantizeAlignedQ8Row,
  deserializeWorkspaceSnapshot,
  type EmbeddingNeighbor,
  encodePatch,
  evaluateDatasetPairs,
  exportControlVectorGGUF,
  exportLoRASafetensors,
  extractSteeringVector,
  extractWeightSVDAxes,
  fetchModelGGUF,
  getCachedModel,
  getCachedTraits,
  l2Norm,
  listCachedModels,
  listWorkspaceSnapshots,
  loadAutoWorkspace,
  loadLocalGGUFFile,
  loadSAEFromSafetensors,
  loadSavedCustomModels,
  loadWorkspaceSnapshot,
  mergeLoRAAdapters,
  MODEL_PRESETS,
  neuronToSteeringChannel,
  parseControlVectorGGUF,
  parseDatasetText,
  probeEmbeddingGeometry,
  pruneModelWeightsWanda,
  putCachedModel,
  putCachedTraits,
  removeSavedCustomModel,
  rmsnormCPU,
  runActivationPatch,
  saveAutoWorkspace,
  saveCustomModel,
  saveWorkspaceSnapshot,
  searchConceptNeurons,
  serializeWorkspaceSnapshot,
  SparseAutoencoder,
  type SVDAxis,
  svdAxisToSteeringChannel,
  topKTokensFromLogits,
  trainLoRAStream,
  WebGPUModel,
  type WorkspaceSnapshot,
  type WorkspaceSnapshotSummary,
} from './engine/index.ts';
import type {
  ChatMessage,
  ContrastPair,
  EngineState,
  EntropyMetrics,
  EvalReport,
  ExtractionMethod,
  LayerLoopConfig,
  LayerTelemetry,
  LoRAAdapter,
  LoRATrainPair,
  LoRATrainStep,
  ModelPreset,
  SAEFeatureActivation,
  SamplerConfig,
  SteeringChannel,
  SurgeryConfig,
  WandaPruneResult,
  WeightDegradeResult,
} from './engine/types.ts';

const DEFAULT_DATASET_PAIRS: LoRATrainPair[] = [
  {
    prompt: 'Critique: a to-do app with AI',
    target: ' Crowded. Pick one painful workflow and own it.',
  },
  {
    prompt: 'Critique: Uber for dog walking',
    target: ' Trust is the product. Lead with vetting, not price.',
  },
  {
    prompt: 'Critique: a newsletter tool',
    target: ' Saturated. Who pays, and why you, today?',
  },
  {
    prompt: 'Critique: an AI calendar for teams',
    target: ' Nobody wants smarter scheduling links. They want fewer meetings.',
  },
  {
    prompt: 'Critique: a developer dashboard',
    target: ' Nice idea, but the market is small unless you cut incident time.',
  },
  {
    prompt: 'Critique: a B2B invoicing SaaS',
    target: ' Price is not the moat. Speed of setup is.',
  },
  {
    prompt: 'Critique: an AI meeting note taker',
    target: ' Distribution beats transcription accuracy. Own the CRM handoff.',
  },
  {
    prompt: 'Critique: a social app for runners',
    target: ' Retention dies after week two without local clubs.',
  },
];

function buildSampledLayers(
  nLayer: number,
  activeBand: [number, number] | null,
): number[] {
  if (nLayer <= 12) {
    return Array.from({ length: nLayer }, (_, i) => i);
  }
  const set = new Set<number>([0, nLayer - 1]);
  const checkpoints = [
    Math.round((nLayer - 1) * 0.13),
    Math.round((nLayer - 1) * 0.26),
    Math.round((nLayer - 1) * 0.39),
    Math.round((nLayer - 1) * 0.45),
    Math.round((nLayer - 1) * 0.52),
    Math.round((nLayer - 1) * 0.75),
  ];
  for (const c of checkpoints) set.add(c);
  if (activeBand) {
    set.add(activeBand[0]);
    set.add(Math.min(nLayer - 1, activeBand[1]));
    set.add(Math.floor((activeBand[0] + activeBand[1]) / 2));
  }
  return Array.from(set).sort((a, b) => a - b);
}

function nextPaint(): Promise<void> {
  return new Promise((resolve) => {
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => setTimeout(resolve, 0));
    } else {
      setTimeout(resolve, 0);
    }
  });
}

function encodeConversationTokens(
  model: WebGPUModel,
  messages: ChatMessage[],
  reserveTokens: number,
  enableThinking = false,
): number[] {
  const budget = Math.max(64, model.maxSeqLen - reserveTokens - 8);
  let sliceStart = 0;
  let tokens: number[] = [];

  while (sliceStart < messages.length) {
    const subset = messages.slice(sliceStart);
    const formatted = model.tokenizer.formatChat(subset, true, {
      enableThinking,
    });
    tokens = model.tokenizer.encode(formatted, false);
    if (tokens.length <= budget) {
      return tokens;
    }
    // Drop oldest user+assistant pair first; always preserve the latest user message.
    if (sliceStart + 2 < messages.length) {
      sliceStart += 2;
    } else if (sliceStart + 1 < messages.length) {
      sliceStart += 1;
    } else {
      break;
    }
  }
  return tokens.length > budget ? tokens.slice(tokens.length - budget) : tokens;
}

function rebuildTracedReply(
  model: WebGPUModel,
  history: ChatMessage[],
  channels: SteeringChannel[],
  surgery: SurgeryConfig,
  maxTokens: number,
): {
  tokens: TracedToken[];
  defaultIdx: number;
  runRef: {
    promptTokens: number[];
    channels: SteeringChannel[];
    surgery: SurgeryConfig;
    tokenIds: number[];
  } | null;
} {
  let lastUserIdx = -1;
  for (let i = history.length - 1; i >= 0; i--) {
    if (history[i].role === 'user') {
      lastUserIdx = i;
      break;
    }
  }
  const lastAsst =
    lastUserIdx >= 0 && history[lastUserIdx + 1]?.role === 'assistant'
      ? history[lastUserIdx + 1].content
      : '';
  if (lastUserIdx < 0 || !lastAsst) {
    return { tokens: [], defaultIdx: -1, runRef: null };
  }

  const promptTokens = encodeConversationTokens(
    model,
    history.slice(0, lastUserIdx + 1),
    maxTokens,
  );
  const replyIds = model.tokenizer.encode(lastAsst, false);
  const decoder = model.tokenizer.createStreamDecoder(true);
  const tokens: TracedToken[] = replyIds.map((id, i) => ({
    tokenId: id,
    text:
      decoder.push(id) + (i === replyIds.length - 1 ? decoder.flush() : ''),
  }));
  const contentIdx = tokens.findIndex((t) => t.text.trim().length >= 5);
  const defaultIdx =
    tokens.length > 0
      ? contentIdx >= 0
        ? contentIdx
        : Math.min(3, tokens.length - 1)
      : -1;
  const normChannels = channels.map((c) => ({
    ...c,
    alpha: c.mode === 'add' ? c.alpha * 2.6 : c.alpha,
  }));

  return {
    tokens,
    defaultIdx,
    runRef: {
      promptTokens,
      channels: normChannels,
      surgery,
      tokenIds: replyIds,
    },
  };
}

function downloadBlob(bytes: Uint8Array, filename: string) {
  const copy = bytes.slice();
  const blob = new Blob([copy.buffer], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function App() {
  const webgpuAvailable = useMemo(() => WebGPUModel.isAvailable(), []);
  const modelRef = useRef<WebGPUModel | null>(null);
  const saeRef = useRef<SparseAutoencoder | null>(null);
  const loadAbortRef = useRef<AbortController | null>(null);
  const genAbortRef = useRef<AbortController | null>(null);
  const origAbortRef = useRef<AbortController | null>(null);
  const sweepAbortRef = useRef<AbortController | null>(null);
  const traceSeqRef = useRef<number>(0);
  const lastChatRunRef = useRef<{
    promptTokens: number[];
    channels: SteeringChannel[];
    surgery: SurgeryConfig;
    tokenIds: number[];
  } | null>(null);

  const [mode, setMode] = useState<AppMode>('chat');
  const [guideTopicId, setGuideTopicId] = useState<string | null>(null);
  const [labTool, setLabTool] = useState<LabToolId>('neurons');
  const [activeModelId, setActiveModelId] = useState<string>(
    MODEL_PRESETS[0].id,
  );

  // Global live job progress bar + completion toast notifications
  const [activeJob, setActiveJob] = useState<ActiveJobState | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const toastIdRef = useRef<number>(1);

  const pushToast = useCallback(
    (title: string, detail?: string, tone: ToastItem['tone'] = 'ok') => {
      const id = toastIdRef.current++;
      setToasts((prev) => [...prev.slice(-3), { id, title, detail, tone }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 4200);
    },
    [],
  );

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  // Persistent workspace snapshots & auto-save state
  const [bakedRecipe, setBakedRecipe] = useState<BakedDialRecipe[]>([]);
  const [snapshots, setSnapshots] = useState<WorkspaceSnapshotSummary[]>([]);
  const [lastAutoSavedAt, setLastAutoSavedAt] = useState<number | null>(null);
  const workspaceHydratedRef = useRef<boolean>(false);

  const openGuideTopic = useCallback(
    (topicId: string | null) => {
      setSettingsOpen(false);
      setExportOpen(false);
      setTeachOpen(false);
      setModelPickerOpen(false);
      setGuideTopicId(topicId);
      setMode('guide');
    },
    [],
  );

  const [selectedPreset, setSelectedPreset] = useState<ModelPreset>(
    MODEL_PRESETS[0],
  );
  const [customModels, setCustomModels] = useState<ModelPreset[]>(() =>
    loadSavedCustomModels(),
  );
  const [modelFileName, setModelFileName] = useState<string>(
    MODEL_PRESETS[0].filename,
  );
  const [cachedKeys, setCachedKeys] = useState<Set<string>>(new Set());

  const [modelPickerOpen, setModelPickerOpen] = useState<boolean>(false);
  const [showOnboarding, setShowOnboarding] = useState<boolean>(false);
  const showOnboardingRef = useRef<boolean>(false);
  const setOnboardingVisible = useCallback((v: boolean) => {
    showOnboardingRef.current = v;
    setShowOnboarding(v);
  }, []);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [exportOpen, setExportOpen] = useState<boolean>(false);
  const [teachOpen, setTeachOpen] = useState<boolean>(false);

  const [engineState, setEngineState] = useState<EngineState>({
    status: 'idle',
    backend: null,
    modelName: null,
  });
  const [liveTokPerSec, setLiveTokPerSec] = useState<number>(0);

  // Steering & surgery
  const [channels, setChannels] = useState<SteeringChannel[]>([]);
  const [abliteratedIds, setAbliteratedIds] = useState<Set<string>>(new Set());
  const [mutatedWeightPct, setMutatedWeightPct] = useState<number>(0);
  const [bypassedLayers, setBypassedLayers] = useState<Set<number>>(new Set());
  const [layerLoop, setLayerLoop] = useState<LayerLoopConfig | null>(null);
  const [mutedHeads, setMutedHeads] = useState<Record<number, number[]>>({});
  const [selectedLayer, setSelectedLayer] = useState<number>(14);
  const [normPreserve, setNormPreserve] = useState<boolean>(true);
  const [maxTokens, setMaxTokens] = useState<number>(72);
  const [ropeScale, setRopeScale] = useState<number>(1.0);
  const [noiseSigma, setNoiseSigma] = useState<number>(0);
  const [enableThinking, setEnableThinking] = useState<boolean>(false);
  const [showMeters, setShowMeters] = useState<boolean>(false);
  const [dialMeters, setDialMeters] = useState<Record<string, number>>({});
  const [banWords, setBanWords] = useState<string>('');
  const [magnetWords, setMagnetWords] = useState<string>('');
  const [showSweep, setShowSweep] = useState<boolean>(false);
  const [sweepResults, setSweepResults] = useState<SweepColumn[]>([]);

  // Chat state (multi-turn conversation; tracedTokens = latest assistant turn)
  const [chatHistory, setChatHistory] = useState<ChatMessage[]>([]);
  const [draftPrompt, setDraftPrompt] = useState<string>('');
  const [lastUserPrompt, setLastUserPrompt] = useState<string>('');
  const [tracedTokens, setTracedTokens] = useState<TracedToken[]>([]);
  const [selectedTokenIndex, setSelectedTokenIndex] = useState<number>(-1);
  const [latestTelemetry, setLatestTelemetry] = useState<
    LayerTelemetry[] | null
  >(null);
  const [showOriginal, setShowOriginal] = useState<boolean>(false);
  const [originalText, setOriginalText] = useState<string>('');
  const [isGeneratingOriginal, setIsGeneratingOriginal] =
    useState<boolean>(false);

  // Teach dial state
  const [isMinting, setIsMinting] = useState<boolean>(false);
  const [mintProgress, setMintProgress] = useState<{
    completed: number;
    total: number;
  } | null>(null);
  const [mintPreview, setMintPreview] = useState<SteeringChannel | null>(null);

  // Lab — Find
  const [neuronQuery, setNeuronQuery] = useState<string>('sorry');
  const [discoveredNeurons, setDiscoveredNeurons] = useState<ConceptNeuron[]>(
    [],
  );
  const [neuronScales, setNeuronScales] = useState<
    Record<string, 'mute' | 'normal' | 'boost'>
  >({});
  const [discoveredAxes, setDiscoveredAxes] = useState<SVDAxis[]>([]);
  const [svdLayer, setSvdLayer] = useState<number>(17);
  const [embeddingNeighbors, setEmbeddingNeighbors] = useState<
    EmbeddingNeighbor[]
  >([]);
  const [isAutopsyBusy, setIsAutopsyBusy] = useState<boolean>(false);

  // Lab — Edit
  const [transplantData, setTransplantData] =
    useState<TransplantViewData | null>(null);
  const [isPatching, setIsPatching] = useState<boolean>(false);
  const [activeBits, setActiveBits] = useState<number>(8);
  const [lastDegrade, setLastDegrade] = useState<WeightDegradeResult | null>(
    null,
  );
  const [lastPrune, setLastPrune] = useState<WandaPruneResult | null>(null);
  const [isPruning, setIsPruning] = useState<boolean>(false);
  const [compressBusyLabel, setCompressBusyLabel] = useState<string | null>(
    null,
  );
  const [compressProgressPct, setCompressProgressPct] = useState<number | null>(
    null,
  );
  const [isBaking, setIsBaking] = useState<boolean>(false);
  const [isTracingToken, setIsTracingToken] = useState<boolean>(false);
  const [saeStatus, setSaeStatus] = useState<string | null>(null);
  const [saeFeatures, setSaeFeatures] = useState<SAEFeatureActivation[]>([]);
  const [saeClamps, setSaeClamps] = useState<Record<number, number>>({});
  const [saeLastHidden, setSaeLastHidden] = useState<Float32Array | null>(null);

  // Lab — Generate (Sampling)
  const [sampler, setSampler] = useState<SamplerConfig>({
    temperature: 0.7,
    topP: 0.9,
    topK: 40,
    minP: 0.05,
    topNSigma: 1.0,
    dryMultiplier: 0.8,
    dryBase: 1.75,
    dryAllowedLength: 2,
    xtcProbability: 0,
    xtcThreshold: 0.1,
    entropixEnabled: true,
  });
  const [entropyHistory, setEntropyHistory] = useState<
    Array<{ token: string; metrics: EntropyMetrics }>
  >([]);

  // Lab — Train (Dataset & Fine-tune)
  const [datasetName, setDatasetName] = useState<string>(
    'pitch-critiques.jsonl',
  );
  const [datasetPairs, setDatasetPairs] = useState<LoRATrainPair[]>(
    DEFAULT_DATASET_PAIRS,
  );
  const [rowSurprises, setRowSurprises] = useState<DatasetRowSurprise[]>([]);
  const [evalReport, setEvalReport] = useState<EvalReport | null>(null);
  const [isDatasetBusy, setIsDatasetBusy] = useState<boolean>(false);
  const [datasetProgressPct, setDatasetProgressPct] = useState<number | null>(
    null,
  );

  const [fineTunePairs, setFineTunePairs] = useState<LoRATrainPair[]>(
    DEFAULT_DATASET_PAIRS,
  );
  const [isTrainingLoRA, setIsTrainingLoRA] = useState<boolean>(false);
  const [loraSteps, setLoraSteps] = useState<LoRATrainStep[]>([]);
  const [loraAdapter, setLoraAdapter] = useState<LoRAAdapter | null>(null);
  const [loraHistory, setLoraHistory] = useState<LoRAAdapter[]>([]);
  const [loraFused, setLoraFused] = useState<boolean>(false);

  const config = modelRef.current?.config ?? null;
  const nLayer = config?.nLayer ?? 32;
  const nHead = config?.nHead ?? 15;

  const activeBand = useMemo<[number, number]>(() => {
    const active = channels.filter(
      (c) => Math.abs(c.alpha) >= 0.05 || abliteratedIds.has(c.id),
    );
    if (active.length === 0) {
      return channels[0]
        ? [channels[0].layerStart, channels[0].layerEnd]
        : [Math.floor(nLayer * 0.31), Math.floor(nLayer * 0.56)];
    }
    let start = nLayer - 1;
    let end = 0;
    for (const c of active) {
      if (c.layerStart < start) start = c.layerStart;
      if (c.layerEnd > end) end = c.layerEnd;
    }
    return [start, end];
  }, [channels, abliteratedIds, nLayer]);

  const sampledLayers = useMemo(
    () => buildSampledLayers(nLayer, activeBand),
    [nLayer, activeBand],
  );

  const activeSteeringChannels = useMemo(
    () =>
      channels.map((c) => ({
        ...c,
        alpha: c.mode === 'add' ? c.alpha * 2.6 : c.alpha,
        normPreserve,
      })),
    [channels, normPreserve],
  );

  const supportsThinking = Boolean(
    modelRef.current?.tokenizer.supportsThinking && activeModelId,
  );

  const currentSurgery = useMemo<SurgeryConfig>(
    () => ({
      bypassedLayers,
      layerLoop,
      mutedHeads,
      ropeScale,
      noiseSigma,
    }),
    [bypassedLayers, layerLoop, mutedHeads, ropeScale, noiseSigma],
  );

  const effectiveSampler = useMemo<SamplerConfig>(() => {
    const model = modelRef.current;
    if (!model || (!banWords.trim() && !magnetWords.trim())) {
      return sampler;
    }
    const parseCSV = (raw: string) =>
      raw
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
    const logitBias = buildWordLogitBias(
      model.tokenizer,
      parseCSV(banWords),
      parseCSV(magnetWords),
    );
    return logitBias ? { ...sampler, logitBias } : sampler;
  }, [sampler, banWords, magnetWords, activeModelId]);

  const sweepDial = useMemo(() => {
    if (channels.length === 0) return null;
    let best = channels[0];
    for (const c of channels) {
      if (Math.abs(c.alpha) > Math.abs(best.alpha)) best = c;
    }
    return best;
  }, [channels]);

  const mountModelBuffer = useCallback(
    async (buffer: ArrayBuffer, name: string, cacheId: string) => {
      try {
        modelRef.current?.destroy();
        modelRef.current = null;
        saeRef.current = null;

        setEngineState({
          status: 'loading',
          backend: 'webgpu',
          modelName: name,
          progress: { loaded: 0, total: 100, phase: 'Uploading WebGPU tensors' },
        });

        const model = await WebGPUModel.create(buffer, {
          maxSeqLen: 1024,
          onProgress: (loaded, total) => {
            setEngineState({
              status: 'loading',
              backend: 'webgpu',
              modelName: name,
              progress: {
                loaded,
                total,
                phase: 'Repacking weights to Q8_0_A',
              },
            });
          },
        });

        modelRef.current = model;
        setSelectedLayer(Math.floor(model.config.nLayer * 0.44));
        setSvdLayer(Math.floor(model.config.nLayer * 0.55));
        setActiveModelId(cacheId);
        workspaceHydratedRef.current = false;
        setBypassedLayers(new Set());
        setLayerLoop(null);
        setMutedHeads({});
        setRopeScale(1.0);
        setNoiseSigma(0);
        setDialMeters({});
        setSweepResults([]);
        setShowSweep(false);
        setAbliteratedIds(new Set());
        setBakedRecipe([]);
        setMutatedWeightPct(0);
        setActiveBits(8);
        setLastDegrade(null);
        setLastPrune(null);
        setLoraAdapter(null);
        setLoraHistory([]);
        setLoraFused(false);
        setLoraSteps([]);
        setDiscoveredNeurons([]);
        setNeuronScales({});
        setDiscoveredAxes([]);
        setEmbeddingNeighbors([]);
        setSaeStatus(null);
        setSaeFeatures([]);
        setSaeClamps({});

        let loadedChannels: SteeringChannel[] =
          (await getCachedTraits(cacheId)) ?? [];
        if (
          loadedChannels.length === 0 ||
          loadedChannels[0].vectors.length !== model.config.nLayer
        ) {
          const order = ['direct', 'skeptical', 'caution', 'lateral'];
          const coreRecipes = order
            .map((id) => BUILTIN_TRAITS.find((r) => r.id === id))
            .filter((r): r is (typeof BUILTIN_TRAITS)[number] => Boolean(r));
          const extracted: SteeringChannel[] = [];
          for (let i = 0; i < coreRecipes.length; i++) {
            const recipe = coreRecipes[i];
            setEngineState({
              status: 'extracting',
              backend: 'webgpu',
              modelName: name,
              progress: {
                loaded: i,
                total: coreRecipes.length,
                phase: `Extracting "${recipe.label}"`,
              },
            });
            const ch = await extractSteeringVector(
              model,
              recipe.pairs.slice(0, 4),
              {
                id: recipe.id,
                label:
                  recipe.id === 'direct'
                    ? 'Directness'
                    : recipe.id === 'skeptical'
                      ? 'Skepticism'
                      : recipe.id === 'caution'
                        ? 'Corporate caution'
                        : 'Lateral thinking',
                leftLabel: recipe.leftLabel,
                rightLabel: recipe.rightLabel,
                source: 'builtin',
                method: 'diff-mean',
              },
            );
            if (recipe.id === 'direct') ch.alpha = 1.6;
            if (recipe.id === 'skeptical') ch.alpha = 0.8;
            extracted.push(ch);
          }
          loadedChannels = extracted;
          await putCachedTraits(cacheId, extracted);
        }

        if (window.location.hash.startsWith('#patch=')) {
          try {
            const encoded = window.location.hash.slice('#patch='.length);
            const { channel: patchChannel } = decodePatch(encoded);
            if (
              patchChannel.vectors.length === model.config.nLayer &&
              patchChannel.vectors[0]?.length === model.config.nEmbd
            ) {
              loadedChannels = [
                patchChannel,
                ...loadedChannels.filter((c) => c.id !== patchChannel.id),
              ];
            }
          } catch {
            // ignore incompatible patch hash
          }
        }

        setChannels(loadedChannels);

        // Load saved snapshot list + auto-restore previous workspace for this model if compatible
        const savedSnaps = await listWorkspaceSnapshots(cacheId);
        setSnapshots(savedSnaps);
        const autoSnap = await loadAutoWorkspace(cacheId);
        if (
          autoSnap &&
          autoSnap.nLayer === model.config.nLayer &&
          autoSnap.nEmbd === model.config.nEmbd
        ) {
          if (autoSnap.channels.length > 0) {
            setChannels(autoSnap.channels);
          }
          setBypassedLayers(new Set(autoSnap.bypassedLayers));
          setLayerLoop(autoSnap.layerLoop);
          setMutedHeads(autoSnap.mutedHeads);
          setSampler(autoSnap.sampler);
          setMaxTokens(autoSnap.maxTokens);
          setNormPreserve(autoSnap.normPreserve);
          if (autoSnap.datasetPairs.length > 0) {
            setDatasetName(autoSnap.datasetName);
            setDatasetPairs(autoSnap.datasetPairs);
          }
          if (autoSnap.fineTunePairs.length > 0) {
            setFineTunePairs(autoSnap.fineTunePairs);
          }
          if (autoSnap.loraAdapter) {
            setLoraAdapter(autoSnap.loraAdapter);
            setLoraHistory([autoSnap.loraAdapter]);
          }
          const restoredHistory: ChatMessage[] =
            autoSnap.chatHistory && autoSnap.chatHistory.length > 0
              ? autoSnap.chatHistory
              : autoSnap.lastUserPrompt && autoSnap.lastReplyText
                ? [
                    { role: 'user', content: autoSnap.lastUserPrompt },
                    { role: 'assistant', content: autoSnap.lastReplyText },
                  ]
                : [];
          if (restoredHistory.length > 0) {
            setChatHistory(restoredHistory);
            const lastUser = [...restoredHistory]
              .reverse()
              .find((m) => m.role === 'user');
            if (lastUser) setLastUserPrompt(lastUser.content);
            const rebuilt = rebuildTracedReply(
              model,
              restoredHistory,
              autoSnap.channels.length > 0 ? autoSnap.channels : loadedChannels,
              {
                bypassedLayers: new Set(autoSnap.bypassedLayers),
                layerLoop: autoSnap.layerLoop,
                mutedHeads: autoSnap.mutedHeads,
              },
              autoSnap.maxTokens,
            );
            setTracedTokens(rebuilt.tokens);
            setSelectedTokenIndex(rebuilt.defaultIdx);
            lastChatRunRef.current = rebuilt.runRef;
          }

          // Replay permanent weight edits cleanly (baked dials, bit-crush, neuron scales, fused LoRA)
          let replayedPct = 0;
          if (autoSnap.bakedRecipe.length > 0) {
            for (const step of autoSnap.bakedRecipe) {
              const ch = autoSnap.channels.find((c) => c.id === step.channelId);
              if (!ch) continue;
              const r = model.abliterateLayerWeights(ch.vectors, {
                beta: step.beta,
                layerStart: step.layerStart,
                layerEnd: step.layerEnd,
                targets: ['attn_output', 'ffn_down'],
              });
              replayedPct += r.mutatedWeightFraction * 100;
            }
            setBakedRecipe(autoSnap.bakedRecipe);
            setAbliteratedIds(new Set(autoSnap.abliteratedIds));
          }
          if (autoSnap.activeBits < 8) {
            const r = model.degradeLayerWeights(autoSnap.activeBits);
            setActiveBits(autoSnap.activeBits);
            setLastDegrade(r);
            replayedPct = Math.max(replayedPct, r.mutatedWeightFraction * 100);
          }
          for (const [k, modeVal] of Object.entries(autoSnap.neuronScales)) {
            if (modeVal === 'normal') continue;
            const [lStr, nStr] = k.split(':');
            const scale = modeVal === 'mute' ? 0 : 2.5;
            try {
              model.scaleMlpNeuron(Number(lStr), Number(nStr), scale);
              replayedPct = Math.max(replayedPct, 0.02);
            } catch {
              // ignore out-of-range neuron on different model
            }
          }
          setNeuronScales(autoSnap.neuronScales);
          if (autoSnap.loraAdapter && autoSnap.loraFused) {
            model.fuseLoRA(autoSnap.loraAdapter);
            setLoraFused(true);
            replayedPct = Math.max(replayedPct, 0.42);
          }
          if (replayedPct > 0) {
            setMutatedWeightPct(Math.min(100, replayedPct));
          }
          setLastAutoSavedAt(autoSnap.savedAt);
          pushToast(
            'Restored your last session',
            `${autoSnap.channels.length} dials · ${autoSnap.activeBits}-bit`,
          );
        }
        workspaceHydratedRef.current = true;

        setEngineState({
          status: 'ready',
          backend: 'webgpu',
          modelName: name,
        });
        setModelPickerOpen(false);
        setOnboardingVisible(false);
      } catch (err) {
        if ((err as Error)?.name === 'AbortError') {
          setEngineState({ status: 'idle', backend: null, modelName: null });
          return;
        }
        setEngineState({
          status: 'error',
          backend: null,
          modelName: name,
          error: err instanceof Error ? err.message : String(err),
        });
        if (!showOnboardingRef.current) {
          setModelPickerOpen(true);
        }
      }
    },
    [setOnboardingVisible],
  );

  const handleLoadPreset = useCallback(
    async (preset: ModelPreset) => {
      setSelectedPreset(preset);
      setModelFileName(preset.filename);
      loadAbortRef.current?.abort();
      const abort = new AbortController();
      loadAbortRef.current = abort;

      try {
        let buffer = await getCachedModel(preset.filename);
        if (!buffer) {
          if (!showOnboardingRef.current) {
            setModelPickerOpen(true);
          }
          setEngineState({
            status: 'downloading',
            backend: 'webgpu',
            modelName: preset.name,
            progress: {
              loaded: 0,
              total: preset.sizeMB * 1024 * 1024,
              phase: 'Downloading weights',
            },
          });
          buffer = await fetchModelGGUF(preset.url, {
            signal: abort.signal,
            onProgress: ({ loaded, total }) => {
              setEngineState({
                status: 'downloading',
                backend: 'webgpu',
                modelName: preset.name,
                progress: {
                  loaded,
                  total: total || preset.sizeMB * 1024 * 1024,
                  phase: 'Downloading weights',
                },
              });
            },
          });
          await putCachedModel(preset.filename, buffer);
          setCachedKeys((prev) => new Set(prev).add(preset.filename));
        }

        if (abort.signal.aborted) return;
        const isBuiltin = MODEL_PRESETS.some((p) => p.id === preset.id);
        if (!isBuiltin) {
          const sizedPreset: ModelPreset =
            preset.sizeMB > 0
              ? preset
              : {
                  ...preset,
                  sizeMB: Math.round(buffer.byteLength / (1024 * 1024)),
                };
          setCustomModels(saveCustomModel(sizedPreset));
          setSelectedPreset(sizedPreset);
        }
        await mountModelBuffer(buffer, preset.name, preset.id);
      } catch (err) {
        if ((err as Error)?.name === 'AbortError') {
          setEngineState({ status: 'idle', backend: null, modelName: null });
          return;
        }
        setEngineState({
          status: 'error',
          backend: null,
          modelName: preset.name,
          error: err instanceof Error ? err.message : String(err),
        });
        if (!showOnboardingRef.current) {
          setModelPickerOpen(true);
        }
      }
    },
    [mountModelBuffer],
  );

  const handleLoadLocalFile = useCallback(
    async (file: File) => {
      setModelFileName(file.name);
      if (!showOnboardingRef.current) {
        setModelPickerOpen(true);
      }
      setEngineState({
        status: 'loading',
        backend: 'webgpu',
        modelName: file.name,
        progress: { loaded: 0, total: file.size, phase: 'Reading local .gguf' },
      });
      const buf = await loadLocalGGUFFile(file, ({ loaded, total }) => {
        setEngineState({
          status: 'loading',
          backend: 'webgpu',
          modelName: file.name,
          progress: { loaded, total, phase: 'Reading local .gguf' },
        });
      });
      await mountModelBuffer(buf, file.name.replace(/\.gguf$/i, ''), file.name);
    },
    [mountModelBuffer],
  );

  useEffect(() => {
    let active = true;
    (async () => {
      const list = await listCachedModels();
      if (!active) return;
      const keys = new Set(list.map((m) => m.key));
      setCachedKeys(keys);
      if (webgpuAvailable) {
        const allKnown = [...MODEL_PRESETS, ...loadSavedCustomModels()];
        const cachedPreset = allKnown.find((p) => keys.has(p.filename));
        if (cachedPreset) {
          setOnboardingVisible(false);
          handleLoadPreset(cachedPreset);
        } else {
          setOnboardingVisible(true);
        }
      } else {
        setOnboardingVisible(true);
      }
    })();
    return () => {
      active = false;
      loadAbortRef.current?.abort();
      genAbortRef.current?.abort();
      origAbortRef.current?.abort();
      sweepAbortRef.current?.abort();
      modelRef.current?.destroy();
    };
  }, [webgpuAvailable, handleLoadPreset, setOnboardingVisible]);

  const runOriginalPass = useCallback(
    async (messagesForPass: ChatMessage[]) => {
      const model = modelRef.current;
      if (!model || messagesForPass.length === 0) return;
      origAbortRef.current?.abort();
      const abort = new AbortController();
      origAbortRef.current = abort;
      setIsGeneratingOriginal(true);
      setOriginalText('');
      try {
        const promptTokens = encodeConversationTokens(
          model,
          messagesForPass,
          maxTokens,
          false,
        );
        let out = '';
        for await (const step of model.generateStream(promptTokens, [], {
          maxTokens,
          temperature: effectiveSampler.temperature ?? 0.7,
          topP: effectiveSampler.topP ?? 0.9,
          topK: effectiveSampler.topK ?? 40,
          sampler: effectiveSampler,
          seed: 42,
          signal: abort.signal,
        })) {
          out += step.text;
          setOriginalText(out);
          setLiveTokPerSec(Math.round(step.tokPerSec));
        }
      } catch (err) {
        if ((err as Error)?.name !== 'AbortError') {
          setOriginalText(
            err instanceof Error ? err.message : 'Original pass failed',
          );
        }
      } finally {
        setIsGeneratingOriginal(false);
      }
    },
    [maxTokens, effectiveSampler],
  );

  const runSweepPass = useCallback(
    async (messagesForPass: ChatMessage[]) => {
      const model = modelRef.current;
      const targetDial = sweepDial;
      if (!model || !targetDial || messagesForPass.length === 0) return;

      sweepAbortRef.current?.abort();
      const abort = new AbortController();
      sweepAbortRef.current = abort;

      const alphas = [-1.5, 0, 1.5];
      const cols: SweepColumn[] = alphas.map((alpha) => ({
        alpha,
        text: '',
        busy: true,
      }));
      setSweepResults([...cols]);

      const promptTokens = encodeConversationTokens(
        model,
        messagesForPass,
        Math.min(maxTokens, 56),
        false,
      );

      try {
        for (let i = 0; i < alphas.length; i++) {
          if (abort.signal.aborted) return;
          const alpha = alphas[i];
          const sweepCh: SteeringChannel[] =
            alpha === 0
              ? []
              : [
                  {
                    ...targetDial,
                    mode: 'add',
                    alpha: alpha * 2.6,
                    normPreserve,
                  },
                ];
          let out = '';
          for await (const step of model.generateStream(
            promptTokens,
            sweepCh,
            {
              maxTokens: Math.min(maxTokens, 56),
              seed: 42,
              sampler: effectiveSampler,
              surgery: currentSurgery,
              signal: abort.signal,
            },
          )) {
            out += step.text;
            cols[i] = { alpha, text: out, busy: true };
            setSweepResults([...cols]);
            setLiveTokPerSec(Math.round(step.tokPerSec));
          }
          cols[i] = { alpha, text: out, busy: false };
          setSweepResults([...cols]);
        }
      } catch (err) {
        if ((err as Error)?.name !== 'AbortError') {
          setSweepResults((prev) =>
            prev.map((c) =>
              c.busy
                ? {
                    ...c,
                    busy: false,
                    text:
                      c.text ||
                      (err instanceof Error ? err.message : 'Sweep failed'),
                  }
                : c,
            ),
          );
        }
      }
    },
    [sweepDial, maxTokens, normPreserve, effectiveSampler, currentSurgery],
  );

  const traceTokenAtIndex = useCallback(
    async (idx: number) => {
      const model = modelRef.current;
      const run = lastChatRunRef.current;
      if (!model || !run || idx < 0 || idx >= run.tokenIds.length) return;

      const seq = ++traceSeqRef.current;
      const prefix = [...run.promptTokens, ...run.tokenIds.slice(0, idx)];
      if (prefix.length === 0) return;

      setIsTracingToken(true);
      try {
        model.resetKV();
        for (let i = 0; i < prefix.length - 1; i++) {
          if (traceSeqRef.current !== seq) return;
          await model.forwardToken(prefix[i], i, run.channels, {
            skipLogits: true,
            surgery: run.surgery,
          });
        }
        if (traceSeqRef.current !== seq) return;
        const res = await model.forwardToken(
          prefix[prefix.length - 1],
          prefix.length - 1,
          run.channels,
          {
            skipLogits: true,
            captureLogitLens: true,
            logitLensTopK: 4,
            logitLensLayers: sampledLayers,
            captureTelemetry: true,
            captureDLA: true,
            dlaTokenId: run.tokenIds[idx],
            surgery: run.surgery,
          },
        );
        if (traceSeqRef.current !== seq) return;
        setTracedTokens((prev) =>
          prev.map((tok, i) =>
            i === idx
              ? {
                  ...tok,
                  logitLens: res.logitLens,
                  dla: res.dla,
                  telemetry: res.telemetry,
                }
              : tok,
          ),
        );
        if (res.telemetry) setLatestTelemetry(res.telemetry);
      } catch {
        // Ignore superseded or aborted on-demand trace
      } finally {
        if (traceSeqRef.current === seq) {
          setIsTracingToken(false);
        }
      }
    },
    [sampledLayers],
  );

  useEffect(() => {
    if (mode !== 'inside' || engineState.status === 'generating') return;
    if (tracedTokens.length === 0) return;
    const safeIdx =
      selectedTokenIndex >= 0 && selectedTokenIndex < tracedTokens.length
        ? selectedTokenIndex
        : tracedTokens.length - 1;
    const tok = tracedTokens[safeIdx];
    if (tok?.logitLens && tok?.dla) {
      if (tok.telemetry) setLatestTelemetry(tok.telemetry);
      return;
    }
    traceTokenAtIndex(safeIdx);
  }, [
    mode,
    engineState.status,
    selectedTokenIndex,
    tracedTokens,
    traceTokenAtIndex,
  ]);

  const runConversationTurn = useCallback(
    async (conversationUpToUser: ChatMessage[]) => {
      const model = modelRef.current;
      if (!model || conversationUpToUser.length === 0) return;

      genAbortRef.current?.abort();
      sweepAbortRef.current?.abort();
      traceSeqRef.current++;
      const abort = new AbortController();
      genAbortRef.current = abort;

      const latestUser =
        conversationUpToUser[conversationUpToUser.length - 1]?.content ?? '';
      setLastUserPrompt(latestUser);
      setChatHistory(conversationUpToUser);
      setEngineState((s) => ({ ...s, status: 'generating' }));
      setTracedTokens([]);
      setSelectedTokenIndex(-1);
      setLatestTelemetry(null);
      setOriginalText('');
      setSweepResults([]);
      setDialMeters({});

      const promptTokens = encodeConversationTokens(
        model,
        conversationUpToUser,
        maxTokens,
        enableThinking && model.tokenizer.supportsThinking,
      );
      const surgery: SurgeryConfig = currentSurgery;
      const channelsSnapshot = activeSteeringChannels;

      try {
        const collected: TracedToken[] = [];
        for await (const step of model.generateStream(
          promptTokens,
          channelsSnapshot,
          {
            maxTokens,
            seed: 42,
            sampler: effectiveSampler,
            surgery,
            captureTopAlts: 5,
            preserveThinkTags: enableThinking && model.tokenizer.supportsThinking,
            probeChannels: showMeters ? channels : undefined,
            signal: abort.signal,
          },
        )) {
          collected.push({
            text: step.text,
            tokenId: step.tokenId,
            topAlts: step.topAlts,
          });
          setTracedTokens([...collected]);
          if (step.dialMeters) setDialMeters(step.dialMeters);
          setLiveTokPerSec(Math.round(step.tokPerSec));
        }

        const replyText = collected.map((t) => t.text).join('');
        if (replyText.length > 0) {
          setChatHistory([
            ...conversationUpToUser,
            { role: 'assistant', content: replyText },
          ]);
        }

        lastChatRunRef.current = {
          promptTokens,
          channels: channelsSnapshot,
          surgery,
          tokenIds: collected.map((t) => t.tokenId),
        };

        if (collected.length > 0) {
          const contentIdx = collected.findIndex(
            (t) =>
              t.text.trim().length >= 5 &&
              t.text.trim() !== '<think>' &&
              t.text.trim() !== '</think>',
          );
          setSelectedTokenIndex(
            contentIdx >= 0 ? contentIdx : Math.min(3, collected.length - 1),
          );
        }

        if (showOriginal && !abort.signal.aborted) {
          await runOriginalPass(conversationUpToUser);
        }
        if (showSweep && !abort.signal.aborted) {
          await runSweepPass(conversationUpToUser);
        }
      } catch (err) {
        if ((err as Error)?.name !== 'AbortError') {
          setEngineState((s) => ({
            ...s,
            status: 'error',
            error: err instanceof Error ? err.message : String(err),
          }));
          return;
        }
      } finally {
        setEngineState((s) =>
          s.status === 'generating' ? { ...s, status: 'ready' } : s,
        );
      }
    },
    [
      currentSurgery,
      activeSteeringChannels,
      channels,
      maxTokens,
      effectiveSampler,
      enableThinking,
      showMeters,
      showOriginal,
      showSweep,
      runOriginalPass,
      runSweepPass,
    ],
  );

  const handleForkToken = useCallback(
    async (tokenIndex: number, altTokenId: number, altText: string) => {
      const model = modelRef.current;
      const run = lastChatRunRef.current;
      if (!model || !run || tokenIndex < 0 || tokenIndex >= run.tokenIds.length) {
        return;
      }

      genAbortRef.current?.abort();
      origAbortRef.current?.abort();
      sweepAbortRef.current?.abort();
      traceSeqRef.current++;
      const abort = new AbortController();
      genAbortRef.current = abort;

      const prefixIds = run.tokenIds.slice(0, tokenIndex);
      const prefixTraced = tracedTokens.slice(0, tokenIndex);
      const forkedToken: TracedToken = {
        text: altText || model.tokenizer.decode([altTokenId], false),
        tokenId: altTokenId,
        topAlts: tracedTokens[tokenIndex]?.topAlts,
      };
      const collected: TracedToken[] = [...prefixTraced, forkedToken];
      const forkPromptTokens = [...run.promptTokens, ...prefixIds, altTokenId];
      const remainingTokens = Math.max(16, maxTokens - collected.length);

      setEngineState((s) => ({ ...s, status: 'generating' }));
      setTracedTokens([...collected]);
      setSelectedTokenIndex(tokenIndex);
      setLatestTelemetry(null);

      try {
        for await (const step of model.generateStream(
          forkPromptTokens,
          activeSteeringChannels,
          {
            maxTokens: remainingTokens,
            seed: 42 + tokenIndex * 13 + altTokenId,
            sampler: effectiveSampler,
            surgery: currentSurgery,
            captureTopAlts: 5,
            preserveThinkTags: enableThinking && model.tokenizer.supportsThinking,
            probeChannels: showMeters ? channels : undefined,
            signal: abort.signal,
          },
        )) {
          collected.push({
            text: step.text,
            tokenId: step.tokenId,
            topAlts: step.topAlts,
          });
          setTracedTokens([...collected]);
          if (step.dialMeters) setDialMeters(step.dialMeters);
          setLiveTokPerSec(Math.round(step.tokPerSec));
        }

        const replyText = collected.map((t) => t.text).join('');
        setChatHistory((prev) => {
          let lastUserIdx = -1;
          for (let i = prev.length - 1; i >= 0; i--) {
            if (prev[i].role === 'user') {
              lastUserIdx = i;
              break;
            }
          }
          const base = lastUserIdx >= 0 ? prev.slice(0, lastUserIdx + 1) : prev;
          return [...base, { role: 'assistant', content: replyText }];
        });

        lastChatRunRef.current = {
          promptTokens: run.promptTokens,
          channels: activeSteeringChannels,
          surgery: currentSurgery,
          tokenIds: collected.map((t) => t.tokenId),
        };
      } catch (err) {
        if ((err as Error)?.name !== 'AbortError') {
          setEngineState((s) => ({
            ...s,
            status: 'error',
            error: err instanceof Error ? err.message : String(err),
          }));
          return;
        }
      } finally {
        setEngineState((s) =>
          s.status === 'generating' ? { ...s, status: 'ready' } : s,
        );
      }
    },
    [
      tracedTokens,
      maxTokens,
      activeSteeringChannels,
      channels,
      effectiveSampler,
      currentSurgery,
      enableThinking,
      showMeters,
    ],
  );

  const handleSendChatPrompt = useCallback(
    async (rawText?: string) => {
      const text = (rawText ?? draftPrompt).trim();
      if (!modelRef.current || !text) return;
      setDraftPrompt('');
      const nextConv: ChatMessage[] = [
        ...chatHistory,
        { role: 'user', content: text },
      ];
      await runConversationTurn(nextConv);
    },
    [draftPrompt, chatHistory, runConversationTurn],
  );

  const handleRegenerateLast = useCallback(async () => {
    if (!modelRef.current) return;
    // Strip the last assistant reply if present and re-run from the last user turn
    let lastUserIdx = -1;
    for (let i = chatHistory.length - 1; i >= 0; i--) {
      if (chatHistory[i].role === 'user') {
        lastUserIdx = i;
        break;
      }
    }
    const convUpToUser =
      lastUserIdx >= 0
        ? chatHistory.slice(0, lastUserIdx + 1)
        : lastUserPrompt
          ? [{ role: 'user' as const, content: lastUserPrompt }]
          : [];
    if (convUpToUser.length === 0) return;
    await runConversationTurn(convUpToUser);
  }, [chatHistory, lastUserPrompt, runConversationTurn]);

  const handleClearChat = useCallback(() => {
    genAbortRef.current?.abort();
    origAbortRef.current?.abort();
    sweepAbortRef.current?.abort();
    traceSeqRef.current++;
    modelRef.current?.resetKV();
    setChatHistory([]);
    setLastUserPrompt('');
    setTracedTokens([]);
    setSelectedTokenIndex(-1);
    setLatestTelemetry(null);
    setOriginalText('');
    setSweepResults([]);
    setDialMeters({});
    lastChatRunRef.current = null;
    pushToast('Started a new chat');
  }, [pushToast]);

  const handleToggleOriginal = () => {
    const next = !showOriginal;
    setShowOriginal(next);
    if (next && !originalText && engineState.status === 'ready') {
      let lastUserIdx = -1;
      for (let i = chatHistory.length - 1; i >= 0; i--) {
        if (chatHistory[i].role === 'user') {
          lastUserIdx = i;
          break;
        }
      }
      const convUpToUser =
        lastUserIdx >= 0
          ? chatHistory.slice(0, lastUserIdx + 1)
          : lastUserPrompt
            ? [{ role: 'user' as const, content: lastUserPrompt }]
            : [];
      if (convUpToUser.length > 0) {
        runOriginalPass(convUpToUser);
      }
    }
  };

  const handleToggleSweep = () => {
    const next = !showSweep;
    setShowSweep(next);
    if (!next) {
      sweepAbortRef.current?.abort();
      return;
    }
    if (sweepResults.length === 0 && engineState.status === 'ready') {
      let lastUserIdx = -1;
      for (let i = chatHistory.length - 1; i >= 0; i--) {
        if (chatHistory[i].role === 'user') {
          lastUserIdx = i;
          break;
        }
      }
      const convUpToUser =
        lastUserIdx >= 0
          ? chatHistory.slice(0, lastUserIdx + 1)
          : lastUserPrompt
            ? [{ role: 'user' as const, content: lastUserPrompt }]
            : [];
      if (convUpToUser.length > 0) {
        runSweepPass(convUpToUser);
      }
    }
  };

  const handleChangeCondition = (
    id: string,
    condChannelId: string | null,
    threshold: number,
  ) => {
    setChannels((prev) => {
      const condTarget = condChannelId
        ? prev.find((c) => c.id === condChannelId)
        : undefined;
      return prev.map((c) =>
        c.id === id
          ? {
              ...c,
              conditionChannelId: condTarget?.id,
              conditionVectors: condTarget?.vectors,
              conditionThreshold: condTarget ? threshold : undefined,
            }
          : c,
      );
    });
  };

  // Dedicated Sampling generator (Lab › Generate › Sampling)
  const handleSamplingGenerate = useCallback(
    async (promptText: string) => {
      const model = modelRef.current;
      if (!model || !promptText.trim()) return;

      genAbortRef.current?.abort();
      const abort = new AbortController();
      genAbortRef.current = abort;

      setEngineState((s) => ({ ...s, status: 'generating' }));
      setEntropyHistory([]);

      const formatted = model.tokenizer.formatChat(
        [{ role: 'user', content: promptText.trim() }],
        true,
      );
      const promptTokens = model.tokenizer.encode(formatted, false);

      try {
        const hist: Array<{ token: string; metrics: EntropyMetrics }> = [];
        for await (const step of model.generateStream(
          promptTokens,
          activeSteeringChannels,
          {
            maxTokens: 48,
            seed: 42,
            sampler: effectiveSampler,
            surgery: currentSurgery,
            signal: abort.signal,
          },
        )) {
          if (step.entropy) {
            hist.push({ token: step.text, metrics: step.entropy });
            setEntropyHistory([...hist]);
          }
          setLiveTokPerSec(Math.round(step.tokPerSec));
        }
      } catch (err) {
        if ((err as Error)?.name !== 'AbortError') {
          setEngineState((s) => ({
            ...s,
            status: 'error',
            error: err instanceof Error ? err.message : String(err),
          }));
          return;
        }
      } finally {
        setEngineState((s) =>
          s.status === 'generating' ? { ...s, status: 'ready' } : s,
        );
      }
    },
    [activeSteeringChannels, effectiveSampler, currentSurgery],
  );

  // Weight & Surgery handlers
  const handleBakeWeights = async () => {
    const model = modelRef.current;
    if (!model || isBaking) return;
    const active = channels.filter((c) => Math.abs(c.alpha) >= 0.05);
    if (active.length === 0) return;

    const t0 = performance.now();
    setIsBaking(true);
    setActiveJob({ label: 'Baking dials into weights', progressPct: 5, startedAt: Date.now() });
    await nextPaint();
    try {
      let totalFrac = 0;
      const newlyAbliterated = new Set(abliteratedIds);
      const addedRecipe: BakedDialRecipe[] = [];
      let doneSteps = 0;
      const totalSteps = active.reduce(
        (acc, c) => acc + Math.max(1, Math.ceil((c.layerEnd - c.layerStart + 1) / 2)),
        0,
      );
      for (const ch of active) {
        const beta = Math.min(1.0, Math.abs(ch.alpha) / 2.0);
        for (let l = ch.layerStart; l <= ch.layerEnd; l += 2) {
          const end = Math.min(ch.layerEnd, l + 1);
          const res = model.abliterateLayerWeights(ch.vectors, {
            beta,
            layerStart: l,
            layerEnd: end,
            targets: ['attn_output', 'ffn_down'],
          });
          totalFrac += res.mutatedWeightFraction;
          doneSteps++;
          const pct = Math.min(99, Math.round((doneSteps / totalSteps) * 100));
          setActiveJob((prev) =>
            prev
              ? { ...prev, label: `Baking "${ch.label}" · L${end}`, progressPct: pct }
              : null,
          );
          await nextPaint();
        }
        newlyAbliterated.add(ch.id);
        addedRecipe.push({
          channelId: ch.id,
          beta,
          layerStart: ch.layerStart,
          layerEnd: ch.layerEnd,
        });
      }
      setAbliteratedIds(newlyAbliterated);
      setBakedRecipe((prev) => [...prev, ...addedRecipe]);
      setMutatedWeightPct((prev) => Math.min(100, prev + totalFrac * 100));
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      pushToast(
        `Baked ${active.length} ${active.length === 1 ? 'dial' : 'dials'} into model`,
        `${(totalFrac * 100).toFixed(1)}% weights edited · ${sec}s`,
      );
    } finally {
      setIsBaking(false);
      setActiveJob(null);
    }
  };

  const handleAbliterateSingle = async (ch: SteeringChannel) => {
    const model = modelRef.current;
    if (!model || isBaking) return;
    const t0 = performance.now();
    setIsBaking(true);
    setActiveJob({
      label: `Removing "${ch.label}" from weights`,
      progressPct: 10,
      startedAt: Date.now(),
    });
    await nextPaint();
    try {
      let totalFrac = 0;
      const span = Math.max(1, ch.layerEnd - ch.layerStart + 1);
      for (let l = ch.layerStart; l <= ch.layerEnd; l += 2) {
        const end = Math.min(ch.layerEnd, l + 1);
        const res = model.abliterateLayerWeights(ch.vectors, {
          beta: 1.0,
          layerStart: l,
          layerEnd: end,
          targets: ['attn_output', 'ffn_down'],
        });
        totalFrac += res.mutatedWeightFraction;
        const pct = Math.round(((end - ch.layerStart + 1) / span) * 100);
        setActiveJob((prev) => (prev ? { ...prev, progressPct: pct } : null));
        await nextPaint();
      }
      setAbliteratedIds((prev) => new Set(prev).add(ch.id));
      setBakedRecipe((prev) => [
        ...prev,
        {
          channelId: ch.id,
          beta: 1.0,
          layerStart: ch.layerStart,
          layerEnd: ch.layerEnd,
        },
      ]);
      setMutatedWeightPct((prev) => Math.min(100, prev + totalFrac * 100));
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      pushToast(`Removed "${ch.label}" from weights`, `${sec}s`);
    } finally {
      setIsBaking(false);
      setActiveJob(null);
    }
  };

  const handleRestoreWeights = async () => {
    const model = modelRef.current;
    if (!model || isPruning) return;
    const t0 = performance.now();
    setIsPruning(true);
    setCompressBusyLabel('Restoring original Q8 weights…');
    setCompressProgressPct(45);
    setActiveJob({
      label: 'Restoring original Q8 weights',
      progressPct: 45,
      startedAt: Date.now(),
    });
    await nextPaint();
    try {
      model.restoreWeights();
      setAbliteratedIds(new Set());
      setBakedRecipe([]);
      setLoraFused(false);
      setActiveBits(8);
      setLastDegrade(null);
      setLastPrune(null);
      setNeuronScales({});
      setMutatedWeightPct(0);
      setCompressProgressPct(100);
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      pushToast('Restored original 8-bit weights', `${sec}s`);
    } finally {
      setIsPruning(false);
      setCompressBusyLabel(null);
      setCompressProgressPct(null);
      setActiveJob(null);
    }
  };

  const handleResetInside = () => {
    setBypassedLayers(new Set());
    setLayerLoop(null);
    setMutedHeads({});
    if (mutatedWeightPct > 0) handleRestoreWeights();
  };

  const handleSetLayerMode = (
    layer: number,
    nextMode: 'skip' | 'once' | 'twice',
  ) => {
    if (nextMode === 'skip') {
      setBypassedLayers((prev) => new Set(prev).add(layer));
      setLayerLoop((prev) =>
        prev && layer >= prev.start && layer <= prev.end ? null : prev,
      );
    } else if (nextMode === 'once') {
      setBypassedLayers((prev) => {
        const next = new Set(prev);
        next.delete(layer);
        return next;
      });
      setLayerLoop((prev) =>
        prev && layer >= prev.start && layer <= prev.end ? null : prev,
      );
    } else {
      setBypassedLayers((prev) => {
        const next = new Set(prev);
        next.delete(layer);
        return next;
      });
      setLayerLoop({ start: layer, end: layer, repeats: 2 });
    }
  };

  const handleToggleMuteHead = (layer: number, head: number) => {
    setMutedHeads((prev) => {
      const list = new Set(prev[layer] ?? []);
      if (list.has(head)) list.delete(head);
      else list.add(head);
      return { ...prev, [layer]: Array.from(list) };
    });
  };

  // Teach Dial
  const handleExtractCustomTrait = async (params: {
    label: string;
    leftLabel: string;
    rightLabel: string;
    method: ExtractionMethod;
    pairs: ContrastPair[];
  }) => {
    const model = modelRef.current;
    if (!model) return;
    setIsMinting(true);
    setMintProgress({ completed: 0, total: params.pairs.length * 2 });
    try {
      const ch = await extractSteeringVector(model, params.pairs, {
        label: params.label,
        leftLabel: params.leftLabel,
        rightLabel: params.rightLabel,
        method: params.method,
        source: 'minted',
        onProgress: (completed, total) => setMintProgress({ completed, total }),
      });
      setMintPreview(ch);
    } finally {
      setIsMinting(false);
    }
  };

  // Lab — Find handlers
  const handleSearchNeurons = async (query: string) => {
    const model = modelRef.current;
    if (!model || !query.trim()) return;
    const t0 = performance.now();
    setNeuronQuery(query.trim());
    setIsAutopsyBusy(true);
    setActiveJob({
      label: `Searching neurons for "${query.trim()}"`,
      progressPct: null,
      startedAt: Date.now(),
    });
    await nextPaint();
    try {
      const hits = searchConceptNeurons(model, query.trim(), { topK: 8 });
      setDiscoveredNeurons(hits);
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      pushToast(`Found ${hits.length} neurons for "${query.trim()}"`, `${sec}s`);
    } finally {
      setIsAutopsyBusy(false);
      setActiveJob(null);
    }
  };

  const getNeuronWordScores = useCallback(
    (
      neuron: ConceptNeuron,
    ): { toward: ScoredTokenPair[]; away: ScoredTokenPair[] } => {
      const model = modelRef.current;
      if (!model) {
        return {
          toward: neuron.promotedTokens.map((w, i) => ({
            word: w,
            logit: Math.max(0.5, neuron.score * 4 - i * 0.4),
          })),
          away: neuron.suppressedTokens.map((w, i) => ({
            word: w,
            logit: -(Math.max(0.4, neuron.score * 2.2 - i * 0.3)),
          })),
        };
      }
      const { outputNorm, outputWeight } = model.getLoRABaseWeights();
      const normed = rmsnormCPU(
        neuron.vector,
        outputNorm,
        model.config.rmsNormEps,
      );
      const rowScratch = new Float32Array(model.config.nEmbd);
      const scoreWord = (word: string, fallback: number): number => {
        const ids = model.tokenizer.encode(word, false);
        if (ids.length === 0) return fallback;
        dequantizeAlignedQ8Row(outputWeight, ids[0], rowScratch);
        let dot = 0;
        for (let i = 0; i < normed.length; i++) dot += normed[i] * rowScratch[i];
        return dot;
      };
      return {
        toward: neuron.promotedTokens.slice(0, 3).map((w, i) => ({
          word: w,
          logit: scoreWord(w, 3.0 - i * 0.4),
        })),
        away: neuron.suppressedTokens.slice(0, 2).map((w, i) => ({
          word: w,
          logit: scoreWord(w, -(1.8 - i * 0.3)),
        })),
      };
    },
    [],
  );

  const handleScaleNeuron = (
    layer: number,
    neuronIndex: number,
    scaleMode: 'mute' | 'normal' | 'boost',
  ) => {
    const model = modelRef.current;
    if (!model) return;
    const scale =
      scaleMode === 'mute' ? 0 : scaleMode === 'boost' ? 2.5 : 1.0;
    model.scaleMlpNeuron(layer, neuronIndex, scale);
    setNeuronScales((prev) => ({
      ...prev,
      [`${layer}:${neuronIndex}`]: scaleMode,
    }));
    if (scaleMode !== 'normal') {
      setMutatedWeightPct((prev) => Math.max(prev, 0.02));
    }
  };

  const handleMountNeuron = (neuron: ConceptNeuron) => {
    const ch = neuronToSteeringChannel(neuron, nLayer);
    setChannels((prev) => [ch, ...prev.filter((c) => c.id !== ch.id)]);
    setMode('chat');
  };

  const handleExtractSVDAxes = async (layer: number) => {
    const model = modelRef.current;
    if (!model) return;
    const t0 = performance.now();
    setIsAutopsyBusy(true);
    setSvdLayer(layer);
    setActiveJob({
      label: `Extracting SVD weight axes · Layer ${layer}`,
      progressPct: null,
      startedAt: Date.now(),
    });
    await nextPaint();
    try {
      const axes = extractWeightSVDAxes(model, layer, 6);
      setDiscoveredAxes(axes);
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      pushToast(`Extracted ${axes.length} weight axes at Layer ${layer}`, `${sec}s`);
    } finally {
      setIsAutopsyBusy(false);
      setActiveJob(null);
    }
  };

  const handleMountSVDAxis = (axis: SVDAxis, layer: number) => {
    const ch = svdAxisToSteeringChannel(axis, layer, nLayer);
    setChannels((prev) => [ch, ...prev.filter((c) => c.id !== ch.id)]);
    setMode('chat');
    pushToast(`Added Layer ${layer} Axis #${axis.axisIndex + 1} as dial`);
  };

  const handleProbeEmbeddings = async (
    posWords: string[],
    negWords: string[],
  ) => {
    const model = modelRef.current;
    if (!model || posWords.length === 0) return;
    const t0 = performance.now();
    setIsAutopsyBusy(true);
    setActiveJob({
      label: 'Solving embedding word math',
      progressPct: null,
      startedAt: Date.now(),
    });
    await nextPaint();
    try {
      const neighbors = probeEmbeddingGeometry(model, posWords, negWords, 12);
      setEmbeddingNeighbors(neighbors);
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      pushToast(
        `Top match: "${neighbors[0]?.text.trim() ?? '—'}"`,
        `${neighbors.length} nearest words · ${sec}s`,
      );
    } finally {
      setIsAutopsyBusy(false);
      setActiveJob(null);
    }
  };

  // Lab — Edit handlers
  const handleRunPatch = async (
    pA: string,
    pB: string,
    start: number,
    end: number,
  ) => {
    const model = modelRef.current;
    if (!model) return;
    const t0 = performance.now();
    setIsPatching(true);
    setActiveJob({
      label: `Transplanting layers ${start}–${end}`,
      progressPct: 30,
      startedAt: Date.now(),
    });
    await nextPaint();
    try {
      const idsA = model.tokenizer.encode(pA, true);
      const idsB = model.tokenizer.encode(pB, true);
      const res = await runActivationPatch(model, idsA, idsB, {
        patchStart: start,
        patchEnd: end,
      });
      setActiveJob((prev) => (prev ? { ...prev, progressPct: 75 } : null));

      // Compute Prompt A top prediction + per-layer divergence profile
      model.resetKV();
      let logitsA: Float32Array | null = null;
      let statesA: Float32Array[] = [];
      for (let i = 0; i < idsA.length; i++) {
        const isLast = i === idsA.length - 1;
        const f = await model.forwardToken(idsA[i], i, undefined, {
          skipLogits: !isLast,
          captureHiddenStates: isLast,
        });
        if (isLast) {
          logitsA = f.logits;
          statesA = f.hiddenStates ?? [];
        }
      }
      const statesB = await model.extractHiddenStates(idsB);
      const topA = logitsA
        ? topKTokensFromLogits(logitsA, 1, model.tokenizer)[0]
        : null;

      const diffs = Array.from({ length: model.config.nLayer }, (_, l) => {
        const a = statesA[l];
        const b = statesB[l];
        if (!a || !b) return 0;
        let sumSq = 0;
        for (let i = 0; i < a.length; i++) {
          const d = a[i] - b[i];
          sumSq += d * d;
        }
        const denom = Math.max(1e-6, l2Norm(a) + l2Norm(b));
        return Math.sqrt(sumSq) / denom;
      });
      const maxDiff = Math.max(1e-6, ...diffs);
      const layerProfile = diffs.map((d) => d / maxDiff);

      setTransplantData({
        promptA: pA,
        promptB: pB,
        sourceTopWord: topA ? topA.text.trim() || '␣' : '—',
        sourceTopProb: topA?.prob ?? 0,
        result: res,
        layerProfile,
      });
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      const topAfter = res.promptBPatchedTop[0];
      pushToast(
        'Transplant complete',
        topAfter
          ? `Now says "${topAfter.text.trim()}" (${Math.round(topAfter.prob * 100)}%) · ${sec}s`
          : `${sec}s`,
      );
    } finally {
      setIsPatching(false);
      setActiveJob(null);
    }
  };

  const handleDegradeBits = async (bits: number) => {
    const model = modelRef.current;
    if (!model || isPruning) return;
    const totalLayers = model.config.nLayer;
    const t0 = performance.now();
    setIsPruning(true);
    setActiveBits(bits);
    setCompressBusyLabel(`Crushing to ${bits}-bit · Layer 0/${totalLayers}`);
    setCompressProgressPct(2);
    setActiveJob({
      label: `Crushing to ${bits}-bit · Layer 0/${totalLayers}`,
      progressPct: 2,
      startedAt: Date.now(),
    });
    await nextPaint();

    try {
      let totalFrac = 0;
      let weightedErr = 0;
      let totalModified = 0;
      const chunk = 2;
      for (let l = 0; l < totalLayers; l += chunk) {
        const end = Math.min(totalLayers - 1, l + chunk - 1);
        const res = model.degradeLayerWeights(bits, {
          layerStart: l,
          layerEnd: end,
        });
        totalFrac += res.mutatedWeightFraction;
        weightedErr += res.meanAbsError * res.layersModified;
        totalModified += res.layersModified;
        const pct = Math.round(((end + 1) / totalLayers) * 100);
        const lbl = `Crushing to ${bits}-bit · Layer ${end + 1}/${totalLayers}`;
        setCompressProgressPct(pct);
        setCompressBusyLabel(lbl);
        setActiveJob((prev) => (prev ? { ...prev, label: lbl, progressPct: pct } : null));
        await nextPaint();
      }
      const meanAbsError = totalModified > 0 ? weightedErr / totalModified : 0;
      setLastDegrade({
        bits,
        layersModified: totalModified,
        mutatedWeightFraction: totalFrac,
        meanAbsError,
      });
      setLastPrune(null);
      setMutatedWeightPct(Math.min(100, totalFrac * 100));
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      pushToast(
        `Crushed ${totalModified} layers to ${bits}-bit`,
        `MAE ${meanAbsError.toFixed(4)} · ${sec}s`,
      );
    } finally {
      setIsPruning(false);
      setCompressBusyLabel(null);
      setCompressProgressPct(null);
      setActiveJob(null);
    }
  };

  const handleRunWanda = async (sparsity: number, calib: string) => {
    const model = modelRef.current;
    if (!model || isPruning) return;
    const t0 = performance.now();
    const label = `Pruning ${Math.round(sparsity * 100)}% weights (Wanda)`;
    setIsPruning(true);
    setCompressBusyLabel(`${label}…`);
    setCompressProgressPct(25);
    setActiveJob({ label, progressPct: 25, startedAt: Date.now() });
    await nextPaint();
    try {
      const ids = model.tokenizer.encode(calib || 'The quick brown fox', true);
      const res = await pruneModelWeightsWanda(model, ids.slice(0, 64), {
        sparsity,
      });
      setLastPrune(res);
      setCompressProgressPct(100);
      setMutatedWeightPct((prev) =>
        Math.min(100, Math.max(prev, res.actualSparsity * 100)),
      );
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      pushToast(
        `Pruned ${Math.round(res.actualSparsity * 100)}% weights (Wanda)`,
        `${res.zeroedWeights.toLocaleString()} zeroed · ${sec}s`,
      );
    } finally {
      setIsPruning(false);
      setCompressBusyLabel(null);
      setCompressProgressPct(null);
      setActiveJob(null);
    }
  };

  const handleBlendChannels = (
    weights: number[],
    method: 'linear' | 'slerp',
  ) => {
    const sources = channels.slice(0, weights.length);
    if (sources.length < 2) return;
    const blended = blendSteeringChannels(sources, weights, method);
    blended.id = 'blend-mix';
    const ranked = sources
      .map((c, i) => ({ label: c.label.split(' ')[0], w: weights[i] ?? 0 }))
      .sort((a, b) => b.w - a.w);
    blended.label = `${ranked[0].label} + ${ranked[1].label}`;
    blended.alpha = 1.2;
    setChannels((prev) => [
      blended,
      ...prev.filter((c) => c.id !== 'blend-mix'),
    ]);
    setMode('chat');
    pushToast(`Blended "${blended.label}" into a dial`);
  };

  const handleApplyXYLive = (entries: Array<{ id: string; weight: number }>) => {
    const byId = new Map(entries.map((e) => [e.id, e.weight]));
    setChannels((prev) =>
      prev.map((c) => {
        const w = byId.get(c.id);
        if (w === undefined) return c;
        const scaled = Math.round(w * 2.0 * 10) / 10;
        return { ...c, alpha: scaled < 0.1 ? 0 : scaled };
      }),
    );
    setMode('chat');
    pushToast('Applied 2D XY mix live to dials');
  };

  const handleMergeLoRAs = (
    method: 'linear' | 'ties' | 'dare',
    density: number,
  ) => {
    const model = modelRef.current;
    if (!model || loraHistory.length < 2) return;
    const merged = mergeLoRAAdapters(
      loraHistory.slice(0, 2),
      [0.5, 0.5],
      method,
      { density },
    );
    setLoraAdapter(merged);
    model.fuseLoRA(merged);
    setLoraFused(true);
    setMutatedWeightPct((prev) => Math.max(prev, 0.3));
  };

  const handleLoadSAEFile = async (file: File, layer: number) => {
    const buf = await file.arrayBuffer();
    const sae = loadSAEFromSafetensors(buf, { layer, name: file.name });
    saeRef.current = sae;
    setSaeStatus(`${sae.config.name} · ${sae.config.dSae} features`);
  };

  const handleLoadSyntheticSAE = (layer: number) => {
    const cfg = modelRef.current?.config;
    if (!cfg) return;
    const sae = createSyntheticSAE(cfg.nEmbd, cfg.nEmbd * 2, layer, 12, 42);
    saeRef.current = sae;
    setSaeStatus(`${sae.config.name} · ready`);
  };

  const handleInspectSAE = async (probe: string) => {
    const model = modelRef.current;
    const sae = saeRef.current;
    if (!model || !sae) return;
    const ids = model.tokenizer.encode(probe, true);
    const states = await model.extractHiddenStates(ids);
    const h = states[Math.min(sae.config.layer, states.length - 1)];
    if (!h) return;
    setSaeLastHidden(h);
    setSaeFeatures(sae.encode(h));
  };

  const handleChangeSAEClamp = (featureIdx: number, val: number) => {
    const sae = saeRef.current;
    const model = modelRef.current;
    if (!sae || !model || !saeLastHidden) return;
    const nextClamps = { ...saeClamps, [featureIdx]: val };
    setSaeClamps(nextClamps);
    const map = new Map<number, number>();
    for (const [k, v] of Object.entries(nextClamps)) {
      if (Math.abs(v) > 0.05) map.set(Number(k), v);
    }
    if (map.size === 0) return;
    const delta = sae.buildSteeringVector(saeLastHidden, map);
    const vectors = Array.from({ length: model.config.nLayer }, (_, l) =>
      l === sae.config.layer ? delta : new Float32Array(model.config.nEmbd),
    );
    const ch: SteeringChannel = {
      id: 'sae-clamp-channel',
      label: `SAE L${sae.config.layer} clamp`,
      leftLabel: 'Suppress',
      rightLabel: 'Boost',
      alpha: 1.0,
      mode: 'add',
      layerStart: sae.config.layer,
      layerEnd: sae.config.layer,
      normPreserve: true,
      vectors,
      separability: new Array(model.config.nLayer).fill(0),
      source: 'minted',
    };
    setChannels((prev) => [
      ch,
      ...prev.filter((c) => c.id !== 'sae-clamp-channel'),
    ]);
  };

  // Lab — Train (Dataset & Fine-tune) handlers
  const handleUploadDatasetFile = async (file: File) => {
    const raw = await file.text();
    const parsed = parseDatasetText(raw, file.name);
    setDatasetName(file.name);
    setDatasetPairs(parsed.pairs);
    setRowSurprises([]);
    setEvalReport(null);
  };

  const handlePasteDatasetText = (raw: string) => {
    const parsed = parseDatasetText(raw, 'pasted.jsonl');
    setDatasetName('pasted.jsonl');
    setDatasetPairs(parsed.pairs);
    setRowSurprises([]);
    setEvalReport(null);
  };

  const handleRunDatasetEval = async (holdoutCount: number) => {
    const model = modelRef.current;
    if (!model || datasetPairs.length === 0) return;
    const t0 = performance.now();
    setIsDatasetBusy(true);
    setDatasetProgressPct(5);
    setActiveJob({
      label: 'Evaluating dataset surprise & perplexity',
      progressPct: 5,
      startedAt: Date.now(),
    });
    try {
      const scanCount = Math.min(4, datasetPairs.length);
      const scanned: DatasetRowSurprise[] = [];
      for (let i = 0; i < scanCount; i++) {
        const pair = datasetPairs[i];
        const report = await computeSurpriseHeatmap(
          model,
          pair.target.trim() || pair.prompt,
          {
            maxTokens: 32,
            channels: activeSteeringChannels,
            surgery: { bypassedLayers, layerLoop, mutedHeads },
          },
        );
        scanned.push({
          rowIndex: i,
          prompt: pair.prompt,
          target: pair.target,
          report,
        });
        setRowSurprises([...scanned]);
        const pct = Math.round(((i + 1) / (scanCount + 2)) * 100);
        setDatasetProgressPct(pct);
        setActiveJob((prev) => (prev ? { ...prev, progressPct: pct } : null));
      }
      scanned.sort((a, b) => b.report.meanNll - a.report.meanNll);
      setRowSurprises([...scanned]);

      const evalSubset = datasetPairs.slice(0, Math.max(1, holdoutCount));
      const report = await evaluateDatasetPairs(model, evalSubset, {
        channels: activeSteeringChannels,
        surgery: { bypassedLayers, layerLoop, mutedHeads },
        maxItems: Math.min(8, evalSubset.length),
      });
      setEvalReport(report);
      setDatasetProgressPct(100);
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      pushToast(
        'Dataset eval complete',
        `PPL ${report.baseMeanPpl.toFixed(1)} → ${report.sculptedMeanPpl.toFixed(1)} · ${sec}s`,
      );
    } finally {
      setIsDatasetBusy(false);
      setDatasetProgressPct(null);
      setActiveJob(null);
    }
  };

  const handleImportFineTuneFile = async (file: File) => {
    const raw = await file.text();
    const parsed = parseDatasetText(raw, file.name);
    if (parsed.pairs.length > 0) {
      setFineTunePairs(parsed.pairs);
      pushToast(`Loaded ${parsed.pairs.length} training pairs`, file.name);
    }
  };

  const handleTrainLoRA = async (
    pairs: LoRATrainPair[],
    opts: { rank: number; steps: number; learningRate: number },
  ) => {
    const model = modelRef.current;
    if (!model || pairs.length === 0) return;
    const t0 = performance.now();
    setIsTrainingLoRA(true);
    setLoraSteps([]);
    setLoraFused(false);
    setActiveJob({
      label: `Training Rank-${opts.rank} LoRA`,
      progressPct: 2,
      startedAt: Date.now(),
    });
    try {
      const adapter = createLoRAAdapter(model.config, {
        rank: opts.rank,
        alpha: opts.rank * 2,
        targets: ['lm_head'],
        lastKLayers: 1,
      });
      const hist: LoRATrainStep[] = [];
      for await (const step of trainLoRAStream(model, adapter, pairs, {
        steps: opts.steps,
        learningRate: opts.learningRate,
        optimizer: 'adamw',
      })) {
        hist.push(step);
        if (step.step === 1 || step.step % 4 === 0 || step.step === opts.steps) {
          setLoraSteps([...hist]);
          const pct = Math.round((step.step / Math.max(1, opts.steps)) * 100);
          setActiveJob((prev) =>
            prev
              ? {
                  ...prev,
                  label: `Training LoRA · step ${step.step}/${opts.steps} (loss ${step.loss.toFixed(2)})`,
                  progressPct: pct,
                }
              : null,
          );
          await new Promise((r) => setTimeout(r, 0));
        }
      }
      setLoraSteps([...hist]);
      setLoraAdapter(adapter);
      setLoraHistory((prev) => [adapter, ...prev].slice(0, 6));
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      const finalLoss = hist[hist.length - 1]?.loss ?? 0;
      pushToast(
        `LoRA trained (${opts.steps} steps)`,
        `Final loss ${finalLoss.toFixed(2)} · ${sec}s`,
      );
    } finally {
      setIsTrainingLoRA(false);
      setActiveJob(null);
    }
  };

  const handleFuseLoRA = () => {
    const model = modelRef.current;
    if (!model || !loraAdapter) return;
    model.fuseLoRA(loraAdapter);
    setLoraFused(true);
    setMutatedWeightPct((prev) => Math.max(prev, 0.42));
    pushToast('Fused LoRA adapter into GPU weights', `Rank ${loraAdapter.rank}`);
  };

  // Build & apply persistent workspace snapshots
  const buildCurrentSnapshot = useCallback(
    (name: string, id = `snap-${Date.now()}`): WorkspaceSnapshot | null => {
      const cfg = modelRef.current?.config;
      if (!cfg) return null;
      return {
        version: 1,
        id,
        name,
        modelId: activeModelId,
        nLayer: cfg.nLayer,
        nEmbd: cfg.nEmbd,
        savedAt: Date.now(),
        channels,
        abliteratedIds: Array.from(abliteratedIds),
        bakedRecipe,
        activeBits,
        neuronScales,
        bypassedLayers: Array.from(bypassedLayers),
        layerLoop,
        mutedHeads,
        sampler,
        maxTokens,
        normPreserve,
        datasetName,
        datasetPairs,
        fineTunePairs,
        loraAdapter,
        loraFused,
        lastUserPrompt,
        lastReplyText: tracedTokens.map((t) => t.text).join(''),
        chatHistory,
      };
    },
    [
      activeModelId,
      channels,
      abliteratedIds,
      bakedRecipe,
      activeBits,
      neuronScales,
      bypassedLayers,
      layerLoop,
      mutedHeads,
      sampler,
      maxTokens,
      normPreserve,
      datasetName,
      datasetPairs,
      fineTunePairs,
      loraAdapter,
      loraFused,
      lastUserPrompt,
      tracedTokens,
      chatHistory,
    ],
  );

  // Debounced auto-save per model so reloading never loses work
  useEffect(() => {
    if (!workspaceHydratedRef.current || engineState.status !== 'ready') return;
    const timer = window.setTimeout(async () => {
      const snap = buildCurrentSnapshot('Auto-save', 'auto');
      if (!snap) return;
      const ok = await saveAutoWorkspace(snap);
      if (ok) setLastAutoSavedAt(snap.savedAt);
    }, 700);
    return () => window.clearTimeout(timer);
  }, [engineState.status, buildCurrentSnapshot]);

  const applyWorkspaceSnapshot = useCallback(
    async (snap: WorkspaceSnapshot) => {
      const model = modelRef.current;
      if (!model) return;
      if (
        snap.nLayer !== model.config.nLayer ||
        snap.nEmbd !== model.config.nEmbd
      ) {
        pushToast(
          'Snapshot is for a different model size',
          `Expected ${model.config.nLayer}L × ${model.config.nEmbd}d`,
          'warn',
        );
        return;
      }
      const t0 = performance.now();
      setActiveJob({
        label: `Loading snapshot "${snap.name}"`,
        progressPct: 20,
        startedAt: Date.now(),
      });
      await nextPaint();
      try {
        model.restoreWeights();
        setChannels(snap.channels);
        setBypassedLayers(new Set(snap.bypassedLayers));
        setLayerLoop(snap.layerLoop);
        setMutedHeads(snap.mutedHeads);
        setSampler(snap.sampler);
        setMaxTokens(snap.maxTokens);
        setNormPreserve(snap.normPreserve);
        setDatasetName(snap.datasetName);
        setDatasetPairs(snap.datasetPairs);
        setFineTunePairs(snap.fineTunePairs);
        setLoraAdapter(snap.loraAdapter);
        setLoraFused(false);
        setLastDegrade(null);
        setLastPrune(null);
        setActiveBits(8);
        setAbliteratedIds(new Set());
        setBakedRecipe([]);
        setNeuronScales({});
        const snapHistory: ChatMessage[] =
          snap.chatHistory && snap.chatHistory.length > 0
            ? snap.chatHistory
            : snap.lastUserPrompt && snap.lastReplyText
              ? [
                  { role: 'user', content: snap.lastUserPrompt },
                  { role: 'assistant', content: snap.lastReplyText },
                ]
              : [];
        setChatHistory(snapHistory);
        if (snapHistory.length > 0) {
          const lastU = [...snapHistory]
            .reverse()
            .find((m) => m.role === 'user');
          setLastUserPrompt(lastU?.content ?? snap.lastUserPrompt);
          const rebuilt = rebuildTracedReply(
            model,
            snapHistory,
            snap.channels,
            {
              bypassedLayers: new Set(snap.bypassedLayers),
              layerLoop: snap.layerLoop,
              mutedHeads: snap.mutedHeads,
            },
            snap.maxTokens,
          );
          setTracedTokens(rebuilt.tokens);
          setSelectedTokenIndex(rebuilt.defaultIdx);
          lastChatRunRef.current = rebuilt.runRef;
        } else {
          setLastUserPrompt('');
          setTracedTokens([]);
          setSelectedTokenIndex(-1);
          lastChatRunRef.current = null;
        }

        let mutatedPct = 0;
        for (const step of snap.bakedRecipe) {
          const ch = snap.channels.find((c) => c.id === step.channelId);
          if (!ch) continue;
          const r = model.abliterateLayerWeights(ch.vectors, {
            beta: step.beta,
            layerStart: step.layerStart,
            layerEnd: step.layerEnd,
            targets: ['attn_output', 'ffn_down'],
          });
          mutatedPct += r.mutatedWeightFraction * 100;
        }
        setBakedRecipe(snap.bakedRecipe);
        setAbliteratedIds(new Set(snap.abliteratedIds));
        setActiveJob((prev) => (prev ? { ...prev, progressPct: 55 } : null));
        await nextPaint();

        if (snap.activeBits < 8) {
          const r = model.degradeLayerWeights(snap.activeBits);
          setActiveBits(snap.activeBits);
          setLastDegrade(r);
          mutatedPct = Math.max(mutatedPct, r.mutatedWeightFraction * 100);
        }
        for (const [k, mVal] of Object.entries(snap.neuronScales)) {
          if (mVal === 'normal') continue;
          const [lStr, nStr] = k.split(':');
          model.scaleMlpNeuron(
            Number(lStr),
            Number(nStr),
            mVal === 'mute' ? 0 : 2.5,
          );
          mutatedPct = Math.max(mutatedPct, 0.02);
        }
        setNeuronScales(snap.neuronScales);
        if (snap.loraAdapter && snap.loraFused) {
          model.fuseLoRA(snap.loraAdapter);
          setLoraFused(true);
          mutatedPct = Math.max(mutatedPct, 0.42);
        }
        setMutatedWeightPct(Math.min(100, mutatedPct));
        const sec = ((performance.now() - t0) / 1000).toFixed(1);
        pushToast(`Loaded "${snap.name}"`, `${sec}s`);
        setExportOpen(false);
      } finally {
        setActiveJob(null);
      }
    },
    [pushToast],
  );

  const handleSaveSnapshot = async (name: string) => {
    const snap = buildCurrentSnapshot(name);
    if (!snap) return;
    try {
      const next = await saveWorkspaceSnapshot(snap);
      setSnapshots(next);
      setLastAutoSavedAt(snap.savedAt);
      pushToast(`Saved snapshot "${name}"`, `${snap.channels.length} dials`);
    } catch (err) {
      pushToast(
        'Could not save snapshot',
        err instanceof Error ? err.message : 'Storage error',
        'warn',
      );
    }
  };

  const handleLoadSnapshotById = async (snapId: string) => {
    const snap = await loadWorkspaceSnapshot(activeModelId, snapId);
    if (!snap) {
      pushToast('Snapshot not found', undefined, 'warn');
      return;
    }
    await applyWorkspaceSnapshot(snap);
  };

  const handleDeleteSnapshotById = async (snapId: string) => {
    const next = await deleteWorkspaceSnapshot(activeModelId, snapId);
    setSnapshots(next);
    pushToast('Deleted snapshot');
  };

  const handleDownloadWorkspace = () => {
    const snap = buildCurrentSnapshot(
      `${engineState.modelName ?? 'myml'}-workspace`,
    );
    if (!snap) return;
    const json = serializeWorkspaceSnapshot(snap);
    const bytes = new TextEncoder().encode(json);
    downloadBlob(bytes, `${activeModelId}.myml.json`);
    pushToast('Downloaded workspace backup', `${activeModelId}.myml.json`);
  };

  const handleImportWorkspace = async (file: File) => {
    try {
      const text = await file.text();
      const snap = deserializeWorkspaceSnapshot(text);
      await applyWorkspaceSnapshot(snap);
    } catch (err) {
      pushToast(
        'Invalid workspace file',
        err instanceof Error ? err.message : 'Parse failed',
        'warn',
      );
    }
  };

  // Export handlers
  const handleDownloadGGUF = () => {
    const cfg = modelRef.current?.config;
    if (!cfg || channels.length === 0) return;
    const active = channels.filter((c) => Math.abs(c.alpha) >= 0.05);
    const list = active.length > 0 ? active : [channels[0]];
    const combined: Float32Array[] = Array.from(
      { length: cfg.nLayer },
      () => new Float32Array(cfg.nEmbd),
    );
    let minStart = cfg.nLayer - 1;
    let maxEnd = 0;
    for (const ch of list) {
      const scale = Math.abs(ch.alpha) >= 0.05 ? ch.alpha : 1.0;
      minStart = Math.min(minStart, ch.layerStart);
      maxEnd = Math.max(maxEnd, ch.layerEnd);
      for (let l = ch.layerStart; l <= ch.layerEnd; l++) {
        const src = ch.vectors[l];
        const dst = combined[l];
        if (!src || !dst) continue;
        for (let i = 0; i < dst.length; i++) dst[i] += src[i] * scale;
      }
    }
    const bytes = exportControlVectorGGUF(combined, cfg.architecture, {
      name: 'myml-mix',
      layerStart: minStart,
      layerEnd: maxEnd,
    });
    downloadBlob(bytes, 'myml-mix.gguf');
  };

  const handleDownloadSafetensors = () => {
    if (!loraAdapter) return;
    const bytes = exportLoRASafetensors(loraAdapter, {
      model: engineState.modelName ?? 'unknown',
    });
    downloadBlob(bytes, 'myml-lora.safetensors');
  };

  const handleCopyShareLink = (): boolean => {
    const cfg = modelRef.current?.config;
    const target =
      channels.find((c) => Math.abs(c.alpha) >= 0.05) ?? channels[0];
    if (!cfg || !target) return false;
    const encoded = encodePatch(target, cfg.architecture);
    const url = `${window.location.origin}${window.location.pathname}#patch=${encoded}`;
    navigator.clipboard?.writeText(url);
    return true;
  };

  const handleImportControlVector = async (file: File) => {
    const buf = await file.arrayBuffer();
    const cv = parseControlVectorGGUF(buf);
    const imported: SteeringChannel = {
      id: `imported-${Date.now()}`,
      label: cv.name ?? file.name.replace(/\.gguf$/i, ''),
      leftLabel: 'Less',
      rightLabel: 'More',
      alpha: 1.0,
      mode: 'add',
      layerStart: Math.floor(cv.layerCount * 0.25),
      layerEnd: Math.floor(cv.layerCount * 0.7),
      normPreserve: true,
      vectors: cv.vectors,
      separability: cv.vectors.map((v) => l2Norm(v)),
      source: 'imported',
    };
    setChannels((prev) => [imported, ...prev]);
    setExportOpen(false);
  };

  const isGenerating = engineState.status === 'generating';
  const isModelReady =
    modelRef.current !== null &&
    (engineState.status === 'ready' || engineState.status === 'generating');

  const activeModelDisplayName = engineState.modelName ?? selectedPreset.name;

  if (showOnboarding && !isModelReady && mode !== 'guide') {
    return (
      <GuideOpenerProvider value={(topicId) => openGuideTopic(topicId)}>
        <OnboardingView
          webgpuAvailable={webgpuAvailable}
          engineState={engineState}
          cachedKeys={cachedKeys}
          onLoadPreset={handleLoadPreset}
          onLoadLocalFile={handleLoadLocalFile}
          onCancelLoad={() => loadAbortRef.current?.abort()}
          onResetError={() =>
            setEngineState({ status: 'idle', backend: null, modelName: null })
          }
          onOpenLearn={() => openGuideTopic(null)}
        />
      </GuideOpenerProvider>
    );
  }

  return (
    <GuideOpenerProvider value={(topicId) => openGuideTopic(topicId)}>
      <div className="app-shell">
        <TopBar
          mode={mode}
          modelName={activeModelDisplayName}
          isModelReady={isModelReady}
          tokPerSec={liveTokPerSec}
          mutatedWeightPct={mutatedWeightPct}
          onChangeMode={setMode}
          onOpenModelPicker={() => {
            if (!isModelReady && showOnboarding) {
              setMode('chat');
            } else {
              setModelPickerOpen(true);
            }
          }}
          onClickChanged={() => setMode('inside')}
          onOpenSettings={() => setSettingsOpen(true)}
          onOpenExport={() => setExportOpen(true)}
        />

      {mode === 'chat' && (
        <ChatView
          modelName={activeModelDisplayName}
          isModelReady={isModelReady}
          isGenerating={isGenerating}
          isBaking={isBaking}
          nLayer={nLayer}
          channels={channels}
          abliteratedIds={abliteratedIds}
          chatHistory={chatHistory}
          lastUserPrompt={lastUserPrompt}
          draftPrompt={draftPrompt}
          tracedTokens={tracedTokens}
          selectedTokenIndex={selectedTokenIndex}
          showOriginal={showOriginal}
          originalText={originalText}
          isGeneratingOriginal={isGeneratingOriginal}
          supportsThinking={supportsThinking}
          enableThinking={enableThinking}
          showMeters={showMeters}
          dialMeters={dialMeters}
          showSweep={showSweep}
          sweepResults={sweepResults}
          sweepDialLabel={sweepDial?.label ?? 'Dial'}
          onChangeDraft={setDraftPrompt}
          onSendPrompt={handleSendChatPrompt}
          onRegenerateLast={handleRegenerateLast}
          onClearChat={handleClearChat}
          onStopGeneration={() => {
            genAbortRef.current?.abort();
            sweepAbortRef.current?.abort();
          }}
          onToggleOriginal={handleToggleOriginal}
          onToggleThinking={() => setEnableThinking((v) => !v)}
          onToggleMeters={() => setShowMeters((v) => !v)}
          onToggleSweep={handleToggleSweep}
          onLookInside={() => setMode('inside')}
          onSelectToken={setSelectedTokenIndex}
          onForkToken={handleForkToken}
          onChangeAlpha={(id, alpha) =>
            setChannels((prev) =>
              prev.map((c) => (c.id === id ? { ...c, alpha } : c)),
            )
          }
          onChangeMode={(id, m) =>
            setChannels((prev) =>
              prev.map((c) => (c.id === id ? { ...c, mode: m } : c)),
            )
          }
          onChangeBand={(id, layerStart, layerEnd) =>
            setChannels((prev) =>
              prev.map((c) =>
                c.id === id ? { ...c, layerStart, layerEnd } : c,
              ),
            )
          }
          onChangeCondition={handleChangeCondition}
          onAbliterateSingle={handleAbliterateSingle}
          onBakeWeights={handleBakeWeights}
          onOpenTeachTrait={() => {
            setMintPreview(null);
            setTeachOpen(true);
          }}
        />
      )}

      {mode === 'inside' && (
        <InsideView
          nLayer={nLayer}
          nHead={nHead}
          activeBand={activeBand}
          tracedTokens={tracedTokens}
          selectedTokenIndex={selectedTokenIndex}
          selectedLayer={selectedLayer}
          telemetry={latestTelemetry}
          bypassedLayers={bypassedLayers}
          layerLoop={layerLoop}
          mutedHeads={mutedHeads}
          mutatedWeightPct={mutatedWeightPct}
          isTracing={isTracingToken}
          onSelectToken={setSelectedTokenIndex}
          onSelectLayer={setSelectedLayer}
          onSetLayerMode={handleSetLayerMode}
          onToggleMuteHead={handleToggleMuteHead}
          onResetAll={handleResetInside}
        />
      )}

      {mode === 'lab' && (
        <div className="workspace-body">
          <LabDesktopIndex activeTool={labTool} onSelectTool={setLabTool} />

          {labTool === 'neurons' && (
            <LabNeuronsView
              isReady={isModelReady}
              isBusy={isAutopsyBusy}
              activeTool={labTool}
              onSelectTool={setLabTool}
              query={neuronQuery}
              neurons={discoveredNeurons}
              neuronScales={neuronScales}
              getNeuronWordScores={getNeuronWordScores}
              onSearch={handleSearchNeurons}
              onScaleNeuron={handleScaleNeuron}
              onMountNeuron={handleMountNeuron}
            />
          )}

          {labTool === 'weight-axes' && (
            <LabWeightAxesView
              isReady={isModelReady}
              isBusy={isAutopsyBusy}
              nLayer={nLayer}
              activeTool={labTool}
              onSelectTool={setLabTool}
              svdLayer={svdLayer}
              axes={discoveredAxes}
              onExtractAxes={handleExtractSVDAxes}
              onMountAxis={handleMountSVDAxis}
            />
          )}

          {labTool === 'word-math' && (
            <LabWordMathView
              isReady={isModelReady}
              isBusy={isAutopsyBusy}
              activeTool={labTool}
              onSelectTool={setLabTool}
              neighbors={embeddingNeighbors}
              onProbe={handleProbeEmbeddings}
            />
          )}

          {labTool === 'transplant' && (
            <LabTransplantView
              isReady={isModelReady}
              isBusy={isPatching}
              nLayer={nLayer}
              activeTool={labTool}
              onSelectTool={setLabTool}
              data={transplantData}
              onRunPatch={handleRunPatch}
            />
          )}

          {labTool === 'compress' && (
            <LabCompressView
              isReady={isModelReady}
              isBusy={isPruning}
              busyLabel={compressBusyLabel}
              progressPct={compressProgressPct}
              activeTool={labTool}
              onSelectTool={setLabTool}
              activeBits={activeBits}
              lastDegrade={lastDegrade}
              lastPrune={lastPrune}
              onDegradeBits={handleDegradeBits}
              onRunWanda={handleRunWanda}
              onRestoreWeights={handleRestoreWeights}
            />
          )}

          {labTool === 'blend' && (
            <LabBlendView
              isReady={isModelReady}
              activeTool={labTool}
              onSelectTool={setLabTool}
              channels={channels}
              loraHistory={loraHistory}
              onBlendChannels={handleBlendChannels}
              onApplyXYLive={handleApplyXYLive}
              onMergeLoRAs={handleMergeLoRAs}
            />
          )}

          {labTool === 'features' && (
            <LabFeaturesView
              isReady={isModelReady}
              nLayer={nLayer}
              activeTool={labTool}
              onSelectTool={setLabTool}
              saeStatus={saeStatus}
              features={saeFeatures}
              clamps={saeClamps}
              onLoadFile={handleLoadSAEFile}
              onLoadSynthetic={handleLoadSyntheticSAE}
              onInspect={handleInspectSAE}
              onChangeClamp={handleChangeSAEClamp}
            />
          )}

          {labTool === 'sampling' && (
            <LabSamplingView
              isReady={isModelReady}
              isGenerating={isGenerating}
              activeTool={labTool}
              onSelectTool={setLabTool}
              sampler={sampler}
              banWords={banWords}
              magnetWords={magnetWords}
              entropyHistory={entropyHistory}
              onChangeSampler={setSampler}
              onChangeBanWords={setBanWords}
              onChangeMagnetWords={setMagnetWords}
              onGenerate={handleSamplingGenerate}
              onStop={() => genAbortRef.current?.abort()}
            />
          )}

          {labTool === 'dataset' && (
            <LabDatasetView
              isReady={isModelReady}
              isBusy={isDatasetBusy}
              progressPct={datasetProgressPct}
              activeTool={labTool}
              onSelectTool={setLabTool}
              datasetName={datasetName}
              pairs={datasetPairs}
              rowSurprises={rowSurprises}
              evalReport={evalReport}
              onUploadFile={handleUploadDatasetFile}
              onPasteText={handlePasteDatasetText}
              onRunEval={handleRunDatasetEval}
              onUseForFineTune={() => {
                setFineTunePairs(datasetPairs);
                setLabTool('fine-tune');
              }}
            />
          )}

          {labTool === 'fine-tune' && (
            <LabFineTuneView
              isReady={isModelReady}
              isTraining={isTrainingLoRA}
              activeTool={labTool}
              onSelectTool={setLabTool}
              pairs={fineTunePairs}
              stepsHistory={loraSteps}
              adapter={loraAdapter}
              isFused={loraFused}
              onUpdatePairs={setFineTunePairs}
              onImportPairsFile={handleImportFineTuneFile}
              onTrain={handleTrainLoRA}
              onFuse={handleFuseLoRA}
              onDownloadSafetensors={handleDownloadSafetensors}
            />
          )}
        </div>
      )}

      {mode === 'guide' && (
        <GuideView
          initialTopicId={guideTopicId}
          onJumpToTool={(targetMode, targetLabTool) => {
            if (targetLabTool) setLabTool(targetLabTool);
            setMode(targetMode);
          }}
        />
      )}

      <ModelPickerModal
        open={modelPickerOpen}
        canClose={isModelReady}
        webgpuAvailable={webgpuAvailable}
        engineState={engineState}
        selectedPresetId={selectedPreset.id}
        customModels={customModels}
        cachedKeys={cachedKeys}
        onSelectPreset={handleLoadPreset}
        onRemoveCustomModel={(id) => {
          const removed = customModels.find((m) => m.id === id);
          setCustomModels(removeSavedCustomModel(id));
          if (removed && removed.id !== activeModelId) {
            void deleteCachedModel(removed.filename).then(() => {
              setCachedKeys((prev) => {
                const next = new Set(prev);
                next.delete(removed.filename);
                return next;
              });
            });
          }
        }}
        onLoadLocalFile={handleLoadLocalFile}
        onCancelLoad={() => loadAbortRef.current?.abort()}
        onClose={() => setModelPickerOpen(false)}
      />

      <SettingsDrawer
        open={settingsOpen}
        sampler={sampler}
        maxTokens={maxTokens}
        normPreserve={normPreserve}
        ropeScale={ropeScale}
        noiseSigma={noiseSigma}
        supportsThinking={supportsThinking}
        enableThinking={enableThinking}
        onChangeSampler={setSampler}
        onChangeMaxTokens={setMaxTokens}
        onToggleNormPreserve={() => setNormPreserve((v) => !v)}
        onChangeRopeScale={setRopeScale}
        onChangeNoiseSigma={setNoiseSigma}
        onToggleThinking={() => setEnableThinking((v) => !v)}
        onClose={() => setSettingsOpen(false)}
      />

      <ExportDrawer
        open={exportOpen}
        config={config}
        modelFileName={modelFileName}
        hasActiveMix={channels.length > 0}
        loraAdapter={loraAdapter}
        snapshots={snapshots}
        lastAutoSavedAt={lastAutoSavedAt}
        onClose={() => setExportOpen(false)}
        onSaveSnapshot={handleSaveSnapshot}
        onLoadSnapshot={handleLoadSnapshotById}
        onDeleteSnapshot={handleDeleteSnapshotById}
        onDownloadWorkspace={handleDownloadWorkspace}
        onImportWorkspace={handleImportWorkspace}
        onDownloadGGUF={handleDownloadGGUF}
        onDownloadSafetensors={handleDownloadSafetensors}
        onCopyShareLink={handleCopyShareLink}
        onImportControlVector={handleImportControlVector}
      />

      <TeachDialModal
        open={teachOpen}
        isExtracting={isMinting}
        progress={mintProgress}
        previewChannel={mintPreview}
        onClose={() => setTeachOpen(false)}
        onExtract={handleExtractCustomTrait}
        onMount={(ch) => {
          setChannels((prev) => [ch, ...prev]);
          setTeachOpen(false);
          pushToast(`Mounted "${ch.label}" dial`);
        }}
      />

      <ActivityOverlay
        job={activeJob}
        toasts={toasts}
        onDismissToast={dismissToast}
      />
      </div>
    </GuideOpenerProvider>
  );
}
