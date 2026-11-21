import {
  AlertTriangle,
  ArrowLeft,
  Bookmark,
  Check,
  Copy,
  Download,
  FolderOpen,
  Link2,
  Loader2,
  Search,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { WorkspaceSnapshotSummary } from '../engine/cache.ts';
import {
  classifyGGUFQuant,
  hfFileToPreset,
  type HFRepoInspection,
  type HFSearchHit,
  inspectHuggingFaceRepo,
  MODEL_PRESETS,
  parseHuggingFaceInput,
  searchHuggingFaceGGUF,
} from '../engine/catalog.ts';
import { SUPPORTED_ARCHITECTURES } from '../engine/gguf.ts';
import type {
  ContrastPair,
  EngineState,
  ExtractionMethod,
  LoRAAdapter,
  ModelConfig,
  ModelPreset,
  SamplerConfig,
  SteeringChannel,
} from '../engine/types.ts';
import { InfoTip } from './InfoTip.tsx';

/* ============================================================
   SETTINGS DRAWER (Temp / Top-P / Top-K / Norm preserve)
   ============================================================ */
export function SettingsDrawer({
  open,
  sampler,
  maxTokens,
  normPreserve,
  ropeScale,
  noiseSigma,
  supportsThinking,
  enableThinking,
  onChangeSampler,
  onChangeMaxTokens,
  onToggleNormPreserve,
  onChangeRopeScale,
  onChangeNoiseSigma,
  onToggleThinking,
  onClose,
}: {
  open: boolean;
  sampler: SamplerConfig;
  maxTokens: number;
  normPreserve: boolean;
  ropeScale: number;
  noiseSigma: number;
  supportsThinking: boolean;
  enableThinking: boolean;
  onChangeSampler: (next: SamplerConfig) => void;
  onChangeMaxTokens: (n: number) => void;
  onToggleNormPreserve: () => void;
  onChangeRopeScale: (v: number) => void;
  onChangeNoiseSigma: (v: number) => void;
  onToggleThinking: () => void;
  onClose: () => void;
}) {
  const [customMaxStr, setCustomMaxStr] = useState(String(maxTokens));

  useEffect(() => {
    setCustomMaxStr(String(maxTokens));
  }, [maxTokens]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const temp = sampler.temperature ?? 0.7;
  const topP = sampler.topP ?? 0.9;
  const topK = sampler.topK ?? 40;

  const commitCustomMaxTokens = (raw: string) => {
    const parsed = Number.parseInt(raw, 10);
    if (!Number.isFinite(parsed)) {
      setCustomMaxStr(String(maxTokens));
      return;
    }
    const clamped = Math.max(8, Math.min(1024, parsed));
    onChangeMaxTokens(clamped);
    setCustomMaxStr(String(clamped));
  };

  return (
    <div
      className="drawer-scrim"
      role="dialog"
      aria-modal="true"
      aria-label="Settings"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="drawer-panel">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <span style={{ fontSize: 15, fontWeight: 500 }}>Settings</span>
          <button
            type="button"
            className="topbar-icon-btn"
            onClick={onClose}
            aria-label="Close"
          >
            <X size={16} />
          </button>
        </div>

        <div className="hairline-divider" />

        <div className="v3-slider-row">
          <div className="v3-slider-head">
            <span className="v3-slider-label label-with-tip">
              <span>Temperature</span>
              <InfoTip topic="temperature" />
            </span>
            <span className="v3-slider-val">{temp.toFixed(2)}</span>
          </div>
          <div className="v3-slider-track">
            <div className="v3-slider-rail" />
            <div
              className="v3-slider-fill"
              style={{ left: 0, width: `${(temp / 2) * 100}%` }}
            />
            <div
              className="v3-slider-thumb"
              style={{ left: `${(temp / 2) * 100}%` }}
            />
            <input
              type="range"
              className="v3-range-native"
              min={0}
              max={2}
              step={0.05}
              value={temp}
              onChange={(e) =>
                onChangeSampler({
                  ...sampler,
                  temperature: Number(e.target.value),
                })
              }
            />
          </div>
        </div>

        <div className="v3-slider-row">
          <div className="v3-slider-head">
            <span className="v3-slider-label label-with-tip">
              <span>Top-P</span>
              <InfoTip topic="top-p" />
            </span>
            <span className="v3-slider-val">{topP.toFixed(2)}</span>
          </div>
          <div className="v3-slider-track">
            <div className="v3-slider-rail" />
            <div
              className="v3-slider-fill"
              style={{ left: 0, width: `${topP * 100}%` }}
            />
            <div
              className="v3-slider-thumb"
              style={{ left: `${topP * 100}%` }}
            />
            <input
              type="range"
              className="v3-range-native"
              min={0.1}
              max={1}
              step={0.05}
              value={topP}
              onChange={(e) =>
                onChangeSampler({ ...sampler, topP: Number(e.target.value) })
              }
            />
          </div>
        </div>

        <div className="v3-slider-row">
          <div className="v3-slider-head">
            <span className="v3-slider-label label-with-tip">
              <span>Top-K</span>
              <InfoTip topic="top-k" />
            </span>
            <span className="v3-slider-val">{topK}</span>
          </div>
          <div className="v3-slider-track">
            <div className="v3-slider-rail" />
            <div
              className="v3-slider-fill"
              style={{ left: 0, width: `${(topK / 100) * 100}%` }}
            />
            <div
              className="v3-slider-thumb"
              style={{ left: `${(topK / 100) * 100}%` }}
            />
            <input
              type="range"
              className="v3-range-native"
              min={0}
              max={100}
              step={5}
              value={topK}
              onChange={(e) =>
                onChangeSampler({ ...sampler, topK: Number(e.target.value) })
              }
            />
          </div>
        </div>

        <div className="v3-slider-row">
          <div className="v3-slider-head">
            <span className="v3-slider-label label-with-tip">
              <span>Max tokens</span>
              <InfoTip topic="max-tokens" />
            </span>
            <span className="v3-slider-val">{maxTokens}</span>
          </div>
          <div className="max-tokens-controls">
            <div className="seg-pill">
              {[48, 72, 128, 256].map((n) => (
                <button
                  key={n}
                  type="button"
                  className={`seg-pill-btn${maxTokens === n ? ' active' : ''}`}
                  onClick={() => onChangeMaxTokens(n)}
                >
                  {n}
                </button>
              ))}
            </div>
            <div className="v3-input-box max-tokens-custom">
              <input
                type="number"
                min={8}
                max={1024}
                step={8}
                value={customMaxStr}
                aria-label="Custom max tokens"
                title="Custom max tokens (8–1024)"
                onChange={(e) => {
                  const val = e.target.value;
                  setCustomMaxStr(val);
                  const n = Number.parseInt(val, 10);
                  if (Number.isFinite(n) && n >= 8 && n <= 1024) {
                    onChangeMaxTokens(n);
                  }
                }}
                onBlur={(e) => commitCustomMaxTokens(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    commitCustomMaxTokens(customMaxStr);
                  }
                }}
              />
            </div>
          </div>
        </div>

        <div className="hairline-divider" />

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
            <span
              style={{
                fontSize: 13,
                color: 'var(--text-primary)',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
              }}
            >
              <span>Preserve residual norm</span>
              <InfoTip topic="norm-preserve" />
            </span>
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Keeps layer L2 magnitude stable when steering
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={normPreserve}
            className={`v3-toggle${normPreserve ? ' on' : ''}`}
            onClick={onToggleNormPreserve}
          >
            <span className="v3-toggle-thumb" />
          </button>
        </div>

        {supportsThinking && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              <span
                className="label-with-tip"
                style={{ fontSize: 13, color: 'var(--text-primary)' }}
              >
                <span>Thinking trace</span>
                <InfoTip topic="think-mode" />
              </span>
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                Show &lt;think&gt; scratchpad before answering
              </span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={enableThinking}
              className={`v3-toggle${enableThinking ? ' on' : ''}`}
              onClick={onToggleThinking}
            >
              <span className="v3-toggle-thumb" />
            </button>
          </div>
        )}

        <div className="hairline-divider" />

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <span
            style={{
              fontSize: 12,
              fontFamily: 'var(--font-mono)',
              color: 'var(--text-muted)',
            }}
          >
            Physics
          </span>
          {(Math.abs(ropeScale - 1) > 0.02 || noiseSigma > 0.005) && (
            <button
              type="button"
              className="hf-back-btn"
              onClick={() => {
                onChangeRopeScale(1.0);
                onChangeNoiseSigma(0);
              }}
            >
              Reset
            </button>
          )}
        </div>

        <div className="v3-slider-row">
          <div className="v3-slider-head">
            <span className="v3-slider-label label-with-tip">
              <span>RoPE time-warp</span>
              <InfoTip topic="rope-time-warp" />
            </span>
            <span className="v3-slider-val">{ropeScale.toFixed(2)}×</span>
          </div>
          <div className="v3-slider-track">
            <div className="v3-slider-rail" />
            <div
              className="v3-slider-fill"
              style={{
                left: 0,
                width: `${((ropeScale - 0.25) / 3.75) * 100}%`,
              }}
            />
            <div
              className="v3-slider-thumb"
              style={{
                left: `${((ropeScale - 0.25) / 3.75) * 100}%`,
              }}
            />
            <input
              type="range"
              className="v3-range-native"
              min={0.25}
              max={4.0}
              step={0.05}
              value={ropeScale}
              onChange={(e) => onChangeRopeScale(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="v3-slider-row">
          <div className="v3-slider-head">
            <span className="v3-slider-label label-with-tip">
              <span>Thought fever</span>
              <InfoTip topic="thought-fever" />
            </span>
            <span className="v3-slider-val">{noiseSigma.toFixed(2)}</span>
          </div>
          <div className="v3-slider-track">
            <div className="v3-slider-rail" />
            <div
              className="v3-slider-fill red"
              style={{ left: 0, width: `${(noiseSigma / 0.6) * 100}%` }}
            />
            <div
              className="v3-slider-thumb"
              style={{ left: `${(noiseSigma / 0.6) * 100}%` }}
            />
            <input
              type="range"
              className="v3-range-native"
              min={0}
              max={0.6}
              step={0.02}
              value={noiseSigma}
              onChange={(e) => onChangeNoiseSigma(Number(e.target.value))}
            />
          </div>
        </div>
      </div>
    </div>
  );
}

/* ============================================================
   SAVE & EXPORT DRAWER (Snapshots + .myml.json + GGUF + LoRA + Link)
   ============================================================ */
export function ExportDrawer({
  open,
  config,
  modelFileName,
  hasActiveMix,
  loraAdapter,
  snapshots,
  lastAutoSavedAt,
  onClose,
  onSaveSnapshot,
  onLoadSnapshot,
  onDeleteSnapshot,
  onDownloadWorkspace,
  onImportWorkspace,
  onDownloadGGUF,
  onDownloadSafetensors,
  onCopyShareLink,
  onImportControlVector,
}: {
  open: boolean;
  config: ModelConfig | null;
  modelFileName: string;
  hasActiveMix: boolean;
  loraAdapter: LoRAAdapter | null;
  snapshots: WorkspaceSnapshotSummary[];
  lastAutoSavedAt: number | null;
  onClose: () => void;
  onSaveSnapshot: (name: string) => void;
  onLoadSnapshot: (id: string) => void;
  onDeleteSnapshot: (id: string) => void;
  onDownloadWorkspace: () => void;
  onImportWorkspace: (file: File) => void;
  onDownloadGGUF: () => void;
  onDownloadSafetensors: () => void;
  onCopyShareLink: () => boolean;
  onImportControlVector: (file: File) => void;
}) {
  const [copiedCli, setCopiedCli] = useState(false);
  const [copiedLink, setCopiedLink] = useState(false);
  const [snapName, setSnapName] = useState('');
  const importRef = useRef<HTMLInputElement>(null);
  const wsImportRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open || !config) return null;

  const cvKB = Math.round((config.nLayer * config.nEmbd * 4) / 1024);
  const cli = `llama-cli -m ${modelFileName} --control-vector myml-mix.gguf`;
  const autoSaveText = lastAutoSavedAt
    ? `Auto-saved ${new Date(lastAutoSavedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`
    : 'Auto-saves locally';

  return (
    <div
      className="drawer-scrim"
      role="dialog"
      aria-modal="true"
      aria-label="Save and export"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="drawer-panel">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <span
            style={{
              fontSize: 15,
              fontWeight: 500,
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
            }}
          >
            <span>Save &amp; Export</span>
            <InfoTip topic="save-export" />
          </span>
          <button
            type="button"
            className="topbar-icon-btn"
            onClick={onClose}
            aria-label="Close"
          >
            <X size={16} />
          </button>
        </div>

        <div className="hairline-divider" />

        {/* Workspace snapshots + .myml.json persistence */}
        <div className="lab-card-surface">
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
            }}
          >
            <span
              className="label-with-tip"
              style={{ fontSize: 13, fontWeight: 500 }}
            >
              <span>Workspace snapshots</span>
              <InfoTip topic="workspace-snapshots" />
            </span>
            <span className="lab-stage-meta">{autoSaveText}</span>
          </div>

          <form
            style={{ display: 'flex', gap: 8 }}
            onSubmit={(e) => {
              e.preventDefault();
              const label =
                snapName.trim() ||
                `Snapshot ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
              onSaveSnapshot(label);
              setSnapName('');
            }}
          >
            <div className="v3-input-box" style={{ flex: 1, height: 34 }}>
              <input
                value={snapName}
                onChange={(e) => setSnapName(e.target.value)}
                placeholder="Name this setup…"
                aria-label="Snapshot name"
              />
            </div>
            <button
              type="submit"
              className="chip-outline-28"
              style={{ height: 34, padding: '0 12px' }}
            >
              <Bookmark size={12} />
              <span>Save</span>
            </button>
          </form>

          {snapshots.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {snapshots.slice(0, 6).map((s) => (
                <div key={s.id} className="snapshot-row">
                  <div className="snapshot-row-meta">
                    <span className="snapshot-row-name">{s.name}</span>
                    <span className="snapshot-row-sub">
                      {s.dialCount} dials · {s.activeBits}b
                      {s.hasLoRA ? ' · LoRA' : ''}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="chip-outline-28"
                    onClick={() => onLoadSnapshot(s.id)}
                  >
                    <FolderOpen size={12} />
                    <span>Load</span>
                  </button>
                  <button
                    type="button"
                    className="activity-toast-close"
                    aria-label={`Delete ${s.name}`}
                    onClick={() => onDeleteSnapshot(s.id)}
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ))}
            </div>
          )}

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="chip-outline-28"
              onClick={onDownloadWorkspace}
            >
              <Download size={12} />
              <span>Download .myml.json</span>
            </button>
            <input
              ref={wsImportRef}
              type="file"
              accept=".json,.myml.json"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onImportWorkspace(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              className="chip-outline-28"
              onClick={() => wsImportRef.current?.click()}
            >
              <Upload size={12} />
              <span>Load .myml.json</span>
            </button>
          </div>
        </div>

        <div className="lab-card-surface">
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, fontWeight: 500 }}
            >
              <span>Control vector (.gguf)</span>
              <InfoTip topic="control-vector-gguf" />
            </span>
            <span className="lab-stage-meta">{cvKB} KB · F32</span>
          </div>
          <pre className="code-well" style={{ margin: 0 }}>
            {cli}
          </pre>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="chip-outline-28"
              onClick={() => {
                navigator.clipboard?.writeText(cli);
                setCopiedCli(true);
                setTimeout(() => setCopiedCli(false), 1600);
              }}
            >
              {copiedCli ? <Check size={12} /> : <Copy size={12} />}
              <span>{copiedCli ? 'Copied' : 'Copy CLI'}</span>
            </button>
            <input
              ref={importRef}
              type="file"
              accept=".gguf"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onImportControlVector(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              className="chip-outline-28"
              onClick={() => importRef.current?.click()}
            >
              <Upload size={12} />
              <span>Import .gguf</span>
            </button>
          </div>
          <button
            type="button"
            className="primary-red-pill"
            disabled={!hasActiveMix}
            onClick={onDownloadGGUF}
          >
            <Download size={15} />
            <span>Download myml-mix.gguf</span>
          </button>
        </div>

        <div className="lab-card-surface">
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, fontWeight: 500 }}
            >
              <span>LoRA adapter (.safetensors)</span>
              <InfoTip topic="lora-safetensors" />
            </span>
            <span className="lab-stage-meta">
              {loraAdapter ? `Rank ${loraAdapter.rank}` : 'Not trained'}
            </span>
          </div>
          <button
            type="button"
            className="outline-pill-44"
            disabled={!loraAdapter}
            onClick={onDownloadSafetensors}
          >
            <Download size={15} />
            <span>Download .safetensors</span>
          </button>
        </div>

        <div className="lab-card-surface">
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, fontWeight: 500 }}
            >
              <span>Shareable dial link</span>
              <InfoTip topic="share-dial-link" />
            </span>
            <span className="lab-stage-meta">int8 hash</span>
          </div>
          <button
            type="button"
            className="outline-pill-44"
            disabled={!hasActiveMix}
            onClick={() => {
              if (onCopyShareLink()) {
                setCopiedLink(true);
                setTimeout(() => setCopiedLink(false), 1600);
              }
            }}
          >
            {copiedLink ? <Check size={15} /> : <Link2 size={15} />}
            <span>{copiedLink ? 'Link copied' : 'Copy mix link'}</span>
          </button>
        </div>
      </div>
    </div>
  );
}

/* ============================================================
   MODEL PICKER MODAL (Recent presets + Hugging Face loader + Local .gguf)
   ============================================================ */
function formatSizeLabel(sizeMB: number): string {
  if (sizeMB <= 0) return 'GGUF';
  if (sizeMB >= 1024) return `${(sizeMB / 1024).toFixed(2)} GB`;
  return `${sizeMB} MB`;
}

export function ModelPickerModal({
  open,
  canClose,
  webgpuAvailable,
  engineState,
  selectedPresetId,
  customModels,
  cachedKeys,
  onSelectPreset,
  onRemoveCustomModel,
  onLoadLocalFile,
  onCancelLoad,
  onClose,
}: {
  open: boolean;
  canClose: boolean;
  webgpuAvailable: boolean;
  engineState: EngineState;
  selectedPresetId: string;
  customModels: ModelPreset[];
  cachedKeys: Set<string>;
  onSelectPreset: (preset: ModelPreset) => void;
  onRemoveCustomModel: (id: string) => void;
  onLoadLocalFile: (file: File) => void;
  onCancelLoad: () => void;
  onClose: () => void;
}) {
  const fileRef = useRef<HTMLInputElement>(null);
  const hfAbortRef = useRef<AbortController | null>(null);

  const [hfQuery, setHfQuery] = useState('');
  const [hfBusy, setHfBusy] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);
  const [hfRepo, setHfRepo] = useState<HFRepoInspection | null>(null);
  const [hfHits, setHfHits] = useState<HFSearchHit[]>([]);

  useEffect(() => {
    if (!open || !canClose) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, canClose, onClose]);

  useEffect(() => {
    return () => hfAbortRef.current?.abort();
  }, []);

  if (!open) return null;

  const isBusy =
    engineState.status === 'downloading' ||
    engineState.status === 'loading' ||
    engineState.status === 'extracting';
  const pct =
    engineState.progress && engineState.progress.total > 0
      ? Math.min(
          100,
          Math.round(
            (engineState.progress.loaded / engineState.progress.total) * 100,
          ),
        )
      : 0;

  const openRepo = async (repo: string) => {
    hfAbortRef.current?.abort();
    const abort = new AbortController();
    hfAbortRef.current = abort;
    setHfBusy(true);
    setHfError(null);
    setHfRepo(null);
    try {
      const inspected = await inspectHuggingFaceRepo(repo, abort.signal);
      if (abort.signal.aborted) return;
      if (inspected.files.length === 0) {
        setHfError(`No .gguf files found in ${repo}`);
      } else {
        setHfRepo(inspected);
      }
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') {
        setHfError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (!abort.signal.aborted) setHfBusy(false);
    }
  };

  const handleHFSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parseHuggingFaceInput(hfQuery);
    if (parsed.kind === 'search' && !parsed.query) return;

    if (parsed.kind === 'direct-url') {
      const cls = classifyGGUFQuant(parsed.filename);
      if (!cls.supported) {
        setHfError(cls.reason ?? 'Unsupported GGUF quantization');
        return;
      }
      setHfError(null);
      onSelectPreset({
        id: `hf:${parsed.repo ?? 'url'}/${parsed.filename}`.toLowerCase(),
        name: parsed.name,
        family: 'gguf',
        quant: cls.quant,
        sizeMB: 0,
        repo: parsed.repo ?? 'huggingface',
        filename: parsed.filename,
        url: parsed.url,
        description: 'Loaded from direct Hugging Face GGUF URL.',
        defaultContext: 2048,
      });
      return;
    }

    if (parsed.kind === 'repo') {
      setHfHits([]);
      await openRepo(parsed.repo);
      return;
    }

    hfAbortRef.current?.abort();
    const abort = new AbortController();
    hfAbortRef.current = abort;
    setHfBusy(true);
    setHfError(null);
    setHfRepo(null);
    try {
      const hits = await searchHuggingFaceGGUF(parsed.query, abort.signal);
      if (abort.signal.aborted) return;
      setHfHits(hits);
      if (hits.length === 0) {
        setHfError(`No GGUF repos matched "${parsed.query}"`);
      }
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') {
        setHfError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (!abort.signal.aborted) setHfBusy(false);
    }
  };

  const clearHFResults = () => {
    hfAbortRef.current?.abort();
    setHfRepo(null);
    setHfHits([]);
    setHfError(null);
    setHfBusy(false);
  };

  const showingHFBrowser = hfRepo !== null || hfHits.length > 0;

  return (
    <div
      className="modal-scrim"
      role="dialog"
      aria-modal="true"
      aria-label="Choose model"
      onClick={(e) => {
        if (canClose && e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-panel model-picker">
        <div className="model-picker-head">
          <span className="model-picker-title">
            {!webgpuAvailable && (
              <AlertTriangle size={16} color="var(--accent-red)" />
            )}
            {!webgpuAvailable
              ? 'WebGPU unavailable'
              : isBusy
                ? (engineState.modelName ?? 'Loading model')
                : 'Choose a model'}
            {webgpuAvailable && !isBusy && <InfoTip topic="quantization-hf" />}
          </span>
          {canClose && !isBusy && (
            <button
              type="button"
              className="topbar-icon-btn"
              onClick={onClose}
              aria-label="Close"
            >
              <X size={16} />
            </button>
          )}
        </div>

        {!webgpuAvailable ? (
          <p className="model-picker-note">
            Open MyML in Chrome 113+, Edge, or Safari 26+ with WebGPU enabled to
            run GGUF models directly in your browser GPU.
          </p>
        ) : (
          <>
            {isBusy && (
              <div className="model-picker-progress">
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{ width: `${Math.max(4, pct)}%` }}
                  />
                </div>
                <div className="model-picker-progress-row">
                  <span>
                    {engineState.progress?.phase ?? 'Preparing GPU buffers'} ·{' '}
                    {pct}%
                  </span>
                  <button
                    type="button"
                    className="chip-outline-28"
                    onClick={onCancelLoad}
                  >
                    Cancel
                  </button>
                </div>
              </div>
            )}

            {engineState.status === 'error' && engineState.error && (
              <div className="model-picker-error">{engineState.error}</div>
            )}

            <form className="hf-loader-form" onSubmit={handleHFSubmit}>
              <div className="v3-input-box hf-loader-input">
                <Search size={14} color="var(--text-muted)" />
                <input
                  value={hfQuery}
                  onChange={(e) => setHfQuery(e.target.value)}
                  placeholder="Hugging Face repo, .gguf URL, or search…"
                  aria-label="Hugging Face repo, GGUF URL, or search"
                  disabled={isBusy}
                />
                {(hfQuery || showingHFBrowser) && (
                  <button
                    type="button"
                    className="hf-clear-btn"
                    onClick={() => {
                      setHfQuery('');
                      clearHFResults();
                    }}
                    aria-label="Clear Hugging Face search"
                  >
                    <X size={13} />
                  </button>
                )}
              </div>
              <button
                type="submit"
                className="chip-outline-28 hf-loader-btn"
                disabled={isBusy || hfBusy || !hfQuery.trim()}
              >
                {hfBusy ? (
                  <Loader2 size={13} className="v3-spin" />
                ) : (
                  <span>Find</span>
                )}
              </button>
            </form>

            {hfError && <div className="model-picker-error">{hfError}</div>}

            {hfRepo ? (
              <div className="hf-results">
                <div className="hf-results-head">
                  <button
                    type="button"
                    className="hf-back-btn"
                    onClick={() => {
                      setHfRepo(null);
                      setHfError(null);
                    }}
                  >
                    <ArrowLeft size={13} />
                    <span>{hfHits.length > 0 ? 'Search results' : 'Presets'}</span>
                  </button>
                  <span className="hf-repo-badge">
                    {hfRepo.repo}
                    {hfRepo.architecture ? ` · ${hfRepo.architecture}` : ''}
                  </span>
                </div>

                {hfRepo.archSupported === false && (
                  <div className="model-picker-error">
                    Architecture <strong>{hfRepo.architecture}</strong> is not
                    supported yet. Supported:{' '}
                    {SUPPORTED_ARCHITECTURES.join(', ')}.
                  </div>
                )}

                <div className="model-list hf-scroll-list" role="listbox">
                  {hfRepo.files.map((file) => {
                    const isCached = cachedKeys.has(file.filename);
                    const largeHint = file.sizeMB >= 2400 ? ' · large' : '';
                    return (
                      <button
                        key={file.path}
                        type="button"
                        role="option"
                        aria-selected={false}
                        disabled={isBusy || !file.supported}
                        className="model-row"
                        onClick={() =>
                          onSelectPreset(
                            hfFileToPreset(
                              hfRepo.repo,
                              file,
                              hfRepo.architecture,
                            ),
                          )
                        }
                      >
                        <span className="model-row-text">
                          <span className="model-row-name">{file.filename}</span>
                          <span className="model-row-meta">
                            {file.supported
                              ? `${file.quant} · ${formatSizeLabel(file.sizeMB)}${largeHint}${isCached ? ' · downloaded' : ''}`
                              : `${file.reason ?? 'Unsupported'} · ${formatSizeLabel(file.sizeMB)}`}
                          </span>
                        </span>
                        {file.supported && (
                          <Download size={14} className="model-row-check" />
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : hfHits.length > 0 ? (
              <div className="hf-results">
                <div className="hf-results-head">
                  <button
                    type="button"
                    className="hf-back-btn"
                    onClick={clearHFResults}
                  >
                    <ArrowLeft size={13} />
                    <span>Presets</span>
                  </button>
                  <span className="hf-repo-badge">
                    Hugging Face GGUF repos
                  </span>
                </div>
                <div className="model-list hf-scroll-list" role="listbox">
                  {hfHits.map((hit) => (
                    <button
                      key={hit.repo}
                      type="button"
                      className="model-row"
                      disabled={isBusy || hfBusy}
                      onClick={() => openRepo(hit.repo)}
                    >
                      <span className="model-row-text">
                        <span className="model-row-name">{hit.repo}</span>
                        <span className="model-row-meta">
                          {hit.downloads.toLocaleString()} downloads
                          {hit.architecture ? ` · ${hit.architecture}` : ''}
                          {hit.archSupported === false ? ' · unsupported' : ''}
                        </span>
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="model-list" role="listbox" aria-label="Models">
                {MODEL_PRESETS.map((preset) => {
                  const isSelected = preset.id === selectedPresetId;
                  const isCached = cachedKeys.has(preset.filename);
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      role="option"
                      aria-selected={isSelected}
                      disabled={isBusy}
                      className={`model-row${isSelected ? ' selected' : ''}`}
                      onClick={() => onSelectPreset(preset)}
                    >
                      <span className="model-row-text">
                        <span className="model-row-name">{preset.name}</span>
                        <span className="model-row-meta">
                          {preset.quant} · {formatSizeLabel(preset.sizeMB)}
                          {isCached ? ' · downloaded' : ''}
                        </span>
                      </span>
                      {isSelected && (
                        <Check size={16} className="model-row-check" />
                      )}
                    </button>
                  );
                })}

                {customModels.length > 0 && (
                  <>
                    <div className="model-section-label">From Hugging Face</div>
                    {customModels.map((preset) => {
                      const isSelected = preset.id === selectedPresetId;
                      const isCached = cachedKeys.has(preset.filename);
                      return (
                        <div key={preset.id} className="model-custom-row">
                          <button
                            type="button"
                            role="option"
                            aria-selected={isSelected}
                            disabled={isBusy}
                            className={`model-row${isSelected ? ' selected' : ''}`}
                            onClick={() => onSelectPreset(preset)}
                          >
                            <span className="model-row-text">
                              <span className="model-row-name">
                                {preset.name}
                              </span>
                              <span className="model-row-meta">
                                {preset.quant}
                                {preset.sizeMB > 0
                                  ? ` · ${formatSizeLabel(preset.sizeMB)}`
                                  : ''}
                                {isCached ? ' · downloaded' : ''}
                              </span>
                            </span>
                            {isSelected && (
                              <Check size={16} className="model-row-check" />
                            )}
                          </button>
                          {!isBusy && (
                            <button
                              type="button"
                              className="model-custom-remove"
                              aria-label={`Remove ${preset.name}`}
                              onClick={() => onRemoveCustomModel(preset.id)}
                            >
                              <Trash2 size={13} />
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </>
                )}

                <input
                  ref={fileRef}
                  type="file"
                  accept=".gguf"
                  hidden
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) onLoadLocalFile(file);
                    e.target.value = '';
                  }}
                />
                <button
                  type="button"
                  className="model-row model-row-file"
                  disabled={isBusy}
                  onClick={() => fileRef.current?.click()}
                >
                  <span className="model-row-text">
                    <span className="model-row-name">Open a .gguf file</span>
                    <span className="model-row-meta">From your computer</span>
                  </span>
                  <Upload size={15} className="model-row-check" />
                </button>
              </div>
            )}

            <p className="model-picker-note">
              Supports dense {SUPPORTED_ARCHITECTURES.join(', ')} GGUFs. Runs on
              your GPU — nothing leaves this device.
            </p>
          </>
        )}
      </div>
    </div>
  );
}

/* ============================================================
   TEACH DIAL MODAL (triggered by '+' in Chat Dials)
   ============================================================ */
const DEFAULT_NEG = [
  'We are thrilled to announce a transformative new milestone for our ecosystem.',
  'Our innovative platform empowers teams to unlock unprecedented synergy.',
  'Please feel free to reach out if you have any further questions.',
  'It is important to consider multiple nuanced perspectives before deciding.',
].join('\n');

const DEFAULT_POS = [
  'We shipped v2 this morning. Builds are 3x faster.',
  'Cut two settings screens nobody touched in six months.',
  'Reply here if anything breaks; I am watching the logs.',
  'Pick the simpler option and ship it before Friday.',
].join('\n');

export function TeachDialModal({
  open,
  isExtracting,
  progress,
  previewChannel,
  onClose,
  onExtract,
  onMount,
}: {
  open: boolean;
  isExtracting: boolean;
  progress: { completed: number; total: number } | null;
  previewChannel: SteeringChannel | null;
  onClose: () => void;
  onExtract: (params: {
    label: string;
    leftLabel: string;
    rightLabel: string;
    method: ExtractionMethod;
    pairs: ContrastPair[];
  }) => void;
  onMount: (channel: SteeringChannel) => void;
}) {
  const [label, setLabel] = useState('Founder voice');
  const [leftLabel, setLeftLabel] = useState('PR release');
  const [rightLabel, setRightLabel] = useState('Founder note');
  const [method, setMethod] = useState<ExtractionMethod>('diff-mean');
  const [negText, setNegText] = useState(DEFAULT_NEG);
  const [posText, setPosText] = useState(DEFAULT_POS);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const negLines = negText
    .split('\n')
    .map((s) => s.trim())
    .filter(Boolean);
  const posLines = posText
    .split('\n')
    .map((s) => s.trim())
    .filter(Boolean);
  const pairCount = Math.min(negLines.length, posLines.length);

  return (
    <div
      className="modal-scrim"
      role="dialog"
      aria-modal="true"
      aria-label="Add dial"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-panel wide">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <span
            className="label-with-tip"
            style={{ fontSize: 15, fontWeight: 500 }}
          >
            <span>Add dial</span>
            <InfoTip topic="dial-extraction" />
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div className="seg-pill" style={{ width: 170 }}>
              <button
                type="button"
                className={`seg-pill-btn${method === 'diff-mean' ? ' active' : ''}`}
                onClick={() => setMethod('diff-mean')}
              >
                Diff-mean
              </button>
              <button
                type="button"
                className={`seg-pill-btn${method === 'pca' ? ' active' : ''}`}
                onClick={() => setMethod('pca')}
              >
                PCA-1
              </button>
            </div>
            <button
              type="button"
              className="topbar-icon-btn"
              onClick={onClose}
              aria-label="Close"
            >
              <X size={16} />
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 10 }}>
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>Name</span>
            <div className="v3-input-box">
              <input value={label} onChange={(e) => setLabel(e.target.value)} />
            </div>
          </div>
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Less (−)
            </span>
            <div className="v3-input-box">
              <input
                value={leftLabel}
                onChange={(e) => setLeftLabel(e.target.value)}
              />
            </div>
          </div>
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              More (+)
            </span>
            <div className="v3-input-box">
              <input
                value={rightLabel}
                onChange={(e) => setRightLabel(e.target.value)}
              />
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 10 }}>
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Less like this ({negLines.length})
            </span>
            <textarea
              className="v3-textarea"
              value={negText}
              onChange={(e) => setNegText(e.target.value)}
            />
          </div>
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
              More like this ({posLines.length})
            </span>
            <textarea
              className="v3-textarea"
              value={posText}
              onChange={(e) => setPosText(e.target.value)}
            />
          </div>
        </div>

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
          }}
        >
          <span className="lab-stage-meta">
            {isExtracting && progress
              ? `Extracting ${Math.round((progress.completed / Math.max(1, progress.total)) * 100)}%`
              : previewChannel
                ? `Ready · Layers ${previewChannel.layerStart}–${previewChannel.layerEnd}`
                : `${pairCount} pairs`}
          </span>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className="pill-btn-36-outline"
              disabled={isExtracting || pairCount < 2}
              onClick={() => {
                const pairs: ContrastPair[] = Array.from(
                  { length: pairCount },
                  (_, i) => ({
                    negative: negLines[i],
                    positive: posLines[i],
                  }),
                );
                onExtract({
                  label: label.trim() || 'Custom dial',
                  leftLabel: leftLabel.trim() || 'Less',
                  rightLabel: rightLabel.trim() || 'More',
                  method,
                  pairs,
                });
              }}
            >
              {isExtracting ? 'Extracting…' : 'Extract'}
            </button>
            {previewChannel && (
              <button
                type="button"
                className="pill-btn-36-elevated"
                style={{ background: 'var(--accent-red)' }}
                onClick={() => onMount({ ...previewChannel, alpha: 1.0 })}
              >
                Add dial
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
