import {
  AlertTriangle,
  ArrowLeft,
  BookOpen,
  Cpu,
  Download,
  FlaskConical,
  Loader2,
  ScanEye,
  Search,
  SlidersHorizontal,
  Upload,
  X,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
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
import type { EngineState, ModelPreset } from '../engine/types.ts';
import { InfoTip } from './InfoTip.tsx';

function formatSizeLabel(sizeMB: number): string {
  if (sizeMB <= 0) return 'GGUF';
  if (sizeMB >= 1024) return `${(sizeMB / 1024).toFixed(2)} GB`;
  return `${sizeMB} MB`;
}

function formatMB(bytes: number): string {
  const mb = Math.round(bytes / (1024 * 1024));
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb} MB`;
}

const PROGRESS_DOT_COUNT = 24;

// 16-column certainty curve matching v3 Onboarding — Desktop board (n39s)
const CERTAINTY_COLS = [1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4];

export function OnboardingView({
  webgpuAvailable,
  engineState,
  cachedKeys,
  onLoadPreset,
  onLoadLocalFile,
  onCancelLoad,
  onResetError,
  onOpenLearn,
}: {
  webgpuAvailable: boolean;
  engineState: EngineState;
  cachedKeys: Set<string>;
  onLoadPreset: (preset: ModelPreset) => void;
  onLoadLocalFile: (file: File) => void;
  onCancelLoad: () => void;
  onResetError: () => void;
  onOpenLearn: () => void;
}) {
  const fileRef = useRef<HTMLInputElement>(null);
  const hfAbortRef = useRef<AbortController | null>(null);

  const [pickedPreset, setPickedPreset] = useState<ModelPreset>(
    MODEL_PRESETS[0],
  );
  const [lastAttemptedPreset, setLastAttemptedPreset] = useState<ModelPreset>(
    MODEL_PRESETS[0],
  );

  // Inline Hugging Face browser state
  const [hfQuery, setHfQuery] = useState('');
  const [hfBusy, setHfBusy] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);
  const [hfRepo, setHfRepo] = useState<HFRepoInspection | null>(null);
  const [hfHits, setHfHits] = useState<HFSearchHit[]>([]);

  useEffect(() => {
    return () => hfAbortRef.current?.abort();
  }, []);

  const isBusy =
    engineState.status === 'downloading' ||
    engineState.status === 'loading' ||
    engineState.status === 'extracting';
  const isError = engineState.status === 'error' && Boolean(engineState.error);

  const loaded = engineState.progress?.loaded ?? 0;
  const total = engineState.progress?.total ?? 0;
  const pct =
    total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0;
  const litDots = Math.max(
    1,
    Math.min(
      PROGRESS_DOT_COUNT,
      Math.round((pct / 100) * PROGRESS_DOT_COUNT),
    ),
  );

  const phaseIndex =
    engineState.status === 'downloading'
      ? 0
      : engineState.status === 'loading'
        ? 1
        : engineState.status === 'extracting'
          ? 2
          : -1;

  const progressSublabel =
    engineState.status === 'downloading' && total > 0
      ? `${formatMB(loaded)} of ${formatMB(total)}`
      : engineState.status === 'loading' && total > 0
        ? `Layer ${loaded} of ${total}`
        : engineState.status === 'extracting' && total > 0
          ? `Dial ${loaded} of ${total}`
          : '';

  const startLoad = (preset: ModelPreset) => {
    setPickedPreset(preset);
    setLastAttemptedPreset(preset);
    onLoadPreset(preset);
  };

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
      startLoad({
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
  const pickedIsCached = cachedKeys.has(pickedPreset.filename);
  const ctaLabel = pickedIsCached
    ? `Open ${pickedPreset.name}`
    : `Load ${pickedPreset.name}`;

  const renderPickerCard = () => {
    if (!webgpuAvailable) {
      return (
        <div className="onb-card onb-state-card">
          <div className="onb-state-head">
            <AlertTriangle size={16} color="var(--accent-red)" strokeWidth={1.5} />
            <span className="onb-state-title">
              WebGPU unavailable in this browser
            </span>
          </div>
          <p className="onb-state-desc">
            Open MyML in Chrome 113+, Edge, or Safari 26+ with hardware
            acceleration enabled to run GGUF models on your GPU.
          </p>
          <div className="onb-state-actions">
            <button
              type="button"
              className="pill-btn-36-outline"
              onClick={onOpenLearn}
              data-umami-event="cta"
              data-umami-event-label="open_learn"
            >
              <BookOpen size={14} strokeWidth={1.5} />
              <span>Browse Learn guide</span>
            </button>
          </div>
        </div>
      );
    }

    if (isBusy) {
      const phases = [
        'Download and cache in browser',
        'Upload quantized weights to GPU',
        'Extract starter behavior dials',
      ];
      return (
        <div className="onb-card onb-loading-card" aria-live="polite">
          <div className="onb-loading-head">
            <div className="onb-loading-titles">
              <span className="onb-card-title">
                {engineState.modelName ?? pickedPreset.name}
              </span>
              <span className="onb-mono-meta">
                {engineState.progress?.phase ?? 'Preparing GPU buffers'}
              </span>
            </div>
            <button
              type="button"
              className="chip-outline-28"
              style={{ height: 32, padding: '0 12px' }}
              onClick={onCancelLoad}
            >
              Cancel
            </button>
          </div>

          <div className="onb-dot-progress">
            <div className="onb-dot-progress-nums">
              <span className="onb-pct-num">{pct}%</span>
              {progressSublabel && (
                <span className="onb-mono-meta" style={{ color: 'var(--text-secondary)' }}>
                  {progressSublabel}
                </span>
              )}
            </div>
            <div
              className="onb-dot-bar"
              role="progressbar"
              aria-valuenow={pct}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              {Array.from({ length: PROGRESS_DOT_COUNT }, (_, i) => {
                const isLead = i === litDots - 1 && pct < 100;
                const isDone = i < litDots - 1 || pct >= 100;
                return (
                  <span
                    key={i}
                    className={`onb-dot${isLead ? ' lead' : isDone ? ' done' : ''}`}
                  />
                );
              })}
            </div>
          </div>

          <div className="onb-phase-list">
            {phases.map((label, idx) => {
              const state =
                idx < phaseIndex
                  ? 'done'
                  : idx === phaseIndex
                    ? 'active'
                    : 'next';
              return (
                <div key={label} className={`onb-phase-row ${state}`}>
                  <span className="onb-phase-left">
                    <span className={`onb-phase-dot ${state}`} />
                    <span>{label}</span>
                  </span>
                  <span className="onb-mono-meta">
                    {state === 'done'
                      ? 'Done'
                      : state === 'active'
                        ? 'Active'
                        : 'Next'}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      );
    }

    if (isError) {
      return (
        <div className="onb-card onb-state-card" role="alert">
          <div className="onb-state-head">
            <span className="status-dot-6" />
            <span className="onb-state-title">Download interrupted</span>
          </div>
          <p className="onb-state-desc">{engineState.error}</p>
          <div className="onb-state-actions">
            <button
              type="button"
              className="onb-retry-btn"
              onClick={() => startLoad(lastAttemptedPreset)}
            >
              Retry download
            </button>
            <button
              type="button"
              className="pill-btn-36-outline"
              onClick={onResetError}
            >
              Choose another model
            </button>
          </div>
        </div>
      );
    }

    return (
      <div className="onb-card">
        <div className="onb-card-head">
          <span className="onb-card-title label-with-tip">
            <span>Pick a model</span>
            <InfoTip topic="quantization-hf" />
          </span>
          <span className="onb-mono-meta">GGUF · WebGPU</span>
        </div>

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
                supported yet. Supported: {SUPPORTED_ARCHITECTURES.join(', ')}.
              </div>
            )}

            <div className="onb-preset-list hf-scroll-list" role="listbox">
              {hfRepo.files.map((file) => {
                const isCached = cachedKeys.has(file.filename);
                const largeHint = file.sizeMB >= 2400 ? ' · large' : '';
                return (
                  <button
                    key={file.path}
                    type="button"
                    role="option"
                    aria-selected={false}
                    disabled={!file.supported}
                    className="onb-model-row"
                    onClick={() =>
                      startLoad(
                        hfFileToPreset(hfRepo.repo, file, hfRepo.architecture),
                      )
                    }
                  >
                    <span className="model-row-text">
                      <span className="model-row-name">{file.filename}</span>
                      <span className="onb-mono-meta">
                        {file.supported
                          ? `${file.quant} · ${formatSizeLabel(file.sizeMB)}${largeHint}${isCached ? ' · saved' : ''}`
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
              <span className="hf-repo-badge">Hugging Face GGUF repos</span>
            </div>
            <div className="onb-preset-list hf-scroll-list" role="listbox">
              {hfHits.map((hit) => (
                <button
                  key={hit.repo}
                  type="button"
                  className="onb-model-row"
                  disabled={hfBusy}
                  onClick={() => openRepo(hit.repo)}
                >
                  <span className="model-row-text">
                    <span className="model-row-name">{hit.repo}</span>
                    <span className="onb-mono-meta">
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
          <div className="onb-preset-list" role="listbox" aria-label="Models">
            {MODEL_PRESETS.map((preset, idx) => {
              const isSelected = preset.id === pickedPreset.id;
              const isCached = cachedKeys.has(preset.filename);
              return (
                <button
                  key={preset.id}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  className={`onb-model-row${isSelected ? ' selected' : ''}`}
                  onClick={() => setPickedPreset(preset)}
                  onDoubleClick={() => startLoad(preset)}
                >
                  <span className="model-row-text">
                    <span className="onb-model-name-row">
                      <span className="model-row-name">{preset.name}</span>
                      {idx === 0 && (
                        <span className="onb-fastest-tag">Fastest</span>
                      )}
                    </span>
                    <span className="onb-mono-meta">
                      {preset.quant} · {formatSizeLabel(preset.sizeMB)}
                      {isCached ? ' · saved' : ''}
                    </span>
                  </span>
                  {isSelected && <span className="onb-selected-dot" />}
                </button>
              );
            })}
          </div>
        )}

        {!showingHFBrowser && (
          <button
            type="button"
            className="primary-red-pill onb-desktop-cta"
            onClick={() => startLoad(pickedPreset)}
            data-umami-event="cta"
            data-umami-event-label="load_model"
          >
            <Download size={15} strokeWidth={1.5} />
            <span>{ctaLabel}</span>
          </button>
        )}

        <div className="hairline-divider" />

        <form className="hf-loader-form" onSubmit={handleHFSubmit}>
          <div className="v3-input-box hf-loader-input onb-hf-input">
            <Search size={14} color="var(--text-muted)" />
            <input
              value={hfQuery}
              onChange={(e) => setHfQuery(e.target.value)}
              placeholder="Hugging Face repo, .gguf link, or search"
              aria-label="Hugging Face repo, GGUF link, or search"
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
            disabled={hfBusy || !hfQuery.trim()}
          >
            {hfBusy ? (
              <Loader2 size={13} className="v3-spin" />
            ) : (
              <span>Find</span>
            )}
          </button>
        </form>

        {hfError && <div className="model-picker-error">{hfError}</div>}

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
          className="onb-local-btn"
          onClick={() => fileRef.current?.click()}
          data-umami-event="cta"
          data-umami-event-label="local_gguf"
        >
          <span className="onb-local-left">
            <Upload size={15} strokeWidth={1.5} color="var(--text-muted)" />
            <span>Open a local .gguf file</span>
          </span>
          <span className="onb-mono-meta">From disk</span>
        </button>
      </div>
    );
  };

  return (
    <div className="app-shell onb-shell">
      <header className="onb-topbar">
        <div className="brand-mark">
          <svg
            width="18"
            height="18"
            viewBox="0 0 18 18"
            fill="none"
            aria-hidden="true"
          >
            <circle cx="4" cy="4" r="2.2" fill="#F2F2F3" />
            <circle cx="14" cy="4" r="2.2" fill="#D71921" />
            <circle cx="4" cy="14" r="2.2" fill="#F2F2F3" />
            <circle cx="14" cy="14" r="2.2" fill="#8E8E96" />
          </svg>
          <span className="brand-wordmark">MyML</span>
        </div>

        <button
          type="button"
          className="onb-learn-btn"
          onClick={onOpenLearn}
          data-umami-event="cta"
          data-umami-event-label="open_learn"
        >
          <BookOpen size={14} strokeWidth={1.5} color="var(--text-muted)" />
          <span>Learn</span>
        </button>
      </header>

      <main className="onb-main">
        <div className="onb-split">
          <section className="onb-proof-col">
            <div className="onb-intro">
              <h1 className="onb-headline">Run a model with the hood open</h1>
              <p className="onb-subhead">
                Steer live thoughts, inspect every layer, and edit weights
                directly on your browser GPU.
              </p>
            </div>

            {/* Mobile compact 3-tile strip (matches n39v) */}
            <div className="onb-mobile-chips" aria-hidden="true">
              <div className="onb-mobile-chip">
                <span className="onb-mobile-chip-val">
                  <span className="status-dot-6" />
                  <span>+1.6</span>
                </span>
                <span className="onb-mobile-chip-label">Dials</span>
              </div>
              <div className="onb-mobile-chip">
                <span className="onb-mobile-chip-val">L14</span>
                <span className="onb-mobile-chip-label">Inside</span>
              </div>
              <div className="onb-mobile-chip">
                <span className="onb-mobile-chip-val">4b</span>
                <span className="onb-mobile-chip-label">Lab</span>
              </div>
            </div>

            {/* Desktop 3 product-fragment cards (matches n39s) */}
            <div className="onb-fragments">
              <div className="onb-fragment-card">
                <div className="onb-fragment-head">
                  <span className="onb-fragment-title">
                    <SlidersHorizontal
                      size={15}
                      strokeWidth={1.5}
                      color="var(--accent-red)"
                    />
                    <span>Steer with dials</span>
                  </span>
                  <span className="onb-fragment-dotnum">+1.6</span>
                </div>
                <div className="onb-mini-dial" aria-hidden="true">
                  {Array.from({ length: 19 }, (_, i) => {
                    if (i === 9) {
                      return <span key={i} className="onb-mini-dial-mid" />;
                    }
                    if (i === 16) {
                      return (
                        <span key={i} className="onb-mini-dial-thumb">
                          <span className="onb-mini-dial-thumb-core" />
                        </span>
                      );
                    }
                    const lit = i > 9 && i < 16;
                    return (
                      <span
                        key={i}
                        className={`onb-mini-dial-dot${lit ? ' lit' : ''}`}
                      />
                    );
                  })}
                </div>
                <span className="onb-fragment-caption">
                  Push Directness, Skepticism, or custom traits live
                </span>
              </div>

              <div className="onb-fragment-card">
                <div className="onb-fragment-head">
                  <span className="onb-fragment-title">
                    <ScanEye
                      size={15}
                      strokeWidth={1.5}
                      color="var(--text-secondary)"
                    />
                    <span>Look inside every layer</span>
                  </span>
                  <span className="onb-mono-meta">Layer 14 · 84%</span>
                </div>
                <svg
                  width="100%"
                  height="36"
                  viewBox="0 0 420 36"
                  fill="none"
                  aria-hidden="true"
                >
                  <rect
                    x="210"
                    y="0"
                    width="22"
                    height="36"
                    rx="5"
                    fill="#19191C"
                    stroke="rgba(242,242,243,0.18)"
                  />
                  {CERTAINTY_COLS.map((rows, colIdx) => {
                    const cx = 13 + colIdx * 26;
                    const isSel = colIdx === 8;
                    const inBand = colIdx >= 4 && colIdx <= 9 && !isSel;
                    const color = isSel
                      ? '#F2F2F3'
                      : inBand
                        ? '#D71921'
                        : colIdx < 4
                          ? '#52525B'
                          : '#8E8E96';
                    return Array.from({ length: rows }, (_, r) => (
                      <circle
                        key={`${colIdx}-${r}`}
                        cx={cx}
                        cy={30 - r * 8}
                        r={isSel ? 2.2 : 2}
                        fill={color}
                      />
                    ));
                  })}
                </svg>
                <span className="onb-fragment-caption">
                  Trace certainty, mute heads, skip or loop layers
                </span>
              </div>

              <div className="onb-fragment-card">
                <div className="onb-fragment-head">
                  <span className="onb-fragment-title">
                    <FlaskConical
                      size={15}
                      strokeWidth={1.5}
                      color="var(--text-secondary)"
                    />
                    <span>Edit weights in Lab</span>
                  </span>
                  <span className="onb-changed-inline">
                    <span className="status-dot-6" />
                    <span>0.18% changed</span>
                  </span>
                </div>
                <div className="onb-mini-lab-row" aria-hidden="true">
                  <div className="onb-mini-seg">
                    <span className="active">8b</span>
                    <span>4b</span>
                    <span>2b</span>
                    <span>1b</span>
                  </div>
                  <span className="onb-mini-chip">LoRA</span>
                  <span className="onb-mini-chip">Transplant</span>
                </div>
                <span className="onb-fragment-caption">
                  Prune, quantize, blend dials, or train LoRA locally
                </span>
              </div>
            </div>

            <div className="onb-privacy-desktop">
              <Cpu size={14} strokeWidth={1.5} color="var(--text-muted)" />
              <span>Runs locally via WebGPU · weights stay on this device</span>
            </div>
          </section>

          <section className="onb-picker-col">
            {renderPickerCard()}

            {webgpuAvailable && !isBusy && !isError && !showingHFBrowser && (
              <div className="onb-mobile-footer">
                <button
                  type="button"
                  className="primary-red-pill"
                  onClick={() => startLoad(pickedPreset)}
                  data-umami-event="cta"
                  data-umami-event-label="load_model"
                >
                  <Download size={15} strokeWidth={1.5} />
                  <span>{ctaLabel}</span>
                </button>
                <span className="onb-mono-meta" style={{ textAlign: 'center' }}>
                  Runs locally on your GPU
                </span>
              </div>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}
