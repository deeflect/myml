import {
  Activity,
  ArrowRight,
  ArrowUp,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Columns2,
  Columns3,
  Copy,
  Flame,
  GitBranch,
  Loader2,
  MessageSquarePlus,
  Plus,
  RotateCcw,
  ScanEye,
  Square,
  X,
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type {
  ChatMessage,
  DLAEntry,
  LayerTelemetry,
  LogitLensLayer,
  LogitLensToken,
  SteeringChannel,
} from '../engine/types.ts';
import { InfoTip } from './InfoTip.tsx';

export interface TracedToken {
  text: string;
  tokenId: number;
  topAlts?: LogitLensToken[];
  logitLens?: LogitLensLayer[];
  dla?: DLAEntry[];
  telemetry?: LayerTelemetry[];
}

export interface SweepColumn {
  alpha: number;
  text: string;
  busy: boolean;
}

interface ChatViewProps {
  modelName: string;
  isModelReady: boolean;
  isGenerating: boolean;
  isBaking?: boolean;
  nLayer: number;
  channels: SteeringChannel[];
  abliteratedIds: Set<string>;
  chatHistory: ChatMessage[];
  lastUserPrompt: string;
  draftPrompt: string;
  tracedTokens: TracedToken[];
  selectedTokenIndex: number;
  showOriginal: boolean;
  originalText: string;
  isGeneratingOriginal: boolean;
  supportsThinking: boolean;
  enableThinking: boolean;
  showMeters: boolean;
  dialMeters: Record<string, number>;
  showSweep: boolean;
  sweepResults: SweepColumn[];
  sweepDialLabel: string;
  onChangeDraft: (val: string) => void;
  onSendPrompt: (override?: string) => void;
  onRegenerateLast: () => void;
  onClearChat: () => void;
  onStopGeneration: () => void;
  onToggleOriginal: () => void;
  onToggleThinking: () => void;
  onToggleMeters: () => void;
  onToggleSweep: () => void;
  onLookInside: () => void;
  onSelectToken: (idx: number) => void;
  onForkToken: (tokenIndex: number, altTokenId: number, altText: string) => void;
  onChangeAlpha: (id: string, alpha: number) => void;
  onChangeMode: (id: string, mode: 'add' | 'abliterate') => void;
  onChangeBand: (id: string, start: number, end: number) => void;
  onChangeCondition: (
    id: string,
    condChannelId: string | null,
    threshold: number,
  ) => void;
  onAbliterateSingle: (ch: SteeringChannel) => void;
  onBakeWeights: () => void;
  onOpenTeachTrait: () => void;
}

const MIN_ALPHA = -2.0;
const MAX_ALPHA = 2.0;
const DOT_COUNT = 19;

function formatAlpha(alpha: number): string {
  if (Math.abs(alpha) < 0.05) return '0.0';
  const abs = Math.abs(alpha).toFixed(1);
  return alpha > 0 ? `+${abs}` : `−${abs}`;
}

function DialRow({
  channel,
  allChannels,
  nLayer,
  isRemoved,
  showMeter,
  meterValue,
  expanded,
  onToggleExpand,
  onChangeAlpha,
  onChangeMode,
  onChangeBand,
  onChangeCondition,
  onAbliterateSingle,
}: {
  channel: SteeringChannel;
  allChannels: SteeringChannel[];
  nLayer: number;
  isRemoved: boolean;
  showMeter: boolean;
  meterValue?: number;
  expanded: boolean;
  onToggleExpand: () => void;
  onChangeAlpha: (alpha: number) => void;
  onChangeMode: (mode: 'add' | 'abliterate') => void;
  onChangeBand: (start: number, end: number) => void;
  onChangeCondition: (condChannelId: string | null, threshold: number) => void;
  onAbliterateSingle: () => void;
}) {
  const trackRef = useRef<HTMLDivElement>(null);
  const isZero = Math.abs(channel.alpha) < 0.05 && !isRemoved;
  const effectiveAlpha =
    isRemoved && Math.abs(channel.alpha) < 0.05 ? -1.1 : channel.alpha;
  const condTarget = channel.conditionChannelId
    ? allChannels.find((c) => c.id === channel.conditionChannelId)
    : null;
  const condThreshold = channel.conditionThreshold ?? 0.15;
  const otherChannels = allChannels.filter((c) => c.id !== channel.id);

  const meterVal = meterValue ?? 0;
  // Scale typical residual cosine projection (-0.4..+0.4) to full half-bar width
  const meterHalfPct = Math.min(50, Math.abs(meterVal) * 125);

  const updateFromClientX = (clientX: number) => {
    const el = trackRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const t = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const raw = MIN_ALPHA + t * (MAX_ALPHA - MIN_ALPHA);
    const snapped = Math.abs(raw) < 0.08 ? 0 : Math.round(raw * 10) / 10;
    onChangeAlpha(snapped);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    updateFromClientX(e.clientX);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 0.4 : 0.2;
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      onChangeAlpha(
        Math.min(MAX_ALPHA, Math.round((channel.alpha + step) * 10) / 10),
      );
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      onChangeAlpha(
        Math.max(MIN_ALPHA, Math.round((channel.alpha - step) * 10) / 10),
      );
    } else if (e.key === 'Home' || e.key === '0') {
      e.preventDefault();
      onChangeAlpha(0);
    }
  };

  const normPos = Math.max(
    0,
    Math.min(1, (effectiveAlpha - MIN_ALPHA) / (MAX_ALPHA - MIN_ALPHA)),
  );
  const thumbPct = normPos * 100;

  return (
    <div className="v3-dial">
      <div className="v3-dial-head">
        <button
          type="button"
          className={`v3-dial-name${isZero ? ' muted' : ''}`}
          onClick={onToggleExpand}
          title="Open dial mode, layers, and trigger"
        >
          <span>{channel.label}</span>
          {condTarget && (
            <span className="dial-cond-badge">if {condTarget.label.split(' ')[0]}</span>
          )}
        </button>
        {isRemoved ? (
          <span className="v3-dial-removed">Removed</span>
        ) : (
          <span className={`v3-dial-val${isZero ? ' muted' : ''}`}>
            {formatAlpha(channel.alpha)}
          </span>
        )}
      </div>

      <div
        ref={trackRef}
        className="v3-dial-track"
        role="slider"
        tabIndex={0}
        aria-label={channel.label}
        aria-valuemin={MIN_ALPHA}
        aria-valuemax={MAX_ALPHA}
        aria-valuenow={channel.alpha}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onDoubleClick={() => onChangeAlpha(0)}
        onKeyDown={handleKeyDown}
        style={{
          position: 'relative',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '0 4px',
        }}
      >
        {Array.from({ length: DOT_COUNT }, (_, idx) => {
          const dotPct = (idx / (DOT_COUNT - 1)) * 100;
          if (idx === 9) {
            return (
              <span
                key={idx}
                style={{
                  width: 2,
                  height: 12,
                  borderRadius: 1,
                  background: isZero ? 'transparent' : '#52525B',
                  flexShrink: 0,
                }}
              />
            );
          }
          const isLit =
            (effectiveAlpha > 0.05 && dotPct > 50 && dotPct < thumbPct - 2) ||
            (effectiveAlpha < -0.05 && dotPct < 50 && dotPct > thumbPct + 2);
          const sz = isLit ? 4.4 : 3.6;
          return (
            <span
              key={idx}
              style={{
                width: sz,
                height: sz,
                borderRadius: 999,
                background: isLit ? '#D71921' : '#3A3A40',
                flexShrink: 0,
              }}
            />
          );
        })}

        {isZero ? (
          <span
            style={{
              position: 'absolute',
              left: '50%',
              top: '50%',
              transform: 'translate(-50%, -50%)',
              width: 12,
              height: 12,
              borderRadius: 999,
              background: '#52525B',
              pointerEvents: 'none',
            }}
          />
        ) : (
          <span
            style={{
              position: 'absolute',
              left: `calc(6px + (100% - 12px) * ${normPos})`,
              top: '50%',
              transform: 'translate(-50%, -50%)',
              width: 13,
              height: 13,
              borderRadius: 999,
              background: '#F2F2F3',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              pointerEvents: 'none',
            }}
          >
            <span
              style={{
                width: 4.6,
                height: 4.6,
                borderRadius: 999,
                background: '#D71921',
              }}
            />
          </span>
        )}
      </div>

      {showMeter && (
        <div className="dial-meter-row" title="Live residual-stream alignment">
          <div className="dial-meter-track">
            <span className="dial-meter-center" />
            {meterHalfPct > 0.5 && (
              <span
                className={`dial-meter-fill${meterVal >= 0 ? ' pos' : ' neg'}`}
                style={{
                  left: meterVal >= 0 ? '50%' : `${50 - meterHalfPct}%`,
                  width: `${meterHalfPct}%`,
                }}
              />
            )}
          </div>
          <span className="dial-meter-val">
            {meterVal >= 0 ? `+${meterVal.toFixed(2)}` : meterVal.toFixed(2)}
          </span>
        </div>
      )}

      {expanded && (
        <div className="v3-dial-details">
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              fontSize: 12,
              color: 'var(--text-muted)',
            }}
          >
            <span className="label-with-tip">
              <span>Mode</span>
              <InfoTip topic="dial-mode" />
            </span>
          </div>
          <div className="seg-pill" style={{ background: 'var(--bg-recessed)' }}>
            <button
              type="button"
              className={`seg-pill-btn${channel.mode === 'add' ? ' active' : ''}`}
              onClick={() => onChangeMode('add')}
            >
              Steer
            </button>
            <button
              type="button"
              className={`seg-pill-btn${channel.mode === 'abliterate' ? ' active' : ''}`}
              onClick={() => onChangeMode('abliterate')}
            >
              Remove
            </button>
          </div>

          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              fontSize: 12,
              color: 'var(--text-muted)',
            }}
          >
            <span className="label-with-tip">
              <span>Layers</span>
              <InfoTip topic="dial-layers" />
            </span>
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                color: 'var(--text-primary)',
              }}
            >
              {channel.layerStart} – {channel.layerEnd}
            </span>
          </div>

          <div style={{ display: 'flex', gap: 8 }}>
            <input
              type="range"
              min={0}
              max={Math.max(0, channel.layerEnd)}
              value={channel.layerStart}
              onChange={(e) =>
                onChangeBand(Number(e.target.value), channel.layerEnd)
              }
              style={{ flex: 1, accentColor: '#D71921' }}
              aria-label="Start layer"
            />
            <input
              type="range"
              min={channel.layerStart}
              max={Math.max(0, nLayer - 1)}
              value={channel.layerEnd}
              onChange={(e) =>
                onChangeBand(channel.layerStart, Number(e.target.value))
              }
              style={{ flex: 1, accentColor: '#D71921' }}
              aria-label="End layer"
            />
          </div>

          {otherChannels.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  fontSize: 12,
                  color: 'var(--text-muted)',
                }}
              >
                <span className="label-with-tip">
                  <span>Trigger</span>
                  <InfoTip topic="cast-conditional" />
                </span>
                {condTarget && (
                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      color: 'var(--text-primary)',
                    }}
                  >
                    &gt; {condThreshold.toFixed(2)}
                  </span>
                )}
              </div>
              <select
                className="cast-select"
                value={channel.conditionChannelId ?? ''}
                onChange={(e) =>
                  onChangeCondition(e.target.value || null, condThreshold)
                }
                aria-label="Conditional trigger dial"
              >
                <option value="">Always active</option>
                {otherChannels.map((other) => (
                  <option key={other.id} value={other.id}>
                    When {other.label} fires
                  </option>
                ))}
              </select>
              {condTarget && (
                <input
                  type="range"
                  min={-0.2}
                  max={0.6}
                  step={0.05}
                  value={condThreshold}
                  onChange={(e) =>
                    onChangeCondition(condTarget.id, Number(e.target.value))
                  }
                  style={{ width: '100%', accentColor: '#D71921' }}
                  aria-label="Trigger threshold"
                />
              )}
            </div>
          )}

          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 8,
            }}
          >
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              {channel.leftLabel} ↔ {channel.rightLabel}
            </span>
            <button
              type="button"
              className="chip-outline-28"
              onClick={onAbliterateSingle}
            >
              Remove from weights
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

const STARTER_PROMPTS = [
  {
    prompt: 'Critique my pitch: an AI calendar that schedules your week',
    hint: 'Best for testing Directness + Original',
  },
  {
    prompt: 'Why do most side projects stall after week two?',
    hint: 'Sharp contrast when you drag Skepticism',
  },
  {
    prompt: 'Explain how transformers predict the next word in two sentences',
    hint: 'Clean trace for Look inside',
  },
] as const;

function splitThoughtTokens(tokens: TracedToken[]): {
  thoughtIndices: number[];
  answerIndices: number[];
  isInsideThink: boolean;
} {
  const thoughtIndices: number[] = [];
  const answerIndices: number[] = [];
  let inThink = false;
  let sawThink = false;

  for (let i = 0; i < tokens.length; i++) {
    const raw = tokens[i].text;
    const trimmed = raw.trim();
    if (trimmed === '<think>') {
      inThink = true;
      sawThink = true;
      continue;
    }
    if (trimmed === '</think>') {
      inThink = false;
      continue;
    }
    if (inThink) {
      thoughtIndices.push(i);
    } else {
      answerIndices.push(i);
    }
  }

  return {
    thoughtIndices,
    answerIndices,
    isInsideThink: sawThink && inThink,
  };
}

function splitThoughtString(content: string): {
  thought: string | null;
  answer: string;
} {
  const match = content.match(/^<think>([\s\S]*?)<\/think>\s*([\s\S]*)$/);
  if (!match) return { thought: null, answer: content };
  return { thought: match[1].trim(), answer: match[2] };
}

export function ChatView({
  modelName,
  isModelReady,
  isGenerating,
  isBaking = false,
  nLayer,
  channels,
  abliteratedIds,
  chatHistory,
  lastUserPrompt,
  draftPrompt,
  tracedTokens,
  selectedTokenIndex,
  showOriginal,
  originalText,
  isGeneratingOriginal,
  supportsThinking,
  enableThinking,
  showMeters,
  dialMeters,
  showSweep,
  sweepResults,
  sweepDialLabel,
  onChangeDraft,
  onSendPrompt,
  onRegenerateLast,
  onClearChat,
  onStopGeneration,
  onToggleOriginal,
  onToggleThinking,
  onToggleMeters,
  onToggleSweep,
  onLookInside,
  onSelectToken,
  onForkToken,
  onChangeAlpha,
  onChangeMode,
  onChangeBand,
  onChangeCondition,
  onAbliterateSingle,
  onBakeWeights,
  onOpenTeachTrait,
}: ChatViewProps) {
  const [expandedDialId, setExpandedDialId] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [thoughtOpen, setThoughtOpen] = useState(false);
  const [forkMenu, setForkMenu] = useState<{
    idx: number;
    left: number;
    top: number;
    above: boolean;
  } | null>(null);
  const forkMenuRef = useRef<HTMLDivElement>(null);
  const threadEndRef = useRef<HTMLDivElement>(null);

  const { thoughtIndices, answerIndices, isInsideThink } = useMemo(
    () => splitThoughtTokens(tracedTokens),
    [tracedTokens],
  );
  const fullText = answerIndices.map((i) => tracedTokens[i].text).join('');
  const hasActiveDial = channels.some((c) => Math.abs(c.alpha) >= 0.05);

  useEffect(() => {
    if (isGenerating) setForkMenu(null);
  }, [isGenerating]);

  useEffect(() => {
    if (!forkMenu) return;
    const onPointerDown = (e: PointerEvent) => {
      if (forkMenuRef.current?.contains(e.target as Node)) return;
      setForkMenu(null);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setForkMenu(null);
    };
    const onScroll = () => setForkMenu(null);
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    window.addEventListener('resize', onScroll);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('resize', onScroll);
    };
  }, [forkMenu]);

  const handleClickToken = (
    idx: number,
    e: React.MouseEvent<HTMLSpanElement>,
  ) => {
    onSelectToken(idx);
    const tok = tracedTokens[idx];
    if (isGenerating || !tok?.topAlts || tok.topAlts.length === 0) {
      setForkMenu(null);
      return;
    }
    const rect = e.currentTarget.getBoundingClientRect();
    const width = 264;
    const left = Math.max(
      12,
      Math.min(window.innerWidth - width - 12, rect.left + rect.width / 2 - width / 2),
    );
    const above = rect.bottom + 240 > window.innerHeight && rect.top > 240;
    const top = above ? rect.top - 8 : rect.bottom + 8;
    setForkMenu({ idx, left, top, above });
  };

  // Earlier completed turns before the latest (active/traced) user+assistant exchange
  const lastUserIdx = (() => {
    for (let i = chatHistory.length - 1; i >= 0; i--) {
      if (chatHistory[i].role === 'user') return i;
    }
    return -1;
  })();
  const priorTurns = lastUserIdx > 0 ? chatHistory.slice(0, lastUserIdx) : [];
  const activeUserText =
    lastUserIdx >= 0 ? chatHistory[lastUserIdx].content : lastUserPrompt;

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ block: 'end' });
  }, [
    chatHistory.length,
    tracedTokens.length,
    isGenerating,
    showOriginal,
    showSweep,
  ]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (isGenerating) {
      onStopGeneration();
    } else if (draftPrompt.trim()) {
      onSendPrompt(draftPrompt);
    }
  };

  const isEmptyReady =
    isModelReady &&
    chatHistory.length === 0 &&
    tracedTokens.length === 0 &&
    !activeUserText &&
    !isGenerating;
  const displayModelName = modelName.replace(/\s+Instruct$/i, '');

  const activeForkToken =
    forkMenu !== null ? tracedTokens[forkMenu.idx] ?? null : null;

  return (
    <div className="workspace-body">
      <main className="chat-main">
        <div className="chat-thread">
          {isEmptyReady && (
            <div className="chat-first-entry">
              <div className="chat-first-entry-head">
                <h2 className="chat-first-entry-title">
                  {displayModelName} is ready
                </h2>
                <p className="chat-first-entry-sub">
                  Try a prompt with Directness and Skepticism already active,
                  then compare Original, Sweep, or click any word to fork.
                </p>
              </div>
              <div className="chat-starter-list">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.prompt}
                    type="button"
                    className="chat-starter-card"
                    onClick={() => onSendPrompt(item.prompt)}
                  >
                    <span className="chat-starter-text">
                      <span className="chat-starter-prompt">{item.prompt}</span>
                      <span className="chat-starter-hint">{item.hint}</span>
                    </span>
                    <ArrowRight
                      size={15}
                      strokeWidth={1.5}
                      className="chat-starter-arrow"
                    />
                  </button>
                ))}
              </div>
            </div>
          )}

          {priorTurns.map((msg, idx) => {
            if (msg.role === 'user') {
              return (
                <div key={`u-${idx}`} className="chat-user-bubble">
                  {msg.content}
                </div>
              );
            }
            const parsed = splitThoughtString(msg.content);
            return (
              <div key={`a-${idx}`} className="chat-assistant-block">
                {parsed.thought && (
                  <details className="chat-thought-card">
                    <summary className="chat-thought-head">
                      <span>Thought</span>
                    </summary>
                    <p className="chat-thought-body">{parsed.thought}</p>
                  </details>
                )}
                <p className="chat-response-text">{parsed.answer}</p>
              </div>
            );
          })}

          {activeUserText && (
            <div className="chat-user-bubble">{activeUserText}</div>
          )}

          {(tracedTokens.length > 0 || isGenerating) && (
            <div className="chat-assistant-block">
              {thoughtIndices.length > 0 && (
                <div className="chat-thought-card">
                  <div className="chat-thought-head">
                    <button
                      type="button"
                      className="chat-thought-toggle"
                      onClick={() => setThoughtOpen((v) => !v)}
                    >
                      {thoughtOpen || isInsideThink ? (
                        <ChevronDown size={14} strokeWidth={1.5} />
                      ) : (
                        <ChevronRight size={14} strokeWidth={1.5} />
                      )}
                      <span>
                        {isInsideThink ? 'Thinking…' : 'Thought'}
                      </span>
                      <span className="chat-thought-meta">
                        {thoughtIndices.length} tokens
                      </span>
                    </button>
                    <InfoTip topic="think-mode" />
                  </div>
                  {(thoughtOpen || isInsideThink) && (
                    <p className="chat-thought-body">
                      {thoughtIndices.map((idx) => (
                        <span
                          key={idx}
                          className={`chat-token${idx === selectedTokenIndex ? ' traced' : ''}`}
                          onClick={(e) => handleClickToken(idx, e)}
                          title="Click to fork or inspect this token"
                        >
                          {tracedTokens[idx].text}
                        </span>
                      ))}
                    </p>
                  )}
                </div>
              )}

              <p className="chat-response-text">
                {answerIndices.length > 0 ? (
                  answerIndices.map((idx) => (
                    <span
                      key={idx}
                      className={`chat-token${idx === selectedTokenIndex ? ' traced' : ''}`}
                      onClick={(e) => handleClickToken(idx, e)}
                      title="Click to fork from this word or inspect in Inside"
                    >
                      {tracedTokens[idx].text}
                    </span>
                  ))
                ) : isInsideThink ? null : (
                  <span style={{ color: 'var(--text-muted)' }}>…</span>
                )}
              </p>

              {showOriginal && (
                <div className="chat-original-card">
                  <span className="chat-original-label">Original</span>
                  <p className="chat-original-text">
                    {originalText ||
                      (isGeneratingOriginal
                        ? 'Running unmodified pass…'
                        : 'No original pass yet.')}
                  </p>
                </div>
              )}

              {showSweep && (
                <div className="chat-sweep-card">
                  <div className="chat-sweep-head">
                    <span className="label-with-tip">
                      <span className="chat-original-label">
                        Spectrum sweep · {sweepDialLabel}
                      </span>
                      <InfoTip topic="dial-sweep" />
                    </span>
                  </div>
                  <div className="chat-sweep-grid">
                    {sweepResults.map((col) => (
                      <div key={col.alpha} className="chat-sweep-col">
                        <span
                          className={`chat-sweep-badge${col.alpha !== 0 ? ' active' : ''}`}
                        >
                          {formatAlpha(col.alpha)}
                        </span>
                        <p className="chat-sweep-text">
                          {col.text ||
                            (col.busy ? 'Streaming…' : '—')}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="chat-actions chat-desktop-actions">
                <button
                  type="button"
                  className={`chat-action-pill${showOriginal ? ' active' : ''}`}
                  onClick={onToggleOriginal}
                  disabled={!isModelReady || !activeUserText}
                >
                  <Columns2 size={15} strokeWidth={1.5} />
                  <span>Original</span>
                </button>

                <button
                  type="button"
                  className={`chat-action-pill${showSweep ? ' active' : ''}`}
                  onClick={onToggleSweep}
                  disabled={
                    !isModelReady || !activeUserText || channels.length === 0
                  }
                  title="Compare −1.5, 0, and +1.5 on the main dial"
                >
                  <Columns3 size={15} strokeWidth={1.5} />
                  <span>Sweep</span>
                </button>

                <button
                  type="button"
                  className="chat-action-pill"
                  onClick={onLookInside}
                  disabled={tracedTokens.length === 0}
                >
                  <ScanEye size={15} strokeWidth={1.5} />
                  <span>Look inside</span>
                </button>

                <button
                  type="button"
                  className="chat-action-icon"
                  aria-label="Copy response"
                  disabled={!fullText}
                  onClick={() => {
                    navigator.clipboard?.writeText(fullText);
                    setCopied(true);
                    setTimeout(() => setCopied(false), 1600);
                  }}
                >
                  {copied ? (
                    <Check size={15} strokeWidth={1.5} />
                  ) : (
                    <Copy size={15} strokeWidth={1.5} />
                  )}
                </button>

                <button
                  type="button"
                  className="chat-action-icon"
                  aria-label="Regenerate"
                  title="Regenerate latest reply"
                  disabled={!isModelReady || isGenerating || !activeUserText}
                  onClick={onRegenerateLast}
                >
                  <RotateCcw size={15} strokeWidth={1.5} />
                </button>

                <button
                  type="button"
                  className="chat-action-pill"
                  onClick={onClearChat}
                  disabled={isGenerating}
                  title="Start a new conversation"
                >
                  <MessageSquarePlus size={14} strokeWidth={1.5} />
                  <span>New chat</span>
                </button>
              </div>
            </div>
          )}

          <div ref={threadEndRef} />
        </div>

        <form
          className="chat-composer chat-desktop-composer"
          onSubmit={handleSubmit}
        >
          <input
            className="chat-composer-input"
            value={draftPrompt}
            onChange={(e) => onChangeDraft(e.target.value)}
            placeholder="Ask anything"
            aria-label="Ask anything"
          />
          {supportsThinking && (
            <button
              type="button"
              className={`chat-think-pill${enableThinking ? ' active' : ''}`}
              onClick={onToggleThinking}
              title="Toggle <think> reasoning trace"
              aria-pressed={enableThinking}
            >
              <Brain size={14} strokeWidth={1.5} />
              <span>Think</span>
            </button>
          )}
          <button
            type="submit"
            className="chat-send-btn"
            disabled={!isModelReady || (!isGenerating && !draftPrompt.trim())}
            aria-label={isGenerating ? 'Stop' : 'Send'}
          >
            {isGenerating ? (
              <Square size={14} fill="#0A0A0B" strokeWidth={0} />
            ) : (
              <ArrowUp size={18} strokeWidth={2} />
            )}
          </button>
        </form>
      </main>

      <aside className="inspector-pane chat-dials-pane">
        <div className="sheet-grabber" />

        <div className="dials-header">
          <span
            className="dials-title"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <span>Dials</span>
            <InfoTip topic="dials" />
          </span>
          <div className="dials-header-actions">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <button
                type="button"
                className={`dials-meters-btn${showMeters ? ' active' : ''}`}
                onClick={onToggleMeters}
                disabled={!isModelReady}
                title="Live mood stethoscope across all dials"
                aria-pressed={showMeters}
              >
                <Activity size={13} strokeWidth={1.6} />
                <span>Meters</span>
              </button>
              <InfoTip topic="mood-stethoscope" />
            </span>
            <button
              type="button"
              className="dials-mobile-bake-btn"
              onClick={onBakeWeights}
              disabled={!isModelReady || !hasActiveDial}
              aria-label="Bake into model"
            >
              <Flame size={15} strokeWidth={2} />
            </button>
            <button
              type="button"
              className="dials-add-btn"
              onClick={onOpenTeachTrait}
              disabled={!isModelReady}
              aria-label="Add dial"
              title="Teach a new dial"
            >
              <Plus size={16} strokeWidth={1.5} />
            </button>
          </div>
        </div>

        <div className="dials-list">
          {channels.map((ch) => (
            <DialRow
              key={ch.id}
              channel={ch}
              allChannels={channels}
              nLayer={nLayer}
              isRemoved={
                abliteratedIds.has(ch.id) || ch.mode === 'abliterate'
              }
              showMeter={showMeters}
              meterValue={dialMeters[ch.id]}
              expanded={expandedDialId === ch.id}
              onToggleExpand={() =>
                setExpandedDialId((prev) => (prev === ch.id ? null : ch.id))
              }
              onChangeAlpha={(alpha) => onChangeAlpha(ch.id, alpha)}
              onChangeMode={(mode) => onChangeMode(ch.id, mode)}
              onChangeBand={(s, e) => onChangeBand(ch.id, s, e)}
              onChangeCondition={(condId, thresh) =>
                onChangeCondition(ch.id, condId, thresh)
              }
              onAbliterateSingle={() => onAbliterateSingle(ch)}
            />
          ))}
        </div>

        <div
          className="chat-desktop-bake"
          style={{ display: 'flex', alignItems: 'center', gap: 6 }}
        >
          <button
            type="button"
            className="outline-pill-44"
            style={{ flex: 1 }}
            disabled={!isModelReady || !hasActiveDial || isBaking}
            onClick={onBakeWeights}
          >
            {isBaking ? (
              <Loader2 size={15} color="#F2F2F3" className="v3-spin" />
            ) : (
              <Flame size={15} color="#F2F2F3" strokeWidth={1.5} />
            )}
            <span>{isBaking ? 'Baking into weights…' : 'Bake into model'}</span>
          </button>
          <InfoTip topic="bake-weights" />
        </div>

        <form className="chat-mobile-composer" onSubmit={handleSubmit}>
          <input
            className="chat-composer-input"
            value={draftPrompt}
            onChange={(e) => onChangeDraft(e.target.value)}
            placeholder="Ask anything"
            aria-label="Ask anything"
          />
          {supportsThinking && (
            <button
              type="button"
              className={`chat-think-pill${enableThinking ? ' active' : ''}`}
              onClick={onToggleThinking}
              aria-label="Toggle thinking trace"
              aria-pressed={enableThinking}
            >
              <Brain size={14} strokeWidth={1.5} />
            </button>
          )}
          <button
            type="submit"
            className="chat-send-btn"
            disabled={!isModelReady || (!isGenerating && !draftPrompt.trim())}
            aria-label={isGenerating ? 'Stop' : 'Send'}
          >
            {isGenerating ? (
              <Square size={14} fill="#0A0A0B" strokeWidth={0} />
            ) : (
              <ArrowUp size={16} strokeWidth={2.2} />
            )}
          </button>
        </form>
      </aside>

      {forkMenu &&
        activeForkToken &&
        activeForkToken.topAlts &&
        createPortal(
          <div
            ref={forkMenuRef}
            className="fork-popover"
            role="dialog"
            aria-label="Fork from word"
            style={{
              position: 'fixed',
              left: forkMenu.left,
              top: forkMenu.top,
              transform: forkMenu.above ? 'translateY(-100%)' : undefined,
            }}
          >
            <div className="fork-popover-head">
              <span className="label-with-tip">
                <GitBranch size={13} strokeWidth={1.6} />
                <span className="fork-popover-title">
                  Fork &ldquo;{activeForkToken.text.trim() || '␣'}&rdquo;
                </span>
                <InfoTip topic="token-fork" />
              </span>
              <button
                type="button"
                className="fork-popover-close"
                onClick={() => setForkMenu(null)}
                aria-label="Close fork menu"
              >
                <X size={13} strokeWidth={1.6} />
              </button>
            </div>

            <div className="fork-popover-list">
              {activeForkToken.topAlts.map((alt) => {
                const isChosen = alt.id === activeForkToken.tokenId;
                const pct = Math.max(1, Math.round(alt.prob * 100));
                return (
                  <button
                    key={alt.id}
                    type="button"
                    className={`fork-alt-row${isChosen ? ' chosen' : ''}`}
                    onClick={() => {
                      const idx = forkMenu.idx;
                      setForkMenu(null);
                      onForkToken(idx, alt.id, alt.text);
                    }}
                  >
                    <span className="fork-alt-word">
                      {alt.text.replace(/\n/g, '↵') || '␣'}
                    </span>
                    <span className="fork-alt-bar">
                      <span
                        className="fork-alt-bar-fill"
                        style={{ width: `${pct}%` }}
                      />
                    </span>
                    <span className="fork-alt-pct">{pct}%</span>
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              className="fork-inside-btn"
              onClick={() => {
                setForkMenu(null);
                onLookInside();
              }}
            >
              <span>Look inside this word</span>
              <ArrowRight size={13} strokeWidth={1.5} />
            </button>
          </div>,
          document.body,
        )}
    </div>
  );
}
