import { Loader2, RotateCcw } from 'lucide-react';
import { useState } from 'react';
import type {
  LayerLoopConfig,
  LayerTelemetry,
  LogitLensLayer,
} from '../engine/types.ts';
import type { TracedToken } from './ChatView.tsx';
import { InfoTip } from './InfoTip.tsx';

interface InsideViewProps {
  nLayer: number;
  nHead: number;
  activeBand: [number, number];
  tracedTokens: TracedToken[];
  selectedTokenIndex: number;
  selectedLayer: number;
  telemetry: LayerTelemetry[] | null;
  bypassedLayers: Set<number>;
  layerLoop: LayerLoopConfig | null;
  mutedHeads: Record<number, number[]>;
  mutatedWeightPct: number;
  isTracing?: boolean;
  onSelectToken: (idx: number) => void;
  onSelectLayer: (layer: number) => void;
  onSetLayerMode: (layer: number, mode: 'skip' | 'once' | 'twice') => void;
  onToggleMuteHead: (layer: number, head: number) => void;
  onResetAll: () => void;
}

function cleanTokenDisplay(text: string): string {
  const t = text.replace(/\n/g, '↵').trim();
  return t || '␣';
}

function getLayerCertaintyCurve(
  nLayer: number,
  targetTokenId: number | null,
  logitLens: LogitLensLayer[] | undefined,
): number[] {
  if (!logitLens || logitLens.length === 0) {
    return new Array(nLayer).fill(0);
  }

  const sampled = new Map<number, number>();
  for (const entry of logitLens) {
    const match =
      targetTokenId !== null
        ? entry.topTokens.find((t) => t.id === targetTokenId)
        : entry.topTokens[0];
    sampled.set(entry.layer, match ? match.prob : 0);
  }

  const keys = Array.from(sampled.keys()).sort((a, b) => a - b);
  const out = new Array<number>(nLayer).fill(0);

  for (let l = 0; l < nLayer; l++) {
    if (sampled.has(l)) {
      out[l] = sampled.get(l)!;
      continue;
    }
    let prev = -1;
    let next = -1;
    for (const k of keys) {
      if (k < l) prev = k;
      if (k > l && next === -1) next = k;
    }
    if (prev >= 0 && next >= 0) {
      const t = (l - prev) / (next - prev);
      out[l] = sampled.get(prev)! * (1 - t) + sampled.get(next)! * t;
    } else if (prev >= 0) {
      out[l] = sampled.get(prev)!;
    } else if (next >= 0) {
      out[l] = sampled.get(next)! * (l / Math.max(1, next));
    }
  }
  return out;
}

function nearestLensEntry(
  logitLens: LogitLensLayer[] | undefined,
  layer: number,
): LogitLensLayer | null {
  if (!logitLens || logitLens.length === 0) return null;
  let best = logitLens[0];
  let bestDist = Math.abs(best.layer - layer);
  for (const entry of logitLens) {
    const d = Math.abs(entry.layer - layer);
    if (d < bestDist) {
      best = entry;
      bestDist = d;
    }
  }
  return best;
}

export function InsideView({
  nLayer,
  nHead,
  activeBand,
  tracedTokens,
  selectedTokenIndex,
  selectedLayer,
  telemetry,
  bypassedLayers,
  layerLoop,
  mutedHeads,
  mutatedWeightPct,
  isTracing = false,
  onSelectToken,
  onSelectLayer,
  onSetLayerMode,
  onToggleMuteHead,
  onResetAll,
}: InsideViewProps) {
  const [showAllTokens, setShowAllTokens] = useState(false);

  const safeIdx =
    selectedTokenIndex >= 0 && selectedTokenIndex < tracedTokens.length
      ? selectedTokenIndex
      : tracedTokens.length - 1;
  const activeToken = safeIdx >= 0 ? tracedTokens[safeIdx] : null;
  const activeWord = activeToken ? cleanTokenDisplay(activeToken.text) : '—';

  const visibleLimit = showAllTokens ? tracedTokens.length : 8;
  const visibleTokens = tracedTokens.slice(0, visibleLimit);
  const hiddenCount = Math.max(0, tracedTokens.length - visibleTokens.length);

  const curve = getLayerCertaintyCurve(
    nLayer,
    activeToken?.tokenId ?? null,
    activeToken?.logitLens,
  );

  // 5 checkpoint layers for "What it was about to say"
  const checkpoints = Array.from(
    new Set(
      [
        Math.round((nLayer - 1) * 0.13),
        Math.round((nLayer - 1) * 0.26),
        Math.round((nLayer - 1) * 0.39),
        Math.round((nLayer - 1) * 0.52),
        nLayer - 1,
      ].map((l) => Math.max(0, Math.min(nLayer - 1, l))),
    ),
  );

  let firstMatchCheckpoint = -1;
  for (const cp of checkpoints) {
    const entry = nearestLensEntry(activeToken?.logitLens, cp);
    const topWord = entry?.topTokens[0]
      ? cleanTokenDisplay(entry.topTokens[0].text)
      : '';
    if (topWord === activeWord && activeToken) {
      firstMatchCheckpoint = cp;
      break;
    }
  }

  const selectedLens = nearestLensEntry(activeToken?.logitLens, selectedLayer);
  const selectedTel = telemetry?.find((t) => t.layer === selectedLayer) ?? null;
  const selectedDla =
    activeToken?.dla?.find((d) => d.layer === selectedLayer) ?? null;

  const isBypassed = bypassedLayers.has(selectedLayer);
  const isLooped =
    layerLoop !== null &&
    selectedLayer >= layerLoop.start &&
    selectedLayer <= layerLoop.end;
  const layerRunMode: 'skip' | 'once' | 'twice' = isBypassed
    ? 'skip'
    : isLooped
      ? 'twice'
      : 'once';

  const layerMutedSet = new Set(mutedHeads[selectedLayer] ?? []);
  const totalMutedHeads = Object.values(mutedHeads).reduce(
    (acc, arr) => acc + arr.length,
    0,
  );
  const totalChanges =
    bypassedLayers.size +
    (layerLoop ? 1 : 0) +
    totalMutedHeads +
    (mutatedWeightPct > 0 ? 1 : 0);

  // Attention vs MLP split from DLA
  const attnAbs = Math.abs(selectedDla?.attnContribution ?? 0);
  const mlpAbs = Math.abs(selectedDla?.mlpContribution ?? 0);
  const dlaSum = attnAbs + mlpAbs;
  const attnPct = dlaSum > 1e-6 ? Math.round((attnAbs / dlaSum) * 100) : 50;
  const mlpPct = 100 - attnPct;

  // Peak heads for red highlight
  const headEnergies = selectedTel?.headEnergies ?? [];
  const sortedHeadIdx = headEnergies
    .map((e, i) => ({ e, i }))
    .sort((a, b) => b.e - a.e);
  const topHeadSet = new Set(sortedHeadIdx.slice(0, 2).map((x) => x.i));

  // Desktop SVG coordinates (1024 wide, nLayer columns)
  const colPitch = 1024 / Math.max(1, nLayer);
  const selectedColX = (selectedLayer + 0.5) * colPitch;

  return (
    <div className="workspace-body">
      <main className="inside-main">
        {tracedTokens.length === 0 ? (
          <div className="empty-hint">
            Send a prompt in Chat to inspect token certainty, layer predictions,
            attention heads, and attribution.
          </div>
        ) : (
          <>
            <div className="token-strip" role="listbox" aria-label="Tokens">
              {visibleTokens.map((tok, idx) => (
                <button
                  key={idx}
                  type="button"
                  className={`token-chip${idx === safeIdx ? ' active' : ''}`}
                  onClick={() => onSelectToken(idx)}
                >
                  {cleanTokenDisplay(tok.text)}
                </button>
              ))}
              {hiddenCount > 0 && (
                <button
                  type="button"
                  className="token-chip-more"
                  onClick={() => setShowAllTokens(true)}
                >
                  +{hiddenCount}
                </button>
              )}
            </div>

            <section className="inside-chart-section">
              <div className="inside-section-head">
                <span
                  className="inside-section-title inside-desktop-only"
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 6,
                    minWidth: 0,
                  }}
                >
                  <span
                    style={{
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    How sure the model is of &ldquo;{activeWord}&rdquo;, layer by
                    layer
                  </span>
                  <InfoTip topic="certainty-chart" />
                </span>
                <span className="inside-section-title lab-mobile-only">
                  How sure it is of &ldquo;{activeWord}&rdquo;
                </span>
                <div className="inside-legend">
                  <span className="status-dot-6" />
                  <span>Dials act here</span>
                </div>
              </div>

              {/* Desktop dot-column chart (matches inside-desktop/board.jsx) */}
              <svg
                className="inside-dot-chart-desktop"
                width="100%"
                height="212"
                viewBox="0 0 1024 212"
                preserveAspectRatio="none"
                fill="none"
                aria-label="Per-layer certainty chart"
              >
                <rect
                  x={Math.max(1, selectedColX - 13)}
                  y="2"
                  width="26"
                  height="208"
                  rx="8"
                  fill="#19191C"
                  stroke="rgba(242,242,243,0.18)"
                />
                {Array.from({ length: nLayer }, (_, l) => {
                  const cx = (l + 0.5) * colPitch;
                  const prob = curve[l] ?? 0;
                  const litDots = Math.round(prob * 12);
                  const inBand = l >= activeBand[0] && l <= activeBand[1];
                  const isSel = l === selectedLayer;
                  const isSkip = bypassedLayers.has(l);
                  const strokeColor = isSel
                    ? '#F2F2F3'
                    : inBand
                      ? '#D71921'
                      : '#8E8E96';

                  return (
                    <g
                      key={l}
                      style={{ cursor: 'pointer' }}
                      onClick={() => onSelectLayer(l)}
                    >
                      <rect
                        x={l * colPitch}
                        y="0"
                        width={colPitch}
                        height="212"
                        fill="transparent"
                      />
                      {Array.from({ length: 12 }, (_, row) => {
                        const cy = 196 - row * 16;
                        const isLit = !isSkip && row < litDots;
                        return (
                          <circle
                            key={row}
                            cx={cx}
                            cy={cy}
                            r={isLit ? 2.6 : 2}
                            fill={isLit ? strokeColor : '#26262B'}
                          />
                        );
                      })}
                    </g>
                  );
                })}
              </svg>

              <div className="inside-axis-desktop">
                <span style={{ position: 'absolute', left: '1%' }}>0</span>
                <span style={{ position: 'absolute', left: '26%' }}>
                  {Math.round((nLayer - 1) * 0.25)}
                </span>
                <span
                  style={{
                    position: 'absolute',
                    left: `${((selectedLayer + 0.5) / nLayer) * 100}%`,
                    transform: 'translateX(-50%)',
                    color: 'var(--text-primary)',
                  }}
                >
                  {selectedLayer}
                </span>
                <span style={{ position: 'absolute', left: '75%' }}>
                  {Math.round((nLayer - 1) * 0.75)}
                </span>
                <span style={{ position: 'absolute', right: '1%' }}>
                  {nLayer - 1}
                </span>
              </div>

              {/* Mobile dot-column chart (matches inside-mobile/board.jsx) */}
              <div className="inside-dot-chart-mobile">
                <div
                  style={{
                    position: 'absolute',
                    left: `${(selectedLayer / nLayer) * 100}%`,
                    top: -8,
                    width: `${Math.max(4, (1 / nLayer) * 100 + 2)}%`,
                    height: 116,
                    borderRadius: 999,
                    background: 'var(--bg-elevated)',
                    pointerEvents: 'none',
                  }}
                />
                <div
                  style={{
                    position: 'relative',
                    width: '100%',
                    height: 100,
                    display: 'flex',
                    alignItems: 'flex-end',
                    backgroundImage:
                      'radial-gradient(circle, var(--dot-off) 1px, transparent 1.5px)',
                    backgroundSize: `${100 / nLayer}% 10px`,
                  }}
                >
                  {Array.from({ length: nLayer }, (_, l) => {
                    const prob = curve[l] ?? 0;
                    const dots = Math.round(prob * 10);
                    const inBand = l >= activeBand[0] && l <= activeBand[1];
                    const isSel = l === selectedLayer;
                    const color = isSel
                      ? '#F2F2F3'
                      : inBand
                        ? '#D71921'
                        : '#A1A1A6';
                    return (
                      <button
                        key={l}
                        type="button"
                        aria-label={`Layer ${l}`}
                        onClick={() => onSelectLayer(l)}
                        style={{
                          flex: 1,
                          height: '100%',
                          display: 'flex',
                          alignItems: 'flex-end',
                        }}
                      >
                        <span
                          style={{
                            width: '100%',
                            height: dots * 10,
                            backgroundImage: `radial-gradient(circle, ${color} 1.5px, transparent 2px)`,
                            backgroundSize: '100% 10px',
                          }}
                        />
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="inside-axis-mobile">
                <span style={{ position: 'absolute', left: 0 }}>0</span>
                <span
                  style={{
                    position: 'absolute',
                    left: `${((selectedLayer + 0.5) / nLayer) * 100}%`,
                    transform: 'translateX(-50%)',
                    color: 'var(--text-primary)',
                  }}
                >
                  {selectedLayer}
                </span>
                <span style={{ position: 'absolute', right: 0 }}>
                  {nLayer - 1}
                </span>
              </div>
            </section>

            <section className="inside-about-section">
              <span className="inside-section-title">
                What it was about to say
              </span>
              <div className="inside-about-grid">
                {checkpoints.map((cp) => {
                  const entry = nearestLensEntry(activeToken?.logitLens, cp);
                  const top = entry?.topTokens[0];
                  const word = top ? cleanTokenDisplay(top.text) : '—';
                  const isHighlighted =
                    cp === firstMatchCheckpoint ||
                    (firstMatchCheckpoint === -1 && cp === selectedLayer);
                  return (
                    <button
                      key={cp}
                      type="button"
                      className={`inside-about-card${isHighlighted ? ' active' : ''}`}
                      onClick={() => onSelectLayer(cp)}
                    >
                      <span className="inside-about-layer">Layer {cp}</span>
                      <span
                        className={`inside-about-word${cp >= checkpoints[2] ? ' primary' : ''}`}
                      >
                        {word}
                      </span>
                    </button>
                  );
                })}
              </div>
            </section>
          </>
        )}
      </main>

      <aside className="inspector-pane inside-pane">
        <div className="sheet-grabber" />

        <div className="inside-layer-head">
          <span
            style={{
              fontSize: 14,
              fontWeight: 500,
              color: 'var(--text-primary)',
            }}
          >
            Layer
          </span>
          <span className="inside-layer-num">{selectedLayer}</span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
          <div className="inside-probs">
            {(selectedLens?.topTokens.slice(0, 3) ?? []).map((tok, i) => (
              <div key={tok.id} className="inside-prob-row">
                <span
                  style={{
                    color:
                      i === 0
                        ? 'var(--text-primary)'
                        : 'var(--text-secondary)',
                    fontWeight: i === 0 ? 500 : 400,
                  }}
                >
                  {cleanTokenDisplay(tok.text)}
                </span>
                <span
                  className="inside-prob-pct"
                  style={{
                    color:
                      i === 0
                        ? 'var(--text-primary)'
                        : 'var(--text-secondary)',
                  }}
                >
                  {Math.round(tok.prob * 100)}%
                </span>
              </div>
            ))}
            {(!selectedLens || selectedLens.topTokens.length === 0) && (
              <span
                className={isTracing ? 'v3-busy-inline' : undefined}
                style={{ fontSize: 13, color: 'var(--text-muted)' }}
              >
                {isTracing ? (
                  <>
                    <Loader2 size={13} className="v3-spin" />
                    <span>Inspecting layers…</span>
                  </>
                ) : (
                  'No layer prediction yet'
                )}
              </span>
            )}
          </div>

          <div className="inside-stat-pair inside-desktop-only">
            <div className="inside-stat-card">
              <span className="inside-stat-label label-with-tip">
                <span>Follows dials</span>
                <InfoTip topic="follows-dials" />
              </span>
              <span className="inside-stat-num">
                {selectedLens
                  ? Math.abs(selectedLens.steeringAlignment).toFixed(2)
                  : '0.00'}
              </span>
            </div>
            <div className="inside-stat-card">
              <span className="inside-stat-label label-with-tip">
                <span>Activity</span>
                <InfoTip topic="layer-activity" />
              </span>
              <span className="inside-stat-num">
                {selectedTel
                  ? selectedTel.activationEnergy.toFixed(1)
                  : selectedLens
                    ? selectedLens.residualNorm.toFixed(1)
                    : '0.0'}
              </span>
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <span
            style={{
              fontSize: 13,
              color: 'var(--text-secondary)',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
            }}
          >
            <span>Run this layer</span>
            <InfoTip topic="layer-surgery" align="right" />
          </span>
          <div className="seg-pill" role="group" aria-label="Run this layer">
            {(['skip', 'once', 'twice'] as const).map((m) => (
              <button
                key={m}
                type="button"
                className={`seg-pill-btn${layerRunMode === m ? ' active' : ''}`}
                onClick={() => onSetLayerMode(selectedLayer, m)}
              >
                {m === 'skip' ? 'Skip' : m === 'once' ? 'Once' : 'Twice'}
              </button>
            ))}
          </div>
        </div>

        <div
          className="inside-desktop-only"
          style={{ display: 'flex', flexDirection: 'column', gap: 12 }}
        >
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              fontSize: 13,
            }}
          >
            <span
              style={{
                color: 'var(--text-secondary)',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
              }}
            >
              <span>Attention heads</span>
              <InfoTip topic="attention-heads" align="right" />
            </span>
            <span style={{ color: 'var(--text-muted)' }}>
              {layerMutedSet.size} muted
            </span>
          </div>

          <svg
            width="272"
            height={nHead > 16 ? 68 : 44}
            viewBox={`0 0 272 ${nHead > 16 ? 68 : 44}`}
            fill="none"
            aria-label="Attention heads"
          >
            {Array.from({ length: nHead }, (_, h) => {
              const col = h % 8;
              const row = Math.floor(h / 8);
              const cx = 12 + col * 35;
              const cy = 12 + row * 24;
              const isMuted = layerMutedSet.has(h);
              const isPeak = !isMuted && topHeadSet.has(h);
              return (
                <g
                  key={h}
                  style={{ cursor: 'pointer' }}
                  onClick={() => onToggleMuteHead(selectedLayer, h)}
                >
                  <title>
                    Head {h} {isMuted ? '(muted)' : '(active)'} — click to
                    toggle
                  </title>
                  <circle cx={cx} cy={cy} r="11" fill="transparent" />
                  {isMuted ? (
                    <circle
                      cx={cx}
                      cy={cy}
                      r="4.5"
                      fill="none"
                      stroke="#52525B"
                      strokeWidth="1.5"
                    />
                  ) : (
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isPeak ? 6 : 5}
                      fill={isPeak ? '#D71921' : '#F2F2F3'}
                    />
                  )}
                </g>
              );
            })}
          </svg>
        </div>

        <div
          className="inside-desktop-only"
          style={{ display: 'flex', flexDirection: 'column', gap: 10 }}
        >
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 10,
            }}
          >
            <span
              style={{
                fontSize: 13,
                color: 'var(--text-secondary)',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                whiteSpace: 'nowrap',
                flexShrink: 0,
              }}
            >
              <span>Where it came from</span>
              <InfoTip topic="dla" align="right" />
            </span>
            <span
              title={activeWord}
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: 12,
                color: 'var(--text-muted)',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
                maxWidth: 110,
              }}
            >
              &ldquo;{activeWord}&rdquo;
            </span>
          </div>

          <div
            style={{
              height: 8,
              borderRadius: 999,
              background: 'var(--bg-surface)',
              display: 'flex',
              gap: 2,
              overflow: 'hidden',
            }}
          >
            <div
              style={{
                width: `${attnPct}%`,
                background: 'var(--text-primary)',
                borderRadius: 999,
              }}
            />
            <div
              style={{
                flex: 1,
                background: 'var(--dot-neutral)',
                borderRadius: 999,
              }}
            />
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: 999,
                  background: 'var(--text-primary)',
                }}
              />
              <span style={{ fontSize: 13, color: 'var(--text-primary)' }}>
                Attention
              </span>
              <span
                style={{
                  fontFamily: 'var(--font-dot)',
                  fontSize: 14,
                  fontWeight: 600,
                  color: 'var(--text-primary)',
                }}
              >
                {attnPct}%
              </span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: 999,
                  background: 'var(--dot-neutral)',
                }}
              />
              <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                MLP
              </span>
              <span
                style={{
                  fontFamily: 'var(--font-dot)',
                  fontSize: 14,
                  fontWeight: 600,
                  color: 'var(--text-secondary)',
                }}
              >
                {mlpPct}%
              </span>
            </div>
          </div>
        </div>

        <div className="inside-desktop-only" style={{ flex: 1 }} />

        <div className="inside-reset-bar">
          <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
            {totalChanges} {totalChanges === 1 ? 'change' : 'changes'}
            {totalMutedHeads > 0 ? ` · ${totalMutedHeads} heads muted` : ''}
          </span>
          <button
            type="button"
            className="inside-reset-btn"
            disabled={totalChanges === 0}
            onClick={onResetAll}
          >
            <RotateCcw size={14} strokeWidth={2} />
            <span>Reset</span>
          </button>
        </div>
      </aside>
    </div>
  );
}
