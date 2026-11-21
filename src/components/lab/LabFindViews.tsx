import { Loader2, Play, Plus, Search } from 'lucide-react';
import { useState } from 'react';
import type {
  ConceptNeuron,
  EmbeddingNeighbor,
  SVDAxis,
} from '../../engine/autopsy.ts';
import { InfoTip } from '../InfoTip.tsx';
import { LabMobilePicker, type LabToolId } from './LabIndex.tsx';

function cleanTok(s: string): string {
  const t = s.replace(/\n/g, '↵').trim();
  return t || '␣';
}

export interface ScoredTokenPair {
  word: string;
  logit: number;
}

/* ============================================================
   LAB › FIND › NEURONS
   ============================================================ */
export function LabNeuronsView({
  isReady,
  isBusy,
  activeTool,
  onSelectTool,
  query,
  neurons,
  neuronScales,
  getNeuronWordScores,
  onSearch,
  onScaleNeuron,
  onMountNeuron,
}: {
  isReady: boolean;
  isBusy: boolean;
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
  query: string;
  neurons: ConceptNeuron[];
  neuronScales: Record<string, 'mute' | 'normal' | 'boost'>;
  getNeuronWordScores: (neuron: ConceptNeuron) => {
    toward: ScoredTokenPair[];
    away: ScoredTokenPair[];
  };
  onSearch: (q: string) => void;
  onScaleNeuron: (
    layer: number,
    neuronIndex: number,
    mode: 'mute' | 'normal' | 'boost',
  ) => void;
  onMountNeuron: (neuron: ConceptNeuron) => void;
}) {
  const [inputVal, setInputVal] = useState(query || 'sorry');
  const [selectedIdx, setSelectedIdx] = useState(0);

  const safeIdx = Math.min(selectedIdx, Math.max(0, neurons.length - 1));
  const selected = neurons[safeIdx] ?? null;
  const selectedKey = selected
    ? `${selected.layer}:${selected.neuronIndex}`
    : '';
  const selectedScale = neuronScales[selectedKey] ?? 'normal';
  const scored = selected ? getNeuronWordScores(selected) : null;

  const submitSearch = (word?: string) => {
    const q = (word ?? inputVal).trim();
    if (!q || !isReady || isBusy) return;
    setInputVal(q);
    setSelectedIdx(0);
    onSearch(q);
  };

  return (
    <>
      <main className="lab-main">
        <LabMobilePicker activeTool={activeTool} onSelectTool={onSelectTool} />

        <form
          className="lab-mobile-search"
          onSubmit={(e) => {
            e.preventDefault();
            submitSearch();
          }}
        >
          <Search size={15} color="#8E8E96" strokeWidth={1.5} />
          <input
            value={inputVal}
            onChange={(e) => setInputVal(e.target.value)}
            placeholder="Search word…"
            aria-label="Search word"
          />
        </form>

        <div className="lab-stage-head">
          <span
            className="lab-stage-title"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <span>Neurons for &ldquo;{query || inputVal}&rdquo;</span>
            <InfoTip topic="neurons" />
          </span>
          <span className="lab-stage-meta">
            {isBusy ? 'Searching…' : `${neurons.length} found`}
          </span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column' }}>
          <div className="lab-table-head">
            <span style={{ width: 96 }}>Neuron</span>
            <span style={{ flex: 1 }}>Pushes toward</span>
            <span style={{ width: 180 }}>Pushes away</span>
            <span style={{ width: 48, textAlign: 'right' }}>Match</span>
          </div>

          {neurons.length === 0 ? (
            <div className="empty-hint">
              {isReady
                ? 'Type a word on the right and press Enter to find matching MLP neurons.'
                : 'Load a model to search neurons directly from its weights.'}
            </div>
          ) : (
            neurons.map((n, idx) => {
              const isSel = idx === safeIdx;
              const toward = n.promotedTokens.slice(0, 3).map(cleanTok);
              const away = n.suppressedTokens
                .slice(0, 3)
                .map(cleanTok)
                .join(', ');
              return (
                <button
                  key={`${n.layer}-${n.neuronIndex}`}
                  type="button"
                  className={`lab-table-row${isSel ? ' selected' : ''}`}
                  onClick={() => setSelectedIdx(idx)}
                >
                  <span
                    style={{
                      width: 96,
                      fontFamily: 'var(--font-mono)',
                      fontSize: 13,
                      color: isSel
                        ? 'var(--text-primary)'
                        : 'var(--text-secondary)',
                      flexShrink: 0,
                    }}
                  >
                    L{String(n.layer).padStart(2, '0')} ·{' '}
                    {String(n.neuronIndex).padStart(4, '0')}
                  </span>

                  <div
                    style={{
                      flex: 1,
                      display: 'flex',
                      gap: 6,
                      overflow: 'hidden',
                    }}
                  >
                    {toward.map((tok, ti) => (
                      <span
                        key={ti}
                        className={`lab-token-pill${ti === 2 ? ' lab-desktop-only' : ''}`}
                      >
                        {tok}
                      </span>
                    ))}
                  </div>

                  <span
                    className="lab-col-away"
                    style={{
                      width: 180,
                      fontSize: 13,
                      color: 'var(--text-muted)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                      flexShrink: 0,
                    }}
                  >
                    {away}
                  </span>

                  <span
                    style={{
                      width: 48,
                      textAlign: 'right',
                      fontFamily: 'var(--font-dot)',
                      fontSize: 16,
                      fontWeight: 600,
                      color: isSel
                        ? 'var(--text-primary)'
                        : 'var(--text-secondary)',
                      flexShrink: 0,
                    }}
                  >
                    {n.score.toFixed(2)}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </main>

      <aside className="inspector-pane">
        <div className="sheet-grabber" />

        <div
          className="lab-desktop-only"
          style={{ display: 'flex', flexDirection: 'column', gap: 10 }}
        >
          <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
            Word
          </span>
          <form
            className="v3-input-box strong"
            onSubmit={(e) => {
              e.preventDefault();
              submitSearch();
            }}
          >
            <Search size={15} color="#8E8E96" strokeWidth={1.5} />
            <input
              value={inputVal}
              onChange={(e) => setInputVal(e.target.value)}
              placeholder="sorry"
              aria-label="Search word"
            />
          </form>
          <div style={{ display: 'flex', gap: 6 }}>
            {['code', 'Paris', 'money'].map((chip) => (
              <button
                key={chip}
                type="button"
                className="chip-outline-28"
                disabled={!isReady || isBusy}
                onClick={() => submitSearch(chip)}
              >
                {chip}
              </button>
            ))}
          </div>
        </div>

        <div className="hairline-divider lab-desktop-only" />

        {selected ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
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
                    fontSize: 14,
                    fontWeight: 500,
                    color: 'var(--text-primary)',
                  }}
                >
                  Neuron
                </span>
                <span
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: 12,
                    color: 'var(--text-muted)',
                  }}
                >
                  Layer {selected.layer}
                </span>
              </div>
              <span
                style={{
                  fontFamily: 'var(--font-dot)',
                  fontSize: 28,
                  fontWeight: 600,
                  color: 'var(--text-primary)',
                  lineHeight: 1,
                }}
              >
                {selected.neuronIndex}
              </span>
            </div>

            {/* Desktop stacked Toward / Away */}
            <div
              className="lab-desktop-only"
              style={{ display: 'flex', flexDirection: 'column', gap: 8 }}
            >
              <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                Pushes toward
              </span>
              {(scored?.toward ?? []).slice(0, 3).map((item, i) => (
                <div
                  key={i}
                  style={{ display: 'flex', justifyContent: 'space-between' }}
                >
                  <span style={{ fontSize: 13, color: 'var(--text-primary)' }}>
                    {cleanTok(item.word)}
                  </span>
                  <span
                    style={{
                      fontFamily: 'var(--font-dot)',
                      fontSize: 14,
                      fontWeight: 600,
                      color: 'var(--text-primary)',
                    }}
                  >
                    +{Math.abs(item.logit).toFixed(1)}
                  </span>
                </div>
              ))}
            </div>

            <div
              className="lab-desktop-only"
              style={{ display: 'flex', flexDirection: 'column', gap: 8 }}
            >
              <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                Pushes away
              </span>
              {(scored?.away ?? []).slice(0, 2).map((item, i) => (
                <div
                  key={i}
                  style={{ display: 'flex', justifyContent: 'space-between' }}
                >
                  <span
                    style={{ fontSize: 13, color: 'var(--text-secondary)' }}
                  >
                    {cleanTok(item.word)}
                  </span>
                  <span
                    style={{
                      fontFamily: 'var(--font-dot)',
                      fontSize: 14,
                      fontWeight: 600,
                      color: 'var(--text-secondary)',
                    }}
                  >
                    −{Math.abs(item.logit).toFixed(1)}
                  </span>
                </div>
              ))}
            </div>

            {/* Mobile 2-col Toward | Away split (matches lab-mobile/board.jsx) */}
            <div className="lab-mobile-only" style={{ gap: 16 }}>
              <div
                style={{
                  flex: 1,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 8,
                }}
              >
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Toward
                </span>
                {(scored?.toward ?? []).slice(0, 2).map((item, i) => (
                  <div
                    key={i}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      fontSize: 14,
                      color: 'var(--text-primary)',
                    }}
                  >
                    <span>{cleanTok(item.word)}</span>
                    <span
                      style={{ fontFamily: 'var(--font-mono)', fontSize: 12 }}
                    >
                      +{Math.abs(item.logit).toFixed(1)}
                    </span>
                  </div>
                ))}
              </div>
              <div
                style={{ width: 1, background: 'var(--border-hairline)' }}
              />
              <div
                style={{
                  flex: 1,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 8,
                }}
              >
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Away
                </span>
                {(scored?.away ?? []).slice(0, 2).map((item, i) => (
                  <div
                    key={i}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      fontSize: 14,
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <span>{cleanTok(item.word)}</span>
                    <span
                      style={{ fontFamily: 'var(--font-mono)', fontSize: 12 }}
                    >
                      −{Math.abs(item.logit).toFixed(1)}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <span
                className="lab-desktop-only label-with-tip"
                style={{ fontSize: 13, color: 'var(--text-secondary)' }}
              >
                <span>Strength</span>
                <InfoTip topic="neuron-strength" />
              </span>
              <div className="seg-pill" role="group" aria-label="Strength">
                {(['mute', 'normal', 'boost'] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`seg-pill-btn${selectedScale === m ? ' active' : ''}`}
                    disabled={!isReady}
                    onClick={() =>
                      onScaleNeuron(selected.layer, selected.neuronIndex, m)
                    }
                  >
                    {m === 'mute' ? 'Mute' : m === 'normal' ? 'Normal' : 'Boost'}
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
            Select a neuron row to inspect and adjust its strength.
          </div>
        )}

        <div className="lab-desktop-only" style={{ flex: 1 }} />

        {selected ? (
          <button
            type="button"
            className="outline-pill-44"
            disabled={!isReady}
            onClick={() => onMountNeuron(selected)}
          >
            <Plus size={15} color="#F2F2F3" strokeWidth={1.5} />
            <span>Add as dial</span>
          </button>
        ) : (
          <button
            type="button"
            className="primary-red-pill"
            disabled={!isReady || isBusy || !inputVal.trim()}
            onClick={() => submitSearch()}
          >
            {isBusy ? (
              <Loader2 size={15} color="#F2F2F3" className="v3-spin" />
            ) : (
              <Play size={15} color="#F2F2F3" strokeWidth={1.5} />
            )}
            <span>{isBusy ? 'Searching…' : 'Find neurons'}</span>
          </button>
        )}
      </aside>
    </>
  );
}

/* ============================================================
   LAB › FIND › WEIGHT AXES (template: Neurons)
   ============================================================ */
export function LabWeightAxesView({
  isReady,
  isBusy,
  nLayer,
  activeTool,
  onSelectTool,
  svdLayer,
  axes,
  onExtractAxes,
  onMountAxis,
}: {
  isReady: boolean;
  isBusy: boolean;
  nLayer: number;
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
  svdLayer: number;
  axes: SVDAxis[];
  onExtractAxes: (layer: number) => void;
  onMountAxis: (axis: SVDAxis, layer: number) => void;
}) {
  const [layer, setLayer] = useState(svdLayer);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const selected = axes[Math.min(selectedIdx, Math.max(0, axes.length - 1))];

  return (
    <>
      <main className="lab-main">
        <LabMobilePicker activeTool={activeTool} onSelectTool={onSelectTool} />

        <div className="lab-stage-head">
          <span
            className="lab-stage-title"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <span>Weight axes at Layer {layer}</span>
            <InfoTip topic="weight-axes" />
          </span>
          <span className="lab-stage-meta">
            {isBusy ? 'Running SVD…' : `${axes.length} axes`}
          </span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column' }}>
          <div className="lab-table-head">
            <span style={{ width: 96 }}>Axis</span>
            <span style={{ flex: 1 }}>Pushes toward</span>
            <span style={{ width: 180 }}>Pushes away</span>
            <span style={{ width: 48, textAlign: 'right' }}>Sigma</span>
          </div>

          {axes.length === 0 ? (
            <div className="empty-hint">
              Pick a layer and run SVD to discover top principal weight axes.
            </div>
          ) : (
            axes.map((ax, idx) => {
              const isSel = idx === selectedIdx;
              return (
                <button
                  key={ax.axisIndex}
                  type="button"
                  className={`lab-table-row${isSel ? ' selected' : ''}`}
                  onClick={() => setSelectedIdx(idx)}
                >
                  <span
                    style={{
                      width: 96,
                      fontFamily: 'var(--font-mono)',
                      fontSize: 13,
                      color: isSel
                        ? 'var(--text-primary)'
                        : 'var(--text-secondary)',
                    }}
                  >
                    L{String(svdLayer).padStart(2, '0')} · #{ax.axisIndex + 1}
                  </span>
                  <div style={{ flex: 1, display: 'flex', gap: 6 }}>
                    {ax.positiveWords.slice(0, 3).map((w, i) => (
                      <span key={i} className="lab-token-pill">
                        {cleanTok(w)}
                      </span>
                    ))}
                  </div>
                  <span
                    className="lab-col-away"
                    style={{
                      width: 180,
                      fontSize: 13,
                      color: 'var(--text-muted)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {ax.negativeWords.slice(0, 3).map(cleanTok).join(', ')}
                  </span>
                  <span
                    style={{
                      width: 48,
                      textAlign: 'right',
                      fontFamily: 'var(--font-dot)',
                      fontSize: 16,
                      fontWeight: 600,
                    }}
                  >
                    {ax.singularValue.toFixed(1)}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </main>

      <aside className="inspector-pane">
        <div className="sheet-grabber" />

        <div className="v3-slider-row">
          <div className="v3-slider-head">
            <span className="v3-slider-label label-with-tip">
              <span>Layer</span>
              <InfoTip topic="svd-layer" />
            </span>
            <span className="v3-slider-val">{layer}</span>
          </div>
          <div className="v3-slider-track">
            <div className="v3-slider-rail" />
            <div
              className="v3-slider-fill"
              style={{
                left: 0,
                width: `${(layer / Math.max(1, nLayer - 1)) * 100}%`,
              }}
            />
            <div
              className="v3-slider-thumb"
              style={{
                left: `${(layer / Math.max(1, nLayer - 1)) * 100}%`,
              }}
            />
            <input
              type="range"
              className="v3-range-native"
              min={0}
              max={Math.max(0, nLayer - 1)}
              value={layer}
              onChange={(e) => setLayer(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="hairline-divider" />

        {selected && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'baseline',
              }}
            >
              <span style={{ fontSize: 14, fontWeight: 500 }}>
                Axis #{selected.axisIndex + 1}
              </span>
              <span
                style={{
                  fontFamily: 'var(--font-dot)',
                  fontSize: 22,
                  fontWeight: 600,
                }}
              >
                {selected.singularValue.toFixed(2)}
              </span>
            </div>
            <button
              type="button"
              className="outline-pill-44"
              disabled={!isReady}
              onClick={() => onMountAxis(selected, svdLayer)}
            >
              <Plus size={15} />
              <span>Add as dial</span>
            </button>
          </div>
        )}

        <div style={{ flex: 1 }} />

        <button
          type="button"
          className="primary-red-pill"
          disabled={!isReady || isBusy}
          onClick={() => onExtractAxes(layer)}
        >
          {isBusy ? (
            <Loader2 size={15} className="v3-spin" />
          ) : (
            <Play size={15} />
          )}
          <span>{isBusy ? 'Extracting…' : 'Extract axes'}</span>
        </button>
      </aside>
    </>
  );
}

/* ============================================================
   LAB › FIND › WORD MATH (template: Neurons)
   ============================================================ */
export function LabWordMathView({
  isReady,
  isBusy,
  activeTool,
  onSelectTool,
  neighbors,
  onProbe,
}: {
  isReady: boolean;
  isBusy: boolean;
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
  neighbors: EmbeddingNeighbor[];
  onProbe: (pos: string[], neg: string[]) => void;
}) {
  const [posInput, setPosInput] = useState('king, woman');
  const [negInput, setNegInput] = useState('man');
  const [selectedIdx, setSelectedIdx] = useState(0);

  const runProbe = (pStr = posInput, nStr = negInput) => {
    const pos = pStr
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const neg = nStr
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    if (pos.length === 0) return;
    setSelectedIdx(0);
    onProbe(pos, neg);
  };

  return (
    <>
      <main className="lab-main">
        <LabMobilePicker activeTool={activeTool} onSelectTool={onSelectTool} />

        <div className="lab-stage-head">
          <span
            className="lab-stage-title"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <span>Nearest words</span>
            <InfoTip topic="word-math" />
          </span>
          <span className="lab-stage-meta">
            {isBusy ? 'Probing…' : `${neighbors.length} found`}
          </span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column' }}>
          <div className="lab-table-head">
            <span style={{ width: 96 }}>Rank</span>
            <span style={{ flex: 1 }}>Word</span>
            <span style={{ width: 180 }}>Token ID</span>
            <span style={{ width: 48, textAlign: 'right' }}>Match</span>
          </div>

          {neighbors.length === 0 ? (
            <div className="empty-hint">
              Enter words to add and subtract in the model&rsquo;s embedding
              table.
            </div>
          ) : (
            neighbors.map((nb, idx) => {
              const isSel = idx === selectedIdx;
              return (
                <button
                  key={nb.tokenId}
                  type="button"
                  className={`lab-table-row${isSel ? ' selected' : ''}`}
                  onClick={() => setSelectedIdx(idx)}
                >
                  <span
                    style={{
                      width: 96,
                      fontFamily: 'var(--font-mono)',
                      fontSize: 13,
                      color: isSel
                        ? 'var(--text-primary)'
                        : 'var(--text-secondary)',
                    }}
                  >
                    #{String(idx + 1).padStart(2, '0')}
                  </span>
                  <div style={{ flex: 1, display: 'flex' }}>
                    <span className="lab-token-pill">{cleanTok(nb.text)}</span>
                  </div>
                  <span
                    className="lab-col-away"
                    style={{
                      width: 180,
                      fontFamily: 'var(--font-mono)',
                      fontSize: 12,
                      color: 'var(--text-muted)',
                    }}
                  >
                    {nb.tokenId}
                  </span>
                  <span
                    style={{
                      width: 48,
                      textAlign: 'right',
                      fontFamily: 'var(--font-dot)',
                      fontSize: 16,
                      fontWeight: 600,
                    }}
                  >
                    {nb.similarity.toFixed(2)}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </main>

      <aside className="inspector-pane">
        <div className="sheet-grabber" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>Add (+)</span>
              <InfoTip topic="word-math-ops" />
            </span>
            <div className="v3-input-box strong">
              <input
                value={posInput}
                onChange={(e) => setPosInput(e.target.value)}
                placeholder="king, woman"
              />
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>Subtract (−)</span>
              <InfoTip topic="word-math-ops" />
            </span>
            <div className="v3-input-box">
              <input
                value={negInput}
                onChange={(e) => setNegInput(e.target.value)}
                placeholder="man"
              />
            </div>
          </div>

          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="chip-outline-28"
              disabled={!isReady || isBusy}
              onClick={() => {
                setPosInput('king, woman');
                setNegInput('man');
                runProbe('king, woman', 'man');
              }}
            >
              king − man + woman
            </button>
            <button
              type="button"
              className="chip-outline-28"
              disabled={!isReady || isBusy}
              onClick={() => {
                setPosInput('Paris, Japan');
                setNegInput('France');
                runProbe('Paris, Japan', 'France');
              }}
            >
              Paris − France + Japan
            </button>
          </div>
        </div>

        <div style={{ flex: 1 }} />

        <button
          type="button"
          className="primary-red-pill"
          disabled={!isReady || isBusy || !posInput.trim()}
          onClick={() => runProbe()}
        >
          {isBusy ? (
            <Loader2 size={15} className="v3-spin" />
          ) : (
            <Play size={15} />
          )}
          <span>{isBusy ? 'Solving…' : 'Solve'}</span>
        </button>
      </aside>
    </>
  );
}
