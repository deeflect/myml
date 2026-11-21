import { ArrowRight, Loader2, Play, RotateCcw, Upload } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type {
  ActivationPatchResult,
  LoRAAdapter,
  SAEFeatureActivation,
  SteeringChannel,
  WandaPruneResult,
  WeightDegradeResult,
} from '../../engine/types.ts';
import { InfoTip } from '../InfoTip.tsx';
import { LabMobilePicker, type LabToolId } from './LabIndex.tsx';

export interface TransplantViewData {
  promptA: string;
  promptB: string;
  sourceTopWord: string;
  sourceTopProb: number;
  result: ActivationPatchResult;
  layerProfile: number[];
}

function cleanTok(s: string): string {
  const t = s.replace(/\n/g, '↵').trim();
  return t || '␣';
}

/* ============================================================
   LAB › EDIT › TRANSPLANT (exact lab-transplant-desktop)
   ============================================================ */
export function LabTransplantView({
  isReady,
  isBusy,
  nLayer,
  activeTool,
  onSelectTool,
  data,
  onRunPatch,
}: {
  isReady: boolean;
  isBusy: boolean;
  nLayer: number;
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
  data: TransplantViewData | null;
  onRunPatch: (promptA: string, promptB: string, start: number, end: number) => void;
}) {
  const [promptA, setPromptA] = useState('The capital of France is');
  const [promptB, setPromptB] = useState('The capital of Italy is');
  const [patchStart, setPatchStart] = useState(Math.round(nLayer * 0.44));
  const [patchEnd, setPatchEnd] = useState(Math.max(0, nLayer - 2));
  const [wordScope, setWordScope] = useState<'last' | 'all'>('last');
  const [movePart, setMovePart] = useState<'all' | 'attn' | 'mlp'>('all');
  const layerTrackRef = useRef<HTMLDivElement>(null);
  const draggingThumbRef = useRef<'start' | 'end' | null>(null);

  const updateLayerFromClientX = (
    clientX: number,
    thumb: 'start' | 'end',
  ) => {
    const el = layerTrackRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const t = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const l = Math.round(t * Math.max(0, nLayer - 1));
    if (thumb === 'start') {
      setPatchStart(Math.min(l, patchEnd));
    } else {
      setPatchEnd(Math.max(l, patchStart));
    }
  };

  const baseTop = data?.result.promptBBaseTop ?? [];
  const patchedTop = data?.result.promptBPatchedTop ?? [];

  // Build union top-3 comparison rows
  const tokenMap = new Map<
    number,
    { id: number; text: string; before: number; after: number }
  >();
  for (const t of patchedTop.slice(0, 3)) {
    tokenMap.set(t.id, {
      id: t.id,
      text: cleanTok(t.text),
      before: 0,
      after: t.prob,
    });
  }
  for (const t of baseTop.slice(0, 3)) {
    const ex = tokenMap.get(t.id);
    if (ex) ex.before = t.prob;
    else
      tokenMap.set(t.id, {
        id: t.id,
        text: cleanTok(t.text),
        before: t.prob,
        after: 0,
      });
  }
  const rows = Array.from(tokenMap.values())
    .sort((a, b) => Math.max(b.after, b.before) - Math.max(a.after, a.before))
    .slice(0, 3);

  const layerProfile =
    data?.layerProfile ?? new Array<number>(nLayer).fill(0);
  const startPct = (patchStart / Math.max(1, nLayer - 1)) * 100;
  const endPct = (patchEnd / Math.max(1, nLayer - 1)) * 100;

  return (
    <>
      <main className="lab-main">
        <LabMobilePicker activeTool={activeTool} onSelectTool={onSelectTool} />

        <div className="lab-stage-head">
          <span
            className="lab-stage-title"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <span>
              {data
                ? `Moving “${data.sourceTopWord}” into target prompt`
                : 'Activation transplant'}
            </span>
            <InfoTip topic="transplant" />
          </span>
          <span className="lab-stage-meta">
            Layers {patchStart}–{patchEnd} ·{' '}
            {wordScope === 'last' ? 'last word' : 'all words'}
          </span>
        </div>

        <div className="transplant-ab-row">
          <div className="lab-card-bordered" style={{ flex: 1 }}>
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              A · source
            </span>
            <span style={{ fontSize: 15, color: 'var(--text-primary)' }}>
              {data?.promptA ?? promptA}
            </span>
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: 12,
                color: 'var(--text-secondary)',
              }}
            >
              {data
                ? `says ${data.sourceTopWord} · ${Math.round(data.sourceTopProb * 100)}%`
                : 'Ready'}
            </span>
          </div>

          <ArrowRight
            size={20}
            color="#D71921"
            strokeWidth={1.5}
            style={{ flexShrink: 0 }}
          />

          <div className="lab-card-bordered" style={{ flex: 1 }}>
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              B · target
            </span>
            <span style={{ fontSize: 15, color: 'var(--text-primary)' }}>
              {data?.promptB ?? promptB}
            </span>
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: 12,
                color: 'var(--text-secondary)',
              }}
            >
              {baseTop[0]
                ? `says ${cleanTok(baseTop[0].text)} · ${Math.round(baseTop[0].prob * 100)}%`
                : 'Ready'}
            </span>
          </div>
        </div>

        <div className="lab-card-surface">
          <div
            className="transplant-bar-row"
            style={{ fontSize: 12, color: 'var(--text-muted)' }}
          >
            <span style={{ flex: 1 }}>What B says next</span>
            <span style={{ width: 220 }} className="lab-desktop-only">
              Before
            </span>
            <span style={{ width: 220 }} className="lab-desktop-only">
              After transplant
            </span>
          </div>

          {rows.length === 0 ? (
            <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>
              Click Transplant to move residual activations from A into B.
            </span>
          ) : (
            rows.map((r, i) => {
              const beforePct = Math.round(r.before * 100);
              const afterPct = Math.round(r.after * 100);
              const isWinner = i === 0;
              return (
                <div key={r.id} className="transplant-bar-row">
                  <span
                    style={{
                      flex: 1,
                      fontSize: 14,
                      fontWeight: isWinner ? 500 : 400,
                      color: isWinner
                        ? 'var(--text-primary)'
                        : 'var(--text-secondary)',
                    }}
                  >
                    {r.text}
                  </span>

                  <div className="transplant-bar-col">
                    <div className="transplant-bar-track">
                      <div
                        className="transplant-bar-fill"
                        style={{
                          width: `${Math.max(1, beforePct)}%`,
                          background:
                            beforePct >= 50
                              ? 'var(--text-primary)'
                              : 'var(--dot-neutral)',
                        }}
                      />
                    </div>
                    <span
                      style={{
                        width: 36,
                        textAlign: 'right',
                        fontFamily: 'var(--font-dot)',
                        fontSize: 14,
                        fontWeight: 600,
                        color:
                          beforePct >= 50
                            ? 'var(--text-primary)'
                            : 'var(--text-secondary)',
                      }}
                    >
                      {beforePct}%
                    </span>
                  </div>

                  <div className="transplant-bar-col">
                    <div className="transplant-bar-track">
                      <div
                        className="transplant-bar-fill"
                        style={{
                          width: `${Math.max(1, afterPct)}%`,
                          background: isWinner
                            ? 'var(--accent-red)'
                            : 'var(--dot-neutral)',
                        }}
                      />
                    </div>
                    <span
                      style={{
                        width: 36,
                        textAlign: 'right',
                        fontFamily: 'var(--font-dot)',
                        fontSize: 14,
                        fontWeight: 600,
                        color: isWinner
                          ? 'var(--text-primary)'
                          : 'var(--text-secondary)',
                      }}
                    >
                      {afterPct}%
                    </span>
                  </div>
                </div>
              );
            })
          )}
        </div>

        <div className="lab-card-surface">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              How much each layer carries from A
            </span>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                fontSize: 12,
                color: 'var(--text-muted)',
              }}
            >
              <span
                style={{
                  width: 10,
                  height: 10,
                  borderRadius: 'var(--radius-xs)',
                  background: 'var(--accent-red-dim)',
                  display: 'inline-block',
                }}
              />
              <span>Transplanted</span>
            </div>
          </div>

          <div style={{ position: 'relative', width: '100%', height: 96 }}>
            <div
              style={{
                position: 'absolute',
                left: `${(patchStart / nLayer) * 100}%`,
                width: `${((patchEnd - patchStart + 1) / nLayer) * 100}%`,
                top: -6,
                height: 108,
                borderRadius: 'var(--radius-control)',
                background: 'var(--accent-red-dim)',
                pointerEvents: 'none',
              }}
            />
            <div
              style={{
                position: 'relative',
                width: '100%',
                height: 96,
                display: 'flex',
                alignItems: 'flex-end',
                backgroundImage:
                  'radial-gradient(circle, var(--dot-off) 1px, transparent 1.5px)',
                backgroundSize: `${100 / nLayer}% 12px`,
              }}
            >
              {Array.from({ length: nLayer }, (_, l) => {
                const v = layerProfile[l] ?? 0;
                const dots = Math.round(v * 8);
                const inRange = l >= patchStart && l <= patchEnd;
                return (
                  <div
                    key={l}
                    style={{
                      flex: 1,
                      height: dots * 12,
                      backgroundImage: `radial-gradient(circle, ${inRange ? '#F2F2F3' : '#52525B'} 2px, transparent 2.5px)`,
                      backgroundSize: '100% 12px',
                    }}
                  />
                );
              })}
            </div>
          </div>

          <div
            style={{
              position: 'relative',
              width: '100%',
              height: 16,
              fontFamily: 'var(--font-mono)',
              fontSize: 12,
              color: 'var(--text-muted)',
            }}
          >
            <span style={{ position: 'absolute', left: 0 }}>0</span>
            <span
              style={{
                position: 'absolute',
                left: `${(patchStart / nLayer) * 100}%`,
                color: 'var(--text-primary)',
              }}
            >
              {patchStart}
            </span>
            <span
              style={{
                position: 'absolute',
                left: `${(patchEnd / nLayer) * 100}%`,
                color: 'var(--text-primary)',
              }}
            >
              {patchEnd}
            </span>
          </div>
        </div>
      </main>

      <aside className="inspector-pane">
        <div className="sheet-grabber" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Take from (A)
            </span>
            <div className="v3-input-box strong">
              <input
                value={promptA}
                onChange={(e) => setPromptA(e.target.value)}
              />
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Put into (B)
            </span>
            <div className="v3-input-box">
              <input
                value={promptB}
                onChange={(e) => setPromptB(e.target.value)}
              />
            </div>
          </div>
        </div>

        <div className="hairline-divider" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="v3-slider-row">
            <div className="v3-slider-head">
              <span className="v3-slider-label label-with-tip">
                <span>Layers</span>
                <InfoTip topic="transplant-layers" />
              </span>
              <span className="v3-slider-val">
                {patchStart} – {patchEnd}
              </span>
            </div>
            <div
              ref={layerTrackRef}
              className="v3-slider-track"
              onPointerDown={(e) => {
                const el = layerTrackRef.current;
                if (!el) return;
                const rect = el.getBoundingClientRect();
                const t = Math.max(
                  0,
                  Math.min(1, (e.clientX - rect.left) / rect.width),
                );
                const l = t * Math.max(1, nLayer - 1);
                const thumb: 'start' | 'end' =
                  Math.abs(l - patchStart) <= Math.abs(l - patchEnd)
                    ? 'start'
                    : 'end';
                draggingThumbRef.current = thumb;
                e.currentTarget.setPointerCapture(e.pointerId);
                updateLayerFromClientX(e.clientX, thumb);
              }}
              onPointerMove={(e) => {
                if (
                  !draggingThumbRef.current ||
                  !e.currentTarget.hasPointerCapture(e.pointerId)
                )
                  return;
                updateLayerFromClientX(e.clientX, draggingThumbRef.current);
              }}
              onPointerUp={() => {
                draggingThumbRef.current = null;
              }}
            >
              <div className="v3-slider-rail" />
              <div
                className="v3-slider-fill red"
                style={{
                  left: `${startPct}%`,
                  width: `${Math.max(2, endPct - startPct)}%`,
                }}
              />
              <div
                className="v3-slider-thumb"
                style={{ left: `${startPct}%` }}
              />
              <div className="v3-slider-thumb" style={{ left: `${endPct}%` }} />
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>Which word</span>
              <InfoTip topic="transplant-scope" />
            </span>
            <div className="seg-pill">
              <button
                type="button"
                className={`seg-pill-btn${wordScope === 'last' ? ' active' : ''}`}
                onClick={() => setWordScope('last')}
              >
                Last word
              </button>
              <button
                type="button"
                className={`seg-pill-btn${wordScope === 'all' ? ' active' : ''}`}
                onClick={() => setWordScope('all')}
              >
                All words
              </button>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>What to move</span>
              <InfoTip topic="transplant-part" />
            </span>
            <div className="seg-pill">
              {(
                [
                  ['all', 'Everything'],
                  ['attn', 'Attention'],
                  ['mlp', 'MLP'],
                ] as const
              ).map(([k, label]) => (
                <button
                  key={k}
                  type="button"
                  className={`seg-pill-btn${movePart === k ? ' active' : ''}`}
                  onClick={() => setMovePart(k)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div style={{ flex: 1 }} />

        <button
          type="button"
          className="primary-red-pill"
          disabled={!isReady || isBusy || !promptA.trim() || !promptB.trim()}
          onClick={() => onRunPatch(promptA, promptB, patchStart, patchEnd)}
        >
          {isBusy ? (
            <Loader2 size={15} className="v3-spin" />
          ) : (
            <Play size={15} />
          )}
          <span>{isBusy ? 'Transplanting…' : 'Transplant'}</span>
        </button>
      </aside>
    </>
  );
}

/* ============================================================
   LAB › EDIT › COMPRESS (template: Transplant)
   ============================================================ */
export function LabCompressView({
  isReady,
  isBusy,
  busyLabel,
  progressPct,
  activeTool,
  onSelectTool,
  activeBits,
  lastDegrade,
  lastPrune,
  onDegradeBits,
  onRunWanda,
  onRestoreWeights,
}: {
  isReady: boolean;
  isBusy: boolean;
  busyLabel?: string | null;
  progressPct?: number | null;
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
  activeBits: number;
  lastDegrade: WeightDegradeResult | null;
  lastPrune: WandaPruneResult | null;
  onDegradeBits: (bits: number) => void;
  onRunWanda: (sparsity: number, calib: string) => void;
  onRestoreWeights: () => void;
}) {
  const [bits, setBits] = useState(activeBits);
  const [sparsity, setSparsity] = useState(0.3);
  const [calib, setCalib] = useState(
    'Calendars are a graveyard of dead startups. Pick one painful workflow.',
  );

  useEffect(() => {
    setBits(activeBits);
  }, [activeBits]);

  return (
    <>
      <main className="lab-main">
        <LabMobilePicker activeTool={activeTool} onSelectTool={onSelectTool} />

        <div className="lab-stage-head">
          <span
            className="lab-stage-title"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <span>Compress model weights</span>
            <InfoTip topic="compress" />
          </span>
          <span className="lab-stage-meta">
            {isBusy && busyLabel ? (
              <span className="v3-busy-inline">
                <Loader2 size={13} className="v3-spin" />
                <span>{busyLabel}</span>
              </span>
            ) : (
              <>
                {activeBits}-bit ·{' '}
                {lastPrune
                  ? `${Math.round(lastPrune.actualSparsity * 100)}% pruned`
                  : '0% pruned'}
              </>
            )}
          </span>
        </div>

        <div className="sampling-stats-row">
          <div className="sampling-stat-card">
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Precision
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 22,
                fontWeight: 600,
              }}
            >
              {activeBits}-bit
            </span>
          </div>
          <div className="sampling-stat-card">
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Mean abs error
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 22,
                fontWeight: 600,
              }}
            >
              {lastDegrade ? lastDegrade.meanAbsError.toFixed(4) : '0.0000'}
            </span>
          </div>
          <div className="sampling-stat-card">
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Wanda zeroed
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 22,
                fontWeight: 600,
              }}
            >
              {lastPrune
                ? `${Math.round(lastPrune.actualSparsity * 100)}%`
                : '0%'}
            </span>
          </div>
        </div>

        <div className="lab-card-surface">
          <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
            {isBusy ? 'Working on GPU weights' : 'Last operation'}
          </span>
          {isBusy ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 10,
                }}
              >
                <span className="v3-busy-inline">
                  <Loader2 size={14} className="v3-spin" />
                  <span>{busyLabel ?? 'Updating weights…'}</span>
                </span>
                {progressPct != null && (
                  <span
                    style={{
                      fontFamily: 'var(--font-dot)',
                      fontSize: 14,
                      fontWeight: 600,
                      color: 'var(--text-primary)',
                    }}
                  >
                    {progressPct}%
                  </span>
                )}
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${Math.max(4, progressPct ?? 35)}%` }}
                />
              </div>
            </div>
          ) : (
            <span className="lab-stage-meta">
              {lastPrune
                ? `Pruned ${lastPrune.zeroedWeights.toLocaleString()} / ${lastPrune.totalScoredWeights.toLocaleString()} weights across ${lastPrune.layersModified} layers`
                : lastDegrade
                  ? `Crushed ${lastDegrade.layersModified} layers to ${lastDegrade.bits}-bit (${(lastDegrade.mutatedWeightFraction * 100).toFixed(1)}% weights changed)`
                  : 'Original Q8_0_A weights intact'}
            </span>
          )}
        </div>
      </main>

      <aside className="inspector-pane">
        <div className="sheet-grabber" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <span
            className="label-with-tip"
            style={{ fontSize: 13, color: 'var(--text-secondary)' }}
          >
            <span>Bit precision</span>
            <InfoTip topic="bit-precision" />
          </span>
          <div className="seg-pill">
            {[8, 4, 3, 2, 1].map((b) => (
              <button
                key={b}
                type="button"
                className={`seg-pill-btn${bits === b ? ' active' : ''}`}
                disabled={!isReady || isBusy}
                onClick={() => {
                  setBits(b);
                  if (b === 8) onRestoreWeights();
                  else onDegradeBits(b);
                }}
              >
                {isBusy && bits === b ? (
                  <Loader2 size={13} className="v3-spin" />
                ) : (
                  `${b}b`
                )}
              </button>
            ))}
          </div>
        </div>

        <div className="hairline-divider" />

        <div className="v3-slider-row">
          <div className="v3-slider-head">
            <span className="v3-slider-label label-with-tip">
              <span>Wanda pruning</span>
              <InfoTip topic="wanda-pruning" />
            </span>
            <span className="v3-slider-val">
              {Math.round(sparsity * 100)}%
            </span>
          </div>
          <div className="v3-slider-track">
            <div className="v3-slider-rail" />
            <div
              className="v3-slider-fill"
              style={{ left: 0, width: `${(sparsity / 0.7) * 100}%` }}
            />
            <div
              className="v3-slider-thumb"
              style={{ left: `${(sparsity / 0.7) * 100}%` }}
            />
            <input
              type="range"
              className="v3-range-native"
              min={0.05}
              max={0.7}
              step={0.05}
              value={sparsity}
              onChange={(e) => setSparsity(Number(e.target.value))}
            />
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <span
            className="label-with-tip"
            style={{ fontSize: 13, color: 'var(--text-secondary)' }}
          >
            <span>Calibration prompt</span>
            <InfoTip topic="calibration-prompt" />
          </span>
          <div className="v3-input-box">
            <input value={calib} onChange={(e) => setCalib(e.target.value)} />
          </div>
        </div>

        <div style={{ flex: 1 }} />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <button
            type="button"
            className="outline-pill-44"
            disabled={!isReady || isBusy}
            onClick={() => {
              setBits(8);
              onRestoreWeights();
            }}
          >
            {isBusy && bits === 8 ? (
              <Loader2 size={15} className="v3-spin" />
            ) : (
              <RotateCcw size={15} />
            )}
            <span>{isBusy && bits === 8 ? 'Restoring…' : 'Restore weights'}</span>
          </button>
          <button
            type="button"
            className="primary-red-pill"
            disabled={!isReady || isBusy}
            onClick={() => onRunWanda(sparsity, calib)}
          >
            {isBusy ? (
              <Loader2 size={15} className="v3-spin" />
            ) : (
              <Play size={15} />
            )}
            <span>{isBusy ? (busyLabel ?? 'Working…') : 'Prune weights'}</span>
          </button>
        </div>
      </aside>
    </>
  );
}

/* ============================================================
   LAB › EDIT › BLEND (template: Transplant)
   ============================================================ */
export function LabBlendView({
  isReady,
  activeTool,
  onSelectTool,
  channels,
  loraHistory,
  onBlendChannels,
  onApplyXYLive,
  onMergeLoRAs,
}: {
  isReady: boolean;
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
  channels: SteeringChannel[];
  loraHistory: LoRAAdapter[];
  onBlendChannels: (weights: number[], method: 'linear' | 'slerp') => void;
  onApplyXYLive: (weights: Array<{ id: string; weight: number }>) => void;
  onMergeLoRAs: (method: 'linear' | 'ties' | 'dare', density: number) => void;
}) {
  const [method, setMethod] = useState<'slerp' | 'linear'>('slerp');
  const [mixRatio, setMixRatio] = useState(0.5);
  const [padX, setPadX] = useState(0.32);
  const [padY, setPadY] = useState(0.28);
  const [mergeMethod, setMergeMethod] = useState<'linear' | 'ties' | 'dare'>(
    'ties',
  );
  const padRef = useRef<HTMLDivElement>(null);

  const corners = channels.slice(0, 4);
  const pair = channels.slice(0, 2);

  // Bilinear weights across up to 4 corner dials (TL, TR, BL, BR)
  const rawCornerWeights =
    corners.length >= 4
      ? [
          (1 - padX) * (1 - padY),
          padX * (1 - padY),
          (1 - padX) * padY,
          padX * padY,
        ]
      : corners.length === 3
        ? [(1 - padX) * (1 - padY), padX * (1 - padY), padY]
        : corners.length === 2
          ? [1 - padX, padX]
          : [1];
  const wSum = rawCornerWeights.reduce((a, b) => a + b, 0) || 1;
  const cornerWeights = rawCornerWeights.map((w) => w / wSum);

  const updatePadFromPointer = (clientX: number, clientY: number) => {
    const el = padRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
    setPadX(Math.round(nx * 20) / 20);
    setPadY(Math.round(ny * 20) / 20);
    setMixRatio(Math.round(nx * 20) / 20);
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
            <span>Blend dials &amp; adapters</span>
            <InfoTip topic="blend" />
          </span>
          <span className="lab-stage-meta">
            {method.toUpperCase()} · {loraHistory.length} adapters
          </span>
        </div>

        <div className="lab-card-surface" style={{ gap: 16 }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>2D XY personality pad</span>
              <InfoTip topic="xy-pad" />
            </span>
            <span className="lab-stage-meta">
              X {Math.round(padX * 100)} · Y {Math.round(padY * 100)}
            </span>
          </div>

          {pair.length < 2 ? (
            <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>
              Load a model with at least two dials to blend directions.
            </span>
          ) : (
            <>
              <div className="xy-pad-wrap">
                <div className="xy-pad-corners-row">
                  <span className="xy-corner-label">
                    {corners[0]?.label} · {Math.round(cornerWeights[0] * 100)}%
                  </span>
                  <span className="xy-corner-label">
                    {corners[1]?.label} · {Math.round(cornerWeights[1] * 100)}%
                  </span>
                </div>

                <div
                  ref={padRef}
                  className="xy-pad-surface"
                  role="slider"
                  tabIndex={0}
                  aria-label="2D XY personality pad"
                  aria-valuetext={`${corners.map((c, i) => `${c.label} ${Math.round(cornerWeights[i] * 100)}%`).join(', ')}`}
                  onPointerDown={(e) => {
                    e.currentTarget.setPointerCapture(e.pointerId);
                    updatePadFromPointer(e.clientX, e.clientY);
                  }}
                  onPointerMove={(e) => {
                    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
                    updatePadFromPointer(e.clientX, e.clientY);
                  }}
                  onKeyDown={(e) => {
                    const step = 0.05;
                    if (e.key === 'ArrowRight') {
                      e.preventDefault();
                      setPadX((v) => Math.min(1, Math.round((v + step) * 20) / 20));
                    } else if (e.key === 'ArrowLeft') {
                      e.preventDefault();
                      setPadX((v) => Math.max(0, Math.round((v - step) * 20) / 20));
                    } else if (e.key === 'ArrowDown') {
                      e.preventDefault();
                      setPadY((v) => Math.min(1, Math.round((v + step) * 20) / 20));
                    } else if (e.key === 'ArrowUp') {
                      e.preventDefault();
                      setPadY((v) => Math.max(0, Math.round((v - step) * 20) / 20));
                    }
                  }}
                >
                  <div className="xy-pad-cross-h" />
                  <div className="xy-pad-cross-v" />
                  <div
                    className="xy-pad-guide-h"
                    style={{ top: `${padY * 100}%` }}
                  />
                  <div
                    className="xy-pad-guide-v"
                    style={{ left: `${padX * 100}%` }}
                  />
                  <div
                    className="xy-pad-thumb"
                    style={{ left: `${padX * 100}%`, top: `${padY * 100}%` }}
                  >
                    <span className="xy-pad-thumb-core" />
                  </div>
                </div>

                {corners.length >= 3 && (
                  <div className="xy-pad-corners-row">
                    <span className="xy-corner-label">
                      {corners[2]?.label} · {Math.round(cornerWeights[2] * 100)}%
                    </span>
                    {corners[3] && (
                      <span className="xy-corner-label">
                        {corners[3].label} · {Math.round(cornerWeights[3] * 100)}%
                      </span>
                    )}
                  </div>
                )}
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {corners.map((c, idx) => (
                  <div key={c.id} className="transplant-bar-row">
                    <span style={{ flex: 1, fontSize: 13 }}>{c.label}</span>
                    <div
                      className="transplant-bar-track"
                      style={{ width: 120, flex: 'none' }}
                    >
                      <div
                        className="transplant-bar-fill"
                        style={{
                          width: `${Math.max(2, Math.round(cornerWeights[idx] * 100))}%`,
                          background:
                            cornerWeights[idx] >= 0.35
                              ? 'var(--accent-red)'
                              : 'var(--dot-neutral)',
                        }}
                      />
                    </div>
                    <span
                      style={{
                        width: 40,
                        textAlign: 'right',
                        fontFamily: 'var(--font-dot)',
                        fontSize: 15,
                        fontWeight: 600,
                      }}
                    >
                      {Math.round(cornerWeights[idx] * 100)}%
                    </span>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        {loraHistory.length >= 2 && (
          <div className="lab-card-surface">
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span
                className="label-with-tip"
                style={{ fontSize: 13, color: 'var(--text-secondary)' }}
              >
                <span>LoRA adapter merge ({loraHistory.length} available)</span>
                <InfoTip topic="ties-dare" />
              </span>
              <span className="lab-stage-meta">{mergeMethod.toUpperCase()}</span>
            </div>
            <div className="seg-pill">
              {(['linear', 'ties', 'dare'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`seg-pill-btn${mergeMethod === m ? ' active' : ''}`}
                  onClick={() => setMergeMethod(m)}
                >
                  {m.toUpperCase()}
                </button>
              ))}
            </div>
            <button
              type="button"
              className="outline-pill-44"
              disabled={!isReady}
              onClick={() => onMergeLoRAs(mergeMethod, 0.5)}
            >
              Merge top 2 LoRAs &amp; fuse
            </button>
          </div>
        )}
      </main>

      <aside className="inspector-pane">
        <div className="sheet-grabber" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <span
            className="label-with-tip"
            style={{ fontSize: 13, color: 'var(--text-secondary)' }}
          >
            <span>Interpolation</span>
            <InfoTip topic="slerp-linear" />
          </span>
          <div className="seg-pill">
            <button
              type="button"
              className={`seg-pill-btn${method === 'slerp' ? ' active' : ''}`}
              onClick={() => setMethod('slerp')}
            >
              SLERP
            </button>
            <button
              type="button"
              className={`seg-pill-btn${method === 'linear' ? ' active' : ''}`}
              onClick={() => setMethod('linear')}
            >
              Linear
            </button>
          </div>
        </div>

        <div className="v3-slider-row">
          <div className="v3-slider-head">
            <span className="v3-slider-label label-with-tip">
              <span>Mix balance</span>
              <InfoTip topic="mix-balance" />
            </span>
            <span className="v3-slider-val">
              {Math.round((1 - mixRatio) * 100)} / {Math.round(mixRatio * 100)}
            </span>
          </div>
          <div className="v3-slider-track">
            <div className="v3-slider-rail" />
            <div
              className="v3-slider-fill"
              style={{ left: 0, width: `${mixRatio * 100}%` }}
            />
            <div
              className="v3-slider-thumb"
              style={{ left: `${mixRatio * 100}%` }}
            />
            <input
              type="range"
              className="v3-range-native"
              min={0}
              max={1}
              step={0.05}
              value={mixRatio}
              onChange={(e) => {
                const v = Number(e.target.value);
                setMixRatio(v);
                setPadX(v);
              }}
            />
          </div>
        </div>

        <div style={{ flex: 1 }} />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <button
            type="button"
            className="outline-pill-44"
            disabled={!isReady || corners.length < 2}
            onClick={() =>
              onApplyXYLive(
                corners.map((c, idx) => ({
                  id: c.id,
                  weight: cornerWeights[idx],
                })),
              )
            }
          >
            <span>Apply XY live to dials</span>
          </button>
          <button
            type="button"
            className="primary-red-pill"
            disabled={!isReady || corners.length < 2}
            onClick={() => onBlendChannels(cornerWeights, method)}
          >
            <Play size={15} />
            <span>Blend into dial</span>
          </button>
        </div>
      </aside>
    </>
  );
}

/* ============================================================
   LAB › EDIT › FEATURES (SAE) (template: Transplant)
   ============================================================ */
export function LabFeaturesView({
  isReady,
  nLayer,
  activeTool,
  onSelectTool,
  saeStatus,
  features,
  clamps,
  onLoadFile,
  onLoadSynthetic,
  onInspect,
  onChangeClamp,
}: {
  isReady: boolean;
  nLayer: number;
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
  saeStatus: string | null;
  features: SAEFeatureActivation[];
  clamps: Record<number, number>;
  onLoadFile: (file: File, layer: number) => void;
  onLoadSynthetic: (layer: number) => void;
  onInspect: (probe: string) => void;
  onChangeClamp: (idx: number, val: number) => void;
}) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [layer, setLayer] = useState(Math.round(nLayer * 0.5));
  const [probe, setProbe] = useState(
    'Calendars are a graveyard of dead startups.',
  );

  return (
    <>
      <main className="lab-main">
        <LabMobilePicker activeTool={activeTool} onSelectTool={onSelectTool} />

        <div className="lab-stage-head">
          <span
            className="lab-stage-title"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <span>Sparse autoencoder features</span>
            <InfoTip topic="features" />
          </span>
          <span className="lab-stage-meta">{saeStatus ?? 'Not loaded'}</span>
        </div>

        <div className="lab-card-surface">
          {features.length > 0 && (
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
                <span>Active features &amp; clamp</span>
                <InfoTip topic="sae-clamp" />
              </span>
              <span>−3 to +3</span>
            </div>
          )}
          {features.length === 0 ? (
            <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>
              Load a .safetensors SAE or create a demo SAE on the right, then
              inspect a prompt.
            </span>
          ) : (
            features.slice(0, 8).map((feat) => {
              const clamp = clamps[feat.index] ?? 0;
              return (
                <div
                  key={feat.index}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 16,
                    padding: '6px 0',
                  }}
                >
                  <span
                    style={{
                      width: 90,
                      fontFamily: 'var(--font-mono)',
                      fontSize: 12,
                      color: 'var(--text-secondary)',
                    }}
                  >
                    #{feat.index}
                  </span>
                  <span
                    style={{
                      width: 56,
                      fontFamily: 'var(--font-dot)',
                      fontSize: 15,
                      fontWeight: 600,
                    }}
                  >
                    {feat.activation.toFixed(2)}
                  </span>
                  <input
                    type="range"
                    min={-3}
                    max={3}
                    step={0.2}
                    value={clamp}
                    onChange={(e) =>
                      onChangeClamp(feat.index, Number(e.target.value))
                    }
                    style={{ flex: 1, accentColor: '#D71921' }}
                    aria-label={`Clamp feature ${feat.index}`}
                  />
                  <span
                    style={{
                      width: 44,
                      textAlign: 'right',
                      fontFamily: 'var(--font-mono)',
                      fontSize: 12,
                    }}
                  >
                    {clamp > 0 ? `+${clamp.toFixed(1)}` : clamp.toFixed(1)}
                  </span>
                </div>
              );
            })
          )}
        </div>
      </main>

      <aside className="inspector-pane">
        <div className="sheet-grabber" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <span
            className="label-with-tip"
            style={{ fontSize: 13, color: 'var(--text-secondary)' }}
          >
            <span>Probe prompt</span>
            <InfoTip topic="sae-layer" />
          </span>
          <div className="v3-input-box strong">
            <input value={probe} onChange={(e) => setProbe(e.target.value)} />
          </div>
        </div>

        <div className="v3-slider-row">
          <div className="v3-slider-head">
            <span className="v3-slider-label label-with-tip">
              <span>Layer</span>
              <InfoTip topic="sae-layer" />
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

        <div style={{ display: 'flex', gap: 6 }}>
          <input
            ref={fileRef}
            type="file"
            accept=".safetensors"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onLoadFile(f, layer);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            className="chip-outline-28"
            disabled={!isReady}
            onClick={() => fileRef.current?.click()}
          >
            <Upload size={12} />
            <span>Load .safetensors</span>
          </button>
          <button
            type="button"
            className="chip-outline-28"
            disabled={!isReady}
            onClick={() => onLoadSynthetic(layer)}
          >
            Demo SAE
          </button>
        </div>

        <div style={{ flex: 1 }} />

        <button
          type="button"
          className="primary-red-pill"
          disabled={!isReady || !saeStatus || !probe.trim()}
          onClick={() => onInspect(probe)}
        >
          <Play size={15} />
          <span>Inspect features</span>
        </button>
      </aside>
    </>
  );
}
