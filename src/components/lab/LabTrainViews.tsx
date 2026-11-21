import { Database, Download, Flame, GitMerge, Play, Plus, Upload } from 'lucide-react';
import { useRef, useState } from 'react';
import type {
  EvalReport,
  LoRAAdapter,
  LoRATrainPair,
  LoRATrainStep,
  SurpriseReport,
} from '../../engine/types.ts';
import { InfoTip } from '../InfoTip.tsx';
import { LabMobilePicker, type LabToolId } from './LabIndex.tsx';

export interface DatasetRowSurprise {
  rowIndex: number;
  prompt: string;
  target: string;
  report: SurpriseReport;
}

function nllBg(nll: number): string | undefined {
  if (nll >= 5.0) return 'var(--accent-red)';
  if (nll >= 3.2) return 'var(--accent-red-mid)';
  if (nll >= 1.8) return 'var(--accent-red-dim)';
  return undefined;
}

/* ============================================================
   LAB › TRAIN › DATASET (exact lab-dataset-desktop)
   ============================================================ */
export function LabDatasetView({
  isReady,
  isBusy,
  progressPct,
  activeTool,
  onSelectTool,
  datasetName,
  pairs,
  rowSurprises,
  evalReport,
  onUploadFile,
  onPasteText,
  onRunEval,
  onUseForFineTune,
}: {
  isReady: boolean;
  isBusy: boolean;
  progressPct: number | null;
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
  datasetName: string;
  pairs: LoRATrainPair[];
  rowSurprises: DatasetRowSurprise[];
  evalReport: EvalReport | null;
  onUploadFile: (file: File) => void;
  onPasteText: (raw: string) => void;
  onRunEval: (holdoutCount: number) => void;
  onUseForFineTune: () => void;
}) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [selectedRowIdx, setSelectedRowIdx] = useState(0);
  const [selectedEvalIdx, setSelectedEvalIdx] = useState(0);
  const [holdout, setHoldout] = useState<0 | 8 | 16>(8);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [pasteVal, setPasteVal] = useState('');

  const approxTokens = pairs.reduce(
    (acc, p) =>
      acc + Math.round((p.prompt.length + p.target.length) / 4),
    0,
  );

  const selectedSurprise =
    rowSurprises[Math.min(selectedRowIdx, Math.max(0, rowSurprises.length - 1))] ??
    null;

  const topSurprising = selectedSurprise
    ? [...selectedSurprise.report.tokens]
        .sort((a, b) => b.nll - a.nll)
        .slice(0, 3)
    : [];

  const evalItems = evalReport?.items ?? [];
  const evalMatched = evalItems.filter((it) => it.improved).length;
  const activeEvalItem =
    evalItems[Math.min(selectedEvalIdx, Math.max(0, evalItems.length - 1))] ??
    null;

  return (
    <>
      <main className="lab-main">
        <LabMobilePicker activeTool={activeTool} onSelectTool={onSelectTool} />

        <div className="lab-stage-head">
          <span
            className="lab-stage-title"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <span>Where the model is surprised</span>
            <InfoTip topic="dataset" />
          </span>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 16,
              fontSize: 12,
              color: 'var(--text-muted)',
            }}
          >
            <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <span
                style={{
                  width: 10,
                  height: 10,
                  background: 'var(--bg-elevated)',
                  borderRadius: 'var(--radius-xs)',
                }}
              />
              Expected
            </span>
            <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <span
                style={{
                  width: 10,
                  height: 10,
                  background: 'var(--accent-red)',
                  borderRadius: 'var(--radius-xs)',
                }}
              />
              Surprised
            </span>
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column' }}>
          <div
            style={{
              height: 32,
              padding: '0 12px',
              display: 'flex',
              alignItems: 'center',
              gap: 16,
              borderBottom: '1px solid var(--border-hairline)',
              fontSize: 12,
              color: 'var(--text-muted)',
            }}
          >
            <span style={{ width: 40, flexShrink: 0 }}>Row</span>
            <span style={{ flex: 1 }}>Answer, token by token</span>
            <span style={{ width: 56, flexShrink: 0, textAlign: 'right' }}>
              Surprise
            </span>
          </div>

          {rowSurprises.length === 0 ? (
            pairs.slice(0, 4).map((p, idx) => (
              <div key={idx} className="dataset-row">
                <span
                  style={{
                    width: 40,
                    flexShrink: 0,
                    fontFamily: 'var(--font-mono)',
                    fontSize: 13,
                    color: 'var(--text-secondary)',
                  }}
                >
                  #{String(idx + 1).padStart(2, '0')}
                </span>
                <span style={{ flex: 1, fontSize: 14, color: 'var(--text-secondary)' }}>
                  {p.target.trim()}
                </span>
                <span
                  style={{
                    width: 56,
                    flexShrink: 0,
                    textAlign: 'right',
                    fontFamily: 'var(--font-dot)',
                    fontSize: 16,
                    fontWeight: 600,
                    color: 'var(--text-muted)',
                  }}
                >
                  —
                </span>
              </div>
            ))
          ) : (
            rowSurprises.map((row, idx) => {
              const isSel = idx === selectedRowIdx;
              return (
                <button
                  key={row.rowIndex}
                  type="button"
                  className={`dataset-row${isSel ? ' selected' : ''}`}
                  onClick={() => setSelectedRowIdx(idx)}
                >
                  <span
                    style={{
                      width: 40,
                      flexShrink: 0,
                      fontFamily: 'var(--font-mono)',
                      fontSize: 13,
                      color: isSel
                        ? 'var(--text-primary)'
                        : 'var(--text-secondary)',
                    }}
                  >
                    #{String(row.rowIndex + 1).padStart(2, '0')}
                  </span>

                  <div
                    style={{
                      flex: 1,
                      display: 'flex',
                      flexWrap: 'wrap',
                      gap: 3,
                    }}
                  >
                    {row.report.tokens.slice(0, 24).map((tok, ti) => (
                      <span
                        key={ti}
                        className="dataset-tok"
                        style={{ background: nllBg(tok.nll) }}
                        title={`NLL ${tok.nll.toFixed(2)} · expected "${tok.topAlt.trim()}"`}
                      >
                        {tok.text.replace(/\n/g, '↵')}
                      </span>
                    ))}
                  </div>

                  <span
                    style={{
                      width: 56,
                      flexShrink: 0,
                      textAlign: 'right',
                      fontFamily: 'var(--font-dot)',
                      fontSize: 16,
                      fontWeight: 600,
                      color:
                        row.report.meanNll >= 2.0
                          ? 'var(--text-primary)'
                          : 'var(--text-secondary)',
                    }}
                  >
                    {row.report.meanNll.toFixed(1)}
                  </span>
                </button>
              );
            })
          )}
        </div>

        <div className="lab-card-surface" style={{ gap: 16 }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Eval on {evalItems.length || Math.min(pairs.length, holdout || 8)}{' '}
              held-out pairs
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 16,
                fontWeight: 600,
                color: 'var(--text-primary)',
              }}
            >
              {evalItems.length > 0
                ? `${evalMatched} of ${evalItems.length} match`
                : 'Not run yet'}
            </span>
          </div>

          <div style={{ display: 'flex', gap: 8 }}>
            {(evalItems.length > 0
              ? evalItems
              : Array.from({ length: 8 }, () => null)
            ).map((item, idx) => (
              <button
                key={idx}
                type="button"
                aria-label={`Eval pair ${idx + 1}`}
                disabled={!item}
                onClick={() => setSelectedEvalIdx(idx)}
                style={{
                  flex: 1,
                  height: 8,
                  borderRadius: 999,
                  background: !item
                    ? 'var(--bg-elevated)'
                    : item.improved
                      ? 'var(--semantic-ok)'
                      : 'var(--accent-red)',
                  opacity: item && idx === selectedEvalIdx ? 1 : 0.78,
                }}
              />
            ))}
          </div>

          {activeEvalItem && (
            <div style={{ display: 'flex', gap: 16 }}>
              <div
                style={{
                  flex: 1,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 4,
                }}
              >
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Expected · #{String(selectedEvalIdx + 1).padStart(2, '0')}
                </span>
                <span style={{ fontSize: 13, color: 'var(--text-primary)' }}>
                  {activeEvalItem.target.trim()}
                </span>
              </div>
              <div
                style={{
                  flex: 1,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 4,
                }}
              >
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Model perplexity
                </span>
                <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                  Base {activeEvalItem.basePpl.toFixed(1)} → Sculpted{' '}
                  {activeEvalItem.sculptedPpl.toFixed(1)} PPL (
                  {activeEvalItem.improved ? 'improved' : 'regressed'})
                </span>
              </div>
            </div>
          )}
        </div>
      </main>

      <aside className="inspector-pane">
        <div className="sheet-grabber" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
            Dataset
          </span>

          <div
            style={{
              padding: 12,
              borderRadius: 'var(--radius-control)',
              background: 'var(--bg-surface)',
              display: 'flex',
              alignItems: 'center',
              gap: 12,
            }}
          >
            <Database size={15} color="#A1A1A6" strokeWidth={1.5} />
            <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              <span
                style={{
                  fontSize: 13,
                  fontWeight: 500,
                  color: 'var(--text-primary)',
                }}
              >
                {datasetName}
              </span>
              <span className="lab-stage-meta">
                {pairs.length} rows ·{' '}
                {approxTokens >= 1000
                  ? `${(approxTokens / 1000).toFixed(1)}k`
                  : approxTokens}{' '}
                tokens
              </span>
            </div>
          </div>

          <input
            ref={fileRef}
            type="file"
            accept=".jsonl,.json,.csv,.txt"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onUploadFile(f);
              e.target.value = '';
            }}
          />

          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="chip-outline-28"
              onClick={() => fileRef.current?.click()}
            >
              Replace file
            </button>
            <button
              type="button"
              className="chip-outline-28"
              onClick={() => setPasteOpen((v) => !v)}
            >
              Paste text
            </button>
          </div>

          {pasteOpen && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <textarea
                className="v3-textarea"
                placeholder='{"prompt":"...","target":"..."}'
                value={pasteVal}
                onChange={(e) => setPasteVal(e.target.value)}
              />
              <button
                type="button"
                className="chip-outline-28"
                onClick={() => {
                  if (pasteVal.trim()) {
                    onPasteText(pasteVal);
                    setPasteOpen(false);
                    setPasteVal('');
                  }
                }}
              >
                Load pasted text
              </button>
            </div>
          )}
        </div>

        <div className="hairline-divider" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <div style={{ display: 'flex', flexDirection: 'column' }}>
              <span style={{ fontSize: 14, fontWeight: 500 }}>
                Row {selectedSurprise ? selectedSurprise.rowIndex + 1 : 1}
              </span>
              <span className="lab-stage-meta label-with-tip">
                <span>avg nats per token</span>
                <InfoTip topic="surprise-nll" />
              </span>
            </div>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 28,
                fontWeight: 600,
                lineHeight: 1,
              }}
            >
              {selectedSurprise
                ? selectedSurprise.report.meanNll.toFixed(1)
                : '—'}
            </span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Most surprising
            </span>
            {topSurprising.length === 0 ? (
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                Run eval to score tokens
              </span>
            ) : (
              topSurprising.map((tok, i) => (
                <div
                  key={i}
                  style={{ display: 'flex', justifyContent: 'space-between' }}
                >
                  <span style={{ fontSize: 13, color: 'var(--text-primary)' }}>
                    {tok.text.trim() || '␣'}
                  </span>
                  <span
                    style={{
                      fontFamily: 'var(--font-dot)',
                      fontSize: 14,
                      fontWeight: 600,
                    }}
                  >
                    {tok.nll.toFixed(1)}
                  </span>
                </div>
              ))
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>Hold out for eval</span>
              <InfoTip topic="eval-holdout" />
            </span>
            <div className="seg-pill">
              {(
                [
                  [0, 'None'],
                  [8, '8 pairs'],
                  [16, '16 pairs'],
                ] as const
              ).map(([val, label]) => (
                <button
                  key={val}
                  type="button"
                  className={`seg-pill-btn${holdout === val ? ' active' : ''}`}
                  onClick={() => setHoldout(val)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div style={{ flex: 1 }} />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <button
            type="button"
            className="outline-pill-44"
            disabled={pairs.length === 0}
            onClick={onUseForFineTune}
          >
            Use for fine-tune
          </button>
          <button
            type="button"
            className="primary-red-pill"
            disabled={!isReady || isBusy || pairs.length === 0}
            onClick={() => onRunEval(holdout || 8)}
          >
            <Play size={15} />
            <span>
              {isBusy
                ? progressPct !== null
                  ? `Running ${progressPct}%`
                  : 'Running…'
                : 'Run eval'}
            </span>
          </button>
        </div>
      </aside>
    </>
  );
}

/* ============================================================
   LAB › TRAIN › FINE-TUNE (exact lab-fine-tune-desktop)
   ============================================================ */
export function LabFineTuneView({
  isReady,
  isTraining,
  activeTool,
  onSelectTool,
  pairs,
  stepsHistory,
  adapter,
  isFused,
  onUpdatePairs,
  onImportPairsFile,
  onTrain,
  onFuse,
  onDownloadSafetensors,
}: {
  isReady: boolean;
  isTraining: boolean;
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
  pairs: LoRATrainPair[];
  stepsHistory: LoRATrainStep[];
  adapter: LoRAAdapter | null;
  isFused: boolean;
  onUpdatePairs: (next: LoRATrainPair[]) => void;
  onImportPairsFile: (file: File) => void;
  onTrain: (
    pairs: LoRATrainPair[],
    opts: { rank: number; steps: number; learningRate: number },
  ) => void;
  onFuse: () => void;
  onDownloadSafetensors: () => void;
}) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [rank, setRank] = useState(8);
  const [steps, setSteps] = useState(200);
  const [lrPreset, setLrPreset] = useState<'gentle' | 'normal' | 'fast'>(
    'normal',
  );
  const [editingIdx, setEditingIdx] = useState<number | null>(null);

  const lrValue =
    lrPreset === 'gentle' ? 0.01 : lrPreset === 'normal' ? 0.02 : 0.04;

  const firstLoss = stepsHistory[0]?.loss;
  const lastStep = stepsHistory[stepsHistory.length - 1];
  const progressPct =
    isTraining && lastStep
      ? Math.round((lastStep.step / Math.max(1, lastStep.totalSteps)) * 100)
      : null;

  const maxY = Math.max(4.0, firstLoss ?? 4.0);
  const adapterParams = adapter
    ? adapter.layers.reduce((acc, l) => acc + l.A.length + l.B.length, 0)
    : 0;
  const adapterMB = ((adapterParams * 4) / (1024 * 1024)).toFixed(1);
  const weightsTouchedPct = adapter
    ? Math.max(0.01, (adapterParams / 360_000_000) * 100).toFixed(2)
    : '0.00';

  // Downsample up to 62 dots across the 228px dot grid
  const maxDots = 62;
  const plotted: LoRATrainStep[] = [];
  if (stepsHistory.length <= maxDots) {
    plotted.push(...stepsHistory);
  } else {
    for (let i = 0; i < maxDots; i++) {
      const idx = Math.round(
        (i / (maxDots - 1)) * (stepsHistory.length - 1),
      );
      plotted.push(stepsHistory[idx]);
    }
  }

  const elapsedSec = lastStep ? Math.round(lastStep.elapsedMs / 1000) : 0;
  const elapsedLabel = `${Math.floor(elapsedSec / 60)}:${String(elapsedSec % 60).padStart(2, '0')}`;

  return (
    <>
      <main className="lab-main">
        <LabMobilePicker activeTool={activeTool} onSelectTool={onSelectTool} />

        <div className="lab-stage-head">
          <span
            className="lab-stage-title"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <span>Fine-tune on {pairs.length} pairs</span>
            <InfoTip topic="finetune" />
          </span>
          <span className="lab-stage-meta">
            {isTraining && lastStep
              ? `Step ${lastStep.step} / ${lastStep.totalSteps}`
              : lastStep
                ? `Done · ${lastStep.totalSteps} steps · ${elapsedLabel}`
                : 'Ready'}
          </span>
        </div>

        <div className="lab-card-surface">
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
              <span>Loss, step by step</span>
              <InfoTip topic="training-loss" />
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 14,
                fontWeight: 600,
                color: 'var(--text-primary)',
              }}
            >
              {firstLoss !== undefined && lastStep
                ? `${firstLoss.toFixed(2)} → ${lastStep.loss.toFixed(2)}`
                : '—'}
            </span>
          </div>

          <div style={{ display: 'flex', gap: 12 }}>
            <div
              style={{
                width: 28,
                height: 228,
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between',
                fontFamily: 'var(--font-mono)',
                fontSize: 12,
                color: 'var(--text-muted)',
                textAlign: 'right',
                flexShrink: 0,
              }}
            >
              <span>{maxY.toFixed(1)}</span>
              <span>{(maxY / 2).toFixed(1)}</span>
              <span>0</span>
            </div>

            <div
              style={{
                position: 'relative',
                flex: 1,
                height: 228,
                backgroundImage:
                  'radial-gradient(circle, var(--dot-off) 1px, transparent 1.5px)',
                backgroundSize: '12px 12px',
              }}
            >
              {plotted.map((pt, idx) => {
                const xPct =
                  plotted.length <= 1
                    ? 0
                    : (idx / (plotted.length - 1)) * 98;
                const yRatio = Math.max(0, Math.min(1, 1 - pt.loss / maxY));
                const topPx = Math.round(yRatio * 216) + 4;
                const isLast = idx === plotted.length - 1;
                return (
                  <div
                    key={idx}
                    style={{
                      position: 'absolute',
                      left: `${xPct}%`,
                      top: topPx,
                      width: 4,
                      height: 4,
                      borderRadius: 999,
                      background: isLast
                        ? 'var(--accent-red)'
                        : 'var(--text-primary)',
                    }}
                  />
                );
              })}
            </div>
          </div>

          <div
            style={{
              marginLeft: 40,
              display: 'flex',
              justifyContent: 'space-between',
              fontFamily: 'var(--font-mono)',
              fontSize: 12,
              color: 'var(--text-muted)',
            }}
          >
            <span>0</span>
            <span>{Math.round(steps / 2)}</span>
            <span>{steps}</span>
          </div>
        </div>

        <div className="sampling-stats-row">
          <div className="sampling-stat-card">
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Final loss
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 22,
                fontWeight: 600,
              }}
            >
              {lastStep ? lastStep.loss.toFixed(2) : '—'}
            </span>
          </div>
          <div className="sampling-stat-card">
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Weights touched
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 22,
                fontWeight: 600,
              }}
            >
              {weightsTouchedPct}%
            </span>
          </div>
          <div className="sampling-stat-card">
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Adapter size
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 22,
                fontWeight: 600,
              }}
            >
              {adapter ? `${adapterMB} MB` : '—'}
            </span>
          </div>
        </div>

        <div className="finetune-adapter-card">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 12,
              minWidth: 0,
            }}
          >
            <span
              style={{
                width: 8,
                height: 8,
                borderRadius: 999,
                background: adapter ? 'var(--semantic-ok)' : 'var(--dot-off)',
                flexShrink: 0,
              }}
            />
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: 2,
                minWidth: 0,
              }}
            >
              <span style={{ fontSize: 14, fontWeight: 500 }}>
                {adapter
                  ? `myml-lora · Rank ${adapter.rank}`
                  : `LoRA · Rank ${rank}`}
              </span>
              <span className="lab-stage-meta">
                {isFused
                  ? `Fused · ${adapter?.layers.length ?? 0} matrices`
                  : adapter
                    ? `Ready · lm_head · not fused`
                    : 'Not trained yet'}
              </span>
            </div>
          </div>

          <div style={{ display: 'flex', gap: 8, flexShrink: 0 }}>
            <button
              type="button"
              className="pill-btn-36-outline"
              disabled={!adapter}
              onClick={onDownloadSafetensors}
            >
              <Download size={15} strokeWidth={1.5} />
              <span>.safetensors</span>
            </button>
            <button
              type="button"
              className="pill-btn-36-elevated"
              disabled={!adapter || isFused}
              onClick={onFuse}
            >
              <GitMerge size={15} strokeWidth={1.5} />
              <span>{isFused ? 'Fused' : 'Fuse into model'}</span>
            </button>
          </div>
        </div>
      </main>

      <aside className="inspector-pane">
        <div className="sheet-grabber" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Training pairs
            </span>
            <span className="lab-stage-meta">{pairs.length}</span>
          </div>

          {pairs.slice(0, 3).map((pair, idx) =>
            editingIdx === idx ? (
              <div
                key={idx}
                className="pair-preview-card"
                style={{ gap: 6 }}
              >
                <div className="v3-input-box">
                  <input
                    value={pair.prompt}
                    onChange={(e) =>
                      onUpdatePairs(
                        pairs.map((p, i) =>
                          i === idx ? { ...p, prompt: e.target.value } : p,
                        ),
                      )
                    }
                    placeholder="Prompt"
                  />
                </div>
                <div className="v3-input-box">
                  <input
                    value={pair.target}
                    onChange={(e) =>
                      onUpdatePairs(
                        pairs.map((p, i) =>
                          i === idx ? { ...p, target: e.target.value } : p,
                        ),
                      )
                    }
                    placeholder="Target"
                  />
                </div>
                <button
                  type="button"
                  className="chip-outline-28"
                  onClick={() => setEditingIdx(null)}
                >
                  Done
                </button>
              </div>
            ) : (
              <button
                key={idx}
                type="button"
                className="pair-preview-card"
                onClick={() => setEditingIdx(idx)}
              >
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  {pair.prompt || 'Untitled prompt'}
                </span>
                <span style={{ fontSize: 13, color: 'var(--text-primary)' }}>
                  {pair.target.trim() || 'Empty target'}
                </span>
              </button>
            ),
          )}

          <input
            ref={fileRef}
            type="file"
            accept=".jsonl,.json,.csv,.txt"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onImportPairsFile(f);
              e.target.value = '';
            }}
          />

          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="chip-outline-28"
              onClick={() => {
                const next = [...pairs, { prompt: '', target: '' }];
                onUpdatePairs(next);
                setEditingIdx(Math.min(2, next.length - 1));
              }}
            >
              <Plus size={13} />
              <span>Add pair</span>
            </button>
            <button
              type="button"
              className="chip-outline-28"
              onClick={() => fileRef.current?.click()}
            >
              <Upload size={13} />
              <span>Import .jsonl</span>
            </button>
          </div>
        </div>

        <div className="hairline-divider" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>Rank</span>
              <InfoTip topic="lora-rank" />
            </span>
            <div className="seg-pill">
              {[2, 4, 8].map((r) => (
                <button
                  key={r}
                  type="button"
                  className={`seg-pill-btn${rank === r ? ' active' : ''}`}
                  onClick={() => setRank(r)}
                >
                  {r}
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>Steps</span>
              <InfoTip topic="lora-steps" />
            </span>
            <div className="seg-pill">
              {[100, 200, 400].map((s) => (
                <button
                  key={s}
                  type="button"
                  className={`seg-pill-btn${steps === s ? ' active' : ''}`}
                  onClick={() => setSteps(s)}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>Learning rate</span>
              <InfoTip topic="learning-rate" />
            </span>
            <div className="seg-pill">
              {(
                [
                  ['gentle', 'Gentle'],
                  ['normal', 'Normal'],
                  ['fast', 'Fast'],
                ] as const
              ).map(([k, label]) => (
                <button
                  key={k}
                  type="button"
                  className={`seg-pill-btn${lrPreset === k ? ' active' : ''}`}
                  onClick={() => setLrPreset(k)}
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
          disabled={
            !isReady ||
            isTraining ||
            pairs.every((p) => !p.prompt.trim() || !p.target.trim())
          }
          onClick={() =>
            onTrain(
              pairs.filter((p) => p.prompt.trim() && p.target.trim()),
              { rank, steps, learningRate: lrValue },
            )
          }
        >
          <Flame size={15} />
          <span>
            {isTraining
              ? progressPct !== null
                ? `Burning ${progressPct}%`
                : 'Burning…'
              : 'Burn into LoRA'}
          </span>
        </button>
      </aside>
    </>
  );
}
