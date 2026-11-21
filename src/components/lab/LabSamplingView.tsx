import { Play, Square } from 'lucide-react';
import { useState } from 'react';
import type { EntropyMetrics, SamplerConfig } from '../../engine/types.ts';
import { InfoTip } from '../InfoTip.tsx';
import { LabMobilePicker, type LabToolId } from './LabIndex.tsx';

export function LabSamplingView({
  isReady,
  isGenerating,
  activeTool,
  onSelectTool,
  sampler,
  banWords,
  magnetWords,
  entropyHistory,
  onChangeSampler,
  onChangeBanWords,
  onChangeMagnetWords,
  onGenerate,
  onStop,
}: {
  isReady: boolean;
  isGenerating: boolean;
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
  sampler: SamplerConfig;
  banWords: string;
  magnetWords: string;
  entropyHistory: Array<{ token: string; metrics: EntropyMetrics }>;
  onChangeSampler: (next: SamplerConfig) => void;
  onChangeBanWords: (val: string) => void;
  onChangeMagnetWords: (val: string) => void;
  onGenerate: (prompt: string) => void;
  onStop: () => void;
}) {
  const [prompt, setPrompt] = useState('Write a tagline for MyML');

  const total = entropyHistory.length;
  const counts = { flowing: 0, uncertain: 0, branching: 0, resampling: 0 };
  for (const item of entropyHistory) {
    counts[item.metrics.state]++;
  }
  const pct = (n: number) => (total > 0 ? Math.round((n / total) * 100) : 0);
  const branchesCount = counts.branching + counts.resampling;

  const temp = sampler.temperature ?? 0.7;
  const minP = sampler.minP ?? 0.05;
  const topNSigma = sampler.topNSigma ?? 1.0;
  const dryOn = (sampler.dryMultiplier ?? 0) > 0;
  const xtcOn = (sampler.xtcProbability ?? 0) > 0;

  // Prepare 32 columns for the uncertainty dot-bar chart
  const chartCols = 32;
  const visibleHist = entropyHistory.slice(0, chartCols);
  const maxEnt = Math.max(
    2.4,
    ...visibleHist.map((h) => h.metrics.entropy),
  );

  const branchLabels = visibleHist
    .map((h, i) => ({ word: h.token.trim(), i, state: h.metrics.state }))
    .filter(
      (x) =>
        (x.state === 'branching' || x.state === 'resampling') &&
        x.word.length > 0,
    )
    .slice(0, 3);

  return (
    <>
      <main className="lab-main">
        <LabMobilePicker activeTool={activeTool} onSelectTool={onSelectTool} />

        <div className="lab-stage-head">
          <span
            className="lab-stage-title"
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <span>{prompt || 'Sampling'}</span>
            <InfoTip topic="sampling" />
          </span>
          <span className="lab-stage-meta">
            {total} tokens · {branchesCount}{' '}
            {branchesCount === 1 ? 'branch' : 'branches'}
          </span>
        </div>

        <div className="sampling-output-card">
          {visibleHist.length === 0 ? (
            <span style={{ color: 'var(--text-muted)', fontSize: 15 }}>
              Click Generate to stream tokens with live entropy &amp; varentropy
              regime classification.
            </span>
          ) : (
            entropyHistory.map((item, idx) => {
              const st = item.metrics.state;
              const style: React.CSSProperties =
                st === 'branching' || st === 'resampling'
                  ? {
                      padding: '2px 4px',
                      borderRadius: 'var(--radius-xs)',
                      background: 'var(--accent-red)',
                    }
                  : st === 'uncertain'
                    ? {
                        padding: '2px 4px',
                        borderRadius: 'var(--radius-xs)',
                        background: 'var(--accent-red-dim)',
                      }
                    : {};
              return (
                <span key={idx} style={style}>
                  {item.token}
                </span>
              );
            })
          )}
        </div>

        <div className="sampling-stats-row">
          <div className="sampling-stat-card">
            <span
              className="label-with-tip"
              style={{ fontSize: 12, color: 'var(--text-muted)' }}
            >
              <span>Flowing</span>
              <InfoTip topic="entropix-states" />
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 22,
                fontWeight: 600,
              }}
            >
              {pct(counts.flowing)}%
            </span>
          </div>
          <div className="sampling-stat-card">
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Exploring
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 22,
                fontWeight: 600,
              }}
            >
              {pct(counts.uncertain)}%
            </span>
          </div>
          <div
            className={`sampling-stat-card${counts.branching > 0 ? ' highlight' : ''}`}
          >
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Branching
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 22,
                fontWeight: 600,
              }}
            >
              {pct(counts.branching)}%
            </span>
          </div>
          <div className="sampling-stat-card">
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Resampling
            </span>
            <span
              style={{
                fontFamily: 'var(--font-dot)',
                fontSize: 22,
                fontWeight: 600,
              }}
            >
              {pct(counts.resampling)}%
            </span>
          </div>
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
              How unsure it was, word by word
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
                  width: 8,
                  height: 8,
                  borderRadius: 999,
                  background: 'var(--accent-red)',
                  display: 'inline-block',
                }}
              />
              <span>Branched here</span>
            </div>
          </div>

          <div
            style={{
              width: '100%',
              height: 96,
              display: 'flex',
              alignItems: 'flex-end',
              backgroundImage:
                'radial-gradient(circle, var(--dot-off) 1px, transparent 1.5px)',
              backgroundSize: `${100 / chartCols}% 12px`,
            }}
          >
            {Array.from({ length: chartCols }, (_, i) => {
              const item = visibleHist[i];
              if (!item) return <div key={i} style={{ flex: 1, height: 0 }} />;
              const dots = Math.max(
                1,
                Math.min(8, Math.round((item.metrics.entropy / maxEnt) * 8)),
              );
              const color =
                item.metrics.state === 'branching' ||
                item.metrics.state === 'resampling'
                  ? '#D71921'
                  : item.metrics.state === 'uncertain'
                    ? '#F2F2F3'
                    : '#52525B';
              return (
                <div
                  key={i}
                  title={`${item.token} · H=${item.metrics.entropy.toFixed(2)} (${item.metrics.state})`}
                  style={{
                    flex: 1,
                    height: dots * 12,
                    backgroundImage: `radial-gradient(circle, ${color} 2px, transparent 2.5px)`,
                    backgroundSize: '100% 12px',
                  }}
                />
              );
            })}
          </div>

          <div
            style={{
              position: 'relative',
              width: '100%',
              height: 16,
              fontFamily: 'var(--font-mono)',
              fontSize: 12,
              color: 'var(--text-primary)',
            }}
          >
            {branchLabels.map((b) => (
              <span
                key={b.i}
                style={{
                  position: 'absolute',
                  left: `${((b.i + 0.5) / chartCols) * 100}%`,
                  transform: 'translateX(-50%)',
                }}
              >
                {b.word}
              </span>
            ))}
          </div>
        </div>
      </main>

      <aside className="inspector-pane">
        <div className="sheet-grabber" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
            Prompt
          </span>
          <div className="v3-input-box strong">
            <input value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          </div>
        </div>

        <div className="hairline-divider" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>Sampler</span>
              <InfoTip topic="entropix" />
            </span>
            <div className="seg-pill">
              <button
                type="button"
                className={`seg-pill-btn${!sampler.entropixEnabled ? ' active' : ''}`}
                onClick={() =>
                  onChangeSampler({ ...sampler, entropixEnabled: false })
                }
              >
                Standard
              </button>
              <button
                type="button"
                className={`seg-pill-btn${sampler.entropixEnabled ? ' active' : ''}`}
                onClick={() =>
                  onChangeSampler({ ...sampler, entropixEnabled: true })
                }
              >
                Entropix
              </button>
            </div>
          </div>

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
                <span>Min-P</span>
                <InfoTip topic="min-p" />
              </span>
              <span className="v3-slider-val">{minP.toFixed(2)}</span>
            </div>
            <div className="v3-slider-track">
              <div className="v3-slider-rail" />
              <div
                className="v3-slider-fill"
                style={{ left: 0, width: `${(minP / 0.25) * 100}%` }}
              />
              <div
                className="v3-slider-thumb"
                style={{ left: `${(minP / 0.25) * 100}%` }}
              />
              <input
                type="range"
                className="v3-range-native"
                min={0}
                max={0.25}
                step={0.01}
                value={minP}
                onChange={(e) =>
                  onChangeSampler({ ...sampler, minP: Number(e.target.value) })
                }
              />
            </div>
          </div>

          <div className="v3-slider-row">
            <div className="v3-slider-head">
              <span className="v3-slider-label label-with-tip">
                <span>Top-nσ</span>
                <InfoTip topic="top-n-sigma" />
              </span>
              <span className="v3-slider-val">{topNSigma.toFixed(1)}</span>
            </div>
            <div className="v3-slider-track">
              <div className="v3-slider-rail" />
              <div
                className="v3-slider-fill"
                style={{ left: 0, width: `${(topNSigma / 2) * 100}%` }}
              />
              <div
                className="v3-slider-thumb"
                style={{ left: `${(topNSigma / 2) * 100}%` }}
              />
              <input
                type="range"
                className="v3-range-native"
                min={0}
                max={2}
                step={0.1}
                value={topNSigma}
                onChange={(e) =>
                  onChangeSampler({
                    ...sampler,
                    topNSigma: Number(e.target.value),
                  })
                }
              />
            </div>
          </div>
        </div>

        <div className="hairline-divider" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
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
                <span>DRY</span>
                <InfoTip topic="dry-sampling" />
              </span>
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                Stops repeated phrases
              </span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={dryOn}
              className={`v3-toggle${dryOn ? ' on' : ''}`}
              onClick={() =>
                onChangeSampler({
                  ...sampler,
                  dryMultiplier: dryOn ? 0 : 0.8,
                })
              }
            >
              <span className="v3-toggle-thumb" />
            </button>
          </div>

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
                <span>XTC</span>
                <InfoTip topic="xtc-sampling" />
              </span>
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                Skips the most obvious word
              </span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={xtcOn}
              className={`v3-toggle${xtcOn ? ' on' : ''}`}
              onClick={() =>
                onChangeSampler({
                  ...sampler,
                  xtcProbability: xtcOn ? 0 : 0.5,
                })
              }
            >
              <span className="v3-toggle-thumb" />
            </button>
          </div>
        </div>

        <div className="hairline-divider" />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>Ban words (−∞)</span>
              <InfoTip topic="word-ban-magnet" />
            </span>
            <div className="v3-input-box">
              <input
                value={banWords}
                onChange={(e) => onChangeBanWords(e.target.value)}
                placeholder="sorry, AI, the"
                aria-label="Ban words"
              />
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <span
              className="label-with-tip"
              style={{ fontSize: 13, color: 'var(--text-secondary)' }}
            >
              <span>Magnet words (+4)</span>
              <InfoTip topic="word-ban-magnet" />
            </span>
            <div className="v3-input-box">
              <input
                value={magnetWords}
                onChange={(e) => onChangeMagnetWords(e.target.value)}
                placeholder="bold, sharp"
                aria-label="Magnet words"
              />
            </div>
          </div>
        </div>

        <div style={{ flex: 1 }} />

        <button
          type="button"
          className="primary-red-pill"
          disabled={!isReady || (!isGenerating && !prompt.trim())}
          onClick={() => (isGenerating ? onStop() : onGenerate(prompt))}
        >
          {isGenerating ? <Square size={14} fill="#F2F2F3" /> : <Play size={15} />}
          <span>{isGenerating ? 'Stop' : 'Generate'}</span>
        </button>
      </aside>
    </>
  );
}
