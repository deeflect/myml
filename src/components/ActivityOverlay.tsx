import { AlertTriangle, Check, Loader2, X } from 'lucide-react';
import { useEffect, useState } from 'react';

export interface ActiveJobState {
  label: string;
  progressPct: number | null;
  startedAt: number;
}

export interface ToastItem {
  id: number;
  title: string;
  detail?: string;
  tone?: 'ok' | 'info' | 'warn';
}

export function ActivityOverlay({
  job,
  toasts,
  onDismissToast,
}: {
  job: ActiveJobState | null;
  toasts: ToastItem[];
  onDismissToast: (id: number) => void;
}) {
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (!job) return;
    setNow(Date.now());
    const id = window.setInterval(() => setNow(Date.now()), 100);
    return () => window.clearInterval(id);
  }, [job]);

  if (!job && toasts.length === 0) return null;

  const elapsedSec = job ? Math.max(0, (now - job.startedAt) / 1000) : 0;

  return (
    <div className="activity-overlay" aria-live="polite">
      {job && (
        <div className="activity-job-card" role="status">
          <div className="activity-job-row">
            <span className="v3-busy-inline" style={{ minWidth: 0 }}>
              <Loader2 size={14} className="v3-spin" color="var(--accent-red)" />
              <span className="activity-job-label">{job.label}</span>
            </span>
            <span className="activity-job-meta">
              {job.progressPct !== null ? `${job.progressPct}% · ` : ''}
              {elapsedSec.toFixed(1)}s
            </span>
          </div>
          <div className="progress-track">
            <div
              className={`progress-fill${job.progressPct === null ? ' indeterminate' : ''}`}
              style={
                job.progressPct !== null
                  ? { width: `${Math.max(4, job.progressPct)}%` }
                  : undefined
              }
            />
          </div>
        </div>
      )}

      {toasts.map((t) => (
        <div key={t.id} className="activity-toast" role="status">
          <span
            className={`activity-toast-icon${t.tone === 'warn' ? ' warn' : ''}`}
          >
            {t.tone === 'warn' ? (
              <AlertTriangle size={12} strokeWidth={2.2} />
            ) : (
              <Check size={12} strokeWidth={2.5} />
            )}
          </span>
          <div className="activity-toast-body">
            <span className="activity-toast-title">{t.title}</span>
            {t.detail && (
              <span className="activity-toast-detail">{t.detail}</span>
            )}
          </div>
          <button
            type="button"
            className="activity-toast-close"
            onClick={() => onDismissToast(t.id)}
            aria-label="Dismiss notification"
          >
            <X size={13} />
          </button>
        </div>
      ))}
    </div>
  );
}
