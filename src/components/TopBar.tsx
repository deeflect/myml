import {
  BookOpen,
  ChevronDown,
  Download,
  FlaskConical,
  MessageCircle,
  ScanEye,
  SlidersHorizontal,
} from 'lucide-react';

const MODE_TABS = [
  { id: 'chat', label: 'Chat', Icon: MessageCircle },
  { id: 'inside', label: 'Inside', Icon: ScanEye },
  { id: 'lab', label: 'Lab', Icon: FlaskConical },
  { id: 'guide', label: 'Learn', Icon: BookOpen },
] as const;

export type AppMode = 'chat' | 'inside' | 'lab' | 'guide';

interface TopBarProps {
  mode: AppMode;
  modelName: string;
  isModelReady: boolean;
  tokPerSec: number;
  mutatedWeightPct: number;
  onChangeMode: (mode: AppMode) => void;
  onOpenModelPicker: () => void;
  onClickChanged: () => void;
  onOpenSettings: () => void;
  onOpenExport: () => void;
}

export function TopBar({
  mode,
  modelName,
  isModelReady,
  tokPerSec,
  mutatedWeightPct,
  onChangeMode,
  onOpenModelPicker,
  onClickChanged,
  onOpenSettings,
  onOpenExport,
}: TopBarProps) {
  const displayModelName = modelName.replace(/\s+Instruct$/i, '');

  return (
    <header className="topbar">
      <div className="topbar-left">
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
          className="model-pill"
          onClick={onOpenModelPicker}
          title="Switch or load GGUF model"
        >
          <span className={`status-dot-6${isModelReady ? '' : ' off'}`} />
          <span className="model-pill-name">{displayModelName}</span>
          {tokPerSec > 0 && (
            <span className="model-pill-speed">{tokPerSec} t/s</span>
          )}
          <ChevronDown size={14} color="#8E8E96" strokeWidth={1.5} />
        </button>
      </div>

      <nav className="mode-switch-wrap" aria-label="Workspace">
        {MODE_TABS.map(({ id, label, Icon }) => (
          <button
            key={id}
            type="button"
            className={`mode-switch-btn${mode === id ? ' active' : ''}`}
            onClick={() => onChangeMode(id)}
          >
            <Icon size={14} strokeWidth={1.8} aria-hidden />
            <span>{label}</span>
          </button>
        ))}
      </nav>

      <div className="topbar-right">
        <button
          type="button"
          className="changed-pill"
          onClick={onClickChanged}
          title={
            mutatedWeightPct > 0
              ? 'View or restore changed weights'
              : 'Weight mutation counter'
          }
        >
          <span
            className={`status-dot-6${mutatedWeightPct > 0 ? '' : ' off'}`}
          />
          <span className="changed-pill-num">
            {mutatedWeightPct.toFixed(2)}%
          </span>
          <span className="changed-pill-label">changed</span>
        </button>

        <button
          type="button"
          className="topbar-icon-btn"
          onClick={onOpenSettings}
          aria-label="Settings"
          title="Generation settings"
        >
          <SlidersHorizontal size={16} strokeWidth={1.5} />
        </button>

        <button
          type="button"
          className="export-pill"
          onClick={onOpenExport}
          disabled={!isModelReady}
          data-umami-event="cta"
          data-umami-event-label="open_save"
        >
          <Download size={15} color="#F2F2F3" strokeWidth={1.5} />
          <span>Save</span>
        </button>
      </div>
    </header>
  );
}
