import {
  Activity,
  Blend,
  Brain,
  Calculator,
  ChevronDown,
  Database,
  Flame,
  Layers,
  Microscope,
  Scissors,
  Sigma,
} from 'lucide-react';
import { useState } from 'react';

export type LabToolId =
  | 'neurons'
  | 'weight-axes'
  | 'word-math'
  | 'transplant'
  | 'compress'
  | 'blend'
  | 'features'
  | 'sampling'
  | 'dataset'
  | 'fine-tune';

export interface LabToolDef {
  id: LabToolId;
  group: 'Find' | 'Edit' | 'Generate' | 'Train';
  label: string;
}

export const LAB_TOOLS: LabToolDef[] = [
  { id: 'neurons', group: 'Find', label: 'Neurons' },
  { id: 'weight-axes', group: 'Find', label: 'Weight axes' },
  { id: 'word-math', group: 'Find', label: 'Word math' },
  { id: 'transplant', group: 'Edit', label: 'Transplant' },
  { id: 'compress', group: 'Edit', label: 'Compress' },
  { id: 'blend', group: 'Edit', label: 'Blend' },
  { id: 'features', group: 'Edit', label: 'Features' },
  { id: 'sampling', group: 'Generate', label: 'Sampling' },
  { id: 'dataset', group: 'Train', label: 'Dataset' },
  { id: 'fine-tune', group: 'Train', label: 'Fine-tune' },
];

const GROUPS: Array<LabToolDef['group']> = ['Find', 'Edit', 'Generate', 'Train'];

export function LabToolIcon({
  id,
  active,
  size = 15,
}: {
  id: LabToolId;
  active: boolean;
  size?: number;
}) {
  const color = active ? '#D71921' : '#8E8E96';
  const props = { size, color, strokeWidth: 1.5 };
  switch (id) {
    case 'neurons':
      return <Microscope {...props} />;
    case 'weight-axes':
      return <Sigma {...props} />;
    case 'word-math':
      return <Calculator {...props} />;
    case 'transplant':
      return <Brain {...props} />;
    case 'compress':
      return <Scissors {...props} />;
    case 'blend':
      return <Blend {...props} />;
    case 'features':
      return <Layers {...props} />;
    case 'sampling':
      return <Activity {...props} />;
    case 'dataset':
      return <Database {...props} />;
    case 'fine-tune':
      return <Flame {...props} />;
  }
}

export function LabDesktopIndex({
  activeTool,
  onSelectTool,
}: {
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
}) {
  return (
    <nav className="lab-index" aria-label="Lab tools">
      {GROUPS.map((group) => (
        <div key={group} className="lab-index-group">
          <span className="lab-index-group-label">{group}</span>
          {LAB_TOOLS.filter((t) => t.group === group).map((tool) => {
            const isActive = tool.id === activeTool;
            return (
              <button
                key={tool.id}
                type="button"
                className={`lab-index-item${isActive ? ' active' : ''}`}
                onClick={() => onSelectTool(tool.id)}
              >
                <LabToolIcon id={tool.id} active={isActive} />
                <span>{tool.label}</span>
              </button>
            );
          })}
        </div>
      ))}
    </nav>
  );
}

export function LabMobilePicker({
  activeTool,
  onSelectTool,
}: {
  activeTool: LabToolId;
  onSelectTool: (id: LabToolId) => void;
}) {
  const [open, setOpen] = useState(false);
  const current = LAB_TOOLS.find((t) => t.id === activeTool) ?? LAB_TOOLS[0];

  return (
    <div className="lab-mobile-picker-wrap">
      <button
        type="button"
        className="lab-mobile-picker-btn"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
      >
        <LabToolIcon id={current.id} active size={16} />
        <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
          {current.group}
        </span>
        <span
          style={{
            flex: 1,
            textAlign: 'left',
            fontSize: 15,
            fontWeight: 500,
            color: 'var(--text-primary)',
          }}
        >
          {current.label}
        </span>
        <ChevronDown size={16} color="#8E8E96" strokeWidth={1.5} />
      </button>

      {open && (
        <div className="lab-mobile-picker-menu">
          {GROUPS.map((group) => (
            <div key={group} className="lab-index-group">
              <span className="lab-index-group-label">{group}</span>
              {LAB_TOOLS.filter((t) => t.group === group).map((tool) => {
                const isActive = tool.id === activeTool;
                return (
                  <button
                    key={tool.id}
                    type="button"
                    className={`lab-index-item${isActive ? ' active' : ''}`}
                    onClick={() => {
                      onSelectTool(tool.id);
                      setOpen(false);
                    }}
                  >
                    <LabToolIcon id={tool.id} active={isActive} />
                    <span>{tool.label}</span>
                  </button>
                );
              })}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
