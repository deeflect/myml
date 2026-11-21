import { HelpCircle } from 'lucide-react';
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from 'react';
import { createPortal } from 'react-dom';
import { GUIDE_TOPIC_MAP, splitTitle } from '../content/guide.ts';

type OpenGuideFn = (topicId: string) => void;

const GuideOpenerContext = createContext<OpenGuideFn | null>(null);

export const GuideOpenerProvider = GuideOpenerContext.Provider;

const POPOVER_W = 260;
const HOVER_OPEN_MS = 250;
const EDGE_PAD = 12;

/**
 * Portal-rendered "?" ELI5 tooltip. Never clipped by sidebar overflow,
 * auto-clamps inside viewport, and keeps a short hover grace window so
 * clicking "Read ELI5 guide ->" works smoothly.
 */
export function InfoTip({
  topic,
}: {
  topic: string;
  align?: 'left' | 'right';
}) {
  const entry = GUIDE_TOPIC_MAP[topic];
  const openGuide = useContext(GuideOpenerContext);
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);
  const btnRef = useRef<HTMLButtonElement>(null);
  const popRef = useRef<HTMLDivElement>(null);
  const closeTimerRef = useRef<number | null>(null);
  const tipId = useId();

  const openTimerRef = useRef<number | null>(null);

  const clearCloseTimer = () => {
    if (openTimerRef.current !== null) {
      window.clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  };

  const scheduleClose = () => {
    clearCloseTimer();
    closeTimerRef.current = window.setTimeout(() => {
      setOpen(false);
    }, 150);
  };

  const updatePosition = useCallback(() => {
    const btn = btnRef.current;
    if (!btn) return;
    const rect = btn.getBoundingClientRect();
    const popH = popRef.current?.offsetHeight ?? 136;
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    let left = rect.left - 12;
    left = Math.max(EDGE_PAD, Math.min(vw - POPOVER_W - EDGE_PAD, left));

    let top = rect.bottom + 8;
    if (top + popH > vh - EDGE_PAD) {
      top = Math.max(EDGE_PAD, rect.top - popH - 8);
    }
    setPos({ top, left });
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
    window.addEventListener('scroll', updatePosition, true);
    window.addEventListener('resize', updatePosition);
    return () => {
      window.removeEventListener('scroll', updatePosition, true);
      window.removeEventListener('resize', updatePosition);
    };
  }, [open, updatePosition]);

  useEffect(() => {
    return () => clearCloseTimer();
  }, []);

  useEffect(() => {
    if (!open) return;
    const onDocDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        btnRef.current?.contains(target) ||
        popRef.current?.contains(target)
      ) {
        return;
      }
      setPinned(false);
      setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setPinned(false);
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocDown);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [open]);

  if (!entry) return null;

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        className={`info-tip-trigger${open ? ' open' : ''}`}
        aria-label={`Explain ${entry.title}`}
        aria-describedby={open ? tipId : undefined}
        aria-expanded={open}
        onMouseEnter={() => {
          clearCloseTimer();
          // delay so sweeping the cursor past doesn't flash popovers
          openTimerRef.current = window.setTimeout(() => setOpen(true), HOVER_OPEN_MS);
        }}
        onMouseLeave={() => {
          if (!pinned) scheduleClose();
        }}
        onFocus={() => {
          clearCloseTimer();
          setOpen(true);
        }}
        onBlur={() => {
          if (!pinned) scheduleClose();
        }}
        onClick={(e) => {
          e.stopPropagation();
          clearCloseTimer();
          setPinned((prev) => {
            const next = !prev;
            setOpen(next);
            return next;
          });
        }}
      >
        <HelpCircle size={13} strokeWidth={1.7} />
      </button>

      {open &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            ref={popRef}
            id={tipId}
            role="tooltip"
            className="info-tip-popover"
            style={{
              position: 'fixed',
              top: pos?.top ?? -9999,
              left: pos?.left ?? -9999,
              width: POPOVER_W,
              visibility: pos ? 'visible' : 'hidden',
            }}
            onMouseEnter={() => clearCloseTimer()}
            onMouseLeave={() => {
              if (!pinned) scheduleClose();
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <span className="info-tip-title">{splitTitle(entry.title).name}</span>
            <p className="info-tip-body">{entry.short}</p>
            {openGuide && (
              <button
                type="button"
                className="info-tip-link"
                onClick={() => {
                  clearCloseTimer();
                  setPinned(false);
                  setOpen(false);
                  openGuide(entry.id);
                }}
              >
                Learn more →
              </button>
            )}
          </div>,
          document.body,
        )}
    </>
  );
}
