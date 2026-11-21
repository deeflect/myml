import { ArrowRight, Search } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import {
  GUIDE_CATEGORIES,
  GUIDE_TOPICS,
  splitTitle,
  type GuideTopic,
} from '../content/guide.ts';
import type { LabToolId } from './lab/LabIndex.tsx';
import type { AppMode } from './TopBar.tsx';

interface GuideViewProps {
  initialTopicId: string | null;
  onJumpToTool: (mode: AppMode, labTool?: LabToolId) => void;
}

export function GuideView({ initialTopicId, onJumpToTool }: GuideViewProps) {
  const [query, setQuery] = useState('');
  const [selectedId, setSelectedId] = useState<string>(
    initialTopicId ?? GUIDE_TOPICS[0].id,
  );

  useEffect(() => {
    if (initialTopicId && GUIDE_TOPICS.some((t) => t.id === initialTopicId)) {
      setSelectedId(initialTopicId);
      setQuery('');
    }
  }, [initialTopicId]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return GUIDE_TOPICS;
    return GUIDE_TOPICS.filter((t) =>
      [t.title, t.short, t.eli5, t.analogy].some((s) =>
        s.toLowerCase().includes(q),
      ),
    );
  }, [query]);

  const topic: GuideTopic =
    GUIDE_TOPICS.find((t) => t.id === selectedId) ?? GUIDE_TOPICS[0];
  const { name, term } = splitTitle(topic.title);
  const categoryLabel =
    GUIDE_CATEGORIES.find((c) => c.id === topic.category)?.label ?? '';
  const related = GUIDE_TOPICS.filter(
    (t) => t.category === topic.category && t.id !== topic.id,
  );

  const pick = (id: string) => {
    setSelectedId(id);
    document.querySelector('.guide-main')?.scrollTo({ top: 0 });
  };

  const searchBox = (
    <div className="v3-input-box guide-search">
      <Search size={14} color="var(--text-muted)" />
      <input
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Search"
        aria-label="Search the guide"
      />
    </div>
  );

  return (
    <div className="workspace-body">
      <nav className="lab-index guide-index" aria-label="Guide topics">
        {searchBox}
        {GUIDE_CATEGORIES.map((cat) => {
          const items = filtered.filter((t) => t.category === cat.id);
          if (items.length === 0) return null;
          return (
            <div key={cat.id} className="lab-index-group">
              <span className="lab-index-group-label">{cat.label}</span>
              {items.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`lab-index-item${item.id === topic.id ? ' active' : ''}`}
                  onClick={() => pick(item.id)}
                >
                  {splitTitle(item.title).name}
                </button>
              ))}
            </div>
          );
        })}
        {filtered.length === 0 && (
          <span className="guide-empty">Nothing matches “{query}”.</span>
        )}
      </nav>

      <main className="lab-main guide-main">
        <div className="lab-mobile-only guide-mobile-bar">
          {searchBox}
          <select
            className="guide-mobile-select"
            value={topic.id}
            onChange={(e) => pick(e.target.value)}
            aria-label="Topic"
          >
            {GUIDE_CATEGORIES.map((cat) => (
              <optgroup key={cat.id} label={cat.label}>
                {filtered
                  .filter((t) => t.category === cat.id)
                  .map((t) => (
                    <option key={t.id} value={t.id}>
                      {splitTitle(t.title).name}
                    </option>
                  ))}
              </optgroup>
            ))}
          </select>
        </div>

        <article className="guide-article">
          <header className="guide-article-head">
            <span className="guide-kicker">{categoryLabel}</span>
            <h1 className="guide-title">{name}</h1>
            {term && <span className="guide-term">Also called {term}</span>}
            <p className="guide-lead">{topic.short}</p>
          </header>

          <section className="guide-section">
            <h2 className="guide-section-label">How it works</h2>
            <p className="guide-prose">{topic.eli5}</p>
          </section>

          <section className="guide-section">
            <h2 className="guide-section-label">Think of it like</h2>
            <p className="guide-prose">{topic.analogy}</p>
          </section>

          <section className="guide-section guide-try">
            <h2 className="guide-section-label">Try it</h2>
            <p className="guide-prose">{topic.tryThis}</p>
            {topic.target && (
              <button
                type="button"
                className="chip-outline-28 guide-try-btn"
                onClick={() =>
                  onJumpToTool(topic.target!.mode, topic.target!.labTool)
                }
              >
                <span>
                  Open in{' '}
                  {topic.target.mode[0].toUpperCase() + topic.target.mode.slice(1)}
                </span>
                <ArrowRight size={12} />
              </button>
            )}
          </section>

          {related.length > 0 && (
            <section className="guide-section">
              <h2 className="guide-section-label">Related</h2>
              <div className="guide-related">
                {related.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    className="guide-related-item"
                    onClick={() => pick(t.id)}
                  >
                    <span>{splitTitle(t.title).name}</span>
                    <ArrowRight size={12} />
                  </button>
                ))}
              </div>
            </section>
          )}
        </article>
      </main>
    </div>
  );
}
