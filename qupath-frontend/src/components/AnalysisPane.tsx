import { Lock } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../api/client';
import type { Annotation, Measurement, ProjectEntry } from '../api/types';
import { mutateAnnotations, pickProject, selectSlide, toggleHiddenClass, viewerCmd } from '../state/actions';
import { EMPTY, type LeftTab, annKey, getState, setState, useStore } from '../state/store';
import { Check } from './FxWindow';
import { areaUm2, formatInt, formatNumber } from './ui';

// ------------------------------------------------------------------ tabs

const TABS: { id: LeftTab; label: string }[] = [
  { id: 'project', label: 'Project' },
  { id: 'image', label: 'Image' },
  { id: 'annotations', label: 'Annotations' },
  { id: 'hierarchy', label: 'Hierarchy' },
  { id: 'workflow', label: 'Workflow' },
];

export function AnalysisPane() {
  const open = useStore((s) => s.leftOpen);
  const tab = useStore((s) => s.leftTab);
  const width = useStore((s) => s.leftWidth);
  const asideRef = useRef<HTMLElement>(null);
  if (!open) return null;
  return (
    <>
      <aside ref={asideRef} className="fx-tabpane" style={{ width }} aria-label="Analysis">
        <div className="fx-tab-header" role="tablist">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tab === t.id}
              className={`fx-tab${tab === t.id ? ' is-selected' : ''}`}
              onClick={() => setState({ leftTab: t.id })}
            >
              {t.label}
            </button>
          ))}
        </div>
        <div className="fx-tab-content">
          {tab === 'project' && <ProjectTab />}
          {tab === 'image' && <ImageTab />}
          {tab === 'annotations' && <AnnotationsTab />}
          {tab === 'hierarchy' && <HierarchyTab />}
          {tab === 'workflow' && <WorkflowTab />}
        </div>
      </aside>
      <SplitDivider asideRef={asideRef} />
    </>
  );
}

function SplitDivider({ asideRef }: { asideRef: React.RefObject<HTMLElement | null> }) {
  const width = useStore((s) => s.leftWidth);
  const start = useRef<{ x: number; w: number; curW: number } | null>(null);
  const dragRaf = useRef(0);
  const clamp = (w: number) => Math.min(640, Math.max(200, w));
  const persist = (w: number) => {
    try {
      localStorage.setItem('qpr.leftWidth', String(Math.round(w)));
    } catch {
      /* per-viewer convenience */
    }
  };
  useEffect(() => () => cancelAnimationFrame(dragRaf.current), []);
  return (
    <div
      className="fx-divider"
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize analysis pane"
      aria-valuenow={width}
      tabIndex={0}
      onKeyDown={(e) => {
        const d = e.key === 'ArrowLeft' ? -16 : e.key === 'ArrowRight' ? 16 : 0;
        if (!d) return;
        e.preventDefault();
        const w = clamp(width + d);
        setState({ leftWidth: w });
        persist(w);
      }}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        start.current = { x: e.clientX, w: width, curW: width };
      }}
      onPointerMove={(e) => {
        if (!start.current) return;
        const nextW = clamp(start.current.w + e.clientX - start.current.x);
        start.current.curW = nextW;
        // Update aside width imperatively inside a single rAF during drag (0 React commits!).
        if (!dragRaf.current) {
          dragRaf.current = requestAnimationFrame(() => {
            dragRaf.current = 0;
            if (start.current && asideRef.current) {
              asideRef.current.style.width = `${start.current.curW}px`;
            }
          });
        }
      }}
      onPointerUp={() => {
        if (dragRaf.current) {
          cancelAnimationFrame(dragRaf.current);
          dragRaf.current = 0;
        }
        if (start.current) {
          const finalW = start.current.curW;
          start.current = null;
          setState({ leftWidth: finalW });
          persist(finalW);
        }
      }}
      onPointerCancel={() => {
        if (dragRaf.current) {
          cancelAnimationFrame(dragRaf.current);
          dragRaf.current = 0;
        }
        if (start.current) {
          const finalW = start.current.curW;
          start.current = null;
          setState({ leftWidth: finalW });
          persist(finalW);
        }
      }}
    />
  );
}

// ------------------------------------------------------------------ project

const ROW_H = 44;
const OVERSCAN = 6;
const MAX_THUMB_CONCURRENCY = 2;

interface ThumbJob {
  key: string;
  url: string;
  resolve: (src: string | null) => void;
  cancelled: boolean;
}

let thumbProjectKey = '';
const thumbCache = new Map<string, string | null>();
const thumbQueue: ThumbJob[] = [];
const thumbActiveCtrls = new Set<AbortController>();
let thumbInflight = 0;
let thumbWaitTimer = 0;

function resetThumbCacheForProject(projectKey: string): void {
  if (thumbProjectKey === projectKey) return;
  thumbProjectKey = projectKey;
  window.clearTimeout(thumbWaitTimer);
  for (const c of thumbActiveCtrls) c.abort();
  thumbActiveCtrls.clear();
  for (const job of thumbQueue.splice(0)) {
    job.cancelled = true;
    job.resolve(null);
  }
  for (const url of thumbCache.values()) {
    if (url) URL.revokeObjectURL(url);
  }
  thumbCache.clear();
}

function pumpThumbs(): void {
  window.clearTimeout(thumbWaitTimer);
  // Yield while the active slide is loading its info/initial viewport so foreground file
  // stepping never competes with sidebar thumbnails for the 6-socket HTTP/1.1 pool.
  const st = getState();
  if (st.infoLoading || st.viewportLoading) {
    if (thumbQueue.length > 0) {
      thumbWaitTimer = window.setTimeout(pumpThumbs, 40);
    }
    return;
  }
  while (thumbInflight < MAX_THUMB_CONCURRENCY && thumbQueue.length > 0) {
    const job = thumbQueue.shift()!;
    if (job.cancelled) continue;
    if (thumbCache.has(job.key)) {
      job.resolve(thumbCache.get(job.key) ?? null);
      continue;
    }
    const projAtStart = thumbProjectKey;
    const ctrl = new AbortController();
    thumbActiveCtrls.add(ctrl);
    thumbInflight++;
    fetch(job.url, { signal: ctrl.signal })
      .then((res) => (res.ok ? res.blob() : null))
      .then((blob) => {
        if (projAtStart !== thumbProjectKey || ctrl.signal.aborted) return;
        const objUrl = blob && blob.size > 0 ? URL.createObjectURL(blob) : null;
        if (objUrl) {
          thumbCache.set(job.key, objUrl);
        }
        if (!job.cancelled) job.resolve(objUrl);
      })
      .catch(() => {
        if (projAtStart === thumbProjectKey && !ctrl.signal.aborted && !job.cancelled) {
          job.resolve(null);
        }
      })
      .finally(() => {
        thumbActiveCtrls.delete(ctrl);
        thumbInflight--;
        pumpThumbs();
      });
  }
}

function Thumb({ entry, projectKey }: { entry: ProjectEntry; projectKey: string }) {
  const cacheKey = `${projectKey}:${entry.id}:${entry.image_path}`;
  const [src, setSrc] = useState<string | null>(() => thumbCache.get(cacheKey) ?? null);

  useEffect(() => {
    resetThumbCacheForProject(projectKey);
    if (thumbCache.has(cacheKey)) {
      setSrc(thumbCache.get(cacheKey) ?? null);
      return;
    }
    setSrc(null);
    const job: ThumbJob = {
      key: cacheKey,
      url: api.thumbnailUrl(entry.index),
      resolve: (next) => setSrc(next),
      cancelled: false,
    };
    thumbQueue.push(job);
    pumpThumbs();
    return () => {
      job.cancelled = true;
      const idx = thumbQueue.indexOf(job);
      if (idx >= 0) thumbQueue.splice(idx, 1);
    };
  }, [cacheKey, entry.index, projectKey]);

  return <span className="fx-thumb">{src && <img src={src} alt="" decoding="async" />}</span>;
}


function ProjectTab() {
  const project = useStore((s) => s.project);
  const projectRev = useStore((s) => s.projectRev);
  const slideIndex = useStore((s) => s.slideIndex);
  const loading = useStore((s) => s.projectLoading);
  const [query, setQuery] = useState('');
  const [regex, setRegex] = useState(false);
  const listRef = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [height, setHeight] = useState(400);

  const entries = useMemo(() => {
    const all = project?.entries ?? [];
    const q = query.trim();
    if (!q) return all;
    if (regex) {
      try {
        const re = new RegExp(q, 'i');
        return all.filter((e) => re.test(e.name));
      } catch {
        return all;
      }
    }
    const lower = q.toLowerCase();
    return all.filter((e) => e.name.toLowerCase().includes(lower));
  }, [project, query, regex]);

  useEffect(() => {
    const el = listRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setHeight(el.clientHeight));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const el = listRef.current;
    if (!el) return;
    const i = entries.findIndex((e) => e.index === slideIndex);
    if (i < 0) return;
    const top = i * ROW_H;
    if (top < el.scrollTop) el.scrollTop = top;
    else if (top + ROW_H > el.scrollTop + el.clientHeight) el.scrollTop = top + ROW_H - el.clientHeight;
  }, [slideIndex, entries]);

  const first = Math.max(0, Math.floor(scrollTop / ROW_H) - OVERSCAN);
  const last = Math.min(entries.length, Math.ceil((scrollTop + height) / ROW_H) + OVERSCAN);

  return (
    <div className="qp-project">
      <div className="qp-project-buttons">
        <button type="button" className="qp-btn" disabled>
          Create project...
        </button>
        <button type="button" className="qp-btn" onClick={() => void pickProject()} disabled={loading}>
          Open project...
        </button>
        <button type="button" className="qp-btn" disabled>
          Add images...
        </button>
      </div>
      <div className="qp-titled">
        <div className="qp-titled-title">Image list</div>
        <div className="qp-tree" ref={listRef} onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)} role="tree" aria-label="Image list">
          {project && (
            <div style={{ height: entries.length * ROW_H, position: 'relative' }}>
              {entries.slice(first, last).map((e, k) => {
                const i = first + k;
                const active = e.index === slideIndex;
                return (
                  <button
                    type="button"
                    key={e.id}
                    role="treeitem"
                    aria-selected={active}
                    className={`qp-tree-cell${active ? ' is-selected current-image' : ''}`}
                    style={{ top: i * ROW_H, height: ROW_H }}
                    onClick={() => void selectSlide(e.index)}
                    title={e.image_path}
                  >
                    <Thumb entry={e} projectKey={`${projectRev}:${project.path}`} />
                    <span className="qp-tree-text">{e.name}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>
      <div className="qp-search">
        <input
          className="qp-textfield"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search entry in project"
          aria-label="Search entry in project"
          spellCheck={false}
        />
        <button
          type="button"
          className={`qp-btn qp-regex${regex ? ' is-selected' : ''}`}
          aria-pressed={regex}
          title="Use regular expressions"
          onClick={() => setRegex(!regex)}
        >
          .*
        </button>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ image

function ImageTab() {
  const info = useStore((s) => s.info);
  const entry = useStore((s) => s.project?.entries.find((e) => e.index === s.slideIndex));
  if (!info) return <div className="fx-pane" />;
  const pw = info.pixel_width_um;
  const ph = info.pixel_height_um;
  const rows: [string, string][] = [
    ['Name', info.name],
    ['URI', entry?.image_path ?? ''],
    ['Pixel type', info.pixel_type],
    ['Image type', info.is_rgb ? 'Brightfield' : 'Fluorescence'],
    ['Width', `${formatInt(info.width)} px`],
    ['Height', `${formatInt(info.height)} px`],
    ['Pixel width', pw ? `${pw.toFixed(4)} µm` : 'Unknown'],
    ['Pixel height', ph ? `${ph.toFixed(4)} µm` : 'Unknown'],
    ['Z-slices', String(info.n_z)],
    ['Time points', String(info.n_t)],
    ['Channels', String(info.n_channels)],
    ['Resolutions', String(info.levels.length)],
  ];
  return (
    <div className="fx-pane">
      <div className="fx-table-wrap fx-grow">
        <table className="fx-table">
          <thead>
            <tr>
              <th>Property</th>
              <th>Value</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([k, v]) => (
              <tr key={k}>
                <td>{k}</td>
                <td title={v}>{v}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ annotations

export function confirmDeleteAnnotation(a: Annotation): void {
  setState({
    confirm: {
      question: `Delete ${a.name || a.class_name || 'annotation'}?`,
      action: 'Delete',
      run: () => void mutateAnnotations({ action: 'delete', id: a.id }),
    },
  });
}

function annotationLabel(a: Annotation): string {
  const base = a.name || 'Annotation';
  return a.class_name ? `${base} (${a.class_name})` : base;
}

function AnnotationsTab() {
  const annotations = useStore((s) => s.annotations);
  const selected = useStore((s) => s.selectedAnnotation);
  const projectClasses = useStore((s) => s.project?.classes ?? EMPTY);
  const counts = useStore((s) => s.classCounts);
  const hidden = useStore((s) => s.hiddenClasses);
  const drawClass = useStore((s) => s.drawClass);
  const hit = useStore((s) => s.hit);
  const info = useStore((s) => s.info);
  const [selClass, setSelClass] = useState<string | null>(null);
  const selectedAnn = annotations.find((a) => annKey(a.id) === selected) ?? null;

  const classes = useMemo(() => {
    const map = new Map<string, { name: string; color: string }>();
    for (const c of projectClasses) map.set(c.name, { name: c.name, color: c.color });
    for (const c of counts) if (!map.has(c.name)) map.set(c.name, { name: c.name, color: c.color });
    return [...map.values()];
  }, [projectClasses, counts]);

  const measurements: Measurement[] = useMemo(() => {
    if (hit && (hit.kind !== 'annotation' || !selectedAnn)) {
      return [
        { name: 'Object type', value: hit.kind },
        { name: 'Classification', value: hit.class_name ?? '' },
        { name: 'Centroid X µm', value: info?.pixel_width_um ? hit.centroid[0] * info.pixel_width_um : hit.centroid[0] },
        { name: 'Centroid Y µm', value: info?.pixel_height_um ? hit.centroid[1] * info.pixel_height_um : hit.centroid[1] },
        ...hit.measurements,
      ];
    }
    if (selectedAnn) {
      return [
        { name: 'Object type', value: 'Annotation' },
        { name: 'Name', value: selectedAnn.name ?? '' },
        { name: 'Classification', value: selectedAnn.class_name ?? '' },
        { name: 'Area', value: areaUm2(selectedAnn.area_px, info?.pixel_width_um, info?.pixel_height_um) },
        ...(hit && hit.kind === 'annotation' ? hit.measurements : []),
      ];
    }
    return [];
  }, [hit, selectedAnn, info]);

  return (
    <div className="fx-pane">
      <div className="fx-hsplit">
        <div className="fx-col">
          <div className="fx-list fx-grow" role="listbox" aria-label="Annotations">
            {annotations.map((a, i) => {
              const key = annKey(a.id);
              return (
                <button
                  type="button"
                  key={key}
                  role="option"
                  aria-selected={selected === key}
                  className={`fx-row fx-flow-row${selected === key ? ' is-selected' : ''}${i % 2 ? ' is-odd' : ''}`}
                  onClick={() => {
                    setState({ selectedAnnotation: key, hit: null });
                    viewerCmd.showBBox(a.bbox);
                  }}
                >
                  <span className="fx-swatch" style={{ background: a.color ?? '#ff0000' }} />
                  <span className="fx-row-text">{annotationLabel(a)}</span>
                  {a.locked && <Lock size={11} strokeWidth={2} className="fx-row-icon" />}
                </button>
              );
            })}
          </div>
          <div className="fx-button-row">
            <button
              type="button"
              className="fx-btn"
              disabled={!selectedAnn}
              onClick={() => selectedAnn && void mutateAnnotations({ action: 'update', id: selectedAnn.id, locked: !selectedAnn.locked })}
            >
              {selectedAnn?.locked ? 'Unlock' : 'Lock'}
            </button>
            <button
              type="button"
              className="fx-btn"
              disabled={!selectedAnn || selectedAnn.locked}
              onClick={() => selectedAnn && confirmDeleteAnnotation(selectedAnn)}
            >
              Delete
            </button>
          </div>
        </div>
        <div className="fx-col">
          <div className="fx-list fx-grow" role="listbox" aria-label="Classes">
            {classes.map((c, i) => (
              <div
                key={c.name}
                role="option"
                aria-selected={selClass === c.name}
                tabIndex={0}
                className={`fx-row fx-flow-row${selClass === c.name ? ' is-selected' : ''}${i % 2 ? ' is-odd' : ''}${hidden.includes(c.name) ? ' is-muted' : ''}`}
                onClick={() => {
                  setSelClass(c.name);
                  if (drawClass !== null) setState({ drawClass: c.name });
                }}
                onKeyDown={(e) => e.key === ' ' && toggleHiddenClass(c.name)}
              >
                <Check checked={!hidden.includes(c.name)} onChange={() => toggleHiddenClass(c.name)} />
                <span className="fx-swatch" style={{ background: c.color }} />
                <span className="fx-row-text">{c.name}</span>
              </div>
            ))}
          </div>
          <div className="fx-button-row">
            <button
              type="button"
              className="fx-btn"
              disabled={!selectedAnn || !selClass}
              onClick={() => selectedAnn && void mutateAnnotations({ action: 'update', id: selectedAnn.id, class_name: selClass })}
            >
              Set class
            </button>
            <button
              type="button"
              className={`fx-btn fx-toggle${drawClass !== null ? ' is-selected' : ''}`}
              aria-pressed={drawClass !== null}
              disabled={!selClass && drawClass === null}
              onClick={() => setState({ drawClass: drawClass !== null ? null : selClass })}
            >
              Auto set
            </button>
          </div>
        </div>
      </div>
      <div className="fx-table-wrap fx-measure-table">
        <table className="fx-table">
          <thead>
            <tr>
              <th>Key</th>
              <th>Value</th>
            </tr>
          </thead>
          <tbody>
            {measurements.map((m) => (
              <tr key={m.name}>
                <td title={m.name}>{m.name}</td>
                <td>{formatNumber(m.value)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ hierarchy

function HierarchyTab() {
  const info = useStore((s) => s.info);
  const annotations = useStore((s) => s.annotations);
  const selected = useStore((s) => s.selectedAnnotation);
  if (!info) return <div className="qp-tree qp-fill" role="tree" aria-label="Hierarchy" />;
  const n = info.object_counts.detections + info.object_counts.cells;
  return (
    <div className="qp-tree qp-fill" role="tree" aria-label="Hierarchy">
      <div className="qp-tree-row" role="treeitem" aria-expanded="true">
        Image
      </div>
      {annotations.map((a) => {
        const key = annKey(a.id);
        return (
          <button
            type="button"
            key={key}
            role="treeitem"
            aria-selected={selected === key}
            className={`qp-tree-row qp-indent${selected === key ? ' is-selected' : ''}`}
            onClick={() => {
              setState({ selectedAnnotation: key, hit: null });
              viewerCmd.showBBox(a.bbox);
            }}
          >
            {annotationLabel(a)}
          </button>
        );
      })}
      {n > 0 && (
        <div className="qp-tree-row qp-indent" role="treeitem">
          Detections ({formatInt(n)})
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ workflow

function WorkflowTab() {
  return (
    <div className="qp-project">
      <div className="qp-titled">
        <div className="qp-titled-title">Command history</div>
        <div className="qp-tree" role="list" aria-label="Command history" />
      </div>
      <div className="qp-project-buttons">
        <button type="button" className="qp-btn" disabled>
          Create workflow
        </button>
        <button type="button" className="qp-btn" disabled>
          Create script
        </button>
      </div>
    </div>
  );
}
