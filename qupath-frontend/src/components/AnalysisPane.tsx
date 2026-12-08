import { Lock } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../api/client';
import type { Annotation, Measurement, ProjectEntry } from '../api/types';
import { mutateAnnotations, pickProject, selectSlide, toggleHiddenClass, viewerCmd } from '../state/actions';
import { EMPTY, type LeftTab, annKey, setState, useStore } from '../state/store';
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
  if (!open) return null;
  return (
    <>
      <aside className="fx-tabpane" style={{ width }} aria-label="Analysis">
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
      <SplitDivider />
    </>
  );
}

function SplitDivider() {
  const width = useStore((s) => s.leftWidth);
  const start = useRef<{ x: number; w: number } | null>(null);
  const clamp = (w: number) => Math.min(640, Math.max(200, w));
  const persist = (w: number) => {
    try {
      localStorage.setItem('qpr.leftWidth', String(Math.round(w)));
    } catch {
      /* per-viewer convenience */
    }
  };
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
        start.current = { x: e.clientX, w: width };
      }}
      onPointerMove={(e) => {
        if (start.current) setState({ leftWidth: clamp(start.current.w + e.clientX - start.current.x) });
      }}
      onPointerUp={() => {
        if (start.current) persist(width);
        start.current = null;
      }}
    />
  );
}

// ------------------------------------------------------------------ project

const ROW_H = 44;
const OVERSCAN = 6;

function Thumb({ entry }: { entry: ProjectEntry }) {
  const [failed, setFailed] = useState(false);
  return (
    <span className="fx-thumb">
      {!failed && <img src={api.thumbnailUrl(entry.index)} alt="" loading="lazy" decoding="async" onError={() => setFailed(true)} />}
    </span>
  );
}


function ProjectTab() {
  const project = useStore((s) => s.project);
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
                    <Thumb entry={e} />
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
