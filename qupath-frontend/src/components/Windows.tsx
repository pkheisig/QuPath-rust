import { saveCsv } from '../api/saveText';
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { api } from '../api/client';
import type { CellDetectParams, ChannelHistogram, Histograms, MeasurementTable } from '../api/types';
import {
  autoContrast,
  closeWindow,
  detectCells,
  detectTissue,
  loadProjectClassifiers,
  reportError,
  resetDisplay,
  runClassifier,
  updateChannel,
  viewerCmd,
} from '../state/actions';
import { type ChannelState, EMPTY, getState, setState, useStore } from '../state/store';
import { Check, FxWindow } from './FxWindow';
import { formatInt, formatNumber } from './ui';

// ------------------------------------------------------------------ brightness & contrast

function typeMax(pixelType: string | undefined): number {
  const p = (pixelType ?? '').toLowerCase();
  if (p.includes('16')) return 65535;
  if (p.includes('float') || p.includes('32')) return 1;
  return 255;
}

const CH_W = 300;
const CH_H = 110;

function Histogram({ channel, hist, domain }: { channel: ChannelState; hist: ChannelHistogram | undefined; domain: [number, number] }) {
  const ref = useRef<HTMLDivElement>(null);
  const [d0, d1] = domain;
  const span = d1 - d0 || 1;
  const path = useMemo(() => {
    if (!hist || hist.bins.length === 0) return '';
    let peak = 0;
    for (const b of hist.bins) peak = Math.max(peak, Math.log1p(b));
    if (peak <= 0) return '';
    const hx = (v: number) => ((v - d0) / span) * CH_W;
    const bw = (hist.max - hist.min) / hist.bins.length;
    let d = `M${hx(hist.min).toFixed(2)} ${CH_H}`;
    hist.bins.forEach((b, i) => {
      const y = CH_H - (Math.log1p(b) / peak) * (CH_H - 4);
      d += ` L${hx(hist.min + i * bw).toFixed(2)} ${y.toFixed(2)} L${hx(hist.min + (i + 1) * bw).toFixed(2)} ${y.toFixed(2)}`;
    });
    return `${d} L${hx(hist.max).toFixed(2)} ${CH_H} Z`;
  }, [hist, d0, span]);
  const fx = (v: number) => Math.min(1, Math.max(0, (v - d0) / span));
  const step = span / 512;

  const startDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const el = ref.current!;
    el.setPointerCapture(e.pointerId);
    const valueAt = (x: number) => {
      const r = el.getBoundingClientRect();
      return d0 + Math.min(1, Math.max(0, (x - r.left) / r.width)) * span;
    };
    const v0 = valueAt(e.clientX);
    const handle = Math.abs(v0 - channel.min) <= Math.abs(v0 - channel.max) ? 'min' : 'max';
    const move = (x: number) => {
      const cur = getState().channels.find((c) => c.index === channel.index);
      if (!cur) return;
      const v = valueAt(x);
      if (handle === 'min') updateChannel(channel.index, { min: Math.min(v, cur.max - step) });
      else updateChannel(channel.index, { max: Math.max(v, cur.min + step) });
    };
    move(e.clientX);
    const onMove = (ev: PointerEvent) => move(ev.clientX);
    const onUp = () => {
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerup', onUp);
      el.removeEventListener('pointercancel', onUp);
    };
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', onUp);
    el.addEventListener('pointercancel', onUp);
  };

  return (
    <div className="fx-chart" ref={ref} onPointerDown={startDrag}>
      <svg viewBox={`0 0 ${CH_W} ${CH_H}`} preserveAspectRatio="none" aria-hidden="true">
        {[0.25, 0.5, 0.75].map((g) => (
          <line key={g} x1={g * CH_W} x2={g * CH_W} y1={0} y2={CH_H} className="fx-grid" />
        ))}
        {[0.33, 0.66].map((g) => (
          <line key={g} y1={g * CH_H} y2={g * CH_H} x1={0} x2={CH_W} className="fx-grid" />
        ))}
        {path && <path d={path} fill={channel.color} fillOpacity={0.55} stroke={channel.color} strokeWidth={0.8} />}
        <line x1={fx(channel.min) * CH_W} x2={fx(channel.min) * CH_W} y1={0} y2={CH_H} className="fx-limit" />
        <line x1={fx(channel.max) * CH_W} x2={fx(channel.max) * CH_W} y1={0} y2={CH_H} className="fx-limit" />
      </svg>
    </div>
  );
}

function SliderRow({
  label,
  value,
  min,
  max,
  step,
  onChange,
  digits,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  digits: number;
}) {
  const [text, setText] = useState<string | null>(null);
  return (
    <div className="fx-slider-row">
      <span>{label}</span>
      <input className="fx-slider" type="range" min={min} max={max} step={step} value={value} aria-label={label} onChange={(e) => onChange(Number(e.target.value))} />
      <input
        className="fx-text fx-num"
        value={text ?? value.toFixed(digits)}
        aria-label={`${label} value`}
        onFocus={() => setText(value.toFixed(digits))}
        onChange={(e) => setText(e.target.value)}
        onBlur={() => {
          const v = Number(text);
          if (text !== null && Number.isFinite(v)) onChange(v);
          setText(null);
        }}
        onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
      />
    </div>
  );
}

export function BrightnessContrastWindow() {
  const info = useStore((s) => s.info);
  const channels = useStore((s) => s.channels);
  const histograms = useStore((s) => s.histograms);
  const gamma = useStore((s) => s.gamma);
  const invert = useStore((s) => s.invert);
  const grayscale = useStore((s) => s.grayscale);
  const [sel, setSel] = useState(0);
  const ch = channels[Math.min(sel, channels.length - 1)];
  if (!ch) return null;
  const hist = histograms?.channels.find((h) => h.index === ch.index);
  const tmax = typeMax(info?.pixel_type);
  const d0 = Math.min(hist?.min ?? 0, ch.min);
  const d1 = Math.max(hist?.max ?? tmax, ch.max);
  const digits = tmax === 1 ? 3 : 1;

  return (
    <FxWindow title="Brightness & contrast" onClose={() => closeWindow('bc')} width={340} initial={{ x: window.innerWidth - 380, y: 80 }}>
      <div className="fx-bc">
        <div className="fx-table-wrap fx-bc-channels">
          <table className="fx-table fx-select-table">
            <thead>
              <tr>
                <th className="fx-col-check">Show</th>
                <th>Channel</th>
              </tr>
            </thead>
            <tbody>
              {channels.map((c, i) => (
                <tr key={c.index} className={i === sel ? 'is-selected' : ''} onClick={() => setSel(i)}>
                  <td className="fx-col-check">
                    <Check checked={c.visible} onChange={(v) => updateChannel(c.index, { visible: v })} />
                  </td>
                  <td>
                    <span className="fx-cell-flex">
                      <label className="fx-color" style={{ background: c.color }} onClick={(e) => e.stopPropagation()}>
                        <input
                          type="color"
                          value={c.color.length === 7 ? c.color : '#ffffff'}
                          aria-label={`${c.name} color`}
                          onChange={(e) => updateChannel(c.index, { color: e.target.value })}
                        />
                      </label>
                      {c.name}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Histogram channel={ch} hist={hist} domain={[d0, d1]} />
        <SliderRow
          label="Channel min"
          value={ch.min}
          min={d0}
          max={d1}
          step={(d1 - d0) / 1000}
          digits={digits}
          onChange={(v) => updateChannel(ch.index, { min: Math.min(v, ch.max) })}
        />
        <SliderRow
          label="Channel max"
          value={ch.max}
          min={d0}
          max={d1}
          step={(d1 - d0) / 1000}
          digits={digits}
          onChange={(v) => updateChannel(ch.index, { max: Math.max(v, ch.min) })}
        />
        <SliderRow label="Gamma" value={gamma} min={0.1} max={4} step={0.01} digits={2} onChange={(v) => setState({ gamma: v })} />
        <div className="fx-check-row">
          <Check checked={grayscale} onChange={(v) => setState({ grayscale: v })}>
            Show grayscale
          </Check>
          <Check checked={invert} onChange={(v) => setState({ invert: v })}>
            Invert background
          </Check>
        </div>
        <div className="fx-button-row fx-fill">
          <button type="button" className="fx-btn" onClick={autoContrast} disabled={!histograms}>
            Auto
          </button>
          <button type="button" className="fx-btn" onClick={resetDisplay}>
            Reset
          </button>
        </div>
      </div>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ classifier

export function ClassifierWindow() {
  const classifiers = useStore((s) => s.project?.classifiers ?? EMPTY);
  const result = useStore((s) => s.classifyResult);
  const counts = useStore((s) => s.classCounts);
  const [sel, setSel] = useState<string | null>(classifiers[0]?.name ?? null);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    void loadProjectClassifiers();
  }, []);

  useEffect(() => {
    if (classifiers.length > 0 && (!sel || !classifiers.some((c) => c.name === sel))) {
      setSel(classifiers[0].name);
    }
  }, [classifiers, sel]);
  const mf = result?.missing_features;
  const missing: string[] = !mf ? [] : Array.isArray(mf) ? mf : Object.entries(mf).map(([k, v]) => `${k}: ${formatInt(v)}`);

  return (
    <FxWindow title="Load object classifier" onClose={() => closeWindow('classify')} width={340} initial={{ x: 360, y: 90 }}>
      <div className="fx-dialog-body">
        <div className="fx-list fx-classifier-list" role="listbox" aria-label="Classifiers">
          {classifiers.map((c, i) => (
            <button
              type="button"
              key={c.name}
              role="option"
              aria-selected={sel === c.name}
              className={`fx-row fx-flow-row${sel === c.name ? ' is-selected' : ''}${i % 2 ? ' is-odd' : ''}`}
              onClick={() => setSel(c.name)}
              title={c.path}
            >
              <span className="fx-row-text">{c.name}</span>
            </button>
          ))}
        </div>
        {result && (
          <div className="fx-result">
            <span>{formatInt(result.classified_count)} {result.classified_count === 1 ? 'object' : 'objects'} classified</span>
          </div>
        )}
        {result && counts.length > 0 && (
          <div className="fx-table-wrap fx-counts">
            <table className="fx-table fx-numeric">
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Count</th>
                  <th>%</th>
                </tr>
              </thead>
              <tbody>
                {counts.map((c) => {
                  const total = counts.reduce((a, x) => a + x.count, 0) || 1;
                  return (
                    <tr key={c.name}>
                      <td className="fx-text-cell">
                        <span className="fx-cell-flex">
                          <span className="fx-swatch" style={{ background: c.color }} />
                          {c.name}
                        </span>
                      </td>
                      <td>{formatInt(c.count)}</td>
                      <td>{((c.count / total) * 100).toFixed(1)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {missing.length > 0 && (
          <div className="fx-warn" title={missing.join('\n')}>
            {missing.length} missing {missing.length === 1 ? 'feature' : 'features'}
          </div>
        )}
        <div className="fx-button-row fx-end">
          <button
            type="button"
            className="fx-btn fx-default"
            disabled={!sel || running}
            onClick={async () => {
              if (!sel) return;
              setRunning(true);
              await runClassifier(sel);
              setRunning(false);
            }}
          >
            {running ? 'Applying' : 'Apply classifier'}
          </button>
        </div>
      </div>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ measurements

const LIMIT = 100;
const MEAS_ROW_H = 24;
const MEAS_ROW_OVERSCAN = 4;
const MEAS_COL_OVERSCAN = 3;

function colWidthFor(col: string, idx: number): number {
  if (idx === 0) return 148;
  if (idx <= 3) return 118;
  return Math.min(180, Math.max(108, col.length * 6.5 + 18));
}

function findColAt(offsets: number[], x: number): number {
  let lo = 0;
  let hi = offsets.length - 2;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (offsets[mid + 1] <= x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function MeasurementsWindow({ kind }: { kind: 'cells' | 'annotations' }) {
  const slideIndex = useStore((s) => s.slideIndex);
  const info = useStore((s) => s.info);
  const counts = useStore((s) => s.classCounts);
  const annotations = useStore((s) => s.annotations);
  const classifyResult = useStore((s) => s.classifyResult);
  const [classFilter, setClassFilter] = useState('');
  const queryKey = `${slideIndex}:${kind}:${classFilter}`;
  const [page, setPage] = useState<{ key: string; offset: number }>({ key: queryKey, offset: 0 });
  const offset = page.key === queryKey ? page.offset : 0;
  const setOffset = (next: number) => setPage({ key: queryKey, offset: next });

  const [table, setTable] = useState<MeasurementTable | null>(null);
  const [loading, setLoading] = useState(false);

  const wrapRef = useRef<HTMLDivElement>(null);
  const scrollRaf = useRef(0);
  const [scrollPos, setScrollPos] = useState({ top: 0, left: 0, w: 820, h: 460 });

  useLayoutEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const syncSize = () =>
      setScrollPos((p) => (p.w === el.clientWidth && p.h === el.clientHeight ? p : { ...p, w: el.clientWidth || 820, h: el.clientHeight || 460 }));
    syncSize();
    const ro = new ResizeObserver(syncSize);
    ro.observe(el);
    return () => {
      ro.disconnect();
      cancelAnimationFrame(scrollRaf.current);
    };
  }, []);

  useEffect(() => {
    if (slideIndex < 0 || !info) return;
    const ctrl = new AbortController();
    setLoading(true);
    api
      .measurements(slideIndex, { kind, offset, limit: LIMIT, classFilter }, ctrl.signal)
      .then((res) => {
        if (!ctrl.signal.aborted) setTable(res);
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted) reportError(e);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [slideIndex, info, kind, offset, classFilter, annotations, classifyResult]);

  const centroid = useMemo(() => {
    const cols = table?.columns ?? [];
    const x = cols.find((c) => /centroid.?x/i.test(c));
    const y = cols.find((c) => /centroid.?y/i.test(c));
    return x && y ? { x, y, um: /µm|um/i.test(x) } : null;
  }, [table]);

  // Precompute column layout for 2D virtualization (renders ~25 rows x ~12 cols = ~300 <td>
  // instead of 22,000 <td> nodes -> ~70x faster open, paging, and filtering!).
  const colLayout = useMemo(() => {
    const cols = table?.columns ?? [];
    const widths: number[] = new Array(cols.length);
    const offsets: number[] = new Array(cols.length + 1);
    let acc = 0;
    offsets[0] = 0;
    for (let i = 0; i < cols.length; i++) {
      const w = Math.round(colWidthFor(cols[i], i));
      widths[i] = w;
      acc += w;
      offsets[i + 1] = acc;
    }
    return { cols, widths, offsets, totalW: acc };
  }, [table?.columns]);

  const rows = table?.rows ?? [];
  const rowStart = Math.max(0, (Math.floor(scrollPos.top / MEAS_ROW_H) - MEAS_ROW_OVERSCAN) & ~1);
  const rowEnd = Math.min(rows.length, Math.ceil((scrollPos.top + scrollPos.h) / MEAS_ROW_H) + MEAS_ROW_OVERSCAN);
  const topPadH = rowStart * MEAS_ROW_H;
  const botPadH = Math.max(0, (rows.length - rowEnd) * MEAS_ROW_H);

  const nCols = colLayout.cols.length;
  const colStart = nCols > 0 ? Math.max(0, findColAt(colLayout.offsets, scrollPos.left) - MEAS_COL_OVERSCAN) : 0;
  const colEnd = nCols > 0 ? Math.min(nCols, findColAt(colLayout.offsets, scrollPos.left + scrollPos.w) + 1 + MEAS_COL_OVERSCAN) : 0;
  const leftPadW = colLayout.offsets[colStart] ?? 0;
  const rightPadW = Math.max(0, colLayout.totalW - (colLayout.offsets[colEnd] ?? colLayout.totalW));
  const visCols = colLayout.cols.slice(colStart, colEnd);
  const visColSpan = visCols.length + (leftPadW > 0 ? 1 : 0) + (rightPadW > 0 ? 1 : 0);

  const total = table?.total ?? 0;
  const end = Math.min(offset + LIMIT, total);
  const title = kind === 'cells' ? 'Detection measurements' : 'Annotation measurements';

  return (
    <FxWindow
      title={info ? `${title}: ${info.name}` : title}
      onClose={() => closeWindow('measurements')}
      width={Math.min(860, window.innerWidth - 80)}
      height={Math.min(560, window.innerHeight - 120)}
      initial={{ x: 220, y: 120 }}
    >
      <div className="fx-measure">
        <div
          ref={wrapRef}
          className={`fx-table-wrap fx-grow${loading ? ' is-loading' : ''}`}
          onScroll={(e) => {
            const el = e.currentTarget;
            if (scrollRaf.current) return;
            scrollRaf.current = requestAnimationFrame(() => {
              scrollRaf.current = 0;
              setScrollPos({ top: el.scrollTop, left: el.scrollLeft, w: el.clientWidth || 820, h: el.clientHeight || 460 });
            });
          }}
        >
          {table && nCols > 0 && (
            <table className="fx-table fx-numeric" style={{ tableLayout: 'fixed', width: colLayout.totalW }}>
              <colgroup>
                {leftPadW > 0 && <col style={{ width: leftPadW }} />}
                {visCols.map((c, j) => (
                  <col key={c} style={{ width: colLayout.widths[colStart + j] }} />
                ))}
                {rightPadW > 0 && <col style={{ width: rightPadW }} />}
              </colgroup>
              <thead>
                <tr>
                  {leftPadW > 0 && <th aria-hidden="true" style={{ padding: 0, border: 0 }} />}
                  {visCols.map((c) => (
                    <th key={c} title={c}>
                      {c}
                    </th>
                  ))}
                  {rightPadW > 0 && <th aria-hidden="true" style={{ padding: 0, border: 0 }} />}
                </tr>
              </thead>
              <tbody>
                <tr aria-hidden="true" style={{ height: topPadH }}>
                  {topPadH > 0 && <td colSpan={visColSpan} style={{ height: topPadH, padding: 0, border: 0 }} />}
                </tr>
                {rows.slice(rowStart, rowEnd).map((r, slot) => (
                  <tr
                    key={slot}
                    onClick={() => {
                      if (!centroid || !info) return;
                      let x = Number(r[centroid.x]);
                      let y = Number(r[centroid.y]);
                      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
                      if (centroid.um && info.pixel_width_um && info.pixel_height_um) {
                        x /= info.pixel_width_um;
                        y /= info.pixel_height_um;
                      }
                      viewerCmd.centerOn(x, y);
                    }}
                  >
                    {leftPadW > 0 && <td aria-hidden="true" style={{ padding: 0, border: 0 }} />}
                    {visCols.map((c) => (
                      <td key={c} className={typeof r[c] === 'string' ? 'fx-text-cell' : undefined}>
                        {formatNumber(r[c])}
                      </td>
                    ))}
                    {rightPadW > 0 && <td aria-hidden="true" style={{ padding: 0, border: 0 }} />}
                  </tr>
                ))}
                {botPadH > 0 && (
                  <tr aria-hidden="true">
                    <td colSpan={visColSpan} style={{ height: botPadH, padding: 0, border: 0 }} />
                  </tr>
                )}
              </tbody>
            </table>
          )}
        </div>
        <div className="fx-button-row">
          <select
            className="fx-combo"
            value={classFilter}
            onChange={(e) => {
              const next = e.target.value;
              setClassFilter(next);
              setPage({ key: `${slideIndex}:${kind}:${next}`, offset: 0 });
            }}
            aria-label="Class filter"
          >
            <option value="">All classes</option>
            {counts.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name}
              </option>
            ))}
          </select>
          <span className="fx-dim fx-grow">{total > 0 ? `${formatInt(offset + 1)}–${formatInt(end)} of ${formatInt(total)}` : ''}</span>
          <button type="button" className="fx-btn" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - LIMIT))}>
            Previous
          </button>
          <button type="button" className="fx-btn" disabled={end >= total} onClick={() => setOffset(offset + LIMIT)}>
            Next
          </button>
          <button type="button" className="fx-btn" disabled={slideIndex < 0} onClick={() => void saveCsv(slideIndex, kind)}>
            Save
          </button>
        </div>
      </div>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ tissue

function formatDefaultThreshold(mean: number): string {
  return Math.abs(mean) >= 10 ? String(Math.round(mean)) : Number(mean.toPrecision(4)).toString();
}

export function TissueWindow() {
  const info = useStore((s) => s.info);
  const channels = useStore((s) => s.channels);
  const histograms = useStore((s) => s.histograms);
  const classes = useStore((s) => s.project?.classes ?? EMPTY);
  const pw = info?.pixel_width_um ?? null;
  const ph = info?.pixel_height_um ?? null;
  const um = !!(pw && ph);
  const [channel, setChannel] = useState(channels[0]?.index ?? 0);
  const [threshold, setThreshold] = useState(() => {
    const h = histograms?.channels.find((c) => c.index === (channels[0]?.index ?? 0));
    return h ? formatDefaultThreshold(h.mean) : '0';
  });
  const [minArea, setMinArea] = useState(um ? '50000' : '10000');
  const [cls, setCls] = useState(classes.find((c) => /tissue/i.test(c.name))?.name ?? 'Tissue');
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    const area = Number(minArea) || 0;
    setBusy(true);
    const ok = await detectTissue({
      channel,
      threshold: Number(threshold) || 0,
      min_area_px: Math.round(um ? area / (pw! * ph!) : area),
      class_name: cls,
    });
    setBusy(false);
    if (ok) closeWindow('tissue');
  };

  return (
    <FxWindow title="Detect tissue" onClose={() => closeWindow('tissue')} width={340} initial={{ x: 380, y: 140 }} resizable={false}>
      <form
        className="fx-dialog-body fx-grid-form"
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <label>
          <span>Channel</span>
          <select
            className="fx-combo"
            value={channel}
            onChange={(e) => {
              const c = Number(e.target.value);
              setChannel(c);
              const h = histograms?.channels.find((x) => x.index === c);
              if (h) setThreshold(formatDefaultThreshold(h.mean));
            }}
          >
            {channels.map((c) => (
              <option key={c.index} value={c.index}>
                {c.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>Threshold</span>
          <input className="fx-text fx-num" type="number" step="any" value={threshold} onChange={(e) => setThreshold(e.target.value)} />
        </label>
        <label>
          <span>Minimum area {um ? 'µm²' : 'px²'}</span>
          <input className="fx-text fx-num" type="number" min={0} step="any" value={minArea} onChange={(e) => setMinArea(e.target.value)} />
        </label>
        <label>
          <span>Classification</span>
          <input className="fx-text" list="tissue-classes" value={cls} onChange={(e) => setCls(e.target.value)} />
          <datalist id="tissue-classes">
            {classes.map((c) => (
              <option key={c.name} value={c.name} />
            ))}
          </datalist>
        </label>
        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={() => closeWindow('tissue')}>
            Cancel
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy || !cls.trim()}>
            {busy ? 'Detecting' : 'Detect'}
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ cell detection

const NUCLEAR_STAIN = /dapi|hoechst|hematoxylin/i;

function defaultCellThreshold(histograms: Histograms | null, channel: number): string {
  const h = histograms?.channels.find((c) => c.index === channel);
  return h && h.max <= 50 ? '0.75' : '100';
}

function NumField({ label, value, onChange, min }: { label: string; value: string; onChange: (v: string) => void; min?: number }) {
  return (
    <label>
      <span>{label}</span>
      <input className="fx-text fx-num" type="number" step="any" min={min} value={value} onChange={(e) => onChange(e.target.value)} />
    </label>
  );
}

export function CellDetectionWindow() {
  const info = useStore((s) => s.info);
  const channels = useStore((s) => s.channels);
  const histograms = useStore((s) => s.histograms);
  const um = !!(info?.pixel_width_um && info?.pixel_height_um);
  const len = um ? 'µm' : 'px';
  const area = um ? 'µm²' : 'px²';

  const [channel, setChannel] = useState(() => channels.find((c) => NUCLEAR_STAIN.test(c.name))?.index ?? channels[0]?.index ?? 0);
  const [pixelSize, setPixelSize] = useState('0.5');
  const [bgRadius, setBgRadius] = useState(um ? '8' : '15');
  const [reconstruct, setReconstruct] = useState(true);
  const [median, setMedian] = useState('0');
  const [sigma, setSigma] = useState(um ? '1.5' : '3');
  const [minArea, setMinArea] = useState('10');
  const [maxArea, setMaxArea] = useState(um ? '400' : '1000');
  const [threshold, setThreshold] = useState(() => defaultCellThreshold(histograms, channel));
  const [thresholdEdited, setThresholdEdited] = useState(false);
  const [split, setSplit] = useState(true);
  const [expansion, setExpansion] = useState('5');
  const [includeNuclei, setIncludeNuclei] = useState(true);
  const [smooth, setSmooth] = useState(true);
  const [measure, setMeasure] = useState(true);
  const [schema, setSchema] = useState<CellDetectParams['measurement_schema']>('classic');
  const [busy, setBusy] = useState(false);

  // Histograms can arrive after the window opens; follow them until the user sets a threshold.
  useEffect(() => {
    if (!thresholdEdited) setThreshold(defaultCellThreshold(histograms, channel));
  }, [histograms, channel, thresholdEdited]);

  const num = (v: string) => Math.max(0, Number(v) || 0);

  const submit = async () => {
    if (busy) return;
    setBusy(true);
    await detectCells({
      channel,
      requested_pixel_size_um: num(pixelSize),
      background_radius_um: num(bgRadius),
      background_by_reconstruction: reconstruct,
      median_radius_um: num(median),
      sigma_um: num(sigma),
      min_area_um2: num(minArea),
      max_area_um2: num(maxArea),
      threshold: Number(threshold) || 0,
      watershed_post_process: split,
      cell_expansion_um: num(expansion),
      include_nuclei: includeNuclei,
      smooth_boundaries: smooth,
      make_measurements: measure,
      measurement_schema: schema,
    });
    setBusy(false);
  };

  return (
    <FxWindow title="Cell detection" onClose={() => closeWindow('cells')} width={372} initial={{ x: 380, y: 96 }} resizable={false}>
      <form
        className="fx-dialog-body fx-grid-form fx-cell-form"
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <label>
          <span>Detection channel</span>
          <select
            className="fx-combo"
            value={channel}
            onChange={(e) => {
              setChannel(Number(e.target.value));
              setThresholdEdited(false);
            }}
          >
            {channels.map((c) => (
              <option key={c.index} value={c.index}>
                {c.name}
              </option>
            ))}
          </select>
        </label>
        {um && <NumField label="Requested pixel size µm" value={pixelSize} onChange={setPixelSize} min={0} />}

        <hr className="fx-form-rule" />
        <NumField label={`Background radius ${len}`} value={bgRadius} onChange={setBgRadius} min={0} />
        <Check checked={reconstruct} onChange={setReconstruct}>
          Opening by reconstruction
        </Check>
        <NumField label={`Median filter radius ${len}`} value={median} onChange={setMedian} min={0} />
        <NumField label={`Sigma ${len}`} value={sigma} onChange={setSigma} min={0} />
        <NumField label={`Minimum area ${area}`} value={minArea} onChange={setMinArea} min={0} />
        <NumField label={`Maximum area ${area}`} value={maxArea} onChange={setMaxArea} min={0} />

        <hr className="fx-form-rule" />
        <NumField
          label="Threshold"
          value={threshold}
          onChange={(v) => {
            setThreshold(v);
            setThresholdEdited(true);
          }}
        />
        <Check checked={split} onChange={setSplit}>
          Split by shape
        </Check>

        <hr className="fx-form-rule" />
        <NumField label={`Cell expansion ${len}`} value={expansion} onChange={setExpansion} min={0} />
        <Check checked={includeNuclei} onChange={setIncludeNuclei}>
          Include cell nucleus
        </Check>

        <hr className="fx-form-rule" />
        <Check checked={smooth} onChange={setSmooth}>
          Smooth boundaries
        </Check>
        <Check checked={measure} onChange={setMeasure}>
          Make measurements
        </Check>
        <label className={measure ? undefined : 'is-disabled'}>
          <span>Measurements</span>
          <select
            className="fx-combo"
            value={schema}
            disabled={!measure}
            onChange={(e) => setSchema(e.target.value as CellDetectParams['measurement_schema'])}
          >
            <option value="classic">Classic</option>
            <option value="extended">Extended</option>
          </select>
        </label>

        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={() => closeWindow('cells')}>
            Close
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy || channels.length === 0}>
            {busy ? 'Running' : 'Run'}
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ confirm

export function ConfirmDialog() {
  const confirm = useStore((s) => s.confirm);
  const ref = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!confirm) return;
    ref.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        setState({ confirm: null });
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [confirm]);
  if (!confirm) return null;
  const close = () => setState({ confirm: null });
  return (
    <div className="fx-scrim" onPointerDown={(e) => e.target === e.currentTarget && close()}>
      <div className="fx-alert" role="alertdialog" aria-modal="true" aria-label={confirm.question}>
        <p>{confirm.question}</p>
        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={close}>
            Cancel
          </button>
          <button
            ref={ref}
            type="button"
            className="fx-btn fx-default"
            onClick={() => {
              confirm.run();
              close();
            }}
          >
            {confirm.action}
          </button>
        </div>
      </div>
    </div>
  );
}
