import { useEffect, useId, useMemo, useRef, useState } from 'react';
import type { BBox } from '../api/types';
import { Check, FxWindow } from '../components/FxWindow';
import { formatInt, formatNumber } from '../components/ui';
import { reportError, toggleOverlay, viewerCmd } from '../state/actions';
import { getState, setState, useStore } from '../state/store';
import { tmaApi } from './api';
import {
  coreBBox,
  createTmaGrid,
  gridBounds,
  parseTmaLabelString,
  relabelTmaGrid,
  setAllCoresDiameter,
  stepCoreSelection,
  translateTmaGrid,
  updateTmaCore,
} from './model';
import {
  closeTmaWindow,
  commitTmaGrid,
  currentSlideTarget,
  getTmaState,
  openTmaWindow,
  registerTmaDraftFlusher,
  selectAndCenterCore,
  selectCore,
  setRepositionMode,
  setSkipMissingCores,
  syncSlideTma,
  type TmaSlideTarget,
  triggerExportQptma,
  triggerExportTmaCsv,
  useTmaStore,
} from './store';
import { TMA_KEY_NOTE, type TmaMeasurementsResponse } from './types';

// ------------------------------------------------------------------ Specify TMA grid

function defaultDiameterDisplay(width: number, height: number, avgUm: number | null): string {
  if (avgUm) {
    const maxUm = Math.min(width, height) * avgUm;
    return maxUm >= 3000 ? '1000' : String(Math.max(10, Math.round(maxUm * 0.12)));
  }
  return String(Math.max(16, Math.round(Math.min(width, height) * 0.12)));
}

function SpecifyTmaGridWindow() {
  const info = useStore((s) => s.info);
  const annotations = useStore((s) => s.annotations);
  const selectedAnnotationId = useStore((s) => s.selectedAnnotation);
  const z = useStore((s) => s.z);
  const t = useStore((s) => s.t);
  const existingGrid = useTmaStore((s) => s.grid);

  const pw = info?.pixel_width_um ?? null;
  const ph = info?.pixel_height_um ?? null;
  const avgUm = pw && ph ? (pw + ph) * 0.5 : null;
  const unit = avgUm ? 'µm' : 'px';

  const selectedAnn = useMemo(
    () => (selectedAnnotationId ? annotations.find((a) => String(a.id) === selectedAnnotationId) ?? null : null),
    [annotations, selectedAnnotationId],
  );

  const [hLabels, setHLabels] = useState(() => existingGrid?.label_config?.h_labels ?? '1-6');
  const [vLabels, setVLabels] = useState(() => existingGrid?.label_config?.v_labels ?? 'A-D');
  const [rowFirst, setRowFirst] = useState(() => existingGrid?.label_config?.row_first ?? true);
  const [diameter, setDiameter] = useState(() => {
    const prevPx = existingGrid?.label_config?.diameter_px;
    if (prevPx && prevPx > 0) {
      return String(Math.round(avgUm ? prevPx * avgUm : prevPx));
    }
    return defaultDiameterDisplay(info?.width ?? 1000, info?.height ?? 1000, avgUm);
  });
  const [regionMode, setRegionMode] = useState<'image' | 'annotation' | 'custom'>(() =>
    selectedAnn ? 'annotation' : 'image',
  );
  const [customX, setCustomX] = useState(() => String(Math.round((info?.width ?? 1000) * 0.1)));
  const [customY, setCustomY] = useState(() => String(Math.round((info?.height ?? 1000) * 0.1)));
  const [customW, setCustomW] = useState(() => String(Math.round((info?.width ?? 1000) * 0.8)));
  const [customH, setCustomH] = useState(() => String(Math.round((info?.height ?? 1000) * 0.8)));
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (!info) return null;

  const parsedCols = parseTmaLabelString(hLabels);
  const parsedRows = parseTmaLabelString(vLabels);
  const previewText =
    parsedCols.length > 0 && parsedRows.length > 0
      ? `${parsedRows.length} × ${parsedCols.length} (${formatInt(parsedRows.length * parsedCols.length)} cores)`
      : '';

  const effRegionMode = regionMode === 'annotation' && !selectedAnn ? 'image' : regionMode;

  const buildRegion = (): BBox | null => {
    if (effRegionMode === 'annotation' && selectedAnn) {
      return selectedAnn.bbox;
    }
    if (effRegionMode === 'custom') {
      const x = Number(customX);
      const y = Number(customY);
      const w = Number(customW);
      const h = Number(customH);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
        return null;
      }
      return [x, y, x + w, y + h];
    }
    return [0, 0, info.width, info.height];
  };

  const applyCreate = async () => {
    const region = buildRegion();
    if (!region) {
      setError('Enter valid positive grid bounds.');
      return;
    }
    const rawDiam = Number(diameter);
    const diameterPx = avgUm ? rawDiam / avgUm : rawDiam;
    const res = createTmaGrid({
      hLabels,
      vLabels,
      rowFirst,
      diameterPx,
      region,
      z,
      t,
    });
    if ('error' in res) {
      setError(res.error);
      return;
    }
    setError(null);
    setBusy(true);
    const ok = await commitTmaGrid(res.grid, {
      selectCoreId: res.grid.cores[0]?.id ?? null,
      toastMessage: `Created ${res.grid.grid_height}×${res.grid.grid_width} TMA grid`,
    });
    setBusy(false);
    if (ok) {
      if (!getState().overlays.tmaGrid) toggleOverlay('tmaGrid');
      const b = gridBounds(res.grid);
      if (b) viewerCmd.showBBox(b);
      closeTmaWindow('specify');
    }
  };

  const submit = () => {
    if (busy) return;
    if (existingGrid) {
      setState({
        confirm: {
          question: 'Replace existing TMA grid?',
          action: 'Replace',
          run: () => void applyCreate(),
        },
      });
      return;
    }
    void applyCreate();
  };

  return (
    <FxWindow
      title="Specify TMA grid"
      onClose={() => closeTmaWindow('specify')}
      width={368}
      initial={{ x: 360, y: 120 }}
      resizable={false}
    >
      <form
        className="tma-form"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <label>
          <span>Column labels</span>
          <input
            className="fx-text"
            value={hLabels}
            placeholder="1-6 or 1 2 4 5"
            onChange={(e) => {
              setHLabels(e.target.value);
              setError(null);
            }}
          />
        </label>
        <label>
          <span>Row labels</span>
          <input
            className="fx-text"
            value={vLabels}
            placeholder="A-D or A B D E"
            onChange={(e) => {
              setVLabels(e.target.value);
              setError(null);
            }}
          />
        </label>
        <label>
          <span>Label order</span>
          <select
            className="fx-combo"
            value={rowFirst ? 'row' : 'col'}
            onChange={(e) => setRowFirst(e.target.value === 'row')}
          >
            <option value="row">Row first</option>
            <option value="col">Column first</option>
          </select>
        </label>
        <label>
          <span>Core diameter {unit}</span>
          <input
            className="fx-text fx-num"
            type="number"
            min={0.01}
            step="any"
            value={diameter}
            onChange={(e) => {
              setDiameter(e.target.value);
              setError(null);
            }}
          />
        </label>
        <label>
          <span>Grid bounds</span>
          <select
            className="fx-combo"
            value={effRegionMode}
            onChange={(e) => setRegionMode(e.target.value as 'image' | 'annotation' | 'custom')}
          >
            <option value="image">Full image</option>
            <option value="annotation" disabled={!selectedAnn}>
              Selected annotation
            </option>
            <option value="custom">Custom bounds</option>
          </select>
        </label>

        {effRegionMode === 'custom' && (
          <div className="tma-bounds-grid">
            <label>
              <span>X px</span>
              <input className="fx-text fx-num" type="number" step="any" value={customX} onChange={(e) => setCustomX(e.target.value)} />
            </label>
            <label>
              <span>Y px</span>
              <input className="fx-text fx-num" type="number" step="any" value={customY} onChange={(e) => setCustomY(e.target.value)} />
            </label>
            <label>
              <span>Width</span>
              <input className="fx-text fx-num" type="number" min={1} step="any" value={customW} onChange={(e) => setCustomW(e.target.value)} />
            </label>
            <label>
              <span>Height</span>
              <input className="fx-text fx-num" type="number" min={1} step="any" value={customH} onChange={(e) => setCustomH(e.target.value)} />
            </label>
          </div>
        )}

        {error && <div className="tma-error">{error}</div>}

        <div className="fx-button-row">
          <span className="fx-dim fx-grow">{previewText}</span>
          <button type="button" className="fx-btn" onClick={() => closeTmaWindow('specify')}>
            Cancel
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy || parsedCols.length === 0 || parsedRows.length === 0}>
            {busy ? 'Creating' : 'Create'}
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ Relabel TMA grid

function RelabelTmaGridWindow() {
  const grid = useTmaStore((s) => s.grid);
  const [hLabels, setHLabels] = useState(() => grid?.label_config?.h_labels ?? (grid ? `1-${grid.grid_width}` : '1-6'));
  const [vLabels, setVLabels] = useState(() => {
    if (grid?.label_config?.v_labels) return grid.label_config.v_labels;
    if (!grid) return 'A-D';
    return grid.grid_height <= 26 ? `A-${String.fromCharCode(64 + grid.grid_height)}` : `1-${grid.grid_height}`;
  });
  const [rowFirst, setRowFirst] = useState(() => grid?.label_config?.row_first ?? true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (!grid) return null;

  const submit = async () => {
    const res = relabelTmaGrid(grid, hLabels, vLabels, rowFirst);
    if ('error' in res) {
      setError(res.error);
      return;
    }
    setError(null);
    setBusy(true);
    const ok = await commitTmaGrid(res.grid, { toastMessage: 'Relabeled TMA grid' });
    setBusy(false);
    if (ok) closeTmaWindow('relabel');
  };

  return (
    <FxWindow
      title="Relabel TMA grid"
      onClose={() => closeTmaWindow('relabel')}
      width={348}
      initial={{ x: 390, y: 150 }}
      resizable={false}
    >
      <form
        className="tma-form"
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <label>
          <span>Column labels</span>
          <input
            className="fx-text"
            value={hLabels}
            onChange={(e) => {
              setHLabels(e.target.value);
              setError(null);
            }}
          />
        </label>
        <label>
          <span>Row labels</span>
          <input
            className="fx-text"
            value={vLabels}
            onChange={(e) => {
              setVLabels(e.target.value);
              setError(null);
            }}
          />
        </label>
        <label>
          <span>Label order</span>
          <select
            className="fx-combo"
            value={rowFirst ? 'row' : 'col'}
            onChange={(e) => setRowFirst(e.target.value === 'row')}
          >
            <option value="row">Row first</option>
            <option value="col">Column first</option>
          </select>
        </label>
        {error && <div className="tma-error">{error}</div>}
        <div className="fx-button-row">
          <span className="fx-dim fx-grow">
            {grid.grid_height} × {grid.grid_width} grid
          </span>
          <button type="button" className="fx-btn" onClick={() => closeTmaWindow('relabel')}>
            Cancel
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy}>
            Apply
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ TMA core editor

function TmaCoreEditorWindow() {
  const info = useStore((s) => s.info);
  const grid = useTmaStore((s) => s.grid);
  const selectedCoreId = useTmaStore((s) => s.selectedCoreId);
  const skipMissing = useTmaStore((s) => s.skipMissing);
  const repositionMode = useTmaStore((s) => s.repositionMode);
  const slideKey = useTmaStore((s) => s.slideKey);
  const syncRev = useTmaStore((s) => s.syncRev);

  const pw = info?.pixel_width_um ?? null;
  const ph = info?.pixel_height_um ?? null;
  const avgUm = pw && ph ? (pw + ph) * 0.5 : null;
  const unit = avgUm ? 'µm' : 'px';

  const core = useMemo(() => {
    if (!grid || grid.cores.length === 0) return null;
    return (selectedCoreId ? grid.cores.find((c) => c.id === selectedCoreId) : null) ?? grid.cores[0];
  }, [grid, selectedCoreId]);

  // Keep selection populated when opening editor with no core selected yet.
  useEffect(() => {
    if (core && selectedCoreId !== core.id) {
      selectCore(core.id);
    }
  }, [core, selectedCoreId]);

  const diamId = useId();
  const nameRef = useRef<HTMLInputElement>(null);
  const caseRef = useRef<HTMLInputElement>(null);
  const noteRef = useRef<HTMLInputElement>(null);
  const cxRef = useRef<HTMLInputElement>(null);
  const cyRef = useRef<HTMLInputElement>(null);
  const diamRef = useRef<HTMLInputElement>(null);

  const [name, setName] = useState('');
  const [caseId, setCaseId] = useState('');
  const [note, setNote] = useState('');
  const [cx, setCx] = useState('');
  const [cy, setCy] = useState('');
  const [diam, setDiam] = useState('');
  const [metaDrafts, setMetaDrafts] = useState<Record<string, string>>({});
  const [shiftDx, setShiftDx] = useState('0');
  const [shiftDy, setShiftDy] = useState('0');
  const [newMetaKey, setNewMetaKey] = useState('');
  const [newMetaVal, setNewMetaVal] = useState('');

  const lastSyncRef = useRef<{ coreId: string; syncRev: number }>({ coreId: '', syncRev: -1 });
  const draftRef = useRef<{
    target: TmaSlideTarget | null;
    coreId: string;
    avgUm: number | null;
    name: string;
    caseId: string;
    note: string;
    cx: string;
    cy: string;
    diam: string;
    metaDrafts: Record<string, string>;
  }>({
    target: null,
    coreId: '',
    avgUm: null,
    name: '',
    caseId: '',
    note: '',
    cx: '',
    cy: '',
    diam: '',
    metaDrafts: {},
  });

  useEffect(() => {
    if (!core) return;
    const forceSync = lastSyncRef.current.coreId !== core.id || lastSyncRef.current.syncRev !== syncRev;
    lastSyncRef.current = { coreId: core.id, syncRev };
    const active = document.activeElement;
    if (forceSync || active !== nameRef.current) setName(core.name);
    if (forceSync || active !== caseRef.current) setCaseId(core.case_id ?? '');
    if (forceSync || active !== noteRef.current) setNote(core.metadata[TMA_KEY_NOTE] ?? '');
    if (forceSync || active !== cxRef.current) setCx(core.x.toFixed(1));
    if (forceSync || active !== cyRef.current) setCy(core.y.toFixed(1));
    if (forceSync || active !== diamRef.current) {
      const meanPx = (core.diameter_x + core.diameter_y) * 0.5;
      setDiam((avgUm ? meanPx * avgUm : meanPx).toFixed(1));
    }
    const nextMetaDrafts: Record<string, string> = {};
    for (const [k, v] of Object.entries(core.metadata)) {
      if (k !== TMA_KEY_NOTE) nextMetaDrafts[k] = v;
    }
    if (forceSync) {
      setMetaDrafts(nextMetaDrafts);
    } else {
      setMetaDrafts((prev) => {
        const merged: Record<string, string> = {};
        for (const [k, v] of Object.entries(nextMetaDrafts)) {
          merged[k] = k in prev && active?.getAttribute('data-tma-meta-key') === k ? prev[k] : v;
        }
        return merged;
      });
    }
  }, [core, avgUm, syncRev]);

  const activeTarget = useMemo(() => {
    const t = currentSlideTarget();
    return t && t.slideKey === slideKey ? t : null;
  }, [slideKey, info]);

  draftRef.current = {
    target: activeTarget,
    coreId: core?.id ?? '',
    avgUm,
    name,
    caseId,
    note,
    cx,
    cy,
    diam,
    metaDrafts,
  };

  const flushDraftsRef = useRef<() => void>(() => {});
  flushDraftsRef.current = () => {
    const d = draftRef.current;
    const tma = getTmaState();
    if (!d.target || !d.coreId || !tma.grid || tma.slideKey !== d.target.slideKey) return;
    const curCore = tma.grid.cores.find((c) => c.id === d.coreId);
    if (!curCore) return;

    const patch: Parameters<typeof updateTmaCore>[2] = {};
    let changed = false;

    if (d.name !== curCore.name) {
      patch.name = d.name;
      changed = true;
    }

    const nextCase = d.caseId.trim() || null;
    if (nextCase !== curCore.case_id) {
      patch.case_id = nextCase;
      changed = true;
    }

    const nextMeta: Record<string, string> = { ...curCore.metadata };
    let metaChanged = false;
    const prevNote = curCore.metadata[TMA_KEY_NOTE] ?? '';
    if (d.note !== prevNote) {
      if (d.note) nextMeta[TMA_KEY_NOTE] = d.note;
      else delete nextMeta[TMA_KEY_NOTE];
      metaChanged = true;
    }
    for (const [k, v] of Object.entries(d.metaDrafts)) {
      if (!(k in curCore.metadata)) continue;
      if (v !== curCore.metadata[k]) {
        if (v) nextMeta[k] = v;
        else delete nextMeta[k];
        metaChanged = true;
      }
    }
    if (metaChanged) {
      patch.metadata = nextMeta;
      changed = true;
    }

    const nx = Number(d.cx);
    const ny = Number(d.cy);
    const nd = Number(d.diam);
    const dPx = d.avgUm ? nd / d.avgUm : nd;
    if (
      Number.isFinite(nx) &&
      Number.isFinite(ny) &&
      Number.isFinite(dPx) &&
      dPx > 0 &&
      (Math.abs(nx - curCore.x) >= 0.05 ||
        Math.abs(ny - curCore.y) >= 0.05 ||
        Math.abs(dPx - (curCore.diameter_x + curCore.diameter_y) * 0.5) >= 0.05)
    ) {
      patch.x = nx;
      patch.y = ny;
      patch.diameter_x = dPx;
      patch.diameter_y = dPx;
      changed = true;
    }

    if (changed) {
      void commitTmaGrid(updateTmaCore(tma.grid, curCore.id, patch), {
        target: d.target,
        preserveSelection: true,
      });
    }
  };

  useEffect(() => {
    return registerTmaDraftFlusher(() => flushDraftsRef.current());
  }, []);

  if (!grid || !core) return null;

  const customMeta = Object.entries(core.metadata).filter(([k]) => k !== TMA_KEY_NOTE);

  const commitCorePatch = (patch: Parameters<typeof updateTmaCore>[2]) => {
    const next = updateTmaCore(grid, core.id, patch);
    void commitTmaGrid(next, { target: activeTarget ?? undefined, preserveSelection: true });
  };

  const commitName = () => {
    if (name === core.name) return;
    commitCorePatch({ name });
  };

  const commitCaseId = () => {
    const trimmed = caseId.trim();
    if (trimmed !== caseId) setCaseId(trimmed);
    const nextCase = trimmed || null;
    if (nextCase === core.case_id) return;
    commitCorePatch({ case_id: nextCase });
  };

  const commitNote = () => {
    const prevNote = core.metadata[TMA_KEY_NOTE] ?? '';
    if (note === prevNote) return;
    const nextMeta = { ...core.metadata };
    if (note) nextMeta[TMA_KEY_NOTE] = note;
    else delete nextMeta[TMA_KEY_NOTE];
    commitCorePatch({ metadata: nextMeta });
  };

  const commitMetaValue = (k: string) => {
    const val = metaDrafts[k] ?? '';
    if (val === (core.metadata[k] ?? '')) return;
    const nextMeta = { ...core.metadata };
    if (val) nextMeta[k] = val;
    else delete nextMeta[k];
    commitCorePatch({ metadata: nextMeta });
  };

  const commitGeometry = () => {
    const nx = Number(cx);
    const ny = Number(cy);
    const nd = Number(diam);
    const dPx = avgUm ? nd / avgUm : nd;
    if (!Number.isFinite(nx) || !Number.isFinite(ny) || !Number.isFinite(dPx) || dPx <= 0) return;
    if (
      Math.abs(nx - core.x) < 0.05 &&
      Math.abs(ny - core.y) < 0.05 &&
      Math.abs(dPx - (core.diameter_x + core.diameter_y) * 0.5) < 0.05
    ) {
      return;
    }
    commitCorePatch({ x: nx, y: ny, diameter_x: dPx, diameter_y: dPx });
  };

  const stepCore = (delta: 1 | -1) => {
    flushDraftsRef.current();
    const curGrid = getTmaState().grid ?? grid;
    const next = stepCoreSelection(curGrid, core.id, delta, skipMissing);
    if (next) selectAndCenterCore(next.id, false);
  };

  const applyDiameterToAll = () => {
    const nd = Number(diam);
    const dPx = avgUm ? nd / avgUm : nd;
    if (!Number.isFinite(dPx) || dPx <= 0) return;
    void commitTmaGrid(setAllCoresDiameter(grid, dPx), {
      target: activeTarget ?? undefined,
      toastMessage: 'Updated all core diameters',
    });
  };

  const applyShift = () => {
    const dx = Number(shiftDx);
    const dy = Number(shiftDy);
    if (!Number.isFinite(dx) || !Number.isFinite(dy) || (dx === 0 && dy === 0)) return;
    void commitTmaGrid(translateTmaGrid(grid, dx, dy), {
      target: activeTarget ?? undefined,
      toastMessage: 'Shifted TMA grid',
    });
  };

  const addMetadataEntry = () => {
    const k = newMetaKey.trim();
    const v = newMetaVal.trim();
    if (!k || !v) return;
    const nextMeta = { ...core.metadata, [k]: v };
    commitCorePatch({ metadata: nextMeta });
    setNewMetaKey('');
    setNewMetaVal('');
  };

  const removeMetadataEntry = (k: string) => {
    const nextMeta = { ...core.metadata };
    delete nextMeta[k];
    commitCorePatch({ metadata: nextMeta });
  };

  return (
    <FxWindow
      title="TMA core editor"
      onClose={() => {
        flushDraftsRef.current();
        closeTmaWindow('editor');
      }}
      width={364}
      initial={{ x: window.innerWidth - 404, y: 96 }}
    >
      <div className="tma-form">
        <div className="tma-nav-bar">
          <button type="button" className="fx-btn fx-btn-sm" onClick={() => stepCore(-1)} aria-label="Previous core">
            Prev
          </button>
          <select
            className="fx-combo"
            value={core.id}
            aria-label="Selected TMA core"
            onChange={(e) => {
              flushDraftsRef.current();
              selectAndCenterCore(e.target.value, false);
            }}
          >
            {grid.cores.map((c, idx) => {
              const r = Math.floor(idx / grid.grid_width) + 1;
              const col = (idx % grid.grid_width) + 1;
              const tag = c.missing ? ' (missing)' : '';
              return (
                <option key={c.id} value={c.id}>
                  {c.name || `R${r}-C${col}`} ({r},{col}){tag}
                </option>
              );
            })}
          </select>
          <button type="button" className="fx-btn fx-btn-sm" onClick={() => stepCore(1)} aria-label="Next core">
            Next
          </button>
        </div>

        <div className="tma-nav-sub">
          <Check checked={skipMissing} onChange={setSkipMissingCores}>
            Skip missing
          </Check>
          <button type="button" className="fx-btn fx-btn-sm" onClick={() => viewerCmd.showBBox(coreBBox(core))}>
            Center
          </button>
        </div>

        <hr className="fx-form-rule" />

        <label>
          <span>Core name</span>
          <input
            ref={nameRef}
            className="fx-text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            onBlur={commitName}
            onKeyDown={(e) => e.key === 'Enter' && commitName()}
          />
        </label>

        <label>
          <span>Case ID</span>
          <input
            ref={caseRef}
            className="fx-text"
            value={caseId}
            onChange={(e) => setCaseId(e.target.value)}
            onBlur={commitCaseId}
            onKeyDown={(e) => e.key === 'Enter' && commitCaseId()}
          />
        </label>

        <label>
          <span>Note</span>
          <input
            ref={noteRef}
            className="fx-text"
            value={note}
            onChange={(e) => setNote(e.target.value)}
            onBlur={commitNote}
            onKeyDown={(e) => e.key === 'Enter' && commitNote()}
          />
        </label>

        <Check checked={core.missing} onChange={(v) => commitCorePatch({ missing: v })}>
          Missing core
        </Check>

        <div className="tma-field-row">
          <span>Center X / Y px</span>
          <div className="tma-inline-pair">
            <input
              ref={cxRef}
              className="fx-text fx-num"
              type="number"
              step="any"
              aria-label="Center X px"
              value={cx}
              onChange={(e) => setCx(e.target.value)}
              onBlur={commitGeometry}
              onKeyDown={(e) => e.key === 'Enter' && commitGeometry()}
            />
            <input
              ref={cyRef}
              className="fx-text fx-num"
              type="number"
              step="any"
              aria-label="Center Y px"
              value={cy}
              onChange={(e) => setCy(e.target.value)}
              onBlur={commitGeometry}
              onKeyDown={(e) => e.key === 'Enter' && commitGeometry()}
            />
          </div>
        </div>

        <div className="tma-field-row">
          <label htmlFor={diamId}>Diameter {unit}</label>
          <div className="tma-inline-action">
            <input
              id={diamId}
              ref={diamRef}
              className="fx-text fx-num"
              type="number"
              min={0.01}
              step="any"
              value={diam}
              onChange={(e) => setDiam(e.target.value)}
              onBlur={commitGeometry}
              onKeyDown={(e) => e.key === 'Enter' && commitGeometry()}
            />
            <button type="button" className="fx-btn fx-btn-sm" onClick={applyDiameterToAll}>
              Apply to all
            </button>
          </div>
        </div>

        <div className="tma-segment-row">
          <span>Drag on slide</span>
          <div className="tma-segment" role="group" aria-label="Drag mode">
            <button
              type="button"
              className={`fx-btn${repositionMode === 'none' ? ' is-selected' : ''}`}
              onClick={() => setRepositionMode('none')}
            >
              Off
            </button>
            <button
              type="button"
              className={`fx-btn${repositionMode === 'core' ? ' is-selected' : ''}`}
              onClick={() => setRepositionMode('core')}
            >
              Core
            </button>
            <button
              type="button"
              className={`fx-btn${repositionMode === 'grid' ? ' is-selected' : ''}`}
              onClick={() => setRepositionMode('grid')}
            >
              Grid
            </button>
          </div>
        </div>

        <details className="tma-details">
          <summary>Shift grid</summary>
          <div className="tma-details-body">
            <div className="tma-shift-row">
              <span>dX</span>
              <input className="fx-text fx-num" type="number" step="any" value={shiftDx} onChange={(e) => setShiftDx(e.target.value)} />
              <span>dY</span>
              <input className="fx-text fx-num" type="number" step="any" value={shiftDy} onChange={(e) => setShiftDy(e.target.value)} />
              <button type="button" className="fx-btn fx-btn-sm" onClick={applyShift}>
                Shift
              </button>
            </div>
          </div>
        </details>

        <details className="tma-details">
          <summary>Metadata{customMeta.length > 0 ? ` (${customMeta.length})` : ''}</summary>
          <div className="tma-details-body">
            {customMeta.map(([k, v]) => (
              <div key={k} className="tma-meta-row">
                <input className="fx-text" value={k} readOnly aria-label={`Metadata key ${k}`} />
                <input
                  className="fx-text"
                  data-tma-meta-key={k}
                  value={metaDrafts[k] ?? v}
                  aria-label={`Metadata value ${k}`}
                  onChange={(e) => {
                    const nextVal = e.target.value;
                    setMetaDrafts((prev) => ({ ...prev, [k]: nextVal }));
                  }}
                  onBlur={() => commitMetaValue(k)}
                  onKeyDown={(e) => e.key === 'Enter' && commitMetaValue(k)}
                />
                <button type="button" className="fx-btn fx-btn-sm" onClick={() => removeMetadataEntry(k)} aria-label={`Remove ${k}`}>
                  ×
                </button>
              </div>
            ))}
            <div className="tma-meta-row">
              <input
                className="fx-text"
                placeholder="Key"
                value={newMetaKey}
                onChange={(e) => setNewMetaKey(e.target.value)}
              />
              <input
                className="fx-text"
                placeholder="Value"
                value={newMetaVal}
                onChange={(e) => setNewMetaVal(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && addMetadataEntry()}
              />
              <button
                type="button"
                className="fx-btn fx-btn-sm"
                disabled={!newMetaKey.trim() || !newMetaVal.trim()}
                onClick={addMetadataEntry}
              >
                Add
              </button>
            </div>
          </div>
        </details>
      </div>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ TMA measurements

function TmaMeasurementsWindow() {
  const projectPath = useStore((s) => s.project?.path ?? '');
  const slideIndex = useStore((s) => s.slideIndex);
  const info = useStore((s) => s.info);
  const annotations = useStore((s) => s.annotations);
  const objectsRev = useStore((s) => s.objectsRev);
  const classifyResult = useStore((s) => s.classifyResult);

  const grid = useTmaStore((s) => s.grid);
  const gridRev = useTmaStore((s) => s.gridRev);
  const selectedCoreId = useTmaStore((s) => s.selectedCoreId);

  const [includeMissing, setIncludeMissing] = useState(true);
  const [search, setSearch] = useState('');
  const [sort, setSort] = useState<{ col: string; dir: 1 | -1 } | null>(null);
  const [data, setData] = useState<TmaMeasurementsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [exporting, setExporting] = useState(false);

  useEffect(() => {
    if (slideIndex < 0 || !info) return;
    const ctrl = new AbortController();
    setLoading(true);
    const binding = projectPath && info.id ? { projectPath, entryId: info.id } : undefined;
    tmaApi
      .measurements(slideIndex, { includeMissing, search }, ctrl.signal, binding)
      .then((res) => {
        if (!ctrl.signal.aborted) setData(res);
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted) reportError(e);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [projectPath, slideIndex, info, gridRev, objectsRev, classifyResult, annotations, includeMissing, search]);

  const sortedRows = useMemo(() => {
    const rows = data?.rows ?? [];
    if (!sort) return rows;
    const { col, dir } = sort;
    return [...rows].sort((a, b) => {
      const av = a.values[col];
      const bv = b.values[col];
      if (av === bv) return 0;
      if (av === null || av === undefined || av === '') return 1;
      if (bv === null || bv === undefined || bv === '') return -1;
      if (typeof av === 'number' && typeof bv === 'number') return (av - bv) * dir;
      return String(av).localeCompare(String(bv), undefined, { numeric: true }) * dir;
    });
  }, [data?.rows, sort]);

  const toggleSort = (col: string) => {
    setSort((cur) => (cur && cur.col === col ? { col, dir: cur.dir === 1 ? -1 : 1 } : { col, dir: 1 }));
  };

  const title = info ? `TMA measurements: ${info.name}` : 'TMA measurements';
  const summaryText = data
    ? data.missing_count > 0
      ? `${formatInt(data.present_count)} present, ${formatInt(data.missing_count)} missing`
      : `${formatInt(data.total)} ${data.total === 1 ? 'core' : 'cores'}`
    : '';

  return (
    <FxWindow
      title={title}
      onClose={() => closeTmaWindow('measurements')}
      width={Math.min(880, window.innerWidth - 80)}
      height={Math.min(540, window.innerHeight - 120)}
      initial={{ x: 200, y: 110 }}
    >
      <div className="fx-measure">
        {!grid ? (
          <div className="tma-empty">
            <span>No TMA grid on this slide.</span>
            <button type="button" className="fx-btn fx-default" onClick={() => openTmaWindow('specify')}>
              Specify TMA grid...
            </button>
          </div>
        ) : (
          <>
            <div className={`fx-table-wrap fx-grow${loading ? ' is-loading' : ''}`}>
              {data && data.columns.length > 0 && (
                <table className="fx-table fx-numeric tma-table">
                  <thead>
                    <tr>
                      {data.columns.map((col) => {
                        const arrow = sort?.col === col ? (sort.dir === 1 ? ' ▲' : ' ▼') : '';
                        const ariaSort = sort?.col === col ? (sort.dir === 1 ? 'ascending' : 'descending') : 'none';
                        return (
                          <th
                            key={col}
                            className="is-sortable"
                            aria-sort={ariaSort}
                            title={col}
                            onClick={() => toggleSort(col)}
                          >
                            {col}
                            {arrow}
                          </th>
                        );
                      })}
                    </tr>
                  </thead>
                  <tbody>
                    {sortedRows.map((row) => {
                      const isSel = row.id === selectedCoreId;
                      return (
                        <tr
                          key={row.id}
                          className={`${isSel ? 'is-selected' : ''}${row.missing ? ' tma-row-missing' : ''}`.trim()}
                          onClick={() => selectAndCenterCore(row.id, false)}
                          onDoubleClick={() => {
                            selectAndCenterCore(row.id, true);
                            openTmaWindow('editor');
                          }}
                        >
                          {data.columns.map((col) => {
                            const val = row.values[col];
                            return (
                              <td key={col} className={typeof val === 'string' ? 'fx-text-cell' : undefined}>
                                {formatNumber(val)}
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
            <div className="fx-button-row">
              <input
                className="fx-text tma-measure-filter"
                placeholder="Filter cores"
                aria-label="Filter TMA cores"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
              <Check checked={includeMissing} onChange={setIncludeMissing}>
                Show missing
              </Check>
              <span className="fx-dim fx-grow">{summaryText}</span>
              <button
                type="button"
                className="fx-btn"
                disabled={!selectedCoreId}
                onClick={() => openTmaWindow('editor')}
              >
                Edit core
              </button>
              <button
                type="button"
                className="fx-btn"
                disabled={slideIndex < 0 || exporting}
                onClick={() => {
                  setExporting(true);
                  void triggerExportQptma().finally(() => setExporting(false));
                }}
              >
                Export .qptma
              </button>
              <button
                type="button"
                className="fx-btn fx-default"
                disabled={slideIndex < 0 || exporting}
                onClick={() => {
                  setExporting(true);
                  void triggerExportTmaCsv(includeMissing).finally(() => setExporting(false));
                }}
              >
                Save CSV
              </button>
            </div>
          </>
        )}
      </div>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ exported container

export function TmaWindows() {
  const projectPath = useStore((s) => s.project?.path ?? '');
  const slideIndex = useStore((s) => s.slideIndex);
  const infoId = useStore((s) => s.info?.id ?? '');
  const hasSlide = useStore((s) => !!s.info);
  const windows = useTmaStore((s) => s.windows);
  const hasGrid = useTmaStore((s) => !!s.grid);

  useEffect(() => {
    const key = infoId && slideIndex >= 0 ? `${projectPath}:${slideIndex}:${infoId}` : '';
    syncSlideTma(slideIndex, key);
  }, [projectPath, slideIndex, infoId]);

  if (!hasSlide) return null;

  return (
    <>
      {windows.specify && <SpecifyTmaGridWindow />}
      {windows.relabel && hasGrid && <RelabelTmaGridWindow />}
      {windows.editor && hasGrid && <TmaCoreEditorWindow />}
      {windows.measurements && <TmaMeasurementsWindow />}
    </>
  );
}
