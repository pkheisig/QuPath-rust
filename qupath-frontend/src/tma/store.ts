import { useSyncExternalStore } from 'react';
import { saveText } from '../api/saveText';
import { reportError, viewerCmd } from '../state/actions';
import { getState, toast } from '../state/store';
import { tmaApi } from './api';
import {
  coreBBox,
  insertTmaColumn,
  insertTmaRow,
  removeTmaColumn,
  removeTmaRow,
  resetTmaMetadata,
  updateTmaCore,
} from './model';
import { createTmaPersistence, type TmaSlideTarget } from './persistence';
import type { TmaCore, TmaGrid, TmaRepositionMode, TmaWindowName } from './types';

export type { TmaSlideTarget } from './persistence';

export interface TmaWindowsState {
  specify: boolean;
  relabel: boolean;
  editor: boolean;
  measurements: boolean;
}

export interface TmaState {
  slideKey: string;
  slideIndex: number;
  grid: TmaGrid | null;
  undoGrid: TmaGrid | null;
  storagePath: string | null;
  loading: boolean;
  saving: boolean;
  selectedCoreId: string | null;
  hoverCoreId: string | null;
  showLabels: boolean;
  skipMissing: boolean;
  repositionMode: TmaRepositionMode;
  windows: TmaWindowsState;
  gridRev: number;
  syncRev: number;
}

const initial: TmaState = {
  slideKey: '',
  slideIndex: -1,
  grid: null,
  undoGrid: null,
  storagePath: null,
  loading: false,
  saving: false,
  selectedCoreId: null,
  hoverCoreId: null,
  showLabels: true,
  skipMissing: false,
  repositionMode: 'none',
  windows: { specify: false, relabel: false, editor: false, measurements: false },
  gridRev: 0,
  syncRev: 0,
};

let state: TmaState = initial;
const listeners = new Set<() => void>();

export function getTmaState(): TmaState {
  return state;
}

function setTmaState(patch: Partial<TmaState> | ((s: TmaState) => Partial<TmaState>)): void {
  const next = typeof patch === 'function' ? patch(state) : patch;
  state = { ...state, ...next };
  for (const l of listeners) l();
}

export function subscribeTma(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useTmaStore<T>(selector: (s: TmaState) => T): T {
  return useSyncExternalStore(subscribeTma, () => selector(state), () => selector(state));
}

// ------------------------------------------------------------------ persistence & slide sync

let loadCtrl: AbortController | null = null;

const persistence = createTmaPersistence({
  getActiveSlideKey: () => state.slideKey,
  setSavingForActive: (saving) => setTmaState({ saving }),
  applyServerStateForActive: ({ grid, storagePath, selectFirstCore, undoGrid, bumpSyncRev }) => {
    setTmaState((s) => ({
      grid,
      storagePath,
      undoGrid: undoGrid !== undefined ? undoGrid : s.undoGrid,
      selectedCoreId: selectFirstCore
        ? grid?.cores[0]?.id ?? null
        : grid && s.selectedCoreId && grid.cores.some((c) => c.id === s.selectedCoreId)
          ? s.selectedCoreId
          : null,
      repositionMode: grid ? s.repositionMode : 'none',
      gridRev: s.gridRev + 1,
      syncRev: bumpSyncRev ? s.syncRev + 1 : s.syncRev,
    }));
  },
  onError: (err) => reportError(err),
  onToast: (msg) => toast(msg),
  api: tmaApi,
});

export function registerTmaDraftFlusher(fn: () => void): () => void {
  return persistence.registerDraftFlusher(fn);
}

/**
 * Flush any uncommitted editor drafts and await all serialized TMA writes.
 * Call and await before switching projects so no delayed POST can race the switch.
 */
export async function flushPendingTmaSave(): Promise<boolean> {
  return await persistence.flushPending();
}

export function currentSlideTarget(): TmaSlideTarget | null {
  const s = getState();
  const projectPath = s.project?.path ?? '';
  const entryId = s.info?.id ?? '';
  if (!s.info || s.slideIndex < 0 || !projectPath || !entryId) return null;
  return {
    slideIndex: s.slideIndex,
    projectPath,
    entryId,
    slideKey: `${projectPath}:${s.slideIndex}:${entryId}`,
  };
}

export function currentSlideKey(): { slideIndex: number; slideKey: string } {
  const target = currentSlideTarget();
  return target ? { slideIndex: target.slideIndex, slideKey: target.slideKey } : { slideIndex: -1, slideKey: '' };
}

/**
 * Keep the TMA store synchronized with the currently opened slide.
 * Deduplicated by `slideKey` so multiple mounts (`TmaWindows`, `TmaOverlay`, `useTmaMenu`)
 * never trigger redundant fetches.
 */
export function syncSlideTma(slideIndex: number, slideKey: string): void {
  if (slideKey === state.slideKey && slideIndex === state.slideIndex) return;
  // Flush any uncommitted editor draft belonging to the slide we are leaving before switching keys.
  persistence.flushDrafts();
  loadCtrl?.abort();
  loadCtrl = null;

  if (!slideKey || slideIndex < 0) {
    setTmaState((s) => ({
      slideKey: '',
      slideIndex: -1,
      grid: null,
      undoGrid: null,
      storagePath: null,
      loading: false,
      saving: false,
      selectedCoreId: null,
      hoverCoreId: null,
      repositionMode: 'none',
      syncRev: s.syncRev + 1,
    }));
    return;
  }

  const target = currentSlideTarget();
  const binding =
    target && target.slideKey === slideKey
      ? { projectPath: target.projectPath, entryId: target.entryId }
      : undefined;
  const ctrl = new AbortController();
  loadCtrl = ctrl;
  setTmaState((s) => ({
    slideKey,
    slideIndex,
    grid: null,
    undoGrid: null,
    storagePath: null,
    loading: true,
    saving: persistence.hasPendingForSlide(slideKey),
    selectedCoreId: null,
    hoverCoreId: null,
    repositionMode: 'none',
    syncRev: s.syncRev + 1,
  }));

  void persistence
    .waitForSlideWrites(slideKey)
    .then(() => {
      if (ctrl.signal.aborted || state.slideKey !== slideKey) return null;
      return tmaApi.get(slideIndex, ctrl.signal, binding);
    })
    .then((res) => {
      if (!res || ctrl.signal.aborted || state.slideKey !== slideKey) return;
      persistence.recordConfirmed(slideKey, res.grid, res.storage_path ?? null);
      if (persistence.hasPendingForSlide(slideKey)) {
        setTmaState({ loading: false });
        return;
      }
      setTmaState((s) => ({
        loading: false,
        grid: res.grid,
        storagePath: res.storage_path ?? null,
        selectedCoreId:
          res.grid && s.selectedCoreId && res.grid.cores.some((c) => c.id === s.selectedCoreId)
            ? s.selectedCoreId
            : null,
        gridRev: s.gridRev + 1,
        syncRev: s.syncRev + 1,
      }));
    })
    .catch((e: unknown) => {
      if (ctrl.signal.aborted || state.slideKey !== slideKey) return;
      setTmaState({ loading: false });
      reportError(e);
    });
}

export async function commitTmaGrid(
  nextGrid: TmaGrid | null,
  opts?: {
    target?: TmaSlideTarget;
    recordUndo?: boolean;
    preserveSelection?: boolean;
    selectCoreId?: string | null;
    toastMessage?: string;
  },
): Promise<boolean> {
  const target = opts?.target ?? currentSlideTarget();
  if (!target) return false;
  const isActive = state.slideKey === target.slideKey;
  const prevGrid = isActive ? state.grid : null;
  const recordUndo = opts?.recordUndo ?? true;

  if (isActive) {
    setTmaState((s) => {
      let nextSelected: string | null = null;
      if (opts?.selectCoreId !== undefined) {
        nextSelected =
          nextGrid && opts.selectCoreId && nextGrid.cores.some((c) => c.id === opts.selectCoreId)
            ? opts.selectCoreId
            : null;
      } else if (opts?.preserveSelection !== false && nextGrid && s.selectedCoreId) {
        nextSelected = nextGrid.cores.some((c) => c.id === s.selectedCoreId) ? s.selectedCoreId : null;
      }
      return {
        grid: nextGrid,
        undoGrid: recordUndo ? prevGrid : s.undoGrid,
        selectedCoreId: nextSelected,
        repositionMode: nextGrid ? s.repositionMode : 'none',
        saving: true,
      };
    });
  }

  return await persistence.save(target, nextGrid, { toastMessage: opts?.toastMessage });
}

/** Update grid live during pointer drag (60fps, zero network until pointerup). */
export function previewTmaGridDuringDrag(nextGrid: TmaGrid, baseGridForUndo: TmaGrid): void {
  setTmaState({
    grid: nextGrid,
    undoGrid: baseGridForUndo,
  });
}

export async function undoTmaGrid(): Promise<void> {
  const prev = state.undoGrid;
  if (!prev) return;
  await commitTmaGrid(prev, { recordUndo: false, toastMessage: 'Undid TMA change' });
}

// ------------------------------------------------------------------ selection & navigation

export function selectCore(coreId: string | null): void {
  if (state.selectedCoreId === coreId) return;
  setTmaState({ selectedCoreId: coreId });
}

export function setHoverCore(coreId: string | null): void {
  if (state.hoverCoreId === coreId) return;
  setTmaState({ hoverCoreId: coreId });
}

export function selectAndCenterCore(coreId: string, zoomToFit = false): void {
  selectCore(coreId);
  const core = state.grid?.cores.find((c) => c.id === coreId);
  if (!core) return;
  if (zoomToFit) {
    viewerCmd.showBBox(coreBBox(core));
  } else {
    viewerCmd.centerOn(core.x, core.y);
  }
}

export function getSelectedCore(s: TmaState = state): TmaCore | null {
  if (!s.grid || !s.selectedCoreId) return null;
  return s.grid.cores.find((c) => c.id === s.selectedCoreId) ?? null;
}

// ------------------------------------------------------------------ modes, options & windows

export function setRepositionMode(mode: TmaRepositionMode): void {
  setTmaState({ repositionMode: state.grid ? mode : 'none' });
}

export function toggleShowTmaLabels(): void {
  setTmaState((s) => ({ showLabels: !s.showLabels }));
}

export function setSkipMissingCores(skip: boolean): void {
  setTmaState({ skipMissing: skip });
}

export function openTmaWindow(name: TmaWindowName): void {
  const { slideIndex, slideKey } = currentSlideKey();
  if (slideIndex >= 0 && slideKey) syncSlideTma(slideIndex, slideKey);
  setTmaState((s) => ({ windows: { ...s.windows, [name]: true } }));
}

export function closeTmaWindow(name: TmaWindowName): void {
  setTmaState((s) => ({ windows: { ...s.windows, [name]: false } }));
}

export function toggleTmaWindow(name: TmaWindowName): void {
  const { slideIndex, slideKey } = currentSlideKey();
  if (slideIndex >= 0 && slideKey) syncSlideTma(slideIndex, slideKey);
  setTmaState((s) => ({ windows: { ...s.windows, [name]: !s.windows[name] } }));
}

/** Open (or focus/toggle) the TMA measurements floating window. */
export function showTmaMeasurements(): void {
  const s = getState();
  if (!s.info) return;
  openTmaWindow('measurements');
}

// ------------------------------------------------------------------ high-level grid commands

export async function toggleSelectedCoreMissing(): Promise<void> {
  const core = getSelectedCore();
  if (!state.grid || !core) return;
  const next = updateTmaCore(state.grid, core.id, { missing: !core.missing });
  await commitTmaGrid(next, {
    toastMessage: !core.missing ? `Marked ${core.name || 'core'} missing` : `Marked ${core.name || 'core'} present`,
  });
}

export async function addRowToGrid(position: 'before' | 'after'): Promise<void> {
  if (!state.grid) return;
  const next = insertTmaRow(state.grid, state.selectedCoreId, position);
  const ok = await commitTmaGrid(next, { toastMessage: `Added TMA row (${next.grid_height}×${next.grid_width})` });
  if (ok) openTmaWindow('relabel');
}

export async function addColumnToGrid(position: 'before' | 'after'): Promise<void> {
  if (!state.grid) return;
  const next = insertTmaColumn(state.grid, state.selectedCoreId, position);
  const ok = await commitTmaGrid(next, { toastMessage: `Added TMA column (${next.grid_height}×${next.grid_width})` });
  if (ok) openTmaWindow('relabel');
}

export async function removeSelectedRow(): Promise<void> {
  if (!state.grid || !state.selectedCoreId) return;
  const next = removeTmaRow(state.grid, state.selectedCoreId);
  await commitTmaGrid(next, {
    selectCoreId: null,
    toastMessage: next ? `Removed TMA row (${next.grid_height}×${next.grid_width})` : 'Deleted TMA grid',
  });
}

export async function removeSelectedColumn(): Promise<void> {
  if (!state.grid || !state.selectedCoreId) return;
  const next = removeTmaColumn(state.grid, state.selectedCoreId);
  await commitTmaGrid(next, {
    selectCoreId: null,
    toastMessage: next ? `Removed TMA column (${next.grid_height}×${next.grid_width})` : 'Deleted TMA grid',
  });
}

export async function resetAllTmaMetadata(): Promise<void> {
  if (!state.grid) return;
  const next = resetTmaMetadata(state.grid);
  await commitTmaGrid(next, { toastMessage: 'Reset TMA metadata' });
}

export async function deleteTmaGrid(): Promise<void> {
  if (!state.grid) return;
  const ok = await commitTmaGrid(null, { selectCoreId: null, toastMessage: 'Deleted TMA grid' });
  if (ok) {
    closeTmaWindow('editor');
    closeTmaWindow('relabel');
  }
}

export async function importQptmaText(content: string): Promise<boolean> {
  const target = currentSlideTarget();
  if (!target) return false;
  const s = getState();
  const prevGrid = state.slideKey === target.slideKey ? state.grid : null;
  return await persistence.importQptma(target, content, s.z, s.t, prevGrid);
}

export function triggerImportQptmaFile(): void {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = '.qptma,.txt,.tsv,.csv';
  input.onchange = () => {
    const file = input.files?.[0];
    if (!file) return;
    void file.text().then((content) => importQptmaText(content));
  };
  input.click();
}

function safeExportBaseName(name: string): string {
  const cleaned = name
    .replace(/[\x00-\x1f\x7f/\\:*?"<>|]/g, '_')
    .replace(/^\.+/, '')
    .trim()
    .slice(0, 180);
  return cleaned || 'slide';
}

export async function triggerExportQptma(): Promise<boolean> {
  const target = currentSlideTarget();
  const slideName = getState().info?.name ?? 'slide';
  if (!target || !state.grid) return false;
  const flushed = await flushPendingTmaSave();
  if (!flushed) return false;
  if (currentSlideTarget()?.slideKey !== target.slideKey) return false;
  try {
    const content = await tmaApi.exportQptma(target.slideIndex, {
      projectPath: target.projectPath,
      entryId: target.entryId,
    });
    return await saveText(
      `${safeExportBaseName(slideName)}.qptma`,
      content,
      'text/tab-separated-values;charset=utf-8',
    );
  } catch (e) {
    reportError(e);
    return false;
  }
}

export async function triggerExportTmaCsv(includeMissing = true): Promise<boolean> {
  const target = currentSlideTarget();
  const slideName = getState().info?.name ?? 'slide';
  if (!target || !state.grid) return false;
  const flushed = await flushPendingTmaSave();
  if (!flushed) return false;
  if (currentSlideTarget()?.slideKey !== target.slideKey) return false;
  try {
    const content = await tmaApi.exportCsv(target.slideIndex, includeMissing, {
      projectPath: target.projectPath,
      entryId: target.entryId,
    });
    return await saveText(
      `${safeExportBaseName(slideName)}_tma_measurements.csv`,
      content,
      'text/csv;charset=utf-8',
    );
  } catch (e) {
    reportError(e);
    return false;
  }
}
