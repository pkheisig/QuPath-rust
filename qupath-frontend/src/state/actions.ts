import { flushPendingTmaSave } from '../tma/store';
import { getSelectedIds } from '../objects/selection';
import { ApiError, api, applyAnnotationChange } from '../api/client';
import type {
  AnnotationAction,
  AnnotationChange,
  BBox,
  CellDetectParams,
  CellDetectResult,
  ClassifyResult,
  Project,
  SaveResult,
  SlideInfo,
} from '../api/types';
import { WATERSHED_PLUGIN } from '../automation/commands';
import { makeSlideKey, quoteGroovyString, recordCommand } from '../automation/history';
import type { ActionOutcome, ScriptValue } from '../automation/types';
import { type ChannelState, type OverlayToggles, type Tool, type ViewerOptions, type Windows, getState, setState, toast } from './store';

function errText(e: unknown): string {
  if (e instanceof ApiError) return e.message;
  if (e instanceof Error) return e.message;
  return String(e);
}

function slideRecordMeta(idx: number): { slideKey: string; slideIndex: number; slideName: string } | null {
  const s = getState();
  if (s.slideIndex !== idx || !s.info) return null;
  return {
    slideKey: makeSlideKey(s.project?.path, idx, s.info.id),
    slideIndex: idx,
    slideName: s.info.name,
  };
}

function recordAnnotationAction(idx: number, body: AnnotationAction, res: AnnotationChange): void {
  const meta = slideRecordMeta(idx);
  if (!meta) return;
  if (body.action === 'add') {
    const outer = body.rings[0] ?? [];
    // Never replay open paths, point sets or multipart shapes as simple polygons.
    if (body.rings.length !== 1 || outer.length < 3 || ['points', 'line', 'polyline'].includes(body.roi_type)) return;
    const clsArg = body.class_name ? `, className: ${quoteGroovyString(body.class_name)}` : '';
    const nameArg = body.name ? `, name: ${quoteGroovyString(body.name)}` : '';
    if (body.roi_type === 'rectangle' || body.roi_type === 'ellipse') {
      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      for (const [x, y] of outer) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
      const x = Math.round(minX * 100) / 100;
      const y = Math.round(minY * 100) / 100;
      const width = Math.round((maxX - minX) * 100) / 100;
      const height = Math.round((maxY - minY) * 100) / 100;
      if (width <= 0 || height <= 0) return;
      const fn = body.roi_type === 'ellipse' ? 'createEllipseAnnotation' : 'createRectangleAnnotation';
      recordCommand({
        ...meta,
        name: body.roi_type === 'ellipse' ? 'Create ellipse annotation' : 'Create rectangle annotation',
        summary: `${Math.round(width)}×${Math.round(height)} px${body.class_name ? ` (${body.class_name})` : ''}`,
        command: `${fn}(x: ${x}, y: ${y}, width: ${width}, height: ${height}${clsArg}${nameArg})`,
        params: { x, y, width, height, className: body.class_name ?? null, name: body.name ?? null },
      });
      return;
    }
    const pts = outer.map(([x, y]) => [Math.round(x * 100) / 100, Math.round(y * 100) / 100]);
    const ptsStr = `[${pts.map(([x, y]) => `[${x}, ${y}]`).join(', ')}]`;
    recordCommand({
      ...meta,
      name: 'Create polygon annotation',
      summary: `${pts.length} vertices${body.class_name ? ` (${body.class_name})` : ''}`,
      command: `createPolygonAnnotation(points: ${ptsStr}${clsArg}${nameArg})`,
      params: { vertices: pts.length, className: body.class_name ?? null, name: body.name ?? null },
    });
    return;
  }
  if (body.action === 'update') {
    const idStr = String(body.id);
    const targetRef = quoteGroovyString(res.annotation?.name || idStr);
    if (body.class_name !== undefined) {
      const clsVal = body.class_name === null ? 'null' : quoteGroovyString(body.class_name);
      recordCommand({
        ...meta,
        name: 'Set annotation class',
        summary: `${res.annotation?.name || idStr} → ${body.class_name ?? 'None'}`,
        command: `setAnnotationClass(${targetRef}, ${clsVal})`,
        params: { target: res.annotation?.name || idStr, className: body.class_name },
      });
    }
    if (body.locked !== undefined) {
      recordCommand({
        ...meta,
        name: body.locked ? 'Lock annotation' : 'Unlock annotation',
        summary: `${res.annotation?.name || idStr}`,
        command: `setAnnotationLocked(${targetRef}, ${body.locked ? 'true' : 'false'})`,
        params: { target: res.annotation?.name || idStr, locked: body.locked },
      });
    }
    if (body.name !== undefined) {
      const nmVal = body.name === null ? 'null' : quoteGroovyString(body.name);
      recordCommand({
        ...meta,
        name: 'Rename annotation',
        summary: `${idStr} → ${body.name ?? ''}`,
        command: `setAnnotationName(${quoteGroovyString(idStr)}, ${nmVal})`,
        params: { id: idStr, name: body.name },
      });
    }
    return;
  }
  if (body.action === 'delete') {
    const idStr = String(body.id);
    recordCommand({
      ...meta,
      name: 'Delete annotation',
      summary: idStr,
      command: `deleteAnnotation(${quoteGroovyString(idStr)})`,
      params: { id: idStr },
    });
  }
}

export function reportError(e: unknown): void {
  if (e instanceof DOMException && e.name === 'AbortError') return;
  toast(errText(e), 'error');
}

// ------------------------------------------------------------------ viewer command bus

export interface ViewerCommands {
  fit(): void;
  oneToOne(): void;
  showBBox(b: BBox): void;
  centerOn(x: number, y: number): void;
  setDownsample(ds: number): void;
}

let viewer: ViewerCommands | null = null;
export function registerViewer(v: ViewerCommands | null): void {
  viewer = v;
}
export const viewerCmd = {
  fit: () => viewer?.fit(),
  oneToOne: () => viewer?.oneToOne(),
  showBBox: (b: BBox) => viewer?.showBBox(b),
  centerOn: (x: number, y: number) => viewer?.centerOn(x, y),
  setDownsample: (ds: number) => viewer?.setDownsample(ds),
};

// ------------------------------------------------------------------ status & project

export async function loadStatus(): Promise<void> {
  try {
    const status = await api.status();
    setState({ status });
    const cur = getState();
    if (status.current_project_path && !cur.project && !cur.projectLoading) {
      const seq = openSeq;
      const project = await api.currentProject();
      if (project && seq === openSeq && !getState().project && !getState().projectLoading) applyProject(project);
    }
  } catch (e) {
    reportError(e);
  }
}

let postPaintTimer = 0;
let refreshedMetaRev = -1;

function schedulePostPaintWork(slideIndex: number): void {
  window.clearTimeout(postPaintTimer);
  // Safety fallback in case viewport-rgba fails or canvas is zero-sized.
  postPaintTimer = window.setTimeout(() => {
    notifyFirstViewportPainted(slideIndex);
  }, 140);
}

export function notifyFirstViewportPainted(slideIndex: number): void {
  window.clearTimeout(postPaintTimer);
  const s = getState();
  if (s.slideIndex !== slideIndex) return;
  if (!s.viewportLoading) return;
  setState({ viewportLoading: false });
  // Editing, measurements and exports all use the original vertices, independent of zoom.
  void loadHistograms();
  void loadAnnotations();
  if (s.project && refreshedMetaRev !== s.projectRev) {
    refreshedMetaRev = s.projectRev;
    void loadProjectClassifiers();
  }
}

export function applyProject(project: Project): void {
  slideCtrl?.abort();
  histCtrl?.abort();
  annCtrl?.abort();
  hitCtrl?.abort();
  window.clearTimeout(postPaintTimer);
  window.clearTimeout(displayTimer);
  pendingDisplayRecord = null;
  const initialInfo = project.initial_slide_info ?? null;
  if (initialInfo && project.entries.length > 0) {
    const channels: ChannelState[] = initialInfo.channels.map((c) => ({ ...c }));
    setState((s) => ({
      project,
      projectRev: s.projectRev + 1,
      projectLoading: false,
      slideIndex: initialInfo.index,
      infoLoading: false,
      viewportLoading: true,
      info: initialInfo,
      histograms: null,
      channels,
      defaultChannels: channels.map((c) => ({ ...c })),
      annotations: [],
      hiddenAnnotations: [],
      selectedAnnotation: null,
      hit: null,
      classifyResult: null,
      classCounts: initialInfo.class_counts,
      dirty: initialInfo.dirty,
      grayscale: false,
      invert: false,
      gamma: 1,
      z: 0,
      t: 0,
      status: s.status
        ? {
            ...s.status,
            current_project_path: project.path,
            recent_projects: [project.path, ...s.status.recent_projects.filter((p) => p !== project.path)].slice(0, 12),
          }
        : s.status,
    }));
    if (initialInfo.metadata_warning) toast(initialInfo.metadata_warning, 'error');
    schedulePostPaintWork(initialInfo.index);
    return;
  }
  setState((s) => ({
    project,
    projectRev: s.projectRev + 1,
    projectLoading: false,
    slideIndex: -1,
    infoLoading: false,
    viewportLoading: false,
    info: null,
    histograms: null,
    channels: [],
    defaultChannels: [],
    annotations: [],
    hiddenAnnotations: [],
    selectedAnnotation: null,
    hit: null,
    classifyResult: null,
    classCounts: [],
    dirty: false,
    z: 0,
    t: 0,
    status: s.status
      ? {
          ...s.status,
          current_project_path: project.path,
          recent_projects: [project.path, ...s.status.recent_projects.filter((p) => p !== project.path)].slice(0, 12),
        }
      : s.status,
  }));
  if (project.entries.length > 0) void selectSlide(project.entries[0].index);
}

const CLIENT_ID =
  typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
let openSeq = 0;

export async function pickProject(): Promise<void> {
  const seq = ++openSeq;
  if (!await flushPendingTmaSave() || seq !== openSeq) return;
  setState({ projectLoading: true });
  try {
    const res = await api.pickProject(CLIENT_ID, seq);
    if (seq !== openSeq) return;
    // The backend sends `cancelled: false` alongside a picked project.
    if (!('entries' in res)) {
      setState({ projectLoading: false });
      return;
    }
    applyProject(res);
  } catch (e) {
    if (seq !== openSeq) return;
    setState({ projectLoading: false });
    if (e instanceof ApiError && e.status === 409) return;
    reportError(e);
  }
}

export async function openProjectPath(path: string, quiet = false): Promise<void> {
  const trimmed = path.trim();
  if (!trimmed) return;
  const seq = ++openSeq;
  if (!await flushPendingTmaSave() || seq !== openSeq) return;
  setState({ projectLoading: true });
  try {
    const proj = await api.openProject(trimmed, CLIENT_ID, seq);
    if (seq !== openSeq) return;
    applyProject(proj);
  } catch (e) {
    if (seq !== openSeq) return;
    setState({ projectLoading: false });
    if (e instanceof ApiError && e.status === 409) return;
    if (!quiet) reportError(e);
  }
}

export async function openClassic(): Promise<boolean> {
  try {
    const res = await api.openClassic(getState().project?.path);
    if (!res.ok) toast('Classic QuPath did not start', 'error');
    return res.ok;
  } catch (e) {
    reportError(e);
    return false;
  }
}

// ------------------------------------------------------------------ slides

let slideCtrl: AbortController | null = null;
let histCtrl: AbortController | null = null;

export async function runSelectSlide(index: number): Promise<ActionOutcome<SlideInfo>> {
  const s = getState();
  if (s.slideIndex === index && s.info) return { ok: true, value: s.info };
  if (s.info && !await flushPendingTmaSave()) return { ok: false, error: 'Could not save TMA grid.' };
  if (s.projectRev !== getState().projectRev) return { ok: false, error: 'Project changed.' };
  slideCtrl?.abort();
  histCtrl?.abort();
  annCtrl?.abort();
  hitCtrl?.abort();
  window.clearTimeout(postPaintTimer);
  window.clearTimeout(displayTimer);
  pendingDisplayRecord = null;
  const ctrl = new AbortController();
  slideCtrl = ctrl;
  setState({
    slideIndex: index,
    infoLoading: true,
    viewportLoading: true,
    info: null,
    histograms: null,
    annotations: [],
    hiddenAnnotations: [],
    selectedAnnotation: null,
    hit: null,
    classifyResult: null,
    classCounts: [],
    z: 0,
    t: 0,
  });
  try {
    const info = await api.info(index, ctrl.signal, true);
    if (ctrl.signal.aborted) return { ok: false, error: 'Slide selection was superseded.' };
    const channels: ChannelState[] = info.channels.map((c) => ({ ...c }));
    setState({
      info,
      infoLoading: false,
      viewportLoading: true,
      channels,
      defaultChannels: channels.map((c) => ({ ...c })),
      classCounts: info.class_counts,
      dirty: info.dirty,
      grayscale: false,
      invert: false,
      gamma: 1,
    });
    if (info.metadata_warning) toast(info.metadata_warning, 'error');
    schedulePostPaintWork(index);
    return { ok: true, value: info };
  } catch (e) {
    if (ctrl.signal.aborted) return { ok: false, error: 'Slide selection was superseded.' };
    setState({ infoLoading: false, viewportLoading: false });
    return { ok: false, error: errText(e) };
  }
}

export async function selectSlide(index: number): Promise<boolean> {
  const res = await runSelectSlide(index);
  if (!res.ok && res.error && res.error !== 'Slide selection was superseded.') {
    toast(res.error, 'error');
  }
  return res.ok;
}

export function stepSlide(delta: number): void {
  const s = getState();
  if (!s.project || s.project.entries.length === 0) return;
  const pos = s.project.entries.findIndex((e) => e.index === s.slideIndex);
  const next = s.project.entries[Math.min(s.project.entries.length - 1, Math.max(0, pos + delta))];
  if (next && next.index !== s.slideIndex) void selectSlide(next.index);
}

export async function loadHistograms(): Promise<void> {
  const s = getState();
  if (s.slideIndex < 0) return;
  histCtrl?.abort();
  const ctrl = new AbortController();
  histCtrl = ctrl;
  const idx = s.slideIndex;
  try {
    const histograms = await api.histograms(idx, s.z, s.t, ctrl.signal);
    if (getState().slideIndex === idx && !ctrl.signal.aborted) setState({ histograms });
  } catch (e) {
    if (!ctrl.signal.aborted) reportError(e);
  }
}

export function setPlane(z: number, t: number): void {
  const s = getState();
  setState({ z, t });
  const meta = slideRecordMeta(s.slideIndex);
  if (meta) {
    recordCommand({
      ...meta,
      name: 'Set plane',
      summary: `Z=${z}, T=${t}`,
      command: `setPlane(${z}, ${t})`,
      params: { z, t },
      coalesceKey: 'plane',
    });
  }
  void loadHistograms();
  void loadAnnotations();
}

// ------------------------------------------------------------------ display

type PendingDisplayRecord = {
  slideIndex: number;
  name: string;
  summary: string;
  command: string;
  params: Record<string, ScriptValue>;
  coalesceKey?: string;
};

let displayTimer = 0;
let pendingDisplayRecord: PendingDisplayRecord | null = null;

function persistDisplay(record?: Omit<PendingDisplayRecord, 'slideIndex'>): void {
  const startIdx = getState().slideIndex;
  if (startIdx < 0) return;
  if (record) pendingDisplayRecord = { ...record, slideIndex: startIdx };
  window.clearTimeout(displayTimer);
  displayTimer = window.setTimeout(() => {
    const s = getState();
    const rec = pendingDisplayRecord;
    pendingDisplayRecord = null;
    if (s.slideIndex < 0 || s.slideIndex !== startIdx) return;
    api
      .display(
        startIdx,
        s.channels.map(({ index, color, min, max, visible }) => ({ index, color, min, max, visible })),
      )
      .then((res) => {
        if (!res.ok || !rec || rec.slideIndex !== startIdx) return;
        const meta = slideRecordMeta(startIdx);
        if (!meta) return;
        recordCommand({ ...meta, name: rec.name, summary: rec.summary, command: rec.command, params: rec.params, coalesceKey: rec.coalesceKey });
      })
      .catch(reportError);
  }, 450);
}

export async function runPersistDisplay(
  updater: (s: ReturnType<typeof getState>) => Partial<ReturnType<typeof getState>>,
  record?: Omit<PendingDisplayRecord, 'slideIndex'>,
): Promise<ActionOutcome> {
  const before = getState();
  if (before.slideIndex < 0 || !before.info) return { ok: false, error: 'No slide is open.' };
  const idx = before.slideIndex;
  window.clearTimeout(displayTimer);
  pendingDisplayRecord = null;
  const prevSnapshot = {
    channels: before.channels,
    gamma: before.gamma,
    invert: before.invert,
    grayscale: before.grayscale,
  };
  setState(updater);
  const after = getState();
  if (after.slideIndex !== idx) return { ok: false, error: 'Active slide changed while updating display.' };
  try {
    const res = await api.display(
      idx,
      after.channels.map(({ index, color, min, max, visible }) => ({ index, color, min, max, visible })),
    );
    if (!res.ok) {
      if (getState().slideIndex === idx) setState(prevSnapshot);
      return { ok: false, error: 'Failed to persist channel display settings.' };
    }
    if (record) {
      const meta = slideRecordMeta(idx);
      if (meta) recordCommand({ ...meta, ...record });
    }
    return { ok: true };
  } catch (e) {
    if (getState().slideIndex === idx) setState(prevSnapshot);
    return { ok: false, error: errText(e) };
  }
}

export function updateChannel(index: number, patch: Partial<ChannelState>): void {
  setState((s) => ({ channels: s.channels.map((c) => (c.index === index ? { ...c, ...patch } : c)) }));
  const ch = getState().channels.find((c) => c.index === index);
  let rec: Omit<PendingDisplayRecord, 'slideIndex'> | undefined;
  if (ch) {
    if (patch.min !== undefined || patch.max !== undefined) {
      const minV = Number(ch.min.toFixed(4));
      const maxV = Number(ch.max.toFixed(4));
      rec = {
        name: 'Set channel display range',
        summary: `${ch.name}: ${minV}–${maxV}`,
        command: `setChannelDisplayRange(${ch.index}, ${minV}, ${maxV})`,
        params: { channel: ch.index, min: minV, max: maxV },
        coalesceKey: `ch-range:${ch.index}`,
      };
    } else if (patch.visible !== undefined) {
      rec = {
        name: 'Set channel visibility',
        summary: `${ch.name}: ${ch.visible ? 'show' : 'hide'}`,
        command: `setChannelVisible(${ch.index}, ${ch.visible ? 'true' : 'false'})`,
        params: { channel: ch.index, visible: ch.visible },
        coalesceKey: `ch-vis:${ch.index}`,
      };
    } else if (patch.color !== undefined) {
      rec = {
        name: 'Set channel color',
        summary: `${ch.name}: ${ch.color}`,
        command: `setChannelColor(${ch.index}, ${quoteGroovyString(ch.color)})`,
        params: { channel: ch.index, color: ch.color },
        coalesceKey: `ch-col:${ch.index}`,
      };
    }
  }
  persistDisplay(rec);
}

export function toggleChannel(position: number): void {
  const c = getState().channels[position];
  if (c) updateChannel(c.index, { visible: !c.visible });
}

export function autoContrast(): void {
  const s = getState();
  if (!s.histograms) return;
  setState({
    channels: s.channels.map((c) => {
      const h = s.histograms!.channels.find((x) => x.index === c.index);
      if (!h) return c;
      const max = h.p999 > h.p01 ? h.p999 : h.max;
      return { ...c, min: h.p01, max };
    }),
  });
  persistDisplay({
    name: 'Auto contrast',
    summary: `${s.channels.length} channels`,
    command: 'autoContrast()',
    params: {},
    coalesceKey: 'auto-contrast',
  });
}

export function resetDisplay(): void {
  setState((s) => ({ channels: s.defaultChannels.map((c) => ({ ...c })), gamma: 1, invert: false, grayscale: false }));
  persistDisplay({
    name: 'Reset display',
    summary: 'Default channel ranges',
    command: 'resetDisplay()',
    params: {},
    coalesceKey: 'reset-display',
  });
}

// ------------------------------------------------------------------ overlays

export function toggleOverlay(key: keyof OverlayToggles): void {
  const prev = getState().overlays[key];
  const next = !prev;
  setState((s) => ({ overlays: { ...s.overlays, [key]: next }, overlaysBeforeHide: null }));
  const meta = slideRecordMeta(getState().slideIndex);
  if (meta) {
    recordCommand({
      ...meta,
      name: 'Set overlay',
      summary: `${key}: ${next ? 'on' : 'off'}`,
      command: `setOverlay(${quoteGroovyString(key)}, ${next ? 'true' : 'false'})`,
      params: { overlay: key, visible: next },
      coalesceKey: `overlay:${key}`,
    });
  }
}

export function toggleSelectionMode(): void {
  setState((s) => ({ selectionMode: !s.selectionMode }));
}

export function toggleViewerOption(key: keyof ViewerOptions): void {
  setState((s) => ({ viewerOptions: { ...s.viewerOptions, [key]: !s.viewerOptions[key] } }));
}

export function toggleHiddenClass(name: string): void {
  setState((s) => ({
    hiddenClasses: s.hiddenClasses.includes(name) ? s.hiddenClasses.filter((n) => n !== name) : [...s.hiddenClasses, name],
  }));
}

// ------------------------------------------------------------------ annotations

let annCtrl: AbortController | null = null;
export async function loadAnnotations(ds = 1): Promise<void> {
  const s = getState();
  if (s.slideIndex < 0) return;
  annCtrl?.abort();
  const ctrl = new AbortController();
  annCtrl = ctrl;
  const idx = s.slideIndex;
  try {
    const res = await api.annotations(idx, s.z, s.t, ds, ctrl.signal);
    const current = getState();
    if (current.projectRev === s.projectRev && current.slideIndex === idx && current.z === s.z && current.t === s.t && !ctrl.signal.aborted) {
      setState((cur) => ({
        annotations: res.annotations,
        classCounts: res.class_counts ?? cur.classCounts,
        dirty: res.dirty ?? cur.dirty,
        info:
          cur.info && res.object_counts
            ? {
                ...cur.info,
                object_counts: res.object_counts,
                class_counts: res.class_counts ?? cur.info.class_counts,
                rtree_ready: res.rtree_ready ?? cur.info.rtree_ready,
                dirty: res.dirty ?? cur.info.dirty,
              }
            : cur.info,
      }));
    }
  } catch (e) {
    if (!ctrl.signal.aborted) reportError(e);
  }
}

export async function runMutateAnnotations(body: AnnotationAction): Promise<ActionOutcome<AnnotationChange>> {
  const s = getState();
  if (s.slideIndex < 0 || !s.info) return { ok: false, error: 'No slide is open.' };
  const idx = s.slideIndex;
  try {
    const res = await api.mutateAnnotations(idx, body);
    const current = getState();
    if (current.projectRev !== s.projectRev || current.slideIndex !== idx || current.z !== s.z || current.t !== s.t) {
      return { ok: false, error: 'Active slide changed while updating annotations.' };
    }
    setState((st) => {
      const annotations = applyAnnotationChange(st.annotations, res);
      return {
        annotations,
        dirty: res.dirty ?? true,
        classCounts: res.class_counts ?? st.classCounts,
        info:
          st.info && res.object_counts
            ? { ...st.info, object_counts: res.object_counts, class_counts: res.class_counts ?? st.info.class_counts, dirty: res.dirty ?? true }
            : st.info,
        selectedAnnotation:
          st.selectedAnnotation && annotations.some((a) => String(a.id) === st.selectedAnnotation) ? st.selectedAnnotation : null,
      };
    });
    if (!res.object_counts) void refreshCounts();
    recordAnnotationAction(idx, body, res);
    return { ok: true, value: res };
  } catch (e) {
    return { ok: false, error: errText(e) };
  }
}

export async function mutateAnnotations(body: AnnotationAction): Promise<boolean> {
  const res = await runMutateAnnotations(body);
  if (!res.ok && res.error) toast(res.error, 'error');
  return res.ok;
}

export async function runDetectCells(params: CellDetectParams): Promise<ActionOutcome<CellDetectResult>> {
  const s = getState();
  if (s.slideIndex < 0 || !s.info) return { ok: false, error: 'No slide is open.' };
  const idx = s.slideIndex;
  try {
    const req: CellDetectParams = { ...params, z: s.z, t: s.t };
    if (!req.annotation_ids && !req.region && s.selectedAnnotation) {
      req.annotation_ids = [...getSelectedIds()];
    }
    const res = await api.detectCells(idx, req);
    if (!res.ok) return { ok: false, error: 'Cell detection failed.' };
    if (getState().projectRev !== s.projectRev || getState().slideIndex !== idx) {
      return { ok: false, error: 'Active slide changed during cell detection.' };
    }
    setState((st) => ({
      dirty: res.dirty ?? true,
      objectsRev: st.objectsRev + 1,
      classCounts: res.class_counts ?? st.classCounts,
      info:
        st.info && res.object_counts
          ? { ...st.info, object_counts: res.object_counts, class_counts: res.class_counts ?? st.info.class_counts, dirty: res.dirty ?? true }
          : st.info,
    }));
    toast(`Detected ${res.detected_count.toLocaleString()} ${res.detected_count === 1 ? 'cell' : 'cells'} (${res.elapsed_ms} ms)`);
    const meta = slideRecordMeta(idx);
    if (meta) {
      const chName = getState().channels.find((c) => c.index === req.channel)?.name ?? `Ch ${req.channel}`;
      const pluginArgs = {
        detectionImage: req.channel,
        requestedPixelSizeMicrons: req.requested_pixel_size_um,
        backgroundRadiusMicrons: req.background_radius_um,
        backgroundByReconstruction: req.background_by_reconstruction,
        medianRadiusMicrons: req.median_radius_um,
        sigmaMicrons: req.sigma_um,
        minAreaMicrons: req.min_area_um2,
        maxAreaMicrons: req.max_area_um2,
        threshold: req.threshold,
        watershedPostProcess: req.watershed_post_process,
        cellExpansionMicrons: req.cell_expansion_um,
        includeNuclei: req.include_nuclei,
        smoothBoundaries: req.smooth_boundaries,
        makeMeasurements: req.make_measurements,
        measurementSchema: req.measurement_schema,
      };
      recordCommand({
        ...meta,
        name: 'Cell detection',
        summary: `${chName}, threshold ${req.threshold} (${res.detected_count.toLocaleString()} cells)`,
        command: `runPlugin(${quoteGroovyString(WATERSHED_PLUGIN)}, ${quoteGroovyString(JSON.stringify(pluginArgs))})`,
        params: pluginArgs,
      });
    }
    return { ok: true, value: res };
  } catch (e) {
    return { ok: false, error: errText(e) };
  }
}

export async function detectCells(params: CellDetectParams): Promise<CellDetectResult | null> {
  const res = await runDetectCells(params);
  if (!res.ok && res.error) toast(res.error, 'error');
  return res.ok ? (res.value ?? null) : null;
}

export async function runDetectTissue(params: {
  channel: number;
  threshold: number;
  min_area_px: number;
  class_name: string;
}): Promise<ActionOutcome<AnnotationChange>> {
  const s = getState();
  if (s.slideIndex < 0 || !s.info) return { ok: false, error: 'No slide is open.' };
  const idx = s.slideIndex;
  try {
    const res = await api.thresholdTissue(idx, { ...params, z: s.z, t: s.t });
    if (res.polygons_count === 0 || (res.annotation && res.annotation.rings.length === 0)) {
      return { ok: false, error: 'No tissue found' };
    }
    if (getState().projectRev !== s.projectRev || getState().slideIndex !== idx || getState().z !== s.z || getState().t !== s.t) {
      return { ok: false, error: 'Active slide changed during tissue detection.' };
    }
    setState((st) => ({
      annotations: applyAnnotationChange(st.annotations, res),
      dirty: res.dirty ?? true,
      classCounts: res.class_counts ?? st.classCounts,
      info:
        st.info && res.object_counts
          ? { ...st.info, object_counts: res.object_counts, class_counts: res.class_counts ?? st.info.class_counts, dirty: res.dirty ?? true }
          : st.info,
    }));
    if (!res.object_counts) void refreshCounts();
    const meta = slideRecordMeta(idx);
    if (meta) {
      const chName = getState().channels.find((c) => c.index === params.channel)?.name ?? `Ch ${params.channel}`;
      recordCommand({
        ...meta,
        name: 'Detect tissue',
        summary: `${chName}, threshold ${params.threshold} (${params.class_name})`,
        command: `detectTissue(channel: ${params.channel}, threshold: ${params.threshold}, minAreaPx: ${params.min_area_px}, className: ${quoteGroovyString(params.class_name)})`,
        params: {
          channel: params.channel,
          threshold: params.threshold,
          minAreaPx: params.min_area_px,
          className: params.class_name,
        },
      });
    }
    return { ok: true, value: res };
  } catch (e) {
    return { ok: false, error: errText(e) };
  }
}

export async function detectTissue(params: { channel: number; threshold: number; min_area_px: number; class_name: string }): Promise<boolean> {
  const res = await runDetectTissue(params);
  if (!res.ok && res.error) {
    toast(res.error, res.error === 'No tissue found' ? 'info' : 'error');
  }
  return res.ok;
}

async function refreshCounts(): Promise<void> {
  const s = getState();
  if (s.slideIndex < 0) return;
  const idx = s.slideIndex;
  try {
    const info = await api.info(idx);
    if (getState().slideIndex === idx) setState({ info, classCounts: info.class_counts });
  } catch {
    /* counts are cosmetic */
  }
}

// ------------------------------------------------------------------ classify & save

export async function runClassifierAction(name: string): Promise<ActionOutcome<ClassifyResult>> {
  const s = getState();
  if (s.slideIndex < 0 || !s.info) return { ok: false, error: 'No slide is open.' };
  const idx = s.slideIndex;
  try {
    const res = await api.classify(idx, name);
    if (getState().projectRev !== s.projectRev || getState().slideIndex !== idx) {
      return { ok: false, error: 'Active slide changed while running classifier.' };
    }
    setState({ classifyResult: res, classCounts: res.class_counts, dirty: true });
    const meta = slideRecordMeta(idx);
    if (meta) {
      recordCommand({
        ...meta,
        name: 'Run object classifier',
        summary: `${name} (${res.classified_count.toLocaleString()} objects)`,
        command: `runObjectClassifier(${quoteGroovyString(name)})`,
        params: { classifier: name },
      });
    }
    return { ok: true, value: res };
  } catch (e) {
    return { ok: false, error: errText(e) };
  }
}

export async function runClassifier(name: string): Promise<ClassifyResult | null> {
  const res = await runClassifierAction(name);
  if (!res.ok && res.error) toast(res.error, 'error');
  return res.ok ? (res.value ?? null) : null;
}

export async function runSaveSlide(): Promise<ActionOutcome<SaveResult>> {
  const s = getState();
  if (s.slideIndex < 0 || !s.info) return { ok: false, error: 'No slide is open.' };
  if (s.saving) return { ok: false, error: 'Slide save is already in progress.' };
  const idx = s.slideIndex;
  setState({ saving: true });
  try {
    if (!await flushPendingTmaSave() || s.projectRev !== getState().projectRev) {
      setState({ saving: false });
      return { ok: false, error: 'Could not save the active image.' };
    }
    const res = await api.save(idx);
    if (getState().projectRev === s.projectRev && getState().slideIndex === idx) {
      setState({ saving: false, dirty: !res.ok || !!res.dirty });
    } else {
      setState({ saving: false });
    }
    if (!res.ok) return { ok: false, error: 'Save failed.' };
    if (res.dirty) return { ok: false, error: 'The image has newer unsaved edits.' };
    if (getState().projectRev !== s.projectRev || getState().slideIndex !== idx) {
      return { ok: false, error: 'Active slide changed during save.' };
    }
    toast('Saved');
    const meta = slideRecordMeta(idx);
    if (meta) {
      recordCommand({
        ...meta,
        name: 'Save slide data',
        summary: meta.slideName,
        command: 'saveImageData()',
        params: {},
      });
    }
    return { ok: true, value: res };
  } catch (e) {
    setState({ saving: false });
    return { ok: false, error: errText(e) };
  }
}

export async function saveSlide(): Promise<SaveResult | null> {
  const res = await runSaveSlide();
  if (!res.ok && res.error && res.error !== 'Slide save is already in progress.') {
    toast(res.error, 'error');
  }
  return res.ok ? (res.value ?? null) : null;
}

// ------------------------------------------------------------------ hit testing & panels

let hitCtrl: AbortController | null = null;
export async function hitTest(x: number, y: number, annotationId: string | null): Promise<void> {
  const s = getState();
  if (s.slideIndex < 0) return;
  hitCtrl?.abort();
  const ctrl = new AbortController();
  hitCtrl = ctrl;
  try {
    const res = await api.hitTest(s.slideIndex, Math.round(x), Math.round(y), s.z, s.t, ctrl.signal);
    if (ctrl.signal.aborted) return;
    const hit = res.hit;
    setState({
      hit,
      selectedAnnotation: hit && hit.kind !== 'annotation' ? null : annotationId,
    });
  } catch (e) {
    if (!ctrl.signal.aborted) reportError(e);
  }
}

export function setTool(tool: Tool): void {
  setState({ tool });
}

export function toggleWindow<K extends keyof Windows>(key: K, value?: Windows[K]): void {
  setState((s) => {
    const cur = s.windows[key];
    const next = (value !== undefined ? (cur === value ? (typeof cur === 'boolean' ? false : null) : value) : !cur) as Windows[K];
    return { windows: { ...s.windows, [key]: next } };
  });
}

export function closeWindow(key: keyof Windows): void {
  setState((s) => ({ windows: { ...s.windows, [key]: key === 'measurements' ? null : false } }));
}

export async function loadProjectClassifiers(): Promise<void> {
  const cur = getState().project;
  if (!cur) return;
  try {
    const res = await api.projectClassifiers();
    if (getState().project?.path === cur.path) {
      setState((s) =>
        s.project
          ? {
              project: {
                ...s.project,
                classifiers: res.classifiers,
                classes: res.classes && res.classes.length > 0 ? res.classes : s.project.classes,
              },
            }
          : {},
      );
    }
  } catch {
    // Non-fatal: ClassifierWindow remains empty if project has no classifiers.
  }
}

// ------------------------------------------------------------------ in-app self-updater

export async function checkForUpdates(silent = false): Promise<void> {
  if (getState().updateChecking || getState().updateApplying) return;
  setState({ updateChecking: true });
  try {
    const info = await api.updateCheck();
    setState({ updateInfo: info, updateChecking: false });
    if (silent) return;
    if (info.error) {
      toast(info.error, 'error');
      return;
    }
    if (!info.update_available) {
      toast('QuPath-Rust is up to date.');
      return;
    }
    if (!info.can_self_update) {
      toast(`Update available (${info.remote_commit.slice(0, 7)}); install via R installer.`);
      return;
    }
    setState({
      confirm: {
        question: `Update QuPath-Rust to ${info.remote_commit.slice(0, 7)} and restart?`,
        action: 'Update',
        run: () => void applyUpdate(),
      },
    });
  } catch (e) {
    setState({ updateChecking: false });
    if (!silent) reportError(e);
  }
}

export async function handleUpdateButtonClick(): Promise<void> {
  const s = getState();
  if (s.updateApplying || s.updateChecking) return;
  if (s.dirty) {
    toast('Save your changes before updating.', 'error');
    return;
  }
  if (s.updateInfo?.update_available && s.updateInfo.can_self_update) {
    setState({
      confirm: {
        question: `Update QuPath-Rust to ${s.updateInfo.remote_commit.slice(0, 7)} and restart?`,
        action: 'Update',
        run: () => void applyUpdate(),
      },
    });
    return;
  }
  await checkForUpdates(false);
}

export async function applyUpdate(): Promise<void> {
  const s = getState();
  if (s.updateApplying) return;
  if (s.dirty) {
    toast('Save your changes before updating.', 'error');
    return;
  }
  setState({ updateApplying: true });
  toast('Downloading update...');
  try {
    await api.updateApply();
    toast('Restarting with update...');
  } catch (e) {
    setState({ updateApplying: false });
    reportError(e);
  }
}
