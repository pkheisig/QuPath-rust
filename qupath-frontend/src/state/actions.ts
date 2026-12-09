import { ApiError, api, applyAnnotationChange } from '../api/client';
import type { AnnotationAction, BBox, CellDetectParams, CellDetectResult, Project } from '../api/types';
import { type ChannelState, type OverlayToggles, type Tool, type ViewerOptions, type Windows, getState, getView, setState, toast } from './store';

function errText(e: unknown): string {
  if (e instanceof ApiError) return e.message;
  if (e instanceof Error) return e.message;
  return String(e);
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
      await openProjectPath(status.current_project_path, true);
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
  const initBucket = 2 ** Math.floor(Math.log2(Math.max(1, getView().ds)));
  void loadHistograms();
  void loadAnnotations(initBucket);
  if (s.project && refreshedMetaRev !== s.projectRev) {
    refreshedMetaRev = s.projectRev;
    void loadProjectClassifiers();
  }
}

function applyProject(project: Project): void {
  slideCtrl?.abort();
  histCtrl?.abort();
  annCtrl?.abort();
  hitCtrl?.abort();
  window.clearTimeout(postPaintTimer);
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

export async function openClassic(): Promise<void> {
  try {
    const res = await api.openClassic(getState().project?.path);
    if (!res.ok) toast('Classic QuPath did not start', 'error');
  } catch (e) {
    reportError(e);
  }
}

// ------------------------------------------------------------------ slides

let slideCtrl: AbortController | null = null;
let histCtrl: AbortController | null = null;

export async function selectSlide(index: number): Promise<void> {
  const s = getState();
  if (s.slideIndex === index && s.info) return;
  slideCtrl?.abort();
  histCtrl?.abort();
  annCtrl?.abort();
  hitCtrl?.abort();
  window.clearTimeout(postPaintTimer);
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
    if (ctrl.signal.aborted) return;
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
  } catch (e) {
    if (ctrl.signal.aborted) return;
    setState({ infoLoading: false, viewportLoading: false });
    reportError(e);
  }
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
  setState({ z, t });
  void loadHistograms();
  void loadAnnotations();
}

// ------------------------------------------------------------------ display

let displayTimer = 0;
function persistDisplay(): void {
  window.clearTimeout(displayTimer);
  displayTimer = window.setTimeout(() => {
    const s = getState();
    if (s.slideIndex < 0) return;
    api
      .display(
        s.slideIndex,
        s.channels.map(({ index, color, min, max, visible }) => ({ index, color, min, max, visible })),
      )
      .catch(reportError);
  }, 450);
}

export function updateChannel(index: number, patch: Partial<ChannelState>): void {
  setState((s) => ({ channels: s.channels.map((c) => (c.index === index ? { ...c, ...patch } : c)) }));
  persistDisplay();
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
  persistDisplay();
}

export function resetDisplay(): void {
  setState((s) => ({ channels: s.defaultChannels.map((c) => ({ ...c })), gamma: 1, invert: false, grayscale: false }));
  persistDisplay();
}

// ------------------------------------------------------------------ overlays

export function toggleOverlay(key: keyof OverlayToggles): void {
  setState((s) => ({ overlays: { ...s.overlays, [key]: !s.overlays[key] }, overlaysBeforeHide: null }));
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
    if (getState().slideIndex === idx && !ctrl.signal.aborted) {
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

export async function mutateAnnotations(body: AnnotationAction): Promise<boolean> {
  const s = getState();
  if (s.slideIndex < 0) return false;
  const idx = s.slideIndex;
  try {
    const res = await api.mutateAnnotations(idx, body);
    if (getState().slideIndex === idx) {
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
    }
    return true;
  } catch (e) {
    reportError(e);
    return false;
  }
}

export async function detectCells(params: CellDetectParams): Promise<CellDetectResult | null> {
  const s = getState();
  if (s.slideIndex < 0) return null;
  const idx = s.slideIndex;
  try {
    const req: CellDetectParams = { ...params };
    if (!req.annotation_ids && !req.region && s.selectedAnnotation) {
      req.annotation_ids = [s.selectedAnnotation];
    }
    const res = await api.detectCells(idx, req);
    if (getState().slideIndex === idx) {
      setState((st) => ({
        dirty: res.dirty ?? true,
        objectsRev: st.objectsRev + 1,
        classCounts: res.class_counts ?? st.classCounts,
        info:
          st.info && res.object_counts
            ? { ...st.info, object_counts: res.object_counts, class_counts: res.class_counts ?? st.info.class_counts, dirty: res.dirty ?? true }
            : st.info,
      }));
      toast(`Detected ${res.detected_count.toLocaleString()} cells (${res.elapsed_ms} ms)`);
    }
    return res;
  } catch (e) {
    reportError(e);
    return null;
  }
}

export async function detectTissue(params: { channel: number; threshold: number; min_area_px: number; class_name: string }): Promise<boolean> {
  const s = getState();
  if (s.slideIndex < 0) return false;
  try {
    const idx = s.slideIndex;
    const ds = 2 ** Math.floor(Math.log2(Math.max(1, getView().ds)));
    const res = await api.thresholdTissue(idx, { ...params, ds });
    if (res.polygons_count === 0 || (res.annotation && res.annotation.rings.length === 0)) {
      toast('No tissue found');
      return false;
    }
    if (getState().slideIndex === idx) {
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
    }
    return true;
  } catch (e) {
    reportError(e);
    return false;
  }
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

export async function runClassifier(name: string): Promise<void> {
  const s = getState();
  if (s.slideIndex < 0) return;
  try {
    const res = await api.classify(s.slideIndex, name);
    setState({ classifyResult: res, classCounts: res.class_counts, dirty: true });
  } catch (e) {
    reportError(e);
  }
}

export async function saveSlide(): Promise<void> {
  const s = getState();
  if (s.slideIndex < 0 || s.saving) return;
  setState({ saving: true });
  try {
    const res = await api.save(s.slideIndex);
    setState({ saving: false, dirty: !res.ok });
    toast(res.ok ? 'Saved' : 'Save failed', res.ok ? 'info' : 'error');
  } catch (e) {
    setState({ saving: false });
    reportError(e);
  }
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
      toast('QuPath-Rust Dev is up to date.');
      return;
    }
    if (!info.can_self_update) {
      toast(`Update available (${info.remote_commit.slice(0, 7)}); install via R installer.`);
      return;
    }
    setState({
      confirm: {
        question: `Update QuPath-Rust Dev to ${info.remote_commit.slice(0, 7)} and restart?`,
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
        question: `Update QuPath-Rust Dev to ${s.updateInfo.remote_commit.slice(0, 7)} and restart?`,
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
