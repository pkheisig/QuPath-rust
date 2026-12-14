import { useSyncExternalStore } from 'react';
import type {
  Annotation,
  AnnotationId,
  ClassCount,
  ClassifyResult,
  Hit,
  Histograms,
  Project,
  SlideInfo,
  Status,
  UpdateCheckResult,
} from '../api/types';

export type Tool = 'move' | 'select' | 'polygon' | 'polyline' | 'rectangle' | 'ellipse' | 'line' | 'brush' | 'wand' | 'points';
export type LeftTab = 'project' | 'image' | 'annotations' | 'hierarchy' | 'workflow';

export interface Windows {
  bc: boolean;
  classify: boolean;
  measurements: 'cells' | 'annotations' | null;
  tissue: boolean;
  cells: boolean;
}

export interface ChannelState {
  index: number;
  name: string;
  color: string;
  min: number;
  max: number;
  visible: boolean;
}

export interface OverlayToggles {
  detections: boolean;
  fill: boolean;
  nuclei: boolean;
  annotations: boolean;
  fillAnnotations: boolean;
  names: boolean;
  tmaGrid: boolean;
  connections: boolean;
  pixelClassification: boolean;
}

export interface ViewerOptions {
  overview: boolean;
  location: boolean;
  scalebar: boolean;
}

export interface Toast {
  id: number;
  text: string;
  tone: 'info' | 'error';
}

export interface ConfirmRequest {
  question: string;
  action: string;
  run: () => void;
}

export interface AppState {
  status: Status | null;
  project: Project | null;
  projectRev: number;
  projectLoading: boolean;
  slideIndex: number;
  info: SlideInfo | null;
  infoLoading: boolean;
  viewportLoading: boolean;
  histograms: Histograms | null;
  z: number;
  t: number;

  channels: ChannelState[];
  defaultChannels: ChannelState[];
  gamma: number;
  invert: boolean;
  grayscale: boolean;

  overlays: OverlayToggles;
  viewerOptions: ViewerOptions;
  /** QuPath selection mode: drawing tools select objects instead of creating them. */
  selectionMode: boolean;
  /** Remembered state for the "All overlays" toggle (O). */
  overlaysBeforeHide: OverlayToggles | null;
  fillAlpha: number;
  /** Toolbar opacity slider: opacity of every overlay (OverlayOptions.opacity). */
  overlayOpacity: number;
  hiddenClasses: string[];
  classCounts: ClassCount[];
  classifyResult: ClassifyResult | null;
  /** Monotonic revision incremented when detections/cells are replaced so overlays re-fetch. */
  objectsRev: number;

  annotations: Annotation[];
  hiddenAnnotations: string[];
  selectedAnnotation: string | null;
  hit: Hit | null;

  tool: Tool;
  drawClass: string | null;
  brushRadius: number;
  brushMode: 'add' | 'subtract_artefact';

  leftOpen: boolean;
  leftTab: LeftTab;
  leftWidth: number;
  windows: Windows;

  dirty: boolean;
  saving: boolean;
  updateInfo: UpdateCheckResult | null;
  updateChecking: boolean;
  updateApplying: boolean;
  toasts: Toast[];
  log: Toast[];
  utility: 'help' | 'preferences' | 'log' | 'about' | null;
  confirm: ConfirmRequest | null;
}

type Listener = () => void;

function readNumber(key: string, fallback: number): number {
  try {
    const v = Number(localStorage.getItem(key));
    return Number.isFinite(v) && v > 0 ? v : fallback;
  } catch {
    return fallback;
  }
}

const initial: AppState = {
  status: null,
  project: null,
  projectRev: 0,
  projectLoading: false,
  slideIndex: -1,
  info: null,
  infoLoading: false,
  viewportLoading: false,
  histograms: null,
  z: 0,
  t: 0,
  channels: [],
  defaultChannels: [],
  gamma: 1,
  invert: false,
  grayscale: false,
  overlays: {
    detections: true,
    fill: false,
    nuclei: true,
    annotations: true,
    fillAnnotations: true,
    names: true,
    tmaGrid: true,
    connections: false,
    pixelClassification: true,
  },
  viewerOptions: { overview: true, location: true, scalebar: true },
  selectionMode: false,
  overlaysBeforeHide: null,
  fillAlpha: 0.35,
  overlayOpacity: 1,
  hiddenClasses: [],
  classCounts: [],
  classifyResult: null,
  objectsRev: 0,
  annotations: [],
  hiddenAnnotations: [],
  selectedAnnotation: null,
  hit: null,
  tool: 'move',
  drawClass: null,
  brushRadius: 14,
  brushMode: 'add',
  leftOpen: true,
  leftTab: 'project',
  leftWidth: readNumber('qpr.leftWidth', 396),
  windows: { bc: false, classify: false, measurements: null, tissue: false, cells: false },
  dirty: false,
  saving: false,
  updateInfo: null,
  updateChecking: false,
  updateApplying: false,
  toasts: [],
  log: [],
  utility: null,
  confirm: null,
};

let state: AppState = initial;
const listeners = new Set<Listener>();

export function getState(): AppState {
  return state;
}

export function setState(patch: Partial<AppState> | ((s: AppState) => Partial<AppState>)): void {
  const next = typeof patch === 'function' ? patch(state) : patch;
  state = { ...state, ...next };
  for (const l of listeners) l();
}

export function subscribe(l: Listener): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function useStore<T>(selector: (s: AppState) => T): T {
  return useSyncExternalStore(subscribe, () => selector(state), () => selector(state));
}

let toastId = 0;
export function toast(text: string, tone: Toast['tone'] = 'info'): void {
  const id = ++toastId;
  setState((s) => ({ toasts: [...s.toasts.slice(-2), { id, text, tone }], log: [...s.log.slice(-499), { id, text, tone }] }));
  window.setTimeout(() => setState((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })), tone === 'error' ? 6000 : 2400);
}

export function annKey(id: AnnotationId): string {
  return String(id);
}

// ------------------------------------------------------------------ cursor/camera (high frequency)

export interface ViewReadout {
  ds: number;
  cursor: [number, number] | null;
  pending: number;
}

let view: ViewReadout = { ds: 1, cursor: null, pending: 0 };
const viewListeners = new Set<Listener>();

export function getView(): ViewReadout {
  return view;
}

export function setView(patch: Partial<ViewReadout>): void {
  view = { ...view, ...patch };
  for (const l of viewListeners) l();
}

export function useView<T>(selector: (v: ViewReadout) => T): T {
  return useSyncExternalStore(
    (l) => {
      viewListeners.add(l);
      return () => viewListeners.delete(l);
    },
    () => selector(view),
    () => selector(view),
  );
}

/**
 * The tool the viewer acts with. In QuPath's selection mode the drawing tools select
 * objects instead of creating them.
 */
export function activeTool(s: Pick<AppState, 'tool' | 'selectionMode'>): Tool {
  if (s.selectionMode && s.tool !== 'move') return 'select';
  return s.tool;
}

/** Stable empty array for selectors (a fresh [] each call would loop useSyncExternalStore). */
export const EMPTY: never[] = [];
