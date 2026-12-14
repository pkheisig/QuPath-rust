import { type ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { api, fetchBinary } from '../api/client';
import type { Annotation, BBox, Point, SlideInfo } from '../api/types';
import { addAnnotation, subtractArtefact, updateRingsPreservingHoles } from '../objects/apiHelpers';
import { getSelectedIds, selectSingleAnnotation, setSelectedIds, toggleSelectedId, useSelectedIds } from '../objects/selection';
import { hitTest, notifyFirstViewportPainted, registerViewer, reportError } from '../state/actions';
import { annKey, getState, setState, setView, toast, useStore } from '../state/store';
import { type CursorPreview, type Draft, type EditHandle, type EditOverlay, OverlayLayer } from './OverlayLayer';
import { WebGLSlideCanvas } from './WebGLSlideCanvas';
import { type Camera, MIN_DS, type Viewport, clampCamera, fitCamera, imageToScreen, maxDownsample, screenToImage, zoomAt } from './camera';
import {
  annotationAt,
  brushOutline,
  clampPoint,
  clampRings,
  constrainLineAngle,
  constrainSquare,
  ellipsePolygon,
  rectPolygon,
  ringArea,
  ringsBounds,
  ringsIntersectOrContain,
} from './geometry';
import { decodeRaw } from './rawFormat';
import { type RoiKind, isNonAreaRoi, isSelectionDrawing, resolveRoiType, resolveViewerTool } from './roiTypes';
import { getToolSettings, setToolSettings, useToolSettings } from './toolSettings';
import { runWandAt } from './wand';
import { Minimap } from './Minimap';
import { ViewerHud } from './ViewerHud';

interface DragState {
  pointerId: number;
  button: number;
  startX: number;
  startY: number;
  lastX: number;
  lastY: number;
  moved: boolean;
  mode: 'pan' | 'shape' | 'brush' | 'wand' | 'freehand' | 'handle' | 'none';
  startImg: Point;
  shiftExtend?: boolean;
  handleIndex?: number;
  origRings?: Point[][];
  origBBox?: BBox;
}

const CLICK_SLOP = 4;
const CLOSE_SNAP_PX = 9;
const HANDLE_HIT_PX = 9;
const MAX_EDIT_VERTICES = 64;

function channelList(info: SlideInfo): number[] {
  return info.is_rgb ? [] : info.channels.map((c) => c.index);
}

function isRectRing(ring: Point[]): boolean {
  if (ring.length !== 4) return false;
  const xs = new Set(ring.map((p) => Math.round(p[0] * 100)));
  const ys = new Set(ring.map((p) => Math.round(p[1] * 100)));
  return xs.size === 2 && ys.size === 2;
}

function buildEditHandles(ann: Annotation, kind: RoiKind): EditHandle[] {
  const handles: EditHandle[] = [];
  let totalVerts = 0;
  for (const r of ann.rings) totalVerts += r.length;

  if (totalVerts <= MAX_EDIT_VERTICES) {
    for (let ri = 0; ri < ann.rings.length; ri++) {
      const r = ann.rings[ri];
      for (let vi = 0; vi < r.length; vi++) {
        handles.push({ kind: 'vertex', ringIdx: ri, vertexIdx: vi, pos: r[vi] });
      }
    }
  }
  const [x0, y0, x1, y1] = ann.bbox;
  if (kind !== 'points' && (x1 - x0 > 1 || y1 - y0 > 1)) {
    handles.push({ kind: 'move', ringIdx: -1, vertexIdx: -1, pos: [(x0 + x1) / 2, (y0 + y1) / 2] });
  }
  return handles;
}

function isTypingTarget(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  return el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable;
}

export interface SlideViewerProps {
  /** Optional extra overlay renderer (e.g. TMA grid overlay) receiving live camera callbacks. */
  renderOverlay?: (ctx: {
    camera: Camera;
    viewport: Viewport;
    subscribeCamera: (fn: (c: Camera, v: Viewport) => void) => () => void;
  }) => ReactNode;
}

export function SlideViewer({ renderOverlay }: SlideViewerProps = {}) {
  const hostRef = useRef<HTMLDivElement>(null);
  const glRef = useRef<HTMLCanvasElement>(null);
  const ovRef = useRef<HTMLCanvasElement>(null);
  const glCanvas = useRef<WebGLSlideCanvas | null>(null);
  const overlay = useRef<OverlayLayer | null>(null);
  const cam = useRef<Camera>({ cx: 0, cy: 0, ds: 1 });
  const vp = useRef<Viewport>({ width: 1, height: 1 });
  const drag = useRef<DragState | null>(null);
  const draft = useRef<Draft | null>(null);
  const editState = useRef<EditOverlay | null>(null);
  const wandCtrl = useRef<AbortController | null>(null);
  const wandPending = useRef<Promise<void> | null>(null);
  const lastPointerImg = useRef<Point | null>(null);
  const altHeld = useRef(false);
  const spaceHeld = useRef(false);
  const [spacePanning, setSpacePanning] = useState(false);
  const [hoveringHandle, setHoveringHandle] = useState(false);
  const anim = useRef<{
    raf: number;
    targetDs: number;
    ax: number;
    ay: number;
    imgX: number;
    imgY: number;
    lastNow: number;
    lastEventNow: number;
  } | null>(null);
  const panRaf = useRef(0);
  const panDelta = useRef<[number, number]>([0, 0]);
  const directCam = useRef<Camera | null>(null);
  const settleTimer = useRef(0);
  const lastDsReport = useRef(0);
  const lastCursorReport = useRef(0);
  const cursorTimer = useRef(0);
  const pendingCursor = useRef<Point | null>(null);
  const camListeners = useRef(new Set<(c: Camera, v: Viewport) => void>());
  const fittedFor = useRef<string>('');
  const [glError, setGlError] = useState<string | null>(null);
  const [pending, setPending] = useState(0);

  const projectPath = useStore((s) => s.project?.path ?? '');
  const info = useStore((s) => s.info);
  const slideIndex = useStore((s) => s.slideIndex);
  const z = useStore((s) => s.z);
  const t = useStore((s) => s.t);
  const channels = useStore((s) => s.channels);
  const gamma = useStore((s) => s.gamma);
  const invert = useStore((s) => s.invert);
  const grayscale = useStore((s) => s.grayscale);
  const overlays = useStore((s) => s.overlays);
  const hiddenClasses = useStore((s) => s.hiddenClasses);
  const fillAlpha = useStore((s) => s.fillAlpha);
  const classifyResult = useStore((s) => s.classifyResult);
  const objectsRev = useStore((s) => s.objectsRev);
  const annotations = useStore((s) => s.annotations);
  const hiddenAnnotations = useStore((s) => s.hiddenAnnotations);
  const selectedAnnotation = useStore((s) => s.selectedAnnotation);
  const selectedIds = useSelectedIds();
  const hit = useStore((s) => s.hit);
  const rawTool = useStore((s) => s.tool);
  const selectionMode = useStore((s) => s.selectionMode);
  const brushRadius = useStore((s) => s.brushRadius);
  const brushMode = useStore((s) => s.brushMode);
  const wandRadiusPx = useToolSettings((s) => s.wandRadiusPx);
  const tool = resolveViewerTool({ tool: rawTool, selectionMode });
  const showOverview = useStore((s) => s.viewerOptions.overview);
  const overlayOpacity = useStore((s) => s.overlayOpacity);
  const infoLoading = useStore((s) => s.infoLoading);
  const viewportLoading = useStore((s) => s.viewportLoading);
  const bcOpen = useStore((s) => s.windows.bc);
  const slideKey = info ? `${projectPath}:${info.index}:${info.id}:${z}:${t}` : '';

  // ------------------------------------------------------------ camera plumbing


  const subscribeCamera = useCallback((fn: (c: Camera, v: Viewport) => void) => {
    camListeners.current.add(fn);
    return () => {
      camListeners.current.delete(fn);
    };
  }, []);

  const notifyCamListeners = useCallback((c: Camera) => {
    const v = vp.current;
    for (const fn of camListeners.current) fn(c, v);
  }, []);

  const endInteraction = useCallback(() => {
    window.clearTimeout(settleTimer.current);
    settleTimer.current = 0;
    glCanvas.current?.setInteraction('idle');
    overlay.current?.setInteracting(false);
    lastDsReport.current = performance.now();
    setView({ ds: cam.current.ds });
  }, []);

  const scheduleSettle = useCallback(
    (ms = 75) => {
      window.clearTimeout(settleTimer.current);
      settleTimer.current = window.setTimeout(() => {
        settleTimer.current = 0;
        endInteraction();
      }, ms);
    },
    [endInteraction],
  );

  const applyCamera = useCallback(
    (next: Camera, opts?: { interactive?: boolean; sync?: boolean; immediateAnn?: boolean }) => {
      const i = getState().info;
      const c = i ? clampCamera(next, i.width, i.height, vp.current) : next;
      cam.current = c;
      const sync = opts?.sync ?? false;
      const interactive = opts?.interactive ?? false;
      glCanvas.current?.setCamera(c, sync);
      overlay.current?.setCamera(c, sync);
      if (sync) {
        glCanvas.current?.renderNow();
        overlay.current?.renderNow();
      }
      notifyCamListeners(c);
      const now = performance.now();
      if (!interactive || now - lastDsReport.current >= 100) {
        lastDsReport.current = now;
        setView({ ds: c.ds });
      }
    },
    [notifyCamListeners],
  );

  const stopAnim = useCallback(() => {
    if (anim.current) cancelAnimationFrame(anim.current.raf);
    anim.current = null;
    if (panRaf.current) {
      cancelAnimationFrame(panRaf.current);
      panRaf.current = 0;
    }
    panDelta.current = [0, 0];
    directCam.current = null;
  }, []);

  const resetIdle = useCallback(() => {
    stopAnim();
    window.clearTimeout(settleTimer.current);
    settleTimer.current = 0;
    glCanvas.current?.setInteraction('idle');
    overlay.current?.setInteracting(false);
  }, [stopAnim]);

  const fit = useCallback(() => {
    const i = getState().info;
    if (!i) return;
    resetIdle();
    applyCamera(fitCamera(i.width, i.height, vp.current), { immediateAnn: true });
  }, [applyCamera, resetIdle]);

  const showBBox = useCallback(
    (b: BBox) => {
      resetIdle();
      const w = Math.max(b[2] - b[0], 1);
      const h = Math.max(b[3] - b[1], 1);
      const ds = Math.max(w / (vp.current.width * 0.7), h / (vp.current.height * 0.7), 0.25);
      applyCamera({ cx: (b[0] + b[2]) / 2, cy: (b[1] + b[3]) / 2, ds }, { immediateAnn: true });
    },
    [applyCamera, resetIdle],
  );

  useEffect(() => {
    registerViewer({
      fit,
      oneToOne: () => {
        resetIdle();
        applyCamera({ ...cam.current, ds: 1 }, { immediateAnn: true });
      },
      showBBox,
      centerOn: (x, y) => {
        resetIdle();
        applyCamera({ ...cam.current, cx: x, cy: y });
      },
      setDownsample: (ds) => {
        resetIdle();
        applyCamera({ ...cam.current, ds }, { immediateAnn: true });
      },
    });
    return () => registerViewer(null);
  }, [fit, showBBox, applyCamera, resetIdle]);

  // ------------------------------------------------------------ lifecycle

  useLayoutEffect(() => {
    const host = hostRef.current;
    const glEl = glRef.current;
    const ovEl = ovRef.current;
    if (!host || !glEl || !ovEl) return;
    try {
      glCanvas.current = new WebGLSlideCanvas(glEl, {
        onPending: setPending,
        onError: reportError,
        onFirstViewport: () => {
          const cur = getState();
          if (cur.slideIndex >= 0) notifyFirstViewportPainted(cur.slideIndex);
        },
        onContextRestored: () => {
          const cur = getState();
          if (!cur.info) return;
          const chans = channelList(cur.info);
          const key = `${cur.project?.path ?? ''}:${cur.info.index}:${cur.z}:${cur.t}`;
          fetchBinary(api.overviewUrl(cur.info.index, cur.z, cur.t, chans, { maxDim: 1600, f16: true }))
            .then(({ buffer }) => glCanvas.current?.setOverview(decodeRaw(buffer), key))
            .catch(() => {});
        },
      });
    } catch (e) {
      setGlError(e instanceof Error ? e.message : String(e));
    }
    overlay.current = new OverlayLayer(ovEl, reportError);
    const ro = new ResizeObserver(() => {
      const r = host.getBoundingClientRect();
      const first = vp.current.width <= 1;
      vp.current = { width: r.width, height: r.height };
      glCanvas.current?.resize(r.width, r.height);
      overlay.current?.resize(r.width, r.height);
      const cur = getState();
      const i = cur.info;
      const fitKey = i ? `${cur.project?.path ?? ''}:${i.id}:${i.index}` : '';
      if (i && (first || fittedFor.current !== fitKey)) {
        fittedFor.current = fitKey;
        applyCamera(fitCamera(i.width, i.height, vp.current));
      } else {
        applyCamera(cam.current);
      }
    });
    ro.observe(host);
    return () => {
      ro.disconnect();
      stopAnim();
      window.clearTimeout(settleTimer.current);
      window.clearTimeout(cursorTimer.current);
      cursorTimer.current = 0;
      pendingCursor.current = null;
      wandCtrl.current?.abort();
      wandCtrl.current = null;
      glCanvas.current?.destroy();
      overlay.current?.destroy();
      glCanvas.current = null;
      overlay.current = null;
    };
  }, [applyCamera, stopAnim]);

  useEffect(() => setView({ pending }), [pending]);

  // Slide / plane source: run in useLayoutEffect and flush viewport-rgba synchronously so
  // the first slide pixels request launches < 1 ms after `info` arrives (zero rAF wait).
  useLayoutEffect(() => {
    stopAnim();
    window.clearTimeout(settleTimer.current);
    settleTimer.current = 0;
    overlay.current?.setInteracting(false);
    const gl = glCanvas.current;
    const curInfo = getState().info;
    if (!slideKey || !curInfo) {
      fittedFor.current = '';
      gl?.setSource(null);
      return;
    }
    const chans = channelList(curInfo);
    const key = `${projectPath}:${curInfo.index}:${z}:${t}`;
    gl?.setSource({
      key,
      geometry: {
        width: curInfo.width,
        height: curInfo.height,
        tileWidth: curInfo.tile_width,
        tileHeight: curInfo.tile_height,
        levels: curInfo.levels,
      },
      overviewLevel: curInfo.overview_level,
      tileUrl: (level, tx, ty) => api.tileUrl(curInfo.index, level, tx, ty, z, t, chans),
      batchUrl: (tiles) => api.tileBatchUrl(curInfo.index, tiles, z, t, chans),
      viewportUrl: (p) =>
        api.viewportRgbaUrl(curInfo.index, {
          level: p.level,
          x: p.x,
          y: p.y,
          w: p.w,
          h: p.h,
          outW: p.outW,
          outH: p.outH,
          z,
          t,
          cachedOnly: p.cachedOnly,
          channels: p.display.channels,
          gamma: p.display.gamma,
          invert: p.display.invert,
          grayscale: p.display.grayscale,
        }),
      viewportRawUrl: (p) =>
        api.viewportRawUrl(curInfo.index, {
          level: p.level,
          x: p.x,
          y: p.y,
          w: p.w,
          h: p.h,
          outW: p.outW,
          outH: p.outH,
          z,
          t,
          channels: chans,
        }),
    });
    const fitKey = `${projectPath}:${curInfo.id}:${curInfo.index}`;
    if (fittedFor.current !== fitKey && vp.current.width > 1) {
      fittedFor.current = fitKey;
      const fc = fitCamera(curInfo.width, curInfo.height, vp.current);
      applyCamera(fc);
    }
    const st = getState();
    gl?.setDisplay({ channels: st.channels, gamma: st.gamma, invert: st.invert, grayscale: st.grayscale });
    gl?.flushViewportNow();
    if (st.windows.bc) gl?.setBcActive(true);

    // Let the fast viewport-rgba request paint immediately (~4-15 ms) and defer the multi-channel
    // GPU overview upload briefly so rapid file stepping never wastes bandwidth or blocks sockets.
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => {
      fetchBinary(api.overviewUrl(curInfo.index, z, t, chans, { maxDim: 1600, f16: true }), ctrl.signal)
        .then(({ buffer }) => glCanvas.current?.setOverview(decodeRaw(buffer), key))
        .catch((e: unknown) => {
          if (!ctrl.signal.aborted) reportError(e);
        });
    }, 200);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [slideKey, projectPath, z, t, applyCamera, stopAnim]);

  // Display uniforms — GPU only, no network, no re-upload.
  useEffect(() => {
    glCanvas.current?.setDisplay({ channels, gamma, invert, grayscale });
  }, [channels, gamma, invert, grayscale]);

  // Pre-warm live GPU multi-channel F16 viewport while B&C panel is open (0 ms channel sliders at 1:1).
  useEffect(() => {
    glCanvas.current?.setBcActive(bcOpen);
  }, [bcOpen]);

  // Gate overlay-tile fetches behind the first painted viewport frame so they never compete with
  // viewport-rgba on Chrome/WebView2's 6-socket HTTP/1.1 connection pool.
  useEffect(() => {
    const curInfo = getState().info;
    if (!slideKey || !curInfo) {
      overlay.current?.clear();
      return;
    }
    if (viewportLoading) return;
    overlay.current?.setOptions({
      projectKey: projectPath,
      slideIndex: curInfo.index,
      imageWidth: curInfo.width,
      imageHeight: curInfo.height,
      pixelWidthUm: curInfo.pixel_width_um,
      pixelHeightUm: curInfo.pixel_height_um,
      z,
      t,
      ...overlays,
      fillAlpha,
      hiddenClasses,
    });
  }, [slideKey, viewportLoading, projectPath, z, t, overlays, fillAlpha, hiddenClasses]);

  useEffect(() => {
    if (classifyResult || objectsRev > 0) overlay.current?.refreshObjects();
  }, [classifyResult, objectsRev]);

  useEffect(() => {
    overlay.current?.setAnnotations(annotations, hiddenAnnotations, selectedAnnotation, selectedIds);
  }, [annotations, hiddenAnnotations, selectedAnnotation, selectedIds]);

  useEffect(() => {
    overlay.current?.setHit(hit);
  }, [hit]);

  // Keep vertex/move edit handles in sync when a single unlocked annotation is selected in Move mode.
  const rebuildEditOverlay = useCallback(() => {
    const s = getState();
    const ids = getSelectedIds();
    const canEdit =
      resolveViewerTool(s) === 'move' &&
      !s.selectionMode &&
      s.overlays.annotations &&
      ids.length === 1;
    if (!canEdit) {
      editState.current = null;
      overlay.current?.setEditOverlay(null);
      return;
    }
    const ann = s.annotations.find((a) => annKey(a.id) === ids[0]);
    if (!ann || ann.locked || s.hiddenAnnotations.includes(annKey(ann.id))) {
      editState.current = null;
      overlay.current?.setEditOverlay(null);
      return;
    }
    const kind = resolveRoiType(ann);
    const next: EditOverlay = {
      annotationId: annKey(ann.id),
      roiKind: kind,
      rings: ann.rings,
      handles: buildEditHandles(ann, kind),
      hoverHandle: -1,
      dragging: false,
    };
    editState.current = next;
    overlay.current?.setEditOverlay(next);
  }, []);

  useEffect(() => {
    rebuildEditOverlay();
  }, [annotations, hiddenAnnotations, selectedAnnotation, selectedIds, rawTool, selectionMode, overlays.annotations, rebuildEditOverlay]);

  // Discard drafts / abort wand whenever the active slide or z/t plane changes.
  useEffect(() => {
    wandCtrl.current?.abort();
    wandCtrl.current = null;
    wandPending.current = null;
    draft.current = null;
    drag.current = null;
    overlay.current?.setDraft(null);
    overlay.current?.setCursorPreview(null);
  }, [slideKey]);

  const updateBrushWandPreview = useCallback((img: Point | null) => {
    if (!img) {
      overlay.current?.setCursorPreview(null);
      return;
    }
    const s = getState();
    const vt = resolveViewerTool(s);
    if (!s.info || (vt !== 'brush' && vt !== 'wand')) {
      overlay.current?.setCursorPreview(null);
      return;
    }
    const sel = isSelectionDrawing(s);
    const baseSub = s.brushMode === 'subtract_artefact';
    const subtract = sel ? false : altHeld.current ? !baseSub : baseSub;
    const radiusCss = vt === 'brush' ? s.brushRadius : getToolSettings().wandRadiusPx;
    const preview: CursorPreview = {
      kind: vt,
      pos: img,
      radiusImg: radiusCss * cam.current.ds,
      subtract,
      selection: sel,
    };
    overlay.current?.setCursorPreview(preview);
  }, []);

  useEffect(() => {
    updateBrushWandPreview(lastPointerImg.current);
  }, [rawTool, selectionMode, brushRadius, brushMode, wandRadiusPx, updateBrushWandPreview]);

  // Leaving a drawing tool discards its unfinished shape (points/polygon/polyline commit first).
  const commitRef = useRef<() => void>(() => {});
  useEffect(() => {
    return () => commitRef.current();
  }, [rawTool, selectionMode]);

  // ------------------------------------------------------------ drafting

  const setDraft = useCallback((d: Draft | null) => {
    draft.current = d;
    overlay.current?.setDraft(d);
  }, []);

  const applySelectionShape = useCallback((selRings: Point[][], selKind: RoiKind, shiftExtend: boolean) => {
    const s = getState();
    if (!s.overlays.annotations) {
      toast('Annotations overlay is hidden');
      return;
    }
    const hidden = new Set(s.hiddenAnnotations);
    const tol = 6 * cam.current.ds;
    const matched: string[] = [];
    for (const a of s.annotations) {
      const key = annKey(a.id);
      if (hidden.has(key)) continue;
      if (ringsIntersectOrContain(selRings, selKind, a, tol)) matched.push(key);
    }
    const next = shiftExtend ? [...getSelectedIds(), ...matched] : matched;
    setSelectedIds(next);
    const uniqueCount = new Set(next).size;
    if (matched.length === 0 && !shiftExtend) {
      toast('No annotations in selection');
    } else if (uniqueCount > 0) {
      toast(`Selected ${uniqueCount} ${uniqueCount === 1 ? 'annotation' : 'annotations'}`);
    }
  }, []);

  const commitDraft = useCallback(
    (shiftExtend = false) => {
      const d = draft.current;
      if (!d) return;
      setDraft(null);
      const s = getState();
      const curInfo = s.info;
      if (!curInfo) return;
      const base = { z: s.z, t: s.t };
      const cls = s.drawClass;
      const clamp = (r: Point[]) => r.map((p) => clampPoint(p, curInfo.width, curInfo.height));

      if (d.selection) {
        switch (d.kind) {
          case 'polygon':
            if (d.points.length >= 3) applySelectionShape([clamp(d.points)], 'polygon', shiftExtend);
            break;
          case 'polyline':
            if (d.points.length >= 2) applySelectionShape([clamp(d.points)], 'polyline', shiftExtend);
            break;
          case 'rectangle': {
            const ring = rectPolygon(clampPoint(d.a, curInfo.width, curInfo.height), clampPoint(d.b, curInfo.width, curInfo.height));
            if (ringArea(ring) > 0) applySelectionShape([ring], 'rectangle', shiftExtend);
            break;
          }
          case 'ellipse': {
            const ring = ellipsePolygon(clampPoint(d.a, curInfo.width, curInfo.height), clampPoint(d.b, curInfo.width, curInfo.height));
            if (ringArea(ring) > 0) applySelectionShape([ring], 'ellipse', shiftExtend);
            break;
          }
          case 'line': {
            const a = clampPoint(d.a, curInfo.width, curInfo.height);
            const b = clampPoint(d.b, curInfo.width, curInfo.height);
            if (Math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-3) applySelectionShape([[a, b]], 'line', shiftExtend);
            break;
          }
          case 'points':
            if (d.points.length > 0) applySelectionShape([clamp(d.points)], 'points', shiftExtend);
            break;
          case 'brush': {
            const ring = clamp(brushOutline(d.path, d.radius));
            if (ring.length >= 3) applySelectionShape([ring], 'brush', shiftExtend);
            break;
          }
          case 'wand':
            if (d.ring.length >= 3) applySelectionShape([clamp(d.ring)], 'polygon', shiftExtend);
            break;
        }
        return;
      }

      switch (d.kind) {
        case 'polygon':
          if (d.points.length >= 3) {
            void addAnnotation({ roi_type: 'polygon', rings: [clamp(d.points)], class_name: cls, ...base });
          }
          break;
        case 'polyline':
          if (d.points.length >= 2) {
            void addAnnotation({ roi_type: 'polyline', rings: [clamp(d.points)], class_name: cls, ...base });
          }
          break;
        case 'rectangle': {
          const ring = rectPolygon(clampPoint(d.a, curInfo.width, curInfo.height), clampPoint(d.b, curInfo.width, curInfo.height));
          if (ringArea(ring) > 1e-3) {
            void addAnnotation({ roi_type: 'rectangle', rings: [ring], class_name: cls, ...base });
          }
          break;
        }
        case 'ellipse': {
          const ring = ellipsePolygon(clampPoint(d.a, curInfo.width, curInfo.height), clampPoint(d.b, curInfo.width, curInfo.height));
          if (ringArea(ring) > 1e-3) {
            void addAnnotation({ roi_type: 'ellipse', rings: [ring], class_name: cls, ...base });
          }
          break;
        }
        case 'line': {
          const a = clampPoint(d.a, curInfo.width, curInfo.height);
          const b = clampPoint(d.b, curInfo.width, curInfo.height);
          if (Math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-3) {
            void addAnnotation({ roi_type: 'line', rings: [[a, b]], class_name: cls, ...base });
          }
          break;
        }
        case 'points':
          if (d.points.length > 0) {
            void addAnnotation({ roi_type: 'points', rings: [clamp(d.points)], class_name: cls, ...base });
          }
          break;
        case 'brush': {
          const ring = clamp(brushOutline(d.path, d.radius));
          if (ring.length < 3) break;
          if (d.subtract) {
            void subtractArtefact([ring], { roiType: 'brush', brushPath: d.path, brushRadiusPx: d.radius }).then((res) => {
              if (res.ok && res.updatedIds.length === 0) {
                toast('No unlocked annotation under brush');
              }
            });
          } else {
            void addAnnotation({
              roi_type: 'brush',
              rings: [ring],
              class_name: cls,
              brush_path: d.path,
              brush_radius_px: d.radius,
              ...base,
            });
          }
          break;
        }
        case 'wand': {
          if (d.ring.length < 3) break;
          const ring = clamp(d.ring);
          if (d.subtract) {
            void subtractArtefact([ring], { roiType: 'polygon' }).then((res) => {
              if (res.ok && res.updatedIds.length === 0) {
                toast('No unlocked annotation under wand');
              }
            });
          } else {
            void addAnnotation({ roi_type: 'polygon', rings: [ring], class_name: cls, ...base });
          }
          break;
        }
      }
    },
    [applySelectionShape, setDraft],
  );

  useEffect(() => {
    commitRef.current = () => {
      wandCtrl.current?.abort();
      wandCtrl.current = null;
      const d = draft.current;
      if (d && (d.kind === 'polygon' || d.kind === 'polyline' || d.kind === 'points')) commitDraft();
      else setDraft(null);
    };
  }, [commitDraft, setDraft]);

  // Enter commits, Escape cancels, Backspace pops last vertex; Alt/Space update cursor & temp pan.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Alt') {
        altHeld.current = true;
        updateBrushWandPreview(lastPointerImg.current);
      }
      if (e.key === ' ' && !isTypingTarget(e.target) && !e.repeat) {
        spaceHeld.current = true;
        setSpacePanning(true);
      }
      if (isTypingTarget(e.target)) return;

      if (e.key === 'Escape') {
        if (drag.current?.mode === 'handle') {
          e.preventDefault();
          e.stopPropagation();
          drag.current = null;
          rebuildEditOverlay();
          return;
        }
        if (wandCtrl.current) {
          wandCtrl.current.abort();
          wandCtrl.current = null;
        }
        if (draft.current) {
          e.preventDefault();
          e.stopPropagation();
          setDraft(null);
        }
      } else if (e.key === 'Enter' && draft.current) {
        e.preventDefault();
        commitDraft();
      } else if (e.key === 'Backspace' && draft.current) {
        const d = draft.current;
        if (d.kind === 'polygon' || d.kind === 'polyline') {
          e.preventDefault();
          const next = d.points.slice(0, -1);
          setDraft(next.length > 0 ? { ...d, points: next } : null);
        } else if (d.kind === 'points') {
          e.preventDefault();
          const next = d.points.slice(0, -1);
          setDraft(next.length > 0 ? { ...d, points: next } : null);
        }
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === 'Alt') {
        altHeld.current = false;
        updateBrushWandPreview(lastPointerImg.current);
      }
      if (e.key === ' ') {
        spaceHeld.current = false;
        setSpacePanning(false);
      }
    };
    const onBlur = () => {
      altHeld.current = false;
      spaceHeld.current = false;
      setSpacePanning(false);
    };
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('keyup', onKeyUp, true);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('keyup', onKeyUp, true);
      window.removeEventListener('blur', onBlur);
    };
  }, [commitDraft, rebuildEditOverlay, setDraft, updateBrushWandPreview]);

  // ------------------------------------------------------------ pointer

  const local = (e: { clientX: number; clientY: number }): [number, number] => {
    const r = hostRef.current!.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };

  const findHandleAt = (sx: number, sy: number): number => {
    const edit = editState.current;
    if (!edit || edit.handles.length === 0) return -1;
    let best = -1;
    let bestD = HANDLE_HIT_PX;
    for (let i = 0; i < edit.handles.length; i++) {
      const [hx, hy] = imageToScreen(cam.current, vp.current, edit.handles[i].pos[0], edit.handles[i].pos[1]);
      const d = Math.hypot(hx - sx, hy - sy);
      if (d <= bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  };

  const triggerWandSample = useCallback(
    (seedImg: Point, subtract: boolean, selection: boolean) => {
      const s = getState();
      if (!s.info || s.slideIndex < 0) return;
      wandCtrl.current?.abort();
      const ctrl = new AbortController();
      wandCtrl.current = ctrl;
      const ts = getToolSettings();
      const existingRing = draft.current?.kind === 'wand' ? draft.current.ring : [];
      setDraft({ kind: 'wand', ring: existingRing, subtract, selection, seed: seedImg, loading: true });

      const p = runWandAt({
        slideIndex: s.slideIndex,
        info: s.info,
        channels: s.channels,
        gamma: s.gamma,
        invert: s.invert,
        grayscale: s.grayscale,
        z: s.z,
        t: s.t,
        seedImg,
        camDs: cam.current.ds,
        radiusCssPx: ts.wandRadiusPx,
        tolerance: ts.wandTolerance,
        sigma: ts.wandSigma,
        signal: ctrl.signal,
      })
        .then((res) => {
          if (ctrl.signal.aborted) return;
          if (res && res.ring.length >= 3) {
            setDraft({ kind: 'wand', ring: res.ring, subtract, selection, seed: seedImg, loading: false });
          } else {
            setDraft({ kind: 'wand', ring: [], subtract, selection, seed: seedImg, loading: false });
          }
        })
        .catch((err: unknown) => {
          if (!ctrl.signal.aborted) {
            setDraft(null);
            reportError(err);
          }
        });
      wandPending.current = p;
    },
    [setDraft],
  );

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const curInfo = getState().info;
    if (!curInfo) return;
    if (e.button !== 0 && e.button !== 1) return;
    const wasInteracting = !!anim.current || !!panRaf.current || !!settleTimer.current;
    stopAnim();
    window.clearTimeout(cursorTimer.current);
    cursorTimer.current = 0;
    pendingCursor.current = null;
    const [sx, sy] = local(e);
    const rawImg = screenToImage(cam.current, vp.current, sx, sy);
    const img = clampPoint(rawImg, curInfo.width, curInfo.height);
    const s = getState();
    let mode: DragState['mode'] = 'pan';
    let handleIndex: number | undefined;
    let origRings: Point[][] | undefined;
    let origBBox: BBox | undefined;

    if (e.button === 0 && !spaceHeld.current) {
      const vt = resolveViewerTool(s);
      const sel = isSelectionDrawing(s);

      // Check vertex/move handle hit first in Move mode (never steals normal empty-space panning)
      if (vt === 'move' && !s.selectionMode) {
        const hi = findHandleAt(sx, sy);
        if (hi >= 0 && editState.current) {
          mode = 'handle';
          handleIndex = hi;
          origRings = editState.current.rings.map((r) => r.map((p) => [p[0], p[1]] as Point));
          origBBox = ringsBounds(origRings);
          editState.current = { ...editState.current, hoverHandle: hi, dragging: true };
          overlay.current?.setEditOverlay(editState.current);
        }
      }

      if (mode !== 'handle') {
        switch (vt) {
          case 'rectangle':
          case 'ellipse':
          case 'line':
            mode = 'shape';
            setDraft({ kind: vt, a: img, b: img, selection: sel });
            break;
          case 'brush': {
            mode = 'brush';
            const radius = s.brushRadius * cam.current.ds;
            const baseSub = s.brushMode === 'subtract_artefact';
            const subtract = sel ? false : e.altKey ? !baseSub : baseSub;
            setDraft({ kind: 'brush', path: [img], radius, subtract, selection: sel });
            break;
          }
          case 'wand': {
            mode = 'wand';
            const baseSub = s.brushMode === 'subtract_artefact';
            const subtract = sel ? false : e.altKey ? !baseSub : baseSub;
            triggerWandSample(img, subtract, sel);
            break;
          }
          case 'polygon':
          case 'polyline':
            mode = 'freehand';
            break;
          case 'points':
            mode = 'none';
            break;
          default:
            mode = 'pan';
        }
      }
    }

    e.currentTarget.setPointerCapture(e.pointerId);
    if (mode === 'pan') {
      window.clearTimeout(settleTimer.current);
      settleTimer.current = 0;
      glCanvas.current?.setInteraction('pan');
      overlay.current?.setInteracting(true);
    } else if (wasInteracting) {
      endInteraction();
    }
    drag.current = {
      pointerId: e.pointerId,
      button: e.button,
      startX: sx,
      startY: sy,
      lastX: sx,
      lastY: sy,
      moved: false,
      mode,
      startImg: img,
      shiftExtend: e.shiftKey,
      handleIndex,
      origRings,
      origBBox,
    };
  };

  const flushPanFrame = useCallback(() => {
    panRaf.current = 0;
    const direct = directCam.current;
    if (direct) {
      directCam.current = null;
      applyCamera(direct, { interactive: true, sync: true });
      return;
    }
    const [dx, dy] = panDelta.current;
    if (dx === 0 && dy === 0) return;
    panDelta.current = [0, 0];
    applyCamera(
      { ...cam.current, cx: cam.current.cx - dx * cam.current.ds, cy: cam.current.cy - dy * cam.current.ds },
      { interactive: true, sync: true },
    );
  }, [applyCamera]);

  const reportCursor = useCallback((img: Point) => {
    lastCursorReport.current = performance.now();
    const s = getState();
    const i = s.info;
    if (i) {
      setView({ cursor: img[0] >= 0 && img[1] >= 0 && img[0] <= i.width && img[1] <= i.height ? img : null });
    }
    const vt = resolveViewerTool(s);
    if (vt === 'move' || vt === 'select' || s.selectionMode) {
      const tol = 6 * cam.current.ds;
      const a = s.overlays.annotations ? annotationAt(s.annotations, new Set(s.hiddenAnnotations), img[0], img[1], tol) : null;
      overlay.current?.setHover(a ? String(a.id) : null);
    } else {
      overlay.current?.setHover(null);
    }
  }, []);

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const [sx, sy] = local(e);
    const curInfo = getState().info;
    const d = drag.current;
    if (d && d.pointerId === e.pointerId) {
      if (Math.hypot(sx - d.startX, sy - d.startY) > CLICK_SLOP) d.moved = true;
      if (d.mode === 'pan') {
        const dx = sx - d.lastX;
        const dy = sy - d.lastY;
        panDelta.current[0] += dx;
        panDelta.current[1] += dy;
        if (!panRaf.current) panRaf.current = requestAnimationFrame(flushPanFrame);
      } else if (curInfo) {
        const rawImg = screenToImage(cam.current, vp.current, sx, sy);
        const img = clampPoint(rawImg, curInfo.width, curInfo.height);
        if (d.mode === 'handle' && editState.current && d.handleIndex !== undefined && d.origRings) {
          const handle = editState.current.handles[d.handleIndex];
          let nextRings: Point[][];
          if (handle.kind === 'move' && d.origBBox) {
            const rawDx = img[0] - d.startImg[0];
            const rawDy = img[1] - d.startImg[1];
            const dx = Math.min(Math.max(rawDx, -d.origBBox[0]), curInfo.width - d.origBBox[2]);
            const dy = Math.min(Math.max(rawDy, -d.origBBox[1]), curInfo.height - d.origBBox[3]);
            nextRings = d.origRings.map((r) => r.map(([x, y]) => [x + dx, y + dy] as Point));
          } else {
            nextRings = d.origRings.map((r) => r.map((p) => [p[0], p[1]] as Point));
            const targetRing = nextRings[handle.ringIdx];
            if (targetRing) {
              if (editState.current.roiKind === 'rectangle' && isRectRing(d.origRings[handle.ringIdx])) {
                const opp = d.origRings[handle.ringIdx][(handle.vertexIdx + 2) % 4];
                nextRings[handle.ringIdx] = rectPolygon(opp, img);
              } else {
                targetRing[handle.vertexIdx] = img;
              }
            }
          }
          const nextBBox = ringsBounds(nextRings);
          const fakeAnn = { id: editState.current.annotationId, rings: nextRings, bbox: nextBBox } as Annotation;
          const nextEdit: EditOverlay = {
            ...editState.current,
            rings: nextRings,
            handles: buildEditHandles(fakeAnn, editState.current.roiKind),
            hoverHandle: d.handleIndex,
            dragging: true,
          };
          editState.current = nextEdit;
          overlay.current?.setEditOverlay(nextEdit);
        } else if (d.mode === 'shape' && draft.current && 'a' in draft.current) {
          let b = img;
          if (e.shiftKey) {
            if (draft.current.kind === 'rectangle' || draft.current.kind === 'ellipse') {
              b = clampPoint(constrainSquare(draft.current.a, b), curInfo.width, curInfo.height);
            } else if (draft.current.kind === 'line') {
              b = clampPoint(constrainLineAngle(draft.current.a, b), curInfo.width, curInfo.height);
            }
          }
          setDraft({ ...draft.current, b });
        } else if (d.mode === 'brush' && draft.current?.kind === 'brush') {
          const path = draft.current.path;
          const last = path[path.length - 1];
          if (Math.hypot(img[0] - last[0], img[1] - last[1]) > draft.current.radius * 0.25) {
            setDraft({ ...draft.current, path: [...path, img] });
          }
        } else if (d.mode === 'freehand' && d.moved) {
          const s = getState();
          const vt = resolveViewerTool(s);
          const sel = isSelectionDrawing(s);
          if (vt === 'polygon' || vt === 'polyline') {
            const cur =
              draft.current?.kind === vt
                ? draft.current
                : { kind: vt, points: [d.startImg] as Point[], cursor: img, selection: sel };
            const last = cur.points[cur.points.length - 1];
            const distPx = last ? Math.hypot(img[0] - last[0], img[1] - last[1]) / cam.current.ds : Infinity;
            if (distPx >= 4) {
              const snapClose =
                vt === 'polygon' &&
                cur.points.length >= 3 &&
                Math.hypot(
                  imageToScreen(cam.current, vp.current, cur.points[0][0], cur.points[0][1])[0] - sx,
                  imageToScreen(cam.current, vp.current, cur.points[0][0], cur.points[0][1])[1] - sy,
                ) < CLOSE_SNAP_PX;
              setDraft({
                ...cur,
                points: [...cur.points, img],
                cursor: img,
                ...(vt === 'polygon' ? { snapClose } : {}),
              } as Draft);
            }
          }
        } else if (d.mode === 'wand' && d.moved && draft.current?.kind === 'wand') {
          const prevSeed = draft.current.seed;
          if (!prevSeed || Math.hypot(img[0] - prevSeed[0], img[1] - prevSeed[1]) / cam.current.ds >= 8) {
            triggerWandSample(img, draft.current.subtract, !!draft.current.selection);
          }
        }
      }
      d.lastX = sx;
      d.lastY = sy;
      return;
    }
    if (anim.current) return;
    const rawImg = screenToImage(cam.current, vp.current, sx, sy);
    const img = curInfo ? clampPoint(rawImg, curInfo.width, curInfo.height) : rawImg;
    lastPointerImg.current = rawImg;
    updateBrushWandPreview(rawImg);

    if (editState.current && !editState.current.dragging) {
      const hi = findHandleAt(sx, sy);
      if (hi !== editState.current.hoverHandle) {
        editState.current = { ...editState.current, hoverHandle: hi };
        overlay.current?.setEditOverlay(editState.current);
        setHoveringHandle(hi >= 0);
      }
    } else if (hoveringHandle) {
      setHoveringHandle(false);
    }

    if (draft.current?.kind === 'polygon') {
      let snapClose = false;
      if (draft.current.points.length >= 3) {
        const [fsx, fsy] = imageToScreen(cam.current, vp.current, draft.current.points[0][0], draft.current.points[0][1]);
        snapClose = Math.hypot(fsx - sx, fsy - sy) < CLOSE_SNAP_PX;
      }
      setDraft({ ...draft.current, cursor: img, snapClose });
    } else if (draft.current?.kind === 'polyline') {
      setDraft({ ...draft.current, cursor: img });
    }

    const elapsed = performance.now() - lastCursorReport.current;
    if (elapsed >= 50) {
      window.clearTimeout(cursorTimer.current);
      cursorTimer.current = 0;
      pendingCursor.current = null;
      reportCursor(rawImg);
    } else {
      pendingCursor.current = rawImg;
      if (!cursorTimer.current) {
        cursorTimer.current = window.setTimeout(() => {
          cursorTimer.current = 0;
          const p = pendingCursor.current;
          pendingCursor.current = null;
          if (p && !anim.current && !drag.current) reportCursor(p);
        }, Math.max(1, 50 - elapsed));
      }
    }
  };

  const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d || d.pointerId !== e.pointerId) return;
    drag.current = null;
    if (d.mode === 'pan') {
      if (panRaf.current) {
        cancelAnimationFrame(panRaf.current);
        flushPanFrame();
      }
      endInteraction();
    }
    const [sx, sy] = local(e);
    const s = getState();
    const curInfo = s.info;
    const rawImg = screenToImage(cam.current, vp.current, sx, sy);
    const img = curInfo ? clampPoint(rawImg, curInfo.width, curInfo.height) : rawImg;
    if (d.button !== 0) return;

    if (d.mode === 'handle' && editState.current) {
      const edit = editState.current;
      editState.current = { ...edit, dragging: false };
      overlay.current?.setEditOverlay(editState.current);
      if (d.moved && curInfo) {
        const clamped = clampRings(edit.rings, curInfo.width, curInfo.height);
        void updateRingsPreservingHoles(edit.annotationId, clamped, edit.roiKind);
      } else {
        rebuildEditOverlay();
      }
      return;
    }

    const vt = resolveViewerTool(s);
    const sel = isSelectionDrawing(s);

    const handlePointSelect = () => {
      const tol = 6 * cam.current.ds;
      const a = s.overlays.annotations ? annotationAt(s.annotations, new Set(s.hiddenAnnotations), rawImg[0], rawImg[1], tol) : null;
      if (e.shiftKey && a) {
        toggleSelectedId(annKey(a.id));
        return;
      }
      const detVisible = s.overlays.detections || s.overlays.nuclei;
      if (!detVisible || (a && isNonAreaRoi(resolveRoiType(a)))) {
        selectSingleAnnotation(a ? annKey(a.id) : null);
        return;
      }
      void hitTest(rawImg[0], rawImg[1], a ? String(a.id) : null);
    };

    if (d.mode === 'pan' && !d.moved && (vt === 'select' || vt === 'move')) {
      handlePointSelect();
      return;
    }
    if (d.mode === 'shape') {
      if (d.moved) {
        commitDraft(!!d.shiftExtend);
      } else {
        setDraft(null);
        if (sel) handlePointSelect();
      }
      return;
    }
    if (d.mode === 'brush') {
      commitDraft(!!d.shiftExtend);
      return;
    }
    if (d.mode === 'wand') {
      const pendingPromise = wandPending.current;
      const shiftExt = !!d.shiftExtend;
      const finishWand = () => {
        const cur = draft.current;
        if (!cur || cur.kind !== 'wand') return;
        if (cur.ring.length >= 3) {
          commitDraft(shiftExt);
        } else {
          setDraft(null);
          toast('No region found at point');
        }
      };
      if (draft.current?.kind === 'wand' && draft.current.loading && pendingPromise) {
        void pendingPromise.then(finishWand);
      } else {
        finishWand();
      }
      return;
    }
    if (d.mode === 'freehand') {
      if (vt === 'polygon') {
        if (d.moved) {
          if (draft.current?.kind === 'polygon' && draft.current.points.length >= 3) {
            const [fsx, fsy] = imageToScreen(cam.current, vp.current, draft.current.points[0][0], draft.current.points[0][1]);
            if (Math.hypot(fsx - sx, fsy - sy) < CLOSE_SNAP_PX) {
              commitDraft(!!d.shiftExtend);
            }
          }
          return;
        }
        const cur =
          draft.current?.kind === 'polygon'
            ? draft.current
            : { kind: 'polygon' as const, points: [] as Point[], cursor: null, selection: sel };
        if (cur.points.length >= 3) {
          const [fsx, fsy] = imageToScreen(cam.current, vp.current, cur.points[0][0], cur.points[0][1]);
          if (Math.hypot(fsx - sx, fsy - sy) < CLOSE_SNAP_PX) {
            commitDraft(!!d.shiftExtend);
            return;
          }
        }
        setDraft({ kind: 'polygon', points: [...cur.points, img], cursor: img, selection: sel });
        return;
      }
      if (vt === 'polyline') {
        if (d.moved) return;
        const cur =
          draft.current?.kind === 'polyline'
            ? draft.current
            : { kind: 'polyline' as const, points: [] as Point[], cursor: null, selection: sel };
        setDraft({ kind: 'polyline', points: [...cur.points, img], cursor: img, selection: sel });
        return;
      }
    }
    if (d.mode === 'none' && !d.moved && vt === 'points') {
      const cur = draft.current?.kind === 'points' ? draft.current.points : [];
      if (e.altKey && cur.length > 0) {
        // Alt+click removes the nearest draft point within 12 CSS px.
        let nearIdx = -1;
        let nearDist = 12;
        for (let i = 0; i < cur.length; i++) {
          const [px, py] = imageToScreen(cam.current, vp.current, cur[i][0], cur[i][1]);
          const dist = Math.hypot(px - sx, py - sy);
          if (dist < nearDist) {
            nearDist = dist;
            nearIdx = i;
          }
        }
        if (nearIdx >= 0) {
          const next = cur.filter((_, i) => i !== nearIdx);
          setDraft(next.length > 0 ? { kind: 'points', points: next, selection: sel } : null);
          return;
        }
      }
      setDraft({ kind: 'points', points: [...cur, img], selection: sel });
    }
  };

  const onDoubleClick = () => {
    const d = draft.current;
    if (!d) return;
    if (d.kind === 'polygon' || d.kind === 'polyline' || d.kind === 'points') {
      let pts = d.points;
      // Only strip the second click if it landed on top of the previous vertex.
      if (pts.length >= 2) {
        const a = imageToScreen(cam.current, vp.current, pts[pts.length - 2][0], pts[pts.length - 2][1]);
        const b = imageToScreen(cam.current, vp.current, pts[pts.length - 1][0], pts[pts.length - 1][1]);
        if (Math.hypot(a[0] - b[0], a[1] - b[1]) <= CLICK_SLOP * 1.5) {
          pts = pts.slice(0, -1);
        }
      }
      draft.current = { ...d, points: pts } as Draft;
      commitDraft();
    }
  };

  const onPointerLeave = () => {
    window.clearTimeout(cursorTimer.current);
    cursorTimer.current = 0;
    pendingCursor.current = null;
    lastPointerImg.current = null;
    setView({ cursor: null });
    overlay.current?.setHover(null);
    overlay.current?.setCursorPreview(null);
  };

  // Wheel: frame-rate-independent cursor-centred zoom; WebGL2 + Overlay render in lockstep
  // inside ONE unified rAF with 0 React re-renders and destination-targeted tile loading.
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const sNow = getState();
      const infoNow = sNow.info;
      if (!infoNow) return;
      if (e.altKey) {
        const vt = resolveViewerTool(sNow);
        const dir = e.deltaY < 0 ? 1 : -1;
        if (vt === 'brush') {
          const next = Math.min(120, Math.max(2, Math.round(sNow.brushRadius + dir * Math.max(2, sNow.brushRadius * 0.15))));
          setState({ brushRadius: next });
          return;
        }
        if (vt === 'wand') {
          const curR = getToolSettings().wandRadiusPx;
          const next = Math.min(320, Math.max(16, Math.round(curR + dir * 12)));
          setToolSettings({ wandRadiusPx: next });
          return;
        }
      }
      const r = host.getBoundingClientRect();
      const sx = e.clientX - r.left;
      const sy = e.clientY - r.top;
      const unit = e.deltaMode === 1 ? 32 : e.deltaMode === 2 ? 400 : 1;
      const dy = e.deltaY * unit;
      if (dy === 0) return;
      const smooth = e.deltaMode !== 0 || (Math.abs(dy) >= 40 && !e.ctrlKey);
      const factor = Math.exp(dy * (e.ctrlKey ? 0.01 : smooth ? 0.0036 : 0.0024));
      const maxDs = maxDownsample(infoNow.width, infoNow.height, vp.current);

      if (!smooth) {
        if (anim.current) {
          cancelAnimationFrame(anim.current.raf);
          anim.current = null;
        }
        const baseCam = directCam.current ?? cam.current;
        const nextCam = clampCamera(
          zoomAt(baseCam, vp.current, sx, sy, Math.min(Math.max(baseCam.ds * factor, MIN_DS), maxDs)),
          infoNow.width,
          infoNow.height,
          vp.current,
        );
        directCam.current = nextCam;
        glCanvas.current?.setInteraction('zoom', nextCam);
        overlay.current?.setInteracting(true);
        if (!panRaf.current) panRaf.current = requestAnimationFrame(flushPanFrame);
        scheduleSettle(90);
        return;
      }

      const now = performance.now();
      const baseDs = anim.current ? anim.current.targetDs : cam.current.ds;
      const targetDs = Math.min(Math.max(baseDs * factor, MIN_DS), maxDs);
      const [imgX, imgY] = screenToImage(cam.current, vp.current, sx, sy);
      const targetCam = clampCamera(
        {
          ds: targetDs,
          cx: imgX - (sx - vp.current.width / 2) * targetDs,
          cy: imgY - (sy - vp.current.height / 2) * targetDs,
        },
        infoNow.width,
        infoNow.height,
        vp.current,
      );

      window.clearTimeout(settleTimer.current);
      settleTimer.current = 0;
      glCanvas.current?.setInteraction('zoom', targetCam);
      overlay.current?.setInteracting(true);

      if (anim.current) {
        // Update target in-place without cancelling/restarting rAF (zero stutter during rapid scroll).
        anim.current.targetDs = targetDs;
        anim.current.ax = sx;
        anim.current.ay = sy;
        anim.current.imgX = imgX;
        anim.current.imgY = imgY;
        anim.current.lastEventNow = now;
        return;
      }

      const state = { raf: 0, targetDs, ax: sx, ay: sy, imgX, imgY, lastNow: now, lastEventNow: now };
      anim.current = state;
      const step = (frameNow: number) => {
        if (anim.current !== state) return;
        const dt = Math.min(0.05, Math.max(1 / 240, (frameNow - state.lastNow) / 1000));
        state.lastNow = frameNow;
        const cur = cam.current.ds;
        // Frame-rate-independent critically-fast exponential ease (settles 99.5% in ~180 ms at any Hz).
        const alpha = 1 - Math.exp(-24 * dt);
        const nextDs = Math.exp(Math.log(cur) + (Math.log(state.targetDs) - Math.log(cur)) * alpha);
        const done = Math.abs(Math.log(nextDs / state.targetDs)) < 0.005;
        const appliedDs = done ? state.targetDs : nextDs;
        applyCamera(
          {
            ds: appliedDs,
            cx: state.imgX - (state.ax - vp.current.width / 2) * appliedDs,
            cy: state.imgY - (state.ay - vp.current.height / 2) * appliedDs,
          },
          { interactive: true, sync: true },
        );
        if (done || Math.abs(cam.current.ds - appliedDs) > 1e-6) {
          anim.current = null;
          const idleElapsed = performance.now() - state.lastEventNow;
          if (idleElapsed >= 65) endInteraction();
          else scheduleSettle(Math.max(25, 70 - idleElapsed));
          return;
        }
        state.raf = requestAnimationFrame(step);
      };
      state.raf = requestAnimationFrame(step);
    };
    host.addEventListener('wheel', onWheel, { passive: false });
    return () => host.removeEventListener('wheel', onWheel);
  }, [applyCamera, endInteraction, flushPanFrame, scheduleSettle]);

  const cursorClass = spacePanning
    ? 'cur-move'
    : hoveringHandle
      ? 'cur-select'
      : tool === 'move'
        ? 'cur-move'
        : tool === 'select'
          ? 'cur-select'
          : tool === 'brush'
            ? 'cur-brush'
            : 'cur-draw';

  return (
    <div className="viewer">
      <div
        ref={hostRef}
        className={`viewer-host ${cursorClass}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onPointerLeave={onPointerLeave}
        onDoubleClick={onDoubleClick}
        onContextMenu={(e) => e.preventDefault()}
        role="application"
        aria-label="Slide viewer"
      >
        <canvas ref={glRef} className="viewer-gl" />
        <canvas ref={ovRef} className="viewer-overlay" style={{ opacity: overlayOpacity }} />
        {info && renderOverlay?.({ camera: cam.current, viewport: vp.current, subscribeCamera })}
      </div>
      {pending > 0 && <div className="viewer-progress" aria-hidden="true" />}
      {info && <ViewerHud />}
      {info && showOverview && (
        <Minimap
          slideIndex={slideIndex}
          z={z}
          t={t}
          imageWidth={info.width}
          imageHeight={info.height}
          camera={cam.current}
          viewport={vp.current}
          subscribeCamera={subscribeCamera}
          onCenter={(x, y) => {
            resetIdle();
            applyCamera({ ...cam.current, cx: x, cy: y });
          }}
        />
      )}
      {glError && <div className="viewer-error">{glError}</div>}
      {!info && infoLoading && <div className="viewer-loading" aria-label="Loading slide" />}
      {!info && !infoLoading && <div className="viewer-placeholder">Drag &amp; drop an image file or project folder</div>}
    </div>
  );
}
