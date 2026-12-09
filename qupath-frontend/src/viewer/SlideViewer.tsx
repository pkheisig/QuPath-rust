import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { api, fetchBinary } from '../api/client';
import type { BBox, Point, SlideInfo } from '../api/types';
import { hitTest, loadAnnotations, mutateAnnotations, notifyFirstViewportPainted, registerViewer, reportError } from '../state/actions';
import { activeTool, getState, setView, useStore } from '../state/store';
import { OverlayLayer, type Draft } from './OverlayLayer';
import { WebGLSlideCanvas } from './WebGLSlideCanvas';
import { type Camera, MIN_DS, type Viewport, clampCamera, fitCamera, maxDownsample, screenToImage, zoomAt } from './camera';
import { annotationAt, brushOutline, ellipsePolygon, rectPolygon } from './geometry';
import { decodeRaw } from './rawFormat';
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
  mode: 'pan' | 'shape' | 'brush' | 'none';
  startImg: Point;
}

const CLICK_SLOP = 4;

function channelList(info: SlideInfo): number[] {
  return info.is_rgb ? [] : info.channels.map((c) => c.index);
}

export function SlideViewer() {
  const hostRef = useRef<HTMLDivElement>(null);
  const glRef = useRef<HTMLCanvasElement>(null);
  const ovRef = useRef<HTMLCanvasElement>(null);
  const glCanvas = useRef<WebGLSlideCanvas | null>(null);
  const overlay = useRef<OverlayLayer | null>(null);
  const cam = useRef<Camera>({ cx: 0, cy: 0, ds: 1 });
  const vp = useRef<Viewport>({ width: 1, height: 1 });
  const drag = useRef<DragState | null>(null);
  const draft = useRef<Draft | null>(null);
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
  const hit = useStore((s) => s.hit);
  const tool = useStore(activeTool);
  const showOverview = useStore((s) => s.viewerOptions.overview);
  const overlayOpacity = useStore((s) => s.overlayOpacity);
  const infoLoading = useStore((s) => s.infoLoading);
  const viewportLoading = useStore((s) => s.viewportLoading);
  const bcOpen = useStore((s) => s.windows.bc);
  const slideKey = info ? `${projectPath}:${info.index}:${info.id}:${z}:${t}` : '';

  // ------------------------------------------------------------ camera plumbing

  const annBucket = useRef(1);
  const annTimer = useRef(0);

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

  const maybeRefreshAnnotations = useCallback((ds: number, immediate = false) => {
    const bucket = 2 ** Math.floor(Math.log2(Math.max(1, ds)));
    if (bucket !== annBucket.current) {
      annBucket.current = bucket;
      window.clearTimeout(annTimer.current);
      if (immediate) {
        void loadAnnotations(bucket);
      } else {
        annTimer.current = window.setTimeout(() => void loadAnnotations(bucket), 180);
      }
    }
  }, []);

  const endInteraction = useCallback(() => {
    window.clearTimeout(settleTimer.current);
    settleTimer.current = 0;
    glCanvas.current?.setInteraction('idle');
    overlay.current?.setInteracting(false);
    lastDsReport.current = performance.now();
    setView({ ds: cam.current.ds });
    maybeRefreshAnnotations(cam.current.ds, true);
  }, [maybeRefreshAnnotations]);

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
      if (!interactive) {
        maybeRefreshAnnotations(c.ds, opts?.immediateAnn ?? false);
      }
    },
    [notifyCamListeners, maybeRefreshAnnotations],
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
      window.clearTimeout(annTimer.current);
      window.clearTimeout(cursorTimer.current);
      cursorTimer.current = 0;
      pendingCursor.current = null;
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
      annBucket.current = 2 ** Math.floor(Math.log2(Math.max(1, fc.ds)));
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
    overlay.current?.setAnnotations(annotations, hiddenAnnotations, selectedAnnotation);
  }, [annotations, hiddenAnnotations, selectedAnnotation]);

  useEffect(() => {
    overlay.current?.setHit(hit);
  }, [hit]);

  // Leaving a drawing tool discards its unfinished shape (points/polygon commit first).
  const commitRef = useRef<() => void>(() => {});
  useEffect(() => {
    return () => commitRef.current();
  }, [tool]);

  // ------------------------------------------------------------ drafting

  const setDraft = (d: Draft | null) => {
    draft.current = d;
    overlay.current?.setDraft(d);
  };

  const commitDraft = useCallback(() => {
    const d = draft.current;
    if (!d) return;
    setDraft(null);
    const s = getState();
    const base = { z: s.z, t: s.t };
    const cls = s.drawClass;
    switch (d.kind) {
      case 'polygon':
        if (d.points.length >= 3) {
          void mutateAnnotations({ action: 'add', roi_type: 'polygon', rings: [d.points], class_name: cls, ...base });
        }
        break;
      case 'rectangle':
        void mutateAnnotations({ action: 'add', roi_type: 'rectangle', rings: [rectPolygon(d.a, d.b)], class_name: cls, ...base });
        break;
      case 'ellipse':
        void mutateAnnotations({ action: 'add', roi_type: 'ellipse', rings: [ellipsePolygon(d.a, d.b)], class_name: cls, ...base });
        break;
      case 'line':
        void mutateAnnotations({ action: 'add', roi_type: 'line', rings: [[d.a, d.b]], class_name: cls, ...base });
        break;
      case 'points':
        if (d.points.length > 0) {
          void mutateAnnotations({ action: 'add', roi_type: 'points', rings: [d.points], class_name: cls, ...base });
        }
        break;
      case 'brush': {
        const ring = brushOutline(d.path, d.radius);
        if (ring.length < 3) break;
        const brush = { brush_path: d.path, brush_radius_px: d.radius };
        if (d.subtract) {
          void mutateAnnotations({ action: 'subtract_artefact', roi_type: 'brush', rings: [ring], ...brush, ...base });
        } else {
          void mutateAnnotations({ action: 'add', roi_type: 'brush', rings: [ring], class_name: cls, ...brush, ...base });
        }
        break;
      }
    }
  }, []);

  useEffect(() => {
    commitRef.current = () => {
      const d = draft.current;
      if (d && (d.kind === 'polygon' || d.kind === 'points')) commitDraft();
      else setDraft(null);
    };
  }, [commitDraft]);

  // Enter commits, Escape cancels.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!draft.current) return;
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        setDraft(null);
      } else if (e.key === 'Enter') {
        e.preventDefault();
        commitDraft();
      }
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [commitDraft]);

  // ------------------------------------------------------------ pointer

  const local = (e: { clientX: number; clientY: number }): [number, number] => {
    const r = hostRef.current!.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!getState().info) return;
    if (e.button !== 0 && e.button !== 1) return;
    const wasInteracting = !!anim.current || !!panRaf.current || !!settleTimer.current;
    stopAnim();
    window.clearTimeout(cursorTimer.current);
    cursorTimer.current = 0;
    pendingCursor.current = null;
    const [sx, sy] = local(e);
    const img = screenToImage(cam.current, vp.current, sx, sy);
    const s = getState();
    let mode: DragState['mode'] = 'pan';
    if (e.button === 0) {
      const at = activeTool(s);
      switch (at) {
        case 'rectangle':
        case 'ellipse':
        case 'line':
          mode = 'shape';
          setDraft({ kind: at, a: img, b: img });
          break;
        case 'brush': {
          mode = 'brush';
          const radius = s.brushRadius * cam.current.ds;
          const subtract = e.altKey ? s.brushMode !== 'subtract_artefact' : s.brushMode === 'subtract_artefact';
          setDraft({ kind: 'brush', path: [img], radius, subtract });
          break;
        }
        case 'polygon':
        case 'points':
          mode = 'none';
          break;
        default:
          mode = 'pan';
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
    drag.current = { pointerId: e.pointerId, button: e.button, startX: sx, startY: sy, lastX: sx, lastY: sy, moved: false, mode, startImg: img };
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
    if (activeTool(s) === 'move' || activeTool(s) === 'select') {
      const tol = 5 * cam.current.ds;
      const a = s.overlays.annotations ? annotationAt(s.annotations, new Set(s.hiddenAnnotations), img[0], img[1], tol) : null;
      overlay.current?.setHover(a ? String(a.id) : null);
    }
  }, []);

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const [sx, sy] = local(e);
    const d = drag.current;
    if (d && d.pointerId === e.pointerId) {
      if (Math.hypot(sx - d.startX, sy - d.startY) > CLICK_SLOP) d.moved = true;
      if (d.mode === 'pan') {
        const dx = sx - d.lastX;
        const dy = sy - d.lastY;
        panDelta.current[0] += dx;
        panDelta.current[1] += dy;
        if (!panRaf.current) panRaf.current = requestAnimationFrame(flushPanFrame);
      } else {
        const img = screenToImage(cam.current, vp.current, sx, sy);
        if (d.mode === 'shape' && draft.current && 'a' in draft.current) {
          setDraft({ ...draft.current, b: img });
        } else if (d.mode === 'brush' && draft.current?.kind === 'brush') {
          const path = draft.current.path;
          const last = path[path.length - 1];
          if (Math.hypot(img[0] - last[0], img[1] - last[1]) > draft.current.radius * 0.25) {
            setDraft({ ...draft.current, path: [...path, img] });
          }
        }
      }
      d.lastX = sx;
      d.lastY = sy;
      return;
    }
    if (anim.current) return;
    const img = screenToImage(cam.current, vp.current, sx, sy);
    if (draft.current?.kind === 'polygon') setDraft({ ...draft.current, cursor: img });
    const elapsed = performance.now() - lastCursorReport.current;
    if (elapsed >= 50) {
      window.clearTimeout(cursorTimer.current);
      cursorTimer.current = 0;
      pendingCursor.current = null;
      reportCursor(img);
    } else {
      pendingCursor.current = img;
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
    const img = screenToImage(cam.current, vp.current, sx, sy);
    const s = getState();
    if (d.button !== 0) return;
    if (d.mode === 'pan' && !d.moved && (activeTool(s) === 'select' || activeTool(s) === 'move')) {
      const tol = 5 * cam.current.ds;
      const a = s.overlays.annotations ? annotationAt(s.annotations, new Set(s.hiddenAnnotations), img[0], img[1], tol) : null;
      void hitTest(img[0], img[1], a ? String(a.id) : null);
      return;
    }
    if (d.mode === 'shape') {
      if (d.moved) commitDraft();
      else setDraft(null);
      return;
    }
    if (d.mode === 'brush') {
      commitDraft();
      return;
    }
    if (d.mode === 'none' && !d.moved) {
      if (activeTool(s) === 'polygon') {
        const cur = draft.current?.kind === 'polygon' ? draft.current : { kind: 'polygon' as const, points: [] as Point[], cursor: null };
        if (cur.points.length >= 3) {
          const [fx, fy] = cur.points[0];
          const fs = [(fx - cam.current.cx) / cam.current.ds + vp.current.width / 2, (fy - cam.current.cy) / cam.current.ds + vp.current.height / 2];
          if (Math.hypot(fs[0] - sx, fs[1] - sy) < 9) {
            commitDraft();
            return;
          }
        }
        setDraft({ kind: 'polygon', points: [...cur.points, img], cursor: img });
      } else if (activeTool(s) === 'points') {
        const cur = draft.current?.kind === 'points' ? draft.current.points : [];
        setDraft({ kind: 'points', points: [...cur, img] });
      }
    }
  };

  const onDoubleClick = () => {
    if (draft.current?.kind === 'polygon') {
      // The double-click's second click added a duplicate vertex.
      const pts = draft.current.points.slice(0, -1);
      draft.current = { ...draft.current, points: pts };
      commitDraft();
    } else if (draft.current?.kind === 'points') {
      commitDraft();
    }
  };

  const onPointerLeave = () => {
    window.clearTimeout(cursorTimer.current);
    cursorTimer.current = 0;
    pendingCursor.current = null;
    setView({ cursor: null });
    overlay.current?.setHover(null);
  };

  // Wheel: frame-rate-independent cursor-centred zoom; WebGL2 + Overlay render in lockstep
  // inside ONE unified rAF with 0 React re-renders and destination-targeted tile loading.
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const infoNow = getState().info;
      if (!infoNow) return;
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

  const cursorClass =
    tool === 'move' ? 'cur-move' : tool === 'select' ? 'cur-select' : tool === 'brush' ? 'cur-brush' : 'cur-draw';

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
