import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { api, fetchBinary } from '../api/client';
import type { BBox, Point, SlideInfo } from '../api/types';
import { hitTest, loadAnnotations, mutateAnnotations, notifyFirstViewportPainted, registerViewer, reportError } from '../state/actions';
import { activeTool, getState, setView, useStore } from '../state/store';
import { OverlayLayer, type Draft } from './OverlayLayer';
import { WebGLSlideCanvas } from './WebGLSlideCanvas';
import { type Camera, type Viewport, clampCamera, fitCamera, screenToImage, zoomAt } from './camera';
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
  const anim = useRef<{ raf: number; targetDs: number; ax: number; ay: number } | null>(null);
  const fittedFor = useRef<string>('');
  const [glError, setGlError] = useState<string | null>(null);
  const [camTick, setCamTick] = useState(0);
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
  const annotations = useStore((s) => s.annotations);
  const hiddenAnnotations = useStore((s) => s.hiddenAnnotations);
  const selectedAnnotation = useStore((s) => s.selectedAnnotation);
  const hit = useStore((s) => s.hit);
  const tool = useStore(activeTool);
  const showOverview = useStore((s) => s.viewerOptions.overview);
  const overlayOpacity = useStore((s) => s.overlayOpacity);
  const infoLoading = useStore((s) => s.infoLoading);
  const viewportLoading = useStore((s) => s.viewportLoading);
  const slideKey = info ? `${projectPath}:${info.index}:${info.id}:${z}:${t}` : '';

  // ------------------------------------------------------------ camera plumbing

  const annBucket = useRef(1);
  const annTimer = useRef(0);

  const applyCamera = useCallback((next: Camera) => {
    const i = getState().info;
    const c = i ? clampCamera(next, i.width, i.height, vp.current) : next;
    cam.current = c;
    glCanvas.current?.setCamera(c);
    overlay.current?.setCamera(c);
    setView({ ds: c.ds });
    setCamTick((n) => (n + 1) & 0xffff);
    const bucket = 2 ** Math.floor(Math.log2(Math.max(1, c.ds)));
    if (bucket !== annBucket.current) {
      annBucket.current = bucket;
      window.clearTimeout(annTimer.current);
      annTimer.current = window.setTimeout(() => void loadAnnotations(bucket), 260);
    }
  }, []);

  const stopAnim = () => {
    if (anim.current) cancelAnimationFrame(anim.current.raf);
    anim.current = null;
  };

  const fit = useCallback(() => {
    const i = getState().info;
    if (!i) return;
    stopAnim();
    applyCamera(fitCamera(i.width, i.height, vp.current));
  }, [applyCamera]);

  const showBBox = useCallback(
    (b: BBox) => {
      stopAnim();
      const w = Math.max(b[2] - b[0], 1);
      const h = Math.max(b[3] - b[1], 1);
      const ds = Math.max(w / (vp.current.width * 0.7), h / (vp.current.height * 0.7), 0.25);
      applyCamera({ cx: (b[0] + b[2]) / 2, cy: (b[1] + b[3]) / 2, ds });
    },
    [applyCamera],
  );

  useEffect(() => {
    registerViewer({
      fit,
      oneToOne: () => {
        stopAnim();
        applyCamera({ ...cam.current, ds: 1 });
      },
      showBBox,
      centerOn: (x, y) => applyCamera({ ...cam.current, cx: x, cy: y }),
      setDownsample: (ds) => {
        stopAnim();
        applyCamera({ ...cam.current, ds });
      },
    });
    return () => registerViewer(null);
  }, [fit, showBBox, applyCamera]);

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
      glCanvas.current?.destroy();
      overlay.current?.destroy();
      glCanvas.current = null;
      overlay.current = null;
    };
  }, [applyCamera]);

  useEffect(() => setView({ pending }), [pending]);

  // Slide / plane source: run in useLayoutEffect and flush viewport-rgba synchronously so
  // the first slide pixels request launches < 1 ms after `info` arrives (zero rAF wait).
  useLayoutEffect(() => {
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
          channels: p.display.channels,
          gamma: p.display.gamma,
          invert: p.display.invert,
          grayscale: p.display.grayscale,
        }),
    });
    const fitKey = `${projectPath}:${curInfo.id}:${curInfo.index}`;
    if (fittedFor.current !== fitKey && vp.current.width > 1) {
      fittedFor.current = fitKey;
      annBucket.current = 1;
      applyCamera(fitCamera(curInfo.width, curInfo.height, vp.current));
    }
    const st = getState();
    gl?.setDisplay({ channels: st.channels, gamma: st.gamma, invert: st.invert, grayscale: st.grayscale });
    gl?.flushViewportNow();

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
  }, [slideKey, projectPath, z, t, applyCamera]);

  // Display uniforms — GPU only, no network, no re-upload.
  useEffect(() => {
    glCanvas.current?.setDisplay({ channels, gamma, invert, grayscale });
  }, [channels, gamma, invert, grayscale]);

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
    if (classifyResult) overlay.current?.refreshObjects();
  }, [classifyResult]);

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
    stopAnim();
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
    drag.current = { pointerId: e.pointerId, button: e.button, startX: sx, startY: sy, lastX: sx, lastY: sy, moved: false, mode, startImg: img };
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const [sx, sy] = local(e);
    const img = screenToImage(cam.current, vp.current, sx, sy);
    const i = getState().info;
    if (i) setView({ cursor: img[0] >= 0 && img[1] >= 0 && img[0] <= i.width && img[1] <= i.height ? img : null });
    const d = drag.current;
    if (d && d.pointerId === e.pointerId) {
      if (Math.hypot(sx - d.startX, sy - d.startY) > CLICK_SLOP) d.moved = true;
      if (d.mode === 'pan') {
        const dx = sx - d.lastX;
        const dy = sy - d.lastY;
        applyCamera({ ...cam.current, cx: cam.current.cx - dx * cam.current.ds, cy: cam.current.cy - dy * cam.current.ds });
      } else if (d.mode === 'shape' && draft.current && 'a' in draft.current) {
        setDraft({ ...draft.current, b: img });
      } else if (d.mode === 'brush' && draft.current?.kind === 'brush') {
        const path = draft.current.path;
        const last = path[path.length - 1];
        if (Math.hypot(img[0] - last[0], img[1] - last[1]) > draft.current.radius * 0.25) {
          setDraft({ ...draft.current, path: [...path, img] });
        }
      }
      d.lastX = sx;
      d.lastY = sy;
      return;
    }
    const s = getState();
    if (draft.current?.kind === 'polygon') setDraft({ ...draft.current, cursor: img });
    if (activeTool(s) === 'move' || activeTool(s) === 'select') {
      const tol = 5 * cam.current.ds;
      const a = s.overlays.annotations ? annotationAt(s.annotations, new Set(s.hiddenAnnotations), img[0], img[1], tol) : null;
      overlay.current?.setHover(a ? String(a.id) : null);
    }
  };

  const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d || d.pointerId !== e.pointerId) return;
    drag.current = null;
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
    setView({ cursor: null });
    overlay.current?.setHover(null);
  };

  // Wheel: cursor-centred zoom; discrete wheels animate, trackpads track directly.
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (!getState().info) return;
      const r = host.getBoundingClientRect();
      const sx = e.clientX - r.left;
      const sy = e.clientY - r.top;
      const unit = e.deltaMode === 1 ? 32 : e.deltaMode === 2 ? 400 : 1;
      const dy = e.deltaY * unit;
      const smooth = e.deltaMode !== 0 || (Math.abs(dy) >= 50 && !e.ctrlKey);
      const factor = Math.exp(dy * (e.ctrlKey ? 0.01 : smooth ? 0.0036 : 0.0024));
      if (!smooth) {
        stopAnim();
        applyCamera(zoomAt(cam.current, vp.current, sx, sy, cam.current.ds * factor));
        return;
      }
      const base = anim.current ? anim.current.targetDs : cam.current.ds;
      const targetDs = base * factor;
      if (anim.current) cancelAnimationFrame(anim.current.raf);
      const state = { raf: 0, targetDs, ax: sx, ay: sy };
      anim.current = state;
      const step = () => {
        if (anim.current !== state) return;
        const cur = cam.current.ds;
        const nextDs = Math.exp(Math.log(cur) + (Math.log(state.targetDs) - Math.log(cur)) * 0.32);
        const done = Math.abs(Math.log(nextDs / state.targetDs)) < 0.004;
        applyCamera(zoomAt(cam.current, vp.current, state.ax, state.ay, done ? state.targetDs : nextDs));
        if (done || Math.abs(cam.current.ds - (done ? state.targetDs : nextDs)) > 1e-9) {
          anim.current = null;
          return;
        }
        state.raf = requestAnimationFrame(step);
      };
      state.raf = requestAnimationFrame(step);
    };
    host.addEventListener('wheel', onWheel, { passive: false });
    return () => host.removeEventListener('wheel', onWheel);
  }, [applyCamera]);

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
          tick={camTick}
          onCenter={(x, y) => {
            stopAnim();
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
