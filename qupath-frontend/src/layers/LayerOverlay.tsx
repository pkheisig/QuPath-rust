import { useCallback, useEffect, useRef } from 'react';
import { ApiError } from '../api/client';
import { EMPTY, getState, useStore } from '../state/store';
import { type Camera, type ImageRect, type Viewport, imageToScreen, visibleRect } from '../viewer/camera';
import { fetchConnections, fetchRawPixels } from './api';
import {
  chooseRawViewportRequest,
  classifyPixelsToRgba,
  extractChannelPlanes,
  gaussianBlur2D,
  isRawBufferCovering,
  sortedUniqueChannels,
} from './pixelMath';
import {
  getLayersState,
  setConnectionsRuntimeStatus,
  setPixelRuntimeStatus,
  syncLayersWithAppState,
  useLayersStore,
} from './store';
import type { LayerOverlayProps } from './types';

interface CachedPixelBuffer {
  planeKey: string;
  channelsSig: string;
  rect: ImageRect;
  effDs: number;
  width: number;
  height: number;
  source: 'viewport' | 'overview';
  rawPlanes: Map<number, Float32Array>;
  smoothSigma: number;
  smoothPlanes: Map<number, Float32Array>;
  offscreen: HTMLCanvasElement;
}

interface CachedConnectionsBuffer {
  planeKey: string;
  querySig: string;
  rect: ImageRect;
  truncatedObjects: boolean;
  segments: Float32Array;
}

const PIXEL_MAX_DIM = 512;
const SETTLE_DELAY_MS = 150;

function formatErr(e: unknown): string {
  if (e instanceof ApiError) return e.message;
  if (e instanceof Error) return e.message;
  return String(e);
}

function clampRectToImage(r: ImageRect, imgW: number, imgH: number): ImageRect | null {
  const minX = Math.max(0, r.minX);
  const minY = Math.max(0, r.minY);
  const maxX = Math.min(imgW, r.maxX);
  const maxY = Math.min(imgH, r.maxY);
  if (maxX <= minX || maxY <= minY) return null;
  return { minX, minY, maxX, maxY };
}

function isConnRectCovered(cached: ImageRect, view: ImageRect, camDs: number): boolean {
  const tol = Math.max(2, camDs * 2);
  return (
    cached.minX <= view.minX + tol &&
    cached.maxX >= view.maxX - tol &&
    cached.minY <= view.minY + tol &&
    cached.maxY >= view.maxY - tol
  );
}

export function LayerOverlay({ camera, viewport, subscribeCamera }: LayerOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const camRef = useRef<Camera>(camera);
  const vpRef = useRef<Viewport>(viewport);

  const pixelCacheRef = useRef<CachedPixelBuffer | null>(null);
  const pixelCtrlRef = useRef<AbortController | null>(null);
  const pixelTimerRef = useRef(0);

  const connCacheRef = useRef<CachedConnectionsBuffer | null>(null);
  const connCtrlRef = useRef<AbortController | null>(null);
  const connTimerRef = useRef(0);

  const info = useStore((s) => s.info);
  const projectPath = useStore((s) => s.project?.path ?? '');
  const z = useStore((s) => s.z);
  const t = useStore((s) => s.t);
  const viewportLoading = useStore((s) => s.viewportLoading);
  const overlayOpacity = useStore((s) => s.overlayOpacity);
  const showPixelOverlay = useStore((s) => s.overlays.pixelClassification);
  const showConnOverlay = useStore((s) => s.overlays.connections);
  const hiddenClasses = useStore((s) => s.hiddenClasses ?? EMPTY);
  const objectsRev = useStore((s) => s.objectsRev);
  const classifyResult = useStore((s) => s.classifyResult);

  const pixelEnabled = useLayersStore((s) => s.pixel.enabled);
  const pixelConfig = useLayersStore((s) => s.pixel.config);
  const connEnabled = useLayersStore((s) => s.connections.enabled);
  const connConfig = useLayersStore((s) => s.connections.config);
  const connRequestRev = useLayersStore((s) => s.connections.requestRev);

  const planeKey = info ? `${projectPath}:${info.index}:${info.id}:${z}:${t}` : '';
  const planeKeyRef = useRef(planeKey);
  planeKeyRef.current = planeKey;

  const pixelActive = !!info && !viewportLoading && pixelEnabled && showPixelOverlay;
  const connActive = !!info && !viewportLoading && connEnabled && showConnOverlay;

  const channelsNeeded = sortedUniqueChannels(pixelConfig.rules);
  const channelsSig = channelsNeeded.join(',');

  // Synchronize canvas backing store + draw cached derived layers at 60-120 fps (0 React commits).
  const render = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const vp = vpRef.current;
    const cam = camRef.current;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(1, Math.round(vp.width * dpr));
    const ch = Math.max(1, Math.round(vp.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, vp.width, vp.height);

    const st = getState();
    const ls = getLayersState();
    const curPlane = planeKeyRef.current;
    if (!curPlane || !st.info || st.viewportLoading) return;

    // 1. Pixel classification derived preview
    const px = pixelCacheRef.current;
    if (px && px.planeKey === curPlane && ls.pixel.enabled && st.overlays.pixelClassification) {
      const [sx0, sy0] = imageToScreen(cam, vp, px.rect.minX, px.rect.minY);
      const [sx1, sy1] = imageToScreen(cam, vp, px.rect.maxX, px.rect.maxY);
      const dw = sx1 - sx0;
      const dh = sy1 - sy0;
      if (dw > 0 && dh > 0) {
        ctx.save();
        ctx.globalAlpha = Math.max(0, Math.min(1, ls.pixel.config.opacity));
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(px.offscreen, sx0, sy0, dw, dh);
        ctx.restore();
      }
    }

    // 2. Object nearest-neighbour connections derived overlay
    const cn = connCacheRef.current;
    if (cn && cn.planeKey === curPlane && ls.connections.enabled && st.overlays.connections && cn.segments.length >= 4) {
      ctx.save();
      ctx.strokeStyle = ls.connections.config.color;
      ctx.lineWidth = Math.max(0.5, Math.min(5, ls.connections.config.lineWidth));
      ctx.lineCap = 'round';
      ctx.beginPath();
      const segs = cn.segments;
      for (let i = 0; i + 3 < segs.length; i += 4) {
        const [x1, y1] = imageToScreen(cam, vp, segs[i], segs[i + 1]);
        const [x2, y2] = imageToScreen(cam, vp, segs[i + 2], segs[i + 3]);
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();
      ctx.restore();
    }
  }, []);

  // Re-run pixel threshold classification on already-cached raw planes (0 network).
  const reclassifyCachedPixels = useCallback(
    (cache: CachedPixelBuffer) => {
      const cfg = getLayersState().pixel.config;
      if (cache.smoothSigma !== cfg.sigma) {
        const nextSmooth = new Map<number, Float32Array>();
        for (const [ch, plane] of cache.rawPlanes) {
          nextSmooth.set(ch, gaussianBlur2D(plane, cache.width, cache.height, cfg.sigma));
        }
        cache.smoothPlanes = nextSmooth;
        cache.smoothSigma = cfg.sigma;
      }
      const res = classifyPixelsToRgba(cache.smoothPlanes, cache.width, cache.height, cfg);
      const offCtx = cache.offscreen.getContext('2d');
      if (offCtx) {
        const imgData = offCtx.createImageData(cache.width, cache.height);
        imgData.data.set(res.rgba);
        offCtx.putImageData(imgData, 0, 0);
      }
      setPixelRuntimeStatus(cache.planeKey, {
        loading: false,
        error: null,
        stats: {
          matchedPixels: res.matchedPixels,
          belowPixels: res.belowPixels,
          totalPixels: res.totalPixels,
          sampleWidth: cache.width,
          sampleHeight: cache.height,
          effectiveDownsample: cache.effDs,
          source: cache.source,
        },
      });
      render();
    },
    [render],
  );

  // Fetch raw pixel planes for the current visible viewport (if needed).
  const ensurePixelBuffer = useCallback(
    (force = false) => {
      const st = getState();
      const ls = getLayersState();
      const curInfo = st.info;
      const curPlane = planeKeyRef.current;
      if (!curInfo || !curPlane || st.viewportLoading || !ls.pixel.enabled || !st.overlays.pixelClassification) {
        return;
      }
      const vp = vpRef.current;
      const cam = camRef.current;
      if (vp.width <= 1 || vp.height <= 1) return;

      const reqChannels = sortedUniqueChannels(ls.pixel.config.rules);
      const reqSig = reqChannels.join(',');
      if (reqChannels.length === 0) return;

      const existing = pixelCacheRef.current;
      if (
        !force &&
        existing &&
        existing.planeKey === curPlane &&
        existing.channelsSig === reqSig &&
        isRawBufferCovering(existing, cam, vp, curInfo.width, curInfo.height, PIXEL_MAX_DIM)
      ) {
        reclassifyCachedPixels(existing);
        return;
      }

      const plan = chooseRawViewportRequest(cam, vp, curInfo, PIXEL_MAX_DIM);
      if (!plan) return;

      pixelCtrlRef.current?.abort();
      const ctrl = new AbortController();
      pixelCtrlRef.current = ctrl;
      setPixelRuntimeStatus(curPlane, { loading: true, error: null });

      fetchRawPixels(curInfo.index, st.z, st.t, reqChannels, plan, ctrl.signal)
        .then((raw) => {
          if (ctrl.signal.aborted || planeKeyRef.current !== curPlane) return;
          const latestLs = getLayersState();
          if (!latestLs.pixel.enabled || !getState().overlays.pixelClassification) return;
          const rawPlanes = extractChannelPlanes(raw, reqChannels);
          const offscreen = document.createElement('canvas');
          offscreen.width = raw.width;
          offscreen.height = raw.height;
          const smoothPlanes = new Map<number, Float32Array>();
          const sigma = latestLs.pixel.config.sigma;
          for (const [ch, plane] of rawPlanes) {
            smoothPlanes.set(ch, gaussianBlur2D(plane, raw.width, raw.height, sigma));
          }
          const cache: CachedPixelBuffer = {
            planeKey: curPlane,
            channelsSig: reqSig,
            rect: plan.rect,
            effDs: plan.effDs,
            width: raw.width,
            height: raw.height,
            source: plan.kind,
            rawPlanes,
            smoothSigma: sigma,
            smoothPlanes,
            offscreen,
          };
          pixelCacheRef.current = cache;
          reclassifyCachedPixels(cache);
        })
        .catch((e: unknown) => {
          if (ctrl.signal.aborted || planeKeyRef.current !== curPlane) return;
          setPixelRuntimeStatus(curPlane, { loading: false, error: formatErr(e) });
        });
    },
    [reclassifyCachedPixels],
  );

  // Fetch computed nearest-neighbour connections for the current viewport.
  const ensureConnections = useCallback(
    (force = false) => {
      const st = getState();
      const ls = getLayersState();
      const curInfo = st.info;
      const curPlane = planeKeyRef.current;
      if (!curInfo || !curPlane || st.viewportLoading || !ls.connections.enabled || !st.overlays.connections) {
        return;
      }
      const vp = vpRef.current;
      const cam = camRef.current;
      if (vp.width <= 1 || vp.height <= 1) return;

      const view = clampRectToImage(visibleRect(cam, vp), curInfo.width, curInfo.height);
      if (!view) {
        connCacheRef.current = null;
        render();
        return;
      }

      const cfg = ls.connections.config;
      if (!Number.isFinite(cfg.maxDistance) || cfg.maxDistance <= 0) return;

      const calibrated = !!(
        curInfo.pixel_width_um &&
        curInfo.pixel_width_um > 0 &&
        curInfo.pixel_height_um &&
        curInfo.pixel_height_um > 0
      );
      const unit: 'um' | 'px' = calibrated ? 'um' : 'px';
      const hiddenSorted = [...st.hiddenClasses].sort().join('|');
      const querySig = `${cfg.method}:${cfg.k}:${cfg.maxDistance}:${unit}:${cfg.classMode}:${hiddenSorted}:${st.objectsRev}:${st.classifyResult ? st.classifyResult.classified_count : 0}`;

      const existing = connCacheRef.current;
      if (
        !force &&
        existing &&
        !existing.truncatedObjects &&
        existing.planeKey === curPlane &&
        existing.querySig === querySig &&
        isConnRectCovered(existing.rect, view, cam.ds)
      ) {
        render();
        return;
      }

      connCtrlRef.current?.abort();
      const ctrl = new AbortController();
      connCtrlRef.current = ctrl;
      setConnectionsRuntimeStatus(curPlane, { loading: true, error: null });

      fetchConnections(
        curInfo.index,
        {
          rect: view,
          z: st.z,
          t: st.t,
          method: cfg.method,
          k: cfg.k,
          maxDistance: cfg.maxDistance,
          unit,
          classMode: cfg.classMode,
          hiddenClasses: st.hiddenClasses,
        },
        ctrl.signal,
      )
        .then((res) => {
          if (ctrl.signal.aborted || planeKeyRef.current !== curPlane) return;
          if (!getLayersState().connections.enabled || !getState().overlays.connections) return;
          connCacheRef.current = {
            planeKey: curPlane,
            querySig,
            rect: view,
            truncatedObjects: res.truncated_objects,
            segments: Float32Array.from(res.segments),
          };
          setConnectionsRuntimeStatus(curPlane, { loading: false, error: null, result: res });
          render();
        })
        .catch((e: unknown) => {
          if (ctrl.signal.aborted || planeKeyRef.current !== curPlane) return;
          setConnectionsRuntimeStatus(curPlane, { loading: false, error: formatErr(e), result: null });
          connCacheRef.current = null;
          render();
        });
    },
    [render],
  );

  // Sync camera & viewport via SlideViewer's imperative subscription (0 React re-renders).
  useEffect(() => {
    camRef.current = camera;
    vpRef.current = viewport;
    render();
    const unsub = subscribeCamera((nextCam, nextVp) => {
      camRef.current = nextCam;
      vpRef.current = nextVp;
      render();
      const ls = getLayersState();
      const st = getState();
      if (ls.pixel.enabled && st.overlays.pixelClassification) {
        window.clearTimeout(pixelTimerRef.current);
        pixelTimerRef.current = window.setTimeout(() => ensurePixelBuffer(false), SETTLE_DELAY_MS);
      }
      if (ls.connections.enabled && st.overlays.connections) {
        window.clearTimeout(connTimerRef.current);
        connTimerRef.current = window.setTimeout(() => ensureConnections(false), SETTLE_DELAY_MS);
      }
    });
    return () => {
      unsub();
      window.clearTimeout(pixelTimerRef.current);
      window.clearTimeout(connTimerRef.current);
    };
  }, [subscribeCamera, render, ensurePixelBuffer, ensureConnections]);

  // Immediately clear caches and abort in-flight work whenever slide or z/t plane changes.
  useEffect(() => {
    syncLayersWithAppState();
    pixelCtrlRef.current?.abort();
    pixelCtrlRef.current = null;
    connCtrlRef.current?.abort();
    connCtrlRef.current = null;
    window.clearTimeout(pixelTimerRef.current);
    window.clearTimeout(connTimerRef.current);
    pixelCacheRef.current = null;
    connCacheRef.current = null;
    render();
  }, [planeKey, render]);

  // Pixel classification reactivity: instant reclassify on cached buffer; fetch when channels/activation change.
  useEffect(() => {
    if (!pixelActive) {
      pixelCtrlRef.current?.abort();
      pixelCtrlRef.current = null;
      window.clearTimeout(pixelTimerRef.current);
      pixelCacheRef.current = null;
      render();
      return;
    }
    const existing = pixelCacheRef.current;
    if (existing && existing.planeKey === planeKey && existing.channelsSig === channelsSig) {
      reclassifyCachedPixels(existing);
    } else {
      ensurePixelBuffer(true);
    }
  }, [
    pixelActive,
    planeKey,
    channelsSig,
    pixelConfig.rules,
    pixelConfig.combine,
    pixelConfig.sigma,
    pixelConfig.above,
    pixelConfig.below,
    ensurePixelBuffer,
    reclassifyCachedPixels,
    render,
  ]);

  // Opacity slider changes only need a composite redraw (0 ms).
  useEffect(() => {
    render();
  }, [pixelConfig.opacity, connConfig.color, connConfig.lineWidth, render]);

  // Object connections reactivity: only runs when explicitly enabled + visible.
  useEffect(() => {
    if (!connActive) {
      connCtrlRef.current?.abort();
      connCtrlRef.current = null;
      window.clearTimeout(connTimerRef.current);
      connCacheRef.current = null;
      render();
      return;
    }
    ensureConnections(true);
  }, [
    connActive,
    planeKey,
    connRequestRev,
    connConfig.method,
    connConfig.k,
    connConfig.maxDistance,
    connConfig.classMode,
    hiddenClasses,
    objectsRev,
    classifyResult,
    ensureConnections,
    render,
  ]);

  // Cleanup on unmount.
  useEffect(() => {
    return () => {
      pixelCtrlRef.current?.abort();
      connCtrlRef.current?.abort();
      window.clearTimeout(pixelTimerRef.current);
      window.clearTimeout(connTimerRef.current);
    };
  }, []);

  return <canvas ref={canvasRef} className="viewer-overlay" style={{ opacity: overlayOpacity }} aria-hidden="true" />;
}
