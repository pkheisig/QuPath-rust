import { useEffect, useRef } from 'react';
import { activeTool, getState, useStore } from '../state/store';
import { type Camera, type Viewport, imageToScreen, screenToImage } from '../viewer/camera';
import { coreAtPoint, gridBounds, translateTmaGrid, updateTmaCore } from './model';
import {
  commitTmaGrid,
  currentSlideTarget,
  getTmaState,
  openTmaWindow,
  previewTmaGridDuringDrag,
  selectCore,
  setHoverCore,
  setRepositionMode,
  subscribeTma,
  syncSlideTma,
  type TmaSlideTarget,
  undoTmaGrid,
  useTmaStore,
} from './store';
import type { TmaGrid } from './types';

export interface TmaOverlayProps {
  camera: Camera;
  viewport: Viewport;
  subscribeCamera: (fn: (cam: Camera, vp: Viewport) => void) => () => void;
}

// QuPath canonical colors: PathPrefs.colorTMA = rgb(102, 128, 230), selection = yellow.
const COLOR_TMA = 'rgb(102, 128, 230)';
const COLOR_TMA_LINE = 'rgba(102, 128, 230, 0.85)';
const COLOR_TMA_MISSING = 'rgba(102, 128, 230, 0.48)';
const COLOR_TMA_MISSING_CROSS = 'rgba(102, 128, 230, 0.36)';
const COLOR_TMA_HOVER_FILL = 'rgba(102, 128, 230, 0.14)';
const COLOR_SELECTED = '#ffff00';
const COLOR_SELECTED_FILL = 'rgba(255, 255, 0, 0.10)';
const CLICK_SLOP = 4;

function drawTmaGrid(
  canvas: HTMLCanvasElement,
  cam: Camera,
  vp: Viewport,
  grid: TmaGrid | null,
  opts: {
    visible: boolean;
    showLabels: boolean;
    selectedCoreId: string | null;
    hoverCoreId: string | null;
    z: number;
    t: number;
  },
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const dpr = window.devicePixelRatio || 1;
  const cw = Math.max(1, Math.round(vp.width * dpr));
  const ch = Math.max(1, Math.round(vp.height * dpr));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, vp.width, vp.height);

  if (!opts.visible || !grid || grid.cores.length === 0) return;

  const w = grid.grid_width;
  const h = grid.grid_height;
  const ds = cam.ds;

  // 1. Connecting grid lines between adjacent cores (matching PathObjectPainter.paintTMAGrid)
  ctx.save();
  ctx.strokeStyle = COLOR_TMA_LINE;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const core = grid.cores[r * w + c];
      if (core.z !== opts.z || core.t !== opts.t) continue;
      const rx = core.diameter_x * 0.5;
      const ry = core.diameter_y * 0.5;

      if (c + 1 < w) {
        const right = grid.cores[r * w + (c + 1)];
        if (right.z === opts.z && right.t === opts.t) {
          const x1 = core.x + rx;
          const x2 = right.x - right.diameter_x * 0.5;
          if (x2 > x1) {
            const [sx1, sy1] = imageToScreen(cam, vp, x1, core.y);
            const [sx2, sy2] = imageToScreen(cam, vp, x2, right.y);
            ctx.moveTo(sx1, sy1);
            ctx.lineTo(sx2, sy2);
          }
        }
      }
      if (r + 1 < h) {
        const below = grid.cores[(r + 1) * w + c];
        if (below.z === opts.z && below.t === opts.t) {
          const y1 = core.y + ry;
          const y2 = below.y - below.diameter_y * 0.5;
          if (y2 > y1) {
            const [sx1, sy1] = imageToScreen(cam, vp, core.x, y1);
            const [sx2, sy2] = imageToScreen(cam, vp, below.x, y2);
            ctx.moveTo(sx1, sy1);
            ctx.lineTo(sx2, sy2);
          }
        }
      }
    }
  }
  ctx.stroke();
  ctx.restore();

  // 2. Elliptical core outlines (missing cores dashed + muted; selected core yellow)
  const visibleCores: { core: TmaGrid['cores'][number]; sx: number; sy: number; rx: number; ry: number }[] = [];
  for (const core of grid.cores) {
    if (core.z !== opts.z || core.t !== opts.t) continue;
    const [sx, sy] = imageToScreen(cam, vp, core.x, core.y);
    const rx = (core.diameter_x * 0.5) / ds;
    const ry = (core.diameter_y * 0.5) / ds;
    if (sx + rx < -4 || sx - rx > vp.width + 4 || sy + ry < -4 || sy - ry > vp.height + 4) continue;
    visibleCores.push({ core, sx, sy, rx, ry });
  }

  for (const { core, sx, sy, rx, ry } of visibleCores) {
    const isSelected = core.id === opts.selectedCoreId;
    const isHover = core.id === opts.hoverCoreId;

    ctx.save();
    ctx.beginPath();
    ctx.ellipse(sx, sy, Math.max(1, rx), Math.max(1, ry), 0, 0, Math.PI * 2);

    if (isSelected) {
      ctx.fillStyle = COLOR_SELECTED_FILL;
      ctx.fill();
    } else if (isHover) {
      ctx.fillStyle = COLOR_TMA_HOVER_FILL;
      ctx.fill();
    }

    if (core.missing) {
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = isSelected ? COLOR_SELECTED : COLOR_TMA_MISSING;
      ctx.lineWidth = isSelected ? 2.4 : 1.5;
      ctx.stroke();

      if (rx >= 10 && ry >= 10) {
        ctx.setLineDash([]);
        ctx.strokeStyle = isSelected ? 'rgba(255, 255, 0, 0.55)' : COLOR_TMA_MISSING_CROSS;
        ctx.lineWidth = 1;
        const crx = rx * 0.28;
        const cry = ry * 0.28;
        ctx.beginPath();
        ctx.moveTo(sx - crx, sy - cry);
        ctx.lineTo(sx + crx, sy + cry);
        ctx.moveTo(sx + crx, sy - cry);
        ctx.lineTo(sx - crx, sy + cry);
        ctx.stroke();
      }
    } else {
      ctx.strokeStyle = isSelected ? COLOR_SELECTED : COLOR_TMA;
      ctx.lineWidth = isSelected ? 2.5 : isHover ? 2 : 1.6;
      ctx.stroke();
    }
    ctx.restore();
  }

  // 3. Adaptive core labels (80% fit check mirrors PathObjectPainter.paintTMAGrid)
  if (!opts.showLabels || visibleCores.length === 0) return;

  ctx.save();
  ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  let fitCount = 0;
  let namedCount = 0;
  for (const { core, rx, ry } of visibleCores) {
    if (!core.name) continue;
    namedCount++;
    const tw = ctx.measureText(core.name).width;
    if (tw < rx * 1.8 && ry >= 9) fitCount++;
  }
  if (namedCount === 0 || fitCount / namedCount < 0.8) {
    ctx.restore();
    return;
  }

  ctx.lineJoin = 'round';
  ctx.lineWidth = 2.6;
  for (const { core, sx, sy } of visibleCores) {
    if (!core.name) continue;
    const isSelected = core.id === opts.selectedCoreId;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
    ctx.strokeText(core.name, sx, sy);
    ctx.fillStyle = isSelected ? COLOR_SELECTED : core.missing ? 'rgba(255, 255, 255, 0.65)' : '#ffffff';
    ctx.fillText(core.name, sx, sy);
  }
  ctx.restore();
}

export function TmaOverlay({ camera, viewport, subscribeCamera }: TmaOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const camRef = useRef<Camera>(camera);
  const vpRef = useRef<Viewport>(viewport);

  const projectPath = useStore((s) => s.project?.path ?? '');
  const slideIndex = useStore((s) => s.slideIndex);
  const infoId = useStore((s) => s.info?.id ?? '');
  const showTmaGrid = useStore((s) => s.overlays.tmaGrid);
  const overlayOpacity = useStore((s) => s.overlayOpacity);
  const z = useStore((s) => s.z);
  const t = useStore((s) => s.t);

  const grid = useTmaStore((s) => s.grid);
  const repositionMode = useTmaStore((s) => s.repositionMode);
  const hasUndo = useTmaStore((s) => !!s.undoGrid);

  useEffect(() => {
    const key = infoId && slideIndex >= 0 ? `${projectPath}:${slideIndex}:${infoId}` : '';
    syncSlideTma(slideIndex, key);
  }, [projectPath, slideIndex, infoId]);

  useEffect(() => {
    camRef.current = camera;
    vpRef.current = viewport;
  }, [camera, viewport]);

  // Lockstep 60-120 fps canvas drawing with zero React re-renders during pan/zoom.
  useEffect(() => {
    const paint = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const app = getState();
      const tma = getTmaState();
      drawTmaGrid(canvas, camRef.current, vpRef.current, tma.grid, {
        visible: app.overlays.tmaGrid,
        showLabels: tma.showLabels,
        selectedCoreId: tma.selectedCoreId,
        hoverCoreId: tma.hoverCoreId,
        z: app.z,
        t: app.t,
      });
    };

    paint();
    const unsubCam = subscribeCamera((c, v) => {
      camRef.current = c;
      vpRef.current = v;
      paint();
    });
    const unsubTma = subscribeTma(paint);
    return () => {
      unsubCam();
      unsubTma();
    };
  }, [subscribeCamera, showTmaGrid, z, t]);

  // Escape exits reposition mode.
  useEffect(() => {
    if (repositionMode === 'none') return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setRepositionMode('none');
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [repositionMode]);

  // Non-invasive click selection + drag-to-reposition on `.viewer-host`
  // (works whether TmaOverlay is mounted inside `.viewer-host` via renderOverlay or as a sibling in `.viewer`).
  useEffect(() => {
    const canvas = canvasRef.current;
    const hostEl = (canvas?.closest('.viewer-host') ??
      canvas?.parentElement?.querySelector('.viewer-host')) as HTMLElement | null;
    if (!hostEl) return;

    let activeDrag: {
      pointerId: number;
      target: TmaSlideTarget;
      kind: 'core' | 'grid';
      baseGrid: TmaGrid;
      latestGrid: TmaGrid;
      coreId: string | null;
      startImg: [number, number];
      moved: boolean;
    } | null = null;

    let pendingClick: {
      pointerId: number;
      startX: number;
      startY: number;
      hitCoreId: string | null;
    } | null = null;

    let lastClick: { coreId: string; at: number } | null = null;

    const getHostLocal = (e: PointerEvent): [number, number] => {
      const r = hostEl.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    };

    const isActionableTarget = (target: EventTarget | null): boolean => {
      if (!(target instanceof Element)) return false;
      if (target.closest('.tma-mode-pill')) return false;
      return hostEl.contains(target);
    };

    const onPointerDownCapture = (e: PointerEvent) => {
      if (e.button !== 0 || !isActionableTarget(e.target)) return;
      const app = getState();
      const tma = getTmaState();
      if (!app.info || !app.overlays.tmaGrid || !tma.grid) return;

      const [sx, sy] = getHostLocal(e);
      const [ix, iy] = screenToImage(camRef.current, vpRef.current, sx, sy);
      const pad = 4 * camRef.current.ds;
      const hitCore = coreAtPoint(tma.grid, ix, iy, app.z, app.t, pad);

      const target = currentSlideTarget();
      if (!target || target.slideKey !== tma.slideKey) return;

      // Explicit reposition mode OR Alt+drag directly on a core.
      if (tma.repositionMode === 'core' || (tma.repositionMode === 'none' && e.altKey && hitCore)) {
        if (!hitCore) return;
        e.stopPropagation();
        e.preventDefault();
        selectCore(hitCore.id);
        document.body.style.cursor = 'grabbing';
        activeDrag = {
          pointerId: e.pointerId,
          target,
          kind: 'core',
          baseGrid: tma.grid,
          latestGrid: tma.grid,
          coreId: hitCore.id,
          startImg: [ix, iy],
          moved: false,
        };
        return;
      }

      if (tma.repositionMode === 'grid') {
        const bounds = gridBounds(tma.grid);
        const margin = 12 * camRef.current.ds;
        const inGrid =
          !!hitCore ||
          (!!bounds &&
            ix >= bounds[0] - margin &&
            ix <= bounds[2] + margin &&
            iy >= bounds[1] - margin &&
            iy <= bounds[3] + margin);
        if (!inGrid) return;
        e.stopPropagation();
        e.preventDefault();
        if (hitCore) selectCore(hitCore.id);
        document.body.style.cursor = 'grabbing';
        activeDrag = {
          pointerId: e.pointerId,
          target,
          kind: 'grid',
          baseGrid: tma.grid,
          latestGrid: tma.grid,
          coreId: hitCore?.id ?? null,
          startImg: [ix, iy],
          moved: false,
        };
        return;
      }

      // Passive click tracking in move/select mode (never blocks slide panning).
      const tool = activeTool(app);
      if (tool === 'move' || tool === 'select') {
        pendingClick = {
          pointerId: e.pointerId,
          startX: sx,
          startY: sy,
          hitCoreId: hitCore?.id ?? null,
        };
      }
    };

    const onWindowPointerMove = (e: PointerEvent) => {
      if (activeDrag && e.pointerId === activeDrag.pointerId) {
        if (getTmaState().slideKey !== activeDrag.target.slideKey) {
          activeDrag = null;
          document.body.style.cursor = '';
          return;
        }
        const [sx, sy] = getHostLocal(e);
        const [ix, iy] = screenToImage(camRef.current, vpRef.current, sx, sy);
        const dx = ix - activeDrag.startImg[0];
        const dy = iy - activeDrag.startImg[1];
        if (Math.hypot(dx / camRef.current.ds, dy / camRef.current.ds) > 1.5) {
          activeDrag.moved = true;
        }
        if (activeDrag.kind === 'core' && activeDrag.coreId) {
          const orig = activeDrag.baseGrid.cores.find((c) => c.id === activeDrag!.coreId);
          if (!orig) return;
          const next = updateTmaCore(activeDrag.baseGrid, activeDrag.coreId, {
            x: orig.x + dx,
            y: orig.y + dy,
          });
          activeDrag.latestGrid = next;
          previewTmaGridDuringDrag(next, activeDrag.baseGrid);
        } else if (activeDrag.kind === 'grid') {
          const next = translateTmaGrid(activeDrag.baseGrid, dx, dy);
          activeDrag.latestGrid = next;
          previewTmaGridDuringDrag(next, activeDrag.baseGrid);
        }
        return;
      }

      // Hover highlight on cores.
      const app = getState();
      const tma = getTmaState();
      if (!app.info || !app.overlays.tmaGrid || !tma.grid || !isActionableTarget(e.target)) {
        if (tma.hoverCoreId) setHoverCore(null);
        return;
      }
      const [sx, sy] = getHostLocal(e);
      const [ix, iy] = screenToImage(camRef.current, vpRef.current, sx, sy);
      const hitCore = coreAtPoint(tma.grid, ix, iy, app.z, app.t, 4 * camRef.current.ds);
      setHoverCore(hitCore?.id ?? null);
    };

    const onWindowPointerUp = (e: PointerEvent) => {
      if (activeDrag && e.pointerId === activeDrag.pointerId) {
        const finished = activeDrag;
        activeDrag = null;
        document.body.style.cursor = '';
        if (finished.moved && currentSlideTarget()?.slideKey === finished.target.slideKey) {
          void commitTmaGrid(finished.latestGrid, {
            target: finished.target,
            recordUndo: false,
            preserveSelection: true,
          });
        }
        return;
      }

      if (pendingClick && e.pointerId === pendingClick.pointerId) {
        const click = pendingClick;
        pendingClick = null;
        const [sx, sy] = getHostLocal(e);
        const moved = Math.hypot(sx - click.startX, sy - click.startY) > CLICK_SLOP;
        if (moved) return;

        if (click.hitCoreId) {
          selectCore(click.hitCoreId);
          const now = performance.now();
          if (lastClick && lastClick.coreId === click.hitCoreId && now - lastClick.at < 350) {
            lastClick = null;
            openTmaWindow('editor');
          } else {
            lastClick = { coreId: click.hitCoreId, at: now };
          }
        } else if (getTmaState().selectedCoreId) {
          selectCore(null);
        }
      }
    };

    hostEl.addEventListener('pointerdown', onPointerDownCapture, true);
    window.addEventListener('pointermove', onWindowPointerMove);
    window.addEventListener('pointerup', onWindowPointerUp);
    window.addEventListener('pointercancel', onWindowPointerUp);
    return () => {
      document.body.style.cursor = '';
      hostEl.removeEventListener('pointerdown', onPointerDownCapture, true);
      window.removeEventListener('pointermove', onWindowPointerMove);
      window.removeEventListener('pointerup', onWindowPointerUp);
      window.removeEventListener('pointercancel', onWindowPointerUp);
    };
  }, []);

  return (
    <>
      <canvas ref={canvasRef} className="tma-overlay-canvas" style={{ opacity: overlayOpacity }} aria-hidden="true" />
      {grid && repositionMode !== 'none' && (
        <div
          className="tma-mode-pill"
          role="status"
          aria-live="polite"
          onPointerDown={(e) => e.stopPropagation()}
        >
          <span>{repositionMode === 'core' ? 'Move core' : 'Move grid'}</span>
          {hasUndo && (
            <button type="button" onClick={() => void undoTmaGrid()}>
              Undo
            </button>
          )}
          <button type="button" className="is-primary" onClick={() => setRepositionMode('none')}>
            Done
          </button>
        </div>
      )}
    </>
  );
}
