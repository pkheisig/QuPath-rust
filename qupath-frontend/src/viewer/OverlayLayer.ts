import { api, fetchBinary } from '../api/client';
import type { Annotation, CellsVector, Hit, Point } from '../api/types';
import { type Camera, type ImageRect, type Viewport, imageToScreen, rectsIntersect, visibleRect } from './camera';
import { ellipsePolygon, lengthUm, rectPolygon } from './geometry';

export type Draft =
  | { kind: 'polygon'; points: Point[]; cursor: Point | null }
  | { kind: 'rectangle'; a: Point; b: Point }
  | { kind: 'ellipse'; a: Point; b: Point }
  | { kind: 'line'; a: Point; b: Point }
  | { kind: 'brush'; path: Point[]; radius: number; subtract: boolean }
  | { kind: 'points'; points: Point[] };

export interface OverlayOptions {
  projectKey?: string;
  slideIndex: number;
  imageWidth: number;
  imageHeight: number;
  pixelWidthUm: number | null;
  pixelHeightUm: number | null;
  z: number;
  t: number;
  detections: boolean;
  fill: boolean;
  nuclei: boolean;
  annotations: boolean;
  fillAnnotations: boolean;
  names: boolean;
  fillAlpha: number;
  hiddenClasses: string[];
}

interface RasterRequest {
  key: string;
  tx: number;
  ty: number;
  dsq: number;
  dist: number;
}

interface RasterTile {
  key: string;
  rect: ImageRect;
  bitmap: ImageBitmap;
  dsq: number;
}

const RASTER_SPAN = 512;
const RASTER_CACHE = 48;
const RASTER_INFLIGHT = 4;
// QuPath defaults: objects red, selection yellow, no halo.
const SELECT = '#ffff00';
const HALO = 'rgba(0, 0, 0, 0)';
const DEFAULT_ANN = '#ff0000';

// `overlay-tile` flag bits, as defined by the Rust rasterizer (qupath-rust-core qpdata.rs).
export const OVERLAY_FLAG_FILL = 1;
export const OVERLAY_FLAG_STROKE = 2;
export const OVERLAY_FLAG_BOUNDARIES = 4;
export const OVERLAY_FLAG_NUCLEI = 8;

export class OverlayLayer {
  readonly canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private camera: Camera = { cx: 0, cy: 0, ds: 1 };
  private viewport: Viewport = { width: 1, height: 1 };
  private dpr = 1;
  private opts: OverlayOptions | null = null;
  private signature = '';
  private vecOptSig = '';

  private annotations: Annotation[] = [];
  private annPaths = new Map<string, Path2D>();
  private hiddenAnnotations = new Set<string>();
  private selectedAnnotation: string | null = null;
  private hoverAnnotation: string | null = null;
  private hit: Hit | null = null;
  private draft: Draft | null = null;

  private rasters = new Map<string, RasterTile>();
  private rasterInflight = new Map<string, AbortController>();
  private rasterQueue: RasterRequest[] = [];

  private vector: CellsVector | null = null;
  private vectorRect: ImageRect | null = null;
  private vectorSig = '';
  private vectorCtrl: AbortController | null = null;
  private vectorTimer = 0;
  private vecOutlines = new Map<string, Path2D>();
  private vecNuclei = new Map<string, Path2D>();
  private vecPathsDirty = true;

  private interacting = false;
  private rafId = 0;
  private destroyed = false;
  private onError?: (e: Error) => void;

  constructor(canvas: HTMLCanvasElement, onError?: (e: Error) => void) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas unavailable');
    this.ctx = ctx;
    this.onError = onError;
  }

  // ---------------------------------------------------------------- setters

  setOptions(opts: OverlayOptions): void {
    const sig = [
      opts.projectKey ?? '',
      opts.slideIndex,
      opts.z,
      opts.t,
      this.flagsFor(opts),
      opts.fillAlpha,
      [...opts.hiddenClasses].sort().join('|'),
    ].join(':');
    const vecOptSig = [
      opts.projectKey ?? '',
      opts.slideIndex,
      opts.z,
      opts.t,
      opts.detections ? 1 : 0,
      opts.nuclei ? 1 : 0,
      [...opts.hiddenClasses].sort().join('|'),
    ].join(':');
    const slideChanged =
      !this.opts ||
      (this.opts.projectKey ?? '') !== (opts.projectKey ?? '') ||
      this.opts.slideIndex !== opts.slideIndex ||
      this.opts.z !== opts.z ||
      this.opts.t !== opts.t;
    this.opts = opts;
    if (sig !== this.signature) {
      this.signature = sig;
      this.clearRasters();
    }
    if (vecOptSig !== this.vecOptSig) {
      this.vecOptSig = vecOptSig;
      this.vecPathsDirty = true;
    }
    if (slideChanged) {
      window.clearTimeout(this.vectorTimer);
      this.vectorCtrl?.abort();
      this.vectorCtrl = null;
      this.vector = null;
      this.vectorRect = null;
      this.vectorSig = '';
      this.vecOutlines.clear();
      this.vecNuclei.clear();
      this.vecPathsDirty = true;
      this.hit = null;
      this.draft = null;
    }
    this.schedule(true);
  }

  /** Clear all overlay state and cancel in-flight overlay requests (e.g. while switching slides/projects). */
  clear(): void {
    window.clearTimeout(this.vectorTimer);
    this.vectorCtrl?.abort();
    this.vectorCtrl = null;
    this.clearRasters();
    this.opts = null;
    this.signature = '';
    this.annotations = [];
    this.annPaths.clear();
    this.selectedAnnotation = null;
    this.hoverAnnotation = null;
    this.vector = null;
    this.vectorRect = null;
    this.vectorSig = '';
    this.vecOutlines.clear();
    this.vecNuclei.clear();
    this.vecPathsDirty = true;
    this.hit = null;
    this.draft = null;
    this.schedule(false);
  }

  /** Invalidate cached cell rasters/vectors (e.g. after classification). */
  refreshObjects(): void {
    this.clearRasters();
    this.vector = null;
    this.vectorRect = null;
    this.vectorSig = '';
    this.vecOutlines.clear();
    this.vecNuclei.clear();
    this.vecPathsDirty = true;
    this.schedule(true);
  }

  /** Pause intermediate overlay-tile / vector network fetches during active zoom/pan; resume on settle. */
  setInteracting(active: boolean): void {
    if (this.interacting === active) return;
    this.interacting = active;
    if (active) {
      window.clearTimeout(this.vectorTimer);
      return;
    }
    if (!this.destroyed) {
      this.updateRasterRequests();
      this.updateVectors();
    }
  }

  setCamera(cam: Camera, deferRender = false): void {
    this.camera = cam;
    if (deferRender) {
      if (!this.interacting) {
        this.updateRasterRequests();
        this.updateVectors();
      }
      return;
    }
    this.schedule(!this.interacting);
  }

  /** Synchronously render the overlay in the same rAF frame as WebGLSlideCanvas (zero 1-frame tearing). */
  renderNow(): void {
    if (this.destroyed) return;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    this.render();
  }

  resize(width: number, height: number): void {
    this.dpr = Math.min(window.devicePixelRatio || 1, 3);
    this.viewport = { width: Math.max(1, width), height: Math.max(1, height) };
    this.canvas.width = Math.max(1, Math.round(width * this.dpr));
    this.canvas.height = Math.max(1, Math.round(height * this.dpr));
    this.schedule(!this.interacting);
  }

  setAnnotations(list: Annotation[], hidden: string[], selected: string | null): void {
    if (list !== this.annotations) {
      this.annotations = list;
      this.rebuildAnnotationPaths();
    }
    this.hiddenAnnotations = new Set(hidden);
    this.selectedAnnotation = selected;
    this.schedule(false);
  }

  private rebuildAnnotationPaths(): void {
    this.annPaths.clear();
    for (const a of this.annotations) {
      if (a.roi_type === 'points') continue;
      const p = new Path2D();
      const closed = a.roi_type !== 'line';
      for (const ring of a.rings) {
        if (ring.length === 0) continue;
        p.moveTo(ring[0][0], ring[0][1]);
        for (let i = 1; i < ring.length; i++) p.lineTo(ring[i][0], ring[i][1]);
        if (closed && ring.length > 2) p.closePath();
      }
      this.annPaths.set(String(a.id), p);
    }
  }

  setHover(id: string | null): void {
    if (id === this.hoverAnnotation) return;
    this.hoverAnnotation = id;
    this.schedule(false);
  }

  setHit(hit: Hit | null): void {
    this.hit = hit;
    this.schedule(false);
  }

  setDraft(draft: Draft | null): void {
    this.draft = draft;
    this.schedule(false);
  }

  destroy(): void {
    this.destroyed = true;
    cancelAnimationFrame(this.rafId);
    window.clearTimeout(this.vectorTimer);
    this.vectorCtrl?.abort();
    this.clearRasters();
  }

  // ---------------------------------------------------------------- data

  private flagsFor(o: OverlayOptions): number {
    return (
      OVERLAY_FLAG_STROKE |
      (o.detections ? OVERLAY_FLAG_BOUNDARIES : 0) |
      (o.detections && o.fill ? OVERLAY_FLAG_FILL : 0) |
      (o.nuclei ? OVERLAY_FLAG_NUCLEI : 0)
    );
  }

  private wantsObjects(): boolean {
    return !!this.opts && (this.opts.detections || this.opts.nuclei);
  }

  private useVectors(): boolean {
    return this.camera.ds <= 1.0;
  }

  private clearRasters(): void {
    for (const c of this.rasterInflight.values()) c.abort();
    this.rasterInflight.clear();
    this.rasterQueue = [];
    for (const r of this.rasters.values()) r.bitmap.close();
    this.rasters.clear();
  }

  private rasterDsq(): number {
    return Math.max(1, 2 ** Math.ceil(Math.log2(Math.max(this.camera.ds, 1))));
  }

  private updateRasterRequests(): void {
    const o = this.opts;
    if (!o || !this.wantsObjects()) {
      for (const c of this.rasterInflight.values()) c.abort();
      this.rasterInflight.clear();
      this.rasterQueue = [];
      return;
    }
    const needRaster = !this.useVectors() || (this.vector?.truncated ?? false);
    const wanted = new Set<string>();
    const queue: RasterRequest[] = [];
    if (needRaster) {
      const dsq = this.rasterDsq();
      const span = RASTER_SPAN * dsq;
      const v = visibleRect(this.camera, this.viewport);
      const x0 = Math.max(0, Math.floor(v.minX / span));
      const y0 = Math.max(0, Math.floor(v.minY / span));
      const x1 = Math.min(Math.ceil(o.imageWidth / span) - 1, Math.floor(v.maxX / span));
      const y1 = Math.min(Math.ceil(o.imageHeight / span) - 1, Math.floor(v.maxY / span));
      for (let ty = y0; ty <= y1; ty++) {
        for (let tx = x0; tx <= x1; tx++) {
          const key = `${dsq}/${tx}/${ty}`;
          wanted.add(key);
          if (this.rasters.has(key) || this.rasterInflight.has(key)) continue;
          const dx = (tx + 0.5) * span - this.camera.cx;
          const dy = (ty + 0.5) * span - this.camera.cy;
          queue.push({ key, tx, ty, dsq, dist: dx * dx + dy * dy });
        }
      }
    }
    for (const [key, c] of this.rasterInflight) {
      if (!wanted.has(key)) {
        c.abort();
        this.rasterInflight.delete(key);
      }
    }
    queue.sort((a, b) => a.dist - b.dist);
    this.rasterQueue = queue;
    this.pumpRasters();
  }

  private pumpRasters(): void {
    const o = this.opts;
    if (!o) return;
    const sig = this.signature;
    while (this.rasterInflight.size < RASTER_INFLIGHT && this.rasterQueue.length > 0) {
      const req = this.rasterQueue.shift()!;
      const span = RASTER_SPAN * req.dsq;
      const x = req.tx * span;
      const y = req.ty * span;
      const w = Math.min(span, o.imageWidth - x);
      const h = Math.min(span, o.imageHeight - y);
      if (w <= 0 || h <= 0) continue;
      // `w`/`h` are output bitmap pixels; the tile covers `ow * dsq` image pixels.
      const outW = Math.ceil(w / req.dsq);
      const outH = Math.ceil(h / req.dsq);
      const rect = { minX: x, minY: y, maxX: x + outW * req.dsq, maxY: y + outH * req.dsq };
      const ctrl = new AbortController();
      this.rasterInflight.set(req.key, ctrl);
      const url = api.overlayTileUrl(o.slideIndex, {
        x,
        y,
        w: outW,
        h: outH,
        ds: req.dsq,
        z: o.z,
        t: o.t,
        flags: this.flagsFor(o),
        fillAlpha: o.fillAlpha,
        hidden: o.hiddenClasses,
      });
      fetchBinary(url, ctrl.signal)
        .then(async ({ buffer, headers }) => {
          if (sig !== this.signature || this.destroyed) return;
          const ow = Number(headers.get('X-Width')) || outW;
          const oh = Number(headers.get('X-Height')) || outH;
          const drawn = headers.get('X-Drawn');
          if (drawn === '0') {
            // Empty tile (0-byte backend response) — keep a 1x1 transparent placeholder so it is not requested again.
            const bm = await createImageBitmap(new ImageData(1, 1));
            if (sig !== this.signature || this.destroyed) {
              bm.close();
              return;
            }
            this.storeRaster(req.key, { key: req.key, rect, bitmap: bm, dsq: req.dsq });
            return;
          }
          if (ow * oh * 4 > buffer.byteLength || ow <= 0 || oh <= 0) return;
          const data = new Uint8ClampedArray(buffer, 0, ow * oh * 4);
          const bm = await createImageBitmap(new ImageData(data, ow, oh));
          if (sig !== this.signature || this.destroyed) {
            bm.close();
            return;
          }
          this.storeRaster(req.key, { key: req.key, rect, bitmap: bm, dsq: req.dsq });
        })
        .catch((e: unknown) => {
          if (!ctrl.signal.aborted) this.onError?.(e instanceof Error ? e : new Error(String(e)));
        })
        .finally(() => {
          if (this.rasterInflight.get(req.key) === ctrl) this.rasterInflight.delete(req.key);
          if (sig === this.signature && !this.destroyed) this.pumpRasters();
        });
    }
  }

  private storeRaster(key: string, tile: RasterTile): void {
    this.rasters.set(key, tile);
    while (this.rasters.size > RASTER_CACHE) {
      const oldest = this.rasters.keys().next().value as string;
      this.rasters.get(oldest)?.bitmap.close();
      this.rasters.delete(oldest);
    }
    this.schedule(false);
  }

  private updateVectors(): void {
    const o = this.opts;
    if (!o || !this.wantsObjects() || !this.useVectors()) {
      if (this.vector) {
        this.vector = null;
        this.vectorRect = null;
        this.vectorSig = '';
      }
      return;
    }
    const view = visibleRect(this.camera, this.viewport);
    const sig = `${o.slideIndex}:${o.z}:${o.t}`;
    const r = this.vectorRect;
    const covered =
      r && this.vectorSig === sig && view.minX >= r.minX && view.minY >= r.minY && view.maxX <= r.maxX && view.maxY <= r.maxY;
    if (covered && !this.vector?.truncated) return;
    if (covered && this.vector?.truncated && r && (r.maxX - r.minX) <= (view.maxX - view.minX) * 1.6) return;
    window.clearTimeout(this.vectorTimer);
    this.vectorTimer = window.setTimeout(() => {
      const mx = (view.maxX - view.minX) * 0.25;
      const my = (view.maxY - view.minY) * 0.25;
      const rect = { minX: view.minX - mx, minY: view.minY - my, maxX: view.maxX + mx, maxY: view.maxY + my };
      this.vectorCtrl?.abort();
      const ctrl = new AbortController();
      this.vectorCtrl = ctrl;
      api
        .cellsVector(o.slideIndex, rect, o.z, o.t, ctrl.signal)
        .then((res) => {
          if (ctrl.signal.aborted || this.destroyed) return;
          this.vector = res;
          this.vectorRect = rect;
          this.vectorSig = sig;
          this.vecPathsDirty = true;
          this.schedule(!this.interacting);
        })
        .catch((e: unknown) => {
          if (!ctrl.signal.aborted) this.onError?.(e instanceof Error ? e : new Error(String(e)));
        });
    }, 90);
  }

  // ---------------------------------------------------------------- render

  private schedule(fetch: boolean): void {
    if (this.destroyed) return;
    if (fetch) {
      this.updateRasterRequests();
      this.updateVectors();
    }
    if (this.rafId) return;
    this.rafId = requestAnimationFrame(() => {
      this.rafId = 0;
      this.render();
    });
  }

  private toScreen = (x: number, y: number): [number, number] => imageToScreen(this.camera, this.viewport, x, y);

  /** Closed ring from flat image-space x,y pairs. */
  private flatPath(path: Path2D, xy: Float32Array): void {
    if (xy.length < 2) return;
    const c = this.camera;
    const hw = this.viewport.width / 2;
    const hh = this.viewport.height / 2;
    const k = 1 / c.ds;
    path.moveTo((xy[0] - c.cx) * k + hw, (xy[1] - c.cy) * k + hh);
    for (let i = 2; i < xy.length; i += 2) path.lineTo((xy[i] - c.cx) * k + hw, (xy[i + 1] - c.cy) * k + hh);
    path.closePath();
  }

  private ringPath(path: Path2D, ring: Point[], close: boolean): void {
    if (ring.length === 0) return;
    const [sx, sy] = this.toScreen(ring[0][0], ring[0][1]);
    path.moveTo(sx, sy);
    for (let i = 1; i < ring.length; i++) {
      const [x, y] = this.toScreen(ring[i][0], ring[i][1]);
      path.lineTo(x, y);
    }
    if (close) path.closePath();
  }

  private render(): void {
    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    const o = this.opts;
    if (!o) return;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    const view = visibleRect(this.camera, this.viewport);

    if (this.wantsObjects()) {
      // Use Canvas2D vector outlines ONLY when <= 1,500 cells are in view (`!truncated`); dense
      // multi-thousand-cell views at ds=1 use Rust's 5 ms rasterized overlay tiles to avoid
      // 400+ ms Canvas2D Path2D/dashed-stroke freezes!
      const showVec = this.useVectors() && !!this.vector && !this.vector.truncated;
      if (!showVec) this.drawRasters(view);
      else this.drawVectors(view);
    }
    this.drawHit();
    if (o.annotations) this.drawAnnotations(view);
    this.drawDraft();
  }

  private setImageTransform(): void {
    const k = this.dpr / this.camera.ds;
    const tx = (this.viewport.width / 2 - this.camera.cx / this.camera.ds) * this.dpr;
    const ty = (this.viewport.height / 2 - this.camera.cy / this.camera.ds) * this.dpr;
    this.ctx.setTransform(k, 0, 0, k, tx, ty);
  }

  private setScreenTransform(): void {
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
  }

  private drawRasters(view: ImageRect): void {
    const o = this.opts;
    if (!o) return;
    const ctx = this.ctx;
    const dsq = this.rasterDsq();
    const span = RASTER_SPAN * dsq;
    const x0 = Math.max(0, Math.floor(view.minX / span));
    const y0 = Math.max(0, Math.floor(view.minY / span));
    const x1 = Math.min(Math.ceil(o.imageWidth / span) - 1, Math.floor(view.maxX / span));
    const y1 = Math.min(Math.ceil(o.imageHeight / span) - 1, Math.floor(view.maxY / span));

    const exact: RasterTile[] = [];
    const missingCells: ImageRect[] = [];
    for (let ty = y0; ty <= y1; ty++) {
      for (let tx = x0; tx <= x1; tx++) {
        const hit = this.rasters.get(`${dsq}/${tx}/${ty}`);
        if (hit) {
          exact.push(hit);
        } else {
          missingCells.push({
            minX: tx * span,
            minY: ty * span,
            maxX: Math.min(o.imageWidth, (tx + 1) * span),
            maxY: Math.min(o.imageHeight, (ty + 1) * span),
          });
        }
      }
    }

    ctx.imageSmoothingEnabled = true;
    // Draw coarser fallback tiles ONLY inside uncovered target-grid cells (zero double-blending
    // of semi-transparent fills and zero redundant drawImage overdraw once target tiles arrive!).
    if (missingCells.length > 0) {
      const fallback: RasterTile[] = [];
      for (const tile of this.rasters.values()) {
        if (tile.dsq === dsq || tile.dsq < dsq / 2 || !rectsIntersect(tile.rect, view)) continue;
        fallback.push(tile);
      }
      if (fallback.length > 0) {
        fallback.sort((a, b) => b.dsq - a.dsq);
        ctx.save();
        ctx.beginPath();
        for (const c of missingCells) {
          const [ax, ay] = this.toScreen(c.minX, c.minY);
          const [bx, by] = this.toScreen(c.maxX, c.maxY);
          ctx.rect(ax, ay, bx - ax, by - ay);
        }
        ctx.clip();
        for (const tile of fallback) this.blit(tile);
        ctx.restore();
      }
    }
    for (const tile of exact) this.blit(tile);
  }

  private blit(tile: RasterTile): void {
    if (tile.bitmap.width <= 1 && tile.bitmap.height <= 1) return;
    // Snap to device pixels and overlap by one so adjacent tiles never leave a hairline seam.
    const d = this.dpr;
    const [ax, ay] = this.toScreen(tile.rect.minX, tile.rect.minY);
    const [bx, by] = this.toScreen(tile.rect.maxX, tile.rect.maxY);
    const x0 = Math.floor(ax * d) / d;
    const y0 = Math.floor(ay * d) / d;
    const x1 = (Math.ceil(bx * d) + 1) / d;
    const y1 = (Math.ceil(by * d) + 1) / d;
    this.ctx.drawImage(tile.bitmap, x0, y0, x1 - x0, y1 - y0);
  }

  private rebuildVectorPaths(): void {
    this.vecOutlines.clear();
    this.vecNuclei.clear();
    this.vecPathsDirty = false;
    const o = this.opts;
    const v = this.vector;
    if (!o || !v) return;
    const hidden = new Set(o.hiddenClasses);
    const addRing = (p: Path2D, xy: Float32Array) => {
      if (xy.length < 2) return;
      p.moveTo(xy[0], xy[1]);
      for (let i = 2; i < xy.length; i += 2) p.lineTo(xy[i], xy[i + 1]);
      p.closePath();
    };
    for (const cell of v.cells) {
      if (hidden.has(cell.class_name ?? 'Unclassified')) continue;
      const color = cell.color;
      if (o.detections && cell.roi.length >= 2) {
        let p = this.vecOutlines.get(color);
        if (!p) this.vecOutlines.set(color, (p = new Path2D()));
        addRing(p, cell.roi);
      }
      if (o.nuclei && cell.nucleus && cell.nucleus.length > 4) {
        let p = this.vecNuclei.get(color);
        if (!p) this.vecNuclei.set(color, (p = new Path2D()));
        addRing(p, cell.nucleus);
      }
    }
  }

  private drawVectors(_view: ImageRect): void {
    const o = this.opts!;
    if (this.vecPathsDirty) this.rebuildVectorPaths();
    const ctx = this.ctx;
    const ds = this.camera.ds;
    this.setImageTransform();
    ctx.lineJoin = 'round';
    for (const [color, p] of this.vecOutlines) {
      if (o.fill) {
        ctx.globalAlpha = o.fillAlpha;
        ctx.fillStyle = color;
        ctx.fill(p);
        ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = ds;
      ctx.stroke(p);
    }
    if (this.vecNuclei.size > 0) {
      ctx.setLineDash([3 * ds, 2 * ds]);
      for (const [color, p] of this.vecNuclei) {
        ctx.strokeStyle = color;
        ctx.lineWidth = 0.9 * ds;
        ctx.stroke(p);
      }
      ctx.setLineDash([]);
    }
    this.setScreenTransform();
  }

  private drawHit(): void {
    const hit = this.hit;
    if (!hit || hit.kind === 'annotation') return;
    const ctx = this.ctx;
    const cell = this.vector?.cells.find((c) => c.idx === hit.idx);
    const path = new Path2D();
    if (cell && cell.roi.length > 4) {
      this.flatPath(path, cell.roi);
    } else {
      const [x0, y0] = this.toScreen(hit.bbox[0], hit.bbox[1]);
      const [x1, y1] = this.toScreen(hit.bbox[2], hit.bbox[3]);
      const pad = 3;
      path.rect(x0 - pad, y0 - pad, Math.max(4, x1 - x0) + pad * 2, Math.max(4, y1 - y0) + pad * 2);
    }
    ctx.lineJoin = 'round';
    ctx.strokeStyle = HALO;
    ctx.lineWidth = 4;
    ctx.stroke(path);
    ctx.strokeStyle = SELECT;
    ctx.lineWidth = 1.75;
    ctx.stroke(path);
  }

  private drawAnnotations(view: ImageRect): void {
    const ctx = this.ctx;
    const ds = this.camera.ds;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    let selected: Annotation | null = null;
    const pointAnns: { a: Annotation; color: string }[] = [];

    // Draw all polygon/line annotations using cached image-space Path2D + GPU canvas transform
    // (eliminates rebuilding 38,000+ vertices twice per frame during zoom/pan -> 50-90x faster!).
    this.setImageTransform();
    for (const a of this.annotations) {
      const key = String(a.id);
      if (this.hiddenAnnotations.has(key)) continue;
      const [x0, y0, x1, y1] = a.bbox;
      if (!rectsIntersect({ minX: x0, minY: y0, maxX: x1, maxY: y1 }, view)) continue;
      if (key === this.selectedAnnotation) {
        selected = a;
        continue;
      }
      const color = a.color ?? DEFAULT_ANN;
      if (a.roi_type === 'points') {
        pointAnns.push({ a, color });
        continue;
      }
      const path = this.annPaths.get(key);
      if (!path) continue;
      const hover = key === this.hoverAnnotation;
      if (this.opts?.fillAnnotations && a.roi_type !== 'line') {
        ctx.globalAlpha = 0.25;
        ctx.fillStyle = color;
        ctx.fill(path, 'evenodd');
        ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = (hover ? 2.5 : 2) * ds;
      ctx.stroke(path);
    }
    if (selected) {
      if (selected.roi_type === 'points') {
        pointAnns.push({ a: selected, color: SELECT });
      } else {
        const path = this.annPaths.get(String(selected.id));
        if (path) {
          ctx.strokeStyle = SELECT;
          ctx.lineWidth = 2 * ds;
          ctx.stroke(path);
        }
      }
    }
    this.setScreenTransform();

    for (const item of pointAnns) this.drawPoints(item.a.rings.flat(), item.color);
    if (this.opts?.names) this.drawNames(view);
  }

  /** Annotation names (or classifications) centred on each visible annotation, as QuPath's "Show names". */
  private drawNames(view: ImageRect): void {
    const ctx = this.ctx;
    ctx.font = `12px 'Segoe UI', system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const a of this.annotations) {
      const label = a.name ?? a.class_name;
      if (!label || this.hiddenAnnotations.has(String(a.id))) continue;
      const [x0, y0, x1, y1] = a.bbox;
      if (!rectsIntersect({ minX: x0, minY: y0, maxX: x1, maxY: y1 }, view)) continue;
      const [sx, sy] = this.toScreen((x0 + x1) / 2, (y0 + y1) / 2);
      const w = ctx.measureText(label).width + 8;
      const h = 18;
      ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
      ctx.fillRect(sx - w / 2, sy - h / 2, w, h);
      ctx.fillStyle = a.color ?? DEFAULT_ANN;
      ctx.fillText(label, sx, sy);
    }
  }

  private drawPoints(points: Point[], color: string): void {
    const ctx = this.ctx;
    for (const [x, y] of points) {
      const [sx, sy] = this.toScreen(x, y);
      ctx.beginPath();
      ctx.arc(sx, sy, 4, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = 'rgba(0,0,0,0.8)';
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }
  }

  private drawDraft(): void {
    const d = this.draft;
    if (!d) return;
    const ctx = this.ctx;
    const o = this.opts!;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    const strokeDraft = (path: Path2D) => {
      ctx.strokeStyle = HALO;
      ctx.lineWidth = 3.5;
      ctx.stroke(path);
      ctx.strokeStyle = SELECT;
      ctx.lineWidth = 1.5;
      ctx.stroke(path);
    };
    switch (d.kind) {
      case 'polygon': {
        const pts = d.cursor ? [...d.points, d.cursor] : d.points;
        const p = new Path2D();
        this.ringPath(p, pts, false);
        strokeDraft(p);
        for (const [i, pt] of d.points.entries()) {
          const [sx, sy] = this.toScreen(pt[0], pt[1]);
          ctx.beginPath();
          ctx.arc(sx, sy, i === 0 ? 4.5 : 2.5, 0, Math.PI * 2);
          ctx.fillStyle = SELECT;
          ctx.fill();
        }
        break;
      }
      case 'rectangle':
      case 'ellipse': {
        const ring = d.kind === 'rectangle' ? rectPolygon(d.a, d.b) : ellipsePolygon(d.a, d.b);
        const p = new Path2D();
        this.ringPath(p, ring, true);
        strokeDraft(p);
        break;
      }
      case 'line': {
        const p = new Path2D();
        this.ringPath(p, [d.a, d.b], false);
        strokeDraft(p);
        const len = lengthUm(d.a, d.b, o.pixelWidthUm, o.pixelHeightUm);
        const [bx, by] = this.toScreen(d.b[0], d.b[1]);
        this.label(`${formatLength(len.value)} ${len.unit}`, bx + 12, by + 14);
        break;
      }
      case 'brush': {
        if (d.path.length === 0) break;
        const p = new Path2D();
        this.ringPath(p, d.path, false);
        const r = (d.radius / this.camera.ds) * 2;
        ctx.globalAlpha = 0.35;
        ctx.strokeStyle = d.subtract ? '#ff4040' : SELECT;
        ctx.lineWidth = Math.max(1, r);
        if (d.path.length === 1) {
          const [sx, sy] = this.toScreen(d.path[0][0], d.path[0][1]);
          ctx.beginPath();
          ctx.arc(sx, sy, r / 2, 0, Math.PI * 2);
          ctx.fillStyle = ctx.strokeStyle;
          ctx.fill();
        } else {
          ctx.stroke(p);
        }
        ctx.globalAlpha = 1;
        break;
      }
      case 'points':
        this.drawPoints(d.points, SELECT);
        break;
    }
  }

  private label(text: string, x: number, y: number): void {
    const ctx = this.ctx;
    ctx.font = '500 12px system-ui, -apple-system, "Segoe UI", sans-serif';
    const w = ctx.measureText(text).width + 12;
    const h = 20;
    const lx = Math.min(x, this.viewport.width - w - 4);
    const ly = Math.min(y, this.viewport.height - h - 4);
    ctx.fillStyle = 'rgba(9, 11, 15, 0.88)';
    ctx.beginPath();
    ctx.roundRect(lx, ly, w, h, 4);
    ctx.fill();
    ctx.fillStyle = '#eef1f5';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, lx + 6, ly + h / 2 + 0.5);
  }
}

export function formatLength(v: number): string {
  if (v >= 1000) return v.toFixed(0);
  if (v >= 100) return v.toFixed(1);
  return v.toFixed(2);
}
