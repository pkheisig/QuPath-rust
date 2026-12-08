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
const RASTER_INFLIGHT = 2;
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

  private annotations: Annotation[] = [];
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
    if (slideChanged) {
      window.clearTimeout(this.vectorTimer);
      this.vectorCtrl?.abort();
      this.vectorCtrl = null;
      this.vector = null;
      this.vectorRect = null;
      this.vectorSig = '';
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
    this.selectedAnnotation = null;
    this.hoverAnnotation = null;
    this.vector = null;
    this.vectorRect = null;
    this.vectorSig = '';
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
    this.schedule(true);
  }

  setCamera(cam: Camera): void {
    this.camera = cam;
    this.schedule(true);
  }

  resize(width: number, height: number): void {
    this.dpr = Math.min(window.devicePixelRatio || 1, 3);
    this.viewport = { width: Math.max(1, width), height: Math.max(1, height) };
    this.canvas.width = Math.max(1, Math.round(width * this.dpr));
    this.canvas.height = Math.max(1, Math.round(height * this.dpr));
    this.schedule(true);
  }

  setAnnotations(list: Annotation[], hidden: string[], selected: string | null): void {
    this.annotations = list;
    this.hiddenAnnotations = new Set(hidden);
    this.selectedAnnotation = selected;
    this.schedule(false);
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
          if (ow * oh * 4 > buffer.byteLength || ow <= 0 || oh <= 0) return;
          const drawn = headers.get('X-Drawn');
          if (drawn === '0') {
            // Empty tile — keep a 1x1 transparent placeholder so it is not requested again.
            const bm = await createImageBitmap(new ImageData(1, 1));
            if (sig !== this.signature || this.destroyed) {
              bm.close();
              return;
            }
            this.storeRaster(req.key, { key: req.key, rect, bitmap: bm, dsq: req.dsq });
            return;
          }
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
          this.schedule(true);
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
      if (!this.useVectors() || this.vector?.truncated || !this.vector) this.drawRasters(view);
      if (this.useVectors() && this.vector) this.drawVectors(view);
    }
    this.drawHit();
    if (o.annotations) this.drawAnnotations(view);
    this.drawDraft();
  }

  private drawRasters(view: ImageRect): void {
    const ctx = this.ctx;
    const dsq = this.rasterDsq();
    ctx.imageSmoothingEnabled = true;
    // Coarser fallback first so missing tiles never flash empty.
    for (const tile of this.rasters.values()) {
      if (tile.dsq === dsq || !rectsIntersect(tile.rect, view)) continue;
      if (tile.dsq !== dsq * 2 && tile.dsq !== dsq / 2) continue;
      this.blit(tile);
    }
    for (const tile of this.rasters.values()) {
      if (tile.dsq !== dsq || !rectsIntersect(tile.rect, view)) continue;
      this.blit(tile);
    }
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

  private drawVectors(view: ImageRect): void {
    const o = this.opts!;
    const ctx = this.ctx;
    const hidden = new Set(o.hiddenClasses);
    const outlines = new Map<string, Path2D>();
    const nuclei = new Map<string, Path2D>();
    for (const cell of this.vector!.cells) {
      if (hidden.has(cell.class_name ?? 'Unclassified')) continue;
      const color = cell.color;
      if (cell.roi.length > 1) {
        const fx = cell.roi[0];
        const fy = cell.roi[1];
        if (fx < view.minX - 200 || fx > view.maxX + 200 || fy < view.minY - 200 || fy > view.maxY + 200) continue;
      }
      if (o.detections) {
        let p = outlines.get(color);
        if (!p) outlines.set(color, (p = new Path2D()));
        this.flatPath(p, cell.roi);
      }
      if (o.nuclei && cell.nucleus && cell.nucleus.length > 4) {
        let p = nuclei.get(color);
        if (!p) nuclei.set(color, (p = new Path2D()));
        this.flatPath(p, cell.nucleus);
      }
    }
    ctx.lineJoin = 'round';
    for (const [color, p] of outlines) {
      if (o.fill) {
        ctx.globalAlpha = o.fillAlpha;
        ctx.fillStyle = color;
        ctx.fill(p);
        ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.stroke(p);
    }
    ctx.setLineDash([3, 2]);
    for (const [color, p] of nuclei) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 0.9;
      ctx.stroke(p);
    }
    ctx.setLineDash([]);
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
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    let selected: Annotation | null = null;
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
      const hover = key === this.hoverAnnotation;
      if (this.opts?.fillAnnotations && a.roi_type !== 'line' && a.roi_type !== 'points') {
        ctx.globalAlpha = 0.25;
        ctx.fillStyle = color;
        ctx.fill(this.annotationPath(a), 'evenodd');
        ctx.globalAlpha = 1;
      }
      this.strokeAnnotation(a, color, hover ? 2.5 : 2, 1);
    }
    if (selected) {
      const path = this.annotationPath(selected);
      ctx.strokeStyle = SELECT;
      ctx.lineWidth = 2;
      ctx.stroke(path);
      if (selected.roi_type === 'points') this.drawPoints(selected.rings.flat(), SELECT);
    }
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

  private annotationPath(a: Annotation): Path2D {
    const p = new Path2D();
    const closed = a.roi_type !== 'line' && a.roi_type !== 'points';
    for (const r of a.rings) this.ringPath(p, r, closed && r.length > 2);
    return p;
  }

  private strokeAnnotation(a: Annotation, color: string, width: number, alpha: number): void {
    const ctx = this.ctx;
    if (a.roi_type === 'points') {
      this.drawPoints(a.rings.flat(), color);
      return;
    }
    const path = this.annotationPath(a);
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke(path);
    ctx.globalAlpha = 1;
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
