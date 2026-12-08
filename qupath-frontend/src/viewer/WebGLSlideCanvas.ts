import { fetchBinary, streamFrames } from '../api/client';
import type { PyramidLevel } from '../api/types';
import { type Camera, type ImageRect, type Viewport, rectsIntersect, visibleRect } from './camera';
import {
  PIXEL_FLOAT16,
  PIXEL_FLOAT32,
  PIXEL_RGB8,
  PIXEL_UINT16,
  PIXEL_UINT8,
  type RawImage,
  decodeRaw,
  gpuBytes,
} from './rawFormat';
import { MAX_CHANNELS, type ShaderKind, VERTEX_SRC, fragmentSource } from './shaders';

export interface ChannelDisplay {
  index?: number;
  color: string;
  min: number;
  max: number;
  visible: boolean;
}

export interface DisplaySettings {
  channels: ChannelDisplay[];
  gamma: number;
  invert: boolean;
  grayscale: boolean;
}

export interface SlideGeometry {
  width: number;
  height: number;
  tileWidth: number;
  tileHeight: number;
  levels: PyramidLevel[];
}

export interface SlideSource {
  /** Changes whenever pixels would differ (slide, z, t). Clears GPU caches. */
  key: string;
  geometry: SlideGeometry;
  overviewLevel?: number;
  tileUrl: (level: number, tx: number, ty: number) => string;
  /** When set, missing tiles are fetched as streamed batches (one request, many tiles). */
  batchUrl?: (tiles: { level: number; tx: number; ty: number }[]) => string;
  /** 1-shot server-composited RGBA8 viewport at exact screen resolution (~1 ms warm). */
  viewportUrl?: (p: {
    level: number;
    x: number;
    y: number;
    w: number;
    h: number;
    outW: number;
    outH: number;
    display: DisplaySettings;
  }) => string;
}

interface ViewportImage {
  rect: ImageRect;
  width: number;
  height: number;
  level: number;
}

interface Batch {
  ctrl: AbortController;
  /** Tiles of this batch that have not arrived yet. */
  remaining: Map<string, TileRequest>;
}

/** Tiles per streamed batch and batches in flight; the backend decodes each batch in parallel. */
const BATCH_TILES = 64;
const MAX_BATCHES = 2;

export interface SlideCanvasOptions {
  onPending?: (pending: number) => void;
  onError?: (err: Error) => void;
  onContextRestored?: () => void;
  onFirstViewport?: (sourceKey: string) => void;
  /** Estimated GPU bytes kept for tiles (overview excluded). */
  budgetBytes?: number;
  maxInflight?: number;
}

interface ProgramInfo {
  program: WebGLProgram;
  uRect: WebGLUniformLocation | null;
  uCam: WebGLUniformLocation | null;
  uView: WebGLUniformLocation | null;
  uUvRect: WebGLUniformLocation | null;
  uTex: WebGLUniformLocation | null;
  uSize: WebGLUniformLocation | null;
  uN: WebGLUniformLocation | null;
  uMin: WebGLUniformLocation | null;
  uMax: WebGLUniformLocation | null;
  uColor: WebGLUniformLocation | null;
  uVisible: WebGLUniformLocation | null;
  uGamma: WebGLUniformLocation | null;
  uInvert: WebGLUniformLocation | null;
  uGray: WebGLUniformLocation | null;
  uOpacity: WebGLUniformLocation | null;
}

interface GpuImage {
  key: string;
  level: number;
  rect: ImageRect;
  tex: WebGLTexture;
  kind: ShaderKind;
  width: number;
  height: number;
  bytes: number;
  lastFrame: number;
}

interface TileRequest {
  key: string;
  level: number;
  tx: number;
  ty: number;
  dist: number;
}

// QuPath default viewer background (PathPrefs.viewerBackgroundColor) is black.
const BG = [0, 0, 0];

export function parseHexColor(hex: string): [number, number, number] {
  let h = hex.trim().replace('#', '');
  if (h.length === 3) h = h.split('').map((c) => c + c).join('');
  const n = Number.parseInt(h.slice(0, 6), 16);
  if (Number.isNaN(n)) return [1, 1, 1];
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

export class WebGLSlideCanvas {
  readonly canvas: HTMLCanvasElement;
  private gl!: WebGL2RenderingContext;
  private programs = new Map<ShaderKind, ProgramInfo>();
  private vao: WebGLVertexArrayObject | null = null;
  private floatLinear = false;
  private maxTextureSize = 4096;
  private lost = false;
  private destroyed = false;

  private source: SlideSource | null = null;
  private overview: GpuImage | null = null;
  private cache = new Map<string, GpuImage>();
  private cacheBytes = 0;
  private inflight = new Map<string, AbortController>();
  private batches: Batch[] = [];
  private queue: TileRequest[] = [];
  private generation = 0;

  // 1-shot server-composited RGBA8 viewport fast path (zero 367 MB raw tile transfers).
  private vpTex: WebGLTexture | null = null;
  private vpTexW = 0;
  private vpTexH = 0;
  private vpImage: ViewportImage | null = null;
  private vpCtrl: AbortController | null = null;
  private vpInflight = false;
  private vpQueued = false;
  private vpLastSig = '';
  private vpPaintedKey = '';

  private camera: Camera = { cx: 0, cy: 0, ds: 1 };
  private viewport: Viewport = { width: 1, height: 1 };
  private dpr = 1;
  private display: DisplaySettings = { channels: [], gamma: 1, invert: false, grayscale: false };
  private rafId = 0;
  private frameNo = 0;
  private tilesDirty = true;

  private readonly opts: Required<Pick<SlideCanvasOptions, 'budgetBytes' | 'maxInflight'>> & SlideCanvasOptions;

  // Scratch uniform arrays, reused every frame.
  private uMin = new Float32Array(MAX_CHANNELS);
  private uMax = new Float32Array(MAX_CHANNELS);
  private uColor = new Float32Array(MAX_CHANNELS * 3);
  private uVisible = new Float32Array(MAX_CHANNELS);

  constructor(canvas: HTMLCanvasElement, opts: SlideCanvasOptions = {}) {
    this.canvas = canvas;
    this.opts = { budgetBytes: 192 * 1024 * 1024, maxInflight: 6, ...opts };
    canvas.addEventListener('webglcontextlost', this.onContextLost);
    canvas.addEventListener('webglcontextrestored', this.onContextRestored);
    this.initGl();
  }

  // ---------------------------------------------------------------- public API

  setSource(source: SlideSource | null): void {
    if (source && this.source && source.key === this.source.key) {
      this.source = source;
      return;
    }
    this.generation++;
    this.abortAll();
    this.clearTiles();
    this.deleteOverview();
    this.deleteViewport();
    this.source = source;
    this.tilesDirty = true;
    this.requestFrame();
  }

  setOverview(raw: RawImage | null, sourceKey: string): void {
    if (!this.source || this.source.key !== sourceKey) return;
    this.deleteOverview();
    // Upload directly to GPU and release raw CPU TypedArray immediately (saves up to 111 MB JS heap).
    if (raw) this.overview = this.uploadOverview(raw);
    this.requestFrame();
  }

  setCamera(cam: Camera): void {
    this.camera = cam;
    this.tilesDirty = true;
    this.requestFrame();
  }

  setDisplay(display: DisplaySettings): void {
    this.display = display;
    if (this.source?.viewportUrl) this.tilesDirty = true;
    this.requestFrame();
  }

  /** Synchronously start the initial viewport-rgba fetch without waiting 16 ms for rAF. */
  flushViewportNow(): void {
    if (this.destroyed || this.lost || !this.source?.viewportUrl) return;
    if (this.display.channels.length === 0 || this.viewport.width <= 1) return;
    if (this.tilesDirty) {
      this.updateWanted();
    }
  }

  resize(width: number, height: number): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    this.dpr = dpr;
    this.viewport = { width: Math.max(1, width), height: Math.max(1, height) };
    const w = Math.max(1, Math.round(width * dpr));
    const h = Math.max(1, Math.round(height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.tilesDirty = true;
    this.requestFrame();
  }

  pending(): number {
    return this.inflight.size + this.queue.length + (this.vpInflight ? 1 : 0);
  }

  destroy(): void {
    this.destroyed = true;
    cancelAnimationFrame(this.rafId);
    this.abortAll();
    this.clearTiles();
    this.deleteOverview();
    this.deleteViewport();
    for (const p of this.programs.values()) this.gl.deleteProgram(p.program);
    this.programs.clear();
    this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.onContextRestored);
  }

  // ---------------------------------------------------------------- GL setup

  private initGl(): void {
    const gl = this.canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: false,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL2 is not available');
    this.gl = gl;
    this.floatLinear = !!gl.getExtension('OES_texture_float_linear');
    this.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.vao = vao;
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    // Pre-compile the RGBA viewport shader during startup so the first slide draw pays 0 ms
    // of ANGLE/D3D11 shader compile latency instead of ~150-200 ms on first project drop.
    this.program('rgba');
  }

  private program(kind: ShaderKind): ProgramInfo {
    const existing = this.programs.get(kind);
    if (existing) return existing;
    const gl = this.gl;
    const compile = (type: number, src: string): WebGLShader => {
      const sh = gl.createShader(type);
      if (!sh) throw new Error('createShader failed');
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error(`Shader compile failed (${kind}): ${log ?? ''}`);
      }
      return sh;
    };
    const vs = compile(gl.VERTEX_SHADER, VERTEX_SRC);
    const fs = compile(gl.FRAGMENT_SHADER, fragmentSource(kind));
    const program = gl.createProgram();
    if (!program) throw new Error('createProgram failed');
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(`Program link failed (${kind}): ${gl.getProgramInfoLog(program) ?? ''}`);
    }
    const u = (name: string) => gl.getUniformLocation(program, name);
    const info: ProgramInfo = {
      program,
      uRect: u('uRect'),
      uCam: u('uCam'),
      uView: u('uView'),
      uUvRect: u('uUvRect'),
      uTex: u('uTex'),
      uSize: u('uSize'),
      uN: u('uN'),
      uMin: u('uMin'),
      uMax: u('uMax'),
      uColor: u('uColor'),
      uVisible: u('uVisible'),
      uGamma: u('uGamma'),
      uInvert: u('uInvert'),
      uGray: u('uGray'),
      uOpacity: u('uOpacity'),
    };
    this.programs.set(kind, info);
    return info;
  }

  private kindFor(raw: RawImage): ShaderKind {
    switch (raw.pixelType) {
      case PIXEL_UINT8:
        return 'u8';
      case PIXEL_UINT16:
        return 'u16';
      case PIXEL_FLOAT32:
        return this.floatLinear ? 'f32' : 'f32nearest';
      case PIXEL_FLOAT16:
        return 'f32';
      case PIXEL_RGB8:
        return 'rgb';
    }
  }

  private upload(raw: RawImage, mipmaps: boolean): { tex: WebGLTexture; kind: ShaderKind } {
    const gl = this.gl;
    const kind = this.kindFor(raw);
    const tex = gl.createTexture();
    if (!tex) throw new Error('createTexture failed');
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const { width: w, height: h } = raw;
    const layers = Math.min(raw.nChannels, MAX_CHANNELS);
    let filter: number = gl.LINEAR;
    switch (raw.pixelType) {
      case PIXEL_UINT8: {
        const data = raw.data as Uint8Array;
        gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R8, w, h, layers, 0, gl.RED, gl.UNSIGNED_BYTE, data.subarray(0, w * h * layers));
        break;
      }
      case PIXEL_UINT16: {
        const data = raw.data as Uint16Array;
        gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R16UI, w, h, layers, 0, gl.RED_INTEGER, gl.UNSIGNED_SHORT, data.subarray(0, w * h * layers));
        filter = gl.NEAREST;
        mipmaps = false;
        break;
      }
      case PIXEL_FLOAT32: {
        const data = raw.data as Float32Array;
        gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R32F, w, h, layers, 0, gl.RED, gl.FLOAT, data.subarray(0, w * h * layers));
        if (!this.floatLinear) filter = gl.NEAREST;
        mipmaps = false;
        break;
      }
      case PIXEL_FLOAT16: {
        const data = raw.data as Uint16Array;
        gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R16F, w, h, layers, 0, gl.RED, gl.HALF_FLOAT, data.subarray(0, w * h * layers));
        mipmaps = false;
        break;
      }
      case PIXEL_RGB8: {
        gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RGB8, w, h, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, raw.data as Uint8Array);
        break;
      }
    }
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, filter);
    if (mipmaps) {
      gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    } else {
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, filter);
    }
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return { tex, kind };
  }

  private uploadOverview(raw: RawImage): GpuImage | null {
    if (!this.source || raw.width > this.maxTextureSize || raw.height > this.maxTextureSize) return null;
    const { tex, kind } = this.upload(raw, true);
    const g = this.source.geometry;
    return {
      key: 'overview',
      level: -1,
      rect: { minX: 0, minY: 0, maxX: g.width, maxY: g.height },
      tex,
      kind,
      width: raw.width,
      height: raw.height,
      bytes: gpuBytes(raw),
      lastFrame: 0,
    };
  }

  // ---------------------------------------------------------------- cache

  private deleteOverview(): void {
    if (this.overview && !this.lost) this.gl.deleteTexture(this.overview.tex);
    this.overview = null;
  }

  private deleteViewport(): void {
    if (this.vpTex && !this.lost) this.gl.deleteTexture(this.vpTex);
    this.vpTex = null;
    this.vpTexW = 0;
    this.vpTexH = 0;
    this.vpImage = null;
    this.vpLastSig = '';
  }

  private clearTiles(): void {
    if (!this.lost) for (const t of this.cache.values()) this.gl.deleteTexture(t.tex);
    this.cache.clear();
    this.cacheBytes = 0;
  }

  private evict(): void {
    if (this.cacheBytes <= this.opts.budgetBytes) return;
    for (const [key, t] of this.cache) {
      if (this.cacheBytes <= this.opts.budgetBytes) break;
      if (t.lastFrame === this.frameNo) continue;
      this.gl.deleteTexture(t.tex);
      this.cache.delete(key);
      this.cacheBytes -= t.bytes;
    }
  }

  private abortAll(): void {
    for (const c of this.inflight.values()) c.abort();
    this.inflight.clear();
    this.batches = [];
    this.queue = [];
    this.vpCtrl?.abort();
    this.vpCtrl = null;
    this.vpInflight = false;
    this.vpQueued = false;
    this.opts.onPending?.(0);
  }

  // ---------------------------------------------------------------- scheduling

  private targetLevelIndex(levels: PyramidLevel[]): number {
    const effective = (this.camera.ds / Math.min(this.dpr, 1.5)) * 1.35;
    let best = 0;
    for (let i = 0; i < levels.length; i++) {
      if (levels[i].downsample <= effective) best = i;
    }
    return best;
  }

  private sortedLevels(): PyramidLevel[] {
    if (!this.source) return [];
    return [...this.source.geometry.levels].sort((a, b) => a.downsample - b.downsample);
  }

  private tileRange(level: PyramidLevel, view: ImageRect): [number, number, number, number] {
    const g = this.source!.geometry;
    const span = (n: number) => n * level.downsample;
    const tw = span(g.tileWidth);
    const th = span(g.tileHeight);
    const x0 = Math.max(0, Math.floor(view.minX / tw));
    const y0 = Math.max(0, Math.floor(view.minY / th));
    const x1 = Math.min(level.tiles_x - 1, Math.floor(view.maxX / tw));
    const y1 = Math.min(level.tiles_y - 1, Math.floor(view.maxY / th));
    return [x0, y0, x1, y1];
  }

  private tileKey(level: number, tx: number, ty: number): string {
    return `${level}/${tx}/${ty}`;
  }

  private updateWanted(): void {
    this.tilesDirty = false;
    if (!this.source || this.lost) return;
    const levels = this.sortedLevels();
    if (levels.length === 0) return;
    const target = levels[this.targetLevelIndex(levels)];
    if (this.source.viewportUrl) {
      this.updateViewport(target);
      return;
    }
    const view = visibleRect(this.camera, this.viewport);
    const [x0, y0, x1, y1] = this.tileRange(target, view);
    const g = this.source.geometry;
    const tw = g.tileWidth * target.downsample;
    const th = g.tileHeight * target.downsample;
    const wanted: TileRequest[] = [];
    const wantedKeys = new Set<string>();
    for (let ty = y0; ty <= y1; ty++) {
      for (let tx = x0; tx <= x1; tx++) {
        const key = this.tileKey(target.level, tx, ty);
        wantedKeys.add(key);
        if (this.cache.has(key) || this.inflight.has(key)) continue;
        const dx = (tx + 0.5) * tw - this.camera.cx;
        const dy = (ty + 0.5) * th - this.camera.cy;
        wanted.push({ key, level: target.level, tx, ty, dist: dx * dx + dy * dy });
      }
    }
    // Cancel requests that no longer carry any wanted tile (a batch stays alive while
    // at least one of its tiles is still needed).
    const live = new Set<AbortController>();
    for (const [key, ctrl] of this.inflight) if (wantedKeys.has(key)) live.add(ctrl);
    for (const [key, ctrl] of this.inflight) {
      if (!live.has(ctrl)) {
        ctrl.abort();
        this.inflight.delete(key);
      }
    }
    this.batches = this.batches.filter((b) => !b.ctrl.signal.aborted);
    // New tiles needed while every batch slot is busy: pre-empt the batch that has gone
    // most stale (at least half its outstanding tiles no longer visible) and re-queue the
    // rest of it, so the current view does not wait behind an old position. Batches that
    // are still mostly useful keep streaming; this avoids thrashing during a smooth pan.
    const stalest = this.source.batchUrl && wanted.length > 0 && this.batches.length >= MAX_BATCHES
      ? this.batches
          .map((b) => ({ b, stale: [...b.remaining.keys()].filter((k) => !wantedKeys.has(k)).length / Math.max(1, b.remaining.size) }))
          .sort((a, b) => b.stale - a.stale)[0]
      : undefined;
    if (stalest && stalest.stale >= 0.5) {
      const oldest = stalest.b;
      this.batches = this.batches.filter((b) => b !== oldest);
      oldest.ctrl.abort();
      for (const [key, req] of oldest.remaining) {
        if (this.inflight.get(key) === oldest.ctrl) this.inflight.delete(key);
        if (wantedKeys.has(key) && !this.cache.has(key)) {
          const dx = (req.tx + 0.5) * tw - this.camera.cx;
          const dy = (req.ty + 0.5) * th - this.camera.cy;
          wanted.push({ ...req, dist: dx * dx + dy * dy });
        }
      }
    }
    wanted.sort((a, b) => a.dist - b.dist);
    this.queue = wanted;
    this.pump();
  }

  private pump(): void {
    const src = this.source;
    if (!src) return;
    if (src.batchUrl) {
      while (this.batches.length < MAX_BATCHES && this.queue.length > 0) this.startBatch(this.queue.splice(0, BATCH_TILES));
      this.opts.onPending?.(this.pending());
      return;
    }
    while (this.inflight.size < this.opts.maxInflight && this.queue.length > 0) {
      const req = this.queue.shift()!;
      const ctrl = new AbortController();
      this.inflight.set(req.key, ctrl);
      const gen = this.generation;
      fetchBinary(src.tileUrl(req.level, req.tx, req.ty), ctrl.signal)
        .then(({ buffer }) => {
          if (gen !== this.generation || this.destroyed || this.lost) return;
          const raw = decodeRaw(buffer);
          this.insertTile(req, raw);
        })
        .catch((err: unknown) => {
          if (ctrl.signal.aborted) return;
          this.opts.onError?.(err instanceof Error ? err : new Error(String(err)));
        })
        .finally(() => {
          if (this.inflight.get(req.key) === ctrl) this.inflight.delete(req.key);
          if (gen === this.generation && !this.destroyed) {
            this.pump();
            this.opts.onPending?.(this.pending());
          }
        });
    }
    this.opts.onPending?.(this.pending());
  }

  private startBatch(reqs: TileRequest[]): void {
    const src = this.source!;
    const ctrl = new AbortController();
    const batch: Batch = { ctrl, remaining: new Map(reqs.map((r) => [r.key, r])) };
    this.batches.push(batch);
    for (const r of reqs) this.inflight.set(r.key, ctrl);
    const gen = this.generation;
    streamFrames(src.batchUrl!(reqs), ctrl.signal, (level, tx, ty, status, payload) => {
      const key = this.tileKey(level, tx, ty);
      const req = batch.remaining.get(key);
      batch.remaining.delete(key);
      if (this.inflight.get(key) === ctrl) this.inflight.delete(key);
      if (!req || gen !== this.generation || this.destroyed || this.lost) return;
      if (status === 0) this.insertTile(req, decodeRaw(payload));
      else this.opts.onError?.(new Error(new TextDecoder().decode(payload)));
      this.opts.onPending?.(this.pending());
    })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted) return;
        this.opts.onError?.(err instanceof Error ? err : new Error(String(err)));
      })
      .finally(() => {
        const i = this.batches.indexOf(batch);
        if (i >= 0) this.batches.splice(i, 1);
        for (const key of batch.remaining.keys()) if (this.inflight.get(key) === ctrl) this.inflight.delete(key);
        if (gen === this.generation && !this.destroyed) {
          // Tiles a pre-empted batch never delivered are picked up again. A failed batch is not
          // retried until the view changes (like a failed single tile), so errors cannot loop.
          if (ctrl.signal.aborted && batch.remaining.size > 0) this.tilesDirty = true;
          this.pump();
          this.requestFrame();
          this.opts.onPending?.(this.pending());
        }
      });
  }

  private insertTile(req: TileRequest, raw: RawImage): void {
    const g = this.source!.geometry;
    const level = g.levels.find((l) => l.level === req.level);
    if (!level) return;
    const { tex, kind } = this.upload(raw, false);
    const x0 = req.tx * g.tileWidth * level.downsample;
    const y0 = req.ty * g.tileHeight * level.downsample;
    const img: GpuImage = {
      key: req.key,
      level: req.level,
      rect: {
        minX: x0,
        minY: y0,
        maxX: Math.min(g.width, x0 + raw.width * level.downsample),
        maxY: Math.min(g.height, y0 + raw.height * level.downsample),
      },
      tex,
      kind,
      width: raw.width,
      height: raw.height,
      bytes: gpuBytes(raw),
      lastFrame: 0,
    };
    const old = this.cache.get(req.key);
    if (old) {
      this.gl.deleteTexture(old.tex);
      this.cacheBytes -= old.bytes;
    }
    this.cache.set(req.key, img);
    this.cacheBytes += img.bytes;
    this.evict();
    this.requestFrame();
  }

  // ---------------------------------------------------------------- render

  private requestFrame(): void {
    if (this.rafId || this.destroyed) return;
    this.rafId = requestAnimationFrame(() => {
      this.rafId = 0;
      if (this.tilesDirty) this.updateWanted();
      this.render();
    });
  }

  private updateViewport(target: PyramidLevel): void {
    const src = this.source;
    if (!src?.viewportUrl || this.lost || this.destroyed || this.display.channels.length === 0) return;
    const g = src.geometry;
    // When zoomed out to overview level (and within GPU channel limit), the GPU overview texture
    // renders at 0 ms with live B&C uniforms — skip network ONLY when the overview texture is at
    // least as sharp as the current screen demand (so downsampled overviews or single-level images
    // seamlessly fall through to full-resolution viewport-rgba as soon as the user zooms in).
    const ov = this.overview;
    const ovLevel = src.overviewLevel !== undefined ? g.levels.find((l) => l.level === src.overviewLevel) : undefined;
    const ovFullRes = !!ov && !!ovLevel && ov.width >= ovLevel.width && ov.height >= ovLevel.height;
    const effDprCheck = Math.min(this.dpr, 1.5);
    const ovDs = ov ? Math.max(g.width / Math.max(1, ov.width), g.height / Math.max(1, ov.height)) : Infinity;
    const ovSharpEnough = ovFullRes || (!!ov && this.camera.ds / effDprCheck >= ovDs * 0.95);
    if (
      ov &&
      src.overviewLevel !== undefined &&
      target.level === src.overviewLevel &&
      ovSharpEnough &&
      this.display.channels.length <= MAX_CHANNELS
    ) {
      this.vpImage = null;
      this.vpLastSig = '';
      this.vpQueued = false;
      return;
    }
    const view = visibleRect(this.camera, this.viewport);
    const ix0 = Math.max(0, view.minX);
    const iy0 = Math.max(0, view.minY);
    const ix1 = Math.min(g.width, view.maxX);
    const iy1 = Math.min(g.height, view.maxY);
    if (ix1 <= ix0 || iy1 <= iy0) return;

    const ds = target.downsample;
    const x0 = Math.max(0, Math.floor(ix0 / ds));
    const y0 = Math.max(0, Math.floor(iy0 / ds));
    const x1 = Math.min(target.width, Math.ceil(ix1 / ds));
    const y1 = Math.min(target.height, Math.ceil(iy1 / ds));
    const lw = Math.max(1, x1 - x0);
    const lh = Math.max(1, y1 - y0);

    const effDpr = Math.min(this.dpr, 1.5);
    const rawOutW = Math.ceil(((lw * ds) / this.camera.ds) * effDpr);
    const rawOutH = Math.ceil(((lh * ds) / this.camera.ds) * effDpr);
    // Never upsample on CPU when zoomed > 1:1; let WebGL2 GPU upsample natively!
    const outW = Math.max(1, Math.min(4096, this.maxTextureSize, lw, rawOutW));
    const outH = Math.max(1, Math.min(4096, this.maxTextureSize, lh, rawOutH));

    const url = src.viewportUrl({
      level: target.level,
      x: x0,
      y: y0,
      w: lw,
      h: lh,
      outW,
      outH,
      display: this.display,
    });
    if (url === this.vpLastSig && this.vpImage) return;
    if (this.vpInflight) {
      this.vpQueued = true;
      return;
    }
    this.vpInflight = true;
    this.vpQueued = false;
    this.vpLastSig = url;
    const ctrl = new AbortController();
    this.vpCtrl = ctrl;
    const gen = this.generation;
    const srcKey = src.key;
    const imgRect: ImageRect = {
      minX: x0 * ds,
      minY: y0 * ds,
      maxX: Math.min(g.width, x1 * ds),
      maxY: Math.min(g.height, y1 * ds),
    };
    this.opts.onPending?.(this.pending());
    fetchBinary(url, ctrl.signal)
      .then(({ buffer }) => {
        if (gen !== this.generation || this.destroyed || this.lost || buffer.byteLength < 16) return;
        const dv = new DataView(buffer);
        const w = dv.getUint32(0, true);
        const h = dv.getUint32(4, true);
        const lvl = dv.getUint32(12, true);
        if (w <= 0 || h <= 0 || 16 + w * h * 4 > buffer.byteLength) return;
        const pixels = new Uint8Array(buffer, 16, w * h * 4);
        this.uploadViewport(pixels, w, h, imgRect, lvl);
        // Paint immediately (synchronously) instead of waiting up to 16.7 ms for next rAF!
        if (this.rafId) {
          cancelAnimationFrame(this.rafId);
          this.rafId = 0;
        }
        this.render();
        if (this.vpPaintedKey !== srcKey) {
          this.vpPaintedKey = srcKey;
          this.opts.onFirstViewport?.(srcKey);
        }
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted) return;
        this.vpLastSig = '';
        this.opts.onError?.(err instanceof Error ? err : new Error(String(err)));
      })
      .finally(() => {
        if (this.vpCtrl === ctrl) {
          this.vpCtrl = null;
          this.vpInflight = false;
        }
        if (gen === this.generation && !this.destroyed) {
          this.opts.onPending?.(this.pending());
          if (this.vpQueued && !this.vpInflight) {
            this.vpQueued = false;
            const lvls = this.sortedLevels();
            if (lvls.length > 0) this.updateViewport(lvls[this.targetLevelIndex(lvls)]);
          }
        }
      });
  }

  private uploadViewport(pixels: Uint8Array, w: number, h: number, rect: ImageRect, level: number): void {
    const gl = this.gl;
    if (!this.vpTex) {
      const tex = gl.createTexture();
      if (!tex) return;
      this.vpTex = tex;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this.vpTex);
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    if (w === this.vpTexW && h === this.vpTexH) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      this.vpTexW = w;
      this.vpTexH = h;
    }
    this.vpImage = { rect, width: w, height: h, level };
  }

  private render(): void {
    if (this.lost || this.destroyed) return;
    const gl = this.gl;
    this.frameNo++;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(BG[0], BG[1], BG[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.source) return;
    gl.bindVertexArray(this.vao);

    const prepared = new Set<ShaderKind>();
    const view = visibleRect(this.camera, this.viewport);
    const draw = (img: GpuImage) => {
      if (!rectsIntersect(img.rect, view)) return;
      const p = this.program(img.kind);
      gl.useProgram(p.program);
      if (!prepared.has(img.kind)) {
        this.applyUniforms(p);
        prepared.add(img.kind);
      }
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, img.tex);
      gl.uniform4f(p.uRect, img.rect.minX, img.rect.minY, img.rect.maxX, img.rect.maxY);
      if (img.level === -1) {
        gl.uniform4f(p.uUvRect, 0, 0, 1, 1);
      } else {
        // Clip UV to the part of the tile inside the image bounds.
        const lvl = this.source!.geometry.levels.find((l) => l.level === img.level)!;
        const u1 = (img.rect.maxX - img.rect.minX) / (img.width * lvl.downsample);
        const v1 = (img.rect.maxY - img.rect.minY) / (img.height * lvl.downsample);
        gl.uniform4f(p.uUvRect, 0, 0, Math.min(1, u1), Math.min(1, v1));
      }
      if (p.uSize) gl.uniform2i(p.uSize, img.width, img.height);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      img.lastFrame = this.frameNo;
    };

    if (this.overview) draw(this.overview);

    if (this.vpTex && this.vpImage && rectsIntersect(this.vpImage.rect, view)) {
      const p = this.program('rgba');
      gl.useProgram(p.program);
      gl.uniform3f(p.uCam, this.camera.cx, this.camera.cy, this.camera.ds);
      gl.uniform2f(p.uView, this.viewport.width, this.viewport.height);
      gl.uniform1i(p.uTex, 0);
      gl.uniform1f(p.uOpacity, 1);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.vpTex);
      gl.uniform4f(p.uRect, this.vpImage.rect.minX, this.vpImage.rect.minY, this.vpImage.rect.maxX, this.vpImage.rect.maxY);
      gl.uniform4f(p.uUvRect, 0, 0, 1, 1);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    const levels = this.sortedLevels();
    const targetIdx = this.targetLevelIndex(levels);
    for (let i = levels.length - 1; i >= targetIdx; i--) {
      const level = levels[i];
      const [x0, y0, x1, y1] = this.tileRange(level, view);
      for (let ty = y0; ty <= y1; ty++) {
        for (let tx = x0; tx <= x1; tx++) {
          const key = this.tileKey(level.level, tx, ty);
          const t = this.cache.get(key);
          if (!t) continue;
          draw(t);
          // LRU touch
          this.cache.delete(key);
          this.cache.set(key, t);
        }
      }
    }
  }

  private applyUniforms(p: ProgramInfo): void {
    const gl = this.gl;
    const d = this.display;
    const n = Math.min(d.channels.length, MAX_CHANNELS);
    for (let i = 0; i < MAX_CHANNELS; i++) {
      const c = d.channels[i];
      if (c && i < n) {
        const [r, g, b] = parseHexColor(c.color);
        this.uMin[i] = c.min;
        this.uMax[i] = c.max;
        this.uColor[i * 3] = r;
        this.uColor[i * 3 + 1] = g;
        this.uColor[i * 3 + 2] = b;
        this.uVisible[i] = c.visible ? 1 : 0;
      } else {
        this.uMin[i] = 0;
        this.uMax[i] = 1;
        this.uVisible[i] = 0;
      }
    }
    gl.uniform3f(p.uCam, this.camera.cx, this.camera.cy, this.camera.ds);
    gl.uniform2f(p.uView, this.viewport.width, this.viewport.height);
    gl.uniform1i(p.uTex, 0);
    gl.uniform1i(p.uN, n);
    gl.uniform1fv(p.uMin, this.uMin);
    gl.uniform1fv(p.uMax, this.uMax);
    gl.uniform3fv(p.uColor, this.uColor);
    gl.uniform1fv(p.uVisible, this.uVisible);
    gl.uniform1f(p.uGamma, d.gamma > 0 ? 1 / d.gamma : 1);
    gl.uniform1i(p.uInvert, d.invert ? 1 : 0);
    gl.uniform1i(p.uGray, d.grayscale ? 1 : 0);
    gl.uniform1f(p.uOpacity, 1);
  }

  // ---------------------------------------------------------------- context loss

  private onContextLost = (e: Event): void => {
    e.preventDefault();
    this.lost = true;
    this.generation++;
    for (const c of this.inflight.values()) c.abort();
    this.inflight.clear();
    this.batches = [];
    this.queue = [];
    this.vpCtrl?.abort();
    this.vpCtrl = null;
    this.vpInflight = false;
    this.vpQueued = false;
    this.vpTex = null;
    this.vpTexW = 0;
    this.vpTexH = 0;
    this.vpImage = null;
    this.vpLastSig = '';
    this.cache.clear();
    this.cacheBytes = 0;
    this.overview = null;
    this.programs.clear();
  };

  private onContextRestored = (): void => {
    this.lost = false;
    this.initGl();
    this.opts.onContextRestored?.();
    this.tilesDirty = true;
    this.requestFrame();
  };
}
