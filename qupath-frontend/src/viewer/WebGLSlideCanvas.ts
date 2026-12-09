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
    cachedOnly?: boolean;
    display: DisplaySettings;
  }) => string;
  /** 1-shot planar Float16/U8/U16/RGB8 raw viewport for 0 ms GPU Brightness & Contrast at 1:1 zoom. */
  viewportRawUrl?: (p: { level: number; x: number; y: number; w: number; h: number; outW: number; outH: number }) => string;
}

export type InteractionMode = 'idle' | 'zoom' | 'pan';

interface ViewportLayer {
  tex: WebGLTexture;
  texW: number;
  texH: number;
  w: number;
  h: number;
  rect: ImageRect;
  level: number;
  ds: number;
  crisp: boolean;
  displaySig: string;
  lastUsed: number;
}

interface ViewportInflightMeta {
  level: number;
  rect: ImageRect;
  ds: number;
  cachedOnly: boolean;
  crisp: boolean;
  displaySig: string;
}

const MAX_VP_LAYERS = 6;

// Exclude `gamma` and `invert` from viewport texture invalidation: both are applied post-composite
// directly in the `'rgba'` WebGL2 shader (exact parity with Rust `pack_f32_rgb_body`, 0 ms / 0 MB!).
function computeDisplaySig(d: DisplaySettings): string {
  let s = `${d.grayscale ? 1 : 0}`;
  for (let i = 0; i < d.channels.length; i++) {
    const c = d.channels[i];
    if (!c.visible) continue;
    s += `;${c.index ?? i}:${c.min}:${c.max}:${c.color}`;
  }
  return s;
}

function rectOverlapRatio(a: ImageRect, b: ImageRect): number {
  const ix0 = Math.max(a.minX, b.minX);
  const iy0 = Math.max(a.minY, b.minY);
  const ix1 = Math.min(a.maxX, b.maxX);
  const iy1 = Math.min(a.maxY, b.maxY);
  if (ix1 <= ix0 || iy1 <= iy0) return 0;
  const inter = (ix1 - ix0) * (iy1 - iy0);
  const areaA = Math.max(1, (a.maxX - a.minX) * (a.maxY - a.minY));
  return inter / areaA;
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
  uUvMax: WebGLUniformLocation | null;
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

  // Multi-layer GPU RGBA8 viewport stack (up to 6 reusable bucketed textures across zoom levels
  // and recent panned regions: zero texImage2D reallocation jitter, instant zoom-out & pan-back).
  private vpLayers: ViewportLayer[] = [];
  private vpUseTick = 0;
  private vpCtrl: AbortController | null = null;
  private vpInflight = false;
  private vpInflightMeta: ViewportInflightMeta | null = null;
  private vpQueued = false;
  private vpLastSig = '';
  private vpLastMissSig = '';
  private vpPaintedKey = '';
  private lastReportedPending = 0;

  private interactionMode: InteractionMode = 'idle';
  private targetCamera: Camera | null = null;
  private displaySig = '';
  private lastDisplayChangeAt = 0;
  private displayBurst = false;
  private displaySettleTimer = 0;

  // Live GPU raw multi-channel viewport texture (F16/U8/U16/RGB8) for 0 ms / 0 network B&C edits
  // at any zoom level (including 1:1). Freed immediately when B&C closes or slide changes.
  private bcActive = false;
  private rawViewport: (GpuImage & { ds: number }) | null = null;
  private rawVpCtrl: AbortController | null = null;
  private rawVpSig = '';
  private rawVpInflight = false;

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

  setCamera(cam: Camera, deferRender = false): void {
    this.camera = cam;
    this.tilesDirty = true;
    if (!deferRender) this.requestFrame();
  }

  /** Inform the canvas whether the Brightness/Contrast panel is open so we can pre-warm a live
   *  multi-channel GPU viewport texture for 0 ms / 0 network Channel Min/Max/Visibility/Auto/Reset. */
  setBcActive(active: boolean): void {
    if (active === this.bcActive) return;
    this.bcActive = active;
    if (!active) {
      this.deleteRawViewport();
      this.tilesDirty = true;
      this.requestFrame();
      return;
    }
    this.maybeRequestRawViewport();
  }

  /** Inform the canvas whether the user is actively zooming/panning or settled (`idle`). */
  setInteraction(mode: InteractionMode, targetCam?: Camera): void {
    const prev = this.interactionMode;
    this.interactionMode = mode;
    this.targetCamera = mode === 'zoom' && targetCam ? targetCam : null;
    if (mode === 'idle') {
      this.vpLastMissSig = '';
      if (prev !== 'idle') {
        this.tilesDirty = true;
        this.flushViewportNow();
        if (this.bcActive) this.maybeRequestRawViewport();
      }
    } else if (targetCam || prev !== mode) {
      this.tilesDirty = true;
    }
  }

  /** Synchronously update scheduling and render in the caller's unified rAF callback (zero tearing). */
  renderNow(): void {
    if (this.destroyed || this.lost) return;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    if (this.tilesDirty) this.updateWanted();
    this.render();
  }

  setDisplay(display: DisplaySettings): void {
    this.display = display;
    const nextSig = computeDisplaySig(display);
    if (nextSig !== this.displaySig) {
      const now = performance.now();
      const rapid = this.displaySig !== '' && now - this.lastDisplayChangeAt < 180;
      this.lastDisplayChangeAt = now;
      this.displaySig = nextSig;
      this.vpLastSig = '';
      this.vpLastMissSig = '';
      if (this.isRawViewportCoveringCurrent()) {
        // Live GPU multi-channel viewport already covers this screen — composite on GPU in 0.2 ms
        // with 0 HTTP requests and 0 MB transferred!
        window.clearTimeout(this.displaySettleTimer);
        this.displaySettleTimer = 0;
        this.displayBurst = false;
      } else if (
        this.bcActive &&
        this.source?.viewportRawUrl &&
        display.channels.length <= MAX_CHANNELS &&
        this.needsZoomedRaw() &&
        this.maybeRequestRawViewport()
      ) {
        // Fetch ONE raw F16 viewport (~20 ms) while overview composites live on GPU; every subsequent
        // B&C drag tick, checkbox toggle, Auto, Reset, and Grayscale will hit 0 ms GPU directly.
        window.clearTimeout(this.displaySettleTimer);
        this.displaySettleTimer = 0;
        this.displayBurst = false;
      } else if (this.source?.viewportUrl) {
        if (rapid) {
          this.displayBurst = true;
          window.clearTimeout(this.displaySettleTimer);
          this.displaySettleTimer = window.setTimeout(() => {
            this.displaySettleTimer = 0;
            this.displayBurst = false;
            this.vpLastMissSig = '';
            this.tilesDirty = true;
            this.flushViewportNow();
          }, 85);
        } else {
          window.clearTimeout(this.displaySettleTimer);
          this.displaySettleTimer = 0;
          this.displayBurst = false;
        }
        this.tilesDirty = true;
      }
    }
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
    const vpBusy = this.vpInflight && !(this.vpInflightMeta?.cachedOnly ?? false) ? 1 : 0;
    return this.inflight.size + this.queue.length + vpBusy;
  }

  private emitPending(): void {
    const n = this.pending();
    if (n !== this.lastReportedPending) {
      this.lastReportedPending = n;
      this.opts.onPending?.(n);
    }
  }

  destroy(): void {
    this.destroyed = true;
    cancelAnimationFrame(this.rafId);
    window.clearTimeout(this.displaySettleTimer);
    this.displaySettleTimer = 0;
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
      uUvMax: u('uUvMax'),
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

  private deleteRawViewport(): void {
    this.rawVpCtrl?.abort();
    this.rawVpCtrl = null;
    this.rawVpInflight = false;
    this.rawVpSig = '';
    if (this.rawViewport && !this.lost) this.gl.deleteTexture(this.rawViewport.tex);
    this.rawViewport = null;
  }

  private deleteViewport(): void {
    if (!this.lost) {
      for (const l of this.vpLayers) this.gl.deleteTexture(l.tex);
    }
    this.vpLayers = [];
    this.vpInflightMeta = null;
    this.vpLastSig = '';
    this.vpLastMissSig = '';
    this.deleteRawViewport();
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
    this.vpInflightMeta = null;
    this.vpQueued = false;
    this.vpLastMissSig = '';
    this.rawVpCtrl?.abort();
    this.rawVpCtrl = null;
    this.rawVpInflight = false;
    this.rawVpSig = '';
    this.interactionMode = 'idle';
    this.targetCamera = null;
    this.emitPending();
  }

  // ---------------------------------------------------------------- scheduling

  private targetLevelIndex(levels: PyramidLevel[], cam: Camera = this.camera, interacting = false): number {
    const effDpr = Math.min(this.dpr, 1.5);
    const effective = (cam.ds / effDpr) * 1.65;
    let best = 0;
    for (let i = 0; i < levels.length; i++) {
      if (levels[i].downsample <= effective) best = i;
    }
    // Tile-budget guard: never drop onto a finer pyramid level whose visible viewport would
    // span > 24 tiles while moving (> 48 settled) when a coarser pyramid level exists.
    if (this.source && levels.length > 1) {
      const view = visibleRect(cam, this.viewport);
      const budget = interacting ? 24 : 48;
      while (best < levels.length - 1) {
        const [x0, y0, x1, y1] = this.tileRange(levels[best], view);
        const nTiles = Math.max(0, x1 - x0 + 1) * Math.max(0, y1 - y0 + 1);
        if (nTiles <= budget) break;
        best++;
      }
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
    if (this.source.viewportUrl) {
      const interacting = this.interactionMode !== 'idle';
      const fetchCam = this.interactionMode === 'zoom' && this.targetCamera ? this.targetCamera : this.camera;
      const target = levels[this.targetLevelIndex(levels, fetchCam, interacting)];
      this.updateViewport(target, fetchCam, false);
      return;
    }
    const target = levels[this.targetLevelIndex(levels)];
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
      this.emitPending();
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
            this.emitPending();
          }
        });
    }
    this.emitPending();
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
      this.emitPending();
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
          this.emitPending();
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

  private isViewCovered(ix0: number, iy0: number, ix1: number, iy1: number, desiredDs: number, requireCrisp: boolean): boolean {
    const sig = this.displaySig;
    const tol = 1.5;
    const maxDs = desiredDs * (requireCrisp ? 1.12 : 1.18);
    for (const l of this.vpLayers) {
      if (l.displaySig !== sig) continue;
      if (requireCrisp && !l.crisp && l.ds > desiredDs * 1.05) continue;
      if (l.ds > maxDs) continue;
      if (l.rect.minX <= ix0 + tol && l.rect.maxX >= ix1 - tol && l.rect.minY <= iy0 + tol && l.rect.maxY >= iy1 - tol) {
        return true;
      }
    }
    return false;
  }

  private needsZoomedRaw(): boolean {
    const src = this.source;
    if (!src) return false;
    const g = src.geometry;
    const ov = this.overview;
    if (!ov || src.overviewLevel === undefined) return true;
    const ovLevel = g.levels.find((l) => l.level === src.overviewLevel);
    const ovFullRes = !!ovLevel && ov.width >= ovLevel.width && ov.height >= ovLevel.height;
    const effDpr = Math.min(this.dpr, 1.5);
    const ovDs = Math.max(g.width / Math.max(1, ov.width), g.height / Math.max(1, ov.height));
    const ovSharpEnough = ovFullRes || this.camera.ds / effDpr >= ovDs * 0.95;
    const lvls = this.sortedLevels();
    const target = lvls.length > 0 ? lvls[this.targetLevelIndex(lvls, this.camera, false)] : undefined;
    return !(target && target.level === src.overviewLevel && ovSharpEnough);
  }

  private isRawViewportCovering(ix0: number, iy0: number, ix1: number, iy1: number, desiredDs: number): boolean {
    const rv = this.rawViewport;
    if (!rv) return false;
    if (rv.ds > desiredDs * 2.05) return false;
    const tol = 2.0;
    return rv.rect.minX <= ix0 + tol && rv.rect.maxX >= ix1 - tol && rv.rect.minY <= iy0 + tol && rv.rect.maxY >= iy1 - tol;
  }

  private isRawViewportCoveringCurrent(): boolean {
    const src = this.source;
    if (!src || !this.rawViewport) return false;
    const g = src.geometry;
    const view = visibleRect(this.camera, this.viewport);
    const visX0 = Math.max(0, view.minX);
    const visY0 = Math.max(0, view.minY);
    const visX1 = Math.min(g.width, view.maxX);
    const visY1 = Math.min(g.height, view.maxY);
    if (visX1 <= visX0 || visY1 <= visY0) return false;
    const lvls = this.sortedLevels();
    const target = lvls.length > 0 ? lvls[this.targetLevelIndex(lvls, this.camera, false)] : undefined;
    const desiredDs = Math.max(target?.downsample ?? 1, this.camera.ds);
    return this.isRawViewportCovering(visX0, visY0, visX1, visY1, desiredDs);
  }

  private maybeRequestRawViewport(): boolean {
    const src = this.source;
    if (!src?.viewportRawUrl || this.lost || this.destroyed || this.interactionMode !== 'idle') return false;
    if (this.display.channels.length === 0 || this.display.channels.length > MAX_CHANNELS || this.viewport.width <= 1) return false;
    if (!this.needsZoomedRaw()) return false;
    const lvls = this.sortedLevels();
    if (lvls.length === 0) return false;
    const target = lvls[this.targetLevelIndex(lvls, this.camera, false)];
    const g = src.geometry;
    const view = visibleRect(this.camera, this.viewport);
    const visX0 = Math.max(0, view.minX);
    const visY0 = Math.max(0, view.minY);
    const visX1 = Math.min(g.width, view.maxX);
    const visY1 = Math.min(g.height, view.maxY);
    if (visX1 <= visX0 || visY1 <= visY0) return false;
    const ds = target.downsample;
    const desiredDs = Math.max(ds, this.camera.ds);
    if (this.isRawViewportCovering(visX0, visY0, visX1, visY1, desiredDs)) return true;

    const x0 = Math.max(0, Math.floor(visX0 / ds));
    const y0 = Math.max(0, Math.floor(visY0 / ds));
    const x1 = Math.min(target.width, Math.ceil(visX1 / ds));
    const y1 = Math.min(target.height, Math.ceil(visY1 / ds));
    const lw = Math.max(1, x1 - x0);
    const lh = Math.max(1, y1 - y0);
    const [tx0, ty0, tx1, ty1] = this.tileRange(target, { minX: x0 * ds, minY: y0 * ds, maxX: x1 * ds, maxY: y1 * ds });
    if ((tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 64) return false;

    // Keep raw multi-channel payload <= 10 MiB (~40-55 ms initial load, 0 ms live GPU B&C edits
    // thereafter!) by scaling dimensions to both a 1024px edge cap and a 10 MiB pixel budget.
    const rawOutW = Math.ceil((lw * ds) / this.camera.ds);
    const rawOutH = Math.ceil((lh * ds) / this.camera.ds);
    let outW = Math.max(1, Math.min(1024, this.maxTextureSize, lw, rawOutW));
    let outH = Math.max(1, Math.min(1024, this.maxTextureSize, lh, rawOutH));
    const maxDim = Math.max(outW, outH);
    if (maxDim > 1024) {
      const sc = 1024 / maxDim;
      outW = Math.max(1, Math.round(outW * sc));
      outH = Math.max(1, Math.round(outH * sc));
    }
    const maxPix = Math.floor((10 * 1024 * 1024) / Math.max(1, this.display.channels.length * 2));
    if (outW * outH > maxPix && maxPix > 0) {
      const sc = Math.sqrt(maxPix / (outW * outH));
      outW = Math.max(1, Math.round(outW * sc));
      outH = Math.max(1, Math.round(outH * sc));
    }

    const sig = `${target.level}:${x0},${y0},${lw},${lh}:${outW}x${outH}`;
    if (this.rawVpInflight && sig === this.rawVpSig) return true;
    this.rawVpCtrl?.abort();
    const ctrl = new AbortController();
    this.rawVpCtrl = ctrl;
    this.rawVpSig = sig;
    this.rawVpInflight = true;
    const gen = this.generation;
    const rect: ImageRect = { minX: x0 * ds, minY: y0 * ds, maxX: x1 * ds, maxY: y1 * ds };
    const url = src.viewportRawUrl({ level: target.level, x: x0, y: y0, w: lw, h: lh, outW, outH });

    fetchBinary(url, ctrl.signal)
      .then(({ buffer }) => {
        if (gen !== this.generation || this.destroyed || this.lost || ctrl.signal.aborted || !this.bcActive) return;
        const raw = decodeRaw(buffer);
        const { tex, kind } = this.upload(raw, false);
        if (this.rawViewport) this.gl.deleteTexture(this.rawViewport.tex);
        const effDs = Math.max((rect.maxX - rect.minX) / Math.max(1, raw.width), (rect.maxY - rect.minY) / Math.max(1, raw.height));
        this.rawViewport = {
          key: 'raw-vp',
          level: -1,
          rect,
          tex,
          kind,
          width: raw.width,
          height: raw.height,
          bytes: gpuBytes(raw),
          lastFrame: 0,
          ds: effDs,
        };
        this.requestFrame();
      })
      .catch(() => {
        /* non-fatal: RGBA8 viewport fallback still works */
      })
      .finally(() => {
        if (this.rawVpCtrl === ctrl) {
          this.rawVpCtrl = null;
          this.rawVpInflight = false;
        }
      });
    return true;
  }

  private updateViewport(target: PyramidLevel, fetchCam: Camera, forceFullOnPanMiss: boolean): void {
    const src = this.source;
    if (!src?.viewportUrl || this.lost || this.destroyed || this.display.channels.length === 0) return;
    const g = src.geometry;
    const mode = this.interactionMode;
    const displayDragging = this.displayBurst;
    const interacting = mode !== 'idle' || displayDragging;

    // When zoomed out to overview level (and within GPU channel limit), the GPU overview texture
    // renders at 0 ms with live B&C uniforms — skip network ONLY when the overview texture is at
    // least as sharp as the current screen demand. Keep cached vpLayers intact so zooming back in
    // hits VRAM immediately.
    const ov = this.overview;
    const ovLevel = src.overviewLevel !== undefined ? g.levels.find((l) => l.level === src.overviewLevel) : undefined;
    const ovFullRes = !!ov && !!ovLevel && ov.width >= ovLevel.width && ov.height >= ovLevel.height;
    const effDpr = Math.min(this.dpr, 1.5);
    const ovDs = ov ? Math.max(g.width / Math.max(1, ov.width), g.height / Math.max(1, ov.height)) : Infinity;
    const ovSharpEnough = ovFullRes || (!!ov && fetchCam.ds / effDpr >= ovDs * 0.95);
    if (
      ov &&
      src.overviewLevel !== undefined &&
      target.level === src.overviewLevel &&
      ovSharpEnough &&
      this.display.channels.length <= MAX_CHANNELS
    ) {
      this.vpQueued = false;
      return;
    }

    const view = visibleRect(fetchCam, this.viewport);
    const visX0 = Math.max(0, view.minX);
    const visY0 = Math.max(0, view.minY);
    const visX1 = Math.min(g.width, view.maxX);
    const visY1 = Math.min(g.height, view.maxY);
    if (visX1 <= visX0 || visY1 <= visY0) return;

    const ds = target.downsample;
    const resScale = mode === 'zoom' ? 0.62 : mode === 'pan' ? 0.68 : displayDragging ? 0.60 : effDpr;
    const desiredDs = Math.max(ds, fetchCam.ds / resScale);

    // Zero-network fast path: if our multi-layer GPU stack OR live raw B&C viewport already covers
    // this viewport at sufficient sharpness, skip HTTP!
    if (this.isViewCovered(visX0, visY0, visX1, visY1, desiredDs, !interacting)) {
      this.vpQueued = false;
      return;
    }
    if (this.bcActive && !interacting) {
      if (this.isRawViewportCovering(visX0, visY0, visX1, visY1, Math.max(ds, fetchCam.ds))) {
        this.vpQueued = false;
        return;
      }
      this.maybeRequestRawViewport();
    }

    // Add 12% overscan on settled zoomed-in viewports (bounded by tile budget & texture size)
    // so subsequent small pans and small zoom-outs are 0-network, 120 fps GPU transforms!
    let ix0 = visX0;
    let iy0 = visY0;
    let ix1 = visX1;
    let iy1 = visY1;
    if (!interacting && (visX0 > 0 || visY0 > 0 || visX1 < g.width || visY1 < g.height)) {
      const padX = (visX1 - visX0) * 0.12;
      const padY = (visY1 - visY0) * 0.12;
      const ox0 = Math.max(0, visX0 - padX);
      const oy0 = Math.max(0, visY0 - padY);
      const ox1 = Math.min(g.width, visX1 + padX);
      const oy1 = Math.min(g.height, visY1 + padY);
      const [tx0, ty0, tx1, ty1] = this.tileRange(target, { minX: ox0, minY: oy0, maxX: ox1, maxY: oy1 });
      const nTiles = Math.max(0, tx1 - tx0 + 1) * Math.max(0, ty1 - ty0 + 1);
      const estW = Math.ceil(((ox1 - ox0) / fetchCam.ds) * effDpr);
      const estH = Math.ceil(((oy1 - oy0) / fetchCam.ds) * effDpr);
      if (nTiles <= 48 && estW <= 2560 && estH <= 2048) {
        ix0 = ox0;
        iy0 = oy0;
        ix1 = ox1;
        iy1 = oy1;
      }
    }

    const x0 = Math.max(0, Math.floor(ix0 / ds));
    const y0 = Math.max(0, Math.floor(iy0 / ds));
    const x1 = Math.min(target.width, Math.ceil(ix1 / ds));
    const y1 = Math.min(target.height, Math.ceil(iy1 / ds));
    const lw = Math.max(1, x1 - x0);
    const lh = Math.max(1, y1 - y0);

    const rawOutW = Math.ceil(((lw * ds) / fetchCam.ds) * resScale);
    const rawOutH = Math.ceil(((lh * ds) / fetchCam.ds) * resScale);
    // Never upsample on CPU when zoomed > 1:1; let WebGL2 GPU upsample natively!
    const outW = Math.max(1, Math.min(4096, this.maxTextureSize, lw, rawOutW));
    const outH = Math.max(1, Math.min(4096, this.maxTextureSize, lh, rawOutH));

    // During wheel zoom or rapid B&C slider drag, strictly use cached_only=1 so cold SMB tiles
    // never stall motion; warm tiles update in ~3 ms and settled frames load once crisp.
    const cachedOnly = mode === 'zoom' || displayDragging || (mode === 'pan' && !forceFullOnPanMiss);
    const crisp = !interacting;
    const curDispSig = this.displaySig;
    const imgRect: ImageRect = {
      minX: x0 * ds,
      minY: y0 * ds,
      maxX: Math.min(g.width, x1 * ds),
      maxY: Math.min(g.height, y1 * ds),
    };

    // Always request linear non-inverted RGBA from server; `uInvert` and `uGamma` run live in GPU shader.
    const url = src.viewportUrl({
      level: target.level,
      x: x0,
      y: y0,
      w: lw,
      h: lh,
      outW,
      outH,
      cachedOnly,
      display: {
        channels: this.display.channels,
        gamma: 1,
        invert: false,
        grayscale: this.display.grayscale,
      },
    });
    if (url === this.vpLastSig || (cachedOnly && url === this.vpLastMissSig)) return;

    if (this.vpInflight) {
      const m = this.vpInflightMeta;
      const shouldAbort =
        !m ||
        m.displaySig !== curDispSig ||
        (crisp && !m.crisp) ||
        m.level !== target.level ||
        rectOverlapRatio(imgRect, m.rect) < 0.55 ||
        Math.abs(Math.log(Math.max(1e-6, desiredDs) / Math.max(1e-6, m.ds))) > 0.45;
      if (!shouldAbort) {
        this.vpQueued = true;
        return;
      }
      this.vpCtrl?.abort();
      this.vpCtrl = null;
      this.vpInflight = false;
      this.vpInflightMeta = null;
    }

    this.vpInflight = true;
    this.vpInflightMeta = {
      level: target.level,
      rect: imgRect,
      ds: desiredDs,
      cachedOnly,
      crisp,
      displaySig: curDispSig,
    };
    this.vpQueued = false;
    this.vpLastSig = url;
    const ctrl = new AbortController();
    this.vpCtrl = ctrl;
    const gen = this.generation;
    const srcKey = src.key;
    this.emitPending();
    fetchBinary(url, ctrl.signal)
      .then(({ buffer, status }) => {
        if (gen !== this.generation || this.destroyed || this.lost) return;
        if (status === 204 || buffer.byteLength < 16) {
          this.vpLastSig = '';
          if (cachedOnly) this.vpLastMissSig = url;
          // During pan drag, a cold cache miss falls back once to an abortable full fetch so
          // panning into unvisited SMB areas still fills in smoothly.
          if (this.interactionMode === 'pan' && cachedOnly && !forceFullOnPanMiss) {
            if (this.vpCtrl === ctrl) {
              this.vpCtrl = null;
              this.vpInflight = false;
              this.vpInflightMeta = null;
            }
            const lvls = this.sortedLevels();
            if (lvls.length > 0) {
              this.updateViewport(lvls[this.targetLevelIndex(lvls, this.camera, true)], this.camera, true);
            }
          }
          return;
        }
        const dv = new DataView(buffer);
        const w = dv.getUint32(0, true);
        const h = dv.getUint32(4, true);
        const lvl = dv.getUint32(12, true);
        if (w <= 0 || h <= 0 || 16 + w * h * 4 > buffer.byteLength) return;
        const pixels = new Uint8Array(buffer, 16, w * h * 4);
        this.uploadViewport(pixels, w, h, imgRect, lvl, crisp, curDispSig);
        if (this.interactionMode === 'idle') {
          // Idle (initial slide step or settled crisp frame): paint immediately so slide
          // stepping pays 0 ms of rAF wait.
          if (this.rafId) {
            cancelAnimationFrame(this.rafId);
            this.rafId = 0;
          }
          this.render();
        } else {
          // Actively animating: let the unified rAF present the uploaded texture cleanly.
          this.requestFrame();
        }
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
          this.vpInflightMeta = null;
        }
        if (gen === this.generation && !this.destroyed) {
          this.emitPending();
          if (this.vpQueued && !this.vpInflight) {
            this.vpQueued = false;
            const lvls = this.sortedLevels();
            if (lvls.length > 0) {
              const inter = this.interactionMode !== 'idle';
              const fCam = this.interactionMode === 'zoom' && this.targetCamera ? this.targetCamera : this.camera;
              this.updateViewport(lvls[this.targetLevelIndex(lvls, fCam, inter)], fCam, false);
            }
          }
        }
      });
  }

  private uploadViewport(
    pixels: Uint8Array,
    w: number,
    h: number,
    rect: ImageRect,
    level: number,
    crisp: boolean,
    displaySig: string,
  ): void {
    const gl = this.gl;
    const ds = Math.max((rect.maxX - rect.minX) / Math.max(1, w), (rect.maxY - rect.minY) / Math.max(1, h));
    this.vpUseTick++;

    // Choose a GPU texture slot to reuse:
    // 1. Stale display settings slot;
    // 2. Non-crisp interactive slot at the same level;
    // 3. Same-level crisp slot with > 65% overlap;
    // 4. New slot up to MAX_VP_LAYERS;
    // 5. LRU non-coarsest slot (preserving the coarsest overview layer for instant zoom-out).
    let slot: ViewportLayer | undefined = this.vpLayers.find((l) => l.displaySig !== displaySig);
    if (!slot) slot = this.vpLayers.find((l) => l.level === level && !l.crisp);
    if (!slot && crisp) slot = this.vpLayers.find((l) => l.level === level && rectOverlapRatio(rect, l.rect) > 0.65);
    if (!slot && this.vpLayers.length < MAX_VP_LAYERS) {
      const tex = gl.createTexture();
      if (!tex) return;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      slot = { tex, texW: 0, texH: 0, w: 0, h: 0, rect, level, ds, crisp, displaySig, lastUsed: this.vpUseTick };
      this.vpLayers.push(slot);
    }
    if (!slot) {
      let coarsest: ViewportLayer | null = null;
      for (const l of this.vpLayers) {
        if (l.displaySig === displaySig && (!coarsest || l.ds > coarsest.ds)) coarsest = l;
      }
      let victim = this.vpLayers[0];
      for (const l of this.vpLayers) {
        if (l === coarsest && this.vpLayers.length > 1) continue;
        if (victim === coarsest || l.lastUsed < victim.lastUsed) victim = l;
      }
      slot = victim;
    }

    const bucketW = Math.min(this.maxTextureSize, Math.max(64, Math.ceil(w / 64) * 64));
    const bucketH = Math.min(this.maxTextureSize, Math.max(64, Math.ceil(h / 64) * 64));
    gl.bindTexture(gl.TEXTURE_2D, slot.tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    const canReuse =
      slot.texW >= w &&
      slot.texH >= h &&
      slot.texW <= Math.max(bucketW * 2, 512) &&
      slot.texH <= Math.max(bucketH * 2, 512);
    if (canReuse) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, bucketW, bucketH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      slot.texW = bucketW;
      slot.texH = bucketH;
    }
    slot.w = w;
    slot.h = h;
    slot.rect = rect;
    slot.level = level;
    slot.ds = ds;
    slot.crisp = crisp;
    slot.displaySig = displaySig;
    slot.lastUsed = this.vpUseTick;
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

    const hasFreshVp = this.vpLayers.some((l) => l.displaySig === this.displaySig && rectsIntersect(l.rect, view));
    const useRawVp =
      !!this.rawViewport &&
      rectsIntersect(this.rawViewport.rect, view) &&
      (this.bcActive || !hasFreshVp);

    if (useRawVp) {
      draw(this.rawViewport!);
    }

    if (this.vpLayers.length > 0 && !(useRawVp && this.isRawViewportCoveringCurrent())) {
      const hasFresh = this.vpLayers.some((l) => l.displaySig === this.displaySig);
      const drawable = this.vpLayers.filter((l) => {
        if (!rectsIntersect(l.rect, view)) return false;
        if (l.displaySig === this.displaySig) return true;
        // If GPU overview or live raw B&C viewport is ready, hide stale display layers so live B&C shows at 0 ms.
        return !this.overview && !useRawVp && !hasFresh;
      });
      if (drawable.length > 0) {
        drawable.sort((a, b) => b.ds - a.ds || a.lastUsed - b.lastUsed);
        const p = this.program('rgba');
        gl.useProgram(p.program);
        gl.uniform3f(p.uCam, this.camera.cx, this.camera.cy, this.camera.ds);
        gl.uniform2f(p.uView, this.viewport.width, this.viewport.height);
        gl.uniform1i(p.uTex, 0);
        gl.uniform1f(p.uGamma, this.display.gamma > 0 ? 1 / this.display.gamma : 1);
        gl.uniform1i(p.uInvert, this.display.invert ? 1 : 0);
        gl.uniform1f(p.uOpacity, 1);
        gl.activeTexture(gl.TEXTURE0);
        for (const l of drawable) {
          gl.bindTexture(gl.TEXTURE_2D, l.tex);
          gl.uniform4f(p.uRect, l.rect.minX, l.rect.minY, l.rect.maxX, l.rect.maxY);
          // Exact full-texel UV span `w/texW`, with fragment-shader clamp at `(w-0.5)/texW` so
          // bucketed padding texels never bleed while eliminating any half-texel alignment shift.
          gl.uniform4f(p.uUvRect, 0, 0, l.w / l.texW, l.h / l.texH);
          if (p.uUvMax) {
            gl.uniform2f(p.uUvMax, (Math.max(1, l.w) - 0.5) / l.texW, (Math.max(1, l.h) - 0.5) / l.texH);
          }
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
      }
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
    this.vpInflightMeta = null;
    this.vpQueued = false;
    this.vpLayers = [];
    this.vpLastSig = '';
    this.vpLastMissSig = '';
    this.rawVpCtrl?.abort();
    this.rawVpCtrl = null;
    this.rawVpInflight = false;
    this.rawVpSig = '';
    this.rawViewport = null;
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
