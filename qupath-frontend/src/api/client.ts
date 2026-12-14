import type {
  AnnotationAction,
  AnnotationsResponse,
  AnnotationChange,
  Annotation,
  CellDetectParams,
  CellDetectResult,
  CellsVector,
  ClassifierRef,
  VectorCell,
  ClassifyResult,
  Hit,
  Histograms,
  MeasurementTable,
  PathClass,
  Project,
  SaveResult,
  SlideInfo,
  Status,
  ChannelInfo,
  UpdateApplyResult,
  UpdateCheckResult,
} from './types';

export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function failure(res: Response): Promise<ApiError> {
  let message = `${res.status} ${res.statusText}`;
  try {
    const text = await res.text();
    if (text) {
      try {
        const body = JSON.parse(text) as { error?: string; message?: string };
        message = body.error ?? body.message ?? text;
      } catch {
        message = text.slice(0, 240);
      }
    }
  } catch {
    /* keep status line */
  }
  return new ApiError(message, res.status);
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw await failure(res);
  return (await res.json()) as T;
}

async function postJson<T>(url: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? '{}' : JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw await failure(res);
  return (await res.json()) as T;
}

function qs(params: Record<string, string | number | boolean | null | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === null || v === undefined) continue;
    sp.set(k, String(v));
  }
  return sp.toString();
}

const slide = (idx: number) => `/api/slide/${idx}`;

/** The backend speaks Java ARGB ints (e.g. -16776961); the UI works in `#rrggbb`. */
function hexColor(v: unknown): string {
  if (typeof v === 'string') return v;
  if (typeof v !== 'number') return '#ffffff';
  return `#${((v >>> 0) & 0xffffff).toString(16).padStart(6, '0')}`;
}
function hexColorOrNull(v: unknown): string | null {
  return v === null || v === undefined ? null : hexColor(v);
}
function argbInt(hex: string): number {
  return (0xff000000 | parseInt(hex.replace('#', '').slice(0, 6), 16)) | 0;
}
function withColor<T extends { color: unknown }>(o: T): T {
  return { ...o, color: hexColor(o.color) };
}
function normSlideInfo(i: SlideInfo): SlideInfo {
  return {
    ...i,
    channels: i.channels.map(withColor),
    class_counts: (i.class_counts ?? []).map(withColor),
  };
}
function normProject<T>(p: T): T {
  const proj = p as unknown as Project;
  if (!proj || !Array.isArray(proj.classes)) return p;
  return {
    ...proj,
    classes: proj.classes.map(withColor),
    initial_slide_info: proj.initial_slide_info ? normSlideInfo(proj.initial_slide_info) : undefined,
  } as unknown as T;
}
function normAnnotation(a: Annotation): Annotation {
  return { ...a, color: hexColorOrNull(a.color) };
}
function normAnnotations(r: AnnotationsResponse): AnnotationsResponse {
  return {
    ...r,
    annotations: (r.annotations ?? []).map(normAnnotation),
    class_counts: r.class_counts ? r.class_counts.map(withColor) : undefined,
  };
}
function normChange(r: AnnotationChange): AnnotationChange {
  return {
    ...r,
    annotation: r.annotation ? normAnnotation(r.annotation) : undefined,
    annotations: r.annotations ? r.annotations.map(normAnnotation) : undefined,
    class_counts: r.class_counts ? r.class_counts.map(withColor) : undefined,
  };
}

/** Apply a mutation response to the current annotation list. */
export function applyAnnotationChange(list: Annotation[], r: AnnotationChange): Annotation[] {
  if (r.annotations) return r.annotations;
  let out = list;
  if (r.deleted_id !== undefined) out = out.filter((a) => String(a.id) !== String(r.deleted_id));
  if (r.annotation) {
    const id = String(r.annotation.id);
    const i = out.findIndex((a) => String(a.id) === id);
    out = i >= 0 ? out.map((a, j) => (j === i ? r.annotation! : a)) : [...out, r.annotation];
  }
  return out;
}

export interface Preferences {
  overview: boolean;
  location: boolean;
  scalebar: boolean;
  brushRadius: number;
  fillAlpha: number;
}

export const api = {
  saveDocument: (name: string, text: string) =>
    postJson<{ name?: string; cancelled?: boolean }>('/api/documents/save', { name, text }),
  saveAll: () => postJson<{ saved: number; dirty: boolean }>('/api/project/save-all'),
  preferences: () => getJson<Preferences | null>('/api/preferences'),
  savePreferences: (p: Preferences) => postJson<Preferences>('/api/preferences', p),
  history: (idx: number) => getJson<{ undo: boolean; redo: boolean }>(`${slide(idx)}/annotation-history`),
  restore: (idx: number, action: 'undo' | 'redo') => postJson(`${slide(idx)}/${action}`),
  currentProject: () => getJson<Project | null>('/api/project/current').then(normProject),
  status: () => getJson<Status>('/api/status'),
  updateCheck: () => getJson<UpdateCheckResult>('/api/update/check'),
  updateApply: () => postJson<UpdateApplyResult>('/api/update/apply', {}),
  projectClassifiers: () =>
    getJson<{ classifiers: ClassifierRef[]; classes?: PathClass[] }>('/api/project/classifiers').then((r) => ({
      classifiers: r.classifiers ?? [],
      classes: r.classes ? r.classes.map(withColor) : undefined,
    })),

  pickProject: (clientId?: string, seq?: number) =>
    postJson<Project | { cancelled: true }>(
      '/api/project/pick',
      clientId !== undefined && seq !== undefined ? { client_id: clientId, seq } : {},
    ).then(normProject),
  openProject: (path: string, clientId?: string, seq?: number) =>
    postJson<Project>(
      '/api/project/open',
      clientId !== undefined && seq !== undefined ? { path, client_id: clientId, seq, fast: true } : { path, fast: true },
    ).then(normProject),
  openClassic: (path?: string) => postJson<{ ok: boolean }>('/api/project/open-classic', path ? { path } : {}),

  info: (idx: number, signal?: AbortSignal, fast = false) =>
    getJson<SlideInfo>(`${slide(idx)}/info${fast ? '?fast=1' : ''}`, signal).then(normSlideInfo),
  histograms: (idx: number, z: number, t: number, signal?: AbortSignal) =>
    getJson<Histograms>(`${slide(idx)}/histograms?${qs({ z, t })}`, signal),

  overviewUrl: (idx: number, z: number, t: number, channels: number[], opts?: { maxDim?: number; f16?: boolean }) =>
    `${slide(idx)}/overview-raw?${qs({
      z,
      t,
      channels: channels.join(','),
      max_dim: opts?.maxDim,
      f16: opts?.f16 ? 1 : undefined,
    })}`,
  tileUrl: (idx: number, level: number, tx: number, ty: number, z: number, t: number, channels: number[]) =>
    `${slide(idx)}/tile-raw?${qs({ level, tx, ty, z, t, channels: channels.join(',') })}`,
  /** Many tiles over one streamed response, in the given (priority) order. */
  tileBatchUrl: (idx: number, tiles: { level: number; tx: number; ty: number }[], z: number, t: number, channels: number[]) =>
    `${slide(idx)}/tiles-raw-batch?${qs({ z, t, channels: channels.join(',') })}&tiles=${tiles
      .map((r) => `${r.level}.${r.tx}.${r.ty}`)
      .join(',')}`,
  /** 1-shot AVX2+FMA / NEON composited viewport at exact screen resolution (`~4 MB` RGBA8). */
  viewportRgbaUrl: (
    idx: number,
    p: {
      level: number;
      x: number;
      y: number;
      w: number;
      h: number;
      outW: number;
      outH: number;
      z: number;
      t: number;
      cachedOnly?: boolean;
      channels: { index?: number; color: string; min: number; max: number; visible: boolean }[];
      gamma: number;
      invert: boolean;
      grayscale: boolean;
    },
  ) => {
    const parts: string[] = [];
    for (let i = 0; i < p.channels.length; i++) {
      const c = p.channels[i];
      if (!c.visible) continue;
      const ci = c.index ?? i;
      const hex = c.color.trim().replace('#', '').slice(0, 6) || 'ffffff';
      parts.push(`${ci}:${c.min}:${c.max}:${hex}`);
    }
    return `${slide(idx)}/viewport-rgba?${qs({
      level: p.level,
      x: p.x,
      y: p.y,
      w: p.w,
      h: p.h,
      out_w: p.outW,
      out_h: p.outH,
      z: p.z,
      t: p.t,
      cached_only: p.cachedOnly ? 1 : 0,
      gamma: p.gamma,
      invert: p.invert ? 1 : 0,
      grayscale: p.grayscale ? 1 : 0,
      disp: parts.length > 0 ? parts.join(',') : 'none',
    })}`;
  },
  /** 1-shot planar Float16/U8/U16/RGB8 raw viewport for 0 ms GPU Brightness & Contrast at 1:1 zoom. */
  viewportRawUrl: (
    idx: number,
    p: { level: number; x: number; y: number; w: number; h: number; outW: number; outH: number; z: number; t: number; channels: number[] },
  ) =>
    `${slide(idx)}/viewport-raw?${qs({
      level: p.level,
      x: p.x,
      y: p.y,
      w: p.w,
      h: p.h,
      out_w: p.outW,
      out_h: p.outH,
      z: p.z,
      t: p.t,
      channels: p.channels.join(','),
    })}`,
  thumbnailUrl: (idx: number, z = 0, t = 0, live = false) =>
    `${slide(idx)}/thumbnail.png?${qs({ z, t, live: live ? 1 : undefined })}`,
  overlayTileUrl: (
    idx: number,
    p: { x: number; y: number; w: number; h: number; ds: number; z: number; t: number; flags: number; fillAlpha: number; hidden: string[] },
  ) =>
    `${slide(idx)}/overlay-tile?${qs({
      x: Math.round(p.x),
      y: Math.round(p.y),
      w: Math.round(p.w),
      h: Math.round(p.h),
      ds: p.ds,
      z: p.z,
      t: p.t,
      flags: p.flags,
      fill_alpha: Math.round(Math.max(0, Math.min(1, p.fillAlpha)) * 255),
      hidden_classes: p.hidden.join(','),
    })}`,

  cellsVector: async (
    idx: number,
    b: { minX: number; minY: number; maxX: number; maxY: number },
    z: number,
    t: number,
    signal?: AbortSignal,
  ): Promise<CellsVector> => {
    const { buffer } = await fetchBinary(
      `${slide(idx)}/cells-vector-bin?${qs({
        min_x: Math.floor(b.minX),
        min_y: Math.floor(b.minY),
        max_x: Math.ceil(b.maxX),
        max_y: Math.ceil(b.maxY),
        z,
        t,
        max: 1500,
      })}`,
      signal,
    );
    return decodeCells(buffer);
  },

  annotations: (idx: number, z: number, t: number, ds: number, signal?: AbortSignal) =>
    getJson<AnnotationsResponse>(`${slide(idx)}/annotations?${qs({ z, t, ds })}`, signal).then(normAnnotations),
  mutateAnnotations: (idx: number, body: AnnotationAction) =>
    postJson<AnnotationChange>(`${slide(idx)}/annotations`, body).then(normChange),

  hitTest: (idx: number, x: number, y: number, z: number, t: number, signal?: AbortSignal) =>
    getJson<{ hit: Hit | null }>(`${slide(idx)}/hit-test?${qs({ x, y, z, t })}`, signal).then((r) => ({
      hit: r.hit ? { ...r.hit, color: hexColorOrNull(r.hit.color) } : null,
    })),

  measurements: (
    idx: number,
    p: { kind: 'cells' | 'annotations'; offset: number; limit: number; classFilter: string },
    signal?: AbortSignal,
  ) =>
    getJson<MeasurementTable>(
      `${slide(idx)}/measurements?${qs({ kind: p.kind, offset: p.offset, limit: p.limit, class_filter: p.classFilter })}`,
      signal,
    ).then(flattenMeasurements),
  saveCsv: (idx: number, kind: 'cells' | 'annotations') =>
    postJson<{ name?: string; cancelled?: boolean }>(`${slide(idx)}/save-csv?${qs({ kind })}`, {}),
  exportCsvUrl: (idx: number, kind: 'cells' | 'annotations') => `${slide(idx)}/export-csv?${qs({ kind })}`,

  classify: (idx: number, classifierName: string) =>
    postJson<ClassifyResult>(`${slide(idx)}/classify`, { classifier_name: classifierName }).then((r) => ({
      ...r,
      class_counts: (r.class_counts ?? []).map(withColor),
    })),
  thresholdTissue: (idx: number, body: { channel: number; threshold: number; min_area_px: number; class_name: string; z: number; t: number; ds?: number }) =>
    postJson<AnnotationChange>(`${slide(idx)}/threshold-tissue`, body).then(normChange),
  detectCells: (idx: number, body: CellDetectParams) =>
    postJson<CellDetectResult>(`${slide(idx)}/detect-cells`, body).then((r) => ({
      ...r,
      class_counts: (r.class_counts ?? []).map(withColor),
    })),
  save: (idx: number) => postJson<SaveResult>(`${slide(idx)}/save`),
  display: (idx: number, channels: Pick<ChannelInfo, 'index' | 'color' | 'min' | 'max' | 'visible'>[]) =>
    postJson<{ ok: boolean }>(`${slide(idx)}/display`, {
      channels: channels.map((c) => ({ ...c, color: argbInt(c.color) })),
    }),
};

type Cell = string | number | null;
/** Backend rows carry fixed fields plus `values`; the table wants one record keyed by column name. */
const FIXED_COLUMNS: Record<string, string> = {
  'Object ID': 'id',
  Kind: 'kind',
  Name: 'name',
  Class: 'class_name',
  'Centroid X px': 'centroid_x',
  'Centroid Y px': 'centroid_y',
  'Area px': 'area_px',
};
function flattenMeasurements(t: MeasurementTable): MeasurementTable {
  const rows = t.rows.map((raw) => {
    const r = raw as Record<string, unknown>;
    const values = r.values;
    if (!values || typeof values !== 'object') return raw;
    // Attach the 7 fixed columns directly onto `values` (freshly JSON-parsed per response)
    // to avoid copying 220 measurement keys x 100 rows = 22,000 properties on every page.
    const out = values as Record<string, Cell>;
    for (const [col, field] of Object.entries(FIXED_COLUMNS)) {
      if (field in r) out[col] = (r[field] ?? null) as Cell;
    }
    return out;
  });
  return { ...t, rows };
}

export async function fetchBinary(
  url: string,
  signal?: AbortSignal,
): Promise<{ buffer: ArrayBuffer; headers: Headers; status: number }> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw await failure(res);
  return {
    buffer: res.status === 204 ? new ArrayBuffer(0) : await res.arrayBuffer(),
    headers: res.headers,
    status: res.status,
  };
}

/**
 * Read a `tiles-raw-batch` stream and hand each frame over as soon as it has fully arrived.
 * Frame: `[u32 len][u32 level][u32 tx][u32 ty][u32 status]` + payload (`len` counts the 16
 * bytes after itself plus the payload). Status 0 = raw tile, otherwise a UTF-8 error.
 */
export async function streamFrames(
  url: string,
  signal: AbortSignal,
  onFrame: (level: number, tx: number, ty: number, status: number, payload: Uint8Array) => void,
): Promise<void> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw await failure(res);
  if (!res.body) {
    const all = new Uint8Array(await res.arrayBuffer());
    if (parseFrames(all, 0, onFrame) !== all.length) throw new Error('Tile stream ended mid-frame');
    return;
  }
  const reader = res.body.getReader();
  let buf = new Uint8Array(1 << 20);
  let start = 0;
  let end = 0;
  let ok = false;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (end + value.length > buf.length) {
        const live = end - start;
        if (live + value.length > buf.length) {
          const next = new Uint8Array(Math.max(buf.length * 2, live + value.length));
          next.set(buf.subarray(start, end));
          buf = next;
        } else {
          buf.copyWithin(0, start, end);
        }
        end = live;
        start = 0;
      }
      buf.set(value, end);
      end += value.length;
      start = parseFrames(buf.subarray(0, end), start, onFrame);
      if (start === end) start = end = 0;
    }
    if (start !== end) throw new Error('Tile stream ended mid-frame');
    ok = true;
  } finally {
    if (!ok) void reader.cancel().catch(() => undefined);
  }
}

function parseFrames(
  buf: Uint8Array,
  start: number,
  onFrame: (level: number, tx: number, ty: number, status: number, payload: Uint8Array) => void,
): number {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  while (buf.length - start >= 4) {
    const len = dv.getUint32(start, true);
    if (len < 16) throw new Error('Corrupt tile stream');
    if (buf.length - start < 4 + len) break;
    onFrame(
      dv.getUint32(start + 4, true),
      dv.getUint32(start + 8, true),
      dv.getUint32(start + 12, true),
      dv.getUint32(start + 16, true),
      buf.subarray(start + 20, start + 4 + len),
    );
    start += 4 + len;
  }
  return start;
}

function argbCss(v: number): string {
  return `rgb(${(v >>> 16) & 255},${(v >>> 8) & 255},${v & 255})`;
}

const CELL_KINDS = ['detection', 'cell', 'tile'] as const;

/** Decode the packed `cells-vector-bin` payload (layout documented in qupath-desktop/src/stream.rs). */
export function decodeCells(buffer: ArrayBuffer): CellsVector {
  const dv = new DataView(buffer);
  const count = dv.getUint32(0, true);
  const truncated = dv.getUint32(4, true) !== 0;
  const nClasses = dv.getUint32(8, true);
  let o = 12;
  const utf8 = new TextDecoder();
  const classes: string[] = [];
  for (let i = 0; i < nClasses; i++) {
    o += 4; // class colour (cells carry their resolved colour)
    const len = dv.getUint32(o, true);
    o += 4;
    classes.push(utf8.decode(new Uint8Array(buffer, o, len)));
    o += (len + 3) & ~3;
  }
  const colors = new Map<number, string>();
  const cells: VectorCell[] = new Array(count);
  for (let i = 0; i < count; i++) {
    const idx = dv.getUint32(o, true);
    const kind = CELL_KINDS[dv.getUint8(o + 4)] ?? 'detection';
    const cls = dv.getInt16(o + 6, true);
    const argb = dv.getUint32(o + 8, true);
    const nRoi = dv.getUint32(o + 12, true);
    const nNuc = dv.getUint32(o + 16, true);
    o += 20;
    const roi = new Float32Array(buffer, o, nRoi * 2);
    o += nRoi * 8;
    const nucleus = nNuc > 0 ? new Float32Array(buffer, o, nNuc * 2) : null;
    o += nNuc * 8;
    let color = colors.get(argb);
    if (!color) colors.set(argb, (color = argbCss(argb)));
    cells[i] = { idx, kind, class_name: cls >= 0 ? (classes[cls] ?? null) : null, color, roi, nucleus };
  }
  return { truncated, count, cells };
}
