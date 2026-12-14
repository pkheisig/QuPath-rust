import { api, fetchBinary } from '../api/client';
import type { Point, SlideInfo } from '../api/types';
import type { ChannelState } from '../state/store';
import { clampPoint, ringArea, traceMaskContours } from './geometry';

export interface WandGridOptions {
  /** Per-channel RMS color distance threshold in 0..255 space (default 28). */
  tolerance: number;
  /** Optional Gaussian smoothing sigma in grid pixels (0..4). */
  sigma: number;
  /** Max flood-fill radius in grid pixels from the seed. */
  maxRadiusPx: number;
  /** Mapping from grid coordinates to full-resolution image coordinates. */
  originX: number;
  originY: number;
  scaleX: number;
  scaleY: number;
  imageWidth: number;
  imageHeight: number;
}

export interface WandResult {
  ring: Point[];
  areaPx: number;
  pixelCount: number;
}

function blurRgbChannel(src: Float32Array, w: number, h: number, sigma: number): Float32Array {
  if (sigma <= 0.15) return src;
  const radius = Math.min(8, Math.max(1, Math.ceil(sigma * 2.5)));
  const kSize = radius * 2 + 1;
  const kernel = new Float32Array(kSize);
  let kSum = 0;
  const inv2s2 = 1 / (2 * sigma * sigma);
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-i * i * inv2s2);
    kernel[i + radius] = v;
    kSum += v;
  }
  for (let i = 0; i < kSize; i++) kernel[i] /= kSum;

  const tmp = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = Math.min(w - 1, Math.max(0, x + k));
        acc += src[row + sx] * kernel[k + radius];
      }
      tmp[row + x] = acc;
    }
  }
  const dst = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = Math.min(h - 1, Math.max(0, y + k));
        acc += tmp[sy * w + x] * kernel[k + radius];
      }
      dst[row + x] = acc;
    }
  }
  return dst;
}

/**
 * Pure pixel-similarity region growing from an RGBA8 image patch.
 * Grows a 4-connected region around `(seedX, seedY)` within `maxRadiusPx` where per-channel RMS
 * RGB distance from the seed colour is `<= tolerance`, then traces a clean non-self-intersecting
 * boundary polygon mapped into full-resolution slide coordinates.
 */
export function wandRegionFromRgba(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  seedX: number,
  seedY: number,
  opts: WandGridOptions,
): WandResult | null {
  if (width < 2 || height < 2 || rgba.length < width * height * 4) return null;
  const sx = Math.floor(seedX);
  const sy = Math.floor(seedY);
  if (sx < 0 || sy < 0 || sx >= width || sy >= height) return null;

  const nPix = width * height;
  const rRaw = new Float32Array(nPix);
  const gRaw = new Float32Array(nPix);
  const bRaw = new Float32Array(nPix);
  for (let i = 0; i < nPix; i++) {
    const o = i * 4;
    rRaw[i] = rgba[o];
    gRaw[i] = rgba[o + 1];
    bRaw[i] = rgba[o + 2];
  }

  const r = blurRgbChannel(rRaw, width, height, opts.sigma);
  const g = blurRgbChannel(gRaw, width, height, opts.sigma);
  const b = blurRgbChannel(bRaw, width, height, opts.sigma);

  // Average a 3x3 patch around seed to stabilize against single-pixel sensor noise.
  let sr = 0;
  let sg = 0;
  let sb = 0;
  let sCount = 0;
  for (let dy = -1; dy <= 1; dy++) {
    const py = sy + dy;
    if (py < 0 || py >= height) continue;
    for (let dx = -1; dx <= 1; dx++) {
      const px = sx + dx;
      if (px < 0 || px >= width) continue;
      const idx = py * width + px;
      sr += r[idx];
      sg += g[idx];
      sb += b[idx];
      sCount++;
    }
  }
  if (sCount === 0) return null;
  sr /= sCount;
  sg /= sCount;
  sb /= sCount;

  const maxDist2 = opts.tolerance * opts.tolerance * 3;
  const maxR2 = opts.maxRadiusPx * opts.maxRadiusPx;
  const mask = new Uint8Array(nPix);
  const queue = new Int32Array(nPix);
  let head = 0;
  let tail = 0;
  const seedIdx = sy * width + sx;
  mask[seedIdx] = 1;
  queue[tail++] = seedIdx;
  let pixelCount = 0;

  while (head < tail) {
    const idx = queue[head++];
    pixelCount++;
    const cx = idx % width;
    const cy = (idx - cx) / width;

    const visit = (nx: number, ny: number) => {
      const ni = ny * width + nx;
      if (mask[ni]) return;
      const rx = nx - sx;
      const ry = ny - sy;
      if (rx * rx + ry * ry > maxR2) return;
      const dr = r[ni] - sr;
      const dg = g[ni] - sg;
      const db = b[ni] - sb;
      if (dr * dr + dg * dg + db * db <= maxDist2) {
        mask[ni] = 1;
        queue[tail++] = ni;
      }
    };

    if (cx > 0) visit(cx - 1, cy);
    if (cx + 1 < width) visit(cx + 1, cy);
    if (cy > 0) visit(cx, cy - 1);
    if (cy + 1 < height) visit(cx, cy + 1);
  }

  if (pixelCount < 2) return null;

  const eps = Math.max(opts.scaleX, opts.scaleY) * 0.6;
  const traced = traceMaskContours(mask, width, height, opts.originX, opts.originY, opts.scaleX, opts.scaleY, eps);
  const outer = traced.exteriors[0];
  if (!outer || outer.length < 3) return null;

  const clamped = outer.map((p) => clampPoint(p, opts.imageWidth, opts.imageHeight));
  const areaPx = ringArea(clamped);
  if (areaPx <= 0) return null;
  return { ring: clamped, areaPx, pixelCount };
}

function pickWandLevel(info: SlideInfo, camDs: number): { level: number; downsample: number; width: number; height: number } {
  const levels = info.levels;
  if (levels.length === 0) return { level: 0, downsample: 1, width: info.width, height: info.height };
  let best = levels[0];
  for (const lvl of levels) {
    if (lvl.downsample <= Math.max(1, camDs) && lvl.downsample >= best.downsample) {
      best = lvl;
    }
  }
  return best;
}

export async function runWandAt(params: {
  slideIndex: number;
  info: SlideInfo;
  channels: ChannelState[];
  gamma: number;
  invert: boolean;
  grayscale: boolean;
  z: number;
  t: number;
  seedImg: Point;
  camDs: number;
  radiusCssPx: number;
  tolerance: number;
  sigma: number;
  signal?: AbortSignal;
}): Promise<WandResult | null> {
  const { slideIndex, info, channels, gamma, invert, grayscale, z, t, seedImg, camDs, radiusCssPx, tolerance, sigma, signal } = params;
  const [ix, iy] = clampPoint(seedImg, info.width, info.height);
  const radiusImg = Math.max(4, radiusCssPx * camDs);
  const x0Img = Math.max(0, Math.floor(ix - radiusImg));
  const y0Img = Math.max(0, Math.floor(iy - radiusImg));
  const x1Img = Math.min(info.width, Math.ceil(ix + radiusImg));
  const y1Img = Math.min(info.height, Math.ceil(iy + radiusImg));
  const wImg = x1Img - x0Img;
  const hImg = y1Img - y0Img;
  if (wImg < 2 || hImg < 2) return null;

  const lvl = pickWandLevel(info, camDs);
  const lx = Math.max(0, Math.min(lvl.width - 1, Math.floor(x0Img / lvl.downsample)));
  const ly = Math.max(0, Math.min(lvl.height - 1, Math.floor(y0Img / lvl.downsample)));
  const lw = Math.max(1, Math.min(lvl.width - lx, Math.ceil(wImg / lvl.downsample)));
  const lh = Math.max(1, Math.min(lvl.height - ly, Math.ceil(hImg / lvl.downsample)));

  const MAX_PATCH = 256;
  const patchScale = Math.min(1, MAX_PATCH / Math.max(lw, lh));
  const outW = Math.max(4, Math.min(MAX_PATCH, Math.round(lw * patchScale)));
  const outH = Math.max(4, Math.min(MAX_PATCH, Math.round(lh * patchScale)));

  const url = api.viewportRgbaUrl(slideIndex, {
    level: lvl.level,
    x: lx,
    y: ly,
    w: lw,
    h: lh,
    outW,
    outH,
    z,
    t,
    cachedOnly: false,
    channels,
    gamma,
    invert,
    grayscale,
  });

  const { buffer, status } = await fetchBinary(url, signal);
  if (status === 204 || buffer.byteLength < 16) return null;
  const dv = new DataView(buffer);
  const rw = dv.getUint32(0, true);
  const rh = dv.getUint32(4, true);
  if (rw < 2 || rh < 2 || buffer.byteLength < 16 + rw * rh * 4) return null;

  const rgba = new Uint8Array(buffer, 16, rw * rh * 4);
  const originX = lx * lvl.downsample;
  const originY = ly * lvl.downsample;
  const regionW = lw * lvl.downsample;
  const regionH = lh * lvl.downsample;
  const scaleX = regionW / rw;
  const scaleY = regionH / rh;
  const seedGridX = (ix - originX) / scaleX;
  const seedGridY = (iy - originY) / scaleY;
  const maxRadiusGrid = radiusImg / Math.min(scaleX, scaleY);

  return wandRegionFromRgba(rgba, rw, rh, seedGridX, seedGridY, {
    tolerance,
    sigma,
    maxRadiusPx: maxRadiusGrid,
    originX,
    originY,
    scaleX,
    scaleY,
    imageWidth: info.width,
    imageHeight: info.height,
  });
}
