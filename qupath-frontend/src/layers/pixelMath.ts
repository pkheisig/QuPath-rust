import type { ChannelHistogram, PyramidLevel } from '../api/types';
import { type Camera, type ImageRect, type Viewport, visibleRect } from '../viewer/camera';
import {
  PIXEL_FLOAT16,
  PIXEL_FLOAT32,
  PIXEL_RGB8,
  PIXEL_UINT16,
  PIXEL_UINT8,
  type RawImage,
} from '../viewer/rawFormat';
import type { PixelClassifierConfig } from './types';

export interface SlideGeometryInput {
  width: number;
  height: number;
  tile_width: number;
  tile_height: number;
  levels: PyramidLevel[];
}

export type RawViewportPlan =
  | {
      kind: 'viewport';
      level: number;
      x: number;
      y: number;
      w: number;
      h: number;
      outW: number;
      outH: number;
      rect: ImageRect;
      effDs: number;
    }
  | {
      kind: 'overview';
      maxDim: number;
      rect: ImageRect;
      effDs: number;
    };

export interface PixelClassifyResult {
  rgba: Uint8ClampedArray;
  matchedPixels: number;
  belowPixels: number;
  totalPixels: number;
}

/** Exact IEEE-754 binary16 (Float16) bit pattern to JavaScript number. */
export function f16ToF32(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits >>> 10) & 0x1f;
  const frac = bits & 0x03ff;
  if (exp === 0) {
    return frac === 0 ? sign * 0 : sign * 2 ** -14 * (frac / 1024);
  }
  if (exp === 31) {
    return frac === 0 ? sign * Infinity : Number.NaN;
  }
  return sign * 2 ** (exp - 15) * (1 + frac / 1024);
}

/**
 * Decode a `RawImage` returned by `/viewport-raw` or `/overview-raw` into per-channel
 * `Float32Array` planes keyed by the original slide channel index.
 */
export function extractChannelPlanes(raw: RawImage, requestedChannels: number[]): Map<number, Float32Array> {
  const out = new Map<number, Float32Array>();
  const nPix = raw.width * raw.height;
  if (nPix <= 0 || requestedChannels.length === 0) return out;

  if (raw.pixelType === PIXEL_RGB8) {
    const src = raw.data as Uint8Array;
    const count = Math.min(3, requestedChannels.length);
    for (let c = 0; c < count; c++) {
      const plane = new Float32Array(nPix);
      for (let i = 0; i < nPix; i++) {
        plane[i] = src[i * 3 + c];
      }
      out.set(requestedChannels[c], plane);
    }
    return out;
  }

  const count = Math.min(raw.nChannels, requestedChannels.length);
  for (let c = 0; c < count; c++) {
    const base = c * nPix;
    const plane = new Float32Array(nPix);
    if (raw.pixelType === PIXEL_FLOAT16) {
      const src = raw.data as Uint16Array;
      for (let i = 0; i < nPix; i++) {
        plane[i] = f16ToF32(src[base + i]);
      }
    } else if (raw.pixelType === PIXEL_UINT8) {
      const src = raw.data as Uint8Array;
      for (let i = 0; i < nPix; i++) plane[i] = src[base + i];
    } else if (raw.pixelType === PIXEL_UINT16) {
      const src = raw.data as Uint16Array;
      for (let i = 0; i < nPix; i++) plane[i] = src[base + i];
    } else if (raw.pixelType === PIXEL_FLOAT32) {
      const src = raw.data as Float32Array;
      plane.set(src.subarray(base, base + nPix));
    }
    out.set(requestedChannels[c], plane);
  }
  return out;
}

/** Fast separable 2D Gaussian blur with clamp-to-edge boundaries. */
export function gaussianBlur2D(src: Float32Array, width: number, height: number, sigma: number): Float32Array {
  if (!Number.isFinite(sigma) || sigma <= 0.05 || width <= 1 || height <= 1) {
    return src;
  }
  const s = Math.min(sigma, 16);
  const radius = Math.max(1, Math.ceil(s * 2.5));
  const kernelLen = radius * 2 + 1;
  const kernel = new Float32Array(kernelLen);
  const denom = 2 * s * s;
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const w = Math.exp(-(i * i) / denom);
    kernel[i + radius] = w;
    sum += w;
  }
  for (let i = 0; i < kernelLen; i++) kernel[i] /= sum;

  const tmp = new Float32Array(width * height);
  const dst = new Float32Array(width * height);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        let sx = x + k;
        if (sx < 0) sx = 0;
        else if (sx >= width) sx = width - 1;
        const v = src[rowOff + sx];
        acc += (Number.isFinite(v) ? v : 0) * kernel[k + radius];
      }
      tmp[rowOff + x] = acc;
    }
  }

  // Vertical pass
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        let sy = y + k;
        if (sy < 0) sy = 0;
        else if (sy >= height) sy = height - 1;
        acc += tmp[sy * width + x] * kernel[k + radius];
      }
      dst[rowOff + x] = acc;
    }
  }

  return dst;
}

export function parseHexColor(hex: string): [number, number, number] {
  const clean = hex.trim().replace('#', '');
  if (clean.length === 3) {
    const r = Number.parseInt(clean[0] + clean[0], 16);
    const g = Number.parseInt(clean[1] + clean[1], 16);
    const b = Number.parseInt(clean[2] + clean[2], 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) return [r, g, b];
  } else if (clean.length >= 6) {
    const r = Number.parseInt(clean.slice(0, 2), 16);
    const g = Number.parseInt(clean.slice(2, 4), 16);
    const b = Number.parseInt(clean.slice(4, 6), 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) return [r, g, b];
  }
  return [34, 197, 94];
}

/**
 * Evaluate channel threshold rules pixel-by-pixel into an RGBA preview buffer.
 * Alpha is written as 255 for colored targets and 0 for `Ignore*` (`name === null`);
 * preview opacity is applied at composite time so slider drags require zero reclassification.
 */
export function classifyPixelsToRgba(
  planes: Map<number, Float32Array>,
  width: number,
  height: number,
  config: PixelClassifierConfig,
): PixelClassifyResult {
  const totalPixels = Math.max(0, width * height);
  const rgba = new Uint8ClampedArray(totalPixels * 4);
  if (totalPixels === 0 || config.rules.length === 0) {
    return { rgba, matchedPixels: 0, belowPixels: totalPixels, totalPixels };
  }

  const prepared: { data: Float32Array; isGe: boolean; threshold: number }[] = [];
  for (const rule of config.rules) {
    const plane = planes.get(rule.channel);
    if (!plane || plane.length < totalPixels) {
      return { rgba, matchedPixels: 0, belowPixels: totalPixels, totalPixels };
    }
    prepared.push({
      data: plane,
      isGe: rule.op === '>=',
      threshold: rule.threshold,
    });
  }

  const paintAbove = config.above.name !== null;
  const paintBelow = config.below.name !== null;
  const [ar, ag, ab] = paintAbove ? parseHexColor(config.above.color) : [0, 0, 0];
  const [br, bg, bb] = paintBelow ? parseHexColor(config.below.color) : [0, 0, 0];
  const requireAll = config.combine === 'all';
  const nRules = prepared.length;

  let matchedPixels = 0;

  if (nRules === 1) {
    const { data, isGe, threshold } = prepared[0];
    for (let i = 0; i < totalPixels; i++) {
      const v = data[i];
      const match = Number.isFinite(v) && (isGe ? v >= threshold : v < threshold);
      const o = i * 4;
      if (match) {
        matchedPixels++;
        if (paintAbove) {
          rgba[o] = ar;
          rgba[o + 1] = ag;
          rgba[o + 2] = ab;
          rgba[o + 3] = 255;
        }
      } else if (paintBelow) {
        rgba[o] = br;
        rgba[o + 1] = bg;
        rgba[o + 2] = bb;
        rgba[o + 3] = 255;
      }
    }
  } else {
    for (let i = 0; i < totalPixels; i++) {
      let match = requireAll;
      for (let r = 0; r < nRules; r++) {
        const rule = prepared[r];
        const v = rule.data[i];
        const ok = Number.isFinite(v) && (rule.isGe ? v >= rule.threshold : v < rule.threshold);
        if (requireAll) {
          if (!ok) {
            match = false;
            break;
          }
        } else if (ok) {
          match = true;
          break;
        }
      }
      const o = i * 4;
      if (match) {
        matchedPixels++;
        if (paintAbove) {
          rgba[o] = ar;
          rgba[o + 1] = ag;
          rgba[o + 2] = ab;
          rgba[o + 3] = 255;
        }
      } else if (paintBelow) {
        rgba[o] = br;
        rgba[o + 1] = bg;
        rgba[o + 2] = bb;
        rgba[o + 3] = 255;
      }
    }
  }

  return {
    rgba,
    matchedPixels,
    belowPixels: totalPixels - matchedPixels,
    totalPixels,
  };
}

/**
 * Pick the finest pyramid level whose visible image region stays within `/viewport-raw`'s
 * 64-tile budget, falling back to `/overview-raw` if even the coarsest level exceeds 64 tiles.
 */
export function chooseRawViewportRequest(
  cam: Camera,
  vp: Viewport,
  info: SlideGeometryInput,
  maxDim = 512,
): RawViewportPlan | null {
  if (info.width <= 0 || info.height <= 0 || vp.width <= 1 || vp.height <= 1) return null;
  const view = visibleRect(cam, vp);
  const visX0 = Math.max(0, view.minX);
  const visY0 = Math.max(0, view.minY);
  const visX1 = Math.min(info.width, view.maxX);
  const visY1 = Math.min(info.height, view.maxY);
  if (visX1 <= visX0 || visY1 <= visY0) return null;

  const sorted = [...info.levels].sort((a, b) => a.downsample - b.downsample);
  if (sorted.length === 0) {
    return {
      kind: 'overview',
      maxDim,
      rect: { minX: 0, minY: 0, maxX: info.width, maxY: info.height },
      effDs: Math.max(info.width, info.height) / Math.max(1, maxDim),
    };
  }

  let startIdx = 0;
  for (let i = 0; i < sorted.length; i++) {
    if (sorted[i].downsample <= cam.ds * 1.15) startIdx = i;
    else break;
  }

  const tw = Math.max(1, info.tile_width);
  const th = Math.max(1, info.tile_height);

  for (let i = startIdx; i < sorted.length; i++) {
    const lvl = sorted[i];
    const ds = Math.max(lvl.downsample, 1e-6);
    const x0 = Math.max(0, Math.floor(visX0 / ds));
    const y0 = Math.max(0, Math.floor(visY0 / ds));
    const x1 = Math.min(lvl.width, Math.ceil(visX1 / ds));
    const y1 = Math.min(lvl.height, Math.ceil(visY1 / ds));
    const lw = Math.max(1, x1 - x0);
    const lh = Math.max(1, y1 - y0);

    const tx0 = Math.floor(x0 / tw);
    const ty0 = Math.floor(y0 / th);
    const tx1 = Math.floor((x0 + lw - 1) / tw);
    const ty1 = Math.floor((y0 + lh - 1) / th);
    const nTiles = (tx1 - tx0 + 1) * (ty1 - ty0 + 1);
    if (nTiles > 64) continue;

    let outW = Math.max(1, Math.min(lw, Math.ceil((lw * ds) / Math.max(cam.ds, 1e-6))));
    let outH = Math.max(1, Math.min(lh, Math.ceil((lh * ds) / Math.max(cam.ds, 1e-6))));
    const largest = Math.max(outW, outH);
    if (largest > maxDim) {
      const sc = maxDim / largest;
      outW = Math.max(1, Math.round(outW * sc));
      outH = Math.max(1, Math.round(outH * sc));
    }

    const rect: ImageRect = {
      minX: x0 * ds,
      minY: y0 * ds,
      maxX: (x0 + lw) * ds,
      maxY: (y0 + lh) * ds,
    };
    const effDs = Math.max((rect.maxX - rect.minX) / outW, (rect.maxY - rect.minY) / outH);
    return {
      kind: 'viewport',
      level: lvl.level,
      x: x0,
      y: y0,
      w: lw,
      h: lh,
      outW,
      outH,
      rect,
      effDs,
    };
  }

  return {
    kind: 'overview',
    maxDim,
    rect: { minX: 0, minY: 0, maxX: info.width, maxY: info.height },
    effDs: Math.max(info.width, info.height) / Math.max(1, maxDim),
  };
}

/** Check whether a cached raw viewport still covers the visible image rect at adequate resolution. */
export function isRawBufferCovering(
  cached: { rect: ImageRect; effDs: number },
  cam: Camera,
  vp: Viewport,
  imgW: number,
  imgH: number,
  maxDim = 512,
): boolean {
  const view = visibleRect(cam, vp);
  const visX0 = Math.max(0, view.minX);
  const visY0 = Math.max(0, view.minY);
  const visX1 = Math.min(imgW, view.maxX);
  const visY1 = Math.min(imgH, view.maxY);
  if (visX1 <= visX0 || visY1 <= visY0) return true;

  const desiredDs = Math.max(
    cam.ds,
    (visX1 - visX0) / Math.max(1, maxDim),
    (visY1 - visY0) / Math.max(1, maxDim),
  );
  if (cached.effDs > desiredDs * 1.45) return false;

  const tol = Math.max(2, cam.ds * 2);
  return (
    cached.rect.minX <= visX0 + tol &&
    cached.rect.maxX >= visX1 - tol &&
    cached.rect.minY <= visY0 + tol &&
    cached.rect.maxY >= visY1 - tol
  );
}

export function sortedUniqueChannels(rules: readonly { channel: number }[]): number[] {
  const set = new Set<number>();
  for (const r of rules) {
    if (Number.isInteger(r.channel) && r.channel >= 0) set.add(r.channel);
  }
  return [...set].sort((a, b) => a - b);
}

export function defaultThresholdForChannel(
  hist: ChannelHistogram | undefined,
  channel: { min: number; max: number } | undefined,
  pixelType: string | undefined,
): number {
  const raw =
    hist && Number.isFinite(hist.mean) && hist.mean > hist.min
      ? hist.mean
      : hist && Number.isFinite(hist.p01) && Number.isFinite(hist.p99) && hist.p99 > hist.p01
        ? (hist.p01 + hist.p99) / 2
        : channel && Number.isFinite(channel.min) && Number.isFinite(channel.max) && channel.max > channel.min
          ? (channel.min + channel.max) / 2
          : (pixelType ?? '').toLowerCase().includes('float')
            ? 0.5
            : 128;
  const abs = Math.abs(raw);
  if (abs >= 100) return Math.round(raw);
  if (abs >= 10) return Math.round(raw * 10) / 10;
  return Math.round(raw * 1000) / 1000;
}
