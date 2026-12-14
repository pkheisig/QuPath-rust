import type { Point } from '../api/types';
import {
  clampPoint,
  clampRings,
  classifyRings,
  convexHull,
  edt2dSquared,
  ellipsePolygon,
  rasterizeRingsMask,
  rectPolygon,
  ringsBounds,
  ringsCentroid,
  simplifyRdp,
  traceMaskContours,
} from '../viewer/geometry';
import { type RoiKind, isOpenRoi, isPointRoi } from '../viewer/roiTypes';

export function buildFullImageRect(width: number, height: number): Point[][] {
  if (width <= 0 || height <= 0) return [];
  return [rectPolygon([0, 0], [width, height])];
}

export interface SpecifyRoiParams {
  shape: 'rectangle' | 'ellipse' | 'line' | 'points';
  x: number;
  y: number;
  width: number;
  height: number;
  x2?: number;
  y2?: number;
  centered?: boolean;
  unit: 'px' | 'um';
  pixelWidthUm: number | null;
  pixelHeightUm: number | null;
  imageWidth: number;
  imageHeight: number;
}

export function buildSpecifiedRoi(p: SpecifyRoiParams): { roiType: RoiKind; rings: Point[][] } | null {
  const sx = p.unit === 'um' && p.pixelWidthUm ? 1 / p.pixelWidthUm : 1;
  const sy = p.unit === 'um' && p.pixelHeightUm ? 1 / p.pixelHeightUm : 1;
  const x = p.x * sx;
  const y = p.y * sy;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;

  if (p.shape === 'points') {
    return { roiType: 'points', rings: [[clampPoint([x, y], p.imageWidth, p.imageHeight)]] };
  }

  if (p.shape === 'line') {
    const x2 = (p.x2 ?? p.x + p.width) * sx;
    const y2 = (p.y2 ?? p.y + p.height) * sy;
    if (!Number.isFinite(x2) || !Number.isFinite(y2)) return null;
    const a = clampPoint([x, y], p.imageWidth, p.imageHeight);
    const b = clampPoint([x2, y2], p.imageWidth, p.imageHeight);
    if (Math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-3) return null;
    return { roiType: 'line', rings: [[a, b]] };
  }

  const w = Math.abs(p.width * sx);
  const h = Math.abs(p.height * sy);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return null;

  const x0 = p.centered ? x - w / 2 : x;
  const y0 = p.centered ? y - h / 2 : y;
  const a = clampPoint([x0, y0], p.imageWidth, p.imageHeight);
  const b = clampPoint([x0 + w, y0 + h], p.imageWidth, p.imageHeight);
  if (Math.abs(b[0] - a[0]) < 1e-3 || Math.abs(b[1] - a[1]) < 1e-3) return null;

  if (p.shape === 'ellipse') {
    return { roiType: 'ellipse', rings: [ellipsePolygon(a, b)] };
  }
  return { roiType: 'rectangle', rings: [rectPolygon(a, b)] };
}

/** Translate rings by `(dx, dy)` while clamping the shift so the shape stays inside image bounds. */
export function translateRings(rings: Point[][], dx: number, dy: number, width: number, height: number): Point[][] {
  if (rings.length === 0) return [];
  const [x0, y0, x1, y1] = ringsBounds(rings);
  const clampedDx = Math.min(Math.max(dx, -x0), Math.max(0, width - x1));
  const clampedDy = Math.min(Math.max(dy, -y0), Math.max(0, height - y1));
  return clampRings(
    rings.map((r) => r.map(([x, y]) => [x + clampedDx, y + clampedDy] as Point)),
    width,
    height,
  );
}

/** Scale rings around their centroid and clamp to image bounds. */
export function scaleRings(rings: Point[][], sx: number, sy: number, width: number, height: number): Point[][] {
  if (rings.length === 0 || !Number.isFinite(sx) || !Number.isFinite(sy) || sx <= 0 || sy <= 0) return [];
  const [cx, cy] = ringsCentroid(rings);
  return clampRings(
    rings.map((r) => r.map(([x, y]) => [cx + (x - cx) * sx, cy + (y - cy) * sy] as Point)),
    width,
    height,
  );
}

/** Flip rings horizontally (`x`) or vertically (`y`) around their centroid. */
export function flipRings(rings: Point[][], axis: 'x' | 'y', width: number, height: number): Point[][] {
  if (rings.length === 0) return [];
  const [cx, cy] = ringsCentroid(rings);
  return clampRings(
    rings.map((r) =>
      r.map(([x, y]) => (axis === 'x' ? [2 * cx - x, y] : [x, 2 * cy - y]) as Point),
    ),
    width,
    height,
  );
}

/** Duplicate rings with a gentle visual offset that stays inside slide bounds. */
export function duplicateRings(rings: Point[][], offsetPx: number, width: number, height: number): Point[][] {
  if (rings.length === 0) return [];
  const [x0, y0, x1, y1] = ringsBounds(rings);
  const dx = x1 + offsetPx <= width ? offsetPx : x0 - offsetPx >= 0 ? -offsetPx : 0;
  const dy = y1 + offsetPx <= height ? offsetPx : y0 - offsetPx >= 0 ? -offsetPx : 0;
  return translateRings(rings, dx, dy, width, height);
}

/** Simplify rings while respecting open vs closed ROI semantics. */
export function simplifyAnnotationRings(rings: Point[][], kind: RoiKind, tolerancePx: number): Point[][] {
  if (isPointRoi(kind) || kind === 'line' || tolerancePx <= 0) return rings.map((r) => r.slice());
  const closed = !isOpenRoi(kind);
  return rings
    .map((r) => simplifyRdp(r, tolerancePx, closed))
    .filter((r) => (closed ? r.length >= 3 : r.length >= 2));
}

/** Compute the convex hull of an area annotation's rings. */
export function convexHullRings(rings: Point[][]): Point[][] {
  const all = rings.flat();
  if (all.length < 3) return [];
  const hull = convexHull(all);
  return hull.length >= 3 ? [hull] : [];
}

/** Remove all interior hole rings, keeping only exterior rings. */
export function fillHolesRings(rings: Point[][]): Point[][] {
  const { exteriors } = classifyRings(rings);
  return exteriors.map((r) => r.slice());
}

/**
 * Split a multi-part area annotation into individual parts (one exterior ring plus any interior
 * holes belonging to that exterior).
 */
export function splitMultipartRings(rings: Point[][]): { exterior: Point[]; holes: Point[][] }[] {
  return classifyRings(rings).grouped;
}

export interface PolygonParts {
  exteriors: Point[][];
  holes: Point[][];
}

function bboxesOverlap(a: [number, number, number, number], b: [number, number, number, number]): boolean {
  return a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1];
}

/**
 * Merge 2+ area polygons into a single polygon/multipolygon.
 * Disjoint shapes are concatenated without rasterization; overlapping shapes are unioned via an
 * exact even-odd scanline mask + non-self-intersecting grid-edge contour tracer.
 */
export function mergePolygonsRings(ringSets: Point[][][], imageWidth: number, imageHeight: number): PolygonParts {
  const nonEmpty = ringSets.filter((rs) => rs.some((r) => r.length >= 3));
  if (nonEmpty.length === 0) return { exteriors: [], holes: [] };

  const boxes = nonEmpty.map((rs) => ringsBounds(rs));
  let anyOverlap = false;
  for (let i = 0; i < boxes.length && !anyOverlap; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      if (bboxesOverlap(boxes[i], boxes[j])) {
        anyOverlap = true;
        break;
      }
    }
  }

  if (!anyOverlap) {
    const exteriors: Point[][] = [];
    const holes: Point[][] = [];
    for (const rs of nonEmpty) {
      const c = classifyRings(rs);
      exteriors.push(...c.exteriors);
      holes.push(...c.holes);
    }
    return { exteriors, holes };
  }

  const allRings = nonEmpty.flat();
  const [x0, y0, x1, y1] = ringsBounds(allRings);
  const spanW = Math.max(1, x1 - x0);
  const spanH = Math.max(1, y1 - y0);
  const MAX_GRID = 512;
  const cell = Math.max(Math.max(spanW, spanH) / MAX_GRID, 0.5);
  const pad = cell * 2;
  const ox = x0 - pad;
  const oy = y0 - pad;
  const W = Math.max(4, Math.ceil((spanW + pad * 2) / cell));
  const H = Math.max(4, Math.ceil((spanH + pad * 2) / cell));

  const unionMask = new Uint8Array(W * H);
  for (const rs of nonEmpty) {
    const single = rasterizeRingsMask(rs, W, H, ox, oy, cell, cell);
    for (let i = 0; i < unionMask.length; i++) {
      if (single[i]) unionMask[i] = 1;
    }
  }

  const traced = traceMaskContours(unionMask, W, H, ox, oy, cell, cell, cell * 0.65);
  return {
    exteriors: clampRings(traced.exteriors, imageWidth, imageHeight),
    holes: clampRings(traced.holes, imageWidth, imageHeight),
  };
}

/**
 * Expand (`deltaPx > 0`) or erode (`deltaPx < 0`) an area polygon using an exact 2D Euclidean
 * distance transform + non-self-intersecting grid-edge contour tracer, clamped to slide bounds.
 */
export function bufferPolygonRings(
  rings: Point[][],
  deltaPx: number,
  imageWidth: number,
  imageHeight: number,
): PolygonParts {
  if (rings.length === 0 || !Number.isFinite(deltaPx)) return { exteriors: [], holes: [] };
  if (Math.abs(deltaPx) < 1e-3) {
    const c = classifyRings(rings);
    return { exteriors: c.exteriors, holes: c.holes };
  }

  const [x0, y0, x1, y1] = ringsBounds(rings);
  const absDelta = Math.abs(deltaPx);
  const pad = (deltaPx > 0 ? absDelta : 0) + Math.max(4, absDelta * 0.25);
  const minX = Math.max(0, x0 - pad);
  const minY = Math.max(0, y0 - pad);
  const maxX = Math.min(imageWidth, x1 + pad);
  const maxY = Math.min(imageHeight, y1 + pad);
  const spanW = Math.max(1, maxX - minX);
  const spanH = Math.max(1, maxY - minY);
  const MAX_GRID = 512;
  const cell = Math.max(Math.max(spanW, spanH) / MAX_GRID, 0.5);
  const ox = minX - cell;
  const oy = minY - cell;
  const W = Math.max(4, Math.ceil(spanW / cell) + 2);
  const H = Math.max(4, Math.ceil(spanH / cell) + 2);

  const baseMask = rasterizeRingsMask(rings, W, H, ox, oy, cell, cell);
  const rGrid = absDelta / cell;
  const rGrid2 = rGrid * rGrid;
  const outMask = new Uint8Array(W * H);

  if (deltaPx > 0) {
    // Expand: distance to nearest foreground pixel <= rGrid
    const dist2 = edt2dSquared(baseMask, W, H, 1);
    for (let i = 0; i < outMask.length; i++) {
      if (dist2[i] <= rGrid2) outMask[i] = 1;
    }
  } else {
    // Erode: foreground pixels whose distance to nearest background pixel > rGrid
    const dist2 = edt2dSquared(baseMask, W, H, 0);
    for (let i = 0; i < outMask.length; i++) {
      if (baseMask[i] && dist2[i] > rGrid2) outMask[i] = 1;
    }
  }

  const traced = traceMaskContours(outMask, W, H, ox, oy, cell, cell, cell * 0.65);
  return {
    exteriors: clampRings(traced.exteriors, imageWidth, imageHeight),
    holes: clampRings(traced.holes, imageWidth, imageHeight),
  };
}
