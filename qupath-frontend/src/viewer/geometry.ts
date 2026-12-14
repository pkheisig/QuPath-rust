import type { Annotation, BBox, Point } from '../api/types';
import { type RoiKind, isOpenRoi, isPointRoi, resolveRoiType } from './roiTypes';

export function pointInRing(x: number, y: number, ring: Point[]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-12) + xi) inside = !inside;
  }
  return inside;
}

/** Even–odd test across all rings (outer + holes, or multipolygon parts). */
export function pointInRings(x: number, y: number, rings: Point[][]): boolean {
  let inside = false;
  for (const r of rings) if (r.length >= 3 && pointInRing(x, y, r)) inside = !inside;
  return inside;
}

export function distToSegment(px: number, py: number, a: Point, b: Point): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len2 = dx * dx + dy * dy;
  const t = len2 > 0 ? Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / len2)) : 0;
  const x = a[0] + t * dx;
  const y = a[1] + t * dy;
  return Math.hypot(px - x, py - y);
}

export function clampPoint(p: Point, width: number, height: number): Point {
  return [
    Math.min(Math.max(p[0], 0), Math.max(0, width)),
    Math.min(Math.max(p[1], 0), Math.max(0, height)),
  ];
}

export function clampRings(rings: Point[][], width: number, height: number): Point[][] {
  return rings.map((r) => r.map((p) => clampPoint(p, width, height)));
}

const ringBBoxCache = new WeakMap<Annotation, Float32Array>();

function getRingBBoxes(a: Annotation): Float32Array {
  let cached = ringBBoxCache.get(a);
  if (cached && cached.length === a.rings.length * 4) return cached;
  cached = new Float32Array(a.rings.length * 4);
  for (let ri = 0; ri < a.rings.length; ri++) {
    const r = a.rings[ri];
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (let i = 0; i < r.length; i++) {
      const x = r[i][0];
      const y = r[i][1];
      if (x < x0) x0 = x;
      if (y < y0) y0 = y;
      if (x > x1) x1 = x;
      if (y > y1) y1 = y;
    }
    const o = ri * 4;
    cached[o] = x0;
    cached[o + 1] = y0;
    cached[o + 2] = x1;
    cached[o + 3] = y1;
  }
  ringBBoxCache.set(a, cached);
  return cached;
}

/**
 * Topmost annotation under an image-space point. `tol` in image px catches lines/polylines/points
 * and polygon boundaries. Non-area ROIs (points, lines, polylines) take priority when directly hit
 * so they remain selectable when drawn over large tissue annotations.
 */
export function annotationAt(annotations: Annotation[], hidden: Set<string>, x: number, y: number, tol: number): Annotation | null {
  let bestAreaAnn: Annotation | null = null;
  let bestArea = Infinity;
  let bestNonArea: Annotation | null = null;
  let bestNonAreaDist = Infinity;
  const tol2 = tol * tol;

  for (const a of annotations) {
    if (hidden.has(String(a.id))) continue;
    const [x0, y0, x1, y1] = a.bbox;
    if (x < x0 - tol || x > x1 + tol || y < y0 - tol || y > y1 + tol) continue;
    const rBoxes = getRingBBoxes(a);
    const kind = resolveRoiType(a);

    if (isPointRoi(kind)) {
      let minD2 = Infinity;
      for (let ri = 0; ri < a.rings.length; ri++) {
        const o = ri * 4;
        if (x < rBoxes[o] - tol || x > rBoxes[o + 2] + tol || y < rBoxes[o + 1] - tol || y > rBoxes[o + 3] + tol) continue;
        const r = a.rings[ri];
        for (let i = 0; i < r.length; i++) {
          const dx = r[i][0] - x;
          const dy = r[i][1] - y;
          const d2 = dx * dx + dy * dy;
          if (d2 <= tol2 && d2 < minD2) minD2 = d2;
        }
      }
      if (minD2 <= tol2) {
        const d = Math.sqrt(minD2);
        if (d < bestNonAreaDist) {
          bestNonAreaDist = d;
          bestNonArea = a;
        }
      }
      continue;
    }

    if (isOpenRoi(kind)) {
      let minD = Infinity;
      for (let ri = 0; ri < a.rings.length; ri++) {
        const o = ri * 4;
        if (x < rBoxes[o] - tol || x > rBoxes[o + 2] + tol || y < rBoxes[o + 1] - tol || y > rBoxes[o + 3] + tol) continue;
        const r = a.rings[ri];
        if (r.length === 1) {
          const d = Math.hypot(r[0][0] - x, r[0][1] - y);
          if (d <= tol && d < minD) minD = d;
        }
        for (let i = 1; i < r.length; i++) {
          const ax = r[i - 1][0];
          const ay = r[i - 1][1];
          const bx = r[i][0];
          const by = r[i][1];
          if (
            (ax < x - tol && bx < x - tol) ||
            (ax > x + tol && bx > x + tol) ||
            (ay < y - tol && by < y - tol) ||
            (ay > y + tol && by > y + tol)
          ) {
            continue;
          }
          const d = distToSegment(x, y, r[i - 1], r[i]);
          if (d <= tol && d < minD) minD = d;
        }
      }
      if (minD <= tol && minD < bestNonAreaDist) {
        bestNonAreaDist = minD;
        bestNonArea = a;
      }
      continue;
    }

    // Closed area annotation
    let hit = false;
    const closed = a.rings.some((r) => r.length >= 3);
    if (closed) {
      let inside = false;
      for (let ri = 0; ri < a.rings.length; ri++) {
        const o = ri * 4;
        if (x < rBoxes[o] || x > rBoxes[o + 2] || y < rBoxes[o + 1] || y > rBoxes[o + 3]) continue;
        const r = a.rings[ri];
        if (r.length >= 3 && pointInRing(x, y, r)) inside = !inside;
      }
      hit = inside;
    }
    if (!hit) {
      outer: for (let ri = 0; ri < a.rings.length; ri++) {
        const o = ri * 4;
        if (x < rBoxes[o] - tol || x > rBoxes[o + 2] + tol || y < rBoxes[o + 1] - tol || y > rBoxes[o + 3] + tol) continue;
        const r = a.rings[ri];
        if (r.length === 1) {
          const dx = r[0][0] - x;
          const dy = r[0][1] - y;
          if (dx * dx + dy * dy <= tol2) {
            hit = true;
            break;
          }
        }
        const n = r.length;
        for (let i = 0; i < n; i++) {
          const next = i + 1 < n ? i + 1 : closed && n >= 3 ? 0 : -1;
          if (next < 0) break;
          const ax = r[i][0];
          const ay = r[i][1];
          const bx = r[next][0];
          const by = r[next][1];
          if (
            (ax < x - tol && bx < x - tol) ||
            (ax > x + tol && bx > x + tol) ||
            (ay < y - tol && by < y - tol) ||
            (ay > y + tol && by > y + tol)
          ) {
            continue;
          }
          if (distToSegment(x, y, r[i], r[next]) <= tol) {
            hit = true;
            break outer;
          }
        }
      }
    }
    if (hit) {
      const area = a.area_px > 0 ? a.area_px : (x1 - x0) * (y1 - y0);
      if (area < bestArea) {
        bestAreaAnn = a;
        bestArea = area;
      }
    }
  }
  return bestNonArea ?? bestAreaAnn;
}

export function constrainSquare(a: Point, b: Point): Point {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const s = Math.max(Math.abs(dx), Math.abs(dy));
  return [a[0] + (dx >= 0 ? s : -s), a[1] + (dy >= 0 ? s : -s)];
}

export function constrainLineAngle(a: Point, b: Point): Point {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy);
  if (len === 0) return b;
  const angle = Math.round(Math.atan2(dy, dx) / (Math.PI / 4)) * (Math.PI / 4);
  return [a[0] + Math.cos(angle) * len, a[1] + Math.sin(angle) * len];
}

export function rectPolygon(a: Point, b: Point): Point[] {
  const x0 = Math.min(a[0], b[0]);
  const y0 = Math.min(a[1], b[1]);
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  return [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ];
}

export function ellipsePolygon(a: Point, b: Point, n = 72): Point[] {
  const cx = (a[0] + b[0]) / 2;
  const cy = (a[1] + b[1]) / 2;
  const rx = Math.abs(b[0] - a[0]) / 2;
  const ry = Math.abs(b[1] - a[1]) / 2;
  const out: Point[] = [];
  for (let i = 0; i < n; i++) {
    const th = (i / n) * Math.PI * 2;
    out.push([cx + rx * Math.cos(th), cy + ry * Math.sin(th)]);
  }
  return out;
}

export function lengthUm(a: Point, b: Point, pw: number | null, ph: number | null): { value: number; unit: 'µm' | 'px' } {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  if (pw && ph) return { value: Math.hypot(dx * pw, dy * ph), unit: 'µm' };
  return { value: Math.hypot(dx, dy), unit: 'px' };
}

export function polylineLengthUm(points: Point[], pw: number | null, ph: number | null): { value: number; unit: 'µm' | 'px' } {
  const unit: 'µm' | 'px' = pw && ph ? 'µm' : 'px';
  let total = 0;
  for (let i = 1; i < points.length; i++) {
    const dx = points[i][0] - points[i - 1][0];
    const dy = points[i][1] - points[i - 1][1];
    total += pw && ph ? Math.hypot(dx * pw, dy * ph) : Math.hypot(dx, dy);
  }
  return { value: total, unit };
}

export function ringSignedArea(ring: Point[]): number {
  if (ring.length < 3) return 0;
  let sum = 0;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    sum += ring[j][0] * ring[i][1] - ring[i][0] * ring[j][1];
  }
  return 0.5 * sum;
}

export function ringArea(ring: Point[]): number {
  return Math.abs(ringSignedArea(ring));
}

export function ringPerimeter(ring: Point[], closed = true): number {
  if (ring.length < 2) return 0;
  let total = 0;
  for (let i = 1; i < ring.length; i++) {
    total += Math.hypot(ring[i][0] - ring[i - 1][0], ring[i][1] - ring[i - 1][1]);
  }
  if (closed && ring.length >= 3) {
    total += Math.hypot(ring[0][0] - ring[ring.length - 1][0], ring[0][1] - ring[ring.length - 1][1]);
  }
  return total;
}

export function boundsOf(points: Point[]): BBox {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const [x, y] of points) {
    if (x < x0) x0 = x;
    if (y < y0) y0 = y;
    if (x > x1) x1 = x;
    if (y > y1) y1 = y;
  }
  return Number.isFinite(x0) ? [x0, y0, x1, y1] : [0, 0, 0, 0];
}

export function ringsBounds(rings: Point[][]): BBox {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const r of rings) {
    for (const [x, y] of r) {
      if (x < x0) x0 = x;
      if (y < y0) y0 = y;
      if (x > x1) x1 = x;
      if (y > y1) y1 = y;
    }
  }
  return Number.isFinite(x0) ? [x0, y0, x1, y1] : [0, 0, 0, 0];
}

export function ringsCentroid(rings: Point[][]): Point {
  let sx = 0;
  let sy = 0;
  let wSum = 0;
  for (const r of rings) {
    const a = ringArea(r);
    if (a > 0) {
      let rx = 0;
      let ry = 0;
      for (const [x, y] of r) {
        rx += x;
        ry += y;
      }
      sx += (rx / r.length) * a;
      sy += (ry / r.length) * a;
      wSum += a;
    }
  }
  if (wSum > 0) return [sx / wSum, sy / wSum];
  const [x0, y0, x1, y1] = ringsBounds(rings);
  return [(x0 + x1) / 2, (y0 + y1) / 2];
}

export interface ClassifiedRings {
  exteriors: Point[][];
  holes: Point[][];
  isHole: boolean[];
  grouped: { exterior: Point[]; holes: Point[][] }[];
}

/**
 * Separate exterior rings and interior hole rings from a flat list of rings using even-odd
 * containment depth, and associate each hole with its innermost enclosing exterior ring.
 */
export function classifyRings(rings: Point[][]): ClassifiedRings {
  const valid = rings.filter((r) => r.length >= 3);
  if (valid.length === 0) return { exteriors: [], holes: [], isHole: [], grouped: [] };
  if (valid.length === 1) {
    return {
      exteriors: [valid[0]],
      holes: [],
      isHole: [false],
      grouped: [{ exterior: valid[0], holes: [] }],
    };
  }
  const areas = valid.map(ringArea);
  const bboxes = valid.map(boundsOf);
  const isHole = new Array<boolean>(valid.length).fill(false);
  const parentExt = new Array<number>(valid.length).fill(-1);

  for (let i = 0; i < valid.length; i++) {
    const pt = valid[i][0];
    let depth = 0;
    let smallestParent = -1;
    let smallestArea = Infinity;
    for (let j = 0; j < valid.length; j++) {
      if (i === j || areas[j] <= areas[i]) continue;
      const b = bboxes[j];
      if (pt[0] < b[0] || pt[0] > b[2] || pt[1] < b[1] || pt[1] > b[3]) continue;
      if (pointInRing(pt[0], pt[1], valid[j])) {
        depth++;
        if (areas[j] < smallestArea) {
          smallestArea = areas[j];
          smallestParent = j;
        }
      }
    }
    if ((depth & 1) === 1) {
      isHole[i] = true;
      parentExt[i] = smallestParent;
    }
  }

  const exteriors: Point[][] = [];
  const holes: Point[][] = [];
  const extToGroup = new Map<number, { exterior: Point[]; holes: Point[][] }>();
  const grouped: { exterior: Point[]; holes: Point[][] }[] = [];

  for (let i = 0; i < valid.length; i++) {
    if (!isHole[i]) {
      exteriors.push(valid[i]);
      const g = { exterior: valid[i], holes: [] as Point[][] };
      extToGroup.set(i, g);
      grouped.push(g);
    }
  }
  for (let i = 0; i < valid.length; i++) {
    if (isHole[i]) {
      holes.push(valid[i]);
      const g = extToGroup.get(parentExt[i]) ?? grouped[0];
      if (g) g.holes.push(valid[i]);
    }
  }
  return { exteriors, holes, isHole, grouped };
}

/** Iterative Ramer-Douglas-Peucker simplification for open polylines or closed polygon rings. */
export function simplifyRdp(points: Point[], epsilon: number, closed: boolean): Point[] {
  const n = points.length;
  const minLen = closed ? 3 : 2;
  if (n <= minLen || !Number.isFinite(epsilon) || epsilon <= 0) return points.slice();

  const eps2 = epsilon * epsilon;
  const keep = new Uint8Array(n);
  keep[0] = 1;
  keep[n - 1] = 1;

  const stack: [number, number][] = [[0, n - 1]];
  while (stack.length > 0) {
    const [start, end] = stack.pop()!;
    if (end <= start + 1) continue;
    const a = points[start];
    const b = points[end];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len2 = dx * dx + dy * dy;
    let maxD2 = -1;
    let maxI = start;
    if (len2 <= 1e-12) {
      for (let i = start + 1; i < end; i++) {
        const ex = points[i][0] - a[0];
        const ey = points[i][1] - a[1];
        const d2 = ex * ex + ey * ey;
        if (d2 > maxD2) {
          maxD2 = d2;
          maxI = i;
        }
      }
    } else {
      for (let i = start + 1; i < end; i++) {
        const t = Math.max(0, Math.min(1, ((points[i][0] - a[0]) * dx + (points[i][1] - a[1]) * dy) / len2));
        const ex = points[i][0] - (a[0] + t * dx);
        const ey = points[i][1] - (a[1] + t * dy);
        const d2 = ex * ex + ey * ey;
        if (d2 > maxD2) {
          maxD2 = d2;
          maxI = i;
        }
      }
    }
    if (maxD2 > eps2 && maxI > start && maxI < end) {
      keep[maxI] = 1;
      stack.push([start, maxI], [maxI, end]);
    }
  }

  const out: Point[] = [];
  for (let i = 0; i < n; i++) if (keep[i]) out.push(points[i]);
  if (closed && out.length < 3) {
    return [points[0], points[Math.floor(n / 2)], points[n - 1]];
  }
  return out;
}

/** 2D convex hull (Andrew's monotone chain). */
export function convexHull(points: Point[]): Point[] {
  if (points.length < 3) return points.slice();
  const sorted = points.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const cross = (o: Point, a: Point, b: Point) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: Point[] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: Point[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

export interface TracedContours {
  exteriors: Point[][];
  holes: Point[][];
}

/**
 * Trace exact pixel-boundary loops from a binary mask (`mask[y * w + x] !== 0`), matching the
 * directed grid-edge algorithm in `qupath-desktop/src/geometry.rs`.
 * Produces non-self-intersecting exterior rings (signed area > 0) and hole rings (signed area < 0).
 */
export function traceMaskContours(
  mask: Uint8Array,
  w: number,
  h: number,
  originX: number,
  originY: number,
  scaleX: number,
  scaleY: number,
  simplifyEps = 0,
): TracedContours {
  const gw = w + 1;
  const gh = h + 1;
  const edges = new Uint8Array(gw * gh);

  for (let gy = 0; gy < gh; gy++) {
    const aboveRow = gy > 0 ? (gy - 1) * w : -1;
    const belowRow = gy < h ? gy * w : -1;
    const dstRow = gy * gw;
    for (let gx = 0; gx < gw; gx++) {
      const tl = aboveRow >= 0 && gx > 0 ? mask[aboveRow + gx - 1] : 0;
      const tr = aboveRow >= 0 && gx < w ? mask[aboveRow + gx] : 0;
      const bl = belowRow >= 0 && gx > 0 ? mask[belowRow + gx - 1] : 0;
      const br = belowRow >= 0 && gx < w ? mask[belowRow + gx] : 0;
      let b = 0;
      if (br && !tr) b |= 1; // East
      if (bl && !br) b |= 2; // South
      if (tl && !bl) b |= 4; // West
      if (tr && !tl) b |= 8; // North
      edges[dstRow + gx] = b;
    }
  }

  const DX = [1, 0, -1, 0];
  const DY = [0, 1, 0, -1];
  const maxSteps = gw * gh * 4;
  const exteriors: Point[][] = [];
  const holes: Point[][] = [];

  for (let sy = 0; sy < gh; sy++) {
    const rowOff = sy * gw;
    for (let sx = 0; sx < gw; sx++) {
      const startIdx = rowOff + sx;
      while (edges[startIdx] !== 0) {
        let firstDir = 0;
        while ((edges[startIdx] & (1 << firstDir)) === 0) firstDir++;
        edges[startIdx] &= ~(1 << firstDir);

        let cx = sx + DX[firstDir];
        let cy = sy + DY[firstDir];
        let prevDir = firstDir;
        const corners: Point[] = [];
        let steps = 0;

        while ((cx !== sx || cy !== sy) && steps < maxSteps) {
          steps++;
          const idx = cy * gw + cx;
          const bits = edges[idx];
          if (bits === 0) break;
          const rightDir = (prevDir + 1) & 3;
          let nextDir: number;
          if ((bits & (1 << rightDir)) !== 0) {
            nextDir = rightDir;
          } else if ((bits & (1 << prevDir)) !== 0) {
            nextDir = prevDir;
          } else {
            nextDir = 0;
            while ((bits & (1 << nextDir)) === 0) nextDir++;
          }
          edges[idx] &= ~(1 << nextDir);
          if (nextDir !== prevDir) {
            corners.push([originX + cx * scaleX, originY + cy * scaleY]);
          }
          cx += DX[nextDir];
          cy += DY[nextDir];
          prevDir = nextDir;
        }
        if (firstDir !== prevDir) {
          corners.push([originX + sx * scaleX, originY + sy * scaleY]);
        }
        if (corners.length < 3) continue;
        const signed = ringSignedArea(corners);
        const finalRing = simplifyEps > 0 ? simplifyRdp(corners, simplifyEps, true) : corners;
        if (finalRing.length < 3) continue;
        if (signed > 0) exteriors.push(finalRing);
        else if (signed < 0) holes.push(finalRing);
      }
    }
  }

  exteriors.sort((a, b) => ringArea(b) - ringArea(a));
  return { exteriors, holes };
}

/** Pure-JS scanline even-odd rasterizer for polygon rings onto a `w x h` binary mask. */
export function rasterizeRingsMask(
  rings: Point[][],
  w: number,
  h: number,
  originX: number,
  originY: number,
  scaleX: number,
  scaleY: number,
  target?: Uint8Array,
): Uint8Array {
  const mask = target ?? new Uint8Array(w * h);
  const xs: number[] = [];
  for (let py = 0; py < h; py++) {
    const y = originY + (py + 0.5) * scaleY;
    xs.length = 0;
    for (const ring of rings) {
      const n = ring.length;
      if (n < 3) continue;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const yi = ring[i][1];
        const yj = ring[j][1];
        if ((yi <= y && yj > y) || (yj <= y && yi > y)) {
          const xi = ring[i][0];
          const xj = ring[j][0];
          const x = xi + ((y - yi) * (xj - xi)) / (yj - yi);
          xs.push(x);
        }
      }
    }
    if (xs.length < 2) continue;
    xs.sort((a, b) => a - b);
    const rowOff = py * w;
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const xStart = Math.max(0, Math.floor((xs[k] - originX) / scaleX));
      const xEnd = Math.min(w - 1, Math.floor((xs[k + 1] - originX) / scaleX - 1e-6));
      for (let px = xStart; px <= xEnd; px++) {
        mask[rowOff + px] ^= 1;
      }
    }
  }
  return mask;
}

/** Exact 1D Felzenszwalb-Huttenlocher squared Euclidean distance transform. */
function edt1d(f: Float64Array, n: number, d: Float64Array, v: Int32Array, z: Float64Array): void {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const diff = q - v[k];
    d[q] = diff * diff + f[v[k]];
  }
}

/** Exact 2D squared Euclidean distance from every pixel to the nearest pixel with `mask[i] === targetVal`. */
export function edt2dSquared(mask: Uint8Array, w: number, h: number, targetVal: 0 | 1): Float64Array {
  const INF = 1e20;
  const grid = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) grid[i] = mask[i] === targetVal ? 0 : INF;
  const maxDim = Math.max(w, h);
  const f = new Float64Array(maxDim);
  const d = new Float64Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float64Array(maxDim + 1);

  for (let y = 0; y < h; y++) {
    const off = y * w;
    for (let x = 0; x < w; x++) f[x] = grid[off + x];
    edt1d(f, w, d, v, z);
    for (let x = 0; x < w; x++) grid[off + x] = d[x];
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = grid[y * w + x];
    edt1d(f, h, d, v, z);
    for (let y = 0; y < h; y++) grid[y * w + x] = d[y];
  }
  return grid;
}

/**
 * Outline of a round-capped brush stroke. Pure-JS rasterisation at bounded resolution +
 * exact grid-edge boundary tracing, returning an image-space polygon (zero DOM dependency).
 */
export function brushOutline(path: Point[], radius: number): Point[] {
  if (path.length === 0 || !Number.isFinite(radius) || radius <= 0) return [];
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const [x, y] of path) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  const pad = radius + Math.max(2, radius * 0.25);
  minX -= pad;
  minY -= pad;
  maxX += pad;
  maxY += pad;
  const span = Math.max(maxX - minX, maxY - minY, 1e-3);
  const cell = Math.max(span / 384, radius / 8, 1e-3);
  const W = Math.max(3, Math.ceil((maxX - minX) / cell) + 2);
  const H = Math.max(3, Math.ceil((maxY - minY) / cell) + 2);
  const mask = new Uint8Array(W * H);
  const rGrid = radius / cell;
  const rGrid2 = rGrid * rGrid;

  const stampCapsule = (ax: number, ay: number, bx: number, by: number) => {
    const gx0 = Math.max(0, Math.floor(Math.min(ax, bx) - rGrid - 1));
    const gy0 = Math.max(0, Math.floor(Math.min(ay, by) - rGrid - 1));
    const gx1 = Math.min(W - 1, Math.ceil(Math.max(ax, bx) + rGrid + 1));
    const gy1 = Math.min(H - 1, Math.ceil(Math.max(ay, by) + rGrid + 1));
    const dx = bx - ax;
    const dy = by - ay;
    const len2 = dx * dx + dy * dy;
    for (let py = gy0; py <= gy1; py++) {
      const cy = py + 0.5;
      const off = py * W;
      for (let px = gx0; px <= gx1; px++) {
        if (mask[off + px]) continue;
        const cx = px + 0.5;
        let t = 0;
        if (len2 > 1e-9) {
          t = Math.max(0, Math.min(1, ((cx - ax) * dx + (cy - ay) * dy) / len2));
        }
        const ex = cx - (ax + t * dx);
        const ey = cy - (ay + t * dy);
        if (ex * ex + ey * ey <= rGrid2) mask[off + px] = 1;
      }
    }
  };

  if (path.length === 1) {
    const gx = (path[0][0] - minX) / cell;
    const gy = (path[0][1] - minY) / cell;
    stampCapsule(gx, gy, gx, gy);
  } else {
    for (let i = 1; i < path.length; i++) {
      stampCapsule(
        (path[i - 1][0] - minX) / cell,
        (path[i - 1][1] - minY) / cell,
        (path[i][0] - minX) / cell,
        (path[i][1] - minY) / cell,
      );
    }
  }

  const traced = traceMaskContours(mask, W, H, minX, minY, cell, cell, cell * 0.65);
  return traced.exteriors[0] ?? [];
}

export function segmentsIntersect(a1: Point, a2: Point, b1: Point, b2: Point): boolean {
  const orient = (p: Point, q: Point, r: Point) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  const onSeg = (p: Point, q: Point, r: Point) =>
    q[0] <= Math.max(p[0], r[0]) + 1e-9 &&
    q[0] >= Math.min(p[0], r[0]) - 1e-9 &&
    q[1] <= Math.max(p[1], r[1]) + 1e-9 &&
    q[1] >= Math.min(p[1], r[1]) - 1e-9;

  const o1 = orient(a1, a2, b1);
  const o2 = orient(a1, a2, b2);
  const o3 = orient(b1, b2, a1);
  const o4 = orient(b1, b2, a2);
  if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) return true;
  if (Math.abs(o1) < 1e-9 && onSeg(a1, b1, a2)) return true;
  if (Math.abs(o2) < 1e-9 && onSeg(a1, b2, a2)) return true;
  if (Math.abs(o3) < 1e-9 && onSeg(b1, a1, b2)) return true;
  if (Math.abs(o4) < 1e-9 && onSeg(b1, a2, b2)) return true;
  return false;
}

/**
 * Test whether a Selection Mode ROI (`selRings` of type `selKind`) intersects or contains an
 * annotation `ann`. Used so every drawing tool works cleanly in QuPath Selection Mode.
 */
export function ringsIntersectOrContain(
  selRings: Point[][],
  selKind: RoiKind,
  ann: Annotation,
  tol: number,
): boolean {
  if (selRings.length === 0 || ann.rings.length === 0) return false;
  const sb = ringsBounds(selRings);
  const [ax0, ay0, ax1, ay1] = ann.bbox;
  if (sb[2] < ax0 - tol || sb[0] > ax1 + tol || sb[3] < ay0 - tol || sb[1] > ay1 + tol) return false;

  const annKind = resolveRoiType(ann);
  const annClosed = !isOpenRoi(annKind) && !isPointRoi(annKind);

  if (isPointRoi(selKind)) {
    for (const r of selRings) {
      for (const [px, py] of r) {
        if (annotationAt([ann], new Set(), px, py, tol) !== null) return true;
      }
    }
    return false;
  }

  const selClosed = !isOpenRoi(selKind);
  if (selClosed) {
    // Any annotation vertex inside selection polygon
    for (const r of ann.rings) {
      for (const [x, y] of r) {
        if (pointInRings(x, y, selRings)) return true;
      }
    }
  }
  if (annClosed) {
    // Any selection vertex inside annotation polygon
    for (const r of selRings) {
      for (const [x, y] of r) {
        if (pointInRings(x, y, ann.rings)) return true;
      }
    }
  }

  // Segment-segment intersection or proximity for lines/polylines/points
  const iterEdges = (rings: Point[][], closed: boolean, fn: (p0: Point, p1: Point) => boolean): boolean => {
    for (const r of rings) {
      if (r.length < 2) continue;
      const limit = closed && r.length >= 3 ? r.length : r.length - 1;
      for (let i = 0; i < limit; i++) {
        if (fn(r[i], r[(i + 1) % r.length])) return true;
      }
    }
    return false;
  };

  if (isPointRoi(annKind)) {
    return iterEdges(selRings, selClosed, (s0, s1) => {
      for (const r of ann.rings) {
        for (const [px, py] of r) {
          if (distToSegment(px, py, s0, s1) <= tol) return true;
        }
      }
      return false;
    });
  }

  return iterEdges(selRings, selClosed, (s0, s1) =>
    iterEdges(ann.rings, annClosed, (a0, a1) => segmentsIntersect(s0, s1, a0, a1)),
  );
}
