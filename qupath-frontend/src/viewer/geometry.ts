import type { Annotation, Point } from '../api/types';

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

function distToSegment(px: number, py: number, a: Point, b: Point): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len2 = dx * dx + dy * dy;
  const t = len2 > 0 ? Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / len2)) : 0;
  const x = a[0] + t * dx;
  const y = a[1] + t * dy;
  return Math.hypot(px - x, py - y);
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

/** Topmost (smallest) annotation under an image-space point. `tol` in image px catches lines/points. */
export function annotationAt(annotations: Annotation[], hidden: Set<string>, x: number, y: number, tol: number): Annotation | null {
  let best: Annotation | null = null;
  let bestArea = Infinity;
  const tol2 = tol * tol;
  for (const a of annotations) {
    if (hidden.has(String(a.id))) continue;
    const [x0, y0, x1, y1] = a.bbox;
    if (x < x0 - tol || x > x1 + tol || y < y0 - tol || y > y1 + tol) continue;
    const rBoxes = getRingBBoxes(a);
    let hit = false;
    const closed = a.rings.some((r) => r.length >= 3) && a.roi_type !== 'line' && a.roi_type !== 'points';
    if (closed) {
      // Fast per-ring bbox rejection skips ~99% of rings in 266-ring Tissue annotations!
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
        for (let i = 1; i < r.length; i++) {
          const ax = r[i - 1][0];
          const ay = r[i - 1][1];
          const bx = r[i][0];
          const by = r[i][1];
          // Quick segment bbox reject before division/sqrt!
          if (
            (ax < x - tol && bx < x - tol) ||
            (ax > x + tol && bx > x + tol) ||
            (ay < y - tol && by < y - tol) ||
            (ay > y + tol && by > y + tol)
          ) {
            continue;
          }
          if (distToSegment(x, y, r[i - 1], r[i]) <= tol) {
            hit = true;
            break outer;
          }
        }
        if (a.roi_type === 'points') {
          for (let i = 0; i < r.length; i++) {
            const dx = r[i][0] - x;
            const dy = r[i][1] - y;
            if (dx * dx + dy * dy <= tol2) {
              hit = true;
              break outer;
            }
          }
        }
      }
    }
    if (hit) {
      const area = a.area_px > 0 ? a.area_px : (x1 - x0) * (y1 - y0);
      if (area < bestArea) {
        best = a;
        bestArea = area;
      }
    }
  }
  return best;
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

/**
 * Outline of a round-capped brush stroke. Rasterises the stroke at bounded resolution
 * and traces the outer boundary (Moore-neighbour), returning an image-space polygon.
 */
export function brushOutline(path: Point[], radius: number): Point[] {
  if (path.length === 0) return [];
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const [x, y] of path) {
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
  }
  minX -= radius + 2;
  minY -= radius + 2;
  maxX += radius + 2;
  maxY += radius + 2;
  const span = Math.max(maxX - minX, maxY - minY);
  const cell = Math.max(span / 768, radius / 6, 1e-3);
  const W = Math.max(3, Math.ceil((maxX - minX) / cell) + 2);
  const H = Math.max(3, Math.ceil((maxY - minY) / cell) + 2);
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return [];
  ctx.fillStyle = '#fff';
  ctx.strokeStyle = '#fff';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = (radius * 2) / cell;
  const tx = (x: number) => (x - minX) / cell + 1;
  const ty = (y: number) => (y - minY) / cell + 1;
  ctx.beginPath();
  ctx.moveTo(tx(path[0][0]), ty(path[0][1]));
  for (const [x, y] of path) ctx.lineTo(tx(x), ty(y));
  if (path.length === 1) {
    ctx.arc(tx(path[0][0]), ty(path[0][1]), radius / cell, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.stroke();
  }
  const px = ctx.getImageData(0, 0, W, H).data;
  const fg = (x: number, y: number) => x >= 0 && y >= 0 && x < W && y < H && px[(y * W + x) * 4 + 3] > 127;

  let sx = -1;
  let sy = -1;
  search: for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (fg(x, y)) {
        sx = x;
        sy = y;
        break search;
      }
    }
  }
  if (sx < 0) return [];

  const dirs: Point[] = [
    [-1, 0],
    [-1, -1],
    [0, -1],
    [1, -1],
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
  ];
  const dirIndex = (dx: number, dy: number) => dirs.findIndex((d) => d[0] === dx && d[1] === dy);
  const contour: Point[] = [[sx, sy]];
  let cx = sx;
  let cy = sy;
  let bx = sx - 1;
  let by = sy;
  const cap = W * H * 4;
  for (let iter = 0; iter < cap; iter++) {
    const k = dirIndex(bx - cx, by - cy);
    let found = false;
    for (let i = 1; i <= 8; i++) {
      const idx = (k + i) % 8;
      const nx = cx + dirs[idx][0];
      const ny = cy + dirs[idx][1];
      if (fg(nx, ny)) {
        const prev = dirs[(idx + 7) % 8];
        bx = cx + prev[0];
        by = cy + prev[1];
        cx = nx;
        cy = ny;
        found = true;
        break;
      }
    }
    if (!found) break;
    if (cx === sx && cy === sy) break;
    contour.push([cx, cy]);
  }

  // Drop collinear grid steps, then map back to image space.
  const out: Point[] = [];
  for (let i = 0; i < contour.length; i++) {
    const p = contour[(i - 1 + contour.length) % contour.length];
    const c = contour[i];
    const n = contour[(i + 1) % contour.length];
    if ((c[0] - p[0]) * (n[1] - c[1]) - (c[1] - p[1]) * (n[0] - c[0]) !== 0 || contour.length < 4) {
      out.push([minX + (c[0] - 1 + 0.5) * cell, minY + (c[1] - 1 + 0.5) * cell]);
    }
  }
  return out;
}

export function boundsOf(points: Point[]): [number, number, number, number] {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const [x, y] of points) {
    x0 = Math.min(x0, x);
    y0 = Math.min(y0, y);
    x1 = Math.max(x1, x);
    y1 = Math.max(y1, y);
  }
  return [x0, y0, x1, y1];
}
