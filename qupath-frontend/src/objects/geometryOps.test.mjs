import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';

registerHooks({
  resolve(specifier, context, nextResolve) {
    if ((specifier.startsWith('./') || specifier.startsWith('../')) && !/\.[a-z0-9]+$/i.test(specifier)) {
      try {
        return nextResolve(`${specifier}.ts`, context);
      } catch {
        return nextResolve(specifier, context);
      }
    }
    return nextResolve(specifier, context);
  },
});

const { rectPolygon, ringArea, ringsBounds } = await import('../viewer/geometry.ts');
const {
  bufferPolygonRings,
  buildFullImageRect,
  buildSpecifiedRoi,
  convexHullRings,
  duplicateRings,
  fillHolesRings,
  flipRings,
  mergePolygonsRings,
  scaleRings,
  simplifyAnnotationRings,
  splitMultipartRings,
  translateRings,
} = await import('./geometryOps.ts');

test('buildFullImageRect and buildSpecifiedRoi respect units and image bounds', () => {
  const full = buildFullImageRect(1000, 800);
  assert.equal(full.length, 1);
  assert.equal(ringArea(full[0]), 800000);

  // Calibrated 0.5 um/px -> 100 um = 200 px centered at (500 um = 1000 px, clamped to width 1000)
  const rect = buildSpecifiedRoi({
    shape: 'rectangle',
    x: 200,
    y: 200,
    width: 100,
    height: 50,
    centered: true,
    unit: 'um',
    pixelWidthUm: 0.5,
    pixelHeightUm: 0.5,
    imageWidth: 1000,
    imageHeight: 1000,
  });
  assert.ok(rect);
  assert.equal(rect.roiType, 'rectangle');
  assert.deepEqual(ringsBounds(rect.rings), [300, 350, 500, 450]);

  const pt = buildSpecifiedRoi({
    shape: 'points',
    x: 1500,
    y: -10,
    width: 0,
    height: 0,
    unit: 'px',
    pixelWidthUm: null,
    pixelHeightUm: null,
    imageWidth: 1000,
    imageHeight: 800,
  });
  assert.ok(pt);
  assert.equal(pt.roiType, 'points');
  assert.deepEqual(pt.rings, [[[1000, 0]]]);

  const line = buildSpecifiedRoi({
    shape: 'line',
    x: 10,
    y: 20,
    x2: 110,
    y2: 20,
    width: 0,
    height: 0,
    unit: 'px',
    pixelWidthUm: null,
    pixelHeightUm: null,
    imageWidth: 1000,
    imageHeight: 800,
  });
  assert.ok(line);
  assert.equal(line.roiType, 'line');
  assert.equal(line.rings[0].length, 2);
});

test('translateRings, scaleRings, flipRings, and duplicateRings stay within image bounds', () => {
  const sq = [rectPolygon([100, 100], [200, 200])];

  // Translating far right clamps smoothly without crushing width
  const moved = translateRings(sq, 900, 0, 500, 500);
  assert.deepEqual(ringsBounds(moved), [400, 100, 500, 200]);

  const scaled = scaleRings(sq, 2, 0.5, 500, 500);
  assert.deepEqual(ringsBounds(scaled), [50, 125, 250, 175]);

  const tri = [[[0, 0], [100, 0], [0, 50]]];
  const flipped = flipRings(tri, 'x', 500, 500);
  assert.equal(flipped[0].length, 3);

  const dup = duplicateRings([rectPolygon([450, 450], [500, 500])], 20, 500, 500);
  // Near bottom-right corner -> offsets negatively so it stays inside bounds
  assert.deepEqual(ringsBounds(dup), [430, 430, 480, 480]);
});

test('simplifyAnnotationRings keeps open polylines open and ignores points/lines', () => {
  const poly = [[[0, 0], [50, 0.2], [100, 0], [100, 100]]];
  const simp = simplifyAnnotationRings(poly, 'polyline', 1);
  assert.equal(simp[0].length, 3);
  assert.deepEqual(simp[0], [[0, 0], [100, 0], [100, 100]]);

  const pts = [[[10, 10], [20, 20], [30, 30]]];
  assert.deepEqual(simplifyAnnotationRings(pts, 'points', 5), pts);
});

test('convexHullRings, fillHolesRings, and splitMultipartRings handle multi-ring shapes accurately', () => {
  const ext1 = rectPolygon([0, 0], [100, 100]);
  const hole1 = rectPolygon([20, 20], [40, 40]);
  const ext2 = rectPolygon([200, 0], [300, 100]);
  const rings = [ext1, hole1, ext2];

  const filled = fillHolesRings(rings);
  assert.equal(filled.length, 2);

  const parts = splitMultipartRings(rings);
  assert.equal(parts.length, 2);
  assert.equal(parts[0].holes.length, 1);
  assert.equal(parts[1].holes.length, 0);

  const hull = convexHullRings([[[0, 0], [50, 20], [100, 0], [100, 100], [0, 100]]]);
  assert.equal(hull.length, 1);
  assert.equal(hull[0].length, 4);
});

test('mergePolygonsRings merges both disjoint and overlapping area polygons', () => {
  const a = [rectPolygon([0, 0], [100, 100])];
  const b = [rectPolygon([200, 0], [300, 100])];
  const disjoint = mergePolygonsRings([a, b], 1000, 1000);
  assert.equal(disjoint.exteriors.length, 2);

  // Overlapping two 100x100 squares offset by 50 -> combined 150x100 = 15,000 px^2
  const c = [rectPolygon([50, 0], [150, 100])];
  const merged = mergePolygonsRings([a, c], 1000, 1000);
  assert.equal(merged.exteriors.length, 1);
  const area = ringArea(merged.exteriors[0]);
  assert.ok(Math.abs(area - 15000) < 300, `expected ~15000, got ${area}`);
});

test('bufferPolygonRings expands and erodes polygons accurately within image bounds', () => {
  const sq = [rectPolygon([100, 100], [200, 200])]; // 100x100 = 10,000 px^2

  const expanded = bufferPolygonRings(sq, 20, 500, 500);
  assert.equal(expanded.exteriors.length, 1);
  const expArea = ringArea(expanded.exteriors[0]);
  // Rounded expansion of 100x100 by r=20: 10000 + 4*100*20 + pi*400 ~= 19256 px^2
  assert.ok(expArea > 17500 && expArea < 21000, `expected ~19256, got ${expArea}`);

  const eroded = bufferPolygonRings(sq, -20, 500, 500);
  assert.equal(eroded.exteriors.length, 1);
  const eroArea = ringArea(eroded.exteriors[0]);
  // Erosion by 20 leaves ~60x60 = 3600 px^2
  assert.ok(eroArea > 3100 && eroArea < 4200, `expected ~3600, got ${eroArea}`);

  // Over-erosion returns empty exteriors instead of invalid inverted geometry
  const vanished = bufferPolygonRings(sq, -80, 500, 500);
  assert.equal(vanished.exteriors.length, 0);
});

test('simplification is only available for vertex-based paths and areas', async () => {
  const { canSimplifyRoi } = await import('../viewer/roiTypes.ts');
  for (const type of ['rectangle', 'ellipse', 'points', 'line']) assert.equal(canSimplifyRoi(type), false);
  for (const type of ['polygon', 'polyline', 'brush']) assert.equal(canSimplifyRoi(type), true);
});
