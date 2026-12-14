import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';

// Allow Node 24's native TS loader to resolve extensionless relative imports used by Vite/tsc.
registerHooks({
  resolve(specifier, context, nextResolve) {
    if ((specifier.startsWith('./') || specifier.startsWith('../')) && !/\.[a-z0-9]+$/i.test(specifier)) {
      try {
        return nextResolve(`${specifier}.ts`, context);
      } catch {
        try {
          return nextResolve(`${specifier}.tsx`, context);
        } catch {
          return nextResolve(specifier, context);
        }
      }
    }
    return nextResolve(specifier, context);
  },
});

const {
  annotationAt,
  brushOutline,
  clampPoint,
  classifyRings,
  constrainLineAngle,
  constrainSquare,
  convexHull,
  ellipsePolygon,
  polylineLengthUm,
  rectPolygon,
  ringArea,
  ringsIntersectOrContain,
  simplifyRdp,
} = await import('./geometry.ts');

const {
  clearRoiTypeHints,
  isAreaRoi,
  isNonAreaRoi,
  isOpenRoi,
  isPointRoi,
  isSelectionDrawing,
  rememberRoiType,
  resolveRoiType,
  resolveViewerTool,
} = await import('./roiTypes.ts');

function makeAnn(overrides) {
  return {
    id: 'a1',
    name: null,
    class_name: null,
    color: '#ff0000',
    locked: false,
    area_px: 0,
    rings: [],
    bbox: [0, 0, 0, 0],
    ...overrides,
  };
}

test('resolveViewerTool preserves polyline and wand tools and separates selection mode', () => {
  assert.equal(resolveViewerTool({ tool: 'polyline', selectionMode: false }), 'polyline');
  assert.equal(resolveViewerTool({ tool: 'wand', selectionMode: false }), 'wand');
  assert.equal(resolveViewerTool({ tool: 'rectangle', selectionMode: true }), 'rectangle');
  assert.equal(isSelectionDrawing({ tool: 'rectangle', selectionMode: true }), true);
  assert.equal(isSelectionDrawing({ tool: 'move', selectionMode: true }), false);
  assert.equal(isSelectionDrawing({ tool: 'polygon', selectionMode: false }), false);
});

test('resolveRoiType preserves explicit, hinted, and inferred non-area ROI types', () => {
  clearRoiTypeHints();
  assert.equal(resolveRoiType(makeAnn({ id: '1', roi_type: 'polyline', rings: [[[0, 0], [10, 0], [10, 10]]] })), 'polyline');
  assert.equal(resolveRoiType(makeAnn({ id: '2', rings: [[[5, 5]]] })), 'points');
  assert.equal(resolveRoiType(makeAnn({ id: '3', rings: [[[0, 0], [10, 10]]] })), 'line');

  // When backend omits roi_type on a 3-point polyline or points ROI, hint prevents turning it into polygon.
  rememberRoiType('p3', 'points');
  assert.equal(resolveRoiType(makeAnn({ id: 'p3', rings: [[[0, 0], [10, 0], [10, 10]]] })), 'points');
  assert.equal(isPointRoi('points'), true);
  assert.equal(isOpenRoi('polyline'), true);
  assert.equal(isOpenRoi('line'), true);
  assert.equal(isNonAreaRoi('points'), true);
  assert.equal(isAreaRoi('polygon'), true);
  clearRoiTypeHints();
});

test('annotationAt hit-tests points strictly at points, never phantom connecting segments', () => {
  const pts = makeAnn({
    id: 'pts',
    roi_type: 'points',
    rings: [[[0, 0], [100, 0], [100, 100]]],
    bbox: [0, 0, 100, 100],
  });
  assert.equal(annotationAt([pts], new Set(), 0, 0, 5)?.id, 'pts');
  assert.equal(annotationAt([pts], new Set(), 100, 100, 5)?.id, 'pts');
  // Midpoint along segment (0,0)->(100,0) must NOT hit a points annotation!
  assert.equal(annotationAt([pts], new Set(), 50, 0, 5), null);
  // Interior of triangle formed by the 3 points must NOT hit!
  assert.equal(annotationAt([pts], new Set(), 70, 30, 5), null);
});

test('annotationAt hit-tests open polylines without closing edge and prioritizes over background tissue', () => {
  const tissue = makeAnn({
    id: 'tissue',
    roi_type: 'polygon',
    area_px: 10000,
    rings: [rectPolygon([0, 0], [100, 100])],
    bbox: [0, 0, 100, 100],
  });
  const poly = makeAnn({
    id: 'pl',
    roi_type: 'polyline',
    area_px: 0,
    rings: [[[10, 10], [90, 10], [90, 90]]],
    bbox: [10, 10, 90, 90],
  });
  // Directly on the polyline segment hits the polyline even though tissue encloses it.
  assert.equal(annotationAt([tissue, poly], new Set(), 50, 10, 4)?.id, 'pl');
  // On the hypothetical closing diagonal (50, 50) between (90,90) and (10,10) must hit tissue, NOT polyline!
  assert.equal(annotationAt([tissue, poly], new Set(), 50, 50, 4)?.id, 'tissue');
});

test('annotationAt checks closing edge of closed polygons and respects holes', () => {
  const donut = makeAnn({
    id: 'donut',
    roi_type: 'polygon',
    area_px: 8400,
    rings: [rectPolygon([0, 0], [100, 100]), rectPolygon([30, 30], [70, 70])],
    bbox: [0, 0, 100, 100],
  });
  // Inside exterior ring
  assert.equal(annotationAt([donut], new Set(), 15, 15, 2)?.id, 'donut');
  // Inside interior hole must NOT hit
  assert.equal(annotationAt([donut], new Set(), 50, 50, 2), null);
  // On the closing edge (left side x=0, y=50 from (0,100) back to (0,0)) within tol
  assert.equal(annotationAt([donut], new Set(), -1, 50, 2)?.id, 'donut');
});

test('constrainSquare, constrainLineAngle, clampPoint, and polylineLengthUm', () => {
  assert.deepEqual(constrainSquare([10, 10], [40, 20]), [40, 40]);
  assert.deepEqual(constrainSquare([10, 10], [0, -20]), [-20, -20]);
  const snapped = constrainLineAngle([0, 0], [100, 10]);
  assert.ok(Math.abs(snapped[1]) < 1e-6);
  assert.deepEqual(clampPoint([-5, 500], 200, 300), [0, 300]);

  const len = polylineLengthUm([[0, 0], [10, 0], [10, 20]], 0.5, 0.5);
  assert.equal(len.unit, 'µm');
  assert.ok(Math.abs(len.value - 15) < 1e-6);
});

test('brushOutline produces a valid closed non-empty polygon in pure JS without DOM', () => {
  const dot = brushOutline([[50, 50]], 10);
  assert.ok(dot.length >= 6);
  const dotArea = ringArea(dot);
  // Circle of radius 10 has area ~314 px^2
  assert.ok(dotArea > 260 && dotArea < 370, `expected ~314, got ${dotArea}`);

  const stroke = brushOutline([[20, 20], [80, 20]], 8);
  assert.ok(stroke.length >= 6);
  const strokeArea = ringArea(stroke);
  // Capsule length 60, width 16 + caps pi*64 ~= 960 + 201 = 1161
  assert.ok(strokeArea > 1000 && strokeArea < 1350, `expected ~1161, got ${strokeArea}`);
});

test('simplifyRdp preserves open polylines vs closed polygons and convexHull wraps concave shapes', () => {
  const line = [[0, 0], [50, 0.1], [100, 0]];
  const simpOpen = simplifyRdp(line, 1.0, false);
  assert.equal(simpOpen.length, 2);
  assert.deepEqual(simpOpen, [[0, 0], [100, 0]]);

  const star = [[0, 0], [50, 40], [100, 0], [60, 50], [100, 100], [50, 60], [0, 100], [40, 50]];
  const hull = convexHull(star);
  assert.equal(hull.length, 4);
  assert.ok(Math.abs(ringArea(hull) - 10000) < 1e-6);
});

test('classifyRings separates exterior rings and assigns holes to enclosing exteriors', () => {
  const ext1 = rectPolygon([0, 0], [100, 100]);
  const hole1 = rectPolygon([20, 20], [40, 40]);
  const ext2 = rectPolygon([200, 0], [300, 100]);
  const hole2 = rectPolygon([220, 20], [250, 50]);
  const c = classifyRings([ext1, hole1, ext2, hole2]);
  assert.equal(c.exteriors.length, 2);
  assert.equal(c.holes.length, 2);
  assert.equal(c.grouped.length, 2);
  assert.equal(c.grouped[0].holes.length, 1);
  assert.equal(c.grouped[1].holes.length, 1);
});

test('ringsIntersectOrContain selects matching annotations in Selection Mode across ROI types', () => {
  const rectAnn = makeAnn({ id: 'r1', roi_type: 'rectangle', rings: [rectPolygon([20, 20], [60, 60])], bbox: [20, 20, 60, 60] });
  const farAnn = makeAnn({ id: 'r2', roi_type: 'rectangle', rings: [rectPolygon([200, 200], [240, 240])], bbox: [200, 200, 240, 240] });
  const ptAnn = makeAnn({ id: 'p1', roi_type: 'points', rings: [[[40, 40]]], bbox: [40, 40, 40, 40] });

  const selBox = [rectPolygon([0, 0], [100, 100])];
  assert.equal(ringsIntersectOrContain(selBox, 'rectangle', rectAnn, 2), true);
  assert.equal(ringsIntersectOrContain(selBox, 'rectangle', ptAnn, 2), true);
  assert.equal(ringsIntersectOrContain(selBox, 'rectangle', farAnn, 2), false);

  // Line selection crossing rectangle edge
  assert.equal(ringsIntersectOrContain([[[0, 40], [100, 40]]], 'line', rectAnn, 2), true);
  assert.equal(ringsIntersectOrContain([[[0, 120], [100, 120]]], 'line', rectAnn, 2), false);

  // Ellipse selection
  const selEll = [ellipsePolygon([10, 10], [70, 70])];
  assert.equal(ringsIntersectOrContain(selEll, 'ellipse', ptAnn, 2), true);
});
