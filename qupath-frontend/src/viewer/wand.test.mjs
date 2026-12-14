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

const { wandRegionFromRgba } = await import('./wand.ts');

function makeRgba(w, h, fillFn) {
  const buf = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const [r, g, b] = fillFn(x, y);
      const o = (y * w + x) * 4;
      buf[o] = r;
      buf[o + 1] = g;
      buf[o + 2] = b;
      buf[o + 3] = 255;
    }
  }
  return buf;
}

test('wandRegionFromRgba grows a bright square blob and maps back to slide image coordinates', () => {
  const w = 64;
  const h = 64;
  // 20x20 bright square at [20..40) x [20..40) on dark background
  const rgba = makeRgba(w, h, (x, y) => (x >= 20 && x < 40 && y >= 20 && y < 40 ? [220, 60, 180] : [10, 10, 10]));

  const res = wandRegionFromRgba(rgba, w, h, 30, 30, {
    tolerance: 25,
    sigma: 0,
    maxRadiusPx: 40,
    originX: 1000,
    originY: 2000,
    scaleX: 2,
    scaleY: 2,
    imageWidth: 5000,
    imageHeight: 5000,
  });

  assert.ok(res, 'expected non-null wand region');
  assert.equal(res.pixelCount, 400);
  // 20x20 grid pixels * 2x2 scale = 40x40 = 1600 px^2
  assert.ok(Math.abs(res.areaPx - 1600) < 50, `expected ~1600 px^2, got ${res.areaPx}`);
  for (const [x, y] of res.ring) {
    assert.ok(x >= 1038 && x <= 1082, `x out of expected blob range: ${x}`);
    assert.ok(y >= 2038 && y <= 2082, `y out of expected blob range: ${y}`);
  }
});

test('wandRegionFromRgba respects maxRadiusPx and image bounds clamping', () => {
  const w = 80;
  const h = 80;
  const rgba = makeRgba(w, h, () => [180, 180, 180]);

  const res = wandRegionFromRgba(rgba, w, h, 40, 40, {
    tolerance: 20,
    sigma: 1,
    maxRadiusPx: 10,
    originX: 0,
    originY: 0,
    scaleX: 1,
    scaleY: 1,
    imageWidth: 45,
    imageHeight: 45,
  });

  assert.ok(res);
  // Circle of radius 10 has ~314 pixels; contour clamped to imageWidth=45, imageHeight=45
  assert.ok(res.pixelCount >= 280 && res.pixelCount <= 340, `got ${res.pixelCount}`);
  for (const [x, y] of res.ring) {
    assert.ok(x >= 0 && x <= 45);
    assert.ok(y >= 0 && y <= 45);
  }
});

test('wandRegionFromRgba returns null on out-of-bounds seed', () => {
  const rgba = makeRgba(16, 16, () => [100, 100, 100]);
  const res = wandRegionFromRgba(rgba, 16, 16, -2, 5, {
    tolerance: 20,
    sigma: 0,
    maxRadiusPx: 10,
    originX: 0,
    originY: 0,
    scaleX: 1,
    scaleY: 1,
    imageWidth: 100,
    imageHeight: 100,
  });
  assert.equal(res, null);
});
