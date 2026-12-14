import assert from 'node:assert/strict';
import test from 'node:test';
import {
  bboxToRegion,
  buildExtensionsMenu,
  buildImageJMenu,
  estimateRegionOutput,
  findSelectedAnnotation,
} from './logic.ts';

test('bboxToRegion clamps annotation bounds cleanly inside slide dimensions', () => {
  assert.deepEqual(bboxToRegion([-10, 5.2, 120.7, 300], 100, 200), [0, 5, 100, 195]);
  assert.deepEqual(bboxToRegion([10, 20, 10, 20], 100, 200), [10, 20, 1, 1]);
});

test('estimateRegionOutput clamps oversized full-slide exports to safe dimension limits', () => {
  const slide = {
    width: 40000,
    height: 20000,
    n_channels: 6,
    pixel_type: 'UINT16',
    is_rgb: false,
  };
  const tiff = estimateRegionOutput(slide, [0, 0, 40000, 20000], 1, 'tiff');
  assert.equal(tiff.clamped, true);
  assert.equal(tiff.outWidth, 4096);
  assert.equal(tiff.outHeight, 2048);
  assert.equal(tiff.channels, 6);

  const png = estimateRegionOutput(slide, [0, 0, 40000, 20000], 1, 'png');
  assert.equal(png.clamped, true);
  assert.equal(png.outWidth, 2048);
  assert.equal(png.outHeight, 1024);
  assert.equal(png.channels, 3);
});

test('buildExtensionsMenu and buildImageJMenu respect project/slide/busy states', () => {
  const noop = () => {};
  const extNoProj = buildExtensionsMenu({
    hasProject: false,
    hasSlide: false,
    busy: false,
    onOpenProjectClassic: noop,
    onOpenGroovyClassic: noop,
    onLaunchClassic: noop,
    onShowImageJ: noop,
    onOpenSendRegion: noop,
    onSendSnapshot: noop,
    onOpenMacroRunner: noop,
    onSetPluginsDir: noop,
    onOpenSetup: noop,
  });
  const openProj = extNoProj.find((e) => e.label === 'Open project in Classic QuPath');
  const groovy = extNoProj.find((e) => e.label === 'Open in Classic for Groovy scripting');
  const setup = extNoProj.find((e) => e.label === 'Configure external tools...');
  assert.equal(openProj?.disabled, true);
  assert.equal(groovy?.disabled, true);
  assert.equal(setup?.disabled, undefined);

  const ijWithSlide = buildImageJMenu({
    hasSlide: true,
    busy: false,
    onShowImageJ: noop,
    onOpenSendRegion: noop,
    onSendSnapshot: noop,
    onSetPluginsDir: noop,
    onOpenMacroRunner: noop,
    onConfigureImageJ: noop,
  });
  assert.equal(ijWithSlide.find((e) => e.label === 'Show ImageJ')?.disabled, false);
  assert.equal(ijWithSlide.find((e) => e.label === 'Send region to ImageJ')?.disabled, false);
  assert.equal(ijWithSlide.find((e) => e.label === 'Send snapshot to ImageJ')?.disabled, false);
  assert.equal(ijWithSlide.find((e) => e.label === 'ImageJ macro runner')?.disabled, false);
});

test('findSelectedAnnotation matches stringified numeric or UUID ids', () => {
  const anns = [
    { id: 1, name: 'A', class_name: null, color: null, locked: false, area_px: 10, rings: [], bbox: [0, 0, 10, 10] },
    { id: 'u-2', name: 'B', class_name: null, color: null, locked: false, area_px: 10, rings: [], bbox: [5, 5, 15, 15] },
  ];
  assert.equal(findSelectedAnnotation(anns, '1')?.name, 'A');
  assert.equal(findSelectedAnnotation(anns, 'u-2')?.name, 'B');
  assert.equal(findSelectedAnnotation(anns, '999'), null);
});
