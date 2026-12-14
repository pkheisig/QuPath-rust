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

const { rectPolygon } = await import('../viewer/geometry.ts');
const { annotationsToGeoJson, parseGeoJsonAnnotations } = await import('./geojson.ts');

test('annotationsToGeoJson and parseGeoJsonAnnotations round-trip all ROI types without converting non-area ROIs into polygons', () => {
  const annotations = [
    {
      id: 'poly-hole',
      name: 'Tumor',
      class_name: 'Tumor',
      color: '#ff0000',
      locked: true,
      area_px: 8400,
      roi_type: 'polygon',
      rings: [rectPolygon([10, 10], [110, 110]), rectPolygon([30, 30], [70, 70])],
      bbox: [10, 10, 110, 110],
    },
    {
      id: 'line-1',
      name: 'Scale',
      class_name: null,
      color: '#00ff00',
      locked: false,
      area_px: 0,
      roi_type: 'line',
      rings: [[[5, 5], [55, 5]]],
      bbox: [5, 5, 55, 5],
    },
    {
      id: 'polyline-1',
      name: 'Vessel',
      class_name: 'Stroma',
      color: '#0000ff',
      locked: false,
      area_px: 0,
      roi_type: 'polyline',
      rings: [[[0, 0], [20, 10], [40, 5]]],
      bbox: [0, 0, 40, 10],
    },
    {
      id: 'pt-single',
      name: 'Marker',
      class_name: null,
      color: '#ffff00',
      locked: false,
      area_px: 0,
      roi_type: 'points',
      rings: [[[25, 35]]],
      bbox: [25, 35, 25, 35],
    },
    {
      id: 'pt-multi',
      name: 'Nuclei',
      class_name: 'Positive',
      color: '#ff00ff',
      locked: false,
      area_px: 0,
      roi_type: 'points',
      rings: [[[10, 10], [20, 20], [30, 30]]],
      bbox: [10, 10, 30, 30],
    },
  ];

  const fc = annotationsToGeoJson(annotations, { z: 2, t: 1 });
  assert.equal(fc.type, 'FeatureCollection');
  assert.equal(fc.features.length, 5);

  assert.equal(fc.features[0].geometry.type, 'Polygon');
  assert.equal(fc.features[0].geometry.coordinates.length, 2); // exterior + 1 hole
  assert.deepEqual(fc.features[0].properties.plane, { c: -1, z: 2, t: 1 });
  assert.equal(fc.features[0].properties.isLocked, true);

  assert.equal(fc.features[1].geometry.type, 'LineString');
  assert.equal(fc.features[2].geometry.type, 'LineString');
  assert.equal(fc.features[3].geometry.type, 'Point');
  assert.equal(fc.features[4].geometry.type, 'MultiPoint');

  const roundTrip = parseGeoJsonAnnotations(JSON.stringify(fc), 500, 500);
  assert.equal(roundTrip.length, 5);

  assert.equal(roundTrip[0].roiType, 'polygon');
  assert.equal(roundTrip[0].rings.length, 1);
  assert.equal(roundTrip[0].holes.length, 1);
  assert.equal(roundTrip[0].locked, true);
  assert.equal(roundTrip[0].className, 'Tumor');
  assert.equal(roundTrip[0].color, '#ff0000');

  assert.equal(roundTrip[1].roiType, 'line');
  assert.equal(roundTrip[1].rings[0].length, 2);

  assert.equal(roundTrip[2].roiType, 'polyline');
  assert.equal(roundTrip[2].rings[0].length, 3);

  assert.equal(roundTrip[3].roiType, 'points');
  assert.equal(roundTrip[3].rings[0].length, 1);

  assert.equal(roundTrip[4].roiType, 'points');
  assert.equal(roundTrip[4].rings[0].length, 3);
});

test('parseGeoJsonAnnotations clamps out-of-bounds coordinates and supports MultiPolygon', () => {
  const raw = JSON.stringify({
    type: 'Feature',
    properties: { name: 'MP', classification: { name: 'Tissue', color: [0, 128, 255] } },
    geometry: {
      type: 'MultiPolygon',
      coordinates: [
        [[[-50, -50], [200, -50], [200, 200], [-50, 200], [-50, -50]]],
        [[[300, 300], [600, 300], [600, 600], [300, 600], [300, 300]]],
      ],
    },
  });

  const imported = parseGeoJsonAnnotations(raw, 400, 400);
  assert.equal(imported.length, 1);
  assert.equal(imported[0].rings.length, 2);
  assert.equal(imported[0].color, '#0080ff');
  for (const r of imported[0].rings) {
    for (const [x, y] of r) {
      assert.ok(x >= 0 && x <= 400 && y >= 0 && y <= 400);
    }
  }
});
