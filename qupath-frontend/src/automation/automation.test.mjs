import assert from 'node:assert/strict';
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import { describe, test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

// Minimal Node 24 resolve hook so extensionless TS imports inside src/ resolve cleanly under node --test.
registerHooks({
  resolve(specifier, context, nextResolve) {
    if ((specifier.startsWith('./') || specifier.startsWith('../')) && !path.extname(specifier) && context.parentURL) {
      const parentDir = path.dirname(fileURLToPath(context.parentURL));
      for (const ext of ['.ts', '.tsx']) {
        const candidate = path.resolve(parentDir, `${specifier}${ext}`);
        if (fs.existsSync(candidate)) {
          return nextResolve(pathToFileURL(candidate).href, context);
        }
      }
    }
    return nextResolve(specifier, context);
  },
});

// Provide minimal browser globals used by store.ts when imported transitively by runtime.ts.
if (typeof globalThis.localStorage === 'undefined') {
  globalThis.localStorage = {
    getItem: () => null,
    setItem: () => undefined,
    removeItem: () => undefined,
    clear: () => undefined,
    key: () => null,
    length: 0,
  };
}

const { parseScript } = await import('./parser.ts');
const { validateScript } = await import('./validator.ts');
const { WATERSHED_PLUGIN, parseCellDetectOptions } = await import('./commands.ts');
const { executeScript, executeWorkflow } = await import('./runtime.ts');
const {
  buildScriptFromSteps,
  clearSlideHistory,
  getSlideHistory,
  makeSlideKey,
  parseWorkflowJson,
  recordCommand,
  resetAllHistory,
  serializeWorkflow,
  withRecordingPaused,
} = await import('./history.ts');

function createMockAdapter(overrides = {}) {
  const calls = [];
  const state = {
    hasProject: true,
    projectRev: 1,
    projectName: 'DemoProject',
    projectEntries: [
      { index: 0, name: 'Slide_01.ome.tif' },
      { index: 1, name: 'Slide_02.ome.tif' },
    ],
    slideIndex: 0,
    hasSlide: true,
    slideLoading: false,
    info: {
      index: 0,
      id: 'slide-0',
      name: 'Slide_01.ome.tif',
      width: 2000,
      height: 1500,
      tile_width: 256,
      tile_height: 256,
      pixel_width_um: 0.5,
      pixel_height_um: 0.5,
      n_channels: 2,
      n_z: 3,
      n_t: 2,
      pixel_type: 'uint16',
      is_rgb: false,
      magnification: 20,
      levels: [],
      overview_level: 0,
      channels: [],
      object_counts: { annotations: 1, detections: 10, cells: 40, total: 51 },
      class_counts: [{ name: 'Tumor', color: '#ff0000', count: 30 }],
      rtree_ready: true,
      dirty: false,
    },
    channels: [
      { index: 0, name: 'DAPI', color: '#0000ff', min: 0, max: 1000, visible: true },
      { index: 1, name: 'CD3', color: '#00ff00', min: 0, max: 500, visible: true },
    ],
    defaultChannels: [
      { index: 0, name: 'DAPI', color: '#0000ff', min: 0, max: 1000, visible: true },
      { index: 1, name: 'CD3', color: '#00ff00', min: 0, max: 500, visible: true },
    ],
    hasHistograms: true,
    histograms: [
      { index: 0, p01: 12, p999: 840, max: 1000 },
      { index: 1, p01: 5, p999: 420, max: 500 },
    ],
    annotations: [
      {
        id: 'ann-1',
        name: 'ROI 1',
        class_name: 'Tissue',
        color: '#00ff00',
        locked: false,
        area_px: 10000,
        rings: [[[0, 0], [100, 0], [100, 100], [0, 100]]],
        bbox: [0, 0, 100, 100],
      },
      {
        id: 'ann-locked',
        name: 'Locked ROI',
        class_name: 'Tumor',
        color: '#ff0000',
        locked: true,
        area_px: 5000,
        rings: [[[10, 10], [80, 10], [80, 80], [10, 80]]],
        bbox: [10, 10, 80, 80],
      },
    ],
    selectedAnnotation: null,
    classCounts: [{ name: 'Tumor', count: 30 }],
    z: 0,
    t: 0,
    ...overrides,
  };

  let nextAnnId = 2;

  const adapter = {
    state,
    calls,
    getContext: () => ({ ...state }),
    async selectSlide(index) {
      calls.push({ op: 'selectSlide', index });
      const entry = state.projectEntries.find((e) => e.index === index);
      if (!entry) return { ok: false, error: `Slide ${index} not found` };
      state.slideIndex = index;
      state.info = { ...state.info, index, id: `slide-${index}`, name: entry.name };
      return { ok: true, value: state.info };
    },
    async syncSlideData() {
      calls.push({ op: 'syncSlideData', slideIndex: state.slideIndex });
    },
    async ensureHistograms() {
      calls.push({ op: 'ensureHistograms' });
      return { ok: true };
    },
    async mutateAnnotations(body) {
      calls.push({ op: 'mutateAnnotations', slideIndex: state.slideIndex, body });
      if (body.action === 'add') {
        const ann = {
          id: `ann-${++nextAnnId}`,
          name: body.name ?? null,
          class_name: body.class_name ?? null,
          color: '#ff0000',
          locked: false,
          area_px: 1000,
          rings: body.rings,
          bbox: [0, 0, 100, 100],
        };
        state.annotations = [...state.annotations, ann];
        return { ok: true, value: { annotation: ann } };
      }
      if (body.action === 'update') {
        state.annotations = state.annotations.map((a) =>
          String(a.id) === String(body.id)
            ? {
                ...a,
                class_name: body.class_name !== undefined ? body.class_name : a.class_name,
                locked: body.locked !== undefined ? body.locked : a.locked,
                name: body.name !== undefined ? body.name : a.name,
              }
            : a,
        );
        const updated = state.annotations.find((a) => String(a.id) === String(body.id));
        return { ok: true, value: { annotation: updated } };
      }
      if (body.action === 'delete') {
        state.annotations = state.annotations.filter((a) => String(a.id) !== String(body.id));
        return { ok: true, value: { deleted_id: body.id } };
      }
      return { ok: true, value: {} };
    },
    setSelectedAnnotation(id) {
      calls.push({ op: 'setSelectedAnnotation', id });
      state.selectedAnnotation = id;
    },
    async detectCells(params) {
      calls.push({ op: 'detectCells', slideIndex: state.slideIndex, params });
      return {
        ok: true,
        value: {
          ok: true,
          detected_count: 128,
          elapsed_ms: 42,
          t_fetch_ms: 10,
          t_detect_ms: 25,
          t_store_ms: 7,
          tiles_processed: 4,
          downsample: 1,
        },
      };
    },
    async detectTissue(params) {
      calls.push({ op: 'detectTissue', slideIndex: state.slideIndex, params });
      return { ok: true, value: { polygons_count: 2 } };
    },
    async runClassifier(name) {
      calls.push({ op: 'runClassifier', slideIndex: state.slideIndex, name });
      if (name === 'MissingClassifier') {
        return { ok: false, error: 'Classifier "MissingClassifier" not found' };
      }
      return {
        ok: true,
        value: {
          classified_count: 128,
          elapsed_ms: 15,
          class_counts: [{ name: 'Tumor', color: '#ff0000', count: 128 }],
          missing_features: [],
        },
      };
    },
    async applyChannels(updater, extra) {
      calls.push({ op: 'applyChannels', slideIndex: state.slideIndex, extra });
      state.channels = updater(state.channels);
      return { ok: true };
    },
    setDisplayFlags(patch) {
      calls.push({ op: 'setDisplayFlags', patch });
    },
    setOverlay(name, visible) {
      calls.push({ op: 'setOverlay', name, visible });
    },
    setOverlayOpacity(opacity) {
      calls.push({ op: 'setOverlayOpacity', opacity });
    },
    async setPlane(z, t) {
      calls.push({ op: 'setPlane', z, t });
      state.z = z;
      state.t = t;
      return { ok: true };
    },
    zoomToFit() {
      calls.push({ op: 'zoomToFit' });
    },
    zoomOneToOne() {
      calls.push({ op: 'zoomOneToOne' });
    },
    setDownsample(ds) {
      calls.push({ op: 'setDownsample', ds });
    },
    centerOn(x, y) {
      calls.push({ op: 'centerOn', x, y });
    },
    showMeasurements(kind) {
      calls.push({ op: 'showMeasurements', kind });
    },
    async saveSlide() {
      calls.push({ op: 'saveSlide', slideIndex: state.slideIndex });
      return { ok: true, value: { ok: true, saved_path: '/tmp/slide.qpdata', elapsed_ms: 12 } };
    },
  };

  return adapter;
}

describe('parser and unsupported Groovy detection', () => {
  test('parses comments, multiline strings, named args, def bindings, and bare println', () => {
    const src = `
      // Comment line
      /* Block
         comment */
      def thr = 25 + 5 * 2
      detectTissue(channel: 'DAPI', threshold: thr, minAreaPx: 10000, className: 'Tissue')
      runPlugin('${WATERSHED_PLUGIN}', '''{"detectionImage": 0, "threshold": 100}''')
      println 'done'
    `;
    const parsed = parseScript(src);
    assert.equal(parsed.diagnostics.length, 0);
    assert.equal(parsed.ast.statements.length, 4);
  });

  test('rejects unsupported Groovy constructs with needsClassic and line numbers', () => {
    const cases = [
      'import qupath.lib.gui.scripting.QPEx',
      'for (int i = 0; i < 5; i++) { println(i) }',
      'if (true) { autoContrast() }',
      'getCurrentHierarchy().getAnnotationObjects()',
      'new File("/etc/passwd")',
      'def fn(a) { println(a) }',
      'println("hello ${name}")',
      'class Foo {}',
    ];
    for (const src of cases) {
      const res = validateScript(src, { hasProject: true, hasSlide: true });
      assert.equal(res.ok, false, `Expected failure for: ${src}`);
      assert.equal(res.needsClassic, true, `Expected needsClassic for: ${src}`);
      assert.equal(res.diagnostics[0].line, 1);
    }
  });

  test('reports unterminated strings and block comments cleanly', () => {
    const r1 = parseScript("println('unterminated)");
    assert.equal(r1.diagnostics.length > 0, true);
    assert.equal(r1.diagnostics[0].code, 'SYNTAX_ERROR');

    const r2 = parseScript('/* never closed');
    assert.equal(r2.diagnostics.length > 0, true);
    assert.equal(r2.diagnostics[0].code, 'SYNTAX_ERROR');
  });
});

describe('static validation and zero partial mutation', () => {
  test('invalid line later in script prevents line 1 mutation from running', async () => {
    const adapter = createMockAdapter();
    const src = `
      createRectangleAnnotation(x: 10, y: 10, width: 100, height: 100, className: 'Tumor')
      getCurrentHierarchy().getAnnotationObjects()
    `;
    const res = await executeScript(src, { adapter });
    assert.equal(res.ok, false);
    assert.equal(res.executedCount, 0);
    assert.equal(res.needsClassic, true);
    assert.equal(adapter.calls.length, 0, 'No mutation may run when any line fails validation');
  });

  test('invalid argument values on line 2 prevent line 1 from running', async () => {
    const adapter = createMockAdapter();
    const src = `
      autoContrast()
      setChannelDisplayRange(0, 200, 100)
    `;
    const res = await executeScript(src, { adapter });
    assert.equal(res.ok, false);
    assert.equal(res.executedCount, 0);
    assert.equal(adapter.calls.length, 0);
    assert.match(res.diagnostics[0].message, /strictly less/i);
  });

  test('rejects unsupported plugins and invalid WatershedCellDetection parameters', () => {
    const r1 = validateScript("runPlugin('qupath.lib.plugins.objects.DilateAnnotationPlugin', '{}')", {
      hasProject: true,
      hasSlide: true,
    });
    assert.equal(r1.ok, false);
    assert.equal(r1.needsClassic, true);

    for (const key of ['maxBackground', 'excludeDAB', 'thresholdPositive1', 'cellConstrainScale']) {
      const result = validateScript(`runPlugin('${WATERSHED_PLUGIN}', '{"${key}": 1}')`, {
        hasProject: true, hasSlide: true,
      });
      assert.equal(result.ok, false);
      assert.equal(result.needsClassic, true);
    }
    const r2 = parseCellDetectOptions({ unknownParam: 123 });
    assert.equal(r2.ok, false);

    const r3 = parseCellDetectOptions({ minAreaMicrons: 500, maxAreaMicrons: 100 });
    assert.equal(r3.ok, false);
  });

  test('suggests close command names on typos', () => {
    const res = validateScript('detectTissu(channel: 0, threshold: 20)', {
      hasProject: true,
      hasSlide: true,
    });
    assert.equal(res.ok, false);
    assert.match(res.diagnostics[0].message, /detectTissue/);
  });

  test('blocks slide-dependent commands when no slide is open unless preceded by selectSlide', () => {
    const r1 = validateScript('autoContrast()', { hasProject: true, hasSlide: false });
    assert.equal(r1.ok, false);
    assert.equal(r1.diagnostics[0].code, 'MISSING_CONTEXT');

    const r2 = validateScript('selectSlide(0)\nautoContrast()', { hasProject: true, hasSlide: false });
    assert.equal(r2.ok, true);
  });
});

describe('safe interpreter execution and context integrity', () => {
  test('executes full analysis, annotation, and display workflow without implicit save', async () => {
    const adapter = createMockAdapter();
    const logs = [];
    const src = `
      def name = getCurrentImageNameWithoutExtension()
      println('Running on ' + name)
      detectTissue(channel: 'DAPI', threshold: 25, minAreaUm2: 5000, className: 'Tissue')
      runPlugin('${WATERSHED_PLUGIN}', '{"detectionImage": "DAPI", "threshold": 80, "cellExpansionMicrons": 5}')
      runObjectClassifier('TumorClassifier')
      createRectangleAnnotation(x: 10, y: 20, width: 200, height: 150, className: 'Tumor', name: 'Box A')
      setChannelDisplayRange('CD3', 10, 400)
      setOverlay('detections', true)
      zoomToFit()
    `;
    const res = await executeScript(src, {
      adapter,
      onLog: (level, text) => logs.push({ level, text }),
    });
    assert.equal(res.ok, true);
    assert.equal(res.executedCount, 9);
    assert.ok(logs.some((l) => l.text === 'Running on Slide_01'));
    assert.ok(adapter.calls.some((c) => c.op === 'detectTissue' && c.params.min_area_px === 20000));
    assert.ok(adapter.calls.some((c) => c.op === 'detectCells' && c.params.channel === 0 && c.params.threshold === 80));
    assert.ok(adapter.calls.some((c) => c.op === 'runClassifier' && c.name === 'TumorClassifier'));
    assert.ok(!adapter.calls.some((c) => c.op === 'saveSlide'), 'Scripts must never implicitly save');
    assert.equal(adapter.state.channels[1].min, 10);
    assert.equal(adapter.state.channels[1].max, 400);
  });

  test('stops immediately on backend failure without fake success', async () => {
    const adapter = createMockAdapter();
    const src = `
      runObjectClassifier('MissingClassifier')
      saveImageData()
    `;
    const res = await executeScript(src, { adapter });
    assert.equal(res.ok, false);
    assert.equal(res.executedCount, 0);
    assert.match(res.diagnostics[0].message, /MissingClassifier/);
    assert.ok(!adapter.calls.some((c) => c.op === 'saveSlide'));
  });

  test('aborts if active slide changes externally mid-script', async () => {
    const adapter = createMockAdapter();
    const origDetect = adapter.detectTissue;
    adapter.detectTissue = async (params) => {
      const r = await origDetect(params);
      // Simulate user switching slides while step 1 was in flight
      adapter.state.slideIndex = 1;
      return r;
    };
    const res = await executeScript("detectTissue(0, 20)\nrunObjectClassifier('Tumor')", { adapter });
    assert.equal(res.ok, false);
    assert.equal(res.executedCount, 1);
    assert.match(res.diagnostics[0].message, /Active slide changed/i);
    assert.ok(!adapter.calls.some((c) => c.op === 'runClassifier'));
  });

  test('explicit selectSlide switches context and syncs slide data before continuing', async () => {
    const adapter = createMockAdapter();
    const res = await executeScript("selectSlide('Slide_02.ome.tif')\ndef cur = getCurrentImageName()\nprintln(cur)", {
      adapter,
    });
    assert.equal(res.ok, true);
    assert.equal(adapter.state.slideIndex, 1);
    assert.ok(adapter.calls.some((c) => c.op === 'syncSlideData' && c.slideIndex === 1));
  });

  test('refuses deleting locked annotations and preserves them during clearAnnotations', async () => {
    const adapter = createMockAdapter();
    const failDel = await executeScript("deleteAnnotation('Locked ROI')", { adapter });
    assert.equal(failDel.ok, false);
    assert.match(failDel.diagnostics[0].message, /locked/i);

    const cleared = await executeScript('clearAnnotations()', { adapter });
    assert.equal(cleared.ok, true);
    assert.equal(cleared.lastValue, 1);
    assert.equal(adapter.state.annotations.length, 1);
    assert.equal(adapter.state.annotations[0].id, 'ann-locked');
  });

  test('supports persistent variables across interactive interpreter lines', async () => {
    const adapter = createMockAdapter();
    const vars = {};
    const r1 = await executeScript('def n = getAnnotationCount()', { adapter, variables: vars });
    assert.equal(r1.ok, true);
    assert.equal(vars.n, 2);

    const logs = [];
    const r2 = await executeScript('println(n + 3)', {
      adapter,
      variables: vars,
      onLog: (_, text) => logs.push(text),
    });
    assert.equal(r2.ok, true);
    assert.deepEqual(logs, ['5']);
  });
});

describe('command history, workflow serialization, and replay', () => {
  test('isolates history per slide, coalesces repeated display changes, and pauses during replay', async () => {
    resetAllHistory();
    const k0 = makeSlideKey('/proj/project.qpproj', 0, 's0');
    const k1 = makeSlideKey('/proj/project.qpproj', 1, 's1');

    recordCommand({
      slideKey: k0,
      slideIndex: 0,
      slideName: 'Slide_01',
      name: 'Set channel display range',
      summary: 'DAPI: 0–100',
      command: 'setChannelDisplayRange(0, 0, 100)',
      params: { channel: 0, min: 0, max: 100 },
      coalesceKey: 'ch-range:0',
    });
    recordCommand({
      slideKey: k0,
      slideIndex: 0,
      slideName: 'Slide_01',
      name: 'Set channel display range',
      summary: 'DAPI: 0–250',
      command: 'setChannelDisplayRange(0, 0, 250)',
      params: { channel: 0, min: 0, max: 250 },
      coalesceKey: 'ch-range:0',
    });
    recordCommand({
      slideKey: k1,
      slideIndex: 1,
      slideName: 'Slide_02',
      name: 'Auto contrast',
      summary: '2 channels',
      command: 'autoContrast()',
      params: {},
    });

    assert.equal(getSlideHistory(k0).length, 1);
    assert.equal(getSlideHistory(k0)[0].command, 'setChannelDisplayRange(0, 0, 250)');
    assert.equal(getSlideHistory(k1).length, 1);

    await withRecordingPaused(() => {
      recordCommand({
        slideKey: k0,
        slideIndex: 0,
        slideName: 'Slide_01',
        name: 'Ignored',
        summary: '',
        command: 'autoContrast()',
        params: {},
      });
    });
    assert.equal(getSlideHistory(k0).length, 1);

    const script = buildScriptFromSteps(getSlideHistory(k0), 'Generated');
    const valid = validateScript(script, { hasProject: true, hasSlide: true });
    assert.equal(valid.ok, true);

    clearSlideHistory(k0);
    assert.equal(getSlideHistory(k0).length, 0);
  });

  test('serializes/validates workflow JSON and replays safely with upfront validation', async () => {
    const steps = [
      {
        id: 's1',
        name: 'Auto contrast',
        summary: '2 channels',
        command: 'autoContrast()',
        params: {},
        timestamp: 1,
      },
      {
        id: 's2',
        name: 'Run object classifier',
        summary: 'Tumor',
        command: "runObjectClassifier('Tumor')",
        params: { classifier: 'Tumor' },
        timestamp: 2,
      },
    ];

    const json = serializeWorkflow('My Workflow', steps);
    const parsed = parseWorkflowJson(json);
    assert.equal(parsed.ok, true);
    assert.equal(parsed.name, 'My Workflow');
    assert.equal(parsed.steps.length, 2);

    const bad = parseWorkflowJson('{"format":"wrong","version":1,"steps":[]}');
    assert.equal(bad.ok, false);

    const adapter = createMockAdapter();
    const statuses = [];
    const replay = await executeWorkflow(parsed.steps, {
      adapter,
      onStepChange: (i, st) => statuses.push([i, st]),
    });
    assert.equal(replay.ok, true);
    assert.equal(replay.executedCount, 2);
    assert.deepEqual(statuses, [
      [0, 'running'],
      [0, 'ok'],
      [1, 'running'],
      [1, 'ok'],
    ]);

    // Invalid step 2 must prevent step 1 from executing
    const adapter2 = createMockAdapter();
    const badReplay = await executeWorkflow(
      [
        steps[0],
        { id: 'bad', name: 'Bad', summary: '', command: 'unknownCmd()', params: {}, timestamp: 3 },
      ],
      { adapter: adapter2 },
    );
    assert.equal(badReplay.ok, false);
    assert.equal(badReplay.executedCount, 0);
    assert.equal(adapter2.calls.length, 0);
  });
});

test('classification updates every selected annotation', async () => {
  const adapter = createMockAdapter();
  adapter.state.annotations.forEach(a => { a.locked = false; });
  let selected = [];
  adapter.getSelectedIds = () => selected;
  adapter.setSelectedIds = ids => {
    selected = [...ids];
    adapter.state.selectedAnnotation = ids[0] ?? null;
  };
  const result = await executeScript("selectAnnotations()\nsetSelectedAnnotationClass('Region')", { adapter });
  assert.equal(result.ok, true);
  assert.deepEqual(adapter.state.annotations.map(a => a.class_name), ['Region', 'Region']);
});

test('native script and workflow suggestions retain valid extensions and fit the picker', async () => {
  const { documentName } = await import('./documentName.ts');
  assert.equal(documentName('analysis v1.2', 'script'), 'analysis v1.2.groovy');
  assert.equal(documentName('.test.groovy', 'script'), 'test.groovy');
  assert.equal(documentName('test.QP', 'script'), 'test.QP');
  assert.equal(documentName('...a/b:c\\d\ne.txt', 'script'), 'a_b_c_d_e.txt');
  assert.equal(documentName('..chain.qpworkflow.json', 'workflow'), 'chain.qpworkflow.json');
  assert.equal(documentName('...', 'workflow'), 'workflow.qpworkflow.json');
  assert.equal(documentName('NUL', 'script'), '_NUL.groovy');
  const long = documentName('🧪'.repeat(260), 'script');
  assert.ok(Buffer.byteLength(long) <= 255 && !long.includes('�') && long.endsWith('.groovy'));
});
