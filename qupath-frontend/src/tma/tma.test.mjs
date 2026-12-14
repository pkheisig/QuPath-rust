import assert from 'node:assert/strict';
import test from 'node:test';
import {
  coreAtPoint,
  coreRowCol,
  createTmaGrid,
  formatQptma,
  formatTmaCsv,
  gridBounds,
  insertTmaColumn,
  insertTmaRow,
  MAX_TMA_CORES,
  MAX_TMA_GRID_DIM,
  parseQptma,
  parseTmaLabelString,
  relabelTmaGrid,
  removeTmaColumn,
  removeTmaRow,
  resetTmaMetadata,
  setAllCoresDiameter,
  stepCoreSelection,
  translateTmaGrid,
  updateTmaCore,
} from './model.ts';
import { createTmaPersistence } from './persistence.ts';

test('parseTmaLabelString supports QuPath ranges, zero-padding, descending, and lists', () => {
  assert.deepEqual(parseTmaLabelString('1-5'), ['1', '2', '3', '4', '5']);
  assert.deepEqual(parseTmaLabelString('5-2'), ['5', '4', '3', '2']);
  assert.deepEqual(parseTmaLabelString('01-04'), ['01', '02', '03', '04']);
  assert.deepEqual(parseTmaLabelString('A-D'), ['A', 'B', 'C', 'D']);
  assert.deepEqual(parseTmaLabelString('D-B'), ['D', 'C', 'B']);
  assert.deepEqual(parseTmaLabelString('A B D E'), ['A', 'B', 'D', 'E']);
  assert.deepEqual(parseTmaLabelString('   '), []);
});

test('createTmaGrid lays out cores accurately within region and honors label order', () => {
  const res = createTmaGrid({
    hLabels: '1-3',
    vLabels: 'A-B',
    rowFirst: true,
    diameterPx: 100,
    region: [100, 200, 700, 600],
    z: 0,
    t: 0,
  });
  assert.ok('grid' in res);
  const { grid } = res;
  assert.equal(grid.grid_width, 3);
  assert.equal(grid.grid_height, 2);
  assert.equal(grid.cores.length, 6);
  assert.deepEqual(
    grid.cores.map((c) => c.name),
    ['A-1', 'A-2', 'A-3', 'B-1', 'B-2', 'B-3'],
  );
  // X spans [100, 700] width 600, diameter 100 -> centers at 150, 400, 650
  assert.equal(grid.cores[0].x, 150);
  assert.equal(grid.cores[1].x, 400);
  assert.equal(grid.cores[2].x, 650);
  // Y spans [200, 600] height 400, diameter 100 -> centers at 250, 550
  assert.equal(grid.cores[0].y, 250);
  assert.equal(grid.cores[3].y, 550);

  const colFirst = createTmaGrid({
    hLabels: '1-2',
    vLabels: 'A-B',
    rowFirst: false,
    diameterPx: 50,
    region: [0, 0, 200, 200],
  });
  assert.ok('grid' in colFirst);
  assert.deepEqual(
    colFirst.grid.cores.map((c) => c.name),
    ['1-A', '2-A', '1-B', '2-B'],
  );

  // Single-core grid centers in region
  const single = createTmaGrid({
    hLabels: '1',
    vLabels: 'A',
    rowFirst: true,
    diameterPx: 80,
    region: [50, 100, 250, 300],
  });
  assert.ok('grid' in single);
  assert.equal(single.grid.cores[0].x, 150);
  assert.equal(single.grid.cores[0].y, 200);
});

test('relabelTmaGrid validates counts and updates names non-destructively', () => {
  const created = createTmaGrid({
    hLabels: '1-3',
    vLabels: 'A-B',
    rowFirst: true,
    diameterPx: 100,
    region: [0, 0, 600, 400],
  });
  assert.ok('grid' in created);
  const withCase = updateTmaCore(created.grid, created.grid.cores[0].id, {
    case_id: 'P-100',
    missing: true,
    metadata: { Note: 'Edge core' },
  });

  const tooFew = relabelTmaGrid(withCase, '1-2', 'A-B', true);
  assert.ok('error' in tooFew);

  const relabeled = relabelTmaGrid(withCase, '01-03', 'X-Y', true);
  assert.ok('grid' in relabeled);
  assert.equal(relabeled.grid.cores[0].name, 'X-01');
  assert.equal(relabeled.grid.cores[0].case_id, 'P-100');
  assert.equal(relabeled.grid.cores[0].missing, true);
  assert.equal(relabeled.grid.cores[0].metadata.Note, 'Edge core');
});

test('insert and remove rows/columns preserve existing cores and compute geometry', () => {
  const created = createTmaGrid({
    hLabels: '1-2',
    vLabels: 'A-B',
    rowFirst: true,
    diameterPx: 100,
    region: [0, 0, 400, 400],
  });
  assert.ok('grid' in created);
  const g0 = created.grid; // centers at x: 50, 350; y: 50, 350

  // Insert row below row 0 (between row 0 and row 1)
  const gRow = insertTmaRow(g0, g0.cores[0].id, 'after');
  assert.equal(gRow.grid_height, 3);
  assert.equal(gRow.grid_width, 2);
  assert.equal(gRow.cores[2].y, 200); // midpoint of 50 and 350
  assert.equal(gRow.cores[2].missing, true); // new inserted cores default missing (QuPath convention)

  // Insert column after last column
  const gCol = insertTmaColumn(gRow, gRow.cores[1].id, 'after');
  assert.equal(gCol.grid_width, 3);
  assert.equal(gCol.cores[2].x, 650); // 350 + meanDx(300)

  // Remove inserted middle row and last column
  const removedRow = removeTmaRow(gCol, gCol.cores[3].id);
  assert.ok(removedRow);
  assert.equal(removedRow.grid_height, 2);

  const removedCol = removeTmaColumn(removedRow, removedRow.cores[2].id);
  assert.ok(removedCol);
  assert.equal(removedCol.grid_width, 2);

  // Removing the only remaining row returns null (deletes grid)
  const oneRow = createTmaGrid({
    hLabels: '1-2',
    vLabels: 'A',
    rowFirst: true,
    diameterPx: 50,
    region: [0, 0, 200, 100],
  });
  assert.ok('grid' in oneRow);
  assert.equal(removeTmaRow(oneRow.grid, oneRow.grid.cores[0].id), null);
});

test('hit testing, translation, diameter update, metadata reset, and missing-skip navigation', () => {
  const created = createTmaGrid({
    hLabels: '1-3',
    vLabels: 'A',
    rowFirst: true,
    diameterPx: 100,
    region: [0, 0, 700, 200],
  });
  assert.ok('grid' in created);
  let grid = created.grid;
  grid = updateTmaCore(grid, grid.cores[0].id, { case_id: 'C1', metadata: { Note: 'ok' } });
  grid = updateTmaCore(grid, grid.cores[1].id, { missing: true });

  // Hit test inside circle vs outside circle (in corner of bbox)
  const hitCenter = coreAtPoint(grid, grid.cores[0].x, grid.cores[0].y, 0, 0);
  assert.equal(hitCenter?.id, grid.cores[0].id);
  const missCorner = coreAtPoint(grid, grid.cores[0].x + 48, grid.cores[0].y + 48, 0, 0);
  assert.equal(missCorner, null);
  const missPlane = coreAtPoint(grid, grid.cores[0].x, grid.cores[0].y, 1, 0);
  assert.equal(missPlane, null);

  // Step selection skipping missing core A-2
  const nextSkip = stepCoreSelection(grid, grid.cores[0].id, 1, true);
  assert.equal(nextSkip?.id, grid.cores[2].id);
  const nextAll = stepCoreSelection(grid, grid.cores[0].id, 1, false);
  assert.equal(nextAll?.id, grid.cores[1].id);

  // Translate & resize all
  const moved = translateTmaGrid(grid, 25, -10);
  assert.equal(moved.cores[0].x, grid.cores[0].x + 25);
  assert.equal(moved.cores[0].y, grid.cores[0].y - 10);

  const resized = setAllCoresDiameter(moved, 140);
  assert.ok(resized.cores.every((c) => c.diameter_x === 140 && c.diameter_y === 140));
  assert.ok(gridBounds(resized));
  assert.deepEqual(coreRowCol(resized, resized.cores[2].id), { row: 0, col: 2, index: 2 });

  const cleared = resetTmaMetadata(resized);
  assert.equal(cleared.cores[0].case_id, null);
  assert.deepEqual(cleared.cores[0].metadata, {});
});

test('QuPath .qptma export/import round-trip and CSV escaping', () => {
  const created = createTmaGrid({
    hLabels: '1-2',
    vLabels: 'A',
    rowFirst: true,
    diameterPx: 100,
    region: [0, 0, 400, 200],
  });
  assert.ok('grid' in created);
  let grid = updateTmaCore(created.grid, created.grid.cores[0].id, {
    case_id: 'CASE-01',
    metadata: { Note: 'Good tissue', Cohort: 'Discovery' },
  });
  grid = updateTmaCore(grid, grid.cores[1].id, { missing: true });

  const qptma = formatQptma(grid, '/data/slide.ome.tif', 'slide.ome.tif');
  const parsed = parseQptma(qptma, 0, 0);
  assert.ok('grid' in parsed);
  assert.equal(parsed.grid.grid_width, 2);
  assert.equal(parsed.grid.grid_height, 1);
  assert.equal(parsed.grid.cores[0].name, 'A-1');
  assert.equal(parsed.grid.cores[0].case_id, 'CASE-01');
  assert.equal(parsed.grid.cores[0].metadata.Note, 'Good tissue');
  assert.equal(parsed.grid.cores[0].metadata.Cohort, 'Discovery');
  assert.equal(parsed.grid.cores[0].missing, false);
  assert.equal(parsed.grid.cores[1].missing, true);
  assert.ok(Math.abs(parsed.grid.cores[0].x - grid.cores[0].x) < 0.05);

  const csv = formatTmaCsv(
    ['Core', 'Note', 'Tumor %'],
    [{ Core: 'A-1', Note: 'Edge, "folded"', 'Tumor %': null }],
  );
  assert.equal(csv, 'Core,Note,Tumor %\nA-1,"Edge, ""folded""",\n');
});

test('parseQptma rejects dimensions exceeding MAX_TMA_GRID_DIM, MAX_TMA_CORES, overflow, and extra rows', () => {
  const badHeaders = [
    `TMA grid width: 0\nTMA grid height: 1\nCore name\tX\tY\tWidth\tHeight\n`,
    `TMA grid width: ${MAX_TMA_GRID_DIM + 1}\nTMA grid height: 1\nCore name\tX\tY\tWidth\tHeight\n`,
    `TMA grid width: 500\nTMA grid height: 500\nCore name\tX\tY\tWidth\tHeight\n`,
    `TMA grid width: 999999999999999999999\nTMA grid height: 2\nCore name\tX\tY\tWidth\tHeight\n`,
  ];
  for (const text of badHeaders) {
    const res = parseQptma(text, 0, 0);
    assert.ok('error' in res, `expected error for ${text}`);
  }
  assert.equal(MAX_TMA_CORES, 25_000);
  const extraRows =
    'TMA grid width: 1\nTMA grid height: 1\nCore name\tX\tY\tWidth\tHeight\nA-1\t0\t0\t50\t50\nA-2\t60\t0\t50\t50\n';
  assert.ok('error' in parseQptma(extraRows, 0, 0));
});

function makeSmallGrid(label) {
  const created = createTmaGrid({
    hLabels: '1',
    vLabels: label,
    rowFirst: true,
    diameterPx: 100,
    region: [0, 0, 200, 200],
  });
  assert.ok('grid' in created);
  return created.grid;
}

test('TMA persistence serializes writes, binds project/entry, flushes drafts, and blocks cross-slide overwrite', async () => {
  const targetA = { slideIndex: 0, projectPath: '/projA/project.qpproj', entryId: '1', slideKey: '/projA/project.qpproj:0:1' };
  const targetB = { slideIndex: 0, projectPath: '/projB/project.qpproj', entryId: '1', slideKey: '/projB/project.qpproj:0:1' };
  let activeKey = targetA.slideKey;
  let activeGrid = makeSmallGrid('A');
  const errors = [];
  const callLog = [];
  let inFlight = 0;
  let maxConcurrent = 0;
  let releaseFirstSave;

  const p = createTmaPersistence({
    getActiveSlideKey: () => activeKey,
    setSavingForActive: () => {},
    applyServerStateForActive: ({ grid }) => {
      activeGrid = grid;
    },
    onError: (e) => errors.push(e),
    api: {
      get: async () => ({ grid: activeGrid, storage_path: null, source: 'sidecar' }),
      save: async (idx, grid, binding) => {
        inFlight++;
        maxConcurrent = Math.max(maxConcurrent, inFlight);
        callLog.push({ op: 'save', idx, name: grid?.cores[0]?.name ?? null, binding });
        if (callLog.length === 1) {
          await new Promise((r) => {
            releaseFirstSave = r;
          });
        }
        inFlight--;
        return { ok: true, grid, storage_path: `${binding.projectPath}/tma.json` };
      },
      importQptma: async (idx, _content, _z, _t, binding) => {
        const g = makeSmallGrid('I');
        callLog.push({ op: 'import', idx, binding });
        return { ok: true, grid: g, storage_path: `${binding.projectPath}/tma.json` };
      },
    },
  });

  p.recordConfirmed(targetA.slideKey, activeGrid, '/projA/tma.json');
  const g1 = makeSmallGrid('B');
  const g2 = makeSmallGrid('C');
  const p1 = p.save(targetA, g1);
  const p2 = p.save(targetA, g2);

  // Second save must not start before first save completes.
  await Promise.resolve();
  assert.equal(callLog.length, 1);
  releaseFirstSave();

  let draftCommitted = false;
  const unreg = p.registerDraftFlusher(() => {
    if (!draftCommitted) {
      draftCommitted = true;
      void p.save(targetA, makeSmallGrid('D'));
    }
  });

  const flushed = await p.flushPending();
  unreg();
  assert.equal(flushed, true);
  assert.deepEqual(await Promise.all([p1, p2]), [true, true]);
  assert.equal(maxConcurrent, 1);
  assert.equal(callLog.length, 3);
  assert.deepEqual(callLog[0].binding, { projectPath: targetA.projectPath, entryId: targetA.entryId });
  assert.equal(activeGrid.cores[0].name, 'D-1');

  // Switch active slide to Project B while a stale save for Project A completes -> must NOT overwrite Project B!
  const gridB = makeSmallGrid('Z');
  activeKey = targetB.slideKey;
  activeGrid = gridB;
  await p.save(targetA, makeSmallGrid('X'));
  assert.equal(activeGrid.cores[0].name, 'Z-1');
  assert.equal(errors.length, 0);
});

test('TMA persistence rolls back and resyncs with notification on save failure without corrupting new slide', async () => {
  const targetA = { slideIndex: 0, projectPath: '/standalone/a.tif', entryId: '1', slideKey: '/standalone/a.tif:0:1' };
  const targetB = { slideIndex: 0, projectPath: '/standalone/b.tif', entryId: '1', slideKey: '/standalone/b.tif:0:1' };
  const confirmedA = makeSmallGrid('A');
  const serverResyncA = makeSmallGrid('R');
  let activeKey = targetA.slideKey;
  let activeGrid = confirmedA;
  let syncBumps = 0;
  const errors = [];

  const p = createTmaPersistence({
    getActiveSlideKey: () => activeKey,
    setSavingForActive: () => {},
    applyServerStateForActive: ({ grid, bumpSyncRev }) => {
      activeGrid = grid;
      if (bumpSyncRev) syncBumps++;
    },
    onError: (e) => errors.push(e),
    api: {
      get: async () => ({ grid: serverResyncA, storage_path: '/data/tma_a.json', source: 'sidecar' }),
      save: async () => {
        throw new Error('409 Conflict');
      },
      importQptma: async () => {
        throw new Error('409 Conflict');
      },
    },
  });

  p.recordConfirmed(targetA.slideKey, confirmedA, '/data/tma_a.json');
  activeGrid = makeSmallGrid('E'); // optimistic edit
  const ok = await p.save(targetA, activeGrid);
  assert.equal(ok, false);
  assert.equal(errors.length, 1);
  assert.equal(activeGrid.cores[0].name, 'R-1');
  assert.ok(syncBumps >= 2); // immediate rollback + authoritative resync

  // Failing stale save after switching to standalone B must notify but NOT overwrite B.
  const gridB = makeSmallGrid('B');
  activeKey = targetB.slideKey;
  activeGrid = gridB;
  const okStale = await p.save(targetA, makeSmallGrid('W'));
  assert.equal(okStale, false);
  assert.equal(activeGrid.cores[0].name, 'B-1');
  assert.equal(errors.length, 2);
});
