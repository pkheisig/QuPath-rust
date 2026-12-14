import type { BBox } from '../api/types';
import type { TmaCore, TmaCreateOptions, TmaGrid } from './types';

const SCHEMA_VERSION = 1;
const KEY_CASE_ID = 'Case ID';
const LEGACY_KEY_UNIQUE_ID = 'Unique ID';
export const MAX_TMA_GRID_DIM = 500;
export const MAX_TMA_CORES = 25_000;

function makeCoreId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `tma-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

/**
 * Parse a QuPath TMA label string (faithful to `PathObjectTools.parseTMALabelString`).
 * Supports:
 * - Numeric ranges (ascending or descending, optional zero-padding): `"1-10"`, `"10-1"`, `"01-08"`
 * - Single-letter alphabetic ranges (ascending or descending): `"A-J"`, `"H-A"`
 * - Discontinuous whitespace-separated lists: `"A B D E"`, `"1 2 4 5"`
 */
export function parseTmaLabelString(raw: string): string[] {
  const trimmed = raw.trim();
  if (!trimmed) return [];
  const parts = trimmed.split(/\s+/);
  if (parts.length === 1 && parts[0].includes('-')) {
    const segs = parts[0].split('-');
    if (segs.length === 2 && segs[0].length > 0 && segs[1].length > 0) {
      const [s1, s2] = segs;
      if (/^-?\d+$/.test(s1) && /^-?\d+$/.test(s2)) {
        const i1 = Number.parseInt(s1, 10);
        const i2 = Number.parseInt(s2, 10);
        const inc = i1 <= i2 ? 1 : -1;
        const n = Math.abs(i2 - i1) + 1;
        if (n > 0 && n <= 500) {
          const pad = s1.startsWith('0') && s1.length > 1 ? s1.length : 0;
          const out: string[] = [];
          for (let i = 0; i < n; i++) {
            const v = i1 + i * inc;
            const str = String(v);
            out.push(pad > 0 && v >= 0 ? str.padStart(pad, '0') : str);
          }
          return out;
        }
      }
      if (/^[A-Za-z]$/.test(s1) && /^[A-Za-z]$/.test(s2)) {
        const c1 = s1.charCodeAt(0);
        const c2 = s2.charCodeAt(0);
        const sameCase = (c1 >= 65 && c1 <= 90 && c2 >= 65 && c2 <= 90) || (c1 >= 97 && c1 <= 122 && c2 >= 97 && c2 <= 122);
        if (sameCase) {
          const inc = c1 <= c2 ? 1 : -1;
          const n = Math.abs(c2 - c1) + 1;
          const out: string[] = [];
          for (let i = 0; i < n; i++) {
            out.push(String.fromCharCode(c1 + i * inc));
          }
          return out;
        }
      }
    }
  }
  return parts;
}

export function formatCoreName(rowLabel: string, colLabel: string, rowFirst: boolean): string {
  return rowFirst ? `${rowLabel}-${colLabel}` : `${colLabel}-${rowLabel}`;
}

/**
 * Create a regular TMA grid inside `region = [minX, minY, maxX, maxY]`,
 * matching QuPath's `PathObjectTools.createTMAGrid`.
 */
export function createTmaGrid(opts: TmaCreateOptions): { grid: TmaGrid } | { error: string } {
  const colLabels = parseTmaLabelString(opts.hLabels);
  const rowLabels = parseTmaLabelString(opts.vLabels);
  if (colLabels.length === 0) return { error: 'Enter at least one column label.' };
  if (rowLabels.length === 0) return { error: 'Enter at least one row label.' };
  if (colLabels.length > MAX_TMA_GRID_DIM || rowLabels.length > MAX_TMA_GRID_DIM) {
    return { error: `Grid dimensions cannot exceed ${MAX_TMA_GRID_DIM} rows or columns.` };
  }
  if (colLabels.length * rowLabels.length > MAX_TMA_CORES) {
    return { error: `Grid exceeds maximum core count (${MAX_TMA_CORES}).` };
  }
  if (!Number.isFinite(opts.diameterPx) || opts.diameterPx <= 0) {
    return { error: 'Core diameter must be greater than 0.' };
  }

  const [minX, minY, maxX, maxY] = opts.region;
  const width = maxX - minX;
  const height = maxY - minY;
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return { error: 'Grid region must have positive width and height.' };
  }

  const nCols = colLabels.length;
  const nRows = rowLabels.length;
  const d = opts.diameterPx;
  const z = opts.z ?? 0;
  const t = opts.t ?? 0;

  const xSpacing = nCols > 1 ? (width - d) / (nCols - 1) : 0;
  const ySpacing = nRows > 1 ? (height - d) / (nRows - 1) : 0;

  const cores: TmaCore[] = [];
  for (let r = 0; r < nRows; r++) {
    for (let c = 0; c < nCols; c++) {
      const cx = nCols <= 1 ? minX + width / 2 : minX + d / 2 + xSpacing * c;
      const cy = nRows <= 1 ? minY + height / 2 : minY + d / 2 + ySpacing * r;
      cores.push({
        id: makeCoreId(),
        name: formatCoreName(rowLabels[r], colLabels[c], opts.rowFirst),
        x: cx,
        y: cy,
        diameter_x: d,
        diameter_y: d,
        z,
        t,
        missing: false,
        case_id: null,
        metadata: {},
      });
    }
  }

  return {
    grid: {
      schema_version: SCHEMA_VERSION,
      grid_width: nCols,
      grid_height: nRows,
      cores,
      label_config: {
        h_labels: opts.hLabels.trim(),
        v_labels: opts.vLabels.trim(),
        row_first: opts.rowFirst,
        diameter_px: d,
      },
    },
  };
}

export function relabelTmaGrid(
  grid: TmaGrid,
  hLabels: string,
  vLabels: string,
  rowFirst: boolean,
): { grid: TmaGrid } | { error: string } {
  const colLabels = parseTmaLabelString(hLabels);
  const rowLabels = parseTmaLabelString(vLabels);
  if (colLabels.length < grid.grid_width) {
    return { error: `Need at least ${grid.grid_width} column labels (got ${colLabels.length}).` };
  }
  if (rowLabels.length < grid.grid_height) {
    return { error: `Need at least ${grid.grid_height} row labels (got ${rowLabels.length}).` };
  }

  const cores = grid.cores.map((core, idx) => {
    const r = Math.floor(idx / grid.grid_width);
    const c = idx % grid.grid_width;
    return {
      ...core,
      name: formatCoreName(rowLabels[r], colLabels[c], rowFirst),
    };
  });

  return {
    grid: {
      ...grid,
      cores,
      label_config: {
        ...grid.label_config,
        h_labels: hLabels.trim(),
        v_labels: vLabels.trim(),
        row_first: rowFirst,
      },
    },
  };
}

export function coreRowCol(grid: TmaGrid, coreId: string | null): { row: number; col: number; index: number } | null {
  if (!coreId) return null;
  const index = grid.cores.findIndex((c) => c.id === coreId);
  if (index < 0) return null;
  return {
    row: Math.floor(index / grid.grid_width),
    col: index % grid.grid_width,
    index,
  };
}

function gridMeanMetrics(grid: TmaGrid): { meanDiamX: number; meanDiamY: number; meanDx: number; meanDy: number } {
  let sumW = 0;
  let sumH = 0;
  let sumDx = 0;
  let cntDx = 0;
  let sumDy = 0;
  let cntDy = 0;
  const w = grid.grid_width;
  const h = grid.grid_height;

  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const core = grid.cores[r * w + c];
      sumW += core.diameter_x;
      sumH += core.diameter_y;
      if (c > 0) {
        const prev = grid.cores[r * w + (c - 1)];
        sumDx += core.x - prev.x;
        cntDx++;
      }
      if (r > 0) {
        const above = grid.cores[(r - 1) * w + c];
        sumDy += core.y - above.y;
        cntDy++;
      }
    }
  }
  const n = Math.max(1, grid.cores.length);
  const meanDiamX = sumW / n;
  const meanDiamY = sumH / n;
  const meanDx = cntDx > 0 ? sumDx / cntDx : meanDiamX * 1.25;
  const meanDy = cntDy > 0 ? sumDy / cntDy : meanDiamY * 1.25;
  return { meanDiamX, meanDiamY, meanDx, meanDy };
}

/**
 * Insert a new row before or after the row containing `selectedCoreId`
 * (matches QuPath's `TMACommands.createAugmentedTMAGrid`).
 */
export function insertTmaRow(grid: TmaGrid, selectedCoreId: string | null, position: 'before' | 'after'): TmaGrid {
  const pos = coreRowCol(grid, selectedCoreId);
  const insertRow = pos ? (position === 'after' ? pos.row + 1 : pos.row) : position === 'after' ? grid.grid_height : 0;
  const { meanDiamX, meanDiamY, meanDy } = gridMeanMetrics(grid);
  const w = grid.grid_width;
  const oldH = grid.grid_height;
  const newH = oldH + 1;
  const ref = grid.cores[0];
  const z = ref?.z ?? 0;
  const t = ref?.t ?? 0;

  const cores: TmaCore[] = [];
  for (let r = 0; r < newH; r++) {
    for (let c = 0; c < w; c++) {
      if (r < insertRow) {
        cores.push(grid.cores[r * w + c]);
      } else if (r > insertRow) {
        cores.push(grid.cores[(r - 1) * w + c]);
      } else {
        let x: number;
        let y: number;
        if (insertRow === 0) {
          const below = grid.cores[c];
          x = below.x;
          y = below.y - meanDy;
        } else if (insertRow === oldH) {
          const above = grid.cores[(oldH - 1) * w + c];
          x = above.x;
          y = above.y + meanDy;
        } else {
          const above = grid.cores[(insertRow - 1) * w + c];
          const below = grid.cores[insertRow * w + c];
          x = (above.x + below.x) / 2;
          y = (above.y + below.y) / 2;
        }
        cores.push({
          id: makeCoreId(),
          name: `R${insertRow + 1}-${c + 1}`,
          x,
          y,
          diameter_x: meanDiamX,
          diameter_y: meanDiamY,
          z,
          t,
          missing: true,
          case_id: null,
          metadata: {},
        });
      }
    }
  }
  return { ...grid, grid_height: newH, cores };
}

/**
 * Insert a new column before or after the column containing `selectedCoreId`
 * (matches QuPath's `TMACommands.createAugmentedTMAGrid`).
 */
export function insertTmaColumn(grid: TmaGrid, selectedCoreId: string | null, position: 'before' | 'after'): TmaGrid {
  const pos = coreRowCol(grid, selectedCoreId);
  const insertCol = pos ? (position === 'after' ? pos.col + 1 : pos.col) : position === 'after' ? grid.grid_width : 0;
  const { meanDiamX, meanDiamY, meanDx } = gridMeanMetrics(grid);
  const oldW = grid.grid_width;
  const newW = oldW + 1;
  const h = grid.grid_height;
  const ref = grid.cores[0];
  const z = ref?.z ?? 0;
  const t = ref?.t ?? 0;

  const cores: TmaCore[] = [];
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < newW; c++) {
      if (c < insertCol) {
        cores.push(grid.cores[r * oldW + c]);
      } else if (c > insertCol) {
        cores.push(grid.cores[r * oldW + (c - 1)]);
      } else {
        let x: number;
        let y: number;
        if (insertCol === 0) {
          const right = grid.cores[r * oldW];
          x = right.x - meanDx;
          y = right.y;
        } else if (insertCol === oldW) {
          const left = grid.cores[r * oldW + (oldW - 1)];
          x = left.x + meanDx;
          y = left.y;
        } else {
          const left = grid.cores[r * oldW + (insertCol - 1)];
          const right = grid.cores[r * oldW + insertCol];
          x = (left.x + right.x) / 2;
          y = (left.y + right.y) / 2;
        }
        cores.push({
          id: makeCoreId(),
          name: `${r + 1}-C${insertCol + 1}`,
          x,
          y,
          diameter_x: meanDiamX,
          diameter_y: meanDiamY,
          z,
          t,
          missing: true,
          case_id: null,
          metadata: {},
        });
      }
    }
  }
  return { ...grid, grid_width: newW, cores };
}

/** Remove the row containing `selectedCoreId`. Returns `null` if that was the last row. */
export function removeTmaRow(grid: TmaGrid, selectedCoreId: string): TmaGrid | null {
  const pos = coreRowCol(grid, selectedCoreId);
  if (!pos) return grid;
  if (grid.grid_height <= 1) return null;
  const w = grid.grid_width;
  const cores: TmaCore[] = [];
  for (let r = 0; r < grid.grid_height; r++) {
    if (r === pos.row) continue;
    for (let c = 0; c < w; c++) {
      cores.push(grid.cores[r * w + c]);
    }
  }
  return { ...grid, grid_height: grid.grid_height - 1, cores };
}

/** Remove the column containing `selectedCoreId`. Returns `null` if that was the last column. */
export function removeTmaColumn(grid: TmaGrid, selectedCoreId: string): TmaGrid | null {
  const pos = coreRowCol(grid, selectedCoreId);
  if (!pos) return grid;
  if (grid.grid_width <= 1) return null;
  const oldW = grid.grid_width;
  const cores: TmaCore[] = [];
  for (let r = 0; r < grid.grid_height; r++) {
    for (let c = 0; c < oldW; c++) {
      if (c === pos.col) continue;
      cores.push(grid.cores[r * oldW + c]);
    }
  }
  return { ...grid, grid_width: oldW - 1, cores };
}

export function updateTmaCore(
  grid: TmaGrid,
  coreId: string,
  patch: Partial<Pick<TmaCore, 'name' | 'x' | 'y' | 'diameter_x' | 'diameter_y' | 'missing' | 'case_id' | 'metadata'>>,
): TmaGrid {
  return {
    ...grid,
    cores: grid.cores.map((c) => (c.id === coreId ? { ...c, ...patch } : c)),
  };
}

export function translateTmaGrid(grid: TmaGrid, dx: number, dy: number): TmaGrid {
  if (dx === 0 && dy === 0) return grid;
  return {
    ...grid,
    cores: grid.cores.map((c) => ({ ...c, x: c.x + dx, y: c.y + dy })),
  };
}

export function setAllCoresDiameter(grid: TmaGrid, diameterPx: number): TmaGrid {
  if (!Number.isFinite(diameterPx) || diameterPx <= 0) return grid;
  return {
    ...grid,
    cores: grid.cores.map((c) => ({ ...c, diameter_x: diameterPx, diameter_y: diameterPx })),
    label_config: grid.label_config ? { ...grid.label_config, diameter_px: diameterPx } : grid.label_config,
  };
}

export function resetTmaMetadata(grid: TmaGrid): TmaGrid {
  return {
    ...grid,
    cores: grid.cores.map((c) => ({ ...c, case_id: null, metadata: {} })),
  };
}

export function coreBBox(core: TmaCore): BBox {
  const rx = core.diameter_x * 0.5;
  const ry = core.diameter_y * 0.5;
  return [core.x - rx, core.y - ry, core.x + rx, core.y + ry];
}

export function gridBounds(grid: TmaGrid): BBox | null {
  if (grid.cores.length === 0) return null;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const c of grid.cores) {
    const [x0, y0, x1, y1] = coreBBox(c);
    if (x0 < minX) minX = x0;
    if (y0 < minY) minY = y0;
    if (x1 > maxX) maxX = x1;
    if (y1 > maxY) maxY = y1;
  }
  return [minX, minY, maxX, maxY];
}

/** Hit-test image coordinate `(x, y)` against elliptical TMA cores on plane `(z, t)`. */
export function coreAtPoint(grid: TmaGrid, x: number, y: number, z: number, t: number, padPx = 0): TmaCore | null {
  let best: TmaCore | null = null;
  let bestNorm = Infinity;
  for (const c of grid.cores) {
    if (c.z !== z || c.t !== t) continue;
    const rx = c.diameter_x * 0.5 + padPx;
    const ry = c.diameter_y * 0.5 + padPx;
    if (rx <= 0 || ry <= 0) continue;
    const dx = (x - c.x) / rx;
    const dy = (y - c.y) / ry;
    const norm = dx * dx + dy * dy;
    if (norm <= 1 && norm < bestNorm) {
      bestNorm = norm;
      best = c;
    }
  }
  return best;
}

export function stepCoreSelection(
  grid: TmaGrid,
  currentCoreId: string | null,
  delta: 1 | -1,
  skipMissing: boolean,
): TmaCore | null {
  const n = grid.cores.length;
  if (n === 0) return null;
  const curIdx = currentCoreId ? grid.cores.findIndex((c) => c.id === currentCoreId) : -1;
  let start = curIdx < 0 ? (delta > 0 ? 0 : n - 1) : (curIdx + delta + n) % n;
  for (let tries = 0; tries < n; tries++) {
    const core = grid.cores[start];
    if (!skipMissing || !core.missing) return core;
    start = (start + delta + n) % n;
  }
  return grid.cores[curIdx >= 0 ? curIdx : 0] ?? null;
}

function tsvSanitize(s: string): string {
  return s.replace(/[\t\r\n]/g, ' ');
}

/** Format a TMA grid into Classic QuPath `.qptma` tab-delimited format. */
export function formatQptma(grid: TmaGrid, imagePath: string, imageName: string): string {
  const extraSet = new Set<string>();
  for (const c of grid.cores) {
    for (const k of Object.keys(c.metadata)) {
      if (k !== KEY_CASE_ID && k !== LEGACY_KEY_UNIQUE_ID) extraSet.add(k);
    }
  }
  const extraKeys = Array.from(extraSet).sort();
  const lines: string[] = [
    tsvSanitize(imagePath),
    tsvSanitize(imageName),
    '',
    `TMA grid width: ${grid.grid_width}`,
    `TMA grid height: ${grid.grid_height}`,
    ['Core name', 'X', 'Y', 'Width', 'Height', 'Present', KEY_CASE_ID, ...extraKeys.map(tsvSanitize)].join('\t'),
  ];
  for (const c of grid.cores) {
    const bx = c.x - c.diameter_x * 0.5;
    const by = c.y - c.diameter_y * 0.5;
    lines.push(
      [
        tsvSanitize(c.name),
        bx.toFixed(2),
        by.toFixed(2),
        c.diameter_x.toFixed(2),
        c.diameter_y.toFixed(2),
        c.missing ? 'false' : 'true',
        tsvSanitize(c.case_id ?? ''),
        ...extraKeys.map((k) => tsvSanitize(c.metadata[k] ?? '')),
      ].join('\t'),
    );
  }
  return `${lines.join('\n')}\n`;
}

/** Parse Classic QuPath `.qptma` tab- or comma-delimited text into a `TmaGrid`. */
export function parseQptma(content: string, z = 0, t = 0): { grid: TmaGrid } | { error: string } {
  const lines = content.split(/\r?\n/);
  let gridWidth = -1;
  let gridHeight = -1;
  let headerIdx = -1;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (line.startsWith('TMA grid width:')) {
      const raw = line.slice('TMA grid width:'.length).trim();
      if (!/^\d+$/.test(raw)) return { error: 'Invalid TMA grid width header in .qptma file.' };
      const parsed = Number(raw);
      if (!Number.isSafeInteger(parsed)) return { error: 'TMA grid width header overflows in .qptma file.' };
      gridWidth = parsed;
    } else if (line.startsWith('TMA grid height:')) {
      const raw = line.slice('TMA grid height:'.length).trim();
      if (!/^\d+$/.test(raw)) return { error: 'Invalid TMA grid height header in .qptma file.' };
      const parsed = Number(raw);
      if (!Number.isSafeInteger(parsed)) return { error: 'TMA grid height header overflows in .qptma file.' };
      gridHeight = parsed;
    } else if (gridWidth > 0 && gridHeight > 0 && (line.includes('\t') || line.includes(',')) && line.toLowerCase().includes('core name')) {
      headerIdx = i;
      break;
    }
  }
  if (gridWidth <= 0 || gridHeight <= 0) {
    return { error: 'Missing TMA grid width/height header in .qptma file.' };
  }
  if (gridWidth > MAX_TMA_GRID_DIM || gridHeight > MAX_TMA_GRID_DIM) {
    return { error: `TMA grid dimensions exceed maximum (${MAX_TMA_GRID_DIM}×${MAX_TMA_GRID_DIM}).` };
  }
  const expectedCores = gridWidth * gridHeight;
  if (!Number.isSafeInteger(expectedCores) || expectedCores > MAX_TMA_CORES) {
    return { error: `TMA grid exceeds maximum core count (${MAX_TMA_CORES}).` };
  }
  if (headerIdx < 0) {
    return { error: 'Missing Core name table header in .qptma file.' };
  }

  const headerLine = lines[headerIdx];
  const delim = headerLine.includes('\t') ? '\t' : ',';
  const headers = headerLine.split(delim).map((s) => s.trim().replace(/^"|"$/g, ''));
  const findCol = (names: string[]) => headers.findIndex((h) => names.some((n) => h.toLowerCase() === n.toLowerCase()));

  const iName = findCol(['Core name', 'Name']);
  const iX = findCol(['X']);
  const iY = findCol(['Y']);
  const iW = findCol(['Width']);
  const iH = findCol(['Height']);
  const iPresent = findCol(['Present']);
  const iMissing = findCol(['Missing']);
  const iCase = findCol([KEY_CASE_ID, LEGACY_KEY_UNIQUE_ID]);

  if (iName < 0 || iX < 0 || iY < 0 || iW < 0 || iH < 0) {
    return { error: 'Missing required columns (Core name, X, Y, Width, Height) in .qptma file.' };
  }
  const standard = new Set([iName, iX, iY, iW, iH, iPresent, iMissing, iCase].filter((i) => i >= 0));
  const cores: TmaCore[] = [];

  for (let li = headerIdx + 1; li < lines.length; li++) {
    const raw = lines[li];
    if (!raw.trim()) continue;
    if (cores.length >= expectedCores) {
      return { error: `Core count exceeds ${gridWidth}×${gridHeight} (${expectedCores}) in .qptma file.` };
    }
    const fields = raw.split(delim).map((s) => s.trim().replace(/^"|"$/g, ''));
    const name = fields[iName] ?? '';
    const bx = Number(fields[iX]);
    const by = Number(fields[iY]);
    const w = Number(fields[iW]);
    const h = Number(fields[iH]);
    if (!Number.isFinite(bx) || !Number.isFinite(by) || !Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
      return { error: `Invalid geometry for core "${name || `#${cores.length + 1}`}".` };
    }
    let missing = false;
    if (iPresent >= 0) {
      const v = (fields[iPresent] ?? '').toLowerCase();
      missing = v === 'false' || v === '0';
    } else if (iMissing >= 0) {
      const v = (fields[iMissing] ?? '').toLowerCase();
      missing = v === 'true' || v === '1';
    }
    const caseIdRaw = iCase >= 0 ? (fields[iCase] ?? '').trim() : '';
    const metadata: Record<string, string> = {};
    for (let ci = 0; ci < headers.length; ci++) {
      if (standard.has(ci) || !headers[ci]) continue;
      const v = fields[ci] ?? '';
      if (v) metadata[headers[ci]] = v;
    }
    cores.push({
      id: makeCoreId(),
      name,
      x: bx + w * 0.5,
      y: by + h * 0.5,
      diameter_x: w,
      diameter_y: h,
      z,
      t,
      missing,
      case_id: caseIdRaw || null,
      metadata,
    });
  }

  if (cores.length !== gridWidth * gridHeight) {
    return { error: `Expected ${gridWidth * gridHeight} cores for ${gridWidth}×${gridHeight} grid, found ${cores.length}.` };
  }

  return {
    grid: {
      schema_version: SCHEMA_VERSION,
      grid_width: gridWidth,
      grid_height: gridHeight,
      cores,
      label_config: null,
    },
  };
}

export function csvEscape(v: string | number | boolean | null | undefined): string {
  if (v === null || v === undefined) return '';
  const s = String(v);
  if (s.includes(',') || s.includes('"') || s.includes('\n') || s.includes('\r')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatTmaCsv(columns: string[], rows: Record<string, string | number | null>[]): string {
  const head = columns.map(csvEscape).join(',');
  const body = rows.map((r) => columns.map((c) => csvEscape(r[c])).join(','));
  return `${[head, ...body].join('\n')}\n`;
}
