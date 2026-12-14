import type { CellDetectParams } from '../api/types';
import type { OverlayToggles } from '../state/store';
import type { ScriptValue, ValueType } from './types';

export const WATERSHED_PLUGIN = 'qupath.imagej.detect.cells.WatershedCellDetection';

export const OVERLAY_NAMES: readonly (keyof OverlayToggles)[] = [
  'annotations',
  'fillAnnotations',
  'detections',
  'fill',
  'nuclei',
  'names',
  'tmaGrid',
  'connections',
  'pixelClassification',
];

export interface CommandSpec {
  name: string;
  category: 'query' | 'analysis' | 'annotation' | 'display' | 'viewer' | 'project' | 'io';
  requiresProject?: boolean;
  requiresSlide?: boolean;
  returnType: ValueType;
  mutates?: boolean;
  signature: string;
  /** Validate resolved positional & named args (or abstract types when unknown statically). */
  validateArgs: (
    positional: (ScriptValue | undefined)[],
    named: Record<string, ScriptValue | undefined>,
    knownPositional: boolean[],
    knownNamed: Record<string, boolean>,
  ) => string | { error: string; needsClassic?: boolean } | null;
}

export interface CommandSnippet {
  label: string;
  code: string;
}

export const COMMAND_SNIPPETS: CommandSnippet[] = [
  {
    label: 'Detect tissue',
    code: "detectTissue(channel: 0, threshold: 25, minAreaPx: 10000, className: 'Tissue')",
  },
  {
    label: 'Watershed cell detection',
    code: `runPlugin('${WATERSHED_PLUGIN}', '{"detectionImage": 0, "requestedPixelSizeMicrons": 0.5, "backgroundRadiusMicrons": 8, "backgroundByReconstruction": true, "medianRadiusMicrons": 0, "sigmaMicrons": 1.5, "minAreaMicrons": 10, "maxAreaMicrons": 400, "threshold": 100, "watershedPostProcess": true, "cellExpansionMicrons": 5, "includeNuclei": true, "smoothBoundaries": true, "makeMeasurements": true}')`,
  },
  {
    label: 'Run object classifier',
    code: "runObjectClassifier('ClassifierName')",
  },
  {
    label: 'Create full image annotation',
    code: 'createFullImageAnnotation(true)',
  },
  {
    label: 'Create rectangle annotation',
    code: "createRectangleAnnotation(x: 100, y: 100, width: 500, height: 500, className: 'Tumor')",
  },
  {
    label: 'Set channel display range',
    code: 'setChannelDisplayRange(0, 0, 255)',
  },
  {
    label: 'Auto contrast',
    code: 'autoContrast()',
  },
  {
    label: 'Print slide summary',
    code: "def name = getCurrentImageName()\nprintln('Slide: ' + name + ' (' + getAnnotationCount() + ' annotations, ' + getDetectionCount() + ' detections)')",
  },
  {
    label: 'Save slide data',
    code: 'saveImageData()',
  },
];

export const CLASSIC_ONLY_COMMANDS: Record<string, string> = {
  getCurrentHierarchy: 'Direct hierarchy manipulation is only available in Classic QuPath Groovy.',
  getCurrentImageData: 'ImageData Java object APIs are only available in Classic QuPath Groovy.',
  getCurrentServer: 'ImageServer Java object APIs are only available in Classic QuPath Groovy.',
  getQuPath: 'JavaFX QuPathGUI scripting is only available in Classic QuPath Groovy.',
  getCurrentViewer: 'Direct QuPathViewer object calls are only available in Classic QuPath; use zoomToFit(), centerOn(), or setMagnification().',
  getSelectedObject: 'Direct PathObject references are only available in Classic QuPath Groovy.',
  getSelectedObjects: 'Direct PathObject collections are only available in Classic QuPath Groovy.',
  getAnnotationObjects: 'Direct PathObject collections are only available in Classic QuPath Groovy.',
  getDetectionObjects: 'Direct PathObject collections are only available in Classic QuPath Groovy.',
  getCellObjects: 'Direct PathObject collections are only available in Classic QuPath Groovy.',
  getAllObjects: 'Direct PathObject collections are only available in Classic QuPath Groovy.',
  createAnnotationsFromPixelClassifier: 'Pixel classifier execution is not yet available in QuPath-Rust; run in Classic QuPath.',
  createDetectionsFromPixelClassifier: 'Pixel classifier execution is not yet available in QuPath-Rust; run in Classic QuPath.',
  runPixelClassifier: 'Pixel classifier execution is not yet available in QuPath-Rust; run in Classic QuPath.',
  clearDetections: 'Clearing detections without rerunning cell detection is not exposed by the current backend; run in Classic QuPath.',
  clearAllObjects: 'Clearing all objects is not exposed by the current backend; use clearAnnotations() or run in Classic QuPath.',
  exportAllObjectsToGeoJson: 'GeoJSON export scripting is only available in Classic QuPath Groovy.',
  saveDetectionMeasurements: 'Headless measurement file writing is only available in Classic QuPath; use showDetectionMeasurements() to export CSV.',
  saveAnnotationMeasurements: 'Headless measurement file writing is only available in Classic QuPath; use showAnnotationMeasurements() to export CSV.',
  setImageType: 'Changing image type is not exposed by the current QuPath-Rust backend; run in Classic QuPath.',
  setColorDeconvolutionStains: 'Color deconvolution stain editing is only available in Classic QuPath Groovy.',
};

// ------------------------------------------------------------------ WatershedCellDetection parser

export interface ParsedCellDetectOptions {
  params: CellDetectParams;
  channelName?: string;
}

const CELL_KEY_ALIASES: Record<string, string> = {
  channel: 'channel',
  detectionImage: 'channel',
  detectionChannel: 'channel',
  requestedPixelSizeMicrons: 'requested_pixel_size_um',
  requested_pixel_size_um: 'requested_pixel_size_um',
  backgroundRadiusMicrons: 'background_radius_um',
  background_radius_um: 'background_radius_um',
  backgroundByReconstruction: 'background_by_reconstruction',
  background_by_reconstruction: 'background_by_reconstruction',
  medianRadiusMicrons: 'median_radius_um',
  median_radius_um: 'median_radius_um',
  sigmaMicrons: 'sigma_um',
  sigma_um: 'sigma_um',
  minAreaMicrons: 'min_area_um2',
  min_area_um2: 'min_area_um2',
  maxAreaMicrons: 'max_area_um2',
  max_area_um2: 'max_area_um2',
  threshold: 'threshold',
  watershedPostProcess: 'watershed_post_process',
  watershed_post_process: 'watershed_post_process',
  cellExpansionMicrons: 'cell_expansion_um',
  cell_expansion_um: 'cell_expansion_um',
  includeNuclei: 'include_nuclei',
  include_nuclei: 'include_nuclei',
  smoothBoundaries: 'smooth_boundaries',
  smooth_boundaries: 'smooth_boundaries',
  makeMeasurements: 'make_measurements',
  make_measurements: 'make_measurements',
  measurementSchema: 'measurement_schema',
  measurement_schema: 'measurement_schema',
  replaceExisting: 'replace_existing',
  replace_existing: 'replace_existing',
  // These affect Classic detection results and must not be silently ignored.
  cellConstrainScale: '_requires_classic',
  thresholdCompartment: '_requires_classic',
  thresholdPositive1: '_requires_classic',
  thresholdPositive2: '_requires_classic',
  thresholdPositive3: '_requires_classic',
  singleThreshold: '_requires_classic',
  maxBackground: '_requires_classic',
  excludeDAB: '_requires_classic',
};

export function parseCellDetectOptions(
  input: Record<string, unknown>,
): { ok: true; value: ParsedCellDetectOptions } | { ok: false; error: string } {
  const params: CellDetectParams = {
    channel: 0,
    requested_pixel_size_um: 0.5,
    background_radius_um: 8,
    background_by_reconstruction: true,
    median_radius_um: 0,
    sigma_um: 1.5,
    min_area_um2: 10,
    max_area_um2: 400,
    threshold: 100,
    watershed_post_process: true,
    cell_expansion_um: 5,
    include_nuclei: true,
    smooth_boundaries: true,
    make_measurements: true,
    measurement_schema: 'classic',
  };
  let channelName: string | undefined;

  for (const [rawKey, rawVal] of Object.entries(input)) {
    const mapped = CELL_KEY_ALIASES[rawKey];
    if (!mapped) {
      return { ok: false, error: `Unknown cell detection parameter "${rawKey}".` };
    }
    if (mapped === '_requires_classic') {
      return { ok: false, error: `Cell detection parameter "${rawKey}" requires Classic QuPath.` };
    }

    switch (mapped) {
      case 'channel': {
        if (typeof rawVal === 'number' && Number.isInteger(rawVal) && rawVal >= 0) {
          params.channel = rawVal;
        } else if (typeof rawVal === 'string' && rawVal.trim()) {
          // QuPath sometimes exports "Channel 1" or channel name
          const numMatch = /^channel\s+(\d+)$/i.exec(rawVal.trim());
          if (numMatch) {
            params.channel = Math.max(0, Number(numMatch[1]) - 1);
          } else {
            channelName = rawVal.trim();
          }
        } else {
          return { ok: false, error: `Parameter "${rawKey}" must be a non-negative integer channel index or channel name.` };
        }
        break;
      }
      case 'requested_pixel_size_um':
      case 'background_radius_um':
      case 'median_radius_um':
      case 'sigma_um':
      case 'min_area_um2':
      case 'max_area_um2':
      case 'cell_expansion_um': {
        if (typeof rawVal !== 'number' || !Number.isFinite(rawVal) || rawVal < 0) {
          return { ok: false, error: `Parameter "${rawKey}" must be a non-negative finite number.` };
        }
        params[mapped] = rawVal;
        break;
      }
      case 'threshold': {
        if (typeof rawVal !== 'number' || !Number.isFinite(rawVal)) {
          return { ok: false, error: `Parameter "${rawKey}" must be a finite number.` };
        }
        params.threshold = rawVal;
        break;
      }
      case 'background_by_reconstruction':
      case 'watershed_post_process':
      case 'include_nuclei':
      case 'smooth_boundaries':
      case 'make_measurements':
      case 'replace_existing': {
        if (typeof rawVal !== 'boolean') {
          return { ok: false, error: `Parameter "${rawKey}" must be a boolean (true/false).` };
        }
        params[mapped] = rawVal;
        break;
      }
      case 'measurement_schema': {
        if (rawVal !== 'classic' && rawVal !== 'extended') {
          return { ok: false, error: `Parameter "${rawKey}" must be "classic" or "extended".` };
        }
        params.measurement_schema = rawVal;
        break;
      }
    }
  }

  if (params.max_area_um2 > 0 && params.min_area_um2 > params.max_area_um2) {
    return { ok: false, error: 'minAreaMicrons cannot exceed maxAreaMicrons.' };
  }

  return { ok: true, value: { params, channelName } };
}

// ------------------------------------------------------------------ validation helpers

function noNamed(named: Record<string, unknown>): string | null {
  const keys = Object.keys(named);
  return keys.length > 0 ? `Unexpected named argument "${keys[0]}".` : null;
}

function expectZeroArgs(positional: unknown[], named: Record<string, unknown>): string | null {
  if (positional.length > 0 || Object.keys(named).length > 0) {
    return 'Expected 0 arguments.';
  }
  return null;
}

function isStringOrNumber(v: ScriptValue | undefined, known: boolean): boolean {
  if (!known) return true;
  return typeof v === 'string' || (typeof v === 'number' && Number.isFinite(v));
}

function isFiniteNum(v: ScriptValue | undefined, known: boolean): boolean {
  if (!known) return true;
  return typeof v === 'number' && Number.isFinite(v);
}

function isNonNegNum(v: ScriptValue | undefined, known: boolean): boolean {
  if (!known) return true;
  return typeof v === 'number' && Number.isFinite(v) && v >= 0;
}

function isPosNum(v: ScriptValue | undefined, known: boolean): boolean {
  if (!known) return true;
  return typeof v === 'number' && Number.isFinite(v) && v > 0;
}

function isBool(v: ScriptValue | undefined, known: boolean): boolean {
  if (!known) return true;
  return typeof v === 'boolean';
}

function isNonEmptyString(v: ScriptValue | undefined, known: boolean): boolean {
  if (!known) return true;
  return typeof v === 'string' && v.trim().length > 0;
}

function isHexColor(v: ScriptValue | undefined, known: boolean): boolean {
  if (!known) return true;
  return typeof v === 'string' && /^#[0-9a-fA-F]{6}$/.test(v.trim());
}

function validateChannelRef(v: ScriptValue | undefined, known: boolean): string | null {
  if (!known) return null;
  if (typeof v === 'number') {
    if (!Number.isInteger(v) || v < 0) return 'Channel index must be a non-negative integer.';
    return null;
  }
  if (typeof v === 'string' && v.trim().length > 0) return null;
  return 'Channel must be a non-negative integer index or channel name string.';
}

function validatePolygonPoints(v: ScriptValue | undefined, known: boolean): string | null {
  if (!known) return null;
  if (!Array.isArray(v) || v.length < 3) {
    return 'Polygon points must be a list of at least 3 [x, y] pairs.';
  }
  for (let i = 0; i < v.length; i++) {
    const pt = v[i];
    if (
      !Array.isArray(pt) ||
      pt.length !== 2 ||
      typeof pt[0] !== 'number' ||
      typeof pt[1] !== 'number' ||
      !Number.isFinite(pt[0]) ||
      !Number.isFinite(pt[1])
    ) {
      return `Polygon point ${i + 1} must be a finite [x, y] pair.`;
    }
  }
  return null;
}

function checkAllowedNamed(named: Record<string, unknown>, allowed: readonly string[]): string | null {
  for (const k of Object.keys(named)) {
    if (!allowed.includes(k)) {
      return `Unknown named argument "${k}". Allowed: ${allowed.join(', ')}.`;
    }
  }
  return null;
}

function validateRectOrEllipseArgs(
  positional: (ScriptValue | undefined)[],
  named: Record<string, ScriptValue | undefined>,
  knownPos: boolean[],
  knownNamed: Record<string, boolean>,
): string | null {
  const allowed = ['x', 'y', 'width', 'height', 'className', 'name'] as const;
  const err = checkAllowedNamed(named, allowed);
  if (err) return err;
  if (positional.length > 6) return 'Expected at most 6 arguments (x, y, width, height, className?, name?).';
  const hasPos = positional.length > 0;
  const hasNamed = Object.keys(named).length > 0;
  if (hasPos && hasNamed) return 'Use either positional or named arguments (x:, y:, width:, height:), not both.';

  const x = hasPos ? positional[0] : named.x;
  const y = hasPos ? positional[1] : named.y;
  const w = hasPos ? positional[2] : named.width;
  const h = hasPos ? positional[3] : named.height;
  const cls = hasPos ? positional[4] : named.className;
  const nm = hasPos ? positional[5] : named.name;

  const kx = hasPos ? knownPos[0] : knownNamed.x;
  const ky = hasPos ? knownPos[1] : knownNamed.y;
  const kw = hasPos ? knownPos[2] : knownNamed.width;
  const kh = hasPos ? knownPos[3] : knownNamed.height;
  const kcls = hasPos ? knownPos[4] : knownNamed.className;
  const knm = hasPos ? knownPos[5] : knownNamed.name;

  if (hasPos && positional.length < 4) return 'Expected at least 4 arguments: (x, y, width, height).';
  if (hasNamed && (!('x' in named) || !('y' in named) || !('width' in named) || !('height' in named))) {
    return 'Named arguments must include x, y, width, and height.';
  }
  if (!hasPos && !hasNamed) return 'Expected (x, y, width, height).';
  if (!isFiniteNum(x, !!kx) || !isFiniteNum(y, !!ky)) return 'x and y must be finite numbers.';
  if (!isPosNum(w, !!kw) || !isPosNum(h, !!kh)) return 'width and height must be positive finite numbers.';
  if (cls !== undefined && cls !== null && kcls && typeof cls !== 'string') return 'className must be a string or null.';
  if (nm !== undefined && nm !== null && knm && typeof nm !== 'string') return 'name must be a string or null.';
  return null;
}

// ------------------------------------------------------------------ command registry

const COMMAND_LIST: CommandSpec[] = [
  // Query & logging
  {
    name: 'print',
    category: 'query',
    returnType: 'void',
    signature: 'print(value)',
    validateArgs: (pos, named) => noNamed(named) ?? (pos.length === 1 ? null : 'Expected 1 argument.'),
  },
  {
    name: 'println',
    category: 'query',
    returnType: 'void',
    signature: 'println(value?)',
    validateArgs: (pos, named) => noNamed(named) ?? (pos.length <= 1 ? null : 'Expected 0 or 1 argument.'),
  },
  {
    name: 'getCurrentImageName',
    category: 'query',
    requiresSlide: true,
    returnType: 'string',
    signature: 'getCurrentImageName()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'getCurrentImageNameWithoutExtension',
    category: 'query',
    requiresSlide: true,
    returnType: 'string',
    signature: 'getCurrentImageNameWithoutExtension()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'getCurrentSlideIndex',
    category: 'query',
    requiresSlide: true,
    returnType: 'number',
    signature: 'getCurrentSlideIndex()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'getProjectName',
    category: 'project',
    requiresProject: true,
    returnType: 'string',
    signature: 'getProjectName()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'getProjectSlideCount',
    category: 'project',
    requiresProject: true,
    returnType: 'number',
    signature: 'getProjectSlideCount()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'getAnnotationCount',
    category: 'query',
    requiresSlide: true,
    returnType: 'number',
    signature: 'getAnnotationCount()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'getDetectionCount',
    category: 'query',
    requiresSlide: true,
    returnType: 'number',
    signature: 'getDetectionCount()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'getChannelNames',
    category: 'query',
    requiresSlide: true,
    returnType: 'array',
    signature: 'getChannelNames()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'getClassCounts',
    category: 'query',
    requiresSlide: true,
    returnType: 'map',
    signature: 'getClassCounts()',
    validateArgs: expectZeroArgs,
  },

  // Analysis
  {
    name: 'runPlugin',
    category: 'analysis',
    requiresSlide: true,
    mutates: true,
    returnType: 'number',
    signature: `runPlugin('${WATERSHED_PLUGIN}', '{...}')`,
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length < 1 || pos.length > 2) {
        return 'Expected runPlugin(pluginClass, jsonOrMapArgs).';
      }
      if (kPos[0]) {
        if (typeof pos[0] !== 'string' || !pos[0].trim()) {
          return 'First argument to runPlugin must be a plugin class name string.';
        }
        if (pos[0].trim() !== WATERSHED_PLUGIN) {
          return {
            error: `Plugin "${pos[0]}" is not supported in QuPath-Rust. Built-in plugin: "${WATERSHED_PLUGIN}". Open in Classic QuPath to run other plugins.`,
            needsClassic: true,
          };
        }
      }
      if (pos.length === 2 && kPos[1]) {
        const raw = pos[1];
        if (typeof raw === 'string') {
          let parsed: unknown;
          try {
            parsed = JSON.parse(raw);
          } catch (e) {
            return `Invalid JSON plugin arguments: ${e instanceof Error ? e.message : String(e)}`;
          }
          if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
            return 'Plugin JSON arguments must decode to a JSON object.';
          }
          const check = parseCellDetectOptions(parsed as Record<string, unknown>);
          if (!check.ok) return { error: check.error, needsClassic: true };
        } else if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
          const check = parseCellDetectOptions(raw as Record<string, unknown>);
          if (!check.ok) return { error: check.error, needsClassic: true };
        } else {
          return 'Second argument to runPlugin must be a JSON string or parameter map.';
        }
      }
      return null;
    },
  },
  {
    name: 'detectCells',
    category: 'analysis',
    requiresSlide: true,
    mutates: true,
    returnType: 'number',
    signature: 'detectCells(channel: 0, threshold: 100, ...)',
    validateArgs: (pos, named, kPos, kNamed) => {
      if (pos.length > 1) return 'Expected either a single map argument or named arguments.';
      if (pos.length === 1 && Object.keys(named).length > 0) {
        return 'Pass either a map or named arguments to detectCells, not both.';
      }
      if (pos.length === 1 && kPos[0]) {
        const v = pos[0];
        if (!v || typeof v !== 'object' || Array.isArray(v)) {
          return 'Positional argument to detectCells must be a parameter map.';
        }
        const check = parseCellDetectOptions(v as Record<string, unknown>);
        return check.ok ? null : check.error;
      }
      const knownOnly: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(named)) {
        if (!CELL_KEY_ALIASES[k]) return `Unknown cell detection parameter "${k}".`;
        if (CELL_KEY_ALIASES[k] === '_requires_classic') return { error: `"${k}" requires Classic QuPath.`, needsClassic: true };
        if (kNamed[k]) knownOnly[k] = v;
      }
      const check = parseCellDetectOptions(knownOnly);
      return check.ok ? null : check.error;
    },
  },
  {
    name: 'detectTissue',
    category: 'analysis',
    requiresSlide: true,
    mutates: true,
    returnType: 'boolean',
    signature: "detectTissue(channel: 0, threshold: 25, minAreaPx: 10000, className: 'Tissue')",
    validateArgs: (pos, named, kPos, kNamed) => {
      const allowed = ['channel', 'threshold', 'minAreaPx', 'min_area_px', 'minAreaUm2', 'className', 'class_name'] as const;
      const err = checkAllowedNamed(named, allowed);
      if (err) return err;
      if (pos.length > 4) return 'Expected at most 4 positional arguments (channel, threshold, minAreaPx, className).';
      if (pos.length > 0 && Object.keys(named).length > 0) {
        return 'Use either positional or named arguments for detectTissue, not both.';
      }
      if (pos.length > 0) {
        if (pos.length < 2) return 'Expected at least (channel, threshold) for detectTissue.';
        const chErr = validateChannelRef(pos[0], kPos[0]);
        if (chErr) return chErr;
        if (!isFiniteNum(pos[1], kPos[1])) return 'threshold must be a finite number.';
        if (pos.length >= 3 && !isNonNegNum(pos[2], kPos[2])) return 'minAreaPx must be a non-negative finite number.';
        if (pos.length >= 4 && !isNonEmptyString(pos[3], kPos[3])) return 'className must be a non-empty string.';
        return null;
      }
      if (!('threshold' in named)) return 'detectTissue requires a "threshold" parameter.';
      if ('channel' in named) {
        const chErr = validateChannelRef(named.channel, !!kNamed.channel);
        if (chErr) return chErr;
      }
      if (!isFiniteNum(named.threshold, !!kNamed.threshold)) return 'threshold must be a finite number.';
      const areaKey = 'minAreaPx' in named ? 'minAreaPx' : 'min_area_px' in named ? 'min_area_px' : 'minAreaUm2' in named ? 'minAreaUm2' : null;
      if (areaKey && !isNonNegNum(named[areaKey], !!kNamed[areaKey])) return `${areaKey} must be a non-negative finite number.`;
      const clsKey = 'className' in named ? 'className' : 'class_name' in named ? 'class_name' : null;
      if (clsKey && !isNonEmptyString(named[clsKey], !!kNamed[clsKey])) return `${clsKey} must be a non-empty string.`;
      return null;
    },
  },
  {
    name: 'runObjectClassifier',
    category: 'analysis',
    requiresSlide: true,
    mutates: true,
    returnType: 'number',
    signature: "runObjectClassifier('ClassifierName')",
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length === 0) return 'Expected at least 1 classifier name.';
      for (let i = 0; i < pos.length; i++) {
        if (!isNonEmptyString(pos[i], kPos[i])) return `Classifier name at argument ${i + 1} must be a non-empty string.`;
      }
      return null;
    },
  },

  // Annotations
  {
    name: 'createFullImageAnnotation',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'string',
    signature: 'createFullImageAnnotation(setSelected = false)',
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length > 1) return 'Expected 0 or 1 boolean argument (setSelected).';
      if (pos.length === 1 && !isBool(pos[0], kPos[0])) return 'setSelected must be true or false.';
      return null;
    },
  },
  {
    name: 'createRectangleAnnotation',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'string',
    signature: "createRectangleAnnotation(x, y, width, height, className?, name?)",
    validateArgs: validateRectOrEllipseArgs,
  },
  {
    name: 'createEllipseAnnotation',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'string',
    signature: "createEllipseAnnotation(x, y, width, height, className?, name?)",
    validateArgs: validateRectOrEllipseArgs,
  },
  {
    name: 'createPolygonAnnotation',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'string',
    signature: "createPolygonAnnotation([[x1, y1], [x2, y2], [x3, y3]], className?, name?)",
    validateArgs: (pos, named, kPos, kNamed) => {
      const allowed = ['points', 'className', 'name'] as const;
      const err = checkAllowedNamed(named, allowed);
      if (err) return err;
      if (pos.length > 3) return 'Expected at most 3 arguments (points, className?, name?).';
      if (pos.length > 0 && Object.keys(named).length > 0) {
        return 'Use either positional or named arguments for createPolygonAnnotation, not both.';
      }
      const pts = pos.length > 0 ? pos[0] : named.points;
      const kPts = pos.length > 0 ? kPos[0] : !!kNamed.points;
      if (pos.length === 0 && !('points' in named)) return 'Expected a points list [[x, y], ...].';
      const ptsErr = validatePolygonPoints(pts, kPts);
      if (ptsErr) return ptsErr;
      const cls = pos.length > 0 ? pos[1] : named.className;
      const kcls = pos.length > 0 ? kPos[1] : !!kNamed.className;
      if (cls !== undefined && cls !== null && kcls && typeof cls !== 'string') return 'className must be a string or null.';
      const nm = pos.length > 0 ? pos[2] : named.name;
      const knm = pos.length > 0 ? kPos[2] : !!kNamed.name;
      if (nm !== undefined && nm !== null && knm && typeof nm !== 'string') return 'name must be a string or null.';
      return null;
    },
  },
  {
    name: 'selectAnnotation',
    category: 'annotation',
    requiresSlide: true,
    returnType: 'string',
    signature: "selectAnnotation(idOrNameOrIndex)",
    validateArgs: (pos, named, kPos) =>
      noNamed(named) ??
      (pos.length === 1 && isStringOrNumber(pos[0], kPos[0])
        ? null
        : 'Expected 1 annotation id, name, or 0-based index.'),
  },
  {
    name: 'selectAnnotations',
    category: 'annotation',
    requiresSlide: true,
    returnType: 'number',
    signature: 'selectAnnotations()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'selectAnnotationsByClass',
    category: 'annotation',
    requiresSlide: true,
    returnType: 'number',
    signature: "selectAnnotationsByClass('Tissue')",
    validateArgs: (pos, named, kPos) =>
      noNamed(named) ??
      (pos.length === 1 && isNonEmptyString(pos[0], kPos[0])
        ? null
        : 'Expected 1 non-empty classification name.'),
  },
  {
    name: 'resetSelection',
    category: 'annotation',
    requiresSlide: true,
    returnType: 'void',
    signature: 'resetSelection()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'setSelectedAnnotationClass',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: "setSelectedAnnotationClass('Tumor')",
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 1) return 'Expected 1 argument (className or null).';
      if (kPos[0] && pos[0] !== null && typeof pos[0] !== 'string') return 'className must be a string or null.';
      return null;
    },
  },
  {
    name: 'setAnnotationClass',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: "setAnnotationClass(idOrName, 'Tumor')",
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 2) return 'Expected 2 arguments (idOrName, className).';
      if (!isStringOrNumber(pos[0], kPos[0])) return 'First argument must be an annotation id, name, or index.';
      if (kPos[1] && pos[1] !== null && typeof pos[1] !== 'string') return 'Second argument must be a class name string or null.';
      return null;
    },
  },
  {
    name: 'setAnnotationName',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: "setAnnotationName(idOrName, 'ROI 1')",
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 2) return 'Expected 2 arguments (idOrName, newName).';
      if (!isStringOrNumber(pos[0], kPos[0])) return 'First argument must be an annotation id, name, or index.';
      if (kPos[1] && pos[1] !== null && typeof pos[1] !== 'string') return 'Second argument must be a name string or null.';
      return null;
    },
  },
  {
    name: 'setAnnotationLocked',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: 'setAnnotationLocked(idOrName, true)',
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 2) return 'Expected 2 arguments (idOrName, locked).';
      if (!isStringOrNumber(pos[0], kPos[0])) return 'First argument must be an annotation id, name, or index.';
      if (!isBool(pos[1], kPos[1])) return 'Second argument must be a boolean (true/false).';
      return null;
    },
  },
  {
    name: 'lockAllAnnotations',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'number',
    signature: 'lockAllAnnotations()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'unlockAllAnnotations',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'number',
    signature: 'unlockAllAnnotations()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'deleteAnnotation',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: 'deleteAnnotation(idOrName)',
    validateArgs: (pos, named, kPos) =>
      noNamed(named) ??
      (pos.length === 1 && isStringOrNumber(pos[0], kPos[0])
        ? null
        : 'Expected 1 annotation id, name, or index.'),
  },
  {
    name: 'clearAnnotations',
    category: 'annotation',
    requiresSlide: true,
    mutates: true,
    returnType: 'number',
    signature: 'clearAnnotations()',
    validateArgs: expectZeroArgs,
  },

  // Display & channels
  {
    name: 'setChannelDisplayRange',
    category: 'display',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: 'setChannelDisplayRange(channel, minDisplay, maxDisplay)',
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 3) return 'Expected 3 arguments (channel, minDisplay, maxDisplay).';
      const chErr = validateChannelRef(pos[0], kPos[0]);
      if (chErr) return chErr;
      if (!isFiniteNum(pos[1], kPos[1]) || !isFiniteNum(pos[2], kPos[2])) {
        return 'minDisplay and maxDisplay must be finite numbers.';
      }
      if (kPos[1] && kPos[2] && (pos[1] as number) >= (pos[2] as number)) {
        return 'minDisplay must be strictly less than maxDisplay.';
      }
      return null;
    },
  },
  {
    name: 'setChannelVisible',
    category: 'display',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: 'setChannelVisible(channel, true)',
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 2) return 'Expected 2 arguments (channel, visible).';
      const chErr = validateChannelRef(pos[0], kPos[0]);
      if (chErr) return chErr;
      if (!isBool(pos[1], kPos[1])) return 'visible must be true or false.';
      return null;
    },
  },
  {
    name: 'setChannelColor',
    category: 'display',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: "setChannelColor(channel, '#00ff00')",
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 2) return 'Expected 2 arguments (channel, hexColor).';
      const chErr = validateChannelRef(pos[0], kPos[0]);
      if (chErr) return chErr;
      if (!isHexColor(pos[1], kPos[1])) return 'hexColor must be a 6-digit hex string like "#00ff00".';
      return null;
    },
  },
  {
    name: 'autoContrast',
    category: 'display',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: 'autoContrast()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'resetDisplay',
    category: 'display',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: 'resetDisplay()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'setGamma',
    category: 'display',
    requiresSlide: true,
    returnType: 'void',
    signature: 'setGamma(1.0)',
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 1) return 'Expected 1 numeric argument (0.1 to 4.0).';
      if (kPos[0]) {
        const v = pos[0];
        if (typeof v !== 'number' || !Number.isFinite(v) || v < 0.1 || v > 4.0) {
          return 'gamma must be a finite number between 0.1 and 4.0.';
        }
      }
      return null;
    },
  },
  {
    name: 'setGrayscale',
    category: 'display',
    requiresSlide: true,
    returnType: 'void',
    signature: 'setGrayscale(true)',
    validateArgs: (pos, named, kPos) =>
      noNamed(named) ?? (pos.length === 1 && isBool(pos[0], kPos[0]) ? null : 'Expected 1 boolean argument.'),
  },
  {
    name: 'setInvertBackground',
    category: 'display',
    requiresSlide: true,
    returnType: 'void',
    signature: 'setInvertBackground(false)',
    validateArgs: (pos, named, kPos) =>
      noNamed(named) ?? (pos.length === 1 && isBool(pos[0], kPos[0]) ? null : 'Expected 1 boolean argument.'),
  },

  // Viewer & overlays
  {
    name: 'setOverlay',
    category: 'viewer',
    returnType: 'void',
    signature: "setOverlay('detections', true)",
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 2) return 'Expected 2 arguments (overlayName, visible).';
      if (kPos[0]) {
        if (typeof pos[0] !== 'string' || !OVERLAY_NAMES.includes(pos[0] as keyof OverlayToggles)) {
          return `Unknown overlay "${String(pos[0])}". Valid: ${OVERLAY_NAMES.join(', ')}.`;
        }
      }
      if (!isBool(pos[1], kPos[1])) return 'visible must be true or false.';
      return null;
    },
  },
  {
    name: 'setOverlayOpacity',
    category: 'viewer',
    returnType: 'void',
    signature: 'setOverlayOpacity(0.8)',
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 1) return 'Expected 1 numeric argument between 0 and 1.';
      if (kPos[0]) {
        const v = pos[0];
        if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) {
          return 'opacity must be a number between 0 and 1.';
        }
      }
      return null;
    },
  },
  {
    name: 'setPlane',
    category: 'viewer',
    requiresSlide: true,
    returnType: 'void',
    signature: 'setPlane(z, t)',
    validateArgs: (pos, named, kPos) => {
      const err = noNamed(named);
      if (err) return err;
      if (pos.length !== 2) return 'Expected 2 integer arguments (z, t).';
      if (kPos[0] && (typeof pos[0] !== 'number' || !Number.isInteger(pos[0]) || pos[0] < 0)) {
        return 'z must be a non-negative integer.';
      }
      if (kPos[1] && (typeof pos[1] !== 'number' || !Number.isInteger(pos[1]) || pos[1] < 0)) {
        return 't must be a non-negative integer.';
      }
      return null;
    },
  },
  {
    name: 'zoomToFit',
    category: 'viewer',
    requiresSlide: true,
    returnType: 'void',
    signature: 'zoomToFit()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'zoomOneToOne',
    category: 'viewer',
    requiresSlide: true,
    returnType: 'void',
    signature: 'zoomOneToOne()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'setMagnification',
    category: 'viewer',
    requiresSlide: true,
    returnType: 'void',
    signature: 'setMagnification(20)',
    validateArgs: (pos, named, kPos) =>
      noNamed(named) ?? (pos.length === 1 && isPosNum(pos[0], kPos[0]) ? null : 'Expected 1 positive magnification value.'),
  },
  {
    name: 'setDownsample',
    category: 'viewer',
    requiresSlide: true,
    returnType: 'void',
    signature: 'setDownsample(4)',
    validateArgs: (pos, named, kPos) =>
      noNamed(named) ?? (pos.length === 1 && isPosNum(pos[0], kPos[0]) ? null : 'Expected 1 positive downsample value.'),
  },
  {
    name: 'centerOn',
    category: 'viewer',
    requiresSlide: true,
    returnType: 'void',
    signature: 'centerOn(x, y)',
    validateArgs: (pos, named, kPos) =>
      noNamed(named) ??
      (pos.length === 2 && isFiniteNum(pos[0], kPos[0]) && isFiniteNum(pos[1], kPos[1])
        ? null
        : 'Expected 2 finite coordinates (x, y).'),
  },
  {
    name: 'selectSlide',
    category: 'project',
    requiresProject: true,
    returnType: 'string',
    signature: 'selectSlide(indexOrName)',
    validateArgs: (pos, named, kPos) =>
      noNamed(named) ??
      (pos.length === 1 && isStringOrNumber(pos[0], kPos[0])
        ? null
        : 'Expected 1 slide index or slide name.'),
  },
  {
    name: 'showAnnotationMeasurements',
    category: 'viewer',
    requiresSlide: true,
    returnType: 'void',
    signature: 'showAnnotationMeasurements()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'showDetectionMeasurements',
    category: 'viewer',
    requiresSlide: true,
    returnType: 'void',
    signature: 'showDetectionMeasurements()',
    validateArgs: expectZeroArgs,
  },

  // Explicit persistence
  {
    name: 'saveImageData',
    category: 'io',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: 'saveImageData()',
    validateArgs: expectZeroArgs,
  },
  {
    name: 'saveSlide',
    category: 'io',
    requiresSlide: true,
    mutates: true,
    returnType: 'void',
    signature: 'saveSlide()',
    validateArgs: expectZeroArgs,
  },
];

export const COMMAND_REGISTRY = new Map<string, CommandSpec>(COMMAND_LIST.map((c) => [c.name, c]));

export function listCommands(): CommandSpec[] {
  return COMMAND_LIST;
}

function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  const dp: number[] = Array.from({ length: n + 1 }, (_, j) => j);
  for (let i = 1; i <= m; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= n; j++) {
      const tmp = dp[j];
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[j] = Math.min(dp[j] + 1, dp[j - 1] + 1, prev + cost);
      prev = tmp;
    }
  }
  return dp[n];
}

export function suggestCommand(name: string): string | null {
  const lower = name.toLowerCase();
  let best: string | null = null;
  let bestDist = Infinity;
  for (const spec of COMMAND_LIST) {
    const d = levenshtein(lower, spec.name.toLowerCase());
    if (d < bestDist) {
      bestDist = d;
      best = spec.name;
    }
  }
  return best && bestDist <= Math.max(2, Math.floor(name.length / 3)) ? best : null;
}
