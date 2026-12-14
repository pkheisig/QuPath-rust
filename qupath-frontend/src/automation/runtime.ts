import { getSelectedIds, setSelectedIds } from '../objects/selection';
import type {
  Annotation,
  AnnotationAction,
  AnnotationChange,
  CellDetectParams,
  CellDetectResult,
  ClassifyResult,
  Point,
  SaveResult,
  SlideInfo,
} from '../api/types';
import {
  loadAnnotations,
  loadHistograms,
  runClassifierAction,
  runDetectCells,
  runDetectTissue,
  runMutateAnnotations,
  runPersistDisplay,
  runSaveSlide,
  runSelectSlide,
  toggleWindow,
  viewerCmd,
} from '../state/actions';
import { type ChannelState, type OverlayToggles, annKey, getState, setState } from '../state/store';
import { COMMAND_REGISTRY, WATERSHED_PLUGIN, parseCellDetectOptions } from './commands';
import { withRecordingPaused } from './history';
import type {
  ActionOutcome,
  ExprNode,
  RunResult,
  ScriptDiagnostic,
  ScriptValue,
  WorkflowStep,
} from './types';
import { validateScript } from './validator';

export interface RuntimeContextSnapshot {
  hasProject: boolean;
  projectRev: number;
  projectName: string | null;
  projectEntries: { index: number; name: string }[];
  slideIndex: number;
  hasSlide: boolean;
  slideLoading: boolean;
  info: SlideInfo | null;
  channels: ChannelState[];
  defaultChannels: ChannelState[];
  hasHistograms: boolean;
  histograms: { index: number; p01: number; p999: number; max: number }[] | null;
  annotations: Annotation[];
  selectedAnnotation: string | null;
  classCounts: { name: string; count: number }[];
  z: number;
  t: number;
}

export interface ExecutionAdapter {
  getContext(): RuntimeContextSnapshot;
  selectSlide(index: number): Promise<ActionOutcome<SlideInfo>>;
  syncSlideData(): Promise<void>;
  ensureHistograms(): Promise<ActionOutcome>;
  mutateAnnotations(body: AnnotationAction): Promise<ActionOutcome<AnnotationChange>>;
  setSelectedAnnotation(id: string | null): void;
  getSelectedIds?(): string[];
  setSelectedIds?(ids: string[]): void;
  detectCells(params: CellDetectParams): Promise<ActionOutcome<CellDetectResult>>;
  detectTissue(params: {
    channel: number;
    threshold: number;
    min_area_px: number;
    class_name: string;
  }): Promise<ActionOutcome<AnnotationChange>>;
  runClassifier(name: string): Promise<ActionOutcome<ClassifyResult>>;
  applyChannels(
    updater: (channels: ChannelState[]) => ChannelState[],
    extra?: { gamma?: number; invert?: boolean; grayscale?: boolean },
  ): Promise<ActionOutcome>;
  setDisplayFlags(patch: { gamma?: number; invert?: boolean; grayscale?: boolean }): void;
  setOverlay(name: keyof OverlayToggles, visible: boolean): void;
  setOverlayOpacity(opacity: number): void;
  setPlane(z: number, t: number): Promise<ActionOutcome>;
  zoomToFit(): void;
  zoomOneToOne(): void;
  setDownsample(ds: number): void;
  centerOn(x: number, y: number): void;
  showMeasurements(kind: 'cells' | 'annotations'): void;
  saveSlide(): Promise<ActionOutcome<SaveResult>>;
}

export function createLiveAdapter(): ExecutionAdapter {
  return {
    getContext(): RuntimeContextSnapshot {
      const s = getState();
      return {
        hasProject: !!s.project,
        projectRev: s.projectRev,
        projectName: s.project?.name ?? null,
        projectEntries: (s.project?.entries ?? []).map((e) => ({ index: e.index, name: e.name })),
        slideIndex: s.slideIndex,
        hasSlide: !!s.info,
        slideLoading: s.infoLoading,
        info: s.info,
        channels: s.channels,
        defaultChannels: s.defaultChannels,
        hasHistograms: !!s.histograms,
        histograms: s.histograms
          ? s.histograms.channels.map((h) => ({ index: h.index, p01: h.p01, p999: h.p999, max: h.max }))
          : null,
        annotations: s.annotations,
        selectedAnnotation: s.selectedAnnotation,
        classCounts: s.classCounts.map((c) => ({ name: c.name, count: c.count })),
        z: s.z,
        t: s.t,
      };
    },
    selectSlide: (index) => runSelectSlide(index),
    syncSlideData: async () => {
      await Promise.all([loadAnnotations(1), loadHistograms()]);
    },
    ensureHistograms: async () => {
      if (getState().histograms) return { ok: true };
      await loadHistograms();
      return getState().histograms
        ? { ok: true }
        : { ok: false, error: 'Failed to load slide histograms.' };
    },
    mutateAnnotations: (body) => runMutateAnnotations(body),
    setSelectedAnnotation: (id) => setSelectedIds(id ? [id] : []),
    setSelectedIds,
    getSelectedIds,
    detectCells: (params) => runDetectCells(params),
    detectTissue: (params) => runDetectTissue(params),
    runClassifier: (name) => runClassifierAction(name),
    applyChannels: (updater, extra) =>
      runPersistDisplay((s) => ({
        channels: updater(s.channels),
        ...(extra ?? {}),
      })),
    setDisplayFlags: (patch) => setState(patch),
    setOverlay: (name, visible) =>
      setState((s) => ({ overlays: { ...s.overlays, [name]: visible }, overlaysBeforeHide: null })),
    setOverlayOpacity: (opacity) => setState({ overlayOpacity: opacity }),
    setPlane: async (z, t) => {
      const s = getState();
      if (!s.info) return { ok: false, error: 'No slide is open.' };
      const idx = s.slideIndex;
      setState({ z, t });
      await Promise.all([loadHistograms(), loadAnnotations(1)]);
      if (getState().slideIndex !== idx) {
        return { ok: false, error: 'Active slide changed while setting plane.' };
      }
      return { ok: true };
    },
    zoomToFit: () => viewerCmd.fit(),
    zoomOneToOne: () => viewerCmd.oneToOne(),
    setDownsample: (ds) => viewerCmd.setDownsample(ds),
    centerOn: (x, y) => viewerCmd.centerOn(x, y),
    showMeasurements: (kind) => toggleWindow('measurements', kind),
    saveSlide: () => runSaveSlide(),
  };
}

// ------------------------------------------------------------------ formatting & geometry helpers

export function formatRuntimeValue(v: ScriptValue | undefined): string {
  if (v === undefined) return 'OK';
  if (v === null) return 'null';
  if (typeof v === 'string') return v;
  if (typeof v === 'number' || typeof v === 'boolean') return String(v);
  return JSON.stringify(v);
}

function makeEllipseRing(x: number, y: number, w: number, h: number, steps = 48): Point[] {
  const cx = x + w / 2;
  const cy = y + h / 2;
  const rx = w / 2;
  const ry = h / 2;
  const ring: Point[] = [];
  for (let i = 0; i < steps; i++) {
    const a = (i / steps) * Math.PI * 2;
    ring.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)]);
  }
  return ring;
}

function makeRectRing(x: number, y: number, w: number, h: number): Point[] {
  return [
    [x, y],
    [x + w, y],
    [x + w, y + h],
    [x, y + h],
  ];
}

function resolveChannel(channels: ChannelState[], ref: string | number): ChannelState {
  if (typeof ref === 'number') {
    const ch = channels.find((c) => c.index === ref);
    if (!ch) {
      throw new Error(`Channel index ${ref} is out of range (slide has ${channels.length} channels).`);
    }
    return ch;
  }
  const lower = ref.trim().toLowerCase();
  const exact = channels.find((c) => c.name.trim().toLowerCase() === lower);
  if (exact) return exact;
  const names = channels.map((c) => `${c.index}:${c.name}`).join(', ');
  throw new Error(`Channel "${ref}" not found. Available: ${names || 'none'}.`);
}

function resolveAnnotation(annotations: Annotation[], ref: string | number): Annotation {
  if (typeof ref === 'number') {
    if (!Number.isInteger(ref) || ref < 0 || ref >= annotations.length) {
      throw new Error(`Annotation index ${ref} is out of range (${annotations.length} annotations on slide).`);
    }
    return annotations[ref];
  }
  const byId = annotations.find((a) => annKey(a.id) === ref);
  if (byId) return byId;
  const lower = ref.trim().toLowerCase();
  const byName = annotations.find((a) => (a.name ?? '').trim().toLowerCase() === lower);
  if (byName) return byName;
  throw new Error(`Annotation "${ref}" not found on the active slide.`);
}

function stripExt(name: string): string {
  const lower = name.toLowerCase();
  if (lower.endsWith('.ome.tif')) return name.slice(0, -8);
  if (lower.endsWith('.ome.tiff')) return name.slice(0, -9);
  const dot = name.lastIndexOf('.');
  return dot > 0 ? name.slice(0, dot) : name;
}

// ------------------------------------------------------------------ script execution

export interface ExecuteScriptOptions {
  adapter?: ExecutionAdapter;
  signal?: AbortSignal;
  /** Persistent variable map for interactive Script Interpreter sessions. */
  variables?: Record<string, ScriptValue>;
  /** Pause command history recording while executing (e.g. during workflow replay). */
  pauseRecording?: boolean;
  onLog?: (level: 'info' | 'ok' | 'warn' | 'error' | 'result', text: string, line?: number) => void;
}

export async function executeScript(source: string, options: ExecuteScriptOptions = {}): Promise<RunResult> {
  const adapter = options.adapter ?? createLiveAdapter();
  const log = options.onLog ?? (() => undefined);
  const initialCtx = adapter.getContext();

  const validation = validateScript(source, {
    hasProject: initialCtx.hasProject,
    hasSlide: initialCtx.hasSlide,
    slideLoading: initialCtx.slideLoading,
    initialVars: options.variables,
  });

  if (!validation.ok) {
    return {
      ok: false,
      executedCount: 0,
      diagnostics: validation.diagnostics,
      needsClassic: validation.needsClassic,
    };
  }

  const runBody = async (): Promise<RunResult> => {
    const env = new Map<string, ScriptValue>(Object.entries(options.variables ?? {}));
    let expectedProjectRev = initialCtx.projectRev;
    let expectedSlideIndex = initialCtx.slideIndex;
    let executedCount = 0;
    let lastValue: ScriptValue | undefined;

    const assertContextUnchanged = (): RuntimeContextSnapshot => {
      if (options.signal?.aborted) {
        throw new AbortError();
      }
      const cur = adapter.getContext();
      if (cur.projectRev !== expectedProjectRev) {
        throw new Error('Project changed during script execution; stopped to protect slide data.');
      }
      if (expectedSlideIndex >= 0 && cur.slideIndex !== expectedSlideIndex) {
        throw new Error(
          `Active slide changed during script execution (expected slide #${expectedSlideIndex}, active #${cur.slideIndex}); stopped to avoid mutating the wrong slide.`,
        );
      }
      return cur;
    };

    const evalExpr = async (expr: ExprNode): Promise<ScriptValue> => {
      switch (expr.kind) {
        case 'literal':
          return expr.value;
        case 'ident': {
          if (!env.has(expr.name)) {
            throw new Error(`Undefined variable "${expr.name}".`);
          }
          return env.get(expr.name)!;
        }
        case 'array': {
          const out: ScriptValue[] = [];
          for (const el of expr.elements) out.push(await evalExpr(el));
          return out;
        }
        case 'map': {
          const out: { [k: string]: ScriptValue } = {};
          for (const e of expr.entries) out[e.key] = await evalExpr(e.value);
          return out;
        }
        case 'unary': {
          const v = await evalExpr(expr.operand);
          if (expr.op === '!') {
            if (typeof v !== 'boolean') throw new Error('Unary "!" requires a boolean operand.');
            return !v;
          }
          if (typeof v !== 'number') throw new Error(`Unary "${expr.op}" requires a numeric operand.`);
          return expr.op === '-' ? -v : +v;
        }
        case 'binary': {
          const l = await evalExpr(expr.left);
          const r = await evalExpr(expr.right);
          if (expr.op === '+') {
            if (typeof l === 'string' || typeof r === 'string') {
              return `${formatRuntimeValue(l)}${formatRuntimeValue(r)}`;
            }
            if (typeof l === 'number' && typeof r === 'number') return l + r;
            throw new Error('"+" requires two numbers or string concatenation.');
          }
          if (typeof l !== 'number' || typeof r !== 'number') {
            throw new Error(`Operator "${expr.op}" requires numeric operands.`);
          }
          if (expr.op === '/' && r === 0) throw new Error('Division by zero.');
          const res = expr.op === '-' ? l - r : expr.op === '*' ? l * r : l / r;
          if (!Number.isFinite(res)) throw new Error('Numeric overflow in expression.');
          return res;
        }
        case 'call':
          return (await execCall(expr)) ?? null;
      }
    };

    const execCall = async (call: Extract<ExprNode, { kind: 'call' }>): Promise<ScriptValue | undefined> => {
      const cur = assertContextUnchanged();
      const spec = COMMAND_REGISTRY.get(call.name);
      if (!spec) throw new Error(`Unknown command "${call.name}()".`);

      const positional: ScriptValue[] = [];
      const named: Record<string, ScriptValue> = {};
      for (const arg of call.args) {
        const val = await evalExpr(arg.value);
        if (arg.name !== undefined) named[arg.name] = val;
        else positional.push(val);
      }

      // Runtime argument validation for dynamically evaluated values (e.g. from variables/queries)
      const knownPos = positional.map(() => true);
      const knownNamed: Record<string, boolean> = {};
      for (const k of Object.keys(named)) knownNamed[k] = true;
      const argErr = spec.validateArgs(positional, named, knownPos, knownNamed);
      if (argErr) {
        const msg = typeof argErr === 'string' ? argErr : argErr.error;
        throw new Error(`${call.name}(): ${msg}`);
      }

      if (spec.requiresProject && !cur.hasProject) {
        throw new Error(`${call.name}() requires an open project.`);
      }
      if (spec.requiresSlide && (!cur.hasSlide || !cur.info)) {
        throw new Error(`${call.name}() requires an open slide.`);
      }

      const line = call.span.start.line;
      switch (call.name) {
        case 'print':
        case 'println': {
          const text = positional.length > 0 ? formatRuntimeValue(positional[0]) : '';
          log('info', text, line);
          return undefined;
        }
        case 'getCurrentImageName':
          return cur.info!.name;
        case 'getCurrentImageNameWithoutExtension':
          return stripExt(cur.info!.name);
        case 'getCurrentSlideIndex':
          return cur.slideIndex;
        case 'getProjectName':
          return cur.projectName ?? '';
        case 'getProjectSlideCount':
          return cur.projectEntries.length;
        case 'getAnnotationCount':
          return cur.annotations.length;
        case 'getDetectionCount':
          return cur.info!.object_counts.detections + cur.info!.object_counts.cells;
        case 'getChannelNames':
          return cur.channels.map((c) => c.name);
        case 'getClassCounts': {
          const out: Record<string, number> = {};
          for (const c of cur.classCounts) out[c.name] = c.count;
          return out;
        }

        // Analysis
        case 'runPlugin': {
          const pluginName = String(positional[0]).trim();
          if (pluginName !== WATERSHED_PLUGIN) {
            throw new Error(`Unsupported plugin "${pluginName}".`);
          }
          let rawObj: Record<string, unknown> = {};
          if (positional.length === 2) {
            const second = positional[1];
            rawObj = typeof second === 'string' ? (JSON.parse(second) as Record<string, unknown>) : (second as Record<string, unknown>);
          }
          const parsed = parseCellDetectOptions(rawObj);
          if (!parsed.ok) throw new Error(parsed.error);
          const params = { ...parsed.value.params };
          if (parsed.value.channelName) {
            params.channel = resolveChannel(cur.channels, parsed.value.channelName).index;
          } else {
            resolveChannel(cur.channels, params.channel);
          }
          const res = await adapter.detectCells(params);
          if (!res.ok || !res.value) throw new Error(res.error ?? 'Cell detection failed.');
          log('ok', `Detected ${res.value.detected_count.toLocaleString()} cells (${res.value.elapsed_ms} ms)`, line);
          return res.value.detected_count;
        }
        case 'detectCells': {
          const rawObj = positional.length === 1 ? (positional[0] as Record<string, unknown>) : (named as Record<string, unknown>);
          const parsed = parseCellDetectOptions(rawObj);
          if (!parsed.ok) throw new Error(parsed.error);
          const params = { ...parsed.value.params };
          if (parsed.value.channelName) {
            params.channel = resolveChannel(cur.channels, parsed.value.channelName).index;
          } else {
            resolveChannel(cur.channels, params.channel);
          }
          const res = await adapter.detectCells(params);
          if (!res.ok || !res.value) throw new Error(res.error ?? 'Cell detection failed.');
          log('ok', `Detected ${res.value.detected_count.toLocaleString()} cells (${res.value.elapsed_ms} ms)`, line);
          return res.value.detected_count;
        }
        case 'detectTissue': {
          const info = cur.info!;
          const chRef = (positional.length > 0 ? positional[0] : (named.channel ?? 0)) as string | number;
          const ch = resolveChannel(cur.channels, chRef);
          const threshold = Number(positional.length > 0 ? positional[1] : named.threshold);
          let minAreaPx: number;
          if (positional.length >= 3) {
            minAreaPx = Math.round(Number(positional[2]));
          } else if (named.minAreaUm2 !== undefined) {
            const pw = info.pixel_width_um;
            const ph = info.pixel_height_um;
            if (!pw || !ph) {
              throw new Error('minAreaUm2 requires calibrated pixel size (µm/px); use minAreaPx on uncalibrated slides.');
            }
            minAreaPx = Math.round(Number(named.minAreaUm2) / (pw * ph));
          } else {
            const rawArea = named.minAreaPx ?? named.min_area_px ?? 10000;
            minAreaPx = Math.round(Number(rawArea));
          }
          const className = String(
            positional.length >= 4
              ? positional[3]
              : (named.className ?? named.class_name ?? 'Tissue'),
          ).trim();
          const res = await adapter.detectTissue({
            channel: ch.index,
            threshold,
            min_area_px: minAreaPx,
            class_name: className,
          });
          if (!res.ok) throw new Error(res.error ?? 'Tissue detection failed.');
          const polyCount = res.value?.polygons_count ?? res.value?.annotation?.rings.length ?? 1;
          log('ok', `Detected tissue on ${ch.name} (${polyCount} ${polyCount === 1 ? 'polygon' : 'polygons'})`, line);
          return true;
        }
        case 'runObjectClassifier': {
          let totalClassified = 0;
          for (const rawName of positional) {
            const name = String(rawName).trim();
            const res = await adapter.runClassifier(name);
            if (!res.ok || !res.value) throw new Error(res.error ?? `Classifier "${name}" failed.`);
            totalClassified = res.value.classified_count;
            log('ok', `Classified ${res.value.classified_count.toLocaleString()} objects with "${name}"`, line);
          }
          return totalClassified;
        }

        // Annotations
        case 'createFullImageAnnotation': {
          const info = cur.info!;
          const setSelected = positional.length === 1 ? Boolean(positional[0]) : false;
          const res = await adapter.mutateAnnotations({
            action: 'add',
            roi_type: 'rectangle',
            rings: [makeRectRing(0, 0, info.width, info.height)],
            class_name: null,
            name: 'Full image',
            z: cur.z,
            t: cur.t,
          });
          if (!res.ok) throw new Error(res.error ?? 'Failed to create full image annotation.');
          const id = res.value?.annotation ? annKey(res.value.annotation.id) : '';
          if (setSelected && id) adapter.setSelectedAnnotation(id);
          log('ok', `Created full image annotation (${info.width}×${info.height} px)`, line);
          return id;
        }
        case 'createRectangleAnnotation':
        case 'createEllipseAnnotation': {
          const isEllipse = call.name === 'createEllipseAnnotation';
          const hasPos = positional.length > 0;
          const x = Number(hasPos ? positional[0] : named.x);
          const y = Number(hasPos ? positional[1] : named.y);
          const w = Number(hasPos ? positional[2] : named.width);
          const h = Number(hasPos ? positional[3] : named.height);
          const className = (hasPos ? positional[4] : named.className) ?? null;
          const name = (hasPos ? positional[5] : named.name) ?? null;
          const ring = isEllipse ? makeEllipseRing(x, y, w, h) : makeRectRing(x, y, w, h);
          const res = await adapter.mutateAnnotations({
            action: 'add',
            roi_type: isEllipse ? 'ellipse' : 'rectangle',
            rings: [ring],
            class_name: className === null ? null : String(className),
            name: name === null ? null : String(name),
            z: cur.z,
            t: cur.t,
          });
          if (!res.ok) throw new Error(res.error ?? 'Failed to create annotation.');
          const id = res.value?.annotation ? annKey(res.value.annotation.id) : '';
          log('ok', `Created ${isEllipse ? 'ellipse' : 'rectangle'} annotation (${w}×${h} px)`, line);
          return id;
        }
        case 'createPolygonAnnotation': {
          const hasPos = positional.length > 0;
          const pts = (hasPos ? positional[0] : named.points) as Point[];
          const className = (hasPos ? positional[1] : named.className) ?? null;
          const name = (hasPos ? positional[2] : named.name) ?? null;
          const res = await adapter.mutateAnnotations({
            action: 'add',
            roi_type: 'polygon',
            rings: [pts.map(([px, py]) => [Number(px), Number(py)] as Point)],
            class_name: className === null ? null : String(className),
            name: name === null ? null : String(name),
            z: cur.z,
            t: cur.t,
          });
          if (!res.ok) throw new Error(res.error ?? 'Failed to create polygon annotation.');
          const id = res.value?.annotation ? annKey(res.value.annotation.id) : '';
          log('ok', `Created polygon annotation (${pts.length} vertices)`, line);
          return id;
        }
        case 'selectAnnotation': {
          const target = resolveAnnotation(cur.annotations, positional[0] as string | number);
          const id = annKey(target.id);
          adapter.setSelectedAnnotation(id);
          log('ok', `Selected annotation "${target.name || id}"`, line);
          return id;
        }
        case 'selectAnnotations': {
          if (cur.annotations.length === 0) {
            adapter.setSelectedAnnotation(null);
            log('warn', 'No annotations on active slide', line);
            return 0;
          }
          const ids = cur.annotations.map((a) => annKey(a.id));
          if (adapter.setSelectedIds) adapter.setSelectedIds(ids);
          else adapter.setSelectedAnnotation(ids[0]);
          log('ok', `Selected ${ids.length} annotation(s)`, line);
          return cur.annotations.length;
        }
        case 'selectAnnotationsByClass': {
          const cls = String(positional[0]).trim();
          const matches = cur.annotations.filter((a) => (a.class_name ?? '').toLowerCase() === cls.toLowerCase());
          if (matches.length === 0) {
            throw new Error(`No annotation with classification "${cls}" found on the active slide.`);
          }
          if (adapter.setSelectedIds) adapter.setSelectedIds(matches.map((a) => annKey(a.id)));
          else adapter.setSelectedAnnotation(annKey(matches[0].id));
          log('ok', `Selected ${matches.length} matching "${cls}"`, line);
          return matches.length;
        }
        case 'resetSelection': {
          adapter.setSelectedAnnotation(null);
          return undefined;
        }
        case 'setSelectedAnnotationClass': {
          if (!cur.selectedAnnotation) {
            throw new Error('No annotation is currently selected.');
          }
          const ids = adapter.getSelectedIds?.() ?? [cur.selectedAnnotation];
          const cls = positional[0] === null ? null : String(positional[0]);
          const targets = ids.map((id) => resolveAnnotation(cur.annotations, id));
          for (const target of targets) {
            assertContextUnchanged();
            const res = await adapter.mutateAnnotations({ action: 'update', id: target.id, class_name: cls });
            if (!res.ok) throw new Error(res.error ?? 'Failed to update annotation class.');
          }
          log('ok', `Set class of ${targets.length} annotation(s) to ${cls ?? 'None'}`, line);
          return undefined;
        }
        case 'setAnnotationClass': {
          const target = resolveAnnotation(cur.annotations, positional[0] as string | number);
          const cls = positional[1] === null ? null : String(positional[1]);
          const res = await adapter.mutateAnnotations({ action: 'update', id: target.id, class_name: cls });
          if (!res.ok) throw new Error(res.error ?? 'Failed to update annotation class.');
          log('ok', `Set class of "${target.name || annKey(target.id)}" to ${cls ?? 'None'}`, line);
          return undefined;
        }
        case 'setAnnotationName': {
          const target = resolveAnnotation(cur.annotations, positional[0] as string | number);
          const newName = positional[1] === null ? null : String(positional[1]);
          const res = await adapter.mutateAnnotations({ action: 'update', id: target.id, name: newName });
          if (!res.ok) throw new Error(res.error ?? 'Failed to rename annotation.');
          log('ok', `Renamed annotation ${annKey(target.id)} to "${newName ?? ''}"`, line);
          return undefined;
        }
        case 'setAnnotationLocked': {
          const target = resolveAnnotation(cur.annotations, positional[0] as string | number);
          const locked = Boolean(positional[1]);
          const res = await adapter.mutateAnnotations({ action: 'update', id: target.id, locked });
          if (!res.ok) throw new Error(res.error ?? 'Failed to update annotation lock state.');
          log('ok', `${locked ? 'Locked' : 'Unlocked'} annotation "${target.name || annKey(target.id)}"`, line);
          return undefined;
        }
        case 'lockAllAnnotations':
        case 'unlockAllAnnotations': {
          const locked = call.name === 'lockAllAnnotations';
          let changed = 0;
          for (const ann of cur.annotations) {
            if (ann.locked === locked) continue;
            assertContextUnchanged();
            const res = await adapter.mutateAnnotations({ action: 'update', id: ann.id, locked });
            if (!res.ok) throw new Error(res.error ?? 'Failed to update annotation lock state.');
            changed++;
          }
          log('ok', `${locked ? 'Locked' : 'Unlocked'} ${changed} ${changed === 1 ? 'annotation' : 'annotations'}`, line);
          return changed;
        }
        case 'deleteAnnotation': {
          const target = resolveAnnotation(cur.annotations, positional[0] as string | number);
          if (target.locked) {
            throw new Error(`Annotation "${target.name || annKey(target.id)}" is locked; unlock it before deleting.`);
          }
          const res = await adapter.mutateAnnotations({ action: 'delete', id: target.id });
          if (!res.ok) throw new Error(res.error ?? 'Failed to delete annotation.');
          log('ok', `Deleted annotation "${target.name || annKey(target.id)}"`, line);
          return undefined;
        }
        case 'clearAnnotations': {
          const unlocked = cur.annotations.filter((a) => !a.locked);
          const lockedCount = cur.annotations.length - unlocked.length;
          let removed = 0;
          for (const ann of unlocked) {
            assertContextUnchanged();
            const res = await adapter.mutateAnnotations({ action: 'delete', id: ann.id });
            if (!res.ok) throw new Error(res.error ?? 'Failed to delete annotation.');
            removed++;
          }
          const suffix = lockedCount > 0 ? ` (${lockedCount} locked preserved)` : '';
          log('ok', `Cleared ${removed} ${removed === 1 ? 'annotation' : 'annotations'}${suffix}`, line);
          return removed;
        }

        // Display & channels
        case 'setChannelDisplayRange': {
          const ch = resolveChannel(cur.channels, positional[0] as string | number);
          const min = Number(positional[1]);
          const max = Number(positional[2]);
          const res = await adapter.applyChannels((list) =>
            list.map((c) => (c.index === ch.index ? { ...c, min, max } : c)),
          );
          if (!res.ok) throw new Error(res.error ?? 'Failed to update channel display range.');
          log('ok', `Set ${ch.name} display range to [${min}, ${max}]`, line);
          return undefined;
        }
        case 'setChannelVisible': {
          const ch = resolveChannel(cur.channels, positional[0] as string | number);
          const visible = Boolean(positional[1]);
          const res = await adapter.applyChannels((list) =>
            list.map((c) => (c.index === ch.index ? { ...c, visible } : c)),
          );
          if (!res.ok) throw new Error(res.error ?? 'Failed to update channel visibility.');
          log('ok', `${visible ? 'Shown' : 'Hidden'} channel ${ch.name}`, line);
          return undefined;
        }
        case 'setChannelColor': {
          const ch = resolveChannel(cur.channels, positional[0] as string | number);
          const color = String(positional[1]).trim().toLowerCase();
          const res = await adapter.applyChannels((list) =>
            list.map((c) => (c.index === ch.index ? { ...c, color } : c)),
          );
          if (!res.ok) throw new Error(res.error ?? 'Failed to update channel color.');
          log('ok', `Set ${ch.name} color to ${color}`, line);
          return undefined;
        }
        case 'autoContrast': {
          const ensured = await adapter.ensureHistograms();
          if (!ensured.ok) throw new Error(ensured.error ?? 'Histograms unavailable for auto contrast.');
          const latest = assertContextUnchanged();
          const hists = latest.histograms;
          if (!hists) throw new Error('Histograms unavailable for auto contrast.');
          const res = await adapter.applyChannels((list) =>
            list.map((c) => {
              const h = hists.find((x) => x.index === c.index);
              if (!h) return c;
              const max = h.p999 > h.p01 ? h.p999 : h.max;
              return { ...c, min: h.p01, max };
            }),
          );
          if (!res.ok) throw new Error(res.error ?? 'Failed to apply auto contrast.');
          log('ok', 'Applied auto contrast', line);
          return undefined;
        }
        case 'resetDisplay': {
          const defaults = cur.defaultChannels.map((c) => ({ ...c }));
          const res = await adapter.applyChannels(() => defaults, {
            gamma: 1,
            invert: false,
            grayscale: false,
          });
          if (!res.ok) throw new Error(res.error ?? 'Failed to reset display.');
          log('ok', 'Reset channel display settings', line);
          return undefined;
        }
        case 'setGamma': {
          const gamma = Number(positional[0]);
          adapter.setDisplayFlags({ gamma });
          log('ok', `Set gamma to ${gamma}`, line);
          return undefined;
        }
        case 'setGrayscale': {
          adapter.setDisplayFlags({ grayscale: Boolean(positional[0]) });
          return undefined;
        }
        case 'setInvertBackground': {
          adapter.setDisplayFlags({ invert: Boolean(positional[0]) });
          return undefined;
        }

        // Viewer & navigation
        case 'setOverlay': {
          const key = String(positional[0]) as keyof OverlayToggles;
          adapter.setOverlay(key, Boolean(positional[1]));
          return undefined;
        }
        case 'setOverlayOpacity': {
          adapter.setOverlayOpacity(Number(positional[0]));
          return undefined;
        }
        case 'setPlane': {
          const info = cur.info!;
          const z = Number(positional[0]);
          const t = Number(positional[1]);
          if (z >= info.n_z) throw new Error(`Z-slice ${z} is out of range (0..${info.n_z - 1}).`);
          if (t >= info.n_t) throw new Error(`Timepoint ${t} is out of range (0..${info.n_t - 1}).`);
          const res = await adapter.setPlane(z, t);
          if (!res.ok) throw new Error(res.error ?? 'Failed to set plane.');
          log('ok', `Set plane Z=${z}, T=${t}`, line);
          return undefined;
        }
        case 'zoomToFit':
          adapter.zoomToFit();
          return undefined;
        case 'zoomOneToOne':
          adapter.zoomOneToOne();
          return undefined;
        case 'setMagnification': {
          const mag = Number(positional[0]);
          const full = cur.info!.magnification ?? 1;
          adapter.setDownsample(full / mag);
          return undefined;
        }
        case 'setDownsample':
          adapter.setDownsample(Number(positional[0]));
          return undefined;
        case 'centerOn':
          adapter.centerOn(Number(positional[0]), Number(positional[1]));
          return undefined;
        case 'selectSlide': {
          const ref = positional[0] as string | number;
          let targetEntry: { index: number; name: string } | undefined;
          if (typeof ref === 'number') {
            if (!Number.isInteger(ref) || ref < 0) throw new Error('Slide index must be a non-negative integer.');
            targetEntry = cur.projectEntries.find((e) => e.index === ref);
          } else {
            const lower = ref.trim().toLowerCase();
            targetEntry = cur.projectEntries.find((e) => e.name.trim().toLowerCase() === lower);
          }
          if (!targetEntry) {
            throw new Error(`Slide "${String(ref)}" not found in the active project.`);
          }
          const res = await adapter.selectSlide(targetEntry.index);
          if (!res.ok || !res.value) throw new Error(res.error ?? `Failed to open slide "${targetEntry.name}".`);
          expectedSlideIndex = targetEntry.index;
          expectedProjectRev = adapter.getContext().projectRev;
          await adapter.syncSlideData();
          log('ok', `Selected slide #${targetEntry.index}: ${res.value.name}`, line);
          return res.value.name;
        }
        case 'showAnnotationMeasurements':
          adapter.showMeasurements('annotations');
          return undefined;
        case 'showDetectionMeasurements':
          adapter.showMeasurements('cells');
          return undefined;

        // Explicit save
        case 'saveImageData':
        case 'saveSlide': {
          const res = await adapter.saveSlide();
          if (!res.ok) throw new Error(res.error ?? 'Failed to save slide data.');
          log('ok', `Saved slide data`, line);
          return undefined;
        }
      }
      throw new Error(`Unhandled command "${call.name}".`);
    };

    try {
      for (const stmt of validation.ast.statements) {
        assertContextUnchanged();
        if (stmt.kind === 'def') {
          const val = await evalExpr(stmt.value);
          env.set(stmt.name, val);
          if (options.variables) options.variables[stmt.name] = val;
          lastValue = val;
          executedCount++;
        } else {
          lastValue = await execCall(stmt.call);
          executedCount++;
        }
      }
      return {
        ok: true,
        executedCount,
        lastValue,
        diagnostics: [],
      };
    } catch (e) {
      if (e instanceof AbortError) {
        return {
          ok: false,
          executedCount,
          aborted: true,
          diagnostics: [
            {
              severity: 'warning',
              line: 0,
              col: 0,
              code: 'RUNTIME_ERROR',
              message: 'Execution stopped by user.',
            },
          ],
        };
      }
      const message = e instanceof Error ? e.message : String(e);
      const diag: ScriptDiagnostic = {
        severity: 'error',
        line: validation.ast.statements[Math.min(executedCount, validation.ast.statements.length - 1)]?.span.start.line ?? 1,
        col: 1,
        code: 'RUNTIME_ERROR',
        message,
      };
      return {
        ok: false,
        executedCount,
        diagnostics: [diag],
      };
    }
  };

  return options.pauseRecording ? withRecordingPaused(runBody) : runBody();
}

class AbortError extends Error {
  constructor() {
    super('Aborted');
  }
}

export interface ExecuteWorkflowOptions {
  adapter?: ExecutionAdapter;
  signal?: AbortSignal;
  onStepChange?: (index: number, status: 'running' | 'ok' | 'error', detail?: string) => void;
  onLog?: (level: 'info' | 'ok' | 'warn' | 'error' | 'result', text: string, line?: number) => void;
}

export async function executeWorkflow(
  steps: WorkflowStep[],
  options: ExecuteWorkflowOptions = {},
): Promise<RunResult> {
  const adapter = options.adapter ?? createLiveAdapter();
  if (steps.length === 0) {
    return {
      ok: false,
      executedCount: 0,
      diagnostics: [
        { severity: 'error', line: 1, col: 1, code: 'INVALID_ARGS', message: 'Workflow has no steps to run.' },
      ],
    };
  }

  // Validate ALL steps together before executing any mutation
  const combinedSource = steps.map((s) => s.command.trim()).join('\n');
  const ctx = adapter.getContext();
  const validation = validateScript(combinedSource, {
    hasProject: ctx.hasProject,
    hasSlide: ctx.hasSlide,
    slideLoading: ctx.slideLoading,
  });
  if (!validation.ok) {
    return {
      ok: false,
      executedCount: 0,
      diagnostics: validation.diagnostics,
      needsClassic: validation.needsClassic,
    };
  }

  // Execute step-by-step with recording paused so replay does not duplicate command history
  return withRecordingPaused(async () => {
    let executedCount = 0;
    const expectedProjectRev = ctx.projectRev;
    let expectedSlideIndex = ctx.slideIndex;
    const sharedVars: Record<string, ScriptValue> = {};

    for (let i = 0; i < steps.length; i++) {
      if (options.signal?.aborted) {
        return {
          ok: false,
          executedCount,
          aborted: true,
          diagnostics: [{ severity: 'warning', line: i + 1, col: 1, code: 'RUNTIME_ERROR', message: 'Workflow stopped by user.' }],
        };
      }
      const cur = adapter.getContext();
      if (cur.projectRev !== expectedProjectRev || (expectedSlideIndex >= 0 && cur.slideIndex !== expectedSlideIndex)) {
        const msg = 'Active slide or project changed during workflow replay; stopped.';
        options.onStepChange?.(i, 'error', msg);
        return {
          ok: false,
          executedCount,
          diagnostics: [{ severity: 'error', line: i + 1, col: 1, code: 'RUNTIME_ERROR', message: msg }],
        };
      }

      options.onStepChange?.(i, 'running');
      const res = await executeScript(steps[i].command, {
        adapter,
        signal: options.signal,
        variables: sharedVars,
        pauseRecording: true,
        onLog: options.onLog,
      });
      if (!res.ok) {
        const errMsg = res.diagnostics[0]?.message ?? 'Step failed.';
        options.onStepChange?.(i, 'error', errMsg);
        return {
          ok: false,
          executedCount,
          aborted: res.aborted,
          diagnostics: res.diagnostics.map((d) => ({ ...d, line: i + 1 })),
          needsClassic: res.needsClassic,
        };
      }
      expectedSlideIndex = adapter.getContext().slideIndex;
      executedCount++;
      options.onStepChange?.(i, 'ok');
    }

    return { ok: true, executedCount, diagnostics: [] };
  });
}
