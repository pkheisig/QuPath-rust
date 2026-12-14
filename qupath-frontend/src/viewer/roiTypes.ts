import type { Annotation, AnnotationId } from '../api/types';
import type { Tool } from '../state/store';

export type RoiKind = 'polygon' | 'rectangle' | 'ellipse' | 'line' | 'polyline' | 'points' | 'brush';

const KNOWN_ROI_TYPES = new Set<string>(['polygon', 'rectangle', 'ellipse', 'line', 'polyline', 'points', 'brush']);

/**
 * Client-side ROI-type hints keyed by annotation ID.
 * Preserves non-area ROI semantics (`line`, `polyline`, `points`) when the backend wire payload
 * omits `roi_type`, preventing non-area ROIs from turning into closed filled polygons.
 */
const roiTypeHints = new Map<string, RoiKind>();

export function rememberRoiType(id: AnnotationId, kind: RoiKind): void {
  roiTypeHints.set(String(id), kind);
}

export function forgetRoiType(id: AnnotationId): void {
  roiTypeHints.delete(String(id));
}

export function clearRoiTypeHints(): void {
  roiTypeHints.clear();
}

export function normalizeRoiKind(raw: string | undefined | null): RoiKind | null {
  if (!raw) return null;
  const lower = raw.trim().toLowerCase();
  if (lower === 'point' || lower === 'multipoint') return 'points';
  if (lower === 'linestring') return 'polyline';
  if (KNOWN_ROI_TYPES.has(lower)) return lower as RoiKind;
  return null;
}

export function resolveRoiType(a: Pick<Annotation, 'id' | 'rings' | 'roi_type'>): RoiKind {
  const explicit = normalizeRoiKind(a.roi_type);
  if (explicit) return explicit;
  const hint = roiTypeHints.get(String(a.id));
  if (hint) return hint;
  if (a.rings.length > 0 && a.rings.every((r) => r.length === 1)) return 'points';
  if (a.rings.length === 1 && a.rings[0].length === 2) return 'line';
  return 'polygon';
}

// Rectangles and ellipses store bounds, not editable vertex sequences.
export function canSimplifyRoi(kind: RoiKind): boolean {
  return kind === 'polygon' || kind === 'brush' || kind === 'polyline';
}

export function isPointRoi(kind: RoiKind | string | undefined): boolean {
  const k = normalizeRoiKind(kind);
  return k === 'points';
}

export function isOpenRoi(kind: RoiKind | string | undefined): boolean {
  const k = normalizeRoiKind(kind);
  return k === 'line' || k === 'polyline';
}

export function isNonAreaRoi(kind: RoiKind | string | undefined): boolean {
  const k = normalizeRoiKind(kind);
  return k === 'line' || k === 'polyline' || k === 'points';
}

export function isAreaRoi(kind: RoiKind | string | undefined): boolean {
  return !isNonAreaRoi(kind);
}

export function roiTypeLabel(kind: RoiKind): string {
  switch (kind) {
    case 'polygon':
      return 'Polygon';
    case 'rectangle':
      return 'Rectangle';
    case 'ellipse':
      return 'Ellipse';
    case 'line':
      return 'Line';
    case 'polyline':
      return 'Polyline';
    case 'points':
      return 'Points';
    case 'brush':
      return 'Brush';
  }
}

/**
 * Resolve the effective viewer tool directly from store state.
 * Unlike `store.activeTool` (which currently maps `polyline` and `wand` to `move`),
 * this keeps every toolbar tool active and tracks selection mode separately.
 */
export function resolveViewerTool(s: { tool: Tool; selectionMode: boolean }): Tool {
  return s.tool;
}

export function isSelectionDrawing(s: { tool: Tool; selectionMode: boolean }): boolean {
  return s.selectionMode && s.tool !== 'move' && s.tool !== 'select';
}
