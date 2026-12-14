import type { Annotation, AnnotationAction, AnnotationChange, AnnotationId, Point } from '../api/types';
import { runMutateAnnotations } from '../state/actions';
import { getState, toast } from '../state/store';
import type { RoiKind } from '../viewer/roiTypes';

export function argbFromHex(hex: string): number {
  const clean = hex.trim().replace('#', '').slice(0, 6);
  const parsed = Number.parseInt(clean, 16);
  if (!Number.isFinite(parsed)) return 0xffffd700 | 0;
  return (0xff000000 | parsed) | 0;
}

async function mutate(body: AnnotationAction): Promise<AnnotationChange | null> {
  const result = await runMutateAnnotations(body);
  if (!result.ok) {
    toast(result.error ?? 'Annotation update failed', 'error');
    return null;
  }
  return result.value ?? null;
}

export interface AddAnnotationParams {
  roi_type: RoiKind;
  rings: Point[][];
  class_name: string | null;
  name?: string | null;
  color?: string | null;
  locked?: boolean;
  z: number;
  t: number;
  brush_path?: Point[];
  brush_radius_px?: number;
}

/**
 * Add an annotation while preserving its true `roi_type` and plane (`z`, `t`).
 * Never converts non-area ROIs (`line`, `polyline`, `points`) into filled polygons.
 */
export async function addAnnotation(params: AddAnnotationParams): Promise<Annotation | null> {
  const { color, ...fields } = params;
  const response = await mutate({ action: 'add', ...fields, color: color ? argbFromHex(color) : undefined });
  return response?.annotation ?? null;
}

export async function addInverse(target: Annotation): Promise<Annotation | null> {
  const response = await mutate({ action: 'inverse', id: String(target.id) });
  return response?.annotation ?? null;
}

export interface UpdateAnnotationPatch {
  name?: string | null;
  class_name?: string | null;
  color?: string | null;
  locked?: boolean;
  rings?: Point[][];
  roi_type?: RoiKind;
}

export async function updateAnnotation(id: AnnotationId, patch: UpdateAnnotationPatch): Promise<Annotation | null> {
  const { color, ...fields } = patch;
  const response = await mutate({ action: 'update', id, ...fields, color: color ? argbFromHex(color) : undefined });
  return response?.annotation ?? null;
}

export async function deleteAnnotations(ids: AnnotationId[]): Promise<number> {
  const start = getState();
  let deleted = 0;
  for (const id of ids) {
    const current = getState();
    if (current.slideIndex !== start.slideIndex || current.projectRev !== start.projectRev) break;
    if (!await mutate({ action: 'delete', id })) break;
    deleted++;
  }
  return deleted;
}

export async function subtractArtefact(
  rings: Point[][],
  opts?: { targetId?: string; roiType?: 'brush' | 'polygon'; brushPath?: Point[]; brushRadiusPx?: number },
): Promise<{ ok: boolean; updatedIds: string[] }> {
  const { z, t } = getState();
  const res = await mutate({
    action: 'subtract_artefact',
    roi_type: opts?.roiType ?? 'polygon',
    rings, z, t,
    target_id: opts?.targetId,
    brush_path: opts?.brushPath,
    brush_radius_px: opts?.brushRadiusPx,
  });
  return { ok: !!res, updatedIds: res?.updated_ids ?? [] };
}

// Send the complete geometry in one undoable edit. The server infers holes by containment.
export function updateRingsPreservingHoles(
  id: AnnotationId,
  rings: Point[][],
  roiType: RoiKind,
): Promise<Annotation | null> {
  return updateAnnotation(id, { rings, roi_type: roiType });
}
