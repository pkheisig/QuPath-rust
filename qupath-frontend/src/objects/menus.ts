import { saveCsv, saveText } from '../api/saveText';
import { useMemo } from 'react';
import type { Annotation, BBox } from '../api/types';
import type { MenuEntry } from '../components/Toolbar';
import { setTool, toggleSelectionMode, viewerCmd } from '../state/actions';
import { type Tool, annKey, getState, setState, toast, useStore } from '../state/store';
import { classifyRings } from '../viewer/geometry';
import { isAreaRoi, resolveRoiType } from '../viewer/roiTypes';
import { addAnnotation, deleteAnnotations, subtractArtefact, updateAnnotation } from './apiHelpers';
import { annotationsToGeoJson, parseGeoJsonAnnotations } from './geojson';
import {
  buildFullImageRect,
  convexHullRings,
  duplicateRings,
  fillHolesRings,
  mergePolygonsRings,
  splitMultipartRings,
} from './geometryOps';
import { clearSelection, setSelectedIds, useSelectedIds } from './selection';
import { openObjectWindow } from './windowState';

const TOOL_ITEMS: { id: Tool; label: string }[] = [
  { id: 'move', label: 'Move' },
  { id: 'rectangle', label: 'Rectangle' },
  { id: 'ellipse', label: 'Ellipse' },
  { id: 'line', label: 'Line' },
  { id: 'polygon', label: 'Polygon' },
  { id: 'polyline', label: 'Polyline' },
  { id: 'brush', label: 'Brush' },
  { id: 'wand', label: 'Wand' },
  { id: 'points', label: 'Points' },
];

export function useToolsMenu(): MenuEntry[] {
  const hasSlide = useStore((s) => !!s.info);
  const tool = useStore((s) => s.tool);
  const selectionMode = useStore((s) => s.selectionMode);
  const brushMode = useStore((s) => s.brushMode);
  const brushRadius = useStore((s) => s.brushRadius);

  return useMemo<MenuEntry[]>(
    () => [
      ...TOOL_ITEMS.map(({ id, label }) => ({
        label,
        checked: tool === id,
        disabled: !hasSlide,
        onClick: () => setTool(id),
      })),
      {},
      {
        label: 'Selection mode',
        checked: selectionMode,
        disabled: !hasSlide,
        onClick: toggleSelectionMode,
      },
      {},
      {
        label: 'Brush adds region',
        checked: brushMode === 'add',
        disabled: !hasSlide,
        onClick: () => setState({ brushMode: 'add' }),
      },
      {
        label: 'Brush subtracts from annotations',
        checked: brushMode === 'subtract_artefact',
        disabled: !hasSlide,
        onClick: () => setState({ brushMode: 'subtract_artefact' }),
      },
      {
        label: 'Increase brush size',
        disabled: !hasSlide || brushRadius >= 120,
        onClick: () => {
          const cur = getState().brushRadius;
          const next = Math.min(120, cur + Math.max(2, Math.round(cur * 0.25)));
          setState({ brushRadius: next });
        },
      },
      {
        label: 'Decrease brush size',
        disabled: !hasSlide || brushRadius <= 2,
        onClick: () => {
          const cur = getState().brushRadius;
          const next = Math.max(2, cur - Math.max(2, Math.round(cur * 0.2)));
          setState({ brushRadius: next });
        },
      },
      {
        label: 'Brush & wand options...',
        disabled: !hasSlide,
        onClick: () => openObjectWindow('toolOptions'),
      },
    ],
    [hasSlide, tool, selectionMode, brushMode, brushRadius],
  );
}

function safeFileStem(name: string): string {
  return name.replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9._-]+/g, '_') || 'slide';
}

function unionBBox(list: Annotation[]): BBox | null {
  if (list.length === 0) return null;
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const a of list) {
    if (a.bbox[0] < x0) x0 = a.bbox[0];
    if (a.bbox[1] < y0) y0 = a.bbox[1];
    if (a.bbox[2] > x1) x1 = a.bbox[2];
    if (a.bbox[3] > y1) y1 = a.bbox[3];
  }
  return Number.isFinite(x0) ? [x0, y0, x1, y1] : null;
}

async function runCreateFullImage(): Promise<void> {
  const s = getState();
  if (!s.info) return;
  const rings = buildFullImageRect(s.info.width, s.info.height);
  if (rings.length === 0) return;
  const created = await addAnnotation({
    roi_type: 'rectangle',
    rings,
    class_name: s.drawClass,
    name: 'Full image',
    z: s.z,
    t: s.t,
  });
  if (created) setSelectedIds([annKey(created.id)]);
}

async function runDuplicateSelected(selected: Annotation[]): Promise<void> {
  const s = getState();
  if (!s.info || selected.length === 0) return;
  const offsetPx = Math.max(8, Math.round(Math.min(s.info.width, s.info.height) * 0.01));
  const createdIds: string[] = [];
  for (const a of selected) {
    const kind = resolveRoiType(a);
    const copyName = a.name ? `${a.name} (copy)` : null;
    if (isAreaRoi(kind)) {
      const shiftedAll = duplicateRings(a.rings, offsetPx, s.info.width, s.info.height);
      const { exteriors, holes } = classifyRings(shiftedAll);
      if (exteriors.length === 0) continue;
      const created = await addAnnotation({
        roi_type: kind,
        rings: [...exteriors, ...holes],
        class_name: a.class_name,
        name: copyName,
        color: a.color,
        z: s.z,
        t: s.t,
      });
      if (created) {
        createdIds.push(annKey(created.id));
      }
    } else {
      const shifted = duplicateRings(a.rings, offsetPx, s.info.width, s.info.height);
      const created = await addAnnotation({
        roi_type: kind,
        rings: shifted,
        class_name: a.class_name,
        name: copyName,
        color: a.color,
        z: s.z,
        t: s.t,
      });
      if (created) createdIds.push(annKey(created.id));
    }
  }
  if (createdIds.length > 0) setSelectedIds(createdIds);
}

async function runConvexHull(targets: Annotation[]): Promise<void> {
  for (const a of targets) {
    const hull = convexHullRings(a.rings);
    if (hull.length > 0) {
      await updateAnnotation(a.id, { rings: hull, roi_type: 'polygon' });
    }
  }
}

async function runFillHoles(targets: Annotation[]): Promise<void> {
  let count = 0;
  for (const a of targets) {
    const filled = fillHolesRings(a.rings);
    if (filled.length > 0 && filled.length < a.rings.length) {
      await updateAnnotation(a.id, { rings: filled, roi_type: 'polygon' });
      count++;
    }
  }
  if (count === 0) toast('No holes to fill');
}

async function runSplitMultipart(targets: Annotation[]): Promise<void> {
  const s = getState();
  const createdIds: string[] = [];
  const toDelete: Annotation['id'][] = [];

  for (const a of targets) {
    const parts = splitMultipartRings(a.rings);
    if (parts.length < 2) continue;
    let allOk = true;
    for (let i = 0; i < parts.length; i++) {
      const part = parts[i];
      const created = await addAnnotation({
        roi_type: 'polygon',
        rings: [part.exterior, ...part.holes],
        class_name: a.class_name,
        name: a.name ? `${a.name} (${i + 1})` : null,
        color: a.color,
        z: s.z,
        t: s.t,
      });
      if (created) {
        createdIds.push(annKey(created.id));
      } else {
        allOk = false;
      }
    }
    if (allOk) toDelete.push(a.id);
  }
  if (toDelete.length > 0) await deleteAnnotations(toDelete);
  if (createdIds.length > 0) setSelectedIds(createdIds);
}

async function runMergeSelected(targets: Annotation[]): Promise<void> {
  const s = getState();
  if (!s.info || targets.length < 2) return;
  const merged = mergePolygonsRings(
    targets.map((a) => a.rings),
    s.info.width,
    s.info.height,
  );
  if (merged.exteriors.length === 0) {
    toast('Could not merge selection', 'error');
    return;
  }
  const first = targets[0];
  const created = await addAnnotation({
    roi_type: 'polygon',
    rings: [...merged.exteriors, ...merged.holes],
    class_name: first.class_name,
    name: first.name,
    color: first.color,
    z: s.z,
    t: s.t,
  });
  if (!created) return;
  await deleteAnnotations(targets.map((a) => a.id));
  setSelectedIds([annKey(created.id)]);
}

async function runSubtractSelected(targets: Annotation[]): Promise<void> {
  if (targets.length !== 2) return;
  const [base, cut] = targets;
  const res = await subtractArtefact(cut.rings, { targetId: String(base.id) });
  if (res.ok && res.updatedIds.length > 0) {
    setSelectedIds([annKey(base.id)]);
  } else if (res.ok) {
    toast('Selected annotations do not overlap');
  }
}

async function runMakeInverse(target: Annotation): Promise<void> {
  const s = getState();
  if (!s.info) return;
  const { exteriors } = classifyRings(target.rings);
  if (exteriors.length === 0) return;
  const full = buildFullImageRect(s.info.width, s.info.height);
  const created = await addAnnotation({
    roi_type: 'polygon',
    rings: full,
    class_name: target.class_name,
    name: target.name ? `${target.name} (inverse)` : 'Inverse',
    color: target.color,
    z: s.z,
    t: s.t,
  });
  if (!created) return;
  await subtractArtefact(exteriors, { targetId: String(created.id) });
  setSelectedIds([annKey(created.id)]);
}

function runImportGeoJson(): void {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = '.geojson,.json,application/geo+json,application/json';
  input.onchange = () => {
    const file = input.files?.[0];
    if (!file) return;
    void file.text().then(async (text) => {
      const s = getState();
      if (!s.info) return;
      try {
        const items = parseGeoJsonAnnotations(text, s.info.width, s.info.height);
        if (items.length === 0) {
          toast('No valid annotations in file', 'error');
          return;
        }
        const createdIds: string[] = [];
        for (const item of items) {
          const created = await addAnnotation({
            roi_type: item.roiType,
            rings: [...item.rings, ...item.holes],
            class_name: item.className,
            name: item.name,
            color: item.color,
            locked: item.locked,
            z: s.z,
            t: s.t,
          });
          if (created) {
            createdIds.push(annKey(created.id));
          }
        }
        if (createdIds.length > 0) {
          setSelectedIds(createdIds);
          toast(`Imported ${createdIds.length} ${createdIds.length === 1 ? 'annotation' : 'annotations'}`);
        }
      } catch (err) {
        toast(err instanceof Error ? err.message : 'Failed to parse GeoJSON', 'error');
      }
    });
  };
  input.click();
}

export function useObjectsMenu(): MenuEntry[] {
  const info = useStore((s) => s.info);
  const slideIndex = useStore((s) => s.slideIndex);
  const z = useStore((s) => s.z);
  const t = useStore((s) => s.t);
  const annotations = useStore((s) => s.annotations);
  const selectedAnnotation = useStore((s) => s.selectedAnnotation);
  const selectedIds = useSelectedIds();
  const hit = useStore((s) => s.hit);

  return useMemo<MenuEntry[]>(() => {
    const hasSlide = !!info;
    const idSet = new Set(selectedIds.length > 0 ? selectedIds : selectedAnnotation ? [selectedAnnotation] : []);
    const selected = annotations.filter((a) => idSet.has(annKey(a.id)));
    const unlockedAll = annotations.filter((a) => !a.locked);
    const lockedAll = annotations.filter((a) => a.locked);
    const unlockedSelected = selected.filter((a) => !a.locked);
    const selectedArea = selected.filter((a) => isAreaRoi(resolveRoiType(a)));
    const unlockedArea = unlockedSelected.filter((a) => isAreaRoi(resolveRoiType(a)));
    const simplifiable = unlockedSelected.filter((a) => {
      const k = resolveRoiType(a);
      return isAreaRoi(k) || k === 'polyline';
    });
    const anyHasHoles = unlockedArea.some((a) => a.rings.length > 1 && classifyRings(a.rings).holes.length > 0);
    const anyMultipart = unlockedArea.some((a) => a.rings.length > 1 && classifyRings(a.rings).exteriors.length > 1);
    const allSelectedLocked = selected.length > 0 && selected.every((a) => a.locked);
    const detCount = (info?.object_counts.detections ?? 0) + (info?.object_counts.cells ?? 0);

    return [
      {
        label: 'Select all annotations',
        disabled: !hasSlide || annotations.length === 0,
        onClick: () => setSelectedIds(annotations.map((a) => annKey(a.id))),
      },
      {
        label: 'Select annotations...',
        disabled: !hasSlide || annotations.length === 0,
        onClick: () => openObjectWindow('selectByClass'),
      },
      {
        label: 'Select unlocked annotations',
        disabled: !hasSlide || unlockedAll.length === 0,
        onClick: () => setSelectedIds(unlockedAll.map((a) => annKey(a.id))),
      },
      {
        label: 'Select locked annotations',
        disabled: !hasSlide || lockedAll.length === 0,
        onClick: () => setSelectedIds(lockedAll.map((a) => annKey(a.id))),
      },
      {
        label: 'Reset selection',
        disabled: !hasSlide || (selected.length === 0 && !hit),
        onClick: clearSelection,
      },
      {
        label: 'Zoom to selected',
        disabled: !hasSlide || (selected.length === 0 && !hit),
        onClick: () => {
          const b = unionBBox(selected) ?? hit?.bbox ?? null;
          if (b) viewerCmd.showBBox(b);
        },
      },
      {},
      {
        label: 'Create full image annotation',
        disabled: !hasSlide,
        onClick: () => void runCreateFullImage(),
      },
      {
        label: 'Specify annotation...',
        disabled: !hasSlide,
        onClick: () => openObjectWindow('specify'),
      },
      {
        label: 'Annotation properties...',
        disabled: !hasSlide || selected.length !== 1,
        onClick: () => openObjectWindow('properties'),
      },
      {
        label: 'Set classification...',
        disabled: !hasSlide || selected.length === 0,
        onClick: () => openObjectWindow('setClass'),
      },
      {
        label: allSelectedLocked ? 'Unlock selected' : 'Lock selected',
        disabled: !hasSlide || selected.length === 0,
        onClick: () => {
          const nextLocked = !allSelectedLocked;
          void (async () => {
            for (const a of selected) {
              await updateAnnotation(a.id, { locked: nextLocked, roi_type: resolveRoiType(a) });
            }
          })();
        },
      },
      {
        label: 'Duplicate selected',
        disabled: !hasSlide || selected.length === 0,
        onClick: () => void runDuplicateSelected(selected),
      },
      {
        label: 'Transform...',
        disabled: !hasSlide || unlockedSelected.length === 0,
        onClick: () => openObjectWindow('transform'),
      },
      {},
      {
        label: 'Simplify shape...',
        disabled: !hasSlide || simplifiable.length === 0,
        onClick: () => openObjectWindow('simplify'),
      },
      {
        label: 'Make convex hull',
        disabled: !hasSlide || unlockedArea.length === 0,
        onClick: () => void runConvexHull(unlockedArea),
      },
      {
        label: 'Fill holes',
        disabled: !hasSlide || !anyHasHoles,
        onClick: () => void runFillHoles(unlockedArea),
      },
      {
        label: 'Split multi-part',
        disabled: !hasSlide || !anyMultipart,
        onClick: () => void runSplitMultipart(unlockedArea),
      },
      {
        label: 'Merge selected',
        disabled: !hasSlide || unlockedArea.length < 2,
        onClick: () => void runMergeSelected(unlockedArea),
      },
      {
        label: 'Subtract selected',
        disabled: !hasSlide || unlockedArea.length !== 2,
        onClick: () => void runSubtractSelected(unlockedArea),
      },
      {
        label: 'Make inverse',
        disabled: !hasSlide || selectedArea.length !== 1,
        onClick: () => void runMakeInverse(selectedArea[0]),
      },
      {
        label: 'Expand / erode...',
        disabled: !hasSlide || unlockedArea.length === 0,
        onClick: () => openObjectWindow('buffer'),
      },
      {},
      {
        label: 'Delete selected',
        disabled: !hasSlide || unlockedSelected.length === 0,
        onClick: () => {
          const targets = unlockedSelected;
          const question =
            targets.length === 1
              ? `Delete ${targets[0].name || targets[0].class_name || 'annotation'}?`
              : `Delete ${targets.length} annotations?`;
          setState({
            confirm: {
              question,
              action: 'Delete',
              run: () => void deleteAnnotations(targets.map((a) => a.id)),
            },
          });
        },
      },
      {
        label: 'Delete all annotations',
        disabled: !hasSlide || unlockedAll.length === 0,
        onClick: () => {
          const targets = unlockedAll;
          const question =
            lockedAll.length > 0
              ? `Delete all ${targets.length} unlocked annotations?`
              : `Delete all ${targets.length} annotations?`;
          setState({
            confirm: {
              question,
              action: 'Delete',
              run: () => void deleteAnnotations(targets.map((a) => a.id)),
            },
          });
        },
      },
      {},
      {
        label: 'Export annotations (GeoJSON)...',
        disabled: !hasSlide || annotations.length === 0,
        onClick: () => {
          if (!info) return;
          const fc = annotationsToGeoJson(annotations, { z, t });
          void saveText(`${safeFileStem(info.name)}_annotations.geojson`, JSON.stringify(fc, null, 2), 'application/geo+json');
          toast(`Exported ${fc.features.length} ${fc.features.length === 1 ? 'annotation' : 'annotations'}`);
        },
      },
      {
        label: 'Export selected (GeoJSON)...',
        disabled: !hasSlide || selected.length === 0,
        onClick: () => {
          if (!info) return;
          const fc = annotationsToGeoJson(selected, { z, t });
          void saveText(`${safeFileStem(info.name)}_selected.geojson`, JSON.stringify(fc, null, 2), 'application/geo+json');
          toast(`Exported ${fc.features.length} ${fc.features.length === 1 ? 'annotation' : 'annotations'}`);
        },
      },
      {
        label: 'Import GeoJSON...',
        disabled: !hasSlide,
        onClick: runImportGeoJson,
      },
      {
        label: 'Export annotations (CSV)',
        disabled: !hasSlide || annotations.length === 0 || slideIndex < 0,
        onClick: () => {
          if (!info || slideIndex < 0) return;
          void saveCsv(slideIndex, 'annotations', `${safeFileStem(info.name)}_annotations.csv`);
        },
      },
      {
        label: 'Export detections (CSV)',
        disabled: !hasSlide || detCount === 0 || slideIndex < 0,
        onClick: () => {
          if (!info || slideIndex < 0) return;
          void saveCsv(slideIndex, 'cells', `${safeFileStem(info.name)}_detections.csv`);
        },
      },
    ];
  }, [info, slideIndex, z, t, annotations, selectedAnnotation, selectedIds, hit]);
}
