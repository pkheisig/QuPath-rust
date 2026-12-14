import { useSyncExternalStore } from 'react';
import type { Annotation } from '../api/types';
import { type AppState, annKey, getState, setState, subscribe } from '../state/store';

let selectedIds: string[] = [];
const listeners = new Set<() => void>();
let internalSync = false;

function contextKey(s: AppState): string {
  return `${s.projectRev}:${s.slideIndex}:${s.z}:${s.t}`;
}

let lastContext = contextKey(getState());
let lastStoreSelected = getState().selectedAnnotation;

function emit(): void {
  for (const l of listeners) l();
}

function sameList(a: string[], b: string[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

subscribe(() => {
  const s = getState();
  const ctx = contextKey(s);
  if (ctx !== lastContext) {
    lastContext = ctx;
    lastStoreSelected = s.selectedAnnotation;
    const next = s.selectedAnnotation ? [s.selectedAnnotation] : [];
    if (!sameList(selectedIds, next)) {
      selectedIds = next;
      emit();
    }
    return;
  }

  // External change to store.selectedAnnotation (e.g. clicking in AnalysisPane or HierarchyTab)
  if (!internalSync && s.selectedAnnotation !== lastStoreSelected) {
    lastStoreSelected = s.selectedAnnotation;
    const next = s.selectedAnnotation ? [s.selectedAnnotation] : [];
    if (!sameList(selectedIds, next)) {
      selectedIds = next;
      emit();
    }
    return;
  }
  lastStoreSelected = s.selectedAnnotation;

  // Prune any IDs deleted or no longer on the active plane
  if (selectedIds.length > 0) {
    const live = new Set(s.annotations.map((a) => annKey(a.id)));
    const pruned = selectedIds.filter((id) => live.has(id));
    if (!sameList(pruned, selectedIds)) {
      selectedIds = pruned;
      emit();
    }
  }
});

export function getSelectedIds(): string[] {
  const s = getState();
  if (selectedIds.length === 0 && s.selectedAnnotation) {
    return [s.selectedAnnotation];
  }
  return selectedIds;
}

export function getSelectedAnnotations(annotations = getState().annotations): Annotation[] {
  const set = new Set(getSelectedIds());
  if (set.size === 0) return [];
  return annotations.filter((a) => set.has(annKey(a.id)));
}

export function useSelectedIds(): string[] {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => selectedIds,
    () => selectedIds,
  );
}

export function setSelectedIds(ids: string[], opts?: { clearHit?: boolean }): void {
  const seen = new Set<string>();
  const deduped: string[] = [];
  for (const id of ids) {
    if (!seen.has(id)) {
      seen.add(id);
      deduped.push(id);
    }
  }
  const primary = deduped[0] ?? null;
  const changed = !sameList(selectedIds, deduped);
  selectedIds = deduped;

  internalSync = true;
  try {
    const patch: Partial<AppState> = { selectedAnnotation: primary };
    if (opts?.clearHit !== false) patch.hit = null;
    setState(patch);
    lastStoreSelected = primary;
  } finally {
    internalSync = false;
  }

  if (changed) emit();
}

export function toggleSelectedId(id: string): void {
  const cur = getSelectedIds();
  if (cur.includes(id)) {
    setSelectedIds(cur.filter((x) => x !== id));
  } else {
    setSelectedIds([...cur, id]);
  }
}

export function selectSingleAnnotation(id: string | null): void {
  setSelectedIds(id ? [id] : []);
}

export function clearSelection(): void {
  setSelectedIds([], { clearHit: true });
}
