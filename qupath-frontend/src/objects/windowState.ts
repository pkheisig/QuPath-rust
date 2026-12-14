import { useSyncExternalStore } from 'react';

export type ObjectWindowKey =
  | 'toolOptions'
  | 'properties'
  | 'specify'
  | 'selectByClass'
  | 'setClass'
  | 'transform'
  | 'simplify'
  | 'buffer';

export type ObjectWindowState = Record<ObjectWindowKey, boolean>;

const INITIAL: ObjectWindowState = {
  toolOptions: false,
  properties: false,
  specify: false,
  selectByClass: false,
  setClass: false,
  transform: false,
  simplify: false,
  buffer: false,
};

let state: ObjectWindowState = { ...INITIAL };
const listeners = new Set<() => void>();

function emit(): void {
  for (const l of listeners) l();
}

export function openObjectWindow(key: ObjectWindowKey): void {
  if (state[key]) return;
  state = { ...state, [key]: true };
  emit();
}

export function closeObjectWindow(key: ObjectWindowKey): void {
  if (!state[key]) return;
  state = { ...state, [key]: false };
  emit();
}

export function toggleObjectWindow(key: ObjectWindowKey): void {
  state = { ...state, [key]: !state[key] };
  emit();
}

export function closeAllObjectWindows(): void {
  state = { ...INITIAL };
  emit();
}

export function useObjectWindows(): ObjectWindowState {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => state,
    () => state,
  );
}
