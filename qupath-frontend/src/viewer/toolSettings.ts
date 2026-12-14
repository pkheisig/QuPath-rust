import { useSyncExternalStore } from 'react';

export interface ViewerToolSettings {
  /** Color/intensity distance threshold for Wand region growing (RGB Euclidean, 2..140). */
  wandTolerance: number;
  /** Smoothing sigma in patch pixels before Wand region growing (0..4). */
  wandSigma: number;
  /** Maximum Wand search radius in CSS pixels (16..320). */
  wandRadiusPx: number;
}

let settings: ViewerToolSettings = {
  wandTolerance: 28,
  wandSigma: 1,
  wandRadiusPx: 110,
};

const listeners = new Set<() => void>();

export function getToolSettings(): ViewerToolSettings {
  return settings;
}

export function setToolSettings(patch: Partial<ViewerToolSettings>): void {
  settings = {
    wandTolerance: clampNum(patch.wandTolerance ?? settings.wandTolerance, 2, 140),
    wandSigma: clampNum(patch.wandSigma ?? settings.wandSigma, 0, 4),
    wandRadiusPx: clampNum(patch.wandRadiusPx ?? settings.wandRadiusPx, 16, 320),
  };
  for (const l of listeners) l();
}

export function useToolSettings<T>(selector: (s: ViewerToolSettings) => T): T {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => selector(settings),
    () => selector(settings),
  );
}

function clampNum(v: number, lo: number, hi: number): number {
  return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : lo;
}
