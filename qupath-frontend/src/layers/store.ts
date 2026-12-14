import { useSyncExternalStore } from 'react';
import { toggleOverlay } from '../state/actions';
import { type AppState, getState, setState, subscribe } from '../state/store';
import { defaultThresholdForChannel } from './pixelMath';
import type {
  ConnectionsConfig,
  ConnectionsResponse,
  PixelClassifierConfig,
  PixelPreviewStats,
  PixelRule,
} from './types';

export interface LayersState {
  slideKey: string;
  planeKey: string;
  windows: {
    pixel: boolean;
    connections: boolean;
  };
  pixel: {
    enabled: boolean;
    config: PixelClassifierConfig;
    loading: boolean;
    error: string | null;
    stats: PixelPreviewStats | null;
  };
  connections: {
    enabled: boolean;
    config: ConnectionsConfig;
    loading: boolean;
    error: string | null;
    result: ConnectionsResponse | null;
    /** Incremented on explicit Compute / Recompute clicks. */
    requestRev: number;
  };
}

let ruleSeq = 1;
function nextRuleId(): string {
  return `rule-${ruleSeq++}`;
}

function makeSlideKey(s: AppState): string {
  if (!s.info || s.slideIndex < 0) return '';
  return `${s.project?.path ?? ''}:${s.slideIndex}:${s.info.id}`;
}

function makePlaneKey(s: AppState): string {
  const sk = makeSlideKey(s);
  return sk ? `${sk}:${s.z}:${s.t}` : '';
}

function makeDefaultPixelConfig(s: AppState): PixelClassifierConfig {
  const ch0 = s.channels[0] ?? s.info?.channels[0];
  const chIdx = ch0?.index ?? 0;
  const hist = s.histograms?.channels.find((h) => h.index === chIdx);
  const threshold = defaultThresholdForChannel(hist, ch0, s.info?.pixel_type);
  const firstClass = s.project?.classes[0];
  return {
    rules: [{ id: nextRuleId(), channel: chIdx, op: '>=', threshold }],
    combine: 'all',
    sigma: 0,
    above: firstClass
      ? { name: firstClass.name, color: firstClass.color }
      : { name: 'Positive', color: '#22c55e' },
    below: { name: null, color: '#64748b' },
    opacity: 0.45,
  };
}

function makeDefaultConnectionsConfig(s: AppState): ConnectionsConfig {
  const calibrated = !!(
    s.info?.pixel_width_um &&
    s.info.pixel_width_um > 0 &&
    s.info?.pixel_height_um &&
    s.info.pixel_height_um > 0
  );
  return {
    method: 'knn',
    k: 3,
    maxDistance: calibrated ? 25 : 50,
    classMode: 'all',
    color: '#38d9ff',
    lineWidth: 1.5,
  };
}

function createInitialState(): LayersState {
  const s = getState();
  return {
    slideKey: makeSlideKey(s),
    planeKey: makePlaneKey(s),
    windows: { pixel: false, connections: false },
    pixel: {
      enabled: false,
      config: makeDefaultPixelConfig(s),
      loading: false,
      error: null,
      stats: null,
    },
    connections: {
      enabled: false,
      config: makeDefaultConnectionsConfig(s),
      loading: false,
      error: null,
      result: null,
      requestRev: 0,
    },
  };
}

let layersState: LayersState = createInitialState();
const listeners = new Set<() => void>();

function emit(): void {
  for (const l of listeners) l();
}

function update(patch: Partial<LayersState> | ((prev: LayersState) => LayersState)): void {
  layersState = typeof patch === 'function' ? patch(layersState) : { ...layersState, ...patch };
  emit();
}

export function getLayersState(): LayersState {
  return layersState;
}

export function subscribeLayers(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useLayersStore<T>(selector: (s: LayersState) => T): T {
  return useSyncExternalStore(subscribeLayers, () => selector(layersState), () => selector(layersState));
}

/**
 * Synchronize derived layers with the main app's slide/plane state.
 * - On slide or project change: disable both derived overlays and reset defaults so
 *   stale slide data never leaks and analysis never auto-runs on newly opened slides.
 * - On z/t plane change on the same slide: immediately drop previous plane outputs
 *   while preserving explicit user configuration.
 */
export function syncLayersWithAppState(s: AppState = getState()): void {
  const nextSlideKey = makeSlideKey(s);
  const nextPlaneKey = makePlaneKey(s);

  if (nextSlideKey !== layersState.slideKey) {
    update({
      slideKey: nextSlideKey,
      planeKey: nextPlaneKey,
      windows: nextSlideKey ? layersState.windows : { pixel: false, connections: false },
      pixel: {
        enabled: false,
        config: makeDefaultPixelConfig(s),
        loading: false,
        error: null,
        stats: null,
      },
      connections: {
        enabled: false,
        config: makeDefaultConnectionsConfig(s),
        loading: false,
        error: null,
        result: null,
        requestRev: 0,
      },
    });
    return;
  }

  if (nextPlaneKey !== layersState.planeKey) {
    update((prev) => ({
      ...prev,
      planeKey: nextPlaneKey,
      pixel: { ...prev.pixel, loading: false, error: null, stats: null },
      connections: { ...prev.connections, loading: false, error: null, result: null },
    }));
  }
}

// Keep layers store continuously synchronized whenever slide/plane changes.
subscribe(() => syncLayersWithAppState(getState()));

// ------------------------------------------------------------------ window actions

export function openPixelClassifierWindow(): void {
  syncLayersWithAppState();
  if (!getState().info) return;
  update((prev) => ({ ...prev, windows: { ...prev.windows, pixel: true } }));
}

export function closePixelClassifierWindow(): void {
  update((prev) => ({ ...prev, windows: { ...prev.windows, pixel: false } }));
}

export function openConnectionsWindow(): void {
  syncLayersWithAppState();
  if (!getState().info) return;
  update((prev) => ({ ...prev, windows: { ...prev.windows, connections: true } }));
}

export function closeConnectionsWindow(): void {
  update((prev) => ({ ...prev, windows: { ...prev.windows, connections: false } }));
}

// ------------------------------------------------------------------ pixel classifier actions

export function setPixelEnabled(enabled: boolean): void {
  syncLayersWithAppState();
  if (enabled && !getState().info) return;
  if (enabled && !getState().overlays.pixelClassification) {
    setState((s) => ({ overlays: { ...s.overlays, pixelClassification: true }, overlaysBeforeHide: null }));
  }
  update((prev) => ({
    ...prev,
    pixel: {
      ...prev.pixel,
      enabled,
      loading: enabled ? prev.pixel.loading : false,
      error: null,
      stats: enabled ? prev.pixel.stats : null,
    },
  }));
}

export function disablePixelClassifier(): void {
  setPixelEnabled(false);
}

export function updatePixelConfig(patch: Partial<PixelClassifierConfig>): void {
  update((prev) => ({
    ...prev,
    pixel: {
      ...prev.pixel,
      error: null,
      config: { ...prev.pixel.config, ...patch },
    },
  }));
}

export function updatePixelRule(id: string, patch: Partial<Omit<PixelRule, 'id'>>): void {
  update((prev) => ({
    ...prev,
    pixel: {
      ...prev.pixel,
      error: null,
      config: {
        ...prev.pixel.config,
        rules: prev.pixel.config.rules.map((r) => (r.id === id ? { ...r, ...patch } : r)),
      },
    },
  }));
}

export function addPixelRule(): void {
  const s = getState();
  const channels = s.channels.length > 0 ? s.channels : (s.info?.channels ?? []);
  if (channels.length === 0) return;
  const used = new Set(layersState.pixel.config.rules.map((r) => r.channel));
  const nextCh = channels.find((c) => !used.has(c.index)) ?? channels[0];
  const hist = s.histograms?.channels.find((h) => h.index === nextCh.index);
  const threshold = defaultThresholdForChannel(hist, nextCh, s.info?.pixel_type);
  update((prev) => {
    if (prev.pixel.config.rules.length >= 4) return prev;
    return {
      ...prev,
      pixel: {
        ...prev.pixel,
        error: null,
        config: {
          ...prev.pixel.config,
          rules: [...prev.pixel.config.rules, { id: nextRuleId(), channel: nextCh.index, op: '>=', threshold }],
        },
      },
    };
  });
}

export function removePixelRule(id: string): void {
  update((prev) => {
    if (prev.pixel.config.rules.length <= 1) return prev;
    return {
      ...prev,
      pixel: {
        ...prev.pixel,
        error: null,
        config: {
          ...prev.pixel.config,
          rules: prev.pixel.config.rules.filter((r) => r.id !== id),
        },
      },
    };
  });
}

export function resetPixelClassifier(): void {
  const s = getState();
  update((prev) => ({
    ...prev,
    pixel: {
      ...prev.pixel,
      error: null,
      stats: null,
      config: makeDefaultPixelConfig(s),
    },
  }));
}

export function setPixelRuntimeStatus(
  expectedPlaneKey: string,
  status: { loading?: boolean; error?: string | null; stats?: PixelPreviewStats | null },
): void {
  if (layersState.planeKey !== expectedPlaneKey) return;
  update((prev) => ({
    ...prev,
    pixel: {
      ...prev.pixel,
      loading: status.loading ?? prev.pixel.loading,
      error: status.error !== undefined ? status.error : prev.pixel.error,
      stats: status.stats !== undefined ? status.stats : prev.pixel.stats,
    },
  }));
}

// ------------------------------------------------------------------ connections actions

export function setConnectionsEnabled(enabled: boolean): void {
  syncLayersWithAppState();
  if (enabled && !getState().info) return;
  if (enabled && !getState().overlays.connections) {
    setState((s) => ({ overlays: { ...s.overlays, connections: true }, overlaysBeforeHide: null }));
  }
  update((prev) => ({
    ...prev,
    connections: {
      ...prev.connections,
      enabled,
      loading: enabled ? prev.connections.loading : false,
      error: null,
      result: enabled ? prev.connections.result : null,
      requestRev: enabled ? prev.connections.requestRev + 1 : prev.connections.requestRev,
    },
  }));
}

export function disableConnections(): void {
  setConnectionsEnabled(false);
}

export function updateConnectionsConfig(patch: Partial<ConnectionsConfig>): void {
  update((prev) => ({
    ...prev,
    connections: {
      ...prev.connections,
      error: null,
      config: { ...prev.connections.config, ...patch },
    },
  }));
}

export function requestConnectionsCompute(): void {
  setConnectionsEnabled(true);
}

export function setConnectionsRuntimeStatus(
  expectedPlaneKey: string,
  status: { loading?: boolean; error?: string | null; result?: ConnectionsResponse | null },
): void {
  if (layersState.planeKey !== expectedPlaneKey) return;
  update((prev) => ({
    ...prev,
    connections: {
      ...prev.connections,
      loading: status.loading ?? prev.connections.loading,
      error: status.error !== undefined ? status.error : prev.connections.error,
      result: status.result !== undefined ? status.result : prev.connections.result,
    },
  }));
}

// ------------------------------------------------------------------ toolbar integration

/**
 * Toolbar click handler for `connections` and `pixelClassification` overlay buttons:
 * - When the derived layer is already explicitly enabled, toggles its visibility in `s.overlays`.
 * - When not yet enabled, opens its configuration window without auto-running analysis.
 */
export function handleLayerOverlayToggle(key: 'connections' | 'pixelClassification'): void {
  syncLayersWithAppState();
  if (!getState().info) {
    toggleOverlay(key);
    return;
  }
  if (key === 'connections') {
    if (layersState.connections.enabled) {
      toggleOverlay('connections');
    } else {
      openConnectionsWindow();
    }
    return;
  }
  if (layersState.pixel.enabled) {
    toggleOverlay('pixelClassification');
  } else {
    openPixelClassifierWindow();
  }
}
