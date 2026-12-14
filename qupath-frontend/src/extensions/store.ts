import { useSyncExternalStore } from 'react';
import { reportError, saveSlide } from '../state/actions';
import { getState, setState, toast } from '../state/store';
import { ExtensionApiError, extensionsApi } from './api';
import { bboxToRegion, findSelectedAnnotation, imagejDisplayName } from './logic';
import type {
  ClassicLaunchMode,
  ClearAppTarget,
  ExtensionAppTarget,
  ExtensionsStatus,
  ImageJChannelSpec,
  ImageJExportFormat,
  ImageJExportResult,
  PickedMacro,
} from './types';

export type ExtensionWindowId = 'setup' | 'sendRegion' | 'macroRunner';

export interface ExtensionsStoreState {
  status: ExtensionsStatus | null;
  loading: boolean;
  busyAction: string | null;
  windows: Record<ExtensionWindowId, boolean>;
  setupFocus: 'classic' | 'imagej' | null;
  pickedMacro: PickedMacro | null;
  lastExport: ImageJExportResult | null;
}

const initial: ExtensionsStoreState = {
  status: null,
  loading: false,
  busyAction: null,
  windows: { setup: false, sendRegion: false, macroRunner: false },
  setupFocus: null,
  pickedMacro: null,
  lastExport: null,
};

let extState: ExtensionsStoreState = initial;
const listeners = new Set<() => void>();

export function getExtState(): ExtensionsStoreState {
  return extState;
}

function setExtState(
  patch: Partial<ExtensionsStoreState> | ((s: ExtensionsStoreState) => Partial<ExtensionsStoreState>),
): void {
  const next = typeof patch === 'function' ? patch(extState) : patch;
  extState = { ...extState, ...next };
  const status = getState().status;
  if (next.status && status && status.classic_qupath_available !== next.status.classic_qupath.installed) {
    setState({ status: { ...status, classic_qupath_available: next.status.classic_qupath.installed } });
  }
  for (const l of listeners) l();
}

function subscribeExt(l: () => void): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function useExtStore<T>(selector: (s: ExtensionsStoreState) => T): T {
  return useSyncExternalStore(
    subscribeExt,
    () => selector(extState),
    () => selector(extState),
  );
}

let inflightStatus: Promise<ExtensionsStatus | null> | null = null;

export async function refreshExtensionsStatus(quiet = false): Promise<ExtensionsStatus | null> {
  if (inflightStatus) return inflightStatus;
  setExtState({ loading: true });
  inflightStatus = extensionsApi
    .status()
    .then((status) => {
      setExtState({ status, loading: false });
      return status;
    })
    .catch((e) => {
      setExtState({ loading: false });
      if (!quiet) reportError(e);
      return null;
    })
    .finally(() => {
      inflightStatus = null;
    });
  return inflightStatus;
}

export function openExtWindow(id: ExtensionWindowId, setupFocus: 'classic' | 'imagej' | null = null): void {
  setExtState((s) => ({
    windows: { ...s.windows, [id]: true },
    setupFocus: id === 'setup' ? setupFocus : s.setupFocus,
  }));
  void refreshExtensionsStatus(true);
}

export function closeExtWindow(id: ExtensionWindowId): void {
  setExtState((s) => ({
    windows: { ...s.windows, [id]: false },
  }));
}

function handleMissingAppError(e: unknown): boolean {
  if (e instanceof ExtensionApiError) {
    if (e.code === 'classic_not_found') {
      openExtWindow('setup', 'classic');
      toast('Classic Java QuPath not found. Configure it in External tools.', 'error');
      return true;
    }
    if (e.code === 'imagej_not_found') {
      openExtWindow('setup', 'imagej');
      toast('ImageJ / Fiji not found. Configure it in External tools.', 'error');
      return true;
    }
  }
  return false;
}

export async function pickExtensionApp(target: ExtensionAppTarget): Promise<void> {
  if (extState.busyAction) return;
  setExtState({ busyAction: `pick:${target}` });
  try {
    const res = await extensionsApi.pickApp(target);
    if (res.status) setExtState({ status: res.status });
    if (!res.cancelled) {
      toast(target === 'classic_qupath' ? 'Classic QuPath configured' : 'ImageJ / Fiji configured');
    }
  } catch (e) {
    reportError(e);
  } finally {
    setExtState({ busyAction: null });
  }
}

export async function clearExtensionApp(target: ClearAppTarget): Promise<void> {
  if (extState.busyAction) return;
  setExtState({ busyAction: `clear:${target}` });
  try {
    const res = await extensionsApi.clearApp(target);
    setExtState({ status: res.status });
    toast('Configuration cleared');
  } catch (e) {
    reportError(e);
  } finally {
    setExtState({ busyAction: null });
  }
}

export async function pickImageJPluginsDir(): Promise<void> {
  if (extState.busyAction) return;
  setExtState({ busyAction: 'pick:plugins' });
  try {
    const res = await extensionsApi.pickPluginsDir();
    if (res.status) setExtState({ status: res.status });
    if (!res.cancelled) {
      toast('ImageJ plugins directory updated');
    }
  } catch (e) {
    reportError(e);
  } finally {
    setExtState({ busyAction: null });
  }
}

async function saveAllDirtySlides(): Promise<boolean> {
  if (getState().dirty) {
    await saveSlide();
    if (getState().dirty) return false;
  }
  try {
    const res = await fetch('/api/project/save-all', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    if (res.ok) {
      const data = (await res.json()) as { dirty?: boolean };
      if (data.dirty) return false;
      setState({ dirty: false });
      return true;
    }
    if (res.status === 404) return !getState().dirty;
    return false;
  } catch {
    return !getState().dirty;
  }
}

function promptSaveAndOpenClassic(mode: ClassicLaunchMode): void {
  setState({
    confirm: {
      question: 'Save unsaved changes before opening in Classic QuPath?',
      action: 'Save & Open',
      run: () => {
        void (async () => {
          const saved = await saveAllDirtySlides();
          if (saved) {
            await runOpenClassic(mode);
          } else {
            toast('Could not save all changes before launching Classic QuPath.', 'error');
          }
        })();
      },
    },
  });
}

async function runOpenClassic(mode: ClassicLaunchMode): Promise<void> {
  setExtState({ busyAction: `classic:${mode}` });
  try {
    const app = getState();
    const res = await extensionsApi.openClassic(mode, app.slideIndex >= 0 ? app.slideIndex : undefined);
    if (res.ok) {
      toast(
        mode === 'groovy'
          ? 'Opened project in Classic QuPath for Groovy scripting'
          : mode === 'project'
            ? 'Opened project in Classic QuPath'
            : 'Launched Classic QuPath',
      );
    }
  } catch (e) {
    if (e instanceof ExtensionApiError && e.code === 'unsaved_changes') {
      promptSaveAndOpenClassic(mode);
      return;
    }
    if (!handleMissingAppError(e)) reportError(e);
  } finally {
    setExtState({ busyAction: null });
  }
}

export async function openInClassic(mode: ClassicLaunchMode): Promise<void> {
  if (extState.busyAction) return;
  const status = extState.status ?? (await refreshExtensionsStatus(true));
  if (status && !status.classic_qupath.installed) {
    openExtWindow('setup', 'classic');
    toast('Classic Java QuPath not found. Select an installation to continue.', 'error');
    return;
  }

  const app = getState();
  if (mode !== 'launch' && (app.dirty || status?.project.has_dirty_slides)) {
    promptSaveAndOpenClassic(mode);
    return;
  }

  await runOpenClassic(mode);
}

export async function launchImageJ(): Promise<void> {
  if (extState.busyAction) return;
  const status = extState.status ?? (await refreshExtensionsStatus(true));
  if (status && !status.imagej.installed) {
    openExtWindow('setup', 'imagej');
    toast('ImageJ / Fiji not found. Select an installation to continue.', 'error');
    return;
  }
  setExtState({ busyAction: 'imagej:launch' });
  try {
    const res = await extensionsApi.launchImageJ();
    if (res.ok) toast(`Launched ${res.kind === 'fiji' ? 'Fiji' : 'ImageJ'}`);
  } catch (e) {
    if (!handleMissingAppError(e)) reportError(e);
  } finally {
    setExtState({ busyAction: null });
  }
}

function currentDisplaySpecs(): ImageJChannelSpec[] {
  return getState().channels.map((c) => ({
    index: c.index,
    min: c.min,
    max: c.max,
    color: c.color,
    visible: c.visible,
  }));
}

export async function sendSnapshotToImageJ(): Promise<void> {
  if (extState.busyAction) return;
  const app = getState();
  if (!app.info || app.slideIndex < 0) return;

  const status = extState.status ?? (await refreshExtensionsStatus(true));
  if (status && !status.imagej.installed) {
    openExtWindow('setup', 'imagej');
    toast('ImageJ / Fiji not found. Select an installation to continue.', 'error');
    return;
  }

  const sel = findSelectedAnnotation(app.annotations, app.selectedAnnotation);
  const region = sel ? bboxToRegion(sel.bbox, app.info.width, app.info.height) : undefined;

  setExtState({ busyAction: 'imagej:snapshot' });
  try {
    const res = await extensionsApi.sendSnapshot({
      slide_index: app.slideIndex,
      region,
      z: app.z,
      t: app.t,
      channels: currentDisplaySpecs(),
      gamma: app.gamma,
      invert: app.invert,
      grayscale: app.grayscale,
      launch: true,
    });
    setExtState({ lastExport: res });
    toast(`Sent ${res.width}×${res.height} snapshot to ${imagejDisplayName(extState.status)}`);
  } catch (e) {
    if (!handleMissingAppError(e)) reportError(e);
  } finally {
    setExtState({ busyAction: null });
  }
}

export async function sendRegionToImageJ(opts: {
  region?: [number, number, number, number];
  downsample: number;
  format: ImageJExportFormat;
}): Promise<boolean> {
  if (extState.busyAction) return false;
  const app = getState();
  if (!app.info || app.slideIndex < 0) return false;

  const status = extState.status ?? (await refreshExtensionsStatus(true));
  if (status && !status.imagej.installed) {
    openExtWindow('setup', 'imagej');
    toast('ImageJ / Fiji not found. Select an installation to continue.', 'error');
    return false;
  }

  setExtState({ busyAction: 'imagej:region' });
  try {
    const res = await extensionsApi.sendRegion({
      slide_index: app.slideIndex,
      region: opts.region,
      downsample: opts.downsample,
      format: opts.format,
      z: app.z,
      t: app.t,
      channels: currentDisplaySpecs(),
      gamma: app.gamma,
      invert: app.invert,
      grayscale: app.grayscale,
      launch: true,
    });
    setExtState({ lastExport: res });
    toast(
      `Sent ${res.width}×${res.height} ${res.format.toUpperCase()} to ${imagejDisplayName(extState.status)}`,
    );
    return true;
  } catch (e) {
    if (!handleMissingAppError(e)) reportError(e);
    return false;
  } finally {
    setExtState({ busyAction: null });
  }
}

export async function pickImageJMacro(): Promise<void> {
  if (extState.busyAction) return;
  setExtState({ busyAction: 'imagej:pick-macro' });
  try {
    const res = await extensionsApi.pickMacro();
    if (res.status) setExtState({ status: res.status });
    if (!res.cancelled && res.macro) {
      setExtState({ pickedMacro: res.macro });
    }
  } catch (e) {
    reportError(e);
  } finally {
    setExtState({ busyAction: null });
  }
}

export async function loadMacroPreview(macroPath: string): Promise<void> {
  if (!macroPath) return;
  try {
    const res = await extensionsApi.macroPreview(macroPath);
    setExtState({ pickedMacro: res.macro });
  } catch (e) {
    reportError(e);
  }
}

export async function runImageJMacro(opts: {
  macroPath: string;
  includeImage: boolean;
  region?: [number, number, number, number];
  downsample: number;
  format: ImageJExportFormat;
}): Promise<boolean> {
  if (extState.busyAction) return false;
  const status = extState.status ?? (await refreshExtensionsStatus(true));
  if (status && !status.imagej.installed) {
    openExtWindow('setup', 'imagej');
    toast('ImageJ / Fiji not found. Select an installation to continue.', 'error');
    return false;
  }

  const app = getState();
  setExtState({ busyAction: 'imagej:run-macro' });
  try {
    await extensionsApi.runMacro({
      macro_path: opts.macroPath,
      include_image: opts.includeImage && app.slideIndex >= 0 && !!app.info,
      slide_index: app.slideIndex >= 0 ? app.slideIndex : 0,
      region: opts.region,
      downsample: opts.downsample,
      format: opts.format,
      z: app.z,
      t: app.t,
      channels: currentDisplaySpecs(),
      gamma: app.gamma,
      invert: app.invert,
      grayscale: app.grayscale,
    });
    toast(`Running macro in ${imagejDisplayName(extState.status)}`);
    return true;
  } catch (e) {
    if (!handleMissingAppError(e)) reportError(e);
    return false;
  } finally {
    setExtState({ busyAction: null });
  }
}
