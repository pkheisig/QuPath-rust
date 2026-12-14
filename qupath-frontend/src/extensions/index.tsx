import { useEffect, useMemo } from 'react';
import type { MenuEntry } from '../components/Toolbar';
import { useStore } from '../state/store';
import './extensions.css';
import { buildExtensionsMenu, buildImageJMenu } from './logic';
import { MacroRunnerWindow } from './MacroRunnerWindow';
import { SendRegionWindow } from './SendRegionWindow';
import { SetupWindow } from './SetupWindow';
import {
  launchImageJ,
  openExtWindow,
  openInClassic,
  pickImageJPluginsDir,
  refreshExtensionsStatus,
  sendSnapshotToImageJ,
  useExtStore,
} from './store';

let bootstrapped = false;

function useEnsureExtensionsStatus(): void {
  useEffect(() => {
    if (bootstrapped) return;
    bootstrapped = true;
    void refreshExtensionsStatus(true);
  }, []);
}

export function useExtensionsMenu(): MenuEntry[] {
  useEnsureExtensionsStatus();
  const hasProject = useStore((s) => !!s.project);
  const hasSlide = useStore((s) => !!s.info);
  const busy = useExtStore((s) => s.busyAction !== null);

  return useMemo(
    () =>
      buildExtensionsMenu({
        hasProject,
        hasSlide,
        busy,
        onOpenProjectClassic: () => void openInClassic('project'),
        onOpenGroovyClassic: () => void openInClassic('groovy'),
        onLaunchClassic: () => void openInClassic('launch'),
        onShowImageJ: () => void launchImageJ(),
        onOpenSendRegion: () => openExtWindow('sendRegion'),
        onSendSnapshot: () => void sendSnapshotToImageJ(),
        onOpenMacroRunner: () => openExtWindow('macroRunner'),
        onSetPluginsDir: () => void pickImageJPluginsDir(),
        onOpenSetup: () => openExtWindow('setup'),
      }),
    [hasProject, hasSlide, busy],
  );
}

export function useImageJMenu(): MenuEntry[] {
  useEnsureExtensionsStatus();
  const hasSlide = useStore((s) => !!s.info);
  const busy = useExtStore((s) => s.busyAction !== null);

  return useMemo(
    () =>
      buildImageJMenu({
        hasSlide,
        busy,
        onShowImageJ: () => void launchImageJ(),
        onOpenSendRegion: () => openExtWindow('sendRegion'),
        onSendSnapshot: () => void sendSnapshotToImageJ(),
        onSetPluginsDir: () => void pickImageJPluginsDir(),
        onOpenMacroRunner: () => openExtWindow('macroRunner'),
        onConfigureImageJ: () => openExtWindow('setup', 'imagej'),
      }),
    [hasSlide, busy],
  );
}

export function ExtensionWindows() {
  const windows = useExtStore((s) => s.windows);
  const hasSlide = useStore((s) => !!s.info);

  return (
    <>
      {windows.setup && <SetupWindow />}
      {hasSlide && windows.sendRegion && <SendRegionWindow />}
      {windows.macroRunner && <MacroRunnerWindow />}
    </>
  );
}
