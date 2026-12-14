import { Utilities } from './components/Utilities';
import { AutomationWindows } from './automation';
import { ProjectWindows } from './projects';
import { LayerOverlay, LayerWindows } from './layers';
import { TmaOverlay, TmaWindows } from './tma';
import { ExtensionWindows } from './extensions';
import { ObjectWindows } from './objects';
import { useEffect } from 'react';
import { AnalysisPane } from './components/AnalysisPane';
import { MenuBar } from './components/MenuBar';
import { Toolbar } from './components/Toolbar';
import { BrightnessContrastWindow, CellDetectionWindow, ClassifierWindow, ConfirmDialog, MeasurementsWindow, TissueWindow } from './components/Windows';
import { installShortcuts } from './shortcuts';
import { checkForUpdates, loadStatus, openProjectPath } from './state/actions';
import { useStore } from './state/store';
import { SlideViewer } from './viewer/SlideViewer';

declare global {
  interface Window {
    __qupathOpenPath?: (path: string) => void;
    __qupathPendingPath?: string | null;
  }
}

function Toasts() {
  const toasts = useStore((s) => s.toasts);
  return (
    <div className="fx-notifications" role="status" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`fx-notification${t.tone === 'error' ? ' is-error' : ''}`}>
          {t.text}
        </div>
      ))}
    </div>
  );
}

export function App() {
  const windows = useStore((s) => s.windows);
  const hasSlide = useStore((s) => !!s.info);
  const slideName = useStore((s) => s.info?.name ?? null);

  useEffect(() => {
    window.__qupathOpenPath = (path: string) => {
      window.__qupathPendingPath = null;
      void openProjectPath(path);
    };
    const pending = window.__qupathPendingPath;
    if (pending) {
      window.__qupathPendingPath = null;
      // Load status too so recent projects and Classic QuPath menu stay populated.
      void openProjectPath(pending);
      void loadStatus();
    } else {
      void loadStatus();
    }
    const onDragOver = (e: DragEvent) => {
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    };
    const onDrop = (e: DragEvent) => {
      e.preventDefault();
      const wv = (
        window as unknown as {
          chrome?: { webview?: { postMessageWithAdditionalObjects?: (msg: unknown, objs: unknown) => void } };
        }
      ).chrome?.webview;
      if (!wv?.postMessageWithAdditionalObjects || !e.dataTransfer) return;
      const files = Array.from(e.dataTransfer.files ?? []);
      const items = Array.from(e.dataTransfer.items ?? []);
      const handlePromises: Promise<unknown>[] = [];
      for (const it of items) {
        const getHandle = (it as unknown as { getAsFileSystemHandle?: () => Promise<unknown> })
          .getAsFileSystemHandle;
        if (typeof getHandle === 'function') {
          handlePromises.push(getHandle.call(it).catch(() => null));
        }
      }
      if (handlePromises.length > 0) {
        void Promise.all(handlePromises).then((handles) => {
          const valid = handles.filter(Boolean);
          const objs = valid.length > 0 ? [...files, ...valid] : files;
          if (objs.length > 0) wv.postMessageWithAdditionalObjects!('qupath-drop', objs);
        });
      } else if (files.length > 0) {
        wv.postMessageWithAdditionalObjects('qupath-drop', files);
      }
    };
    window.addEventListener('dragenter', onDragOver);
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('drop', onDrop);
    const updateTimer = window.setTimeout(() => void checkForUpdates(true), 2500);
    const uninstallShortcuts = installShortcuts();
    return () => {
      delete window.__qupathOpenPath;
      window.clearTimeout(updateTimer);
      window.removeEventListener('dragenter', onDragOver);
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('drop', onDrop);
      uninstallShortcuts();
    };
  }, []);

  useEffect(() => {
    document.title = slideName ? `QuPath-Rust - ${slideName}` : 'QuPath-Rust';
  }, [slideName]);

  return (
    <div className="app">
      <MenuBar />
      <Toolbar />
      <div className="workspace">
        <AnalysisPane />
        <SlideViewer renderOverlay={(props) => <><LayerOverlay {...props} /><TmaOverlay {...props} /></>} />
      </div>
      {hasSlide && windows.bc && <BrightnessContrastWindow />}
      {hasSlide && windows.classify && <ClassifierWindow />}
      {hasSlide && windows.measurements && <MeasurementsWindow key={windows.measurements} kind={windows.measurements} />}
      {hasSlide && windows.tissue && <TissueWindow />}
      {hasSlide && windows.cells && <CellDetectionWindow />}
      <ProjectWindows />
      <ObjectWindows />
      <AutomationWindows />
      <ExtensionWindows />
      <LayerWindows />
      <TmaWindows />
      <Utilities />
      <ConfirmDialog />
      <Toasts />
    </div>
  );
}
