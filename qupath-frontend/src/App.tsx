import { useEffect } from 'react';
import { AnalysisPane } from './components/AnalysisPane';
import { MenuBar } from './components/MenuBar';
import { Toolbar } from './components/Toolbar';
import { BrightnessContrastWindow, ClassifierWindow, ConfirmDialog, MeasurementsWindow, TissueWindow } from './components/Windows';
import { installShortcuts } from './shortcuts';
import { loadStatus } from './state/actions';
import { useStore } from './state/store';
import { SlideViewer } from './viewer/SlideViewer';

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
    void loadStatus();
    return installShortcuts();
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
        <SlideViewer />
      </div>
      {hasSlide && windows.bc && <BrightnessContrastWindow />}
      {hasSlide && windows.classify && <ClassifierWindow />}
      {hasSlide && windows.measurements && <MeasurementsWindow key={windows.measurements} kind={windows.measurements} />}
      {hasSlide && windows.tissue && <TissueWindow />}
      <ConfirmDialog />
      <Toasts />
    </div>
  );
}
