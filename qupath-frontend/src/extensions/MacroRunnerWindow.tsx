import { useEffect, useMemo, useState } from 'react';
import { Check, FxWindow } from '../components/FxWindow';
import { useStore } from '../state/store';
import { bboxToRegion, findSelectedAnnotation } from './logic';
import {
  closeExtWindow,
  loadMacroPreview,
  pickImageJMacro,
  runImageJMacro,
  useExtStore,
} from './store';
import type { ImageJExportFormat } from './types';

export function MacroRunnerWindow() {
  const info = useStore((s) => s.info);
  const annotations = useStore((s) => s.annotations);
  const selectedId = useStore((s) => s.selectedAnnotation);
  const status = useExtStore((s) => s.status);
  const picked = useExtStore((s) => s.pickedMacro);
  const busy = useExtStore((s) => s.busyAction !== null);

  const [includeImage, setIncludeImage] = useState(!!info);
  const [downsample, setDownsample] = useState(1);
  const [format, setFormat] = useState<ImageJExportFormat>('tiff');

  const recentMacros = status?.approved_macros ?? [];
  const pickerOk = status?.native_picker_available ?? true;

  useEffect(() => {
    if (!picked && recentMacros.length > 0) {
      void loadMacroPreview(recentMacros[0].path);
    }
  }, [picked, recentMacros]);

  const selectedAnn = useMemo(
    () => findSelectedAnnotation(annotations, selectedId),
    [annotations, selectedId],
  );

  const onRun = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!picked) return;
    const region =
      includeImage && info && selectedAnn
        ? bboxToRegion(selectedAnn.bbox, info.width, info.height)
        : undefined;
    await runImageJMacro({
      macroPath: picked.path,
      includeImage: includeImage && !!info,
      region,
      downsample,
      format,
    });
  };

  return (
    <FxWindow
      title="ImageJ macro runner"
      onClose={() => closeExtWindow('macroRunner')}
      width={440}
      initial={{ x: 400, y: 100 }}
    >
      <form className="fx-dialog-body" onSubmit={(e) => void onRun(e)}>
        <div className="ext-path-row">
          {recentMacros.length > 1 ? (
            <select
              className="fx-combo"
              style={{ flex: 1 }}
              aria-label="Selected ImageJ macro"
              value={picked?.path ?? ''}
              onChange={(e) => void loadMacroPreview(e.target.value)}
            >
              {recentMacros.map((m) => (
                <option key={m.path} value={m.path}>
                  {m.name}
                </option>
              ))}
            </select>
          ) : (
            <input
              type="text"
              className="fx-text"
              readOnly
              value={picked?.name ?? 'No macro selected'}
              title={picked?.path ?? undefined}
              aria-label="Selected ImageJ macro"
            />
          )}
          <button
            type="button"
            className="fx-btn"
            disabled={busy || !pickerOk}
            onClick={() => void pickImageJMacro()}
          >
            Browse...
          </button>
        </div>

        <textarea
          className="ext-macro-preview"
          readOnly
          aria-label="Macro preview"
          value={picked?.preview ?? ''}
          placeholder="No macro selected"
        />

        <div className="fx-grid-form">
          <Check
            checked={includeImage && !!info}
            disabled={!info}
            onChange={(v) => setIncludeImage(v)}
          >
            Send {selectedAnn ? 'selected annotation' : 'current slide'} with macro
          </Check>

          {includeImage && info && (
            <>
              <label>
                <span>Downsample factor</span>
                <input
                  type="number"
                  className="fx-text fx-num"
                  min={1}
                  step={0.5}
                  value={downsample}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v) && v >= 1) setDownsample(v);
                  }}
                />
              </label>
              <label>
                <span>Image format</span>
                <select
                  className="fx-combo"
                  value={format}
                  onChange={(e) => setFormat(e.target.value as ImageJExportFormat)}
                >
                  <option value="tiff">ImageJ TIFF (raw)</option>
                  <option value="png">RGB PNG</option>
                </select>
              </label>
            </>
          )}
        </div>

        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={() => closeExtWindow('macroRunner')}>
            Close
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={!picked || busy}>
            {busy ? 'Running...' : 'Run'}
          </button>
        </div>
      </form>
    </FxWindow>
  );
}
