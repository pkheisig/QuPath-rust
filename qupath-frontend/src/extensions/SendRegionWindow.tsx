import { useMemo, useState } from 'react';
import { FxWindow } from '../components/FxWindow';
import { formatBytes, formatInt } from '../components/ui';
import { useStore } from '../state/store';
import { bboxToRegion, estimateRegionOutput, findSelectedAnnotation } from './logic';
import { closeExtWindow, sendRegionToImageJ, useExtStore } from './store';
import type { ImageJExportFormat } from './types';

type RegionScope = 'annotation' | 'full';

export function SendRegionWindow() {
  const info = useStore((s) => s.info);
  const annotations = useStore((s) => s.annotations);
  const selectedId = useStore((s) => s.selectedAnnotation);
  const busy = useExtStore((s) => s.busyAction !== null);

  const selectedAnn = useMemo(
    () => findSelectedAnnotation(annotations, selectedId),
    [annotations, selectedId],
  );

  const [scope, setScope] = useState<RegionScope>(selectedAnn ? 'annotation' : 'full');
  const [downsample, setDownsample] = useState(selectedAnn ? 1 : 4);
  const [format, setFormat] = useState<ImageJExportFormat>('tiff');

  if (!info) return null;

  const effectiveScope: RegionScope = scope === 'annotation' && selectedAnn ? 'annotation' : 'full';
  const region: [number, number, number, number] =
    effectiveScope === 'annotation' && selectedAnn
      ? bboxToRegion(selectedAnn.bbox, info.width, info.height)
      : [0, 0, info.width, info.height];

  const est = estimateRegionOutput(info, region, downsample, format);

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const ok = await sendRegionToImageJ({
      region: effectiveScope === 'annotation' ? region : undefined,
      downsample: est.effectiveDownsample,
      format,
    });
    if (ok) closeExtWindow('sendRegion');
  };

  return (
    <FxWindow
      title="Send region to ImageJ"
      onClose={() => closeExtWindow('sendRegion')}
      width={340}
      initial={{ x: 420, y: 110 }}
      resizable={false}
    >
      <form className="fx-dialog-body fx-grid-form" onSubmit={(e) => void onSubmit(e)}>
        <label>
          <span>Region</span>
          <select
            className="fx-combo"
            value={effectiveScope}
            onChange={(e) => setScope(e.target.value as RegionScope)}
          >
            <option value="annotation" disabled={!selectedAnn}>
              {selectedAnn ? `Selected annotation (${selectedAnn.name ?? selectedAnn.class_name ?? 'ROI'})` : 'Selected annotation'}
            </option>
            <option value="full">Full slide</option>
          </select>
        </label>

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
          <span>Format</span>
          <select
            className="fx-combo"
            value={format}
            onChange={(e) => setFormat(e.target.value as ImageJExportFormat)}
          >
            <option value="tiff">ImageJ TIFF (raw)</option>
            <option value="png">RGB PNG</option>
          </select>
        </label>

        <div className="ext-summary fx-dim">
          <span>
            {formatInt(est.outWidth)} × {formatInt(est.outHeight)} px, {est.channels} ch
          </span>
          <span>
            {formatBytes(est.estimatedBytes)}
            {est.clamped ? ` (${est.effectiveDownsample.toFixed(1)}×)` : ''}
          </span>
        </div>

        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={() => closeExtWindow('sendRegion')}>
            Cancel
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy}>
            {busy ? 'Sending...' : 'Send'}
          </button>
        </div>
      </form>
    </FxWindow>
  );
}
