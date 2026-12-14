import type { Annotation, BBox, SlideInfo } from '../api/types';
import type { MenuEntry } from '../components/Toolbar';
import type { ExtensionsStatus, ImageJExportFormat } from './types';

export const MAX_REGION_DIM = 4096;
export const MAX_SNAPSHOT_DIM = 2048;

export interface RegionEstimate {
  region: [number, number, number, number];
  outWidth: number;
  outHeight: number;
  effectiveDownsample: number;
  channels: number;
  estimatedBytes: number;
  clamped: boolean;
}

/** Convert an annotation `[minX, minY, maxX, maxY]` bbox into `[x, y, w, h]` clamped to slide bounds. */
export function bboxToRegion(bbox: BBox, slideWidth: number, slideHeight: number): [number, number, number, number] {
  const sw = Math.max(1, Math.round(slideWidth));
  const sh = Math.max(1, Math.round(slideHeight));
  const x = Math.max(0, Math.min(sw - 1, Math.floor(bbox[0])));
  const y = Math.max(0, Math.min(sh - 1, Math.floor(bbox[1])));
  const x2 = Math.max(x + 1, Math.min(sw, Math.ceil(bbox[2])));
  const y2 = Math.max(y + 1, Math.min(sh, Math.ceil(bbox[3])));
  return [x, y, x2 - x, y2 - y];
}

export function findSelectedAnnotation(
  annotations: readonly Annotation[],
  selectedId: string | null,
): Annotation | null {
  if (!selectedId) return null;
  return annotations.find((a) => String(a.id) === selectedId) ?? null;
}

export function bytesPerPixelSample(pixelType: string | undefined): number {
  const p = (pixelType ?? '').toLowerCase();
  if (p.includes('16')) return 2;
  if (p.includes('32') || p.includes('float') || p.includes('64')) return 4;
  return 1;
}

export function estimateRegionOutput(
  info: Pick<SlideInfo, 'width' | 'height' | 'n_channels' | 'pixel_type' | 'is_rgb'>,
  region: [number, number, number, number],
  requestedDownsample: number,
  format: ImageJExportFormat,
): RegionEstimate {
  const maxDim = format === 'png' ? MAX_SNAPSHOT_DIM : MAX_REGION_DIM;
  const rw = Math.max(1, Math.round(region[2]));
  const rh = Math.max(1, Math.round(region[3]));
  const req = Number.isFinite(requestedDownsample) && requestedDownsample >= 1 ? requestedDownsample : 1;
  const minDs = Math.max(1, Math.max(rw, rh) / maxDim);
  const effDs = Math.max(req, minDs);
  const outWidth = Math.max(1, Math.min(maxDim, Math.round(rw / effDs)));
  const outHeight = Math.max(1, Math.min(maxDim, Math.round(rh / effDs)));
  const channels = format === 'png' ? 3 : info.is_rgb ? 3 : Math.max(1, info.n_channels);
  const bps = format === 'png' ? 1 : bytesPerPixelSample(info.pixel_type);
  return {
    region: [Math.round(region[0]), Math.round(region[1]), rw, rh],
    outWidth,
    outHeight,
    effectiveDownsample: effDs,
    channels,
    estimatedBytes: outWidth * outHeight * channels * bps,
    clamped: effDs > req + 1e-6,
  };
}

export function formatShortPath(p: string | null | undefined): string {
  if (!p) return 'Not installed';
  return p;
}

export function imagejDisplayName(status: ExtensionsStatus | null): string {
  return status?.imagej.kind === 'fiji' ? 'Fiji' : 'ImageJ';
}

export interface ExtensionsMenuHandlers {
  hasProject: boolean;
  hasSlide: boolean;
  busy: boolean;
  onOpenProjectClassic: () => void;
  onOpenGroovyClassic: () => void;
  onLaunchClassic: () => void;
  onShowImageJ: () => void;
  onOpenSendRegion: () => void;
  onSendSnapshot: () => void;
  onOpenMacroRunner: () => void;
  onSetPluginsDir: () => void;
  onOpenSetup: () => void;
}

export function buildExtensionsMenu(h: ExtensionsMenuHandlers): MenuEntry[] {
  return [
    {
      label: 'Open project in Classic QuPath',
      disabled: !h.hasProject || h.busy,
      onClick: h.onOpenProjectClassic,
    },
    {
      label: 'Open in Classic for Groovy scripting',
      disabled: !h.hasProject || h.busy,
      onClick: h.onOpenGroovyClassic,
    },
    {
      label: 'Launch Classic QuPath',
      disabled: h.busy,
      onClick: h.onLaunchClassic,
    },
    {},
    {
      label: 'Show ImageJ',
      disabled: h.busy,
      onClick: h.onShowImageJ,
    },
    {
      label: 'Send region to ImageJ...',
      disabled: !h.hasSlide || h.busy,
      onClick: h.onOpenSendRegion,
    },
    {
      label: 'Send snapshot to ImageJ',
      disabled: !h.hasSlide || h.busy,
      onClick: h.onSendSnapshot,
    },
    {
      label: 'ImageJ macro runner...',
      disabled: h.busy,
      onClick: h.onOpenMacroRunner,
    },
    {
      label: 'Set ImageJ plugins directory...',
      disabled: h.busy,
      onClick: h.onSetPluginsDir,
    },
    {},
    {
      label: 'Configure external tools...',
      onClick: h.onOpenSetup,
    },
  ];
}

export interface ImageJMenuHandlers {
  hasSlide: boolean;
  busy: boolean;
  onShowImageJ: () => void;
  onOpenSendRegion: () => void;
  onSendSnapshot: () => void;
  onSetPluginsDir: () => void;
  onOpenMacroRunner: () => void;
  onConfigureImageJ: () => void;
}

export function buildImageJMenu(h: ImageJMenuHandlers): MenuEntry[] {
  return [
    {
      label: 'Show ImageJ',
      disabled: h.busy,
      onClick: h.onShowImageJ,
    },
    {
      label: 'Send region to ImageJ',
      disabled: !h.hasSlide || h.busy,
      onClick: h.onOpenSendRegion,
    },
    {
      label: 'Send snapshot to ImageJ',
      disabled: !h.hasSlide || h.busy,
      onClick: h.onSendSnapshot,
    },
    {},
    {
      label: 'Set plugins directory',
      disabled: h.busy,
      onClick: h.onSetPluginsDir,
    },
    {},
    {
      label: 'ImageJ macro runner',
      disabled: h.busy,
      onClick: h.onOpenMacroRunner,
    },
    {},
    {
      label: 'Configure ImageJ...',
      onClick: h.onConfigureImageJ,
    },
  ];
}
