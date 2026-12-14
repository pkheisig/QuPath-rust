import type { BBox } from '../api/types';

export const TMA_SCHEMA_VERSION = 1;
export const TMA_KEY_CASE_ID = 'Case ID';
export const TMA_LEGACY_KEY_UNIQUE_ID = 'Unique ID';
export const TMA_KEY_NOTE = 'Note';

export interface TmaLabelConfig {
  h_labels: string;
  v_labels: string;
  row_first: boolean;
  diameter_px?: number | null;
}

export interface TmaCore {
  id: string;
  name: string;
  /** Center X in full-resolution image pixels. */
  x: number;
  /** Center Y in full-resolution image pixels. */
  y: number;
  /** Horizontal diameter (ROI bounds width) in full-resolution image pixels. */
  diameter_x: number;
  /** Vertical diameter (ROI bounds height) in full-resolution image pixels. */
  diameter_y: number;
  z: number;
  t: number;
  missing: boolean;
  case_id: string | null;
  metadata: Record<string, string>;
}

export interface TmaGrid {
  schema_version: number;
  grid_width: number;
  grid_height: number;
  cores: TmaCore[];
  label_config?: TmaLabelConfig | null;
}

export interface TmaGetResponse {
  grid: TmaGrid | null;
  storage_path: string | null;
  source: 'sidecar' | 'none';
}

export interface TmaSaveResponse {
  ok: boolean;
  grid: TmaGrid | null;
  storage_path: string | null;
}

export interface TmaMeasurementRow {
  id: string;
  name: string;
  row: number;
  column: number;
  missing: boolean;
  centroid_x_px: number;
  centroid_y_px: number;
  values: Record<string, string | number | null>;
}

export interface TmaMeasurementsResponse {
  total: number;
  present_count: number;
  missing_count: number;
  calibrated: boolean;
  columns: string[];
  rows: TmaMeasurementRow[];
}

export type TmaRepositionMode = 'none' | 'core' | 'grid';

export type TmaWindowName = 'specify' | 'relabel' | 'editor' | 'measurements';

export interface TmaCreateOptions {
  hLabels: string;
  vLabels: string;
  rowFirst: boolean;
  diameterPx: number;
  region: BBox;
  z?: number;
  t?: number;
}
