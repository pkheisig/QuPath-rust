export type Point = [number, number];
export type BBox = [number, number, number, number];

export interface Status {
  version: string;
  commit: string;
  classic_qupath_available: boolean;
  current_project_path: string | null;
  recent_projects: string[];
}

export interface ProjectEntry {
  index: number;
  id: string;
  name: string;
  image_path: string;
  width: number;
  height: number;
  n_channels: number;
  pixel_type: string;
  is_rgb: boolean;
  has_qpdata: boolean;
  qpdata_bytes: number;
  cell_count?: number;
}

export type ClassifierKind = 'composite' | 'rtrees' | 'threshold' | string;

export interface ClassifierRef {
  name: string;
  kind: ClassifierKind;
  path: string;
}

export interface PathClass {
  name: string;
  color: string;
}

export interface Project {
  name: string;
  path: string;
  dir: string;
  entries: ProjectEntry[];
  classifiers: ClassifierRef[];
  classes: PathClass[];
  initial_slide_info?: SlideInfo;
}

export interface PyramidLevel {
  level: number;
  downsample: number;
  width: number;
  height: number;
  tiles_x: number;
  tiles_y: number;
}

export interface ChannelInfo {
  index: number;
  name: string;
  color: string;
  min: number;
  max: number;
  visible: boolean;
}

export interface ClassCount {
  name: string;
  color: string;
  count: number;
}

export interface SlideInfo {
  index: number;
  id: string;
  name: string;
  width: number;
  height: number;
  tile_width: number;
  tile_height: number;
  pixel_width_um: number | null;
  pixel_height_um: number | null;
  n_channels: number;
  n_z: number;
  n_t: number;
  pixel_type: string;
  is_rgb: boolean;
  /** Objective magnification from the image metadata, when known. */
  magnification?: number | null;
  levels: PyramidLevel[];
  overview_level: number;
  channels: ChannelInfo[];
  object_counts: { annotations: number; detections: number; cells: number; total: number };
  class_counts: ClassCount[];
  rtree_ready: boolean;
  dirty: boolean;
  metadata_warning?: string | null;
}

export interface ChannelHistogram {
  index: number;
  name: string;
  min: number;
  max: number;
  p01: number;
  p99: number;
  p999: number;
  mean: number;
  bins: number[];
}

export interface Histograms {
  channels: ChannelHistogram[];
}

export interface VectorCell {
  idx: number;
  kind: 'detection' | 'cell' | 'tile';
  class_name: string | null;
  color: string;
  /** Outline as flat image-space x,y pairs. */
  roi: Float32Array;
  nucleus: Float32Array | null;
}

export interface CellsVector {
  truncated: boolean;
  count: number;
  cells: VectorCell[];
}

export type AnnotationId = string | number;

export interface Annotation {
  id: AnnotationId;
  name: string | null;
  class_name: string | null;
  color: string | null;
  locked: boolean;
  area_px: number;
  rings: Point[][];
  bbox: BBox;
  roi_type?: string;
  z?: number;
  t?: number;
}

export interface AnnotationsResponse {
  annotations: Annotation[];
  object_counts?: { annotations: number; detections: number; cells: number; total: number };
  class_counts?: ClassCount[];
  rtree_ready?: boolean;
  dirty?: boolean;
}

export interface UpdateCheckResult {
  update_available: boolean;
  installed_commit: string;
  remote_commit: string;
  remote_version: string;
  built_at: string;
  artifact_name: string | null;
  download_url: string | null;
  sha256: string | null;
  size_bytes: number;
  can_self_update: boolean;
  error: string | null;
}

export interface UpdateApplyResult {
  ok: boolean;
  restarting: boolean;
  remote_commit: string;
  remote_version: string;
}

/** Annotation mutations answer with whatever changed: one annotation, a deleted id, or the full list. */
export interface AnnotationChange {
  updated_ids?: string[];
  annotation?: Annotation;
  deleted_id?: AnnotationId;
  annotations?: Annotation[];
  object_counts?: { annotations: number; detections: number; cells: number; total: number };
  class_counts?: ClassCount[];
  dirty?: boolean;
  /** threshold-tissue only: 0 means nothing was found and nothing was added. */
  polygons_count?: number;
}

export interface Measurement {
  name: string;
  value: number | string | null;
}

export interface Hit {
  idx: number;
  kind: string;
  name: string | null;
  class_name: string | null;
  color: string | null;
  centroid: Point;
  bbox: BBox;
  measurements: Measurement[];
}

export interface MeasurementTable {
  total: number;
  columns: string[];
  rows: Record<string, string | number | null>[];
}

export interface ClassifyResult {
  classified_count: number;
  elapsed_ms: number;
  class_counts: ClassCount[];
  missing_features: string[] | Record<string, number>;
}

export interface CellDetectParams {
  z?: number;
  t?: number;
  channel: number;
  requested_pixel_size_um: number;
  background_radius_um: number;
  background_by_reconstruction: boolean;
  median_radius_um: number;
  sigma_um: number;
  min_area_um2: number;
  max_area_um2: number;
  threshold: number;
  watershed_post_process: boolean;
  cell_expansion_um: number;
  include_nuclei: boolean;
  smooth_boundaries: boolean;
  make_measurements: boolean;
  measurement_schema: 'classic' | 'extended';
  annotation_ids?: string[];
  region?: [number, number, number, number];
  replace_existing?: boolean;
}

export interface CellDetectResult {
  ok: boolean;
  detected_count: number;
  elapsed_ms: number;
  t_fetch_ms: number;
  t_detect_ms: number;
  t_store_ms: number;
  tiles_processed: number;
  downsample: number;
  object_counts?: { annotations: number; detections: number; cells: number; total: number };
  class_counts?: ClassCount[];
  dirty?: boolean;
}

export interface SaveResult {
  ok: boolean;
  dirty?: boolean;
  saved_path: string;
  elapsed_ms: number;
}

export type RoiType = 'polygon' | 'rectangle' | 'ellipse' | 'line' | 'polyline' | 'points' | 'brush';

export type AnnotationAction =
  | { action: 'inverse'; id: string }
  | {
      action: 'add';
      roi_type: RoiType;
      rings: Point[][];
      class_name: string | null;
      name?: string | null;
      color?: number;
      locked?: boolean;
      hole_flags?: boolean[];
      z: number;
      t: number;
      brush_path?: Point[];
      brush_radius_px?: number;
    }
  | {
      action: 'subtract_artefact';
      target_id?: string;
      roi_type: 'brush' | 'polygon';
      rings: Point[][];
      z: number;
      t: number;
      brush_path?: Point[];
      brush_radius_px?: number;
    }
  | {
      action: 'update';
      id: AnnotationId;
      rings?: Point[][];
      roi_type?: RoiType;
      hole_flags?: boolean[];
      color?: number;
      locked?: boolean;
      class_name?: string | null;
      name?: string | null;
    }
  | { action: 'delete'; id: AnnotationId };
