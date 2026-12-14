import type { Camera, Viewport } from '../viewer/camera';

export type PixelRuleOp = '>=' | '<';
export type PixelCombineMode = 'all' | 'any';

export interface PixelRule {
  id: string;
  channel: number;
  op: PixelRuleOp;
  threshold: number;
}

export interface PixelClassTarget {
  /** `null` represents `Ignore*` (transparent / uncolored). */
  name: string | null;
  color: string;
}

export interface PixelClassifierConfig {
  rules: PixelRule[];
  combine: PixelCombineMode;
  sigma: number;
  above: PixelClassTarget;
  below: PixelClassTarget;
  opacity: number;
}

export interface PixelPreviewStats {
  matchedPixels: number;
  belowPixels: number;
  totalPixels: number;
  sampleWidth: number;
  sampleHeight: number;
  effectiveDownsample: number;
  source: 'viewport' | 'overview';
}

export type ConnectionMethod = 'knn' | 'mutual_nn' | 'radius';
export type ConnectionClassMode = 'all' | 'same' | 'different';

export interface ConnectionsConfig {
  method: ConnectionMethod;
  k: number;
  maxDistance: number;
  classMode: ConnectionClassMode;
  color: string;
  lineWidth: number;
}

export interface ConnectionsResponse {
  derived: true;
  method: ConnectionMethod;
  k: number;
  max_distance: number;
  unit: 'um' | 'px';
  calibrated: boolean;
  class_mode: ConnectionClassMode;
  z: number;
  t: number;
  viewport_object_count: number;
  edge_count: number;
  truncated_objects: boolean;
  truncated_edges: boolean;
  max_objects_limit: number;
  max_edges_limit: number;
  mean_distance: number | null;
  max_observed_distance: number | null;
  /** Flat `[x1, y1, x2, y2, ...]` in full-resolution image pixels. */
  segments: number[];
}

export interface LayerOverlayProps {
  camera: Camera;
  viewport: Viewport;
  subscribeCamera: (fn: (cam: Camera, vp: Viewport) => void) => () => void;
}

export interface LayerToolbarState {
  connections: boolean;
  pixelClassification: boolean;
}
