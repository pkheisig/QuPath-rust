export type ExtensionAppTarget = 'classic_qupath' | 'imagej';
export type ClearAppTarget = ExtensionAppTarget | 'plugins_dir';
export type ClassicLaunchMode = 'project' | 'groovy' | 'launch';
export type ImageJExportFormat = 'tiff' | 'png';

export interface ClassicQuPathStatus {
  installed: boolean;
  path: string | null;
  source: 'configured' | 'env' | 'bundled' | 'auto' | 'none';
  version_hint: string | null;
  configured_path: string | null;
}

export interface ImageJStatus {
  installed: boolean;
  path: string | null;
  kind: 'fiji' | 'imagej' | null;
  source: 'configured' | 'env' | 'auto' | 'none';
  configured_path: string | null;
  plugins_dir: string | null;
  plugins_dir_configured: string | null;
  plugins_dir_exists: boolean;
}

export interface ExtensionsProjectStatus {
  open: boolean;
  name: string | null;
  path: string | null;
  is_standalone: boolean;
  has_dirty_slides: boolean;
  entry_count: number;
}

export interface ApprovedMacroRef {
  path: string;
  name: string;
}

export interface PickedMacro extends ApprovedMacroRef {
  size_bytes: number;
  preview: string;
}

export interface SetupHints {
  classic_url: string;
  classic_hint: string;
  imagej_url: string;
  imagej_hint: string;
}

export interface ExtensionsStatus {
  platform: 'macos' | 'windows' | 'linux';
  native_picker_available: boolean;
  classic_qupath: ClassicQuPathStatus;
  imagej: ImageJStatus;
  project: ExtensionsProjectStatus;
  approved_macros: ApprovedMacroRef[];
  export_dir: string;
  setup_hints: SetupHints;
}

export interface ImageJChannelSpec {
  index: number;
  min: number;
  max: number;
  color: string;
  visible: boolean;
}

export interface ImageJExportRequest {
  slide_index: number;
  region?: [number, number, number, number];
  downsample?: number;
  max_dim?: number;
  z?: number;
  t?: number;
  channels?: ImageJChannelSpec[];
  raw_channels?: number[];
  gamma?: number;
  invert?: boolean;
  grayscale?: boolean;
  format?: ImageJExportFormat;
  launch?: boolean;
}

export interface ImageJExportResult {
  ok: boolean;
  export_path: string;
  width: number;
  height: number;
  channels: number;
  downsample: number;
  format: ImageJExportFormat;
  launched: boolean;
  executable: string | null;
}

export interface OpenClassicResult {
  ok: boolean;
  mode: ClassicLaunchMode;
  executable: string;
  project_path: string | null;
  slide_name: string | null;
}

export interface ImageJLaunchResult {
  ok: boolean;
  executable: string;
  kind: 'fiji' | 'imagej';
  plugins_dir: string | null;
}

export interface ImageJRunMacroRequest extends ImageJExportRequest {
  macro_path: string;
  include_image: boolean;
}

export interface ImageJRunMacroResult {
  ok: boolean;
  executable: string;
  macro_path: string;
  export_path: string | null;
}
