import type { Project, SlideInfo } from '../api/types';

export class ProjectApiError extends Error {
  readonly status: number;
  readonly code?: string;
  constructor(message: string, status: number, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export interface PickFolderResult {
  cancelled: boolean;
  unavailable?: boolean;
  path?: string;
}

export interface PickImagesResult {
  cancelled: boolean;
  unavailable?: boolean;
  paths?: string[];
}

export interface InspectedImage {
  path: string;
  series: number;
  series_count: number;
  name: string;
  width: number;
  height: number;
  n_channels: number;
  pixel_type: string;
  is_rgb: boolean;
  duplicate: boolean;
  existing_entry_id: string | null;
}

export interface ImageErrorItem {
  path: string;
  series?: number;
  error: string;
}

export interface InspectImagesResult {
  items: InspectedImage[];
  errors: ImageErrorItem[];
}

export interface AddedImageItem {
  entry_id: string;
  index: number;
  name: string;
  path: string;
  series: number;
}

export interface SkippedDuplicateItem {
  path: string;
  series: number;
  name: string;
  existing_entry_id?: string;
  reason?: string;
}

export interface AddImagesResult {
  added: AddedImageItem[];
  skipped_duplicates: SkippedDuplicateItem[];
  errors: ImageErrorItem[];
  project: Project | null;
}

function hexColor(v: unknown): string {
  if (typeof v === 'string') return v;
  if (typeof v !== 'number') return '#ffffff';
  return `#${((v >>> 0) & 0xffffff).toString(16).padStart(6, '0')}`;
}

function withColor<T extends { color: unknown }>(o: T): T {
  return { ...o, color: hexColor(o.color) };
}

function normSlideInfo(i: SlideInfo): SlideInfo {
  return {
    ...i,
    channels: i.channels.map(withColor),
    class_counts: (i.class_counts ?? []).map(withColor),
  };
}

export function normProject(p: Project): Project {
  return {
    ...p,
    classes: Array.isArray(p.classes) ? p.classes.map(withColor) : [],
    initial_slide_info: p.initial_slide_info ? normSlideInfo(p.initial_slide_info) : undefined,
  };
}

export function isEditableProject(project: Project | null): boolean {
  return !!project && /\.qpproj$/i.test(project.path);
}

async function postProjectJson<T>(url: string, body: unknown = {}): Promise<T> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    let code: string | undefined;
    try {
      const text = await res.text();
      if (text) {
        try {
          const parsed = JSON.parse(text) as { error?: string; message?: string; code?: string };
          message = parsed.error ?? parsed.message ?? text;
          code = parsed.code;
        } catch {
          message = text.slice(0, 240);
        }
      }
    } catch {
      /* keep status text */
    }
    throw new ProjectApiError(message, res.status, code);
  }
  return (await res.json()) as T;
}

export const projectEditApi = {
  pickFolder: (startDir?: string) =>
    postProjectJson<PickFolderResult>('/api/project/pick-folder', startDir ? { start_dir: startDir } : {}),

  createProject: (dir: string) =>
    postProjectJson<Project>('/api/project/create', { dir }).then(normProject),

  pickImages: (startDir?: string) =>
    postProjectJson<PickImagesResult>('/api/project/pick-images', startDir ? { start_dir: startDir } : {}),

  inspectImages: (paths: string[]) =>
    postProjectJson<InspectImagesResult>('/api/project/inspect-images', { paths }),

  addImages: (payload: {
    images: { path: string; series: number; name?: string }[];
    duplicate_policy: 'skip' | 'allow';
  }) =>
    postProjectJson<AddImagesResult>('/api/project/add-images', payload).then((r) => ({
      ...r,
      project: r.project ? normProject(r.project) : null,
    })),
};
