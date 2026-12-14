import { ApiError } from '../api/client';
import type {
  ClassicLaunchMode,
  ClearAppTarget,
  ExtensionAppTarget,
  ExtensionsStatus,
  ImageJExportRequest,
  ImageJExportResult,
  ImageJLaunchResult,
  ImageJRunMacroRequest,
  ImageJRunMacroResult,
  OpenClassicResult,
  PickedMacro,
} from './types';

export class ExtensionApiError extends ApiError {
  readonly code: string | null;
  constructor(message: string, status: number, code: string | null = null) {
    super(message, status);
    this.code = code;
  }
}

async function parseError(res: Response): Promise<ExtensionApiError> {
  let message = `${res.status} ${res.statusText}`;
  let code: string | null = null;
  try {
    const text = await res.text();
    if (text) {
      try {
        const body = JSON.parse(text) as { error?: string; message?: string; code?: string };
        message = body.error ?? body.message ?? text;
        code = typeof body.code === 'string' ? body.code : null;
      } catch {
        message = text.slice(0, 240);
      }
    }
  } catch {
    /* keep status line */
  }
  return new ExtensionApiError(message, res.status, code);
}

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

async function postJson<T>(url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? '{}' : JSON.stringify(body),
  });
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

export const extensionsApi = {
  status: () => getJson<ExtensionsStatus>('/api/extensions/status'),

  pickApp: (target: ExtensionAppTarget) =>
    postJson<{ ok: boolean; cancelled: boolean; status?: ExtensionsStatus }>(
      '/api/extensions/pick-app',
      { target },
    ),

  clearApp: (target: ClearAppTarget) =>
    postJson<{ ok: boolean; status: ExtensionsStatus }>('/api/extensions/clear-app', { target }),

  pickPluginsDir: () =>
    postJson<{ ok: boolean; cancelled: boolean; plugins_dir?: string; status?: ExtensionsStatus }>(
      '/api/extensions/pick-plugins-dir',
      {},
    ),

  openClassic: (mode: ClassicLaunchMode, slideIndex?: number) =>
    postJson<OpenClassicResult>('/api/extensions/open-classic', {
      mode,
      slide_index: slideIndex !== undefined && slideIndex >= 0 ? slideIndex : undefined,
    }),

  launchImageJ: () => postJson<ImageJLaunchResult>('/api/extensions/imagej/launch', {}),

  sendRegion: (req: ImageJExportRequest) =>
    postJson<ImageJExportResult>('/api/extensions/imagej/send-region', req),

  sendSnapshot: (req: ImageJExportRequest) =>
    postJson<ImageJExportResult>('/api/extensions/imagej/send-snapshot', req),

  pickMacro: () =>
    postJson<{ ok: boolean; cancelled: boolean; macro?: PickedMacro; status?: ExtensionsStatus }>(
      '/api/extensions/imagej/pick-macro',
      {},
    ),

  macroPreview: (macroPath: string) =>
    postJson<{ ok: boolean; macro: PickedMacro }>('/api/extensions/imagej/macro-preview', {
      macro_path: macroPath,
    }),

  runMacro: (req: ImageJRunMacroRequest) =>
    postJson<ImageJRunMacroResult>('/api/extensions/imagej/run-macro', req),
};
