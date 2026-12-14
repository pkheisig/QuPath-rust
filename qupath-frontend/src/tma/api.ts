import { ApiError } from '../api/client';
import type { TmaGetResponse, TmaGrid, TmaMeasurementsResponse, TmaSaveResponse } from './types';

export interface TmaBinding {
  projectPath: string;
  entryId: string;
}

async function readFailure(res: Response): Promise<ApiError> {
  let message = `${res.status} ${res.statusText}`;
  try {
    const text = await res.text();
    if (text) {
      try {
        const body = JSON.parse(text) as { error?: string; message?: string };
        message = body.error ?? body.message ?? text;
      } catch {
        message = text.slice(0, 240);
      }
    }
  } catch {
    /* keep status line */
  }
  return new ApiError(message, res.status);
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw await readFailure(res);
  return (await res.json()) as T;
}

async function getText(url: string, signal?: AbortSignal): Promise<string> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw await readFailure(res);
  return await res.text();
}

async function postJson<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw await readFailure(res);
  return (await res.json()) as T;
}

const base = (idx: number) => `/api/slide/${idx}/tma`;

function withQuery(url: string, params: Record<string, string | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== '') sp.set(k, v);
  }
  const qs = sp.toString();
  return qs ? `${url}?${qs}` : url;
}

export const tmaApi = {
  get: (idx: number, signal?: AbortSignal, binding?: TmaBinding) =>
    getJson<TmaGetResponse>(
      withQuery(base(idx), {
        project_path: binding?.projectPath,
        entry_id: binding?.entryId,
      }),
      signal,
    ),

  save: (idx: number, grid: TmaGrid | null, binding: TmaBinding, signal?: AbortSignal) =>
    postJson<TmaSaveResponse>(
      base(idx),
      {
        grid,
        project_path: binding.projectPath,
        entry_id: binding.entryId,
      },
      signal,
    ),

  measurements: (
    idx: number,
    opts?: { includeMissing?: boolean; search?: string },
    signal?: AbortSignal,
    binding?: TmaBinding,
  ) =>
    getJson<TmaMeasurementsResponse>(
      withQuery(`${base(idx)}/measurements`, {
        include_missing: opts?.includeMissing === false ? '0' : undefined,
        search: opts?.search?.trim() || undefined,
        project_path: binding?.projectPath,
        entry_id: binding?.entryId,
      }),
      signal,
    ),

  exportCsvUrl: (idx: number, includeMissing = true, binding?: TmaBinding) =>
    withQuery(`${base(idx)}/export-csv`, {
      include_missing: includeMissing ? undefined : '0',
      project_path: binding?.projectPath,
      entry_id: binding?.entryId,
    }),

  exportCsv: (idx: number, includeMissing = true, binding?: TmaBinding, signal?: AbortSignal) =>
    getText(tmaApi.exportCsvUrl(idx, includeMissing, binding), signal),

  exportQptmaUrl: (idx: number, binding?: TmaBinding) =>
    withQuery(`${base(idx)}/export-qptma`, {
      project_path: binding?.projectPath,
      entry_id: binding?.entryId,
    }),

  exportQptma: (idx: number, binding?: TmaBinding, signal?: AbortSignal) =>
    getText(tmaApi.exportQptmaUrl(idx, binding), signal),

  importQptma: (
    idx: number,
    content: string,
    z: number,
    t: number,
    binding: TmaBinding,
    signal?: AbortSignal,
  ) =>
    postJson<TmaSaveResponse>(
      `${base(idx)}/import-qptma`,
      {
        content,
        z,
        t,
        project_path: binding.projectPath,
        entry_id: binding.entryId,
      },
      signal,
    ),
};
