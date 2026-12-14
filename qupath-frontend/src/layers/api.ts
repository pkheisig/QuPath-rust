import { ApiError, api, fetchBinary } from '../api/client';
import type { ImageRect } from '../viewer/camera';
import { decodeRaw, type RawImage } from '../viewer/rawFormat';
import type { RawViewportPlan } from './pixelMath';
import type { ConnectionClassMode, ConnectionMethod, ConnectionsResponse } from './types';

function qs(params: Record<string, string | number | boolean | null | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === null || v === undefined) continue;
    sp.set(k, String(v));
  }
  return sp.toString();
}

export interface ConnectionsQuery {
  rect: ImageRect;
  z: number;
  t: number;
  method: ConnectionMethod;
  k: number;
  maxDistance: number;
  unit: 'um' | 'px';
  classMode: ConnectionClassMode;
  hiddenClasses: string[];
}

export async function fetchConnections(
  slideIndex: number,
  q: ConnectionsQuery,
  signal?: AbortSignal,
): Promise<ConnectionsResponse> {
  const query = qs({
    min_x: Math.floor(q.rect.minX),
    min_y: Math.floor(q.rect.minY),
    max_x: Math.ceil(q.rect.maxX),
    max_y: Math.ceil(q.rect.maxY),
    z: q.z,
    t: q.t,
    method: q.method,
    k: q.k,
    max_distance: q.maxDistance,
    unit: q.unit,
    class_mode: q.classMode,
    hidden_classes: q.hiddenClasses.length > 0 ? q.hiddenClasses.join(',') : undefined,
  });
  const res = await fetch(`/api/slide/${slideIndex}/layers/connections?${query}`, { signal });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const txt = await res.text();
      if (txt) {
        try {
          const parsed = JSON.parse(txt) as { error?: string; message?: string };
          msg = parsed.error ?? parsed.message ?? txt;
        } catch {
          msg = txt.slice(0, 200);
        }
      }
    } catch {
      /* keep status line */
    }
    throw new ApiError(msg, res.status);
  }
  return (await res.json()) as ConnectionsResponse;
}

export async function fetchRawPixels(
  slideIndex: number,
  z: number,
  t: number,
  channels: number[],
  plan: RawViewportPlan,
  signal?: AbortSignal,
): Promise<RawImage> {
  const url =
    plan.kind === 'viewport'
      ? api.viewportRawUrl(slideIndex, {
          level: plan.level,
          x: plan.x,
          y: plan.y,
          w: plan.w,
          h: plan.h,
          outW: plan.outW,
          outH: plan.outH,
          z,
          t,
          channels,
        })
      : api.overviewUrl(slideIndex, z, t, channels, { maxDim: plan.maxDim, f16: true });
  const { buffer } = await fetchBinary(url, signal);
  return decodeRaw(buffer);
}
