import type { Annotation, Point } from '../api/types';
import { clampPoint, classifyRings } from '../viewer/geometry';
import { type RoiKind, isOpenRoi, isPointRoi, resolveRoiType } from '../viewer/roiTypes';

export interface GeoJsonExportMeta {
  z: number;
  t: number;
}

function closeRing(ring: Point[]): Point[] {
  if (ring.length === 0) return [];
  const first = ring[0];
  const last = ring[ring.length - 1];
  if (first[0] === last[0] && first[1] === last[1]) return ring.slice();
  return [...ring, [first[0], first[1]]];
}

function hexToRgbArray(hex: string | null): [number, number, number] | null {
  if (!hex) return null;
  const clean = hex.trim().replace('#', '');
  if (clean.length < 6) return null;
  const n = Number.parseInt(clean.slice(0, 6), 16);
  if (!Number.isFinite(n)) return null;
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function rgbArrayToHex(rgb: unknown): string | null {
  if (Array.isArray(rgb) && rgb.length >= 3) {
    const r = Math.max(0, Math.min(255, Math.round(Number(rgb[0]))));
    const g = Math.max(0, Math.min(255, Math.round(Number(rgb[1]))));
    const b = Math.max(0, Math.min(255, Math.round(Number(rgb[2]))));
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return `#${((r << 16) | (g << 8) | b).toString(16).padStart(6, '0')}`;
    }
  }
  return null;
}

function argbIntToHex(v: number): string {
  return `#${((v >>> 0) & 0xffffff).toString(16).padStart(6, '0')}`;
}

export interface GeoJsonFeature {
  type: 'Feature';
  id: string;
  geometry:
    | { type: 'Point'; coordinates: Point }
    | { type: 'MultiPoint'; coordinates: Point[] }
    | { type: 'LineString'; coordinates: Point[] }
    | { type: 'Polygon'; coordinates: Point[][] }
    | { type: 'MultiPolygon'; coordinates: Point[][][] };
  properties: Record<string, unknown>;
}

export interface GeoJsonFeatureCollection {
  type: 'FeatureCollection';
  features: GeoJsonFeature[];
}

/**
 * Serialize annotations into QuPath-compatible GeoJSON.
 * Preserves true geometry types: `Point`/`MultiPoint` for points, `LineString` for lines/polylines,
 * and `Polygon`/`MultiPolygon` with proper exterior + interior hole nesting for area ROIs.
 */
export function annotationsToGeoJson(annotations: Annotation[], meta: GeoJsonExportMeta): GeoJsonFeatureCollection {
  const features: GeoJsonFeature[] = [];

  for (const a of annotations) {
    const kind = resolveRoiType(a);
    let geometry: GeoJsonFeature['geometry'] | null = null;

    if (isPointRoi(kind)) {
      const pts = a.rings.flat();
      if (pts.length === 1) {
        geometry = { type: 'Point', coordinates: [pts[0][0], pts[0][1]] };
      } else if (pts.length > 1) {
        geometry = { type: 'MultiPoint', coordinates: pts.map(([x, y]) => [x, y]) };
      }
    } else if (isOpenRoi(kind)) {
      const pts = a.rings[0] ?? [];
      if (pts.length >= 2) {
        geometry = { type: 'LineString', coordinates: pts.map(([x, y]) => [x, y]) };
      }
    } else {
      const { grouped } = classifyRings(a.rings);
      if (grouped.length === 1) {
        const g = grouped[0];
        geometry = {
          type: 'Polygon',
          coordinates: [closeRing(g.exterior), ...g.holes.map(closeRing)],
        };
      } else if (grouped.length > 1) {
        geometry = {
          type: 'MultiPolygon',
          coordinates: grouped.map((g) => [closeRing(g.exterior), ...g.holes.map(closeRing)]),
        };
      }
    }

    if (!geometry) continue;

    const props: Record<string, unknown> = {
      objectType: 'annotation',
      roiType: kind,
      isLocked: a.locked,
      plane: { c: -1, z: meta.z, t: meta.t },
    };
    if (a.name) props.name = a.name;
    if (a.class_name) {
      const rgb = hexToRgbArray(a.color);
      props.classification = rgb ? { name: a.class_name, color: rgb } : { name: a.class_name };
    } else if (a.color) {
      const rgb = hexToRgbArray(a.color);
      if (rgb) props.color = rgb;
    }

    features.push({
      type: 'Feature',
      id: String(a.id),
      geometry,
      properties: props,
    });
  }

  return { type: 'FeatureCollection', features };
}

export interface ImportedAnnotation {
  roiType: RoiKind;
  rings: Point[][];
  holes: Point[][];
  name: string | null;
  className: string | null;
  color: string | null;
  locked: boolean;
}

function parsePoint(raw: unknown, w: number, h: number): Point | null {
  if (!Array.isArray(raw) || raw.length < 2) return null;
  const x = Number(raw[0]);
  const y = Number(raw[1]);
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return clampPoint([x, y], w, h);
}

function parseRing(raw: unknown, w: number, h: number, dropClosing: boolean): Point[] {
  if (!Array.isArray(raw)) return [];
  const pts: Point[] = [];
  for (const item of raw) {
    const p = parsePoint(item, w, h);
    if (p) pts.push(p);
  }
  if (dropClosing && pts.length > 3) {
    const f = pts[0];
    const l = pts[pts.length - 1];
    if (f[0] === l[0] && f[1] === l[1]) pts.pop();
  }
  return pts;
}

/**
 * Parse a GeoJSON `FeatureCollection`, `Feature`, or raw `Geometry` into annotations clamped to
 * image bounds, preserving non-area ROI types (`Point`/`MultiPoint`/`LineString`).
 */
export function parseGeoJsonAnnotations(text: string, imageWidth: number, imageHeight: number): ImportedAnnotation[] {
  const parsed = JSON.parse(text) as Record<string, unknown>;
  const featureList: Record<string, unknown>[] = [];
  if (parsed.type === 'FeatureCollection' && Array.isArray(parsed.features)) {
    for (const f of parsed.features) {
      if (f && typeof f === 'object') featureList.push(f as Record<string, unknown>);
    }
  } else if (parsed.type === 'Feature') {
    featureList.push(parsed);
  } else if (typeof parsed.type === 'string' && 'coordinates' in parsed) {
    featureList.push({ type: 'Feature', geometry: parsed, properties: {} });
  } else {
    throw new Error('Unsupported GeoJSON structure');
  }

  const out: ImportedAnnotation[] = [];
  for (const f of featureList) {
    const geom = f.geometry as Record<string, unknown> | null | undefined;
    if (!geom || typeof geom !== 'object' || typeof geom.type !== 'string') continue;
    const props = (f.properties && typeof f.properties === 'object' ? f.properties : {}) as Record<string, unknown>;
    const name = typeof props.name === 'string' && props.name.trim() ? props.name : null;
    const locked = Boolean(props.isLocked ?? props.locked ?? false);

    let className: string | null = null;
    let color: string | null = null;
    const clsObj = props.classification as Record<string, unknown> | string | null | undefined;
    if (typeof clsObj === 'string' && clsObj.trim()) {
      className = clsObj;
    } else if (clsObj && typeof clsObj === 'object') {
      if (typeof clsObj.name === 'string' && clsObj.name.trim()) className = clsObj.name;
      color = rgbArrayToHex(clsObj.color) ?? (typeof clsObj.colorRGB === 'number' ? argbIntToHex(clsObj.colorRGB) : null);
    }
    if (!color) {
      color = rgbArrayToHex(props.color) ?? (typeof props.color === 'string' ? props.color : null);
    }

    const coords = geom.coordinates;
    switch (geom.type) {
      case 'Point': {
        const pt = parsePoint(coords, imageWidth, imageHeight);
        if (pt) out.push({ roiType: 'points', rings: [[pt]], holes: [], name, className, color, locked });
        break;
      }
      case 'MultiPoint': {
        const pts = parseRing(coords, imageWidth, imageHeight, false);
        if (pts.length > 0) out.push({ roiType: 'points', rings: [pts], holes: [], name, className, color, locked });
        break;
      }
      case 'LineString': {
        const pts = parseRing(coords, imageWidth, imageHeight, false);
        if (pts.length >= 2) {
          const roiType: RoiKind = pts.length === 2 ? 'line' : 'polyline';
          out.push({ roiType, rings: [pts], holes: [], name, className, color, locked });
        }
        break;
      }
      case 'Polygon': {
        if (!Array.isArray(coords) || coords.length === 0) break;
        const ext = parseRing(coords[0], imageWidth, imageHeight, true);
        if (ext.length < 3) break;
        const holes: Point[][] = [];
        for (let i = 1; i < coords.length; i++) {
          const h = parseRing(coords[i], imageWidth, imageHeight, true);
          if (h.length >= 3) holes.push(h);
        }
        out.push({ roiType: 'polygon', rings: [ext], holes, name, className, color, locked });
        break;
      }
      case 'MultiPolygon': {
        if (!Array.isArray(coords)) break;
        const rings: Point[][] = [];
        const holes: Point[][] = [];
        for (const poly of coords) {
          if (!Array.isArray(poly) || poly.length === 0) continue;
          const ext = parseRing(poly[0], imageWidth, imageHeight, true);
          if (ext.length < 3) continue;
          rings.push(ext);
          for (let i = 1; i < poly.length; i++) {
            const h = parseRing(poly[i], imageWidth, imageHeight, true);
            if (h.length >= 3) holes.push(h);
          }
        }
        if (rings.length > 0) out.push({ roiType: 'polygon', rings, holes, name, className, color, locked });
        break;
      }
    }
  }
  return out;
}
