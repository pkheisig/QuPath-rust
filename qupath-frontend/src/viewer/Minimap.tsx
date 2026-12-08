import { useRef, useState } from 'react';
import { api } from '../api/client';
import { type Camera, type Viewport, visibleRect } from './camera';

interface Props {
  slideIndex: number;
  z: number;
  t: number;
  imageWidth: number;
  imageHeight: number;
  camera: Camera;
  viewport: Viewport;
  /** Bumped on every camera change so the viewport box re-renders. */
  tick: number;
  onCenter: (x: number, y: number) => void;
}

const MAX_W = 150;
const MAX_H = 150;

export function Minimap({ slideIndex, z, t, imageWidth, imageHeight, camera, viewport, onCenter }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const scale = Math.min(MAX_W / imageWidth, MAX_H / imageHeight);
  const w = Math.max(24, Math.round(imageWidth * scale));
  const h = Math.max(24, Math.round(imageHeight * scale));
  const v = visibleRect(camera, viewport);
  const bx = Math.max(0, v.minX * scale);
  const by = Math.max(0, v.minY * scale);
  const bw = Math.min(w, v.maxX * scale) - bx;
  const bh = Math.min(h, v.maxY * scale) - by;
  const src = api.thumbnailUrl(slideIndex, z, t, true);

  const centerFrom = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = ref.current!.getBoundingClientRect();
    const x = Math.min(Math.max(e.clientX - r.left, 0), w) / scale;
    const y = Math.min(Math.max(e.clientY - r.top, 0), h) / scale;
    onCenter(x, y);
  };

  return (
    <div
      ref={ref}
      className="minimap"
      style={{ width: w, height: h }}
      onPointerDown={(e) => {
        e.stopPropagation();
        e.currentTarget.setPointerCapture(e.pointerId);
        centerFrom(e);
      }}
      onPointerMove={(e) => {
        if (e.buttons & 1) centerFrom(e);
      }}
      onWheel={(e) => e.stopPropagation()}
      aria-label="Overview"
      role="img"
    >
      {failed !== src && <img src={src} alt="" draggable={false} onError={() => setFailed(src)} />}
      {bw > 0 && bh > 0 && (
        <div className="minimap-box" style={{ left: bx, top: by, width: Math.max(3, bw), height: Math.max(3, bh) }} />
      )}
    </div>
  );
}
