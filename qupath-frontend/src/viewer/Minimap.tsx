import { useEffect, useRef, useState } from 'react';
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
  /** Subscribe to imperative camera updates so the viewport box updates at 60-120 fps with 0 React commits. */
  subscribeCamera: (fn: (cam: Camera, vp: Viewport) => void) => () => void;
  onCenter: (x: number, y: number) => void;
}

const MAX_W = 150;
const MAX_H = 150;

export function Minimap({ slideIndex, z, t, imageWidth, imageHeight, camera, viewport, subscribeCamera, onCenter }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const scale = Math.min(MAX_W / imageWidth, MAX_H / imageHeight);
  const w = Math.max(24, Math.round(imageWidth * scale));
  const h = Math.max(24, Math.round(imageHeight * scale));
  const src = api.thumbnailUrl(slideIndex, z, t, true);

  useEffect(() => {
    const apply = (cam: Camera, vp: Viewport) => {
      const el = boxRef.current;
      if (!el) return;
      const v = visibleRect(cam, vp);
      const bx = Math.max(0, v.minX * scale);
      const by = Math.max(0, v.minY * scale);
      const bw = Math.min(w, v.maxX * scale) - bx;
      const bh = Math.min(h, v.maxY * scale) - by;
      if (bw > 0 && bh > 0) {
        el.style.display = '';
        el.style.left = `${bx}px`;
        el.style.top = `${by}px`;
        el.style.width = `${Math.max(3, bw)}px`;
        el.style.height = `${Math.max(3, bh)}px`;
      } else {
        el.style.display = 'none';
      }
    };
    apply(camera, viewport);
    return subscribeCamera(apply);
  }, [scale, w, h, subscribeCamera]);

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
      <div ref={boxRef} className="minimap-box" style={{ display: 'none' }} />
    </div>
  );
}
