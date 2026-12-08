/** Camera in full-resolution image pixels. `ds` = image pixels per CSS pixel. */
export interface Camera {
  cx: number;
  cy: number;
  ds: number;
}

export interface Viewport {
  width: number;
  height: number;
}

export interface ImageRect {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export const MIN_DS = 1 / 32;

export function screenToImage(cam: Camera, vp: Viewport, sx: number, sy: number): [number, number] {
  return [cam.cx + (sx - vp.width / 2) * cam.ds, cam.cy + (sy - vp.height / 2) * cam.ds];
}

export function imageToScreen(cam: Camera, vp: Viewport, x: number, y: number): [number, number] {
  return [(x - cam.cx) / cam.ds + vp.width / 2, (y - cam.cy) / cam.ds + vp.height / 2];
}

export function visibleRect(cam: Camera, vp: Viewport): ImageRect {
  const hw = (vp.width / 2) * cam.ds;
  const hh = (vp.height / 2) * cam.ds;
  return { minX: cam.cx - hw, minY: cam.cy - hh, maxX: cam.cx + hw, maxY: cam.cy + hh };
}

export function fitCamera(imgW: number, imgH: number, vp: Viewport, padding = 0.94): Camera {
  const ds = Math.max(imgW / Math.max(vp.width * padding, 1), imgH / Math.max(vp.height * padding, 1));
  return { cx: imgW / 2, cy: imgH / 2, ds: Math.max(ds, MIN_DS) };
}

export function maxDownsample(imgW: number, imgH: number, vp: Viewport): number {
  return fitCamera(imgW, imgH, vp, 0.5).ds;
}

export function zoomAt(cam: Camera, vp: Viewport, sx: number, sy: number, newDs: number): Camera {
  const [ix, iy] = screenToImage(cam, vp, sx, sy);
  return {
    ds: newDs,
    cx: ix - (sx - vp.width / 2) * newDs,
    cy: iy - (sy - vp.height / 2) * newDs,
  };
}

export function clampCamera(cam: Camera, imgW: number, imgH: number, vp: Viewport): Camera {
  const ds = Math.min(Math.max(cam.ds, MIN_DS), maxDownsample(imgW, imgH, vp));
  const marginX = (vp.width / 2) * ds * 0.8;
  const marginY = (vp.height / 2) * ds * 0.8;
  return {
    ds,
    cx: Math.min(Math.max(cam.cx, -marginX), imgW + marginX),
    cy: Math.min(Math.max(cam.cy, -marginY), imgH + marginY),
  };
}

export function rectsIntersect(a: ImageRect, b: ImageRect): boolean {
  return a.minX < b.maxX && a.maxX > b.minX && a.minY < b.maxY && a.maxY > b.minY;
}
