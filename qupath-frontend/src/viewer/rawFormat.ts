/**
 * Binary tile/overview format shared with qupath-desktop:
 *   16-byte little-endian header: u32 width, u32 height, u32 n_channels, u32 pixel_type_code
 *   followed by planar channel data (or interleaved RGB8 when pixel_type_code == 3).
 */
export const PIXEL_UINT8 = 0;
export const PIXEL_UINT16 = 1;
export const PIXEL_FLOAT32 = 2;
export const PIXEL_RGB8 = 3;
export const PIXEL_FLOAT16 = 4;

export type PixelCode =
  | typeof PIXEL_UINT8
  | typeof PIXEL_UINT16
  | typeof PIXEL_FLOAT32
  | typeof PIXEL_RGB8
  | typeof PIXEL_FLOAT16;

export interface RawImage {
  width: number;
  height: number;
  nChannels: number;
  pixelType: PixelCode;
  data: Uint8Array | Uint16Array | Float32Array;
}

export const HEADER_BYTES = 16;

export function bytesPerSample(code: PixelCode): number {
  switch (code) {
    case PIXEL_UINT8:
      return 1;
    case PIXEL_UINT16:
    case PIXEL_FLOAT16:
      return 2;
    case PIXEL_FLOAT32:
      return 4;
    case PIXEL_RGB8:
      return 3;
  }
}

export function decodeRaw(input: ArrayBuffer | Uint8Array): RawImage {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < HEADER_BYTES) throw new Error('Tile payload shorter than header');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const width = view.getUint32(0, true);
  const height = view.getUint32(4, true);
  const nChannels = view.getUint32(8, true);
  const code = view.getUint32(12, true);
  if (code > 4) throw new Error(`Unknown pixel type code ${code}`);
  const pixelType = code as PixelCode;
  const pixels = width * height;
  const samples = pixelType === PIXEL_RGB8 ? pixels * 3 : pixels * nChannels;
  const needed = HEADER_BYTES + samples * (pixelType === PIXEL_RGB8 ? 1 : bytesPerSample(pixelType));
  if (bytes.byteLength < needed) {
    throw new Error(`Tile payload truncated: ${bytes.byteLength} < ${needed}`);
  }
  const dataOff = bytes.byteOffset + HEADER_BYTES;
  let data: Uint8Array | Uint16Array | Float32Array;
  switch (pixelType) {
    case PIXEL_UINT8:
    case PIXEL_RGB8:
      data = new Uint8Array(bytes.buffer, dataOff, samples);
      break;
    case PIXEL_UINT16:
    case PIXEL_FLOAT16:
      data =
        (dataOff & 1) === 0
          ? new Uint16Array(bytes.buffer, dataOff, samples)
          : new Uint16Array(bytes.slice(HEADER_BYTES, HEADER_BYTES + samples * 2).buffer);
      break;
    case PIXEL_FLOAT32:
      data =
        (dataOff & 3) === 0
          ? new Float32Array(bytes.buffer, dataOff, samples)
          : new Float32Array(bytes.slice(HEADER_BYTES, HEADER_BYTES + samples * 4).buffer);
      break;
  }
  return { width, height, nChannels: pixelType === PIXEL_RGB8 ? 3 : nChannels, pixelType, data };
}

export function gpuBytes(img: RawImage): number {
  const px = img.width * img.height;
  switch (img.pixelType) {
    case PIXEL_UINT8:
      return px * img.nChannels;
    case PIXEL_UINT16:
    case PIXEL_FLOAT16:
      return px * img.nChannels * 2;
    case PIXEL_FLOAT32:
      return px * img.nChannels * 4;
    case PIXEL_RGB8:
      return px * 4;
  }
}
