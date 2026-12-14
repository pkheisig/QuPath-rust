import type { SlideInfo } from '../api/types';
import { getState, setState } from '../state/store';
import {
  PIXEL_FLOAT16,
  PIXEL_FLOAT32,
  PIXEL_RGB8,
  PIXEL_UINT16,
  PIXEL_UINT8,
  type RawImage,
} from '../viewer/rawFormat';
import {
  chooseRawViewportRequest,
  classifyPixelsToRgba,
  defaultThresholdForChannel,
  extractChannelPlanes,
  f16ToF32,
  gaussianBlur2D,
  isRawBufferCovering,
  parseHexColor,
  sortedUniqueChannels,
} from './pixelMath';
import {
  addPixelRule,
  getLayersState,
  handleLayerOverlayToggle,
  removePixelRule,
  requestConnectionsCompute,
  setConnectionsEnabled,
  setConnectionsRuntimeStatus,
  setPixelEnabled,
  setPixelRuntimeStatus,
  syncLayersWithAppState,
} from './store';
import type { PixelClassifierConfig } from './types';

function assert(cond: unknown, msg: string): void {
  if (!cond) throw new Error(`Assertion failed: ${msg}`);
}

function assertClose(actual: number, expected: number, tol: number, msg: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tol) {
    throw new Error(`Assertion failed (${msg}): expected ${expected} ± ${tol}, got ${actual}`);
  }
}

function makeFakeSlide(id: string, index: number, width = 10000, height = 8000): SlideInfo {
  return {
    index,
    id,
    name: `slide-${id}.ome.tif`,
    width,
    height,
    tile_width: 256,
    tile_height: 256,
    pixel_width_um: 0.5,
    pixel_height_um: 0.5,
    n_channels: 2,
    n_z: 3,
    n_t: 2,
    pixel_type: 'uint16',
    is_rgb: false,
    levels: [
      { level: 0, downsample: 1, width, height, tiles_x: Math.ceil(width / 256), tiles_y: Math.ceil(height / 256) },
      { level: 1, downsample: 4, width: width / 4, height: height / 4, tiles_x: Math.ceil(width / 1024), tiles_y: Math.ceil(height / 1024) },
      { level: 2, downsample: 16, width: width / 16, height: height / 16, tiles_x: Math.ceil(width / 4096), tiles_y: Math.ceil(height / 4096) },
    ],
    overview_level: 2,
    channels: [
      { index: 0, name: 'DAPI', color: '#0000ff', min: 0, max: 1000, visible: true },
      { index: 1, name: 'CD8', color: '#00ff00', min: 0, max: 2000, visible: true },
    ],
    object_counts: { annotations: 0, detections: 100, cells: 100, total: 100 },
    class_counts: [],
    rtree_ready: true,
    dirty: false,
  };
}

export function runLayerTests(): { passed: number; names: string[] } {
  const names: string[] = [];
  const test = (name: string, fn: () => void) => {
    fn();
    names.push(name);
  };

  test('f16ToF32 decodes normal, subnormal, zero, Inf, and NaN', () => {
    assert(f16ToF32(0x0000) === 0, 'zero');
    assertClose(f16ToF32(0x3c00), 1.0, 1e-6, '1.0');
    assertClose(f16ToF32(0xc100), -2.5, 1e-6, '-2.5');
    assertClose(f16ToF32(0x7bff), 65504, 1e-3, 'max finite');
    assertClose(f16ToF32(0x0001), 2 ** -24, 1e-12, 'min subnormal');
    assert(f16ToF32(0x7c00) === Infinity, '+Inf');
    assert(Number.isNaN(f16ToF32(0x7e00)), 'NaN');
  });

  test('extractChannelPlanes handles RGB8, UINT8, UINT16, FLOAT16, and FLOAT32', () => {
    const rgbRaw: RawImage = {
      width: 2,
      height: 1,
      nChannels: 3,
      pixelType: PIXEL_RGB8,
      data: new Uint8Array([10, 20, 30, 40, 50, 60]),
    };
    const rgb = extractChannelPlanes(rgbRaw, [0, 1, 2]);
    assert(rgb.get(0)?.[0] === 10 && rgb.get(0)?.[1] === 40, 'RGB R plane');
    assert(rgb.get(1)?.[0] === 20 && rgb.get(1)?.[1] === 50, 'RGB G plane');
    assert(rgb.get(2)?.[0] === 30 && rgb.get(2)?.[1] === 60, 'RGB B plane');

    const u8Raw: RawImage = {
      width: 2,
      height: 1,
      nChannels: 2,
      pixelType: PIXEL_UINT8,
      data: new Uint8Array([5, 6, 70, 80]),
    };
    const u8 = extractChannelPlanes(u8Raw, [2, 5]);
    assert(u8.get(2)?.[1] === 6 && u8.get(5)?.[0] === 70, 'UINT8 planar mapping');

    const u16Raw: RawImage = {
      width: 2,
      height: 1,
      nChannels: 1,
      pixelType: PIXEL_UINT16,
      data: new Uint16Array([1000, 65000]),
    };
    assert(extractChannelPlanes(u16Raw, [0]).get(0)?.[1] === 65000, 'UINT16');

    const f16Raw: RawImage = {
      width: 2,
      height: 1,
      nChannels: 1,
      pixelType: PIXEL_FLOAT16,
      data: new Uint16Array([0x3c00, 0x4200]), // 1.0, 3.0
    };
    const f16 = extractChannelPlanes(f16Raw, [3]).get(3)!;
    assertClose(f16[0], 1.0, 1e-6, 'F16[0]');
    assertClose(f16[1], 3.0, 1e-6, 'F16[1]');

    const f32Raw: RawImage = {
      width: 2,
      height: 1,
      nChannels: 1,
      pixelType: PIXEL_FLOAT32,
      data: new Float32Array([0.25, 99.5]),
    };
    assertClose(extractChannelPlanes(f32Raw, [0]).get(0)![1], 99.5, 1e-5, 'F32');
  });

  test('gaussianBlur2D preserves constant fields and smooths impulses symmetrically', () => {
    const flat = new Float32Array(25).fill(42);
    const same = gaussianBlur2D(flat, 5, 5, 0);
    assert(same === flat, 'sigma=0 returns input buffer directly');

    const blurredFlat = gaussianBlur2D(flat, 5, 5, 1.2);
    for (let i = 0; i < blurredFlat.length; i++) {
      assertClose(blurredFlat[i], 42, 1e-4, `flat[${i}]`);
    }

    const impulse = new Float32Array(25);
    impulse[12] = 100; // center (2,2)
    const blurred = gaussianBlur2D(impulse, 5, 5, 1.0);
    assert(blurred[12] > blurred[11] && blurred[11] > blurred[10], 'monotonic radial falloff');
    assertClose(blurred[11], blurred[13], 1e-5, 'horizontal symmetry');
    assertClose(blurred[7], blurred[17], 1e-5, 'vertical symmetry');
  });

  test('classifyPixelsToRgba handles single/multi-channel rules, Ignore* transparency, and NaN', () => {
    const planes = new Map<number, Float32Array>([
      [0, new Float32Array([10, 50, 80, Number.NaN])],
      [1, new Float32Array([90, 20, 90, 100])],
    ]);

    const singleCfg: PixelClassifierConfig = {
      rules: [{ id: 'r1', channel: 0, op: '>=', threshold: 50 }],
      combine: 'all',
      sigma: 0,
      above: { name: 'Positive', color: '#22c55e' },
      below: { name: null, color: '#000000' },
      opacity: 0.5,
    };
    const res1 = classifyPixelsToRgba(planes, 2, 2, singleCfg);
    assert(res1.matchedPixels === 2 && res1.belowPixels === 2, 'single-rule counts (NaN does not match)');
    assert(res1.rgba[3] === 0, 'below pixel is transparent when Below=Ignore*');
    assert(res1.rgba[4] === 34 && res1.rgba[5] === 197 && res1.rgba[6] === 94 && res1.rgba[7] === 255, 'above color');
    assert(res1.rgba[15] === 0, 'NaN pixel transparent');

    const andCfg: PixelClassifierConfig = {
      ...singleCfg,
      rules: [
        { id: 'r1', channel: 0, op: '>=', threshold: 50 },
        { id: 'r2', channel: 1, op: '>=', threshold: 80 },
      ],
      combine: 'all',
      below: { name: 'Negative', color: '#0000ff' },
    };
    const resAnd = classifyPixelsToRgba(planes, 2, 2, andCfg);
    assert(resAnd.matchedPixels === 1, 'AND matches only pixel 2');
    assert(resAnd.rgba[2] === 255 && resAnd.rgba[3] === 255, 'below pixel painted blue');

    const orCfg: PixelClassifierConfig = { ...andCfg, combine: 'any' };
    const resOr = classifyPixelsToRgba(planes, 2, 2, orCfg);
    assert(resOr.matchedPixels === 4, 'OR matches pixels 0, 1, 2, and 3 (via ch1 >= 80)');
  });

  test('chooseRawViewportRequest enforces 64-tile budget and exact image-rect alignment', () => {
    const slide = makeFakeSlide('big', 0, 40960, 32768);
    // Zoomed in: level 0 fits easily in <= 64 tiles
    const pIn = chooseRawViewportRequest({ cx: 2000, cy: 2000, ds: 1 }, { width: 800, height: 600 }, slide, 512);
    assert(pIn !== null && pIn.kind === 'viewport' && pIn.level === 0, 'zoomed-in chooses level 0');
    if (pIn && pIn.kind === 'viewport') {
      assert(pIn.rect.minX === pIn.x && pIn.rect.maxX === pIn.x + pIn.w, 'exact level-0 rect');
      assert(Math.max(pIn.outW, pIn.outH) <= 512, 'respects maxDim cap');
    }

    // Zoomed out on 24576x20480: level 2 is 6x5 = 30 <= 64 tiles, so viewport-raw is used at level 2
    const medSlide = makeFakeSlide('med', 0, 24576, 20480);
    const pOut = chooseRawViewportRequest({ cx: 12288, cy: 10240, ds: 28 }, { width: 1024, height: 800 }, medSlide, 512);
    assert(pOut !== null && pOut.kind === 'viewport' && pOut.level === 2, 'zoomed-out selects level 2 when <= 64 tiles');

    // Zoomed all the way out on 40960x32768: even level 2 is 10x8 = 80 > 64 tiles -> safe overview fallback
    const pTooWide = chooseRawViewportRequest({ cx: 20480, cy: 16384, ds: 40 }, { width: 1024, height: 800 }, slide, 512);
    assert(pTooWide !== null && pTooWide.kind === 'overview', 'falls back to overview when coarsest level spans > 64 tiles');

    // Single-level huge slide exceeding 64 tiles falls back to overview
    const unpyramided = {
      width: 10000,
      height: 10000,
      tile_width: 256,
      tile_height: 256,
      levels: [{ level: 0, downsample: 1, width: 10000, height: 10000, tiles_x: 40, tiles_y: 40 }],
    };
    const pOv = chooseRawViewportRequest({ cx: 5000, cy: 5000, ds: 10 }, { width: 1000, height: 1000 }, unpyramided, 512);
    assert(pOv !== null && pOv.kind === 'overview', 'falls back to overview when > 64 tiles');
    assert(pOv?.rect.maxX === 10000 && pOv?.rect.maxY === 10000, 'overview rect covers full image');

    // Coverage helper detects pan outside and zoom-in drift
    const cached = { rect: { minX: 1000, minY: 1000, maxX: 3000, maxY: 2500 }, effDs: 4 };
    assert(isRawBufferCovering(cached, { cx: 2000, cy: 1750, ds: 4 }, { width: 400, height: 300 }, 10000, 10000, 512), 'covers inside');
    assert(!isRawBufferCovering(cached, { cx: 4000, cy: 1750, ds: 4 }, { width: 400, height: 300 }, 10000, 10000, 512), 'rejects pan outside');
    assert(!isRawBufferCovering(cached, { cx: 2000, cy: 1750, ds: 1 }, { width: 400, height: 300 }, 10000, 10000, 512), 'rejects zoom-in beyond 1.45x');
  });

  test('helpers parseHexColor, sortedUniqueChannels, defaultThresholdForChannel', () => {
    assert(parseHexColor('#0f8').join(',') === '0,255,136', '3-digit hex');
    assert(parseHexColor('#38d9ff').join(',') === '56,217,255', '6-digit hex');
    assert(sortedUniqueChannels([{ channel: 2 }, { channel: 0 }, { channel: 2 }]).join(',') === '0,2', 'sorted unique channels');
    assert(
      defaultThresholdForChannel(
        { index: 0, name: 'DAPI', min: 0, max: 1000, p01: 10, p99: 900, p999: 980, mean: 234.6, bins: [] },
        undefined,
        'uint16',
      ) === 235,
      'default threshold rounds mean',
    );
  });

  test('layers store never auto-runs, resets on slide change, clears stale z/t plane, never dirties project', () => {
    const s1 = makeFakeSlide('A', 0);
    setState({
      project: { name: 'P', path: '/tmp/p', dir: '/tmp/p', entries: [], classifiers: [], classes: [] },
      slideIndex: 0,
      info: s1,
      channels: s1.channels,
      z: 0,
      t: 0,
      dirty: false,
      overlays: { ...getState().overlays, connections: false, pixelClassification: true },
    });
    syncLayersWithAppState();

    // Even with overlays.pixelClassification=true by default, derived layers start disabled.
    assert(!getLayersState().pixel.enabled, 'pixel classifier starts disabled');
    assert(!getLayersState().connections.enabled, 'connections starts disabled');

    // Clicking toolbar overlay buttons while disabled opens setup window without auto-enabling.
    handleLayerOverlayToggle('pixelClassification');
    assert(getLayersState().windows.pixel && !getLayersState().pixel.enabled, 'toolbar click opens pixel window without auto-enabling');
    handleLayerOverlayToggle('connections');
    assert(getLayersState().windows.connections && !getLayersState().connections.enabled, 'toolbar click opens connections window without auto-enabling');

    // Explicit enable works and never sets project dirty.
    setPixelEnabled(true);
    requestConnectionsCompute();
    assert(getLayersState().pixel.enabled && getLayersState().connections.enabled, 'explicit enable works');
    assert(getState().overlays.connections && getState().overlays.pixelClassification, 'enabling ensures overlay toggle is on');
    assert(!getState().dirty, 'derived layers never dirty project');

    const plane0 = getLayersState().planeKey;
    setPixelRuntimeStatus(plane0, {
      loading: false,
      stats: { matchedPixels: 10, belowPixels: 90, totalPixels: 100, sampleWidth: 10, sampleHeight: 10, effectiveDownsample: 1, source: 'viewport' },
    });
    setConnectionsRuntimeStatus(plane0, {
      loading: false,
      result: {
        derived: true,
        method: 'knn',
        k: 3,
        max_distance: 25,
        unit: 'um',
        calibrated: true,
        class_mode: 'all',
        z: 0,
        t: 0,
        viewport_object_count: 2,
        edge_count: 1,
        truncated_objects: false,
        truncated_edges: false,
        max_objects_limit: 12000,
        max_edges_limit: 25000,
        mean_distance: 10,
        max_observed_distance: 10,
        segments: [0, 0, 20, 0],
      },
    });
    assert(getLayersState().pixel.stats !== null && getLayersState().connections.result !== null, 'runtime stats recorded');

    // Switching z-plane immediately clears previous plane results and rejects stale plane writes.
    setState({ z: 1 });
    syncLayersWithAppState();
    assert(getLayersState().pixel.stats === null && getLayersState().connections.result === null, 'z-plane switch drops stale outputs');
    setPixelRuntimeStatus(plane0, {
      stats: { matchedPixels: 99, belowPixels: 1, totalPixels: 100, sampleWidth: 10, sampleHeight: 10, effectiveDownsample: 1, source: 'viewport' },
    });
    assert(getLayersState().pixel.stats === null, 'stale plane response ignored');

    // Multi-rule add/remove preserves at least 1 rule
    addPixelRule();
    assert(getLayersState().pixel.config.rules.length === 2, 'added second rule');
    const secondId = getLayersState().pixel.config.rules[1].id;
    removePixelRule(secondId);
    assert(getLayersState().pixel.config.rules.length === 1, 'removed second rule');
    removePixelRule(getLayersState().pixel.config.rules[0].id);
    assert(getLayersState().pixel.config.rules.length === 1, 'cannot remove last rule');

    // Switching to another slide disables both derived layers so analysis never auto-runs on new slide.
    const s2 = makeFakeSlide('B', 1);
    setState({ slideIndex: 1, info: s2, channels: s2.channels, z: 0, t: 0 });
    syncLayersWithAppState();
    assert(!getLayersState().pixel.enabled && !getLayersState().connections.enabled, 'slide change disables derived layers');
    setPixelEnabled(false);
    setConnectionsEnabled(false);
  });

  return { passed: names.length, names };
}
