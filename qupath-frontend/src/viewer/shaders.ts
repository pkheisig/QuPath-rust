export const MAX_CHANNELS = 16;

/** u8: R8 normalized + hardware bilinear. u16: R16UI + manual bilinear. f32: R32F, hardware or manual bilinear. rgb: RGB8. rgba: pre-composited 2D RGBA8. */
export type ShaderKind = 'u8' | 'u16' | 'f32' | 'f32nearest' | 'rgb' | 'rgba';

export const VERTEX_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
uniform vec4 uRect;   // image-space x0, y0, x1, y1
uniform vec3 uCam;    // centre x, centre y, downsample (image px per css px)
uniform vec2 uView;   // viewport size in css px
uniform vec4 uUvRect; // u0, v0, u1, v1 inside the texture
out vec2 vUv;
void main() {
  vec2 img = mix(uRect.xy, uRect.zw, aPos);
  vec2 s = (img - uCam.xy) / uCam.z;
  gl_Position = vec4(s.x / (uView.x * 0.5), -s.y / (uView.y * 0.5), 0.0, 1.0);
  vUv = mix(uUvRect.xy, uUvRect.zw, aPos);
}`;

function fetchFunction(kind: ShaderKind): string {
  switch (kind) {
    case 'u8':
      return `
uniform highp sampler2DArray uTex;
float sampleC(int layer) { return texture(uTex, vec3(vUv, float(layer))).r * 255.0; }`;
    case 'f32':
      return `
uniform highp sampler2DArray uTex;
float sampleC(int layer) { return texture(uTex, vec3(vUv, float(layer))).r; }`;
    case 'u16':
    case 'f32nearest': {
      const sampler = kind === 'u16' ? 'usampler2DArray' : 'sampler2DArray';
      return `
uniform highp ${sampler} uTex;
uniform ivec2 uSize;
float texel(ivec2 p, int layer) {
  ivec2 q = clamp(p, ivec2(0), uSize - 1);
  return float(texelFetch(uTex, ivec3(q, layer), 0).r);
}
float sampleC(int layer) {
  vec2 p = vUv * vec2(uSize) - 0.5;
  vec2 f = fract(p);
  ivec2 i = ivec2(floor(p));
  float a = texel(i, layer);
  float b = texel(i + ivec2(1, 0), layer);
  float c = texel(i + ivec2(0, 1), layer);
  float d = texel(i + ivec2(1, 1), layer);
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}`;
    }
    case 'rgb':
      return `
uniform highp sampler2DArray uTex;`;
    case 'rgba':
      return `
uniform highp sampler2D uTex;`;
  }
}

export function fragmentSource(kind: ShaderKind): string {
  if (kind === 'rgba') {
    return `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;
uniform highp sampler2D uTex;
uniform vec2 uUvMax;
uniform float uGamma;
uniform int uInvert;
uniform float uOpacity;
void main() {
  vec3 c = texture(uTex, min(vUv, uUvMax)).rgb;
  if (uInvert == 1) c = 1.0 - c;
  if (abs(uGamma - 1.0) > 1e-4) c = pow(max(c, vec3(0.0)), vec3(uGamma));
  outColor = vec4(c, uOpacity);
}`;
  }
  const head = `#version 300 es
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;
uniform int uN;
uniform float uMin[${MAX_CHANNELS}];
uniform float uMax[${MAX_CHANNELS}];
uniform vec3 uColor[${MAX_CHANNELS}];
uniform float uVisible[${MAX_CHANNELS}];
uniform float uGamma;
uniform int uInvert;
uniform int uGray;
uniform float uOpacity;
${fetchFunction(kind)}
float norm(float v, int i) {
  float n = clamp((v - uMin[i]) / max(uMax[i] - uMin[i], 1e-6), 0.0, 1.0);
  return pow(n, uGamma);
}
`;
  if (kind === 'rgb') {
    return `${head}
void main() {
  vec3 rgb = texture(uTex, vec3(vUv, 0.0)).rgb * 255.0;
  vec3 c = vec3(0.0);
  for (int i = 0; i < 3; i++) {
    float on = i < uN ? uVisible[i] : 1.0;
    float lo = i < uN ? uMin[i] : 0.0;
    float hi = i < uN ? uMax[i] : 255.0;
    float n = pow(clamp((rgb[i] - lo) / max(hi - lo, 1e-6), 0.0, 1.0), uGamma);
    c[i] = n * on;
  }
  if (uGray == 1) c = vec3(dot(c, vec3(0.299, 0.587, 0.114)));
  if (uInvert == 1) c = 1.0 - c;
  outColor = vec4(c, uOpacity);
}`;
  }
  return `${head}
void main() {
  vec3 acc = vec3(0.0);
  vec3 sub = vec3(0.0);
  for (int i = 0; i < ${MAX_CHANNELS}; i++) {
    if (i >= uN) break;
    if (uVisible[i] < 0.5) continue;
    float n = norm(sampleC(i), i);
    vec3 col = uGray == 1 ? vec3(1.0) : uColor[i];
    acc += col * n;
    sub += (1.0 - col) * n;
  }
  vec3 c = clamp(acc, 0.0, 1.0);
  if (uInvert == 1) c = uGray == 1 ? vec3(1.0) - c : clamp(vec3(1.0) - sub, 0.0, 1.0);
  outColor = vec4(c, uOpacity);
}`;
}
