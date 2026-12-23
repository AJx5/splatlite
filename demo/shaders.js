// The GPU does the same projection as Gaussians.project() in splatlite/scene.py.
// tests/test_shaders.py runs these exact strings and compares the picture with the Python renderer.
const VERT = `#version 300 es
precision highp float; precision highp int;
uniform highp sampler2D data;                 // three texels per splat: position + opacity, scale, rotation; colour packed in scale.w
uniform mat3 R; uniform vec3 t; uniform vec2 focal, centre, size; uniform float blob;
in vec2 corner; in uint id;
out vec2 d; flat out vec4 colour;
void main() {
  ivec2 p = ivec2(int(id % 1024u) * 3, int(id / 1024u));
  vec4 a = texelFetch(data, p, 0), b = texelFetch(data, p + ivec2(1, 0), 0), q = normalize(texelFetch(data, p + ivec2(2, 0), 0));
  if (blob < 1. && a.w < .4) { gl_Position = vec4(0, 0, 2, 1); d = vec2(0); colour = vec4(0); return; }   // blob view: skip the faint ones
  vec3 X = R * a.xyz + t;
  gl_Position = vec4(0, 0, 2, 1); d = vec2(0); colour = vec4(0);
  // Behind the camera, or so far to the side that the flat approximation breaks down and would smear over the view.
  if (X.z < 0.05 || any(greaterThan(abs(X.xy) * focal, X.z * size * 1.2))) return;
  float w = q.x, x = q.y, y = q.z, z = q.w;
  mat3 Q = mat3(1.-2.*(y*y+z*z), 2.*(x*y+w*z), 2.*(x*z-w*y), 2.*(x*y-w*z), 1.-2.*(x*x+z*z), 2.*(y*z+w*x), 2.*(x*z+w*y), 2.*(y*z-w*x), 1.-2.*(x*x+y*y));
  mat3 M = R * Q * mat3(b.x*blob, 0, 0, 0, b.y*blob, 0, 0, 0, b.z*blob);
  vec3 r0 = vec3(M[0][0], M[1][0], M[2][0]), r1 = vec3(M[0][1], M[1][1], M[2][1]), r2 = vec3(M[0][2], M[1][2], M[2][2]);
  vec3 u = focal.x / X.z * (r0 - X.x / X.z * r2), v = focal.y / X.z * (r1 - X.y / X.z * r2);
  float xx = dot(u, u) + .3, xy = dot(u, v), yy = dot(v, v) + .3;
  // Long and short axis of the ellipse, three sigmas out.
  float m = (xx + yy) / 2., k = length(vec2((xx - yy) / 2., xy)), l1 = m + k, l2 = max(m - k, .1);
  vec2 e = abs(xy) > 1e-6 ? normalize(vec2(xy, l1 - xx)) : (xx >= yy ? vec2(1, 0) : vec2(0, 1));
  vec2 pix = focal * X.xy / X.z + centre + 3. * (corner.x * sqrt(l1) * e + corner.y * sqrt(l2) * vec2(-e.y, e.x));
  gl_Position = vec4(pix.x / size.x * 2. - 1., 1. - pix.y / size.y * 2., 0, 1);
  d = corner * 3.;
  uint c = floatBitsToUint(b.w);
  colour = vec4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), 0) / 255.; colour.a = a.w;
}`;
const FRAG = `#version 300 es
precision highp float;
in vec2 d; flat in vec4 colour; out vec4 o; uniform float solid;
void main() {
  float e = dot(d, d); if (e > 9.) discard;
  float a = solid > .5 ? (e < 4. ? 1. : 0.) : min(colour.a, .995) * exp(-.5 * e);
  if (solid > .5) o = vec4(colour.rgb * (1. - .12 * e), 1) * a; else o = vec4(colour.rgb * a, a);
}`;
// .splat bytes (32 per splat) to the texture above, 1024 splats per row.
function texture(buf) {
  const n = buf.byteLength / 32 | 0, h = Math.max(1, Math.ceil(n / 1024)), T = new Float32Array(1024 * 3 * 4 * h), I = new Uint32Array(T.buffer), f = new Float32Array(buf, 0, n * 8), u = new Uint8Array(buf);
  for (let i = 0; i < n; i++) { const o = i * 12, b = i * 32;
    for (let k = 0; k < 3; k++) { T[o + k] = f[i * 8 + k]; T[o + 4 + k] = f[i * 8 + 3 + k]; }
    T[o + 3] = u[b + 27] / 255; I[o + 7] = 0x40000000 | u[b + 24] | u[b + 25] << 8 | u[b + 26] << 16;        // top byte 0x40 keeps it an ordinary float
    for (let k = 0; k < 4; k++) T[o + 8 + k] = (u[b + 28 + k] - 128) / 128; }
  return { n, h, T };
}
if (typeof module !== "undefined") module.exports = { VERT, FRAG, texture };
