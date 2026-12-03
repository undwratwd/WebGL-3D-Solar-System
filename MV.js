/**
 * MV.js - Matrix and Vector Math Utility for WebGL 3D Solar System
 * Based on Angel & Shreiner, Interactive Computer Graphics (7th Ed.)
 */
function radians(degrees) {
  return degrees * Math.PI / 180.0;
}

function vec3(x = 0, y = 0, z = 0) {
  return [x, y, z];
}

function subtract(u, v) {
  return [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
}

function add(u, v) {
  return [u[0] + v[0], u[1] + v[1], u[2] + v[2]];
}

function scale(s, u) {
  return [s * u[0], s * u[1], s * u[2]];
}

function dot(u, v) {
  return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
}

function cross(u, v) {
  return [
    u[1] * v[2] - u[2] * v[1],
    u[2] * v[0] - u[0] * v[2],
    u[0] * v[1] - u[1] * v[0]
  ];
}

function normalize(u) {
  const len = Math.hypot(u[0], u[1], u[2]);
  if (len === 0) return [0, 0, 0];
  return [u[0] / len, u[1] / len, u[2] / len];
}

// Column-major 4x4 Identity Matrix (Float32Array compatible)
function mat4() {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1
  ]);
}

function cloneMat4(m) {
  return new Float32Array(m);
}

// Multiply two column-major 4x4 matrices: out = A * B
function mult(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        a[0 * 4 + row] * b[col * 4 + 0] +
        a[1 * 4 + row] * b[col * 4 + 1] +
        a[2 * 4 + row] * b[col * 4 + 2] +
        a[3 * 4 + row] * b[col * 4 + 3];
    }
  }
  return out;
}

function translate(x, y, z) {
  const m = mat4();
  m[12] = x;
  m[13] = y;
  m[14] = z;
  return m;
}

function scalem(x, y, z) {
  const m = mat4();
  m[0] = x;
  m[5] = y;
  m[10] = z;
  return m;
}

function rotateX(angleDeg) {
  const c = Math.cos(radians(angleDeg));
  const s = Math.sin(radians(angleDeg));
  const m = mat4();
  m[5] = c;  m[9] = -s;
  m[6] = s;  m[10] = c;
  return m;
}

function rotateY(angleDeg) {
  const c = Math.cos(radians(angleDeg));
  const s = Math.sin(radians(angleDeg));
  const m = mat4();
  m[0] = c;  m[8] = s;
  m[2] = -s; m[10] = c;
  return m;
}

function rotateZ(angleDeg) {
  const c = Math.cos(radians(angleDeg));
  const s = Math.sin(radians(angleDeg));
  const m = mat4();
  m[0] = c;  m[4] = -s;
  m[1] = s;  m[5] = c;
  return m;
}

function lookAt(eye, at, up) {
  const n = normalize(subtract(eye, at));
  const u = normalize(cross(up, n));
  const v = cross(n, u);

  return new Float32Array([
    u[0], v[0], n[0], 0,
    u[1], v[1], n[1], 0,
    u[2], v[2], n[2], 0,
    -dot(u, eye), -dot(v, eye), -dot(n, eye), 1
  ]);
}

function perspective(fovyDeg, aspect, near, far) {
  const f = 1.0 / Math.tan(radians(fovyDeg) / 2.0);
  const d = far - near;
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, -(near + far) / d, -1,
    0, 0, -(2 * near * far) / d, 0
  ]);
}

function ortho(left, right, bottom, top, near, far) {
  const w = right - left;
  const h = top - bottom;
  const d = far - near;
  return new Float32Array([
    2 / w, 0, 0, 0,
    0, 2 / h, 0, 0,
    0, 0, -2 / d, 0,
    -(left + right) / w, -(top + bottom) / h, -(near + far) / d, 1
  ]);
}

// Compute 3x3 Normal Matrix = transpose(inverse(upperLeft3x3(modelMatrix)))
function normalMatrix3(m) {
  const a00 = m[0], a01 = m[1], a02 = m[2];
  const a10 = m[4], a11 = m[5], a12 = m[6];
  const a20 = m[8], a21 = m[9], a22 = m[10];

  const b01 = a22 * a11 - a12 * a21;
  const b11 = -a22 * a10 + a12 * a20;
  const b21 = a21 * a10 - a11 * a20;

  let det = a00 * b01 + a01 * b11 + a02 * b21;
  if (!det) return new Float32Array([1,0,0, 0,1,0, 0,0,1]);
  det = 1.0 / det;

  // Transposed inverse in column-major order
  return new Float32Array([
    b01 * det,
    b11 * det,
    b21 * det,
    (-a22 * a01 + a02 * a21) * det,
    (a22 * a00 - a02 * a20) * det,
    (-a21 * a00 + a01 * a20) * det,
    (a12 * a01 - a02 * a11) * det,
    (-a12 * a00 + a02 * a10) * det,
    (a11 * a00 - a01 * a10) * det
  ]);
}
