/**
 * solarSystem.js
 * WebGL 기반 계층적 모델링(Hierarchical Modeling)과 점 광원 퐁 셰이딩(Phong Shading)을 적용한 3D 태양계 시뮬레이션
 * 단국대학교 소프트웨어학과 | 32231702 박세환
 */

// ==================== 1. GLSL Vertex & Fragment Shaders ====================
const VERTEX_SHADER_SRC = `
  attribute vec3 aPosition;
  attribute vec3 aNormal;
  attribute vec2 aTexCoord;

  uniform mat4 uModelMatrix;
  uniform mat4 uViewMatrix;
  uniform mat4 uProjMatrix;
  uniform mat3 uNormalMatrix;

  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying vec2 vTexCoord;

  void main() {
    vec4 worldPosition = uModelMatrix * vec4(aPosition, 1.0);
    vWorldPos = worldPosition.xyz;
    vNormal = normalize(uNormalMatrix * aNormal);
    vTexCoord = aTexCoord;
    gl_Position = uProjMatrix * uViewMatrix * worldPosition;
  }
`;

const FRAGMENT_SHADER_SRC = `
  precision mediump float;

  varying vec3 vWorldPos;
  varying vec3 vNormal;
  varying vec2 vTexCoord;

  uniform sampler2D uTexture;
  uniform bool uUseTexture;
  uniform vec3 uBaseColor;

  uniform vec3 uLightPos;       // 태양 중심 좌표 (0, 0, 0)
  uniform vec3 uEyePos;         // 카메라 위치
  uniform float uAmbientK;      // 주변광 계수
  uniform float uDiffuseK;      // 난반사 계수
  uniform float uSpecularK;     // 정반사 계수
  uniform float uShininess;     // 광택 지수 (alpha)
  uniform int uRenderMode;      // 0: Lit Planet, 1: Emissive Sun, 2: Unlit Orbit/Star

  void main() {
    vec3 texColor = uUseTexture ? texture2D(uTexture, vTexCoord).rgb : uBaseColor;

    // 궤도선 및 배경 별 렌더링
    if (uRenderMode == 2) {
      gl_FragColor = vec4(uBaseColor, 1.0);
      return;
    }

    // 태양: 자체 발광(Emissive) 광원체
    if (uRenderMode == 1) {
      gl_FragColor = vec4(texColor * 1.25, 1.0);
      return;
    }

    // 행성 및 위성: Phong Shading (Per-Fragment Lighting)
    vec3 N = normalize(vNormal);
    vec3 L = normalize(uLightPos - vWorldPos);
    vec3 V = normalize(uEyePos - vWorldPos);
    vec3 R = reflect(-L, N);

    // 거리 감쇠 (부드러운 우주 광원 감쇠)
    float dist = length(uLightPos - vWorldPos);
    float attenuation = 1.0 / (1.0 + 0.004 * dist + 0.0002 * dist * dist);

    // 1) Ambient Component
    vec3 ambient = uAmbientK * texColor;

    // 2) Diffuse Component
    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = uDiffuseK * diff * texColor * attenuation;

    // 3) Specular Component
    float spec = 0.0;
    if (diff > 0.0) {
      spec = pow(max(dot(R, V), 0.0), uShininess);
    }
    vec3 specular = uSpecularK * spec * vec3(1.0, 0.98, 0.92) * attenuation;

    vec3 finalColor = ambient + diffuse + specular;
    gl_FragColor = vec4(finalColor, 1.0);
  }
`;

// ==================== 2. Matrix Stack (계층적 변환 스택) ====================
class MatrixStack {
  constructor() {
    this.stack = [mat4()];
  }
  current() {
    return this.stack[this.stack.length - 1];
  }
  push() {
    this.stack.push(cloneMat4(this.current()));
  }
  pop() {
    if (this.stack.length <= 1) {
      throw new Error("MatrixStack underflow");
    }
    return this.stack.pop();
  }
  mult(matrix) {
    this.stack[this.stack.length - 1] = mult(this.current(), matrix);
  }
  loadIdentity() {
    this.stack[this.stack.length - 1] = mat4();
  }
}

// ==================== 3. Sphere Mesh & Orbit Geometry ====================
function createSphereMesh(latBands = 48, lonBands = 48, radius = 1.0) {
  const positions = [];
  const normals = [];
  const texCoords = [];
  const indices = [];

  for (let lat = 0; lat <= latBands; lat++) {
    const theta = (lat * Math.PI) / latBands;
    const sinTheta = Math.sin(theta);
    const cosTheta = Math.cos(theta);

    for (let lon = 0; lon <= lonBands; lon++) {
      const phi = (lon * 2 * Math.PI) / lonBands;
      const sinPhi = Math.sin(phi);
      const cosPhi = Math.cos(phi);

      const x = cosPhi * sinTheta;
      const y = cosTheta;
      const z = sinPhi * sinTheta;

      const u = 1.0 - lon / lonBands;
      const v = 1.0 - lat / latBands;

      normals.push(x, y, z);
      texCoords.push(u, v);
      positions.push(radius * x, radius * y, radius * z);
    }
  }

  for (let lat = 0; lat < latBands; lat++) {
    for (let lon = 0; lon < lonBands; lon++) {
      const first = lat * (lonBands + 1) + lon;
      const second = first + lonBands + 1;
      indices.push(first, second, first + 1);
      indices.push(second, second + 1, first + 1);
    }
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    texCoords: new Float32Array(texCoords),
    indices: new Uint16Array(indices)
  };
}

function createOrbitRing(radius, segments = 128) {
  const verts = [];
  for (let i = 0; i < segments; i++) {
    const angle = (i * 2 * Math.PI) / segments;
    verts.push(Math.cos(angle) * radius, 0.0, Math.sin(angle) * radius);
  }
  return new Float32Array(verts);
}

// ==================== 4. Procedural High-Res Planet Textures ====================
function createPlanetTexture(gl, type) {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(canvas.width, canvas.height);
  const data = imgData.data;

  for (let y = 0; y < canvas.height; y++) {
    const v = y / canvas.height;
    const lat = (v - 0.5) * Math.PI;
    for (let x = 0; x < canvas.width; x++) {
      const u = x / canvas.width;
      const lon = u * Math.PI * 2;
      const idx = (y * canvas.width + x) * 4;

      // 3D 구면 좌표 기반 다중 주파수 노이즈
      const nx = Math.cos(lat) * Math.cos(lon);
      const ny = Math.sin(lat);
      const nz = Math.cos(lat) * Math.sin(lon);
      const n1 = Math.sin(nx * 4.0 + ny * 3.0) * Math.cos(nz * 4.0);
      const n2 = Math.sin(nx * 11.0 - nz * 9.0) * 0.5;
      const n3 = Math.cos(ny * 18.0 + nx * 15.0) * 0.25;
      const val = n1 + n2 + n3;

      if (type === "sun") {
        const heat = Math.min(1, Math.max(0, 0.65 + val * 0.35));
        data[idx] = 255;
        data[idx + 1] = Math.floor(130 + heat * 110);
        data[idx + 2] = Math.floor(20 + heat * 60);
      } else if (type === "earth") {
        const polar = Math.abs(ny);
        if (polar > 0.84 + n2 * 0.08) {
          // 극지방 빙하
          data[idx] = 240; data[idx + 1] = 248; data[idx + 2] = 255;
        } else if (val > 0.12) {
          // 대륙 (녹지 및 산악)
          const elev = Math.min(1, (val - 0.12) * 1.4);
          data[idx] = Math.floor(42 + elev * 115);
          data[idx + 1] = Math.floor(125 + elev * 55);
          data[idx + 2] = Math.floor(48 + elev * 35);
        } else {
          // 해양 (심해 ~ 연안)
          const depth = Math.min(1, Math.max(0, (val + 1.2) / 1.32));
          data[idx] = Math.floor(12 + depth * 28);
          data[idx + 1] = Math.floor(55 + depth * 85);
          data[idx + 2] = Math.floor(145 + depth * 85);
        }
      } else if (type === "moon") {
        // 달 표면 (바다/고지대 및 크레이터 명암)
        const crater = Math.sin(nx * 24.0) * Math.cos(ny * 24.0) * Math.sin(nz * 24.0);
        const shade = Math.min(235, Math.max(85, Math.floor(165 + val * 38 + crater * 28)));
        data[idx] = shade;
        data[idx + 1] = shade;
        data[idx + 2] = Math.min(240, shade + 6);
      }
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);

  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return texture;
}

// ==================== 5. Main WebGL Application ====================
window.addEventListener("DOMContentLoaded", () => {
  const canvas = document.getElementById("gl-canvas");
  const gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
  if (!gl) {
    alert("WebGL을 지원하지 않는 브라우저입니다.");
    return;
  }

  // Compile & Link Shaders
  function compileShader(type, src) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(shader));
      return null;
    }
    return shader;
  }

  const program = gl.createProgram();
  gl.attachShader(program, compileShader(gl.VERTEX_SHADER, VERTEX_SHADER_SRC));
  gl.attachShader(program, compileShader(gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SRC));
  gl.linkProgram(program);
  gl.useProgram(program);

  // Attribute & Uniform Locations
  const loc = {
    aPosition: gl.getAttribLocation(program, "aPosition"),
    aNormal: gl.getAttribLocation(program, "aNormal"),
    aTexCoord: gl.getAttribLocation(program, "aTexCoord"),
    uModelMatrix: gl.getUniformLocation(program, "uModelMatrix"),
    uViewMatrix: gl.getUniformLocation(program, "uViewMatrix"),
    uProjMatrix: gl.getUniformLocation(program, "uProjMatrix"),
    uNormalMatrix: gl.getUniformLocation(program, "uNormalMatrix"),
    uTexture: gl.getUniformLocation(program, "uTexture"),
    uUseTexture: gl.getUniformLocation(program, "uUseTexture"),
    uBaseColor: gl.getUniformLocation(program, "uBaseColor"),
    uLightPos: gl.getUniformLocation(program, "uLightPos"),
    uEyePos: gl.getUniformLocation(program, "uEyePos"),
    uAmbientK: gl.getUniformLocation(program, "uAmbientK"),
    uDiffuseK: gl.getUniformLocation(program, "uDiffuseK"),
    uSpecularK: gl.getUniformLocation(program, "uSpecularK"),
    uShininess: gl.getUniformLocation(program, "uShininess"),
    uRenderMode: gl.getUniformLocation(program, "uRenderMode")
  };

  // Retained Mode: Upload Sphere VBOs & IBO once
  const sphere = createSphereMesh(48, 48, 1.0);
  const posVBO = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, posVBO);
  gl.bufferData(gl.ARRAY_BUFFER, sphere.positions, gl.STATIC_DRAW);

  const normVBO = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, normVBO);
  gl.bufferData(gl.ARRAY_BUFFER, sphere.normals, gl.STATIC_DRAW);

  const texVBO = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, texVBO);
  gl.bufferData(gl.ARRAY_BUFFER, sphere.texCoords, gl.STATIC_DRAW);

  const sphereIBO = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, sphereIBO);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, sphere.indices, gl.STATIC_DRAW);

  // Orbit Ring VBOs
  const earthOrbitVBO = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, earthOrbitVBO);
  gl.bufferData(gl.ARRAY_BUFFER, createOrbitRing(10.0, 128), gl.STATIC_DRAW);

  const moonOrbitVBO = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, moonOrbitVBO);
  gl.bufferData(gl.ARRAY_BUFFER, createOrbitRing(2.4, 64), gl.STATIC_DRAW);

  // Textures
  const textures = {
    sun: createPlanetTexture(gl, "sun"),
    earth: createPlanetTexture(gl, "earth"),
    moon: createPlanetTexture(gl, "moon")
  };

  // Simulation & Camera State
  const state = {
    isPlaying: true,
    speed: 1.0,
    showOrbits: true,
    useTexture: true,
    isPerspective: true,
    ambientK: 0.18,
    diffuseK: 1.0,
    specularK: 0.75,
    shininess: 36.0,
    // Orbital & Axial angles (degrees)
    sunSpin: 0,
    earthOrbit: 25,
    earthSpin: 0,
    moonOrbit: 40,
    moonSpin: 0,
    // Camera Spherical Orbit & Pan
    camRadius: 24.0,
    camTheta: 35.0,
    camPhi: 26.0,
    panTarget: [0, 0, 0],
    followEarth: false
  };

  // UI Bindings
  const btnPlay = document.getElementById("btn-play");
  const btnPersp = document.getElementById("btn-persp");
  const btnOrtho = document.getElementById("btn-ortho");

  btnPlay.onclick = () => {
    state.isPlaying = !state.isPlaying;
    btnPlay.classList.toggle("active", state.isPlaying);
  };
  document.getElementById("btn-reset").onclick = () => {
    state.camRadius = 24.0;
    state.camTheta = 35.0;
    state.camPhi = 26.0;
    state.panTarget = [0, 0, 0];
    state.followEarth = false;
  };
  btnPersp.onclick = () => {
    state.isPerspective = true;
    btnPersp.classList.add("active");
    btnOrtho.classList.remove("active");
  };
  btnOrtho.onclick = () => {
    state.isPerspective = false;
    btnOrtho.classList.add("active");
    btnPersp.classList.remove("active");
  };
  document.getElementById("btn-view-overview").onclick = () => {
    state.followEarth = false;
    state.panTarget = [0, 0, 0];
    state.camRadius = 24.0;
    state.camPhi = 28.0;
  };
  document.getElementById("btn-view-earth").onclick = () => {
    state.followEarth = true;
    state.camRadius = 7.5;
    state.camPhi = 18.0;
  };

  const bindSlider = (id, valId, key, fmt) => {
    const el = document.getElementById(id);
    const out = document.getElementById(valId);
    el.oninput = () => {
      state[key] = parseFloat(el.value);
      out.textContent = fmt(state[key]);
    };
  };
  bindSlider("slider-speed", "val-speed", "speed", v => v.toFixed(1) + "x");
  bindSlider("slider-ambient", "val-ambient", "ambientK", v => v.toFixed(2));
  bindSlider("slider-diffuse", "val-diffuse", "diffuseK", v => v.toFixed(2));
  bindSlider("slider-specular", "val-specular", "specularK", v => v.toFixed(2));
  bindSlider("slider-shininess", "val-shininess", "shininess", v => v.toFixed(0));

  document.getElementById("chk-orbits").onchange = e => state.showOrbits = e.target.checked;
  document.getElementById("chk-texture").onchange = e => state.useTexture = e.target.checked;

  // Mouse & Keyboard Camera Controls
  let isDragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener("mousedown", e => { isDragging = true; lastX = e.clientX; lastY = e.clientY; });
  window.addEventListener("mouseup", () => { isDragging = false; });
  window.addEventListener("mousemove", e => {
    if (!isDragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    state.camTheta -= dx * 0.4;
    state.camPhi = Math.max(-85, Math.min(85, state.camPhi + dy * 0.4));
  });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    state.camRadius = Math.max(4.0, Math.min(60.0, state.camRadius + e.deltaY * 0.015));
  }, { passive: false });

  window.addEventListener("keydown", e => {
    const step = 0.6;
    if (e.key === "w" || e.key === "W" || e.key === "ArrowUp") state.panTarget[2] -= step;
    if (e.key === "s" || e.key === "S" || e.key === "ArrowDown") state.panTarget[2] += step;
    if (e.key === "a" || e.key === "A" || e.key === "ArrowLeft") state.panTarget[0] -= step;
    if (e.key === "d" || e.key === "D" || e.key === "ArrowRight") state.panTarget[0] += step;
    if (e.key === "p" || e.key === "P") {
      state.isPerspective ? btnOrtho.click() : btnPersp.click();
    }
    if (e.code === "Space") {
      e.preventDefault();
      btnPlay.click();
    }
  });

  // Helper to bind sphere attributes and draw
  function drawSphere(modelMatrix, texture, baseColor, renderMode, specOverride = null, shininessOverride = null) {
    gl.bindBuffer(gl.ARRAY_BUFFER, posVBO);
    gl.vertexAttribPointer(loc.aPosition, 3, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(loc.aPosition);

    gl.bindBuffer(gl.ARRAY_BUFFER, normVBO);
    gl.vertexAttribPointer(loc.aNormal, 3, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(loc.aNormal);

    gl.bindBuffer(gl.ARRAY_BUFFER, texVBO);
    gl.vertexAttribPointer(loc.aTexCoord, 2, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(loc.aTexCoord);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, sphereIBO);

    gl.uniformMatrix4fv(loc.uModelMatrix, false, modelMatrix);
    gl.uniformMatrix3fv(loc.uNormalMatrix, false, normalMatrix3(modelMatrix));
    gl.uniform1i(loc.uUseTexture, state.useTexture ? 1 : 0);
    gl.uniform3fv(loc.uBaseColor, baseColor);
    gl.uniform1i(loc.uRenderMode, renderMode);
    gl.uniform1f(loc.uSpecularK, specOverride !== null ? specOverride : state.specularK);
    gl.uniform1f(loc.uShininess, shininessOverride !== null ? shininessOverride : state.shininess);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform1i(loc.uTexture, 0);

    gl.drawElements(gl.TRIANGLES, sphere.indices.length, gl.UNSIGNED_SHORT, 0);
  }

  function drawOrbit(modelMatrix, vbo, count, color) {
    gl.disableVertexAttribArray(loc.aNormal);
    gl.disableVertexAttribArray(loc.aTexCoord);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.vertexAttribPointer(loc.aPosition, 3, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(loc.aPosition);

    gl.uniformMatrix4fv(loc.uModelMatrix, false, modelMatrix);
    gl.uniform3fv(loc.uBaseColor, color);
    gl.uniform1i(loc.uRenderMode, 2);
    gl.drawArrays(gl.LINE_LOOP, 0, count);
  }

  // Resize & Render Loop
  gl.enable(gl.DEPTH_TEST);
  const stack = new MatrixStack();
  let lastTime = performance.now();
  let frameCount = 0, fpsTimer = lastTime, currentFps = 60;
  const statsBadge = document.getElementById("stats-badge");

  function render(now) {
    const dt = (now - lastTime) / 1000.0;
    lastTime = now;

    // FPS Counter
    frameCount++;
    if (now - fpsTimer >= 500) {
      currentFps = Math.round((frameCount * 1000) / (now - fpsTimer));
      frameCount = 0;
      fpsTimer = now;
      statsBadge.textContent = `FPS: ${currentFps} | Projection: ${state.isPerspective ? "Perspective" : "Orthographic"} | Triangles: ${(sphere.indices.length / 3 * 3).toLocaleString()}`;
    }

    // Responsive Viewport
    if (canvas.width !== canvas.clientWidth || canvas.height !== canvas.clientHeight) {
      canvas.width = canvas.clientWidth;
      canvas.height = canvas.clientHeight;
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.02, 0.03, 0.07, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // Update Orbital & Rotational Angles
    if (state.isPlaying) {
      const s = state.speed * dt;
      state.sunSpin = (state.sunSpin + 14.0 * s) % 360;
      state.earthOrbit = (state.earthOrbit + 22.0 * s) % 360;
      state.earthSpin = (state.earthSpin + 110.0 * s) % 360;
      state.moonOrbit = (state.moonOrbit + 95.0 * s) % 360;
      state.moonSpin = (state.moonSpin + 95.0 * s) % 360; // 조석 고정(Tidal Locking)
    }

    // Compute Earth World Center for Camera Follow Mode
    const earthRad = radians(state.earthOrbit);
    const earthWorldX = Math.cos(earthRad) * 10.0;
    const earthWorldZ = -Math.sin(earthRad) * 10.0;
    const at = state.followEarth ? [earthWorldX, 0, earthWorldZ] : state.panTarget;

    // Camera Eye Position (Spherical Coordinates)
    const thetaRad = radians(state.camTheta);
    const phiRad = radians(state.camPhi);
    const eye = [
      at[0] + state.camRadius * Math.cos(phiRad) * Math.sin(thetaRad),
      at[1] + state.camRadius * Math.sin(phiRad),
      at[2] + state.camRadius * Math.cos(phiRad) * Math.cos(thetaRad)
    ];

    const viewMatrix = lookAt(eye, at, [0, 1, 0]);
    const aspect = canvas.width / Math.max(1, canvas.height);
    const projMatrix = state.isPerspective
      ? perspective(45.0, aspect, 0.1, 200.0)
      : ortho(-state.camRadius * 0.55 * aspect, state.camRadius * 0.55 * aspect,
              -state.camRadius * 0.55, state.camRadius * 0.55, -100.0, 200.0);

    gl.uniformMatrix4fv(loc.uViewMatrix, false, viewMatrix);
    gl.uniformMatrix4fv(loc.uProjMatrix, false, projMatrix);
    gl.uniform3fv(loc.uLightPos, [0.0, 0.0, 0.0]);
    gl.uniform3fv(loc.uEyePos, eye);
    gl.uniform1f(loc.uAmbientK, state.ambientK);
    gl.uniform1f(loc.uDiffuseK, state.diffuseK);

    // ================= HIERARCHICAL SCENE GRAPH RENDERING =================
    stack.loadIdentity();

    // [Node 0] Sun (Root at Origin)
    stack.push();
      stack.mult(rotateY(state.sunSpin));
      stack.mult(scalem(2.3, 2.3, 2.3));
      drawSphere(stack.current(), textures.sun, [1.0, 0.72, 0.15], 1);
    stack.pop();

    // Earth Orbit Ring
    if (state.showOrbits) {
      drawOrbit(stack.current(), earthOrbitVBO, 128, [0.22, 0.34, 0.52]);
    }

    // [Node 1] Earth System (Revolves around Sun)
    stack.push();
      stack.mult(rotateY(state.earthOrbit));
      stack.mult(translate(10.0, 0.0, 0.0));

      // [Node 1-A] Earth Body (Axial Tilt 23.5 deg + Self Spin; isolated via push/pop!)
      stack.push();
        stack.mult(rotateZ(23.5));
        stack.mult(rotateY(state.earthSpin));
        stack.mult(scalem(0.95, 0.95, 0.95));
        drawSphere(stack.current(), textures.earth, [0.2, 0.55, 0.9], 0, state.specularK, state.shininess);
      stack.pop();

      // Moon Orbit Ring (Centered on Earth's Orbital Position)
      if (state.showOrbits) {
        drawOrbit(stack.current(), moonOrbitVBO, 64, [0.35, 0.42, 0.55]);
      }

      // [Node 2] Moon System (Child of Earth Orbital Frame)
      stack.push();
        stack.mult(rotateY(state.moonOrbit));
        stack.mult(translate(2.4, 0.0, 0.0));
        stack.mult(rotateY(state.moonSpin));
        stack.mult(scalem(0.28, 0.28, 0.28));
        drawSphere(stack.current(), textures.moon, [0.75, 0.75, 0.78], 0, 0.12, 8.0);
      stack.pop();

    stack.pop();

    requestAnimationFrame(render);
  }

  requestAnimationFrame(render);
});
