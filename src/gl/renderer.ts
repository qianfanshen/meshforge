/**
 * Hand-written WebGL2 renderer — no Three.js, no abstraction library.
 * Blinn-Phong shading, wireframe overlay, UV-checker preview, point pass for
 * selected vertices, and an ID-buffer picking pass (face ids encoded to RGB).
 */
import { OrbitCamera } from './camera.ts'

const MESH_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in float aSel;
layout(location=3) in vec2 aUV;
uniform mat4 uVP;
out vec3 vNormal;
out vec3 vPos;
out float vSel;
out vec2 vUV;
void main() {
  vNormal = aNormal;
  vPos = aPos;
  vSel = aSel;
  vUV = aUV;
  gl_Position = uVP * vec4(aPos, 1.0);
}`

const MESH_FS = `#version 300 es
precision highp float;
in vec3 vNormal;
in vec3 vPos;
in float vSel;
in vec2 vUV;
uniform vec3 uEye;
uniform vec3 uColor;
uniform int uMode;        // 0 shaded, 1 uv checker
uniform float uChecker;
out vec4 outColor;
void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye - vPos);
  if (!gl_FrontFacing) N = -N;
  vec3 L = V; // headlight
  float diff = max(dot(N, L), 0.0);
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 48.0);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.5);

  vec3 base = uColor;
  if (uMode == 1) {
    float cx = floor(vUV.x * uChecker);
    float cy = floor(vUV.y * uChecker);
    float c = mod(cx + cy, 2.0);
    base = mix(vec3(0.16, 0.19, 0.23), vec3(0.85, 0.88, 0.9), c);
  }
  if (vSel > 1.5) base = mix(base, vec3(0.22, 0.85, 0.5), 0.7);       // anchor: green
  else if (vSel > 0.5) base = mix(base, vec3(0.95, 0.35, 0.3), 0.7);  // handle: red

  vec3 col = base * (0.22 + 0.72 * diff) + vec3(0.9) * spec * 0.25 + vec3(0.25, 0.3, 0.36) * rim * 0.35;
  outColor = vec4(col, 1.0);
}`

const FLAT_VS = `#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uVP;
void main() { gl_Position = uVP * vec4(aPos, 1.0); }`

const FLAT_FS = `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 outColor;
void main() { outColor = uColor; }`

const POINT_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=2) in float aSel;
uniform mat4 uVP;
out float vSel;
void main() {
  vSel = aSel;
  gl_Position = uVP * vec4(aPos, 1.0);
  gl_PointSize = aSel > 0.5 ? 6.0 : 0.0;
}`

const POINT_FS = `#version 300 es
precision highp float;
in float vSel;
out vec4 outColor;
void main() {
  if (vSel < 0.5) discard;
  vec2 d = gl_PointCoord - vec2(0.5);
  if (dot(d, d) > 0.25) discard;
  outColor = vSel > 1.5 ? vec4(0.15, 0.9, 0.45, 1.0) : vec4(1.0, 0.3, 0.25, 1.0);
}`

const PICK_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aID;
uniform mat4 uVP;
out vec3 vID;
void main() { vID = aID; gl_Position = uVP * vec4(aPos, 1.0); }`

const PICK_FS = `#version 300 es
precision highp float;
in vec3 vID;
out vec4 outColor;
void main() { outColor = vec4(vID, 1.0); }`

function compile(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const make = (type: number, src: string): WebGLShader => {
    const s = gl.createShader(type)!
    gl.shaderSource(s, src)
    gl.compileShader(s)
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error('shader compile failed: ' + gl.getShaderInfoLog(s))
    }
    return s
  }
  const p = gl.createProgram()!
  gl.attachShader(p, make(gl.VERTEX_SHADER, vsSrc))
  gl.attachShader(p, make(gl.FRAGMENT_SHADER, fsSrc))
  gl.linkProgram(p)
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error('program link failed: ' + gl.getProgramInfoLog(p))
  }
  return p
}

export type DisplayMode = 'shaded' | 'checker'

export class Renderer {
  readonly canvas: HTMLCanvasElement
  private gl: WebGL2RenderingContext
  private meshProg: WebGLProgram
  private flatProg: WebGLProgram
  private pointProg: WebGLProgram
  private pickProg: WebGLProgram

  private vao: WebGLVertexArrayObject
  private posBuf: WebGLBuffer
  private normalBuf: WebGLBuffer
  private selBuf: WebGLBuffer
  private uvBuf: WebGLBuffer
  private triIdx: WebGLBuffer
  private edgeIdx: WebGLBuffer
  private nTriIndices = 0
  private nEdgeIndices = 0
  private nVerts = 0

  private pickVao: WebGLVertexArrayObject
  private pickPosBuf: WebGLBuffer
  private pickIdBuf: WebGLBuffer
  private pickFBO: WebGLFramebuffer
  private pickTex: WebGLTexture
  private pickDepth: WebGLRenderbuffer
  private pickW = 0
  private pickH = 0
  private pickDirty = true
  private lastPositions: Float32Array | null = null
  private lastCells: Uint32Array | null = null

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas
    const gl = canvas.getContext('webgl2', { antialias: true, preserveDrawingBuffer: true })
    if (!gl) throw new Error('WebGL2 not available')
    this.gl = gl
    this.meshProg = compile(gl, MESH_VS, MESH_FS)
    this.flatProg = compile(gl, FLAT_VS, FLAT_FS)
    this.pointProg = compile(gl, POINT_VS, POINT_FS)
    this.pickProg = compile(gl, PICK_VS, PICK_FS)

    this.vao = gl.createVertexArray()!
    this.posBuf = gl.createBuffer()!
    this.normalBuf = gl.createBuffer()!
    this.selBuf = gl.createBuffer()!
    this.uvBuf = gl.createBuffer()!
    this.triIdx = gl.createBuffer()!
    this.edgeIdx = gl.createBuffer()!

    this.pickVao = gl.createVertexArray()!
    this.pickPosBuf = gl.createBuffer()!
    this.pickIdBuf = gl.createBuffer()!
    this.pickFBO = gl.createFramebuffer()!
    this.pickTex = gl.createTexture()!
    this.pickDepth = gl.createRenderbuffer()!

    gl.enable(gl.DEPTH_TEST)
  }

  setMesh(positions: Float32Array, cells: Uint32Array, normals: Float32Array): void {
    const gl = this.gl
    this.nVerts = positions.length / 3
    this.lastPositions = positions
    this.lastCells = cells
    gl.bindVertexArray(this.vao)

    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf)
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0)

    gl.bindBuffer(gl.ARRAY_BUFFER, this.normalBuf)
    gl.bufferData(gl.ARRAY_BUFFER, normals, gl.DYNAMIC_DRAW)
    gl.enableVertexAttribArray(1)
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0)

    gl.bindBuffer(gl.ARRAY_BUFFER, this.selBuf)
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(this.nVerts), gl.DYNAMIC_DRAW)
    gl.enableVertexAttribArray(2)
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0)

    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf)
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(this.nVerts * 2), gl.DYNAMIC_DRAW)
    gl.enableVertexAttribArray(3)
    gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0)

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.triIdx)
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, cells, gl.STATIC_DRAW)
    this.nTriIndices = cells.length

    // unique undirected edges for the wireframe overlay
    const edgeSet = new Set<number>()
    const nV = this.nVerts
    for (let f = 0; f < cells.length; f += 3) {
      for (let e = 0; e < 3; e++) {
        const a = cells[f + e], b = cells[f + ((e + 1) % 3)]
        edgeSet.add(a < b ? a * nV + b : b * nV + a)
      }
    }
    const edges = new Uint32Array(edgeSet.size * 2)
    let k = 0
    for (const key of edgeSet) {
      edges[k++] = Math.floor(key / nV)
      edges[k++] = key % nV
    }
    gl.bindVertexArray(null)
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.edgeIdx)
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, edges, gl.STATIC_DRAW)
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null)
    this.nEdgeIndices = edges.length

    this.pickDirty = true
  }

  /** Fast path used during interactive deformation. */
  updatePositions(positions: Float32Array, normals: Float32Array): void {
    const gl = this.gl
    this.lastPositions = positions
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf)
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, positions)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.normalBuf)
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, normals)
    this.pickDirty = true
  }

  setSelectionMask(mask: Float32Array): void {
    const gl = this.gl
    gl.bindBuffer(gl.ARRAY_BUFFER, this.selBuf)
    gl.bufferData(gl.ARRAY_BUFFER, mask, gl.DYNAMIC_DRAW)
  }

  setUV(uv: Float32Array | null): void {
    const gl = this.gl
    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf)
    gl.bufferData(gl.ARRAY_BUFFER, uv ?? new Float32Array(this.nVerts * 2), gl.DYNAMIC_DRAW)
  }

  resize(): boolean {
    const c = this.canvas
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const w = Math.floor(c.clientWidth * dpr)
    const h = Math.floor(c.clientHeight * dpr)
    if (c.width !== w || c.height !== h) {
      c.width = w
      c.height = h
      return true
    }
    return false
  }

  render(camera: OrbitCamera, opts: { mode: DisplayMode; wireframe: boolean; checkerScale?: number }): void {
    const gl = this.gl
    this.resize()
    const { width, height } = this.canvas
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.viewport(0, 0, width, height)
    gl.clearColor(0.075, 0.09, 0.11, 1)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    if (this.nTriIndices === 0) return

    const vp = camera.viewProj(width / height)
    const eye = camera.eye()

    gl.bindVertexArray(this.vao)
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.triIdx)
    gl.useProgram(this.meshProg)
    gl.uniformMatrix4fv(gl.getUniformLocation(this.meshProg, 'uVP'), false, vp)
    gl.uniform3f(gl.getUniformLocation(this.meshProg, 'uEye'), eye[0], eye[1], eye[2])
    gl.uniform3f(gl.getUniformLocation(this.meshProg, 'uColor'), 0.62, 0.66, 0.72)
    gl.uniform1i(gl.getUniformLocation(this.meshProg, 'uMode'), opts.mode === 'checker' ? 1 : 0)
    gl.uniform1f(gl.getUniformLocation(this.meshProg, 'uChecker'), opts.checkerScale ?? 24)
    gl.enable(gl.POLYGON_OFFSET_FILL)
    gl.polygonOffset(1, 1)
    gl.drawElements(gl.TRIANGLES, this.nTriIndices, gl.UNSIGNED_INT, 0)
    gl.disable(gl.POLYGON_OFFSET_FILL)

    if (opts.wireframe) {
      gl.useProgram(this.flatProg)
      gl.uniformMatrix4fv(gl.getUniformLocation(this.flatProg, 'uVP'), false, vp)
      gl.uniform4f(gl.getUniformLocation(this.flatProg, 'uColor'), 0.35, 0.75, 0.7, 0.55)
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.edgeIdx)
      gl.drawElements(gl.LINES, this.nEdgeIndices, gl.UNSIGNED_INT, 0)
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.triIdx)
    }

    // selected vertices as crisp points
    gl.useProgram(this.pointProg)
    gl.uniformMatrix4fv(gl.getUniformLocation(this.pointProg, 'uVP'), false, vp)
    gl.drawArrays(gl.POINTS, 0, this.nVerts)

    gl.bindVertexArray(null)
  }

  /** ID-buffer picking: returns face index under (px, py) in CSS pixels, or -1. */
  pickFace(px: number, py: number, camera: OrbitCamera): number {
    const gl = this.gl
    const { width, height } = this.canvas
    if (!this.lastPositions || !this.lastCells || width === 0) return -1

    if (this.pickDirty) this.rebuildPickBuffers()
    if (this.pickW !== width || this.pickH !== height) this.resizePickTarget(width, height)

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFBO)
    gl.viewport(0, 0, width, height)
    gl.clearColor(1, 1, 1, 1)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    gl.useProgram(this.pickProg)
    gl.uniformMatrix4fv(gl.getUniformLocation(this.pickProg, 'uVP'), false, camera.viewProj(width / height))
    gl.bindVertexArray(this.pickVao)
    gl.drawArrays(gl.TRIANGLES, 0, this.lastCells.length)
    gl.bindVertexArray(null)

    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const x = Math.max(0, Math.min(width - 1, Math.floor(px * dpr)))
    const y = Math.max(0, Math.min(height - 1, height - 1 - Math.floor(py * dpr)))
    const pixel = new Uint8Array(4)
    gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)

    const id = pixel[0] * 65536 + pixel[1] * 256 + pixel[2]
    if (id === 0xffffff) return -1
    const nF = this.lastCells.length / 3
    return id < nF ? id : -1
  }

  private rebuildPickBuffers(): void {
    const gl = this.gl
    const cells = this.lastCells!
    const positions = this.lastPositions!
    const n = cells.length
    const pos = new Float32Array(n * 3)
    const ids = new Float32Array(n * 3)
    for (let i = 0; i < n; i++) {
      const v = cells[i]
      pos[3 * i] = positions[3 * v]
      pos[3 * i + 1] = positions[3 * v + 1]
      pos[3 * i + 2] = positions[3 * v + 2]
      const f = Math.floor(i / 3)
      ids[3 * i] = ((f >> 16) & 0xff) / 255
      ids[3 * i + 1] = ((f >> 8) & 0xff) / 255
      ids[3 * i + 2] = (f & 0xff) / 255
    }
    gl.bindVertexArray(this.pickVao)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pickPosBuf)
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.DYNAMIC_DRAW)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pickIdBuf)
    gl.bufferData(gl.ARRAY_BUFFER, ids, gl.DYNAMIC_DRAW)
    gl.enableVertexAttribArray(1)
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0)
    gl.bindVertexArray(null)
    this.pickDirty = false
  }

  private resizePickTarget(w: number, h: number): void {
    const gl = this.gl
    gl.bindTexture(gl.TEXTURE_2D, this.pickTex)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.pickDepth)
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h)
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFBO)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.pickTex, 0)
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.pickDepth)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    this.pickW = w
    this.pickH = h
  }

  screenshot(maxSize = 800): string {
    const c = this.canvas
    const scale = Math.min(1, maxSize / Math.max(c.width, c.height))
    if (scale >= 1) return c.toDataURL('image/png')
    const off = document.createElement('canvas')
    off.width = Math.round(c.width * scale)
    off.height = Math.round(c.height * scale)
    const ctx = off.getContext('2d')!
    ctx.drawImage(c, 0, 0, off.width, off.height)
    return off.toDataURL('image/png')
  }
}
