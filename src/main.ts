/** MeshForge app shell: wires renderer, geometry kernel, interaction and the agent panel. */
import { parseOBJ, exportOBJ, makeSphere, makeHemisphere, normalizeMesh } from './core/obj.ts'
import { vertexCount, faceCount } from './core/types.ts'
import type { MeshData } from './core/types.ts'
import { vertexNormals } from './core/adjacency.ts'
import { MeshState } from './state.ts'
import { Renderer } from './gl/renderer.ts'
import { OrbitCamera } from './gl/camera.ts'
import { laplacianSmooth } from './algo/smooth.ts'
import { simplifyQEM } from './algo/simplify.ts'
import { tutteParameterize } from './algo/tutte.ts'
import { ARAPSolver } from './algo/arap.ts'
import { AgentPanel } from './agent/panel.ts'
import type { ToolHost } from './agent/tools.ts'
import { DEMO_TRAJECTORY } from './agent/demo-trajectory.ts'
import kittenRaw from './assets/Kitten.obj?raw'

const $ = <T extends HTMLElement>(sel: string): T => document.querySelector(sel) as T

class App implements ToolHost {
  state: MeshState
  renderer: Renderer
  camera = new OrbitCamera()
  mode: 'view' | 'deform' = 'view'
  brush: 'handle' | 'anchor' = 'handle'
  brushRadius = 0.15
  checker = false
  wireframe = false
  private selCounter = 0
  private arap: ARAPSolver | null = null
  private arapDirty = true
  private arapHandleOrder: Int32Array = new Int32Array(0)
  private arapHandleRest: Float64Array = new Float64Array(0)
  private frames = 0
  private fpsT0 = performance.now()

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new Renderer(canvas)
    const mesh = normalizeMesh(parseOBJ(kittenRaw))
    this.state = new MeshState(mesh, 'Kitten')
    this.uploadMesh()
  }

  // ------------------------------------------------------------ mesh loading

  loadMesh(mesh: MeshData, name: string): void {
    this.state = new MeshState(normalizeMesh(mesh), name)
    this.arap = null
    this.arapDirty = true
    this.checker = false
    ;($('#checker-toggle') as HTMLInputElement).checked = false
    this.uploadMesh()
    this.log(`加载 ${name}: ${vertexCount(this.state.mesh).toLocaleString()} 顶点 / ${faceCount(this.state.mesh).toLocaleString()} 面`, true)
  }

  private uploadMesh(): void {
    this.renderer.setMesh(this.state.mesh.positions, this.state.mesh.cells, this.state.normals)
    this.renderer.setSelectionMask(this.state.selectionMask())
    this.renderer.setUV(null)
    this.drawUVOverlay(null)
    this.updateStatus()
  }

  private refreshPositions(): void {
    this.renderer.updatePositions(this.state.mesh.positions, this.state.normals)
    this.updateStatus()
  }

  private refreshTopology(): void {
    this.arap = null
    this.arapDirty = true
    this.uploadMesh()
  }

  updateStatus(): void {
    const s = this.state
    $('#stat-mesh').textContent =
      `${s.modelName} · V ${vertexCount(s.mesh).toLocaleString()} · F ${faceCount(s.mesh).toLocaleString()}` +
      ` · 边界环 ${s.adjacency.boundaryLoops.length} · undo ${s.undoDepth}`
  }

  log(msg: string, ok: boolean): void {
    const el = document.createElement('div')
    el.className = ok ? 'op-ok' : 'op-err'
    el.textContent = msg
    const logBox = $('#op-log')
    logBox.prepend(el)
    while (logBox.childElementCount > 40) logBox.lastElementChild?.remove()
  }

  // ------------------------------------------------------------- operations

  opSmooth(method: 'explicit' | 'implicit', lambda: number, iterations: number, selectionName?: string): Record<string, unknown> {
    let selection: Uint8Array | null = null
    if (selectionName) {
      const ids = this.state.selections.get(selectionName)
      if (!ids) throw new Error(`selection "${selectionName}" not found — create it with select_vertices first`)
      selection = new Uint8Array(vertexCount(this.state.mesh))
      for (const v of ids) selection[v] = 1
    }
    this.state.pushUndo()
    const res = laplacianSmooth(this.state.mesh, this.state.adjacency, this.state.weights, {
      method, lambda, iterations, selection,
    })
    this.state.mesh = { positions: res.positions, cells: this.state.mesh.cells }
    this.state.positionsChanged()
    this.arapDirty = true
    this.refreshPositions()
    const out = {
      method, lambda, iterations,
      selection: selectionName ?? 'all',
      timeMs: +res.stats.timeMs.toFixed(1),
      dirichletBefore: +res.stats.dirichletBefore.toFixed(4),
      dirichletAfter: +res.stats.dirichletAfter.toFixed(4),
      energyDropPct: +(100 * (1 - res.stats.dirichletAfter / Math.max(res.stats.dirichletBefore, 1e-12))).toFixed(2),
      volumeChangePct: +(100 * (res.stats.volumeAfter / Math.max(res.stats.volumeBefore, 1e-12) - 1)).toFixed(2),
      pcgIters: res.stats.pcgIters,
    }
    this.log(`平滑 ${method} λ=${lambda} ×${iterations}: 能量 -${out.energyDropPct}% · 体积 ${out.volumeChangePct}% · ${out.timeMs}ms`, true)
    return out
  }

  opSimplify(targetFaces: number): Record<string, unknown> {
    this.state.pushUndo()
    const res = simplifyQEM(this.state.mesh, targetFaces)
    this.state.mesh = res.mesh
    this.state.topologyChanged()
    this.refreshTopology()
    const out = {
      targetFaces,
      inputFaces: res.stats.inputFaces,
      outputFaces: res.stats.outputFaces,
      collapses: res.stats.collapses,
      skippedNonManifold: res.stats.skippedNonManifold,
      skippedFlip: res.stats.skippedFlip,
      timeMs: +res.stats.timeMs.toFixed(1),
    }
    this.log(`QEM 简化 ${out.inputFaces.toLocaleString()} → ${out.outputFaces.toLocaleString()} 面 · ${out.timeMs}ms`, true)
    return out
  }

  opTutte(weighting: 'uniform' | 'cotan'): Record<string, unknown> {
    const res = tutteParameterize(this.state.mesh, this.state.adjacency, this.state.weights, weighting)
    if (!res.ok) {
      this.log(`参数化失败: ${res.error}`, false)
      throw new Error(res.error)
    }
    this.state.uv = res.uv
    // normalize uv into [0,1] for the checker shader
    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity
    for (let i = 0; i < res.uv.length; i += 2) {
      minU = Math.min(minU, res.uv[i]); maxU = Math.max(maxU, res.uv[i])
      minV = Math.min(minV, res.uv[i + 1]); maxV = Math.max(maxV, res.uv[i + 1])
    }
    const span = Math.max(maxU - minU, maxV - minV, 1e-12)
    const uvNorm = new Float32Array(res.uv.length)
    for (let i = 0; i < res.uv.length; i += 2) {
      uvNorm[i] = (res.uv[i] - minU) / span
      uvNorm[i + 1] = (res.uv[i + 1] - minV) / span
    }
    this.renderer.setUV(uvNorm)
    this.checker = true
    ;($('#checker-toggle') as HTMLInputElement).checked = true
    this.drawUVOverlay(uvNorm)
    const out = {
      weighting,
      flippedTriangles: res.stats.flippedTriangles,
      areaDistortion: +res.stats.areaDistortion.toFixed(4),
      boundaryVertices: res.stats.boundaryVertices,
      pcgIters: res.stats.pcgIters,
      timeMs: +res.stats.timeMs.toFixed(1),
    }
    this.log(`Tutte(${weighting}): 翻转 ${out.flippedTriangles} · 面积失真 ${out.areaDistortion} · ${out.timeMs}ms`, true)
    return out
  }

  private drawUVOverlay(uv: Float32Array | null): void {
    const canvas = $('#uv-overlay') as HTMLCanvasElement
    if (!uv) {
      canvas.classList.add('hidden')
      return
    }
    canvas.classList.remove('hidden')
    const ctx = canvas.getContext('2d')!
    const W = canvas.width, pad = 10
    ctx.clearRect(0, 0, W, W)
    ctx.strokeStyle = 'rgba(47,199,180,0.5)'
    ctx.lineWidth = 0.5
    const cells = this.state.mesh.cells
    ctx.beginPath()
    for (let f = 0; f < cells.length; f += 3) {
      for (let e = 0; e < 3; e++) {
        const a = cells[f + e], b = cells[f + ((e + 1) % 3)]
        if (a > b) continue
        ctx.moveTo(pad + uv[2 * a] * (W - 2 * pad), W - pad - uv[2 * a + 1] * (W - 2 * pad))
        ctx.lineTo(pad + uv[2 * b] * (W - 2 * pad), W - pad - uv[2 * b + 1] * (W - 2 * pad))
      }
    }
    ctx.stroke()
  }

  // ---------------------------------------------------------------- ARAP UI

  bindArap(): boolean {
    if (this.state.handles.size === 0 || this.state.anchors.size === 0) return false
    if (this.arap && !this.arapDirty) return true
    this.arap = new ARAPSolver(this.state.mesh, this.state.adjacency, this.state.weights)
    this.arapHandleOrder = Int32Array.from(this.state.handles)
    const anchors = Int32Array.from(this.state.anchors)
    this.arap.setConstraints(this.arapHandleOrder, anchors)
    const p = this.state.mesh.positions
    this.arapHandleRest = new Float64Array(this.arapHandleOrder.length * 3)
    for (let i = 0; i < this.arapHandleOrder.length; i++) {
      const v = this.arapHandleOrder[i]
      this.arapHandleRest[3 * i] = p[3 * v]
      this.arapHandleRest[3 * i + 1] = p[3 * v + 1]
      this.arapHandleRest[3 * i + 2] = p[3 * v + 2]
    }
    this.arapDirty = false
    return true
  }

  arapDrag(delta: [number, number, number], iters: number): void {
    if (!this.arap) return
    // interactive tolerance: visual convergence, not numerical — release tightens it
    this.arap.pcgTol = 1e-3
    this.arap.pcgMaxIter = 25
    const n = this.arapHandleOrder.length
    const targets = new Float32Array(n * 3)
    for (let i = 0; i < n; i++) {
      targets[3 * i] = this.arapHandleRest[3 * i] + delta[0]
      targets[3 * i + 1] = this.arapHandleRest[3 * i + 1] + delta[1]
      targets[3 * i + 2] = this.arapHandleRest[3 * i + 2] + delta[2]
    }
    this.arap.setHandleTargets(targets)
    const stats = this.arap.solve(iters)
    this.state.mesh = { positions: this.arap.getPositions(), cells: this.state.mesh.cells }
    this.state.positionsChanged()
    this.refreshPositions()
    $('#stat-fps').textContent = `ARAP E=${stats.energy.toFixed(3)} · CG ${stats.pcgIters}it`
  }

  arapStartDrag(): void {
    this.state.pushUndo()
  }

  arapEndDrag(): void {
    if (!this.arap) return
    this.arap.pcgTol = 1e-6
    this.arap.pcgMaxIter = 200
    this.arap.solve(8)
    this.state.mesh = { positions: this.arap.getPositions(), cells: this.state.mesh.cells }
    this.state.positionsChanged()
    // rebind rest pose so consecutive drags compose naturally
    this.arapDirty = true
    this.refreshPositions()
    this.log('ARAP 拖拽收敛 (+8 iters)', true)
  }

  paint(faceId: number): number {
    const cells = this.state.mesh.cells
    const seed = cells[3 * faceId]
    const ids = this.state.growSelection(seed, this.brushRadius)
    const target = this.brush === 'handle' ? this.state.handles : this.state.anchors
    const other = this.brush === 'handle' ? this.state.anchors : this.state.handles
    for (const v of ids) {
      target.add(v)
      other.delete(v)
    }
    this.arapDirty = true
    this.renderer.setSelectionMask(this.state.selectionMask())
    return ids.length
  }

  isHandleFace(faceId: number): boolean {
    const cells = this.state.mesh.cells
    return (
      this.state.handles.has(cells[3 * faceId]) ||
      this.state.handles.has(cells[3 * faceId + 1]) ||
      this.state.handles.has(cells[3 * faceId + 2])
    )
  }

  facePosition(faceId: number): [number, number, number] {
    const cells = this.state.mesh.cells
    const p = this.state.mesh.positions
    const a = cells[3 * faceId]
    return [p[3 * a], p[3 * a + 1], p[3 * a + 2]]
  }

  clearConstraints(): void {
    this.state.handles.clear()
    this.state.anchors.clear()
    this.arap = null
    this.arapDirty = true
    this.renderer.setSelectionMask(this.state.selectionMask())
  }

  // ------------------------------------------------------- ToolHost (agent)

  getStats(): Record<string, unknown> {
    return this.state.stats()
  }

  selectVertices(input: Record<string, unknown>): Record<string, unknown> {
    const mode = input.mode as string
    const nV = vertexCount(this.state.mesh)
    const p = this.state.mesh.positions
    const ids: number[] = []
    if (mode === 'sphere') {
      const c = input.center as number[] | undefined
      const r = (input.radius as number | undefined) ?? 0.2
      if (!c || c.length !== 3) throw new Error('sphere mode requires center [x,y,z]')
      const r2 = r * r
      for (let v = 0; v < nV; v++) {
        const dx = p[3 * v] - c[0], dy = p[3 * v + 1] - c[1], dz = p[3 * v + 2] - c[2]
        if (dx * dx + dy * dy + dz * dz <= r2) ids.push(v)
      }
    } else if (mode === 'axis_band') {
      const axis = { x: 0, y: 1, z: 2 }[(input.axis as string) ?? 'y']
      if (axis === undefined) throw new Error('axis must be x/y/z')
      const lo = (input.min as number | undefined) ?? -Infinity
      const hi = (input.max as number | undefined) ?? Infinity
      for (let v = 0; v < nV; v++) {
        const c = p[3 * v + axis]
        if (c >= lo && c <= hi) ids.push(v)
      }
    } else if (mode === 'boundary') {
      const bv = this.state.adjacency.isBoundaryVertex
      for (let v = 0; v < nV; v++) if (bv[v]) ids.push(v)
    } else if (mode === 'all') {
      for (let v = 0; v < nV; v++) ids.push(v)
    } else {
      throw new Error(`unknown mode: ${mode}`)
    }
    if (ids.length === 0) throw new Error('selection is empty — adjust parameters (mesh spans roughly [-1,1])')
    const name = (input.name as string | undefined) ?? `sel_${++this.selCounter}`
    this.state.selections.set(name, Int32Array.from(ids))
    this.log(`选区 ${name}: ${ids.length} 顶点 (${mode})`, true)
    return { name, mode, vertexCount: ids.length, totalVertices: nV }
  }

  smooth(input: Record<string, unknown>): Record<string, unknown> {
    return this.opSmooth(
      input.method as 'explicit' | 'implicit',
      input.lambda as number,
      input.iterations as number,
      input.selection as string | undefined,
    )
  }

  simplify(input: Record<string, unknown>): Record<string, unknown> {
    return this.opSimplify(input.target_faces as number)
  }

  parameterize(input: Record<string, unknown>): Record<string, unknown> {
    return this.opTutte((input.weighting as 'uniform' | 'cotan') ?? 'cotan')
  }

  arapDeform(input: Record<string, unknown>): Record<string, unknown> {
    const handleSel = this.state.selections.get(input.handle_selection as string)
    const anchorSel = this.state.selections.get(input.anchor_selection as string)
    if (!handleSel) throw new Error(`handle selection "${input.handle_selection}" not found`)
    if (!anchorSel) throw new Error(`anchor selection "${input.anchor_selection}" not found`)
    const t = input.translation as number[]
    const iters = Math.max(1, Math.min(50, (input.iterations as number) ?? 8))
    this.state.pushUndo()
    const solver = new ARAPSolver(this.state.mesh, this.state.adjacency, this.state.weights)
    solver.setConstraints(handleSel, anchorSel)
    const p = this.state.mesh.positions
    const targets = new Float32Array(handleSel.length * 3)
    for (let i = 0; i < handleSel.length; i++) {
      const v = handleSel[i]
      targets[3 * i] = p[3 * v] + t[0]
      targets[3 * i + 1] = p[3 * v + 1] + t[1]
      targets[3 * i + 2] = p[3 * v + 2] + t[2]
    }
    solver.setHandleTargets(targets)
    const stats = solver.solve(iters)
    const before = this.state.mesh.positions
    const after = solver.getPositions()
    let maxDisp = 0
    for (let v = 0; v < before.length; v += 3) {
      const d = Math.hypot(after[v] - before[v], after[v + 1] - before[v + 1], after[v + 2] - before[v + 2])
      if (d > maxDisp) maxDisp = d
    }
    this.state.mesh = { positions: after, cells: this.state.mesh.cells }
    this.state.positionsChanged()
    this.arapDirty = true
    this.refreshPositions()
    const out = {
      handles: handleSel.length,
      anchors: anchorSel.length,
      translation: t,
      iterations: iters,
      arapEnergy: +stats.energy.toFixed(5),
      pcgIters: stats.pcgIters,
      maxDisplacement: +maxDisp.toFixed(4),
    }
    this.log(`ARAP 变形: ${handleSel.length} handles · E=${out.arapEnergy}`, true)
    return out
  }

  screenshot(view: string): string {
    const saved = { yaw: this.camera.yaw, pitch: this.camera.pitch }
    if (view === 'front') { this.camera.yaw = 0; this.camera.pitch = 0.1 }
    else if (view === 'side') { this.camera.yaw = Math.PI / 2; this.camera.pitch = 0.1 }
    else if (view === 'top') { this.camera.yaw = 0; this.camera.pitch = 1.35 }
    this.renderer.render(this.camera, { mode: this.checker ? 'checker' : 'shaded', wireframe: this.wireframe })
    const url = this.renderer.screenshot(640)
    this.camera.yaw = saved.yaw
    this.camera.pitch = saved.pitch
    return url
  }

  undo(): Record<string, unknown> {
    const ok = this.state.undo()
    if (ok) {
      this.refreshTopology()
      this.log('撤销', true)
    }
    return { undone: ok, ...this.state.stats() }
  }

  reset(): Record<string, unknown> {
    this.state.reset()
    this.refreshTopology()
    this.log('重置为原始模型', true)
    return this.state.stats()
  }

  // ------------------------------------------------------------- frame loop

  frame(): void {
    this.renderer.render(this.camera, { mode: this.checker ? 'checker' : 'shaded', wireframe: this.wireframe })
    this.frames++
    const now = performance.now()
    if (now - this.fpsT0 > 800) {
      const fps = (this.frames * 1000) / (now - this.fpsT0)
      $('#stat-fps').textContent = `${fps.toFixed(0)} fps`
      this.frames = 0
      this.fpsT0 = now
    }
  }
}

// ================================================================ bootstrap

const canvas = $('#viewport') as HTMLCanvasElement
const app = new App(canvas)

// expose for demo-trajectory recording & headless verification
interface MeshforgeDebug {
  app: App
  panel: AgentPanel | null
}
;(window as unknown as { __meshforge: MeshforgeDebug }).__meshforge = { app, panel: null }

// ---- agent panel
const panel = new AgentPanel($('#agent-root'), app, DEMO_TRAJECTORY)
;(window as unknown as { __meshforge: MeshforgeDebug }).__meshforge.panel = panel

// ---- model switching
$('#model-switch').addEventListener('click', e => {
  const btn = (e.target as HTMLElement).closest('[data-model]') as HTMLElement | null
  if (!btn) return
  const which = btn.dataset.model
  if (which === 'kitten') app.loadMesh(parseOBJ(kittenRaw), 'Kitten')
  else if (which === 'noisy-sphere') app.loadMesh(makeSphere(96, 64, 1, 0.025), 'NoisySphere')
  else if (which === 'hemisphere') app.loadMesh(makeHemisphere(96, 48), 'Hemisphere')
  else if (which === 'horse') {
    void fetch(`${import.meta.env.BASE_URL}models/Horse.obj`)
      .then(r => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        return r.text()
      })
      .then(text => app.loadMesh(parseOBJ(text), 'Horse'))
      .catch(() => app.log('Horse 模型仅在完整部署可用(单文件版未内置)', false))
  }
})

$('#file-input').addEventListener('change', e => {
  const file = (e.target as HTMLInputElement).files?.[0]
  if (!file) return
  void file.text().then(text => app.loadMesh(parseOBJ(text), file.name.replace(/\.obj$/i, '')))
})

document.body.addEventListener('dragover', e => {
  e.preventDefault()
  document.body.classList.add('dragging')
})
document.body.addEventListener('dragleave', () => document.body.classList.remove('dragging'))
document.body.addEventListener('drop', e => {
  e.preventDefault()
  document.body.classList.remove('dragging')
  const file = e.dataTransfer?.files?.[0]
  if (file && /\.obj$/i.test(file.name)) {
    void file.text().then(text => app.loadMesh(parseOBJ(text), file.name.replace(/\.obj$/i, '')))
  }
})

// ---- mode & brush
$('#mode-seg').addEventListener('click', e => {
  const btn = (e.target as HTMLElement).closest('[data-mode]') as HTMLElement | null
  if (!btn) return
  app.mode = btn.dataset.mode as 'view' | 'deform'
  document.querySelectorAll('#mode-seg .seg-btn').forEach(b => b.classList.toggle('active', b === btn))
  $('#deform-tools').classList.toggle('hidden', app.mode !== 'deform')
})
$('#brush-seg').addEventListener('click', e => {
  const btn = (e.target as HTMLElement).closest('[data-brush]') as HTMLElement | null
  if (!btn) return
  app.brush = btn.dataset.brush as 'handle' | 'anchor'
  document.querySelectorAll('#brush-seg .seg-btn').forEach(b => b.classList.toggle('active', b === btn))
})
{
  const radius = $('#brush-radius') as HTMLInputElement
  radius.addEventListener('input', () => {
    app.brushRadius = +radius.value
    $('#brush-radius-val').textContent = radius.value
  })
}
$('#clear-constraints').addEventListener('click', () => app.clearConstraints())

// ---- algorithm panels
{
  const lambda = $('#smooth-lambda') as HTMLInputElement
  const iters = $('#smooth-iters') as HTMLInputElement
  lambda.addEventListener('input', () => ($('#smooth-lambda-val').textContent = lambda.value))
  iters.addEventListener('input', () => ($('#smooth-iters-val').textContent = iters.value))
  $('#smooth-run').addEventListener('click', () => {
    try {
      app.opSmooth(
        ($('#smooth-method') as HTMLSelectElement).value as 'explicit' | 'implicit',
        +lambda.value,
        +iters.value,
      )
    } catch (err) {
      app.log(String(err), false)
    }
  })
}
{
  const ratio = $('#simplify-ratio') as HTMLInputElement
  ratio.addEventListener('input', () => ($('#simplify-ratio-val').textContent = `${ratio.value}%`))
  $('#simplify-run').addEventListener('click', () => {
    try {
      const target = Math.max(10, Math.round((faceCount(app.state.mesh) * +ratio.value) / 100))
      app.opSimplify(target)
    } catch (err) {
      app.log(String(err), false)
    }
  })
}
$('#tutte-run').addEventListener('click', () => {
  try {
    app.opTutte(($('#tutte-weighting') as HTMLSelectElement).value as 'uniform' | 'cotan')
  } catch {
    /* already logged */
  }
})

// ---- display toggles
$('#wireframe-toggle').addEventListener('change', e => {
  app.wireframe = (e.target as HTMLInputElement).checked
})
$('#checker-toggle').addEventListener('change', e => {
  app.checker = (e.target as HTMLInputElement).checked
})

// ---- undo / export
$('#undo-btn').addEventListener('click', () => app.undo())
document.addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'z') {
    e.preventDefault()
    app.undo()
  }
})
$('#export-btn').addEventListener('click', () => {
  const blob = new Blob([exportOBJ(app.state.mesh)], { type: 'text/plain' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = `${app.state.modelName}-meshforge.obj`
  a.click()
  URL.revokeObjectURL(a.href)
})

// ---- pointer interaction
type DragKind = 'orbit' | 'pan' | 'paint' | 'arap' | null
let dragKind: DragKind = null
let lastX = 0
let lastY = 0
let arapAnchor: [number, number, number] = [0, 0, 0]
let arapStart: [number, number, number] = [0, 0, 0]

canvas.addEventListener('contextmenu', e => e.preventDefault())
canvas.addEventListener('pointerdown', e => {
  canvas.setPointerCapture(e.pointerId)
  lastX = e.clientX
  lastY = e.clientY
  const rect = canvas.getBoundingClientRect()
  const px = e.clientX - rect.left
  const py = e.clientY - rect.top

  if (e.button === 2) { dragKind = 'pan'; return }
  if (e.button === 1) { dragKind = 'orbit'; return }
  if (app.mode === 'view') { dragKind = 'orbit'; return }

  // deform mode, left button: drag a handle face, else paint
  const face = app.renderer.pickFace(px, py, app.camera)
  if (face < 0) { dragKind = 'orbit'; return }
  if (app.isHandleFace(face)) {
    const ok = app.bindArap()
    if (!ok) {
      app.log('先用绿色笔刷画锚点,再拖拽红色 handle', false)
      dragKind = 'paint'
      app.paint(face)
      return
    }
    dragKind = 'arap'
    arapAnchor = app.facePosition(face)
    arapStart = app.camera.dragPoint(px, py, rect.width, rect.height, arapAnchor)
    app.arapStartDrag()
    return
  }
  dragKind = 'paint'
  app.paint(face)
})
canvas.addEventListener('pointermove', e => {
  const dx = e.clientX - lastX
  const dy = e.clientY - lastY
  lastX = e.clientX
  lastY = e.clientY
  const rect = canvas.getBoundingClientRect()
  const px = e.clientX - rect.left
  const py = e.clientY - rect.top

  switch (dragKind) {
    case 'orbit':
      app.camera.rotate(dx, dy)
      break
    case 'pan':
      app.camera.pan(dx, dy, rect.height)
      break
    case 'paint': {
      const face = app.renderer.pickFace(px, py, app.camera)
      if (face >= 0) app.paint(face)
      break
    }
    case 'arap': {
      const cur = app.camera.dragPoint(px, py, rect.width, rect.height, arapAnchor)
      app.arapDrag([cur[0] - arapStart[0], cur[1] - arapStart[1], cur[2] - arapStart[2]], 1)
      break
    }
  }
})
canvas.addEventListener('pointerup', () => {
  if (dragKind === 'arap') app.arapEndDrag()
  dragKind = null
})
canvas.addEventListener('wheel', e => {
  e.preventDefault()
  app.camera.dolly(e.deltaY)
}, { passive: false })

// ---- render loop
const loop = (): void => {
  app.frame()
  requestAnimationFrame(loop)
}
loop()
