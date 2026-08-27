/** App-level mesh state: current mesh, lazy connectivity caches, named selections, undo. */
import type { MeshData } from './core/types.ts'
import { cloneMesh, vertexCount, faceCount } from './core/types.ts'
import {
  buildAdjacency, buildCotanWeights, vertexAreas, vertexNormals, meshMetrics,
} from './core/adjacency.ts'
import type { Adjacency, CotanWeights } from './core/adjacency.ts'

interface Snapshot {
  mesh: MeshData
  uv: Float32Array | null
}

export class MeshState {
  original: MeshData
  mesh: MeshData
  uv: Float32Array | null = null
  modelName: string
  /** ARAP paint sets */
  handles = new Set<number>()
  anchors = new Set<number>()
  /** named selections — first-class citizens for the agent tool layer */
  selections = new Map<string, Int32Array>()

  private adjCache: Adjacency | null = null
  private weightsCache: CotanWeights | null = null
  private areasCache: Float64Array | null = null
  private normalsCache: Float32Array | null = null
  private undoStack: Snapshot[] = []
  private static MAX_UNDO = 12

  constructor(mesh: MeshData, name: string) {
    this.original = cloneMesh(mesh)
    this.mesh = mesh
    this.modelName = name
  }

  get adjacency(): Adjacency {
    if (!this.adjCache) this.adjCache = buildAdjacency(this.mesh)
    return this.adjCache
  }

  get weights(): CotanWeights {
    if (!this.weightsCache) this.weightsCache = buildCotanWeights(this.mesh, this.adjacency)
    return this.weightsCache
  }

  get areas(): Float64Array {
    if (!this.areasCache) this.areasCache = vertexAreas(this.mesh)
    return this.areasCache
  }

  get normals(): Float32Array {
    if (!this.normalsCache) this.normalsCache = vertexNormals(this.mesh)
    return this.normalsCache
  }

  /** Call after mutating positions only (smoothing, deformation). */
  positionsChanged(): void {
    this.weightsCache = null
    this.areasCache = null
    this.normalsCache = null
  }

  /** Call after replacing topology (simplification, new model). */
  topologyChanged(): void {
    this.adjCache = null
    this.weightsCache = null
    this.areasCache = null
    this.normalsCache = null
    this.uv = null
    this.handles.clear()
    this.anchors.clear()
    this.selections.clear()
  }

  pushUndo(): void {
    this.undoStack.push({ mesh: cloneMesh(this.mesh), uv: this.uv ? this.uv.slice() : null })
    if (this.undoStack.length > MeshState.MAX_UNDO) this.undoStack.shift()
  }

  undo(): boolean {
    const snap = this.undoStack.pop()
    if (!snap) return false
    const topoChange = snap.mesh.cells.length !== this.mesh.cells.length
    this.mesh = snap.mesh
    this.uv = snap.uv
    if (topoChange) this.topologyChanged()
    else this.positionsChanged()
    return true
  }

  get undoDepth(): number {
    return this.undoStack.length
  }

  reset(): void {
    this.mesh = cloneMesh(this.original)
    this.topologyChanged()
    this.undoStack = []
  }

  stats(): Record<string, unknown> {
    const adj = this.adjacency
    const m = meshMetrics(this.mesh)
    const p = this.mesh.positions
    let minX = Infinity, minY = Infinity, minZ = Infinity
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity
    for (let i = 0; i < p.length; i += 3) {
      minX = Math.min(minX, p[i]); maxX = Math.max(maxX, p[i])
      minY = Math.min(minY, p[i + 1]); maxY = Math.max(maxY, p[i + 1])
      minZ = Math.min(minZ, p[i + 2]); maxZ = Math.max(maxZ, p[i + 2])
    }
    return {
      model: this.modelName,
      vertices: vertexCount(this.mesh),
      faces: faceCount(this.mesh),
      boundaryLoops: adj.boundaryLoops.length,
      nonManifoldEdges: adj.nonManifoldEdges,
      surfaceArea: +m.area.toFixed(6),
      volume: +m.volume.toFixed(6),
      bbox: [maxX - minX, maxY - minY, maxZ - minZ].map(v => +v.toFixed(4)),
      hasUV: this.uv !== null,
      selections: [...this.selections.entries()].map(([name, ids]) => ({ name, count: ids.length })),
      undoDepth: this.undoDepth,
    }
  }

  /**
   * Brush selection: BFS from a seed vertex over the one-ring graph, keeping
   * vertices within euclidean `radius` of the seed position.
   */
  growSelection(seed: number, radius: number): Int32Array {
    const adj = this.adjacency
    const p = this.mesh.positions
    const sx = p[3 * seed], sy = p[3 * seed + 1], sz = p[3 * seed + 2]
    const r2 = radius * radius
    const visited = new Set<number>([seed])
    const queue = [seed]
    const out = [seed]
    while (queue.length > 0) {
      const v = queue.pop()!
      const { offsets, items } = adj.vertNeighbors
      for (let k = offsets[v]; k < offsets[v + 1]; k++) {
        const nb = items[k]
        if (visited.has(nb)) continue
        visited.add(nb)
        const dx = p[3 * nb] - sx, dy = p[3 * nb + 1] - sy, dz = p[3 * nb + 2] - sz
        if (dx * dx + dy * dy + dz * dz <= r2) {
          queue.push(nb)
          out.push(nb)
        }
      }
    }
    return Int32Array.from(out)
  }

  /** 0 = none, 1 = handle (red), 2 = anchor (green) — uploaded as a vertex attribute. */
  selectionMask(): Float32Array {
    const mask = new Float32Array(vertexCount(this.mesh))
    for (const v of this.anchors) mask[v] = 2
    for (const v of this.handles) mask[v] = 1
    return mask
  }
}
