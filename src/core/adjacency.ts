/**
 * Mesh connectivity in flat CSR-style arrays (no per-element JS objects),
 * plus the differential-geometry building blocks shared by all algorithms:
 * cotangent weights, barycentric vertex areas, normals, and *ordered*
 * boundary loops — the original course project's Tutte bug came from
 * placing boundary vertices in set order instead of loop order.
 */
import type { MeshData } from './types.ts'
import { vertexCount, faceCount } from './types.ts'

export interface CSRAdj {
  offsets: Int32Array
  items: Int32Array
}

export interface Adjacency {
  nV: number
  nF: number
  /** one-ring vertex neighbours (unique, unordered) */
  vertNeighbors: CSRAdj
  /** faces incident to each vertex */
  vertFaces: CSRAdj
  isBoundaryVertex: Uint8Array
  /** each loop is an ordered list of vertex ids along the boundary */
  boundaryLoops: Int32Array[]
  /** number of non-manifold undirected edges (adjacent to >2 faces) */
  nonManifoldEdges: number
}

/** Cotangent weights stored on the same sparsity pattern as vertNeighbors. */
export interface CotanWeights {
  offsets: Int32Array
  items: Int32Array
  /** w[k] is the cot weight of edge (i, items[k]); may be negative on obtuse pairs */
  weights: Float64Array
  /** rowSum[i] = sum_j w_ij */
  rowSum: Float64Array
}

const edgeKey = (a: number, b: number, nV: number): number =>
  a < b ? a * nV + b : b * nV + a

export function buildAdjacency(mesh: MeshData): Adjacency {
  const nV = vertexCount(mesh)
  const nF = faceCount(mesh)
  const cells = mesh.cells

  // undirected edge -> face count, plus directed boundary half-edges
  const edgeFaceCount = new Map<number, number>()
  for (let f = 0; f < nF; f++) {
    for (let e = 0; e < 3; e++) {
      const a = cells[3 * f + e]
      const b = cells[3 * f + ((e + 1) % 3)]
      const key = edgeKey(a, b, nV)
      edgeFaceCount.set(key, (edgeFaceCount.get(key) ?? 0) + 1)
    }
  }
  let nonManifoldEdges = 0
  for (const c of edgeFaceCount.values()) if (c > 2) nonManifoldEdges++

  // vertex neighbours from unique edges
  const nbrCount = new Int32Array(nV)
  for (const key of edgeFaceCount.keys()) {
    const a = Math.floor(key / nV)
    const b = key - a * nV
    nbrCount[a]++
    nbrCount[b]++
  }
  const nOff = new Int32Array(nV + 1)
  for (let i = 0; i < nV; i++) nOff[i + 1] = nOff[i] + nbrCount[i]
  const nItems = new Int32Array(nOff[nV])
  const nCursor = nOff.slice(0, nV)
  for (const key of edgeFaceCount.keys()) {
    const a = Math.floor(key / nV)
    const b = key - a * nV
    nItems[nCursor[a]++] = b
    nItems[nCursor[b]++] = a
  }

  // vertex faces
  const vfCount = new Int32Array(nV)
  for (let k = 0; k < cells.length; k++) vfCount[cells[k]]++
  const vfOff = new Int32Array(nV + 1)
  for (let i = 0; i < nV; i++) vfOff[i + 1] = vfOff[i] + vfCount[i]
  const vfItems = new Int32Array(vfOff[nV])
  const vfCursor = vfOff.slice(0, nV)
  for (let f = 0; f < nF; f++) {
    for (let e = 0; e < 3; e++) vfItems[vfCursor[cells[3 * f + e]]++] = f
  }

  // Boundary: an undirected edge with exactly one face. For a CCW face (a,b,c)
  // whose edge a->b is unpaired, the boundary is walked in direction b->a so
  // that boundary loops run CCW around holes. Build next-map and trace loops.
  const isBoundaryVertex = new Uint8Array(nV)
  const boundaryNext = new Map<number, number>()
  for (let f = 0; f < nF; f++) {
    for (let e = 0; e < 3; e++) {
      const a = cells[3 * f + e]
      const b = cells[3 * f + ((e + 1) % 3)]
      if (edgeFaceCount.get(edgeKey(a, b, nV)) === 1) {
        isBoundaryVertex[a] = 1
        isBoundaryVertex[b] = 1
        boundaryNext.set(b, a)
      }
    }
  }
  const boundaryLoops: Int32Array[] = []
  const visited = new Set<number>()
  for (const start of boundaryNext.keys()) {
    if (visited.has(start)) continue
    const loop: number[] = []
    let v = start
    while (!visited.has(v)) {
      visited.add(v)
      loop.push(v)
      const next = boundaryNext.get(v)
      if (next === undefined) break
      v = next
    }
    if (loop.length >= 3) boundaryLoops.push(Int32Array.from(loop))
  }
  boundaryLoops.sort((a, b) => b.length - a.length)

  return {
    nV, nF,
    vertNeighbors: { offsets: nOff, items: nItems },
    vertFaces: { offsets: vfOff, items: vfItems },
    isBoundaryVertex,
    boundaryLoops,
    nonManifoldEdges,
  }
}

/**
 * Cotangent edge weights: w_ij = (cot α + cot β) / 2 over the one or two
 * triangles containing edge (i,j). Individual cot values are clamped to
 * ±COT_CLAMP to survive degenerate triangles (the original Python code
 * had no clamping and used acos + cos/sin).
 */
const COT_CLAMP = 1e4

export function buildCotanWeights(mesh: MeshData, adj: Adjacency): CotanWeights {
  const { positions, cells } = mesh
  const nV = adj.nV
  const offsets = adj.vertNeighbors.offsets
  const items = adj.vertNeighbors.items
  const weights = new Float64Array(items.length)

  const findSlot = (i: number, j: number): number => {
    for (let k = offsets[i]; k < offsets[i + 1]; k++) if (items[k] === j) return k
    return -1
  }

  const nF = faceCount(mesh)
  for (let f = 0; f < nF; f++) {
    const a = cells[3 * f], b = cells[3 * f + 1], c = cells[3 * f + 2]
    accumulateCorner(positions, a, b, c, weights, findSlot)
    accumulateCorner(positions, b, c, a, weights, findSlot)
    accumulateCorner(positions, c, a, b, weights, findSlot)
  }

  const rowSum = new Float64Array(nV)
  for (let i = 0; i < nV; i++) {
    for (let k = offsets[i]; k < offsets[i + 1]; k++) rowSum[i] += weights[k]
  }
  return { offsets, items, weights, rowSum }
}

/** corner at vertex `apex` contributes cot(angle)/2 to the opposite edge (i,j) */
function accumulateCorner(
  positions: Float32Array,
  apex: number, i: number, j: number,
  weights: Float64Array,
  findSlot: (i: number, j: number) => number,
): void {
  const ux = positions[3 * i] - positions[3 * apex]
  const uy = positions[3 * i + 1] - positions[3 * apex + 1]
  const uz = positions[3 * i + 2] - positions[3 * apex + 2]
  const vx = positions[3 * j] - positions[3 * apex]
  const vy = positions[3 * j + 1] - positions[3 * apex + 1]
  const vz = positions[3 * j + 2] - positions[3 * apex + 2]
  const dot = ux * vx + uy * vy + uz * vz
  const cx = uy * vz - uz * vy
  const cy = uz * vx - ux * vz
  const cz = ux * vy - uy * vx
  const crossNorm = Math.sqrt(cx * cx + cy * cy + cz * cz)
  let cot = crossNorm > 1e-300 ? dot / crossNorm : 0
  cot = Math.max(-COT_CLAMP, Math.min(COT_CLAMP, cot))
  const half = cot * 0.5
  const kij = findSlot(i, j)
  const kji = findSlot(j, i)
  if (kij >= 0) weights[kij] += half
  if (kji >= 0) weights[kji] += half
}

/** Barycentric vertex areas: one third of each incident triangle's area. */
export function vertexAreas(mesh: MeshData): Float64Array {
  const { positions, cells } = mesh
  const nV = vertexCount(mesh)
  const nF = faceCount(mesh)
  const areas = new Float64Array(nV)
  for (let f = 0; f < nF; f++) {
    const a = cells[3 * f], b = cells[3 * f + 1], c = cells[3 * f + 2]
    const area = triangleArea(positions, a, b, c)
    const third = area / 3
    areas[a] += third
    areas[b] += third
    areas[c] += third
  }
  return areas
}

export function triangleArea(positions: Float32Array, a: number, b: number, c: number): number {
  const ux = positions[3 * b] - positions[3 * a]
  const uy = positions[3 * b + 1] - positions[3 * a + 1]
  const uz = positions[3 * b + 2] - positions[3 * a + 2]
  const vx = positions[3 * c] - positions[3 * a]
  const vy = positions[3 * c + 1] - positions[3 * a + 1]
  const vz = positions[3 * c + 2] - positions[3 * a + 2]
  const cx = uy * vz - uz * vy
  const cy = uz * vx - ux * vz
  const cz = ux * vy - uy * vx
  return 0.5 * Math.sqrt(cx * cx + cy * cy + cz * cz)
}

/** Area-weighted smooth vertex normals. */
export function vertexNormals(mesh: MeshData): Float32Array {
  const { positions, cells } = mesh
  const nV = vertexCount(mesh)
  const nF = faceCount(mesh)
  const normals = new Float32Array(3 * nV)
  for (let f = 0; f < nF; f++) {
    const a = cells[3 * f], b = cells[3 * f + 1], c = cells[3 * f + 2]
    const ux = positions[3 * b] - positions[3 * a]
    const uy = positions[3 * b + 1] - positions[3 * a + 1]
    const uz = positions[3 * b + 2] - positions[3 * a + 2]
    const vx = positions[3 * c] - positions[3 * a]
    const vy = positions[3 * c + 1] - positions[3 * a + 1]
    const vz = positions[3 * c + 2] - positions[3 * a + 2]
    const cx = uy * vz - uz * vy
    const cy = uz * vx - ux * vz
    const cz = ux * vy - uy * vx
    for (const v of [a, b, c]) {
      normals[3 * v] += cx
      normals[3 * v + 1] += cy
      normals[3 * v + 2] += cz
    }
  }
  for (let i = 0; i < nV; i++) {
    const x = normals[3 * i], y = normals[3 * i + 1], z = normals[3 * i + 2]
    const len = Math.sqrt(x * x + y * y + z * z)
    if (len > 1e-30) {
      normals[3 * i] /= len
      normals[3 * i + 1] /= len
      normals[3 * i + 2] /= len
    }
  }
  return normals
}

/** Total surface area and signed volume (divergence theorem; watertight-ish meshes). */
export function meshMetrics(mesh: MeshData): { area: number; volume: number } {
  const { positions, cells } = mesh
  const nF = faceCount(mesh)
  let area = 0
  let volume = 0
  for (let f = 0; f < nF; f++) {
    const a = cells[3 * f], b = cells[3 * f + 1], c = cells[3 * f + 2]
    area += triangleArea(positions, a, b, c)
    const ax = positions[3 * a], ay = positions[3 * a + 1], az = positions[3 * a + 2]
    const bx = positions[3 * b], by = positions[3 * b + 1], bz = positions[3 * b + 2]
    const cx = positions[3 * c], cy = positions[3 * c + 1], cz = positions[3 * c + 2]
    volume += (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6
  }
  return { area, volume: Math.abs(volume) }
}

/** Dirichlet energy sum_ij w_ij |p_i - p_j|^2 (per unique edge, w from cotan). */
export function dirichletEnergy(positions: Float32Array, w: CotanWeights): number {
  let energy = 0
  const n = w.offsets.length - 1
  for (let i = 0; i < n; i++) {
    for (let k = w.offsets[i]; k < w.offsets[i + 1]; k++) {
      const j = w.items[k]
      if (j <= i) continue
      const dx = positions[3 * i] - positions[3 * j]
      const dy = positions[3 * i + 1] - positions[3 * j + 1]
      const dz = positions[3 * i + 2] - positions[3 * j + 2]
      energy += w.weights[k] * (dx * dx + dy * dy + dz * dz)
    }
  }
  return energy
}
