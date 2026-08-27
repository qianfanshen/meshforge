/**
 * src/algo/simplify.ts — Garland–Heckbert quadric error metric (QEM) mesh
 * simplification with a hand-rolled binary min-heap and lazy invalidation.
 *
 * Math recap (Garland & Heckbert, SIGGRAPH '97):
 *   Every plane p = [n; d] with unit normal n and offset d (so n·x + d = 0)
 *   defines a squared point-plane distance  D²(v) = (pᵀ[v;1])² = [v;1]ᵀ(ppᵀ)[v;1].
 *   Summing ppᵀ over the planes of all faces incident to a vertex yields a 4x4
 *   symmetric "fundamental error quadric" Q; vᵀQv is then the sum of squared
 *   distances from v to all of those planes. Collapsing an edge (v1,v2) into a
 *   single point v̄ costs v̄ᵀ(Q1+Q2)v̄, and the merged vertex inherits Q1+Q2.
 *   The optimal v̄ minimizes that quadratic form: writing
 *       Q = [ A  b ]   (A: 3x3 upper-left block, b: first 3 entries of col 4)
 *           [ bᵀ c ]
 *   ∇(vᵀQv) = 0 gives the linear system A v̄ = -b. When A is (near-)singular —
 *   e.g. all incident planes are parallel — we fall back to the cheapest of
 *   {v1, v2, midpoint}.
 *
 * Priority queue: instead of re-sorting the whole candidate table after each
 * collapse (the O(V·P) approach of the original course code), edges live in a
 * binary min-heap and each vertex carries a version counter. A collapse bumps
 * the versions of the two endpoints and pushes fresh entries for the surviving
 * vertex's edges; any older heap entry mentioning a bumped vertex is discarded
 * when popped ("lazy invalidation"), giving O(E log E) overall.
 *
 * Boundary preservation: an edge with exactly one incident face gets an extra
 * constraint quadric from the plane that contains the edge and is
 * perpendicular to the incident face (normal ∝ edgeDir × faceNormal), weighted
 * by 1e3 · faceArea. Deviating from the boundary is thus heavily penalized
 * while sliding along it stays cheap.
 *
 * Topology guards per candidate edge (v1,v2):
 *   - link condition: an interior edge (2 incident faces) must have exactly 2
 *     common one-ring neighbors, a boundary edge (1 incident face) exactly 1;
 *     otherwise the collapse would create a non-manifold configuration.
 *   - normal-flip test: every surviving face in the joint one-ring must keep
 *     its orientation (cos of the angle between old and new normal >= 1e-6).
 *   Rejected edges are simply dropped from the heap — re-pushing them with a
 *   bumped version would loop forever; a later collapse in their neighborhood
 *   re-inserts them naturally.
 *
 * Only imports core/types.ts; connectivity is maintained locally.
 */

import type { MeshData } from '../core/types.ts'
import { vertexCount, faceCount } from '../core/types.ts'

// Shadow declaration so the module type-checks with or without the DOM lib.
declare const performance: { now(): number }

export interface SimplifyStats { timeMs: number; inputFaces: number; outputFaces: number; collapses: number; skippedNonManifold: number; skippedFlip: number }

/** |det A| below this treats the 3x3 normal system as singular (spec value). */
const DET_EPS = 1e-12
/** cos(angle between old/new face normal) below this counts as a flip. */
const FLIP_EPS = 1e-6
/** Boundary constraint quadric weight multiplier (× incident face area). */
const BOUNDARY_WEIGHT = 1e3

// ---------------------------------------------------------------------------
// Binary min-heap over edge-collapse candidates, stored as parallel flat
// arrays (no per-entry objects). Each entry carries the versions of both
// endpoints at push time; a popped entry is stale iff either version moved on.
// ---------------------------------------------------------------------------
class EdgeHeap {
  size: number
  private cost: Float64Array
  private va: Int32Array
  private vb: Int32Array
  private ka: Int32Array
  private kb: Int32Array
  // pop() results (avoids allocating a result object per pop)
  topCost: number
  topA: number
  topB: number
  topKa: number
  topKb: number

  constructor(capacity: number) {
    const cap = Math.max(16, capacity)
    this.size = 0
    this.cost = new Float64Array(cap)
    this.va = new Int32Array(cap)
    this.vb = new Int32Array(cap)
    this.ka = new Int32Array(cap)
    this.kb = new Int32Array(cap)
    this.topCost = 0
    this.topA = -1
    this.topB = -1
    this.topKa = 0
    this.topKb = 0
  }

  private grow(): void {
    const cap = this.cost.length * 2
    const c = new Float64Array(cap); c.set(this.cost); this.cost = c
    const a = new Int32Array(cap); a.set(this.va); this.va = a
    const b = new Int32Array(cap); b.set(this.vb); this.vb = b
    const x = new Int32Array(cap); x.set(this.ka); this.ka = x
    const y = new Int32Array(cap); y.set(this.kb); this.kb = y
  }

  push(cost: number, a: number, b: number, kaV: number, kbV: number): void {
    if (this.size === this.cost.length) this.grow()
    // sift-up with a moving hole: shift parents down until `cost` fits
    let i = this.size++
    const cs = this.cost, va = this.va, vb = this.vb, ka = this.ka, kb = this.kb
    while (i > 0) {
      const p = (i - 1) >> 1
      if (cs[p] <= cost) break
      cs[i] = cs[p]; va[i] = va[p]; vb[i] = vb[p]; ka[i] = ka[p]; kb[i] = kb[p]
      i = p
    }
    cs[i] = cost; va[i] = a; vb[i] = b; ka[i] = kaV; kb[i] = kbV
  }

  /** Pop the minimum into top* fields; returns false when the heap is empty. */
  pop(): boolean {
    const n = this.size
    if (n === 0) return false
    const cs = this.cost, va = this.va, vb = this.vb, ka = this.ka, kb = this.kb
    this.topCost = cs[0]; this.topA = va[0]; this.topB = vb[0]
    this.topKa = ka[0]; this.topKb = kb[0]
    const last = n - 1
    this.size = last
    if (last === 0) return true
    // sift-down the former last element with a moving hole
    const c = cs[last], a = va[last], b = vb[last], x = ka[last], y = kb[last]
    let i = 0
    const half = last >> 1
    while (i < half) {
      let child = 2 * i + 1
      const right = child + 1
      if (right < last && cs[right] < cs[child]) child = right
      if (cs[child] >= c) break
      cs[i] = cs[child]; va[i] = va[child]; vb[i] = vb[child]; ka[i] = ka[child]; kb[i] = kb[child]
      i = child
    }
    cs[i] = c; va[i] = a; vb[i] = b; ka[i] = x; kb[i] = y
    return true
  }
}

/** Reusable growable int stack — snapshots a Set before we mutate it. */
class IntStack {
  data: Int32Array
  len: number
  constructor() { this.data = new Int32Array(64); this.len = 0 }
  clear(): void { this.len = 0 }
  push(v: number): void {
    if (this.len === this.data.length) {
      const d = new Int32Array(this.data.length * 2)
      d.set(this.data)
      this.data = d
    }
    this.data[this.len++] = v
  }
}

/**
 * Simplify `mesh` down to (approximately) `targetFaces` triangles.
 * The input mesh is not modified. targetFaces is clamped to [4, inputFaces].
 */
export function simplifyQEM(mesh: MeshData, targetFaces: number): { mesh: MeshData; stats: SimplifyStats } {
  const t0 = performance.now()
  const nV = vertexCount(mesh)
  const nF = faceCount(mesh)
  const target = Math.max(4, Math.min(nF, Math.floor(targetFaces)))

  // ---- working state -------------------------------------------------------
  // Vertex positions in double precision: quadric algebra squares coordinates,
  // so float32 would lose half the significant digits before we even start.
  const pos = new Float64Array(nV * 3)
  for (let i = 0; i < nV * 3; i++) pos[i] = mesh.positions[i]

  const fv = new Int32Array(mesh.cells.length) // mutable face->vertex table
  for (let i = 0; i < fv.length; i++) fv[i] = mesh.cells[i]

  const faceAlive = new Uint8Array(nF)
  let aliveFaces = 0
  for (let f = 0; f < nF; f++) {
    const i0 = fv[3 * f], i1 = fv[3 * f + 1], i2 = fv[3 * f + 2]
    if (i0 !== i1 && i1 !== i2 && i0 !== i2) { faceAlive[f] = 1; aliveFaces++ }
  }

  // Per-vertex 4x4 symmetric quadric, packed upper-triangular row-major:
  //   [q00 q01 q02 q03 | q11 q12 q13 | q22 q23 | q33]  (10 doubles / vertex)
  const Q = new Float64Array(nV * 10)

  // ---- pass 1: face plane quadrics + face normals/areas + edge use counts --
  const fNormal = new Float64Array(nF * 3)
  const fArea = new Float64Array(nF)
  // Undirected edge -> number of incident faces, keyed as min·nV + max.
  const edgeUse = new Map<number, number>()

  for (let f = 0; f < nF; f++) {
    if (!faceAlive[f]) continue
    const i0 = fv[3 * f], i1 = fv[3 * f + 1], i2 = fv[3 * f + 2]
    const ax = pos[3 * i0], ay = pos[3 * i0 + 1], az = pos[3 * i0 + 2]
    const e1x = pos[3 * i1] - ax, e1y = pos[3 * i1 + 1] - ay, e1z = pos[3 * i1 + 2] - az
    const e2x = pos[3 * i2] - ax, e2y = pos[3 * i2 + 1] - ay, e2z = pos[3 * i2 + 2] - az
    // CCW face normal = e1 × e2; |n| = 2 · area
    let nx = e1y * e2z - e1z * e2y
    let ny = e1z * e2x - e1x * e2z
    let nz = e1x * e2y - e1y * e2x
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz)
    fArea[f] = 0.5 * len
    if (len > 1e-30) {
      nx /= len; ny /= len; nz /= len
      fNormal[3 * f] = nx; fNormal[3 * f + 1] = ny; fNormal[3 * f + 2] = nz
      // plane p = [n, d], d = -n·p0  =>  accumulate ppᵀ into all 3 corner quadrics
      const d = -(nx * ax + ny * ay + nz * az)
      const q00 = nx * nx, q01 = nx * ny, q02 = nx * nz, q03 = nx * d
      const q11 = ny * ny, q12 = ny * nz, q13 = ny * d
      const q22 = nz * nz, q23 = nz * d, q33 = d * d
      for (let k = 0; k < 3; k++) {
        const o = 10 * fv[3 * f + k]
        Q[o] += q00; Q[o + 1] += q01; Q[o + 2] += q02; Q[o + 3] += q03
        Q[o + 4] += q11; Q[o + 5] += q12; Q[o + 6] += q13
        Q[o + 7] += q22; Q[o + 8] += q23; Q[o + 9] += q33
      }
    }
    // count undirected edge uses (for boundary detection)
    for (let k = 0; k < 3; k++) {
      const u = fv[3 * f + k], v = fv[3 * f + ((k + 1) % 3)]
      const key = (u < v ? u : v) * nV + (u < v ? v : u)
      const c = edgeUse.get(key)
      edgeUse.set(key, c === undefined ? 1 : c + 1)
    }
  }

  // ---- pass 2: boundary constraint quadrics --------------------------------
  // For a boundary edge (i,j) of face f: the plane through the edge and
  // perpendicular to f has normal m ∝ (pj - pi) × n_f (m ⊥ edge keeps the
  // plane containing it, m ⊥ n_f makes the two planes orthogonal). Its
  // weighted quadric pins the collapse target onto the boundary curve.
  for (let f = 0; f < nF; f++) {
    if (!faceAlive[f]) continue
    for (let k = 0; k < 3; k++) {
      const i = fv[3 * f + k], j = fv[3 * f + ((k + 1) % 3)]
      const key = (i < j ? i : j) * nV + (i < j ? j : i)
      if (edgeUse.get(key) !== 1) continue // interior (or non-manifold) edge
      const ix = pos[3 * i], iy = pos[3 * i + 1], iz = pos[3 * i + 2]
      const ex = pos[3 * j] - ix, ey = pos[3 * j + 1] - iy, ez = pos[3 * j + 2] - iz
      const nx = fNormal[3 * f], ny = fNormal[3 * f + 1], nz = fNormal[3 * f + 2]
      let mx = ey * nz - ez * ny
      let my = ez * nx - ex * nz
      let mz = ex * ny - ey * nx
      const len = Math.sqrt(mx * mx + my * my + mz * mz)
      if (len < 1e-30) continue
      mx /= len; my /= len; mz /= len
      const d = -(mx * ix + my * iy + mz * iz)
      const w = BOUNDARY_WEIGHT * fArea[f]
      const oi = 10 * i, oj = 10 * j
      const q00 = w * mx * mx, q01 = w * mx * my, q02 = w * mx * mz, q03 = w * mx * d
      const q11 = w * my * my, q12 = w * my * mz, q13 = w * my * d
      const q22 = w * mz * mz, q23 = w * mz * d, q33 = w * d * d
      Q[oi] += q00; Q[oi + 1] += q01; Q[oi + 2] += q02; Q[oi + 3] += q03
      Q[oi + 4] += q11; Q[oi + 5] += q12; Q[oi + 6] += q13
      Q[oi + 7] += q22; Q[oi + 8] += q23; Q[oi + 9] += q33
      Q[oj] += q00; Q[oj + 1] += q01; Q[oj + 2] += q02; Q[oj + 3] += q03
      Q[oj + 4] += q11; Q[oj + 5] += q12; Q[oj + 6] += q13
      Q[oj + 7] += q22; Q[oj + 8] += q23; Q[oj + 9] += q33
    }
  }

  // ---- adjacency: per-vertex neighbor sets and incident-face sets ----------
  const neigh: Array<Set<number>> = new Array(nV)
  const vFaces: Array<Set<number>> = new Array(nV)
  for (let v = 0; v < nV; v++) { neigh[v] = new Set(); vFaces[v] = new Set() }
  for (let f = 0; f < nF; f++) {
    if (!faceAlive[f]) continue
    const i0 = fv[3 * f], i1 = fv[3 * f + 1], i2 = fv[3 * f + 2]
    neigh[i0].add(i1); neigh[i0].add(i2)
    neigh[i1].add(i0); neigh[i1].add(i2)
    neigh[i2].add(i0); neigh[i2].add(i1)
    vFaces[i0].add(f); vFaces[i1].add(f); vFaces[i2].add(f)
  }

  const vertAlive = new Uint8Array(nV).fill(1)
  const version = new Int32Array(nV)

  // ---- quadric evaluation & optimal-point solve (shared scratch) -----------
  const qSum = new Float64Array(10)
  const vOpt = new Float64Array(3)

  /** [x,y,z,1]ᵀ Q [x,y,z,1] for the packed quadric currently in qSum. */
  const evalQ = (x: number, y: number, z: number): number =>
    qSum[0] * x * x + qSum[4] * y * y + qSum[7] * z * z +
    2 * (qSum[1] * x * y + qSum[2] * x * z + qSum[5] * y * z) +
    2 * (qSum[3] * x + qSum[6] * y + qSum[8] * z) + qSum[9]

  /**
   * Cost of collapsing (a,b); leaves Qa+Qb in qSum and the optimal point in
   * vOpt. Solves A v = -b by Cramer's rule (A symmetric 3x3); if
   * |det A| <= 1e-12 the quadric has a flat direction and we take the best of
   * v_a, v_b, and their midpoint instead.
   */
  function pairCost(a: number, b: number): number {
    const oa = 10 * a, ob = 10 * b
    for (let t = 0; t < 10; t++) qSum[t] = Q[oa + t] + Q[ob + t]
    const a00 = qSum[0], a01 = qSum[1], a02 = qSum[2]
    const a11 = qSum[4], a12 = qSum[5], a22 = qSum[7]
    const b0 = -qSum[3], b1 = -qSum[6], b2 = -qSum[8]
    // cofactors of the symmetric A (adjugate is symmetric too)
    const c00 = a11 * a22 - a12 * a12
    const c01 = a02 * a12 - a01 * a22
    const c02 = a01 * a12 - a02 * a11
    const det = a00 * c00 + a01 * c01 + a02 * c02
    if (Math.abs(det) > DET_EPS) {
      const c11 = a00 * a22 - a02 * a02
      const c12 = a01 * a02 - a00 * a12
      const c22 = a00 * a11 - a01 * a01
      const inv = 1 / det
      vOpt[0] = (c00 * b0 + c01 * b1 + c02 * b2) * inv
      vOpt[1] = (c01 * b0 + c11 * b1 + c12 * b2) * inv
      vOpt[2] = (c02 * b0 + c12 * b1 + c22 * b2) * inv
      return evalQ(vOpt[0], vOpt[1], vOpt[2])
    }
    // Singular fallback: cheapest of endpoint / endpoint / midpoint.
    const pax = pos[3 * a], pay = pos[3 * a + 1], paz = pos[3 * a + 2]
    const pbx = pos[3 * b], pby = pos[3 * b + 1], pbz = pos[3 * b + 2]
    const mx = 0.5 * (pax + pbx), my = 0.5 * (pay + pby), mz = 0.5 * (paz + pbz)
    const ca = evalQ(pax, pay, paz)
    const cb = evalQ(pbx, pby, pbz)
    const cm = evalQ(mx, my, mz)
    if (ca <= cb && ca <= cm) { vOpt[0] = pax; vOpt[1] = pay; vOpt[2] = paz; return ca }
    if (cb <= cm) { vOpt[0] = pbx; vOpt[1] = pby; vOpt[2] = pbz; return cb }
    vOpt[0] = mx; vOpt[1] = my; vOpt[2] = mz
    return cm
  }

  // ---- initial heap: every unique mesh edge --------------------------------
  const heap = new EdgeHeap(4 * nF)
  for (let i = 0; i < nV; i++) {
    for (const j of neigh[i]) {
      if (j > i) heap.push(pairCost(i, j), i, j, 0, 0)
    }
  }

  // ---- helpers for the main loop -------------------------------------------
  const faceHas = (f: number, v: number): boolean =>
    fv[3 * f] === v || fv[3 * f + 1] === v || fv[3 * f + 2] === v

  /**
   * Would moving a and b to (x,y,z) flip any surviving face of their joint
   * one-ring? A face flips when the cosine between its old and new normal
   * drops below FLIP_EPS (this also rejects faces squashed to zero area).
   */
  function flips(a: number, b: number, x: number, y: number, z: number): boolean {
    for (let side = 0; side < 2; side++) {
      const center = side === 0 ? a : b
      const other = side === 0 ? b : a
      for (const f of vFaces[center]) {
        if (!faceAlive[f] || faceHas(f, other)) continue // dying face: skip
        const i0 = fv[3 * f], i1 = fv[3 * f + 1], i2 = fv[3 * f + 2]
        // old normal from current positions
        const ax = pos[3 * i0], ay = pos[3 * i0 + 1], az = pos[3 * i0 + 2]
        const bx = pos[3 * i1], by = pos[3 * i1 + 1], bz = pos[3 * i1 + 2]
        const cx = pos[3 * i2], cy = pos[3 * i2 + 1], cz = pos[3 * i2 + 2]
        const ox = (by - ay) * (cz - az) - (bz - az) * (cy - ay)
        const oy = (bz - az) * (cx - ax) - (bx - ax) * (cz - az)
        const oz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        const ol2 = ox * ox + oy * oy + oz * oz
        if (ol2 < 1e-24) continue // already degenerate: nothing to preserve
        // new normal with the collapsing vertex moved to (x,y,z)
        const nax = i0 === center ? x : ax, nay = i0 === center ? y : ay, naz = i0 === center ? z : az
        const nbx = i1 === center ? x : bx, nby = i1 === center ? y : by, nbz = i1 === center ? z : bz
        const ncx = i2 === center ? x : cx, ncy = i2 === center ? y : cy, ncz = i2 === center ? z : cz
        const nx = (nby - nay) * (ncz - naz) - (nbz - naz) * (ncy - nay)
        const ny = (nbz - naz) * (ncx - nax) - (nbx - nax) * (ncz - naz)
        const nz = (nbx - nax) * (ncy - nay) - (nby - nay) * (ncx - nax)
        const nl2 = nx * nx + ny * ny + nz * nz
        if (nl2 < 1e-24) return true // collapse squashes the face flat
        const dot = ox * nx + oy * ny + oz * nz
        if (dot < FLIP_EPS * Math.sqrt(ol2 * nl2)) return true
      }
    }
    return false
  }

  const scratchFaces = new IntStack()
  const scratchVerts = new IntStack()

  // ---- main collapse loop --------------------------------------------------
  let collapses = 0
  let skippedNonManifold = 0
  let skippedFlip = 0

  while (aliveFaces > target && heap.pop()) {
    const a = heap.topA, b = heap.topB
    // lazy invalidation: any endpoint touched since push => entry is stale
    if (heap.topKa !== version[a] || heap.topKb !== version[b]) continue
    if (!vertAlive[a] || !vertAlive[b] || !neigh[a].has(b)) continue

    // Recompute optimal point v̄ (versions match, so the cost is unchanged;
    // recomputing avoids storing 3 doubles per heap entry).
    pairCost(a, b)
    const x = vOpt[0], y = vOpt[1], z = vOpt[2]

    // -- guard 1: link condition ------------------------------------------
    // Faces incident to the edge itself:
    let edgeFaces = 0
    {
      const fs = vFaces[a].size <= vFaces[b].size ? vFaces[a] : vFaces[b]
      const other = fs === vFaces[a] ? b : a
      for (const f of fs) if (faceAlive[f] && faceHas(f, other)) edgeFaces++
    }
    // Don't overshoot: a collapse removes `edgeFaces` faces, and the face
    // count must never drop below the (clamped) target.
    if (aliveFaces - edgeFaces < target) continue
    // Common one-ring neighbors of a and b:
    let common = 0
    {
      const small = neigh[a].size <= neigh[b].size ? neigh[a] : neigh[b]
      const big = small === neigh[a] ? neigh[b] : neigh[a]
      for (const n of small) if (big.has(n)) common++
    }
    // Interior edge must have exactly 2 shared neighbors, boundary edge
    // exactly 1; anything else (incl. edgeFaces 0 or >2) is non-manifold.
    const linkOk = (edgeFaces === 2 && common === 2) || (edgeFaces === 1 && common === 1)
    if (!linkOk) { skippedNonManifold++; continue }

    // -- guard 2: normal flip ----------------------------------------------
    if (flips(a, b, x, y, z)) { skippedFlip++; continue }

    // -- perform the collapse: b merges into a at v̄ ------------------------
    collapses++

    // Faces of b: those also touching a become degenerate and die; the rest
    // are re-targeted b -> a. (Snapshot first — we mutate the sets below.)
    scratchFaces.clear()
    for (const f of vFaces[b]) scratchFaces.push(f)
    for (let k = 0; k < scratchFaces.len; k++) {
      const f = scratchFaces.data[k]
      if (!faceAlive[f]) continue
      if (faceHas(f, a)) {
        faceAlive[f] = 0
        aliveFaces--
        vFaces[fv[3 * f]].delete(f)
        vFaces[fv[3 * f + 1]].delete(f)
        vFaces[fv[3 * f + 2]].delete(f)
      } else {
        if (fv[3 * f] === b) fv[3 * f] = a
        if (fv[3 * f + 1] === b) fv[3 * f + 1] = a
        if (fv[3 * f + 2] === b) fv[3 * f + 2] = a
        vFaces[a].add(f)
      }
    }
    vFaces[b].clear()

    // Move a to the optimal point; merged quadric is the plain sum (GH '97).
    pos[3 * a] = x; pos[3 * a + 1] = y; pos[3 * a + 2] = z
    const oa = 10 * a, ob = 10 * b
    for (let t = 0; t < 10; t++) Q[oa + t] += Q[ob + t]

    // Rewire one-ring adjacency: b's neighbors become a's neighbors.
    scratchVerts.clear()
    for (const n of neigh[b]) scratchVerts.push(n)
    for (let k = 0; k < scratchVerts.len; k++) {
      const n = scratchVerts.data[k]
      neigh[n].delete(b)
      if (n !== a) { neigh[n].add(a); neigh[a].add(n) }
    }
    neigh[a].delete(b)
    neigh[b].clear()
    vertAlive[b] = 0

    // Invalidate every stale heap entry touching a or b, then re-push a's
    // edges with fresh costs. Edges between two untouched neighbors keep
    // their old (still-correct) entries.
    version[a]++
    version[b]++
    const ka = version[a]
    for (const n of neigh[a]) {
      heap.push(pairCost(a, n), a, n, ka, version[n])
    }
  }

  // ---- compact: renumber surviving vertices, emit typed arrays -------------
  const vertMap = new Int32Array(nV).fill(-1)
  let nVOut = 0
  for (let f = 0; f < nF; f++) {
    if (!faceAlive[f]) continue
    for (let k = 0; k < 3; k++) {
      const v = fv[3 * f + k]
      if (vertMap[v] < 0) vertMap[v] = nVOut++
    }
  }
  const outPos = new Float32Array(nVOut * 3)
  for (let v = 0; v < nV; v++) {
    const m = vertMap[v]
    if (m < 0) continue
    outPos[3 * m] = pos[3 * v]
    outPos[3 * m + 1] = pos[3 * v + 1]
    outPos[3 * m + 2] = pos[3 * v + 2]
  }
  const outCells = new Uint32Array(aliveFaces * 3)
  let w = 0
  for (let f = 0; f < nF; f++) {
    if (!faceAlive[f]) continue
    outCells[w++] = vertMap[fv[3 * f]]
    outCells[w++] = vertMap[fv[3 * f + 1]]
    outCells[w++] = vertMap[fv[3 * f + 2]]
  }

  const stats: SimplifyStats = {
    timeMs: performance.now() - t0,
    inputFaces: nF,
    outputFaces: aliveFaces,
    collapses,
    skippedNonManifold,
    skippedFlip,
  }
  return { mesh: { positions: outPos, cells: outCells }, stats }
}
