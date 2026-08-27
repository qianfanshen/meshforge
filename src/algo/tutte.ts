/**
 * Tutte / harmonic parameterization of a disk-topology mesh onto a circle.
 *
 * Mathematical background
 * -----------------------
 * Tutte's spring-embedding theorem (1963, extended by Floater 1997 to arbitrary
 * positive convex-combination weights): if the boundary of a 3-connected planar
 * (here: manifold disk) triangulation is mapped homeomorphically onto a convex
 * polygon, and every interior vertex is placed at a strictly-convex combination
 * of its neighbors, the resulting straight-line embedding is bijective — no
 * triangle flips. We enforce the theorem's hypotheses:
 *
 *   1. Convex boundary: the largest boundary loop is pinned to a circle. The
 *      loop comes from `adj.boundaryLoops[0]`, which is ordered along the
 *      boundary (this fixes the classic bug of placing an *unordered* vertex
 *      set on the circle, which shreds the boundary and flips most triangles).
 *      Vertices are spaced by chord-length parameterization: the angle of each
 *      vertex is proportional to the accumulated 3D boundary length, so long
 *      boundary edges get proportionally long circular arcs.
 *   2. Positive weights: 'uniform' uses w_ij = 1; 'cotan' uses the cotangent
 *      weights clamped from below to 1e-6. Raw cotan weights can be negative
 *      on obtuse triangle pairs, which voids the convex-combination condition;
 *      the clamp trades a little of the harmonic property for a guaranteed
 *      injective embedding.
 *
 * Each interior (free) vertex i must satisfy the discrete Laplace equation
 *     sum_j w_ij (u_i - u_j) = 0        (same for v)
 * i.e. u_i is the w-weighted average of its neighbors. Moving the pinned
 * boundary terms to the right-hand side gives a symmetric positive-definite
 * system L_ff u_f = -L_fb u_b (the free-free block of the graph Laplacian is
 * SPD whenever every free vertex connects, directly or transitively, to a
 * pinned one and all weights are positive), solved here with Jacobi-PCG.
 *
 * Simplification for multiple boundary loops: only the largest loop is pinned;
 * vertices on the remaining loops are solved as free ones. They collapse the
 * holes to slits/points in UV — acceptable for a first parameterization pass,
 * a full treatment would need hole filling or cone singularities.
 */

import type { MeshData } from '../core/types.ts'
import { vertexCount, faceCount } from '../core/types.ts'
import { TripletBuilder, pcg } from '../core/sparse.ts'
import type { Adjacency, CotanWeights } from '../core/adjacency.ts'
import { meshMetrics, triangleArea } from '../core/adjacency.ts'

export interface TutteStats {
  timeMs: number
  flippedTriangles: number
  areaDistortion: number
  pcgIters: number
  boundaryVertices: number
}

export type TutteResult =
  | { ok: true; uv: Float32Array; stats: TutteStats }
  | { ok: false; error: string }

/** Lower clamp for cotan weights: keeps them strictly positive so the
 *  convex-combination hypothesis of Tutte/Floater holds (no flips). */
const MIN_COTAN_WEIGHT = 1e-6

const PCG_TOL = 1e-8
const PCG_MAX_ITER = 4000

export function tutteParameterize(
  mesh: MeshData,
  adj: Adjacency,
  w: CotanWeights,
  weighting: 'uniform' | 'cotan',
): TutteResult {
  const t0 = performance.now()

  if (adj.nonManifoldEdges > 0) {
    return { ok: false, error: `mesh has ${adj.nonManifoldEdges} non-manifold edge(s)` }
  }
  if (adj.boundaryLoops.length === 0) {
    return { ok: false, error: 'closed mesh has no boundary; cut it first' }
  }

  const nV = vertexCount(mesh)
  const nF = faceCount(mesh)
  const positions = mesh.positions
  const cells = mesh.cells
  const loop = adj.boundaryLoops[0]
  const nB = loop.length

  // Disk radius chosen so that circle area == 3D surface area: pi r^2 = A3d.
  // This makes the parameterization globally scale-preserving on average,
  // which keeps areaDistortion comparable across meshes.
  const { area: totalArea3d } = meshMetrics(mesh)
  if (!(totalArea3d > 0)) {
    return { ok: false, error: 'mesh has zero surface area' }
  }
  const r = Math.sqrt(totalArea3d / Math.PI)

  // ---- 1. Pin the largest boundary loop onto the circle -------------------
  // Chord-length parameterization: cumulative 3D edge length along the loop,
  // normalized to [0, 2pi). arcLen[k] = distance from loop[0] to loop[k]
  // walking along the boundary; the closing edge loop[nB-1] -> loop[0]
  // completes the total length.
  const arcLen = new Float64Array(nB)
  let totalLen = 0
  for (let k = 0; k < nB; k++) {
    const a = loop[(k + nB - 1) % nB]
    const b = loop[k]
    const dx = positions[3 * b] - positions[3 * a]
    const dy = positions[3 * b + 1] - positions[3 * a + 1]
    const dz = positions[3 * b + 2] - positions[3 * a + 2]
    if (k > 0) totalLen += Math.sqrt(dx * dx + dy * dy + dz * dz)
    arcLen[k] = totalLen
  }
  {
    // closing edge for normalization
    const a = loop[nB - 1]
    const b = loop[0]
    const dx = positions[3 * b] - positions[3 * a]
    const dy = positions[3 * b + 1] - positions[3 * a + 1]
    const dz = positions[3 * b + 2] - positions[3 * a + 2]
    totalLen += Math.sqrt(dx * dx + dy * dy + dz * dz)
  }

  // Pinned coordinates kept in Float64 for the RHS assembly (uv itself is
  // Float32 output precision).
  const fixedU = new Float64Array(nV)
  const fixedV = new Float64Array(nV)
  const isFixed = new Uint8Array(nV)
  for (let k = 0; k < nB; k++) {
    // Degenerate all-zero-length boundary falls back to equal spacing.
    const t = totalLen > 0 ? arcLen[k] / totalLen : k / nB
    const theta = 2 * Math.PI * t
    const vId = loop[k]
    isFixed[vId] = 1
    fixedU[vId] = r * Math.cos(theta)
    fixedV[vId] = r * Math.sin(theta)
  }

  // ---- 2. Assemble the free-vertex Laplacian system -----------------------
  const freeIdx = new Int32Array(nV).fill(-1)
  let nFree = 0
  for (let i = 0; i < nV; i++) {
    if (isFixed[i] === 0) freeIdx[i] = nFree++
  }

  const useCotan = weighting === 'cotan'
  const offsets = w.offsets
  const items = w.items
  const weights = w.weights

  const bu = new Float64Array(nFree)
  const bv = new Float64Array(nFree)
  const xu = new Float64Array(nFree) // zero initial guess = boundary centroid
  const xv = new Float64Array(nFree)
  let pcgIters = 0

  if (nFree > 0) {
    const tb = new TripletBuilder(nFree)
    for (let i = 0; i < nV; i++) {
      const fi = freeIdx[i]
      if (fi < 0) continue
      // Row i of the Laplacian: diag = sum_j w_ij, off-diag = -w_ij.
      // Pinned neighbors contribute w_ij * (pinned coordinate) to the RHS.
      let rowSum = 0
      const end = offsets[i + 1]
      for (let k = offsets[i]; k < end; k++) {
        const j = items[k]
        const wij = useCotan ? Math.max(weights[k], MIN_COTAN_WEIGHT) : 1
        rowSum += wij
        const fj = freeIdx[j]
        if (fj >= 0) {
          tb.add(fi, fj, -wij)
        } else {
          bu[fi] += wij * fixedU[j]
          bv[fi] += wij * fixedV[j]
        }
      }
      // An isolated vertex has an empty row; give it a unit diagonal so the
      // system stays SPD (it just gets pinned to the origin).
      tb.add(fi, fi, rowSum > 0 ? rowSum : 1)
    }
    const A = tb.toCSR()

    const resU = pcg(A, bu, xu, PCG_TOL, PCG_MAX_ITER)
    const resV = pcg(A, bv, xv, PCG_TOL, PCG_MAX_ITER)
    pcgIters = resU.iters + resV.iters
    if (!resU.converged || !resV.converged) {
      console.warn(
        `tutteParameterize: PCG did not converge (relResidual u=${resU.relResidual.toExponential(2)}, v=${resV.relResidual.toExponential(2)})`,
      )
    }
  }

  // ---- 3. Scatter the solution ---------------------------------------------
  const uv = new Float32Array(2 * nV)
  for (let i = 0; i < nV; i++) {
    if (isFixed[i] === 1) {
      uv[2 * i] = fixedU[i]
      uv[2 * i + 1] = fixedV[i]
    } else {
      const fi = freeIdx[i]
      uv[2 * i] = xu[fi]
      uv[2 * i + 1] = xv[fi]
    }
  }

  // ---- 4. Global orientation fix -------------------------------------------
  // adjacency traces boundary loops opposite to the interior CCW face
  // orientation (so they run CCW around *holes*), which means the outer loop
  // of a disk is walked clockwise: pinning it at increasing angle mirrors the
  // whole map. A mirror is still a valid injective embedding, so we simply
  // detect a negative total signed area and reflect v -> -v to restore CCW.
  let signedTotal = 0
  for (let f = 0; f < nF; f++) {
    signedTotal += signedUVArea(uv, cells, f)
  }
  if (signedTotal < 0) {
    for (let i = 0; i < nV; i++) uv[2 * i + 1] = -uv[2 * i + 1]
  }

  // ---- 5. Quality statistics -----------------------------------------------
  // flippedTriangles: signed UV area <= eps counts degenerate and inverted
  // triangles alike. areaDistortion is the total-variation distance between
  // the normalized 3D and UV area distributions:
  //   0.5 * sum_f | a3d_f / A3d  -  auv_f / Auv |   in [0, 1], 0 = perfect.
  let flippedTriangles = 0
  let totalAreaUV = 0
  const uvAreas = new Float64Array(nF)
  for (let f = 0; f < nF; f++) {
    const sa = signedUVArea(uv, cells, f)
    if (sa <= 1e-12) flippedTriangles++
    const abs = Math.abs(sa)
    uvAreas[f] = abs
    totalAreaUV += abs
  }
  let areaDistortion = 0
  if (totalAreaUV > 0) {
    for (let f = 0; f < nF; f++) {
      const a3d = triangleArea(positions, cells[3 * f], cells[3 * f + 1], cells[3 * f + 2])
      areaDistortion += Math.abs(a3d / totalArea3d - uvAreas[f] / totalAreaUV)
    }
    areaDistortion *= 0.5
  } else {
    areaDistortion = 1 // fully collapsed parameterization
  }

  return {
    ok: true,
    uv,
    stats: {
      timeMs: performance.now() - t0,
      flippedTriangles,
      areaDistortion,
      pcgIters,
      boundaryVertices: nB,
    },
  }
}

/** Signed area of triangle f in the UV plane: 0.5 * cross(b-a, c-a).
 *  Positive iff the triangle keeps its CCW orientation under the map. */
function signedUVArea(uv: Float32Array, cells: Uint32Array, f: number): number {
  const a = cells[3 * f]
  const b = cells[3 * f + 1]
  const c = cells[3 * f + 2]
  const ax = uv[2 * a]
  const ay = uv[2 * a + 1]
  return 0.5 * ((uv[2 * b] - ax) * (uv[2 * c + 1] - ay) - (uv[2 * c] - ax) * (uv[2 * b + 1] - ay))
}
