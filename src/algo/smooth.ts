/**
 * Laplacian mesh smoothing (explicit and implicit cotan flow).
 *
 * Both methods evolve vertex positions under the discrete mean-curvature flow
 *     dx/dt = Δx,   with (Δx)_i = Σ_j w_ij (x_j - x_i),
 * where w_ij are the symmetric cotan weights (cotα + cotβ)/2. The discrete
 * Laplacian L with L_ij = w_ij (i≠j) and L_ii = -Σ_j w_ij is symmetric
 * negative semi-definite, which is what makes the implicit system below SPD.
 *
 * - Explicit: forward Euler on the *normalized* flow, x_i += λ Δx_i / Σ_j w_ij.
 *   Dividing by the row sum makes the step a convex-combination-like move
 *   toward the cotan-weighted neighbor average, so λ ∈ (0,1] is stable
 *   (CFL-like condition) regardless of triangle size.
 * - Implicit: one backward-Euler step of the *weak-form* flow,
 *       (M - λ_eff L) x_new = M x_old,
 *   with M the diagonal (barycentric) mass matrix of vertex areas. This is
 *   Desbrun et al. 1999 "implicit fairing": unconditionally stable, so large
 *   time steps give strong smoothing in few solves. λ_eff = λ · mean(M) makes
 *   λ dimensionless — rescaling the mesh rescales M and L consistently, so the
 *   same λ produces the same amount of smoothing at any scale.
 */

import type { MeshData } from '../core/types.ts'
import { vertexCount } from '../core/types.ts'
import { TripletBuilder, pcg } from '../core/sparse.ts'
import type { Adjacency, CotanWeights } from '../core/adjacency.ts'
import { vertexAreas, dirichletEnergy, meshMetrics } from '../core/adjacency.ts'

export interface SmoothOptions { method: 'explicit' | 'implicit'; lambda: number; iterations: number; selection?: Uint8Array | null }
export interface SmoothStats { timeMs: number; dirichletBefore: number; dirichletAfter: number; volumeBefore: number; volumeAfter: number; pcgIters: number }

/** Guard against a division by a (near-)zero cotan row sum. */
const ROW_SUM_EPS = 1e-12

export function laplacianSmooth(
  mesh: MeshData,
  adj: Adjacency,
  w: CotanWeights,
  opts: SmoothOptions,
): { positions: Float32Array; stats: SmoothStats } {
  const t0 = performance.now()
  const nV = vertexCount(mesh)

  // Sanitize agent-provided parameters. Explicit forward Euler is only stable
  // for λ ∈ (0,1] under the row-sum normalization; implicit backward Euler is
  // unconditionally stable but we still bound λ to keep the system well
  // conditioned for PCG.
  const iterations = Math.min(500, Math.max(1, Math.round(opts.iterations) || 1))
  const rawLambda = Number.isFinite(opts.lambda) ? opts.lambda : 1 // NaN/Inf → sane default
  const lambda = opts.method === 'explicit'
    ? Math.min(1, Math.max(1e-6, rawLambda))
    : Math.min(1e4, Math.max(1e-6, rawLambda))

  const selection = opts.selection ?? null

  // Both energies are measured with the *input* mesh's cotan weights so that
  // before/after values live on the same quadratic form and are comparable.
  const dirichletBefore = dirichletEnergy(mesh.positions, w)
  const metricsBefore = meshMetrics(mesh)

  // Double-precision working copy: the flow is iterative, and accumulating
  // updates in Float32 loses digits that the Dirichlet-energy assertion cares
  // about. Converted back to Float32 once at the end.
  const cur = new Float64Array(3 * nV)
  for (let i = 0; i < cur.length; i++) cur[i] = mesh.positions[i]

  let pcgIters = 0
  if (opts.method === 'explicit') {
    smoothExplicit(cur, nV, w, lambda, iterations, selection)
  } else {
    pcgIters = smoothImplicit(cur, mesh, nV, w, lambda, iterations, selection)
  }

  const out = new Float32Array(3 * nV)
  for (let i = 0; i < out.length; i++) out[i] = cur[i]

  const dirichletAfter = dirichletEnergy(out, w)
  const metricsAfter = meshMetrics({ positions: out, cells: mesh.cells })

  const stats: SmoothStats = {
    timeMs: performance.now() - t0,
    dirichletBefore,
    dirichletAfter,
    volumeBefore: metricsBefore.volume,
    volumeAfter: metricsAfter.volume,
    pcgIters,
  }
  return { positions: out, stats }
}

/**
 * Forward Euler on the row-normalized cotan flow:
 *     x_i ← x_i + λ · (Σ_j w_ij (x_j - x_i)) / max(|Σ_j w_ij|, ε).
 * The update is Jacobi-style: every displacement is computed from a snapshot
 * of the previous iterate and applied simultaneously. Gauss-Seidel-style
 * in-place updates would make the result depend on vertex ordering and drift
 * the mesh asymmetrically.
 */
function smoothExplicit(
  cur: Float64Array,
  nV: number,
  w: CotanWeights,
  lambda: number,
  iterations: number,
  selection: Uint8Array | null,
): void {
  const prev = new Float64Array(cur.length)
  const offsets = w.offsets
  const items = w.items
  const weights = w.weights
  const rowSum = w.rowSum

  for (let it = 0; it < iterations; it++) {
    prev.set(cur)
    for (let i = 0; i < nV; i++) {
      if (selection !== null && selection[i] !== 1) continue // fixed vertex
      const denom = Math.max(Math.abs(rowSum[i]), ROW_SUM_EPS)
      const s = lambda / denom
      const i3 = 3 * i
      const px = prev[i3], py = prev[i3 + 1], pz = prev[i3 + 2]
      // Σ_j w_ij (x_j - x_i), accumulated per coordinate
      let dx = 0, dy = 0, dz = 0
      const end = offsets[i + 1]
      for (let k = offsets[i]; k < end; k++) {
        const j3 = 3 * items[k]
        const wij = weights[k]
        dx += wij * (prev[j3] - px)
        dy += wij * (prev[j3 + 1] - py)
        dz += wij * (prev[j3 + 2] - pz)
      }
      cur[i3] = px + s * dx
      cur[i3 + 1] = py + s * dy
      cur[i3 + 2] = pz + s * dz
    }
  }
}

/**
 * Backward Euler in weak form: each iteration solves
 *     (M - λ_eff L) x_new = M x_old
 * for x, y, z independently (the Laplacian acts coordinate-wise).
 *
 * Matrix entries, from L_ii = -Σ_j w_ij and L_ij = w_ij:
 *     A_ii = M_i + λ_eff Σ_j w_ij,     A_ij = -λ_eff w_ij.
 * A is symmetric, and positive definite because M > 0 and -L is PSD
 * (assuming the mesh is not cot-degenerate enough to flip Σ w_ij negative).
 *
 * Fixed vertices are eliminated: only free vertices get rows/columns, and for
 * a fixed neighbor j the term A_ij x_j = -λ_eff w_ij x_j moves to the right
 * side with flipped sign, i.e. b_i += +λ_eff w_ij x_j. Since fixed positions
 * never change, that contribution is precomputed once outside the loop.
 *
 * Returns the total PCG iteration count across all solves.
 */
function smoothImplicit(
  cur: Float64Array,
  mesh: MeshData,
  nV: number,
  w: CotanWeights,
  lambda: number,
  iterations: number,
  selection: Uint8Array | null,
): number {
  const M = vertexAreas(mesh)

  // λ_eff = λ · mean vertex area: makes λ scale-invariant. Both M and L have
  // units of area (cot weights are dimensionless per edge but the row sums
  // scale with mesh resolution), so λ_eff·L must match M's magnitude for λ to
  // control smoothing strength independently of mesh size and tessellation.
  let meanArea = 0
  for (let i = 0; i < nV; i++) meanArea += M[i]
  meanArea /= Math.max(nV, 1)
  const lambdaEff = lambda * Math.max(meanArea, ROW_SUM_EPS)

  // Compressed indexing: free vertex i ↦ row toFree[i]; fixed vertices get -1.
  const toFree = new Int32Array(nV)
  let nFree = 0
  for (let i = 0; i < nV; i++) {
    if (selection === null || selection[i] === 1) { toFree[i] = nFree; nFree++ } else { toFree[i] = -1 }
  }
  if (nFree === 0) return 0 // everything pinned: nothing to solve

  const offsets = w.offsets
  const items = w.items
  const weights = w.weights
  const rowSum = w.rowSum

  // Assemble A once — the weights (and hence the matrix) are frozen at the
  // input mesh, so every iteration reuses the same factor-free CSR operator.
  const builder = new TripletBuilder(nFree)
  // Per-row constant RHS contribution from eliminated (fixed) neighbors.
  const rhsFixedX = new Float64Array(nFree)
  const rhsFixedY = new Float64Array(nFree)
  const rhsFixedZ = new Float64Array(nFree)
  for (let i = 0; i < nV; i++) {
    const r = toFree[i]
    if (r < 0) continue
    builder.add(r, r, M[i] + lambdaEff * rowSum[i])
    const end = offsets[i + 1]
    for (let k = offsets[i]; k < end; k++) {
      const j = items[k]
      const c = toFree[j]
      const wij = weights[k]
      if (c >= 0) {
        builder.add(r, c, -lambdaEff * wij)
      } else {
        const j3 = 3 * j
        rhsFixedX[r] += lambdaEff * wij * cur[j3]
        rhsFixedY[r] += lambdaEff * wij * cur[j3 + 1]
        rhsFixedZ[r] += lambdaEff * wij * cur[j3 + 2]
      }
    }
  }
  const A = builder.toCSR()

  const b = new Float64Array(nFree)
  const x = new Float64Array(nFree)
  let totalIters = 0

  for (let it = 0; it < iterations; it++) {
    for (let coord = 0; coord < 3; coord++) {
      const rhsFixed = coord === 0 ? rhsFixedX : coord === 1 ? rhsFixedY : rhsFixedZ
      for (let i = 0; i < nV; i++) {
        const r = toFree[i]
        if (r < 0) continue
        b[r] = M[i] * cur[3 * i + coord] + rhsFixed[r]
        x[r] = cur[3 * i + coord] // warm start from the current iterate
      }
      const res = pcg(A, b, x)
      totalIters += res.iters
      if (!res.converged) {
        console.warn(
          `laplacianSmooth(implicit): PCG did not converge (iter ${it}, coord ${coord}, relResidual=${res.relResidual.toExponential(3)})`,
        )
      }
      for (let i = 0; i < nV; i++) {
        const r = toFree[i]
        if (r >= 0) cur[3 * i + coord] = x[r]
      }
    }
  }
  return totalIters
}
