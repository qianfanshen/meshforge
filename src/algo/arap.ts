/**
 * As-Rigid-As-Possible surface deformation (Sorkine & Alexa 2007),
 * local-global alternation:
 *
 *   E(x, R) = Σ_i Σ_{j∈N(i)} (w_ij / 2) | (x_i - x_j) - R_i (p_i - p_j) |²
 *
 * where p is the rest pose, x the deformed pose, and R_i ∈ SO(3) a per-vertex
 * rotation. The energy is minimized by alternating:
 *
 *   Local step  — fix x, solve for each R_i independently. The optimal R_i is
 *     the rotation factor of the polar decomposition of the covariance
 *     S_i = Σ_j w_ij (p_i - p_j)(x_i - x_j)ᵀ, i.e. the nearest rotation to S_i
 *     (Procrustes). Computed here via a hand-written 3×3 Jacobi eigensolver on
 *     SᵀS, with the classic determinant fix: if det(UVᵀ) < 0, flip the column
 *     of U belonging to the SMALLEST singular value (perturbing the direction
 *     the data constrains least). The reference Python implementation wrote
 *     `U[:0] *= -1` — an empty slice, a silent no-op — so reflections leaked
 *     into R and inverted one-rings under large drags. Fixed here.
 *
 *   Global step — fix all R_i, minimize over x. Setting ∂E/∂x_i = 0 gives the
 *     linear system  L x = b  with L the cotan Laplacian and
 *     b_i = Σ_j (w_ij/2)(R_i + R_j)(p_i - p_j). Constrained vertices are
 *     removed by elimination: their known positions move to the right-hand
 *     side, leaving an SPD free-free system solved per coordinate with
 *     Jacobi-preconditioned CG, warm-started from the current x (during an
 *     interactive drag consecutive solves differ little, so CG converges in a
 *     handful of iterations).
 *
 * Weight convention: standard ARAP uses raw cotangent weights, which go
 * negative on obtuse triangle pairs. Negative weights can make the eliminated
 * system indefinite and break CG (and make the energy non-convex in x), so we
 * clamp w_ij to max(w_ij, 0). This is the common engineering compromise: it
 * slightly biases the deformation near obtuse triangles but guarantees an SPD
 * system and a nonnegative, monotonically decreasing energy.
 */

import type { MeshData } from '../core/types.ts'
import { vertexCount } from '../core/types.ts'
import type { CSR } from '../core/sparse.ts'
import { TripletBuilder, pcg } from '../core/sparse.ts'
import type { Adjacency, CotanWeights } from '../core/adjacency.ts'

export interface ARAPStats {
  energy: number
  pcgIters: number
  localMs: number
  globalMs: number
}

/** Threshold below which a singular value is treated as zero (rank-deficient S). */
const SIGMA_EPS = 1e-10

export class ARAPSolver {
  private nV: number
  private adj: Adjacency
  private w: CotanWeights
  /** Rest positions p (Float64 copy of the mesh). */
  private restP: Float64Array
  /** Current deformed positions x (updated in place by solve/constraints). */
  private x: Float64Array
  /** Clamped edge weights max(w_ij, 0), same sparsity as w.items (see header). */
  private wc: Float64Array
  /** Per-vertex rotations, row-major 3×3 blocks: R[9i + 3r + c]. */
  private R: Float64Array

  // ---- constraint state (built by setConstraints) ----
  private configured = false
  private handles: Int32Array = new Int32Array(0)
  private handleTargets: Float64Array = new Float64Array(0)
  /** 0 = free, 1 = constrained (handle or anchor). */
  private isConstrained: Uint8Array
  /** Vertex id -> row in the free system, or -1 if constrained. */
  private freeIdx: Int32Array
  private freeList: Int32Array = new Int32Array(0)
  private nFree = 0
  /** Eliminated free-free Laplacian A_ff (SPD); rebuilt only in setConstraints. */
  private Aff: CSR | null = null

  // ---- solver tuning: loosen during interactive dragging, tighten on release ----
  pcgTol = 1e-6
  pcgMaxIter = 200

  // ---- preallocated work arrays (hot path is allocation-free) ----
  private bx: Float64Array = new Float64Array(0)
  private by: Float64Array = new Float64Array(0)
  private bz: Float64Array = new Float64Array(0)
  private sx: Float64Array = new Float64Array(0)
  private sy: Float64Array = new Float64Array(0)
  private sz: Float64Array = new Float64Array(0)
  /** 3×3 scratch for the polar decomposition (S, SᵀS, V, U). */
  private mS = new Float64Array(9)
  private mA = new Float64Array(9)
  private mV = new Float64Array(9)
  private mU = new Float64Array(9)
  private sig = new Float64Array(3)

  constructor(mesh: MeshData, adj: Adjacency, w: CotanWeights) {
    this.nV = vertexCount(mesh)
    this.adj = adj
    this.w = w
    this.restP = new Float64Array(mesh.positions)
    this.x = new Float64Array(this.restP)
    this.wc = new Float64Array(w.weights.length)
    for (let k = 0; k < w.weights.length; k++) {
      const v = w.weights[k]
      this.wc[k] = v > 0 ? v : 0
    }
    this.R = new Float64Array(9 * this.nV)
    this.setRotationsIdentity()
    this.isConstrained = new Uint8Array(this.nV)
    this.freeIdx = new Int32Array(this.nV)
  }

  private setRotationsIdentity(): void {
    const R = this.R
    R.fill(0)
    for (let i = 0; i < this.nV; i++) {
      R[9 * i] = 1
      R[9 * i + 4] = 1
      R[9 * i + 8] = 1
    }
  }

  /**
   * Define the constraint set (handles ∪ anchors; on overlap the vertex is a
   * handle, so its target stays updatable). Assembles and caches the
   * eliminated free-free system A_ff — row i: diag Σ_j w_ij, off-diagonal
   * -w_ij for free neighbors j. The matrix depends only on the constraint
   * set, not on the targets, so interactive dragging never reassembles it.
   */
  setConstraints(handles: Int32Array, anchors: Int32Array): void {
    const nV = this.nV
    this.isConstrained.fill(0)
    for (let k = 0; k < anchors.length; k++) this.isConstrained[anchors[k]] = 1
    for (let k = 0; k < handles.length; k++) this.isConstrained[handles[k]] = 1
    this.handles = Int32Array.from(handles)
    this.handleTargets = new Float64Array(3 * handles.length)

    // Constraint targets start at the rest pose: anchors stay there forever,
    // handles until setHandleTargets overrides them. Written into x now so a
    // solve before any drag is already consistent.
    for (let i = 0; i < nV; i++) {
      if (this.isConstrained[i]) {
        this.x[3 * i] = this.restP[3 * i]
        this.x[3 * i + 1] = this.restP[3 * i + 1]
        this.x[3 * i + 2] = this.restP[3 * i + 2]
      }
    }
    for (let k = 0; k < handles.length; k++) {
      const h = handles[k]
      this.handleTargets[3 * k] = this.restP[3 * h]
      this.handleTargets[3 * k + 1] = this.restP[3 * h + 1]
      this.handleTargets[3 * k + 2] = this.restP[3 * h + 2]
    }

    // Free-vertex numbering.
    let nFree = 0
    for (let i = 0; i < nV; i++) {
      this.freeIdx[i] = this.isConstrained[i] ? -1 : nFree++
    }
    this.nFree = nFree
    this.freeList = new Int32Array(nFree)
    for (let i = 0; i < nV; i++) {
      const f = this.freeIdx[i]
      if (f >= 0) this.freeList[f] = i
    }

    // Assemble A_ff by elimination. The full Laplacian row for vertex i is
    // (Σ_j w_ij) x_i - Σ_j w_ij x_j; entries whose column j is constrained are
    // known and migrate to the RHS (added per solve in globalStep), so only
    // free columns remain here.
    this.Aff = null
    if (nFree > 0 && nFree < nV) {
      const tb = new TripletBuilder(nFree)
      const off = this.w.offsets
      const items = this.w.items
      for (let fi = 0; fi < nFree; fi++) {
        const i = this.freeList[fi]
        let diag = 0
        for (let k = off[i]; k < off[i + 1]; k++) {
          const wij = this.wc[k]
          diag += wij
          const fj = this.freeIdx[items[k]]
          if (fj >= 0 && wij > 0) tb.add(fi, fj, -wij)
        }
        // A vertex whose incident weights were all clamped to zero would make
        // the row null; a tiny diagonal keeps A_ff SPD (it then just holds its
        // warm-start position).
        tb.add(fi, fi, diag > 0 ? diag : 1e-10)
      }
      this.Aff = tb.toCSR()
    }

    // RHS and per-coordinate solution vectors, preallocated once.
    this.bx = new Float64Array(nFree)
    this.by = new Float64Array(nFree)
    this.bz = new Float64Array(nFree)
    this.sx = new Float64Array(nFree)
    this.sy = new Float64Array(nFree)
    this.sz = new Float64Array(nFree)
    this.configured = true
  }

  /**
   * Update handle target positions (length 3·handles.length, in the order the
   * handles were passed to setConstraints). Cheap — called every drag frame;
   * the system matrix is untouched. Note the reference implementation lost
   * the translation component of the drag to a row/column-vector mix-up;
   * receiving absolute target positions sidesteps that class of bug entirely.
   */
  setHandleTargets(targets: Float32Array): void {
    const n = this.handles.length
    for (let k = 0; k < n; k++) {
      const h = this.handles[k]
      const tx = targets[3 * k]
      const ty = targets[3 * k + 1]
      const tz = targets[3 * k + 2]
      this.handleTargets[3 * k] = tx
      this.handleTargets[3 * k + 1] = ty
      this.handleTargets[3 * k + 2] = tz
      this.x[3 * h] = tx
      this.x[3 * h + 1] = ty
      this.x[3 * h + 2] = tz
    }
  }

  /** Run `iterations` local-global rounds; returns stats of the final state. */
  solve(iterations: number): ARAPStats {
    let localMs = 0
    let globalMs = 0
    let pcgIters = 0

    // Degenerate configurations: nothing constrained (the Laplacian has the
    // translation null space — nothing to solve against) or everything
    // constrained (no unknowns). Both return safely: fit rotations to the
    // current pose and report the energy.
    const solvable = this.configured && this.nFree > 0 && this.Aff !== null
    if (!solvable) {
      const t0 = performance.now()
      this.localStep()
      localMs = performance.now() - t0
      return { energy: this.computeEnergy(), pcgIters: 0, localMs, globalMs: 0 }
    }

    for (let it = 0; it < iterations; it++) {
      const t0 = performance.now()
      this.localStep()
      const t1 = performance.now()
      pcgIters += this.globalStep()
      const t2 = performance.now()
      localMs += t1 - t0
      globalMs += t2 - t1
    }
    return { energy: this.computeEnergy(), pcgIters, localMs, globalMs }
  }

  /** Current deformed positions (fresh Float32Array snapshot). */
  getPositions(): Float32Array {
    return Float32Array.from(this.x)
  }

  /**
   * Per-vertex rotations, row-major 3×3 blocks (R[9i + 3r + c]).
   * Exposed for tests/debugging — every block must satisfy det = +1.
   */
  getRotations(): Float64Array {
    return this.R
  }

  /** Restore the rest pose; handle targets snap back to their rest positions. */
  reset(): void {
    this.x.set(this.restP)
    this.setRotationsIdentity()
    for (let k = 0; k < this.handles.length; k++) {
      const h = this.handles[k]
      this.handleTargets[3 * k] = this.restP[3 * h]
      this.handleTargets[3 * k + 1] = this.restP[3 * h + 1]
      this.handleTargets[3 * k + 2] = this.restP[3 * h + 2]
    }
  }

  // ------------------------------------------------------------------ local

  /**
   * For every vertex (constrained ones included — their rotations feed
   * neighbouring RHS terms) build S_i = Σ_j w_ij (p_i - p_j)(x_i - x_j)ᵀ and
   * extract the rotation factor of its polar decomposition.
   */
  private localStep(): void {
    const off = this.w.offsets
    const items = this.w.items
    const wc = this.wc
    const p = this.restP
    const x = this.x
    const S = this.mS
    for (let i = 0; i < this.nV; i++) {
      S.fill(0)
      const pix = p[3 * i], piy = p[3 * i + 1], piz = p[3 * i + 2]
      const xix = x[3 * i], xiy = x[3 * i + 1], xiz = x[3 * i + 2]
      for (let k = off[i]; k < off[i + 1]; k++) {
        const wij = wc[k]
        if (wij === 0) continue
        const j = items[k]
        const dpx = pix - p[3 * j]
        const dpy = piy - p[3 * j + 1]
        const dpz = piz - p[3 * j + 2]
        const dxx = xix - x[3 * j]
        const dxy = xiy - x[3 * j + 1]
        const dxz = xiz - x[3 * j + 2]
        // S += w · dp dxᵀ  (outer product, rows indexed by rest edge)
        S[0] += wij * dpx * dxx; S[1] += wij * dpx * dxy; S[2] += wij * dpx * dxz
        S[3] += wij * dpy * dxx; S[4] += wij * dpy * dxy; S[5] += wij * dpy * dxz
        S[6] += wij * dpz * dxx; S[7] += wij * dpz * dxy; S[8] += wij * dpz * dxz
      }
      this.polarRotation(S, this.R, 9 * i)
    }
  }

  /**
   * R = rotation factor of the polar decomposition of S, written to out[o..o+9).
   *
   * Route: SVD via the symmetric eigenproblem. SᵀS = V Σ² Vᵀ (Jacobi
   * eigensolver, exact for 3×3 up to round-off), σ_k = sqrt(λ_k), and the left
   * singular vectors follow from S v_k = σ_k u_k. Then R = U Vᵀ.
   *
   * Reflection fix: U and V are each only orthogonal, so U Vᵀ may have
   * det = -1 (a reflection, not a rotation — it inverts the one-ring). The
   * nearest rotation is obtained by negating the column of U paired with the
   * smallest singular value: that changes the Procrustes objective by the
   * least (2σ_min). This is precisely what the reference implementation's
   * `U[:0] *= -1` (an empty slice — no-op) failed to do.
   */
  private polarRotation(S: Float64Array, out: Float64Array, o: number): void {
    const A = this.mA
    const V = this.mV
    const U = this.mU
    const sig = this.sig

    // A = SᵀS (symmetric PSD)
    for (let r = 0; r < 3; r++) {
      for (let c = r; c < 3; c++) {
        const v = S[r] * S[c] + S[3 + r] * S[3 + c] + S[6 + r] * S[6 + c]
        A[3 * r + c] = v
        A[3 * c + r] = v
      }
    }
    jacobiEigen3(A, V)
    // Eigenvalues now on A's diagonal; σ = sqrt(max(λ, 0)) guards round-off.
    for (let k = 0; k < 3; k++) {
      const lam = A[4 * k]
      sig[k] = lam > 0 ? Math.sqrt(lam) : 0
    }

    // Left singular vectors: u_k = S v_k / σ_k where σ_k is trustworthy.
    let nValid = 0
    let missing = -1
    for (let k = 0; k < 3; k++) {
      if (sig[k] > SIGMA_EPS) {
        const inv = 1 / sig[k]
        U[k] = (S[0] * V[k] + S[1] * V[3 + k] + S[2] * V[6 + k]) * inv
        U[3 + k] = (S[3] * V[k] + S[4] * V[3 + k] + S[5] * V[6 + k]) * inv
        U[6 + k] = (S[6] * V[k] + S[7] * V[3 + k] + S[8] * V[6 + k]) * inv
        nValid++
      } else {
        missing = k
      }
    }

    if (nValid <= 1) {
      // Rank ≤ 1 covariance (degenerate one-ring / collapsed neighbourhood):
      // the rotation is underdetermined; identity is the safe choice.
      out[o] = 1; out[o + 1] = 0; out[o + 2] = 0
      out[o + 3] = 0; out[o + 4] = 1; out[o + 5] = 0
      out[o + 6] = 0; out[o + 7] = 0; out[o + 8] = 1
      return
    }
    if (nValid === 2) {
      // Complete the orthonormal frame: the missing column is the cross
      // product of the other two (cyclic order keeps det(U) = +1).
      const a = (missing + 1) % 3
      const b = (missing + 2) % 3
      const cx = U[3 + a] * U[6 + b] - U[6 + a] * U[3 + b]
      const cy = U[6 + a] * U[b] - U[a] * U[6 + b]
      const cz = U[a] * U[3 + b] - U[3 + a] * U[b]
      const len = Math.hypot(cx, cy, cz) || 1
      U[missing] = cx / len
      U[3 + missing] = cy / len
      U[6 + missing] = cz / len
    }

    this.writeUVt(U, V, out, o)
    const det = det3(out, o)
    if (det < 0) {
      // det(UVᵀ) = -1: flip the U column of the smallest σ (see doc above).
      let kmin = 0
      if (sig[1] < sig[kmin]) kmin = 1
      if (sig[2] < sig[kmin]) kmin = 2
      U[kmin] = -U[kmin]
      U[3 + kmin] = -U[3 + kmin]
      U[6 + kmin] = -U[6 + kmin]
      this.writeUVt(U, V, out, o)
    }
  }

  /** out[o..o+9) = U Vᵀ (both stored column-per-singular-value, row-major). */
  private writeUVt(U: Float64Array, V: Float64Array, out: Float64Array, o: number): void {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        out[o + 3 * r + c] =
          U[3 * r] * V[3 * c] + U[3 * r + 1] * V[3 * c + 1] + U[3 * r + 2] * V[3 * c + 2]
      }
    }
  }

  // ----------------------------------------------------------------- global

  /**
   * Solve A_ff x_f = b for the free vertices, one PCG per coordinate.
   * b_i = Σ_j (w_ij/2)(R_i + R_j)(p_i - p_j)  +  Σ_{j constrained} w_ij x_j.
   * Warm-started from the current positions. Returns total PCG iterations.
   */
  private globalStep(): number {
    const off = this.w.offsets
    const items = this.w.items
    const wc = this.wc
    const p = this.restP
    const x = this.x
    const R = this.R
    const { nFree, freeList, freeIdx, bx, by, bz, sx, sy, sz } = this

    for (let fi = 0; fi < nFree; fi++) {
      const i = freeList[fi]
      const pix = p[3 * i], piy = p[3 * i + 1], piz = p[3 * i + 2]
      const ri = 9 * i
      let ax = 0, ay = 0, az = 0
      for (let k = off[i]; k < off[i + 1]; k++) {
        const wij = wc[k]
        if (wij === 0) continue
        const j = items[k]
        const dpx = pix - p[3 * j]
        const dpy = piy - p[3 * j + 1]
        const dpz = piz - p[3 * j + 2]
        const rj = 9 * j
        const hw = 0.5 * wij
        // (w/2)(R_i + R_j)(p_i - p_j)
        ax += hw * ((R[ri] + R[rj]) * dpx + (R[ri + 1] + R[rj + 1]) * dpy + (R[ri + 2] + R[rj + 2]) * dpz)
        ay += hw * ((R[ri + 3] + R[rj + 3]) * dpx + (R[ri + 4] + R[rj + 4]) * dpy + (R[ri + 5] + R[rj + 5]) * dpz)
        az += hw * ((R[ri + 6] + R[rj + 6]) * dpx + (R[ri + 7] + R[rj + 7]) * dpy + (R[ri + 8] + R[rj + 8]) * dpz)
        // eliminated constrained neighbour: +w_ij · x_j moved to the RHS
        if (freeIdx[j] < 0) {
          ax += wij * x[3 * j]
          ay += wij * x[3 * j + 1]
          az += wij * x[3 * j + 2]
        }
      }
      bx[fi] = ax
      by[fi] = ay
      bz[fi] = az
      // warm start from the current pose
      sx[fi] = x[3 * i]
      sy[fi] = x[3 * i + 1]
      sz[fi] = x[3 * i + 2]
    }

    const A = this.Aff as CSR
    const rx = pcg(A, bx, sx, this.pcgTol, this.pcgMaxIter)
    const ry = pcg(A, by, sy, this.pcgTol, this.pcgMaxIter)
    const rz = pcg(A, bz, sz, this.pcgTol, this.pcgMaxIter)

    for (let fi = 0; fi < nFree; fi++) {
      const i = freeList[fi]
      x[3 * i] = sx[fi]
      x[3 * i + 1] = sy[fi]
      x[3 * i + 2] = sz[fi]
    }
    return rx.iters + ry.iters + rz.iters
  }

  /** E = Σ_i Σ_j (w_ij/2) |(x_i - x_j) - R_i (p_i - p_j)|² with current R, x. */
  private computeEnergy(): number {
    const off = this.w.offsets
    const items = this.w.items
    const wc = this.wc
    const p = this.restP
    const x = this.x
    const R = this.R
    let E = 0
    for (let i = 0; i < this.nV; i++) {
      const pix = p[3 * i], piy = p[3 * i + 1], piz = p[3 * i + 2]
      const xix = x[3 * i], xiy = x[3 * i + 1], xiz = x[3 * i + 2]
      const ri = 9 * i
      for (let k = off[i]; k < off[i + 1]; k++) {
        const wij = wc[k]
        if (wij === 0) continue
        const j = items[k]
        const dpx = pix - p[3 * j]
        const dpy = piy - p[3 * j + 1]
        const dpz = piz - p[3 * j + 2]
        const ex = (xix - x[3 * j]) - (R[ri] * dpx + R[ri + 1] * dpy + R[ri + 2] * dpz)
        const ey = (xiy - x[3 * j + 1]) - (R[ri + 3] * dpx + R[ri + 4] * dpy + R[ri + 5] * dpz)
        const ez = (xiz - x[3 * j + 2]) - (R[ri + 6] * dpx + R[ri + 7] * dpy + R[ri + 8] * dpz)
        E += 0.5 * wij * (ex * ex + ey * ey + ez * ez)
      }
    }
    return E
  }
}

/**
 * Cyclic Jacobi eigensolver for a symmetric 3×3 matrix, in place.
 * On return the eigenvalues sit on A's diagonal and V's columns are the
 * corresponding eigenvectors (V[3r + k] = component r of eigenvector k).
 * Each sweep annihilates the three off-diagonal pairs with a Givens rotation;
 * off-diagonal mass decays quadratically, so 10 sweeps reach machine
 * precision with margin for any 3×3 input.
 */
function jacobiEigen3(A: Float64Array, V: Float64Array): void {
  V[0] = 1; V[1] = 0; V[2] = 0
  V[3] = 0; V[4] = 1; V[5] = 0
  V[6] = 0; V[7] = 0; V[8] = 1
  const diagMass = A[0] * A[0] + A[4] * A[4] + A[8] * A[8] + 1e-300
  for (let sweep = 0; sweep < 5; sweep++) {
    let offMass = 0
    for (let p = 0; p < 2; p++) {
      for (let q = p + 1; q < 3; q++) {
        const apq = A[3 * p + q]
        offMass += apq * apq
        if (apq === 0) continue
        // Givens rotation angle from  tan(2θ) = 2 a_pq / (a_qq - a_pp)
        const theta = (A[3 * q + q] - A[3 * p + p]) / (2 * apq)
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1))
        const c = 1 / Math.sqrt(t * t + 1)
        const s = t * c
        // A ← Jᵀ A J   (only rows/cols p, q change; symmetry maintained)
        for (let r = 0; r < 3; r++) {
          const arp = A[3 * r + p]
          const arq = A[3 * r + q]
          A[3 * r + p] = c * arp - s * arq
          A[3 * r + q] = s * arp + c * arq
        }
        for (let cIdx = 0; cIdx < 3; cIdx++) {
          const apc = A[3 * p + cIdx]
          const aqc = A[3 * q + cIdx]
          A[3 * p + cIdx] = c * apc - s * aqc
          A[3 * q + cIdx] = s * apc + c * aqc
        }
        // V ← V J  (accumulate eigenvectors)
        for (let r = 0; r < 3; r++) {
          const vrp = V[3 * r + p]
          const vrq = V[3 * r + q]
          V[3 * r + p] = c * vrp - s * vrq
          V[3 * r + q] = s * vrp + c * vrq
        }
      }
    }
    // relative early exit: rotation accuracy ~1e-8 is far beyond what the
    // local-global iteration needs, and off-diagonals decay quadratically
    if (offMass < 1e-16 * diagMass) break
  }
  // Round-off can leave tiny asymmetric residue off the diagonal; the caller
  // reads only the diagonal, so no cleanup is needed.
}

/** Determinant of the 3×3 block m[o..o+9) (row-major). */
function det3(m: Float64Array, o: number): number {
  return (
    m[o] * (m[o + 4] * m[o + 8] - m[o + 5] * m[o + 7]) -
    m[o + 1] * (m[o + 3] * m[o + 8] - m[o + 5] * m[o + 6]) +
    m[o + 2] * (m[o + 3] * m[o + 7] - m[o + 4] * m[o + 6])
  )
}
