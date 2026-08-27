/**
 * Hand-written sparse linear algebra: CSR matrix, triplet assembly,
 * and a Jacobi-preconditioned conjugate gradient solver.
 * No dependencies — this replaces scipy.sparse + spsolve from the original
 * Python course project.
 */

/** Abstract SPD linear operator for iterative solvers. */
export interface LinOp {
  n: number
  /** y = A x */
  mul(x: Float64Array, y: Float64Array): void
  /** Positive diagonal (used for Jacobi preconditioning). */
  diag: Float64Array
}

export class CSR implements LinOp {
  n: number
  offsets: Int32Array
  cols: Int32Array
  vals: Float64Array
  diag: Float64Array

  constructor(n: number, offsets: Int32Array, cols: Int32Array, vals: Float64Array) {
    this.n = n
    this.offsets = offsets
    this.cols = cols
    this.vals = vals
    this.diag = new Float64Array(n)
    for (let i = 0; i < n; i++) {
      for (let k = offsets[i]; k < offsets[i + 1]; k++) {
        if (cols[k] === i) this.diag[i] += vals[k]
      }
    }
  }

  mul(x: Float64Array, y: Float64Array): void {
    const { n, offsets, cols, vals } = this
    for (let i = 0; i < n; i++) {
      let s = 0
      const end = offsets[i + 1]
      for (let k = offsets[i]; k < end; k++) s += vals[k] * x[cols[k]]
      y[i] = s
    }
  }
}

/** Accumulating triplet builder; duplicate (i,j) entries are summed. */
export class TripletBuilder {
  private map = new Map<number, number>()
  n: number
  constructor(n: number) { this.n = n }

  add(i: number, j: number, v: number): void {
    if (v === 0) return
    const key = i * this.n + j
    const cur = this.map.get(key)
    this.map.set(key, cur === undefined ? v : cur + v)
  }

  toCSR(): CSR {
    const n = this.n
    const counts = new Int32Array(n)
    for (const key of this.map.keys()) counts[Math.floor(key / n)]++
    const offsets = new Int32Array(n + 1)
    for (let i = 0; i < n; i++) offsets[i + 1] = offsets[i] + counts[i]
    const cols = new Int32Array(offsets[n])
    const vals = new Float64Array(offsets[n])
    const cursor = offsets.slice(0, n)
    for (const [key, v] of this.map) {
      const i = Math.floor(key / n)
      const j = key - i * n
      const k = cursor[i]++
      cols[k] = j
      vals[k] = v
    }
    // sort each row by column for cache-friendly SpMV
    for (let i = 0; i < n; i++) {
      const s = offsets[i], e = offsets[i + 1]
      const idx = Array.from({ length: e - s }, (_, k) => k + s)
      idx.sort((a, b) => cols[a] - cols[b])
      const c2 = idx.map(k => cols[k])
      const v2 = idx.map(k => vals[k])
      for (let k = s; k < e; k++) { cols[k] = c2[k - s]; vals[k] = v2[k - s] }
    }
    return new CSR(n, offsets, cols, vals)
  }
}

export interface PCGResult {
  iters: number
  relResidual: number
  converged: boolean
}

/**
 * Jacobi-preconditioned CG. Solves A x = b for SPD A.
 * `x` doubles as the initial guess (warm start) and is updated in place.
 */
export function pcg(
  A: LinOp,
  b: Float64Array,
  x: Float64Array,
  tol = 1e-8,
  maxIter = 2000,
): PCGResult {
  const n = A.n
  const r = new Float64Array(n)
  const z = new Float64Array(n)
  const p = new Float64Array(n)
  const Ap = new Float64Array(n)
  const invDiag = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const d = A.diag[i]
    invDiag[i] = Math.abs(d) > 1e-300 ? 1 / d : 1
  }

  A.mul(x, Ap)
  let bNorm = 0
  for (let i = 0; i < n; i++) {
    r[i] = b[i] - Ap[i]
    bNorm += b[i] * b[i]
  }
  bNorm = Math.sqrt(bNorm) || 1

  let rz = 0
  for (let i = 0; i < n; i++) {
    z[i] = invDiag[i] * r[i]
    p[i] = z[i]
    rz += r[i] * z[i]
  }

  let rNorm = 0
  for (let i = 0; i < n; i++) rNorm += r[i] * r[i]
  rNorm = Math.sqrt(rNorm)
  if (rNorm / bNorm < tol) return { iters: 0, relResidual: rNorm / bNorm, converged: true }

  let iters = 0
  for (; iters < maxIter; iters++) {
    A.mul(p, Ap)
    let pAp = 0
    for (let i = 0; i < n; i++) pAp += p[i] * Ap[i]
    if (pAp <= 0 || !isFinite(pAp)) break
    const alpha = rz / pAp
    for (let i = 0; i < n; i++) {
      x[i] += alpha * p[i]
      r[i] -= alpha * Ap[i]
    }
    rNorm = 0
    for (let i = 0; i < n; i++) rNorm += r[i] * r[i]
    rNorm = Math.sqrt(rNorm)
    if (rNorm / bNorm < tol) { iters++; break }
    let rzNew = 0
    for (let i = 0; i < n; i++) {
      z[i] = invDiag[i] * r[i]
      rzNew += r[i] * z[i]
    }
    const beta = rzNew / rz
    rz = rzNew
    for (let i = 0; i < n; i++) p[i] = z[i] + beta * p[i]
  }
  return { iters, relResidual: rNorm / bNorm, converged: rNorm / bNorm < tol }
}
