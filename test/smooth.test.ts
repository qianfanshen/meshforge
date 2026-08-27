/**
 * Tests for src/algo/smooth.ts — Laplacian smoothing (explicit / implicit).
 * Run: node --experimental-strip-types test/smooth.test.ts
 */

import type { MeshData } from '../src/core/types.ts'
import { vertexCount } from '../src/core/types.ts'
import { makeSphere } from '../src/core/obj.ts'
import { buildAdjacency, buildCotanWeights, dirichletEnergy, meshMetrics } from '../src/core/adjacency.ts'
import { laplacianSmooth } from '../src/algo/smooth.ts'

// Node global (no DOM lib entry, no @types/node dependency)
declare const process: { exit(code: number): never }

function check(cond: boolean, msg: string): void {
  if (!cond) {
    console.error('FAIL: ' + msg)
    process.exit(1)
  }
  console.log('PASS: ' + msg)
}

function allFinite(a: Float32Array): boolean {
  for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) return false
  return true
}

// ---------------------------------------------------------------------------
// Fixture: noisy sphere + a clean sphere with identical connectivity, used to
// measure how much of the noise-induced Dirichlet-energy excess is removed.
// ---------------------------------------------------------------------------
const noisy = makeSphere(48, 32, 1, 0.05)
const clean = makeSphere(48, 32, 1, 0)
check(vertexCount(noisy) === vertexCount(clean), 'noisy and clean spheres share connectivity')

const adj = buildAdjacency(noisy)
const w = buildCotanWeights(noisy, adj)
const inputSnapshot = noisy.positions.slice()

// Baseline: energy of the clean sphere measured in the SAME quadratic form (w
// from the noisy mesh) — the irreducible part the flow cannot remove quickly.
const baseline = dirichletEnergy(clean.positions, w)

// ---------------------------------------------------------------------------
// 1. Explicit smoothing on the noisy sphere
// ---------------------------------------------------------------------------
{
  const { positions, stats } = laplacianSmooth(noisy, adj, w, { method: 'explicit', lambda: 0.5, iterations: 10 })

  check(allFinite(positions), 'explicit: output has no NaN/Inf')
  check(stats.dirichletAfter < stats.dirichletBefore, 'explicit: Dirichlet energy decreased')

  const excessBefore = stats.dirichletBefore - baseline
  const excessAfter = stats.dirichletAfter - baseline
  check(excessBefore > 0, 'explicit: noise added measurable Dirichlet excess')
  check(excessAfter < 0.5 * excessBefore,
    `explicit: >=50% of noise energy removed (excess ${excessBefore.toFixed(3)} -> ${excessAfter.toFixed(3)})`)

  const volRel = Math.abs(stats.volumeAfter - stats.volumeBefore) / Math.abs(stats.volumeBefore)
  check(volRel < 0.15, `explicit: volume change ${(volRel * 100).toFixed(2)}% < 15%`)

  check(stats.pcgIters === 0, 'explicit: no PCG iterations reported')

  // stats consistency against independent recomputation
  const m = meshMetrics(noisy)
  check(Math.abs(stats.volumeBefore - m.volume) < 1e-12 * Math.max(1, Math.abs(m.volume)),
    'explicit: volumeBefore matches meshMetrics of input')
  check(Math.abs(stats.dirichletBefore - dirichletEnergy(inputSnapshot, w)) < 1e-9,
    'explicit: dirichletBefore matches direct evaluation')

  // input immutability
  let untouched = true
  for (let i = 0; i < inputSnapshot.length; i++) {
    if (noisy.positions[i] !== inputSnapshot[i]) { untouched = false; break }
  }
  check(untouched, 'explicit: input mesh.positions not modified')
  check(positions !== noisy.positions, 'explicit: returns a new positions array')
}

// ---------------------------------------------------------------------------
// 2. Implicit smoothing (backward Euler), lambda = 5, 3 iterations
// ---------------------------------------------------------------------------
{
  const { positions, stats } = laplacianSmooth(noisy, adj, w, { method: 'implicit', lambda: 5, iterations: 3 })

  check(allFinite(positions), 'implicit: output has no NaN/Inf')
  check(stats.dirichletAfter < stats.dirichletBefore, 'implicit: Dirichlet energy decreased')
  check(stats.pcgIters > 0, 'implicit: PCG did some work (pcgIters > 0)')
  // Large-step backward-Euler mean-curvature flow legitimately shrinks a
  // sphere (dR^2/dt = -4), so only guard against total collapse or blow-up.
  check(stats.volumeAfter > 0.05 * stats.volumeBefore && stats.volumeAfter < 1.5 * stats.volumeBefore,
    'implicit: volume stayed in a sane range (no collapse/explosion)')

  const excessBefore = stats.dirichletBefore - baseline
  const excessAfter = stats.dirichletAfter - baseline
  check(excessAfter < 0.5 * excessBefore, 'implicit: >=50% of noise energy removed')

  let untouched = true
  for (let i = 0; i < inputSnapshot.length; i++) {
    if (noisy.positions[i] !== inputSnapshot[i]) { untouched = false; break }
  }
  check(untouched, 'implicit: input mesh.positions not modified')
}

// ---------------------------------------------------------------------------
// 3. Selection: only northern hemisphere (y > 0) free — the sphere's polar
// axis is y in makeSphere. Southern vertices must be bit-identical.
// ---------------------------------------------------------------------------
{
  const nV = vertexCount(noisy)
  const selection = new Uint8Array(nV)
  let nFree = 0
  for (let i = 0; i < nV; i++) {
    if (noisy.positions[3 * i + 1] > 0) { selection[i] = 1; nFree++ }
  }
  check(nFree > 0 && nFree < nV, `selection splits mesh (${nFree} free / ${nV})`)

  const methods: Array<'explicit' | 'implicit'> = ['explicit', 'implicit']
  for (const method of methods) {
    const { positions } = laplacianSmooth(noisy, adj, w, {
      method, lambda: method === 'explicit' ? 0.5 : 5, iterations: method === 'explicit' ? 5 : 2, selection,
    })

    let southIdentical = true
    let northMoved = false
    for (let i = 0; i < nV; i++) {
      const i3 = 3 * i
      if (selection[i] === 1) {
        if (positions[i3] !== noisy.positions[i3] ||
            positions[i3 + 1] !== noisy.positions[i3 + 1] ||
            positions[i3 + 2] !== noisy.positions[i3 + 2]) northMoved = true
      } else {
        if (positions[i3] !== noisy.positions[i3] ||
            positions[i3 + 1] !== noisy.positions[i3 + 1] ||
            positions[i3 + 2] !== noisy.positions[i3 + 2]) { southIdentical = false; break }
      }
    }
    check(southIdentical, `${method}+selection: fixed (southern) vertices bit-identical`)
    check(northMoved, `${method}+selection: free (northern) vertices actually moved`)
    check(allFinite(positions), `${method}+selection: output has no NaN/Inf`)
  }
}

// ---------------------------------------------------------------------------
// 4. Analytic check on a hexagonal fan: center vertex displaced in z, ring
// fixed. One explicit step with lambda = 1 must land the center exactly on the
// cotan-weighted neighbor average — by symmetry, the ring centroid (0,0,0).
// This catches sign errors and wrong row-sum normalization.
// ---------------------------------------------------------------------------
{
  const R = 1
  const n = 6
  const positions = new Float32Array(3 * (n + 1))
  positions[2] = 0.5 // center pushed off-plane in z
  for (let k = 0; k < n; k++) {
    const a = (2 * Math.PI * k) / n
    positions[3 * (k + 1)] = R * Math.cos(a)
    positions[3 * (k + 1) + 1] = R * Math.sin(a)
    positions[3 * (k + 1) + 2] = 0
  }
  const cells = new Uint32Array(3 * n)
  for (let k = 0; k < n; k++) {
    cells[3 * k] = 0
    cells[3 * k + 1] = k + 1
    cells[3 * k + 2] = ((k + 1) % n) + 1
  }
  const fan: MeshData = { positions, cells }
  const fanAdj = buildAdjacency(fan)
  const fanW = buildCotanWeights(fan, fanAdj)
  const sel = new Uint8Array(n + 1)
  sel[0] = 1 // only the center is free

  const { positions: out } = laplacianSmooth(fan, fanAdj, fanW, {
    method: 'explicit', lambda: 1, iterations: 1, selection: sel,
  })
  const d = Math.hypot(out[0], out[1], out[2])
  check(d < 1e-6, `fan: one lambda=1 explicit step puts center at ring centroid (|c| = ${d.toExponential(2)})`)

  // Implicit with a huge lambda approaches the same Laplace equilibrium.
  const { positions: outI, stats: statsI } = laplacianSmooth(fan, fanAdj, fanW, {
    method: 'implicit', lambda: 1e4, iterations: 1, selection: sel,
  })
  check(Math.abs(outI[2]) < 0.05, `fan: implicit large-lambda step pulls center near plane (z = ${outI[2].toExponential(2)})`)
  check(statsI.pcgIters > 0, 'fan: implicit solve reported PCG iterations')
}

// ---------------------------------------------------------------------------
// 5. Parameter hygiene: out-of-range iterations/lambda are clamped, not fatal.
// ---------------------------------------------------------------------------
{
  const { positions, stats } = laplacianSmooth(noisy, adj, w, { method: 'explicit', lambda: 100, iterations: 0 })
  check(allFinite(positions), 'clamp: lambda=100/iterations=0 handled without NaN')
  check(stats.dirichletAfter <= stats.dirichletBefore, 'clamp: clamped step still non-increasing in energy')
}

console.log('All smooth.ts tests passed.')
