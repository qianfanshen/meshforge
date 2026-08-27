/**
 * Tests for src/algo/arap.ts — ARAP deformation (local-global, Sorkine & Alexa 2007).
 * Run: node --experimental-strip-types test/arap.test.ts
 */

import { makeHemisphere } from '../src/core/obj.ts'
import { buildAdjacency, buildCotanWeights } from '../src/core/adjacency.ts'
import { vertexCount } from '../src/core/types.ts'
import { ARAPSolver } from '../src/algo/arap.ts'
import type { ARAPStats } from '../src/algo/arap.ts'

// Node global (no DOM lib entry, no @types/node dependency)
declare const process: { exit(code: number): never }

function fail(msg: string): never {
  console.error('FAIL: ' + msg)
  process.exit(1)
}
function assert(cond: boolean, msg: string): void {
  if (!cond) fail(msg)
}
function pass(msg: string): void {
  console.log('PASS: ' + msg)
}

// ---------------------------------------------------------------- fixture

const mesh = makeHemisphere(32, 16) // open hemisphere, y-up, one boundary loop
const adj = buildAdjacency(mesh)
const w = buildCotanWeights(mesh, adj)
const nV = vertexCount(mesh)

assert(adj.boundaryLoops.length === 1, 'hemisphere should have exactly one boundary loop')
const anchors = Int32Array.from(adj.boundaryLoops[0])

// pole = vertex with maximal y (hemisphere apex, rest position (0, 1, 0))
let pole = 0
for (let i = 1; i < nV; i++) {
  if (mesh.positions[3 * i + 1] > mesh.positions[3 * pole + 1]) pole = i
}
const handles = Int32Array.from([pole])
const rest = Float32Array.from(mesh.positions)

// ------------------------------------------------- test 1: identity drag

// Handle target = its rest position: the rest pose is the exact global
// minimum (E = 0 with R = I). Catches sign errors in the RHS assembly —
// a wrong sign would push the surface away from rest.
{
  const solver = new ARAPSolver(mesh, adj, w)
  solver.setConstraints(handles, anchors)
  solver.setHandleTargets(
    Float32Array.from([rest[3 * pole], rest[3 * pole + 1], rest[3 * pole + 2]]),
  )
  const stats = solver.solve(3)
  assert(Number.isFinite(stats.energy), 'identity: energy must be finite')
  assert(stats.energy < 1e-8, `identity: energy should be ~0, got ${stats.energy}`)
  const pos = solver.getPositions()
  let maxDisp = 0
  for (let i = 0; i < 3 * nV; i++) maxDisp = Math.max(maxDisp, Math.abs(pos[i] - rest[i]))
  assert(maxDisp < 1e-4, `identity: rest pose must be a fixed point, max drift ${maxDisp}`)
  pass('identity targets keep the rest pose (E ~ 0, no drift)')
}

// -------------------------------------- test 2: pole drag, main scenario

const solver = new ARAPSolver(mesh, adj, w)
solver.setConstraints(handles, anchors)
const target = Float32Array.from([
  rest[3 * pole] + 0.4,
  rest[3 * pole + 1] + 0.1,
  rest[3 * pole + 2] + 0.0,
])
solver.setHandleTargets(target)
const s1: ARAPStats = solver.solve(8)
const pos1 = solver.getPositions()

// (d) no NaN anywhere
for (let i = 0; i < 3 * nV; i++) {
  if (!Number.isFinite(pos1[i])) fail(`NaN/Inf at position component ${i}`)
}
pass('deformed positions contain no NaN/Inf')

// (a) handle is a hard constraint: pole lands exactly on the target
for (let c = 0; c < 3; c++) {
  const d = Math.abs(pos1[3 * pole + c] - target[c])
  assert(d < 1e-6, `handle component ${c} off target by ${d}`)
}
pass('handle vertex sits on its target (hard constraint, < 1e-6)')

// (b) anchors did not move
for (let k = 0; k < anchors.length; k++) {
  const a = anchors[k]
  for (let c = 0; c < 3; c++) {
    const d = Math.abs(pos1[3 * a + c] - rest[3 * a + c])
    if (d >= 1e-6) fail(`anchor ${a} moved by ${d} in component ${c}`)
  }
}
pass(`all ${anchors.length} boundary anchors pinned at rest`)

// (c) energy finite, positive under real deformation, and non-increasing
// across further local-global rounds (each step minimizes E in its block)
assert(Number.isFinite(s1.energy) && s1.energy > 0, `energy should be finite and > 0, got ${s1.energy}`)
const s2 = solver.solve(8)
assert(Number.isFinite(s2.energy), 'second solve energy must be finite')
assert(
  s2.energy <= s1.energy + 1e-6 * (1 + s1.energy),
  `energy increased across solves: ${s1.energy} -> ${s2.energy}`,
)
pass(`energy finite and monotone non-increasing (${s1.energy.toExponential(3)} -> ${s2.energy.toExponential(3)})`)

// (e) interior actually deformed — the drag propagates past the handle
{
  let maxFree = 0
  const constrained = new Uint8Array(nV)
  for (let k = 0; k < anchors.length; k++) constrained[anchors[k]] = 1
  constrained[pole] = 1
  for (let i = 0; i < nV; i++) {
    if (constrained[i]) continue
    const dx = pos1[3 * i] - rest[3 * i]
    const dy = pos1[3 * i + 1] - rest[3 * i + 1]
    const dz = pos1[3 * i + 2] - rest[3 * i + 2]
    maxFree = Math.max(maxFree, Math.hypot(dx, dy, dz))
  }
  assert(maxFree > 0.05, `free vertices barely moved (max ${maxFree}) — global step inert?`)
  pass(`free vertices follow the drag (max displacement ${maxFree.toFixed(3)})`)
}

// sanity: warm start pays off — PCG iteration counts stay bounded
assert(s1.pcgIters > 0 && s2.pcgIters <= s1.pcgIters * 2, 'warm-started PCG iteration counts look wrong')
pass(`PCG iters: first solve ${s1.pcgIters}, warm-started second solve ${s2.pcgIters}`)

// ------------------- test 3: extreme drag, reflection fix (det(R) = +1)

// 10x-farther target stretches one-rings violently — exactly the regime where
// the reference implementation's no-op `U[:0] *= -1` let reflections
// (det R = -1) into the local step. Every rotation must have det = +1.
{
  const solver2 = new ARAPSolver(mesh, adj, w)
  solver2.setConstraints(handles, anchors)
  solver2.setHandleTargets(
    Float32Array.from([rest[3 * pole] + 4.0, rest[3 * pole + 1] + 1.0, rest[3 * pole + 2]]),
  )
  const s = solver2.solve(8)
  assert(Number.isFinite(s.energy), 'extreme drag: energy must remain finite')
  const R = solver2.getRotations()
  for (let i = 0; i < nV; i++) {
    const o = 9 * i
    const det =
      R[o] * (R[o + 4] * R[o + 8] - R[o + 5] * R[o + 7]) -
      R[o + 1] * (R[o + 3] * R[o + 8] - R[o + 5] * R[o + 6]) +
      R[o + 2] * (R[o + 3] * R[o + 7] - R[o + 4] * R[o + 6])
    if (!(det > 0.999 && det < 1.001)) fail(`vertex ${i}: det(R) = ${det}, expected +1 (reflection leaked)`)
  }
  const pos = solver2.getPositions()
  for (let i = 0; i < 3 * nV; i++) {
    if (!Number.isFinite(pos[i])) fail('extreme drag produced NaN positions')
  }
  pass('extreme 10x drag: all det(R) = +1 (reflection fix works), positions finite')
}

// -------------------------- test 4: degenerate constraint configurations

// No constraints at all: the Laplacian is singular (translation null space);
// solve must return safely without touching anything.
{
  const solver3 = new ARAPSolver(mesh, adj, w)
  const s = solver3.solve(2)
  assert(Number.isFinite(s.energy), 'unconstrained solve: energy must be finite')
  const pos = solver3.getPositions()
  for (let i = 0; i < 3 * nV; i++) {
    if (Math.abs(pos[i] - rest[i]) > 1e-6) fail('unconstrained solve moved vertices')
  }
  pass('no constraints: solve is a safe no-op')
}

// Everything constrained: zero unknowns, still must not crash.
{
  const solver4 = new ARAPSolver(mesh, adj, w)
  const all = new Int32Array(nV)
  for (let i = 0; i < nV; i++) all[i] = i
  solver4.setConstraints(new Int32Array(0), all)
  const s = solver4.solve(2)
  assert(Number.isFinite(s.energy) && s.energy < 1e-10, 'fully constrained at rest: energy should be ~0')
  pass('all vertices constrained: solve is safe, energy ~ 0')
}

// ----------------------------------------------------------- test 5: reset

{
  solver.reset()
  const pos = solver.getPositions()
  for (let i = 0; i < 3 * nV; i++) {
    if (pos[i] !== rest[i]) fail('reset did not restore rest positions exactly')
  }
  // after reset the handle target is back at rest -> solving keeps rest pose
  const s = solver.solve(2)
  assert(s.energy < 1e-8, `post-reset solve should stay at rest, energy ${s.energy}`)
  pass('reset restores rest pose and rest handle targets')
}

console.log('All ARAP tests passed.')
