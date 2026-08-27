/**
 * Tests for src/algo/tutte.ts — Tutte/harmonic parameterization.
 * Run: node --experimental-strip-types test/tutte.test.ts
 */

import type { MeshData } from '../src/core/types.ts'
import { vertexCount, faceCount } from '../src/core/types.ts'
import { buildAdjacency, buildCotanWeights, meshMetrics } from '../src/core/adjacency.ts'
import { makeSphere, makeHemisphere, weldMesh } from '../src/core/obj.ts'
import { tutteParameterize } from '../src/algo/tutte.ts'
import type { TutteResult, TutteStats } from '../src/algo/tutte.ts'

// Minimal Node global declaration — the project is browser-targeted and has
// no @types/node (zero-dependency rule), but tests run under node.
declare const process: { exit(code: number): never }

function fail(msg: string): never {
  console.error(`FAIL: ${msg}`)
  process.exit(1)
}

function assert(cond: boolean, msg: string): void {
  if (!cond) fail(msg)
}

function requireOk(res: TutteResult, label: string): { uv: Float32Array; stats: TutteStats } {
  if (!res.ok) fail(`${label}: expected ok===true, got error "${res.error}"`)
  return res
}

// ---------------------------------------------------------------------------
// 1. Open hemisphere, uniform weights: the main correctness scenario.
// ---------------------------------------------------------------------------
const hemi = makeHemisphere(48, 24)
const adj = buildAdjacency(hemi)
const w = buildCotanWeights(hemi, adj)
assert(adj.boundaryLoops.length >= 1, 'hemisphere should have a boundary loop')

const resUniform = requireOk(tutteParameterize(hemi, adj, w, 'uniform'), 'hemisphere uniform')
console.log('PASS: hemisphere uniform returns ok')

const nV = vertexCount(hemi)
const nF = faceCount(hemi)
assert(resUniform.uv.length === 2 * nV, `uv length ${resUniform.uv.length} !== 2*nV=${2 * nV}`)
for (let i = 0; i < resUniform.uv.length; i++) {
  if (!Number.isFinite(resUniform.uv[i])) fail(`uv[${i}] is not finite: ${resUniform.uv[i]}`)
}
console.log('PASS: uv has correct length and no NaN/Inf')

assert(
  resUniform.stats.boundaryVertices === adj.boundaryLoops[0].length,
  `boundaryVertices ${resUniform.stats.boundaryVertices} !== loop length ${adj.boundaryLoops[0].length}`,
)
console.log(`PASS: boundaryVertices matches boundaryLoops[0].length (${resUniform.stats.boundaryVertices})`)

assert(
  resUniform.stats.flippedTriangles === 0,
  `uniform weights must give 0 flipped triangles (Tutte theorem), got ${resUniform.stats.flippedTriangles}`,
)
console.log('PASS: uniform parameterization has 0 flipped triangles')

// Boundary vertices must lie on the circle of radius r = sqrt(area/pi).
const { area: area3d } = meshMetrics(hemi)
const r = Math.sqrt(area3d / Math.PI)
const loop = adj.boundaryLoops[0]
for (let k = 0; k < loop.length; k++) {
  const vId = loop[k]
  const u = resUniform.uv[2 * vId]
  const v = resUniform.uv[2 * vId + 1]
  const d = Math.hypot(u, v)
  if (Math.abs(d - r) / r >= 1e-3) {
    fail(`boundary vertex ${vId}: |uv|=${d} vs r=${r}, rel err ${Math.abs(d - r) / r}`)
  }
}
console.log(`PASS: all boundary vertices lie on circle of radius r=${r.toFixed(4)} (rel err < 1e-3)`)

// Interior vertices must stay strictly inside the disk (injectivity => image
// is the disk; an interior vertex on/outside the circle indicates a bug).
for (let i = 0; i < nV; i++) {
  if (adj.isBoundaryVertex[i]) continue
  const d = Math.hypot(resUniform.uv[2 * i], resUniform.uv[2 * i + 1])
  if (d >= r * (1 + 1e-6)) fail(`interior vertex ${i} escaped the disk: |uv|=${d} > r=${r}`)
}
console.log('PASS: all interior vertices stay inside the disk')

// Harmonic property: with uniform weights each interior vertex must equal the
// mean of its one-ring neighbors (checks the Laplacian assembly and RHS).
{
  const off = adj.vertNeighbors.offsets
  const items = adj.vertNeighbors.items
  let maxDefect = 0
  for (let i = 0; i < nV; i++) {
    if (adj.isBoundaryVertex[i]) continue
    let su = 0
    let sv = 0
    const deg = off[i + 1] - off[i]
    for (let k = off[i]; k < off[i + 1]; k++) {
      su += resUniform.uv[2 * items[k]]
      sv += resUniform.uv[2 * items[k] + 1]
    }
    const du = Math.abs(resUniform.uv[2 * i] - su / deg)
    const dv = Math.abs(resUniform.uv[2 * i + 1] - sv / deg)
    maxDefect = Math.max(maxDefect, du, dv)
  }
  // uv is Float32 and PCG tol is 1e-8; 1e-4*r is a generous but real bound —
  // a wrong assembly (sign error, missing RHS term) blows past it by orders.
  assert(maxDefect < 1e-4 * r, `harmonic defect too large: ${maxDefect} (r=${r})`)
  console.log(`PASS: interior vertices satisfy the discrete mean-value property (max defect ${maxDefect.toExponential(2)})`)
}

assert(resUniform.stats.pcgIters > 0, 'pcgIters should be > 0 for a mesh with interior vertices')
assert(resUniform.stats.timeMs >= 0, 'timeMs should be non-negative')
assert(
  resUniform.stats.areaDistortion >= 0 && resUniform.stats.areaDistortion <= 1,
  `areaDistortion must be in [0,1], got ${resUniform.stats.areaDistortion}`,
)
console.log(`PASS: stats sane (pcgIters=${resUniform.stats.pcgIters}, timeMs=${resUniform.stats.timeMs.toFixed(1)}, areaDistortion=${resUniform.stats.areaDistortion.toFixed(4)})`)

// ---------------------------------------------------------------------------
// 2. Cotan weights: still valid, and better area preservation than uniform.
// ---------------------------------------------------------------------------
const resCotan = requireOk(tutteParameterize(hemi, adj, w, 'cotan'), 'hemisphere cotan')
assert(
  resCotan.stats.flippedTriangles === 0,
  `clamped cotan weights must give 0 flipped triangles, got ${resCotan.stats.flippedTriangles}`,
)
for (let i = 0; i < resCotan.uv.length; i++) {
  if (!Number.isFinite(resCotan.uv[i])) fail(`cotan uv[${i}] is not finite`)
}
assert(
  resCotan.stats.areaDistortion < resUniform.stats.areaDistortion,
  `cotan areaDistortion ${resCotan.stats.areaDistortion} should be < uniform ${resUniform.stats.areaDistortion}`,
)
console.log(`PASS: cotan weights flip-free and lower areaDistortion (${resCotan.stats.areaDistortion.toFixed(4)} < ${resUniform.stats.areaDistortion.toFixed(4)})`)

// ---------------------------------------------------------------------------
// 3. Closed mesh must be rejected.
// ---------------------------------------------------------------------------
{
  // Known core bug worked around here: weldMesh keys coordinates with
  // toFixed(6), and tiny negative values (e.g. -1.2e-16 at the bottom pole of
  // makeSphere) stringify as "-0.000000" != "0.000000", so the pole fails to
  // weld and the "closed" sphere keeps a boundary crack. Snap near-zero
  // coordinates and re-weld to obtain a genuinely closed sphere.
  const raw = makeSphere(24, 16)
  for (let i = 0; i < raw.positions.length; i++) {
    if (Math.abs(raw.positions[i]) < 1e-9) raw.positions[i] = 0
  }
  const sphere = weldMesh(raw)
  const sAdj = buildAdjacency(sphere)
  assert(sAdj.boundaryLoops.length === 0, 'fixture sanity: snapped sphere must be closed')
  const sW = buildCotanWeights(sphere, sAdj)
  const res = tutteParameterize(sphere, sAdj, sW, 'uniform')
  assert(!res.ok, 'closed sphere must return ok===false')
  if (!res.ok) assert(res.error.length > 0, 'error message must be non-empty')
  console.log('PASS: closed sphere rejected with error')
}

// ---------------------------------------------------------------------------
// 3b. Hand-built closed tetrahedron must also be rejected.
// ---------------------------------------------------------------------------
{
  const tet: MeshData = {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]),
    cells: new Uint32Array([0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2]),
  }
  const tAdj = buildAdjacency(tet)
  assert(tAdj.boundaryLoops.length === 0, 'fixture sanity: tetrahedron must be closed')
  const tW = buildCotanWeights(tet, tAdj)
  const res = tutteParameterize(tet, tAdj, tW, 'uniform')
  assert(!res.ok, 'closed tetrahedron must return ok===false')
  console.log('PASS: closed tetrahedron rejected with error')
}

// ---------------------------------------------------------------------------
// 4. Non-manifold mesh must be rejected. Three triangles share edge (0,1).
// ---------------------------------------------------------------------------
{
  const nm: MeshData = {
    positions: new Float32Array([
      0, 0, 0, // 0
      1, 0, 0, // 1
      0.5, 1, 0, // 2
      0.5, -1, 0, // 3
      0.5, 0, 1, // 4
    ]),
    cells: new Uint32Array([0, 1, 2, 1, 0, 3, 0, 1, 4]),
  }
  const nmAdj = buildAdjacency(nm)
  assert(nmAdj.nonManifoldEdges > 0, 'fixture should actually be non-manifold')
  const nmW = buildCotanWeights(nm, nmAdj)
  const res = tutteParameterize(nm, nmAdj, nmW, 'uniform')
  assert(!res.ok, 'non-manifold mesh must return ok===false')
  console.log('PASS: non-manifold mesh rejected with error')
}

console.log('All tutte tests passed.')
