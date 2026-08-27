/**
 * Tests for src/algo/simplify.ts — Garland-Heckbert QEM simplification.
 * Run: node --experimental-strip-types test/simplify.test.ts
 */

import type { MeshData } from '../src/core/types.ts'
import { vertexCount, faceCount } from '../src/core/types.ts'
import { makeSphere, makeHemisphere } from '../src/core/obj.ts'
import { simplifyQEM } from '../src/algo/simplify.ts'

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

/** Undirected edge -> incident-face count; also reports max count & boundary edges. */
function edgeStats(mesh: MeshData): { maxFacesPerEdge: number; boundaryEdges: number } {
  const nV = vertexCount(mesh)
  const nF = faceCount(mesh)
  const use = new Map<number, number>()
  for (let f = 0; f < nF; f++) {
    for (let k = 0; k < 3; k++) {
      const u = mesh.cells[3 * f + k], v = mesh.cells[3 * f + ((k + 1) % 3)]
      const key = (u < v ? u : v) * nV + (u < v ? v : u)
      const c = use.get(key)
      use.set(key, c === undefined ? 1 : c + 1)
    }
  }
  let maxFacesPerEdge = 0
  let boundaryEdges = 0
  for (const c of use.values()) {
    if (c > maxFacesPerEdge) maxFacesPerEdge = c
    if (c === 1) boundaryEdges++
  }
  return { maxFacesPerEdge, boundaryEdges }
}

function allIndicesValid(mesh: MeshData): boolean {
  const nV = vertexCount(mesh)
  for (let i = 0; i < mesh.cells.length; i++) if (mesh.cells[i] >= nV) return false
  return true
}

function allFacesNonDegenerate(mesh: MeshData): boolean {
  for (let f = 0; f < faceCount(mesh); f++) {
    const a = mesh.cells[3 * f], b = mesh.cells[3 * f + 1], c = mesh.cells[3 * f + 2]
    if (a === b || b === c || a === c) return false
  }
  return true
}

/** max over vertices of `from` of the distance to the nearest vertex of `to` (brute force). */
function maxNearestVertexDist(from: MeshData, to: MeshData): number {
  const pf = from.positions, pt = to.positions
  const nFrom = vertexCount(from), nTo = vertexCount(to)
  let worst = 0
  for (let i = 0; i < nFrom; i++) {
    const x = pf[3 * i], y = pf[3 * i + 1], z = pf[3 * i + 2]
    let best = Infinity
    for (let j = 0; j < nTo; j++) {
      const dx = pt[3 * j] - x, dy = pt[3 * j + 1] - y, dz = pt[3 * j + 2] - z
      const d = dx * dx + dy * dy + dz * dz
      if (d < best) best = d
    }
    if (best > worst) worst = best
  }
  return Math.sqrt(worst)
}

function radiusRange(mesh: MeshData): { min: number; max: number } {
  let min = Infinity, max = 0
  const p = mesh.positions
  for (let i = 0; i < p.length; i += 3) {
    const r = Math.sqrt(p[i] * p[i] + p[i + 1] * p[i + 1] + p[i + 2] * p[i + 2])
    if (r < min) min = r
    if (r > max) max = r
  }
  return { min, max }
}

// ---------------------------------------------------------------------------
// 1. Closed sphere, heavy simplification: ~6000 faces -> 1200
// ---------------------------------------------------------------------------
const sphere = makeSphere(64, 48)
const nFIn = faceCount(sphere)
check(nFIn >= 5000, `makeSphere(64,48) is a real test case (${nFIn} faces >= 5000)`)

const inputSnapshot = sphere.positions.slice()
const heavy = simplifyQEM(sphere, 1200)
console.log(`  sphere ${nFIn} -> ${heavy.stats.outputFaces} faces in ${heavy.stats.timeMs.toFixed(1)} ms ` +
  `(collapses=${heavy.stats.collapses}, skipNM=${heavy.stats.skippedNonManifold}, skipFlip=${heavy.stats.skippedFlip})`)

check(heavy.stats.inputFaces === nFIn, 'stats.inputFaces matches the input mesh')
check(heavy.stats.outputFaces === faceCount(heavy.mesh), 'stats.outputFaces matches the returned mesh')
check(heavy.stats.outputFaces >= 600 && heavy.stats.outputFaces <= 1300,
  `heavy output face count in [600, 1300] (got ${heavy.stats.outputFaces})`)
check(heavy.stats.collapses > 0, 'at least one collapse was performed')
check(sphere.positions.every((v, i) => v === inputSnapshot[i]), 'input mesh positions are not mutated')

check(allFinite(heavy.mesh.positions), 'heavy output positions contain no NaN/Infinity')
check(allIndicesValid(heavy.mesh), 'heavy output cell indices are all < vertex count')
check(allFacesNonDegenerate(heavy.mesh), 'heavy output has no degenerate faces (repeated indices)')

const heavyEdges = edgeStats(heavy.mesh)
check(heavyEdges.maxFacesPerEdge <= 2, `heavy output is edge-manifold (max faces/edge = ${heavyEdges.maxFacesPerEdge})`)
// makeSphere(64,48) is not perfectly watertight (a few weld artifacts at the
// poles), so the right invariant is: simplification never CREATES boundary.
const sphereEdges = edgeStats(sphere)
check(heavyEdges.boundaryEdges <= sphereEdges.boundaryEdges,
  `no new boundary edges appear (${heavyEdges.boundaryEdges} <= ${sphereEdges.boundaryEdges})`)

const heavyR = radiusRange(heavy.mesh)
check(heavyR.min >= 0.8 && heavyR.max <= 1.2,
  `heavy output vertices stay in the [0.8, 1.2] shell (got [${heavyR.min.toFixed(3)}, ${heavyR.max.toFixed(3)}])`)

// ---------------------------------------------------------------------------
// 2. Light simplification (90%): geometric error stays tiny
// ---------------------------------------------------------------------------
const light = simplifyQEM(sphere, Math.floor(nFIn * 0.9))
check(light.stats.outputFaces <= Math.floor(nFIn * 0.9), 'light simplification reached its target')
check(allFinite(light.mesh.positions), 'light output positions contain no NaN/Infinity')
const lightErr = maxNearestVertexDist(light.mesh, sphere)
check(lightErr < 0.1, `light (90%) sampled Hausdorff-style error < 0.1 (got ${lightErr.toFixed(4)})`)

// ---------------------------------------------------------------------------
// 3. Open hemisphere: boundary survives, shape is preserved
// ---------------------------------------------------------------------------
const hemi = makeHemisphere(32, 16)
const hemiFIn = faceCount(hemi)
const hemiIn = edgeStats(hemi)
check(hemiIn.boundaryEdges > 0, `makeHemisphere is open (${hemiIn.boundaryEdges} boundary edges)`)

const hemiRes = simplifyQEM(hemi, Math.floor(hemiFIn / 2))
console.log(`  hemisphere ${hemiFIn} -> ${hemiRes.stats.outputFaces} faces in ${hemiRes.stats.timeMs.toFixed(1)} ms`)
check(hemiRes.stats.outputFaces < hemiFIn, 'hemisphere was actually simplified')
check(allFinite(hemiRes.mesh.positions), 'hemisphere output positions contain no NaN/Infinity')
check(allIndicesValid(hemiRes.mesh), 'hemisphere output cell indices are all < vertex count')
const hemiOut = edgeStats(hemiRes.mesh)
check(hemiOut.maxFacesPerEdge <= 2, 'hemisphere output is edge-manifold')
check(hemiOut.boundaryEdges > 0, 'hemisphere boundary loop survives simplification')
const hemiErr = maxNearestVertexDist(hemiRes.mesh, hemi)
check(hemiErr < 0.15, `hemisphere (50%) sampled error < 0.15 (got ${hemiErr.toFixed(4)}) — boundary quadrics hold the rim`)

// ---------------------------------------------------------------------------
// 4. targetFaces clamping
// ---------------------------------------------------------------------------
const tiny = simplifyQEM(makeSphere(16, 12), 0)
check(tiny.stats.outputFaces >= 4, `target 0 is clamped: output has >= 4 faces (got ${tiny.stats.outputFaces})`)
check(allFinite(tiny.mesh.positions) && allIndicesValid(tiny.mesh), 'clamped run still produces a valid mesh')

const noop = simplifyQEM(makeSphere(16, 12), 1e9)
check(noop.stats.outputFaces === noop.stats.inputFaces && noop.stats.collapses === 0,
  'target above input face count performs no collapses')

console.log('All simplify tests passed.')
