/** OBJ parse / export — a direct TypeScript rewrite of the course project's util.py. */
import type { MeshData } from './types.ts'

export function parseOBJ(text: string): MeshData {
  const positions: number[] = []
  const cells: number[] = []
  const lines = text.split('\n')
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li]
    if (line.length < 2) continue
    const c0 = line.charCodeAt(0)
    if (c0 === 118 /* v */ && line.charCodeAt(1) === 32) {
      const parts = line.trim().split(/\s+/)
      positions.push(+parts[1], +parts[2], +parts[3])
    } else if (c0 === 102 /* f */ && line.charCodeAt(1) === 32) {
      const parts = line.trim().split(/\s+/)
      const nVertsInLine = positions.length / 3
      const idx: number[] = []
      for (let p = 1; p < parts.length; p++) {
        const tok = parts[p]
        const slash = tok.indexOf('/')
        let vi = parseInt(slash >= 0 ? tok.slice(0, slash) : tok, 10)
        if (isNaN(vi)) continue
        // OBJ is 1-based; negative indices are relative to the current count
        vi = vi > 0 ? vi - 1 : nVertsInLine + vi
        idx.push(vi)
      }
      // fan-triangulate polygons
      for (let k = 1; k + 1 < idx.length; k++) cells.push(idx[0], idx[k], idx[k + 1])
    }
  }
  return { positions: Float32Array.from(positions), cells: Uint32Array.from(cells) }
}

export function exportOBJ(mesh: MeshData, comment = 'exported by MeshForge'): string {
  const { positions, cells } = mesh
  const out: string[] = [`# ${comment}`]
  for (let i = 0; i < positions.length; i += 3) {
    out.push(`v ${positions[i]} ${positions[i + 1]} ${positions[i + 2]}`)
  }
  for (let f = 0; f < cells.length; f += 3) {
    out.push(`f ${cells[f] + 1} ${cells[f + 1] + 1} ${cells[f + 2] + 1}`)
  }
  return out.join('\n')
}

/** Procedural test meshes so the demo works with zero asset downloads. */
export function makeSphere(subdivU = 96, subdivV = 64, radius = 1, noise = 0): MeshData {
  const positions: number[] = []
  const cells: number[] = []
  for (let iv = 0; iv <= subdivV; iv++) {
    const theta = (iv / subdivV) * Math.PI
    for (let iu = 0; iu < subdivU; iu++) {
      const phi = (iu / subdivU) * 2 * Math.PI
      positions.push(
        radius * Math.sin(theta) * Math.cos(phi),
        radius * Math.cos(theta),
        radius * Math.sin(theta) * Math.sin(phi),
      )
    }
  }
  const at = (iu: number, iv: number) => iv * subdivU + (iu % subdivU)
  for (let iv = 0; iv < subdivV; iv++) {
    for (let iu = 0; iu < subdivU; iu++) {
      const a = at(iu, iv), b = at(iu + 1, iv), c = at(iu + 1, iv + 1), d = at(iu, iv + 1)
      if (iv > 0) cells.push(a, c, b)
      if (iv < subdivV - 1) cells.push(a, d, c)
    }
  }
  const welded = weldMesh({ positions: Float32Array.from(positions), cells: Uint32Array.from(cells) })
  // apply noise after welding so pole vertices stay welded
  if (noise > 0) {
    const p = welded.positions
    for (let i = 0; i < p.length; i += 3) {
      const len = Math.hypot(p[i], p[i + 1], p[i + 2]) || 1
      const d = 1 + (noise / radius) * (Math.random() * 2 - 1)
      p[i] = (p[i] / len) * len * d
      p[i + 1] = (p[i + 1] / len) * len * d
      p[i + 2] = (p[i + 2] / len) * len * d
    }
  }
  return welded
}

/** Open hemisphere with a boundary — handy for demonstrating Tutte parameterization. */
export function makeHemisphere(subdivU = 80, subdivV = 40): MeshData {
  const positions: number[] = []
  const cells: number[] = []
  for (let iv = 0; iv <= subdivV; iv++) {
    const theta = (iv / subdivV) * (Math.PI / 2)
    for (let iu = 0; iu < subdivU; iu++) {
      const phi = (iu / subdivU) * 2 * Math.PI
      positions.push(
        Math.sin(theta) * Math.cos(phi),
        Math.cos(theta),
        Math.sin(theta) * Math.sin(phi),
      )
    }
  }
  const at = (iu: number, iv: number) => iv * subdivU + (iu % subdivU)
  for (let iv = 0; iv < subdivV; iv++) {
    for (let iu = 0; iu < subdivU; iu++) {
      const a = at(iu, iv), b = at(iu + 1, iv), c = at(iu + 1, iv + 1), d = at(iu, iv + 1)
      if (iv > 0) cells.push(a, c, b)
      cells.push(a, d, c)
    }
  }
  // top row (iv=0) degenerates to the pole: weld duplicates
  return weldMesh({ positions: Float32Array.from(positions), cells: Uint32Array.from(cells) })
}

/** Weld exactly-coincident vertices (poles of the UV sphere) and drop degenerate faces. */
export function weldMesh(mesh: MeshData): MeshData {
  const { positions, cells } = mesh
  const nV = positions.length / 3
  const map = new Map<string, number>()
  const remap = new Int32Array(nV)
  const outPos: number[] = []
  for (let i = 0; i < nV; i++) {
    const key = `${positions[3 * i].toFixed(6)},${positions[3 * i + 1].toFixed(6)},${positions[3 * i + 2].toFixed(6)}`
    let idx = map.get(key)
    if (idx === undefined) {
      idx = outPos.length / 3
      map.set(key, idx)
      outPos.push(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2])
    }
    remap[i] = idx
  }
  const outCells: number[] = []
  for (let f = 0; f < cells.length; f += 3) {
    const a = remap[cells[f]], b = remap[cells[f + 1]], c = remap[cells[f + 2]]
    if (a !== b && b !== c && a !== c) outCells.push(a, b, c)
  }
  return { positions: Float32Array.from(outPos), cells: Uint32Array.from(outCells) }
}

/** Center at origin and scale to unit-ish size for consistent camera framing. */
export function normalizeMesh(mesh: MeshData): MeshData {
  const p = mesh.positions
  let minX = Infinity, minY = Infinity, minZ = Infinity
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity
  for (let i = 0; i < p.length; i += 3) {
    minX = Math.min(minX, p[i]); maxX = Math.max(maxX, p[i])
    minY = Math.min(minY, p[i + 1]); maxY = Math.max(maxY, p[i + 1])
    minZ = Math.min(minZ, p[i + 2]); maxZ = Math.max(maxZ, p[i + 2])
  }
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2
  const scale = 2 / Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-30)
  const out = new Float32Array(p.length)
  for (let i = 0; i < p.length; i += 3) {
    out[i] = (p[i] - cx) * scale
    out[i + 1] = (p[i + 1] - cy) * scale
    out[i + 2] = (p[i + 2] - cz) * scale
  }
  return { positions: out, cells: mesh.cells }
}
