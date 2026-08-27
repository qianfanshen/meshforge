/** Triangle mesh in flat typed arrays (SoA-friendly, zero object overhead). */
export interface MeshData {
  /** xyz interleaved, length 3*nV */
  positions: Float32Array
  /** CCW triangle vertex indices, length 3*nF */
  cells: Uint32Array
}

export const vertexCount = (m: MeshData): number => m.positions.length / 3
export const faceCount = (m: MeshData): number => m.cells.length / 3

export function cloneMesh(m: MeshData): MeshData {
  return { positions: m.positions.slice(), cells: m.cells.slice() }
}
