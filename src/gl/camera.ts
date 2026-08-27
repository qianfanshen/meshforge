/** Orbit camera: yaw/pitch around a target, wheel dolly, right/middle-drag pan. */
import { perspective, lookAt, multiply, invert, transformPoint } from './mat4.ts'
import type { Mat4, Vec3 } from './mat4.ts'

export class OrbitCamera {
  yaw = Math.PI / 4
  pitch = Math.PI / 8
  distance = 3.2
  target: Vec3 = [0, 0, 0]
  fovY = (45 * Math.PI) / 180
  near = 0.01
  far = 100

  eye(): Vec3 {
    const cp = Math.cos(this.pitch)
    return [
      this.target[0] + this.distance * cp * Math.sin(this.yaw),
      this.target[1] + this.distance * Math.sin(this.pitch),
      this.target[2] + this.distance * cp * Math.cos(this.yaw),
    ]
  }

  view(): Mat4 {
    return lookAt(this.eye(), this.target, [0, 1, 0])
  }

  proj(aspect: number): Mat4 {
    return perspective(this.fovY, aspect, this.near, this.far)
  }

  viewProj(aspect: number): Mat4 {
    return multiply(this.proj(aspect), this.view())
  }

  rotate(dx: number, dy: number): void {
    this.yaw -= dx * 0.008
    this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * 0.008))
  }

  pan(dx: number, dy: number, viewportH: number): void {
    const scale = (2 * this.distance * Math.tan(this.fovY / 2)) / viewportH
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw)
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch)
    // camera right = (cos yaw, 0, -sin yaw); camera up ≈ (-sy*sp, cp, -cy*sp)
    this.target[0] += (-dx * cy) * scale + (-dy * -sy * sp) * scale
    this.target[1] += dy * cp * scale
    this.target[2] += (dx * sy) * scale + (-dy * -cy * sp) * scale
  }

  dolly(delta: number): void {
    this.distance = Math.max(0.05, Math.min(50, this.distance * Math.exp(delta * 0.001)))
  }

  /** Unproject screen px (canvas-relative, y down) to a world ray. */
  ray(px: number, py: number, width: number, height: number): { origin: Vec3; dir: Vec3 } {
    const vp = this.viewProj(width / height)
    const inv = invert(vp)
    const origin = this.eye()
    if (!inv) return { origin, dir: [0, 0, -1] }
    const ndcX = (px / width) * 2 - 1
    const ndcY = 1 - (py / height) * 2
    const far = transformPoint(inv, [ndcX, ndcY, 1])
    let dx = far[0] - origin[0], dy = far[1] - origin[1], dz = far[2] - origin[2]
    const len = Math.hypot(dx, dy, dz) || 1
    return { origin, dir: [dx / len, dy / len, dz / len] }
  }

  /**
   * Intersect a screen ray with the camera-parallel plane through `anchor` —
   * the standard drag-handle constraint (plan: 平面约束拖拽).
   */
  dragPoint(px: number, py: number, width: number, height: number, anchor: Vec3): Vec3 {
    const { origin, dir } = this.ray(px, py, width, height)
    const eye = this.eye()
    let nx = eye[0] - this.target[0], ny = eye[1] - this.target[1], nz = eye[2] - this.target[2]
    const nl = Math.hypot(nx, ny, nz) || 1
    nx /= nl; ny /= nl; nz /= nl
    const denom = dir[0] * nx + dir[1] * ny + dir[2] * nz
    if (Math.abs(denom) < 1e-9) return anchor
    const t =
      ((anchor[0] - origin[0]) * nx + (anchor[1] - origin[1]) * ny + (anchor[2] - origin[2]) * nz) / denom
    return [origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t]
  }
}
