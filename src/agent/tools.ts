/**
 * Agent tool layer: every tool is a strict-schema wrapper around a
 * deterministic geometry algorithm (never codegen), every tool_result carries
 * quantitative metrics, and selections are passed as *names* (first-class
 * citizens) rather than raw vertex arrays.
 */

export interface ToolResultPayload {
  /** JSON-serializable metrics returned to the model */
  data: Record<string, unknown>
  /** optional base64 PNG (without data: prefix) for vision feedback */
  imageBase64?: string
  isError?: boolean
}

/** Implemented by the app shell (main.ts); tools never touch app internals directly. */
export interface ToolHost {
  getStats(): Record<string, unknown>
  selectVertices(input: Record<string, unknown>): Record<string, unknown>
  smooth(input: Record<string, unknown>): Record<string, unknown>
  simplify(input: Record<string, unknown>): Record<string, unknown>
  parameterize(input: Record<string, unknown>): Record<string, unknown>
  arapDeform(input: Record<string, unknown>): Record<string, unknown>
  screenshot(view: string): string
  undo(): Record<string, unknown>
  reset(): Record<string, unknown>
}

export interface ToolDef {
  name: string
  description: string
  schema: Record<string, unknown>
}

export const TOOL_DEFS: ToolDef[] = [
  {
    name: 'get_mesh_stats',
    description:
      'Inspect the current mesh: vertex/face counts, boundary loops, non-manifold edges, surface area, volume, bounding box, existing named selections, undo depth. Call this first to understand the state.',
    schema: { type: 'object', properties: {}, additionalProperties: false },
  },
  {
    name: 'select_vertices',
    description:
      'Create a named vertex selection (selections are referenced by name in other tools). Modes: "sphere" = vertices within radius of a center point (mesh is normalized to a ~[-1,1] box); "axis_band" = vertices whose coordinate along an axis is above/below a threshold (e.g. top of the model); "boundary" = all boundary vertices; "all" = every vertex.',
    schema: {
      type: 'object',
      properties: {
        mode: { type: 'string', enum: ['sphere', 'axis_band', 'boundary', 'all'] },
        center: { type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3, description: 'sphere mode: center xyz' },
        radius: { type: 'number', description: 'sphere mode: radius (0.05–2 typical)' },
        axis: { type: 'string', enum: ['x', 'y', 'z'], description: 'axis_band mode' },
        min: { type: 'number', description: 'axis_band: keep vertices with coord >= min (optional)' },
        max: { type: 'number', description: 'axis_band: keep vertices with coord <= max (optional)' },
        name: { type: 'string', description: 'optional name; auto-generated if omitted' },
      },
      required: ['mode'],
      additionalProperties: false,
    },
  },
  {
    name: 'laplacian_smooth',
    description:
      'Cotangent Laplacian smoothing. method "explicit" (normalized flow, lambda 0.1–1, needs more iterations) or "implicit" (backward Euler, unconditionally stable, lambda 1–50, few iterations). Optional selection name restricts smoothing to that region (rest of the mesh is fixed). Returns Dirichlet energy before/after and volume change — use these to judge the result before taking a screenshot.',
    schema: {
      type: 'object',
      properties: {
        method: { type: 'string', enum: ['explicit', 'implicit'] },
        lambda: { type: 'number' },
        iterations: { type: 'integer', minimum: 1, maximum: 200 },
        selection: { type: 'string', description: 'optional named selection' },
      },
      required: ['method', 'lambda', 'iterations'],
      additionalProperties: false,
    },
  },
  {
    name: 'simplify',
    description:
      'Garland-Heckbert QEM mesh simplification (binary heap + lazy invalidation) down to a target face count. Returns achieved face count and timing.',
    schema: {
      type: 'object',
      properties: {
        target_faces: { type: 'integer', minimum: 10 },
      },
      required: ['target_faces'],
      additionalProperties: false,
    },
  },
  {
    name: 'tutte_parameterize',
    description:
      'Tutte/harmonic disk parameterization: the largest boundary loop is mapped to a circle (arc-length spacing), interior solved with uniform or clamped-cotangent weights. Fails on closed or non-manifold meshes. Returns flipped-triangle count (0 = valid embedding) and area distortion; the UV checkerboard becomes visible on the model afterwards.',
    schema: {
      type: 'object',
      properties: {
        weighting: { type: 'string', enum: ['uniform', 'cotan'] },
      },
      required: ['weighting'],
      additionalProperties: false,
    },
  },
  {
    name: 'arap_deform',
    description:
      'As-Rigid-As-Possible deformation (Sorkine & Alexa 2007, local-global iterations). handle_selection is translated by the given vector; anchor_selection stays fixed; everything else deforms rigidly. Returns ARAP energy and max displacement.',
    schema: {
      type: 'object',
      properties: {
        handle_selection: { type: 'string' },
        anchor_selection: { type: 'string' },
        translation: { type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3 },
        iterations: { type: 'integer', minimum: 1, maximum: 50 },
      },
      required: ['handle_selection', 'anchor_selection', 'translation', 'iterations'],
      additionalProperties: false,
    },
  },
  {
    name: 'render_screenshot',
    description:
      'Capture the WebGL viewport as an image for visual verification. Prefer numeric metrics from other tools; screenshot when geometry quality needs visual judgement. view: front/side/top/current.',
    schema: {
      type: 'object',
      properties: {
        view: { type: 'string', enum: ['front', 'side', 'top', 'current'] },
      },
      required: [],
      additionalProperties: false,
    },
  },
  {
    name: 'undo',
    description: 'Undo the last geometry operation. Safe to use when an operation made things worse.',
    schema: { type: 'object', properties: {}, additionalProperties: false },
  },
  {
    name: 'reset',
    description: 'Reset the mesh to the originally loaded model, clearing selections and UVs.',
    schema: { type: 'object', properties: {}, additionalProperties: false },
  },
]

export function executeTool(host: ToolHost, name: string, input: Record<string, unknown>): ToolResultPayload {
  try {
    switch (name) {
      case 'get_mesh_stats':
        return { data: host.getStats() }
      case 'select_vertices':
        return { data: host.selectVertices(input) }
      case 'laplacian_smooth':
        return { data: host.smooth(input) }
      case 'simplify':
        return { data: host.simplify(input) }
      case 'tutte_parameterize':
        return { data: host.parameterize(input) }
      case 'arap_deform':
        return { data: host.arapDeform(input) }
      case 'render_screenshot': {
        const dataURL = host.screenshot((input.view as string) ?? 'current')
        return {
          data: { captured: true, view: input.view ?? 'current' },
          imageBase64: dataURL.replace(/^data:image\/png;base64,/, ''),
        }
      }
      case 'undo':
        return { data: host.undo() }
      case 'reset':
        return { data: host.reset() }
      default:
        return { data: { error: `unknown tool: ${name}` }, isError: true }
    }
  } catch (err) {
    return { data: { error: String(err instanceof Error ? err.message : err) }, isError: true }
  }
}

export const AGENT_SYSTEM_PROMPT = `You are the geometry copilot inside MeshForge, a browser-native mesh processing engine (hand-written WebGL2 + TypeScript geometry kernel). You operate the mesh exclusively through the provided deterministic tools — ARAP deformation, cotangent Laplacian smoothing, QEM simplification, Tutte parameterization, named vertex selections.

Working rules:
1. Start with get_mesh_stats when you have not seen the mesh yet.
2. Every tool returns quantitative metrics (Dirichlet energy, flipped triangles, ARAP energy, volume change). Read the numbers FIRST and iterate parameters based on them; call render_screenshot only when visual judgement is genuinely needed (overall shape quality, artifacts).
3. Selections are named objects — create them with select_vertices and pass names to other tools. Never invent selection names you did not create.
4. If an operation makes metrics worse, undo and retry with better parameters.
5. The mesh is normalized to roughly a [-1,1] box; use that scale for radii and translations.
6. Be concise. Answer in the user's language. Report final metrics honestly.`
