/**
 * Hand-written tool-use loop — no LangChain, no SDK. Two interchangeable
 * backends: Anthropic Messages API (BYOK, browser-direct via the official
 * CORS header) and any OpenAI-compatible endpoint (Qwen/GLM/etc. — so the
 * demo works for reviewers without a Claude key).
 */
import { TOOL_DEFS, executeTool, AGENT_SYSTEM_PROMPT } from './tools.ts'
import type { ToolHost } from './tools.ts'

export type Provider = 'anthropic' | 'openai'

export interface AgentConfig {
  provider: Provider
  apiKey: string
  model: string
  baseURL: string
}

export type AgentEvent =
  | { type: 'assistant_text'; text: string }
  | { type: 'tool_call'; name: string; input: Record<string, unknown> }
  | { type: 'tool_result'; name: string; data: Record<string, unknown>; imageBase64?: string; isError?: boolean }
  | { type: 'error'; message: string }
  | { type: 'done'; turns: number }

const MAX_TURNS = 20

export class AgentSession {
  private anthropicMessages: unknown[] = []
  private openaiMessages: unknown[] = []
  private aborted = false

  abort(): void {
    this.aborted = true
  }

  async run(
    cfg: AgentConfig,
    userText: string,
    host: ToolHost,
    onEvent: (e: AgentEvent) => void,
  ): Promise<void> {
    this.aborted = false
    try {
      if (cfg.provider === 'anthropic') await this.runAnthropic(cfg, userText, host, onEvent)
      else await this.runOpenAI(cfg, userText, host, onEvent)
    } catch (err) {
      onEvent({ type: 'error', message: String(err instanceof Error ? err.message : err) })
    }
  }

  // ---------------------------------------------------------------- anthropic

  private async runAnthropic(
    cfg: AgentConfig,
    userText: string,
    host: ToolHost,
    onEvent: (e: AgentEvent) => void,
  ): Promise<void> {
    const tools = TOOL_DEFS.map(t => ({
      name: t.name,
      description: t.description,
      input_schema: t.schema,
    }))
    this.anthropicMessages.push({ role: 'user', content: userText })

    for (let turn = 0; turn < MAX_TURNS; turn++) {
      if (this.aborted) break
      const resp = await fetch(`${cfg.baseURL || 'https://api.anthropic.com'}/v1/messages`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'x-api-key': cfg.apiKey,
          'anthropic-version': '2023-06-01',
          'anthropic-dangerous-direct-browser-access': 'true',
        },
        body: JSON.stringify({
          model: cfg.model,
          max_tokens: 4096,
          system: AGENT_SYSTEM_PROMPT,
          messages: this.anthropicMessages,
          tools,
        }),
      })
      if (!resp.ok) {
        const body = await resp.text()
        throw new Error(`Anthropic API ${resp.status}: ${body.slice(0, 400)}`)
      }
      const msg = (await resp.json()) as {
        content: Array<{ type: string; text?: string; id?: string; name?: string; input?: Record<string, unknown> }>
        stop_reason: string
      }
      this.anthropicMessages.push({ role: 'assistant', content: msg.content })

      for (const block of msg.content) {
        if (block.type === 'text' && block.text) onEvent({ type: 'assistant_text', text: block.text })
      }
      if (msg.stop_reason !== 'tool_use') {
        onEvent({ type: 'done', turns: turn + 1 })
        return
      }

      // execute every tool_use block; all results go back in ONE user message
      const results: unknown[] = []
      for (const block of msg.content) {
        if (block.type !== 'tool_use' || !block.name || !block.id) continue
        onEvent({ type: 'tool_call', name: block.name, input: block.input ?? {} })
        const payload = executeTool(host, block.name, block.input ?? {})
        onEvent({
          type: 'tool_result', name: block.name, data: payload.data,
          imageBase64: payload.imageBase64, isError: payload.isError,
        })
        const content: unknown[] = [{ type: 'text', text: JSON.stringify(payload.data) }]
        if (payload.imageBase64) {
          content.push({
            type: 'image',
            source: { type: 'base64', media_type: 'image/png', data: payload.imageBase64 },
          })
        }
        results.push({
          type: 'tool_result',
          tool_use_id: block.id,
          content,
          ...(payload.isError ? { is_error: true } : {}),
        })
      }
      this.anthropicMessages.push({ role: 'user', content: results })
    }
    onEvent({ type: 'done', turns: MAX_TURNS })
  }

  // ------------------------------------------------------- openai-compatible

  private async runOpenAI(
    cfg: AgentConfig,
    userText: string,
    host: ToolHost,
    onEvent: (e: AgentEvent) => void,
  ): Promise<void> {
    const tools = TOOL_DEFS.map(t => ({
      type: 'function',
      function: { name: t.name, description: t.description, parameters: t.schema },
    }))
    if (this.openaiMessages.length === 0) {
      this.openaiMessages.push({ role: 'system', content: AGENT_SYSTEM_PROMPT })
    }
    this.openaiMessages.push({ role: 'user', content: userText })

    for (let turn = 0; turn < MAX_TURNS; turn++) {
      if (this.aborted) break
      const resp = await fetch(`${cfg.baseURL.replace(/\/$/, '')}/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          authorization: `Bearer ${cfg.apiKey}`,
        },
        body: JSON.stringify({ model: cfg.model, messages: this.openaiMessages, tools }),
      })
      if (!resp.ok) {
        const body = await resp.text()
        throw new Error(`API ${resp.status}: ${body.slice(0, 400)}`)
      }
      const data = (await resp.json()) as {
        choices: Array<{
          message: {
            content: string | null
            tool_calls?: Array<{ id: string; function: { name: string; arguments: string } }>
          }
          finish_reason: string
        }>
      }
      const choice = data.choices[0]
      this.openaiMessages.push(choice.message)
      if (choice.message.content) onEvent({ type: 'assistant_text', text: choice.message.content })

      const calls = choice.message.tool_calls
      if (!calls || calls.length === 0) {
        onEvent({ type: 'done', turns: turn + 1 })
        return
      }
      const pendingImages: string[] = []
      for (const call of calls) {
        let input: Record<string, unknown> = {}
        try {
          input = JSON.parse(call.function.arguments || '{}')
        } catch {
          /* malformed args -> empty input; the tool will report the problem */
        }
        onEvent({ type: 'tool_call', name: call.function.name, input })
        const payload = executeTool(host, call.function.name, input)
        onEvent({
          type: 'tool_result', name: call.function.name, data: payload.data,
          imageBase64: payload.imageBase64, isError: payload.isError,
        })
        this.openaiMessages.push({
          role: 'tool',
          tool_call_id: call.id,
          content: JSON.stringify(payload.data) +
            (payload.imageBase64 ? ' (screenshot attached in the next user message)' : ''),
        })
        if (payload.imageBase64) pendingImages.push(payload.imageBase64)
      }
      // OpenAI-style tool messages are text-only; vision input rides a user message
      for (const img of pendingImages) {
        this.openaiMessages.push({
          role: 'user',
          content: [
            { type: 'text', text: '(render_screenshot output)' },
            { type: 'image_url', image_url: { url: `data:image/png;base64,${img}` } },
          ],
        })
      }
    }
    onEvent({ type: 'done', turns: MAX_TURNS })
  }
}

export const DEFAULT_CONFIGS: Record<Provider, Omit<AgentConfig, 'apiKey'>> = {
  anthropic: { provider: 'anthropic', model: 'claude-opus-5', baseURL: 'https://api.anthropic.com' },
  openai: {
    provider: 'openai',
    model: 'qwen3-vl-plus',
    baseURL: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
  },
}
