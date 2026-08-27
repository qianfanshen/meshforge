/** Chat panel UI for the agent: vanilla DOM, no framework. */
import { AgentSession, DEFAULT_CONFIGS } from './loop.ts'
import type { AgentConfig, AgentEvent, Provider } from './loop.ts'
import type { ToolHost } from './tools.ts'
import { Recorder, Replayer } from './replay.ts'
import type { Trajectory, RecordedEvent } from './replay.ts'

const LS_KEY = 'meshforge-agent-config'

interface StoredConfig {
  provider: Provider
  model: string
  baseURL: string
  apiKey: string
}

function loadConfig(): StoredConfig {
  try {
    const raw = localStorage.getItem(LS_KEY)
    if (raw) return JSON.parse(raw) as StoredConfig
  } catch { /* fresh start */ }
  return { ...DEFAULT_CONFIGS.anthropic, apiKey: '' }
}

export class AgentPanel {
  private root: HTMLElement
  private log: HTMLElement
  private input: HTMLTextAreaElement
  private sendBtn: HTMLButtonElement
  private host: ToolHost
  private session = new AgentSession()
  private recorder = new Recorder()
  private replayer = new Replayer()
  private cfg: StoredConfig
  private busy = false
  private demo: Trajectory | null = null

  constructor(root: HTMLElement, host: ToolHost, demo: Trajectory | null) {
    this.root = root
    this.host = host
    this.demo = demo
    this.cfg = loadConfig()
    root.innerHTML = `
      <div class="agent-head">
        <span class="agent-title">Agent</span>
        <span class="agent-sub">tool-use × 确定性几何算法</span>
        <button class="btn btn-ghost" data-role="settings">⚙ 配置</button>
      </div>
      <div class="agent-settings hidden" data-role="settings-panel">
        <label>Provider
          <select data-role="provider">
            <option value="anthropic">Anthropic (Claude, BYOK 直连)</option>
            <option value="openai">OpenAI 兼容 (Qwen/GLM…)</option>
          </select>
        </label>
        <label>Model <input data-role="model" spellcheck="false"></label>
        <label>Base URL <input data-role="baseurl" spellcheck="false"></label>
        <label>API Key <input data-role="key" type="password" spellcheck="false" placeholder="仅存本机 localStorage"></label>
        <p class="agent-hint">Key 只保存在你的浏览器 localStorage,请求由浏览器直连模型服务商,不经任何中转。OpenAI 兼容口默认阿里云百炼 (qwen3-vl-plus 支持截图反馈)。</p>
      </div>
      <div class="agent-log" data-role="log"></div>
      <div class="agent-composer">
        <textarea data-role="input" rows="2" placeholder="例:把模型简化到 5000 面,再把噪声抹平,别丢太多体积"></textarea>
        <div class="agent-actions">
          <button class="btn btn-primary" data-role="send">发送</button>
          <button class="btn" data-role="replay" ${demo ? '' : 'disabled'}>▶ 无 Key 回放演示</button>
          <button class="btn btn-ghost" data-role="stop">停止</button>
        </div>
      </div>`

    this.log = root.querySelector('[data-role=log]')!
    this.input = root.querySelector('[data-role=input]')!
    this.sendBtn = root.querySelector('[data-role=send]')!

    const settingsPanel = root.querySelector('[data-role=settings-panel]')!
    root.querySelector('[data-role=settings]')!.addEventListener('click', () => {
      settingsPanel.classList.toggle('hidden')
    })

    const providerSel = root.querySelector<HTMLSelectElement>('[data-role=provider]')!
    const modelInput = root.querySelector<HTMLInputElement>('[data-role=model]')!
    const baseInput = root.querySelector<HTMLInputElement>('[data-role=baseurl]')!
    const keyInput = root.querySelector<HTMLInputElement>('[data-role=key]')!
    providerSel.value = this.cfg.provider
    modelInput.value = this.cfg.model
    baseInput.value = this.cfg.baseURL
    keyInput.value = this.cfg.apiKey

    const save = () => {
      this.cfg = {
        provider: providerSel.value as Provider,
        model: modelInput.value.trim(),
        baseURL: baseInput.value.trim(),
        apiKey: keyInput.value.trim(),
      }
      try {
        localStorage.setItem(LS_KEY, JSON.stringify(this.cfg))
      } catch { /* sandboxed embeds may block storage; config still lives for the session */ }
    }
    providerSel.addEventListener('change', () => {
      const d = DEFAULT_CONFIGS[providerSel.value as Provider]
      modelInput.value = d.model
      baseInput.value = d.baseURL
      save()
    })
    for (const el of [modelInput, baseInput, keyInput]) el.addEventListener('change', save)

    this.sendBtn.addEventListener('click', () => void this.send())
    this.input.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault()
        void this.send()
      }
    })
    root.querySelector('[data-role=stop]')!.addEventListener('click', () => {
      this.session.abort()
      this.replayer.stop()
      this.setBusy(false)
    })
    root.querySelector('[data-role=replay]')!.addEventListener('click', () => this.playDemo())
  }

  private setBusy(b: boolean): void {
    this.busy = b
    this.sendBtn.disabled = b
    this.sendBtn.textContent = b ? '运行中…' : '发送'
  }

  private append(html: string, cls: string): HTMLElement {
    const div = document.createElement('div')
    div.className = `msg ${cls}`
    div.innerHTML = html
    this.log.appendChild(div)
    this.log.scrollTop = this.log.scrollHeight
    return div
  }

  private esc(s: string): string {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
  }

  private renderEvent(e: AgentEvent): void {
    switch (e.type) {
      case 'assistant_text':
        this.append(this.esc(e.text), 'assistant')
        break
      case 'tool_call':
        this.append(
          `<span class="tool-name">⚒ ${this.esc(e.name)}</span><code>${this.esc(JSON.stringify(e.input))}</code>`,
          'tool-call',
        )
        break
      case 'tool_result': {
        let html = `<code>${this.esc(JSON.stringify(e.data))}</code>`
        if (e.imageBase64) html += `<img src="data:image/png;base64,${e.imageBase64}" alt="viewport screenshot">`
        this.append(html, e.isError ? 'tool-result error' : 'tool-result')
        break
      }
      case 'error':
        this.append(`⚠ ${this.esc(e.message)}`, 'assistant error')
        break
      case 'done':
        break
    }
  }

  private async send(): Promise<void> {
    if (this.busy) return
    const text = this.input.value.trim()
    if (!text) return
    if (!this.cfg.apiKey) {
      this.append('还没配置 API Key——点右上角 ⚙ 配置,或用「无 Key 回放演示」看预录的完整 agent session。', 'assistant')
      return
    }
    this.input.value = ''
    this.append(this.esc(text), 'user')
    if (this.recorder.isEmpty) this.recorder.start()
    this.recorder.user(text)
    this.setBusy(true)
    const cfg: AgentConfig = { ...this.cfg }
    await this.session.run(cfg, text, this.host, e => {
      this.recorder.event(e)
      this.renderEvent(e)
    })
    this.setBusy(false)
  }

  private playDemo(): void {
    if (this.busy || !this.demo) return
    this.setBusy(true)
    this.log.innerHTML = ''
    this.append(
      `▶ 预录轨迹回放:「${this.esc(this.demo.title)}」— 工具调用与结果都是真实执行记录(${this.esc(this.demo.provider)} / ${this.esc(this.demo.model)}),无需 API Key。`,
      'replay-banner',
    )
    this.replayer.play(
      this.demo,
      (ev: RecordedEvent) => {
        if (ev.kind === 'user') this.append(this.esc(ev.text ?? ''), 'user')
        else if (ev.event) this.renderEvent(ev.event)
      },
      () => this.setBusy(false),
    )
  }

  /** Export the recorded session (used to produce the bundled demo trajectory). */
  exportRecording(title: string): Trajectory {
    return this.recorder.export(this.cfg.provider, this.cfg.model, title)
  }
}
