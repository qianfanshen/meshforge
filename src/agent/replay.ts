/**
 * Trajectory record & replay: every live agent session is recorded; a bundled
 * pre-recorded trajectory lets reviewers watch a full agent session without
 * any API key. Replayed sessions are clearly labeled as recordings in the UI.
 */
import type { AgentEvent } from './loop.ts'

export interface RecordedEvent {
  /** ms offset from session start */
  at: number
  kind: 'user' | 'event'
  text?: string
  event?: AgentEvent
}

export interface Trajectory {
  title: string
  note: string
  provider: string
  model: string
  events: RecordedEvent[]
}

export class Recorder {
  private events: RecordedEvent[] = []
  private t0 = 0

  start(): void {
    this.events = []
    this.t0 = performance.now()
  }

  user(text: string): void {
    this.events.push({ at: Math.round(performance.now() - this.t0), kind: 'user', text })
  }

  event(e: AgentEvent): void {
    this.events.push({ at: Math.round(performance.now() - this.t0), kind: 'event', event: e })
  }

  export(provider: string, model: string, title: string): Trajectory {
    return { title, note: 'recorded MeshForge agent session', provider, model, events: this.events }
  }

  get isEmpty(): boolean {
    return this.events.length === 0
  }
}

export class Replayer {
  private timer: ReturnType<typeof setTimeout> | null = null
  private stopped = false

  stop(): void {
    this.stopped = true
    if (this.timer !== null) clearTimeout(this.timer)
    this.timer = null
  }

  /** Plays events with compressed pacing (caps long gaps so replays stay watchable). */
  play(
    traj: Trajectory,
    emit: (ev: RecordedEvent) => void,
    onDone: () => void,
    maxGapMs = 1600,
  ): void {
    this.stopped = false
    const events = traj.events
    let i = 0
    const step = () => {
      if (this.stopped || i >= events.length) {
        onDone()
        return
      }
      emit(events[i])
      const cur = events[i].at
      i++
      const gap = i < events.length ? Math.min(Math.max(events[i].at - cur, 200), maxGapMs) : 0
      this.timer = setTimeout(step, gap)
    }
    step()
  }
}
