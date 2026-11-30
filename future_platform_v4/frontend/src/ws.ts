// WebSocket client: auto-reconnect after 1.5 s, queues messages while offline.
export type Handler = (msg: any) => void

export class Socket {
  private ws: WebSocket | null = null
  private queue: string[] = []
  private handlers = new Set<Handler>()
  private statusHandlers = new Set<(online: boolean) => void>()
  private closedByUser = false
  online = false

  constructor(private path: string) {
    this.connect()
  }

  private url(): string {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    return `${proto}://${location.host}${this.path}`
  }

  private connect() {
    const ws = new WebSocket(this.url())
    this.ws = ws
    ws.onopen = () => {
      this.setOnline(true)
      const q = this.queue
      this.queue = []
      for (const m of q) ws.send(m)
    }
    ws.onmessage = (ev) => {
      let msg: any
      try {
        msg = JSON.parse(ev.data)
      } catch {
        return
      }
      this.handlers.forEach((h) => h(msg))
    }
    ws.onclose = () => {
      this.setOnline(false)
      if (!this.closedByUser) setTimeout(() => this.connect(), 1500)
    }
    ws.onerror = () => {
      try {
        ws.close()
      } catch {
        /* ignore */
      }
    }
  }

  private setOnline(v: boolean) {
    this.online = v
    this.statusHandlers.forEach((h) => h(v))
  }

  send(msg: any) {
    const s = JSON.stringify(msg)
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(s)
    else this.queue.push(s)
  }

  onMessage(h: Handler) {
    this.handlers.add(h)
    return () => {
      this.handlers.delete(h)
    }
  }

  onStatus(h: (online: boolean) => void) {
    this.statusHandlers.add(h)
    return () => {
      this.statusHandlers.delete(h)
    }
  }

  close() {
    this.closedByUser = true
    this.ws?.close()
  }
}
