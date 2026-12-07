import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import { useStudio } from './App'
import type { LogLine } from './types'

type Bots = { script: boolean; script_doc: string; macros: string[] }

/** One place to start this game's bots: its own bot script (e.g. a puzzle solver) or any saved macro, once or on repeat. */
export default function BotView() {
  const { game, vm, notify } = useStudio()
  const [bots, setBots] = useState<Bots | null>(null)
  const [repeat, setRepeat] = useState(Number(localStorage.getItem(`repeat:${game}`) ?? 1))
  const [pause, setPause] = useState(Number(localStorage.getItem(`pause:${game}`) ?? 5))
  const [running, setRunning] = useState(false)
  const [what, setWhat] = useState('')
  const [log, setLog] = useState<LogLine[]>([])
  const since = useRef(0)
  const logRef = useRef<HTMLDivElement>(null)

  useEffect(() => { api.bots(game).then(setBots).catch(err => notify(err.message, true)) }, [game])
  useEffect(() => { localStorage.setItem(`repeat:${game}`, String(repeat)); localStorage.setItem(`pause:${game}`, String(pause)) }, [game, repeat, pause])
  useEffect(() => {
    let alive = true
    const tick = async () => {
      try {
        const s = await api.status(since.current)
        if (!alive) return
        setRunning(s.running); setWhat(s.macro)
        if (s.log.length) { since.current = s.log[s.log.length - 1].n; setLog(l => [...l, ...s.log].slice(-500)) }
      } catch { /* backend restarting */ }
    }
    tick()
    const t = window.setInterval(tick, 500)
    return () => { alive = false; window.clearInterval(t) }
  }, [])
  useEffect(() => { logRef.current?.scrollTo(0, logRef.current.scrollHeight) }, [log])

  const start = async (fn: () => Promise<unknown>) => {
    try { setLog([]); await fn(); setRunning(true) } catch (err) { notify((err as Error).message, true) }
  }
  const opts = { vm, repeat, pause }

  return (
    <div className="bot-view">
      <div className="bot-controls">
        <label className="inline" title="0 = keep running until you press Stop">Runs
          <input type="number" min={0} value={repeat} onChange={e => setRepeat(Math.max(0, Number(e.target.value)))} style={{ width: 64 }} />
        </label>
        <span className="muted">{repeat === 0 ? 'until stopped (unattended)' : repeat === 1 ? 'once' : `${repeat} times`}</span>
        <label className="inline" title="Seconds to wait between runs">Pause (s)
          <input type="number" min={0} step={0.5} value={pause} onChange={e => setPause(Math.max(0, Number(e.target.value)))} style={{ width: 64 }} />
        </label>
        <div className="spacer" />
        {running && <span className="pulse">● running {what}</span>}
        <button className="danger" disabled={!running} onClick={() => api.stop()}>■ Stop</button>
      </div>

      {!bots ? <div className="empty">Loading…</div> : (
        <div className="bot-list">
          {bots.script && (
            <div className="bot-card">
              <div><b>▶ {game} bot</b><div className="muted">{bots.script_doc || 'automation.py in this game folder'}</div></div>
              <button className="primary" disabled={running} onClick={() => start(() => api.runBot(game, opts))}>Run bot</button>
            </div>
          )}
          {bots.macros.map(m => (
            <div className="bot-card" key={m}>
              <div><b>🔁 {m}</b><div className="muted">Macro</div></div>
              <button className="primary" disabled={running} onClick={() => start(() => api.run(game, { macro: m, ...opts }))}>Run</button>
            </div>
          ))}
          {!bots.script && !bots.macros.length && (
            <div className="empty">No bots for {game} yet. Build a macro in the Macros tab, or add automation.py with main(vm_index) to the game folder.</div>
          )}
        </div>
      )}

      <div className="log-panel">
        <div className="log-head"><b>Run log</b><div className="spacer" /><button className="link" onClick={() => setLog([])}>clear</button></div>
        <div className="log" ref={logRef}>
          {log.map(l => <div key={l.n} className={l.msg.includes('✗') || l.msg.startsWith('Error') ? 'err' : ''}><span className="muted">{l.t}</span> {l.msg}</div>)}
        </div>
      </div>
    </div>
  )
}
