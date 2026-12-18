import { useEffect, useMemo, useRef, useState } from 'react'
import type { PointerEvent as RPE } from 'react'
import { api } from './api'
import { useStudio } from './App'
import { applyPins, interp } from './coach'
import type { CoachPlay, CoachRun, CoachStage, CoachStageInfo, Pin } from './coach'

const H = 600, W = H * 400 / 640   // the game screen is 800x1280: both panels share its width, so x lines up
const ARMY_Y = 0.74                 // army row on the game screen (fraction of height)
const PAST = 2, FUTURE = 6          // path strip: seconds shown below / above the current moment
const fmt = (t: number) => `${t.toFixed(1)} s`
const frameName = (f: number) => `t${f.toFixed(1).padStart(5, '0')}.jpg`
type Drag = { kind: 'frame' | 'move' | 't0' | 't1'; i: number; t: number; x: number; pin: Pin } | null

/** Top Lords coach: watch a run with its path, pin where the army should be, run it (live: freeze at each pin). */
export default function CoachView() {
  const { notify } = useStudio()
  const [stages, setStages] = useState<CoachStage[]>([])
  const [sel, setSel] = useState<{ d: string; s: number } | null>(() => JSON.parse(localStorage.getItem('coach:stage') ?? 'null'))
  const [info, setInfo] = useState<CoachStageInfo | null>(null)
  const [pins, setPins] = useState<Pin[]>([])
  const [hist, setHist] = useState<Pin[][]>([])
  const [runName, setRunName] = useState('')
  const [run, setRun] = useState<CoachRun | null>(null)
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(0.5)
  const [tries, setTries] = useState(1)
  const [play, setPlay] = useState<CoachPlay | null>(null)
  const [nudge, setNudge] = useState<number | null>(null)
  const [drag, setDrag] = useState<Drag>(null)
  const dirty = useRef(false)
  const wasRunning = useRef(false)

  const loadStage = (s = sel, pickNewest = false) => {
    if (!s) return
    api.coach.stage(s.d, s.s).then(i => {
      setInfo(i); setPins(i.pins); setHist([]); dirty.current = false
      if (pickNewest || !i.runs.some(r => r.name === runName)) setRunName(i.runs[0]?.name ?? '')
    }).catch(err => { setInfo(null); notify(err.message, true) })
  }
  useEffect(() => { api.coach.stages().then(setStages).catch(err => notify(err.message, true)) }, [])
  useEffect(() => { localStorage.setItem('coach:stage', JSON.stringify(sel)); loadStage(sel, true) }, [sel])
  useEffect(() => {
    setRun(null); setT(0); setPlaying(false)
    if (!runName || !sel) return
    api.coach.run(runName, sel.d, sel.s).then(r => {
      setRun(r)
      r.frames.forEach(f => { new Image().src = api.coach.fileUrl(runName, frameName(f)) })  // smooth scrubbing
    }).catch(err => notify(err.message, true))
  }, [runName])

  // pins save themselves: Brian never edits a file
  useEffect(() => {
    if (!dirty.current || !sel) return
    const h = window.setTimeout(() => api.coach.savePins(sel.d, sel.s, pins).catch(err => notify(err.message, true)), 400)
    return () => window.clearTimeout(h)
  }, [pins])
  const edit = (next: Pin[]) => { dirty.current = true; setHist(h => [...h.slice(-50), pins]); setPins(next) }
  const undo = () => { if (!hist.length) return; dirty.current = true; setPins(hist[hist.length - 1]); setHist(h => h.slice(0, -1)) }

  // live run status
  useEffect(() => {
    const tick = () => api.coach.status().then(p => {
      setPlay(p)
      if (wasRunning.current && !p.running) loadStage(sel, true)
      if (!p.state.paused) setNudge(null)
      wasRunning.current = p.running
    }).catch(() => { /* backend restarting */ })
    tick(); const h = window.setInterval(tick, 400)
    return () => window.clearInterval(h)
  }, [sel])

  // playback
  const rows = run?.rows ?? []
  const dur = Math.max(rows.length ? rows[rows.length - 1][0] : 0, 1)
  useEffect(() => {
    if (!playing) return
    let last = performance.now(), h = 0
    const step = (now: number) => {
      setT(v => { const n = v + (now - last) / 1000 * speed; if (n >= dur) { setPlaying(false); return dur } return n })
      last = now; h = requestAnimationFrame(step)
    }
    h = requestAnimationFrame(step)
    return () => cancelAnimationFrame(h)
  }, [playing, speed, dur])

  // path math (screen fractions 0-1)
  const rt = useMemo(() => rows.map(r => r[0]), [rows])
  const rdiv = useMemo(() => rows.map(r => r[3]), [rows])
  const act = useMemo(() => rows.filter(r => r[1] !== null) as [number, number, number, number, string][], [rows])
  const kx = run?.kx ?? 0.72
  const div = (tt: number) => rows.length ? interp(tt, rt, rdiv) : 0.5
  const toScreen = (gx: number, tt: number) => div(tt) + kx * gx
  const toGuide = (sx: number, tt: number) => (sx - div(tt)) / kx
  const plan = useMemo(() => applyPins(info?.keys ?? [], pins), [info, pins])
  const planX = (tt: number) => toScreen(interp(tt, plan.t, plan.x), tt)
  const playedX = (tt: number) => interp(tt, rt, rows.map(r => r[2]))
  const actualX = (tt: number): number | null => act.length ? interp(tt, act.map(r => r[0]), act.map(r => r[1])) : null
  const pinAt = (tt: number) => pins.findIndex(p => p.t0 - 0.05 <= tt && tt <= p.t1 + 0.05)

  const live = !!play?.running && play.stage === sel?.s && play.difficulty === sel?.d
  const paused = live && !!play?.state.paused
  const frame = run?.frames.filter(f => f <= t + 1e-6).pop() ?? run?.frames[0]
  const img = live
    ? (paused && play?.state.run ? api.coach.fileUrl(play.state.run, 'live.jpg', String(play.state.g)) : play?.run && play.frame ? api.coach.fileUrl(play.run, play.frame) : null)
    : runName && frame !== undefined ? api.coach.fileUrl(runName, frameName(frame)) : null

  // ---- dragging --------------------------------------------------------------------------------------------------
  const fx = (e: RPE, el: Element) => Math.min(1, Math.max(0, (e.clientX - el.getBoundingClientRect().left) / W))
  const stripT = (e: RPE, el: Element) => t + FUTURE - (e.clientY - el.getBoundingClientRect().top) / H * (PAST + FUTURE)
  const onFrameDown = (e: RPE<SVGSVGElement>) => {
    const x = fx(e, e.currentTarget)
    if (live) { if (paused) setNudge(x); return }
    if (!info) return
    e.currentTarget.setPointerCapture(e.pointerId); setPlaying(false)
    const i = pinAt(t), p = i >= 0 ? { ...pins[i], x: toGuide(x, t) } : { t0: +t.toFixed(2), t1: +(t + 0.5).toFixed(2), x: toGuide(x, t) }
    const next = i >= 0 ? pins.map((q, k) => k === i ? p : q) : [...pins, p]
    edit(next); setDrag({ kind: 'frame', i: i >= 0 ? i : next.length - 1, t, x, pin: p })
  }
  const onFrameMove = (e: RPE<SVGSVGElement>) => {
    const x = fx(e, e.currentTarget)
    if (paused && e.buttons) { setNudge(x); return }
    if (drag?.kind === 'frame') setPins(ps => ps.map((q, k) => k === drag.i ? { ...q, x: toGuide(x, t) } : q))
  }
  const onPinDown = (e: RPE, i: number, kind: 'move' | 't0' | 't1') => {
    e.stopPropagation(); (e.currentTarget as Element).closest('svg')!.setPointerCapture(e.pointerId); setPlaying(false)
    const svg = (e.currentTarget as Element).closest('svg')!
    edit(pins); setDrag({ kind, i, t: stripT(e, svg), x: fx(e, svg), pin: pins[i] })
  }
  const onStripMove = (e: RPE<SVGSVGElement>) => {
    if (!drag || drag.kind === 'frame') return
    const dt = stripT(e, e.currentTarget) - drag.t, p = drag.pin
    const q = drag.kind === 'move'
      ? { t0: p.t0 + dt, t1: p.t1 + dt, x: toGuide(fx(e, e.currentTarget), p.t0 + dt) }
      : drag.kind === 't0' ? { ...p, t0: Math.min(p.t0 + dt, p.t1) } : { ...p, t1: Math.max(p.t1 + dt, p.t0) }
    setPins(ps => ps.map((o, k) => k === drag.i ? { t0: +Math.max(0, q.t0).toFixed(2), t1: +Math.max(0, q.t1).toFixed(2), x: +q.x.toFixed(4) } : o))
  }
  const onStripDown = (e: RPE<SVGSVGElement>) => { if (!live) { setPlaying(false); setT(Math.min(dur, Math.max(0, stripT(e, e.currentTarget)))) } }
  const onStripDbl = (e: RPE<SVGSVGElement>) => {
    if (live || !info) return
    const tt = Math.max(0, stripT(e, e.currentTarget))
    edit([...pins, { t0: +tt.toFixed(2), t1: +(tt + 0.5).toFixed(2), x: +toGuide(fx(e, e.currentTarget), tt).toFixed(4) }])
  }
  const end = () => setDrag(null)

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === 'INPUT') return
      if (e.key === ' ') { e.preventDefault(); setPlaying(p => !p) }
      const fr = run?.frames ?? []
      if (e.key === 'ArrowRight') setT(v => fr.find(f => f > v + 1e-6) ?? v)
      if (e.key === 'ArrowLeft') setT(v => [...fr].reverse().find(f => f < v - 1e-6) ?? 0)
      if (e.key === 'z' && (e.ctrlKey || e.metaKey)) undo()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })

  // ---- drawing ---------------------------------------------------------------------------------------------------
  const sy = (tt: number) => (t + FUTURE - tt) / (PAST + FUTURE) * H
  const line = (f: (tt: number) => number | null, from = t - PAST, to = t + FUTURE) => {
    const pts: string[] = []
    for (let tt = Math.max(0, from); tt <= to; tt += 0.04) { const x = f(tt); if (x !== null && Number.isFinite(x)) pts.push(`${(x * W).toFixed(1)},${sy(tt).toFixed(1)}`) }
    return pts.join(' ')
  }
  const lastT = rows.length ? rows[rows.length - 1][0] : 0
  const marker = (x: number, cls: string, label: string, row = 0) => (
    <g className={cls}><line x1={x * W} x2={x * W} y1={ARMY_Y * H - 34} y2={ARMY_Y * H + 34} /><circle cx={x * W} cy={ARMY_Y * H} r={9} />
      <text x={x * W + 12} y={ARMY_Y * H + 50 + row * 14}>{label}</text></g>
  )
  const st = play?.state

  return (
    <div className="split coach">
      <aside className="side">
        <h3>Stage</h3>
        <div className="stage-grid">
          {stages.filter(s => s.moves).map(s => (
            <button key={`${s.difficulty}${s.stage}`} className={sel?.s === s.stage && sel?.d === s.difficulty ? 'active' : s.won ? 'won' : ''}
              title={s.won ? 'already won' : 'not won yet'} onClick={() => setSel({ d: s.difficulty, s: s.stage })}>
              {s.difficulty[0].toUpperCase()}{s.stage}{s.won ? ' ✓' : ''}{s.pins ? ` · ${s.pins} pin${s.pins > 1 ? "s" : ""}` : ''}
            </button>
          ))}
        </div>

        <h3>Run the bot</h3>
        <label className="inline">Tries <input type="number" min={1} max={20} value={tries} onChange={e => setTries(Math.max(1, Number(e.target.value)))} style={{ width: 56 }} /></label>
        <div className="col">
          <button className="primary" disabled={!sel || !!play?.running} onClick={() => sel && api.coach.play(sel.d, sel.s, { live: false, tries }).catch(err => notify(err.message, true))}>▶ Run with my pins</button>
          <button className="primary" disabled={!sel || !!play?.running} title="The game freezes at each pin so you can move the army"
            onClick={() => sel && api.coach.play(sel.d, sel.s, { live: true, tries }).catch(err => notify(err.message, true))}>⏸ Live coach (stop at each pin)</button>
          {play?.running && <div className="row">
            <button disabled={paused} onClick={() => api.coach.ctl('pause')}>Pause now</button>
            <button className="danger" onClick={() => api.coach.stop()}>■ Stop</button>
          </div>}
        </div>
        <p className="muted small">Open the stage once in the game. The bot presses Try Again itself (it waits for a battle that is still going to end). Each start first reads the guide video, which can take a minute.</p>

        <h3>Runs</h3>
        <div className="run-list">
          {info?.runs.map(r => (
            <button key={r.name} className={r.name === runName ? 'active' : ''} onClick={() => setRunName(r.name)}>
              {r.won ? '🏆' : r.won === false ? '✗' : '…'} {new Date(r.time * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}
              <span className="muted"> {r.name.slice(9)}</span>
            </button>
          ))}
          {info && !info.runs.length && <div className="muted small">No runs yet.</div>}
        </div>

        <h3>My pins <button className="link" disabled={!hist.length} onClick={undo}>undo</button></h3>
        {pins.map((p, i) => (
          <div key={i} className="pin-row" onClick={() => { setPlaying(false); setT(p.t0) }}>
            📍 {p.t0.toFixed(1)}–{p.t1.toFixed(1)} s <span className="muted">x {toScreen(p.x, p.t0).toFixed(2)}</span>
            <div className="spacer" /><button className="link" onClick={e => { e.stopPropagation(); edit(pins.filter((_, k) => k !== i)) }}>✕</button>
          </div>
        ))}
        {!pins.length && <div className="muted small">Drag on the game picture to say where the army should be at that moment.</div>}
      </aside>

      <section className="main coach-main">
        {paused && <div className="coach-banner">
          ⏸ Game frozen at {fmt(st?.g ?? 0)}. Drag on the picture to where the army should be, then continue.
          {st?.pause_error && <div className="err">Could not freeze the emulator: {st.pause_error}</div>}
          <div className="row">
            <button className="primary" disabled={nudge === null} onClick={() => api.coach.ctl('go', nudge)}>Move there and continue</button>
            <button onClick={() => api.coach.ctl('go', null)}>Continue unchanged</button>
          </div>
        </div>}
        <div className="coach-panels">
          <div className="coach-frame" style={{ width: W, height: H }}>
            {img ? <img src={img} width={W} height={H} draggable={false} /> : <div className="empty">{sel ? 'No recording' : 'Pick a stage'}</div>}
            <svg width={W} height={H} onPointerDown={onFrameDown} onPointerMove={onFrameMove} onPointerUp={end}>
              {live ? <>
                {st?.troop != null && marker(st.troop, 'm-actual', 'army', 1)}
                {nudge !== null && marker(nudge, 'm-pin', 'move here')}
              </> : run && <>
                {t <= lastT && marker(playedX(t), 'm-played', 'bot aimed', 2)}
                {t <= lastT && actualX(t) !== null && marker(actualX(t)!, 'm-actual', 'army', 1)}
                {marker(planX(t), pinAt(t) >= 0 ? 'm-pin' : 'm-plan', pinAt(t) >= 0 ? 'your pin' : 'new plan')}
              </>}
            </svg>
            <div className="frame-time">{live ? (paused ? `frozen ${fmt(st?.g ?? 0)}` : 'live') : fmt(t)}</div>
          </div>

          <div className="coach-strip" style={{ width: W, height: H }}>
            <svg width={W} height={H} onPointerDown={onStripDown} onDoubleClick={onStripDbl} onPointerMove={onStripMove} onPointerUp={end}
              onWheel={e => { setPlaying(false); setT(v => Math.min(dur, Math.max(0, v - e.deltaY * 0.004))) }}>
              {Array.from({ length: Math.ceil(dur) + 8 }, (_, s) => s).filter(s => s >= t - PAST && s <= t + FUTURE).map(s => (
                <g key={s} className="tick"><line x1={0} x2={W} y1={sy(s)} y2={sy(s)} /><text x={4} y={sy(s) - 3}>{s}s</text></g>
              ))}
              {run && <polyline className="p-played" points={line(playedX, t - PAST, Math.min(lastT, t + FUTURE))} />}
              {run && <polyline className="p-actual" points={line(actualX, t - PAST, Math.min(lastT, t + FUTURE))} />}
              {info && <polyline className="p-plan" points={line(planX)} />}
              {pins.map((p, i) => {
                const x = toScreen(p.x, p.t0) * W, y0 = sy(p.t0), y1 = sy(p.t1)
                return <g key={i} className="pin">
                  <rect x={x - 6} y={y1} width={12} height={Math.max(4, y0 - y1)} rx={5} onPointerDown={e => onPinDown(e, i, 'move')} />
                  <circle cx={x} cy={y1} r={6} onPointerDown={e => onPinDown(e, i, 't1')} />
                  <circle cx={x} cy={y0} r={6} onPointerDown={e => onPinDown(e, i, 't0')} />
                </g>
              })}
              <line className="now" x1={0} x2={W} y1={sy(t)} y2={sy(t)} />
            </svg>
            <div className="legend"><span className="l-plan">new plan</span><span className="l-actual">army</span><span className="l-played">bot aimed</span><span className="l-pin">pin</span></div>
          </div>
        </div>

        <div className="coach-scrub">
          <button onClick={() => setPlaying(p => !p)} disabled={!run || live}>{playing ? '❚❚' : '▶'}</button>
          <input type="range" min={0} max={dur} step={0.05} value={t} disabled={live} onChange={e => { setPlaying(false); setT(Number(e.target.value)) }} className="grow" />
          <span className="time">{fmt(t)} / {fmt(dur)}</span>
          <select value={speed} onChange={e => setSpeed(Number(e.target.value))}>
            {[0.25, 0.5, 1].map(s => <option key={s} value={s}>{s}×</option>)}
          </select>
        </div>
        <div className="muted small coach-help">
          Space play/pause, ← → step one picture. Drag on the picture: the army should be there now (a pin, 0.5 s long).
          On the right, time runs upward: drag a pin to move it, drag its ends to make it longer, double-click to add one, click to jump there.
          {run?.won && ' This run won.'}
        </div>
        {!!play?.log.length && <pre className="coach-log">{play.running ? 'Running… (waits for the Try Again button and presses it)\n' : 'Last run finished:\n'}{play.log.slice(-8).join('\n')}</pre>}
      </section>
    </div>
  )
}
