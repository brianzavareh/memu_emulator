import { useEffect, useMemo, useRef, useState } from 'react'
import type { PointerEvent as RPE, WheelEvent as RWE } from 'react'
import { api } from './api'
import { useStudio } from './App'
import { applyPins, interp } from './coach'
import type { CoachPlay, CoachRun, CoachStage, CoachStageInfo, Key } from './coach'

const H = 600, W = H * 400 / 640   // the game screen is 800x1280
const SW = 2 * W                    // path chart width
const ARMY_Y = 0.74                 // army row on the game screen (fraction of height)
const fmt = (t: number) => `${t.toFixed(1)} s`
const frameName = (f: number) => `t${f.toFixed(1).padStart(5, '0')}.jpg`
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const niceStep = (span: number) => { const p = 10 ** Math.floor(Math.log10(span)); return [1, 2, 5, 10].map(m => m * p).find(s => span / s <= 1) ?? 10 * p }
type View = { a: number; b: number; x0: number; x1: number }  // chart: time a (bottom) .. b (top), screen x x0 .. x1
type Drag =
  | { kind: 'pt' | 'seg'; i: number; start: Key[]; t: number; sx: number }
  | { kind: 'frame'; start: Key[] }
  | { kind: 'pan'; view: View; cx: number; cy: number; moved: boolean }
  | { kind: 'acc' }
  | null

/** Top Lords coach: watch a run with its path, edit the path on the chart, run it, accept it up to a moment. */
// the army's middle jumps when soldiers die on one side or barrel units join (N13 14-16.5 s: +0.13 with the army in place);
// a 0.3 s rolling median shows where the army goes, not who just died. Display only.
function smoothArmy<T extends [number, number, ...any[]]>(a: T[], half = 0.15): T[] {
  return a.map((r, i) => {
    const w: number[] = []
    for (let j = i; j >= 0 && a[j][0] >= r[0] - half; j--) w.push(a[j][1])
    for (let j = i + 1; j < a.length && a[j][0] <= r[0] + half; j++) w.push(a[j][1])
    w.sort((p, q) => p - q); const out = [...r] as T; out[1] = w[w.length >> 1]; return out
  })
}

export default function CoachView() {
  const { notify } = useStudio()
  const [stages, setStages] = useState<CoachStage[]>([])
  const [sel, setSel] = useState<{ d: string; s: number } | null>(() => JSON.parse(localStorage.getItem('coach:stage') ?? 'null'))
  const [info, setInfo] = useState<CoachStageInfo | null>(null)
  const [keys, setKeys] = useState<Key[]>([])
  const [stops, setStops] = useState<number[]>([])
  const [hist, setHist] = useState<{ keys: Key[]; stops: number[] }[]>([])
  const [selPt, setSelPt] = useState<number | null>(null)
  const [unlock, setUnlock] = useState(false)
  const [accLock, setAccLock] = useState(() => localStorage.getItem('coach:accLock') !== '0')  // the accepted line stays put unless unlocked
  const [accDrag, setAccDrag] = useState<number | null>(null)  // where the line is while it is being dragged
  const [showRaw, setShowRaw] = useState(() => localStorage.getItem('coach:raw') !== '0')  // the guide video's own path, unfitted
  const [raw, setRaw] = useState<Key[]>([])
  const [runName, setRunName] = useState('')
  const [run, setRun] = useState<CoachRun | null>(null)
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(0.5)
  const [tries, setTries] = useState(1)
  const [play, setPlay] = useState<CoachPlay | null>(null)
  const trail = useRef<[number, number][]>([])  // live army x samples of the run in progress
  const [view, setView] = useState<View>({ a: -1, b: 7, x0: 0, x1: 1 })
  const [drag, setDrag] = useState<Drag>(null)
  const dirty = useRef(false)
  const wasRunning = useRef(false)

  const loadStage = (s = sel, pickNewest = false) => {
    if (!s) return
    api.coach.stage(s.d, s.s).then(i => {
      setInfo(i); setKeys(i.keys); setStops(i.stops); setHist([]); setSelPt(null); dirty.current = false
      if (pickNewest || !i.runs.some(r => r.name === runName)) setRunName(i.runs[0]?.name ?? '')
    }).catch(err => { setInfo(null); notify(err.message, true) })
  }
  const loadStages = () => api.coach.stages().then(setStages).catch(err => notify(err.message, true))
  useEffect(() => { loadStages() }, [])
  useEffect(() => { localStorage.setItem('coach:stage', JSON.stringify(sel)); loadStage(sel, true) }, [sel])
  useEffect(() => {
    setRaw([])
    if (sel && showRaw) api.coach.videoTrack(sel.d, sel.s).then(r => setRaw(r.track)).catch(() => { /* no tracked video for this stage */ })
  }, [sel, showRaw])
  useEffect(() => {
    setRun(null); setPlaying(false)
    if (!runName || !sel) return
    api.coach.run(runName, sel.d, sel.s).then(r => {
      setRun(r)
      r.frames.forEach(f => { new Image().src = api.coach.fileUrl(runName, frameName(f)) })  // smooth scrubbing
    }).catch(err => notify(err.message, true))
  }, [runName])
  const [ghosts, setGhosts] = useState<[number, number][][]>([])  // the army in the 2 tries before this one: same path, same result?
  useEffect(() => {
    setGhosts([])
    const i = info?.runs.findIndex(r => r.name === runName) ?? -1
    if (!sel || !info || i < 0) return
    Promise.all(info.runs.slice(i + 1, i + 3).map(r => api.coach.run(r.name, sel.d, sel.s).catch(() => null)))
      .then(rs => setGhosts(rs.filter(Boolean).map(r => r!.rows.filter(w => w[1] !== null).map(w => [w[0], w[1] as number] as [number, number])).map(g => smoothArmy(g))))
  }, [runName, info])

  // the path saves itself: Brian never edits a file
  const save = () => sel ? api.coach.saveKeys(sel.d, sel.s, keys, stops) : Promise.resolve()
  useEffect(() => {
    if (!dirty.current) return
    const h = window.setTimeout(() => save().catch(err => notify(err.message, true)), 400)
    return () => window.clearTimeout(h)
  }, [keys, stops])
  const remember = () => setHist(h => [...h.slice(-80), { keys, stops }])
  const commit = (k: Key[], st = stops) => { dirty.current = true; setKeys(k); setStops(st) }
  const undo = () => {
    if (!hist.length) return
    const last = hist[hist.length - 1]; dirty.current = true; setKeys(last.keys); setStops(last.stops); setHist(h => h.slice(0, -1)); setSelPt(null)
  }

  // live run status
  useEffect(() => {
    const tick = () => api.coach.status().then(p => {
      setPlay(p)
      if (wasRunning.current && !p.running) { loadStage(sel, true); loadStages() }
      if (!wasRunning.current && p.running) trail.current = []
      const s = p.state, tr = trail.current
      if (s.troop != null && s.g != null && (!tr.length || s.g > tr[tr.length - 1][0])) tr.push([s.g, s.troop])
      wasRunning.current = p.running
    }).catch(() => { /* backend restarting */ })
    tick(); const h = window.setInterval(tick, 120)
    return () => window.clearInterval(h)
  }, [sel])

  // playback
  const rows = run?.rows ?? []
  const lastT = rows.length ? rows[rows.length - 1][0] : 0
  const dur = Math.max(lastT, keys.length ? keys[keys.length - 1][0] : 0, 1)
  const vref = useRef<HTMLVideoElement>(null)
  const frameRef = useRef<HTMLDivElement>(null)
  const [big, setBig] = useState(false)  // the video filling the window (and the screen where the browser allows it)
  const toggleBig = () => {
    if (big) { setBig(false); if (document.fullscreenElement) document.exitFullscreen().catch(() => {}); return }
    setBig(true); frameRef.current?.requestFullscreen?.().catch(() => { /* not allowed here: the window-filling view stays */ })
  }
  useEffect(() => {
    const off = () => { if (!document.fullscreenElement) setBig(b => b && false) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setBig(false) }
    document.addEventListener('fullscreenchange', off); window.addEventListener('keydown', esc)
    return () => { document.removeEventListener('fullscreenchange', off); window.removeEventListener('keydown', esc) }
  }, [])
  const [until, setUntil] = useState<number | null>(null)  // "play accepted part": stop here
  const vt0 = run?.video ? run.video_t0 ?? 0 : null         // the run's game video: video time + vt0 = battle t
  const end = Math.min(until ?? Infinity, vt0 !== null ? Infinity : lastT)
  useEffect(() => {
    const v = vref.current
    if (!playing) { v?.pause(); setUntil(null); return }
    let last = performance.now(), h = 0
    if (v && vt0 !== null) {  // the video is the clock: chart and overlay follow its frames
      v.playbackRate = speed; v.play().catch(() => setPlaying(false))
      const step = () => {
        const n = v.currentTime + vt0
        if (n >= end || v.ended) { v.pause(); setPlaying(false); setT(Math.min(n, end)); return }
        setT(n); h = requestAnimationFrame(step)
      }
      h = requestAnimationFrame(step)
      return () => cancelAnimationFrame(h)
    }
    const step = (now: number) => {
      setT(x => { const n = x + (now - last) / 1000 * speed; if (n >= end) { setPlaying(false); return end } return n })
      last = now; h = requestAnimationFrame(step)
    }
    h = requestAnimationFrame(step)
    return () => cancelAnimationFrame(h)
  }, [playing, speed, end, vt0])
  useEffect(() => {  // scrubbing, clicks on the chart, ← →: the video jumps to that moment
    const v = vref.current
    if (!v || vt0 === null || playing) return
    const want = Math.max(0, t - vt0)
    if (Math.abs(v.currentTime - want) > 0.02) v.currentTime = want
  }, [t, vt0, playing])
  const playAccepted = () => {
    if (vref.current && vt0 !== null) vref.current.currentTime = Math.max(0, -vt0)  // battle start
    setT(0); setUntil(Math.max(accepted, 0.5)); setPlaying(true)
  }
  useEffect(() => {  // keep the current moment on the chart
    setView(v => t >= v.a && t <= v.b ? v : { ...v, a: t - (v.b - v.a) * 0.25, b: t + (v.b - v.a) * 0.75 })
  }, [t])

  // path math (screen fractions 0-1)
  const rt = useMemo(() => rows.map(r => r[0]), [rows])
  const rdiv = useMemo(() => rows.map(r => r[3]), [rows])
  const act = useMemo(() => smoothArmy(rows.filter(r => r[1] !== null) as [number, number, number, number, string][]), [rows])
  const live = !!play?.running && play.stage === sel?.s && play.difficulty === sel?.d
  const st = play?.state
  const kx = (live ? st?.kx : run?.kx) ?? 0.72
  const vmax = 17 * 60 / 800 * 1.07 / kx  // fastest the game follows the finger, guide units/s (replay_held STEP 17, RATIO 1.07)
  const div = (tt: number) => live && st?.div != null ? st.div : rows.length ? interp(tt, rt, rdiv) : 0.5
  const toScreen = (gx: number, tt: number) => div(tt) + kx * gx
  const toGuide = (sx: number, tt: number) => (sx - div(tt)) / kx
  const kt = useMemo(() => keys.map(k => k[0]), [keys]), kxs = useMemo(() => keys.map(k => k[1]), [keys])
  const planX = (tt: number) => toScreen(interp(tt, kt, kxs), tt)
  const playedX = (tt: number) => interp(tt, rt, rows.map(r => r[2]))
  const actualX = (tt: number): number | null => act.length ? interp(tt, act.map(r => r[0]), act.map(r => r[1])) : null
  // how far the army was from the blue path in this run (game px, 800 wide), measured against the path as it is now
  const offBy = (() => {
    const e = act.filter(r => r[0] > 0.5 && r[0] <= (keys.length ? keys[keys.length - 1][0] : 0)).map(r => Math.abs(r[1] - planX(r[0])) * 800)
    return e.length ? { avg: e.reduce((a, b) => a + b, 0) / e.length, max: Math.max(...e) } : null
  })()
  const accepted = accDrag ?? info?.accepted_until ?? 0
  const locked = (i: number) => !unlock && keys[i][0] < accepted

  useEffect(() => {  // live: the chart's "now" runs on the game's own battle clock (shared wall clock, no polling lag)
    if (!live || st?.start == null) return
    setPlaying(false); let h = 0
    const step = () => { setT(Date.now() / 1000 - st.start! + (st.g! - st.t!)); h = requestAnimationFrame(step) }
    h = requestAnimationFrame(step)
    return () => cancelAnimationFrame(h)
  }, [live, st?.start])
  const frame = run?.frames.filter(f => f <= t + 1e-6).pop() ?? run?.frames[0]
  const img = live
    ? (play?.run && play.frame ? api.coach.fileUrl(play.run, play.frame) : null)
    : runName && frame !== undefined ? api.coach.fileUrl(runName, frameName(frame)) : null

  // chart transforms
  const ys = (tt: number) => (view.b - tt) / (view.b - view.a) * H
  const xs = (sx: number) => (sx - view.x0) / (view.x1 - view.x0) * SW
  const tAt = (y: number) => view.b - y / H * (view.b - view.a)
  const sxAt = (px: number) => view.x0 + px / SW * (view.x1 - view.x0)
  const local = (e: { clientX: number; clientY: number }, el: Element) => { const r = el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top] }

  // ---- editing on the game picture: "the army should be here now" ----------------------------------------------
  const fx = (e: RPE, el: Element) => clamp(local(e, el)[0] / el.getBoundingClientRect().width, 0, 1)  // also in full screen
  const onFrameDown = (e: RPE<SVGSVGElement>) => {
    const x = fx(e, e.currentTarget)
    if (live) return
    if (!info) return
    if (t < accepted && !unlock) { notify('That part is accepted. Tick "edit accepted part" to change it.'); return }
    e.currentTarget.setPointerCapture(e.pointerId); setPlaying(false); remember()
    setDrag({ kind: 'frame', start: keys })
    const k = applyPins(keys, [{ t0: t, t1: t + 0.5, x: toGuide(x, t) }])
    commit(k.t.map((tt, i) => [tt, k.x[i]]), [...stops, +t.toFixed(3)])
  }
  const onFrameMove = (e: RPE<SVGSVGElement>) => {
    const x = fx(e, e.currentTarget)
    if (drag?.kind !== 'frame') return
    const k = applyPins(drag.start, [{ t0: t, t1: t + 0.5, x: toGuide(x, t) }])
    commit(k.t.map((tt, i) => [tt, k.x[i]]))
  }

  // ---- editing on the chart ----------------------------------------------------------------------------------------
  const onPtDown = (e: RPE, i: number, kind: 'pt' | 'seg') => {
    e.stopPropagation(); if (e.button !== 0 || live) return
    setSelPt(kind === 'pt' ? i : null)
    if (locked(i) || (kind === 'seg' && locked(i + 1))) { notify('That part is accepted. Tick "edit accepted part" to change it.'); return }
    const svg = (e.currentTarget as Element).closest('svg')!; svg.setPointerCapture(e.pointerId); setPlaying(false); remember()
    const [px, py] = local(e, svg); setDrag({ kind, i, start: keys, t: tAt(py), sx: sxAt(px) })
  }
  const onChartDown = (e: RPE<SVGSVGElement>) => {
    if (e.button !== 0) return
    e.currentTarget.setPointerCapture(e.pointerId); setSelPt(null)
    setDrag({ kind: 'pan', view, cx: e.clientX, cy: e.clientY, moved: false })
  }
  const onChartMove = (e: RPE<SVGSVGElement>) => {
    if (!drag || drag.kind === 'frame') return
    if (drag.kind === 'acc') { setAccDrag(+clamp(tAt(local(e, e.currentTarget)[1]), 0, dur).toFixed(2)); return }
    if (drag.kind === 'pan') {
      const dx = e.clientX - drag.cx, dy = e.clientY - drag.cy, v = drag.view
      if (!drag.moved && Math.hypot(dx, dy) < 4) return
      const dt = dy / H * (v.b - v.a), ds = -dx / SW * (v.x1 - v.x0)
      setView({ a: v.a + dt, b: v.b + dt, x0: v.x0 + ds, x1: v.x1 + ds }); if (!drag.moved) setDrag({ ...drag, moved: true })
      return
    }
    const [px, py] = local(e, e.currentTarget), s = drag.start, i = drag.i
    const lo = i > 0 ? s[i - 1][0] + 0.005 : 0, hiIdx = drag.kind === 'seg' ? i + 2 : i + 1
    const hi = hiIdx < s.length ? s[hiIdx][0] - 0.005 : Infinity
    if (drag.kind === 'pt') {
      const tt = clamp(tAt(py), lo, hi)
      commit(s.map((k, j) => j === i ? [+tt.toFixed(3), +toGuide(sxAt(px), tt).toFixed(4)] : k))
    } else {  // a whole segment (e.g. a hold): both ends move together
      const len = s[i + 1][0] - s[i][0], t0 = clamp(s[i][0] + tAt(py) - drag.t, lo, hi - len)
      const dg = (sxAt(px) - drag.sx) / kx
      commit(s.map((k, j) => j === i || j === i + 1 ? [+(t0 + (j - i) * len).toFixed(3), +(k[1] + dg).toFixed(4)] : k))
    }
  }
  const onChartUp = (e: RPE<SVGSVGElement>) => {
    if (drag?.kind === 'acc' && accDrag !== null && sel) {
      const u = accDrag, s = sel
      api.coach.moveAccepted(s.d, s.s, u).then(() => { notify(`Accepted line moved to ${fmt(u)}`); return api.coach.stage(s.d, s.s) })
        .then(i => { setInfo(i); setStops(i.stops); loadStages() }).catch(err => notify(err.message, true)).finally(() => setAccDrag(null))
    }
    if (drag?.kind === 'pan' && !drag.moved && !live) { setPlaying(false); setT(clamp(tAt(local(e, e.currentTarget)[1]), 0, dur)) }
    if (drag?.kind === 'pt' || drag?.kind === 'seg') {
      const moved = drag.kind === 'pt' ? [keys[drag.i][0]] : [keys[drag.i][0], keys[drag.i + 1][0]]
      const was = drag.kind === 'pt' ? [drag.start[drag.i][0]] : [drag.start[drag.i][0], drag.start[drag.i + 1][0]]
      commit(keys, [...stops.filter(s => !was.some(w => Math.abs(w - s) < 1e-3)), ...moved])
    }
    setDrag(null)
  }
  const onChartDbl = (e: RPE<SVGSVGElement>) => {
    if (live || !info) return
    const [px, py] = local(e, e.currentTarget), tt = +tAt(py).toFixed(3)
    if (tt < accepted && !unlock) { notify('That part is accepted. Tick "edit accepted part" to change it.'); return }
    if (keys.some(k => Math.abs(k[0] - tt) < 0.005)) return
    remember()
    const next = [...keys, [tt, +toGuide(sxAt(px), tt).toFixed(4)] as Key].sort((a, b) => a[0] - b[0])
    commit(next, [...stops, tt]); setSelPt(next.findIndex(k => k[0] === tt))
  }
  const removePt = (i: number) => {
    if (keys.length <= 2 || locked(i)) return
    remember(); commit(keys.filter((_, j) => j !== i), stops.filter(s => Math.abs(s - keys[i][0]) > 1e-3)); setSelPt(null)
  }
  const onWheel = (e: RWE<SVGSVGElement>) => {
    const [px, py] = local(e, e.currentTarget), f = Math.exp(e.deltaY * 0.0015)
    setView(v => {
      if (e.shiftKey) {  // zoom across (left/right)
        const c = sxAt(px), w = clamp((v.x1 - v.x0) * f, 0.01, 1.5)
        return { ...v, x0: c - (c - v.x0) / (v.x1 - v.x0) * w, x1: c + (v.x1 - c) / (v.x1 - v.x0) * w }
      }
      const c = tAt(py), span = clamp((v.b - v.a) * f, 0.02, dur + 6)
      return { ...v, a: c - (c - v.a) / (v.b - v.a) * span, b: c + (v.b - c) / (v.b - v.a) * span }
    })
  }
  const zoom = (f: number) => setView(v => { const span = clamp((v.b - v.a) * f, 0.02, dur + 6); return { ...v, a: t - span * 0.25, b: t + span * 0.75 } })
  const fit = () => setView({ a: -0.5, b: dur + 0.5, x0: 0, x1: 1 })

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === 'INPUT') return
      if (e.key === ' ') { e.preventDefault(); setPlaying(p => !p) }
      const fr = run?.frames ?? []
      if (e.key === 'ArrowRight') setT(v => fr.find(f => f > v + 1e-6) ?? v)
      if (e.key === 'ArrowLeft') setT(v => [...fr].reverse().find(f => f < v - 1e-6) ?? 0)
      if (e.key === 'z' && (e.ctrlKey || e.metaKey)) undo()
      if ((e.key === 'Delete' || e.key === 'Backspace') && selPt !== null) removePt(selPt)
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })

  const acceptHere = async () => {
    if (!sel) return
    try { await save(); await api.coach.accept(sel.d, sel.s, t, runName); notify(`Saved: path accepted up to ${fmt(t)}`); loadStage(sel); loadStages() }
    catch (err) { notify((err as Error).message, true) }
  }
  const restore = (k: Key[]) => { remember(); commit(k); setSelPt(null) }

  // ---- drawing ---------------------------------------------------------------------------------------------------
  const line = (f: (tt: number) => number | null, from: number, to: number) => {
    const pts: string[] = [], step = (view.b - view.a) / 300
    for (let tt = Math.max(0, from); tt <= to; tt += step) { const x = f(tt); if (x !== null && Number.isFinite(x)) pts.push(`${xs(x).toFixed(1)},${ys(tt).toFixed(1)}`) }
    return pts.join(' ')
  }
  const tick = niceStep((view.b - view.a) / 8)
  const ticks: number[] = []
  for (let s = Math.ceil(Math.max(0, view.a) / tick) * tick; s <= view.b; s += tick) ticks.push(+s.toFixed(6))
  const tickLabel = (s: number) => tick < 0.1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(tick < 1 ? 1 : 0)} s`
  const pts = keys.map(k => [xs(toScreen(k[1], k[0])), ys(k[0])])
  const vis = (i: number) => (keys[i][0] >= view.a - 1 && keys[i][0] <= view.b + 1) || (i + 1 < keys.length && keys[i][0] < view.a && keys[i + 1][0] > view.b)
  const segSpeed = (i: number) => Math.abs(keys[i + 1][1] - keys[i][1]) / Math.max(keys[i + 1][0] - keys[i][0], 1e-3) / vmax
  const marker = (x: number, cls: string, label: string, row = 0) => (
    <g className={cls}><line x1={x * W} x2={x * W} y1={ARMY_Y * H - 34} y2={ARMY_Y * H + 34} /><circle cx={x * W} cy={ARMY_Y * H} r={9} />
      <text x={x * W + 12} y={ARMY_Y * H + 50 + row * 14}>{label}</text></g>
  )
  const rawX = raw.length ? (tt: number) => toScreen(interp(tt, raw.map(p => p[0]), raw.map(p => p[1])), tt) : null
  // a path on the game screen: the road comes down toward the army, so the next moments are above it, the past below
  const pathOnFrame = (f: (tt: number) => number, cls: string, from: number, to: number) => {
    const p: string[] = []
    for (let dt = from; dt <= to + 1e-6; dt += 0.05) {
      const x = f(t + dt); if (!Number.isNaN(x) && t + dt >= 0) p.push(`${(x * W).toFixed(1)},${(ARMY_Y * H - dt * 150).toFixed(1)}`)
    }
    return <polyline className={`trail ${cls}`} points={p.join(' ')} />
  }
  const sp = selPt !== null && selPt < keys.length ? selPt : null

  return (
    <div className="split coach">
      <aside className="side">
        <h3>Stage</h3>
        <div className="stage-grid">
          {stages.filter(s => s.moves).map(s => (
            <button key={`${s.difficulty}${s.stage}`} className={sel?.s === s.stage && sel?.d === s.difficulty ? 'active' : s.won ? 'won' : ''}
              title={s.won ? 'already won' : 'not won yet'} onClick={() => setSel({ d: s.difficulty, s: s.stage })}>
              {s.difficulty[0].toUpperCase()}{s.stage}{s.won ? ' ✓' : ''}{s.accepted ? ` · ${s.accepted.toFixed(0)}s` : ''}
            </button>
          ))}
        </div>

        <h3>Try it in the game</h3>
        <label className="inline">Tries <input type="number" min={1} max={20} value={tries} onChange={e => setTries(Math.max(1, Number(e.target.value)))} style={{ width: 56 }} /></label>
        <div className="col">
          <button className="primary" disabled={!sel || !!play?.running} onClick={() => sel && save().then(() => api.coach.play(sel.d, sel.s, { tries })).catch(err => notify(err.message, true))}>▶ Try my path</button>
          {play?.running && <div className="row">
            <button className="danger" onClick={() => api.coach.stop()}>■ Stop</button>
          </div>}
        </div>
        {play?.running && <div className="coach-status">{st?.start != null ? '● Playing: the chart follows the game live'
          : play.log.some(l => l.includes('tapped Try Again')) ? '● Try Again pressed, battle starting…'
          : play.log.some(l => l.includes('quick start')) ? '● Waiting for the Try Again button…' : '● Getting ready (reading the guide video)…'}</div>}
        {!!play?.log.length && <pre className="coach-log">{play.running ? '' : 'Last run finished:\n'}{play.log.slice(-6).join('\n')}</pre>}
        <p className="muted small">Open the stage once in the game. The bot presses Try Again itself and plays to the end (win or lose), never pausing the game. While it plays, the chart follows it live. Each start first reads the guide video, which can take a minute.</p>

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

        <h3>Saved versions</h3>
        {info?.versions.slice().reverse().map((v, k) => (
          <div key={k} className="pin-row">
            ✓ v{info.versions.length - k} · up to {fmt(v.until)} <span className="muted">{v.at.slice(5)}</span>
            <div className="spacer" /><button className="link" onClick={() => restore(v.keys)}>use</button>
          </div>
        ))}
        {!info?.versions.length && <div className="muted small">Nothing accepted yet. Watch a run, stop where the army is still right, press "✓ Right up to here".</div>}
        <div className="row" style={{ marginTop: 8 }}>
          <button className="link" disabled={!hist.length} onClick={undo}>undo</button>
          <button className="link" disabled={!info} onClick={() => info && restore(info.video_keys)}>reset to the video's path</button>
        </div>
      </aside>

      <section className="main coach-main">
        <div className="coach-panels">
          <div className={`coach-frame${big ? ' big' : ''}`} ref={frameRef} style={{ width: W, height: H }}>
            {!live && runName && vt0 !== null
              ? <video ref={vref} src={api.coach.fileUrl(runName, 'game.mp4', String(run?.video_v ?? ''))} width={W} height={H} muted playsInline preload="auto" />
              : img ? <img src={img} width={W} height={H} draggable={false} /> : <div className="empty">{sel ? 'No recording' : 'Pick a stage'}</div>}
            <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} onPointerDown={onFrameDown} onPointerMove={onFrameMove} onPointerUp={() => setDrag(null)}>
              {live ? <>
                {st?.troop != null && marker(st.troop, 'm-actual', 'army', 1)}
                {marker(planX(t), 'm-plan', 'your path')}
              </> : run && <>
                {pathOnFrame(planX, 'm-plan', -0.6, 1.6)}
                {showRaw && rawX && pathOnFrame(rawX, 'm-rawv', -0.6, 1.6)}
                {t <= lastT && pathOnFrame(playedX, 'm-played', -0.6, 0)}
                {t <= lastT && actualX(t) !== null && pathOnFrame(tt => actualX(tt) ?? NaN, 'm-actual', -0.8, 0)}
                {showRaw && rawX && marker(rawX(t), 'm-rawv', 'video', 3)}
                {t <= lastT && marker(playedX(t), 'm-played', 'bot aimed', 2)}
                {t <= lastT && actualX(t) !== null && marker(actualX(t)!, 'm-actual', 'army', 1)}
                {marker(planX(t), 'm-plan', 'your path')}
              </>}
            </svg>
            <div className="frame-time">{live ? `LIVE ${fmt(t)}` : fmt(t)}</div>
            <button className="frame-full" title="Big video (Esc to leave)" onClick={toggleBig}>⛶</button>
          </div>

          <div className="coach-strip" style={{ width: SW, height: H }}>
            <svg width={SW} height={H} onPointerDown={onChartDown} onPointerMove={onChartMove} onPointerUp={onChartUp} onDoubleClick={onChartDbl} onWheel={onWheel}
              onContextMenu={e => e.preventDefault()}>
              {(accepted > 0 || !accLock) && <g className={`accepted${accLock ? '' : ' movable'}${accDrag !== null ? ' dragging' : ''}`}>
                <rect x={0} width={SW} y={ys(accepted)} height={Math.max(0, H - ys(accepted))} />
                <line x1={0} x2={SW} y1={ys(accepted)} y2={ys(accepted)} />
                <text x={SW - 6} y={ys(accepted) - 4} textAnchor="end">{accLock ? '🔒' : '↕'} ✓ accepted up to {accepted < 1 && accDrag !== null ? `${Math.round(accepted * 1000)} ms` : fmt(accepted)}</text>
              </g>}
              {ticks.map(s => <g key={s} className="tick"><line x1={0} x2={SW} y1={ys(s)} y2={ys(s)} /><text x={4} y={ys(s) - 3}>{tickLabel(s)}</text></g>)}
              {showRaw && raw.length > 0 && <polyline className="p-raw" points={raw.filter(p => p[0] >= view.a - 0.5 && p[0] <= view.b + 0.5).map(p => `${xs(toScreen(p[1], p[0])).toFixed(1)},${ys(p[0]).toFixed(1)}`).join(' ')} />}
              {run && !live && <polyline className="p-played" points={line(playedX, view.a, Math.min(lastT, view.b))} />}
              {!live && ghosts.map((g, k) => <polyline key={k} className="p-ghost" points={g.filter(p => p[0] >= view.a - 0.5 && p[0] <= view.b + 0.5).map(p => `${xs(p[1]).toFixed(1)},${ys(p[0]).toFixed(1)}`).join(' ')} />)}
              {run && !live && <polyline className="p-actual" points={line(actualX, view.a, Math.min(lastT, view.b))} />}
              {keys.slice(0, -1).map((_, i) => vis(i) && (
                <g key={`s${i}`} className={segSpeed(i) > 1.001 ? 'seg fast' : 'seg'}>
                  <line x1={pts[i][0]} y1={pts[i][1]} x2={pts[i + 1][0]} y2={pts[i + 1][1]} />
                  <line className="grab" x1={pts[i][0]} y1={pts[i][1]} x2={pts[i + 1][0]} y2={pts[i + 1][1]} onPointerDown={e => onPtDown(e, i, 'seg')}>
                    <title>Drag to move this whole piece. {segSpeed(i) > 1.001 ? 'Too fast: the game moves the army slower than this.' : `${Math.round(segSpeed(i) * 100)}% of top speed`}</title>
                  </line>
                </g>
              ))}
              {keys.map((k, i) => vis(i) && (
                <circle key={`p${i}`} className={`pt${i === sp ? ' sel' : ''}${locked(i) ? ' locked' : ''}${stops.some(s => Math.abs(s - k[0]) < 1e-3) ? ' stop' : ''}`}
                  cx={pts[i][0]} cy={pts[i][1]} r={i === sp ? 7 : 5} onPointerDown={e => onPtDown(e, i, 'pt')} onContextMenu={e => { e.preventDefault(); removePt(i) }}>
                  <title>{fmt(k[0])} · drag to move, right-click to delete</title>
                </circle>
              ))}
              {sp !== null && <text className="pt-label" x={pts[sp][0] + 10} y={pts[sp][1] - 8}>
                {keys[sp][0] >= 1 ? fmt(keys[sp][0]) : `${Math.round(keys[sp][0] * 1000)} ms`}
                {sp > 0 && ` · in ${Math.round(segSpeed(sp - 1) * 100)}%`}{sp < keys.length - 1 && ` · out ${Math.round(segSpeed(sp) * 100)}%`}
              </text>}
              {live && <polyline className="p-live" points={trail.current.filter(p => p[0] >= view.a - 1 && p[0] <= view.b + 1).map(p => `${xs(p[1]).toFixed(1)},${ys(p[0]).toFixed(1)}`).join(' ')} />}
              <line className={live ? 'now live' : 'now'} x1={0} x2={SW} y1={ys(t)} y2={ys(t)} />
              {live && st?.troop != null && <g className="live-dot"><circle cx={xs(st.troop)} cy={ys(t)} r={8} /><text x={xs(st.troop) + 12} y={ys(t) - 6}>LIVE army</text></g>}
              {!accLock && !live && <line className="acc-grab" x1={0} x2={SW} y1={ys(accepted)} y2={ys(accepted)}
                onPointerDown={e => { if (e.button !== 0) return; e.stopPropagation(); (e.currentTarget as Element).closest('svg')!.setPointerCapture(e.pointerId); setPlaying(false); setAccDrag(accepted); setDrag({ kind: 'acc' }) }}>
                <title>Drag up or down to move the accepted line</title>
              </line>}
            </svg>
            <div className="legend"><span className="l-plan">your path</span><span className="l-actual">army (run)</span><span className="l-played">bot aimed (run)</span><span className="l-fast">too fast</span>{showRaw && <span className="l-raw">video (exact)</span>}</div>
            <div className="chart-tools">
              <button onClick={() => zoom(0.5)} title="Zoom in">＋</button><button onClick={() => zoom(2)} title="Zoom out">－</button>
              <button onClick={fit} title="Whole stage">Fit</button>
              <label className="inline small" title="Unlock to drag the green accepted line up or down">
                <input type="checkbox" checked={accLock} onChange={e => { setAccLock(e.target.checked); localStorage.setItem('coach:accLock', e.target.checked ? '1' : '0') }} /> 🔒 lock accepted line
              </label>
              <label className="small" title="Off: the bot plays your line exactly, nothing else. On: where your line stands still, it also nudges the army onto it a little (never changes your moves or their timing)."><input type="checkbox" checked={!!info?.steer} disabled={!sel} onChange={e => sel && api.coach.setSteer(sel.d, sel.s, e.target.checked).then(() => api.coach.stage(sel.d, sel.s)).then(i => { setInfo(i); notify(i.steer ? 'Steer onto my line: on' : 'Steer onto my line: off (your line only)') }).catch(err => notify(err.message, true))} /> steer onto my line</label>
              <label className="inline small" title="The path the best guide video's army took, frame by frame, with no rules or fitting">
                <input type="checkbox" checked={showRaw} onChange={e => { setShowRaw(e.target.checked); localStorage.setItem('coach:raw', e.target.checked ? '1' : '0') }} /> video path
              </label>
              <span className="muted small">{(view.b - view.a) < 1 ? `${Math.round((view.b - view.a) * 1000)} ms` : fmt(view.b - view.a)} shown</span>
            </div>
          </div>
        </div>

        <div className="coach-scrub">
          <button onClick={() => setPlaying(p => !p)} disabled={!run || live}>{playing ? '❚❚' : '▶'}</button>
          <button disabled={!run || live || accepted <= 0} onClick={playAccepted} title="Plays the run from the start up to the accepted line">▶ accepted part</button>
          <input type="range" min={0} max={Math.max(lastT, 1)} step={0.01} value={t} disabled={live} onPointerDown={() => setPlaying(false)} onChange={e => { setPlaying(false); setT(Number(e.target.value)) }} className="grow"
            style={{ background: `linear-gradient(to right, #22c55e55 ${Math.min(100, accepted / Math.max(lastT, 1) * 100)}%, transparent 0)` }} />
          <span className="time">{fmt(t)} / {fmt(lastT)}</span>
          {offBy && !live && <span className="small muted" title="How far the army (orange) was from your path (blue) in this run, in game pixels (the screen is 800 wide)">off by avg {offBy.avg.toFixed(0)} px, max {offBy.max.toFixed(0)} px</span>}
          <select value={speed} onChange={e => setSpeed(Number(e.target.value))}>
            {[0.1, 0.25, 0.5, 1].map(s => <option key={s} value={s}>{s}×</option>)}
          </select>
          <button className="primary" disabled={!run || live} onClick={acceptHere} title="Saves the path as a new version, marked right up to this moment">✓ Right up to {fmt(t)}</button>
          <label className="inline small"><input type="checkbox" checked={unlock} onChange={e => setUnlock(e.target.checked)} /> edit accepted part</label>
        </div>
        <div className="muted small coach-help">
          Chart (time runs upward): scroll to zoom in time, Shift+scroll to zoom left/right, drag empty space to pan, click to jump there.
          Drag a dot to move it (up/down = earlier/later, so a steeper line is a faster move). Drag a line to move that whole piece.
          Double-click to add a dot, right-click or Delete to remove one. Red = faster than the game can move the army.
          On the picture (not during a run): drag to say "the army should be here now". Space play/pause, ← → step, Ctrl+Z undo.
          {run?.won && ' This run won.'}
        </div>
      </section>
    </div>
  )
}
