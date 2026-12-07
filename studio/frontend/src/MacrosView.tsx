import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import { useStudio } from './App'
import { ConditionField, Field, Num, RangeField, TargetField, pointTarget, tplTarget } from './fields'
import type { LogLine, Macro, Step, StepType, Target } from './types'

const uid = () => Math.random().toString(36).slice(2, 10)

const STEP_TYPES: Record<StepType, { icon: string; name: string; group: string; make: () => Partial<Step> }> = {
  tap: { icon: '👆', name: 'Tap', group: 'Touch', make: () => ({ target: tplTarget(), count: 1, interval: { min: 0.05, max: 0.15 } }) },
  double_tap: { icon: '✌', name: 'Double tap', group: 'Touch', make: () => ({ target: tplTarget() }) },
  long_press: { icon: '✊', name: 'Long press', group: 'Touch', make: () => ({ target: tplTarget(), duration_ms: { min: 800, max: 1200 } }) },
  drag: { icon: '🫳', name: 'Drag & drop', group: 'Touch', make: () => ({ from: tplTarget(), to: tplTarget(), duration_ms: { min: 600, max: 900 } }) },
  swipe: { icon: '↔', name: 'Swipe', group: 'Touch', make: () => ({ from: pointTarget(), direction: 'up', distance: { min: 300, max: 400 }, duration_ms: { min: 200, max: 350 } }) },
  wait: { icon: '⏱', name: 'Wait', group: 'Timing', make: () => ({ seconds: { min: 1, max: 3 } }) },
  wait_for: { icon: '👀', name: 'Wait until…', group: 'Timing', make: () => ({ condition: { type: 'seen', targets: [tplTarget()] }, timeout: { min: 15, max: 15 }, poll: { min: 0.5, max: 0.5 } }) },
  if: { icon: '❓', name: 'If / else', group: 'Logic', make: () => ({ condition: { type: 'seen', targets: [tplTarget()] }, then: [], else: [] }) },
  loop: { icon: '🔁', name: 'Loop', group: 'Logic', make: () => ({ times: 10, steps: [] }) },
  call: { icon: '📦', name: 'Run macro', group: 'Logic', make: () => ({ macro: '' }) },
  stop: { icon: '⏹', name: 'Stop', group: 'Logic', make: () => ({}) },
  solve_puzzle: { icon: '🧩', name: 'Solve puzzle', group: 'Logic', make: () => ({}) },
  key: { icon: '⌨', name: 'Key', group: 'Device', make: () => ({ key: 'back' }) },
  text: { icon: '🔤', name: 'Type text', group: 'Device', make: () => ({ text: '' }) },
  screenshot: { icon: '📸', name: 'Save screenshot', group: 'Device', make: () => ({}) },
  log: { icon: '💬', name: 'Log message', group: 'Device', make: () => ({ message: '' }) },
}

const newStep = (type: StepType): Step => ({ id: uid(), type, enabled: true, ...STEP_TYPES[type].make() } as Step)
const reId = (s: Step): Step => ({
  ...s, id: uid(),
  ...(s.steps && { steps: s.steps.map(reId) }), ...(s.then && { then: s.then.map(reId) }), ...(s.else && { else: s.else.map(reId) }),
})
const emptyMacro = (name: string): Macro => ({ name, description: '', defaults: { threshold: 0.8, scale_min: 0.5, scale_max: 2 }, steps: [] })

const rng = (r?: { min: number; max: number }, unit = 's') => (!r ? '' : r.min === r.max ? `${r.min}${unit}` : `${r.min}–${r.max}${unit}`)
const tgt = (t?: Target) => (!t ? '?' : t.kind === 'point' ? `(${t.x}, ${t.y})` : `${t.template || '?'}${t.pick && t.pick !== 'best' ? ` [${t.pick}]` : ''}`)
const cond = (c?: Step['condition']) => !c ? '?' : `${c.type === 'not_seen' ? 'no ' : c.type === 'all_seen' ? 'all of ' : ''}${c.targets.map(tgt).join(c.type === 'all_seen' ? ' + ' : ' / ')}${c.type === 'not_seen' ? '' : ' seen'}`

function summary(s: Step): string {
  switch (s.type) {
    case 'tap': return `${tgt(s.target)}${(s.count ?? 1) > 1 ? ` ×${s.count}` : ''}`
    case 'double_tap': case 'long_press': return tgt(s.target)
    case 'drag': return `${tgt(s.from)} → ${tgt(s.to)}`
    case 'swipe': return `${tgt(s.from)} ${s.direction ? s.direction : '→ ' + tgt(s.to)}`
    case 'wait': return rng(s.seconds)
    case 'wait_for': return `${cond(s.condition)} (max ${rng(s.timeout)})`
    case 'if': return cond(s.condition)
    case 'loop': return `${s.times ? `×${s.times}` : 'forever'}${s.until ? ` until ${cond(s.until)}` : ''}`
    case 'call': return s.macro || '?'
    case 'key': return s.key ?? ''
    case 'text': return `"${s.text ?? ''}"`
    case 'log': return s.message ?? ''
    default: return ''
  }
}

export default function MacrosView() {
  const { game, vm, notify } = useStudio()
  const [list, setList] = useState<string[]>([])
  const [current, setCurrent] = useState('')
  const [macro, setMacro] = useState<Macro | null>(null)
  const [dirty, setDirty] = useState(false)
  const [running, setRunning] = useState(false)
  const [activeStep, setActiveStep] = useState('')
  const [log, setLog] = useState<LogLine[]>([])
  const since = useRef(0)
  const logRef = useRef<HTMLDivElement>(null)

  const loadList = () => api.macros(game).then(setList).catch(err => notify(err.message, true))
  useEffect(() => { loadList() }, [game])
  useEffect(() => {
    if (!current) { setMacro(null); return }
    api.macro(game, current).then(m => { setMacro({ ...emptyMacro(current), ...m }); setDirty(false) }).catch(err => notify(err.message, true))
  }, [game, current])

  useEffect(() => {
    let alive = true
    const tick = async () => {
      try {
        const s = await api.status(since.current)
        if (!alive) return
        setRunning(s.running); setActiveStep(s.running ? s.step : '')
        if (s.log.length) { since.current = s.log[s.log.length - 1].n; setLog(l => [...l, ...s.log].slice(-500)) }
      } catch { /* backend restarting */ }
    }
    tick()
    const t = window.setInterval(tick, 500)
    return () => { alive = false; window.clearInterval(t) }
  }, [])
  useEffect(() => { logRef.current?.scrollTo(0, logRef.current.scrollHeight) }, [log])

  const update = (patch: Partial<Macro>) => { setMacro(m => m && { ...m, ...patch }); setDirty(true) }

  const save = async (m = macro) => {
    if (!m) return false
    try { await api.saveMacro(game, current, m); setDirty(false); notify('Saved'); return true } catch (err) { notify((err as Error).message, true); return false }
  }

  useEffect(() => {
    const key = (e: KeyboardEvent) => { if ((e.ctrlKey || e.metaKey) && e.key === 's') { e.preventDefault(); save() } }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })

  const create = async () => {
    const name = prompt('Macro name (e.g. farm_coins)')?.trim()
    if (!name) return
    try { await api.saveMacro(game, name, emptyMacro(name)); await loadList(); setCurrent(name) } catch (err) { notify((err as Error).message, true) }
  }
  const remove = async () => {
    if (!current || !confirm(`Delete macro "${current}"?`)) return
    await api.deleteMacro(game, current); setCurrent(''); loadList()
  }
  const run = async (inline?: Macro) => {
    try {
      if (!inline && dirty && !(await save())) return
      setLog([]); await api.run(game, inline ? { inline, vm } : { macro: current, vm })
    } catch (err) { notify((err as Error).message, true) }
  }
  const testStep = (s: Step) => macro && run({ ...macro, name: `test: ${STEP_TYPES[s.type].name}`, steps: [{ ...s, enabled: true }] })

  return (
    <div className="split">
      <aside className="side">
        <button className="primary wide" onClick={create}>＋ New macro</button>
        <div className="macro-list">
          {list.map(n => (
            <div key={n} className={n === current ? 'macro-item active' : 'macro-item'} onClick={() => {
              if (dirty && !confirm('Discard unsaved changes?')) return
              setCurrent(n)
            }}>📜 {n}</div>
          ))}
          {!list.length && <div className="muted">No macros yet.</div>}
        </div>
      </aside>
      <section className="main macro-main">
        {!macro ? <div className="empty">Pick or create a macro</div> : (
          <div className="macro-editor">
            <div className="macro-head">
              <h2>{current}{dirty && <span className="dirty"> ●</span>}</h2>
              <input className="grow" placeholder="Description" value={macro.description ?? ''} onChange={e => update({ description: e.target.value })} />
              <button onClick={() => save()} disabled={!dirty} title="Ctrl+S">💾 Save</button>
              {running
                ? <button className="danger" onClick={() => api.stop()}>⏹ Stop</button>
                : <button className="primary" onClick={() => run()}>▶ Run on instance {vm}</button>}
              <button className="icon" title="Delete macro" onClick={remove}>🗑</button>
            </div>
            <div className="defaults">
              <b>Matching defaults</b>
              <Field label="Threshold" hint="How similar an item must look (0.5–0.99)">
                <Num value={macro.defaults.threshold} step={0.01} onChange={v => update({ defaults: { ...macro.defaults, threshold: v ?? 0.8 } })} />
              </Field>
              <Field label="Scale" hint="Item size range to search, relative to the saved item">
                <span className="range">
                  <Num value={macro.defaults.scale_min} step={0.1} onChange={v => update({ defaults: { ...macro.defaults, scale_min: v ?? 0.5 } })} /> to
                  <Num value={macro.defaults.scale_max} step={0.1} onChange={v => update({ defaults: { ...macro.defaults, scale_max: v ?? 2 } })} />×
                </span>
              </Field>
            </div>
            <StepList steps={macro.steps} onChange={steps => update({ steps })} active={activeStep} macros={list} onTest={testStep} running={running} />
          </div>
        )}
        <div className="log-panel">
          <div className="log-head"><b>Run log</b>{running && <span className="pulse">● running</span>}<div className="spacer" /><button className="link" onClick={() => setLog([])}>clear</button></div>
          <div className="log" ref={logRef}>
            {log.map(l => <div key={l.n} className={l.msg.startsWith('✗') || l.msg.includes(' ✗') ? 'err' : ''}><span className="muted">{l.t}</span> {l.msg}</div>)}
          </div>
        </div>
      </section>
    </div>
  )
}

type ListProps = { steps: Step[]; onChange: (s: Step[]) => void; active: string; macros: string[]; onTest: (s: Step) => void; running: boolean }

function StepList(props: ListProps) {
  const { steps, onChange } = props
  const set = (i: number, s: Step | null, extra: Step[] = []) => {
    const next = [...steps]
    if (s) next.splice(i, 1, s, ...extra); else next.splice(i, 1)
    onChange(next)
  }
  const move = (i: number, d: number) => {
    const j = i + d
    if (j < 0 || j >= steps.length) return
    const next = [...steps];[next[i], next[j]] = [next[j], next[i]]; onChange(next)
  }
  return (
    <div className="step-list">
      {steps.map((s, i) => (
        <StepCard {...props} key={s.id} step={s} index={i}
          onStep={ns => set(i, ns)} onDelete={() => set(i, null)} onDuplicate={() => set(i, s, [reId(s)])}
          onUp={() => move(i, -1)} onDown={() => move(i, 1)} />
      ))}
      <AddStep onAdd={t => onChange([...steps, newStep(t)])} />
    </div>
  )
}

function AddStep({ onAdd }: { onAdd: (t: StepType) => void }) {
  const [open, setOpen] = useState(false)
  const groups = [...new Set(Object.values(STEP_TYPES).map(t => t.group))]
  return (
    <div className="add-step">
      <button className="link" onClick={() => setOpen(o => !o)}>＋ Add step</button>
      {open && (
        <div className="add-menu" onMouseLeave={() => setOpen(false)}>
          {groups.map(g => (
            <div key={g}>
              <div className="muted small">{g}</div>
              {(Object.keys(STEP_TYPES) as StepType[]).filter(t => STEP_TYPES[t].group === g).map(t => (
                <button key={t} onClick={() => { onAdd(t); setOpen(false) }}>{STEP_TYPES[t].icon} {STEP_TYPES[t].name}</button>
              ))}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function StepCard(p: ListProps & { step: Step; index: number; onStep: (s: Step) => void; onDelete: () => void; onDuplicate: () => void; onUp: () => void; onDown: () => void }) {
  const { step: s, onStep } = p
  const [open, setOpen] = useState(true)
  const [more, setMore] = useState(false)
  const set = (patch: Partial<Step>) => onStep({ ...s, ...patch })
  const meta = STEP_TYPES[s.type]
  const child = (key: 'steps' | 'then' | 'else') => (
    <StepList {...p} steps={s[key] ?? []} onChange={steps => set({ [key]: steps })} />
  )

  return (
    <div className={`step${s.enabled === false ? ' disabled' : ''}${p.active === s.id ? ' running' : ''}`}>
      <div className="step-head" onClick={() => setOpen(o => !o)}>
        <span className="step-num">{p.index + 1}</span>
        <span className="step-icon">{meta.icon}</span>
        <b>{s.label || meta.name}</b>
        <span className="muted step-sum">{summary(s)}</span>
        {s.delay_after && (s.delay_after.max > 0) && <span className="chip">then wait {rng(s.delay_after)}</span>}
        {(s.repeat ?? 1) > 1 && <span className="chip">×{s.repeat}</span>}
        <div className="spacer" />
        <span className="step-actions" onClick={e => e.stopPropagation()}>
          <input type="checkbox" title="Enabled" checked={s.enabled !== false} onChange={e => set({ enabled: e.target.checked })} />
          <button className="icon" title="Test just this step" disabled={p.running} onClick={() => p.onTest(s)}>▶</button>
          <button className="icon" title="Move up" onClick={p.onUp}>↑</button>
          <button className="icon" title="Move down" onClick={p.onDown}>↓</button>
          <button className="icon" title="Duplicate" onClick={p.onDuplicate}>⧉</button>
          <button className="icon" title="Delete" onClick={p.onDelete}>✕</button>
        </span>
      </div>
      {open && (
        <div className="step-body">
          <StepFields s={s} set={set} macros={p.macros} />
          {s.type === 'loop' && <div className="nested"><div className="nested-label">Repeat these steps</div>{child('steps')}</div>}
          {s.type === 'if' && <>
            <div className="nested"><div className="nested-label">Then</div>{child('then')}</div>
            <div className="nested else"><div className="nested-label">Else</div>{child('else')}</div>
          </>}
          <button className="link" onClick={() => setMore(m => !m)}>{more ? '▾' : '▸'} Step options (delay, repeat, on failure, label)</button>
          {more && (
            <div className="grid-fields">
              <Field label="Label"><input value={s.label ?? ''} placeholder={meta.name} onChange={e => set({ label: e.target.value })} /></Field>
              <RangeField label="Wait after" unit="s" value={s.delay_after} onChange={delay_after => set({ delay_after })} />
              <Field label="Repeat" hint="Run this step this many times in a row"><Num value={s.repeat ?? 1} min={1} onChange={repeat => set({ repeat })} /></Field>
              <Field label="If it fails" hint="E.g. the item was not found">
                <select value={s.on_fail ?? 'continue'} onChange={e => set({ on_fail: e.target.value as Step['on_fail'] })}>
                  <option value="continue">skip and continue</option>
                  <option value="retry">retry</option>
                  <option value="stop">stop the macro</option>
                </select>
              </Field>
              {s.on_fail === 'retry' && <>
                <Field label="Retries"><Num value={s.retries ?? 3} min={1} onChange={retries => set({ retries })} /></Field>
                <RangeField label="Between retries" unit="s" value={s.retry_delay ?? { min: 1, max: 1 }} onChange={retry_delay => set({ retry_delay })} />
              </>}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function StepFields({ s, set, macros }: { s: Step; set: (p: Partial<Step>) => void; macros: string[] }) {
  switch (s.type) {
    case 'tap':
      return <>
        <TargetField label="Tap on" value={s.target} onChange={target => set({ target })} />
        <div className="grid-fields">
          <Field label="Taps" hint="Taps on each target"><Num value={s.count ?? 1} min={1} onChange={count => set({ count })} /></Field>
          <RangeField label="Between taps" unit="s" step={0.01} value={s.interval} onChange={interval => set({ interval })} />
        </div>
      </>
    case 'double_tap':
      return <TargetField label="Double tap on" value={s.target} onChange={target => set({ target })} />
    case 'long_press':
      return <>
        <TargetField label="Press on" value={s.target} onChange={target => set({ target })} />
        <div className="grid-fields"><RangeField label="Hold" unit="ms" step={50} value={s.duration_ms} onChange={duration_ms => set({ duration_ms })} /></div>
      </>
    case 'drag':
      return <>
        <TargetField label="Drag" value={s.from} onChange={from => set({ from })} />
        <TargetField label="Drop on" value={s.to} onChange={to => set({ to })} allowAll={false} />
        <div className="grid-fields"><RangeField label="Duration" unit="ms" step={50} value={s.duration_ms} onChange={duration_ms => set({ duration_ms })} /></div>
      </>
    case 'swipe':
      return <>
        <TargetField label="From" value={s.from} onChange={from => set({ from })} />
        <div className="grid-fields">
          <Field label="Direction">
            <select value={s.direction ?? ''} onChange={e => set({ direction: e.target.value as Step['direction'] })}>
              <option value="">to a target…</option><option value="up">up</option><option value="down">down</option><option value="left">left</option><option value="right">right</option>
            </select>
          </Field>
          {s.direction ? <RangeField label="Distance" unit="px" step={10} value={s.distance} onChange={distance => set({ distance })} /> : null}
          <RangeField label="Duration" unit="ms" step={50} value={s.duration_ms} onChange={duration_ms => set({ duration_ms })} />
        </div>
        {!s.direction && <TargetField label="To" value={s.to} onChange={to => set({ to })} allowAll={false} />}
      </>
    case 'wait':
      return <div className="grid-fields"><RangeField label="Wait" unit="s" value={s.seconds} onChange={seconds => set({ seconds })} /></div>
    case 'wait_for':
      return <>
        <ConditionField label="Wait until" value={s.condition} onChange={condition => set({ condition })} />
        <div className="grid-fields">
          <RangeField label="Give up after" unit="s" value={s.timeout} onChange={timeout => set({ timeout })} />
          <RangeField label="Check every" unit="s" value={s.poll} onChange={poll => set({ poll })} />
        </div>
      </>
    case 'if':
      return <ConditionField label="If" value={s.condition} onChange={condition => set({ condition })} />
    case 'loop':
      return <>
        <div className="grid-fields">
          <Field label="Times" hint="0 = no limit (use 'until' or a time limit)"><Num value={s.times ?? 0} min={0} onChange={times => set({ times })} /></Field>
          <RangeField label="Time limit" unit="s" step={10} value={s.max_seconds} onChange={max_seconds => set({ max_seconds })} hint="Stop looping after this long (0 = no limit)" />
          <Field label="Stop early">
            <input type="checkbox" checked={!!s.until} onChange={e => set({ until: e.target.checked ? { type: 'not_seen', targets: [tplTarget()] } : undefined })} />
          </Field>
        </div>
        {s.until && <ConditionField label="Stop when" value={s.until} onChange={until => set({ until })} />}
      </>
    case 'call':
      return <Field label="Macro"><select value={s.macro ?? ''} onChange={e => set({ macro: e.target.value })}>
        <option value="">— pick —</option>{macros.map(m => <option key={m}>{m}</option>)}
      </select></Field>
    case 'key':
      return <div className="grid-fields">
        <Field label="Key"><select value={s.key ?? 'back'} onChange={e => set({ key: e.target.value })}>
          {['back', 'home', 'enter', 'menu', 'app_switch', 'delete', 'escape', 'custom'].map(k => <option key={k}>{k}</option>)}
        </select></Field>
        {s.key === 'custom' && <Field label="Android keycode"><Num value={s.keycode} onChange={keycode => set({ keycode })} /></Field>}
      </div>
    case 'text':
      return <Field label="Text"><input value={s.text ?? ''} onChange={e => set({ text: e.target.value })} /></Field>
    case 'log':
      return <Field label="Message"><input value={s.message ?? ''} onChange={e => set({ message: e.target.value })} /></Field>
    case 'solve_puzzle':
      return <span className="muted">Reads the board on screen, solves it and taps the answer, using the settings in the Puzzle tab.</span>
    case 'stop':
      return <Field label="Reason"><input value={s.message ?? ''} onChange={e => set({ message: e.target.value })} /></Field>
    default:
      return null
  }
}
