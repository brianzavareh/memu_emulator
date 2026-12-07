import { useEffect, useRef, useState, type ReactNode } from 'react'
import { api } from './api'
import { useStudio } from './App'
import type { Condition, Pick, Range, Target } from './types'

export const tplTarget = (template = ''): Target => ({ kind: 'template', template, pick: 'best' })
export const pointTarget = (): Target => ({ kind: 'point', x: 0, y: 0 })

export function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return <label className="field" title={hint}><span>{label}</span>{children}</label>
}

export function Num({ value, onChange, step = 1, min, width = 70, placeholder }: {
  value: number | undefined; onChange: (v: number | undefined) => void; step?: number; min?: number; width?: number; placeholder?: string
}) {
  return <input type="number" style={{ width }} step={step} min={min} value={value ?? ''} placeholder={placeholder}
    onChange={e => onChange(e.target.value === '' ? undefined : Number(e.target.value))} />
}

/** min–max range; the bot picks a random value in it every time. */
export function RangeField({ label, value, onChange, unit, step = 0.1, hint }: {
  label: string; value: Range | undefined; onChange: (v: Range) => void; unit: string; step?: number; hint?: string
}) {
  const v = value ?? { min: 0, max: 0 }
  return (
    <Field label={label} hint={hint ?? 'A random value between min and max is used each time'}>
      <span className="range">
        <Num value={v.min} step={step} min={0} onChange={n => onChange({ ...v, min: n ?? 0, max: Math.max(v.max, n ?? 0) })} />
        <span>to</span>
        <Num value={v.max} step={step} min={0} onChange={n => onChange({ ...v, max: n ?? 0 })} />
        <span className="unit">{unit}</span>
      </span>
    </Field>
  )
}

export function TemplateSelect({ value, onChange }: { value?: string; onChange: (v: string) => void }) {
  const { game, templates, templatesVersion } = useStudio()
  return (
    <span className="tpl-select">
      {value && <span className="checker mini"><img src={api.templateUrl(game, value, templatesVersion)} /></span>}
      <select value={value ?? ''} onChange={e => onChange(e.target.value)}>
        <option value="">— pick an item —</option>
        {templates.map(t => <option key={t.name}>{t.name}</option>)}
      </select>
    </span>
  )
}

const PICKS: Record<Pick, string> = {
  best: 'Best match', all: 'All matches', random: 'Random match', left: 'Left-most', right: 'Right-most', top: 'Top-most', bottom: 'Bottom-most',
}

export function TargetField({ label, value, onChange, allowPoint = true, allowAll = true }: {
  label: string; value: Target | undefined; onChange: (t: Target) => void; allowPoint?: boolean; allowAll?: boolean
}) {
  const t = value ?? tplTarget()
  const [open, setOpen] = useState(false)
  const [picking, setPicking] = useState<'point' | 'region' | null>(null)
  const set = (patch: Partial<Target>) => onChange({ ...t, ...patch })
  return (
    <div className="target">
      <div className="target-row">
        <span className="target-label">{label}</span>
        {allowPoint && (
          <span className="seg small">
            <button className={t.kind === 'template' ? 'active' : ''} onClick={() => onChange({ ...tplTarget(), ...t, kind: 'template' })}>Item</button>
            <button className={t.kind === 'point' ? 'active' : ''} onClick={() => onChange({ x: 0, y: 0, ...t, kind: 'point' })}>Point</button>
          </span>
        )}
        {t.kind === 'template' ? <>
          <TemplateSelect value={t.template} onChange={template => set({ template })} />
          <select value={t.pick ?? 'best'} onChange={e => set({ pick: e.target.value as Pick })} title="Which match to use when several are on screen">
            {(Object.keys(PICKS) as Pick[]).filter(p => allowAll || p !== 'all').map(p => <option key={p} value={p}>{PICKS[p]}</option>)}
          </select>
        </> : <>
          x <Num value={t.x} onChange={x => set({ x: x ?? 0 })} /> y <Num value={t.y} onChange={y => set({ y: y ?? 0 })} />
          <button onClick={() => setPicking('point')}>🎯 Pick</button>
        </>}
        <button className="link" onClick={() => setOpen(o => !o)}>{open ? '▾ less' : '▸ more'}</button>
      </div>
      {open && (
        <div className="target-adv">
          {t.kind === 'template' && <>
            <Field label="Threshold" hint="How similar a match must be (0.5–0.99). Empty = macro default.">
              <Num value={t.threshold} step={0.01} placeholder="default" onChange={threshold => set({ threshold })} />
            </Field>
            <Field label="Scale" hint="Size range to search, relative to the saved item. Empty = macro default.">
              <span className="range">
                <Num value={t.scale_min} step={0.1} placeholder="min" onChange={scale_min => set({ scale_min })} /> to
                <Num value={t.scale_max} step={0.1} placeholder="max" onChange={scale_max => set({ scale_max })} />×
              </span>
            </Field>
            <RangeField label="Wait to appear" unit="s" value={t.timeout} onChange={timeout => set({ timeout })}
              hint="Keep looking for up to this long before the step counts as failed" />
            <Field label="Search area" hint="Only look inside this part of the screen (faster, fewer false matches)">
              <span>
                {t.region ? `${t.region.join(', ')} ` : 'whole screen '}
                <button onClick={() => setPicking('region')}>Pick</button>
                {t.region && <button onClick={() => set({ region: null })}>Clear</button>}
              </span>
            </Field>
          </>}
          <Field label="Offset" hint="Tap this many pixels away from the found centre">
            <span className="range">x <Num value={t.offset_x} onChange={offset_x => set({ offset_x })} /> y <Num value={t.offset_y} onChange={offset_y => set({ offset_y })} /></span>
          </Field>
          <Field label="Random jitter" hint="Randomly move each tap up to this many pixels (looks more human)">
            <span className="range"><Num value={t.jitter} min={0} onChange={jitter => set({ jitter })} /> px</span>
          </Field>
        </div>
      )}
      {picking && <ScreenPicker mode={picking} onClose={() => setPicking(null)} onPick={v => {
        if (picking === 'point') set({ x: v[0], y: v[1] }); else set({ region: v })
        setPicking(null)
      }} />}
    </div>
  )
}

export function ConditionField({ label, value, onChange }: { label: string; value: Condition | undefined; onChange: (c: Condition) => void }) {
  const c = value ?? { type: 'seen', targets: [tplTarget()] }
  return (
    <div className="condition">
      <div className="target-row">
        <span className="target-label">{label}</span>
        <select value={c.type} onChange={e => onChange({ ...c, type: e.target.value as Condition['type'] })}>
          <option value="seen">any of these is on screen</option>
          <option value="all_seen">all of these are on screen</option>
          <option value="not_seen">none of these is on screen</option>
        </select>
        <button onClick={() => onChange({ ...c, targets: [...c.targets, tplTarget()] })}>＋ item</button>
      </div>
      {c.targets.map((t, i) => (
        <div key={i} className="cond-item">
          <TargetField label="" value={t} allowPoint={false} allowAll={false}
            onChange={nt => onChange({ ...c, targets: c.targets.map((x, j) => (j === i ? nt : x)) })} />
          {c.targets.length > 1 && <button className="icon" onClick={() => onChange({ ...c, targets: c.targets.filter((_, j) => j !== i) })}>✕</button>}
        </div>
      ))}
    </div>
  )
}

/** Modal: click a screenshot to pick a point, or drag to pick a region. */
export function ScreenPicker({ mode, onPick, onClose }: { mode: 'point' | 'region'; onPick: (v: number[]) => void; onClose: () => void }) {
  const { game, vm, notify } = useStudio()
  const [shots, setShots] = useState<string[]>([])
  const [shot, setShot] = useState('')
  const [drag, setDrag] = useState<number[] | null>(null)
  const imgRef = useRef<HTMLImageElement>(null)
  useEffect(() => { api.screenshots(game).then(s => { setShots(s); setShot(s[0] ?? '') }) }, [game])

  const capture = async () => {
    try { const r = await api.capture(game, vm); setShots(s => [r.name, ...s]); setShot(r.name) } catch (err) { notify((err as Error).message, true) }
  }
  const toImg = (e: React.MouseEvent) => {
    const im = imgRef.current!, r = im.getBoundingClientRect()
    return [Math.round(((e.clientX - r.left) / r.width) * im.naturalWidth), Math.round(((e.clientY - r.top) / r.height) * im.naturalHeight)]
  }
  const box = drag && [Math.min(drag[0], drag[2]), Math.min(drag[1], drag[3]), Math.abs(drag[2] - drag[0]), Math.abs(drag[3] - drag[1])]
  const im = imgRef.current
  const pct = (v: number, of?: number) => `${(v / (of || 1)) * 100}%`

  return (
    <div className="modal-bg" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <div className="row">
          <b>{mode === 'point' ? 'Click the spot to tap' : 'Drag to mark the search area'}</b>
          <select value={shot} onChange={e => setShot(e.target.value)}>{shots.map(s => <option key={s}>{s}</option>)}</select>
          <button onClick={capture}>📸 New screenshot</button>
          <div className="spacer" />
          {mode === 'region' && box && box[2] > 2 && <button className="primary" onClick={() => onPick(box)}>Use area</button>}
          <button onClick={onClose}>Cancel</button>
        </div>
        {shot ? (
          <div className="picker-img" onMouseDown={e => { e.preventDefault(); const p = toImg(e); setDrag([...p, ...p]) }}
            onMouseMove={e => { if (e.buttons && drag) setDrag([drag[0], drag[1], ...toImg(e)]) }}
            onMouseUp={e => { if (mode === 'point') onPick(toImg(e)) }}>
            <img ref={imgRef} src={api.screenshotUrl(game, shot)} draggable={false} />
            {mode === 'region' && box && im && (
              <div className="box best" style={{ left: pct(box[0], im.naturalWidth), top: pct(box[1], im.naturalHeight), width: pct(box[2], im.naturalWidth), height: pct(box[3], im.naturalHeight) }} />
            )}
          </div>
        ) : <div className="empty">Take a screenshot first</div>}
      </div>
    </div>
  )
}
