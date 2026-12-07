import { useEffect, useState } from 'react'
import { api } from './api'
import { useStudio } from './App'
import type { Match } from './types'

export default function TemplatesView() {
  const { game, vm, templates, templatesVersion, refreshTemplates, notify } = useStudio()
  const [selected, setSelected] = useState('')
  const [shots, setShots] = useState<string[]>([])
  const [shot, setShot] = useState('')  // '' = live
  const [threshold, setThreshold] = useState(0.8)
  const [scaleMin, setScaleMin] = useState(0.5)
  const [scaleMax, setScaleMax] = useState(2)
  const [result, setResult] = useState<{ matches: Match[]; ms: number; src: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const [imgSize, setImgSize] = useState({ w: 1, h: 1 })

  useEffect(() => { api.screenshots(game).then(s => { setShots(s); setShot(s[0] ?? '') }) }, [game])
  useEffect(() => { if (!templates.some(t => t.name === selected)) setSelected(templates[0]?.name ?? '') }, [templates])

  const test = async () => {
    if (!selected) return
    setBusy(true)
    try {
      const r = await api.match(game, { template: selected, screenshot: shot || null, vm, threshold, scale_min: scaleMin, scale_max: scaleMax })
      setResult({ matches: r.matches, ms: r.ms, src: r.image ? 'data:image/png;base64,' + r.image : api.screenshotUrl(game, shot) })
    } catch (err) { notify((err as Error).message, true) } finally { setBusy(false) }
  }

  const remove = async (name: string) => {
    if (!confirm(`Delete item "${name}"?`)) return
    await api.deleteTemplate(game, name)
    refreshTemplates()
  }

  const pct = (v: number, of: number) => `${(v / of) * 100}%`

  return (
    <div className="split">
      <aside className="side">
        <h3>Items ({templates.length})</h3>
        <div className="tpl-grid">
          {templates.map(t => (
            <div key={t.name} className={t.name === selected ? 'tpl active' : 'tpl'} onClick={() => setSelected(t.name)}>
              <div className="checker thumb"><img src={api.templateUrl(game, t.name, templatesVersion)} /></div>
              <div className="tpl-name">{t.name}</div>
              <div className="muted small">{t.w}×{t.h}</div>
              <button className="icon del" title="Delete" onClick={e => { e.stopPropagation(); remove(t.name) }}>🗑</button>
            </div>
          ))}
          {!templates.length && <div className="muted">No items yet. Use the Capture tab to cut some out.</div>}
        </div>
      </aside>
      <section className="main pad">
        <div className="row wrap">
          <label className="inline">Find
            <select value={selected} onChange={e => setSelected(e.target.value)}>{templates.map(t => <option key={t.name}>{t.name}</option>)}</select>
          </label>
          <label className="inline">in
            <select value={shot} onChange={e => setShot(e.target.value)}>
              <option value="">📡 Live screen (instance {vm})</option>
              {shots.map(s => <option key={s}>{s}</option>)}
            </select>
          </label>
          <label className="inline" title="How similar a match must be (1 = identical)">Threshold
            <input type="range" min={0.5} max={0.99} step={0.01} value={threshold} onChange={e => setThreshold(+e.target.value)} /> {threshold.toFixed(2)}
          </label>
          <label className="inline" title="Size range to search, relative to the saved item">Scale
            <input type="number" step={0.1} min={0.1} value={scaleMin} onChange={e => setScaleMin(+e.target.value)} style={{ width: 60 }} />–
            <input type="number" step={0.1} min={0.1} value={scaleMax} onChange={e => setScaleMax(+e.target.value)} style={{ width: 60 }} />×
          </label>
          <button className="primary" onClick={test} disabled={busy || !selected}>{busy ? 'Searching…' : '🔍 Test match'}</button>
        </div>
        {result && (
          <>
            <p className="muted">{result.matches.length} match{result.matches.length === 1 ? '' : 'es'} in {result.ms} ms
              {result.matches[0] && <> · best score {result.matches[0].score.toFixed(3)} at {result.matches[0].scale.toFixed(2)}× · tap point ({result.matches[0].cx}, {result.matches[0].cy})</>}
            </p>
            <div className="match-view">
              <img src={result.src} onLoad={e => setImgSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
              {result.matches.map((m, i) => (
                <div key={i} className={i === 0 ? 'box best' : 'box'} style={{ left: pct(m.x, imgSize.w), top: pct(m.y, imgSize.h), width: pct(m.w, imgSize.w), height: pct(m.h, imgSize.h) }}>
                  <span>{m.score.toFixed(2)}</span>
                </div>
              ))}
            </div>
          </>
        )}
      </section>
    </div>
  )
}
