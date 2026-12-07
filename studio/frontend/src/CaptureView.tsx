import { useEffect, useState } from 'react'
import { api } from './api'
import { useStudio } from './App'
import MaskEditor from './MaskEditor'

export default function CaptureView() {
  const { game, vm, notify } = useStudio()
  const [shots, setShots] = useState<string[]>([])
  const [current, setCurrent] = useState<string>('')
  const [busy, setBusy] = useState(false)

  const load = (select?: string) =>
    api.screenshots(game).then(list => {
      setShots(list)
      setCurrent(c => select ?? (list.includes(c) ? c : list[0] ?? ''))
    }).catch(err => notify(err.message, true))

  useEffect(() => { load() }, [game])

  const capture = async () => {
    setBusy(true)
    try { load((await api.capture(game, vm)).name) } catch (err) { notify((err as Error).message, true) } finally { setBusy(false) }
  }

  const importFile = async (file: File) => {
    const data = await new Promise<string>(res => { const r = new FileReader(); r.onload = () => res(r.result as string); r.readAsDataURL(file) })
    try { load((await api.upload(game, file.name.replace(/[^\w\- .]/g, '_'), data)).name) } catch (err) { notify((err as Error).message, true) }
  }

  const remove = async (name: string) => {
    if (!confirm(`Delete screenshot ${name}?`)) return
    await api.deleteScreenshot(game, name)
    load()
  }

  return (
    <div className="split">
      <aside className="side">
        <button className="primary wide" onClick={capture} disabled={busy}>{busy ? 'Capturing…' : '📸 Capture from BlueStacks'}</button>
        <label className="button wide">📂 Import image
          <input type="file" accept="image/*" hidden onChange={e => e.target.files?.[0] && importFile(e.target.files[0])} />
        </label>
        <div className="shot-list">
          {shots.map(s => (
            <div key={s} className={s === current ? 'shot active' : 'shot'} onClick={() => setCurrent(s)}>
              <img src={api.screenshotUrl(game, s)} loading="lazy" />
              <div className="shot-name">{s}<button className="icon" title="Delete" onClick={e => { e.stopPropagation(); remove(s) }}>🗑</button></div>
            </div>
          ))}
          {!shots.length && <div className="muted">No screenshots yet. Capture one from BlueStacks or import an image.</div>}
        </div>
      </aside>
      <section className="main">
        {current ? <MaskEditor key={current} screenshot={current} /> : <div className="empty">Pick a screenshot</div>}
      </section>
    </div>
  )
}
