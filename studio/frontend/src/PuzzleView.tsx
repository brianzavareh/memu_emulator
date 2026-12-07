import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import { useStudio } from './App'
import { Field, Num, RangeField, ScreenPicker } from './fields'
import type { Board, Move, PuzzleConfig } from './types'

type Mark = 'board' | null

export default function PuzzleView() {
  const { game, vm, notify } = useStudio()
  const [cfg, setCfg] = useState<PuzzleConfig | null>(null)
  const [dirty, setDirty] = useState(false)
  const [shots, setShots] = useState<string[]>([])
  const [shot, setShot] = useState('')
  const [liveImg, setLiveImg] = useState<string | null>(null)
  const [size, setSize] = useState({ w: 1, h: 1 })
  const [mark, setMark] = useState<Mark>(null)
  const [drag, setDrag] = useState<number[] | null>(null)
  const [board, setBoard] = useState<Board | null>(null)
  const [moves, setMoves] = useState<Move[] | null>(null)
  const [busy, setBusy] = useState('')
  const [pickButton, setPickButton] = useState<string | null>(null)
  const [newButton, setNewButton] = useState('')
  const imgRef = useRef<HTMLImageElement>(null)

  useEffect(() => {
    api.puzzleConfig(game).then(c => { setCfg(c); setDirty(false) }).catch(err => notify(err.message, true))
    api.screenshots(game).then(s => { setShots(s); setShot(s[0] ?? '') })
  }, [game])

  if (!cfg) return null
  const set = (patch: Partial<PuzzleConfig>) => { setCfg({ ...cfg, ...patch }); setDirty(true); setMoves(null) }
  const save = async (c = cfg) => {
    try { await api.savePuzzleConfig(game, c); setDirty(false); return true } catch (err) { notify((err as Error).message, true); return false }
  }
  const act = async (label: string, fn: () => Promise<void>) => {
    setBusy(label)
    try { if (dirty && !(await save())) return; await fn() } catch (err) { notify((err as Error).message, true) } finally { setBusy('') }
  }

  const read = () => act('Reading…', async () => {
    const r = await api.puzzleRead(game, { screenshot: liveImg ? null : shot, vm })
    if (r.image) setLiveImg('data:image/png;base64,' + r.image)
    setBoard(r.board); setMoves(null)
  })
  const solve = () => act('Solving…', async () => {
    if (!board) return
    const r = await api.puzzleSolve(game, board)
    setMoves(r.moves)
    notify(`Solved in ${r.ms} ms: ${r.moves.length} moves`)
  })
  const play = (withMoves: boolean) => act('Starting…', async () => {
    await api.run(game, {
      vm, inline: {
        name: withMoves ? 'play solution' : 'solve puzzle', defaults: { threshold: 0.8, scale_min: 0.5, scale_max: 2 },
        steps: [{ id: 'p', type: 'solve_puzzle', ...(withMoves && moves ? { moves } : {}) }],
      },
    })
    notify('Running: see the run log in the Macros tab')
  })
  const goLive = () => act('Capturing…', async () => {
    const r = await api.capture(game, vm)
    setShots(s => [r.name, ...s]); setShot(r.name); setLiveImg(null)
  })

  // ---- board marking on the image ----
  const toImg = (e: React.MouseEvent) => {
    const im = imgRef.current!, r = im.getBoundingClientRect()
    return [Math.round(((e.clientX - r.left) / r.width) * im.naturalWidth), Math.round(((e.clientY - r.top) / r.height) * im.naturalHeight)]
  }
  const rect = drag ? [Math.min(drag[0], drag[2]), Math.min(drag[1], drag[3]), Math.abs(drag[2] - drag[0]), Math.abs(drag[3] - drag[1])] : cfg.board
  const scaled = rect && cfg.screen && !drag
    ? [rect[0] * size.w / cfg.screen[0], rect[1] * size.h / cfg.screen[1], rect[2] * size.w / cfg.screen[0], rect[3] * size.h / cfg.screen[1]]
    : rect
  const pct = (v: number, of: number) => `${(v / of) * 100}%`
  const src = liveImg ?? (shot ? api.screenshotUrl(game, shot) : '')

  const value = (r: number, c: number) => moves?.find(m => m.cell && m.cell[0] === r && m.cell[1] === c)?.value

  return (
    <div className="split">
      <aside className="side puzzle-side">
        <h3>Board settings</h3>
        <div className="grid-fields col">
          <Field label="Rows"><Num value={cfg.rows} min={1} onChange={v => set({ rows: v ?? 9 })} /></Field>
          <Field label="Columns"><Num value={cfg.cols} min={1} onChange={v => set({ cols: v ?? 9 })} /></Field>
          <Field label="Read numbers (OCR)"><input type="checkbox" checked={cfg.read_digits} onChange={e => set({ read_digits: e.target.checked })} /></Field>
          <Field label="Read colours / regions"><input type="checkbox" checked={cfg.read_colors} onChange={e => set({ read_colors: e.target.checked })} /></Field>
          {cfg.read_colors && <Field label="Colour tolerance" hint="Higher = more similar colours merge into one region">
            <Num value={cfg.color_tolerance} min={1} onChange={v => set({ color_tolerance: v ?? 22 })} />
          </Field>}
          <Field label="Cell edge ignored" hint="Fraction of each cell edge skipped when reading (avoids grid lines)">
            <Num value={cfg.inset} step={0.02} min={0} onChange={v => set({ inset: v ?? 0.18 })} />
          </Field>
          <Field label="Solver">
            <select value={cfg.solver} onChange={e => set({ solver: e.target.value as PuzzleConfig['solver'] })}>
              <option value="sudoku">Sudoku</option>
              <option value="crowns">Crowns / Queens</option>
              <option value="custom">Custom (solver.py in game folder)</option>
            </select>
          </Field>
          <Field label="Taps per cell" hint="For moves without a button, e.g. 2 to place a crown"><Num value={cfg.taps} min={1} onChange={v => set({ taps: v ?? 1 })} /></Field>
          <RangeField label="Between moves" unit="s" step={0.01} value={cfg.move_delay} onChange={move_delay => set({ move_delay })} />
        </div>
        <h3 style={{ marginTop: 14 }}>Buttons</h3>
        <p className="muted small">Name them like the solver's answers, e.g. "1"–"9" for a number pad.</p>
        {Object.entries(cfg.buttons).map(([name, pt]) => (
          <div key={name} className="row small">
            <b style={{ minWidth: 40 }}>{name}</b><span className="muted">({pt[0]}, {pt[1]})</span>
            <div className="spacer" />
            <button className="icon" onClick={() => setPickButton(name)}>🎯</button>
            <button className="icon" onClick={() => { const b = { ...cfg.buttons }; delete b[name]; set({ buttons: b }) }}>✕</button>
          </div>
        ))}
        <div className="row" style={{ marginTop: 6 }}>
          <input placeholder="name" value={newButton} onChange={e => setNewButton(e.target.value)} style={{ width: 80 }} />
          <button disabled={!newButton.trim()} onClick={() => setPickButton(newButton.trim())}>🎯 Pick</button>
          <button title="Add buttons 1-9 at once (pick each one after)" onClick={() => {
            const b = { ...cfg.buttons }; for (let i = 1; i <= 9; i++) b[String(i)] ??= [0, 0]; set({ buttons: b })
          }}>1–9</button>
        </div>
        <button className="primary wide" style={{ marginTop: 14 }} disabled={!dirty} onClick={() => save()}>💾 Save settings</button>
      </aside>
      <section className="main pad">
        <div className="row wrap">
          <select value={liveImg ? '' : shot} onChange={e => { setShot(e.target.value); setLiveImg(null) }}>
            {liveImg && <option value="">📡 Live screen</option>}
            {shots.map(s => <option key={s}>{s}</option>)}
          </select>
          <button onClick={goLive}>📸 New screenshot</button>
          <button className={mark ? 'primary' : ''} onClick={() => setMark(mark ? null : 'board')}>{mark ? 'Drag over the board…' : '⬚ Mark board'}</button>
          <div className="spacer" />
          <button onClick={read} disabled={!!busy || !cfg.board}>🔎 Read board</button>
          <button onClick={solve} disabled={!!busy || !board}>🧠 Solve</button>
          <button className="primary" onClick={() => play(true)} disabled={!!busy || !moves} title="Tap this solution on the device">▶ Play solution</button>
          <button onClick={() => play(false)} disabled={!!busy || !cfg.board} title="Read the live screen, solve and play in one go">⚡ Live solve & play</button>
          {busy && <span className="muted">{busy}</span>}
        </div>
        <div className="puzzle-body">
          {src ? (
            <div className={mark ? 'picker-img marking' : 'picker-img'}
              onMouseDown={e => { if (!mark) return; e.preventDefault(); const p = toImg(e); setDrag([...p, ...p]) }}
              onMouseMove={e => { if (mark && drag && e.buttons) setDrag([drag[0], drag[1], ...toImg(e)]) }}
              onMouseUp={() => {
                if (!mark || !drag || !rect || rect[2] < 10) { setDrag(null); return }
                set({ board: rect, screen: [size.w, size.h] }); setDrag(null); setMark(null); setBoard(null)
              }}>
              <div className="img-stage">
              <img ref={imgRef} src={src} draggable={false} onLoad={e => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
              {scaled && (
                <div className="board-box" style={{ left: pct(scaled[0], size.w), top: pct(scaled[1], size.h), width: pct(scaled[2], size.w), height: pct(scaled[3], size.h),
                  gridTemplateColumns: `repeat(${cfg.cols}, 1fr)`, gridTemplateRows: `repeat(${cfg.rows}, 1fr)` }}>
                  {Array.from({ length: cfg.rows * cfg.cols }, (_, i) => {
                    const v = value(Math.floor(i / cfg.cols), i % cfg.cols)
                    return <div key={i} className="board-cell">{v !== undefined && <span>{v}</span>}</div>
                  })}
                </div>
              )}
              {Object.entries(cfg.buttons).map(([name, pt]) => cfg.screen && (
                <div key={name} className="btn-dot" style={{ left: pct(pt[0] * size.w / cfg.screen[0], size.w), top: pct(pt[1] * size.h / cfg.screen[1], size.h) }}>{name}</div>
              ))}
              </div>
            </div>
          ) : <div className="empty">Take a screenshot of the puzzle first</div>}
          {board && (
            <div className="board-read">
              <h3>Board read (click a number to fix it)</h3>
              <table className="board-table"><tbody>
                {Array.from({ length: board.rows }, (_, r) => (
                  <tr key={r}>{Array.from({ length: board.cols }, (_, c) => {
                    const color = board.colors ? board.palette[board.colors[r][c]] : undefined
                    const d = board.digits?.[r][c]
                    const v = value(r, c)
                    return (
                      <td key={c} style={{ background: color }}>
                        {board.digits
                          ? <input value={d ?? ''} onChange={e => {
                            const n = e.target.value.replace(/\D/g, '')
                            const digits = board.digits!.map(row => [...row]); digits[r][c] = n ? Number(n) : null
                            setBoard({ ...board, digits }); setMoves(null)
                          }} />
                          : board.colors && <span className="muted small">{board.colors[r][c]}</span>}
                        {v !== undefined && <span className="sol">{v}</span>}
                      </td>
                    )
                  })}</tr>
                ))}
              </tbody></table>
              {board.colors && <p className="muted small">{board.palette.length} colours / regions found</p>}
            </div>
          )}
        </div>
      </section>
      {pickButton && <ScreenPicker mode="point" onClose={() => setPickButton(null)} onPick={pt => {
        set({ buttons: { ...cfg.buttons, [pickButton]: pt }, screen: cfg.screen ?? [size.w, size.h] })
        setPickButton(null); setNewButton('')
      }} />}
    </div>
  )
}
