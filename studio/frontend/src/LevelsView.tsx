import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import { useStudio } from './App'
import type { LevelBoard, LevelBox, LevelFile, LevelMove, SimResult } from './types'

// A level as the bot saved it (levels/<n>.json): fix its matrix, play it by hand, see the bot's plan.
const COLORS: Record<string, string> = {
  red: '#e5484d', orange: '#f5a524', yellow: '#f7d038', green: '#30a46c', cyan: '#22d3ee',
  blue: '#3b82f6', purple: '#8e4ec6', pink: '#e93d82', white: '#f1f5f9',
}
const CELL = 46
type Mode = 'edit' | 'play' | 'plan' | 'try'
type Tool = 'select' | 'block' | '.' | 'X' | '*' | '#' | 'sand'
const TOOLS: [Tool, string][] = [['select', 'Select block'], ['block', 'Paint block'], ['.', 'Path'], ['X', 'Wall'], ['*', 'Ice'], ['#', 'Box'], ['sand', 'Paint sand']]
// a box's sand picture: one letter per grain (detect.CHAR), 8 grains per cell side
const LETTER: Record<string, string> = { red: 'r', orange: 'o', yellow: 'y', green: 'g', cyan: 'c', blue: 'b', purple: 'p', pink: 'k', white: 'w', teal: 't' }
const NAME = Object.fromEntries(Object.entries(LETTER).map(([n, l]) => [l, n]))

/** A box's sand as the game shows it. drop: cells of sand drained since the start (taken off the
 * bottom of every column). onPaint: paint grains with the mouse (Edit, "Paint sand"). */
function SandPicture({ pic, drop, style, onPaint }: {
  pic: string[]; drop: number; style: React.CSSProperties; onPaint?: (i: number, j: number) => void
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const painting = useRef(false)
  const rows = pic.length, cols = pic[0]?.length ?? 0
  useEffect(() => {
    const ctx = ref.current?.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, cols, rows)
    const floor = pic.reduce((f, row, i) => (/[^.]/.test(row) ? i : f), rows - 1)
    const cut = Math.round(drop * 8)
    for (let j = 0; j < cols; j++) {
      const grains = pic.map(row => row[j]).filter(x => x !== '.')
      const left = grains.slice(0, Math.max(0, grains.length - cut))
      left.forEach((x, i) => {
        ctx.fillStyle = COLORS[NAME[x]] ?? '#888'
        ctx.fillRect(j, floor - (left.length - 1 - i), 1, 1)
      })
    }
  }, [pic, drop])
  const at = (e: React.MouseEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect()
    onPaint?.(Math.floor((e.clientY - r.top) / r.height * rows), Math.floor((e.clientX - r.left) / r.width * cols))
  }
  return (
    <canvas ref={ref} width={cols} height={rows} className="lv-sandbox lv-pic"
      style={{ ...style, pointerEvents: onPaint ? 'auto' : 'none', cursor: onPaint ? 'crosshair' : undefined }}
      onMouseDown={e => { if (!onPaint) return; e.stopPropagation(); painting.current = true; at(e) }}
      onMouseMove={e => { if (painting.current) at(e) }}
      onMouseUp={e => { e.stopPropagation(); painting.current = false }}
      onMouseLeave={() => { painting.current = false }} />
  )
}

const k = (r: number, c: number) => `${r},${c}`
const has = (cells: number[][], r: number, c: number) => cells.some(([a, b]) => a === r && b === c)

/** Boxes: groups of '#' cells that don't hang from the top row (those belong to the box above the
 * board, see `top`). A group keeps the layers of the old box it overlaps. */
function boxesOf(cells: string[], old: LevelBox[]): LevelBox[] {
  const glass = new Set<string>()
  cells.forEach((row, r) => [...row].forEach((x, c) => { if (x === '#') glass.add(k(r, c)) }))
  const hangs = (r: number, c: number) => { for (let i = 0; i < r; i++) if (!glass.has(k(i, c))) return false; return true }
  const mid = new Set([...glass].filter(s => { const [r, c] = s.split(',').map(Number); return !hangs(r, c) }))
  const out: LevelBox[] = []
  while (mid.size) {
    const first = mid.values().next().value as string
    const comp: number[][] = [], stack = [first]
    mid.delete(first)
    while (stack.length) {
      const [r, c] = stack.pop()!.split(',').map(Number)
      comp.push([r, c])
      for (const [dr, dc] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const n = k(r + dr, c + dc)
        if (mid.has(n)) { mid.delete(n); stack.push(n) }
      }
    }
    const was = old.find(b => b.cells.some(([r, c]) => has(comp, r, c)))
    const sorted = comp.sort((a, b) => a[0] - b[0] || a[1] - b[1])
    const same = was && was.cells.length === sorted.length && sorted.every(([r, c]) => has(was.cells, r, c))
    out.push({ cells: sorted, layers: was?.layers ?? [], lip: was?.lip ?? 0.42, ...(same && was.picture ? { picture: was.picture } : {}) })
  }
  return out
}

export default function LevelsView() {
  const { game, notify } = useStudio()
  const [levels, setLevels] = useState<number[]>([])
  const [n, setN] = useState<number | null>(null)
  const [file, setFile] = useState<LevelFile | null>(null)
  const [bi, setBi] = useState(0)
  const [board, setBoard] = useState<LevelBoard | null>(null)
  const [dirty, setDirty] = useState(false)
  const [mode, setMode] = useState<Mode>('edit')
  const [tool, setTool] = useState<Tool>('select')
  const [paint, setPaint] = useState('red')
  const [sel, setSel] = useState<number | null>(null)
  const [moves, setMoves] = useState<LevelMove[]>([])
  const [plan, setPlan] = useState<{ moves: LevelMove[]; done: boolean } | null>(null)
  const [step, setStep] = useState(0)
  const [sim, setSim] = useState<SimResult | null>(null)
  const [planning, setPlanning] = useState<number | null>(null)  // since when (ms) a plan is being worked out
  const [, tick] = useState(0)
  const [tstep, setTstep] = useState(0)  // Last try: drags done at the video's time
  const [trySim, setTrySim] = useState<SimResult | null>(null)
  const [noVideo, setNoVideo] = useState(false)
  const grab = useRef<{ cells: number[][]; at: number[] } | null>(null)
  const video = useRef<HTMLVideoElement>(null)
  useEffect(() => {
    if (planning === null) return
    const t = setInterval(() => tick(x => x + 1), 500)
    return () => clearInterval(t)
  }, [planning])

  useEffect(() => {
    api.levels(game).then(l => { setLevels(l); setN(l[0] ?? null) }).catch(err => notify(err.message, true))
  }, [game])
  useEffect(() => {
    if (n === null) return
    api.level(game, n).then(f => { setFile(f); setBi(0) }).catch(err => notify(err.message, true))
  }, [game, n])
  useEffect(() => {
    const b = file?.boards[bi] ?? null
    setBoard(b); setMoves(b?.moves ?? []); setDirty(false); setSel(null); setPlan(null); setStep(0); setTstep(0); setNoVideo(false)
  }, [file, bi])

  const last = board?.attempts?.at(-1) ?? null
  // the board after the moves being looked at (yours in Play, the bot's in Bot plan / Last try)
  const shown = mode === 'play' ? moves : mode === 'plan' && plan ? plan.moves.slice(0, step)
    : mode === 'try' && last ? last.moves.slice(0, tstep) : null
  useEffect(() => {
    if (!board || n === null || !shown) { setSim(null); return }
    api.simulate(game, n, board, shown).then(setSim).catch(err => notify(err.message, true))
  }, [board, mode, moves, plan, step, tstep])
  useEffect(() => {  // the whole try once, for each drag's colour and where the replica parts from it
    if (mode !== 'try' || !board || n === null || !last) { setTrySim(null); return }
    api.simulate(game, n, board, last.moves).then(setTrySim).catch(() => setTrySim(null))
  }, [mode, board, last])

  if (!levels.length) return <div className="empty">No levels saved yet: the bot saves each level's board when it starts playing it.</div>
  if (!board || n === null) return null

  const change = (b: LevelBoard) => { setBoard(b); setDirty(true); setPlan(null) }
  const save = async (b: LevelBoard = { ...board, moves }) => {
    if (!file) return
    const f = { ...file, boards: file.boards.map((x, i) => (i === bi ? { ...b, edited: true } : x)) }
    try { setFile(await api.saveLevel(game, n, f)); notify(`Level ${n} saved: the bot uses it from now on`) } catch (err) { notify((err as Error).message, true) }
  }

  // ---- editing the matrix ----
  const setCell = (r: number, c: number, ch: string) => {
    const cells = board.cells.map((row, i) => (i === r ? row.slice(0, c) + ch + row.slice(c + 1) : row))
    const blocks = ch === '.' ? board.blocks : board.blocks.map(b => ({ ...b, cells: b.cells.filter(([a, d]) => a !== r || d !== c) })).filter(b => b.cells.length)
    change({ ...board, cells, blocks, boxes: boxesOf(cells, board.boxes) })
  }
  const reveals = board.reveals ?? []
  const paintIce = (r: number, c: number) => {  // a block under the ice, out after `after` finished blocks
    const rv = reveals.map(b => ({ ...b, cells: b.cells.filter(([a, d]) => a !== r || d !== c) }))
    const i = reveals.findIndex(b => has(b.cells, r, c))
    if (i < 0) {
      const near = rv.findIndex(b => b.cells.some(([a, d]) => Math.abs(a - r) + Math.abs(d - c) === 1))
      if (near >= 0) rv[near].cells.push([r, c])
      else rv.push({ color: paint, cells: [[r, c]], axis: '', after: 1 })
    }
    change({ ...board, reveals: rv.filter(b => b.cells.length) })
  }
  const paintBlock = (r: number, c: number) => {
    if (board.cells[r][c] === '*') return paintIce(r, c)
    if (board.cells[r][c] !== '.') return
    const blocks = board.blocks.map(b => ({ ...b, cells: [...b.cells] }))
    if (sel !== null && blocks[sel] && has(blocks[sel].cells, r, c)) {
      blocks[sel].cells = blocks[sel].cells.filter(([a, d]) => a !== r || d !== c)
    } else {
      blocks.forEach(b => { b.cells = b.cells.filter(([a, d]) => a !== r || d !== c) })
      if (sel !== null && blocks[sel]) blocks[sel].cells.push([r, c])
      else { blocks.push({ color: paint, cells: [[r, c]], axis: '' }); setSel(blocks.length - 1) }
    }
    const kept = blocks.filter(b => b.cells.length)
    if (kept.length !== blocks.length) setSel(null)
    change({ ...board, blocks: kept })
  }
  const resize = (rows: number, cols: number) => {
    if (rows < 1 || cols < 1) return
    const cells = Array.from({ length: rows }, (_, r) => (board.cells[r] ?? '').padEnd(cols, '.').slice(0, cols))
    const blocks = board.blocks.map(b => ({ ...b, cells: b.cells.filter(([r, c]) => r < rows && c < cols) })).filter(b => b.cells.length)
    const top = Array.from({ length: cols }, (_, c) => board.top[c] ?? [])
    change({ ...board, rows, cols, cells, blocks, top, boxes: boxesOf(cells, board.boxes) })
  }
  const setTop = (c: number, color: string) => {
    const top = board.top.map((t, i) => (i !== c ? t : color ? [[color, t[0]?.[1] || 1000] as [string, number], ...t.slice(1).filter(x => x[0] !== color)] : []))
    change({ ...board, top })
  }
  const setLayers = (i: number, layers: [string, number][]) =>
    change({ ...board, boxes: board.boxes.map((b, j) => (j === i ? { ...b, layers } : b)) })
  const paintSand = (bx: number, i: number, j: number) => {  // a 2x2 brush; the box's layers then come from the picture
    const ch = paint === 'empty' ? '.' : LETTER[paint] ?? '.'
    setBoard(prev => {  // (from the latest board: mouse moves come faster than renders)
      const b = prev?.boxes[bx]
      if (!prev || !b?.picture) return prev
      const picture = b.picture.map((row, y) => (y < i || y > i + 1 ? row
        : [...row].map((x, z) => (z >= j && z <= j + 1 ? ch : x)).join('')))
      return { ...prev, boxes: prev.boxes.map((x, y) => (y === bx ? { ...x, picture, layers: [] } : x)) }
    })
    setDirty(true); setPlan(null)
  }
  const newPicture = (bx: number) => {  // a picture to paint, from the box's layers
    const b = board.boxes[bx], rs = b.cells.map(x => x[0]), cs = b.cells.map(x => x[1])
    const h = (Math.max(...rs) - Math.min(...rs) + 1) * 8, w = (Math.max(...cs) - Math.min(...cs) + 1) * 8
    const rows: string[] = Array(h).fill('.'.repeat(w))
    let y = h - 1 - Math.round((b.lip ?? 0.42) * 8)
    for (const [color, t] of b.layers) for (let n = 0; n < Math.round(t * 8) && y >= 0; n++) rows[y--] = (LETTER[color] ?? '.').repeat(w)
    change({ ...board, boxes: board.boxes.map((x, i) => (i === bx ? { ...x, picture: rows } : x)) })
  }

  // ---- mouse on the board ----
  const cellAt = (e: React.MouseEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect()
    return [Math.floor((e.clientY - r.top) / CELL), Math.floor((e.clientX - r.left) / CELL)]
  }
  const blocksNow = sim?.blocks ?? board.blocks
  const down = (e: React.MouseEvent) => {
    const [r, c] = cellAt(e)
    if (r < 0 || c < 0 || r >= board.rows || c >= board.cols) return
    if (mode === 'edit') {
      const i = board.blocks.findIndex(b => has(b.cells, r, c))
      if (tool === 'select') setSel(i >= 0 ? i : null)
      else if (tool === 'block') paintBlock(r, c)
      else setCell(r, c, tool)
    } else if (mode === 'play') {
      const b = blocksNow.find(b => has(b.cells, r, c))
      grab.current = b ? { cells: b.cells, at: [r, c] } : null
    }
  }
  const up = async (e: React.MouseEvent) => {
    const g = grab.current
    grab.current = null
    if (mode !== 'play' || !g) return
    const [r, c] = cellAt(e)
    const to = [r - g.at[0], c - g.at[1]]
    if (!to[0] && !to[1]) return
    const more = [...moves, { cells: g.cells, to }]
    const res = await api.simulate(game, n, board, more)
    if (res.error) notify(`Can't go there: ${res.error.replace(/^move \d+: /, '')}`, true)
    else setMoves(more)
  }

  // ---- drawing ----
  const layersNow = sim?.layers ?? board.boxes.map(b => b.layers)
  const total = (l: [string, number][]) => l.reduce((s, [, t]) => s + Math.max(t, 0), 0)
  const next = mode === 'plan' && plan ? plan.moves[step] : mode === 'try' && last ? last.moves[tstep] ?? null : null
  const target = next ? next.cells.map(([r, c]) => [r + next.to[0], c + next.to[1]]) : []
  const boxStyle = (b: LevelBox, layers: [string, number][]) => {
    const rs = b.cells.map(x => x[0]), cs = b.cells.map(x => x[1])
    const r0 = Math.min(...rs), r1 = Math.max(...rs), c0 = Math.min(...cs), c1 = Math.max(...cs)
    let y = (b.lip ?? 0.42) * CELL
    const stops = [`transparent 0 ${y}px`]
    for (const [color, h] of layers) {
      if (h <= 0) continue
      stops.push(`${COLORS[color] ?? '#888'} ${y}px ${y + h * CELL}px`)
      y += h * CELL
    }
    stops.push(`transparent ${y}px`)
    return { left: c0 * CELL, top: r0 * CELL, width: (c1 - c0 + 1) * CELL, height: (r1 - r0 + 1) * CELL, background: `linear-gradient(to top, ${stops.join(', ')})` }
  }
  const colorList = Object.keys(COLORS)
  const sideBorder = (cells: number[][], r: number, c: number) => ({
    borderTopWidth: has(cells, r - 1, c) ? 0 : 3, borderBottomWidth: has(cells, r + 1, c) ? 0 : 3,
    borderLeftWidth: has(cells, r, c - 1) ? 0 : 3, borderRightWidth: has(cells, r, c + 1) ? 0 : 3,
  })

  return (
    <div className="split">
      <aside className="side">
        <div className="row">
          <label className="inline">Level
            <select value={n} onChange={e => setN(Number(e.target.value))}>{levels.map(l => <option key={l} value={l}>{l}</option>)}</select>
          </label>
          {file && file.boards.length > 1 && (
            <select value={bi} onChange={e => setBi(Number(e.target.value))}>{file.boards.map((_, i) => <option key={i} value={i}>board {i + 1}</option>)}</select>
          )}
          {board.edited && <span className="chip" title="The bot uses this board instead of its own read">edited</span>}
        </div>
        <div className="seg lv-modes">
          {(['edit', 'play', 'plan', 'try'] as Mode[]).map(m => (
            <button key={m} className={m === mode ? 'primary' : ''} onClick={() => setMode(m)}>{{ edit: 'Edit', play: 'Play', plan: 'Bot plan', try: 'Last try' }[m]}</button>
          ))}
        </div>

        {mode === 'edit' && <>
          <div className="lv-tools">
            {TOOLS.map(([t, label]) => <button key={t} className={t === tool ? 'tool active' : 'tool'} onClick={() => setTool(t)}>{label}</button>)}
          </div>
          {tool === 'block' && sel === null && (
            <label className="inline">New block colour
              <select value={paint} onChange={e => setPaint(e.target.value)}>{colorList.map(c => <option key={c}>{c}</option>)}</select>
            </label>
          )}
          {tool === 'sand' && <>
            <label className="inline">Sand colour
              <select value={paint} onChange={e => setPaint(e.target.value)}>
                {colorList.map(c => <option key={c}>{c}</option>)}<option value="empty">no sand</option>
              </select>
            </label>
            <div className="muted small">Paint the box's sand like the game shows it. Its layers are worked out from the picture when you save.</div>
          </>}
          {sel !== null && board.blocks[sel] && (
            <div className="lv-panel">
              <div className="row"><b>Block {sel + 1}</b><span className="spacer" /><button className="link" onClick={() => setSel(null)}>done</button></div>
              <label className="inline">Colour
                <select value={board.blocks[sel].color} onChange={e => change({ ...board, blocks: board.blocks.map((b, i) => (i === sel ? { ...b, color: e.target.value } : b)) })}>
                  {colorList.map(c => <option key={c}>{c}</option>)}
                </select>
              </label>
              <label className="inline">Moves
                <select value={board.blocks[sel].axis} onChange={e => change({ ...board, blocks: board.blocks.map((b, i) => (i === sel ? { ...b, axis: e.target.value } : b)) })}>
                  <option value="">any way</option><option value="h">sideways only</option><option value="v">up and down only</option>
                </select>
              </label>
              <div className="muted small">With "Paint block", click cells to add them to this block or take them off.</div>
              <button className="danger" onClick={() => { change({ ...board, blocks: board.blocks.filter((_, i) => i !== sel) }); setSel(null) }}>Delete block</button>
            </div>
          )}
          <div className="row">
            <label className="inline">Rows <input type="number" value={board.rows} style={{ width: 52 }} onChange={e => resize(Number(e.target.value), board.cols)} /></label>
            <label className="inline">Cols <input type="number" value={board.cols} style={{ width: 52 }} onChange={e => resize(board.rows, Number(e.target.value))} /></label>
          </div>
          {board.boxes.map((b, i) => (
            <div key={i} className="lv-panel">
              <b>Box {i + 1}: sand from the bottom up</b>
              {b.picture && !b.layers.length && <div className="muted small">From the picture you painted: save to see the layers.</div>}
              {!b.picture && <button className="link" onClick={() => newPicture(i)}>Paint this box's sand as a picture</button>}
              {b.layers.map(([color, h], j) => (
                <div key={j} className="row">
                  <select value={color} onChange={e => setLayers(i, b.layers.map((l, x) => (x === j ? [e.target.value, l[1]] : l)))}>
                    {colorList.map(c => <option key={c}>{c}</option>)}
                  </select>
                  <input type="number" step={0.05} min={0} value={h} style={{ width: 70 }} title="height, in cells"
                    onChange={e => setLayers(i, b.layers.map((l, x) => (x === j ? [l[0], Number(e.target.value)] : l)))} />
                  <button className="icon" title="Move down" disabled={!j} onClick={() => { const l = [...b.layers]; [l[j - 1], l[j]] = [l[j], l[j - 1]]; setLayers(i, l) }}>↓</button>
                  <button className="icon" title="Remove" onClick={() => setLayers(i, b.layers.filter((_, x) => x !== j))}>✕</button>
                </div>
              ))}
              <button className="link" onClick={() => setLayers(i, [...b.layers, ['blue', 0.2]])}>+ layer on top</button>
            </div>
          ))}
          {reveals.map((b, i) => (
            <div key={`rv${i}`} className="lv-panel">
              <b>Under the ice: block {i + 1}</b>
              <div className="row">
                <select value={b.color} onChange={e => change({ ...board, reveals: reveals.map((x, j) => (j === i ? { ...x, color: e.target.value } : x)) })}>
                  {colorList.map(c => <option key={c}>{c}</option>)}
                </select>
                <label className="inline">out after
                  <input type="number" min={0} value={b.after} style={{ width: 52 }}
                    onChange={e => change({ ...board, reveals: reveals.map((x, j) => (j === i ? { ...x, after: Number(e.target.value) } : x)) })} />
                  finished</label>
                <button className="icon" title="Remove" onClick={() => change({ ...board, reveals: reveals.filter((_, j) => j !== i) })}>✕</button>
              </div>
            </div>
          ))}
          <div className="muted small">Paint block on ice cells to mark the block hidden under it.</div>
          <button className="primary" disabled={!dirty} onClick={() => save()}>Save level {n}</button>
        </>}

        {mode === 'play' && <>
          <div className="muted small">Drag a block to where it should go. Each move is checked: it needs a free way there.</div>
          <ol className="lv-moves">
            {moves.map((m, i) => (
              <li key={i}>{sim?.steps[i]?.color} at {m.cells[0].join(',')} by {m.to.join(', ')}{sim?.steps[i]?.filled ? ' ✓ fills' : ''}</li>
            ))}
          </ol>
          <div className="row wrap">
            <button disabled={!moves.length} onClick={() => setMoves(moves.slice(0, -1))}>Undo</button>
            <button disabled={!moves.length} onClick={() => setMoves([])}>Clear</button>
            <button className="primary" onClick={() => save({ ...board, moves })}>Save my moves</button>
          </div>
          <div className="muted small">Saved moves open this level the next time the bot plays it.</div>
          {board.solution && <button onClick={() => setMoves(board.solution!.moves)}>Show the bot's winning queue ({board.solution.moves.length} drags, {board.solution.seconds} s)</button>}
          {board.attempts?.length ? <button onClick={() => setMoves(board.attempts!.at(-1)!.moves)}>
            Show the last try ({board.attempts.at(-1)!.moves.length} drags, {board.attempts.at(-1)!.won ? 'won' : 'lost'})</button> : null}
        </>}

        {mode === 'plan' && <>
          <div className="muted small">Works out the bot's plan for the whole level on this board as it is here (your edits included):
            the same search the bot runs before its first drag, while the game's clock still waits. It can take up to 45 s.</div>
          <button className="primary" disabled={planning !== null} onClick={() => {
            setPlanning(Date.now())
            api.levelPlan(game, n, board).then(p => { setPlan(p); setStep(0) }).catch(err => notify(err.message, true)).finally(() => setPlanning(null))
          }}>
            {planning !== null ? `Planning… ${Math.round((Date.now() - planning) / 1000)} s` : 'Plan this board'}
          </button>
          {plan && <>
            <div>{plan.moves.length} drags{plan.done ? ', clears the board' : ', does not clear the board'}</div>
            <input className="wide" type="range" min={0} max={plan.moves.length} value={step} onChange={e => setStep(Number(e.target.value))} />
            <div className="row">
              <button disabled={!step} onClick={() => setStep(step - 1)}>◀</button>
              <span>after {step} of {plan.moves.length}</span>
              <button disabled={step >= plan.moves.length} onClick={() => setStep(step + 1)}>▶</button>
            </div>
            <div className="muted small">The dashed outline is where the next drag goes.</div>
            <button onClick={() => { setMoves(plan.moves.slice(0, step)); setMode('play') }}>Take the first {step} as my moves</button>
          </>}
        </>}
        {mode === 'try' && (!last ? <div className="muted small">No try saved for this board yet. The bot films every try from now on.</div> : <>
          <div>{last.won ? 'Won' : 'Lost'} in {last.seconds} s, {last.moves.length} drags</div>
          <div className="muted small">Click a drag to see the video and the board just before it. The dashed outline is where it went.</div>
          <ol className="lv-moves">
            {last.moves.map((m, i) => (
              <li key={i} className={i === tstep ? 'lv-cur' : ''} onClick={() => {
                setTstep(i)
                if (video.current && m.t !== undefined) video.current.currentTime = Math.max(0, m.t - 0.3)
              }}>
                {m.t !== undefined ? `${m.t.toFixed(1)} s · ` : ''}{trySim?.steps[i]?.color ?? 'block'} at {m.cells[0].join(',')} by {m.to.join(', ')}
              </li>
            ))}
          </ol>
          {trySim?.error && <div className="muted small">The replica parts from the game at {trySim.error.split(':')[0]}: the board or its sand needs a fix there.</div>}
          <button onClick={() => { setMoves(last.moves.slice(0, tstep).map(({ cells, to }) => ({ cells, to }))); setMode('play') }}>
            Take the {tstep} drags before this one as my moves</button>
        </>)}
        {sim?.error && <div className="lv-error">{sim.error}</div>}
      </aside>

      <section className="main pad">
        <div className="lv-wrap">
          <div>
            <div className="lv-top" style={{ width: board.cols * CELL }}>
              {Array.from({ length: board.cols }, (_, c) => {
                const color = board.top[c]?.[0]?.[0] ?? ''
                return mode === 'edit'
                  ? <select key={c} value={color} title="Sand in the box above this column (lowest)" onChange={e => setTop(c, e.target.value)}>
                    <option value="">–</option>{colorList.map(x => <option key={x}>{x}</option>)}
                  </select>
                  : <div key={c} className="lv-sand" style={{ background: COLORS[color] ?? 'transparent' }} />
              })}
            </div>
            <div className="lv-board" style={{ width: board.cols * CELL, height: board.rows * CELL }} onMouseDown={down} onMouseUp={up}>
              {board.cells.flatMap((row, r) => [...row].map((x, c) => (
                <div key={k(r, c)} className={`lv-cell t${{ '.': 'path', X: 'wall', '*': 'ice', '#': 'box' }[x] ?? 'path'}`}
                  style={{ left: c * CELL, top: r * CELL, width: CELL, height: CELL }}>{x === '*' ? '❄' : ''}</div>
              )))}
              {board.boxes.map((b, i) => {
                const st = boxStyle(b, layersNow[i] ?? b.layers)
                return b.picture?.length
                  ? <SandPicture key={i} pic={b.picture} style={{ left: st.left, top: st.top, width: st.width, height: st.height }}
                    drop={b.layers.length && layersNow[i] ? Math.max(0, total(b.layers) - total(layersNow[i])) : 0}
                    onPaint={mode === 'edit' && tool === 'sand' ? (y, x) => paintSand(i, y, x) : undefined} />
                  : <div key={i} className="lv-sandbox" style={st} />
              })}
              {blocksNow.map((b, i) => b.cells.map(([r, c]) => (
                <div key={`${i}:${k(r, c)}`} className={`lv-block${mode === 'edit' && i === sel ? ' sel' : ''}`}
                  style={{ left: c * CELL, top: r * CELL, width: CELL, height: CELL, background: COLORS[b.color] ?? '#888', ...sideBorder(b.cells, r, c) }}>
                  {b.axis === 'h' ? '↔' : b.axis === 'v' ? '↕' : ''}
                </div>
              )))}
              {reveals.filter(rv => !blocksNow.some(b => b.cells.length === rv.cells.length && rv.cells.every(([r, c]) => has(b.cells, r, c))))
                .map((rv, i) => rv.cells.map(([r, c], j) => (
                  <div key={`rv${i}:${k(r, c)}`} className="lv-block lv-hidden"
                    style={{ left: c * CELL, top: r * CELL, width: CELL, height: CELL, background: COLORS[rv.color] ?? '#888', ...sideBorder(rv.cells, r, c) }}>
                    {j ? '' : rv.after}
                  </div>
                )))}
              {next && next.cells.map(([r, c]) => <div key={`f${k(r, c)}`} className="lv-from" style={{ left: c * CELL, top: r * CELL, width: CELL, height: CELL }} />)}
              {target.map(([r, c]) => <div key={`t${k(r, c)}`} className="lv-target" style={{ left: c * CELL, top: r * CELL, width: CELL, height: CELL }} />)}
            </div>
          </div>
          {mode === 'try' && last?.video && !noVideo
            ? <video ref={video} className="lv-screen" src={api.levelVideo(game, n)} controls onError={() => setNoVideo(true)}
              onTimeUpdate={e => { const t = e.currentTarget.currentTime; setTstep(last.moves.filter(m => (m.t ?? 0) <= t).length) }} />
            : <img className="lv-screen" src={api.levelImage(game, n)} alt={`level ${n} at its start`} title="The screen the bot read this level from" />}
        </div>
      </section>
    </div>
  )
}
