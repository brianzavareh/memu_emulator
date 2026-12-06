import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { useStudio } from './App'

type Tool = 'grabcut' | 'sam' | 'wand' | 'lasso' | 'polygon' | 'brush' | 'eraser' | 'pan'
type Mode = 'new' | 'add' | 'sub'
type Pt = { x: number; y: number }
type PromptPt = Pt & { label: number }

const TOOLS: { id: Tool; icon: string; name: string; key: string; help: string }[] = [
  { id: 'grabcut', icon: '✨', name: 'Quick grab', key: 'g', help: 'Drag a box around the item, then click inside (left = object, right = background) to refine. Enter = done.' },
  { id: 'sam', icon: '🧠', name: 'Smart grab (SAM)', key: 's', help: 'Click the item (left = object, right = background) or drag a box. Best for complicated shapes. Enter = done.' },
  { id: 'wand', icon: '🪄', name: 'Magic wand', key: 'w', help: 'Click a colour to select similar pixels. Shift = add, Alt = subtract.' },
  { id: 'lasso', icon: '➰', name: 'Lasso', key: 'l', help: 'Draw freehand around an area. Shift = add, Alt = subtract.' },
  { id: 'polygon', icon: '⬠', name: 'Polygon', key: 'p', help: 'Click points along the border, click the first point / double-click / Enter to close.' },
  { id: 'brush', icon: '🖌', name: 'Brush', key: 'b', help: 'Paint to add to the selection. [ and ] change size.' },
  { id: 'eraser', icon: '🧽', name: 'Eraser', key: 'e', help: 'Paint to remove from the selection. [ and ] change size.' },
  { id: 'pan', icon: '✋', name: 'Pan', key: 'h', help: 'Drag to move. Tip: hold Space or the middle mouse button with any tool.' },
]

const newCanvas = (w: number, h: number) => Object.assign(document.createElement('canvas'), { width: w, height: h })
const ctx2d = (c: HTMLCanvasElement) => c.getContext('2d', { willReadFrequently: true })!
const loadImage = (src: string) => new Promise<HTMLImageElement>((res, rej) => {
  const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src
})

export default function MaskEditor({ screenshot }: { screenshot: string }) {
  const { game, notify, refreshTemplates, templates } = useStudio()
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const wrapRef = useRef<HTMLDivElement>(null)
  const img = useRef<HTMLImageElement | null>(null)
  const mask = useRef(newCanvas(1, 1))
  const overlay = useRef(newCanvas(1, 1))
  const scratch = useRef(newCanvas(1, 1))
  const view = useRef({ zoom: 1, x: 0, y: 0 })
  const undo = useRef<ImageData[]>([])
  const redo = useRef<ImageData[]>([])
  const prompt = useRef<{ rect: number[] | null; points: PromptPt[]; base: ImageData | null; mode: Mode }>({ rect: null, points: [], base: null, mode: 'add' })
  const gesture = useRef<{ kind: 'pan' | 'rect' | 'lasso' | 'brush'; start: Pt; last: Pt; pts: Pt[]; mode: Mode; sx: number; sy: number; vx: number; vy: number } | null>(null)
  const poly = useRef<Pt[]>([])
  const cursor = useRef<Pt | null>(null)
  const space = useRef(false)
  const frame = useRef(0)

  const [tool, setTool] = useState<Tool>('grabcut')
  const [mode, setMode] = useState<Mode>('add')
  const [brush, setBrush] = useState(14)
  const [tolerance, setTolerance] = useState(24)
  const [contiguous, setContiguous] = useState(true)
  const [busy, setBusy] = useState(false)
  const [zoomPct, setZoomPct] = useState(100)
  const [name, setName] = useState('')
  const [preview, setPreview] = useState<{ url: string; w: number; h: number } | null>(null)
  const [samOk, setSamOk] = useState<boolean | null>(null)
  const [hasPrompt, setHasPrompt] = useState(false)
  const previewTimer = useRef(0)

  useEffect(() => { api.info().then(i => setSamOk(i.sam_available)).catch(() => setSamOk(false)) }, [])

  // ---- drawing ------------------------------------------------------------
  const draw = useCallback(() => {
    cancelAnimationFrame(frame.current)
    frame.current = requestAnimationFrame(() => {
      const c = canvasRef.current, im = img.current
      if (!c) return
      const ctx = c.getContext('2d')!
      const dpr = window.devicePixelRatio || 1
      const { zoom, x, y } = view.current
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      ctx.fillStyle = '#15171c'
      ctx.fillRect(0, 0, c.width, c.height)
      if (!im) return
      ctx.setTransform(dpr * zoom, 0, 0, dpr * zoom, dpr * x, dpr * y)
      ctx.imageSmoothingEnabled = zoom < 2
      ctx.drawImage(im, 0, 0)
      ctx.drawImage(overlay.current, 0, 0)
      // screen-space overlays
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      const S = (p: Pt) => ({ x: p.x * zoom + x, y: p.y * zoom + y })
      ctx.lineWidth = 1.5
      const p = prompt.current
      const rect = gesture.current?.kind === 'rect'
        ? [Math.min(gesture.current.start.x, gesture.current.last.x), Math.min(gesture.current.start.y, gesture.current.last.y),
          Math.abs(gesture.current.last.x - gesture.current.start.x), Math.abs(gesture.current.last.y - gesture.current.start.y)]
        : p.rect
      if (rect) {
        const a = S({ x: rect[0], y: rect[1] })
        ctx.setLineDash([6, 4]); ctx.strokeStyle = '#ffd400'
        ctx.strokeRect(a.x, a.y, rect[2] * zoom, rect[3] * zoom); ctx.setLineDash([])
      }
      for (const pt of p.points) {
        const a = S(pt)
        ctx.fillStyle = pt.label ? '#22c55e' : '#ef4444'
        ctx.beginPath(); ctx.arc(a.x, a.y, 6, 0, Math.PI * 2); ctx.fill()
        ctx.strokeStyle = '#fff'; ctx.stroke()
        ctx.fillStyle = '#fff'; ctx.font = 'bold 11px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
        ctx.fillText(pt.label ? '+' : '−', a.x, a.y + 0.5)
      }
      const path = gesture.current?.kind === 'lasso' ? gesture.current.pts : poly.current
      if (path.length) {
        ctx.strokeStyle = '#ffd400'; ctx.beginPath()
        path.forEach((pt, i) => { const a = S(pt); if (i) ctx.lineTo(a.x, a.y); else ctx.moveTo(a.x, a.y) })
        if (tool === 'polygon' && cursor.current) { const a = S(cursor.current); ctx.lineTo(a.x, a.y) }
        ctx.stroke()
        if (tool === 'polygon') for (const pt of path) { const a = S(pt); ctx.fillStyle = '#ffd400'; ctx.fillRect(a.x - 3, a.y - 3, 6, 6) }
      }
      if ((tool === 'brush' || tool === 'eraser') && cursor.current) {
        const a = S(cursor.current)
        ctx.strokeStyle = tool === 'brush' ? '#22c55e' : '#ef4444'
        ctx.beginPath(); ctx.arc(a.x, a.y, Math.max(1, (brush / 2) * zoom), 0, Math.PI * 2); ctx.stroke()
      }
    })
  }, [tool, brush])

  useEffect(draw, [draw])

  const updatePreview = useCallback(() => {
    window.clearTimeout(previewTimer.current)
    previewTimer.current = window.setTimeout(() => {
      const m = mask.current, im = img.current
      if (!im) return
      const d = ctx2d(m).getImageData(0, 0, m.width, m.height).data
      let x0 = m.width, y0 = m.height, x1 = -1, y1 = -1
      for (let y = 0; y < m.height; y++) {
        const row = y * m.width * 4
        for (let x = 0; x < m.width; x++) {
          if (d[row + x * 4 + 3] > 127) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y }
        }
      }
      if (x1 < 0) { setPreview(null); return }
      const w = x1 - x0 + 1, h = y1 - y0 + 1
      const out = newCanvas(w, h), o = ctx2d(out)
      o.drawImage(im, -x0, -y0)
      o.globalCompositeOperation = 'destination-in'
      o.drawImage(m, -x0, -y0)
      setPreview({ url: out.toDataURL(), w, h })
    }, 200)
  }, [])

  const maskChanged = useCallback(() => {
    const m = mask.current, o = overlay.current, s = scratch.current
    const oc = ctx2d(o), sc = ctx2d(s)
    // dim everything outside the selection
    oc.globalCompositeOperation = 'source-over'
    oc.clearRect(0, 0, o.width, o.height)
    oc.fillStyle = 'rgba(0,0,0,0.55)'; oc.fillRect(0, 0, o.width, o.height)
    oc.globalCompositeOperation = 'destination-out'; oc.drawImage(m, 0, 0)
    // light tint inside
    sc.globalCompositeOperation = 'source-over'; sc.clearRect(0, 0, s.width, s.height); sc.drawImage(m, 0, 0)
    sc.globalCompositeOperation = 'source-in'; sc.fillStyle = 'rgba(80,170,255,0.22)'; sc.fillRect(0, 0, s.width, s.height)
    oc.globalCompositeOperation = 'source-over'; oc.drawImage(s, 0, 0)
    // 1px border just outside the selection
    sc.globalCompositeOperation = 'source-over'; sc.clearRect(0, 0, s.width, s.height)
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) sc.drawImage(m, dx, dy)
    sc.globalCompositeOperation = 'destination-out'; sc.drawImage(m, 0, 0)
    sc.globalCompositeOperation = 'source-in'; sc.fillStyle = '#00e5ff'; sc.fillRect(0, 0, s.width, s.height)
    oc.drawImage(s, 0, 0)
    sc.globalCompositeOperation = 'source-over'
    draw()
    updatePreview()
  }, [draw, updatePreview])

  // ---- mask editing ----------------------------------------------------------
  const snapshot = () => ctx2d(mask.current).getImageData(0, 0, mask.current.width, mask.current.height)
  const pushUndo = () => {
    undo.current.push(snapshot())
    if (undo.current.length > 40) undo.current.shift()
    redo.current = []
  }
  const restore = (d: ImageData) => { ctx2d(mask.current).putImageData(d, 0, 0); maskChanged() }

  const paint = (m: Mode, fn: (c: CanvasRenderingContext2D) => void) => {
    const c = ctx2d(mask.current)
    if (m === 'new') c.clearRect(0, 0, mask.current.width, mask.current.height)
    c.globalCompositeOperation = m === 'sub' ? 'destination-out' : 'source-over'
    c.fillStyle = c.strokeStyle = '#fff'
    fn(c)
    c.globalCompositeOperation = 'source-over'
    maskChanged()
  }

  const grayToAlpha = async (b64: string) => {
    const im = await loadImage('data:image/png;base64,' + b64)
    const c = newCanvas(im.width, im.height), cx = ctx2d(c)
    cx.drawImage(im, 0, 0)
    const d = cx.getImageData(0, 0, c.width, c.height)
    for (let i = 0; i < d.data.length; i += 4) { d.data[i + 3] = d.data[i]; d.data[i] = d.data[i + 1] = d.data[i + 2] = 255 }
    cx.putImageData(d, 0, 0)
    return c
  }

  const commitPrompt = () => {
    prompt.current = { rect: null, points: [], base: null, mode }
    setHasPrompt(false)
    draw()
  }
  const cancelPrompt = () => {
    if (prompt.current.base) restore(prompt.current.base)
    commitPrompt()
  }

  const runAuto = async (method: 'grabcut' | 'sam') => {
    const p = prompt.current
    if (!p.rect && !p.points.length) return
    setBusy(true)
    try {
      const r = await api.segment(game, { screenshot, method, rect: p.rect, points: p.points })
      const alpha = await grayToAlpha(r.mask)
      if (p.base) ctx2d(mask.current).putImageData(p.base, 0, 0)
      paint(p.mode, c => c.drawImage(alpha, 0, 0))
    } catch (err) { notify((err as Error).message, true) } finally { setBusy(false) }
  }

  const runWand = async (pt: Pt, m: Mode) => {
    setBusy(true)
    try {
      const r = await api.segment(game, { screenshot, method: 'wand', points: [{ ...pt, label: 1 }], tolerance, contiguous })
      const alpha = await grayToAlpha(r.mask)
      pushUndo()
      paint(m, c => c.drawImage(alpha, 0, 0))
    } catch (err) { notify((err as Error).message, true) } finally { setBusy(false) }
  }

  const fillPath = (pts: Pt[], m: Mode) => {
    if (pts.length < 3) return
    pushUndo()
    paint(m, c => { c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(p.x, p.y) : c.moveTo(p.x, p.y))); c.closePath(); c.fill() })
  }

  const closePolygon = (m: Mode = mode) => { fillPath(poly.current, m); poly.current = []; draw() }

  const op = (name: 'undo' | 'redo' | 'invert' | 'all' | 'clear' | 'grow' | 'shrink') => {
    commitPrompt()
    const m = mask.current, W = m.width, H = m.height
    if (name === 'undo' || name === 'redo') {
      const from = name === 'undo' ? undo.current : redo.current, to = name === 'undo' ? redo.current : undo.current
      const d = from.pop(); if (!d) return
      to.push(snapshot()); restore(d); return
    }
    pushUndo()
    if (name === 'clear') return paint('new', () => {})
    if (name === 'all') return paint('add', c => c.fillRect(0, 0, W, H))
    const s = scratch.current, sc = ctx2d(s)
    const invert = () => {
      sc.clearRect(0, 0, W, H); sc.fillStyle = '#fff'; sc.fillRect(0, 0, W, H)
      sc.globalCompositeOperation = 'destination-out'; sc.drawImage(m, 0, 0); sc.globalCompositeOperation = 'source-over'
      paint('new', c => c.drawImage(s, 0, 0))
    }
    const grow = () => {
      sc.clearRect(0, 0, W, H)
      for (const [dx, dy] of [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]]) sc.drawImage(m, dx, dy)
      paint('new', c => c.drawImage(s, 0, 0))
    }
    if (name === 'invert') invert()
    if (name === 'grow') grow()
    if (name === 'shrink') { invert(); grow(); invert() }
  }

  // ---- view --------------------------------------------------------------------
  const fit = useCallback(() => {
    const im = img.current, w = wrapRef.current
    if (!im || !w) return
    const zoom = Math.min(w.clientWidth / im.width, w.clientHeight / im.height) * 0.96
    view.current = { zoom, x: (w.clientWidth - im.width * zoom) / 2, y: (w.clientHeight - im.height * zoom) / 2 }
    setZoomPct(Math.round(zoom * 100)); draw()
  }, [draw])

  const zoomAt = (factor: number, sx: number, sy: number) => {
    const v = view.current
    const zoom = Math.min(40, Math.max(0.05, v.zoom * factor))
    view.current = { zoom, x: sx - ((sx - v.x) * zoom) / v.zoom, y: sy - ((sy - v.y) * zoom) / v.zoom }
    setZoomPct(Math.round(zoom * 100)); draw()
  }

  useEffect(() => {
    let alive = true
    loadImage(api.screenshotUrl(game, screenshot)).then(im => {
      if (!alive) return
      img.current = im
      for (const c of [mask, overlay, scratch]) c.current = newCanvas(im.width, im.height)
      undo.current = []; redo.current = []
      commitPrompt(); maskChanged(); fit()
    }).catch(() => notify('Could not load screenshot', true))
    return () => { alive = false }
  }, [game, screenshot]) // eslint-disable-line

  useEffect(() => {
    const c = canvasRef.current!, w = wrapRef.current!
    const ro = new ResizeObserver(() => {
      const dpr = window.devicePixelRatio || 1
      c.width = w.clientWidth * dpr; c.height = w.clientHeight * dpr
      c.style.width = w.clientWidth + 'px'; c.style.height = w.clientHeight + 'px'
      draw()
    })
    ro.observe(w)
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      const r = c.getBoundingClientRect()
      zoomAt(Math.pow(1.0015, -e.deltaY), e.clientX - r.left, e.clientY - r.top)
    }
    c.addEventListener('wheel', wheel, { passive: false })
    return () => { ro.disconnect(); c.removeEventListener('wheel', wheel) }
  }, [draw]) // eslint-disable-line

  // ---- pointer -------------------------------------------------------------------
  const toImage = (e: React.PointerEvent | React.MouseEvent): Pt => {
    const r = canvasRef.current!.getBoundingClientRect(), v = view.current
    return { x: (e.clientX - r.left - v.x) / v.zoom, y: (e.clientY - r.top - v.y) / v.zoom }
  }
  const modeFor = (e: { shiftKey: boolean; altKey: boolean }): Mode => (e.shiftKey ? 'add' : e.altKey ? 'sub' : mode)
  const clampPt = (p: Pt): Pt => ({ x: Math.round(Math.min(Math.max(p.x, 0), mask.current.width - 1)), y: Math.round(Math.min(Math.max(p.y, 0), mask.current.height - 1)) })

  const onPointerDown = (e: React.PointerEvent) => {
    if (busy || !img.current) return
    canvasRef.current!.setPointerCapture(e.pointerId)
    const p = toImage(e)
    const base = { start: p, last: p, pts: [p], mode: modeFor(e), sx: e.clientX, sy: e.clientY, vx: view.current.x, vy: view.current.y }
    if (e.button === 1 || space.current || tool === 'pan') { gesture.current = { kind: 'pan', ...base }; return }
    if (tool === 'grabcut' || tool === 'sam') {
      if (e.button === 2) { addPromptPoint(p, 0, e); return }
      gesture.current = { kind: 'rect', ...base }
    } else if (tool === 'lasso') gesture.current = { kind: 'lasso', ...base }
    else if (tool === 'brush' || tool === 'eraser') {
      pushUndo()
      const m: Mode = tool === 'eraser' || e.altKey ? 'sub' : 'add'
      gesture.current = { kind: 'brush', ...base, mode: m }
      paint(m, c => { c.beginPath(); c.arc(p.x, p.y, brush / 2, 0, Math.PI * 2); c.fill() })
    } else if (tool === 'wand') runWand(clampPt(p), modeFor(e))
    else if (tool === 'polygon') {
      const first = poly.current[0]
      if (first && poly.current.length >= 3 && Math.hypot(first.x - p.x, first.y - p.y) * view.current.zoom < 9) closePolygon(modeFor(e))
      else { poly.current.push(p); draw() }
    }
  }

  const onPointerMove = (e: React.PointerEvent) => {
    const p = toImage(e)
    cursor.current = p
    const g = gesture.current
    if (g?.kind === 'pan') {
      view.current = { ...view.current, x: g.vx + e.clientX - g.sx, y: g.vy + e.clientY - g.sy }
    } else if (g?.kind === 'lasso') g.pts.push(p)
    else if (g?.kind === 'brush') {
      const a = g.last
      paint(g.mode, c => { c.lineWidth = brush; c.lineCap = c.lineJoin = 'round'; c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(p.x, p.y); c.stroke() })
    }
    if (g) g.last = p
    draw()
  }

  const addPromptPoint = (p: Pt, label: number, e: { shiftKey: boolean; altKey: boolean }) => {
    startPrompt(e)
    prompt.current.points.push({ ...clampPt(p), label })
    runAuto(tool as 'grabcut' | 'sam')
  }
  const startPrompt = (e: { shiftKey: boolean; altKey: boolean }) => {
    if (prompt.current.base) return
    pushUndo()
    prompt.current = { rect: null, points: [], base: snapshot(), mode: modeFor(e) }
    setHasPrompt(true)
  }

  const onPointerUp = (e: React.PointerEvent) => {
    const g = gesture.current
    gesture.current = null
    if (!g) return
    if (g.kind === 'rect') {
      const a = clampPt(g.start), b = clampPt(g.last)
      const w = Math.abs(b.x - a.x), h = Math.abs(b.y - a.y)
      if (w * view.current.zoom > 5 && h * view.current.zoom > 5) {
        startPrompt(e)
        prompt.current.rect = [Math.min(a.x, b.x), Math.min(a.y, b.y), w, h]
        runAuto(tool as 'grabcut' | 'sam')
      } else addPromptPoint(g.start, e.altKey ? 0 : 1, e)
    } else if (g.kind === 'lasso') fillPath(g.pts, g.mode)
    draw()
  }

  // ---- keyboard ------------------------------------------------------------------
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, textarea, select')) return
      const k = e.key.toLowerCase()
      if (e.ctrlKey || e.metaKey) {
        if (k === 'z') { e.preventDefault(); op(e.shiftKey ? 'redo' : 'undo') }
        else if (k === 'y') { e.preventDefault(); op('redo') }
        else if (k === 'i') { e.preventDefault(); op('invert') }
        else if (k === 'd') { e.preventDefault(); op('clear') }
        else if (k === 'a') { e.preventDefault(); op('all') }
        return
      }
      if (e.key === ' ') { space.current = true; e.preventDefault() }
      else if (e.key === 'Enter') { if (poly.current.length) closePolygon(); else commitPrompt() }
      else if (e.key === 'Escape') { if (poly.current.length) { poly.current = []; draw() } else cancelPrompt() }
      else if (e.key === '[') setBrush(b => Math.max(1, Math.round(b / 1.25)))
      else if (e.key === ']') setBrush(b => Math.min(400, Math.round(b * 1.25 + 1)))
      else if (k === 'f') fit()
      else if (k === '1') { const w = wrapRef.current!; zoomAt(1 / view.current.zoom, w.clientWidth / 2, w.clientHeight / 2) }
      else {
        const t = TOOLS.find(t => t.key === k)
        if (t) switchTool(t.id)
      }
    }
    const up = (e: KeyboardEvent) => { if (e.key === ' ') space.current = false }
    window.addEventListener('keydown', down); window.addEventListener('keyup', up)
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up) }
  })

  const switchTool = (t: Tool) => { commitPrompt(); poly.current = []; setTool(t) }

  // ---- save --------------------------------------------------------------------------
  const save = async (overwrite = false) => {
    const n = name.trim()
    if (!/^[\w][\w\- .]{0,63}$/.test(n)) return notify('Give the item a name (letters, numbers, - _ .)', true)
    if (!preview) return notify('Select something first', true)
    if (!overwrite && templates.some(t => t.name === n) && !confirm(`Replace the existing "${n}"?`)) return
    try {
      await api.saveTemplate(game, { name: n, screenshot, mask: mask.current.toDataURL('image/png'), overwrite: true })
      refreshTemplates()
      notify(`Saved "${n}" (${preview.w}×${preview.h})`)
    } catch (err) { notify((err as Error).message, true) }
  }

  const info = TOOLS.find(t => t.id === tool)!
  const autoTool = tool === 'grabcut' || tool === 'sam'

  return (
    <div className="editor">
      <div className="toolbar">
        {TOOLS.map(t => (
          <button key={t.id} className={t.id === tool ? 'tool active' : 'tool'} title={`${t.name} (${t.key.toUpperCase()})`}
            disabled={t.id === 'sam' && samOk === false} onClick={() => switchTool(t.id)}>
            <span>{t.icon}</span><small>{t.name}</small>
          </button>
        ))}
      </div>
      <div className="optionbar">
        <div className="seg" title="Selection mode. Shift = add, Alt = subtract while clicking.">
          {(['new', 'add', 'sub'] as Mode[]).map(m => (
            <button key={m} className={m === mode ? 'active' : ''} onClick={() => setMode(m)}>{{ new: 'New', add: '＋ Add', sub: '− Subtract' }[m]}</button>
          ))}
        </div>
        {(tool === 'brush' || tool === 'eraser') && (
          <label className="inline">Size <input type="range" min={1} max={200} value={brush} onChange={e => setBrush(+e.target.value)} /> {brush}px</label>
        )}
        {tool === 'wand' && <>
          <label className="inline">Tolerance <input type="range" min={0} max={120} value={tolerance} onChange={e => setTolerance(+e.target.value)} /> {tolerance}</label>
          <label className="inline"><input type="checkbox" checked={contiguous} onChange={e => setContiguous(e.target.checked)} /> Contiguous</label>
        </>}
        {autoTool && hasPrompt && <>
          <button className="primary" onClick={commitPrompt}>✓ Done (Enter)</button>
          <button onClick={cancelPrompt}>✕ Cancel (Esc)</button>
        </>}
        {tool === 'polygon' && poly.current.length > 0 && <button className="primary" onClick={() => closePolygon()}>Close shape</button>}
        <div className="spacer" />
        <button onClick={() => op('undo')} title="Undo (Ctrl+Z)">↶</button>
        <button onClick={() => op('redo')} title="Redo (Ctrl+Shift+Z)">↷</button>
        <button onClick={() => op('grow')} title="Grow selection by 1px">Grow</button>
        <button onClick={() => op('shrink')} title="Shrink selection by 1px">Shrink</button>
        <button onClick={() => op('invert')} title="Invert (Ctrl+I)">Invert</button>
        <button onClick={() => op('clear')} title="Deselect (Ctrl+D)">Clear</button>
        <span className="zoom">
          <button onClick={() => { const w = wrapRef.current!; zoomAt(1 / 1.25, w.clientWidth / 2, w.clientHeight / 2) }}>−</button>
          {zoomPct}%
          <button onClick={() => { const w = wrapRef.current!; zoomAt(1.25, w.clientWidth / 2, w.clientHeight / 2) }}>＋</button>
          <button onClick={fit} title="Fit (F)">Fit</button>
        </span>
      </div>
      <div className="editor-body">
        <div ref={wrapRef} className={`canvas-wrap tool-${tool}${busy ? ' busy' : ''}`}>
          <canvas ref={canvasRef} onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp}
            onPointerLeave={() => { cursor.current = null; draw() }} onContextMenu={e => e.preventDefault()}
            onDoubleClick={() => tool === 'polygon' && poly.current.length > 2 && closePolygon()} />
          {busy && <div className="busy-badge">Working…</div>}
          <div className="hint">{info.help}{tool === 'sam' && samOk === false ? ' (Install with: pip install ultralytics)' : ''}</div>
        </div>
        <aside className="preview-panel">
          <h3>Result</h3>
          <div className="checker preview">
            {preview ? <img src={preview.url} /> : <span className="muted">Nothing selected</span>}
          </div>
          {preview && <div className="muted">{preview.w} × {preview.h}px, transparent outside the selection</div>}
          <label>Item name
            <input value={name} placeholder="e.g. gold_coin" onChange={e => setName(e.target.value)} onKeyDown={e => e.key === 'Enter' && save()} />
          </label>
          <button className="primary wide" onClick={() => save()}>💾 Save item</button>
          <p className="muted small">Saved to game_solutions/{game}/templates/{name.trim() || 'name'}.png and usable in macros.</p>
        </aside>
      </div>
    </div>
  )
}
