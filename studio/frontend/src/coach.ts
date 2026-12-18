/** Coach page types and path math. applyPins mirrors moves.apply_pins (game_solutions/top_lords/guide/moves.py). */
export type Pin = { t0: number; t1: number; x: number }  // guide clock (s) and guide units
export type Key = [number, number]  // [t, x] guide clock and units
export type CoachStage = { stage: number; difficulty: string; won: boolean; moves: boolean; edited: boolean; accepted: number }
export type Version = { at: string; until: number; run: string; keys: Key[] }
export type CoachStageInfo = {
  keys: Key[]; video_keys: Key[]; stops: number[]; accepted_until: number; steer?: boolean; versions: Version[]; guide: string
  runs: { name: string; time: number; won: boolean | null }[]
}
export type Row = [number, number | null, number, number, string]  // t, troop x, planned x, divider (screen 0-1), action
export type CoachRun = { rows: Row[]; kx: number; frames: number[]; won: boolean | null; end: boolean; video?: boolean; video_t0?: number | null; video_v?: number }  // game.mp4: video time + video_t0 = battle t
export type CoachState = { run?: string; start?: number; t?: number; g?: number; troop?: number | null; div?: number; kx?: number }
export type CoachPlay = { running: boolean; stage: number; difficulty: string; run: string | null; frame: string | null; state: CoachState; log: string[] }

const COACH_V = 1.5

export function interp(t: number, ts: number[], xs: number[]): number {
  if (!ts.length) return 0
  if (t <= ts[0]) return xs[0]
  if (t >= ts[ts.length - 1]) return xs[xs.length - 1]
  let lo = 0, hi = ts.length - 1
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (ts[m] <= t) lo = m; else hi = m }
  const f = (t - ts[lo]) / (ts[hi] - ts[lo] || 1)
  return xs[lo] + f * (xs[hi] - xs[lo])
}

/** Stand at each pin's x from t0 to t1; leave the plan just in time to arrive, return to it the same way. */
export function applyPins(keys: [number, number][], pins: Pin[]): { t: number[]; x: number[] } {
  let kt = keys.map(k => k[0]), kx = keys.map(k => k[1])
  for (const p of [...pins].sort((a, b) => a.t0 - b.t0)) {
    const t0 = p.t0, t1 = Math.max(p.t1, p.t0)
    const a = t0 - Math.max(0.15, Math.abs(p.x - interp(t0, kt, kx)) / COACH_V)
    const b = t1 + Math.max(0.15, Math.abs(p.x - interp(t1, kt, kx)) / COACH_V)
    const xa = interp(a, kt, kx), xb = interp(b, kt, kx)
    const [mt, mx] = t1 > t0 ? [[a, t0, t1, b], [xa, p.x, p.x, xb]] : [[a, t0, b], [xa, p.x, xb]]
    const nx = [...kx.filter((_, i) => kt[i] < a), ...mx, ...kx.filter((_, i) => kt[i] > b)]
    kt = [...kt.filter(t => t < a), ...mt, ...kt.filter(t => t > b)]
    kx = nx
  }
  return { t: kt, x: kx }
}
