import type { CoachPlay, CoachRun, CoachStage, CoachStageInfo, Key } from './coach'
import type { Board, LevelBoard, LevelFile, LevelMove, LogLine, Macro, Match, Move, PuzzleConfig, SimResult, TemplateInfo } from './types'

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const r = await fetch('/api' + url, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!r.ok) {
    let msg = r.statusText
    try { msg = (await r.json()).detail ?? msg } catch { /* not json */ }
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg))
  }
  return r.json()
}

const g = (game: string) => `/games/${encodeURIComponent(game)}`
const e = encodeURIComponent

export const api = {
  games: () => req<string[]>('GET', '/games'),
  createGame: (name: string) => req<{ name: string }>('POST', '/games', { name }),
  info: () => req<{ sam_available: boolean; sam_model: string }>('GET', '/info'),

  screenshots: (game: string) => req<string[]>('GET', `${g(game)}/screenshots`),
  screenshotUrl: (game: string, name: string) => `/api${g(game)}/screenshots/${e(name)}`,
  capture: (game: string, vm: number) => req<{ name: string }>('POST', `${g(game)}/screenshots/capture`, { vm }),
  upload: (game: string, name: string, data: string) => req<{ name: string }>('POST', `${g(game)}/screenshots/upload`, { name, data }),
  deleteScreenshot: (game: string, name: string) => req('DELETE', `${g(game)}/screenshots/${e(name)}`),

  segment: (game: string, body: {
    screenshot: string; method: 'grabcut' | 'sam' | 'wand'; rect?: number[] | null
    points?: { x: number; y: number; label: number }[]; tolerance?: number; contiguous?: boolean
  }) => req<{ mask: string }>('POST', `${g(game)}/segment`, body),

  templates: (game: string) => req<TemplateInfo[]>('GET', `${g(game)}/templates`),
  templateUrl: (game: string, name: string, v = 0) => `/api${g(game)}/templates/${e(name)}.png?v=${v}`,
  saveTemplate: (game: string, body: { name: string; screenshot: string; mask: string; overwrite?: boolean }) =>
    req('POST', `${g(game)}/templates`, body),
  deleteTemplate: (game: string, name: string) => req('DELETE', `${g(game)}/templates/${e(name)}`),
  match: (game: string, body: { template: string; screenshot?: string | null; vm: number; threshold: number; scale_min: number; scale_max: number }) =>
    req<{ matches: Match[]; ms: number; image: string | null }>('POST', `${g(game)}/match`, body),

  macros: (game: string) => req<string[]>('GET', `${g(game)}/macros`),
  macro: (game: string, name: string) => req<Macro>('GET', `${g(game)}/macros/${e(name)}`),
  saveMacro: (game: string, name: string, m: Macro) => req('PUT', `${g(game)}/macros/${e(name)}`, m),
  deleteMacro: (game: string, name: string) => req('DELETE', `${g(game)}/macros/${e(name)}`),

  puzzleConfig: (game: string) => req<PuzzleConfig>('GET', `${g(game)}/puzzle/config`),
  savePuzzleConfig: (game: string, c: PuzzleConfig) => req('PUT', `${g(game)}/puzzle/config`, c),
  puzzleRead: (game: string, body: { screenshot?: string | null; vm: number }) =>
    req<{ board: Board; image: string | null }>('POST', `${g(game)}/puzzle/read`, body),
  puzzleSolve: (game: string, board: Board) => req<{ moves: Move[]; ms: number }>('POST', `${g(game)}/puzzle/solve`, { board }),

  run: (game: string, body: { macro?: string; inline?: Macro; vm: number; repeat?: number; pause?: number }) =>
    req('POST', `${g(game)}/run`, body),
  bots: (game: string) => req<{ script: boolean; script_doc: string; macros: string[] }>('GET', `${g(game)}/bots`),
  runBot: (game: string, body: { vm: number; repeat?: number; pause?: number }) => req('POST', `${g(game)}/run_bot`, body),
  stop: () => req('POST', '/stop'),
  status: (since: number) => req<{ running: boolean; macro: string; step: string; log: LogLine[] }>('GET', `/status?since=${since}`),

  levels: (game: string) => req<number[]>('GET', `${g(game)}/levels`),
  level: (game: string, n: number) => req<LevelFile>('GET', `${g(game)}/levels/${n}`),
  saveLevel: (game: string, n: number, d: LevelFile) => req<LevelFile>('PUT', `${g(game)}/levels/${n}`, d),
  levelImage: (game: string, n: number) => `/api${g(game)}/levels/${n}/image`,
  levelVideo: (game: string, n: number) => `/api${g(game)}/levels/${n}/video`,
  simulate: (game: string, n: number, board: LevelBoard, moves: LevelMove[]) =>
    req<SimResult>('POST', `${g(game)}/levels/${n}/simulate`, { board, moves }),
  levelPlan: (game: string, n: number, board: LevelBoard) =>
    req<{ moves: LevelMove[]; done: boolean }>('POST', `${g(game)}/levels/${n}/plan`, { board }),

  coach: {
    stages: () => req<CoachStage[]>('GET', '/coach/stages'),
    stage: (d: string, s: number) => req<CoachStageInfo>('GET', `/coach/stage/${d}/${s}`),
    videoTrack: (d: string, s: number) => req<{ track: Key[] }>('GET', `/coach/stage/${d}/${s}/video_track`),
    saveKeys: (d: string, s: number, keys: Key[], stops: number[]) => req('PUT', `/coach/stage/${d}/${s}/keys`, { keys, stops }),
    moveAccepted: (d: string, s: number, until: number) => req('PUT', `/coach/stage/${d}/${s}/accepted`, { until }),
    accept: (d: string, s: number, until: number, run: string) => req<{ version: number }>('POST', `/coach/stage/${d}/${s}/accept`, { until, run }),
    run: (name: string, d: string, s: number) => req<CoachRun>('GET', `/coach/runs/${e(name)}?stage=${s}&d=${d}`),
    fileUrl: (name: string, file: string, v = '') => `/api/coach/runs/${e(name)}/${e(file)}${v ? `?v=${v}` : ''}`,
    play: (d: string, s: number, body: { tries: number }) => req('POST', `/coach/stage/${d}/${s}/play`, body),
    status: () => req<CoachPlay>('GET', '/coach/play'),
    stop: () => req('POST', '/coach/play/stop'),
  },
}
