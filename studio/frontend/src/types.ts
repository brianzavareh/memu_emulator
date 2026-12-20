export type Range = { min: number; max: number }

export type Pick = 'best' | 'all' | 'random' | 'left' | 'right' | 'top' | 'bottom'

export type Target = {
  kind: 'template' | 'point'
  template?: string
  x?: number
  y?: number
  threshold?: number
  scale_min?: number
  scale_max?: number
  pick?: Pick
  timeout?: Range
  poll?: Range
  offset_x?: number
  offset_y?: number
  jitter?: number
  region?: number[] | null
}

export type Condition = { type: 'seen' | 'not_seen' | 'any_seen' | 'all_seen'; targets: Target[] }

export type StepType =
  | 'tap' | 'double_tap' | 'long_press' | 'swipe' | 'drag' | 'wait' | 'wait_for'
  | 'if' | 'loop' | 'key' | 'text' | 'call' | 'screenshot' | 'log' | 'stop' | 'solve_puzzle'

export type Step = {
  id: string
  type: StepType
  label?: string
  enabled?: boolean
  repeat?: number
  delay_after?: Range
  on_fail?: 'continue' | 'stop' | 'retry'
  retries?: number
  retry_delay?: Range
  // type specific
  target?: Target
  from?: Target
  to?: Target
  direction?: '' | 'up' | 'down' | 'left' | 'right'
  distance?: Range
  count?: number
  interval?: Range
  duration_ms?: Range
  seconds?: Range
  timeout?: Range
  poll?: Range
  condition?: Condition
  until?: Condition
  then?: Step[]
  else?: Step[]
  steps?: Step[]
  times?: number
  max_seconds?: Range
  key?: string
  keycode?: number
  text?: string
  macro?: string
  message?: string
  moves?: Move[]
}

export type Macro = {
  name: string
  description?: string
  defaults: { threshold: number; scale_min: number; scale_max: number }
  steps: Step[]
}

export type TemplateInfo = { name: string; w?: number; h?: number }
export type Match = { x: number; y: number; w: number; h: number; cx: number; cy: number; score: number; scale: number }
export type LogLine = { n: number; t: string; msg: string }

export type PuzzleConfig = {
  board: number[] | null
  screen: number[] | null
  rows: number
  cols: number
  read_digits: boolean
  read_colors: boolean
  inset: number
  color_tolerance: number
  solver: 'sudoku' | 'crowns' | 'custom'
  taps: number
  buttons: Record<string, number[]>
  move_delay: Range
}
export type Board = { rows: number; cols: number; digits: (number | null)[][] | null; colors: number[][] | null; palette: string[] }
export type Move = { cell?: number[]; button?: string; taps?: number; drag_to?: number[]; value?: number | string }

// ---- Levels tab (game_solutions/<game>/level.py) ----
export type LevelBlock = { color: string; cells: number[][]; axis: string }
export type LevelBox = {
  cells: number[][]; layers: [string, number][]; lip?: number
  picture?: string[]  // its sand, rows of colour letters, 8 per cell; empty layers = worked out from it
}
export type LevelMove = { cells: number[][]; to: number[]; t?: number }  // t: seconds into the try's video
export type LevelBoard = {
  rows: number; cols: number; frame?: number[]; cells: string[]; top: [string, number][][]
  boxes: LevelBox[]; blocks: LevelBlock[]; moves: LevelMove[]; edited: boolean
  reveals?: (LevelBlock & { after: number })[]  // blocks under ice: out after that many finished blocks
  solution?: { moves: LevelMove[]; seconds: number }  // the bot's fastest win
  attempts?: { moves: LevelMove[]; seconds: number; won: boolean; video?: string }[]
}
export type LevelFile = { level: number; boards: (LevelBoard | null)[] }
export type SimResult = {
  blocks: LevelBlock[]; layers: [string, number][][]; steps: { path: number[][]; filled: boolean; color: string }[]; error: string | null
}
