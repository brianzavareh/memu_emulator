import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { api } from './api'
import type { TemplateInfo } from './types'
import CaptureView from './CaptureView'
import TemplatesView from './TemplatesView'
import MacrosView from './MacrosView'
import PuzzleView from './PuzzleView'
import BotView from './BotView'
import CoachView from './CoachView'
import LevelsView from './LevelsView'

type Ctx = {
  game: string
  vm: number
  templates: TemplateInfo[]
  templatesVersion: number
  refreshTemplates: () => void
  notify: (msg: string, error?: boolean) => void
}
const StudioContext = createContext<Ctx>(null!)
export const useStudio = () => useContext(StudioContext)

const TABS = { run: 'Run bot', capture: 'Capture', templates: 'Templates', macros: 'Macros', puzzle: 'Puzzle', levels: 'Levels', coach: 'Coach' } as const
type Tab = keyof typeof TABS

export default function App() {
  const [games, setGames] = useState<string[]>([])
  const [game, setGame] = useState(localStorage.getItem('game') ?? '')
  const [vm, setVm] = useState(Number(localStorage.getItem('vm') ?? 0))
  const [tab, setTab] = useState<Tab>((localStorage.getItem('tab') as Tab) ?? 'run')
  const [templates, setTemplates] = useState<TemplateInfo[]>([])
  const [templatesVersion, setTemplatesVersion] = useState(0)
  const [toast, setToast] = useState<{ msg: string; error?: boolean } | null>(null)

  const notify = useCallback((msg: string, error?: boolean) => {
    setToast({ msg, error })
    window.setTimeout(() => setToast(t => (t?.msg === msg ? null : t)), error ? 6000 : 2500)
  }, [])

  useEffect(() => {
    api.games().then(list => {
      setGames(list)
      if (!list.includes(game) && list.length) setGame(list[0])
    }).catch(err => notify(`Backend not reachable: ${err.message}`, true))
  }, [])

  const refreshTemplates = useCallback(() => {
    if (!game) return
    api.templates(game).then(setTemplates).catch(err => notify(err.message, true))
    setTemplatesVersion(v => v + 1)
  }, [game, notify])

  useEffect(() => { refreshTemplates() }, [refreshTemplates])
  useEffect(() => { localStorage.setItem('game', game) }, [game])
  useEffect(() => { localStorage.setItem('vm', String(vm)) }, [vm])
  useEffect(() => { localStorage.setItem('tab', tab) }, [tab])

  const newGame = async () => {
    const name = prompt('New game folder name (e.g. coin_master)')
    if (!name) return
    try {
      const r = await api.createGame(name)
      setGames(gs => [...new Set([...gs, r.name])].sort())
      setGame(r.name)
    } catch (err) { notify((err as Error).message, true) }
  }

  return (
    <StudioContext.Provider value={{ game, vm, templates, templatesVersion, refreshTemplates, notify }}>
      <div className="app">
        <header className="topbar">
          <div className="brand">🤖 Bot Studio</div>
          <nav className="tabs">
            {(Object.keys(TABS) as Tab[]).map(t => (
              <button key={t} className={t === tab ? 'tab active' : 'tab'} onClick={() => setTab(t)}>{TABS[t]}</button>
            ))}
          </nav>
          <div className="spacer" />
          <label className="inline">Game
            <select value={game} onChange={e => setGame(e.target.value)}>
              {games.map(g => <option key={g}>{g}</option>)}
            </select>
          </label>
          <button onClick={newGame} title="Create a new game folder">＋</button>
          <label className="inline" title="Emulator instance index (BlueStacks, LDPlayer or MEmu)">Instance
            <input type="number" min={0} value={vm} onChange={e => setVm(Number(e.target.value))} style={{ width: 56 }} />
          </label>
        </header>
        <main className="content">
          {!game ? <div className="empty">Create or pick a game to start.</div> : (
            <>
              {tab === 'run' && <BotView key={game} />}
              {tab === 'capture' && <CaptureView key={game} />}
              {tab === 'templates' && <TemplatesView key={game} />}
              {tab === 'macros' && <MacrosView key={game} />}
              {tab === 'puzzle' && <PuzzleView key={game} />}
              {tab === 'levels' && <LevelsView key={game} />}
              {tab === 'coach' && <CoachView />}
            </>
          )}
        </main>
        {toast && <div className={toast.error ? 'toast error' : 'toast'} onClick={() => setToast(null)}>{toast.msg}</div>}
      </div>
    </StudioContext.Provider>
  )
}
