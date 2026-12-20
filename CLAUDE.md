# CLAUDE.md

Python toolkit for automating Android games in **BlueStacks 5, LDPlayer 9 or MEmu 9 on Windows** over ADB: a bot framework for auto farming, a local "Bot Studio" web app to build bots without code, and per-game puzzle solvers. (The repo name says MEmu; the code targets BlueStacks, LDPlayer and MEmu.)

## Owner's rules

- **Windows + BlueStacks 5 / LDPlayer 9 / MEmu 9** are the real targets. Code must work on all three; Linux is only for offline tests.
- **Free and offline only.** OpenCV, Tesseract OCR, GrabCut, optional SAM (`ultralytics`). No paid or cloud APIs (no vision-model APIs).
- **UIs are React + TypeScript** (Vite) with a FastAPI backend. Never Tkinter. (`ui/` + `launch_ui.py` are the old Tkinter launcher; don't extend them.)
- Bots must look human: **random delay ranges** (`{min, max}`) and small random tap offsets, never fixed sleeps.
- Keep docs brief. Don't add extra .md/.txt files unless asked.
- Ask before pushing to `main` or opening PRs.

## Layout

| Path | What |
|---|---|
| `android_controller/` | Emulator + ADB core. `BlueStacksController` is the entry point (screenshot, tap, swipe, drag, back, connect, start/stop instance). |
| `android_controller/config.py` | **Emulator switch**: `EMULATOR=bluestacks` (default), `ldplayer` or `memu` (`emulator_name()`). `read_instances()` / `resolve_adb_port()` / `find_adb_path()` branch on it. BlueStacks: `bluestacks.conf`, `vm_index` = order in that file. LDPlayer: `ldconsole list2`, `vm_index` = LDPlayer index, port 5555+2·index. MEmu: `memuc listvms` (run with `__COMPAT_LAYER=RunAsInvoker`, its running flag is wrong unelevated, so use adb), port 21503+10·index. Env overrides: `BLUESTACKS_CONF`, `BLUESTACKS_DIR`, `LDPLAYER_DIR`, `MEMU_DIR`, `ADB_PATH`. |
| `android_controller/adb_manager.py` | Persistent `adbutils` connection. Screenshots come from the emulator window (`window_capture.py`, PrintWindow on child `BlueStacksApp` / LDPlayer `RenderWindow` / MEmu `subWin`, ~30-80 ms; MEmu runs elevated so PrintWindow is denied: then Windows Graphics Capture via `windows-capture` (~1 ms, works covered), else a desktop copy) and fall back to ADB when minimized (MEmu ADB screencap is mostly black: retried for 1.5 s); `window_capture = False` forces ADB. Prefers the emulator's own adb (`HD-Adb.exe` / LDPlayer or MEmu `adb.exe`). |
| `android_controller/vm_manager.py` | BlueStacks start: `HD-Player.exe --instance <name>`; stop: find the HD-Player by window title, kill it, wait for exit. LDPlayer: `ldconsole launch/quit --index N`. MEmu: `memuc start/stop -i N`. |
| `android_controller/bot.py` | `Bot`: `find`, `tap`, `wait_for`, `tap_if_seen`, `retry`, `run` (screen → first matching template → handler loop). Pluggable `matcher(screen, path, threshold) -> bbox`. |
| `studio/` | Bot Studio: `python -m studio [--emulator ldplayer|memu]` → http://127.0.0.1:8765. `server.py` (FastAPI), `segment.py` (GrabCut / SAM), `matcher.py` (multi-scale masked matching; `bot_matcher` plugs into `Bot`), `macro_runner.py`, `puzzle.py`, `levels.py` (Levels tab: a game's `level.py` files shown as an editable, playable replica with the bot's plan step by step), `coach.py` (Coach tab, Top Lords: replay a run with planned vs actual army path, edit the path on a zoomable chart (drag points, speed shown), try it, accept it up to a moment as a saved version; live mode freezes the emulator at edited points), `timeline.py` (timed level macros: record touches via `getevent` with time from a start template, replay at the same times: `python -m studio.timeline record|play <game> <name>`). |
| `studio/frontend/` | React + TS UI. Build once: `npm install && npm run build`. Dev: `python -m studio --no-browser` + `npm run dev`. |
| `game_solutions/<game>/` | Everything for one game (see below). |
| `game_solutions/common/` | Shared by games: `guides.py` (YouTube walkthrough search/download via yt-dlp, frame reading; `YT_COOKIES_BROWSER=chrome` when YouTube asks to sign in), `touch.py` (`Finger`: held multi-point drag via `sendevent` in one adb call, `pause` random ranges). |
| `game_solutions/sand_blocks/` | Sand Blocks (Rollic): `detect.py` reads grid/pits/sand colours, `solver.py` BFS over pit drags, `automation.py` level loop (`--guide` replays YouTube moves from `guide.py`), `level.py` saves each level's start board to `levels/<n>.json` (+ `.png`); one edited in Studio's Levels tab (`edited: true`) wins over the bot's read and its recorded `moves` open the level; else the bot's fastest win (`solution`) replays with no planning. Blocks seen coming out from under ice are kept in `reveals` (with how many finished blocks break it) and planned for on later tries. A box's sand is also kept as a `picture` (8 grains per cell; a box painted in Studio gets its layers from it), and every try is filmed to `levels/<n>.webm` (git-ignored) with each drag's time `t`, shown in the Levels tab's Last try. Only taps OCR-whitelisted buttons (Continue/Play/Try Again); never coins or boosters. MEmu must render with OpenGL (DirectX hides the sand). |
| `examples/auto_farm_bot.py` | Reference code bot. |
| `tests/` | Offline tests (no emulator needed). |

## Adding a game

All game data lives in `game_solutions/<game>/`:

- `templates/*.png` – items cut out in the Studio, transparent background (alpha = match mask). Matching is multi-scale, so one crop works across resolutions.
- `macros/*.json` – step lists from the Studio editor: tap, drag, swipe, wait (random range), wait-for, if/else, loop, retry, stop, solve puzzle. Coordinates and offsets allow random ranges.
- `board.json` – puzzle grid marked in the Puzzle tab (board rect, rows × cols, digit/colour reading, number-pad buttons, `taps`, `move_delay`).
- `solver.py` – optional custom solver: `def solve(board) -> list[move]`. Moves: `{"cell":[r,c]}`, `{"cell":[r,c],"taps":2}`, `{"cell":[r,c],"button":"5"}`, `{"button":"undo"}`, `{"cell":[r,c],"drag_to":[r2,c2]}`. Stub is in `studio/puzzle.py`.

Pick the lightest option that works:

1. **Macro** (no code) for linear routines: daily rewards, tap-through menus.
2. **Code bot** with `Bot.run({...})` for state-driven farming. Dict order = priority, put stop conditions (`no_energy.png: Bot.STOP`) first, always set `idle_timeout` + `on_idle` (e.g. press Back) so it never hangs.
3. **Puzzle solver** for logic games (Daily Logic Puzzles style). Built-in: Sudoku, Crowns. New puzzle = `board.json` + `solver.py`; reading is OpenCV colours + Tesseract digits.

## Conventions

- Screenshots are PIL images at the device's real resolution; templates are cut from the same game.
- Match threshold default 0.8; tune per template rather than globally.
- Reuse `controller`/`Bot`/`matcher` helpers; don't spawn raw `adb` subprocesses per action.
- New logic gets a small offline test in `tests/` (synthetic images, fake controller). Run: `python -m pytest tests`.

## Setup (Windows)

```bat
setup_env.bat                 :: venv + requirements
cd studio\frontend && npm install && npm run build && cd ..\..
python -m studio
```

Tesseract: UB-Mannheim build; a per-user install in `%LOCALAPPDATA%\Programs\Tesseract-OCR` is found too, or set `TESSERACT_CMD`.
If ADB can't see BlueStacks, look for an old `adb.exe` (e.g. `platform-tools`) on PATH: a stale adb server breaks BlueStacks ADB. Run `adb kill-server` or drop it from PATH. In BlueStacks, enable **Settings → Advanced → Android Debug Bridge**. In LDPlayer, **Settings → Advanced → ADB debugging → Open local connection** (no root needed). BlueStacks and LDPlayer both use port 5555 for their first instance, so run one at a time. MEmu uses 21503.
New emulator-specific behaviour goes behind `emulator_name()` in `config.py` / `vm_manager.py`; game code and bots stay emulator-agnostic.
