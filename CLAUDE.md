# CLAUDE.md

Python toolkit for automating Android games in **BlueStacks 5 on Windows** over ADB: a bot framework for auto farming, a local "Bot Studio" web app to build bots without code, and per-game puzzle solvers. (The repo name says MEmu; the code targets BlueStacks only.)

## Owner's rules

- **Windows + BlueStacks 5** is the real target. Code must run there; Linux is only for offline tests.
- **Free and offline only.** OpenCV, Tesseract OCR, GrabCut, optional SAM (`ultralytics`). No paid or cloud APIs (no vision-model APIs).
- **UIs are React + TypeScript** (Vite) with a FastAPI backend. Never Tkinter. (`ui/` + `launch_ui.py` are the old Tkinter launcher; don't extend them.)
- Bots must look human: **random delay ranges** (`{min, max}`) and small random tap offsets, never fixed sleeps.
- Keep docs brief. Don't add extra .md/.txt files unless asked.
- Ask before pushing to `main` or opening PRs.

## Layout

| Path | What |
|---|---|
| `android_controller/` | BlueStacks + ADB core. `BlueStacksController` is the entry point (screenshot, tap, swipe, drag, back, connect, start/stop instance). |
| `android_controller/config.py` | Instances and ADB ports come from `bluestacks.conf` (`resolve_adb_port`); `vm_index` = order in that file. Env overrides: `BLUESTACKS_CONF`, `BLUESTACKS_DIR`, `ADB_PATH`. |
| `android_controller/adb_manager.py` | Persistent `adbutils` connection. Screenshots come from the BlueStacks window (`window_capture.py`, PrintWindow, ~30-75 ms) and fall back to ADB when the window is minimized; `window_capture = False` forces ADB. Prefers BlueStacks' own `HD-Adb.exe`. |
| `android_controller/vm_manager.py` | Start: `HD-Player.exe --instance <name>`. Stop: find the HD-Player by window title, kill it, wait for exit. |
| `android_controller/bot.py` | `Bot`: `find`, `tap`, `wait_for`, `tap_if_seen`, `retry`, `run` (screen → first matching template → handler loop). Pluggable `matcher(screen, path, threshold) -> bbox`. |
| `studio/` | Bot Studio: `python -m studio` → http://127.0.0.1:8765. `server.py` (FastAPI), `segment.py` (GrabCut / SAM), `matcher.py` (multi-scale masked matching; `bot_matcher` plugs into `Bot`), `macro_runner.py`, `puzzle.py`. |
| `studio/frontend/` | React + TS UI. Build once: `npm install && npm run build`. Dev: `python -m studio --no-browser` + `npm run dev`. |
| `game_solutions/<game>/` | Everything for one game (see below). |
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
If ADB can't see BlueStacks, look for an old `adb.exe` (e.g. `platform-tools`) on PATH: a stale adb server breaks BlueStacks ADB. Run `adb kill-server` or drop it from PATH. In BlueStacks, enable **Settings → Advanced → Android Debug Bridge**.
