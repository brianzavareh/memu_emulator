# 🤖 BlueStacks / LDPlayer / MEmu Game Bot Toolkit

> Let your games farm themselves while you sleep, without paying for a single cloud API.

This repo turns **BlueStacks 5, LDPlayer 9 or MEmu 9 on Windows** into a playground for game bots. It talks to the emulator over ADB, looks at the screen with OpenCV and Tesseract, and taps like a (slightly too patient) human.

You get three ways to automate, from "no code at all" to "write your own solver":

| You want to… | Use | Code? |
|---|---|---|
| Tap through daily rewards, menus, a fixed routine | **Macro** built in Bot Studio | None |
| Farm forever: battle → collect → repeat, react to whatever pops up | **Code bot** (`Bot.run`) | ~20 lines |
| Solve a logic puzzle (Sudoku, Crowns, …) and play the answer | **Puzzle solver** | Optional |

*(The repo is called `memu_emulator` for historical reasons. It drives BlueStacks, LDPlayer or MEmu, see [Switching emulators](#-switching-emulators).)*

---

## 📖 The story in one picture

Every bot here does the same three things over and over: **look**, **decide**, **act**.

```mermaid
flowchart LR
    A["📸 Look<br/>screenshot of BlueStacks"] --> B["🔎 Decide<br/>which item is on screen?"]
    B --> C["👆 Act<br/>tap / swipe / drag<br/>with random offsets"]
    C --> D["⏳ Wait<br/>random delay range"]
    D --> A
```

Screenshots come straight from the BlueStacks window (about 30 to 75 ms each), so a bot can look many times a second. Every tap lands a few pixels off-centre and every pause is a random range, so the bot never moves like a metronome.

---

## 🧱 What's inside

```mermaid
flowchart TB
    subgraph You
        UI["🖥️ Bot Studio<br/>React + TypeScript UI<br/>http://127.0.0.1:8765"]
        PY["🐍 Your bot script<br/>examples/auto_farm_bot.py"]
    end
    subgraph Backend["studio/ (FastAPI)"]
        SEG["segment.py<br/>GrabCut / SAM cut-outs"]
        MAT["matcher.py<br/>multi-scale masked matching"]
        MAC["macro_runner.py<br/>runs JSON macros"]
        PUZ["puzzle.py<br/>read · solve · play boards"]
    end
    subgraph Core["android_controller/"]
        BOT["bot.py<br/>Bot: find · tap · wait_for · run"]
        CTL["BlueStacksController"]
        CAP["window_capture.py<br/>fast screenshots"]
        ADB["adb_manager.py<br/>persistent ADB"]
        VM["vm_manager.py<br/>start / stop instances"]
    end
    GAME[("📁 game_solutions/my_game/<br/>templates · macros · board.json · solver.py")]
    BS["📱 BlueStacks 5"]

    UI --> Backend
    PY --> BOT
    Backend --> CTL
    BOT --> CTL
    CTL --> CAP & ADB & VM
    CAP & ADB & VM --> BS
    Backend <--> GAME
    BOT <--> GAME
```

| Folder | What lives there |
|---|---|
| `android_controller/` | The engine. `BlueStacksController` takes screenshots, taps, swipes, drags, presses Back, and starts or stops instances. `Bot` adds the farming loop. |
| `studio/` | **Bot Studio**, the no-code web app (FastAPI backend + React UI in `studio/frontend/`). |
| `game_solutions/<game>/` | Everything for one game: item pictures, macros, puzzle board, solver. `crowns/` is a full working example. |
| `examples/` | Small scripts, including `auto_farm_bot.py`, the reference farming bot. |
| `tests/` | Offline tests with synthetic images and a fake controller. No emulator needed. |

---

## 🚀 Chapter 1: Getting ready (10 minutes)

### 1. Prepare BlueStacks

1. Install **BlueStacks 5** and create an instance (or use the default one).
2. Open the instance, then go to **Settings → Advanced** and switch on **Android Debug Bridge (ADB)**.
3. Install your game inside BlueStacks and open it once.

The toolkit reads `bluestacks.conf` to find each instance and its ADB port, so you never type a port by hand. Instance `0` is the first instance in that file, `1` the second, and so on.

**Using LDPlayer instead?** Install **LDPlayer 9**, then in **Settings → Advanced** set **ADB debugging** to **Open local connection** and restart it. Root is not needed. For phone games, pick **Resolution → Mobile (1080x1920)**. Then switch the toolkit as shown next.

**Using MEmu?** In MEmu **Settings → Engine**, pick the resolution you want; ADB is on by default (port 21503 for the first instance). Don't minimise the MEmu window (covering it is fine): screenshots use Windows Graphics Capture (~1 ms), and MEmu's ADB fallback is slow and often black. Then switch the toolkit as shown next.

### 🔀 Switching emulators

One setting picks the emulator: the `EMULATOR` environment variable: `bluestacks` (default), `ldplayer` or `memu`. Everything else (screenshots, taps, Studio, bots, start/stop) works the same.

```bat
:: Bot Studio
python -m studio --emulator ldplayer
python -m studio --emulator memu
python -m studio                          :: BlueStacks

:: Any script or bot, for this window
set EMULATOR=ldplayer
python -m game_solutions.crowns.automation 0
```

| | BlueStacks | LDPlayer | MEmu |
|---|---|---|---|
| Instance list | `bluestacks.conf` (file order) | `ldconsole list2` (LDPlayer's index, as in its Multi-Player) | `memuc listvms` (index in Multi-MEmu) |
| ADB port | from the conf (5555, 5565, …) | 5555 + 2 × index (5555, 5557, …) | 21503 + 10 × index (21503, 21513, …) |
| adb used | `HD-Adb.exe` | LDPlayer's `adb.exe` | MEmu's `adb.exe` |
| Start / stop | `HD-Player.exe --instance` | `ldconsole launch / quit --index` | `memuc start / stop -i` |
| Path override | `BLUESTACKS_DIR`, `BLUESTACKS_CONF` | `LDPLAYER_DIR` (default `C:\LDPlayer\LDPlayer9`) | `MEMU_DIR` (default from the registry, else `C:\Program Files\Microvirt\MEmu`) |

BlueStacks and LDPlayer both listen on port 5555 for their first instance. Run one at a time, or the second one moves to another port.

### 2. Install the Python side

```bat
git clone https://github.com/brianzavareh/memu_emulator.git
cd memu_emulator
setup_env.bat
```

`setup_env.bat` creates the `android_env` virtual environment and installs `requirements.txt`. Next time, just run `android_env\Scripts\activate.bat`.

### 3. Build Bot Studio (once, needs Node.js)

```bat
cd studio\frontend
npm install
npm run build
cd ..\..
```

### 4. Optional extras

| Extra | Needed for | How |
|---|---|---|
| **Tesseract OCR** | Reading digits in puzzles, finding text on screen | Install the [UB-Mannheim build](https://github.com/UB-Mannheim/tesseract/wiki). A per-user install in `%LOCALAPPDATA%\Programs\Tesseract-OCR` is found too, or set `TESSERACT_CMD`. |
| **Segment Anything** | "Smart grab" in the Capture tab | `pip install ultralytics` |

### 5. Say hello

```python
from android_controller import BlueStacksController

bs = BlueStacksController()
bs.connect_adb(0)
bs.take_screenshot_image(0).save("hello.png")   # what the emulator sees
bs.tap(0, 540, 960)                              # tap the middle of a 1080x1920 screen
```

If `hello.png` shows your game, you're ready. If not, see [Troubleshooting](#-when-things-go-wrong).

---

## 🎨 Chapter 2: Bot Studio, building a bot without code

```bat
python -m studio
```

Your browser opens **http://127.0.0.1:8765**. Pick a game in the top bar (or press **＋** to create one) and the BlueStacks instance number. Then work through the tabs from left to right.

```mermaid
flowchart LR
    C["📸 Capture<br/>cut out items"] --> T["🔎 Templates<br/>test they're found"]
    T --> M["📜 Macros<br/>chain steps"]
    M --> R["▶️ Run bot<br/>once, N times, forever"]
    P["🧩 Puzzle<br/>mark board, solve"] --> R
```

### 📸 Capture: teach the bot what things look like

Press **Capture from emulator**, then cut out the item you care about (a button, a coin, an enemy). The tools:

- **Quick grab** (GrabCut): drag a box around the item and it cuts out the background for you. Click inside to refine (left = keep, right = remove).
- **Smart grab** (Segment Anything): one click on the item. Needs `ultralytics`.
- **Magic wand, lasso, polygon, brush, eraser**: for fine touch-ups. Grow, Shrink and Invert adjust the selection.

Name it (e.g. `gold_coin`) and **Save item**. It's stored as a PNG with a transparent background in `game_solutions/<game>/templates/`. The transparent part is ignored when matching, so the background behind the item can change and it's still found.

![Capture tab](docs/images/capture-editor.png)

### 🔎 Templates: check the bot can find it

Test a saved item against a screenshot or the live screen. Matching is **multi-scale**, so one crop works even if the item is drawn bigger or smaller. Each hit shows its score and scale. If it misses, lower the threshold a little (default `0.8`) for that item only.

![Templates tab finding coins at different sizes](docs/images/match-test.png)

### 📜 Macros: chain steps together

A macro is a list of steps saved as JSON in `game_solutions/<game>/macros/`. Every number that's a time or position can be a **random range**.

| Step | What it does |
|---|---|
| Tap, Double tap, Long press | On an item (best match, all, random, leftmost…) or on a point |
| Swipe, Drag | Between items or points, with random distance and duration |
| Wait | Random pause, e.g. 1 to 3 s |
| Wait for | Until an item appears (with timeout) |
| If / else | Branch on "seen", "not seen", "any seen", "all seen" |
| Loop | N times, for a time limit, or until a condition |
| Key, Text | Android keys (Back, Home…) or typed text |
| Call | Run another macro |
| Solve puzzle | Read, solve and play the board (see Chapter 4) |
| Screenshot, Log, Stop | Debugging and early exit |

Each step also has options: delay after, repeat, and what to do on failure (continue, stop, retry). Press ▶ on a single step to try it, or **Run on instance** for the whole macro, and watch the live run log.

![Macro editor with a loop that taps coins](docs/images/macro-editor.png)

The macro above reads like a sentence: *"Up to 10 times, until no coin is left: tap a coin, then wait 1 to 3 seconds."*

### ▶️ Run bot: let it go

The **Run bot** tab lists everything this game can run: its own bot script (`automation.py`) and each saved macro. Choose **Runs** (`1` = once, `0` = until you press Stop) and the **Pause** between runs, then start it. Its output streams into the log.

> 💡 For UI development: `python -m studio --no-browser` in one terminal and `npm run dev` in `studio/frontend` in another.

---

## 🐍 Chapter 3: Code bots for real farming

Macros are linear. Real farming isn't: popups appear, battles end at random times, energy runs out. A **code bot** handles this with a simple idea: *look at the screen, find the first known thing on it, react, repeat.*

```mermaid
stateDiagram-v2
    [*] --> Look
    Look --> Stop: no_energy.png seen
    Look --> Collect: victory.png seen
    Look --> TapOK: ok.png seen
    Look --> Battle: battle.png seen
    Look --> Idle: nothing for 2 min
    Collect --> Look
    TapOK --> Look
    Battle --> Look
    Idle --> Look: press Back
    Stop --> [*]
```

That whole diagram is this code (from [`examples/auto_farm_bot.py`](examples/auto_farm_bot.py)):

```python
from android_controller import BlueStacksController, Bot

controller = BlueStacksController()
controller.connect_adb(0)
bot = Bot(controller, 0, templates_dir="game_solutions/my_game/templates")

def on_victory(bot, point):
    bot.tap(point)
    bot.retry(lambda: bot.wait_for("ok.png", timeout=5) and bot.tap_if_seen("ok.png"), attempts=2)

bot.run(
    {
        "no_energy.png": Bot.STOP,   # dict order = priority: stop conditions first
        "victory.png":   on_victory,
        "ok.png":        Bot.TAP,
        "battle.png":    Bot.TAP,
    },
    idle_timeout=120,                                   # nothing recognised for 2 min…
    on_idle=lambda b: b.controller.back(b.vm_index),    # …press Back so it never hangs
)
```

### The `Bot` toolbox

| Method | Does |
|---|---|
| `bot.find("x.png")` | Centre of the item on screen, or `None` |
| `bot.tap(point)` | Tap with a small random offset |
| `bot.tap_if_seen("x.png")` | Find and tap in one go |
| `bot.wait_for(["a.png", "b.png"], timeout=10)` | Wait until any appears, returns `(name, point)` |
| `bot.retry(action, attempts=3)` | Try again with random pauses |
| `bot.sleep()` | Random human pause (`delay=(0.4, 1.0)` by default) |
| `bot.run({...}, idle_timeout, on_idle)` | The state loop above |

**Tip:** use Bot Studio's scale-tolerant matcher in code too, so crops from the Capture tab work at any size:

```python
from studio.matcher import bot_matcher
bot = Bot(controller, 0, templates_dir=..., matcher=bot_matcher)
```

### The controller underneath

When you need raw control, `BlueStacksController` has it all, always with the instance index first:

```python
bs.take_screenshot_image(0)            # PIL image at the device's real resolution
bs.tap(0, x, y)
bs.swipe(0, x1, y1, x2, y2, duration_ms=300)
bs.drag(0, x1, y1, x2, y2)
bs.long_press(0, x, y)
bs.back(0); bs.home(0)
bs.find_text_coordinates(0, "Play")    # Tesseract OCR
bs.start_vm(1); bs.stop_vm(1)          # launch / close an emulator instance
bs.execute_adb_command(0, "am force-stop com.some.game")
```

To farm on several instances, run one bot per instance index.

---

## 🧩 Chapter 4: Puzzle solvers

Some games aren't about tapping fast, they're about thinking. For logic puzzles the bot **reads** the board, **solves** it, then **plays** the answer.

```mermaid
flowchart LR
    S["📸 Screenshot"] --> R["Read board<br/>colours → regions (OpenCV)<br/>digits → Tesseract"]
    R --> V["Solve<br/>built-in Sudoku / Crowns<br/>or your solver.py"]
    V --> P["Play moves<br/>tap cells, number pad,<br/>drags, undo"]
```

### In the Studio (Puzzle tab)

1. Capture a screenshot with the puzzle on it.
2. Draw a box around the board and set rows × columns.
3. Choose what to read (digits, colours) and the solver: **Sudoku**, **Crowns**, or **custom**.
4. If the game has a number pad, click each button once to mark it.
5. Press **Read board**, check the grid, **Solve**, then **Play solution**. **Live solve & play** does all three on the current screen.

Everything is saved in `game_solutions/<game>/board.json`, so next time it's one click, or the **Solve puzzle** step inside a macro.

![Puzzle tab solving a Sudoku](docs/images/puzzle-sudoku.png)

### Your own solver

For a new kind of puzzle, add `game_solutions/<game>/solver.py`:

```python
def solve(board):
    # board = {"rows": 9, "cols": 9, "digits": [[5, None, ...], ...], "colors": [[0, 0, 1, ...], ...]}
    return [
        {"cell": [0, 1], "button": "3"},   # tap cell, then number-pad button "3"
        {"cell": [2, 4], "taps": 2},       # double-tap a cell
        {"cell": [0, 0], "drag_to": [0, 3]},
        {"button": "undo"},
    ]
```

### A finished example: Crowns 👑

`game_solutions/crowns/` plays **Crowns** in *Daily Logic Puzzles* end to end with no setup at all. It finds the board on screen by itself, reads any N × N grid and its coloured regions, solves it, and taps every crown. If no board is showing, it opens the app and today's puzzle first.

```bat
python -m game_solutions.crowns.automation 0
```

It also appears in the Studio's **Run bot** tab, so you can play it every day on repeat.

---

## 🗺️ Chapter 5: Adding your own game

```mermaid
flowchart TD
    A["＋ New game in Studio<br/>creates game_solutions/my_game/"] --> B["Capture its buttons and items"]
    B --> Q{"What kind of game?"}
    Q -->|"fixed routine"| M["📜 Macro"]
    Q -->|"react to the screen"| C["🐍 Code bot with Bot.run"]
    Q -->|"logic puzzle"| P["🧩 board.json + solver.py"]
    M & C & P --> R["▶️ Run bot tab"]
```

Pick the lightest option that works. The folder ends up like this:

```text
game_solutions/my_game/
├── templates/      gold_coin.png, battle.png, ok.png …   (transparent PNG cut-outs)
├── macros/         daily_rewards.json, farm.json …
├── board.json      puzzle grid (only for puzzles)
├── solver.py       custom solver (optional)
└── automation.py   code bot with main(vm_index), shown in Run bot (optional)
```

### Golden rules for a bot that behaves

- ⏱️ **Random ranges, never fixed sleeps.** `1 to 3 s`, not `2 s`.
- 🛑 **Stop conditions first** in `Bot.run` (out of energy, error screens).
- 🧯 **Always set `idle_timeout` + `on_idle`** so a surprise popup never freezes the bot.
- 🎯 **Tune thresholds per item**, not globally.
- ✂️ **Cut templates from the same game**, at its real resolution.

### ⏲️ Timed level macros (real-time battles)

For levels where *when* you move matters: record yourself playing once (e.g. following a guide video), then replay the same drags at the same moments. The clock starts on the level's first frame, spotted by a template you cut in the Studio (something only shown in battle).

```bat
python -m studio.timeline record top_lords breakout_36_hard --start battle_start.png --seconds 120
python -m studio.timeline play   top_lords breakout_36_hard
```

It saves `game_solutions/<game>/timelines/<name>.json`: a list of `{"t": 3.1, "drag": [[x1,y1],[x2,y2]], "ms": 380}` / `{"t": 1.2, "tap": [x,y]}`, plus a small random `jitter` range and pixel `offset`. You can also type or fix times by hand.

---

## 🧪 Tests

All tests run offline with synthetic images and a fake controller, so no emulator is needed:

```bat
python -m pytest tests
```

---

## 🩺 When things go wrong

| Symptom | Fix |
|---|---|
| ADB can't see the emulator | Check **Settings → Advanced → Android Debug Bridge** is on. For LDPlayer: **Settings → Advanced → ADB debugging → Open local connection**, and check `set EMULATOR=ldplayer`. For MEmu, check `set EMULATOR=memu`. Look for an old `adb.exe` on PATH (e.g. `platform-tools`): its server clashes with the emulator's own adb. Run `adb kill-server` or remove it from PATH. |
| Wrong instance or port | BlueStacks: numbers follow the order in `bluestacks.conf`. LDPlayer / MEmu: the index from their multi-instance manager. Override paths with `BLUESTACKS_CONF`, `BLUESTACKS_DIR`, `LDPLAYER_DIR`, `MEMU_DIR` or `ADB_PATH`. |
| Screenshots are slow or black | The fast path grabs the emulator window. Don't minimise it or make it much smaller than the phone screen (it falls back to slower ADB screenshots). |
| "UI not built yet" | Run `npm install && npm run build` in `studio/frontend`. |
| Item not found | Re-test it in the Templates tab, lower its threshold a bit, or widen the scale range. |
| Puzzle digits read wrong | Install Tesseract (or set `TESSERACT_CMD`) and increase the cell *inset* so grid lines are ignored. |

---

## 🧰 Built with

Python · OpenCV · Tesseract OCR · GrabCut · Segment Anything (optional) · FastAPI · React + TypeScript (Vite) · adbutils.
Everything is **free and runs offline**. No paid or cloud APIs.
