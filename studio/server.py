"""Bot Studio backend: a local FastAPI app the React UI talks to (http://127.0.0.1:8765)."""
import base64
import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from studio import matcher, puzzle, segment
from studio.macro_runner import MacroRunner, StopMacro

ROOT = Path(__file__).resolve().parent.parent
GAMES = ROOT / "game_solutions"
DIST = Path(__file__).resolve().parent / "frontend" / "dist"
NAME = re.compile(r"^[\w][\w\- .]{0,63}$")

app = FastAPI(title="Bot Studio")
_controller = None


def controller():
    global _controller
    if _controller is None:
        try:
            from android_controller import BlueStacksController
            _controller = BlueStacksController()
        except Exception as e:  # adb missing, etc.
            raise HTTPException(503, f"BlueStacks controller unavailable: {e}")
    return _controller


def safe(name: str) -> str:
    if not NAME.match(name or "") or ".." in name:
        raise HTTPException(400, f"Invalid name '{name}': use letters, numbers, space, - _ .")
    return name


def game_dir(game: str, sub: str = "") -> Path:
    d = GAMES / safe(game) / sub
    if not (GAMES / game).is_dir():
        raise HTTPException(404, f"Game '{game}' not found")
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(404, f"{path.name} not found")
    return img


def b64_png(img: np.ndarray) -> str:
    return base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()


def decode_b64(data: str, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray:
    raw = base64.b64decode(data.split(",", 1)[-1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), flags)
    if img is None:
        raise HTTPException(400, "Could not decode image")
    return img


def live_screen(vm: int) -> np.ndarray:
    img = controller().take_screenshot_image(vm, refresh_display=False)
    if img is None:
        raise HTTPException(502, f"Screenshot from instance {vm} failed. Is BlueStacks running with ADB enabled?")
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def list_files(d: Path, ext: str) -> List[str]:
    return sorted((p.name for p in d.glob(f"*{ext}")), key=lambda n: -(d / n).stat().st_mtime)


# ---- games ---------------------------------------------------------------
@app.get("/api/games")
def games():
    return sorted(p.name for p in GAMES.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))


class NewGame(BaseModel):
    name: str


@app.post("/api/games")
def create_game(body: NewGame):
    d = GAMES / safe(body.name.strip().lower().replace(" ", "_"))
    for sub in ("templates", "macros", "screenshots"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return {"name": d.name}


@app.get("/api/info")
def info():
    return {"sam_available": segment.sam_available(), "sam_model": segment.SAM_MODEL}


# ---- screenshots -----------------------------------------------------------
@app.get("/api/games/{game}/screenshots")
def screenshots(game: str):
    return list_files(game_dir(game, "screenshots"), ".png")


@app.get("/api/games/{game}/screenshots/{name}")
def screenshot_file(game: str, name: str):
    return FileResponse(game_dir(game, "screenshots") / safe(name), headers={"Cache-Control": "no-store"})


class Capture(BaseModel):
    vm: int = 0


@app.post("/api/games/{game}/screenshots/capture")
def capture(game: str, body: Capture):
    name = time.strftime("shot_%Y%m%d_%H%M%S.png")
    cv2.imwrite(str(game_dir(game, "screenshots") / name), live_screen(body.vm))
    return {"name": name}


class Upload(BaseModel):
    name: str
    data: str  # base64 / data URL


@app.post("/api/games/{game}/screenshots/upload")
def upload(game: str, body: Upload):
    name = safe(Path(body.name).stem + ".png")
    cv2.imwrite(str(game_dir(game, "screenshots") / name), decode_b64(body.data, cv2.IMREAD_COLOR))
    return {"name": name}


@app.delete("/api/games/{game}/screenshots/{name}")
def delete_screenshot(game: str, name: str):
    (game_dir(game, "screenshots") / safe(name)).unlink(missing_ok=True)
    return {"ok": True}


# ---- selection -------------------------------------------------------------
class Segment(BaseModel):
    screenshot: str
    method: str  # grabcut | sam | wand
    rect: Optional[List[int]] = None  # x, y, w, h
    points: List[Dict[str, Any]] = []  # {x, y, label}
    tolerance: int = 24
    contiguous: bool = True


@app.post("/api/games/{game}/segment")
def do_segment(game: str, body: Segment):
    img = read_image(game_dir(game, "screenshots") / safe(body.screenshot))
    try:
        if body.method == "grabcut":
            mask = segment.grabcut(img, body.rect, body.points)
        elif body.method == "sam":
            if not segment.sam_available():
                raise HTTPException(501, "Segment Anything needs: pip install ultralytics")
            mask = segment.sam(img, body.rect, body.points)
        elif body.method == "wand":
            p = body.points[0]
            mask = segment.magic_wand(img, int(p["x"]), int(p["y"]), body.tolerance, body.contiguous)
        else:
            raise HTTPException(400, f"Unknown method {body.method}")
    except (ValueError, IndexError, KeyError) as e:
        raise HTTPException(400, str(e) or "Missing box or points")
    return {"mask": b64_png(mask)}


# ---- templates ---------------------------------------------------------------
@app.get("/api/games/{game}/templates")
def templates(game: str):
    d = game_dir(game, "templates")
    out = []
    for n in sorted(p.name for p in d.glob("*.png")):
        img = cv2.imread(str(d / n), cv2.IMREAD_UNCHANGED)
        out.append({"name": n[:-4], "w": int(img.shape[1]), "h": int(img.shape[0])} if img is not None else {"name": n[:-4]})
    return out


@app.get("/api/games/{game}/templates/{name}.png")
def template_file(game: str, name: str):
    return FileResponse(game_dir(game, "templates") / f"{safe(name)}.png", headers={"Cache-Control": "no-store"})


class SaveTemplate(BaseModel):
    name: str
    screenshot: str
    mask: str  # PNG data URL, white = keep
    overwrite: bool = False


@app.post("/api/games/{game}/templates")
def save_template(game: str, body: SaveTemplate):
    path = game_dir(game, "templates") / f"{safe(body.name)}.png"
    if path.exists() and not body.overwrite:
        raise HTTPException(409, f"'{body.name}' already exists")
    img = read_image(game_dir(game, "screenshots") / safe(body.screenshot))
    mask = decode_b64(body.mask, cv2.IMREAD_UNCHANGED)
    if mask.ndim == 3:  # canvas PNG: use alpha if present, else brightness
        mask = mask[:, :, 3] if mask.shape[2] == 4 else cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.shape[:2] != img.shape[:2]:
        raise HTTPException(400, "Mask size does not match the screenshot")
    try:
        cv2.imwrite(str(path), segment.cut_out(img, mask))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"name": body.name}


@app.delete("/api/games/{game}/templates/{name}")
def delete_template(game: str, name: str):
    (game_dir(game, "templates") / f"{safe(name)}.png").unlink(missing_ok=True)
    return {"ok": True}


class MatchReq(BaseModel):
    template: str
    screenshot: Optional[str] = None  # saved screenshot, or live from vm when empty
    vm: int = 0
    threshold: float = 0.8
    scale_min: float = 0.5
    scale_max: float = 2.0
    region: Optional[List[int]] = None


@app.post("/api/games/{game}/match")
def match(game: str, body: MatchReq):
    if body.screenshot:
        screen = read_image(game_dir(game, "screenshots") / safe(body.screenshot))
    else:
        screen = live_screen(body.vm)
    t = time.time()
    found = matcher.find_all(screen, str(game_dir(game, "templates") / f"{safe(body.template)}.png"),
                             body.threshold, body.scale_min, body.scale_max, region=body.region)
    return {"matches": found, "ms": int((time.time() - t) * 1000),
            "image": None if body.screenshot else b64_png(screen)}


# ---- macros ------------------------------------------------------------------
@app.get("/api/games/{game}/macros")
def macros(game: str):
    return sorted(p.stem for p in game_dir(game, "macros").glob("*.json"))


@app.get("/api/games/{game}/macros/{name}")
def get_macro(game: str, name: str):
    path = game_dir(game, "macros") / f"{safe(name)}.json"
    if not path.exists():
        raise HTTPException(404, "Macro not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.put("/api/games/{game}/macros/{name}")
def put_macro(game: str, name: str, body: Dict[str, Any]):
    path = game_dir(game, "macros") / f"{safe(name)}.json"
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return {"ok": True}


@app.delete("/api/games/{game}/macros/{name}")
def delete_macro(game: str, name: str):
    (game_dir(game, "macros") / f"{safe(name)}.json").unlink(missing_ok=True)
    return {"ok": True}


# ---- puzzles -----------------------------------------------------------------
@app.get("/api/games/{game}/puzzle/config")
def puzzle_config(game: str):
    return puzzle.load_config(str(game_dir(game)))


@app.put("/api/games/{game}/puzzle/config")
def put_puzzle_config(game: str, body: Dict[str, Any]):
    puzzle.save_config(str(game_dir(game)), {**puzzle.DEFAULT_CONFIG, **body})
    return {"ok": True}


class PuzzleReq(BaseModel):
    screenshot: Optional[str] = None  # saved screenshot, or live when empty
    vm: int = 0
    board: Optional[Dict[str, Any]] = None


@app.post("/api/games/{game}/puzzle/read")
def puzzle_read(game: str, body: PuzzleReq):
    img = read_image(game_dir(game, "screenshots") / safe(body.screenshot)) if body.screenshot else live_screen(body.vm)
    try:
        return {"board": puzzle.read_board(img, puzzle.load_config(str(game_dir(game)))),
                "image": None if body.screenshot else b64_png(img)}
    except (ValueError, RuntimeError, ImportError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/games/{game}/puzzle/solve")
def puzzle_solve(game: str, body: PuzzleReq):
    if not body.board:
        raise HTTPException(400, "Read the board first")
    gdir = str(game_dir(game))
    t = time.time()
    try:
        moves = puzzle.solve(body.board, puzzle.load_config(gdir), gdir)
    except Exception as e:  # user solver code can raise anything
        raise HTTPException(400, f"{type(e).__name__}: {e}")
    return {"moves": moves, "ms": int((time.time() - t) * 1000)}


# ---- running -----------------------------------------------------------------
class Run:
    lock = threading.Lock()
    thread: Optional[threading.Thread] = None
    stop = threading.Event()
    log: deque = deque(maxlen=1000)
    seq = 0
    step = ""
    macro = ""


def _log(msg: str) -> None:
    with Run.lock:
        Run.seq += 1
        Run.log.append({"n": Run.seq, "t": time.strftime("%H:%M:%S"), "msg": msg})


class RunReq(BaseModel):
    macro: Optional[str] = None
    inline: Optional[Dict[str, Any]] = None  # run unsaved steps (e.g. "test this step")
    vm: int = 0
    repeat: int = 1      # runs in a row; 0 = until Stop is pressed (unattended farming)
    pause: float = 0     # seconds between runs


def _start(name: str, once, repeat: int, pause: float) -> None:
    """Run once() `repeat` times (0 = forever) in the background, logging to the Studio's run log."""
    if Run.thread and Run.thread.is_alive():
        raise HTTPException(409, "A bot is already running")
    Run.stop = threading.Event()
    Run.macro = name

    def work():
        start, i = time.time(), 0
        try:
            while not Run.stop.is_set() and (repeat <= 0 or i < repeat):
                i += 1
                if repeat != 1:
                    _log(f"── run {i}{'' if repeat <= 0 else f' of {repeat}'} ──")
                once()
                if Run.stop.wait(pause if (repeat <= 0 or i < repeat) else 0):
                    break
            _log(f"{'■ stopped after' if Run.stop.is_set() else '✔ finished'} {i} run(s) in {time.time() - start:.1f}s")
        except StopMacro as e:
            _log(f"■ stopped: {e}")
        except Exception as e:  # keep the server alive and show the error in the UI
            _log(f"✗ error: {type(e).__name__}: {e}")
        finally:
            Run.step = ""

    Run.thread = threading.Thread(target=work, daemon=True)
    Run.thread.start()


@app.post("/api/games/{game}/run")
def run(game: str, body: RunReq):
    macro = body.inline or get_macro(game, body.macro)
    gdir = str(game_dir(game))
    ctl = controller()
    runner = lambda: MacroRunner(ctl, body.vm, gdir, _log, Run.stop,
                                 lambda sid: setattr(Run, "step", sid)).run_macro(macro)
    _start(macro.get("name") or body.macro or "test", runner, body.repeat, body.pause)
    return {"ok": True}


# ---- game bots: game_solutions/<game>/automation.py with main(vm_index) -------
@app.get("/api/games/{game}/bots")
def bots(game: str):
    """What can run for this game: its own bot script (puzzle solvers etc.) and its saved macros."""
    script = game_dir(game) / "automation.py"
    doc = ""
    if script.is_file():
        m = re.search(r'^"""(.*?)"""', script.read_text(encoding="utf-8"), re.S)
        doc = " ".join(m.group(1).strip().split("\n\n")[0].split()) if m else ""  # first paragraph
    return {"script": script.is_file(), "script_doc": doc, "macros": macros(game)}


class LogWriter:
    """print() from a bot script -> Studio run log, one line per log entry."""
    def __init__(self):
        self.buf = ""

    def write(self, s: str) -> int:
        self.buf += s
        *lines, self.buf = self.buf.split("\n")
        for line in lines:
            if line.strip():
                _log(line)
        return len(s)

    def flush(self) -> None:
        pass


@app.post("/api/games/{game}/run_bot")
def run_bot(game: str, body: RunReq):
    if not (game_dir(game) / "automation.py").is_file():
        raise HTTPException(404, f"{game} has no automation.py bot")
    import contextlib
    import importlib
    import sys
    # drop the game's cached modules so edits to its bot take effect without restarting the studio
    pkg = f"game_solutions.{safe(game)}"
    for name in [m for m in sys.modules if m == pkg or m.startswith(pkg + ".")]:
        del sys.modules[name]
    module = importlib.import_module(f"{pkg}.automation")

    def once():
        with contextlib.redirect_stdout(LogWriter()):
            code = module.main(body.vm)
        if code:
            raise RuntimeError(f"bot exited with code {code}")

    _start(f"{game} bot", once, body.repeat, body.pause)
    return {"ok": True}

@app.post("/api/stop")
def stop():
    Run.stop.set()
    return {"ok": True}


@app.get("/api/status")
def status(since: int = 0):
    with Run.lock:
        lines = [l for l in Run.log if l["n"] > since]
    return {"running": bool(Run.thread and Run.thread.is_alive()), "macro": Run.macro, "step": Run.step, "log": lines}


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="ui")
