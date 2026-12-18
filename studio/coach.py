"""Coach page backend (Top Lords Breakout): replay a recorded run with its planned and actual army path, keep Brian's
pins ("the army should be here at this moment"), start runs that follow them and watch them live (read-only: the game is never paused).

Coach file: game_solutions/top_lords/timelines/coach_<stage>_<difficulty>.json {"keys": Brian's path [[t, x]] (guide clock and
units, replaces the video's moves), "stops": [t] (points Brian changed), "pins": older pins not yet merged,
"accepted_until", "versions": [{"at", "until", "run", "keys"}]}. Read by replay_held.py (COACH env, set by auto.py)."""
import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
GAME = ROOT / "game_solutions" / "top_lords"
GUIDE = GAME / "guide"
SCREENS = ROOT / "screens"
VIDEOS = ROOT.parent / "videos"  # auto.py keeps guide downloads next to the repo
sys.path.insert(0, str(GUIDE))
import coach_live  # noqa: E402
STOP = SCREENS / "coach_stop"  # Stop on the Coach page: replay_held.py / auto.py end the try cleanly when it appears

router = APIRouter(prefix="/api/coach")
RUN = re.compile(r"^lvl36_run\d+$")
FILE = re.compile(r"^(t\d+\.\d\.jpg|end\.jpg|game\.mp4)$")
DIFFS = ("hard", "nightmare")
_won = {}


def _diff(d: str) -> str:
    if d not in DIFFS: raise HTTPException(400, f"difficulty must be one of {DIFFS}")
    return d


def coach_file(stage: int, d: str) -> Path:
    return GAME / "timelines" / f"coach_{stage}_{d}.json"


def moves_file(stage: int, d: str) -> Optional[Path]:
    """The move list auto.py plays for this stage (guide download dir, edits merged): newest if several guides."""
    c = glob.glob(str(VIDEOS / f"lvl{stage}{d[0]}_*" / "moves.json"))
    return Path(max(c, key=os.path.getmtime)) if c else None


def runs_of(stage: int, d: str) -> List[Path]:
    """Run folders of a stage, newest first. auto.py names them lvl36_run<stage><try, 3+ digits>.
    shortcut: names alone can't tell stage 1 try 5xx from stage 15; meta.json (new runs) says which coach file was used."""
    out = []
    for p in SCREENS.glob(f"lvl36_run{stage}*"):
        tail = p.name[len(f"lvl36_run{stage}"):]
        if not (tail.isdigit() and len(tail) >= 3 and (p / "log.csv").is_file()): continue
        m = p / "meta.json"
        if m.is_file():
            c = json.load(open(m)).get("coach") or ""
            if c and not c.endswith(f"coach_{stage}_{d}.json"): continue
        out.append(p)
    return sorted(out, key=lambda p: -p.stat().st_mtime)


def won(run: Path) -> Optional[bool]:
    end = run / "end.jpg"
    if not end.is_file(): return None
    if run.name not in _won:
        import auto
        _won[run.name] = bool(auto.is_victory(str(end)))
    return _won[run.name]


def read_log(run: Path):
    """[[t, troop x, planned x, divider, act]] in screen fractions (planned = target world x + divider)."""
    rows, div = [], None
    for line in open(run / "log.csv"):
        p = line.rstrip("\n").split(",")
        if len(p) < 7: continue
        try:
            t, tgt = float(p[0]), float(p[3])
            div = float(p[4]) if p[4] else div
        except ValueError:
            continue
        if div is None: continue
        rows.append([t, float(p[1]) if p[1] else None, round(tgt + div, 4), div, p[6].strip()])
    return rows


def fit_kx(rows, keys) -> float:
    """Guide units -> world units, from the run's own targets vs the move list (old runs have no meta.json)."""
    kt, kx = np.array(keys, float).T
    r = [(row[2] - row[3]) / k for row in rows for k in [float(np.interp(row[0], kt, kx))] if abs(k) > 0.08]
    return float(np.clip(np.median(r), 0.4, 1.2)) if r else 0.72


def run_dir(name: str) -> Path:
    if not RUN.match(name) or not (SCREENS / name).is_dir(): raise HTTPException(404, f"run {name} not found")
    return SCREENS / name


# ---- stages, pins, runs ------------------------------------------------------------------------------------------
@router.get("/stages")
def stages():
    out = []
    for k, ids in json.load(open(GAME / "guides.json")).items():
        if k.startswith("_"): continue
        d, s = k.split(); s = int(s)
        out.append({"stage": s, "difficulty": d, "won": (GAME / "timelines" / f"breakout_{s}_{d}.json").is_file(),
                    "moves": bool(moves_file(s, d)), "edited": "keys" in _data(s, d), "accepted": _data(s, d).get("accepted_until", 0)})
    return sorted(out, key=lambda x: (x["difficulty"], x["stage"]))


def _data(stage: int, d: str) -> dict:
    f = coach_file(stage, d)
    return json.load(open(f)) if f.is_file() else {}


@router.get("/stage/{d}/{stage}")
def stage_info(d: str, stage: int):
    mf = moves_file(stage, _diff(d))
    if not mf: raise HTTPException(404, f"No move list for {d} {stage} yet: run the stage once with auto.py")
    import moves
    video = json.load(open(mf))["keys"]; c = _data(stage, d)
    draft = moves.apply_pins({"keys": c.get("keys") or video}, c.get("pins", []))["keys"]  # older pin files
    runs = [{"name": r.name, "time": r.stat().st_mtime, "won": won(r)} for r in runs_of(stage, d)[:40]]
    return {"keys": draft, "video_keys": video, "stops": c.get("stops", []), "accepted_until": c.get("accepted_until", 0),
            "versions": c.get("versions", []), "guide": mf.parent.name.split("_", 1)[1], "runs": runs}


@router.get("/stage/{d}/{stage}/video_track")
def video_track(d: str, stage: int):
    """The guide video's raw army path, every frame, no rules or move fitting: [[t, x]] in the move list's units
    (troop minus wall / road centre). Read from auto.track's full-frame-rate cache next to the video."""
    mf = moves_file(stage, _diff(d))
    if not mf: raise HTTPException(404, f"No move list for {d} {stage} yet")
    npz, csv = mf.parent / f"{mf.parent.name}.mp4.track0.npz", mf.parent / "plan_world.csv"
    if npz.is_file(): r = np.load(npz, allow_pickle=True)["r"]
    elif csv.is_file(): r = np.atleast_2d(np.genfromtxt(csv, delimiter=",", skip_header=1, usecols=(0, 1, 2)))  # 0.1 s steps
    else: raise HTTPException(404, "No tracked video yet: run the stage once with auto.py")
    w = r[:, 1] - r[:, 2]; ok = ~np.isnan(w)
    return {"track": [[round(float(t), 3), round(float(x), 4)] for t, x in zip(r[ok, 0], w[ok])]}


class Draft(BaseModel):
    keys: List[List[float]]
    stops: List[float] = []


@router.put("/stage/{d}/{stage}/keys")
def save_keys(d: str, stage: int, body: Draft):
    """Brian's edited path (guide clock, guide units). Replaces the video's moves for the next runs."""
    keys = sorted(([round(t, 3), round(x, 4)] for t, x in body.keys), key=lambda k: k[0])
    if len(keys) < 2 or any(b[0] <= a[0] for a, b in zip(keys, keys[1:])): raise HTTPException(400, "path points need increasing times")
    c = _data(stage, _diff(d)); c.update(keys=keys, stops=sorted({round(t, 3) for t in body.stops}), pins=[])
    coach_live.write_json(str(coach_file(stage, d)), c)
    return {"ok": True}


class Accept(BaseModel):
    until: float
    run: str = ""


@router.post("/stage/{d}/{stage}/accept")
def accept(d: str, stage: int, body: Accept):
    """Brian checked a run: the path is right up to `until`. Saved as a new version; runs in between never are."""
    c = _data(stage, _diff(d))
    if "keys" not in c: c["keys"] = stage_info(d, stage)["keys"]
    c.setdefault("versions", []).append({"at": time.strftime("%Y-%m-%d %H:%M"), "until": round(body.until, 2), "run": body.run, "keys": c["keys"]})
    c["accepted_until"] = round(body.until, 2); c["stops"] = [t for t in c.get("stops", []) if t > body.until]
    coach_live.write_json(str(coach_file(stage, d)), c)
    return {"ok": True, "version": len(c["versions"])}


class Until(BaseModel):
    until: float


@router.put("/stage/{d}/{stage}/accepted")
def move_accepted(d: str, stage: int, body: Until):
    """Brian dragged the "accepted up to" line: move it (and the newest version's mark) without a new version."""
    c = _data(stage, _diff(d)); u = round(max(0.0, body.until), 2)
    c["accepted_until"] = u; c["stops"] = [t for t in c.get("stops", []) if t > u]
    if c.get("versions"): c["versions"][-1]["until"] = u
    coach_live.write_json(str(coach_file(stage, d)), c)
    return {"ok": True, "accepted_until": u}


@router.get("/runs/{name}")
def run_info(name: str, stage: int, d: str):
    r = run_dir(name); rows = read_log(r); m = r / "meta.json"
    kx = json.load(open(m)).get("kx") if m.is_file() else None
    if kx is None:
        mf = moves_file(stage, _diff(d)); kx = fit_kx(rows, json.load(open(mf))["keys"]) if mf else 0.72
    frames = sorted(float(p.name[1:-4]) for p in r.glob("t*.jpg"))
    mj = json.load(open(m)) if m.is_file() else {}  # game.mp4: video time v = battle time v + video_t0 (replay_held.py)
    video = (r / "game.mp4").is_file() and mj.get("video_t0") is not None
    return {"rows": rows, "kx": kx, "frames": frames, "won": won(r), "end": (r / "end.jpg").is_file(), "video": video, "video_t0": mj.get("video_t0") if video else None,
            "video_v": int((r / "game.mp4").stat().st_mtime) if video else 0}  # in the video URL: browsers had cached a replaced video


@router.get("/runs/{name}/{file}")
def run_file(name: str, file: str):
    if not FILE.match(file): raise HTTPException(400, "bad file name")
    p = run_dir(name) / file
    if not p.is_file(): raise HTTPException(404, f"{file} not found")
    return FileResponse(p, headers={"Cache-Control": "no-cache" if file == "game.mp4" else "max-age=86400"})  # a video can be replaced


# ---- playing -------------------------------------------------------------------------------------------------------
class Play:
    proc: Optional[subprocess.Popen] = None
    log: deque = deque(maxlen=300)
    stage = (0, "")


class PlayReq(BaseModel):
    tries: int = 1


def _reader(p):
    for line in p.stdout:
        Play.log.append(line.rstrip())


def measured_lag(stage: int, d: str, n: int = 5) -> Optional[float]:
    """How late the army followed the bot's aim in the stage's newest tries (median, s): the coached aim leads by it."""
    import moves
    lags = []
    for r in runs_of(stage, d)[:n]:
        a = [row for row in read_log(r) if row[1] is not None]
        if len(a) < 50: continue
        t = np.array([row[0] for row in a]); w = np.array([row[1] - row[3] for row in a]); aim = np.array([row[2] - row[3] for row in a])
        mj = json.load(open(r / "meta.json")) if (r / "meta.json").is_file() else {}
        lag = moves.fit_lag(t, w, aim)
        if lag is not None: lags.append(lag)
    return float(np.clip(np.median(lags), 0.05, 0.3)) if lags else None


@router.post("/stage/{d}/{stage}/play")
def play(d: str, stage: int, body: PlayReq):
    if Play.proc and Play.proc.poll() is None: raise HTTPException(409, "a run is already going: stop it first")
    mf = moves_file(stage, _diff(d))
    if not mf: raise HTTPException(404, f"No move list for {d} {stage} yet")
    gid = mf.parent.name.split("_", 1)[1]
    SCREENS.mkdir(exist_ok=True)
    n0 = max([int(p.name[len(f"lvl36_run{stage}"):]) for p in SCREENS.glob(f"lvl36_run{stage}*") if p.name[len(f"lvl36_run{stage}"):].isdigit()
              and len(p.name) - len(f"lvl36_run{stage}") >= 3] + [0])  # every try its own folder (one reused folder mixed the pictures of 15 tries)
    env = dict(os.environ, EMULATOR=os.environ.get("EMULATOR", "memu"), TITLE_CHECKED=gid, PYTHONUNBUFFERED="1", TRYWAIT="180", QUICK="1", TRY0=str(n0))
    lag = measured_lag(stage, _diff(d))
    if lag is not None: env["COACHLAG"] = f"{lag:.2f}"
    coach_live.write_json(str(SCREENS / "coach_state.json"), {}); STOP.unlink(missing_ok=True)
    Play.log.clear(); Play.stage = (stage, d)
    Play.proc = subprocess.Popen([sys.executable, "-u", "-m", "game_solutions.top_lords.guide.auto", str(stage), "--difficulty", d,
                                  "--tries", str(max(1, min(body.tries, 20))), "--video", gid], cwd=ROOT, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, bufsize=1)
    import threading
    threading.Thread(target=_reader, args=(Play.proc,), daemon=True).start()
    return {"ok": True}


def _state():
    try: return json.load(open(SCREENS / "coach_state.json"))
    except (OSError, ValueError): return {}


@router.get("/play")
def play_status():
    running = bool(Play.proc and Play.proc.poll() is None); stage, d = Play.stage; run = frame = None
    st = _state() if running else {}
    if running and stage:
        rs = [SCREENS / st["run"]] if RUN.match(st.get("run") or "") else runs_of(stage, d)[:1]
        if rs and rs[0].is_dir() and rs[0].stat().st_mtime > time.time() - 120:
            run = rs[0].name; fr = sorted(rs[0].glob("t*.jpg"), key=lambda p: p.name)
            frame = fr[-1].name if fr else None
    return {"running": running, "stage": stage, "difficulty": d, "run": st.get("run") or run, "frame": frame, "state": st, "log": list(Play.log)[-60:]}


@router.post("/play/stop")
def play_stop():
    """Ask the try to end (it stops on its own and saves the game video), force it only if it hangs."""
    p = Play.proc
    if p and p.poll() is None:
        STOP.touch()
        try: p.wait(40)  # ends the battle loop at once; then ~2 s result screen + copying the video
        except subprocess.TimeoutExpired:
            if os.name == "nt": subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
            else: p.kill()
            import recorder; recorder.stop_device()  # a killed try can leave screenrecord running
    return {"ok": True}
