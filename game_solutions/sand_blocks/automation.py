"""Play Sand Blocks levels: read the board, follow the planner's queue of drags (player.py: each
drag checked on screen before the next), tap Continue between levels.

    python -m game_solutions.sand_blocks.automation [levels] [--vm N] [--guide] [--retry]   (EMULATOR=memu for MEmu)

--guide: copy each level's YouTube walkthrough (guide.py) before solving it alone.
"""
import random
from dataclasses import replace
import re
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from pathlib import Path
from PIL import Image

from android_controller import BlueStacksController
from game_solutions.common.touch import Finger, pause

from .detect import find_grids, read_board
from . import guide, level
from .player import Mover, Planner, Speed, shifted
from .solver import reachable

TRACE = Path(__file__).parent / "traces"
DELAY = {"min": 0.05, "max": 0.15}   # pause after a drag (s): the level clock is tight


class Film:
    """A try on video for Bot Studio (levels/<n>.webm, half size): the frames the bot grabs
    anyway, each held till the next (no second capture of the window), on the try's clock."""
    FPS = 8

    def __init__(self, path: Path):
        self.path, self.t0, self.latest, self.on = path, time.time(), None, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def t(self) -> float:
        """Seconds into the video."""
        return round(time.time() - self.t0, 2)

    def _run(self):
        out, n = None, 0
        while self.on:
            a = self.latest
            if a is not None:
                f = cv2.cvtColor(cv2.resize(a.astype(np.uint8), (a.shape[1] // 2, a.shape[0] // 2)), cv2.COLOR_RGB2BGR)
                if out is None:
                    out = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"VP80"), self.FPS, (f.shape[1], f.shape[0]))
                while n <= (time.time() - self.t0) * self.FPS:  # every tick so far, so video time = try time
                    out.write(f)
                    n += 1
            time.sleep(0.5 / self.FPS)
        if out is not None:
            out.release()

    def stop(self) -> str:
        self.on = False
        self.thread.join(timeout=10)
        return self.path.name


FILM: Optional[Film] = None  # the try being filmed: grab() hands it every frame


def grab(c, vm) -> np.ndarray:
    a = np.asarray(c.take_screenshot_image(vm).convert("RGB")).astype(int)
    if FILM is not None:
        FILM.latest = a
    return a


def wait_still(c, vm, top: int, timeout: float = 10.0, quiet: float = 0.9) -> np.ndarray:
    """Wait until the glass and the board stop changing (the sand has finished pouring)."""
    prev, still_since, t0 = grab(c, vm), time.time(), time.time()
    while time.time() - t0 < timeout:
        time.sleep(0.25)
        img = grab(c, vm)
        if np.abs(img[top:1100] - prev[top:1100]).mean() > 0.6:
            still_since = time.time()
        elif time.time() - still_since > quiet:
            return img
        prev = img
    return prev


GAME = "com.uncosoft.wordpuzzle"
SAFE_WORDS = ("continue", "next", "retry", "try again", "restart", "play")  # never coins, shop, boosters


def buttons(img: np.ndarray) -> List[Tuple[str, Tuple[int, int]]]:
    """Big green buttons in the lower part of the screen with the text Tesseract reads on them."""
    import cv2
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    green = ((g > 170) & (r < 140) & (b < 110)).astype(np.uint8)
    red = ((r > 180) & (g < 80) & (b < 90)).astype(np.uint8)  # a hard level's "LEVEL 12" button
    out = []
    grey = ((img.max(-1) < 115) & (img.min(-1) > 45) & (np.ptp(img, -1) < 30)).astype(np.uint8)  # "very hard"
    for m in (green, red, grey):
        m[:400] = 0
        _, _, stats, _ = cv2.connectedComponentsWithStats(m)
        out += [(t, xy) for t, xy in _read_buttons(img, stats) if m is green or LEVEL_BUTTON.fullmatch(t)]
    return out


LEVEL_BUTTON = re.compile(r"\W*level\s*\d+\W*")


def _read_buttons(img, stats):
    import cv2
    from studio.puzzle import _tesseract
    out = []
    for x, y, w, h, area in stats[1:]:
        if area < 3000 or w < 120 or h < 40 or w < 2.2 * h:  # buttons are wide; pits are not
            continue
        crop = img[y:y + h, x:x + w].astype(np.uint8)
        if area < 0.5 * w * h or (crop.min(2) > 190).mean() < 0.02:
            continue  # a pit (hollow, or full of sand with no white text) is not a button
        gray = np.where(crop.min(2) > 190, 0, 255).astype(np.uint8)  # white text -> black on white
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        text = _tesseract().image_to_string(gray, config="--psm 7").strip().lower()
        if not text:  # a badge hanging off the bottom edge (hard levels' skull) hides the text line
            text = _tesseract().image_to_string(gray[:int(gray.shape[0] * 0.7)], config="--psm 7").strip().lower()
        out.append((text, (x + w // 2, y + h // 2)))
    return out


def tap_to_claim(img: np.ndarray) -> Optional[Tuple[int, int]]:
    """Where a free reward screen says "Tap to claim!" (white text near the bottom), else None."""
    from studio.puzzle import _tesseract
    h = img.shape[0]
    band = img[int(h * 0.82):int(h * 0.92)]
    text_px = band.min(2) > 200
    if text_px.mean() < 0.003:
        return None
    gray = np.where(text_px, 0, 255).astype(np.uint8)
    if "tap to claim" not in _tesseract().image_to_string(gray, config="--psm 6").lower():
        return None
    ys, xs = np.nonzero(text_px)
    return int(xs.mean()), int(h * 0.82 + ys.mean())


def in_game(c, vm) -> bool:
    """Back out of anything that isn't the game (the Play Store purchase sheet, an ad page)."""
    focus = c.execute_adb_command(vm, "dumpsys window | grep mCurrentFocus") or ""
    if GAME in focus:
        return True
    print(f"  not in the game ({focus.strip()[:80]}): Back")
    c.execute_adb_command(vm, "input keyevent KEYCODE_BACK")
    return False


def red_close(img: np.ndarray) -> Optional[Tuple[int, int]]:
    """The round red X that closes a popup (top right of the dialog)."""
    import cv2
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    m = ((r > 200) & (g < 90) & (b < 90)).astype(np.uint8)
    m[700:] = 0
    m[:170] = 0  # the lives heart in the top bar is red and round too
    n, _, stats, cen = cv2.connectedComponentsWithStats(m)
    for (x, y, w, h, area), (cx, cy) in zip(stats[1:], cen[1:]):
        mid = img[int(cy) - 5:int(cy) + 6, int(cx) - 5:int(cx) + 6]
        if 30 < w < 90 and 0.75 < w / h < 1.33 and area > 0.4 * w * h and cx > 500 \
                and (mid.min(-1) > 200).mean() > 0.2:  # the white cross
            return int(cx), int(cy)
    return None


def drag_pit(finger: Finger, board, i: int, path, **speed) -> None:
    pit, g = board.pits[i], board.grid
    r0, c0 = min(pit.cells)  # hold its top-left cell
    jx, jy = random.uniform(-8, 8), random.uniform(-8, 8)
    pts = [(x + jx, y + jy) for x, y in (g.center(r0 + dr, c0 + dc) for dr, dc in path)]
    # keep only the corners of the path
    keep = [pts[0]] + [p for k, p in enumerate(pts[1:-1], 1)
                       if (p[0] - pts[k - 1][0]) * (pts[k + 1][1] - p[1])
                       != (p[1] - pts[k - 1][1]) * (pts[k + 1][0] - p[0])] + [pts[-1]]
    finger.drag(keep, **speed)


def level_number(img: np.ndarray) -> Optional[int]:
    """The 'Level N' badge at the top right."""
    import cv2
    from studio.puzzle import _tesseract
    crop = img[95:165, 600:790].astype(np.uint8)
    gray = np.where(crop.min(2) > 200, 0, 255).astype(np.uint8)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    m = re.search(r"(\d+)", _tesseract().image_to_string(gray, config="--psm 7"))
    return int(m.group(1)) if m else None


def guide_move(board, script: List[Dict]) -> Optional[Tuple[int, list]]:
    """The next move of a YouTube guide on the live board; drops moves already done and gives up
    on the guide (empties it) when its move doesn't fit."""
    while script:
        m = script[0]
        frm, to = {tuple(x) for x in m["from"]}, {tuple(x) for x in m["to"]}
        if any(p.color == m["color"] and p.cells == frozenset(to) for p in board.pits):
            script.pop(0)  # already there
            continue
        for i, p in enumerate(board.pits):
            if p.color == m["color"] and p.cells == frozenset(frm):
                o = (min(to)[0] - min(frm)[0], min(to)[1] - min(frm)[1])
                path = reachable(board, i).get(o)
                if path:
                    script.pop(0)
                    return i, path
        print(f"  guide move {m} doesn't fit the board: solver takes over")
        script.clear()
    return None


def _reveals(tr: dict, board):
    """Blocks coming out from under ice (a pit on cells that were ice until now) go to the try's
    record with the number of blocks finished by then; blocks known from earlier tries to be
    still under ice go to the board, for the planner."""
    seen = {frozenset(map(tuple, s["cells"])) for s in tr["seen"]}
    new = [p for p in board.pits if p.cells <= tr["ice"] and p.cells <= tr["prev"] and p.cells not in seen]
    fills = tr["n0"] + len(tr["seen"]) - (len(board.pits) - len(new))
    for p in new:
        print(f"  a {p.color} block came out from under the ice after {fills} finished")
        tr["seen"].append({"after": fills, "color": p.color, "cells": sorted(map(list, p.cells)), "axis": p.axis})
        seen.add(p.cells)
    tr["prev"] = board.blocked
    left = [(max(1, a - fills), p) for a, p in tr["known"] if p.cells not in seen]
    return replace(board, reveals=left) if left else board


def run(c, vm, levels: int = 1, use_guide: bool = False, retry: bool = False) -> int:
    """Play until `levels` levels are won (0: forever). Only ever taps whitelisted buttons,
    pit drags and the popup's close X (which, when out of time, costs a life, never coins).
    use_guide: follow a YouTube walkthrough of each level (guide.py) where one is found.
    retry: after running out of time, take the lost life and try again; by default stop (exit 2)
    on the out-of-time popup so the failed try gets studied first. A run started on a fail popup
    goes on to retry: that is the fixed bot's next try."""
    global FILM
    finger, won, idle, grids, script = Finger(c, vm), 0, time.time(), None, []
    last_move, same, closes, checked = None, 0, 0, 0.0
    planners, t0, played, turn, taps, idle_saved, seen_btns = {}, time.time(), 0, 0, 0, False, []  # one planner per board
    lvl, track = None, {}  # per board: what this try did and found, saved to the level's file at its end

    def finish(won_it: bool):
        global FILM
        video = FILM.stop() if FILM is not None and track else None
        FILM = None
        for kk, tr in track.items():
            level.learn(lvl, kk, tr["log"], tr["seen"], won_it, time.time() - (tr["t0"] or time.time()), video)
        track.clear()
    mover = Mover(lambda: grab(c, vm), lambda b, i, path, **sp: (drag_pit(finger, b, i, path, **sp), pause(DELAY)),
                  Speed())
    while not levels or won < levels:
        if time.time() - idle > 90:
            Image.fromarray(grab(c, vm).astype(np.uint8)).save(TRACE / f"stuck_{time.strftime('%H%M%S')}.png")
            print("Stuck: nothing to do for 90 s (screen saved in traces/).")
            finish(False)
            return 1
        if time.time() - checked > 5:  # an adb round trip: not every frame
            if not in_game(c, vm):
                time.sleep(1.5)
                continue
            checked = time.time()
        img = grab(c, vm)
        btns = buttons(img)
        if not btns and grids is None:
            grids = find_grids(img) or None
            shape = lambda gs: [(round(g.x0), round(g.y0), g.rows, g.cols) for g in gs or []]
            if grids and shape(grids) != shape(find_grids(grab(c, vm))):
                grids = None  # still sliding in: the boards' frames aren't where they settle yet
                time.sleep(0.3)
                continue
            if grids and len(grids) > 1:
                print(f"  {len(grids)} boards")
            lvl = level_number(img) if grids else None
            for _ in range(6 if grids else 0):  # the badge can still be fading in: the level's file and film need it
                if lvl:
                    break
                time.sleep(0.3)
                lvl = level_number(grab(c, vm))
            saved = level.load(lvl) or {"boards": []}
            edits = [d if d and d.get("edited") else None for d in saved["boards"]]
            if grids and any(edits):
                print(f"  level {lvl}: using the board saved in Bot Studio")
                grids = [level.grid_of(edits[k]) if k < len(edits) and edits[k] else g for k, g in enumerate(grids)]
            grid = grids[0] if grids and len(grids) == 1 else None
            if grid and use_guide:
                g = guide.guide(lvl) if lvl else None
                script = list(g["moves"]) if g and (g["rows"], g["cols"]) == (grid.rows, grid.cols) else []
                print(f"level {lvl}: {len(script)} guide moves")
        # a button means a popup is up; boards take turns so both fill while the timer runs
        boards = [] if btns or not grids else [(k, read_board(img, g)) for k, g in enumerate(grids)]
        boards = [(k, b) for k, b in boards if b is not None and b.pits]
        boards = boards[turn % len(boards):] + boards[:turn % len(boards)] if boards else []
        mv = None
        for k, board in boards:
            # the clock starts with the first drag: the level's first plan may take its time
            if k not in planners:
                fix = None if played else level.record(lvl, k, board, img)  # the level's start, for Bot Studio
                planners[k] = Planner.for_level(bool(played), fix and level.opening(fix), fix and level.board_of(fix))
                if not played:
                    if FILM is None and lvl:  # film the try, for Bot Studio
                        level.LEVELS.mkdir(exist_ok=True)
                        FILM = Film(level.LEVELS / f"{lvl}.webm")
                    track[k] = {"n0": len(board.pits), "ice": board.blocked - grids[k].walls - grids[k].glass,
                                "prev": board.blocked, "seen": [], "log": [], "t0": None,
                                "known": [(r["after"], level._pit(r)) for r in (fix or {}).get("reveals", [])]}
            if k in track:
                board = _reveals(track[k], board)
            planner = planners[k]
            mv = guide_move(board, script) if script else None
            if mv is None:
                mv = planner.next(board)  # the queued drag if it still fits the board, else a new plan
            if mv is None and played and time.time() - idle > 12:
                print("  nothing to do for 12 s: a fresh plan or another drag")
                mv = planner.unstick(board)  # never sit out the clock
                if mv is None:
                    idle = time.time() - 6  # no drag at all: look again in a few seconds
            if mv is not None:
                break
        if boards and mv is None:
            if time.time() - idle > 4 and not idle_saved:  # no move while pits wait: keep the evidence
                Image.fromarray(img.astype(np.uint8)).save(TRACE / f"idle_{time.strftime('%H%M%S')}.png")
                print(f"  idle: no move; sand amounts {[b.amounts for _, b in boards]}")
                idle_saved = True
            time.sleep(0.1)
            continue
        idle_saved = False
        if mv is not None:
            turn = k + 1
            i, path = mv
            same = same + 1 if (board.pits[i], path[-1]) == last_move else 0
            last_move = (board.pits[i], path[-1])
            if same >= 6:  # the drag doesn't take even by other routes and plans: misread board or a new object
                Image.fromarray(img.astype(np.uint8)).save(TRACE / f"repeat_{time.strftime('%H%M%S')}.png")
                print("Stuck: the same move keeps failing (screen saved in traces/).")
                finish(False)
                return 1
            print(f"  {time.time() - t0:6.1f}s move {board.pits[i].color} by {path[-1]} (sand {board.sand})")
            planner.started(board, i, path)
            t_drag = time.time()
            ok, at = mover.execute(board, i, path)
            if k in track:  # the drags this try made, for the level's file
                tr, p0 = track[k], board.pits[i]
                tr["t0"] = tr["t0"] or time.time()
                to = path[-1] if ok else (min(at.cells)[0] - min(p0.cells)[0], min(at.cells)[1] - min(p0.cells)[1]) if at else None
                if to and to != (0, 0):
                    tr["log"].append({"cells": sorted(map(list, p0.cells)), "to": list(to),
                                      **({"t": round(t_drag - FILM.t0, 2)} if FILM is not None else {})})
            played += 1
            closes = 0
            if not ok:
                print(f"  stopped at {sorted(at.cells) if at else '?'}: another route, then another plan")
                planner.failed(shifted(board.pits[i], path[-1]))
            else:
                planner.succeeded()
            idle = time.time()
            continue
        for text, xy in btns:
            # no digits (a price or coin cost), except the home screen's "LEVEL 11" play button
            if (any(w in text for w in SAFE_WORDS) and not any(ch.isdigit() for ch in text)) or \
                    LEVEL_BUTTON.fullmatch(text):
                if "continue" in text and played:  # (a new booster's intro has a Continue too)
                    won += 1
                    print(f"level won ({won})")
                    finish(True)
                taps = taps + 1 if not played else 0
                if taps > 4:  # buttons keep leading to popups, never to a board: out of lives most likely
                    Image.fromarray(img.astype(np.uint8)).save(TRACE / f"loop_{time.strftime('%H%M%S')}.png")
                    print("Stuck: tapping buttons doesn't start a level (out of lives?); screen saved in traces/.")
                    return 1
                print(f"  {time.time() - t0:6.1f}s tap '{text}'")
                for p in planners.values():
                    p.reset()
                planners.clear()
                closes, grids, played = 0, None, 0  # a new level (or a retry) comes next: read its grids afresh
                c.tap(vm, xy[0] + random.randint(-15, 15), xy[1] + random.randint(-6, 6))
                idle = time.time()
                break
        else:
            claim = None if btns or boards or time.time() - idle < 2 else tap_to_claim(img)
            if claim:  # a free reward screen ("Adventure Rewards: Tap to claim!"): it takes nothing
                print(f"  {time.time() - t0:6.1f}s tap 'tap to claim'")
                c.tap(vm, claim[0] + random.randint(-20, 20), claim[1] + random.randint(-5, 5))
                idle = time.time()
                time.sleep(random.uniform(0.8, 1.1))
                continue
            if btns and [t for t, _ in btns] != seen_btns:  # buttons the bot won't tap: say so once
                seen_btns = [t for t, _ in btns]
                print(f"  {time.time() - t0:6.1f}s buttons not tapped: {seen_btns}")
            x = red_close(img)
            if x and btns and played and not retry:
                # out of time on a level this run played: stop on the popup (the board stays behind
                # it) so the failure gets looked at before another try costs a life
                Image.fromarray(img.astype(np.uint8)).save(TRACE / f"failed_{time.strftime('%H%M%S')}.png")
                print(f"Level failed after {played} drags (screen saved in traces/); not retrying.")
                finish(False)
                return 2
            if x and btns:  # a popup offering a paid way out (out of time): decline it
                finish(False)
                closes += 1
                if closes > 4:  # the X keeps bringing a popup back: stop before it costs more lives
                    Image.fromarray(img.astype(np.uint8)).save(TRACE / f"popup_{time.strftime('%H%M%S')}.png")
                    print("Stuck: a popup won't close (screen saved in traces/).")
                    return 1
                print("  close popup (out of time?)")
                c.tap(vm, *x)
                time.sleep(random.uniform(0.8, 1.1))  # let it animate away before looking again
                idle = time.time()
        time.sleep(random.uniform(0.3, 0.6))  # popups and screens: look again soon, every second counts
    return 0


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    vm = int(args[args.index("--vm") + 1]) if "--vm" in args else 0
    levels = int(args[0]) if args and args[0].isdigit() else 1
    c = BlueStacksController()
    if not c.connect_adb(vm):
        print(f"Error: cannot connect to instance {vm} over ADB.")
        return 1
    TRACE.mkdir(exist_ok=True)
    return run(c, vm, levels, "--guide" in args, "--retry" in args)


if __name__ == "__main__":
    sys.exit(main())
