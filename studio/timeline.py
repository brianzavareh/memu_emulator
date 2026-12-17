"""
Timed level macros: record your drags/taps with their time from the level's first frame, then replay them.

The clock starts when a start template (a crop of something that appears on the first frame of
the level, cut in the Studio) is seen on screen. Recording and replay detect it the same way,
so detection lag cancels out.

    python -m studio.timeline record top_lords breakout_36_hard --start battle_start.png
    python -m studio.timeline play   top_lords breakout_36_hard

Files: game_solutions/<game>/timelines/<name>.json
    {"start": {"template": "battle_start.png", "threshold": 0.8},
     "jitter": {"min": 0, "max": 0.06},          # seconds added to each action's time
     "offset": 3,                                 # random +-px on every point
     "actions": [{"t": 1.25, "tap": [400, 900]},
                 {"t": 3.10, "drag": [[120, 1150], [430, 520]], "ms": 380}]}
Actions can also be typed by hand (e.g. timings read off a guide video).
"""
import argparse
import json
import os
import random
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from studio import matcher
from studio.macro_runner import rand_range

GAMES = Path(__file__).resolve().parent.parent / "game_solutions"
_EV = re.compile(r"^(/dev/input/event\d+):\s+(\w+)\s+(\w+)\s+(\w+)")
TAP_PX = 15  # a touch that moves less than this is a tap, not a drag


def parse_abs_ranges(getevent_lp: str) -> Dict[str, Dict[str, int]]:
    """`getevent -lp` -> {device: {"ABS_MT_POSITION_X": max, ...}} for devices that report touch positions."""
    ranges: Dict[str, Dict[str, int]] = {}
    dev = None
    for line in getevent_lp.splitlines():
        m = re.match(r"add device \d+: (\S+)", line)
        if m:
            dev = m.group(1)
            continue
        m = re.search(r"(ABS_(?:MT_POSITION_)?[XY])\s*:.*\bmax (\d+)", line)
        if dev and m:
            ranges.setdefault(dev, {})[m.group(1)] = int(m.group(2))
    return ranges


def gestures(events: Iterable[Tuple[float, str]], ranges: Dict[str, Dict[str, int]],
             screen: Tuple[int, int]) -> List[Dict[str, Any]]:
    """(host_time, `getevent -l` line) -> taps and drags in screen pixels, with t = host time of touch down."""
    out: List[Dict[str, Any]] = []
    st: Dict[str, Dict[str, Any]] = {}
    for t, line in events:
        m = _EV.match(line.strip())
        if not m or m.group(1) not in ranges:
            continue
        dev, _type, code, val = m.groups()
        s = st.setdefault(dev, {"x": 0, "y": 0, "down": False, "was": False, "start": None, "last": [0, 0]})
        r = ranges[dev]
        if code in ("ABS_MT_POSITION_X", "ABS_X"):
            s["x"] = int(val, 16) * screen[0] / max(r.get(code, 1), 1)
        elif code in ("ABS_MT_POSITION_Y", "ABS_Y"):
            s["y"] = int(val, 16) * screen[1] / max(r.get(code, 1), 1)
        elif code == "BTN_TOUCH":
            s["down"] = val == "DOWN"
        elif code == "ABS_MT_TRACKING_ID":
            s["down"] = val != "ffffffff"
        elif code == "SYN_REPORT":
            p = [round(s["x"]), round(s["y"])]
            if s["down"] and not s["was"]:
                s["start"] = (t, p)
            elif not s["down"] and s["was"] and s["start"]:
                t0, p0 = s["start"]
                # The up report can carry stale coords, so the end point is the last position seen while down.
                p1 = s["last"]
                if abs(p1[0] - p0[0]) + abs(p1[1] - p0[1]) < TAP_PX:
                    out.append({"t": t0, "tap": p0})
                else:
                    out.append({"t": t0, "drag": [p0, p1], "ms": max(50, round((t - t0) * 1000))})
            if s["down"]:
                s["last"] = p
            s["was"] = s["down"]
    return out


class Timeline:
    def __init__(self, controller, vm: int, game: str, name: str):
        self.c, self.vm = controller, vm
        self.dir = GAMES / game
        self.path = self.dir / "timelines" / f"{name}.json"

    def _screen(self) -> Optional[np.ndarray]:
        img = self.c.take_screenshot_image(self.vm, refresh_display=False)
        return None if img is None else cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

    def wait_start(self, start: Dict[str, Any], timeout: float = 600) -> float:
        """Poll until the start template shows; returns the time of the screenshot that showed it."""
        tpl = str(self.dir / "templates" / start["template"])
        if not os.path.isfile(tpl):
            raise FileNotFoundError(tpl)
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            t = time.perf_counter()
            screen = self._screen()
            # One scale: templates are cut from this device, and 25 scales would add ~0.3 s of lag.
            if screen is not None and matcher.find_best(screen, tpl, start.get("threshold", 0.8),
                                                         scale_min=1.0, scale_max=1.0):
                return t
        raise TimeoutError(f"{start['template']} not seen in {timeout:.0f} s")

    def _serial(self) -> str:
        return f"127.0.0.1:{self.c.adb_manager.get_adb_port(self.vm)}"

    def record(self, start_template: str, seconds: float) -> Dict[str, Any]:
        adb, serial = self.c.adb_manager.adb_path, self._serial()
        lp = subprocess.run([adb, "-s", serial, "shell", "getevent", "-lp"], capture_output=True,
                            text=True, timeout=10, errors="replace").stdout
        ranges = parse_abs_ranges(lp)
        if not ranges:
            raise RuntimeError("no touch device found in `getevent -lp`:\n" + lp)
        screen = self.c.adb_manager.get_screen_size(self.vm)
        # One long-lived getevent stream; lines are timestamped on arrival so they share the clock with wait_start.
        proc = subprocess.Popen([adb, "-s", serial, "shell", "getevent", "-l"], stdout=subprocess.PIPE,
                                text=True, errors="replace", bufsize=1)
        lines: List[Tuple[float, str]] = []
        threading.Thread(target=lambda: [lines.append((time.perf_counter(), l)) for l in proc.stdout],
                         daemon=True).start()
        start = {"template": start_template, "threshold": 0.8}
        try:
            print(f"Waiting for {start_template} ... start the level now.")
            t0 = self.wait_start(start)
            print(f"Level started. Recording for {seconds:.0f} s (Ctrl+C to stop early).")
            time.sleep(seconds)
        except KeyboardInterrupt:
            pass
        finally:
            proc.terminate()
        acts = [dict(a, t=round(a["t"] - t0, 3)) for a in gestures(lines, ranges, screen) if a["t"] >= t0]
        data = {"start": start, "jitter": {"min": 0, "max": 0.06}, "offset": 3, "actions": acts}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=1))
        print(f"Saved {len(acts)} actions to {self.path}")
        return data

    def play(self) -> None:
        data = json.loads(self.path.read_text())
        off = data.get("offset", 3)
        j = lambda p: [p[0] + random.randint(-off, off), p[1] + random.randint(-off, off)]
        print(f"Waiting for {data['start']['template']} ...")
        t0 = self.wait_start(data["start"])
        for a in sorted(data["actions"], key=lambda a: a["t"]):
            # Times are absolute from t0, so a slow action doesn't push the later ones back.
            time.sleep(max(0.0, t0 + a["t"] + rand_range(data.get("jitter")) - time.perf_counter()))
            if "drag" in a:
                (x1, y1), (x2, y2) = j(a["drag"][0]), j(a["drag"][1])
                self.c.swipe(self.vm, x1, y1, x2, y2, duration_ms=int(a.get("ms", 300)))
            else:
                self.c.tap(self.vm, *j(a["tap"]))
            print(f"{time.perf_counter() - t0:7.2f}s  {a}")


def main() -> None:
    p = argparse.ArgumentParser(description="Record or replay a timed level macro.")
    p.add_argument("mode", choices=["record", "play"])
    p.add_argument("game")
    p.add_argument("name")
    p.add_argument("--start", help="record: template (in the game's templates/) on the level's first frame")
    p.add_argument("--seconds", type=float, default=180, help="record: how long to record")
    p.add_argument("--vm", type=int, default=0)
    a = p.parse_args()
    from android_controller import BlueStacksController
    c = BlueStacksController()
    c.connect_adb(a.vm)
    tl = Timeline(c, a.vm, a.game, a.name)
    if a.mode == "record":
        if not a.start:
            p.error("record needs --start <template.png>")
        tl.record(a.start, a.seconds)
    else:
        tl.play()


if __name__ == "__main__":
    main()
