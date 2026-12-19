"""Human-paced touch input shared by the game bots."""
import random
import time
from typing import List, Tuple

import numpy as np

from studio.timeline import parse_abs_ranges


def pause(r) -> None:
    """Sleep a random time in a {min, max} range (seconds)."""
    time.sleep(random.uniform(r["min"], r["max"]))


def jitter(x: float, y: float, px: float = 8) -> Tuple[float, float]:
    return x + random.uniform(-px, px), y + random.uniform(-px, px)


class Finger:
    """A held touch drawn with `sendevent` in one adb call: `input swipe` can only go straight and
    the repo's step drag lifts the finger between steps (the pit then moves one cell)."""

    def __init__(self, c, vm):
        self.c, self.vm = c, vm
        lp = c.execute_adb_command(vm, "getevent -lp") or ""
        devs = {d: r for d, r in parse_abs_ranges(lp).items() if "ABS_MT_POSITION_X" in r}
        if not devs:
            raise RuntimeError("no multi-touch device in `getevent -lp`")
        self.dev, rng = next(iter(devs.items()))
        self.mx, self.my = rng["ABS_MT_POSITION_X"], rng["ABS_MT_POSITION_Y"]
        self.screen = c.get_screen_size(vm) or (800, 1280)

    def drag(self, pts: List[Tuple[float, float]], step: float = 26):
        """Press at pts[0], slide through every point (straight segments, `step` px per move
        event, a short stop at each corner) and lift."""
        sx, sy = self.mx / self.screen[0], self.my / self.screen[1]
        ev = lambda *e: f"sendevent {self.dev} {e[0]} {e[1]} {e[2]};"
        x, y = pts[0]
        cmd = [ev(3, 47, 0), ev(3, 57, random.randint(100, 60000)), ev(1, 330, 1), ev(1, 325, 1),
               ev(3, 53, round(x * sx)), ev(3, 54, round(y * sy)), ev(3, 58, 5), ev(3, 48, 5),
               ev(0, 0, 0), "sleep 0.08;"]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            n = max(1, int(np.hypot(bx - ax, by - ay) / step))
            for i in range(1, n + 1):
                x, y = ax + (bx - ax) * i / n, ay + (by - ay) * i / n
                cmd += [ev(3, 53, round(x * sx)), ev(3, 54, round(y * sy)), ev(0, 0, 0)]
            cmd.append("sleep 0.05;")  # let the pit catch up at each turn
        cmd += ["sleep 0.1;", ev(3, 57, 0xFFFFFFFF), ev(1, 330, 0), ev(1, 325, 0), ev(0, 0, 0)]
        self.c.execute_adb_command(self.vm, "".join(cmd).rstrip(";"))


