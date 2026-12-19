"""Human-paced touch input shared by the game bots."""
import random
import struct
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

    def drag(self, pts: List[Tuple[float, float]], step: float = 26, tick: float = 0.008,
             hold: float = 0.06, corner: float = 0.03, release: float = 0.05):
        """Press at pts[0], slide through every point (straight segments, `step` px per move,
        `tick` s apart; `hold` s after pressing, `corner` s at each turn, `release` s before lifting).
        Events are written as raw input_event structs through one open file descriptor with the
        shell's builtin `print`: `sendevent` reopens the device per event (~30 ms each here),
        which made a drag take seconds."""
        sx, sy = self.mx / self.screen[0], self.my / self.screen[1]
        ev = lambda t, c, v: struct.pack("<qqHHi", 0, 0, t, c, v)  # 64-bit input_event; the kernel stamps the time
        out = lambda b: "print -n -u3 '" + _esc(b) + "';"
        pos = lambda x, y: ev(3, 53, round(x * sx)) + ev(3, 54, round(y * sy))
        x, y = pts[0]
        cmd = [f"exec 3>{self.dev};",
               out(ev(3, 47, 0) + ev(3, 57, random.randint(100, 60000)) + ev(1, 330, 1) + ev(1, 325, 1)
                   + pos(x, y) + ev(3, 58, 5) + ev(3, 48, 5) + ev(0, 0, 0)), f"sleep {hold:.3f};"]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            n = max(1, int(np.hypot(bx - ax, by - ay) / step))
            for i in range(1, n + 1):
                cmd += [out(pos(ax + (bx - ax) * i / n, ay + (by - ay) * i / n) + ev(0, 0, 0)), f"sleep {tick:.4f};"]
            cmd.append(f"sleep {corner:.3f};")  # let the pit catch up at each turn
        cmd += [f"sleep {release:.3f};", out(ev(3, 57, -1) + ev(1, 330, 0) + ev(1, 325, 0) + ev(0, 0, 0))]
        self.c.execute_adb_command(self.vm, "".join(cmd).rstrip(";"))


def _esc(b: bytes) -> str:
    """Bytes as a single-quoted mksh `print` argument (octal escapes; \\0 for NUL)."""
    return "".join("\\0" if v == 0 else chr(v) if 32 < v < 127 and chr(v) not in "\\'0123456789"
                   else "\\0%03o" % v for v in b)
