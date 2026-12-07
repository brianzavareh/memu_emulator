"""
Where the time goes: every step of a run timed by kind, logged with the time since the start,
and summed up at the end. With a folder, a small picture of the screen is kept at each step too.

    with TRACE("fit near"):
        ...
    TRACE.shot(img, "after turn")
    TRACE.summary()
"""
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import cv2


class Trace:
    def __init__(self):
        self.start(None)

    def start(self, folder=None):
        """Begin a new run's timings; with a folder, log there and keep screenshots."""
        self.total, self.count = defaultdict(float), Counter()
        self.t0, self.k = time.perf_counter(), 0
        self.folder = Path(folder) if folder else None
        if self.folder:
            self.folder.mkdir(parents=True, exist_ok=True)
        self.log = open(self.folder / "trace.log", "w") if self.folder else None

    def note(self, text):
        line = f"{time.perf_counter() - self.t0:8.2f}s  {text}"
        if self.log:
            self.log.write(line + "\n")
            self.log.flush()

    @contextmanager
    def __call__(self, what):
        s = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - s
            self.total[what] += dt
            self.count[what] += 1
            self.note(f"{what:<14} {dt * 1000:7.0f} ms")

    def shot(self, img, label):
        """Keep a half-size picture of the screen (jpeg, cheap) when tracing to a folder."""
        if self.folder is None or img is None:
            return
        self.k += 1
        name = f"{self.k:04d}_{label.replace(' ', '_')}.jpg"
        cv2.imwrite(str(self.folder / name), img[::2, ::2], [cv2.IMWRITE_JPEG_QUALITY, 70])
        self.note(f"screenshot {name}")

    def summary(self) -> str:
        """Time by kind of step, biggest first."""
        wall = time.perf_counter() - self.t0
        rows = [f"time by step ({wall:.1f} s in all):"]
        for what, t in sorted(self.total.items(), key=lambda kv: -kv[1]):
            rows.append(f"  {what:<14} {t:7.1f} s  {100 * t / wall:4.0f}%  x{self.count[what]:<4} "
                        f"{1000 * t / self.count[what]:6.0f} ms each")
        text = "\n".join(rows)
        self.note("\n" + text)
        return text


TRACE = Trace()
