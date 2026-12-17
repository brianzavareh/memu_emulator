"""
Turn a Top Lords Breakout guide video into a timed path for studio.timeline.

The troop only moves left/right on one line and follows a held finger, and the level is fixed, so
replaying the guide's troop x over time wins the same way. Player units are the only ones with
bright green health bars, so their centroid gives the troop's x in every frame.

    yt-dlp -f "bv*[ext=mp4]" -o lvl36.mp4 https://www.youtube.com/shorts/XgtAtwtzM34
    python -m game_solutions.top_lords.video_to_timeline lvl36.mp4 breakout_36_hard
    python -m studio.timeline play top_lords breakout_36_hard

The clock starts on the first frame with green health bars, in the video and live alike, and the
finger goes down on the live troop's line (its y is measured then), so no calibration is needed.
The game scales to screen width, so x carries over as a fraction of width even when aspect ratios differ.
"""
import argparse
import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

GREEN_LO, GREEN_HI = (40, 140, 140), (80, 255, 255)  # player health bars (HSV)
BAND = (0.5, 0.8)  # the troop's line is at ~0.66 of the height; skips green menu buttons elsewhere


def troop_x(frame_bgr: np.ndarray) -> Optional[float]:
    """Troop centre as a fraction of frame width, or None when no green bars are visible."""
    h = frame_bgr.shape[0]
    band = frame_bgr[round(BAND[0] * h):round(BAND[1] * h)]
    mask = cv2.inRange(cv2.cvtColor(band, cv2.COLOR_BGR2HSV), GREEN_LO, GREEN_HI)
    xs = np.nonzero(mask)[1]
    return float(np.median(xs)) / frame_bgr.shape[1] if len(xs) > 20 else None


def track(video: str, start_at: float, step: float = 0.1, end_at: Optional[float] = None) -> List[List[float]]:
    """[[t from battle start, x fraction], ...] every `step` seconds."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(start_at * fps))  # one seek, then read in order (seeks are slow)
    out, i, next_t = [], round(start_at * fps), start_at
    while end_at is None or next_t < end_at:
        ok, frame = cap.read()
        if not ok:
            break
        if i / fps >= next_t - 0.5 / fps:
            x = troop_x(frame)
            if x is not None:
                out.append([round(next_t - start_at, 2), x])
            next_t += step
        i += 1
    return out


def to_path(samples: List[List[float]], width: int, y: int, still_px: float = 4) -> List[List[float]]:
    """Fraction samples -> [[t, x px, y], ...]; median of 3 removes one-frame jumps, still points are dropped."""
    xs = [s[1] for s in samples]
    smooth = [float(np.median(xs[max(0, i - 1):i + 2])) for i in range(len(xs))]
    path = []
    for (t, _), x in zip(samples, smooth):
        px = round(x * width)
        if not path or abs(px - path[-1][1]) >= still_px:
            path.append([t, px, y])
    if samples and path[-1][0] != samples[-1][0]:
        path.append([samples[-1][0], path[-1][1], y])  # hold until the end
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("name", help="timeline name, saved to game_solutions/top_lords/timelines/<name>.json")
    p.add_argument("--start-at", type=float, help="video second of the battle's first frame (default: first green bars)")
    p.add_argument("--end-at", type=float)
    p.add_argument("--y", type=int, help="touch y in emulator pixels (default: the troop's line, measured live)")
    p.add_argument("--width", type=int, default=800, help="emulator screen width")
    a = p.parse_args()
    samples = track(a.video, a.start_at or 0, end_at=a.end_at)
    if a.start_at is None:  # the first frame with green bars is t=0, as in the live start check
        samples = [[round(t - samples[0][0], 2), x] for t, x in samples]
    path = to_path(samples, a.width, a.y)
    t0 = path[0][0]
    # y_offset: touch the troops' bodies just below their health bars.
    data = {"start": {"hsv": [list(GREEN_LO), list(GREEN_HI)], "min_px": 40, "y_offset": 25,
                      "band": list(BAND)}, "jitter": {"min": 0, "max": 0.03}, "offset": 2,
            "actions": [{"t": t0, "path": [[round(t - t0, 2), x, y] for t, x, y in path]}]}
    out = Path(__file__).parent / "timelines" / f"{a.name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, indent=1))
    print(f"{len(path)} path points over {path[-1][0] - t0:.1f} s -> {out}")


if __name__ == "__main__":
    main()
