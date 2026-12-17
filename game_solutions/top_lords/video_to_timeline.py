"""
Turn a Top Lords Breakout guide video into a timed path for studio.timeline.

The troop only moves left/right on one line and follows a held finger, and the level is fixed, so
replaying the guide's troop x over time wins the same way. Player units are the only ones with
bright green health bars, so their centroid gives the troop's x in every frame.

    yt-dlp -f "bv*[ext=mp4]" -o lvl36.mp4 https://www.youtube.com/shorts/XgtAtwtzM34
    python -m game_solutions.top_lords.video_to_timeline lvl36.mp4 breakout_36_hard --start-at 1.65 --y 850

--start-at: video second of the battle's first frame; --y: the troop line's y on your emulator screen.
The game scales to screen width, so x carries over as a fraction of width even when aspect ratios differ.
"""
import argparse
import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

GREEN_LO, GREEN_HI = (40, 140, 140), (80, 255, 255)  # player health bars (HSV)


def troop_x(frame_bgr: np.ndarray) -> Optional[float]:
    """Troop centre as a fraction of frame width, or None when no green bars are visible."""
    mask = cv2.inRange(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV), GREEN_LO, GREEN_HI)
    xs = np.nonzero(mask)[1]
    return float(np.median(xs)) / frame_bgr.shape[1] if len(xs) > 20 else None


def track(video: str, start_at: float, step: float = 0.1, end_at: Optional[float] = None) -> List[List[float]]:
    """[[t from battle start, x fraction], ...] every `step` seconds."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    end = end_at or cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    out, t = [], start_at
    while t < end:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        ok, frame = cap.read()
        if not ok:
            break
        x = troop_x(frame)
        if x is not None:
            out.append([round(t - start_at, 2), x])
        t += step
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
    p.add_argument("--start-at", type=float, required=True)
    p.add_argument("--end-at", type=float)
    p.add_argument("--y", type=int, required=True, help="troop line y in emulator pixels")
    p.add_argument("--width", type=int, default=800, help="emulator screen width")
    p.add_argument("--template", default="battle_start.png", help="start template in templates/")
    a = p.parse_args()
    path = to_path(track(a.video, a.start_at, end_at=a.end_at), a.width, a.y)
    t0 = path[0][0]
    data = {"start": {"template": a.template, "threshold": 0.8}, "jitter": {"min": 0, "max": 0.03}, "offset": 2,
            "actions": [{"t": t0, "path": [[round(t - t0, 2), x, y] for t, x, y in path]}]}
    out = Path(__file__).parent / "timelines" / f"{a.name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, indent=1))
    print(f"{len(path)} path points over {path[-1][0] - t0:.1f} s -> {out}")


if __name__ == "__main__":
    main()
