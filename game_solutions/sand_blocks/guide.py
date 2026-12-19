"""Sand Blocks level guides from YouTube: find a walkthrough of the level, read the pit moves out of
it with the same board reader the bot uses, and save them for replay (guides/L<level>.json).

    python -m game_solutions.sand_blocks.guide 7 [--video URL_OR_FILE]

No tokens: yt-dlp search + OpenCV. Replay is `automation.py --guide` (the solver takes over where a
guide move doesn't fit the live board).
"""
import json
import os
import re
import sys
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from game_solutions.common import guides as yt

from .detect import Board, Grid, Pit, read_board

HERE = os.path.dirname(os.path.abspath(__file__))
GUIDES = os.path.join(HERE, "guides")
SCREEN_W = 800  # the bot's screen width: video frames are scaled to it


def title_ok(title: str, level: int) -> bool:
    t = title.lower()
    return "sand block" in t and bool(re.search(rf"(level|lvl|lv\.?)\s*{level}\b(?!\s*[-,&]\s*\d)", t))


def find(level: int, n: int = 20) -> List[Dict]:
    """Walkthroughs of this level; 'no booster' ones first (we never use boosters), then views."""
    qs = [f"Sand Blocks Drop Puzzle level {level}", f"Sand Blocks: Drop Puzzle Level {level} walkthrough"]
    found = yt.search(qs, lambda t: title_ok(t, level), n)
    return sorted(found, key=lambda g: ("booster" not in g["title"].lower(), -g["views"]))


def to_screen(frame_bgr: np.ndarray, crop: Tuple[float, float]) -> np.ndarray:
    """A video frame as the bot sees the screen: the phone part, RGB, SCREEN_W wide."""
    w = frame_bgr.shape[1]
    f = frame_bgr[:, int(crop[0] * w):int(crop[1] * w)]
    h = round(f.shape[0] * SCREEN_W / f.shape[1])
    return cv2.cvtColor(cv2.resize(f, (SCREEN_W, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(int)


def _shape(cells) -> frozenset:
    r0, c0 = min(r for r, _ in cells), min(c for _, c in cells)
    return frozenset((r - r0, c - c0) for r, c in cells)


def moves_between(a: Board, b: Board) -> List[Dict]:
    """Pit moves that turn board a into board b (a pit that vanished was filled, not moved)."""
    gone = [p for p in a.pits if p not in b.pits]
    new = [p for p in b.pits if p not in a.pits]
    out = []
    for p in gone:
        same = [q for q in new if q.color == p.color and _shape(q.cells) == _shape(p.cells)]
        if not same:
            continue
        q = min(same, key=lambda q: abs(min(q.cells)[0] - min(p.cells)[0]) + abs(min(q.cells)[1] - min(p.cells)[1]))
        new.remove(q)
        out.append({"color": p.color, "from": sorted(p.cells), "to": sorted(q.cells)})
    return out


def extract(screens: Iterable[Tuple[float, np.ndarray]], settle: int = 2) -> Dict:
    """Moves from a sequence of (time, screen) pairs. A board counts once it reads the same in
    `settle` samples in a row (a pit mid-drag or sand mid-pour reads differently)."""
    grid: Optional[Grid] = None
    stable: Optional[Board] = None
    last, same, moves = None, 0, []
    for t, img in screens:
        b = read_board(img, grid)
        if b is None or not b.pits:
            last, same = None, 0
            continue
        grid = grid or b.grid
        key = frozenset(b.pits)
        same = same + 1 if key == last else 1
        last = key
        if same == settle:
            if stable is not None:
                for m in moves_between(stable, b):
                    m["t"] = round(t, 2)
                    moves.append(m)
            stable = b
    return {"rows": grid.rows if grid else 0, "cols": grid.cols if grid else 0, "moves": moves}


def from_video(path: str, step: float = 0.2) -> Dict:
    crop = yt.game_crop(path)
    return extract((t, to_screen(f, crop)) for t, f in yt.frames(path, step))


def guide(level: int, video: Optional[str] = None) -> Optional[Dict]:
    """Cached guide for the level, else the first walkthrough that yields moves."""
    out = os.path.join(GUIDES, f"L{level}.json")
    if os.path.exists(out) and not video:
        return json.load(open(out))
    if video and os.path.exists(video):
        cands = [{"id": None, "title": os.path.basename(video), "path": video}]
    else:
        cands = [{"id": video.rsplit("v=", 1)[-1].rsplit("/", 1)[-1]}] if video else find(level)
    for c in cands[:5]:
        path = c.get("path") or yt.download(c["id"], os.path.join(yt.VIDEOS, "sand_blocks", f"L{level}_{c['id']}.mp4"))
        if not path:
            print(f"  {c['id']}: YouTube refused the download (set YT_COOKIES_BROWSER, see common/guides.py)")
            continue
        g = from_video(path)
        print(f"  {c.get('title', c['id'])}: {len(g['moves'])} moves on a {g['rows']}x{g['cols']} board")
        if g["moves"]:
            g.update(level=level, video=c["id"], title=c.get("title", ""))
            os.makedirs(GUIDES, exist_ok=True)
            json.dump(g, open(out, "w"), indent=1)
            return g
    return None


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    video = args[args.index("--video") + 1] if "--video" in args else None
    g = guide(int(args[0]), video)
    print(json.dumps(g, indent=1) if g else "No usable guide found.")
    return 0 if g else 1


if __name__ == "__main__":
    sys.exit(main())
