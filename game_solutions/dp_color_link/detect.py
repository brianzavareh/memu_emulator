"""
Read a Color Links board from a screenshot with no setup: grid position and size, and the coloured dots.

The grid is drawn with thin light-grey lines; dots are saturated discs centred in their cells.
"""
from typing import Dict, List

import cv2
import numpy as np


class NoBoard(ValueError):
    "No Color Links grid on screen (as opposed to a grid that could not be read)."


def _runs(on: np.ndarray) -> List[float]:
    """Centres of consecutive True runs."""
    pos, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            pos.append((start + i - 1) / 2)
            start = None
    return pos


def _evenly_spaced(pos: List[float]) -> List[float]:
    """Longest run of consecutive positions with equal gaps (within 8%)."""
    best: List[float] = pos[:1]
    for i in range(len(pos) - 1):
        run = [pos[i], pos[i + 1]]
        gap = pos[i + 1] - pos[i]
        for p in pos[i + 2:]:
            if abs(p - run[-1] - gap) > gap * 0.08:
                break
            run.append(p)
        if len(run) > len(best):
            best = run
    return best


def find_grid(img: np.ndarray):
    """(x_lines, y_lines): pixel positions of the grid lines, outer border included."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(int)
    bg = int(np.median(gray))
    line = (hsv[..., 1] < 40) & (gray < bg - 6) & (gray > bg - 90)  # faint grey, not text, not dots
    ys = _evenly_spaced(_runs(line.mean(axis=1) > 0.5))  # drops other grey bars (e.g. the button bar)
    if len(ys) < 4:
        raise NoBoard("No Color Links grid found on screen")
    top, bottom = int(ys[0]), int(ys[-1])
    xs = _runs(line[top:bottom].mean(axis=0) > 0.5)
    cell = (bottom - top) / (len(ys) - 1)
    w = img.shape[1]
    # a full-width board can lose its outer border at the screen edge: a line one cell from the edge
    if xs and abs(xs[0] - cell) < cell * 0.15:
        xs.insert(0, 0.0)
    if xs and abs(w - 1 - xs[-1] - cell) < cell * 0.15:
        xs.append(float(w - 1))
    if len(xs) < 4:
        raise ValueError("Could not read the Color Links grid columns")
    return xs, ys


def read_board(img: np.ndarray) -> Dict:
    """Screenshot (BGR) -> {"rows", "cols", "dots": {color: [(r, c), (r, c)]}, "palette", "centers"}."""
    xs, ys = find_grid(img)
    rows, cols = len(ys) - 1, len(xs) - 1
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    centers = [[(int((xs[c] + xs[c + 1]) / 2), int((ys[r] + ys[r + 1]) / 2)) for c in range(cols)]
               for r in range(rows)]
    found = []  # (r, c, bgr)
    for r in range(rows):
        for c in range(cols):
            x, y = centers[r][c]
            d = int(min(xs[c + 1] - xs[c], ys[r + 1] - ys[r]) * 0.2)
            # a dot covers the centre and diagonal points; a drawn path line (thin) does not
            probes = [(x, y), (x - d, y - d), (x + d, y - d), (x - d, y + d), (x + d, y + d)]
            if all(hsv[py, px, 1] > 90 and hsv[py, px, 2] > 60 for px, py in probes):
                patch = img[y - d // 2:y + d // 2 + 1, x - d // 2:x + d // 2 + 1].reshape(-1, 3)
                found.append((r, c, np.median(patch, axis=0)))
    palette: List[np.ndarray] = []
    dots: Dict[int, List] = {}
    for r, c, bgr in found:  # a colour renders identically on both dots; distinct ones can be close (blues)
        k = next((i for i, p in enumerate(palette) if np.abs(p - bgr).max() < 15), None)
        if k is None:
            k = len(palette)
            palette.append(bgr)
        dots.setdefault(k, []).append((r, c))
    bad = {k: v for k, v in dots.items() if len(v) != 2}
    if not dots or bad:
        raise ValueError(f"Dots don't come in pairs: {bad or 'no dots'}")
    return {"rows": rows, "cols": cols, "dots": dots, "centers": centers,
            "palette": ["#%02x%02x%02x" % (int(p[2]), int(p[1]), int(p[0])) for p in palette]}
