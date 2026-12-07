"""
Read a Crowns board from a screenshot with no setup: finds the board, the grid size and the regions.

The board is the largest dark-bordered square; cell lines are the dark rows/columns inside it;
regions are the cell colours grouped into exactly N groups (an N x N Crowns board has N regions).
"""
from typing import Dict, List, Tuple

import cv2
import numpy as np


def find_board(img: np.ndarray) -> Tuple[int, int, int, int]:
    """(x, y, w, h) of the board: the biggest roughly square dark outline."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (gray < 90).astype(np.uint8)
    # The outer border can have light 1-2 px gaps where cell lines meet it; close them so it stays one shape.
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > img.shape[1] * 0.4 and 0.85 < w / h < 1.15 and (best is None or w * h > best[2] * best[3]):
            best = (x, y, w, h)
    if best is None:
        raise ValueError("No Crowns board found on screen")
    return best


def _line_positions(profile: np.ndarray) -> List[float]:
    """Centres of runs where the darkness profile is high (grid lines)."""
    on = profile > max(0.5, profile.max() * 0.6)
    pos, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            pos.append((start + i - 1) / 2)
            start = None
    return pos


def grid_size(board: np.ndarray) -> int:
    """Number of cells per side, from the dark lines that cross the whole board."""
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    dark = gray < 110
    m = max(2, board.shape[0] // 100)  # skip the thick outer border along each line
    inner = dark[m:-m, m:-m]
    counts = []
    for profile in (inner.mean(axis=0), inner.mean(axis=1)):
        gap = len(profile) / 40  # far smaller than a cell even on a 20x20 board
        lines = []
        for p in _line_positions(profile):
            if p < gap or p > len(profile) - gap:
                continue  # what is left of the outer border
            if not lines or p - lines[-1] > gap:  # thick region borders can show up as two close lines
                lines.append(p)
        counts.append(len(lines) + 1)
    if counts[0] != counts[1] or not 4 <= counts[0] <= 20:
        raise ValueError(f"Could not read the grid size (columns {counts[0]}, rows {counts[1]})")
    return counts[0]


def read_regions(board: np.ndarray, n: int) -> Tuple[List[List[int]], List[str]]:
    """Region id per cell: cell centre colours clustered into exactly n groups (Lab distance)."""
    lab = cv2.cvtColor(board, cv2.COLOR_BGR2LAB).astype(np.float32)
    s = board.shape[0] / n
    q = max(1, int(s * 0.25))
    cols = np.array([np.median(lab[int((r + .5) * s) - q:int((r + .5) * s) + q,
                                   int((c + .5) * s) - q:int((c + .5) * s) + q].reshape(-1, 3), axis=0)
                     for r in range(n) for c in range(n)])
    # Agglomerative clustering (average link) down to n clusters; n*n <= 400 cells so this is instant.
    groups = [[i] for i in range(len(cols))]
    centers = [cols[i] for i in range(len(cols))]
    while len(groups) > n:
        C = np.array(centers)
        d = np.linalg.norm(C[:, None] - C[None], axis=2)
        np.fill_diagonal(d, np.inf)
        a, b = np.unravel_index(np.argmin(d), d.shape)
        a, b = min(a, b), max(a, b)
        groups[a] += groups.pop(b)
        centers.pop(b)
        centers[a] = cols[groups[a]].mean(axis=0)
    ids = np.empty(len(cols), int)
    for gid, g in enumerate(groups):
        ids[g] = gid
    pal = cv2.cvtColor(np.array([centers], np.uint8), cv2.COLOR_LAB2RGB)[0]
    return ids.reshape(n, n).tolist(), ["#%02x%02x%02x" % tuple(int(v) for v in p) for p in pal]


def read_board(img: np.ndarray) -> Dict:
    """Screenshot (BGR) -> {"rect", "n", "regions", "palette", "centers"} with tap points in screen pixels."""
    x, y, w, h = find_board(img)
    board = img[y:y + h, x:x + w]
    n = grid_size(board)
    regions, palette = read_regions(board, n)
    centers = [[(int(x + (c + .5) * w / n), int(y + (r + .5) * h / n)) for c in range(n)] for r in range(n)]
    return {"rect": [x, y, w, h], "n": n, "regions": regions, "palette": palette, "centers": centers}
