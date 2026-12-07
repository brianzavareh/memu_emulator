"""
Read a Color Links board from a screenshot with no setup: grid position, size and the coloured dots.

Grid lines are thin light-grey lines on a lighter background; dots are saturated discs in cell centres,
paired by colour.
"""
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _runs(on: np.ndarray) -> List[Tuple[int, int]]:
    """(start, end) of every run of True values."""
    edges = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0] - 1))


def read_board(img: np.ndarray) -> Dict:
    """
    Returns {"rows", "cols", "rect": (x, y, w, h), "centers": [[(x, y)]], "dots": {colour_id: [(r, c), (r, c)]},
    "colors": {colour_id: (b, g, r)}}. Raises ValueError when no board or an unpaired dot is found.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    line = (gray >= 200) & (gray <= 240) & (sat < 30)

    # Horizontal grid lines: rows where most of the width is line-grey.
    rows = [(a + b) / 2 for a, b in _runs(line.mean(axis=1) > 0.5)]
    if len(rows) < 3:
        raise ValueError("No Color Links grid found on screen")
    cell = float(np.median(np.diff(rows)))
    # Keep the longest chain of evenly spaced lines (drops stray lines above/below the grid).
    best, chain = [rows[0]], [rows[0]]
    for y in rows[1:]:
        chain = chain + [y] if abs(y - chain[-1] - cell) < cell * 0.15 else [y]
        if len(chain) > len(best):
            best = chain
    rows = best
    n_rows = len(rows) - 1
    if n_rows < 3:
        raise ValueError("No Color Links grid found on screen")

    # Horizontal extent of the grid from where a grid line actually runs.
    xs = np.where(line[int(round(rows[0]))])[0]
    x0, x1 = xs.min(), xs.max()
    n_cols = int(round((x1 - x0 + 1) / cell))
    y0 = rows[0]
    cell_w = (x1 - x0 + 1) / n_cols

    centers = [[(int(x0 + (c + 0.5) * cell_w), int(y0 + (r + 0.5) * cell)) for c in range(n_cols)]
               for r in range(n_rows)]

    # Dots: the median colour of a small patch in each cell centre, if saturated.
    colors: List[np.ndarray] = []
    dots: Dict[int, List[Tuple[int, int]]] = {}
    k = max(2, int(cell * 0.1))
    for r in range(n_rows):
        for c in range(n_cols):
            x, y = centers[r][c]
            patch = img[y - k:y + k, x - k:x + k].reshape(-1, 3)
            bgr = np.median(patch, axis=0)
            if cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0, 1] < 80:
                continue
            for i, ref in enumerate(colors):
                if np.abs(ref - bgr).max() < 40:
                    dots[i].append((r, c))
                    break
            else:
                colors.append(bgr)
                dots[len(colors) - 1] = [(r, c)]
    bad = {i: p for i, p in dots.items() if len(p) != 2}
    if bad or not dots:
        raise ValueError(f"Dots not in pairs: {bad or 'no dots'}")
    return {"rows": n_rows, "cols": n_cols, "rect": (int(x0), int(y0), int(x1 - x0 + 1), int(rows[-1] - y0)),
            "centers": centers, "dots": dots, "colors": {i: tuple(int(v) for v in col) for i, col in enumerate(colors)}}
