"""
Read one face of the cube as a grid, from a picture of it flattened to a square (see pose.py).

The strokes run through cell centres, so a face is N x N cells. For every cell: is there ink at
its centre, does the stroke go on to the right / downward neighbour (ink half way), does it run
off the face's border (ink at the border), and is it an arrowhead (much wider than a stroke).
"""
from typing import Dict

import cv2
import numpy as np

SIZE = 600  # side of the flattened face, px


def ink_mask(face: np.ndarray) -> np.ndarray:
    """Arrow ink on a face turned toward the camera: black, or coloured (red once tapped while
    blocked, other colours for special arrows). Not the pale background, nor the white arrows
    of faces seen through the shape."""
    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
    dark = face.max(axis=2) < 180  # strokes fade toward some edges
    coloured = (hsv[..., 1] > 110) & (hsv[..., 2] > 90)
    return (dark | coloured).astype(np.uint8)



def grid_sizes(masks, lo: int = 3, hi: int = 30):
    """Grid sizes N, likeliest first: how well the ink lines up on the centres of an N x N grid
    over all faces given. Sparse faces make the top pick unsure, so callers try a few."""
    scores = []
    xs = (np.arange(SIZE) + 0.5) / SIZE
    for n in range(lo, hi + 1):
        wave = -np.cos(2 * np.pi * n * xs)  # +1 on cell centres, -1 on cell borders
        score = 0.0
        for m in masks:
            m = core(m)
            for prof in (m.sum(axis=0), m.sum(axis=1)):
                score += float((prof * wave).sum() / max(1, prof.sum()))
        scores.append((score, n))
    return [n for _, n in sorted(scores, reverse=True)]


MARGIN = 60  # px of the neighbouring faces kept around a flattened face (see align)


def core(m: np.ndarray) -> np.ndarray:
    """The face itself (SIZE x SIZE) of a flattened face taken with a margin."""
    k = (m.shape[0] - SIZE) // 2
    return m[k:k + SIZE, k:k + SIZE]


def turn(m: np.ndarray) -> float:
    """How far (degrees) the strokes of a flattened face's ink mask are turned off its rows and
    columns: the angle that makes the row and column profiles sharpest. A pose a little off
    leaves the face turned (level 9: good views within 2.5 degrees, a view that misread a bend
    as a head 6 or more), so a turned face is read from another view."""
    k = (m.shape[0] - SIZE) // 2
    m = m[k:k + SIZE, k:k + SIZE]  # the face alone: the margin holds the next faces, seen slanted
    if m.sum() < 0.02 * m.size:  # too little ink to tell (a lone head or stub)
        return 0.0
    h, w = m.shape
    def sharp(a):
        t = cv2.warpAffine(m, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0), (w, h), flags=cv2.INTER_NEAREST).astype(float)
        return float((t.sum(axis=0) ** 2).sum() + (t.sum(axis=1) ** 2).sum())
    return float(max(np.arange(-6, 6.1, 1.0), key=sharp))


def align(m: np.ndarray, n: int) -> np.ndarray:
    """The face (SIZE x SIZE) out of m, stretched and shifted per axis so its strokes sit on the
    n x n cell centres: the flattening is only as exact as the pose, and a few pixels off misreads
    thin strokes. m may hold a margin of the neighbouring faces around the face (MARGIN): when
    the pose put the face's edge a little off, the cells are still cut where the strokes say,
    and the next face's strokes (just past the edge) stay outside instead of reading as this
    face's border cells."""
    k = (m.shape[0] - SIZE) // 2
    xs = np.arange(SIZE, dtype=float)
    xm = np.arange(m.shape[0], dtype=float)
    maps = []
    for prof in (m.sum(axis=0).astype(float), m.sum(axis=1).astype(float)):  # columns, rows
        best = (-1e9, 1.0, 0.0)
        for scale in np.linspace(0.94, 1.06, 13):
            for shift in np.linspace(-0.4, 0.4, 17) * SIZE / n:
                src = (xs - SIZE / 2) * scale + SIZE / 2 + shift + k  # where each output pixel comes from
                inside = (src >= 0) & (src < m.shape[0] - 1)
                vals = np.interp(src[inside], xm, prof)
                score = float((vals * -np.cos(2 * np.pi * n * (xs[inside] + 0.5) / SIZE)).sum())
                if score > best[0]:
                    best = (score, scale, shift)
        maps.append(best[1:])
    (sx, ox), (sy, oy) = maps
    A = np.float32([[sx, 0, SIZE / 2 * (1 - sx) + ox + k], [0, sy, SIZE / 2 * (1 - sy) + oy + k]])
    out = cv2.warpAffine(m, A, (SIZE, SIZE), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return _drop_bleed(out, SIZE / n)


def read_face(m: np.ndarray, n: int) -> Dict[str, np.ndarray]:
    """Grid reading of one flattened face's ink mask m (SIZE x SIZE) with n x n cells.

    occ[r, c]: ink at the cell centre. right[r, c] / down[r, c]: the stroke joins the next cell.
    edge[r, c, d]: the stroke runs off the face across its border in direction d (0 up, 1 right,
    2 down, 3 left). across[r, c, d]: see below."""
    cs = SIZE / n
    centre = (np.arange(n) + 0.5) * cs

    def frac(x, y, rx, ry):
        x0, x1 = int(max(0, x - rx)), int(min(SIZE, x + rx + 1))
        y0, y1 = int(max(0, y - ry)), int(min(SIZE, y + ry + 1))
        return float(m[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else 0.0

    r_box = 0.08 * cs
    occ = np.array([[frac(cx, cy, r_box, r_box) > 0.5 for cx in centre] for cy in centre])
    right = np.zeros((n, n), bool)
    down = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(n):
            if j + 1 < n:
                right[i, j] = occ[i, j] and occ[i, j + 1] and frac(centre[j] + cs / 2, centre[i], r_box, r_box) > 0.5
            if i + 1 < n:
                down[i, j] = occ[i, j] and occ[i + 1, j] and frac(centre[j], centre[i] + cs / 2, r_box, r_box) > 0.5
    edge = np.zeros((n, n, 4), bool)
    b = 0.18 * cs  # past a tail's round end, yet inside the border where flattening is least exact
    for k in range(n):
        edge[0, k, 0] = occ[0, k] and frac(centre[k], b, r_box, b / 2) > 0.5
        edge[n - 1, k, 2] = occ[n - 1, k] and frac(centre[k], SIZE - b, r_box, b / 2) > 0.5
        edge[k, 0, 3] = occ[k, 0] and frac(b, centre[k], b / 2, r_box) > 0.5
        edge[k, n - 1, 1] = occ[k, n - 1] and frac(SIZE - b, centre[k], b / 2, r_box) > 0.5
    # stroke width: ink across a stroke, measured at the middle of straight links
    widths = []
    for i in range(n):
        for j in range(n):
            if right[i, j]:
                widths.append(_run(m, centre[j] + cs / 2, centre[i], 0, 1, cs))
            if down[i, j]:
                widths.append(_run(m, centre[j], centre[i] + cs / 2, 1, 0, cs))
    stroke = max(1.0, float(np.median(widths))) if widths else 0.25 * cs
    # for a stroke's end: ink width (in strokes) across it, just past the cell centre, if the rest
    # of the arrow lies in direction d. An arrowhead is much wider than a stroke (measured: tails
    # 0.9-1.15, heads 1.5-2.4). Which cells are ends is up to the model (strokes cross borders).
    across = np.zeros((n, n, 4))
    for i in range(n):
        for j in range(n):
            if occ[i, j]:
                for d, (lx, ly) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
                    # t > 0 toward the tip; t < 0 back along the stroke (heads at a face's
                    # border sit half a cell back). Symmetric width, so a bend's arm isn't a head.
                    across[i, j, d] = max(_run(m, centre[j] - lx * t * cs, centre[i] - ly * t * cs, ly, lx, cs, True)
                                          for t in (-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)) / stroke
    # ink width (in strokes) right at the border where a stroke runs off: a stroke crossing to
    # the next face is one stroke wide there, an arrowhead's tip is narrower
    edgew = np.zeros((n, n, 4))
    for i in range(n):
        for j in range(n):
            for d, (lx, ly) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
                if edge[i, j, d]:
                    x = centre[j] if lx == 0 else (b if lx < 0 else SIZE - 1 - b)
                    y = centre[i] if ly == 0 else (b if ly < 0 else SIZE - 1 - b)
                    edgew[i, j, d] = _run(m, x, y, ly, lx, cs, True) / stroke
    return {"occ": occ, "right": right, "down": down, "edge": edge, "across": across, "edgew": edgew,
            "stroke": stroke}


def _drop_bleed(m: np.ndarray, cs: float) -> np.ndarray:
    """m without the next face's strokes that run along the shared edge: seen slanted, they sit
    a few pixels past the edge, so a pose a few pixels off puts them in this face's border.
    In a thin band at each border only ink running along the edge is dropped; strokes crossing
    the edge are narrower than a cell there and stay."""
    m = m.copy()
    band, long_run = max(1, int(0.2 * cs)), int(0.6 * cs)
    for strip in (m[:band], m[-band:], m[:, :band].T, m[:, -band:].T):  # views: rows run along the edge
        for row in strip:
            ink = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
            for a, b in zip(ink[::2], ink[1::2]):
                if b - a > long_run:
                    row[a:b] = 0
    return m


def _run(m, x, y, ux, uy, cs, sym=False) -> float:
    """Length of the ink run through (x, y) along (ux, uy), within half a cell either way.
    sym: twice the shorter side (ink centred on (x, y) only)."""
    if not (0 <= int(y) < SIZE and 0 <= int(x) < SIZE and m[int(y), int(x)]):
        return 0.0
    sides = []
    for sgn in (1, -1):
        k = 0
        for t in range(1, int(cs / 2)):
            px, py = int(x + sgn * ux * t), int(y + sgn * uy * t)
            if not (0 <= py < SIZE and 0 <= px < SIZE and m[py, px]):
                break
            k += 1
        sides.append(k)
    return 1.0 + (2 * min(sides) if sym else sum(sides))
