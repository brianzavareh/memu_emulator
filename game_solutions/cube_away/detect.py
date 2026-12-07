"""
Read the arrows of a Cube Away shape from a screenshot, whatever the shape and its rotation.

Arrows on faces turned toward the camera are drawn black (faces seen through the shape are white).
An arrow is a snake drawn on the surface, possibly over several faces. Tapped, it slides out along
its head: the head flies off straight across its own face, so only ink on that face ahead of the
head can block it.
- Each black connected component is one arrow (or the visible part of one). Its ends are the
  geodesic extremes. Seen from the end, a head widens steadily to about twice the stroke and then
  narrows to the stroke; a tail is stroke-wide at once. Parts with no head are skipped.
- Faces are not segmented. An arrow counts as free only when no other dark ink at all lies ahead
  of its head in the picture. That is never wrong when the head's face is visible (the face's ink
  in front of the head is in the picture), only too strict when ink of another face lies beyond
  the edge; another view of the shape, where that face turns away, frees it.
"""
from collections import deque
from typing import Dict, List

import cv2
import numpy as np


def _bfs(mask: np.ndarray, start) -> np.ndarray:
    """Geodesic (8-connected) distance from start inside mask; -1 outside / unreached."""
    h, w = mask.shape
    dist = np.full((h, w), -1, np.int32)
    dist[start] = 0
    q = deque([start])
    while q:
        y, x = q.popleft()
        d = dist[y, x] + 1
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and dist[ny, nx] < 0:
                    dist[ny, nx] = d
                    q.append((ny, nx))
    return dist


def arrow_mask(img: np.ndarray) -> np.ndarray:
    """Arrows on faces turned toward the camera: black, or red once tapped while blocked."""
    b, g, r = (img[..., i].astype(int) for i in range(3))
    black = (b < 50) & (g < 50) & (r < 50)
    red = (r > 150) & (g < 90) & (b < 90)
    return (black | red).astype(np.uint8)


def ink_mask(img: np.ndarray) -> np.ndarray:
    """Any dark or red ink, faint anti-aliased strokes included: what can block a head."""
    b, g, r = (img[..., i].astype(int) for i in range(3))
    dark = (b < 110) & (g < 110) & (r < 110)
    red = (r > 150) & (g < 110) & (b < 110)
    return (dark | red).astype(np.uint8)


DEBUG = []


def _width(m: np.ndarray, tip, v, back: float) -> float:
    """Width of the stroke across the axis v, `back` px behind the tip (tip as (row, col))."""
    ax, ay = tip[1] - v[0] * back, tip[0] - v[1] * back
    run = 0.0
    for side in (1, -1):
        for s in np.arange(0.0, 40.0, 0.5):
            px, py = int(round(ax - v[1] * s * side)), int(round(ay + v[0] * s * side))
            if not (0 <= py < m.shape[0] and 0 <= px < m.shape[1] and m[py, px]):
                break
            run += 0.5
    return run


def face_edges(img: np.ndarray) -> np.ndarray:
    """The shape's edges (thin lines a little darker than the background) as a 255-on-0 image,
    each found segment drawn 15 px longer at both ends to bridge the parts hidden by strokes."""
    b, g, r = (img[..., i].astype(int) for i in range(3))
    m = ((b < 241) & (g < 231) & (r < 216) & (img.min(axis=2) > 150)).astype(np.uint8)
    m[cv2.dilate(arrow_mask(img), np.ones((7, 7), np.uint8)) > 0] = 0  # strokes' soft outlines
    out = np.zeros(m.shape, np.uint8)
    lines = cv2.HoughLinesP(m * 255, 1, np.pi / 360, 40, minLineLength=60, maxLineGap=12)
    for x0, y0, x1, y1 in (lines.reshape(-1, 4).tolist() if lines is not None else []):
        d = np.array([x1 - x0, y1 - y0], float)
        d *= 15 / (np.linalg.norm(d) or 1)
        cv2.line(out, (int(x0 - d[0]), int(y0 - d[1])), (int(x1 + d[0]), int(y1 + d[1])), 255, 1)
    return out


def read_arrows(img: np.ndarray, min_area: int = 150) -> List[Dict]:
    """Screenshot (BGR) -> arrows with a visible head: label, tip, dir (unit), tap, width.
    Also returns the label image and the shape's edges (see face_edges).

    The head is a triangle about twice as wide as the stroke, so the largest circle that fits in
    it is ~1.5x the stroke's; along a stroke, bends included, it stays ~1x."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(arrow_mask(img), connectivity=4)
    white = (img.min(axis=2) >= 245).astype(np.uint8)  # arrows seen through the shape
    edges = face_edges(img)
    edge_dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    comps = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < min_area or max(w, h) < 40:  # text and specks
            continue
        m = (lab[y:y + h, x:x + w] == k)
        dt = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & m
        comps.append((k, x, y, w, h, m, dt, ridge, float(np.median(dt[ridge]))))  # half the stroke width
    if not comps:
        return [], lab, edges
    # strokes are thinnest on faces seen at a slant; there a blocker ahead can be too thin to see
    thin = 0.65 * float(np.percentile([c[-1] for c in comps], 90))
    arrows = []
    for k, x, y, w, h, m, dt, ridge, half in comps:
        if half < 2.5:
            continue
        d0 = _bfs(m, tuple(np.argwhere(m)[0]))
        a = np.unravel_index(np.argmax(d0), m.shape)
        da = _bfs(m, a)
        b = np.unravel_index(np.argmax(da), m.shape)
        db = _bfs(m, b)
        ends = []
        for end, d in ((a, da), (b, db)):
            near = (d >= 0) & (d <= 5 * half)
            beyond = ridge & (d > 5 * half) & (d <= 12 * half)  # the stroke just behind this end
            local = float(np.median(dt[beyond])) if beyond.sum() >= 5 else half
            ends.append((dt[near].max() / local, end, d, local))
        ends.sort(key=lambda e: -e[0])
        if not (ends[0][0] >= 1.35 and ends[1][0] <= 1.2):  # no head in view, or unclear
            continue
        _, tip, d, local = ends[0]
        if local < thin:
            continue

        near = (d >= 0) & (d <= 5 * half)
        core = np.argwhere(near & (dt >= 0.85 * dt[near].max()))  # centre of the head's triangle
        cy, cx = core.mean(axis=0)  # on its axis even when the stroke bends right behind it
        v = np.array([tip[1] - cx, tip[0] - cy], float)
        reach = float(np.linalg.norm(v))
        v /= reach or 1
        # the shaft must run straight back from the head; if not, the direction is off (a head
        # bent over a cube edge, or two arrows touching)
        def on_shaft(back):
            ix, iy = int(round(cx - v[0] * (reach + back))), int(round(cy - v[1] * (reach + back)))
            return m[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2].any()
        if not (on_shaft(2 * half) and on_shaft(4 * half)):
            continue
        # across the axis a head is narrow near the tip and about twice the stroke at its base;
        # a cut stroke is stroke-wide from its very end
        near_w, base_w = _width(m, tip, v, local), _width(m, tip, v, 3.5 * local)
        DEBUG.append(((int(x + tip[1]), int(y + tip[0])), near_w / local, base_w / local, ends[0][0]))
        if not (near_w <= 1.4 * local and base_w >= 2.8 * local):
            continue
        # a stroke cut by a face edge goes on in white onto the face turned away: no head there
        r = max(2, int(half))
        wx, wy = int(round(x + tip[1] + v[0] * (r + 1))), int(round(y + tip[0] + v[1] * (r + 1)))
        if white[max(0, wy - r):wy + r + 1, max(0, wx - r):wx + r + 1].mean() > 0.3:
            continue
        if edge_dist[y + tip[0], x + tip[1]] <= 3:
            continue  # a stroke cut where it goes over an edge onto a face turned away
        arrows.append({"label": k, "tip": (int(x + tip[1]), int(y + tip[0])), "dir": (float(v[0]), float(v[1])),
                       "tap": (int(round(x + cx)), int(round(y + cy))), "width": 2 * half})
    return arrows, lab, edges

def free_arrows(arrows: List[Dict], lab: np.ndarray, ink: np.ndarray, edges=None) -> List[Dict]:
    """Arrows with no other ink ahead of the head, up to the first edge of the shape the head
    meets (its face ends there): across the stroke width, widening with distance to allow for a
    few degrees of error in the measured direction."""
    h, w = lab.shape
    edges = np.zeros((h, w), np.uint8) if edges is None else cv2.dilate(edges, np.ones((3, 3), np.uint8))
    lab = cv2.dilate(lab.astype(np.float32), np.ones((7, 7), np.uint8))  # own soft edges stay own
    out = []
    for ar in arrows:
        (tx, ty), (dx, dy) = ar["tip"], ar["dir"]
        px, py = -dy, dx
        blocked, s = False, 3
        while not blocked:
            cx, cy = tx + dx * s, ty + dy * s
            if not (0 <= cx < w and 0 <= cy < h) or edges[int(cy), int(cx)]:
                break
            half = int(max(4, ar["width"]) + 0.1 * s)  # tan(6 deg)
            offs = range(-half, half + 1, 2)
            for o in offs:
                qx, qy = int(cx + px * o), int(cy + py * o)
                if 0 <= qx < w and 0 <= qy < h and ink[qy, qx] and lab[qy, qx] != ar["label"]:
                    blocked = True
                    break
            s += 1
        if not blocked:
            out.append(ar)
    return out
