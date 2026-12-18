"""Spike pads: tan wooden tiles with grey cones, in pairs back to back. Brian: touching one pad costs health once,
going on to the second pad of the pair kills the soldiers on it."""
import cv2, numpy as np


def pads(f, y0=0.25, y1=0.97):
    """[(x0, x1, ytop, ybot)] screen fractions of the spike pads in view, top to bottom."""
    H, W = f.shape[:2]; c = f[int(y0 * H):int(y1 * H)]
    m = cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2HSV), (12, 40, 70), (30, 150, 200))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m); out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a > 0.006 * H * W and 0.6 < w / max(h, 1) < 2.2 and a > 0.4 * w * h:  # solid tile (barrels: orange, S >= 110, and smaller)
            out.append((x / W, (x + w) / W, y0 + y / H, y0 + (y + h) / H))
    return sorted(out, key=lambda p: p[2])


def pairs(ps, gap=0.06):
    """Group pads back to back in one column (x overlap, vertical gap < gap) into pairs [(first, second)]: first = the one
    the army reaches first (lower on the screen)."""
    ps = sorted(ps, key=lambda p: -p[3]); out = []; used = set()
    for i, a in enumerate(ps):
        for j, b in enumerate(ps):
            if j <= i or i in used or j in used: continue
            if min(a[1], b[1]) - max(a[0], b[0]) > 0.5 * (a[1] - a[0]) and 0 <= a[2] - b[3] < gap: out.append((a, b)); used |= {i, j}
    return out
