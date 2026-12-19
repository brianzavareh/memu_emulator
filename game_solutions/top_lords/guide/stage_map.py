"""Breakout chapter map: find unfinished (orange) stage nodes and read their numbers (OpenCV + Tesseract)."""
import re
import cv2, numpy as np

UI = {  # 800x1280 MEmu, fractions of width/height
    "map_area": (0.0, 0.12, 1.0, 0.78),
    "prev_chapter": (0.045, 0.50), "next_chapter": (0.955, 0.50),
    "difficulty": {"prologue": (0.20, 0.82), "hard": (0.50, 0.82), "nightmare": (0.78, 0.82)},
    "try_again": (0.3375, 0.859), "return": (0.50, 0.858),
}


def orange_nodes(f):
    """Centres (x, y) of orange stage pins (unfinished stages), top to bottom."""
    H, W = f.shape[:2]; x0, y0, x1, y1 = UI["map_area"]
    hsv = cv2.cvtColor(f[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (5, 150, 170), (30, 255, 255))  # pins are orange (5-20) on Hard maps, more yellow (~28) on Nightmare
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # white sword icon splits the orange disc
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = [((cen[k][0] + x0 * W) / W, (cen[k][1] + y0 * H) / H) for k in range(1, n) if st[k, 4] > 0.001 * H * W and 0.6 < st[k, 2] / st[k, 3] < 1.6]
    return sorted(out, key=lambda p: p[1])


def node_number(f, node):
    """Stage number printed at the lower right of a pin (white digits), or None."""
    from studio.puzzle import _tesseract
    H, W = f.shape[:2]; x, y = node
    c = f[int((y + 0.005) * H):int((y + 0.045) * H), int((x + 0.015) * W):int((x + 0.11) * W)]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV); m = cv2.inRange(hsv, (0, 0, 200), (180, 60, 255))
    m = cv2.copyMakeBorder(cv2.resize(255 - m, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC), 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    txt = _tesseract().image_to_string(m, config="--psm 7 -c tessedit_char_whitelist=0123456789")
    d = re.findall(r"\d+", txt); return int(d[0]) if d else None
