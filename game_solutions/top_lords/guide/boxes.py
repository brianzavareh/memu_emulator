import cv2, numpy as np
def boxes(f, y0=.30, y1=.80):
    """Live barrels (solid orange boxes) as (x_centre, y_bottom, width) in screen fractions."""
    H, W = f.shape[:2]; c = f[int(y0 * H):int(y1 * H)]
    m = cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2HSV), (8, 110, 90), (22, 255, 235))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m); out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a > 0.0015 * H * W and 0.6 < w / max(h, 1) < 2.0 and a > 0.45 * w * h:  # solid, barrel-shaped (debris is thin/scattered)
            out.append(((x + w / 2) / W, (y0 * H + y + h) / H, w / W))
    return out
def contact_risk(f, x, troop_top=.66, ahead=.10, half=0.0):
    """A live box in the troop's column whose bottom is within `ahead` of the troop's front row."""
    return [b for b in boxes(f) if abs(b[0] - x) < b[2] / 2 + .05 + max(0.0, half - 0.03) and b[1] > troop_top - ahead]
