"""Track mouse cursor + troop in a guide video that shows the cursor. Usage: cursor_track.py video.mp4 -> video_cursor.csv (t,cx,cy,tx)"""
import cv2, numpy as np, sys
v = cv2.VideoCapture(sys.argv[1]); fps = v.get(5); out = [("t", "cx", "cy", "tx")]; i = 0
while True:
    ok, f = v.read()
    if not ok: break
    H, W = f.shape[:2]; y0 = int(.6 * H); b = f[y0:int(.97 * H)]; hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (100, 170, 90), (125, 255, 255)); ys, xs = np.nonzero(blue)
    tx = np.median(xs) / W if len(xs) > 30 else np.nan; ty = ys.max() if len(xs) > 30 else 0
    white = cv2.inRange(hsv, (0, 0, 215), (180, 45, 255)); white[:ty + 5] = 0  # cursor sits below the troop
    n, lab, st, cen = cv2.connectedComponentsWithStats(white)
    c = [k for k in range(1, n) if 6 <= st[k, 4] <= 200 and st[k, 3] <= 0.03 * H]
    cx, cy = (np.nan, np.nan)
    if c: k = max(c, key=lambda k: st[k, 4]); cx, cy = st[k, 0] / W, (y0 + st[k, 1]) / H  # arrow tip = top-left
    out.append((round(i / fps, 3), round(cx, 4), round(cy, 4), round(tx, 4))); i += 1
open(sys.argv[1].rsplit(".", 1)[0] + "_cursor.csv", "w").write("\n".join(",".join(map(str, r)) for r in out))
