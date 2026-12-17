# One pass over a guide video: troop x (green hp bars, else blue cloth) + road divider x, every 0.1 s -> <video>_world.csv
# usage: python guide_track.py path/to/video.mp4
import cv2, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from vworld import divider_x
path = sys.argv[1]; v = cv2.VideoCapture(path); fps = v.get(5); rows = []; i = -1; nxt = 0.0
while True:
    ok, f = v.read(); i += 1
    if not ok: break
    t = i / fps
    if t + 1e-6 < nxt: continue
    nxt += 0.1; H, W = f.shape[:2]; hsv = cv2.cvtColor(f[int(.5*H):int(.85*H)], cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, (40, 140, 140), (80, 255, 255)); b = cv2.inRange(hsv, (100, 170, 90), (125, 255, 255))
    gx = np.nonzero(g)[1]; bx = np.nonzero(b)[1]
    x = np.median(gx) / W if len(gx) > 200 else (np.median(bx) / W if len(bx) > 300 else np.nan)
    rows.append((t, x, divider_x(f), len(gx), len(bx)))
out = os.path.splitext(path)[0] + "_world.csv"; np.savetxt(out, rows, delimiter=",", fmt="%.3f", header="t,x,div,green_px,blue_px")
r = np.array(rows); print(out, len(r), "rows; troop found %.0f%%, divider %.0f%%" % (100*np.mean(~np.isnan(r[:, 1])), 100*np.mean(~np.isnan(r[:, 2]))))
