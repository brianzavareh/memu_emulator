# divider (road centre strip) screen x at y~0.5 for each tracked frame -> track_world.csv (t, gx, div)
import cv2, numpy as np, sys
def divider_x(f, lo=0.47, hi=0.53, xmin=0.25, xmax=0.92):
    H, W = f.shape[:2]; hsv = cv2.cvtColor(f[int(lo*H):int(hi*H)], cv2.COLOR_BGR2HSV)
    snow = (hsv[..., 2] > 185) & (hsv[..., 1] < 60); xs = []
    for row in snow[::3]:
        e = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
        for a, b in zip(e[::2], e[1::2]):
            if xmin*W < a and b < xmax*W and 0.025*W < b - a < 0.09*W: xs.append((a + b) / 2 / W)
    return float(np.median(xs)) if len(xs) >= 3 else np.nan
if __name__ == "__main__":
    d = np.genfromtxt("track.csv", delimiter=","); v = cv2.VideoCapture("lvl36.mp4"); fps = v.get(5); out = []; k = 0; i = -1
    while k < len(d):
        ok, f = v.read(); i += 1
        if not ok: break
        if i / fps + 1e-6 >= d[k, 0]:
            out.append((d[k, 0], d[k, 2], divider_x(f))); k += 1
    np.savetxt("track_world.csv", out, delimiter=",", fmt="%.3f", header="t,gx,div")
    o = np.array(out); print("divider found %.0f%%" % (100 * np.mean(~np.isnan(o[:, 2]))))
