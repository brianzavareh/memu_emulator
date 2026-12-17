"""Per-crossing timing: for every big guide move, when does the run's troop pass the same midpoint? Usage: move_lag.py guide_world.csv run_log.csv
Prints guide move time, direction, guide crossing speed, and the run's lag (s) + speed. Positive lag = late."""
import sys, numpy as np
KX = 0.72
def sm(w, k): return np.array([np.median(w[max(0, i - k // 2):i + k // 2 + 1]) for i in range(len(w))])
g = np.genfromtxt(sys.argv[1], delimiter=",", skip_header=1); g = g[~np.isnan(g[:, 1]) & ~np.isnan(g[:, 2]) & (g[:, 0] < 61)]
gt, gw = g[:, 0], sm(KX * (g[:, 1] - g[:, 2]), 3)
r = np.genfromtxt(sys.argv[2], delimiter=",", skip_header=1); r = r[~np.isnan(r[:, 1]) & ~np.isnan(r[:, 4])]
rt, rw = r[:, 0], sm(r[:, 1] - r[:, 4], 5)
def cross(t, w, mid, sgn, t0, t1):
    m = (t >= t0) & (t <= t1); tt, ww = t[m], w[m]
    for i in range(1, len(tt)):
        if sgn * (ww[i - 1] - mid) < 0 <= sgn * (ww[i] - mid): return tt[i]
    return np.nan
def speed(t, w, tc):  # world/s over +-0.15 s around the crossing
    m = abs(t - tc) <= 0.15
    return abs(np.polyfit(t[m], w[m], 1)[0]) if m.sum() > 2 else np.nan
i = 0; rows = []
while i < len(gt):
    j = np.searchsorted(gt, gt[i] + 0.6)
    if j < len(gt) and abs(gw[j] - gw[i]) > 0.15:
        a, b = gw[i], gw[min(j + 3, len(gw) - 1)]; mid = (a + b) / 2; s = np.sign(b - a)
        tg = cross(gt, gw, mid, s, gt[i], gt[min(j + 3, len(gt) - 1)])
        if tg == tg:
            tr = cross(rt, rw, mid, s, tg - 1.0, tg + 2.0)
            rows.append((tg, "R" if s > 0 else "L", speed(gt, gw, tg), tr - tg, speed(rt, rw, tr) if tr == tr else np.nan))
        i = j + 3
    else: i += 1
for r_ in rows: print("t %5.1f %s  guide %.2f/s   lag %+.2f s  mine %.2f/s" % r_)
