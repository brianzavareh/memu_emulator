"""Live run vs guide plan, per 0.5 s: guide target, rule-adjusted target, troop, and which rule changed the target.
    python deviation.py screens/lvl36_run47027/log.csv path/to/plan_world.csv [kx=0.72] [lead=0.0]"""
import sys, numpy as np


def plan_world(plan_csv, kx=0.72):
    d = np.genfromtxt(plan_csv, delimiter=",", skip_header=1); d = d[~np.isnan(d[:, 1]) & ~np.isnan(d[:, 2])]
    w = np.array([np.median(kx * (d[max(0, i - 1):i + 2, 1] - d[max(0, i - 1):i + 2, 2])) for i in range(len(d))])
    return d[:, 0], w


def read_log(path):
    rows = []
    for line in open(path):
        p = line.rstrip("\n").split(",")
        if len(p) < 7: continue
        rows.append((float(p[0]), float(p[1]) if p[1] else np.nan, float(p[3]), float(p[4]) if p[4] else np.nan, p[6].strip()))
    return rows


def deviations(log_rows, tv, wv, div, step=0.5, tol=0.03, lag=0.12):
    """[(t, guide, target, troop, rules)] where the target left the guide or the troop missed the target by > tol."""
    out = []; nxt = 0.0
    for t, x, tgt, _, act in log_rows:
        if t < nxt: continue
        nxt = t + step; g = float(np.interp(t, tv, wv)); xw = x - div
        rules = " ".join(a for a in act.split() if not a.replace(".", "").isdigit())
        bad = abs(tgt - g) > tol or (not np.isnan(xw) and abs(xw - float(np.interp(t - lag, tv, wv))) > tol)
        out.append((round(t, 1), round(g, 3), round(tgt, 3), None if np.isnan(xw) else round(xw, 3), rules or "follow", bad))
    return out


if __name__ == "__main__":
    log, plan = sys.argv[1], sys.argv[2]; kx = float(sys.argv[3]) if len(sys.argv) > 3 else 0.72
    rows = read_log(log); div = float(np.nanmedian([r[3] for r in rows if 1.5 <= r[0] <= 2.0]))
    tv, wv = plan_world(plan, kx)
    print(f"wall/road ref {div:.3f}\n   t   guide  target  troop  rule")
    for t, g, tg, xw, rules, bad in deviations(rows, tv - 0.1, wv, div):  # replay runs the guide clock 0.1 s ahead (TSHIFT)
        print(f"{'*' if bad else ' '}{t:5.1f} {g:6.3f} {tg:7.3f} {'' if xw is None else f'{xw:6.3f}':>6}  {rules}")
