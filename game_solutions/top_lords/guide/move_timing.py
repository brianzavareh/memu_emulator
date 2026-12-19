"""Per guide move: when the troop LEAVES its spot and ARRIVES at the next, in the video vs our runs (troop x, not finger).

    python move_timing.py <guide_dir> <moves.json> <run_dir> [run_dir ...]

Leave = first time after the move's start window the troop is > eps from the start spot (toward the end spot);
arrive = first time after leaving within eps of the end spot. Video from its track, runs from log.csv (x / KX).
Prints per move: video leave/arrive, each run's lag, and the mean shift that makes our troop leave on the video's time.
"""
import glob, json, os, sys
import numpy as np


def times(t, x, m, eps):
    d = np.sign(m["x1"] - m["x0"]); w = (t >= m["t0"] - 0.6) & (t <= m["t1"] + 1.2)
    t, x = t[w], x[w]
    pre = (t >= m["t0"] - 0.4) & (t <= m["t0"] - 0.05)
    x0 = float(np.median(x[pre])) if pre.any() else m["x0"]  # where this troop really stood (pinned short of an edge)
    lv = t[(t >= m["t0"] - 0.3) & ((x - x0) * d > eps)]
    if not len(lv): return np.nan, np.nan
    ar = t[(t >= lv[0]) & ((x - m["x1"]) * d > -eps)]
    return float(lv[0]), float(ar[0]) if len(ar) else np.nan


def main():
    gdir, mv, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
    v = glob.glob(os.path.join(gdir, "*.mp4"))[0]; r = np.load(v + ".track0.npz", allow_pickle=True)["r"]
    gt, gx = r[:, 0], r[:, 1] - r[:, 2]; kx = float(os.environ.get("KX", "0.727"))
    R = []
    for rd in runs:
        L = [l.split(",") for l in open(os.path.join(rd, "log.csv"))]; L = [p for p in L if p[1] and p[4]]
        R.append((np.array([float(p[0]) for p in L]), np.array([(float(p[1]) - float(p[4])) / kx for p in L])))
    print("move  t0-t1 (plan)   x0 -> x1     | video leave arrive | runs: leave lag / arrive lag")
    for i, m in enumerate(json.load(open(mv))["moves"]):
        span = abs(m["x1"] - m["x0"])
        if span < 0.06: continue  # tracker noise ~0.02: small steps can't be timed
        eps = min(0.03, span / 4); vl, va = times(gt, gx, m, eps)
        s = f"{i:3d} {m['t0']:5.2f}-{m['t1']:5.2f} {m['x0']:+.2f}->{m['x1']:+.2f} | {vl:5.2f} {va:5.2f} |"; lags = []
        for lt, lx in R:
            ll, la = times(lt, lx, m, eps); lags.append(ll - vl); s += f" {ll - vl:+.2f}/{la - va:+.2f}"
        nxt = [q["t0"] for q in json.load(open(mv))["moves"] if q["t0"] > m["t1"]]; h1 = nxt[0] if nxt else m["t1"] + 1
        hv = (gt >= va) & (gt <= h1) if not np.isnan(va) else (gt >= m["t1"]) & (gt <= h1)  # the stop after the move
        vs = float(np.median(gx[hv])) if hv.any() else np.nan; s += f" | stop {vs:+.2f}:"
        for lt, lx in R:
            w = (lt >= m["t1"]) & (lt <= h1)
            if w.any(): s += f" {np.median(lx[w]) - vs:+.2f} (worst {lx[w][np.argmax(abs(lx[w] - vs))] - vs:+.2f})"
        print(s + f" | mean leave lag {np.nanmean(lags):+.2f}")


if __name__ == "__main__":
    main()
