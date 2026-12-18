"""Guide track -> move list (keyframes) -> replay target. Same for every stage.

A guide's troop path is a few deliberate moves between holds. Following the raw track every frame copies its noise,
and the rule layers (aim/dodge/hold/clamp) add more twitches. Instead: track the guide at full frame rate, fit a
piecewise-linear path (start/end time and x of every move), snap holds flat, and replay only that: the finger moves
at each move's own speed and stays still between moves.

    python moves.py guide.mp4 [out.json]   # writes the move list and a keyframe sheet (out.png) to check it by eye
"""
import json, sys
import numpy as np

TOL = 0.012       # path fit tolerance (guide screen fractions): tracker noise is ~0.005
MIN_MOVE = 0.015  # smaller steps are noise or soldiers dying at the group edge, not a move
EPS = 0.008       # "still at the hold's x" when refining move start/end at full frame rate


def clean(t, x, win=0.25):
    """Drop NaN, replace outliers (tracker jumps to a barrel icon or shadow) by the local median, light median filter."""
    ok = ~np.isnan(x); t, x = t[ok], x[ok]
    if len(t) < 3: return t, x
    dt = np.median(np.diff(t)); h = max(1, int(round(win / dt)))
    med = np.array([np.median(x[max(0, i - h):i + h + 1]) for i in range(len(x))])
    x = np.where(np.abs(x - med) > 0.04, med, x)
    k = max(1, int(round(0.08 / dt)))  # ~0.17 s median keeps move edges sharp
    return t, np.array([np.median(x[max(0, i - k):i + k + 1]) for i in range(len(x))])


def knots(t, x, tol=TOL):
    """Ramer-Douglas-Peucker on x(t) with vertical error: indices of the path's corners."""
    keep = {0, len(t) - 1}; stack = [(0, len(t) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2: continue
        line = x[a] + (x[b] - x[a]) * (t[a:b + 1] - t[a]) / max(t[b] - t[a], 1e-9)
        i = int(np.argmax(np.abs(x[a:b + 1] - line)))
        if abs(x[a + i] - line[i]) > tol: keep.add(a + i); stack += [(a, a + i), (a + i, b)]
    return sorted(keep)


def extract(t, x, tol=TOL, min_move=MIN_MOVE, eps=EPS):
    """Track (t, world x) -> {"keys": [[t, x]...], "holds": [[t0, t1, x]...], "moves": [{t0, t1, x0, x1, v}...]}.
    keys is the replay path (linear between keys, flat across a hold)."""
    t, x = clean(np.asarray(t, float), np.asarray(x, float)); k = knots(t, x, tol)
    still = [abs(x[b] - x[a]) < min_move or abs(x[b] - x[a]) / max(t[b] - t[a], 1e-9) < 0.03 for a, b in zip(k, k[1:])]
    holds, i = [], 0  # runs of still segments -> one flat hold at the median x
    while i < len(still):
        if not still[i]: i += 1; continue
        j = i
        while j + 1 < len(still) and still[j + 1]: j += 1
        a, b = k[i], k[j + 1]; holds.append([a, b, float(np.median(x[a:b + 1]))]); i = j + 1
    if not holds or holds[0][0] > 0: holds.insert(0, [0, 0, float(x[0])])
    if holds[-1][1] < len(t) - 1: holds.append([len(t) - 1, len(t) - 1, float(x[-1])])
    keys, moves = [], []
    for (a0, a1, xa), (b0, b1, xb) in zip(holds, holds[1:]):
        if abs(xb - xa) < min_move: xb = xa  # tiny drift between two holds: same spot
        # refine at full frame rate: start = last frame still at xa before the troop reaches xb; end = first frame at xb
        mid = [m for m in k if a1 < m < b0 and abs(x[m] - xa) > eps and abs(x[m] - xb) > eps]  # corners inside the move (speed changes)
        seg = np.arange(mid[-1] if mid else a1, b0 + 1); near_b = seg[np.abs(x[seg] - xb) <= eps]
        end = int(near_b[0]) if len(near_b) else b0
        seg = np.arange(a1, min(mid[0] if mid else b0, end) + 1); at_a = seg[np.abs(x[seg] - xa) <= eps]
        start = int(at_a[-1]) if len(at_a) else a1
        if not keys: keys.append([float(t[a0]), xa])
        keys.append([float(t[start]), xa])
        keys += [[float(t[m]), float(x[m])] for m in mid]
        keys.append([float(t[end]), xb])
        if xb != xa: moves.append({"t0": round(float(t[start]), 3), "t1": round(float(t[end]), 3), "x0": round(xa, 4), "x1": round(xb, 4),
                                   "v": round((xb - xa) / max(t[end] - t[start], 1e-3), 3)})
    keys.append([float(t[holds[-1][1]]), holds[-1][2]])
    keys = [p for i, p in enumerate(keys) if i == 0 or p[0] > keys[i - 1][0] + 1e-6]
    keys = [[round(a, 3), round(b, 4)] for a, b in keys]
    return {"keys": keys, "holds": holds_of(keys), "moves": moves}


def holds_of(keys):
    """Flat stretches of the key path: [[t0, t1, x]...]."""
    out = []
    for a, b in zip(keys, keys[1:]):
        if a[1] == b[1] and b[0] > a[0]:
            if out and out[-1][1] == a[0] and out[-1][2] == a[1]: out[-1][1] = b[0]  # one hold, not two short ones (its fix window would vanish)
            else: out.append([a[0], b[0], a[1]])
    return out


def adjust(plan, i, dt=0.0, dx=0.0, vmax=None):
    """Copy of plan with move i changed and its end spot (the hold after it) moved dx. dt > 0 starts the whole move
    later; dt < 0 makes it ARRIVE earlier but never LEAVE earlier (its start stays: leaving a barrel early loses it).
    None if it would overlap a neighbouring move or need more than vmax (video units/s)."""
    ms = plan["moves"]; m = ms[i]; nxt = ms[i + 1]["t0"] if i + 1 < len(ms) else 1e9; e = 1e-6
    lo = m["t0"] - e if dt > 0 else m["t0"] + e  # dt < 0: the start key stays
    keys = [[t + (dt if lo <= t <= m["t1"] + e else 0), x + (dx if m["t1"] - e <= t <= nxt + e else 0)] for t, x in plan["keys"]]
    if any(b[0] <= a[0] for a, b in zip(keys, keys[1:])): return None
    t0 = m["t0"] + max(dt, 0); t1 = m["t1"] + dt
    if vmax and abs(m["x1"] + dx - m["x0"]) / max(t1 - t0, 1e-3) > vmax: return None
    keys = [[round(a, 3), round(b, 4)] for a, b in keys]; ms = [dict(q) for q in ms]
    ms[i].update(t0=round(t0, 3), t1=round(t1, 3), x1=round(m["x1"] + dx, 4))
    if i + 1 < len(ms): ms[i + 1]["x0"] = round(ms[i + 1]["x0"] + dx, 4)
    return dict(plan, keys=keys, holds=holds_of(keys), moves=ms)


def feasible(kt, kx, vmax):
    """Moves faster than the game honours (vmax, world/s) arrive later; they never leave earlier than the video."""
    kt = np.array(kt, float); kx = np.array(kx, float)
    for i in range(1, len(kt)):
        kt[i] = max(kt[i], kt[i - 1] + abs(kx[i] - kx[i - 1]) / vmax, kt[i - 1] + 1e-3)
    return kt, kx


RULES = ("spikeholds", "spikefields", "waits", "boxdodge", "kicks")  # the automatic layers a move list can carry


def coach_plan(plan, keys):
    """Brian's Coach path, played as is for the whole stage (Brian: no automatic rules on a coached path). Only his keys
    and their flat stretches stay; the video's spike holds/fields, barrel waits, box dodges and kicks are dropped."""
    keys = [[float(t), float(x)] for t, x in keys]
    return dict({k: v for k, v in plan.items() if k not in RULES}, keys=keys, holds=holds_of(keys), **{k: [] for k in RULES})


def too_fast(keys, vmax):
    """Segments faster than the game follows: [(t0, t1, needed speed / vmax)]. Logged, never changed."""
    return [(a[0], b[0], abs(b[1] - a[1]) / max(b[0] - a[0], 1e-3) / vmax) for a, b in zip(keys, keys[1:])
            if abs(b[1] - a[1]) > vmax * (b[0] - a[0]) + 1e-3]


def fit_lag(t, w, ref, lags=np.arange(0.0, 0.4, 0.01)):
    """How late the army follows the aimed path: the shift d minimising mean |army(t) - aim(t - d)| (s)."""
    t, w, ref = map(np.asarray, (t, w, ref)); ok = ~np.isnan(w) & (t > 0.5)
    if ok.sum() < 20: return None
    return float(min(lags, key=lambda d: np.mean(np.abs(w[ok] - np.interp(t[ok] - d, t, ref)))))


def coach_fix(bias, ref, slope, w, dt, ki=1.5, dead=0.012, big=0.03, flat=0.15, lim=0.05):
    """Slow correction of the finger offset toward Brian's path (2-DOF: the aim already leads by the measured lag).
    ref: where the army should be now; slope: path speed around now. Frozen during moves (the lag is not an error),
    inside a small dead band (the army's centre jitters as soldiers join and die) and for big gaps: those are a road
    edge the army can't pass (integrating them wound the offset up to its limit and shifted the rest of the stage)."""
    if w is None or abs(slope) > flat or not dead <= abs(ref - w) <= big: return bias
    return float(np.clip(bias + ki * dt * (ref - w), -lim, lim))


def pick_troop(cx, cnt, last, last_n, near=0.25):
    """Which blue blob is the army: cx = blob x (0..1), cnt = its blue pixels. The nearest one to the last army x, but
    never a speck (an arrow: N13 17:47/17:49 a 2-px blob next to the army took the tracker, which then stayed there
    while the army moved on, so the bot steered blind). Nothing near: the biggest blob if it is army-sized (half the
    last army or more), so the tracker finds the army again after a fast move. None: not seen."""
    ok = [i for i in range(len(cx)) if cnt[i] > 30]
    if not ok: return None
    i = min(ok, key=lambda i: abs(cx[i] - last))
    if abs(cx[i] - last) <= near: return i
    j = max(ok, key=lambda i: cnt[i])
    return j if last_n and cnt[j] >= 0.5 * last_n else None


def stuck(hist, gap=0.03, still=0.012, dur=0.4):
    """For dur s the army stood still while the spot the finger means stayed more than gap away: it is pressed against
    a road edge (or the game dropped part of the drag). The drag is relative, so that finger travel is lost and every
    later spot would be off by it: the caller re-anchors the finger to where the army really is.
    hist: [(t, army x, finger spot)] of the last half second or more. The whole window must be apart, so the start of a
    move (the finger leaves ~0.15-0.2 s before the army does) never counts."""
    if not hist or hist[-1][0] - hist[0][0] < dur: return False
    win = [h for h in hist if h[0] >= hist[-1][0] - dur]; xs = [h[1] for h in win]
    return max(xs) - min(xs) < still and all(abs(h[2] - h[1]) > gap for h in win)


COACH_V = 1.5  # guide units/s the army travels to a coach pin (live top speed ~1.5)


def apply_pins(plan, pins):
    """Coach pins [{"t0", "t1", "x"}] (guide clock and units): stand at x from t0 to t1. The army leaves the plan just in
    time to arrive at t0 (|dx| / COACH_V, at least 0.15 s) and goes back to the plan the same way after t1.
    Same formula as the Coach page preview (studio/frontend/src/coach.ts)."""
    kt, kx = [k[0] for k in plan["keys"]], [k[1] for k in plan["keys"]]
    for p in sorted(pins, key=lambda p: p["t0"]):
        t0, t1, x = float(p["t0"]), max(float(p["t1"]), float(p["t0"])), float(p["x"])
        a = t0 - max(0.15, abs(x - float(np.interp(t0, kt, kx))) / COACH_V)
        b = t1 + max(0.15, abs(x - float(np.interp(t1, kt, kx))) / COACH_V)
        xa, xb = float(np.interp(a, kt, kx)), float(np.interp(b, kt, kx))
        mt, mx = ([a, t0, t1, b], [xa, x, x, xb]) if t1 > t0 else ([a, t0, b], [xa, x, xb])
        kx = [v for t, v in zip(kt, kx) if t < a] + mx + [v for t, v in zip(kt, kx) if t > b]
        kt = [t for t in kt if t < a] + mt + [t for t in kt if t > b]
    keys = [[round(a, 4), round(b, 4)] for a, b in zip(kt, kx)]
    return dict(plan, keys=keys, holds=holds_of(keys))


def hold_at(holds, t):
    """The hold [t0, t1, x] that contains guide time t, or None while moving."""
    return next((h for h in holds if h[0] <= t <= h[1]), None)


def sheet(video, plan, crop, t0, out_png, div=None):
    """Guide frames at every move start/end, troop x marked: check the move list by eye."""
    import cv2
    import auto
    tiles = []; pts = [(tt, xx) for m in plan["moves"] for tt, xx in ((m["t0"], m["x0"]), (m["t1"], m["x1"]))]
    fr = auto.frames_at(video, [t0 + tt for tt, _ in pts])
    for tt, xx in pts:
        f = fr.get(t0 + tt)
        if f is None: continue
        W = f.shape[1]; f = f[:, int(crop[0] * W):int(crop[1] * W)]; f = cv2.resize(f, (240, int(240 * f.shape[0] / f.shape[1])))
        d = div(tt) if div else 0.5; px = int((xx + d) * 240)
        cv2.line(f, (px, int(.5 * f.shape[0])), (px, int(.9 * f.shape[0])), (0, 0, 255), 2)
        if div: cv2.line(f, (int(d * 240), int(.4 * f.shape[0])), (int(d * 240), int(.6 * f.shape[0])), (0, 255, 0), 2)  # reference: wall / road centre
        cv2.putText(f, f"{tt:.2f}s {xx:+.3f}", (4, 18), 0, 0.5, (0, 0, 255), 2); tiles.append(f)
    if not tiles: return
    h = max(f.shape[0] for f in tiles); tiles = [cv2.copyMakeBorder(f, 0, h - f.shape[0], 0, 2, 0) for f in tiles]
    rows = [np.hstack(tiles[i:i + 8] + [np.zeros_like(tiles[0])] * (8 - len(tiles[i:i + 8]))) for i in range(0, len(tiles), 8)]
    cv2.imwrite(out_png, np.vstack(rows))


def from_video(video, out_json):
    """Full-frame-rate guide track -> move list JSON (+ keyframe sheet next to it). Units: guide screen fractions,
    troop minus wall (wall stages) or road centre, battle clock (t = 0 at the first battle frame)."""
    import auto
    r, meta = auto.track(video, step=0)
    plan = extract(r[:, 0], r[:, 1] - r[:, 2]); plan.update(video=video, t0=meta["t0"], crop=meta["crop"], roadc=meta["roadc"])
    json.dump(plan, open(out_json, "w"), indent=1)
    ok = ~np.isnan(r[:, 2])
    sheet(video, plan, meta["crop"], meta["t0"], out_json.replace(".json", ".png"), lambda tt: float(np.interp(tt, r[ok, 0], r[ok, 2])))
    return plan, meta


if __name__ == "__main__":
    p, _ = from_video(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1].rsplit(".", 1)[0] + "_moves.json")
    for m in p["moves"]: print(f"{m['t0']:6.2f}-{m['t1']:6.2f}s  {m['x0']:+.3f} -> {m['x1']:+.3f}  ({m['v']:+.2f}/s)")
