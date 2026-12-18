"""Frames of one try -> stage map: every barrel / gate / enemy group with its lane and the time it reaches the troop.

A Breakout stage is the same every try, so one scouting try (any path) shows most of the map. Things scroll down
at one world speed; perspective makes the screen speed depend on y. We fit that speed v(y) from rigid objects
(barrels, gates) seen in consecutive frames, then each sighting at (t, y) gives an arrival time t + T(y), and sightings
of one object cluster in (lane, arrival).

    python -m game_solutions.top_lords.agent.scout <run_dir with t*.jpg> <map.json>
"""
import glob, json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perceive as P  # noqa: E402

RIGID = ("barrel", "red", "blue")
VMIN = 0.035  # screen speed floor near the top (far objects): the linear fit goes ~0 there


def speed_fit(frames):
    """frames: [(t, objects)]. dy/dt = c0 + c1*y from matched rigid objects in consecutive frames."""
    pts = []
    for (t0, a), (t1, b) in zip(frames, frames[1:]):
        dt = t1 - t0
        if not 0.05 < dt < 0.6: continue
        for o in a:
            if o["kind"] not in RIGID: continue
            c = [q for q in b if q["kind"] == o["kind"] and abs(q["x"] - o["x"]) < 0.05 and 0.0 < q["y"] - o["y"] < 0.12]
            if c:
                q = min(c, key=lambda q: abs(q["x"] - o["x"]) + abs(q["y"] - o["y"]))
                pts.append(((o["y"] + q["y"]) / 2, (q["y"] - o["y"]) / dt))
    if len(pts) < 6: return (0.02, 0.12)  # default: ~0.06/s at the top, ~0.10/s at the troop (800x1280 MEmu)
    y, v = np.array(pts).T
    for _ in range(3):  # robust: refit on inliers
        c1, c0 = np.polyfit(y, v, 1); r = np.abs(c0 + c1 * y - v); keep = r < max(0.02, 2.5 * np.median(r))
        y, v = y[keep], v[keep]
    return (float(c0), float(c1))


def time_to_line(y, fit, line=P.TROOP_Y):
    """Seconds until something at frame height y reaches the troop line (integral of dy / v(y))."""
    c0, c1 = fit
    ys = np.linspace(y, line, 25); v = np.maximum(c0 + c1 * ys, VMIN)
    return float(np.trapezoid(1 / v, ys)) if line > y else -float(np.trapezoid(1 / np.maximum(c0 + c1 * np.linspace(line, y, 25), VMIN), np.linspace(line, y, 25)))


def cluster(sightings, dx=0.09, dt=0.45):
    """sightings: dicts with kind, x, arrive, t, + kind fields. Greedy clustering per kind in (x, arrive)."""
    out = []
    for s in sorted(sightings, key=lambda s: s["t"]):
        best = None
        for c in out:
            if c["kind"] == s["kind"] and abs(c["x"] - s["x"]) < dx and abs(c["arrive"] - s["arrive"]) < dt:
                if best is None or abs(c["arrive"] - s["arrive"]) < abs(best["arrive"] - s["arrive"]): best = c
        if best is None: out.append(dict(kind=s["kind"], seen=[s])); best = out[-1]
        else: best["seen"].append(s)
        ss = best["seen"]
        best["x"] = float(np.median([q["x"] for q in ss])); best["arrive"] = float(np.median([q["arrive"] for q in ss]))
    return out


def summarize(c, min_seen=2):
    ss = c["seen"]
    if len(ss) < min_seen: return None
    o = dict(kind=c["kind"], x=round(c["x"], 3), arrive=round(c["arrive"], 2), w=round(float(np.median([q["w"] for q in ss])), 3),
             first=round(min(q["t"] for q in ss), 2), last=round(max(q["t"] for q in ss), 2), n_seen=len(ss),
             last_y=round(max(ss, key=lambda q: q["t"])["y"], 3))
    if c["kind"] == "barrel":
        hp = [q["hp"] for q in ss if q.get("hp")]
        o["hp"] = int(np.percentile(hp, 75)) if hp else None  # hits only lower it; top reads are the start value (misreads aside)
        rw = [q["reward"] for q in ss if q.get("reward")]
        o["reward"] = max(set(rw), key=rw.count) if rw else None
    elif c["kind"] in ("red", "blue"):
        v = [q["value"] for q in ss if q.get("value") is not None]
        if not v: return None  # a gate always shows its number: no number read = red blood / armour, not a gate
        if c["kind"] == "red":
            v = [q for q in v if abs(q) < 1000] or v  # 4+ digits = OCR merged the frame edge into the number
            o["value"] = int(np.percentile(v, 25))  # shooting a red gate raises it: early (low) reads are the real value
        else: o["value"] = int(np.median(v))
    elif c["kind"] == "spike": pass
    else:
        o["n"] = int(np.median([q["n"] for q in ss])); o["fire"] = sum(q["fire"] for q in ss) >= max(2, len(ss) // 3)
    # broken = disappeared clearly above the troop line (shot), passed = it reached the line
    o["fate"] = "passed" if o["last_y"] > P.TROOP_Y - 0.08 else "gone"
    return o


def build(frames, wall=None):
    """frames: [(t, scene)] -> map dict."""
    fit = speed_fit([(t, s["objects"]) for t, s in frames]); sight = []
    for t, s in frames:
        for o in s["objects"]:
            if o["y"] > P.TROOP_Y + 0.02: continue
            q = {k: v for k, v in o.items() if k != "box"}; q.update(t=t, arrive=t + time_to_line(o["y"], fit)); sight.append(q)
    objs = [o for o in (summarize(c) for c in cluster(sight)) if o]
    walls = [s["wall"] for _, s in frames if s.get("wall") is not None]
    ws = [s["span"][1] - s["span"][0] for _, s in frames if s.get("span") and 0.3 < s["span"][1] - s["span"][0] < 0.95]
    return {"speed": fit, "wall": float(np.median(walls)) if len(walls) > 0.25 * len(frames) else wall,
            "road_w": round(float(np.median(ws)), 3) if ws else 0.59,
            "objects": sorted(objs, key=lambda o: o["arrive"])}


def merge(old, new):
    """Fold a new try's map into the stored one: same object = same kind, lane and arrival; keep the best-read values."""
    if not old: return new
    out = [dict(o) for o in old["objects"]]
    for o in new["objects"]:
        m = [p for p in out if p["kind"] == o["kind"] and abs(p["x"] - o["x"]) < 0.09 and abs(p["arrive"] - o["arrive"]) < 0.5]
        if not m: out.append(dict(o)); continue
        p = min(m, key=lambda p: abs(p["arrive"] - o["arrive"])); k = p.get("tries", 1)
        p["x"] = round((p["x"] * k + o["x"]) / (k + 1), 3); p["arrive"] = round((p["arrive"] * k + o["arrive"]) / (k + 1), 2); p["tries"] = k + 1
        for f in ("hp", "value", "reward", "n"):
            if p.get(f) is None and o.get(f) is not None: p[f] = o[f]
        if o.get("hp") and p.get("hp"): p["hp"] = max(p["hp"], o["hp"]) if o["n_seen"] > 2 else p["hp"]
        if o.get("fire"): p["fire"] = True
    return {"speed": new["speed"], "wall": new["wall"] if new["wall"] is not None else old.get("wall"), "road_w": new.get("road_w", old.get("road_w", 0.59)), "objects": sorted(out, key=lambda o: o["arrive"])}


def run_frames(run_dir):
    fs = sorted(glob.glob(os.path.join(run_dir, "t*.jpg")))
    return [(float(os.path.basename(p)[1:-4]), cv2.imread(p)) for p in fs]


def scan(run_dir, ocr=True):
    from concurrent.futures import ThreadPoolExecutor
    fr = run_frames(run_dir)
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        sc = list(ex.map(lambda tf: (tf[0], P.scene(tf[1], ocr)), fr))
    return build(sc)


if __name__ == "__main__":
    m = scan(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else None
    old = json.load(open(out)) if out and os.path.exists(out) else None
    m = merge(old, m)
    if out: json.dump(m, open(out, "w"), indent=1)
    print("speed", m["speed"], "wall", m["wall"])
    for o in m["objects"]: print(o)
