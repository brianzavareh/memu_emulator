"""Learn from a finished try: refit the simulator's numbers so that replaying what we actually did in the simulator
gives the army we actually had (and breaks barrels when we really broke them). Shared across stages: knowledge.json.

    python -m game_solutions.top_lords.agent.learn <map.json> <run_dir with log.csv> [--save]
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim  # noqa: E402

KNOWLEDGE = os.path.join(HERE, "knowledge.json")
FIT = ("dps_per", "units_per", "hero_dps", "contact_loss", "enemy_hp", "fire_dps", "red_gain", "blue_gain")


def load_knowledge():
    return json.load(open(KNOWLEDGE)) if os.path.exists(KNOWLEDGE) else {"params": {}, "runs": 0, "stages": {}}


def observed(run_dir, road_w=0.59):
    """log.csv -> (path [(t, lane)], army [(t, n)]). Army size from the blue area (first frames = 1 soldier)."""
    rows = []
    for line in open(os.path.join(run_dir, "log.csv")):
        c = line.strip().split(",")
        try: rows.append((float(c[0]), float(c[1]) if c[1] else np.nan, float(c[4]) if len(c) > 4 and c[4] else np.nan, float(c[7]) if len(c) > 7 and c[7] else np.nan))
        except ValueError: continue
    a = np.array(rows); t, x, dv, area = a.T
    dv = np.where(np.isnan(dv), np.nanmedian(dv) if (~np.isnan(dv)).any() else 0.5, dv)
    ok = ~np.isnan(x); lane = (x - dv) / road_w
    path = [(float(tt), float(ll)) for tt, ll in zip(t[ok][::3], lane[ok][::3])]
    army = []
    if (~np.isnan(area)).any():
        a1 = np.nanmedian(area[t < 1.0]) if (t < 1.0).any() else np.nanmin(area)
        army = [(float(tt), float(aa / a1)) for tt, aa in zip(t[::10], area[::10]) if not np.isnan(aa)]
    return path, army


def loss(m, params, path, army, breaks):
    st = sim.Stage(m, dict(params, vmax=20.0)); s, trace = sim.run(st, path, t_end=path[-1][0])
    tt = np.array([q[0] for q in trace]); nn = np.array([q[2] for q in trace]); e = []
    for t, n in army:
        e.append((np.log1p(np.interp(t, tt, nn)) - np.log1p(n)) ** 2)
    got = {e_[2]: e_[0] for e_ in s.log if e_[1] == "broke"}
    for i, t in breaks:  # barrels we really broke: when
        e.append(min((got.get(i, t + 3) - t) ** 2, 9) / 9)
    return float(np.mean(e)) if e else 0.0


def broken_barrels(m, path):
    """Map barrels that vanished above the troop line while we stood in their lane: (index, time)."""
    pt = np.array([q[0] for q in path]); px = np.array([q[1] for q in path]); out = []
    for i, o in enumerate(m["objects"]):
        if o["kind"] == "barrel" and o.get("fate") == "gone" and o.get("n_seen", 0) >= 3:
            lane = float(np.interp(o["last"], pt, px))
            if abs(lane - o["x"]) < 0.2: out.append((i, o["last"]))
    return out


def fit(m, run_dir, iters=120, seed=0, road_w=0.59):
    """Random local search (multiplicative steps) on FIT params from the stored knowledge."""
    rng = np.random.default_rng(seed); k = load_knowledge(); base = dict(sim.PARAMS, **k["params"])
    path, army = observed(run_dir, road_w); breaks = broken_barrels(m, path)
    best, bl = dict(base), loss(m, base, path, army, breaks); l0 = bl; scale = 0.5
    for it in range(iters):
        cand = dict(best)
        for f in FIT:
            if rng.random() < 0.5: cand[f] = float(cand[f] * np.exp(rng.normal(0, scale)))
        cl = loss(m, cand, path, army, breaks)
        if cl < bl: best, bl = cand, cl
        if it % 40 == 39: scale *= 0.6
    return best, l0, bl, len(army), len(breaks)


def save(params, stage_key=None, outcome=None):
    """Blend into knowledge.json (running average in log space, so one odd try doesn't erase what earlier ones taught)."""
    k = load_knowledge(); r = k.get("runs", 0); w = 1 / (r + 1)
    for f in FIT:
        old = k["params"].get(f, sim.PARAMS[f]); k["params"][f] = float(np.exp((1 - w) * np.log(old) + w * np.log(params[f])))
    k["runs"] = r + 1
    if stage_key: k["stages"].setdefault(stage_key, []).append(outcome or {})
    json.dump(k, open(KNOWLEDGE, "w"), indent=1); return k


if __name__ == "__main__":
    m = json.load(open(sys.argv[1])); p, l0, l1, na, nb = fit(m, sys.argv[2])
    print(f"loss {l0:.3f} -> {l1:.3f} ({na} army samples, {nb} barrel breaks)")
    print({f: round(p[f], 3) for f in FIT})
    if "--save" in sys.argv: print(save(p))
