"""Planner: beam search over lane choices with the simulator -> the path that ends with the biggest army.

Every `dt_dec` seconds the troop picks a target lane. A beam keeps the best `width` partial paths (at most `per_lane`
ending in the same lane, so it doesn't collapse into one route too early). Hard rules come from the simulator's penalty:
red gates worse than -5, live barrels and enemy contact cost far more than any gain.

    python -m game_solutions.top_lords.agent.plan <map.json> [out_moves.json]
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402

LANES = np.round(np.arange(-0.42, 0.4201, 0.07), 3)


def plan(st, t0=0.0, t_end=None, x0=0.0, n0=1.0, width=52, per_lane=None, dt_dec=0.3, dt=0.1, state=None, lanes=LANES):
    """-> (path [(t, x)], final state). state: continue from a live State (MPC)."""
    t_end = t_end or (float(st.t.max()) + 1.0 if len(st) else t0 + 5)
    per_lane = per_lane or max(1, width // len(lanes))  # every lane keeps candidates: a detour that pays off later survives
    root = state.copy() if state is not None else sim.State(st, x0, n0)
    if state is None: root.t = t0
    beam = [(root, [])]
    steps = max(1, int(round(dt_dec / dt)))
    while beam[0][0].t < t_end - 1e-6:
        cand = []
        for s, path in beam:
            for lx in lanes:
                if abs(lx - s.x) > st.p["vmax"] * dt_dec * 2.5: continue  # far lanes: reached via intermediate choices
                c = s.copy()
                for _ in range(steps): sim.step(st, c, lx, dt)
                c.pen += 0.01 * abs(lx - s.x)  # small cost per move: no pointless zig-zag
                cand.append((sim.score(c), c, path + [(round(s.t, 2), float(lx))]))
        cand.sort(key=lambda q: -q[0]); beam, per = [], {}
        for sc, c, path in cand:
            k = path[-1][1]
            if per.get(k, 0) >= per_lane: continue
            per[k] = per.get(k, 0) + 1; beam.append((c, path))
            if len(beam) >= width: break
    best = max(beam, key=lambda b: sim.score(b[0]))
    return simplify(best[1]), best[0]


def simplify(path):
    """Merge repeated targets: [(t, x)] where x changes."""
    out = []
    for t, x in path:
        if not out or abs(out[-1][1] - x) > 1e-6: out.append((t, x))
    return out


def to_keys(path, vmax, t_end, road_w=0.59, kx=0.72):
    """Lane targets -> move-player keys (t, x) in guide units (replay_held multiplies by KX and works in screen
    fractions relative to the divider): troop x = road_w * lane x. Moves at the troop's top speed."""
    keys, x = [], path[0][1] if path else 0.0
    keys.append((0.0, x))
    for (t, tx), nxt in zip(path, path[1:] + [(t_end, None)]):
        if abs(tx - x) < 1e-6: continue
        dur = abs(tx - x) / vmax; keys.append((t, x)); keys.append((min(t + dur, nxt[0]), tx)); x = tx
    keys.append((t_end, x)); keys = sorted(set((round(t, 3), round(v * road_w / kx, 4)) for t, v in keys))
    out = []
    for t, v in keys:
        if out and t <= out[-1][0]: continue
        out.append([t, v])
    return out


def moves_json(path, st, t_end, road_w=0.59):
    import perceive  # noqa: F401  (puts guide/ on sys.path)
    import moves as mv
    keys = to_keys(path, st.p["vmax"], t_end, road_w)
    ms = [{"t0": a[0], "t1": b[0], "x0": a[1], "x1": b[1], "v": round((b[1] - a[1]) / max(b[0] - a[0], 1e-3), 3)} for a, b in zip(keys, keys[1:]) if a[1] != b[1]]
    return {"keys": keys, "holds": mv.holds_of(keys), "moves": ms, "source": "agent planner"}


if __name__ == "__main__":
    m = json.load(open(sys.argv[1])); st = sim.Stage(m, m.get("params"))
    import time; t = time.time(); path, s = plan(st); print(f"planned in {time.time() - t:.1f}s, army {s.n:.0f}, heroes {s.heroes}, penalty {s.pen:.0f}")
    fs, _ = sim.run(st, path)
    for e in fs.log: print(e)
    print("path", path)
    if len(sys.argv) > 2: json.dump(moves_json(path, st, float(st.t.max()) + 1, m.get("road_w", 0.59)), open(sys.argv[2], "w"), indent=1)
