"""Play a Breakout stage with no guide video: scout -> map -> plan -> play -> learn, until VICTORY.

    python -m game_solutions.top_lords.agent.run <stage> [--difficulty nightmare] [--tries 20] [--start x,y]

Start on the stage's result screen (Try Again) or pass --start (the stage node on the chapter map), as for guide/auto.py.
Each try: the planner's path for the known map is played by the move player with live re-planning (AGENT mode) and the
red-gate guard; afterwards the try's frames are folded into maps/<stage>_<difficulty>.json and the simulator numbers
are refitted (knowledge.json, shared by all stages). Progress per try: survived seconds, predicted vs real army.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "guide"))
import scout, sim, plan as PL, learn  # noqa: E402

MAPS = os.path.join(HERE, "maps")


def survived(run_dir):
    """Last battle second in the try's log."""
    try: return float(open(os.path.join(run_dir, "log.csv")).read().strip().splitlines()[-1].split(",")[0])
    except Exception: return 0.0


def prepare(stage, d, map_path, params, t_len):
    """Offline plan for the known map -> moves.json + a dummy guide csv for the player. Returns meta for auto.play_stage."""
    m = json.load(open(map_path)) if os.path.exists(map_path) else {"objects": [], "wall": None, "road_w": 0.59}
    st = sim.Stage(m, params); path, end = PL.plan(st, t_end=max(t_len, float(st.t.max()) + 1 if len(st) else 0)) if len(st) else ([(0.0, 0.0)], None)
    mv = PL.moves_json(path, st, t_len, m.get("road_w", 0.59)); work = os.path.join(MAPS, f"{stage}_{d}")
    os.makedirs(work, exist_ok=True); mp = os.path.join(work, "moves.json"); json.dump(mv, open(mp, "w"), indent=1)
    csv = os.path.join(work, "plan_world.csv")  # replay_held still loads a guide track: t, troop x, divider x
    np.savetxt(csv, [(k[0], k[1] + 0.5, 0.5) for k in mv["keys"]], delimiter=",", fmt="%.3f", header="t,gx,div")
    meta = {"t0": 0.0, "battle_len": t_len, "roadc": m.get("wall") is None, "roadw": m.get("road_w", 0.59) / 0.72, "moves": mp, "guide": "agent"}
    return meta, csv, (end.n if end is not None else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage", type=int); ap.add_argument("--difficulty", default="nightmare")
    ap.add_argument("--tries", type=int, default=20); ap.add_argument("--start", default="tryagain"); ap.add_argument("--len", type=float, default=62.0)
    a = ap.parse_args(); d = a.difficulty
    import auto
    auto.bot_lock(); os.makedirs(MAPS, exist_ok=True)
    map_path = os.path.join(MAPS, f"{a.stage}_{d}.json"); start = a.start
    for k in range(1, a.tries + 1):
        params = learn.load_knowledge()["params"]
        meta, csv, pred = prepare(a.stage, d, map_path, params, a.len)
        m = json.load(open(map_path)) if os.path.exists(map_path) else {}
        os.environ.update(AGENT=map_path, AGENT_PARAMS=json.dumps(params), AGENT_ROADW=str(m.get("road_w", 0.59)), REDGUARD="1")
        os.environ["TRY0"] = str(int(os.environ.get("TRY0", "0")) + 1)
        won = auto.play_stage(a.stage, csv, meta, 1, start, d); start = "tryagain"
        run_dir = os.path.join(auto.ROOT, "screens", f"lvl36_run{a.stage}{1 + int(os.environ['TRY0']):03d}")  # play_stage's folder name
        t = survived(run_dir)
        new = scout.scan(run_dir); merged = scout.merge(json.load(open(map_path)) if os.path.exists(map_path) else None, new)
        json.dump(merged, open(map_path, "w"), indent=1)
        p, l0, l1, na, nb = learn.fit(merged, run_dir, road_w=merged.get("road_w", 0.59)); learn.save(p, f"{a.stage}_{d}", {"try": k, "survived": t, "won": bool(won)})
        print(f"agent try {k}: {'VICTORY' if won else 'defeat'} at {t:.1f}s, map {len(merged['objects'])} objects, "
              f"planned army {pred if pred is None else round(pred)}, model error {l0:.2f}->{l1:.2f}", flush=True)
        if won: return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
