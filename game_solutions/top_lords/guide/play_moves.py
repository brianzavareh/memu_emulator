"""Play a hand-edited move list N times (no tuner): python -m game_solutions.top_lords.guide.play_moves <stage> <difficulty> <guide_dir> <moves.json> [tries] [shift t0:t1:dt ...]
shift t0:t1:dt delays every key in [t0, t1] by dt s (keys stay ordered: never leaves a spot earlier than the video when dt > 0);
x:t0:t1:dx moves their spots by dx (video units).
Prints survival time per try; stops on VICTORY (auto.play_stage saves the win)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto, moves


def shifted(plan, specs):
    keys = [list(k) for k in plan["keys"]]; kicks = []
    for s in specs:
        if s.startswith("b:"):  # b:t:dx shifts the finger dx (video units) from t on: cancels a measured slip of the troop
            kicks.append(list(map(float, s[2:].split(":")))); continue
        if s.startswith("k:"):  # k:t:x adds a key (spot x at time t)
            t, x = map(float, s[2:].split(":")); keys = sorted(keys + [[t, x]]); continue
        if s.startswith("x:"):  # x:t0:t1:dx moves the spots of keys in [t0, t1] by dx (video units)
            a, b, dx = map(float, s[2:].split(":")); keys = [[t, x + dx if a <= t <= b else x] for t, x in keys]; continue
        a, b, dt = map(float, s.split(":"))
        keys = [[t + dt if a <= t <= b else t, x] for t, x in keys]
    assert all(q[0] > p[0] for p, q in zip(keys, keys[1:])), "shift reorders keys"
    keys = [[round(t, 3), round(x, 4)] for t, x in keys]  # rounded: a float-noise step would split a hold
    return dict(plan, keys=keys, holds=moves.holds_of(keys), kicks=kicks)


def main():
    stage, d, gdir, mv = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    tries = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    auto.bot_lock()
    plan = shifted(json.load(open(mv)), sys.argv[6:])
    out = os.path.join(gdir, "moves.play.json"); json.dump(plan, open(out, "w"), indent=1)
    meta = json.load(open(os.path.join(gdir, "meta.json"))); meta["moves"] = out
    for _ in range(tries):
        os.environ["TRY0"] = str(int(os.environ.get("TRY0", "0")) + 1)
        k = auto.play_stage(stage, os.path.join(gdir, "plan_world.csv"), meta, 1, "tryagain", d)
        if k: print("VICTORY", flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
