import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "game_solutions", "top_lords", "guide"))
import moves


def _path(t):
    """Hold 0 until 2.0, move to +0.2 by 2.5, hold until 5.0, move to -0.1 by 6.0 (bend at 5.5), hold."""
    return np.interp(t, [0, 2.0, 2.5, 5.0, 5.5, 6.0, 9], [0, 0, 0.2, 0.2, 0.0, -0.1, -0.1])


def test_extract_finds_exact_moves_in_noisy_track():
    rng = np.random.default_rng(1); t = np.arange(0, 9, 1 / 30)
    x = _path(t) + rng.normal(0, 0.003, len(t))
    x[100] = 0.4; x[200:203] = np.nan  # tracker jump to a barrel icon, lost frames
    p = moves.extract(t, x)
    assert len(p["moves"]) == 2
    a, b = p["moves"]
    assert abs(a["t0"] - 2.0) < 0.07 and abs(a["t1"] - 2.5) < 0.07 and abs(a["x1"] - 0.2) < 0.006
    assert abs(b["t0"] - 5.0) < 0.07 and abs(b["t1"] - 6.0) < 0.07 and abs(b["x1"] + 0.1) < 0.006
    kt, kx = np.array(p["keys"]).T
    assert np.abs(np.interp(t, kt, kx) - _path(t)).max() < 0.03  # replay path matches the guide, bend included
    h = moves.hold_at(p["holds"], 3.5); assert h and abs(h[2] - 0.2) < 0.006  # holds are flat (no copied jitter)
    assert moves.hold_at(p["holds"], 2.25) is None


def test_feasible_never_leaves_earlier():
    kt, kx = moves.feasible([0, 1.0, 1.1, 3], [0, 0, 0.3, 0.3], vmax=1.0)
    assert kt[1] == 1.0 and abs(kt[2] - 1.3) < 1e-9  # leaves on the video's time, arrives when top speed allows


def test_adjust_shifts_one_move_and_its_end_spot():
    t = np.arange(0, 9, 1 / 30); p = moves.extract(t, _path(t))
    q = moves.adjust(p, 0, dt=0.2, dx=0.03)
    a, b = q["moves"][0], p["moves"][0]
    assert abs(a["t0"] - b["t0"] - 0.2) < 1e-6 and abs(a["x1"] - b["x1"] - 0.03) < 1e-6
    assert abs(moves.hold_at(q["holds"], 3.5)[2] - (b["x1"] + 0.03)) < 1e-6  # the hold after it moved too
    assert q["moves"][1]["t0"] == p["moves"][1]["t0"]  # later moves keep their time
    assert moves.adjust(p, 0, dt=3.0) is None  # would run into the next move
    e = moves.adjust(p, 1, dt=-0.2)  # arrive earlier: the start (leaving the spot) stays
    assert e["moves"][1]["t0"] == p["moves"][1]["t0"] and abs(e["moves"][1]["t1"] - p["moves"][1]["t1"] + 0.2) < 1e-6
    assert moves.adjust(p, 1, dt=-0.9, vmax=1.0) is None  # faster than the troop can go


import tune


def test_frontier_first_army_or_position_miss():
    gt = np.arange(0, 20, 0.1); ga = np.where(gt < 5, 1.0, 3.0)  # guide breaks a +2 barrel at 5 s
    lt = np.arange(0, 20, 0.05); tg = np.zeros_like(lt)
    la = np.where(lt < 5.2, 1.0, np.where(lt < 9, 3.0, 1.0))  # we lose it again at 9 s
    assert abs(tune.frontier(lt, tg.copy(), tg, la, gt, ga)[0] - 9.0) < 0.06
    lx = np.where((lt > 3) & (lt < 4), 0.2, 0.0)  # troop 0.2 off its target 3-4 s
    f, why = tune.frontier(lt, lx, tg, la, gt, ga); assert abs(f - 3.0) < 0.06 and "off target" in why


def _log(path, lt, x, tgt, army):
    with open(path, "w") as f:
        for t, xx, g, a in zip(lt, x, tgt, army): f.write(f"{t:.2f},{xx + 0.5:.4f},0,{g:.4f},0.5,0,a,{a}\n")


def test_measure_reads_lateness_and_spot_from_the_run():
    t = np.arange(0, 9, 1 / 30); p = moves.extract(t, _path(t)); kt, kx = np.array(p["keys"]).T
    lt = np.arange(0, 9, 0.05); tgt = np.interp(lt, kt, kx)
    late = np.interp(lt - 0.2, kt, kx)  # executed 0.2 s late
    assert any(abs(dt + 0.2) < 1e-9 for dt, dx, r, *_ in tune.measure(p, p, 0, lt, late, tgt))
    off = tgt + np.where(lt > 2.6, 0.03, 0)  # stood 0.03 right of the spot after move 0
    assert any(abs(dx + 0.03) < 0.006 for dt, dx, r, *_ in tune.measure(p, p, 0, lt, off, tgt))
    assert tune.measure(p, p, 0, lt, tgt, tgt) == []  # executed like the video: no change
    t1 = p["moves"][1]["t0"]; early = np.where(lt < t1 - 0.3, tgt, np.interp(lt + 0.3, kt, kx))  # left move 0's spot 0.3 s early
    assert any(len(c) > 3 and c[3] == 1 and abs(c[0] - 0.3) <= 0.05 + 1e-9 for c in tune.measure(p, p, 0, lt, early, tgt))


def test_tune_fixes_first_mistake(tmp_path, monkeypatch):
    """Fake game: perfect execution, but the run keeps up with the guide only if move 1 starts 0.2 s later."""
    t = np.arange(0, 9, 1 / 30); p = moves.extract(t, _path(t)); mp = tmp_path / "m.json"
    import json; json.dump(p, open(mp, "w"))
    monkeypatch.setattr(tune, "guide_army", lambda v, m: (np.arange(0, 20, 0.1), np.ones(200)))
    monkeypatch.setattr(tune, "enemies", lambda src, t0=0.0: (np.zeros(0), np.zeros(0)))  # no HUD OCR offline
    want = p["moves"][1]["t0"] + 0.2

    def play(meta):
        q = json.load(open(meta["moves"])); ok = abs(q["moves"][1]["t0"] - want) < 1e-6
        kt, kx = np.array(q["keys"]).T; lt = np.arange(0, 12 if ok else 6, 0.05); x = np.interp(lt, kt, kx)
        _log(tmp_path / "log.csv", lt, x, x, np.where((lt < 5.5) | ok, 1.0, 0.3))
        return False, str(tmp_path / "log.csv")  # never a victory: tune must stop on its own
    tune.run(8, "nightmare", {"moves": str(mp), "t0": 0.0}, "v.mp4", play, tries=40)
    st = json.load(open(tmp_path / "m.tune_nightmare8.json"))
    assert st["log"] and st["log"][0][:2] == [1, 0.2]


def test_enemy_frontier_pins_missed_kills():
    gt = np.arange(0, 20, 0.5); ge = np.maximum(200 - 10 * gt, 0)
    lt = gt.copy(); le = ge.copy(); le[lt >= 6] += 15; le[3] = np.nan  # from 6 s we are 15 enemies behind
    assert tune.enemy_frontier(lt, le, gt, ge)[0] == 6.0
    assert tune.enemy_frontier(gt, ge, gt, ge) is None


def test_coach_pin_overrides_the_path_and_makes_a_hold():
    plan = {"keys": [[0, 0.0], [2.0, 0.0], [2.5, 0.2], [5.0, 0.2], [9, 0.2]], "holds": []}
    p = moves.apply_pins(plan, [{"t0": 3.0, "t1": 4.0, "x": -0.1}])
    kt, kx = np.array(p["keys"]).T
    assert abs(np.interp(3.0, kt, kx) + 0.1) < 1e-6 and abs(np.interp(4.0, kt, kx) + 0.1) < 1e-6
    assert abs(np.interp(2.5, kt, kx) - 0.2) < 1e-6 and abs(np.interp(4.5, kt, kx) - 0.2) < 1e-6  # leaves 0.2 s early, back 0.2 s after
    assert [3.0, 4.0, -0.1] in p["holds"] and all(b > a for a, b in zip(kt, kt[1:]))
    one = moves.apply_pins(plan, [{"t0": 7.0, "t1": 7.0, "x": 0.2}])  # a pin on the path changes nothing there
    assert abs(np.interp(7.0, *np.array(one["keys"]).T) - 0.2) < 1e-6


def test_coach_plan_is_brians_path_only():
    video = {"keys": [[0, 0], [5, 0.3]], "moves": [1], "spikeholds": [[13, 14, -0.3]], "spikefields": [[12, 15]], "waits": [[3, 1]],
             "boxdodge": [[6, 8]], "kicks": [[6.1, -0.14]]}
    keys = [[0, 0], [2, 0.3], [9, 0.3], [9.1, -0.3], [40, -0.3]]  # 9.0-9.1 s is far too fast: kept as is, only reported
    p = moves.coach_plan(video, keys)
    assert p["keys"] == [[float(t), float(x)] for t, x in keys] and p["holds"] == [[2, 9, 0.3], [9.1, 40, -0.3]]
    assert all(p[k] == [] for k in moves.RULES) and p["moves"] == [1]
    t = np.arange(0, 40, 0.05); kt, kx = np.array(p["keys"]).T  # what replay_held aims at, before and after any accepted line
    assert np.allclose(np.interp(t, kt, kx), np.interp(t, [k[0] for k in keys], [k[1] for k in keys]))
    assert [(a, b) for a, b, _ in moves.too_fast(keys, 1.5)] == [(9, 9.1)]


def test_coach_lead_and_fix_track_the_path():
    """An army that follows the finger 0.15 s late, 5 % short and 0.02 off: aiming ahead by the measured lag plus the slow
    fix keeps it on the path far better than aiming at the path itself, and never moves it while the path is still."""
    dt = 1 / 30; t = np.arange(0, 20, dt)
    path = lambda s: np.interp(s, [0, 2, 2.5, 8, 8.6, 14, 14.5, 20], [0, 0, 0.25, 0.25, -0.2, -0.2, 0.1, 0.1])
    def run(lead, fix):
        aims, army, bias = [], [], 0.0
        for i, ti in enumerate(t):
            aims.append(path(ti + lead) + bias)
            army.append(0.95 * np.interp(ti - 0.15, t[:i + 1], aims) + 0.02)
            if fix: bias = moves.coach_fix(bias, path(ti), (path(ti + 0.25) - path(ti - 0.25)) / 0.5, army[-1], dt)
        return np.array(army), np.array(aims)
    old, aim0 = run(0.0, False); new, _ = run(0.15, True)
    assert abs(moves.fit_lag(t, old, aim0) - 0.15) < 0.02
    e_old, e_new = np.abs(old - path(t)), np.abs(new - path(t))
    assert e_new.mean() < 0.4 * e_old.mean() and e_new.max() < 0.6 * e_old.max()
    assert np.all(e_new[(t > 6) & (t < 8)] < 0.015)  # settled on a still stretch


def _drag_sim(lag, new, dt=1 / 30):
    """Relative-drag game: the army moves by the finger's movement `lag` s later, stops at the road edges (that finger
    travel is lost). Brian's path goes past the left edge at 11-13.5 s, as on N13."""
    t = np.arange(0, 20, dt)
    path = lambda s: np.interp(s, [0, 2, 2.5, 10, 11, 13.5, 14.5, 20], [0, 0, 0.2, 0.2, -0.27, -0.27, 0.05, 0.05])
    edge = lambda s: -0.2 if 10.5 < s < 14 else -0.25
    F, army, W0, bias, hist = [], [0.0], 0.0, 0.0, []
    for i, ti in enumerate(t):
        aim = max(path(ti + (lag if new else 0)), -0.241)
        F.append(aim - W0 + bias)  # the finger, world units
        j = int(round(lag / dt)); d = F[i - j] - F[i - j - 1] if i - j - 1 >= 0 else 0.0
        army.append(max(edge(ti), min(0.25, army[-1] + d))); w = army[-1]
        if new:
            bias = moves.coach_fix(bias, max(path(ti), -0.241), (path(ti + 0.25) - path(ti - 0.25)) / 0.5, w, dt)
            hist = [h for h in hist if h[0] > ti - 0.6] + [(ti, w, F[-1] + W0 - bias)]
            if moves.stuck(hist): W0 = w - F[-1] + bias; hist = []
    return t, np.array(army[1:]), path


def test_road_edge_does_not_shift_the_rest_of_the_path():
    for new in (False, True):
        t, a1, path = _drag_sim(0.12, new); _, a2, _ = _drag_sim(0.20, new)
        after = (t > 16) & (t < 20)
        err = np.abs(a1[after] - path(t[after])).max(); spread = np.abs(a1 - a2)[after].max()
        if new: assert err < 0.02 and spread < 0.02, (err, spread)
        else: assert err > 0.03  # without the re-anchor the lost drag shifts everything after the edge


def test_pick_troop_ignores_specks_and_finds_the_army_again():
    # N13 17:49: a 2-px arrow next to the army's old spot, the army already moved 0.3 left
    assert moves.pick_troop([0.76, 0.45], [2, 880], 0.745, 930) == 1
    assert moves.pick_troop([0.70, 0.45], [120, 880], 0.745, 930) == 0  # a real blob near: the nearest still wins
    assert moves.pick_troop([0.40], [100], 0.745, 930) is None  # far and small (a barrel icon): not the army
    assert moves.pick_troop([0.76], [2], 0.745, 930) is None


def test_no_re_anchor_while_the_army_stands_on_the_path():
    hist = [(t, 0.2 + 0.001 * (t % 0.1), 0.21) for t in np.arange(0, 1, 0.06)]  # still, 0.01 from where the finger means
    assert not moves.stuck(hist)
    hist = [(t, 0.2, 0.2 if t < 0.8 else 0.3) for t in np.arange(0, 1, 0.06)]  # a move just started: the army lags
    assert not moves.stuck(hist)
