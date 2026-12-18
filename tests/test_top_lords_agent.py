"""Offline tests for the Top Lords self-planning agent (no emulator, no video)."""
import os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "game_solutions", "top_lords", "agent"))
import perceive, scout, sim, plan, live  # noqa: E402


def _stage(objs, **p):
    return sim.Stage({"objects": objs, "wall": None}, dict(dict(dps_per=2.0, range_t=4.0), **p))


def test_planner_never_touches_big_red_gate():
    # a -80 gate fills the left half, a barrel that pays 3 soldiers is on the right
    st = _stage([dict(kind="red", x=-0.25, w=0.5, arrive=4.0, value=-80), dict(kind="barrel", x=0.3, w=0.2, arrive=6.0, hp=5, reward="units")])
    path, s = plan.plan(st, x0=-0.3, n0=5)
    fs, trace = sim.run(st, path, x0=-0.3, n0=5)
    assert not any(e[1] == "red" for e in fs.log) and any(e[1] == "broke" for e in fs.log)
    assert fs.n >= 8


def test_small_red_gate_is_fine_when_it_pays():
    # -3 gate in front of a barrel lane worth more: walking through it is allowed (Brian: -5 or better is ok)
    st = _stage([dict(kind="red", x=0.0, w=0.9, arrive=3.0, value=-3), dict(kind="blue", x=0.0, w=0.9, arrive=5.0, value=10)])
    path, s = plan.plan(st, n0=6)
    assert s.pen == 0 and s.n > 6


def test_unread_red_gate_counts_as_deadly():
    st = _stage([dict(kind="red", x=0.0, w=0.3, arrive=3.0, value=None)])
    s, _ = sim.run(st, [(0.0, 0.0)], n0=10)
    assert s.pen > 100 and s.n == 0


def test_fire_thrower_gets_killed_first_when_it_matters():
    # fire enemy on the left burns the army from range; a weak barrel on the right is worth less than the soldiers lost
    st = _stage([dict(kind="enemy", x=-0.3, w=0.15, arrive=7.0, n=2, fire=True), dict(kind="barrel", x=0.3, w=0.15, arrive=7.0, hp=4)],
                fire_dps=1.0, fire_range_t=5.0, enemy_hp=2.0, range_t=6.5)
    path, s = plan.plan(st, n0=4)
    fs, _ = sim.run(st, path, n0=4)
    assert fs.hp[0] <= 0  # the fire thrower died


def test_speed_fit_and_arrival_time():
    fit = (0.02, 0.12)  # dy/dt = 0.02 + 0.12 y
    frames = []
    y = 0.2
    for k in range(40):
        t = k * 0.1; frames.append((t, [dict(kind="barrel", x=0.1, y=y, w=0.2)])); y += (fit[0] + fit[1] * y) * 0.1
    c0, c1 = scout.speed_fit(frames)
    assert abs(c0 - 0.02) < 0.01 and abs(c1 - 0.12) < 0.02
    t_hit = scout.time_to_line(0.2, fit)
    ys = [0.2]; t = 0.0
    while ys[-1] < perceive.TROOP_Y: ys.append(ys[-1] + (fit[0] + fit[1] * ys[-1]) * 0.001); t += 0.001
    assert abs(t_hit - t) < 0.05


def test_cluster_merges_one_object_seen_many_times():
    s = [dict(kind="barrel", x=0.1 + 0.01 * (k % 2), y=0.3, w=0.2, t=k * 0.25, arrive=5.0 + 0.05 * (k % 3), hp=50 - k, reward=None) for k in range(8)]
    s += [dict(kind="red", x=-0.3, y=0.3, w=0.2, t=1.0, arrive=6.0, value=-20), dict(kind="red", x=-0.3, y=0.4, w=0.2, t=1.5, arrive=6.1, value=-18)]
    objs = [o for o in (scout.summarize(c) for c in scout.cluster(s)) if o]
    assert len(objs) == 2
    b = next(o for o in objs if o["kind"] == "barrel"); r = next(o for o in objs if o["kind"] == "red")
    assert b["hp"] >= 45 and r["value"] <= -18


def _frame_with_red_gate(x0, x1, y0, y1):
    f = np.full((1280, 800, 3), (220, 220, 225), np.uint8)  # snow
    f[:, 140:620] = (90, 70, 60)  # road (dark blue-grey)
    f[y0:y1, x0:x1] = (40, 40, 220)  # red gate (BGR)
    cv2.putText(f, "-80", (x0 + 10, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4)
    return f


def test_sign_detection_on_synthetic_frame():
    f = _frame_with_red_gate(300, 460, 700, 770)
    s = [o for o in perceive.signs(f, ocr=False) if o["kind"] == "red"]
    assert len(s) == 1 and abs(s[0]["x"] - ((380 / 800) - 0.475) / 0.6) < 0.05 and abs(s[0]["y"] - 770 / 1280) < 0.01


def test_red_guard_steers_out_of_the_way():
    f = _frame_with_red_gate(300, 460, 700, 770)
    troop_x = 0.47; hw = 0.05; div = 0.475
    tgt, note = live.guard(f, 0.0, troop_x, hw, div, (-0.25, 0.25))
    assert "guard(red" in note
    l, r = 300 / 800 - div, 460 / 800 - div
    assert tgt <= l - hw or tgt >= r + hw  # whole army clear of the gate
    tgt2, note2 = live.guard(f, 0.2, 0.7, hw, div, (-0.25, 0.25))  # army far to the right: no change
    assert note2 == "" and tgt2 == 0.2


def test_moves_keys_follow_plan():
    keys = plan.to_keys([(0.0, 0.0), (2.0, 0.3), (5.0, -0.3)], vmax=2.0, t_end=8.0)
    kt, kx = np.array(keys).T
    assert all(np.diff(kt) > 0)
    assert abs(np.interp(4.0, kt, kx) - 0.3 * 0.59 / 0.72) < 1e-3 and abs(kx[-1] + 0.3 * 0.59 / 0.72) < 1e-3


def test_poison_rider_lane_is_avoided():
    f = np.full((1280, 800, 3), (220, 220, 225), np.uint8); f[:, 140:620] = (90, 70, 60)
    f[560:572, 200:360] = (40, 40, 230)  # boss health bar: long thin red
    f[580:780, 220:340] = (120, 200, 235)  # pale-gold armour under it (BGR)
    b = perceive.bosses(f)
    assert len(b) == 1 and b[0]["rider"] and b[0]["x0"] < 280 / 800 < b[0]["x1"]
    tgt, note = live.guard(f, 0.0, 0.35, 0.06, 0.475, (-0.3, 0.3), army_top=0.66)  # army right under the rider
    assert "rider" in note and (tgt + 0.475 - 0.06 >= b[0]["x1"] or tgt + 0.475 + 0.06 <= b[0]["x0"])
    f[800:900, 400:500] = (60, 220, 60)  # green poison pool on the right too
    assert any(z[2] == "poison" for z in live.boss_threats(f, 0.66))


def test_spikes_hurt_only_when_moving_on_them():
    st = _stage([dict(kind="spike", x=-0.3, w=0.3, arrive=2.0), dict(kind="spike", x=-0.3, w=0.3, arrive=2.8)])
    still, _ = sim.run(st, [(0.0, -0.3)], n0=20)
    moving, _ = sim.run(st, [(0.0, -0.3), (2.2, -0.15), (2.4, -0.3), (2.6, -0.15), (2.9, -0.3)], n0=20)
    assert still.n > 15 and moving.n < still.n - 5  # standing where the guide stands is fine; shuffling on them kills
    path, s = plan.plan(st, x0=-0.3, n0=20)
    assert s.n > 15


def _spike_frame():
    f = np.full((1280, 800, 3), (220, 220, 225), np.uint8); f[:, 140:620] = (90, 70, 60)
    f[820:960, 140:320] = (55, 70, 88)  # dark brown spike tiles on the left edge (BGR)
    f[830:950, 150:320:30] = (110, 105, 100); f[830:950:12, 150:320] = (110, 105, 100)  # grey steel cones
    return f


def test_spike_guard_holds_still_on_spikes_and_never_enters_sideways():
    f = _spike_frame(); div = 0.475
    tgt, note = live.guard(f, 0.1, 0.25, 0.06, div, (-0.3, 0.3), army_top=0.66)  # army on the field, plan wants to go right
    assert note == "spike-hold " and abs(tgt - (0.25 - div)) < 1e-6
    tgt, note = live.guard(f, 0.25 - div, 0.6, 0.06, div, (-0.3, 0.3), army_top=0.66)  # army beside it, plan wants onto it
    assert "spike" in note and tgt + div - 0.06 >= 320 / 800


def test_spike_freeze_with_precomputed_threats():
    f = _spike_frame(); div = 0.475; th = live.threats(f, 0.66, True, 0.25, 0.06)
    assert any(z[2] == "onspike" for z in th)
    tgt, note = live.guard(f, 0.1, 0.25, 0.06, div, (-0.3, 0.3), army_top=0.66, th=th)
    assert note == "spike-hold " and abs(tgt - (0.25 - div)) < 1e-6
