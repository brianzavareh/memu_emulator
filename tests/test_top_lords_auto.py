import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "game_solutions", "top_lords", "guide"))
import auto


def test_title_matches():
    assert auto.title_matches("Top Lords Breakout Hard Stage 46 | Walkthrough", 46, "hard")
    assert not auto.title_matches("Top Lords Breakout Hard Stage 46 | Walkthrough", 4, "hard")
    assert not auto.title_matches("Top Lords Breakout Nightmare Stage 46", 46, "hard")
    assert not auto.title_matches("Top Lords Breakout: Prologue Chapter 6 stages 41-48", 46, "hard")


def test_pick_guide_most_survivors_then_newest():
    c = [{"id": "a", "survivors": 5.0, "date": "20261101"}, {"id": "b", "survivors": 5.2, "date": "20261202"},
         {"id": "c", "survivors": 3.0, "date": "20261210"}]
    assert auto.pick_guide(c)["id"] == "b"


def _screen(button_bgr, try_again=False):
    f = np.full((1280, 800, 3), 40, np.uint8)
    f[1082:1113, 320:480] = button_bgr
    if try_again: f[1075:1120, 216:320] = (134, 190, 211)
    return f


def test_is_victory(tmp_path):
    v = str(tmp_path / "v.jpg"); d = str(tmp_path / "d.jpg")
    cv2.imwrite(v, _screen((200, 190, 60))); cv2.imwrite(d, _screen((200, 190, 60), try_again=True))
    assert auto.is_victory(v) and not auto.is_victory(d)


def test_hud_red():
    f = np.full((1280, 800, 3), 90, np.uint8); assert auto.hud_red(f) < 0.01
    f[40:110, 330:500] = (40, 40, 230); assert auto.hud_red(f) > 0.01


DATA = os.path.join(os.path.dirname(__file__), "data")


def test_middle_wall_detected_only_on_wall_stages():
    import road
    wall = cv2.imread(os.path.join(DATA, "top_lords_wall_36.jpg")); nowall = cv2.imread(os.path.join(DATA, "top_lords_nowall_46.jpg"))
    assert 0.55 < road.wall_x(wall) < 0.7
    assert np.isnan(road.wall_x(nowall))
    assert abs(road.road_center(nowall) - 0.5) < 0.03


def test_orange_nodes_on_chapter_map():
    import stage_map
    f = cv2.imread(os.path.join(DATA, "top_lords_map_ch6.jpg"))  # chapter 6: 47 and 48 unfinished (orange), 41-46 won (blue)
    nodes = stage_map.orange_nodes(f)
    assert len(nodes) == 2
    assert any(abs(x - .33) < .03 and abs(y - .24) < .03 for x, y in nodes)  # 48
    assert any(abs(x - .77) < .03 and abs(y - .26) < .03 for x, y in nodes)  # 47


def test_read_title():
    import pytest, shutil
    if not (shutil.which("tesseract") or os.path.isfile(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
            or os.path.isfile(os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"))):
        pytest.skip("no tesseract")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import importlib, types
    sys.modules.setdefault("pin", types.ModuleType("pin"))  # campaign imports pin (MEmu-only setup)
    campaign = importlib.import_module("campaign")
    assert campaign.read_title(cv2.imread(os.path.join(DATA, "top_lords_nowall_46.jpg"))) == ("hard", 46)
    assert campaign.read_title(cv2.imread(os.path.join(DATA, "top_lords_wall_36.jpg"))) == ("hard", 36)
    assert campaign.result_shown(cv2.imread(os.path.join(DATA, "top_lords_map_ch6.jpg"))) is False


def test_l47_ranking_prefers_most_survivors():
    import json
    cands = json.load(open(os.path.join(DATA, "top_lords_guides_47.json")))  # cached search + survivor counts
    assert all(auto.title_matches(c["title"], 47, "hard") for c in cands)
    assert not auto.title_matches("Trial of Nightmare Stage 13 | Watcher of Realms", 13, "nightmare")
    assert auto.pick_guide(cands)["id"] == "0zR04fctXQs"


def test_labels_read_gate_and_barrel():
    import shutil, cv2, numpy as np
    if not (shutil.which("tesseract") or os.path.exists(os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")) or os.path.exists(r"C:\Program Files\Tesseract-OCR\tesseract.exe")):
        import pytest; pytest.skip("no tesseract")
    import labels
    f = np.full((1280, 800, 3), (110, 95, 90), np.uint8)  # grey road
    cv2.rectangle(f, (180, 400), (330, 470), (40, 40, 210), -1)  # red sign
    for (x, y), s in (((200, 455), "20"), ((470, 700), "5")):
        cv2.putText(f, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 9); cv2.putText(f, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
    got = {(v, k) for _, _, v, k in labels.labels(f)}
    assert (20, "red") in got and (5, "barrel") in got
    live = labels.labels(f); g = [(x, y, 3 if v == 5 else v, k) for x, y, v, k in live]  # guide hit the barrel twice more
    assert any("guide 3 vs ours 5" in m for m in labels.compare(g, live))
    assert not labels.compare(live, g)  # ahead of the guide is not a mistake


def test_orange_nodes_nightmare_map():
    import cv2, stage_map
    n = stage_map.orange_nodes(cv2.imread(os.path.join(DATA, "top_lords_map_nightmare_ch1.jpg")))  # stages 7 and 2 unfinished
    assert len(n) == 2 and abs(n[0][0] - 0.75) < 0.03 and abs(n[0][1] - 0.25) < 0.03 and abs(n[1][0] - 0.57) < 0.03 and abs(n[1][1] - 0.65) < 0.03


def test_battle_span_skips_earlier_result_screen():
    import numpy as np, auto
    run = np.r_[np.ones(5), np.zeros(8), np.ones(100), np.zeros(10), np.ones(50)].astype(bool); t = np.arange(len(run)) * 0.1
    t0, end = auto.battle_span(t, run)
    assert abs(t0 - 1.1) < 1e-6 and abs(end - 17.4) < 1e-6  # result screen 0-0.4 s skipped, a 1 s card gap kept inside


def test_wall_follows_camera_pan_and_ignores_white_prop():
    import numpy as np, auto
    from road import wall_x
    from vworld import divider_x
    f = np.full((640, 400, 3), 110, np.uint8); f[:, :40] = f[:, 360:] = 235  # grey road, snow both sides
    f[:, 236:252] = 235; f[300:322, 100:116] = 235  # one middle wall at 0.61, a small white prop at 0.27 in the upper band
    assert abs(wall_x(f) - 0.61) < 0.01 and abs(divider_x(f) - 0.61) < 0.02
    t = np.arange(0, 3, 0.1); true = np.where(t < 1, 0.49, np.minimum(0.68, 0.49 + (t - 1) * 0.3))  # N12: camera pans 0.49 -> 0.68
    wall = true.copy(); wall[12] = np.nan  # one hidden frame
    w = auto.wall_track(t, wall)
    assert np.abs(w - true).max() < 0.02  # the old mode filter froze 0.68 or 0.49 for half the battle


def test_half_at_extrapolates_per_side():
    import numpy as np
    from road import half_at
    f = np.full((640, 400, 3), 110, np.uint8)
    for y in range(640):  # straight road edges widening downwards, wall off-centre (N12 style), right edge off screen below
        l, w = int(80 - 0.1 * y), int(220 + 0.05 * y); f[y, :max(l, 0)] = 235; f[y, w:w + 14] = 235; f[y, min(int(330 + 0.1 * y), 400):] = 235
    h = half_at(f, 0.73); y = 0.73 * 640
    assert abs(h["L"] - (220 + 0.05 * y - 80 + 0.1 * y) / 400) < 0.02 and abs(h["R"] - (330 + 0.1 * y - 234 - 0.05 * y) / 400) < 0.02



def test_path_stats_counts_turns_not_noise():
    t = np.arange(0, 10, 0.05); x = np.where(t < 5, 0.3, 0.7) + 0.005 * np.sin(t * 40)  # one move + tracker jitter
    n, d = auto.path_stats(t, x, 10)
    assert n == 0 and abs(d - 0.4) < 0.05
    x2 = 0.5 + 0.1 * np.sign(np.sin(t * 2))  # back and forth: ~6 turns
    assert auto.path_stats(t, x2, 10)[0] >= 5


def test_spike_pads_pair_back_to_back():
    import cv2, spikes
    f = np.full((1280, 800, 3), (124, 94, 89), np.uint8)  # road
    for y in (500, 700): cv2.rectangle(f, (300, y), (500, y + 180), (77, 105, 125), -1)  # two tan pads, one column
    ps = spikes.pads(f); assert len(ps) == 2 and len(spikes.pairs(ps)) == 1
