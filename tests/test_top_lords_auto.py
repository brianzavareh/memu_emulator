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
