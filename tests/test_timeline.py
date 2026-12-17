"""Offline checks for studio/timeline.py (timed level macros)."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from studio import timeline

LP = """add device 1: /dev/input/event4
  name:     "MEmu virtual touch"
  events:
    ABS (0003): ABS_MT_POSITION_X     : value 0, min 0, max 799, fuzz 0, flat 0, resolution 0
                ABS_MT_POSITION_Y     : value 0, min 0, max 1279, fuzz 0, flat 0, resolution 0
add device 2: /dev/input/event1
  name:     "keys"
"""
D = "/dev/input/event4: "


def ev(t, *lines):
    return [(t, D + l) for l in lines]


def test_parse_ranges_and_gestures():
    r = timeline.parse_abs_ranges(LP)
    assert r == {"/dev/input/event4": {"ABS_MT_POSITION_X": 799, "ABS_MT_POSITION_Y": 1279}}
    events = (ev(1.0, "EV_ABS ABS_MT_TRACKING_ID 00000001", "EV_ABS ABS_MT_POSITION_X 00000064",
                 "EV_ABS ABS_MT_POSITION_Y 000000c8", "EV_SYN SYN_REPORT 00000000")
              + ev(1.1, "EV_ABS ABS_MT_TRACKING_ID ffffffff", "EV_SYN SYN_REPORT 00000000")
              + ev(2.0, "EV_KEY BTN_TOUCH DOWN", "EV_ABS ABS_MT_POSITION_X 00000064",
                   "EV_ABS ABS_MT_POSITION_Y 00000400", "EV_SYN SYN_REPORT 00000000")
              + ev(2.2, "EV_ABS ABS_MT_POSITION_X 0000012c", "EV_ABS ABS_MT_POSITION_Y 00000190",
                   "EV_SYN SYN_REPORT 00000000")
              + ev(2.4, "EV_KEY BTN_TOUCH UP", "EV_SYN SYN_REPORT 00000000")
              + [(3.0, "/dev/input/event1: EV_KEY KEY_BACK DOWN")])
    g = timeline.gestures(events, r, (800, 1280))
    assert g[0] == {"t": 1.0, "tap": [100, 200]}
    assert g[1]["t"] == 2.0 and g[1]["drag"] == [[100, 1025], [300, 400]] and g[1]["ms"] == 400
    assert len(g) == 2


class FakeController:
    def __init__(self):
        self.calls = []

    def tap(self, vm, x, y):
        self.calls.append(("tap", time.perf_counter(), x, y))

    def swipe(self, vm, x1, y1, x2, y2, duration_ms):
        self.calls.append(("swipe", time.perf_counter(), x1, y1, x2, y2, duration_ms))


def test_play_fires_at_recorded_times(tmp_path, monkeypatch):
    monkeypatch.setattr(timeline, "GAMES", tmp_path)
    (tmp_path / "g" / "timelines").mkdir(parents=True)
    (tmp_path / "g" / "timelines" / "lvl.json").write_text(json.dumps({
        "start": {"template": "s.png"}, "jitter": {"min": 0, "max": 0.01}, "offset": 2,
        "actions": [{"t": 0.2, "drag": [[10, 20], [30, 40]], "ms": 50}, {"t": 0.05, "tap": [5, 5]}]}))
    c = FakeController()
    tl = timeline.Timeline(c, 0, "g", "lvl")
    t0 = time.perf_counter()
    monkeypatch.setattr(tl, "wait_start", lambda start: t0)
    tl.play()
    (k1, t1, *p1), (k2, t2, *p2) = c.calls
    assert k1 == "tap" and 0.05 <= t1 - t0 < 0.12 and all(3 <= v <= 7 for v in p1)
    assert k2 == "swipe" and 0.2 <= t2 - t0 < 0.27 and abs(p2[0] - 10) <= 2 and p2[4] == 50


def test_input_event_bytes():
    raw = timeline._ev(3, 0x39, -1, 8).encode().decode("unicode_escape").encode("latin1")
    assert raw == b"\0" * 8 + b"\x03\x00\x39\x00\xff\xff\xff\xff"


def test_play_path_holds_finger(tmp_path, monkeypatch):
    monkeypatch.setattr(timeline, "GAMES", tmp_path)
    (tmp_path / "g" / "timelines").mkdir(parents=True)
    (tmp_path / "g" / "timelines" / "p.json").write_text(json.dumps({
        "start": {"template": "s.png"}, "jitter": 0, "offset": 0,
        "actions": [{"t": 0.02, "path": [[0, 400, 850], [0.05, 500, 850], [0.1, 300, 850]]}]}))
    log = []

    class FakeTouch:
        def __init__(self, *a):
            pass

        def down(self, x, y, s): log.append(("down", time.perf_counter(), x))
        def move(self, x, y, s): log.append(("move", time.perf_counter(), x))
        def up(self): log.append(("up", time.perf_counter(), None))
        def close(self): log.append(("close", 0, None))

    c = FakeController()
    c.adb_manager = type("A", (), {"adb_path": "adb", "get_adb_port": lambda s, v: 1,
                                   "get_screen_size": lambda s, v: (800, 1280)})()
    monkeypatch.setattr(timeline, "TouchStream", FakeTouch)
    tl = timeline.Timeline(c, 0, "g", "p")
    t0 = time.perf_counter()
    monkeypatch.setattr(tl, "wait_start", lambda start: t0)
    tl.play()
    assert [k for k, *_ in log] == ["down", "move", "move", "up", "close"]
    assert abs(log[2][2] - 300) <= 1 and 0.12 <= log[2][1] - t0 < 0.18


def test_wait_start_on_colour_sets_touch_line(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setattr(timeline, "GAMES", tmp_path)
    blank = np.zeros((1280, 800, 3), np.uint8)
    battle = blank.copy()
    battle[840:846, 300:500] = (0, 255, 0)  # green bars on the troop line
    menu = blank.copy()
    menu[1150:1200, 0:800] = (0, 255, 0)  # green button outside the band: ignored
    frames = [menu, battle]
    tl = timeline.Timeline(FakeController(), 0, "g", "x")
    monkeypatch.setattr(tl, "_screen", lambda: frames.pop(0))
    tl.wait_start({"hsv": [[40, 140, 140], [80, 255, 255]], "band": [0.5, 0.8], "y_offset": 25}, timeout=5)
    assert not frames and tl.start_y == 843 + 25
