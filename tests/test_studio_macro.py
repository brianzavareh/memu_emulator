"""Offline check of the macro runner with a fake BlueStacks controller."""
import json, os, sys, tempfile
import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from studio.macro_runner import MacroRunner, StopMacro
from test_studio_matcher import make_coin, paste


class FakeController:
    def __init__(self, screen):
        self.screen, self.calls = screen, []

    def take_screenshot_image(self, vm, refresh_display=True):
        return Image.fromarray(cv2.cvtColor(self.screen, cv2.COLOR_BGR2RGB))

    def tap(self, vm, x, y):
        self.calls.append(("tap", x, y))
        self.screen[y - 40:y + 40, x - 40:x + 40] = 60  # collecting a coin removes it

    def swipe(self, vm, x1, y1, x2, y2, d):
        self.calls.append(("swipe", x1, y1, x2, y2))


def test_loop_collects_all_coins_then_drags():
    screen = np.full((720, 1280, 3), 60, np.uint8)
    coin = make_coin()
    for x, y, s in [(100, 100, 1.0), (600, 300, 0.7), (1000, 500, 1.4)]:
        paste(screen, cv2.resize(coin, None, fx=s, fy=s), x, y)
    ctl = FakeController(screen)
    with tempfile.TemporaryDirectory() as game:
        os.makedirs(os.path.join(game, "templates"))
        cv2.imwrite(os.path.join(game, "templates", "coin.png"), coin)
        coin_t = {"kind": "template", "template": "coin"}
        macro = {"name": "farm", "steps": [
            {"id": "1", "type": "loop", "times": 10, "until": {"type": "not_seen", "targets": [coin_t]},
             "steps": [{"id": "2", "type": "tap", "target": coin_t, "delay_after": {"min": 0, "max": 0.01}}]},
            {"id": "3", "type": "drag", "from": {"kind": "point", "x": 10, "y": 10},
             "to": {"kind": "point", "x": 200, "y": 300}, "duration_ms": {"min": 500, "max": 900}},
            {"id": "4", "type": "tap", "target": coin_t, "on_fail": "stop"},
        ]}
        try:
            MacroRunner(ctl, 0, game, log=lambda m: None).run_macro(macro)
            raise AssertionError("expected stop")
        except StopMacro:
            pass
    taps = [c for c in ctl.calls if c[0] == "tap"]
    assert len(taps) == 3, ctl.calls
    assert ctl.calls[-1] == ("swipe", 10, 10, 200, 300), ctl.calls
    print("ok", ctl.calls)


if __name__ == "__main__":
    test_loop_collects_all_coins_then_drags()
