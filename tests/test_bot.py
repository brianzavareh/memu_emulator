"""Offline self-check for android_controller.bot (no emulator needed). Run: python tests/test_bot.py"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from android_controller.bot import Bot


class FakeController:
    """Serves a scripted list of screens; records taps."""

    def __init__(self, screens):
        self.screens, self.taps, self.i = screens, [], 0

    def take_screenshot_image(self, vm_index, refresh_display=True):
        s = self.screens[min(self.i, len(self.screens) - 1)]
        self.i += 1
        return s

    def tap(self, vm_index, x, y):
        self.taps.append((x, y))
        return True


def screen_with(patch=None, at=(0, 0)):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)
    if patch is not None:
        img[at[1]:at[1] + patch.shape[0], at[0]:at[0] + patch.shape[1]] = patch
    return Image.fromarray(img)


def main():
    tmp = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(1)
    btn = rng.integers(0, 255, (20, 30, 3), dtype=np.uint8)
    end = rng.integers(0, 255, (20, 30, 3), dtype=np.uint8)
    Image.fromarray(btn).save(tmp / "btn.png")
    Image.fromarray(end).save(tmp / "end.png")
    blank, with_btn, with_end = screen_with(), screen_with(btn, (100, 50)), screen_with(end, (10, 10))

    def bot_for(screens):
        return Bot(FakeController(screens), templates_dir=tmp, delay=(0, 0), tap_jitter=0)

    b = bot_for([blank, blank, with_btn])
    assert b.wait_for("btn.png", timeout=5, interval=0) == ("btn.png", (115, 60))
    assert bot_for([blank]).wait_for(["btn.png", "end.png"], timeout=0.05, interval=0.01) is None

    b = bot_for([with_btn])
    assert b.tap_if_seen("btn.png") and b.controller.taps == [(115, 60)]
    assert not bot_for([blank]).tap_if_seen("btn.png")

    calls = []
    assert b.retry(lambda: calls.append(1) or len(calls) == 3, attempts=5) is True and len(calls) == 3
    assert b.retry(lambda: 1 / 0, attempts=2) is None

    # state loop: tap btn twice, then end screen stops it
    b = bot_for([with_btn, blank, with_btn, with_end, with_btn])
    handled = b.run({"end.png": Bot.STOP, "btn.png": Bot.TAP}, interval=0)
    assert handled == 3 and len(b.controller.taps) == 2, (handled, b.controller.taps)

    # idle timeout stops when nothing matches
    assert bot_for([blank]).run({"btn.png": Bot.TAP}, idle_timeout=0.05, interval=0.01) == 0

    # custom handler can stop
    b = bot_for([with_btn])
    assert b.run({"btn.png": lambda bot, pt: Bot.STOP}) == 1
    print("bot self-check OK")


if __name__ == "__main__":
    main()
