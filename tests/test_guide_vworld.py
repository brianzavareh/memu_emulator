import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "game_solutions", "top_lords", "guide"))
from vworld import divider_x


def test_divider_found_at_strip_centre():
    f = np.full((1000, 600, 3), (110, 95, 90), np.uint8)  # grey road (BGR)
    f[:, 390:420] = (250, 250, 250)  # white centre strip, x 0.65..0.70
    assert abs(divider_x(f) - 0.675) < 0.01


def test_no_divider_on_plain_road():
    f = np.full((1000, 600, 3), (110, 95, 90), np.uint8)
    assert np.isnan(divider_x(f))
