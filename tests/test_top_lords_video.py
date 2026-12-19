"""Offline check for game_solutions/top_lords/video_to_timeline.py."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game_solutions.top_lords.video_to_timeline import to_path, troop_x


def test_troop_x_and_path():
    frame = np.zeros((200, 100, 3), np.uint8)
    frame[130:134, 70:80] = (0, 255, 0)  # green health bar, BGR
    frame[140:144, 10:20] = (0, 0, 255)    # red enemy bar is ignored
    assert abs(troop_x(frame) - 0.745) < 0.01
    samples = [[0.0, 0.5], [0.1, 0.5], [0.2, 0.9], [0.3, 0.5], [0.4, 0.75], [0.5, 0.75], [0.6, 0.75]]
    assert to_path(samples, 800, 850) == [[0.0, 400, 850], [0.3, 600, 850], [0.6, 600, 850]]  # 0.2 spike removed
