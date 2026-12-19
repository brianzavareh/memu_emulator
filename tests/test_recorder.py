import importlib.util, shutil, sys, time
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "game_solutions" / "top_lords" / "guide"))
from recorder import Recorder, first_after  # noqa: E402


def test_first_after_finds_the_card_end(tmp_path):
    p = str(tmp_path / "c.mp4"); w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 128))
    for i in range(30): w.write(np.full((128, 80, 3), 200 if 5 <= i < 15 else 30, np.uint8))  # card shown 0.5-1.5 s
    w.release()
    assert abs(first_after(p, lambda f: f.mean() > 100) - 1.5) < 0.05
    assert first_after(p, lambda f: False) is None


@pytest.mark.skipif(not shutil.which("ffmpeg") and not importlib.util.find_spec("imageio_ffmpeg"), reason="needs ffmpeg")
def test_recorder_keeps_real_time(tmp_path):
    latest = [None]; r = Recorder(str(tmp_path / "g.mp4"), latest).begin()
    for i in range(10):  # frames arrive slower than 30 fps: the video repeats them, its length stays the wall time
        latest[0] = np.full((1280, 800, 3), i * 20, np.uint8); time.sleep(0.1)
    n = r.end()
    v = cv2.VideoCapture(str(tmp_path / "g.mp4")); frames = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    assert abs(n - 30) <= 4 and frames == n and int(v.get(cv2.CAP_PROP_FRAME_WIDTH)) == 400
