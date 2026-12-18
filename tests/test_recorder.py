import importlib.util, shutil, sys, time
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "game_solutions" / "top_lords" / "guide"))
from recorder import Recorder  # noqa: E402


@pytest.mark.skipif(not shutil.which("ffmpeg") and not importlib.util.find_spec("imageio_ffmpeg"), reason="needs ffmpeg")
def test_recorder_keeps_real_time(tmp_path):
    latest = [None]; r = Recorder(str(tmp_path / "g.mp4"), latest).begin()
    for i in range(10):  # frames arrive slower than 30 fps: the video repeats them, its length stays the wall time
        latest[0] = np.full((1280, 800, 3), i * 20, np.uint8); time.sleep(0.1)
    n = r.end()
    v = cv2.VideoCapture(str(tmp_path / "g.mp4")); frames = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    assert abs(n - 30) <= 4 and frames == n and int(v.get(cv2.CAP_PROP_FRAME_WIDTH)) == 400
