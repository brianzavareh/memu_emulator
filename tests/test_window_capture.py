"""Window capture must fail soft so screenshots fall back to ADB."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from android_controller.window_capture import capture_window


def test_missing_window_returns_none():
    assert capture_window("no such BlueStacks window 12345", (1920, 1080)) is None
