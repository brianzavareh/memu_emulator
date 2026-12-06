"""Offline check for raw screencap decoding (no emulator needed)."""

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from android_controller.adb_manager import decode_raw_screencap


def test_decode_raw_screencap():
    pixels = bytes([10, 20, 30, 255, 40, 50, 60, 255])  # 2x1 RGBA
    for header in (struct.pack("<III", 2, 1, 1), struct.pack("<IIII", 2, 1, 1, 0)):
        img = decode_raw_screencap(header + pixels)
        assert img.size == (2, 1) and img.mode == "RGBA"
        assert img.getpixel((1, 0)) == (40, 50, 60, 255)
    # BGRA (format 5) is swapped to RGBA
    assert decode_raw_screencap(struct.pack("<III", 2, 1, 5) + pixels).getpixel((0, 0)) == (30, 20, 10, 255)


if __name__ == "__main__":
    test_decode_raw_screencap()
    print("ok")
