"""
Draw one continuous finger stroke through a list of screen points (for path / line-drawing games).

`input swipe` only draws straight lines, so this writes raw touch events to BlueStacks' virtual
touchscreen with `sendevent` (the adb shell user is in the `input` group). Points are in screenshot
pixels; they are mapped to the touch device's axes using the current screen rotation.
"""
import re
from typing import List, Sequence, Tuple

_dev_cache = {}


def _touch_device(controller, vm_index: int) -> Tuple[str, int, int]:
    """(path, max_x, max_y) of the touchscreen: the input device with ABS_MT_POSITION_X/Y."""
    if vm_index not in _dev_cache:
        out = controller.execute_adb_command(vm_index, "getevent -p") or ""
        for block in out.split("add device")[1:]:
            path = re.search(r"(/dev/input/event\d+)", block)
            mx = re.search(r"0035\s*:.*?max (\d+)", block)
            my = re.search(r"0036\s*:.*?max (\d+)", block)
            if path and mx and my:
                _dev_cache[vm_index] = (path.group(1), int(mx.group(1)), int(my.group(1)))
                break
        else:
            raise RuntimeError("No multi-touch input device found on the emulator")
    return _dev_cache[vm_index]


def _screen(controller, vm_index: int) -> Tuple[int, int, int]:
    """(natural_width, natural_height, rotation 0-3) of the display."""
    out = controller.execute_adb_command(
        vm_index, "wm size; dumpsys input | grep -m1 SurfaceOrientation") or ""
    w, h = map(int, re.search(r"(\d+)x(\d+)", out).groups())
    rot = re.search(r"SurfaceOrientation:\s*(\d)", out)
    return w, h, int(rot.group(1)) if rot else 0


def draw_path(controller, vm_index: int, points: Sequence[Tuple[float, float]]) -> bool:
    """Touch down on points[0], move through every point in order, lift at the last one."""
    dev, mx, my = _touch_device(controller, vm_index)
    W, H, rot = _screen(controller, vm_index)  # natural (unrotated) size, e.g. 1920x1080 on BlueStacks
    moves: List[str] = []
    for x, y in points:
        # screen (rotated) -> natural panel coordinates, inverse of Android's TouchInputMapper rotation
        nx, ny = {0: (x, y), 1: (W - y, x), 2: (W - x, H - y), 3: (y, H - x)}[rot]
        moves.append(f"m '{_le(int(nx / W * mx))}' '{_le(int(ny / H * my))}'")
    # Raw `struct input_event`s (64-bit: 16 byte time, u16 type, u16 code, s32 value) written with printf:
    # A few ms per point where `sendevent` takes ~50 ms per event. printf writes in small pieces, which
    # evdev rejects, so each point goes to a temp file first and `cat` hands it over in one write.
    z = r"\0" * 16
    t = "/data/local/tmp/.touch"
    syn = z + r"\0\0\2\0\0\0\0\0" + z + r"\0\0\0\0\0\0\0\0"  # SYN_MT_REPORT, SYN_REPORT
    fn = ("m(){ printf '" + z + r"\3\0\65\0" + "'\"$1\"'" + r"\0\0" + z + r"\3\0\66\0" + "'\"$2\"'" + r"\0\0"
          + syn + f"' > {t}; cat {t} > {dev};}};")
    up = f"printf '{syn}' > {t}; cat {t} > {dev}"  # a report with no contacts = finger up
    # long paths go in several shell calls (adb drops very long commands); the finger stays down between them
    for i in range(0, len(moves), 60):
        if controller.execute_adb_command(vm_index, fn + ";".join(moves[i:i + 60])) is None:
            return False
    return controller.execute_adb_command(vm_index, up) is not None


def _le(v: int) -> str:
    """Low two bytes of v, little-endian, as printf escapes (values stay below 65536)."""
    return "\\x%02x\\x%02x" % (v & 0xFF, v >> 8 & 0xFF)
