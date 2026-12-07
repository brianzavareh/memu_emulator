"""
Color Links automation: plays the Color Links board on screen; with no board on screen it opens
Daily Logic Puzzles and today's Color Links first. Reads, solves and draws every path.

Run:  python -m game_solutions.dp_color_link.automation  [vm_index]
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from android_controller import BlueStacksController
from game_solutions.dp_color_link.detect import read_board
from game_solutions.dp_color_link.solver import solve_color_links

PACKAGE = "ca.sparkandspiral.daily_logic_puzzles"


def tap_text(controller: BlueStacksController, vm_index: int, text: str) -> bool:
    found = controller.find_text_coordinates(vm_index, text)
    if found:
        controller.tap(vm_index, *found["center"])
        time.sleep(1)
    return bool(found)


def open_color_links(controller: BlueStacksController, vm_index: int = 0) -> bool:
    """Start Daily Logic Puzzles from scratch and open today's Color Links. False if its card is missing."""
    controller.execute_adb_command(vm_index, f"am force-stop {PACKAGE}")
    controller.execute_adb_command(vm_index, f"monkey -p {PACKAGE} -c android.intent.category.LAUNCHER 1")
    time.sleep(5)
    tap_text(controller, vm_index, "Got it")  # "What's New" after an app update
    card = controller.find_text_coordinates(vm_index, "Color Links")
    if not card:
        print("Error: Color Links card not found in Daily Logic Puzzles.")
        return False
    controller.tap(vm_index, card["bounds"][0] + 150, card["center"][1])  # the card, left of its Play button
    time.sleep(2.5)
    tap_text(controller, vm_index, "OK")  # "How to Play" dialog on first open
    return True


def draw_path(controller: BlueStacksController, vm_index: int, points) -> None:
    """One finger stroke through every point, in a single adb call (a swipe per segment would lift the finger)."""
    (x, y), *rest = points
    cmds = [f"input motionevent DOWN {x} {y}"]
    cmds += [f"input motionevent MOVE {px} {py}" for px, py in rest]
    cmds.append(f"input motionevent UP {rest[-1][0]} {rest[-1][1]}")
    controller.execute_adb_command(vm_index, "; ".join(cmds))


def solve_on_screen(controller: BlueStacksController, vm_index: int = 0) -> bool:
    """Read the board on screen, solve it and draw every path. True when all paths were drawn."""
    shot = controller.take_screenshot_image(vm_index, refresh_display=False)
    if shot is None:
        print("Error: failed to take a screenshot.")
        return False
    board = read_board(cv2.cvtColor(np.array(shot.convert("RGB")), cv2.COLOR_RGB2BGR))
    print(f"Board {board['rows']}x{board['cols']} at {board['rect']}, {len(board['dots'])} colours")
    t = time.time()
    paths = solve_color_links(board["rows"], board["cols"], board["dots"])
    if not paths:
        print(f"Error: no solution. Dots read: {board['dots']}")
        return False
    print(f"Solved in {time.time() - t:.2f}s")
    for path in paths.values():
        draw_path(controller, vm_index, [board["centers"][r][c] for r, c in path])
        time.sleep(0.2)
    print(f"Drew {len(paths)} paths.")
    return True


def main(vm_index: int = 0) -> int:
    controller = BlueStacksController()
    if not controller.connect_adb(vm_index):
        print(f"Error: cannot connect to BlueStacks instance {vm_index} over ADB.")
        return 1
    try:  # a board already open (e.g. an archive day) is played as is
        return 0 if solve_on_screen(controller, vm_index) else 1
    except ValueError:
        print("No Color Links board on screen, opening today's puzzle.")
    if not open_color_links(controller, vm_index):
        return 1
    try:
        return 0 if solve_on_screen(controller, vm_index) else 1
    except ValueError as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
