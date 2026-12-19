"""
Color Links automation: plays the Color Links board on screen; with no board on screen it opens Daily
Logic Puzzles and today's Color Links first. Reads the dots, solves, and draws every path.
After a finished archive day it taps "Next Level" first, so repeated runs work through the archive.

Needs no setup: grid position, size and the dot colours are read from the screenshot.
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
from android_controller.touch_path import draw_path
from game_solutions.dp_color_link.detect import NoBoard, read_board
from game_solutions.dp_color_link.solver import solve_color_links

PACKAGE = "ca.sparkandspiral.daily_logic_puzzles"


def wait_text(controller: BlueStacksController, vm_index: int, text: str, secs: float):
    """find_text_coordinates, retried until it finds text or secs pass."""
    end = time.time() + secs
    while True:
        hit = controller.find_text_coordinates(vm_index, text)
        if hit or time.time() > end:
            return hit
        time.sleep(1)


def open_color_links(controller: BlueStacksController, vm_index: int = 0) -> bool:
    """Start Daily Logic Puzzles from scratch and open today's Color Links. False if the card is missing."""
    controller.execute_adb_command(vm_index, f"am force-stop {PACKAGE}")
    controller.execute_adb_command(vm_index, f"monkey -p {PACKAGE} -c android.intent.category.LAUNCHER 1")
    time.sleep(5)
    popup = controller.find_text_coordinates(vm_index, "Got it")  # "What's New" after an app update
    if popup:
        controller.tap(vm_index, *popup["center"])
        time.sleep(1)
    card = wait_text(controller, vm_index, "Color Links", 15)  # the app can take a while to load
    if not card:
        print("Error: Color Links card not found in Daily Logic Puzzles.")
        return False
    controller.tap(vm_index, card["bounds"][0] + 150, card["center"][1])  # the card, left of its Play button
    time.sleep(2.5)
    ok = controller.find_text_coordinates(vm_index, "OK")  # "How to Play" on the first visit
    if ok:
        controller.tap(vm_index, *ok["center"])
        time.sleep(1)
    return True


def solve_on_screen(controller: BlueStacksController, vm_index: int = 0) -> bool:
    """Read the board on screen, solve it and draw every path. True when all paths were drawn."""
    shot = controller.take_screenshot_image(vm_index, refresh_display=False)
    if shot is None:
        print("Error: failed to take a screenshot.")
        return False
    board = read_board(cv2.cvtColor(np.array(shot.convert("RGB")), cv2.COLOR_RGB2BGR))
    print(f"Board {board['rows']}x{board['cols']}, {len(board['dots'])} colours")
    t = time.time()
    paths = solve_color_links(board["rows"], board["cols"], board["dots"])
    if not paths:
        print(f"Error: no solution. Dots read: {board['dots']}")
        return False
    print(f"Solved in {time.time() - t:.2f}s, drawing...")
    for k, cells in paths.items():
        if not draw_path(controller, vm_index, [board["centers"][r][c] for r, c in cells]):
            print("Error: drawing a path failed.")
            return False
    print(f"Drew {len(paths)} paths.")
    if not wait_text(controller, vm_index, "completed", 8):  # "Level completed!" / "completed today's puzzle"
        print("Error: the game did not report the puzzle as completed.")
        return False
    print("Puzzle completed.")
    return True


def main(vm_index: int = 0) -> int:
    controller = BlueStacksController()
    if not controller.connect_adb(vm_index):
        print(f"Error: cannot connect to BlueStacks instance {vm_index} over ADB.")
        return 1
    nxt = controller.find_text_coordinates(vm_index, "Next Level")  # finished an archive day: go on
    if nxt:
        controller.tap(vm_index, *nxt["center"])
        time.sleep(2.5)
    try:  # a board already open (e.g. an archive day) is played as is; other read errors stop here
        return 0 if solve_on_screen(controller, vm_index) else 1
    except NoBoard:
        print("No Color Links board on screen, opening today's puzzle.")
    except ValueError as e:  # a board is open but could not be read: don't navigate away from it
        print(f"Error: {e}")
        return 1
    if not open_color_links(controller, vm_index):
        return 1
    try:
        return 0 if solve_on_screen(controller, vm_index) else 1
    except ValueError as e:  # grid not found / dots not in pairs (e.g. already solved)
        if controller.find_text_coordinates(vm_index, "completed today"):
            print("Today's Color Links is already solved.")
            return 0
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
