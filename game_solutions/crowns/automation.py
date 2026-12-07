"""
Crowns automation: plays the Crowns board on screen (any day, e.g. from the archives); with no board
on screen it opens Daily Logic Puzzles and today's Crowns first. Reads, solves and taps the crowns.

Needs no setup: the board position, grid size (any N x N) and regions are read from the screenshot.
Run:  python -m game_solutions.crowns.automation  [vm_index]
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
from game_solutions.crowns.detect import read_board
from game_solutions.crowns.solver import solve_crowns_puzzle

TAPS_PER_CROWN = 1  # Daily Logic Puzzles places a crown on the first tap (and dots its neighbours)
PACKAGE = "ca.sparkandspiral.daily_logic_puzzles"


def open_crowns(controller: BlueStacksController, vm_index: int = 0) -> bool:
    """Start Daily Logic Puzzles from scratch and open today's Crowns. False if the Crowns card is missing."""
    controller.execute_adb_command(vm_index, f"am force-stop {PACKAGE}")
    controller.execute_adb_command(vm_index, f"monkey -p {PACKAGE} -c android.intent.category.LAUNCHER 1")
    time.sleep(5)
    popup = controller.find_text_coordinates(vm_index, "Got it")  # "What's New" after an app update
    if popup:
        controller.tap(vm_index, *popup["center"])
        time.sleep(1)
    card = controller.find_text_coordinates(vm_index, "Crowns")
    if not card:
        print("Error: Crowns card not found in Daily Logic Puzzles.")
        return False
    controller.tap(vm_index, card["bounds"][0] + 150, card["center"][1])  # the card, left of its Play button
    time.sleep(2.5)
    return True


def solve_on_screen(controller: BlueStacksController, vm_index: int = 0, taps: int = TAPS_PER_CROWN) -> bool:
    """Read the board on screen, solve it and tap every crown. True when all crowns were placed."""
    shot = controller.take_screenshot_image(vm_index, refresh_display=False)
    if shot is None:
        print("Error: failed to take a screenshot.")
        return False
    board = read_board(cv2.cvtColor(np.array(shot.convert("RGB")), cv2.COLOR_RGB2BGR))
    n = board["n"]
    print(f"Board {n}x{n} at {board['rect']}, {len(set(sum(board['regions'], [])))} regions")
    solution = solve_crowns_puzzle(n, n, board["regions"])
    if not solution:
        print("Error: no solution. The regions read were:")
        for row in board["regions"]:
            print("  ", row)
        return False
    for r, c in solution:
        x, y = board["centers"][r][c]
        for _ in range(taps):
            controller.tap(vm_index, x, y)
            time.sleep(0.05)
    print(f"Placed {len(solution)} crowns.")
    return True


def main(vm_index: int = 0) -> int:
    controller = BlueStacksController()
    if not controller.connect_adb(vm_index):
        print(f"Error: cannot connect to BlueStacks instance {vm_index} over ADB.")
        return 1
    try:  # a board already open (e.g. an archive day the user picked) is played as is
        return 0 if solve_on_screen(controller, vm_index) else 1
    except ValueError:
        print("No Crowns board on screen, opening today's puzzle.")
    if not open_crowns(controller, vm_index):
        return 1
    try:
        return 0 if solve_on_screen(controller, vm_index) else 1
    except ValueError as e:  # board not found / grid not readable
        if controller.find_text_coordinates(vm_index, "completed today"):
            print("Today's Crowns is already solved.")
            return 0
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
