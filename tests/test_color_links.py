"""Color Links: read the real screenshot, solve it, and check the solution follows the rules."""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from game_solutions.dp_color_link.detect import read_board
from game_solutions.dp_color_link.solver import solve_color_links

SHOT = ROOT / "game_solutions/dp_color_link/screenshots/shot_20261206_194722.png"


def check(rows, cols, dots, paths):
    used = [c for p in paths.values() for c in p]
    assert len(used) == len(set(used)) == rows * cols, "every cell used exactly once"
    for k, p in paths.items():
        assert {p[0], p[-1]} == set(dots[k]), f"colour {k} joins its two dots"
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(p, p[1:])), f"colour {k} is connected"


def test_real_screenshot():
    board = read_board(cv2.imread(str(SHOT)))
    assert (board["rows"], board["cols"]) == (8, 8)
    assert len(board["dots"]) == 5
    paths = solve_color_links(8, 8, board["dots"])
    check(8, 8, board["dots"], paths)


def test_path_that_touches_itself():
    dots = {0: [(0, 0), (1, 0)]}  # the only way through a 2x3 grid is a U-turn
    check(2, 3, dots, solve_color_links(2, 3, dots))


def test_unsolvable():
    assert solve_color_links(2, 2, {0: [(0, 0), (1, 1)], 1: [(0, 1), (1, 0)]}) is None


if __name__ == "__main__":
    test_real_screenshot()
    test_path_that_touches_itself()
    test_unsolvable()
    print("ok")
