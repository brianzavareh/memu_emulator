import random
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from game_solutions.dp_color_link.detect import read_board
from game_solutions.dp_color_link.solver import solve_color_links


def check(rows, cols, dots, sol):
    seen = set()
    for k, path in sol.items():
        assert {path[0], path[-1]} == set(dots[k])
        for (r1, c1), (r2, c2) in zip(path, path[1:]):
            assert abs(r1 - r2) + abs(c1 - c2) == 1
        assert not seen & set(path)
        seen |= set(path)
    assert len(seen) == rows * cols


def snake_puzzle(n, seed):
    """Solvable puzzle: a boustrophedon path over the grid cut into random pieces (length >= 3)."""
    rng = random.Random(seed)
    cells = [(r, c if r % 2 == 0 else n - 1 - c) for r in range(n) for c in range(n)]
    dots, i, k = {}, 0, 0
    while i < len(cells):
        ln = rng.randint(3, 2 * n)
        if len(cells) - (i + ln) < 3:
            ln = len(cells) - i
        dots[k] = [cells[i], cells[i + ln - 1]]
        i, k = i + ln, k + 1
    return dots


def test_screenshot_board_solves():
    shot = Path(__file__).parent.parent / "game_solutions/dp_color_link/screenshots/shot_20261206_194722.png"
    if not shot.exists():
        pytest.skip("sample screenshot not present")
    b = read_board(cv2.imread(str(shot)))
    assert (b["rows"], b["cols"], len(b["dots"])) == (8, 8, 5)
    check(8, 8, b["dots"], solve_color_links(8, 8, b["dots"]))


@pytest.mark.parametrize("n,seed", [(5, 1), (8, 2), (10, 2)])
def test_generated_boards(n, seed):
    dots = snake_puzzle(n, seed)
    t = time.time()
    sol = solve_color_links(n, n, dots)
    assert sol and time.time() - t < 20
    check(n, n, dots, sol)


def test_synthetic_screenshot():
    """Draw a 6x6 board like the app's (light grid, discs) and read it back."""
    n, cell, top = 6, 160, 400
    img = np.full((1920, 1080, 3), 246, np.uint8)
    left = (1080 - n * cell) // 2
    for i in range(n + 1):
        cv2.line(img, (left + i * cell, top), (left + i * cell, top + n * cell), (225, 225, 225), 2)
        cv2.line(img, (left, top + i * cell), (left + n * cell, top + i * cell), (225, 225, 225), 2)
    dots = {0: [(0, 0), (5, 5)], 1: [(2, 1), (3, 4)]}
    colors = [(0, 0, 255), (255, 0, 0)]
    for k, ends in dots.items():
        for r, c in ends:
            cv2.circle(img, (left + c * cell + cell // 2, top + r * cell + cell // 2), cell // 3, colors[k], -1)
    b = read_board(img)
    assert (b["rows"], b["cols"]) == (6, 6)
    assert sorted(map(sorted, b["dots"].values())) == sorted(map(sorted, dots.values()))
