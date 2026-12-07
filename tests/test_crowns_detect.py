"""Crowns board reading: synthetic boards of different sizes, plus a real screenshot when available."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from game_solutions.crowns.detect import read_board
from game_solutions.crowns.solver import solve_crowns_puzzle, validate_solution

COLORS = [(229, 235, 246), (140, 140, 216), (149, 170, 178), (175, 183, 192), (127, 167, 239),
          (200, 211, 241), (116, 191, 230), (196, 227, 216), (175, 170, 131), (200, 160, 200)]


def draw(regions, size=900, screen=(1080, 1920), top=250):
    n = len(regions)
    img = np.full((screen[1], screen[0], 3), 247, np.uint8)
    x0 = (screen[0] - size) // 2
    s = size / n
    for r in range(n):
        for c in range(n):
            p0 = (int(x0 + c * s), int(top + r * s))
            p1 = (int(x0 + (c + 1) * s), int(top + (r + 1) * s))
            cv2.rectangle(img, p0, p1, COLORS[regions[r][c]], -1)
            cv2.rectangle(img, p0, p1, (60, 60, 60), 2)
    cv2.rectangle(img, (x0, top), (x0 + size, top + size), (0, 0, 0), 8)
    return img


def same_partition(a, b):
    pairs = {}
    return all(pairs.setdefault(x, y) == y for ra, rb in zip(a, b) for x, y in zip(ra, rb)) and \
        len(set(pairs.values())) == len(pairs)


def test_synthetic_boards():
    boards = [
        [[0, 0, 1, 1, 1], [0, 2, 2, 1, 1], [3, 2, 2, 4, 4], [3, 3, 2, 4, 4], [3, 3, 3, 4, 4]],
        [[0, 0, 0, 1, 1, 1, 1], [0, 2, 2, 1, 3, 3, 1], [0, 2, 4, 4, 4, 3, 1], [5, 2, 4, 6, 4, 3, 1],
         [5, 5, 4, 6, 6, 3, 3], [5, 5, 5, 6, 6, 6, 3], [5, 5, 5, 5, 6, 6, 6]],
    ]
    for regions in boards:
        for size in (700, 1000):  # same board drawn at different scales
            b = read_board(draw(regions, size))
            assert b["n"] == len(regions)
            assert same_partition(b["regions"], regions), b["regions"]


def test_real_screenshot():
    shot = ROOT / "game_solutions" / "crowns" / "screenshots" / "shot_20261206_191606.png"
    if not shot.exists():
        return  # Brian's local screenshot, not in the repo
    b = read_board(cv2.imread(str(shot)))
    assert b["n"] == 9 and len({v for row in b["regions"] for v in row}) == 9
    sol = solve_crowns_puzzle(9, 9, b["regions"])
    assert sol and validate_solution(sol, 9, 9, b["regions"])[0]


if __name__ == "__main__":
    test_synthetic_boards()
    test_real_screenshot()
    print("ok")
