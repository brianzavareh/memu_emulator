"""Sand Blocks: solver and guide logic on hand-built boards (no emulator, no video)."""
from dataclasses import replace

import numpy as np

from game_solutions.sand_blocks.detect import Board, Grid, Pit, names_of
from game_solutions.sand_blocks.guide import moves_between, title_ok
from game_solutions.sand_blocks.solver import plan, reachable

G = Grid(0, 0, 100, 100, 4, 3)


def board(pits, sand):
    return Board(G, [Pit(c, frozenset(cells)) for c, cells in pits], sand)


def test_colour_names():
    px = np.array([[254, 70, 70], [5, 205, 80], [5, 120, 220], [80, 210, 250], [253, 104, 254],
                   [135, 3, 220], [250, 235, 70], [67, 32, 168], [127, 127, 253], [37, 37, 96]])
    assert list(names_of(px)) == ["red", "green", "blue", "cyan", "pink", "purple", "yellow", "", "", ""]


def test_slides_pit_under_its_sand():
    b = board([("red", [(3, 0)])], ["blue", "blue", "red"])
    i, path = plan(b)
    assert path[-1] == (-3, 2) and len(path) == 6  # up 3, right 2, one cell per step


def test_moves_a_blocker_first():
    # blue (no sand of its own) stands in column 1 above red, which can't get past it
    b = board([("blue", [(1, 1), (2, 1)]), ("red", [(3, 0), (3, 1)])], ["red", "red", "red"])
    assert all(o[0] >= 0 for o in reachable(b, 1))
    i, path = plan(b)
    assert b.pits[i].color == "blue"  # make room for red first


def test_guide_moves_between_boards():
    a = board([("red", [(2, 0), (3, 0)]), ("blue", [(3, 2)])], [None] * 3)
    b = board([("red", [(0, 1), (1, 1)])], [None] * 3)  # red moved, blue filled and vanished
    assert moves_between(a, b) == [{"color": "red", "from": [(2, 0), (3, 0)], "to": [(0, 1), (1, 1)]}]


def test_guide_titles():
    assert title_ok("Sand Blocks: Drop Puzzle Level 7 Walkthrough", 7)
    assert not title_ok("Sand Blocks Drop Puzzle Level 71", 7)
    assert not title_ok("Sand Blocks Drop Puzzle Level 7, 8", 7)


def test_stepped_glass_pits_fill_from_lower_row():
    # the glass reaches down into column 0's top row: a pit there pours in at row 1
    b = board([("red", [(3, 0)])], ["red", "blue", "blue"])
    b = Board(replace(b.grid, glass=frozenset({(0, 0)})), b.pits, b.sand, b.colors_left)
    i, path = plan(b)
    assert path[-1] == (-2, 0)


def test_solve_plans_the_whole_level():
    from game_solutions.sand_blocks.solver import solve
    b = board([("red", [(3, 0)]), ("blue", [(3, 2)])], ["blue", "red", "red"])
    moves = solve(b)
    placed = {b.pits[i].color: path[-1] for i, path in moves}
    assert placed == {"red": (-3, 1), "blue": (-3, -2)}
    assert b.matrix() == ["brr", "...", "...", "...", "r.b"]
