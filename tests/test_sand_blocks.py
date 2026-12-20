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
    assert placed["blue"] == (-3, -2) and placed["red"] in ((-3, 1), (-3, 2))  # equal spots: picked at random
    assert b.matrix() == ["brr", "...", "...", "...", "r.b"]


def test_planner_follows_its_queue_and_replans_when_the_board_differs():
    from game_solutions.sand_blocks.player import Planner, shifted
    calls = []

    def solver(b):
        calls.append(b)
        return plan_all(b)
    from game_solutions.sand_blocks.solver import solve as plan_all
    b = board([("red", [(3, 0)]), ("blue", [(3, 2)])], ["blue", "red", "red"])
    p = Planner(solver)
    i, path = p.next(b)
    p.started(b, i, path)
    p.wait()
    b2 = Board(G, [shifted(q, path[-1]) if k == i else q for k, q in enumerate(b.pits)], b.sand)
    j, path2 = p.next(b2)  # the queued second drag, no new solve
    assert len(calls) == 1 and j != i
    # the board moved on in a way the plan didn't expect: solve again
    b3 = Board(G, [Pit("blue", frozenset({(2, 2)})), b2.pits[i]], b.sand)
    p.next(b3)
    assert len(calls) == 2


def test_mover_reports_where_a_drag_stopped(monkeypatch):
    from game_solutions.sand_blocks import player
    b = board([("red", [(3, 0)])], ["blue", "red", "red"])
    stopped = Board(G, [Pit("red", frozenset({(2, 0)}))], b.sand)
    monkeypatch.setattr(player, "cell_color", lambda a, g, rc: None)
    monkeypatch.setattr(player, "read_board", lambda a, g: stopped)
    m = player.Mover(lambda: np.zeros((4, 4, 3), int), lambda *a, **k: None)
    ok, at = m.execute(b, 0, [(0, 0), (-1, 0), (-2, 0), (-3, 0), (-3, 1)], timeout=0.05)
    assert not ok and at == stopped.pits[0]
    monkeypatch.setattr(player, "cell_color", lambda a, g, rc: "red" if rc == (0, 1) else None)
    ok, at = m.execute(b, 0, [(0, 0), (-1, 0), (-2, 0), (-3, 0), (-3, 1)])
    assert ok and at.cells == frozenset({(0, 1)})


def test_drag_speed_learns_within_limits():
    from game_solutions.sand_blocks.player import FAST, SAFE, Speed
    s = Speed(None)
    for _ in range(60):
        s.landed()
    assert s.now == {k: FAST[k] for k in s.now}
    for _ in range(20):
        s.missed()
    assert s.now == {k: SAFE[k] for k in s.now}


def test_two_stacked_boards_and_wide_ice():
    from game_solutions.sand_blocks.detect import _board_boxes, find_blocked
    a = np.zeros((1280, 800, 3), int) + (60, 40, 120)
    lip = (130, 130, 240)
    for top in (100, 600):  # frame top, glass lip, side walls, thick bottom
        a[top:top + 20, 100:700] = lip
        a[top + 150:top + 160, 100:700] = lip
        a[top:top + 420, 100:130] = lip
        a[top:top + 420, 670:700] = lip
        a[top + 400:top + 425, 100:700] = lip
    boxes = _board_boxes(a)
    assert [(t, b) for _, t, _, b in boxes] == [(287, 500), (787, 1000)]  # cells start 28 px under the glass lip
    g = Grid(130, 287, 90, 70, 3, 6)
    a[:, :6] = (120, 26, 36)  # the background, seen at the screen edge
    a[287 + 70:287 + 140, 130:310] = (85, 200, 245)  # a 2-wide ice block, its number between cells
    assert find_blocked(a, g) == {(1, 0), (1, 1)}


def test_labels_split_one_colour_area_into_pits():
    from game_solutions.sand_blocks.detect import _split_by_labels
    comp = {(0, 3), (0, 4), (0, 5), (0, 6), (1, 2), (1, 3)}  # three blue pits, staggered
    parts = _split_by_labels(comp, {(0, 3), (0, 5), (1, 2)})
    assert sorted(map(sorted, parts)) == [[(0, 3), (0, 4)], [(0, 5), (0, 6)], [(1, 2), (1, 3)]]
    assert _split_by_labels({(0, 0), (1, 0), (1, 1)}, {(0, 0)}) == [frozenset({(0, 0), (1, 0), (1, 1)})]


def test_endgame_goes_where_the_last_grains_are():
    from game_solutions.sand_blocks.solver import _score
    b = board([("red", [(0, 0)])], [None, None, None])
    b = Board(b.grid, b.pits, b.sand, blocked=frozenset(), grains=[{"red"}, {"red"}, set()],
              started=frozenset({b.pits[0].cells}), amounts=[{"red": 10}, {"red": 60}, {}])
    assert _score({(0, 0)}, "red", b, True) == 0  # a stray grain or two: not where the rest is
    assert _score({(0, 1)}, "red", b, True) == 1  # most of the last red is here


def test_last_grains_pull_a_pit_under_them():
    from game_solutions.sand_blocks.solver import solve
    b = board([("red", [(0, 0)])], [None, None, None])  # no sand line left: a few red grains in column 2
    b = Board(b.grid, b.pits, b.sand, amounts=[{}, {}, {"red": 2}])
    i, path = solve(b)[0]
    assert path[-1] == (0, 2)


def test_mid_board_glass_and_arrow_pits():
    """Level 18: a second glass lower in the board pours into the cell under it; a pit with a
    white double arrow slides only sideways; dark teal is a colour."""
    g = Grid(0, 0, 100, 100, 4, 3, glass=frozenset({(2, 2)}))
    assert g.spouts() == [(0, 0), (0, 1), (0, 2), (3, 2)] and g.spout(3, 2) == 3
    b = Board(g, [Pit("red", frozenset({(3, 0)}), "h")], [None, None, None, "red"])
    assert set(reachable(b, 0)) == {(0, 0), (0, 1), (0, 2)}  # never up: arrow pits keep their row
    assert plan(b)[1][-1] == (0, 2)
    assert list(names_of(np.array([[5, 110, 92], [19, 69, 57]]))) == ["teal", ""]  # sand; a pit's dark inside


def test_label_split_tall_pit_over_wide_pit():
    """Level 19: a 1x2 pit standing on a 2x2 of the same colour, labels at (0,1) and (2,0)."""
    from game_solutions.sand_blocks.detect import _split_by_labels
    comp = {(0, 1), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)}
    parts = sorted(map(sorted, _split_by_labels(comp, {(0, 1), (2, 0)})))
    assert parts == [[(0, 1), (1, 1)], [(2, 0), (2, 1), (3, 0), (3, 1)]]


def test_blended_grain_goes_to_a_pit_colour():
    """A red grain next to a yellow one reads orange; with only red and yellow pits it is red."""
    px = np.array([[235, 110, 40], [235, 61, 62]])
    assert list(names_of(px)) == ["orange", "red"]
    assert list(names_of(px, {"red", "yellow"})) == ["red", "red"]


def test_pit_under_another_colours_heap_is_not_placed():
    """Level 15 dead end: a filling red pit sat under a green heap (red only on top of it), the
    green pit sat elsewhere, and the bot waited. The green heap holds the red back: swap them."""
    from game_solutions.sand_blocks.solver import solve
    b = board([("red", [(0, 0)]), ("green", [(0, 2)])], ["green", None, "red"])
    b = Board(b.grid, b.pits, b.sand, grains=[frozenset({"green", "red"}), frozenset(), frozenset({"red"})],
              started=frozenset(p.cells for p in b.pits),
              amounts=[{"green": 900, "red": 900}, {}, {"red": 600}])
    from game_solutions.sand_blocks.solver import _moved
    for i, path in solve(b):
        b = _moved(b, i, path[-1])
    assert {p.color: sorted(p.cells) for p in b.pits} == {"red": [(0, 2)], "green": [(0, 0)]}


def test_failed_target_gets_another_route_then_another_plan():
    """A target a drag failed to reach twice is planned around (equally good plans go at random)."""
    from game_solutions.sand_blocks.player import Planner, shifted
    b = board([("red", [(3, 0)])], ["red", "red", None])
    p = Planner()
    i, path = p.next(b)
    target = shifted(b.pits[i], path[-1])
    p.failed(target)
    p.next(b)  # once: still allowed (by another route)
    p.failed(target)
    for _ in range(10):
        i, path = p.next(b)
        assert shifted(b.pits[i], path[-1]).cells != target.cells
        p.reset()


def test_deep_solve_empties_a_lanes_board():
    """Level 20 in small: blues sit in the red lane and reds in the blue lane, walls between the
    lanes, one open row below and an empty side lane to park in. The whole-level plan has to park
    pits to swap them; replayed drag by drag (each path free, a pit at its box vanishes) it
    empties the board."""
    from game_solutions.sand_blocks.player import shifted
    from game_solutions.sand_blocks.solver import deep_solve
    g = Grid(0, 0, 100, 100, 4, 5, glass=frozenset({(0, 0), (0, 2)}))
    walls = frozenset({(0, 1), (1, 1), (2, 1), (0, 3), (1, 3), (2, 3)})
    b = Board(g, [Pit("blue", frozenset({(1, 0)})), Pit("blue", frozenset({(2, 0)})),
                  Pit("red", frozenset({(1, 2)})), Pit("red", frozenset({(2, 2)}))],
              ["red", None, "blue", None, None], blocked=walls)
    plan, done = deep_solve(b, 5.0)
    assert done
    for pit, path in plan:
        i = b.pits.index(pit)
        assert reachable(b, i).get(path[-1]) == path
        moved = shifted(pit, path[-1])
        home = any(g.spout(r, c) is not None and b.sand[g.spout(r, c)] == pit.color for r, c in moved.cells)
        b = replace(b, pits=[q for q in b.pits if q != pit] + ([] if home else [moved]))
    assert not b.pits


def test_label_split_l_with_label_in_its_foot():
    """Level 22: an L (label at its top) stands on another L whose label sits in its foot."""
    from game_solutions.sand_blocks.detect import _split_by_labels
    comp = {(5, 0), (6, 0), (6, 1), (7, 1), (8, 0), (8, 1)}
    parts = _split_by_labels(comp, {(5, 0), (8, 0)})
    assert sorted(map(sorted, parts)) == [[(5, 0), (6, 0), (6, 1)], [(7, 1), (8, 0), (8, 1)]]


def test_solve_leaves_a_just_moved_pit_alone():
    """Two ways to clear the spot under the red sand: move the yellow pit that was just parked
    there (again), or the blue one. Level 22 shuffled the same yellow back and forth."""
    from game_solutions.sand_blocks.solver import solve
    b = board([("red", [(3, 0)]), ("yellow", [(0, 1)]), ("blue", [(1, 1)])], ["green", "red", "red"])
    b = replace(b, pits=[b.pits[0], b.pits[1], Pit("blue", frozenset({(0, 2)}))])
    plain = {b.pits[i].color for i, _ in solve(b)}
    kept = {b.pits[i].color for i, _ in solve(replace(b, recent=frozenset({frozenset({(0, 1)})})))}
    assert "red" in kept and "yellow" not in kept, (plain, kept)


def test_deep_solve_follows_a_layered_glass():
    """Level 22 in small: a glass in the middle of the board, blue sand under red, poured only
    from below. The red pit can't fill until the blue has gone into the blue pit."""
    from game_solutions.sand_blocks.detect import Pool
    from game_solutions.sand_blocks.player import shifted
    from game_solutions.sand_blocks.solver import deep_solve
    g = Grid(0, 0, 100, 100, 3, 3, glass=frozenset({(1, 1)}))
    pool = Pool({(2, 1): (0, 2)}, [("blue", 10.0), ("red", 10.0)])
    assert pool.gives((2, 1)) == {"blue"} and pool.gives((2, 1), (0, 10.0)) == {"red"}
    b = Board(g, [Pit("red", frozenset({(0, 0)})), Pit("blue", frozenset({(0, 2)}))],
              [None] * len(g.spouts()), pools=[pool])
    plan, done = deep_solve(b, 5.0, partial=True)
    assert done and [p.color for p, _ in plan] == ["blue", "red"]
    assert all((2, 1) in shifted(p, path[-1]).cells for p, path in plan)


def test_level_json_round_trip_and_replay():
    """A level saved as JSON (as Bot Studio edits it) gives back the same board, and replaying
    moves slides blocks along free cells, fills the one under its colour and rejects a move
    through a wall."""
    from game_solutions.sand_blocks import level
    g = Grid(0, 0, 100, 100, 3, 3, walls=frozenset({(1, 1)}))
    b = Board(g, [Pit("red", frozenset({(2, 0)})), Pit("blue", frozenset({(2, 2)}))], ["red", None, None],
              blocked=g.walls, amounts=[{"red": 900}, {}, {}])
    d = level.to_json(b)
    assert d["cells"] == ["...", ".X.", "..."] and d["top"][0] == [["red", 900]]
    b2 = level.board_of(d)
    assert set(b2.pits) == set(b.pits) and b2.blocked == g.walls and b2.sand == ["red", None, None]
    ok = level.simulate(d, [{"cells": [[2, 2]], "to": [-2, 0]}, {"cells": [[2, 0]], "to": [-2, 0]}])
    assert ok["error"] is None and [s["filled"] for s in ok["steps"]] == [False, True]
    assert ok["blocks"] == [{"color": "blue", "cells": [[0, 2]], "axis": ""}]
    bad = level.simulate(d, [{"cells": [[2, 0]], "to": [-1, 1]}])
    assert bad["error"] == "move 1: no free way there"


def test_deep_solve_plans_a_pit_from_under_the_ice():
    """A pit known from an earlier play to sit under ice that breaks after one finished pit
    (level 22's numbered ice): the plan finishes a pit first, then takes the revealed one home."""
    from game_solutions.sand_blocks.solver import deep_solve
    g = Grid(0, 0, 100, 100, 3, 3)
    hidden = Pit("blue", frozenset({(2, 2)}))
    b = Board(g, [Pit("red", frozenset({(2, 1)}))], ["red", None, "blue"], blocked=frozenset({(2, 2)}),
              reveals=[(1, hidden)])
    plan, done = deep_solve(b, 5.0)
    assert done and [p for p, _ in plan][1:] == [hidden] and plan[0][0].color == "red"


def test_level_learns_the_winning_queue_and_ice_blocks(tmp_path, monkeypatch):
    """A won try's drags become the level's solution (the next try opens with them), a block seen
    coming out from under ice is kept with when it came, and the replay brings it out then."""
    from game_solutions.sand_blocks import level
    from game_solutions.sand_blocks.automation import _reveals
    monkeypatch.setattr(level, "LEVELS", tmp_path)
    g = Grid(0, 0, 100, 100, 3, 3)
    ice = frozenset({(2, 2)})
    b = Board(g, [Pit("red", frozenset({(2, 1)}))], ["red", None, "blue"], blocked=ice)
    assert level.record(5, 0, b) is None
    tr = {"n0": 1, "ice": ice, "prev": ice, "seen": [], "known": []}
    _reveals(tr, replace(b, pits=[Pit("blue", frozenset({(2, 2)}))], blocked=frozenset()))  # red done, ice broke
    assert tr["seen"] == [{"after": 1, "color": "blue", "cells": [[2, 2]], "axis": ""}]
    moves = [{"cells": [[2, 1]], "to": [-2, -1]}, {"cells": [[2, 2]], "to": [-2, 0]}]
    level.learn(5, 0, moves, tr["seen"], True, 12.0)
    d = level.record(5, 0, b)  # the next try: the start is read again, what was learned stays
    assert d["solution"]["moves"] == moves and d["reveals"][0]["after"] == 1
    assert [p.color for p, _ in level.opening(d)] == ["red", "blue"]
    sim = level.simulate(d, moves)
    assert sim["error"] is None and sim["blocks"] == [] and [s["filled"] for s in sim["steps"]] == [True, True]


def test_saved_queue_waits_for_the_block_under_the_ice():
    """Replaying a saved queue: the next block is still under ice (it breaks as the first one
    fills): hold instead of re-planning, then take it the moment it shows."""
    from game_solutions.sand_blocks import level
    from game_solutions.sand_blocks.player import Planner
    g = Grid(0, 0, 100, 100, 3, 3)
    red, blue = Pit("red", frozenset({(2, 1)})), Pit("blue", frozenset({(2, 2)}))
    b = Board(g, [red], ["red", None, "blue"], blocked=frozenset({(2, 2)}), reveals=[(1, blue)])
    d = {"blocks": [{"color": "red", "cells": [[2, 1]]}], "reveals": [{"after": 1, "color": "blue", "cells": [[2, 2]]}],
         "solution": {"moves": [{"cells": [[2, 1]], "to": [-2, -1]}, {"cells": [[2, 2]], "to": [-2, 0]}], "seconds": 9}}
    p = Planner.for_level(False, level.opening(d))
    i, path = p.next(b)
    assert b.pits[i] == red and path[-1] == (-2, -1) and len(path) > 1  # a real way, not just the end
    p.started(b, i, path)
    assert p.next(replace(b, pits=[], started=frozenset())) is None  # red filled, blue still iced: hold
    after = Board(g, [blue], ["red", None, "blue"])
    i, path = p.next(after)
    assert after.pits[i] == blue and path[-1] == (-2, 0)


def test_glass_opening_gives_only_the_colour_at_its_foot():
    """Level 22, try 4: a yellow pit beside the glass where red sits at the foot of its opening
    got 11% and stopped. Beside a row: the layer at that row's foot; under the glass: the bottom."""
    from game_solutions.sand_blocks.detect import Pool
    pl = Pool(touch={(0, 1): (0.6, 1.6), (1, 0): (0.0, 0.03)},
              layers=[("blue", 0.5), ("red", 0.3), ("yellow", 0.5)])
    assert pl.gives((0, 1)) == {"red"} and pl.gives((1, 0)) == {"blue"}
    assert pl.gives((0, 1), [0.0, 0.3, 0.5]) == {"yellow"}  # the blue drained: red sank below that foot


def test_settle_fills_a_pit_partly_and_finishes_it_when_its_colour_comes_back():
    """A blue pit under the glass takes the bottom blue and waits; a white pit drains the white
    above it; the blue on top sinks and the waiting pit fills up."""
    from game_solutions.sand_blocks.detect import Pool
    from game_solutions.sand_blocks.solver import settle
    pl = Pool(touch={(3, 0): (0.0, 0.03), (3, 1): (0.0, 0.03)}, layers=[("blue", 0.2), ("white", 0.1), ("blue", 0.2)])
    th = ((0.2, 0.1, 0.2),)
    out, th = settle([pl], th, [("b", frozenset({(3, 0)}), "blue", 0.4, 0.4)])
    assert [(k, left) for k, _, _, left, _ in out] == [("b", 0.2)] and th == ((0.0, 0.1, 0.2),)
    out, th = settle([pl], th, [("b", frozenset({(3, 0)}), "blue", 0.2, 0.4), ("w", frozenset({(3, 1)}), "white", 0.1, 0.1)])
    assert out == [] and th == ((0.0, 0.0, 0.0),)


def test_unstick_always_finds_a_drag():
    """With the clock running the bot never sits idle: no plan still gives some free drag."""
    from game_solutions.sand_blocks.player import Planner
    g = Grid(0, 0, 100, 100, 2, 2)
    b = Board(g, [Pit("red", frozenset({(1, 0)}))], [None, None])  # no sand of its colour anywhere
    i, path = Planner().unstick(b)
    assert i == 0 and path[-1] != (0, 0)


def test_box_picture_keeps_the_stars_off_the_walls_and_gives_layers():
    """Level 22's red stars sit in the middle of the yellow: the box's picture shows them so, and a
    picture painted in Bot Studio (layers emptied) gives the box's layers when the file is read."""
    from game_solutions.sand_blocks import level
    from game_solutions.sand_blocks.detect import picture_layers
    pic = ["." * 16] + ["yyyyyrryyyrryyyy"] * 4 + ["yyyyyyyyyyyyyyyy"] * 3 + ["bbbbbbbbbbbbbbbb"] * 4 + ["." * 16] * 4
    layers, lip = picture_layers(pic)
    assert [c for c, _ in layers] == ["blue", "yellow", "red", "yellow"] and lip == 0.5
    assert all(row[0] != "r" and row[-1] != "r" for row in pic)
    g = Grid(0, 0, 100, 100, 3, 2)
    d = level.to_json(Board(g, [], [None, None]))
    d["cells"] = ["##", "##", ".."]
    d["boxes"] = [{"cells": [[0, 0], [0, 1], [1, 0], [1, 1]], "layers": [], "lip": 0.42, "picture": pic}]
    b = level.board_of(d)
    assert [c for c, _ in b.pools[0].layers] == ["blue", "yellow", "red", "yellow"] and b.pools[0].lip == 0.5
    assert level.tidy({"boards": [d]})["boards"][0]["boxes"][0]["layers"][0][0] == "blue"


def test_film_keeps_the_try_on_its_clock(tmp_path):
    """The try's video runs on the try's clock: frames the bot grabbed, each held till the next."""
    import time
    import cv2
    from game_solutions.sand_blocks.automation import Film
    f = Film(tmp_path / "1.webm")
    for v in (0, 120, 240):
        f.latest = np.full((64, 40, 3), v)
        time.sleep(0.3)
    assert f.stop() == "1.webm"
    cap = cv2.VideoCapture(str(tmp_path / "1.webm"))
    n = 0
    while cap.read()[0]:
        n += 1
    assert 5 <= n <= 9  # about 0.9 s at 8 frames a second
