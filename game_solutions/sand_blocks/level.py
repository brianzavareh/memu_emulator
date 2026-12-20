"""Each level as a JSON file (levels/<n>.json, next to the screen it was read from): the board
matrix as the bot read it at the start, which Bot Studio (Levels tab) shows, edits and replays.
A board saved there (edited: true) wins over the bot's read of the walls, boxes and sand, and
its recorded moves open the level.

A board: rows, cols, frame [x0, y0, width, height] on screen, cells (rows of text: '.' path,
'X' wall, '*' ice, '#' box), top (per column, the box above the board: [[colour, sand px], ...],
lowest first), boxes (boxes inside the board: cells, layers [[colour, height in cells]] from
the bottom up, lip), blocks ([{color, cells, axis}]), moves ([{cells, to}]: a block's cells,
then the offset it goes to)."""
import json
from dataclasses import replace
from pathlib import Path
from typing import Optional

from .detect import Board, Grid, Pit, Pool, pool_touch
from .solver import deep_solve, pour, pour_rates, reachable

LEVELS = Path(__file__).parent / "levels"


def to_json(board: Board) -> dict:
    g = board.grid
    ice = board.blocked - g.walls - g.glass
    cells = ["".join("#" if (r, c) in g.glass else "X" if (r, c) in g.walls else "*" if (r, c) in ice else "."
                     for c in range(g.cols)) for r in range(g.rows)]
    top = []
    for c in range(g.cols):
        lo, m = board.sand[c], (board.amounts[c] if board.amounts else {})
        top.append(([[lo, m.get(lo, 0)]] if lo else []) +
                   [[k, v] for k, v in sorted(m.items(), key=lambda kv: -kv[1]) if k != lo])
    return {"rows": g.rows, "cols": g.cols, "frame": [round(g.x0), round(g.y0), round(g.cols * g.cw), round(g.rows * g.ch)],
            "cells": cells, "top": top,
            "boxes": [{"cells": sorted(map(list, pl.cells)), "layers": [[c, round(t, 3)] for c, t in pl.layers],
                       "lip": round(pl.lip, 3)} for pl in board.pools],
            "blocks": [{"color": p.color, "cells": sorted(map(list, p.cells)), "axis": p.axis} for p in board.pits],
            "moves": [], "edited": False}


def grid_of(d: dict, grid: Optional[Grid] = None) -> Grid:
    """The board's grid as the file has it (size, walls, boxes), on screen where it was read."""
    at = lambda ch: frozenset((r, c) for r, row in enumerate(d["cells"]) for c, x in enumerate(row) if x == ch)
    x0, y0, w, h = d.get("frame") or [0, 0, 100 * d["cols"], 100 * d["rows"]]
    return Grid(x0, y0, w / d["cols"], h / d["rows"], d["rows"], d["cols"], at("#"), at("X"))


def board_of(d: dict) -> Board:
    """The board at the level's start, from its file."""
    g = grid_of(d)
    ice = frozenset((r, c) for r, row in enumerate(d["cells"]) for c, x in enumerate(row) if x == "*")
    pools = [Pool(pool_touch(frozenset(map(tuple, b["cells"])), g.rows, g.cols, g.glass | g.walls, b.get("lip", 0.42)),
                  [tuple(l) for l in b["layers"]], frozenset(map(tuple, b["cells"])), b.get("lip", 0.42))
             for b in d.get("boxes", [])]
    sand, amounts = [], []
    for k, (r, c) in enumerate(g.spouts()):
        pl = next((p for p in pools if (r - 1, c) in p.cells), None)
        if pl:  # under a box in the board: its lowest sand
            sand.append(next((col for col, t in pl.layers if t > 0), None))
            amounts.append({col: int(t * 1000) for col, t in pl.layers})
        else:
            lay = d["top"][c] if c < len(d.get("top", [])) else []
            sand.append(lay[0][0] if lay else None)
            amounts.append({col: n for col, n in lay})
    pits = [Pit(b["color"], frozenset(map(tuple, b["cells"])), b.get("axis", "")) for b in d["blocks"]]
    return Board(g, pits, sand, {}, g.walls | ice, [frozenset([s]) if s else frozenset() for s in sand],
                 frozenset(), amounts, pools=pools)


def simulate(d: dict, moves: list) -> dict:
    """Replay moves on the board from its file: each block slides along free cells to its target
    (else the error names the move); a block under or beside sand of its colour fills and goes.
    Returns the blocks and box layers after, each move's path and whether it filled."""
    b = board_of(d)
    rates = pour_rates(b)
    th = tuple(tuple(t for _, t in pl.layers) for pl in b.pools)
    steps, error = [], None
    for n, mv in enumerate(moves, 1):
        cells, to = frozenset(map(tuple, mv["cells"])), tuple(mv["to"])
        i = next((i for i, p in enumerate(b.pits) if p.cells == cells), None)
        path = reachable(b, i).get(to) if i is not None else None
        if path is None:
            error = f"move {n}: {'no block there' if i is None else 'no free way there'}"
            break
        p = b.pits[i]
        new = Pit(p.color, frozenset((r + to[0], c + to[1]) for r, c in p.cells), p.axis)
        th2 = pour(b.pools, rates, new.cells, new.color, th) if b.pools else None
        top = any(b.grid.spout(r, c) is not None and b.grid.spout(r, c) < b.grid.cols
                  and b.sand[b.grid.spout(r, c)] == new.color for r, c in new.cells)
        th = th2 or th
        b = replace(b, pits=[q for q in b.pits if q != p] + ([] if th2 or top else [new]),
                    pools=[replace(pl, layers=[(c, t) for (c, _), t in zip(pl.layers, th[q])]) for q, pl in enumerate(b.pools)])
        steps.append({"path": [list(o) for o in path], "filled": bool(th2 or top), "color": p.color})
    return {"blocks": [{"color": p.color, "cells": sorted(map(list, p.cells)), "axis": p.axis} for p in b.pits],
            "layers": [[[c, round(t, 3)] for c, t in pl.layers] for pl in b.pools], "steps": steps, "error": error}


def plan(d: dict, seconds: float = 10.0) -> dict:
    """The bot's whole-level plan for the board in the file."""
    moves, done = deep_solve(board_of(d), seconds, partial=True)
    return {"moves": [{"cells": sorted(map(list, p.cells)), "to": list(path[-1])} for p, path in moves], "done": done}


def path(level: int) -> Path:
    return LEVELS / f"{level}.json"


def load(level: Optional[int]) -> Optional[dict]:
    p = path(level) if level else None
    return json.loads(p.read_text()) if p and p.exists() else None


def record(level: Optional[int], k: int, board: Board, screen=None) -> Optional[dict]:
    """At a level's start: save board k as read (unless a saved edit is there) and the screen.
    Returns the board's saved edit, if any."""
    if not level:
        return None
    d = load(level) or {"level": level, "boards": []}
    while len(d["boards"]) <= k:
        d["boards"].append(None)
    if d["boards"][k] and d["boards"][k].get("edited"):
        return d["boards"][k]
    d["boards"][k] = to_json(board)
    LEVELS.mkdir(exist_ok=True)
    path(level).write_text(json.dumps(d, indent=1))
    if screen is not None:
        from PIL import Image
        Image.fromarray(screen.astype("uint8")).save(LEVELS / f"{level}.png")
    return None


def opening(d: dict) -> list:
    """An edited board's recorded moves as (block before the move, path) for Planner."""
    out, b = [], board_of(d)
    sim = simulate(d, d.get("moves", []))
    for mv, st in zip(d.get("moves", []), sim["steps"]):
        cells = frozenset(map(tuple, mv["cells"]))
        p = next(p for p in b.pits if p.cells == cells)
        out.append((p, [tuple(o) for o in st["path"]]))
        to = tuple(mv["to"])
        new = replace(p, cells=frozenset((r + to[0], c + to[1]) for r, c in p.cells))
        b = replace(b, pits=[q for q in b.pits if q != p] + ([] if st["filled"] else [new]))
    return out
