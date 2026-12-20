"""Each level as a JSON file (levels/<n>.json, next to the screen it was read from): the board
matrix as the bot read it at the start, which Bot Studio (Levels tab) shows, edits and replays.
A board saved there (edited: true) wins over the bot's read of the walls, boxes and sand, and
its recorded moves open the level.

A board: rows, cols, frame [x0, y0, width, height] on screen, cells (rows of text: '.' path,
'X' wall, '*' ice, '#' box), top (per column, the box above the board: [[colour, sand px], ...],
lowest first), boxes (boxes inside the board: cells, layers [[colour, height in cells]] from
the bottom up, lip, picture: its sand as rows of colour letters, 8 per cell (detect.picture_of);
empty layers are worked out from the picture), blocks ([{color, cells, axis}]), moves ([{cells, to}]: a block's cells,
then the offset it goes to; Brian's, from Studio), reveals (blocks found under ice: [{after,
color, cells, axis}], after = finished blocks it takes to break that ice), solution ({moves,
seconds}: the bot's drags on its fastest win, replayed next time), attempts (the last tries)."""
import json
from dataclasses import replace
from pathlib import Path
from typing import Optional

from .detect import Board, Grid, Pit, Pool, picture_layers, pool_touch
from .solver import deep_solve, full_need, pour_rates, reachable, settle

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
                       "lip": round(pl.lip, 3), "picture": list(pl.picture)} for pl in board.pools],
            "blocks": [{"color": p.color, "cells": sorted(map(list, p.cells)), "axis": p.axis} for p in board.pits],
            "moves": [], "reveals": [], "edited": False}


def _pit(b: dict) -> Pit:
    return Pit(b["color"], frozenset(map(tuple, b["cells"])), b.get("axis", ""))


def grid_of(d: dict, grid: Optional[Grid] = None) -> Grid:
    """The board's grid as the file has it (size, walls, boxes), on screen where it was read."""
    at = lambda ch: frozenset((r, c) for r, row in enumerate(d["cells"]) for c, x in enumerate(row) if x == ch)
    x0, y0, w, h = d.get("frame") or [0, 0, 100 * d["cols"], 100 * d["rows"]]
    return Grid(x0, y0, w / d["cols"], h / d["rows"], d["rows"], d["cols"], at("#"), at("X"))


def tidy(d: dict) -> dict:
    """A level file as Bot Studio saves it: a box painted in its picture (layers emptied) gets
    its layers and lip from the picture."""
    for b in d.get("boards", []):
        for box in (b or {}).get("boxes", []):
            if not box.get("layers") and box.get("picture"):
                layers, lip = picture_layers(box["picture"])
                box["layers"], box["lip"] = [[c, round(t, 3)] for c, t in layers], round(lip, 3)
    return d


def board_of(d: dict) -> Board:
    """The board at the level's start, from its file."""
    d = tidy({"boards": [json.loads(json.dumps(d))]})["boards"][0]
    g = grid_of(d)
    ice = frozenset((r, c) for r, row in enumerate(d["cells"]) for c, x in enumerate(row) if x == "*")
    pools = [Pool(pool_touch(frozenset(map(tuple, b["cells"])), g.rows, g.cols, g.glass | g.walls, b.get("lip", 0.42)),
                  [tuple(l) for l in b["layers"]], frozenset(map(tuple, b["cells"])), b.get("lip", 0.42),
                  tuple(b.get("picture", ())))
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
    return Board(g, [_pit(b) for b in d["blocks"]], sand, {}, g.walls | ice, [frozenset([s]) if s else frozenset() for s in sand],
                 frozenset(), amounts, pools=pools, reveals=[(r["after"], _pit(r)) for r in d.get("reveals", [])])


def simulate(d: dict, moves: list) -> dict:
    """Replay moves on the board from its file: each block slides along free cells to its target
    (else the error names the move); a block under or beside sand of its colour fills and goes.
    Returns the blocks and box layers after, each move's path and whether it filled."""
    b = board_of(d)
    rates = pour_rates(b)
    th = tuple(tuple(t for _, t in pl.layers) for pl in b.pools)
    need = lambda p: full_need(b.pools, rates, p.cells, p.color)
    left = {p: need(p) for p in b.pits}  # sand each pit still takes from a glass
    steps, error, fills, hidden = [], None, 0, sorted(b.reveals, key=lambda x: x[0])
    for n, mv in enumerate(moves, 1):
        cells, to = frozenset(map(tuple, mv["cells"])), tuple(mv["to"])
        i = next((i for i, p in enumerate(b.pits) if p.cells == cells), None)
        path = reachable(b, i).get(to) if i is not None else None
        if path is None:
            error = f"move {n}: {'no block there' if i is None else 'no free way there'}"
            break
        p = b.pits[i]
        new = Pit(p.color, frozenset((r + to[0], c + to[1]) for r, c in p.cells), p.axis)
        left[new] = left.pop(p)
        top = any(b.grid.spout(r, c) is not None and b.grid.spout(r, c) < b.grid.cols
                  and b.sand[b.grid.spout(r, c)] == new.color for r, c in new.cells)
        pits = [q for q in b.pits if q != p] + ([] if top else [new])
        if b.pools:
            out, th = settle(b.pools, th, [(q, q.cells, q.color, left[q], need(q)) for q in pits])
            left.update({q: lf for q, _, _, lf, _ in out})
            pits = [q for q, *_ in out]
        gone = len(b.pits) - len(pits)
        b = replace(b, pits=pits, pools=[replace(pl, layers=[(c, t) for (c, _), t in zip(pl.layers, th[q])])
                                         for q, pl in enumerate(b.pools)])
        fills += gone
        while hidden and hidden[0][0] <= fills:  # its ice breaks: the block under it comes out
            q = hidden.pop(0)[1]
            left[q] = need(q)
            b = replace(b, pits=b.pits + [q], blocked=b.blocked - q.cells)
        steps.append({"path": [list(o) for o in path], "filled": new not in pits, "color": p.color,
                      "gone": gone, "left": round(1 - left.get(new, 0) / (need(new) or 1), 2) if new in pits else 1})
    return {"blocks": [{"color": p.color, "cells": sorted(map(list, p.cells)), "axis": p.axis} for p in b.pits],
            "layers": [[[c, round(t, 3)] for c, t in pl.layers] for pl in b.pools], "steps": steps, "error": error}


def plan(d: dict, seconds: float = 45.0) -> dict:
    """The bot's whole-level plan for the board in the file (searched like the bot does)."""
    b = board_of(d)
    moves, done = deep_solve(b, seconds, partial=bool(b.pools))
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
    old = d["boards"][k] or {}
    if old.get("edited"):
        return old
    d["boards"][k] = {**to_json(board), **{f: old[f] for f in ("reveals", "solution", "attempts", "plan") if f in old}}
    LEVELS.mkdir(exist_ok=True)
    path(level).write_text(json.dumps(d, indent=1))
    if screen is not None:
        from PIL import Image
        Image.fromarray(screen.astype("uint8")).save(LEVELS / f"{level}.png")
    return d["boards"][k] if old.get("solution") or old.get("reveals") or old.get("plan") else None


def opening(d: dict) -> list:
    """The moves that open the level, as (block before the move, [its offset]) for Planner (which
    finds the free way to the offset on the screen): Brian's from Studio, else the bot's fastest
    win. Followed by cells only, not by the sand model: a block that filled later than the model
    says still matches."""
    moves = d.get("moves") or (d.get("solution") or {}).get("moves") or (d.get("plan") or {}).get("moves") or []
    at = {frozenset(map(tuple, b["cells"])): _pit(b) for b in d["blocks"] + d.get("reveals", [])}
    out = []
    for mv in moves:
        p = at.pop(frozenset(map(tuple, mv["cells"])), None)
        if p is None:
            break  # the moves lost track of the blocks: plan the rest
        to = tuple(mv["to"])
        new = replace(p, cells=frozenset((r + to[0], c + to[1]) for r, c in p.cells))
        out.append((p, [to]))
        at[new.cells] = new
    return out


def learn(level: Optional[int], k: int, moves: list, reveals: list, won: bool, seconds: float,
          video: Optional[str] = None) -> None:
    """After a try of the level: keep the blocks that came out from under ice, the drags as the
    solution if it won faster than the saved one, and the try among the last few (moves with
    their time "t" in the try's video, if it was filmed)."""
    d = load(level)
    if not d or k >= len(d["boards"]) or not d["boards"][k]:
        return
    b = d["boards"][k]
    seen = {frozenset(map(tuple, r["cells"])) for r in b.get("reveals", [])}
    b["reveals"] = b.get("reveals", []) + [r for r in reveals if frozenset(map(tuple, r["cells"])) not in seen]
    if won and moves and seconds < (b.get("solution") or {}).get("seconds", 1e9):
        b["solution"] = {"moves": moves, "seconds": round(seconds, 1)}
    b["attempts"] = (b.get("attempts", []) + [{"moves": moves, "seconds": round(seconds, 1), "won": won,
                                               **({"video": video} if video else {})}])[-3:]
    path(level).write_text(json.dumps(d, indent=1))
