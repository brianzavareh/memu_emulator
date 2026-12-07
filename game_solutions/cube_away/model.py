"""
The level as a model: every cell of every face, the arrows as paths over cells (across edges
too), and the rules for when an arrow can leave. Planning is done here, before any tap.

Cells are (face, row, col) with faces as in pose.FACES; a face's row/col axes are its corner
ring's v/u directions, the same axes faces.py reads the flattened face in.

Rules (each mechanic is one function, so new ones slot in):
- An arrow slides out along its head. The head goes straight across its face and leaves the
  cube at the face's edge; the body follows its own path. So it is blocked exactly when a cell of
  another arrow lies on that straight line ahead of the head.
- Taking an arrow out never blocks another, so removing whatever is free, again and again,
  clears any solvable level.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from game_solutions.cube_away.shape import WALL, Shape

Cell = Tuple[int, int, int]  # (tile, row, col): a tile is one block face (a cube face for a cube)
STEPS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # (drow, dcol) for up, right, down, left

SHAPE = Shape.cube()  # the shape of the level being played (see set_shape)


def set_shape(shape: Shape) -> None:
    global SHAPE
    SHAPE = shape


def face_axes(fi: int):
    """origin corner, u (col axis), v (row axis), normal of a tile, in model units."""
    return SHAPE.frame(fi)


def cell_point(cell: Cell, n: int) -> np.ndarray:
    return SHAPE.cell_point(cell, n)


def across_edge(cell: Cell, d: int, n: int) -> Cell:
    """The cell past the tile's border in direction d (on the next tile: flat on, up a wall, or
    over an edge)."""
    return SHAPE.across(cell, d, n)[0]

def _linked(g, a, b) -> bool:
    """Neighbouring cells a and b (row, col) of one face joined by a stroke in reading g."""
    (r0, c0), (r1, c1) = sorted([tuple(a), tuple(b)])
    if (r1 - r0, c1 - c0) == (0, 1):
        return bool(g["right"][r0, c0])
    return (r1 - r0, c1 - c0) == (1, 0) and bool(g["down"][r0, c0])


def drop_cells(g, cells, n) -> None:
    """Remove cells (row, col) from reading g, with every link touching them."""
    for r, c in cells:
        g["occ"][r, c] = False
        g["right"][r, c] = g["down"][r, c] = False
        g["edge"][r, c] = False
        if c > 0:
            g["right"][r, c - 1] = False
        if r > 0:
            g["down"][r - 1, c] = False


def _tip(g, r, c, d) -> bool:
    """Ink running off cell (r, c) over the border in direction d is an arrowhead's point (not a
    stroke going on to the next face): it narrows at the border (crossings measured 0.69-1.6
    strokes there, so narrowness alone is unsure), or the cell's end is an arrowhead's width
    (a stroke is one stroke wide; heads 1.8-2.4)."""
    # level 9: a convex edge's light bevel, magnified on a big tile's flattening, thins a crossing
    # stroke there too (0.27 measured): narrow ink at the border is a tip only on a head-wide cell
    if len(g["occ"]) <= 8:
        return g["edgew"][r, c, d] < 1.0 and g["across"][r, c, (d + 2) % 4] >= 1.6
    return g["edgew"][r, c, d] < 0.45 or (g["edgew"][r, c, d] < 1.0 and g["across"][r, c, (d + 2) % 4] >= 1.6)


def _degree(g, r, c) -> int:
    """Links of cell (r, c) to its neighbours on the same tile."""
    n = len(g["occ"])
    return sum(_linked(g, (r, c), (r + dr, c + dc)) for dr, dc in STEPS if 0 <= r + dr < n and 0 <= c + dc < n)


@dataclass
class Arrow:
    cells: List[Cell]                      # path order, from one end to the other
    heads: List[Tuple[Cell, int]] = field(default_factory=list)  # (end cell, direction 0-3 on its face)
    unclear: bool = False                  # an end could not be told apart: read it again
    partial: bool = False                  # runs on into a face not read: its far end is unknown


@dataclass
class Level:
    n: int
    readings: Dict[int, dict]              # face -> faces.read_face result
    arrows: List[Arrow] = field(default_factory=list)
    bad: List[Cell] = field(default_factory=list)  # cells where the reading doesn't add up

    def build(self, joins=frozenset()) -> List[str]:
        """Join the cells into arrows. Returns problems found (empty when the reading is clean).
        joins: pairs of cells across an edge to join although one side read as a tip."""
        n, problems = self.n, []
        maybe = []  # (a, b): ink meeting across an edge, read as a tip on one side
        self.bad = []
        nbrs: Dict[Cell, set] = {}
        open_cells, dangling = set(), set()
        for fi, g in self.readings.items():
            for r in range(n):
                for c in range(n):
                    if g["occ"][r, c]:
                        nbrs.setdefault((fi, r, c), set())
        for fi, g in self.readings.items():
            for r in range(n):
                for c in range(n):
                    a = (fi, r, c)
                    if g["right"][r, c]:
                        nbrs[a].add((fi, r, c + 1)); nbrs[(fi, r, c + 1)].add(a)
                    if g["down"][r, c]:
                        nbrs[a].add((fi, r + 1, c)); nbrs[(fi, r + 1, c)].add(a)
                    for d in range(4):
                        if g["edge"][r, c, d]:
                            # a stroke crosses only where both faces show it at the border; ink
                            # touching one side only is an arrowhead's tip (or a tail) at the edge
                            b = across_edge(a, d, n)
                            gb = self.readings.get(b[0])
                            if gb is None:
                                open_cells.add(a)
                            back = [e for e in range(4) if gb is not None and gb["edge"][b[1], b[2], e]
                                    and across_edge(b, e, n) == a]
                            # nor where either side narrows to an arrowhead's tip at the border
                            # (a tip can meet another arrow's end there); a crossing stroke keeps
                            # its width (measured: crossings 0.76-1.6 strokes, tips 0.06-0.65)
                            tip = _tip(g, r, c, d) or any(_tip(gb, b[1], b[2], e) for e in back)
                            flat = gb is not None and SHAPE.across(a, d, n)[1] == "flat"
                            if (not back and gb is not None and gb["occ"][b[1], b[2]] and not tip
                                    and _degree(g, r, c) < 2 and _degree(gb, b[1], b[2]) < 2):
                                # a stroke-wide run off this side, and the other side's cell right
                                # there ends its stroke too: they're one, though the other side's
                                # reading missed the ink at the border (level 9's 5x5 tiles are
                                # mostly border cells, read a little off on one side or the other)
                                back = [e for e in range(4) if across_edge(b, e, n) == a]
                            if flat:
                                # a seam on one flat side (level 9): the ink is one picture over
                                # both tiles, so widths there only say how exactly each tile was
                                # flattened. Ink meeting across it joins, as inside a tile (an
                                # arrowhead touching a stroke there is cut below, as inside one)
                                tip = False
                            if back and (not tip or (a, b) in joins or (b, a) in joins):
                                nbrs[a].add(b); nbrs[b].add(a)
                            elif back:
                                maybe.append((a, b))
                            elif gb is not None and not tip:
                                dangling.add(a)  # stroke-wide ink runs off, nothing continues it
        # an arrowhead whose tip touches the side of another stroke reads as a link into it (a T):
        # cut the link from the head's side, so the head ends there, blocked by that stroke
        for x in [x for x in nbrs if len(nbrs[x]) > 2]:
            for y in list(nbrs[x]):
                if y[0] == x[0] and len(nbrs[x]) > 2 and len(nbrs[y]) == 2:
                    toward = STEPS.index((x[1] - y[1], x[2] - y[2]))
                    if self.readings[y[0]]["across"][y[1], y[2], (toward + 2) % 4] >= 1.6:
                        nbrs[x].discard(y); nbrs[y].discard(x)
        # the same with the tip at the end of another stroke going off sideways (an L): the head's
        # cell is as wide as a head toward that stroke, its body straight behind it (a bend's
        # corner is wide too, level 9, but its arms turn). Cut there too (level 9)
        for x in list(nbrs):
            for y in list(nbrs[x]):
                z = [w for w in nbrs[x] if w != y]
                if y[0] == x[0] and len(z) == 1 and z[0][0] == x[0]:
                    toward = STEPS.index((y[1] - x[1], y[2] - x[2]))
                    straight = (x[1] - z[0][1], x[2] - z[0][2]) == STEPS[toward]
                    if straight and self.readings[x[0]]["across"][x[1], x[2], (toward + 2) % 4] >= 1.6:
                        nbrs[x].discard(y); nbrs[y].discard(x)
        self.links = nbrs  # the cell graph the arrows come from (kept for diagnosis)
        seen, self.arrows = set(), []
        for start in nbrs:
            if start in seen:
                continue
            comp, stack = [], [start]
            seen.add(start)
            while stack:
                x = stack.pop()
                comp.append(x)
                for y in nbrs[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            ends = [x for x in comp if len(nbrs[x]) == 1]
            if len(comp) > 1 and (len(ends) != 2 or any(len(nbrs[x]) > 2 for x in comp)):
                problems.append(f"arrow at {comp[0]} is not a simple line ({len(comp)} cells, {len(ends)} ends)")
                self.bad += [x for x in comp if len(nbrs[x]) != 2]
                continue
            path = self._walk(ends[0] if ends else comp[0], nbrs)
            arrow = Arrow(path, partial=any(x in open_cells for x in path))
            for end, nxt in ((path[0], path[1] if len(path) > 1 else None), (path[-1], path[-2] if len(path) > 1 else None)):
                if nxt is None:
                    break
                away = self._away(end, nxt)
                if end in dangling:  # a stroke going on that the other face doesn't show: doubtful
                    arrow.unclear = True
                    self.bad.append(end)
                w = self.readings[end[0]]["across"][end[1], end[2], (away + 2) % 4]
                # measured: heads 1.8-2.4 strokes wide, tails 0.4-1.12 (a 1.4 "head" once was a tail)
                if w >= 1.6:
                    arrow.heads.append((end, away))
                elif w > 1.25:
                    arrow.unclear = True
                    self.bad.append(end)
                if len(path) == 1:
                    break
            if not arrow.heads and not arrow.partial:
                problems.append(f"arrow at {path[0]} has no head")
                self.bad += [path[0], path[-1]]
            self.arrows.append(arrow)
        # ink meeting across an edge where one side read as a tip, joining two arrows with no
        # head at all: a stroke going on whose width the slant misread (level 8). Join them.
        if not joins:
            headless = {x for a in self.arrows if not a.heads and not a.partial for x in (a.cells[0], a.cells[-1])}
            more = {(a, b) for a, b in maybe if a in headless and b in headless}
            if more:
                return self.build(frozenset(more))
        return problems

    def edge_twins(self) -> List[Tuple[Cell, Cell]]:
        """Pairs of border cells facing each other across an edge, each on a stroke running along
        that edge: one stroke read on both faces (seen slanted, the next face's stroke sits just
        past the edge, and a pose a little off draws it into this face). One of each pair is
        not there; only the screen can tell which."""
        n, out = self.n, []
        for fi, g in self.readings.items():
            for r in range(n):
                for c in range(n):
                    if not g["occ"][r, c]:
                        continue
                    for d, (dr, dc) in enumerate(STEPS):
                        if 0 <= r + dr < n and 0 <= c + dc < n:
                            continue  # (r, c) isn't at the border on that side
                        y = across_edge((fi, r, c), d, n)
                        gb = self.readings.get(y[0])
                        if gb is None or y < (fi, r, c) or not gb["occ"][y[1], y[2]]:
                            continue
                        # along the edge: a link sideways on both faces
                        along = [(r + a, c + b) for a, b in (STEPS[(d + 1) % 4], STEPS[(d + 3) % 4])]
                        if any(0 <= a < n and 0 <= b < n and _linked(g, (r, c), (a, b)) and
                               _linked(gb, y[1:], across_edge((fi, a, b), d, n)[1:])
                               for a, b in along):
                            out.append(((fi, r, c), y))
        return out

    def _walk(self, start: Cell, nbrs) -> List[Cell]:
        path, prev = [start], None
        while True:
            nxt = [y for y in nbrs[path[-1]] if y != prev]
            if not nxt:
                return path
            prev = path[-1]
            path.append(nxt[0])

    def _away(self, end: Cell, nxt: Cell) -> int:
        """Direction (0-3, on end's face) pointing away from the neighbour nxt."""
        fi, r, c = end
        if nxt[0] == fi:
            toward = STEPS.index((nxt[1] - r, nxt[2] - c))
        else:  # the neighbour is past an edge: the head points away from that edge
            toward = next(d for d in range(4) if across_edge(end, d, self.n) == nxt)
        return (toward + 2) % 4

    # ---- rules -------------------------------------------------------------------------------
    def ray(self, head: Cell, d: int) -> List[Cell]:
        """Cells the head passes over before it leaves the shape: straight on over its tile and
        any tile flat beyond; WALL last when a block's wall stands in the way (see Shape.ray)."""
        return SHAPE.ray(head, d, self.n)

    def exits(self, arrow: Arrow, occupied: Dict[Cell, int], me: int) -> Optional[List[Tuple[Cell, int]]]:
        """Every head's way out (head, direction), when all of them are clear; else None. An
        arrow with two or more heads goes only when all its heads are free (later levels; and if
        one free head were enough, waiting for all is still safe). A tail misread as a head
        (level 6) then only makes it wait longer, never a wrong tap."""
        out = []
        for head, d in arrow.heads:
            if any(x == WALL or occupied.get(x, me) != me for x in self.ray(head, d)):
                return None
            out.append((head, d))
        return out or None

    def blockers(self, arrow: Arrow, occupied: Dict[Cell, int], me: int) -> set:
        """What stands in the way of the arrow's heads: arrow indices, -1 for ink that isn't
        part of a clean arrow, -2 for a wall. The edges of the graph of which arrow waits for which."""
        return {-2 if x == WALL else occupied[x] for h, d in arrow.heads for x in self.ray(h, d)
                if x == WALL or occupied.get(x, me) != me}

    def plan(self) -> Optional[List[int]]:
        """An order to tap all arrows in, or None if some can never leave (a misreading)."""
        occupied = {x: i for i, a in enumerate(self.arrows) for x in a.cells}
        left, order = set(range(len(self.arrows))), []
        while left:
            free = [i for i in sorted(left) if self.exits(self.arrows[i], occupied, i)]
            if not free:
                return None
            for i in free:
                order.append(i)
                left.discard(i)
                for x in self.arrows[i].cells:
                    occupied.pop(x, None)
        return order
