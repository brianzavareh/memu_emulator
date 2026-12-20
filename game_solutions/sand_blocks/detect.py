"""Read a Sand Blocks screen: the pit grid, the pits (colour + cells) and the sand colour that
sits lowest in the glass above each column."""
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Hue (degrees) of each colour seen so far; new colours get added here as levels bring them.
# Hue (degrees) of each colour seen so far, from sand and pit borders; new colours get added
# here as levels bring them.
HUES = {"red": 0, "orange": 28, "yellow": 55, "green": 135, "cyan": 190, "blue": 215,
        "purple": 268, "pink": 300}
_NAMES = list(HUES)
_H = np.array(list(HUES.values()), float)
CHECKER = np.array([[37, 37, 96], [47, 41, 115]])  # the two shades of an empty cell


@dataclass
class Grid:
    x0: float   # left edge of column 0
    y0: float   # top edge of row 0
    cw: float   # column pitch (px)
    ch: float   # row pitch (px)
    rows: int
    cols: int
    glass: frozenset = frozenset()  # cells the glass reaches down into (stepped glasses): no pit goes there
    walls: frozenset = frozenset()  # wall cells seen at the level's start: walls stay (a pit's shadow can hide a wall's end)

    def center(self, r: float, c: float) -> Tuple[float, float]:
        return self.x0 + (c + 0.5) * self.cw, self.y0 + (r + 0.5) * self.ch

    def top(self, c: int) -> int:
        """First pit row of column c: right under the top glass."""
        return self.spouts()[c][0]

    def spouts(self) -> List[Tuple[int, int]]:
        """Cells right under glass, where pits fill: column c's spout under the top glass at index c,
        then those under glasses lower in the board (from level 18). Board.sand etc. use this order."""
        sp = self.__dict__.get("_spouts")
        if sp is None:  # called a lot by the planner
            sp = []
            for c in range(self.cols):
                r = 0
                while (r, c) in self.glass:
                    r += 1
                sp.append((r, c))
            sp += sorted((r + 1, c) for r, c in self.glass
                         if (r + 1, c) not in self.glass and r + 1 < self.rows and (r + 1, c) not in sp)
            self.__dict__["_spouts"] = sp
            self.__dict__["_spout"] = {rc: k for k, rc in enumerate(sp)}
        return sp

    def spout(self, r: int, c: int) -> Optional[int]:
        """Index of the spout at cell (r, c), None if no glass pours there."""
        self.spouts()
        return self._spout.get((r, c))


@dataclass(frozen=True)
class Pit:
    color: str
    cells: frozenset  # {(r, c)}
    axis: str = ""    # "h": a white double arrow, slides only sideways; "v": only up and down (from level 18)


@dataclass
class Board:
    grid: Grid
    pits: List[Pit]
    sand: List[Optional[str]]          # lowest sand colour over each spout (Grid.spouts; None: no sand)
    colors_left: Dict[str, int] = field(default_factory=dict)  # sand pixels per colour in the glass
    blocked: frozenset = frozenset()   # cells no pit can enter: lane walls, numbered ice blocks
    grains: List[frozenset] = field(default_factory=list)  # per column: colours of any grains at the bottom (stray dots too)
    started: frozenset = frozenset()   # cell sets of the pits that have begun filling (label past 0%)
    amounts: List[Dict[str, int]] = field(default_factory=list)  # per column: sand pixels of each colour above it
    avoid: frozenset = frozenset()     # pit cell sets that drags failed to reach twice: plan around them
    recent: frozenset = frozenset()    # cell sets where the last few drags left pits: moving them again costs
    pools: list = field(default_factory=list)  # glasses lower in the board (Pool)
    reveals: list = field(default_factory=list)  # pits still under ice, known from an earlier play: (pits to finish first, Pit)

    def matrix(self) -> List[str]:
        """The board as rows of text: '#' glass, 'X' wall or ice, '.' empty, else the pit's colour initial
        (capital while it sits under its own sand and fills). Sand colours on top."""
        g = self.grid
        rows = [["#" if (r, c) in g.glass else "X" if (r, c) in self.blocked else "."
                 for c in range(g.cols)] for r in range(g.rows)]
        for p in self.pits:
            filling = any(g.spout(r, c) is not None and self.sand[g.spout(r, c)] == p.color for r, c in p.cells)
            for r, c in p.cells:
                rows[r][c] = p.color[0].upper() if filling else p.color[0]
        return ["".join((s or " ")[0] for s in self.sand)] + ["".join(r) for r in rows]


def names_of(px: np.ndarray, allowed=None) -> np.ndarray:
    """Colour name of each RGB pixel (..., 3), '' where it isn't a bright, saturated colour
    (dark pit insides, the glass, the light frame).
    allowed: only these names (the board's pit colours): a pixel blended from two grains (red and
    yellow read orange) goes to the nearer allowed hue, within 35 degrees."""
    f = px.astype(float) / 255
    mx, mn = f.max(-1), f.min(-1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    d = np.maximum(mx - mn, 1e-6)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    h = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    ok = (mx >= 0.65) & (s >= 0.5) & ~((h > 225) & (h < 260) & (s < 0.62))  # lavender frame
    diff = np.abs(h[..., None] - _H)
    diff = np.minimum(diff, 360 - diff)
    if allowed is not None:
        diff = diff + np.array([0 if n in allowed else 999 for n in _NAMES])
        ok &= diff.min(-1) < 35
    idx = diff.argmin(-1)
    out = np.array(_NAMES)[idx]
    # the purple backdrop is a duller purple than purple sand (s ~1) or a purple pit border (v 1)
    ok &= ~((out == "purple") & (s < 0.9) & (mx < 0.95))
    # white/grey sand and pits (from level 9): light and colourless; the frame's light lip is lavender (s > 0.27)
    white = (mx >= 0.6) & (s < 0.18)
    # dark teal sand and pits (from level 18): too dark for the rule above; dark pit insides are darker
    teal = (mx >= 0.38) & (mx < 0.65) & (s >= 0.7) & (h > 150) & (h < 185) & (allowed is None or "teal" in allowed)
    return np.where(white, "white", np.where(ok, out, np.where(teal, "teal", "")))


def color_name(rgb) -> Optional[str]:
    return str(names_of(np.asarray(rgb, float))) or None


def _majority(names: np.ndarray, least: int) -> Optional[str]:
    names = names[names != ""]
    if len(names) < least:
        return None
    v, n = np.unique(names, return_counts=True)
    return str(v[n.argmax()])


def _spans(idx: np.ndarray, gap: int = 4) -> List[Tuple[int, int]]:
    """(first, last) of each run of consecutive indexes."""
    out, start = [], None
    for i, v in enumerate(idx):
        if start is None:
            start = v
        if i == len(idx) - 1 or idx[i + 1] - v > gap:
            out.append((int(start), int(v)))
            start = None
    return out


def _runs(idx: np.ndarray, gap: int = 4) -> List[float]:
    """Centres of runs of consecutive indexes."""
    return [(a + b) / 2 for a, b in _spans(idx, gap)]


def _pitch(lines: List[float], lo: float = 60) -> Optional[float]:
    d = [b - a for a, b in zip(lines, lines[1:]) if b - a >= lo]
    if not d:
        return None
    base = min(d)
    k = [round(x / base) for x in d]
    return sum(d) / sum(k)


def _board_boxes(a: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """(left, top, right, bottom) of each board's cell area, from the light frames (some levels
    stack two boards, each with its own glass): the thick lip under a grid, the glass's lower lip
    above it (cells start ~28 px below that) and the side walls."""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lip = (r > 95) & (g > 95) & (b > 185) & (b - r > 50)
    m = lip[:, 150:650].mean(1)
    bands = _spans(np.where(m > 0.5)[0], 3)
    if not bands:
        return []
    full = 0.9 * m[bands[0][0]:bands[0][1] + 1].max()
    boxes, prev = [], 0
    for bottom, end in [sp for sp in bands if 15 <= sp[1] - sp[0] <= 40 and sp[0] > 300  # a wall bar is thicker (level 22)
                        and m[sp[0]:sp[1] + 1].max() > 0.8 * full]:  # lane walls' tops are half as wide
        # the glass lip spans the board (as wide as the top band); lane walls' tops inside the grid don't
        above = [sp for sp in bands if prev < sp[0] and sp[1] < bottom - 60 and m[sp[0]:sp[1] + 1].max() > full]
        if not above:
            continue  # the top edge of the next board's frame, not a bottom
        top = above[-1][1] + 28
        walls = []
        for y in range(top + 10, bottom - 10, 7):
            sp = [w for w in _spans(np.where(lip[y])[0], 2) if w[1] - w[0] >= 4]
            if len(sp) >= 2:
                walls.append((sp[0][1] + 1, sp[-1][0]))
        if walls:  # the widest extent seen twice: some boards narrow towards the bottom
            ls, rs = [w[0] for w in walls], [w[1] for w in walls]
            boxes.append((min(v for v in ls if ls.count(v) > 1 or ls.count(v - 1) or ls.count(v + 1)) if len(ls) > 1 else ls[0], top,
                          max(v for v in rs if rs.count(v) > 1 or rs.count(v - 1) or rs.count(v + 1)) if len(rs) > 1 else rs[0], bottom))
        prev = end
    return boxes


def _board_box(a: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    boxes = _board_boxes(a)
    return boxes[-1] if boxes else None


def _empty_cell_pitch(a: np.ndarray, box) -> Optional[float]:
    """Column pitch from the empty cells' widths (they sit ~6 px apart): for boards with too few
    empty cells in a row to show groove lines, where big blocks (2-wide ice) fool edge counting."""
    import cv2
    left, top, right, bottom = box
    reg = a[top - 40:bottom, left:right]
    m = (np.min([np.abs(reg - c).sum(-1) for c in CHECKER], 0) < 30).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(m)
    w = [cw for _, _, cw, ch, ar in st[1:] if ar > 800 and 0.6 < cw / ch < 1.6]
    return float(np.median(w)) + 6 if w else None


def find_grids(a: np.ndarray) -> List[Grid]:
    """Every board on screen, top first (from level 11 some levels have two), glass cells read."""
    grids = [g for g in (find_grid(a, box) for box in _board_boxes(a)) if g is not None]
    return [replace(g, glass=find_glass(a, g) - find_blocked(a, g), walls=find_blocked(a, g, ice=False))
            for g in grids]  # bright ice isn't glass


def find_grid(a: np.ndarray, box=None) -> Optional[Grid]:
    box = box or _board_box(a)
    if box is None:
        return None
    left, top, right, bottom = box
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    groove = (r < 32) & (g < 32) & (b > 50) & (b < 90)   # dark lines between empty cells
    # lines are 3+ px wide; big pits can hide most of a line, so a low bar plus the width test
    spans = [(left + x0, left + x1) for x0, x1 in _spans(np.where(groove[top:bottom, left:right].sum(0) > 50)[0])
             if x1 - x0 >= 2]  # inside the frame: dark edges outside it aren't grooves
    cw = _pitch([(x0 + x1) / 2 for x0, x1 in spans]) if len(spans) >= 2 else None
    # the empty cells' own width decides when seen: lane walls' shadows look like grooves (level 20)
    cw = _empty_cell_pitch(a, box) or cw
    if cw:
        cols = round((right - left) / cw)
    else:
        # a packed board: the column count whose every boundary shows an edge somewhere
        gx = np.abs(np.diff(a[top:bottom, left:right].astype(float).sum(2), axis=1)).sum(0)
        def energy(n):
            w = (right - left) / n
            return min(gx[max(0, int(k * w) - 3):int(k * w) + 3].max() for k in range(1, n))
        cols = max(range(3, 11), key=energy)
    cw = (right - left) / cols
    inner = groove[top:bottom, left + 8:right - 8]
    hl = [top + (y0 + y1) / 2 for y0, y1 in _spans(np.where(inner.sum(1) > 50)[0]) if y1 - y0 >= 2]
    ch = _pitch(hl) or cw * 0.973
    ch /= max(1, round(ch / (cw * 0.973)))  # only every other line seen
    y0 = top
    if hl:  # snap the top to the row lines' phase
        y0 = hl[0] - round((hl[0] - top) / ch) * ch
    rows = round((bottom - y0) / ch)  # the bottom row is partly hidden under the lip
    return Grid(left, y0, cw, ch, rows, cols)


def empty_cells(a: np.ndarray, grid: Grid) -> int:
    q = int(min(grid.cw, grid.ch) * 0.3)
    n = 0
    for rr in range(grid.rows):
        for cc in range(grid.cols):
            x, y = map(int, grid.center(rr, cc))
            p = np.median(a[y - q:y + q, x - q:x + q].reshape(-1, 3), 0)
            n += np.abs(CHECKER - p).sum(1).min() < 30
    return n


def cell_color(a: np.ndarray, grid: Grid, rc) -> Optional[str]:
    """One cell, quickly: None when empty, else the colour of what's on it (as read_pits names
    cells: by the raised pit face). For checking a drag landed, not for reading a board."""
    q = int(min(grid.cw, grid.ch) * 0.3)
    x, y = map(int, grid.center(*rc))
    p = np.median(a[y - q:y + q, x - q:x + q].reshape(-1, 3), 0)
    if np.abs(CHECKER - p).sum(1).min() < 30:
        return None
    y = int(y - 0.2 * grid.ch)
    hx, hy = int(grid.cw * 0.42), int(grid.ch * 0.42)
    return _majority(names_of(a[y - hy:y + int(hy * 0.6), x - hx:x + hx]).ravel(), 40)


def find_blocked(a: np.ndarray, grid: Grid, ice: bool = True) -> frozenset:
    """Lane walls (from level 10: cells mostly covered by the frame's light lip colour) and ice
    blocks (a big white number on light blue, counting down one per finished pit; gone at 0)."""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lip = (r > 95) & (g > 95) & (b > 185) & (b - r > 50)
    white = a.min(-1) > 215
    out = set()
    for rr in range(grid.rows):
        # the frame's side walls at this row: some boards narrow towards the bottom (level 12)
        sp = [w for w in _spans(np.where(lip[int(grid.center(rr, 0)[1])])[0], 2) if w[1] - w[0] >= 4]
        inside = (sp[0][1], sp[-1][0]) if len(sp) >= 2 else (0, a.shape[1])
        for cc in range(grid.cols):
            x, y = grid.center(rr, cc)
            if not inside[0] < x < inside[1]:
                out.add((rr, cc))
                continue
            w = int(grid.cw * 0.45)
            if lip[int(y - w):int(y + w), int(x - w):int(x + w)].mean() > 0.5:
                out.add((rr, cc))
                continue
            if not ice:
                continue
            y -= 0.2 * grid.ch  # drawn raised like pits
            w = int(grid.cw * 0.25)
            # shortcut: a white pit full of white sand may read as ice; check pit borders if that bites
            win = a[int(y - w):int(y + w), int(x - w):int(x + w)]
            # ice: a number on it (white), or (wide ice, number between cells) its plain sky blue
            wh = white[int(y - w):int(y + w), int(x - w):int(x + w)]
            rest = win[~wh].mean(0) if (~wh).any() else np.zeros(3)
            # (blue sand under white waves in a glass picture has a dark red channel: level 22)
            if (wh.mean() > 0.12 and rest[2] - rest[0] > 60 and rest[0] > 55) or \
                    (wh.mean() < 0.1 and np.abs(win.reshape(-1, 3).mean(0) - (90, 198, 240)).max() < 35):
                out.add((rr, cc))
    return frozenset(out)


def read_pits(a: np.ndarray, grid: Grid, blocked: frozenset = frozenset()) -> List[Pit]:
    """Pits are named by their bright border (and sand once filling): their dark insides of
    close hues (cyan/blue) are not told apart reliably."""
    inside, name = {}, {}
    q = int(min(grid.cw, grid.ch) * 0.3)
    raise_ = 0.2 * grid.ch  # pits are drawn raised: their faces sit higher than their cells

    def center(rc):
        x, y = grid.center(*rc)
        return x, y - raise_

    for rr in range(grid.rows):
        for cc in range(grid.cols):
            x, y = map(int, grid.center(rr, cc))
            p = np.median(a[y - q:y + q, x - q:x + q].reshape(-1, 3), 0)
            if (rr, cc) in grid.glass or (rr, cc) in blocked or np.abs(CHECKER - p).sum(1).min() < 30:
                continue
            y = int(y - raise_)
            p = np.median(a[y - q:y + q, x - q:x + q].reshape(-1, 3), 0)
            inside[(rr, cc)] = p
            hx, hy = int(grid.cw * 0.42), int(grid.ch * 0.42)  # not the neighbours' borders
            # the pit below shows its raised top edge in the lower part of this cell: skip that
            nm = names_of(a[y - hy:y + int(hy * 0.6), x - hx:x + hx]).ravel()
            name[(rr, cc)] = _majority(nm[nm != "white"], 40) or _majority(nm, 40)  # arrow pits: white on colour
    # a cell with no border of its own (the middle of a big pit) joins a neighbour that looks alike
    for rc in [k for k, v in name.items() if v is None]:
        for nb in ((rc[0] + 1, rc[1]), (rc[0] - 1, rc[1]), (rc[0], rc[1] + 1), (rc[0], rc[1] - 1)):
            if name.get(nb) and np.abs(inside[nb] - inside[rc]).sum() < 40:
                name[rc] = name[nb]
                break
    def bright(x0, y0, x1, y1):
        return (names_of(a[int(y0):int(y1), int(x0):int(x1)]) != "").mean()

    white = label_white(a)
    label = lambda rc: has_label(white, grid, rc)

    def joined(p, q):
        """Two touching cells of one colour are one pit unless pit borders run between them or
        the later cell has its own fill label. (Without labels, two filling pits side by side
        still read as one: sand fills the gap test.)"""
        if label(max(p, q)):
            return False
        (x, y), (u, v) = center(p), center(q)
        w = 0.25 * min(grid.cw, grid.ch)
        if max(bright(x - w, y - w, x + w, y + w), bright(u - w, v - w, u + w, v + w)) > 0.3:
            return True
        mx_, my_ = (x + u) / 2, (y + v) / 2
        if p[0] == q[0]:   # side by side: a vertical strip on the shared edge
            return bright(mx_ - 10, my_ - w, mx_ + 10, my_ + w) < 0.25
        return bright(mx_ - w, my_ - 10, mx_ + w, my_ + 10) < 0.25

    pits, seen = [], set()
    for start, nm in name.items():
        if start in seen or nm is None:
            continue
        comp, stack = set(), [start]
        seen.add(start)
        while stack:
            rc = stack.pop()
            comp.add(rc)
            for nb in ((rc[0] + 1, rc[1]), (rc[0] - 1, rc[1]), (rc[0], rc[1] + 1), (rc[0], rc[1] - 1)):
                if nb not in seen and name.get(nb) == nm and joined(rc, nb):
                    seen.add(nb)
                    stack.append(nb)
        pits += [Pit(nm, cells) for cells in _split_by_labels(comp, {rc for rc in comp if label(rc)})]
    # every pit shows its label at its top-left cell: regroup touching same-colour pieces by their
    # labels (sand texture in a big filling pit can look like a border, or hide one)
    out, done = [], set()
    for p in pits:
        if p.cells in done:
            continue
        group, stack = [p], [p]
        done.add(p.cells)
        while stack:
            q = stack.pop()
            nbs = {(r + dr, c + dc) for r, c in q.cells for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))}
            for o in pits:
                if o.cells not in done and o.color == q.color and o.cells & nbs:
                    done.add(o.cells)
                    group.append(o)
                    stack.append(o)
        cells = set().union(*(q.cells for q in group))
        seeds = {rc for rc in cells if label(rc)}
        if len(group) == 1 or not seeds:
            out += group
        else:
            out += [Pit(p.color, part) for part in _split_by_labels(cells, seeds)]
    return out


def _split_by_labels(comp: set, seeds: set) -> List[frozenset]:
    """One colour area holding several fill labels is several pits (a filling pit's sand hides the
    borders between them): grow a rectangle from each label (its top-left cell), rightwards then
    down, and give any cell left over to a touching pit, a side neighbour first."""
    if len(seeds) < 2:
        return [frozenset(comp)]
    owner = {rc: k for k, rc in enumerate(sorted(seeds))}
    free = lambda rc: rc in comp and rc not in owner
    spans = []
    for k, (r, c) in enumerate(sorted(seeds)):  # every label's top row first: a tall pit growing
        span = [c]                               # down must not take a wider pit's top row (level 19)
        while free((r, span[-1] + 1)):
            span.append(span[-1] + 1)
            owner[(r, span[-1])] = k
        spans.append((r, span))
    for k, (r, span) in enumerate(spans):
        while all(free((r + 1, x)) for x in span):
            r += 1
            for x in span:
                owner[(r, x)] = k
    left = [rc for rc in sorted(comp) if rc not in owner]
    size = lambda k: sum(1 for v in owner.values() if v == k)
    while left:
        for rc in list(left):
            nbs = [owner[nb] for nb in ((rc[0], rc[1] - 1), (rc[0], rc[1] + 1), (rc[0] - 1, rc[1]), (rc[0] + 1, rc[1]))
                   if nb in owner]
            if nbs:  # to the smaller touching pit: an L's label can sit in its foot (level 22)
                owner[rc] = min(nbs, key=size)
                left.remove(rc)
    return [frozenset(rc for rc, k in owner.items() if k == i) for i in range(len(seeds))]


def read_sand(a: np.ndarray, grid: Grid, white: bool = True, colors=None):
    """Scan up from each glass bottom (per spout: a stepped glass reaches into the grid) for the
    first sand grains above each column; also every colour with a few grains in the column's lowest
    band (stray dots left after a colour drained: a nearly full pit needs exactly those).
    colors: the board's pit colours; the stray dots and amounts are named among those only."""
    counts: Dict[str, int] = {}
    sand, grains, amounts = [], [], []
    lip = (a[..., 0] > 95) & (a[..., 1] > 95) & (a[..., 2] > 185) & (a[..., 2] - a[..., 0] > 50)
    for k, (r, c) in enumerate(grid.spouts()):
        # between the glass's light frame lines: its floor (~26-40 px above the cells; the last dots
        # lie right on it) and its top (above it: the timer bar and the hard level's red/yellow badge)
        strip = lip[:, int(grid.x0 + (c + 0.2) * grid.cw):int(grid.x0 + (c + 0.8) * grid.cw)].mean(1) > 0.6
        guess = int(grid.y0 + r * grid.ch) - 33
        y_hi = next((y for y in range(guess - 12, guess + 12) if strip[y]), guess)
        y_lo = next((y + 1 for y in range(y_hi - 4, 120, -1) if strip[y]), max(150, int(grid.y0) - 365))
        if k >= grid.cols:  # a glass lower in the board: just its own cells
            r0 = r - 1
            while (r0 - 1, c) in grid.glass:
                r0 -= 1
            y_lo = max(y_lo, int(grid.y0 + (r0 - 0.4) * grid.ch))
        x0 = int(grid.x0 + c * grid.cw + grid.cw * 0.3)
        x1 = int(grid.x0 + (c + 1) * grid.cw - grid.cw * 0.3)
        names = names_of(a[y_lo:y_hi, x0:x1])
        if not white:
            names[names == "white"] = ""
        for nm, n in zip(*np.unique(names[names != ""], return_counts=True)):
            counts[str(nm)] = counts.get(str(nm), 0) + int(n)
        found = None
        for y in range(names.shape[0] - 1, -1, -1):
            found = _majority(names[y], 3)
            if found:  # the lowest grains, by the majority of a short band (the floor's shade shifts hues a little)
                found = _majority(names[max(0, y - 12):y + 1].ravel(), 3)
                break
        sand.append(found)
        # the band just above the lowest grains (whole cell width: dots sit anywhere)
        wide = names_of(a[y_lo:y_hi, int(grid.x0 + c * grid.cw) + 4:int(grid.x0 + (c + 1) * grid.cw) - 4], colors)
        if not white:
            wide[wide == "white"] = ""
        rows = np.where((wide != "").sum(1) > 0)[0]
        band = wide[max(0, rows[-1] - 8):rows[-1] + 1] if len(rows) else wide[:0]  # grains touching the bottom: only those can pour
        v, n = np.unique(band[band != ""], return_counts=True)
        grains.append(frozenset(str(k) for k, m in zip(v, n) if m >= 4))  # fewer: blended edges between colours
        v, n = np.unique(wide[wide != ""], return_counts=True)
        amounts.append({str(k): int(m) for k, m in zip(v, n)})
    return sand, counts, grains, amounts


@dataclass
class Pool:
    """A glass lower in the board (level 22). Its sand as layers from the bottom up (colour,
    thickness in cell heights); sand above falls down as any of it drains. The cells touching
    it, each with the heights (cell heights above the sand's floor) of its opening. Only the
    grains at the bottom of an opening come out (level 22, try 4: a yellow pit beside a row whose
    opening starts in red got 11% and stopped): under it the bottom layer, beside it the layer
    at the foot of that row."""
    touch: dict
    layers: list
    cells: frozenset = frozenset()
    lip: float = 0.42  # the sand's floor over the bottom row's lower edge (cell heights)
    picture: tuple = ()  # its sand as rows of colour letters, SUB per cell (picture_of), for Bot Studio

    def exposed(self, cell, th=None):
        """(layer index, sand above the opening's foot in it) a pit on the cell drains now, or None
        (th: the layers' thicknesses, default as read)."""
        if cell not in self.touch:
            return None
        lo, y = self.touch[cell][0], 0.0
        for i, t in enumerate(th or [t for _, t in self.layers]):
            if t > 0.005 and y + t > lo + 1e-6:  # (thinner: crumbs a full pit left, they don't block)
                return i, y + t - max(y, lo)
            y += max(t, 0)
        return None  # the sand is below the opening

    def gives(self, cell, th=None) -> set:
        """Colours a pit on the cell takes now."""
        e = self.exposed(cell, th)
        return {self.layers[e[0]][0]} if e else set()


def pool_touch(cells, rows: int, cols: int, closed, lip: float = 0.42) -> dict:
    """Cells touching a glass in the board and the heights each pours from (see Pool).
    closed: cells no pit can be on (glass, walls). lip: the glass floor's height over its
    bottom row's lower edge, in cell heights (0.42 on level 22)."""
    r1 = max(r for r, _ in cells)
    touch = {}
    for r, c in cells:
        for rc in ((r, c + 1), (r, c - 1)):
            if rc not in cells and rc not in closed and 0 <= rc[1] < cols:
                touch[rc] = (max(0.0, r1 - r - lip), r1 - r + 1 - lip)
        rc = (r + 1, c)
        if rc not in cells and rc not in closed and rc[0] < rows:
            touch[rc] = (max(0.0, r1 - r), max(0.0, r1 - r) + 0.03)
    return touch


SUB = 8  # a glass's sand picture: grains per cell side
CHAR = {"red": "r", "orange": "o", "yellow": "y", "green": "g", "cyan": "c", "blue": "b", "purple": "p",
        "pink": "k", "white": "w", "teal": "t"}
NAME = {v: k for k, v in CHAR.items()}


def layers_of(cnt: np.ndarray, cols: list, unit: float):
    """Sand layers from the bottom up as (colour, thickness in cells), from colour counts per
    row (rows top-down: cnt[row, colour]; unit: rows per cell), and the index of the bottom
    sand row. A colour with a few grains spread through another (level 22's red stars in
    yellow) is a layer at its middle height, splitting the other."""
    width = max(1, np.percentile(cnt.sum(1), 95)) if cols else 1
    rows = [y for y in range(len(cnt) - 1, -1, -1) if cnt[y].sum() >= 0.3 * width]  # bottom up
    layers, seg = [], []
    for y in rows + [None]:  # runs of rows with the same main colour
        if y is not None and (not seg or cnt[y].argmax() == cnt[seg[0]].argmax()):
            seg.append(y)
            continue
        if seg:
            m = cnt[seg[0]].argmax()
            tot = cnt[seg].sum(0)
            cuts = sorted((float(np.average(range(len(seg)), weights=cnt[seg, j])), j)
                          for j in range(len(cols)) if j != m and tot[j] >= 0.05 * tot.sum())
            lo = 0
            for h, j in cuts:  # the main colour below this one's middle, then this one
                layers += [(cols[m], cnt[seg[lo:int(h)], m].sum() / width), (cols[j], tot[j] / width)]
                lo = int(h)
            layers.append((cols[m], cnt[seg[lo:], m].sum() / width))
        seg = [y] if y is not None else []
    merged = []
    for c, t in layers:
        if t < 0.04 * unit:
            continue  # a wavy border between two layers
        if merged and merged[-1][0] == c:
            merged[-1] = (c, merged[-1][1] + t)
        else:
            merged.append((str(c), float(t)))
    return [(c, t / unit) for c, t in merged], (rows[0] if rows else len(cnt))


def picture_of(names: np.ndarray, nr: int, nc: int) -> tuple:
    """A glass's sand as rows of colour letters (CHAR, '.' none), SUB per cell side, from the
    colour names of its pixels (nr x nc cells): each grain is its pixels' main colour."""
    h, w = names.shape
    out = []
    for i in range(nr * SUB):
        row = ""
        for j in range(nc * SUB):
            blk = names[i * h // (nr * SUB):(i + 1) * h // (nr * SUB), j * w // (nc * SUB):(j + 1) * w // (nc * SUB)]
            v, n = np.unique(blk[blk != ""], return_counts=True)
            row += CHAR.get(str(v[n.argmax()]), ".") if len(v) and n.max() >= 0.4 * blk.size else "."
        out.append(row)
    return tuple(out)


def picture_layers(pic) -> Tuple[list, float]:
    """(layers, lip) of a sand picture (see picture_of), as read_pools gives them."""
    cols = sorted(set("".join(pic)) - {"."})
    cnt = np.array([[row.count(c) for c in cols] for row in pic]).reshape(len(pic), len(cols))
    layers, bottom = layers_of(cnt, [NAME[c] for c in cols], SUB)
    return layers, (len(pic) - 1 - bottom) / SUB


def read_pools(a: np.ndarray, grid: Grid, colors) -> List[Pool]:
    """Each glass lower in the board (not hanging from the top) as a Pool, colours among colors,
    with its sand picture."""
    mid = {rc for rc in grid.glass if rc[0] > 0 and not all((r, rc[1]) in grid.glass for r in range(rc[0]))}
    out = []
    while mid:
        comp, stack = set(), [mid.pop()]
        while stack:
            rc = stack.pop()
            comp.add(rc)
            for nb in ((rc[0] + 1, rc[1]), (rc[0] - 1, rc[1]), (rc[0], rc[1] + 1), (rc[0], rc[1] - 1)):
                if nb in mid:
                    mid.discard(nb)
                    stack.append(nb)
        r0, r1 = min(r for r, _ in comp), max(r for r, _ in comp)
        c0, c1 = min(c for _, c in comp), max(c for _, c in comp)
        ya = int(grid.y0 + (r0 - 0.25) * grid.ch)
        names = names_of(a[ya:int(grid.y0 + (r1 + 1) * grid.ch - 20),
                           int(grid.x0 + c0 * grid.cw) + 4:int(grid.x0 + (c1 + 1) * grid.cw) - 4], colors)
        cols = sorted(set(np.unique(names)) - {""})
        cnt = np.stack([(names == c).sum(1) for c in cols], 1) if cols else np.zeros((len(names), 0))
        layers, bottom = layers_of(cnt, cols, grid.ch)
        lip = max(0.0, (grid.y0 + (r1 + 1) * grid.ch - (ya + bottom)) / grid.ch)
        pic = picture_of(names_of(a[int(grid.y0 + r0 * grid.ch):int(grid.y0 + (r1 + 1) * grid.ch),
                                    int(grid.x0 + c0 * grid.cw):int(grid.x0 + (c1 + 1) * grid.cw)], colors),
                         r1 - r0 + 1, c1 - c0 + 1)
        out.append(Pool(pool_touch(comp, grid.rows, grid.cols, grid.glass | grid.walls, lip),
                        layers, frozenset(comp), lip, pic))
    return out


def started_pits(a: np.ndarray, grid: Grid, pits: List["Pit"]) -> frozenset:
    """Pits whose fill label reads past 0% ("0%" is two characters wide, "37%" three)."""
    white = label_white(a)
    return frozenset(p.cells for p in pits if _begun(white, grid, _label_cell(white, grid, p)))


def _label_cell(white: np.ndarray, grid: Grid, p: "Pit"):
    """The cell showing the pit's fill label: its top-left one, except in some shapes (an L's foot, level 19)."""
    return next((rc for rc in sorted(p.cells) if has_label(white, grid, rc)), min(p.cells))


def _begun(white: np.ndarray, grid: Grid, rc) -> bool:
    r, c = rc
    reg = white[_label_rows(grid, r), int(grid.x0 + (c + 0.05) * grid.cw):int(grid.x0 + (c + 0.6) * grid.cw)]
    cols = np.where(reg.any(0))[0]
    return bool(len(cols)) and cols.max() - cols.min() + 1 > 0.31 * grid.cw  # 0%: ~24 px of a 94 px cell, 37%: ~34


_white_cache: list = [None, None]


def _whites(a: np.ndarray):
    """(pure white pixels, the same without arrows), once per screenshot: whole-image passes."""
    k = (id(a), a.shape, int(a[::61, ::53].sum()))
    if _white_cache[0] != k:
        lo, hi = a.min(-1), a.max(-1)
        w = ((lo > 200) & (hi - lo < 35)).astype(np.uint8)
        # an arrow on a pit (level 18): a white line 40+ px long, its heads within ~12 px of it;
        # label text ("100%") never runs that far in one line
        line = (cv2.dilate(cv2.erode(w, np.ones((1, 40), np.uint8)), np.ones((1, 40), np.uint8)) |
                cv2.dilate(cv2.erode(w, np.ones((40, 1), np.uint8)), np.ones((40, 1), np.uint8)))
        arrow = cv2.dilate(line, np.ones((25, 25), np.uint8)).astype(bool)
        _white_cache[:] = [k, (w.astype(bool), w.astype(bool) & ~arrow)]
    return _white_cache[1]


def label_white(a: np.ndarray) -> np.ndarray:
    """Pure white pixels of fill labels (the glass lip is lavender; arrows on pits left out)."""
    return _whites(a)[1]


def has_label(white: np.ndarray, grid: Grid, rc) -> bool:
    """Each pit shows its fill ("0%") at its first cell's top-left corner. white: a.min(-1) > 200."""
    return white[_label_rows(grid, rc[0]),
                 int(grid.x0 + (rc[1] + 0.05) * grid.cw):int(grid.x0 + (rc[1] + 0.5) * grid.cw)].mean() > 0.05


def _label_rows(grid: Grid, r: int) -> slice:
    """Fill labels sit just above the pit's cell top (pits are drawn raised): ~23 to 2 px over it."""
    top = grid.y0 + r * grid.ch
    return slice(int(top - 0.3 * grid.ch), int(top))


def find_glass(a: np.ndarray, grid: Grid) -> frozenset:
    """Cells full of sand at the level's start (pits start empty): the glass stepping down into
    the grid, and glasses lower in the board.
    A filling pit in the top row is full of sand too, but shows its fill label."""
    white = label_white(a)
    lip = (a[..., 0] > 95) & (a[..., 1] > 95) & (a[..., 2] > 185) & (a[..., 2] - a[..., 0] > 50)

    def floor(r, c):
        """A glass's light lip runs under its sand, ~21-27 px above the cell's bottom; pits have none."""
        x, bot = grid.center(r, c)[0], int(grid.y0 + (r + 1) * grid.ch)
        band = lip[bot - 40:bot - 10, int(x - 0.3 * grid.cw):int(x + 0.3 * grid.cw)]
        return band.size and (band.mean(1) > 0.8).any()

    # glass lower in the board is told from pits by its sand only before any pit fills (the level's start)
    mid = not any(has_label(white, grid, (r, c)) and _begun(white, grid, (r, c))
                  for r in range(grid.rows) for c in range(grid.cols))
    out = set()
    for c in range(grid.cols):
        top, run = True, []  # still in the run down from the top; full cells in a row going down
        for r in range(grid.rows):
            x, y = grid.center(r, c)
            w = 0.3 * min(grid.cw, grid.ch)
            win = a[int(y - w):int(y + w), int(x - w):int(x + w)]
            nm = names_of(win)
            full = (nm != "").mean() >= 0.6 and not has_label(white, grid, (r, c))  # a pit full of colour shows its label
            # lower in the board (level 18), also grainy (a blue pit's plain inside reads as colour too)
            # and not white (an arrow on a pit). shortcut: misses a mid-board glass of white sand
            if full and (top or ((nm != "") & (nm != "white")).mean() >= 0.6
                         and np.abs(np.diff(win.sum(-1), axis=1)).mean() > 2.5):
                run.append((r, c))
            else:
                top = False
            if run and (r + 1 == grid.rows or run[-1] != (r, c)):  # a run of full cells ended
                if run[0][0] == 0 or (mid and floor(*run[-1])):  # from the top, or a glass's floor under it
                    out.update(run)
                run = []
    # drop the full cells joined to a fill label: they are a filling pit, not glass
    # (sideways and down, never up: glass can sit right above a pit, level 14)
    # only through cells of the label's colour: a pit's label can sit right beside a glass (level 22)
    stack = [(r + dr, c + dc, cell_color(a, grid, (r, c))) for r in range(grid.rows) for c in range(grid.cols)
             if has_label(white, grid, (r, c)) for dr, dc in ((0, -1), (0, 1), (1, 0))]
    while stack:
        rr, cc, col = stack.pop()
        if (rr, cc) in out and not has_label(white, grid, (rr, cc)) and cell_color(a, grid, (rr, cc)) == col:
            out.discard((rr, cc))
            stack += [(rr, cc + 1, col), (rr, cc - 1, col), (rr + 1, cc, col)]
    return frozenset(out)


def _arrow(white: np.ndarray, grid: Grid, p: Pit) -> str:
    """'h'/'v' when the pit's face carries a white double arrow (it slides only that way), else ''."""
    if p.color == "white":
        return ""
    rs, cs = [r for r, _ in p.cells], [c for _, c in p.cells]
    y0 = int(grid.y0 + (min(rs) - 0.2 + 0.25) * grid.ch)  # raised face, below the fill label
    y1 = int(grid.y0 + (max(rs) + 1 - 0.2 - 0.15) * grid.ch)
    x0, x1 = int(grid.x0 + (min(cs) + 0.15) * grid.cw), int(grid.x0 + (max(cs) + 0.85) * grid.cw)
    ys, xs = np.nonzero(white[y0:y1, x0:x1])
    if len(ys) < 0.015 * (y1 - y0) * (x1 - x0):
        return ""
    return "h" if np.ptp(xs) > 1.5 * np.ptp(ys) else "v" if np.ptp(ys) > 1.5 * np.ptp(xs) else ""


def read_board(a: np.ndarray, grid: Optional[Grid] = None) -> Optional[Board]:
    """grid: the one read at the start of the level (pits along the top row can hide its edge)."""
    if grid is None:
        grid = find_grid(a)
        if grid is None:
            return None
        grid = replace(grid, glass=find_glass(a, grid) - find_blocked(a, grid))  # bright ice isn't glass
    if empty_cells(a, grid) < 1:  # packed boards (level 12) may show just one or two
        return None  # a popup (or a dimmed board under one): no clean empty cells
    blocked = find_blocked(a, grid) | grid.walls
    pits = read_pits(a, grid, blocked)
    white = label_white(a)
    # pits always show a fill label: cracked ice (its number changing) reads light blue, and a glass
    # lower in the board missed at the start (found only then) looks like a pit: no pit goes there
    # (a white pit's label is lost in its white rim: it is never ice)
    ice = [p for p in pits if p.color != "white" and not any(has_label(white, grid, rc) for rc in p.cells)]
    if ice:
        blocked = blocked | {rc for p in ice for rc in p.cells}
        pits = [p for p in pits if p not in ice]
    pits = [replace(p, axis=_arrow(_whites(a)[0], grid, p)) for p in pits]
    sand, counts, grains, amounts = read_sand(a, grid, any(p.color == "white" for p in pits), {p.color for p in pits})
    return Board(grid, pits, sand, counts, blocked, grains, started_pits(a, grid, pits), amounts,
                 pools=read_pools(a, grid, {p.color for p in pits}))
