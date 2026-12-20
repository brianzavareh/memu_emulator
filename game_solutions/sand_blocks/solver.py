"""Pick the next pit move: slide a pit (whole-cell steps, around the other pits) so that as many of
its top cells as possible sit under sand of its own colour."""
import random
import time
from collections import deque
from typing import List, Optional, Tuple

from .detect import Board, Pit

Move = Tuple[int, List[Tuple[int, int]]]  # (pit index, offsets from its spot, one cell per step)


def _score(cells, color, board, started: bool = False) -> int:
    """Pit cells right under sand of their own colour. A pit already filling also counts stray
    grains of its colour (they finish it); an empty pit would only stall on them."""
    g = board.grid
    grains = board.grains if started and board.grains else None
    # in a mixed heap every colour shows a grain or two at the bottom: count those only when the
    # column still holds a fair amount of the colour, else the stalled pit blocks a better one
    # (in the endgame only a few grains are left anywhere: then where most of them lie counts)
    left = sum(m.get(color, 0) for m in board.amounts) if board.amounts else 0
    some = lambda k: not board.amounts or board.amounts[k].get(color, 0) >= max(3, min(100, 0.25 * left))
    ks = [g.spout(r, c) for r, c in cells]
    return sum(1 for k in ks if k is not None and
               (board.sand[k] == color or (grains is not None and color in grains[k] and some(k)
                                           and not _held(board, k, color))))


def _held(board: Board, k: int, color: str) -> bool:
    """A heap of another colour at the bottom of spout k holds back the grains of this one (they drip, at best)."""
    low = board.sand[k]
    return low not in (None, color) and (not board.amounts or board.amounts[k].get(low, 0) >= 100)


def reachable(board: Board, i: int, shuffle: bool = False):
    """BFS over whole-cell shifts of pit i; returns {offset: path of offsets}.
    shuffle: another of the shortest routes (try a different one after a drag failed)."""
    g, pit = board.grid, board.pits[i]
    free = board.__dict__.get("_free")
    if free is None:  # cells no pit, wall or glass is on: shared by every pit of this board
        taken = set().union(*(p.cells for p in board.pits))
        free = board.__dict__["_free"] = {(r, c) for r in range(g.rows) for c in range(g.cols)
                                          if (r, c) not in taken and (r, c) not in g.glass
                                          and (r, c) not in board.blocked}
    own = pit.cells
    steps = list({"h": ((0, 1), (0, -1)), "v": ((1, 0), (-1, 0))}.get(pit.axis, ((1, 0), (-1, 0), (0, 1), (0, -1))))
    if shuffle:
        random.shuffle(steps)
    parent = {(0, 0): None}
    q = deque([(0, 0)])
    while q:
        dr, dc = q.popleft()
        for sr, sc in steps:
            o = (dr + sr, dc + sc)
            if o in parent:
                continue
            if all((r + o[0], c + o[1]) in free or (r + o[0], c + o[1]) in own for r, c in own):
                parent[o] = (dr, dc)
                q.append(o)
    out = {}
    for o in parent:
        path, k = [], o
        while k is not None:
            path.append(k)
            k = parent[k]
        out[o] = path[::-1]
    return out


def best_move(board: Board) -> Optional[Move]:
    best, key = None, None
    for i, pit in enumerate(board.pits):
        now = _score(pit.cells, pit.color, board)
        for o, path in reachable(board, i).items():
            s = _score([(r + o[0], c + o[1]) for r, c in pit.cells], pit.color, board)
            k = (s - now, s, -len(path))
            if s > now and (key is None or k > key):
                best, key = (i, path), k
    return best


def _moved(board: Board, i: int, o) -> Board:
    pits = list(board.pits)
    p = pits[i]
    pits[i] = Pit(p.color, frozenset((r + o[0], c + o[1]) for r, c in p.cells), p.axis)
    return Board(board.grid, pits, board.sand, board.colors_left, board.blocked, board.grains, board.started,
                 board.amounts, board.avoid)


def _total(board: Board) -> int:
    return sum(_score(p.cells, p.color, board) for p in board.pits)


def solve(board: Board, max_states: int = 30000, max_seconds: float = 0.5, churn_cost: int = 3) -> List[Move]:
    """Whole-level drag sequence on the live board: breadth-first over whole-board states, so the
    first plan found for a result has the fewest drags. A pit placed under sand of its colour
    stays put while it fills (an obstacle for later drags); a pit already filling moves only when
    that lets more pits fill.
    Best result: most pits placed, then the most sand of their colours above them, then most
    cells under their sand, then fewest drags.
    shortcut: only the lowest sand colour per column is known; sand under it shows up later,
    so the caller solves again on the live board after each drag."""
    begun = {i for i, p in enumerate(board.pits) if p.cells in board.started}

    def score(b):
        return [_score(p.cells, p.color, b, i in begun) for i, p in enumerate(b.pits)]

    start = score(board)
    placed0 = sum(1 for s in start if s > 0)

    def supply(b, sc):
        """Sand of its colour above each placed pit, in steps of ~500 px (capped): a pit
        under a big heap of its colour drains it (and uncovers what's below) faster than one
        under a few stray grains."""
        if not b.amounts:
            return 0
        tot = 0
        for p, v in zip(b.pits, sc):
            if v > 0:
                ks = {b.grid.spout(r, c) for r, c in p.cells} - {None}
                ks = [k for k in ks if b.sand[k] in (None, p.color)]  # sand under another colour can't pour yet
                tot += min(10, sum(b.amounts[k].get(p.color, 0) for k in ks) // 500)
        return tot

    supply0 = supply(board, start)
    stray = set().union(*board.grains) if board.grains else set()
    want = sum(1 for i, p in enumerate(board.pits)
               if start[i] > 0 or p.color in board.sand or (i in begun and p.color in stray)) - placed0
    fixed0 = frozenset()  # a filling pit may move once if that clears the way (it keeps its sand)
    key = lambda b: tuple(p.cells for p in b.pits)
    seen = {key(board)}
    best_k, cands = (0, 0, 0, 0), []  # cands: equally good plans of the fewest drags, with their end boards
    frontier = [(board, fixed0, [])]
    extra = 0
    t_end = time.time() + max_seconds  # the level clock runs: a good plan now beats a perfect one late

    def pick():
        """Of equally short plans, one that leaves the other pits (nearly) the most room: parking a
        pit in a lane mouth costs extra drags later. Ties go at random: a plan that keeps failing
        on screen isn't picked every time."""
        def room(c):
            nb, nf = c[1], c[2]
            return sum(len(reachable(nb, j)) for j in range(len(nb.pits)) if j not in nf)
        if not cands:
            return []
        rooms = [(room(c), c) for c in cands[:40]]
        top = max(r for r, _ in rooms)
        return random.choice([c for r, c in rooms if r >= 0.9 * top])[0]

    # nothing found even with swaps allowed (a deeper swap): search up to 2x longer rather than idle
    late = lambda: time.time() > (t_end if cands or churn_cost else t_end + max_seconds)
    while frontier and len(seen) < max_states and not late():
        nxt = []
        for b, fixed, moves in frontier:
            if late():
                break
            for i in range(len(b.pits)):
                if i in fixed:
                    continue
                for o, path in reachable(b, i).items():
                    if o == (0, 0):
                        continue
                    nb = _moved(b, i, o)
                    if nb.pits[i].cells in board.avoid:
                        continue
                    k = key(nb)
                    if k in seen:
                        continue
                    seen.add(k)
                    sc = score(nb)
                    nf = fixed | {i} if sc[i] > 0 else fixed
                    nm = moves + [(i, path)]
                    # moving a pit that is already filling only pays if it lets more pits fill
                    churn = len({j for j, _ in nm if start[j] > 0})
                    # placed pits weighed by the sand of their colour above them: swapping a
                    # stalled pit for one under a big heap pays for moving it
                    placed = sum(1 for v in sc if v > 0) - placed0
                    rk = (placed + supply(nb, sc) - supply0 - churn_cost * churn, placed, sum(sc) - sum(start), -len(nm))  # no back-and-forth swaps as heaps shift
                    if rk[:3] > best_k[:3]:
                        best_k, cands = rk, [(nm, nb, nf)]
                    elif rk == best_k:
                        cands.append((nm, nb, nf))
                    nxt.append((nb, nf, nm))
        if cands and best_k[1] == want:
            extra += 1  # every pit that can is placed: a couple more drags may still buy a bigger heap
            if extra > 5:
                return pick()
        frontier = nxt
    if not cands and churn_cost:  # the endgame: any swap that helps beats idling
        return solve(board, max_states, max_seconds, 0)
    return pick() or _last_grains(board)


def _last_grains(board: Board) -> List[Move]:
    """Nothing scores (the last few grains lie where no pit is): one drag that puts a pit under
    more of its colour than it has now, the most such sand first."""
    if not board.amounts:
        return []
    g = board.grid

    def under(cells, color):
        ks = {g.spout(r, c) for r, c in cells} - {None}
        return sum(board.amounts[k].get(color, 0) for k in ks if not _held(board, k, color))
    best, move = 0, []
    for i, p in enumerate(board.pits):
        now = under(p.cells, p.color)
        for o, path in reachable(board, i).items():
            cells = frozenset((r + o[0], c + o[1]) for r, c in p.cells)
            if cells in board.avoid:
                continue
            gain = under(cells, p.color) - now
            if gain > best:
                best, move = gain, [(i, path)]
    return move


def plan(board: Board, max_states: int = 30000) -> Optional[Move]:
    """First drag of solve()."""
    moves = solve(board, max_states)
    return moves[0] if moves else None
