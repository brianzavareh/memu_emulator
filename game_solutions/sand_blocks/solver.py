"""Pick the next pit move: slide a pit (whole-cell steps, around the other pits) so that as many of
its top cells as possible sit under sand of its own colour."""
import time
from collections import deque
from typing import List, Optional, Tuple

from .detect import Board, Pit

Move = Tuple[int, List[Tuple[int, int]]]  # (pit index, offsets from its spot, one cell per step)


def _score(cells, color, board) -> int:
    """Pit cells right under sand of their own colour."""
    g = board.grid
    return sum(1 for r, c in cells if r == g.top(c) and board.sand[c] == color)


def reachable(board: Board, i: int):
    """BFS over whole-cell shifts of pit i; returns {offset: path of offsets}."""
    g, pit = board.grid, board.pits[i]
    taken = set().union(*(p.cells for j, p in enumerate(board.pits) if j != i)) if len(board.pits) > 1 else set()
    seen = {(0, 0): [(0, 0)]}
    q = deque([(0, 0)])
    while q:
        dr, dc = q.popleft()
        for sr, sc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            o = (dr + sr, dc + sc)
            if o in seen:
                continue
            cells = [(r + o[0], c + o[1]) for r, c in pit.cells]
            if all(0 <= r < g.rows and 0 <= c < g.cols and (r, c) not in taken and (r, c) not in g.glass
                   and (r, c) not in board.blocked
                   for r, c in cells):
                seen[o] = seen[(dr, dc)] + [o]
                q.append(o)
    return seen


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
    pits[i] = Pit(p.color, frozenset((r + o[0], c + o[1]) for r, c in p.cells))
    return Board(board.grid, pits, board.sand, board.colors_left, board.blocked)


def _total(board: Board) -> int:
    return sum(_score(p.cells, p.color, board) for p in board.pits)


def solve(board: Board, max_states: int = 30000, max_seconds: float = 2.0) -> List[Move]:
    """Whole-level drag sequence on the live board: breadth-first over whole-board states, so the
    first plan found for a result has the fewest drags. A pit placed under sand of its colour
    stays put while it fills (an obstacle for later drags); pits already filling never move.
    Best result: most pits placed, then most cells under their sand, then fewest drags.
    shortcut: only the lowest sand colour per column is known; sand under it shows up later,
    so the caller solves again on the live board after each drag."""
    def score(b):
        return [_score(p.cells, p.color, b) for p in b.pits]

    start = score(board)
    fixed0 = frozenset(i for i, s in enumerate(start) if s > 0)
    want = sum(1 for i, p in enumerate(board.pits) if i not in fixed0 and p.color in board.sand)
    key = lambda b: tuple(p.cells for p in b.pits)
    seen = {key(board)}
    best, best_k = [], (0, 0, 0)
    frontier = [(board, fixed0, [])]
    t_end = time.time() + max_seconds  # the level clock runs: a good plan now beats a perfect one late
    while frontier and len(seen) < max_states and time.time() < t_end:
        nxt = []
        for b, fixed, moves in frontier:
            if time.time() > t_end:
                break
            for i in range(len(b.pits)):
                if i in fixed:
                    continue
                for o, path in reachable(b, i).items():
                    if o == (0, 0):
                        continue
                    nb = _moved(b, i, o)
                    k = key(nb)
                    if k in seen:
                        continue
                    seen.add(k)
                    sc = score(nb)
                    nf = fixed | {i} if sc[i] > 0 else fixed
                    nm = moves + [(i, path)]
                    rk = (len(nf) - len(fixed0), sum(sc) - sum(start), -len(nm))
                    if rk[:2] > best_k[:2]:
                        best, best_k = nm, rk
                        if rk[0] == want:
                            return best  # every pit that has sand above the board is placed
                    nxt.append((nb, nf, nm))
        frontier = nxt
    return best


def plan(board: Board, max_states: int = 30000) -> Optional[Move]:
    """First drag of solve()."""
    moves = solve(board, max_states)
    return moves[0] if moves else None
