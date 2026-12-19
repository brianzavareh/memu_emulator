"""Pick the next pit move: slide a pit (whole-cell steps, around the other pits) so that as many of
its top cells as possible sit under sand of its own colour."""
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
    return Board(board.grid, pits, board.sand, board.colors_left)


def _total(board: Board) -> int:
    return sum(_score(p.cells, p.color, board) for p in board.pits)


def plan(board: Board, max_states: int = 30000) -> Optional[Move]:
    """First drag of the shortest drag sequence that puts more pit cells under their own sand
    (breadth-first over whole-board states: making room takes several drags on packed boards).
    Among plans of one length the biggest gain wins."""
    start = _total(board)
    key = lambda b: tuple(sorted((p.color, p.cells) for p in b.pits))
    seen = {key(board)}
    frontier = [(board, None)]
    while frontier and len(seen) < max_states:
        best, nxt = None, []
        for b, first in frontier:
            for i in range(len(b.pits)):
                for o, path in reachable(b, i).items():
                    if o == (0, 0):
                        continue
                    nb = _moved(b, i, o)
                    k = key(nb)
                    if k in seen:
                        continue
                    seen.add(k)
                    f = first or (i, path)
                    gain = _total(nb) - start
                    if gain > 0 and (best is None or gain > best[0] or
                                     (gain == best[0] and len(f[1]) < len(best[1][1]))):
                        best = (gain, f)
                    nxt.append((nb, f))
        if best:
            return best[1]
        frontier = nxt
    return None
