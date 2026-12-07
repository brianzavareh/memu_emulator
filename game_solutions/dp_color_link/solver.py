"""
Color Links solver: connect each pair of dots with a path so that every cell is used and no paths cross.

SAT encoding (python-sat): every cell has one colour and the path uses some edges between
neighbouring cells. A used edge joins cells of the same colour; a dot has exactly one used edge, any
other cell exactly two. That allows stray closed loops, so any loop found is forbidden and the solver
runs again.
"""
from itertools import combinations
from typing import Dict, List, Optional, Tuple

from pysat.solvers import Minisat22

Cell = Tuple[int, int]


def solve_color_links(rows: int, cols: int, dots: Dict[int, List[Cell]]) -> Optional[Dict[int, List[Cell]]]:
    """Returns {colour: [cells from one dot to the other]} or None if there is no solution."""
    colors = list(dots)
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    var = {(cell, k): i + 1 for i, (cell, k) in enumerate((cell, k) for cell in cells for k in colors)}
    dot_color = {cell: k for k, pair in dots.items() for cell in pair}

    def nbrs(cell: Cell) -> List[Cell]:
        r, c = cell
        return [(rr, cc) for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                if 0 <= rr < rows and 0 <= cc < cols]

    edges = sorted({tuple(sorted((cell, n))) for cell in cells for n in nbrs(cell)})
    edge = {e: len(var) + i + 1 for i, e in enumerate(edges)}

    clauses = []
    for cell in cells:
        xs = [var[cell, k] for k in colors]
        clauses.append(xs)  # at least one colour
        clauses += [[-a, -b] for a, b in combinations(xs, 2)]  # at most one
        if cell in dot_color:
            clauses.append([var[cell, dot_color[cell]]])
        want = 1 if cell in dot_color else 2  # used edges at this cell
        es = [edge[tuple(sorted((cell, n)))] for n in nbrs(cell)]
        clauses += [list(s) for s in combinations(es, len(es) - want + 1)]  # at least `want`
        clauses += [[-v for v in s] for s in combinations(es, want + 1)]  # at most `want`
    for (u, v), e in edge.items():
        for k in colors:  # used edge -> same colour at both ends
            clauses += [[-e, -var[u, k], var[v, k]], [-e, var[u, k], -var[v, k]]]

    with Minisat22(bootstrap_with=clauses) as sat:
        while sat.solve():
            model = set(v for v in sat.get_model() if v > 0)
            used = {cell: [n for n in nbrs(cell) if edge[tuple(sorted((cell, n)))] in model] for cell in cells}

            def walk(start: Cell) -> List[Cell]:
                path = [start]
                while True:
                    nxt = [n for n in used[path[-1]] if n not in path[-2:-1] and n != start]
                    if not nxt:
                        return path
                    path.append(nxt[0])

            paths = {k: walk(a) for k, (a, _) in dots.items()}
            seen = {cell for p in paths.values() for cell in p}
            stray = [cell for cell in cells if cell not in seen]
            if not stray:
                return paths
            loop = walk(stray[0]) + [stray[0]]
            sat.add_clause([-edge[tuple(sorted(pair))] for pair in zip(loop, loop[1:])])
    return None
