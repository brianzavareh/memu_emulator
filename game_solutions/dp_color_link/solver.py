"""
Color Links (Flow-style) solver: join each pair of same-coloured dots with a path so that paths never
cross and every cell is used.

Solved as one 0/1 integer program with scipy's HiGHS (scipy comes with scikit-learn). Each path is
directed from its first dot to its second:
  - every cell gets exactly one colour; dots keep theirs
  - every cell has one incoming step (except a path's first dot) and one outgoing (except its last)
  - a step joins two cells of the same colour
  - an order number per cell grows by at least 1 along every step, so no closed loops (MTZ)
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

Cell = Tuple[int, int]


def solve_color_links(rows: int, cols: int, dots: Dict[int, List[Cell]]) -> Optional[Dict[int, List[Cell]]]:
    """dots: {color: [end_a, end_b]} -> {color: [end_a, ..., end_b]} covering every cell, or None."""
    N, colors = rows * cols, list(dots)
    K = len(colors)
    und = [(r * cols + c, r * cols + c + 1) for r in range(rows) for c in range(cols - 1)] + \
          [(r * cols + c, (r + 1) * cols + c) for r in range(rows - 1) for c in range(cols)]
    arcs = und + [(b, a) for a, b in und]
    E, A = len(und), len(arcs)
    X, D, U = 0, N * K, N * K + A          # offsets: colour x[i,k], step d[arc], order u[i]
    nvar = U + N
    start = {dots[c][0][0] * cols + dots[c][0][1]: k for k, c in enumerate(colors)}
    goal = {dots[c][1][0] * cols + dots[c][1][1]: k for k, c in enumerate(colors)}

    r_i, c_i, vals, lo, hi = [], [], [], [], []

    def add(coefs, l, h):
        row = len(lo)
        for v, w in coefs:
            r_i.append(row); c_i.append(v); vals.append(w)
        lo.append(l); hi.append(h)

    for i in range(N):
        add([(X + i * K + k, 1) for k in range(K)], 1, 1)
        for k in (start.get(i), goal.get(i)):
            if k is not None:
                add([(X + i * K + k, 1)], 1, 1)
        inn = 0 if i in start else 1
        out = 0 if i in goal else 1
        add([(D + j, 1) for j, (a, b) in enumerate(arcs) if b == i], inn, inn)
        add([(D + j, 1) for j, (a, b) in enumerate(arcs) if a == i], out, out)
    for j, (a, b) in enumerate(und):
        for k in range(K):  # a step either way => same colour
            add([(X + a * K + k, 1), (X + b * K + k, -1), (D + j, 1), (D + E + j, 1)], -np.inf, 1)
            add([(X + b * K + k, 1), (X + a * K + k, -1), (D + j, 1), (D + E + j, 1)], -np.inf, 1)
    for j, (a, b) in enumerate(arcs):  # u[b] >= u[a] + 1 when the step a->b is used
        add([(U + b, 1), (U + a, -1), (D + j, -N)], 1 - N, np.inf)

    integrality = np.r_[np.ones(U), np.zeros(N)]
    ub = np.r_[np.ones(U), np.full(N, N)]
    res = milp(np.zeros(nvar), integrality=integrality, bounds=Bounds(0, ub),
               constraints=LinearConstraint(coo_matrix((vals, (r_i, c_i)), shape=(len(lo), nvar)).tocsr(), lo, hi))
    if res.x is None:
        return None
    nxt = {a: b for j, (a, b) in enumerate(arcs) if res.x[D + j] > 0.5}
    paths = {}
    for k, c in enumerate(colors):
        p = [dots[c][0][0] * cols + dots[c][0][1]]
        while p[-1] not in goal:
            p.append(nxt[p[-1]])
        paths[c] = [(i // cols, i % cols) for i in p]
    return paths
