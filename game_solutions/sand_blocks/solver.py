"""Pick the next pit move: slide a pit (whole-cell steps, around the other pits) so that as many of
its top cells as possible sit under sand of its own colour."""
import heapq
from dataclasses import replace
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
                 board.amounts, board.avoid, board.recent, board.pools, board.reveals)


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
    recent = {i for i, p in enumerate(board.pits) if p.cells in board.recent}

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
                    # a pit dragged a moment ago, or already taking sand, moved again and still not
                    # placed: shuffling it back and forth wastes drags (level 22's yellow)
                    churn2 = len({j for j, _ in nm if (j in recent or j in begun) and sc[j] == 0})
                    # placed pits weighed by the sand of their colour above them: swapping a
                    # stalled pit for one under a big heap pays for moving it
                    placed = sum(1 for v in sc if v > 0) - placed0
                    rk = (placed + supply(nb, sc) - supply0 - churn_cost * churn - churn2, placed, sum(sc) - sum(start), -len(nm))  # no back-and-forth swaps as heaps shift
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


def pour_rates(board: Board) -> list:
    """Per glass in the board: sand (cell heights of its layers) that one cell of a pit takes,
    per colour: all of a colour's sand shared over all pits of that colour, those still under
    ice included when an earlier try saw them (shortcut: unseen ones aren't, so the sand
    looks used up early)."""
    cells_of = {}
    for p in board.pits + [p for _, p in board.reveals]:
        cells_of[p.color] = cells_of.get(p.color, 0) + len(p.cells)
    return [{c: sum(t for c2, t in pl.layers if c2 == c) / n for c, n in cells_of.items()} for pl in board.pools]


def drain(pl, t: list, x, color, need: float) -> float:
    """Sand of the colour a pit on cell x takes from glass pl (its layers' thicknesses t, changed
    in place), at most need: the layer at the opening's foot, then the next ones while they are
    that colour (they sink onto it)."""
    e = pl.exposed(x, t)
    if not e or pl.layers[e[0]][0] != color:
        return 0.0
    i, room, got = e[0], e[1], 0.0
    while need - got > 1e-6 and i < len(t):
        if t[i] > 0:
            if pl.layers[i][0] != color:
                break
            d = min(need - got, room)
            t[i], got = round(t[i] - d, 3), got + d
        i += 1
        room = t[i] if i < len(t) else 0
    return got


def settle(pools, th: tuple, pits: list):
    """Glass sand pours into the pits at its openings, lowest opening first, again and again
    while any takes some (a drained layer can bare the colour another pit waits for).
    pits: [(key, cells, colour, left, full)]; a pit goes when full (all but crumbs: a pit
    let go early would leave sand nothing else takes, under the next colours).
    Returns (pits still there, left updated; layers)."""
    t = [list(x) for x in th]
    pits = list(pits)
    foot = lambda e: min((pl.touch[x][0] for pl in pools for x in e[1] if x in pl.touch), default=99)
    again = True
    while again:
        again = False
        for n, (key, cells, color, left, full) in sorted(enumerate(pits), key=lambda e: foot(e[1])):
            got = 0.0
            for q, pl in enumerate(pools):
                for x in sorted(cells & pl.touch.keys(), key=lambda x: pl.touch[x][0]):
                    got += drain(pl, t[q], x, color, left - got)
            if got > 1e-3:
                left = round(left - got, 3)
                pits[n] = (key, cells, color, left, full)
                if left <= 0.02 * full + 2e-3:
                    del pits[n]
                again = True
                break
    return pits, tuple(tuple(x) for x in t)


def full_need(pools, per_cell, cells, color) -> float:
    return round(len(cells) * max((r.get(color, 0) for r in per_cell), default=0), 3) if pools else 0.0


def deep_solve(board: Board, max_seconds: float = 30.0, w: float = 1.7, partial: bool = False):
    """The whole level on the board matrix (walls, glass, pits, free cells): each pit goes to a
    cell under sand of its colour, where it fills and vanishes (freeing its cells), parking others
    out of the way as needed. Weighted A* over board states; h = pits left plus a lower bound on
    the parking drags (pairs of pits that stand on each other's route can't both go straight).
    Returns (drags as (pit before the drag, path of offsets), done: every pit has a box and the
    plan empties the board). Not done: the drags to the best state found in time.
    shortcut: a pit vanishes the moment it is placed (on screen it fills for a while: the
    caller waits for the cell), and sand amounts are taken as enough for every pit."""
    g = board.grid
    reveals = sorted(board.reveals, key=lambda x: x[0])  # (pits to finish first, pit under the ice)
    hidden = [frozenset().union(*(p.cells for _, p in reveals[n:])) for n in range(len(reveals) + 1)]
    base = frozenset((r, c) for r in range(g.rows) for c in range(g.cols)
                     if (r, c) not in g.glass and ((r, c) not in board.blocked or (r, c) in hidden[0]))
    slots = {}
    for x in base:
        k = g.spout(*x)
        if k is not None and k < g.cols and board.sand[k]:
            slots.setdefault(board.sand[k], set()).add(x)
    pools = board.pools  # glasses lower in the board: what they give changes as they drain
    per_cell = pour_rates(board)
    reach = {}  # where a pit may get its colour from a glass at some point (for routes)
    for pl in pools:
        for x in pl.touch:
            if x in base:
                for c, _ in pl.layers:
                    reach.setdefault(c, set()).add(x)

    th0 = tuple(tuple(round(t, 3) for _, t in pl.layers) for pl in pools)
    kinds, start = [], []  # kind: (colour, shape from its top-left, axis); state: sorted (kind id, anchor)

    def kind_of(p):
        r0, c0 = min(r for r, _ in p.cells), min(c for _, c in p.cells)
        kind = (p.color, frozenset((r - r0, c - c0) for r, c in p.cells), p.axis)
        if kind not in kinds:
            kinds.append(kind)
        return kinds.index(kind), (r0, c0)
    full = lambda kid, a=(0, 0): full_need(pools, per_cell, kinds[kid][1], kinds[kid][0])
    # a pit: (kind, anchor, sand it still needs from a glass; 0 without glasses)
    start = [kind_of(p) for p in board.pits]
    start = [(k, a, full(k)) for k, a in start]
    later = [(k, a, full(k)) for k, a in (kind_of(p) for _, p in reveals)]
    steps = [{"h": ((0, 1), (0, -1)), "v": ((1, 0), (-1, 0))}.get(k[2], ((1, 0), (-1, 0), (0, 1), (0, -1)))
             for k in kinds]
    cells_at = lambda kid, a: frozenset((a[0] + dr, a[1] + dc) for dr, dc in kinds[kid][1])
    vanish = lambda kid, a: bool(cells_at(kid, a) & slots.get(kinds[kid][0], set()))
    fills = lambda kid, a: vanish(kid, a) or bool(cells_at(kid, a) & reach.get(kinds[kid][0], set()))

    def route(kid):
        """anchor -> cells to cross to reach a box of its colour on the empty board (one shortest way)."""
        fits = lambda a: cells_at(kid, a) <= base
        nxt, q = {}, deque()
        for a in [(r, c) for r in range(-3, g.rows) for c in range(-3, g.cols) if fits((r, c))]:
            if fills(kid, a):
                nxt[a] = None
                q.append(a)
        while q:
            a = q.popleft()
            for sr, sc in steps[kid]:
                b = (a[0] - sr, a[1] - sc)
                if b not in nxt and fits(b):
                    nxt[b] = a
                    q.append(b)
        out = {}
        for a in nxt:
            cs, b = set(), nxt[a]
            while b is not None:
                cs |= cells_at(kid, b)
                b = nxt[b]
            out[a] = frozenset(cs - cells_at(kid, a))
        return out
    routes = [route(k) for k in range(len(kinds))]
    whole = all(a in routes[k] for k, a, _ in start + later)
    if not whole and not partial:
        return [], False  # some pit has no box of its colour yet: not a whole-level search

    def h(st):
        occ = {x: j for j, (k, a, _) in enumerate(st) for x in cells_at(k, a)}
        blk = {j: {occ[x] for x in routes[k][a] if x in occ}
               for j, (k, a, _) in enumerate(st) if a in routes[k] and (k, a) not in filling0}
        used, extra = set(), 0
        for j, bs in blk.items():
            if j not in used:
                q = next((q for q in bs if q not in used and q in blk and j in blk[q]), None)
                if q is not None:
                    used |= {j, q}
                    extra += 1
        return len(blk) + extra

    def moves(st, nrev):
        occ = set().union(hidden[nrev], *(cells_at(k, a) for k, a, _ in st))
        for j, (k, a, _) in enumerate(st):
            if (k, a) in filling0:
                continue  # filling: stays put
            free = (base - occ) | cells_at(k, a)
            par, q = {a: None}, deque([a])
            while q:
                x = q.popleft()
                for sr, sc in steps[k]:
                    y = (x[0] + sr, x[1] + sc)
                    if y not in par and cells_at(k, y) <= free:
                        par[y] = x
                        q.append(y)
            for y in par:
                if y != a:
                    yield j, y, par

    filling0 = {(k, a) for k, a, _ in start  # filling as read: stays put till it goes
                if vanish(k, a) or any(kinds[k][0] in pl.gives(x, th0[q]) for q, pl in enumerate(pools) for x in cells_at(k, a))}
    st0 = (tuple(sorted(start)), th0, 0)  # pits, glass layers, pits come out from under the ice so far
    t_end, cnt = time.time() + max_seconds, 0

    def search(root):
        """Weighted A* from root till the goal, the deadline, or 3000 pops with no pit closer."""
        nonlocal cnt
        h0 = h(root[0]) + len(reveals) - root[2]
        heap, prev, gbest, best = [(w * h0, 0, 0, root, h0)], {root: None}, {root: 0}, (h0, 0, root)
        popped = stale = 0
        while heap and time.time() < t_end:
            _, gm, _, s, hs = heapq.heappop(heap)
            if gm > gbest[s]:
                continue
            st, th, nrev = s
            popped += 1
            if hs < best[0]:
                stale = popped
            if (hs, gm) < best[:2]:
                best = (hs, gm, s)
            if hs == 0 or popped - stale > 3000:
                break  # pits left that can't be placed from here would keep it searching to the deadline
            for j, y, par in moves(st, nrev):
                k, a, left = st[j]
                pits, th2 = st[:j] + st[j + 1:], th
                if not vanish(k, y):
                    pits += ((k, y, left),)
                    if pools:  # sand pours into it now, or into pits waiting for what its draining bares
                        out, th2 = settle(pools, th, [(e, cells_at(*e[:2]), kinds[e[0]][0], e[2], full(e[0]))
                                                      for e in pits if e[:2] not in filling0])
                        pits = tuple(e for e in pits if e[:2] in filling0) + tuple((e[0], e[1], lf) for (e, _, _, lf, _) in out)
                nr = nrev
                while nr < len(reveals) and reveals[nr][0] <= len(start) + nr - len(pits) + len(filling0):
                    pits, nr = pits + (later[nr],), nr + 1  # its ice is gone: that many pits are finished
                ns = (tuple(sorted(pits)), th2, nr)
                if gbest.get(ns, 1 << 30) <= gm + 1:
                    continue
                gbest[ns] = gm + 1
                path, x = [], y
                while x is not None:
                    path.append(x)
                    x = par[x]
                prev[ns] = (s, k, a, path[::-1])
                hn = h(ns[0]) + len(reveals) - ns[2]
                cnt += 1
                heapq.heappush(heap, (gm + 1 + w * hn, gm + 1, -cnt, ns, hn))  # ties: newest (deepest) first
        return best, prev

    plan, root = [], st0
    while True:
        best, prev = search(root)
        part, st = [], best[2]
        while prev[st] is not None:
            ps, k, a, path = prev[st]
            part.append((Pit(kinds[k][0], cells_at(k, a), kinds[k][2]), [(x[0] - a[0], x[1] - a[1]) for x in path]))
            st = ps
        plan += part[::-1]
        if best[0] == 0 or best[2] == root or time.time() >= t_end:
            break
        root = best[2]  # stuck short of the goal: keep the drags to the best board so far, search on from it
    allslots = {c: slots.get(c, set()) | reach.get(c, set()) for c in set(slots) | set(reach)}
    return _interleave(board, plan, allslots), whole and best[0] == 0


def _interleave(board: Board, plan, slots, gap: int = 2):
    """Reorder a plan so a drag never needs the cells of a pit placed in the last gap drags (on
    screen it fills there for a few seconds): another drag goes first if the rest of the plan
    still works after it. Moves straight on instead of waiting for sand."""
    if board.reveals:
        return plan  # shortcut: no reordering when pits come out from under ice mid-plan; add them here if it matters
    g = board.grid
    base = frozenset((r, c) for r in range(g.rows) for c in range(g.cols)
                     if (r, c) not in g.glass and (r, c) not in board.blocked)
    shifted = lambda p, o: replace(p, cells=frozenset((r + o[0], c + o[1]) for r, c in p.cells))

    def step(pits, drag):
        """pits after the drag, the drag's placed pit (or None), or None if the drag can't go."""
        pit, path = drag
        if pit not in pits:
            return None
        rest = [p for p in pits if p != pit]
        free = base - set().union(*(p.cells for p in rest)) if rest else base
        if any(not shifted(pit, d).cells <= free for d in path):
            return None
        new = shifted(pit, path[-1])
        if new.cells & slots.get(new.color, set()):
            return rest, new
        return rest + [new], None

    def runs(pits, drags):
        for d in drags:
            nxt = step(pits, d)
            if nxt is None:
                return False
            pits = nxt[0]
        return True

    pits, todo, out, ghosts = list(board.pits), list(plan), [], []
    while todo:
        hidden = set().union(*(p.cells for p, n in ghosts if len(out) - n < gap)) if ghosts else set()
        pick = 0
        for i, d in enumerate(todo):
            if not any(shifted(d[0], x).cells & hidden for x in d[1]) and                     (i == 0 or runs(pits, [d] + todo[:i] + todo[i + 1:])):
                pick = i
                break
        d = todo.pop(pick)
        nxt = step(pits, d)
        if nxt is None:  # shortcut: glass pours aren't modelled here (a pit by a glass stays): keep the rest as planned
            return out + [d] + todo
        pits = nxt[0]
        if nxt[1] is not None:
            ghosts.append((nxt[1], len(out)))
        out.append(d)
    return out
