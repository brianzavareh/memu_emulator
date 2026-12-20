"""Plan and move, side by side.

Planner keeps the queue of drags for the live board: it checks the next queued drag still fits
the board, and solves again (on a background thread, while a drag is running) when it doesn't.
Mover follows one queued path exactly, then watches the target cells and returns as soon as the
pit is there, or tells where it stopped so the planner can take over from that spot.
"""
import json
import random
import threading
from dataclasses import replace
import time
from pathlib import Path
from collections import deque
from typing import Callable, Optional, Tuple

import numpy as np

from .detect import Board, Pit, cell_color, read_board
from .solver import Move, _moved, deep_solve, reachable, solve


def shifted(p: Pit, o) -> Pit:
    return Pit(p.color, frozenset((r + o[0], c + o[1]) for r, c in p.cells), p.axis)


def _shape(p: Pit):
    r0 = min(r for r, _ in p.cells)
    c0 = min(c for _, c in p.cells)
    return frozenset((r - r0, c - c0) for r, c in p.cells)


def _sig(b: Board):
    """What a plan depends on: pit spots and blocked cells. Not the sand: it shifts every frame,
    so a plan made during the last drag would never match, and solving twice costs seconds."""
    return frozenset(b.pits), b.blocked, b.avoid


def _filling(board: Board, walls: frozenset = frozenset()) -> bool:
    """Some pit sits under sand of its colour (it vanishes once full). A filling pit may also
    read as blocked (its label changes as it fills): blocked cells beyond the level's walls."""
    g = board.grid
    return bool(board.blocked - walls - g.glass) or any(
        (g.spout(r, c) is not None and board.sand[g.spout(r, c)] == p.color) or
        any(p.color in pl.gives((r, c)) for pl in board.pools)
        for p in board.pits for r, c in p.cells)


def _one_colour(board: Board) -> bool:
    """Each glass holds one colour (level 20): what pours where is known for the whole level.
    Layered glass shows its next colour only later, so a whole-level plan would go stale."""
    for k, (sp, m) in enumerate(zip(board.grid.spouts(), board.amounts)):
        if k >= board.grid.cols:
            continue  # a glass lower in the board is a pool (read_pools): any touching pit takes its colour
        if sp not in board.blocked and m:
            top = sorted(m.values(), reverse=True)
            if len(top) > 1 and top[1] > 0.03 * top[0]:
                return False
    return bool(board.amounts)


class Planner:
    def __init__(self, solver: Callable[[Board], list] = solve, opening: Optional[Callable[[Board], list]] = None):
        """opening: the first plan of a level, made before the first drag starts the level clock:
        it can afford a longer search."""
        self.solver = solver
        self.opening = opening
        self.fails = {}                # target cells -> failed drags there; 2: plan around it
        self.landed = 0                # drags that landed since the last failure (bans expire)
        self.queue = deque()           # (pit as it stands before its drag, path of offsets)
        self._ahead = None             # (signature of a predicted board, its plan)
        self._thread = None
        self.deep = False              # following a whole-level plan (deep_solve emptied the board on paper)
        self.held = None               # since when the queued drag waits for a filling pit to clear its way
        self.walls = None              # blocked cells of the level's first board
        self.recent = deque(maxlen=4)  # cells of the pits the last drags moved

    @classmethod
    def for_level(cls, played: bool, recorded: Optional[list] = None, saved: Optional[Board] = None) -> "Planner":
        """Before the first drag (the level clock is still stopped) try the whole-level search; if it
        empties the board, follow it (and plan again with it), else the quick solver.
        recorded: moves Brian recorded for this level in Bot Studio, else the bot's fastest win
        of it: they open it. saved: the
        level's board as edited there: its boxes' sand stands for the read one."""
        pl = cls(solve)  # quick: on a big layered board (level 22) longer searches only stalled the clock

        def opening(b):
            if saved is not None and saved.pools:
                b = replace(b, pools=saved.pools)
            pools = bool(b.pools)
            if recorded:  # Brian's moves, or the queue that won this level before: no thinking
                pl.deep = True  # hold a drag while the pit in its way fills, like a whole-level plan
                if _one_colour(b):
                    pl.solver = lambda b: deep_solve(b, 1.5 if pools else 4.0, partial=pools)[0] or solve(b)
                print(f"  saved queue: {len(recorded)} drags")
                return recorded
            if not _one_colour(b):
                return solve(b, 300000, 3.0)
            # a glass lower in the board (level 22) shows new colours as it drains: plan all that
            # can be placed now in one go, and again as the sand moves
            plan, done = deep_solve(b, 45.0, partial=pools)  # the clock waits for the first drag
            print(f"  whole-level plan: {len(plan)} drags, {'empties the board' if done else 'not complete'}")
            if done or (pools and plan):
                pl.deep = True
                pl.solver = lambda b: deep_solve(b, 1.5 if pools else 4.0, partial=pools)[0] or solve(b)
                return plan
            return solve(b, 300000, 3.0)
        if not played:
            pl.opening = opening
        return pl

    def next(self, board: Board) -> Optional[Move]:
        """The next drag for this board: the queued one if it still fits, else a fresh plan.
        A target a drag already failed to reach once gets another route; twice, another plan."""
        mv = self._next(replace(board, avoid=frozenset(t for t, n in self.fails.items() if n >= 2),
                                recent=frozenset(self.recent)))
        if mv is not None and self.fails.get(shifted(board.pits[mv[0]], mv[1][-1]).cells) == 1:
            alt = reachable(board, mv[0], shuffle=True).get(mv[1][-1])
            mv = (mv[0], alt or mv[1])
        return mv

    def failed(self, target: Pit) -> None:
        """A drag didn't reach target."""
        self.fails[target.cells] = self.fails.get(target.cells, 0) + 1
        self.landed = 0
        self.reset()

    def succeeded(self) -> None:
        self.landed += 1
        if self.landed >= 6:  # the board has moved on: what failed may work now
            self.fails.clear()

    def _next(self, board: Board) -> Optional[Move]:
        if self.walls is None:
            self.walls = board.blocked
        if self.queue:
            pit, path = self.queue[0]
            if pit in board.pits and shifted(pit, path[-1]).cells not in board.avoid:
                i = board.pits.index(pit)
                free_path = reachable(board, i).get(path[-1])
                if free_path is not None:
                    self.held = None
                    return i, free_path  # same target, by a path that is free now
            if self.deep:
                # a whole-level plan: a pit still filling shuts the way (it vanishes soon): wait for
                # it, doing meanwhile any later queued drag that fits now (other pits fill side by side)
                for k, (p2, path2) in enumerate(list(self.queue)[1:6], 1):
                    if p2 in board.pits and shifted(p2, path2[-1]).cells not in board.avoid:
                        i2 = board.pits.index(p2)
                        free2 = reachable(board, i2).get(path2[-1])
                        if free2 is not None:
                            del self.queue[k]
                            self.queue.appendleft((p2, path2))  # started() pops it
                            return i2, free2
                g = board.grid
                busy = [p for p in board.pits if p.cells in board.started
                        or any(p.color in pl.gives(rc) for pl in board.pools for rc in p.cells)
                        or any(g.spout(*rc) is not None and board.sand[g.spout(*rc)] == p.color for rc in p.cells)]
                clear = replace(board, pits=[p for p in board.pits if p not in busy],
                                blocked=self.walls | (board.blocked & g.glass))
                under_ice = any(pit == p for _, p in board.reveals)  # known from an earlier try: comes out soon
                if (under_ice or pit in clear.pits and reachable(clear, clear.pits.index(pit)).get(path[-1]) is not None) \
                        and time.time() - (self.held or time.time()) < (20 if under_ice else 8):
                    self.held = self.held or time.time()
                    return None
        self.held = None
        self.wait()
        if self._ahead and self._ahead[0] == _sig(board):
            plan = self._ahead[1]      # solved during the last drag, for exactly this board
        else:
            plan = (self.opening or self.solver)(board)
            self.opening = None
            if plan:
                print("  board:\n    " + "\n    ".join(board.matrix()) + f"\n  plan: {len(plan)} drags")
        self._ahead = None
        self.queue = deque((board.pits[i] if isinstance(i, int) else i, path) for i, path in plan)
        if not self.queue or self.queue[0][0] not in board.pits:
            return None  # (a saved queue whose first block isn't here yet: the next call holds or re-plans)
        i, path = board.pits.index(self.queue[0][0]), self.queue[0][1]
        return i, reachable(board, i).get(path[-1], path)  # saved queues keep only where each block goes

    def unstick(self, board: Board) -> Optional[Move]:
        """No drag for a while with the clock running (level 22, try 4: it waited for pits that
        never filled, then quit): drop the queue and plan afresh; else a drag that puts a pit by
        sand of its colour; else any free drag (another way, Brian's rule), never nothing."""
        self.queue.clear()
        self.held, self._ahead, self.opening = None, None, None
        plan = solve(board)
        if plan:
            i, path = plan[0]
            return (i if isinstance(i, int) else board.pits.index(i)), path
        g = board.grid
        gets = lambda p: any(p.color in pl.gives(x) for pl in board.pools for x in p.cells) or \
            any(g.spout(*x) is not None and g.spout(*x) < g.cols and board.sand[g.spout(*x)] == p.color for x in p.cells)
        moves = [(i, path) for i in range(len(board.pits)) for o, path in reachable(board, i).items()
                 if o != (0, 0) and shifted(board.pits[i], o).cells not in self.recent]
        good = [m for m in moves if gets(shifted(board.pits[m[0]], m[1][-1]))]
        return random.choice(good or moves) if moves else None

    def started(self, board: Board, i: int, path) -> None:
        """A drag began: pop it, and if the queue runs dry after it, plan the board it should
        leave behind while the finger moves (the drag waits on adb, so this thread gets the CPU)."""
        self.recent.append(shifted(board.pits[i], path[-1]).cells)
        if self.queue and self.queue[0][0] == board.pits[i]:
            self.queue.popleft()
        else:
            self.queue.clear()
        if self.queue:
            return
        after = replace(_moved(board, i, path[-1]), recent=frozenset(self.recent),
                        avoid=frozenset(t for t, n in self.fails.items() if n >= 2))

        def work():
            self._ahead = (_sig(after), self.solver(after))
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def reset(self) -> None:
        self.wait()
        self.queue.clear()
        self._ahead = None


SPEED_FILE = Path(__file__).parent / "speed.json"
SAFE = {"step": 26, "tick": 0.008, "hold": 0.06, "corner": 0.03, "release": 0.05}   # known to work
FAST = {"step": 120, "tick": 0.002, "hold": 0.02, "corner": 0.01, "release": 0.015}  # never faster


class Speed:
    """How fast drags go, learned against the game: a little faster after each run of drags that
    land, back towards the known-good pace when one stops short. Kept in speed.json."""

    def __init__(self, path: Optional[Path] = SPEED_FILE):
        self.path, self.streak = path, 0
        self.now = dict(SAFE, step=48, tick=0.005, hold=0.04, corner=0.02, release=0.03)
        if path is not None and path.exists():
            self.now.update(json.loads(path.read_text()))

    def landed(self) -> None:
        self.streak += 1
        if self.streak >= 3:
            self.streak = 0
            self._set(1.2)

    def missed(self) -> None:
        self.streak = 0
        self._set(1 / 1.5)

    def _set(self, k: float) -> None:
        """k > 1: faster (longer steps, shorter waits), clamped between SAFE and FAST."""
        lo_hi = lambda key, v: min(max(v, min(SAFE[key], FAST[key])), max(SAFE[key], FAST[key]))
        self.now = {key: lo_hi(key, v * k if key == "step" else v / k) for key, v in self.now.items()}
        if self.path is not None:
            self.path.write_text(json.dumps({k: round(v, 4) for k, v in self.now.items()}))


class Mover:
    def __init__(self, grab: Callable[[], np.ndarray], drag: Callable[..., None], speed: Optional[Speed] = None):
        self.grab, self.drag = grab, drag
        self.speed = speed or Speed(None)

    def execute(self, board: Board, i: int, path, timeout: float = 0.8) -> Tuple[bool, Optional[Pit]]:
        """Drag pit i along path; (True, pit at its target) once the screen shows it there (or it
        filled up and vanished), else (False, where it stopped / None if it can't be found)."""
        pit = board.pits[i]
        target = shifted(pit, path[-1])
        left = pit.cells - target.cells
        g = board.grid
        self.drag(board, i, path, **self.speed.now)
        end = time.time() + timeout
        a = None
        while time.time() < end:
            a = self.grab()
            if all(cell_color(a, g, rc) == pit.color for rc in target.cells) and \
                    sum(cell_color(a, g, rc) is None for rc in left) * 2 >= len(left):
                self.speed.landed()
                return True, target
        now = read_board(a, g) if a is not None else None
        if now is None:
            return False, None
        same = [p for p in now.pits if p.color == pit.color and _shape(p) == _shape(pit)
                and p not in board.pits]
        if not same and pit not in now.pits and target not in now.pits:
            return True, None          # it filled and vanished on the way
        if target in now.pits:
            return True, target
        if pit in now.pits:
            self.speed.missed()
            return False, pit          # didn't move at all
        self.speed.missed()            # moved but stopped short: the finger outran the pit
        tr, tc = min(target.cells)
        return False, min(same, key=lambda p: abs(min(p.cells)[0] - tr) + abs(min(p.cells)[1] - tc)) if same else None
