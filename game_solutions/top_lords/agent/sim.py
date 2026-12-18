"""Tiny Breakout simulator: a stage map + a path x(t) -> army over time. Used by the planner to compare paths.

Units: x in road widths (0 = road centre, +-0.5 = edges), t in battle seconds, n = regular soldiers.
Model (every number in PARAMS is a guess that learn.py refits from real tries):
- The troop fires at the nearest thing in its column (army width) that arrives within `range_t` seconds.
  Damage = dps_per * (n + hero_dps * heroes) per second. Arrows into the white middle wall are lost.
- Barrel: breaks at hp 0 -> reward ("units": +units_per, "hero": +1 hero, None: +1 soldier).
- Red gate: shooting raises its value (-20 -> -17); touching it adds its value (negative) to n.
- Blue gate: shooting raises its value; touching it adds it.
- Enemy group: hp = enemy_hp each; alive ones that reach the troop kill contact_loss soldiers each;
  fire-throwers hurt from range (fire_dps soldiers/s each while within fire_range_t s).
- Touching a live barrel kills the soldiers it touches (overlap share of the army).
- Spike field: standing still on it wounds the soldiers on it once (spike_first share lost); moving sideways while a field
  is under the army kills the soldiers on it (Brian: stand where the guide stands and stop moving).
"""
import numpy as np

PARAMS = dict(dps_per=1.0, hero_dps=8.0, range_t=6.5, vmax=2.4, units_per=3.0, red_gain=0.5, blue_gain=0.5,
              enemy_hp=3.0, contact_loss=1.0, fire_dps=0.6, fire_range_t=2.5, wall_half=0.06, edge=0.42,
              hw0=0.04, hw_k=0.012, red_ok=-5, spike_first=0.1, spike_dur=0.8, spike_step=0.03)
KIND = {"barrel": 0, "red": 1, "blue": 2, "enemy": 3, "spike": 4}


class Stage:
    """Map objects as arrays (fixed for a stage)."""
    def __init__(self, m, params=None):
        self.p = dict(PARAMS, **(params or {})); objs = m["objects"]; self.wall = m.get("wall")
        self.kind = np.array([KIND[o["kind"]] for o in objs], int)
        self.x = np.array([o["x"] for o in objs], float); self.w = np.array([o.get("w", 0.2) for o in objs], float)
        self.t = np.array([o["arrive"] for o in objs], float)
        p = self.p
        hp = []
        for o in objs:
            if o["kind"] == "barrel": hp.append(float(o.get("hp") or 50))
            elif o["kind"] == "enemy": hp.append(p["enemy_hp"] * (o.get("n") or 1))
            else: hp.append(1e9)  # gates and spikes never break
        self.hp0 = np.array(hp, float)
        self.val0 = np.array([float(o["value"]) if o.get("value") is not None else (-999.0 if o["kind"] == "red" else 0.0) for o in objs])  # unread red = assume deadly
        self.reward = [o.get("reward") for o in objs]
        self.fire = np.array([bool(o.get("fire")) for o in objs])
        self.n_enemy = np.array([float(o.get("n") or 0) for o in objs])

    def __len__(self): return len(self.t)


class State:
    __slots__ = ("t", "x", "n", "heroes", "hp", "val", "done", "pen", "log")

    def __init__(self, st, x0=0.0, n0=1.0):
        self.t, self.x, self.n, self.heroes = 0.0, x0, n0, 0
        self.hp, self.val = st.hp0.copy(), st.val0.copy(); self.done = np.zeros(len(st), bool); self.pen = 0.0; self.log = []

    def copy(self):
        s = State.__new__(State); s.t, s.x, s.n, s.heroes, s.pen = self.t, self.x, self.n, self.heroes, self.pen
        s.hp, s.val, s.done, s.log = self.hp.copy(), self.val.copy(), self.done.copy(), self.log  # log is shared (planner); sim.run copies
        return s


def half_width(st, n): return st.p["hw0"] + st.p["hw_k"] * np.sqrt(max(n, 0.0))


def step(st, s, target, dt=0.1, log=False):
    """Advance one dt: move toward target, shoot, resolve arrivals. Mutates s."""
    p = st.p; target = float(np.clip(target, -p["edge"], p["edge"]))
    mv = float(np.clip(target - s.x, -p["vmax"] * dt, p["vmax"] * dt)); s.x += mv; s.t += dt
    hw = half_width(st, s.n); dx = np.abs(st.x - s.x); col = dx < hw + st.w / 2
    on = (st.kind == 4) & (st.t <= s.t) & (s.t < st.t + p["spike_dur"]) & col  # spike fields under the army now
    if abs(mv) > 1e-3 and on.any():
        i = int(np.flatnonzero(on)[0]); share = float(np.clip((hw + st.w[i] / 2 - dx[i]) / (2 * hw), 0, 1))
        loss = s.n * share * min(1.0, abs(mv) / p["spike_step"]); s.n -= loss; s.pen += loss
        if log: s.log.append((round(s.t, 2), "spike_move", i, round(loss, 1)))
    ahead = (~s.done) & (st.t > s.t) & (st.t - s.t < p["range_t"])
    # shoot the nearest thing in the column (unless under the wall: arrows lost)
    under_wall = st.wall is not None and abs(s.x - st.wall) < p["wall_half"]
    tg = np.flatnonzero(ahead & col)
    if len(tg) and not under_wall:
        i = tg[np.argmin(st.t[tg])]; dmg = p["dps_per"] * (s.n + p["hero_dps"] * s.heroes) * dt
        k = st.kind[i]
        if k == 1: s.val[i] = min(0.0, s.val[i] + p["red_gain"] * dmg) if s.val[i] > -900 else s.val[i]
        elif k == 2: s.val[i] += p["blue_gain"] * dmg
        else:
            s.hp[i] -= dmg
            if s.hp[i] <= 0:
                s.done[i] = True
                if k == 0:
                    r = st.reward[i]
                    if r == "hero": s.heroes += 1
                    else: s.n += p["units_per"] if r == "units" else 1.0
                if log: s.log.append((round(s.t, 2), "broke", int(i)))
    # fire-throwers in range hurt us
    fz = (~s.done) & st.fire & (st.t > s.t) & (st.t - s.t < p["fire_range_t"])
    if fz.any(): s.n -= p["fire_dps"] * dt * float(np.minimum(st.n_enemy[fz], 3).sum())
    # arrivals
    arr = np.flatnonzero((~s.done) & (st.t <= s.t))
    for i in arr:
        s.done[i] = True; touch = col[i]
        if not touch: continue
        k = st.kind[i]
        if k == 0 and s.hp[i] > 0:
            share = float(np.clip((hw + st.w[i] / 2 - dx[i]) / (2 * hw), 0, 1)); loss = s.n * share; s.n -= loss; s.pen += 2 * loss
            if log: s.log.append((round(s.t, 2), "box_hit", int(i), round(loss, 1)))
        elif k == 1:
            v = s.val[i]
            if v < p["red_ok"]: s.pen += 100 + (abs(v) if v > -900 else 100)  # Brian's rule: never touch a red gate worse than -5
            s.n += max(v, -1e3)
            if log: s.log.append((round(s.t, 2), "red", int(i), round(v)))
        elif k == 2:
            s.n += s.val[i]
            if log: s.log.append((round(s.t, 2), "blue", int(i), round(s.val[i])))
        elif k == 4:  # spikes reach the army: standing still only wounds the soldiers on the field (moving is charged above)
            share = float(np.clip((hw + st.w[i] / 2 - dx[i]) / (2 * hw), 0, 1)); loss = s.n * share * p["spike_first"]; s.n -= loss
            if log: s.log.append((round(s.t, 2), "spike", int(i), round(loss, 1)))
        elif k == 3:
            alive = max(s.hp[i], 0) / p["enemy_hp"]; s.n -= p["contact_loss"] * alive
            if log and alive > 0: s.log.append((round(s.t, 2), "enemy_hit", int(i), round(alive, 1)))
    s.n = max(s.n, 0.0)
    return s


def score(s): return s.n + 4 * s.heroes - s.pen - (1000 if s.n <= 0 and s.heroes == 0 else 0)


def run(st, path, t_end=None, dt=0.1, x0=0.0, n0=1.0):
    """path: [(t, x)] targets (step function). Returns final State with event log and an army trace."""
    s = State(st, x0, n0); s.log = []; t_end = t_end or (float(st.t.max()) + 1 if len(st) else 10.0)
    pt = np.array([q[0] for q in path]); px = np.array([q[1] for q in path]); trace = []
    while s.t < t_end:
        k = int(np.searchsorted(pt, s.t, side="right")) - 1; step(st, s, px[max(k, 0)], dt, log=True)
        trace.append((round(s.t, 2), round(s.x, 3), round(s.n, 1)))
    s.log = list(s.log); return s, trace
