"""Live play: perceive -> update the stage map -> re-plan the next seconds (model-predictive control), plus a per-frame
guard that never lets the army touch a red gate worse than -5.

Used from guide/replay_held.py in moves mode when AGENT=<map.json> is set (the move player streams the finger; this
module only changes where it should go). Works with no map at all (first try of a new stage): it plans on what it sees.
"""
import json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import perceive as P, scout, sim, plan as PL  # noqa: E402

RED_OK = -5          # Brian: a red gate of -5 or better is fine to walk through; -80 kills every regular soldier
GUARD_Y = (0.48, P.TROOP_Y + 0.03)  # red gates this low on the screen reach the troop within ~2 s
HORIZON = 10.0


def _plan_job(m, params, t, x, n, heroes, done_before):
    st = sim.Stage(m, params); s = sim.State(st, x, n); s.t = t; s.heroes = heroes; s.done |= st.t <= done_before
    path, end = PL.plan(st, t_end=t + HORIZON, width=26, state=s)
    return path, end.n


class _Worker:
    """The planner in its own Python process (pure Python in-process would stall the 60 Hz finger thread).
    A plain child process talking JSON lines: multiprocessing's spawn would re-run the player script on Windows."""
    def __init__(self):
        self.p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def __call__(self, *args):
        self.p.stdin.write(json.dumps(args) + "\n"); self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline()); return [tuple(q) for q in r[0]], r[1]

    def close(self):
        try: self.p.kill()
        except Exception: pass


def red_threats(f, army_l, army_r, values=None):
    """Red gates about to reach the army: [(left, right) screen fractions]. values: dict box-centre -> read value."""
    H, W = f.shape[:2]; out = []
    for s in P.signs(f, ocr=False):
        if s["kind"] != "red": continue
        x, y, w, h = s["box"]; yb = (y + h) / H
        if not GUARD_Y[0] <= yb <= GUARD_Y[1]: continue
        l, r = x / W, (x + w) / W
        if r < army_l or l > army_r: continue
        v = P.read_number(f, (x + w // 8, y + h // 8, w - w // 4, h - h // 4))
        if v is not None and -v >= RED_OK: continue  # small one (-1 .. -5): harmless, don't dodge
        if v is None and s["fill"] < 0.75: continue  # no number and ragged: red enemies / blood, not a gate
        out.append((l, r, None if v is None else -v))
    return out


def boss_threats(f, army_top=0.66):
    """Lanes to keep out of: the column in front of a boss about to strike, and live green poison pools.
    Rider (pale-gold horseman, N12/N15 end boss) throws poison down its own lane: avoid its column whenever it is
    within ~0.15 screen of the army. Other bosses (sword knights) hit what is in front once they reach the army."""
    out = []
    for b in P.bosses(f):
        near = b["y_bottom"] >= army_top - (0.15 if b["rider"] else 0.05)
        if near: out.append((b["x0"] - 0.03, b["x1"] + 0.03, "rider" if b["rider"] else "boss"))
    out += [(x0, x1, "poison") for x0, x1, y0, y1 in P.poison(f) if y1 > army_top - 0.1]
    return out


SPIKE = {"hit": -99.0}
SPIKE_ALLOW = 0.04  # screen width the army edge may stand on a spike field (about one soldier column, as the guides do)
SPIKE_GAP = 3.0     # a second field within this many seconds of the first kills: then no overlap at all


def spike_threats(f, troop_x, hw, army_top=0.66, now=None, target_x=None):
    """Spike fields (Brian: touching one field hurts once, the next one right behind it kills). The videos stand on one
    field when the plan needs it (N13 middle gate: ~3 s on the pad) and stay fully clear of the others. A field is allowed
    only while the plan's target stands on it and it is the first field of this stretch; every other field at the army's
    height is a threat with no grazing (N13: our army edge grazed the first pad at 12.6 s, then the second killed)."""
    now = time.perf_counter() if now is None else now; out = []
    for x0, x1, y0, y1 in P.spikes(f):
        if y1 < army_top - 0.06 or y0 > army_top + 0.12: continue  # not at the army's height
        on = troop_x + hw > x0 + 0.005 and troop_x - hw < x1 - 0.005
        same = SPIKE.get("y0") is not None and now - SPIKE["hit"] < 0.8 and y0 >= SPIKE["y0"] - 0.03  # the field we got on, scrolled on
        fresh = now - SPIKE["hit"] > SPIKE_GAP  # no field touched lately: this one would be the first
        planned = target_x is not None and target_x + hw > x0 and target_x - hw < x1
        deep = min(troop_x + hw, x1) - max(troop_x - hw, x0) > SPIKE_ALLOW  # more than the army edge on it
        if on and (same or (fresh and (planned or deep))):
            SPIKE.update(hit=now, y0=max(SPIKE["y0"], y0) if same and SPIKE.get("y0") is not None else y0)
            if planned or same: continue
        elif planned and fresh: continue
        out.append((x0, x1, "spike"))
    return out


def threats(f, army_top=0.66, bosses=True, troop_x=None, hw=0.03, target_x=None):
    """All lanes to keep out of in this frame: [(left, right, name)] screen fractions (~0.16 s with a gate in view)."""
    th = [(l, r, f"red{v}") for l, r, v in red_threats(f, 0.0, 1.0)]
    if bosses: th += boss_threats(f, army_top) + (spike_threats(f, troop_x, hw, army_top, target_x=target_x) if troop_x is not None else [])
    return th


def guard(f, tgt_world, troop_x, hw, div, lim, margin=0.02, army_top=0.66, bosses=True, th=None):
    """Shift the target (world = screen - div) so the army (now and at the target) stays clear of big red gates,
    a boss's strike lane, poison pools and spike fields (bosses=False skips all but red gates). Returns (target, note).
    th: threats() precomputed off the control loop."""
    tx = tgt_world + div; lo, hi = min(troop_x, tx) - hw - margin, max(troop_x, tx) + hw + margin
    if th is None: th = threats(f, army_top, bosses, troop_x, hw)
    th = [z for z in th if z[1] >= lo and z[0] <= hi]
    if not th: return tgt_world, ""
    def clear(c): return all(c + hw + margin <= l or c - hw - margin >= r for l, r, _ in th)
    cands = sorted({l - hw - margin for l, _, _ in th} | {r + hw + margin for _, r, _ in th})
    ok = [c - div for c in cands if clear(c) and lim[0] <= c - div <= lim[1]]
    if clear(tx) and clear(troop_x): return tgt_world, ""
    names = "+".join(z[2] for z in th)  # no commas: the note goes into log.csv
    if not ok: return tgt_world, f"unavoidable({names}) "
    return min(ok, key=lambda c: abs(c - tgt_world)), f"guard({names}) "


class Live:
    """Online map + re-planning. target(t) -> world x (guide units like moves.json keys; replay_held multiplies by KX)."""
    def __init__(self, map_path=None, params=None, road_w=0.59, kx=0.72, replan=1.5, keys=None):
        self.stored = json.load(open(map_path)) if map_path and os.path.exists(map_path) else None
        self.params = params or {}; self.road_w = road_w; self.kx = kx; self.replan = replan
        self.scenes = []; self.frame = None; self.state = (0.0, 0.0, 1.0); self.lock = threading.Lock()
        k0 = [[0.0, 0.0], [HORIZON, 0.0]]
        if keys is not None: k0 = keys  # the offline plan (run.py planned it before the battle)
        elif self.stored:  # a known stage: start with the full offline plan, refine live (takes seconds)
            st = sim.Stage(self.stored, self.params); path, _ = PL.plan(st)
            k0 = PL.to_keys(path, st.p["vmax"], float(st.t.max()) + 1 if len(st) else 60.0, road_w, kx)
        self.keys = np.array(k0, float); self.worker = _Worker(); self.pool = ThreadPoolExecutor(1); self.job = None; self.last_plan = -9.0
        self.stop = False; threading.Thread(target=self._perceive_loop, daemon=True).start()

    def observe(self, t, f, lane_x, n):
        """Called by the player every frame: newest frame + where we are (lane units) + army size."""
        self.frame = (t, f); self.state = (t, lane_x, n)
        if self.job is not None and self.job.done():
            try:
                path, _ = self.job.result(); t0 = self.job_t
                new = PL.to_keys(path, self.params.get("vmax", sim.PARAMS["vmax"]), t0 + HORIZON, self.road_w, self.kx)
                with self.lock:  # keep the past, replace the future
                    old = self.keys[self.keys[:, 0] < t0]
                    self.keys = np.vstack([old, [[t0, float(np.interp(t0, self.keys[:, 0], self.keys[:, 1]))]], [[k[0], k[1]] for k in new if k[0] > t0]])
            except Exception as e: print("agent plan failed:", e, flush=True)
            self.job = None
        if self.job is None and t - self.last_plan >= self.replan and len(self.scenes) >= 3:
            m = scout.merge(self.stored, scout.build(list(self.scenes)))
            self.job_t = t + 0.3; self.last_plan = t
            self.job = self.pool.submit(self.worker, m, self.params, self.job_t, float(lane_x), float(max(n, 1.0)), 0, float(t))

    def _perceive_loop(self):
        last = -1.0
        while not self.stop:
            fr = self.frame
            if fr is None or fr[0] - last < 0.25: time.sleep(0.03); continue
            last = fr[0]
            try: self.scenes.append((fr[0], P.scene(fr[1])))
            except Exception as e: print("agent perceive failed:", e, flush=True)

    def target(self, t):
        with self.lock: return float(np.interp(t, self.keys[:, 0], self.keys[:, 1]))

    def holds(self):
        import moves as mv
        with self.lock: return mv.holds_of([[float(a), float(b)] for a, b in self.keys])

    def close(self, out_dir=None):
        self.stop = True
        if out_dir:
            with self.lock: json.dump({"keys": self.keys.round(4).tolist()}, open(os.path.join(out_dir, "agent_keys.json"), "w"))
        self.pool.shutdown(wait=False, cancel_futures=True); self.worker.close()


if __name__ == "__main__" and "--worker" in sys.argv:
    for line in sys.stdin:
        path, n = _plan_job(*json.loads(line))
        sys.stdout.write(json.dumps([path, n]) + "\n"); sys.stdout.flush()
