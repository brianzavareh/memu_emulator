"""Milestone tuner: replay the guide's moves, find the FIRST moment the run falls behind the guide, fix the move
responsible (shift its timing or its end spot, one change per try), keep the change only if the run now stays with
the guide longer. Repeat from the new first mistake; step back to earlier moves when nearby fixes don't help.

    python -m game_solutions.top_lords.guide.auto 8 --difficulty nightmare --tune

"Behind the guide" = HUD enemy counter higher than the guide's at the same second, army size (blue area, in units of the starting soldier) under 80% of the guide's at that time
for 0.5 s (missed barrel, soldiers lost), or the troop away from the guide's spot for 0.5 s, or the run ending.
State is saved after every try, so a stopped tune resumes where it left off.
"""
import json, os
import numpy as np

VMAX = 1.7  # shortcut: top troop speed in video units/s (live ~1.5/s at KX 0.9), measure per stage if guides differ in scale
DTS = [(0.1, 0), (-0.1, 0), (0.2, 0), (-0.2, 0), (0, 0.02), (0, -0.02), (0.3, 0), (-0.3, 0), (0, 0.04), (0, -0.04)]


def norm(t, a):
    """Army curve in units of the starting soldier (median blue area over 0.5-2.5 s)."""
    t, a = np.asarray(t, float), np.asarray(a, float); s = a[(t >= 0.5) & (t <= 2.5)]
    one = np.median(s) if len(s) else np.nan
    return a / one if one else a * np.nan


def guide_army(video, meta):
    import auto
    ts, a = [], []
    for t, f in auto.frames(video, 0.1, meta["crop"]):
        bt = t - meta["t0"]
        if 0 <= bt <= meta["battle_len"]: ts.append(bt); a.append(auto.blue_area(f))
    return np.array(ts), norm(ts, a)


def read_live(log_csv):
    """(t, troop world x, target world x, army) from a MOVES-mode replay log (t, x, n, tgt, div, bias, act, army)."""
    rows = []
    for line in open(log_csv):
        p = line.rstrip("\n").split(",")
        if len(p) < 8 or not p[7]: continue
        x = float(p[1]) - float(p[4]) if p[1] and p[4] else np.nan
        rows.append((float(p[0]), x, float(p[3]), float(p[7])))
    r = np.array(rows, float).reshape(-1, 4); return r[:, 0], r[:, 1], r[:, 2], norm(r[:, 0], r[:, 3])


def frontier(lt, lx, ltg, la, gt, ga, tol=0.8, xtol=0.06, need=0.5, lag=0.4, react=0.15):
    """First battle time the live run is behind the guide for `need` seconds, else the run's end. Returns (t, why).
    Behind = army under tol x the guide's (its smallest value over the last `lag` s: our timing jitter), or the troop
    off its own target (sent `react` s earlier) by more than xtol: the move wasn't executed."""
    start, why = None, ""
    for t, x, a in zip(lt, lx, la):
        if t < 1.0: continue
        w = (gt >= t - lag) & (gt <= t)
        g = float(np.min(ga[w])) if w.any() else np.nan
        bad = []
        if not np.isnan(g) and not np.isnan(a) and a < tol * g: bad.append(f"army {a:.1f} vs {g:.1f}")
        if not np.isnan(x) and abs(x - float(np.interp(t - react, lt, ltg))) > xtol: bad.append("off target")
        if bad:
            if start is None: start, why = t, " ".join(bad)
            if t - start >= need: return start, why
        else: start = None
    return (float(lt[-1]) if len(lt) else 0.0), "run ended"


def enemy_frontier(lt, le, gt, ge, tol=2, need=1.0, lag=0.5):
    """First time the HUD enemy counter is higher than the guide's (we killed less) for `need` s, or None.
    Exact numbers, so this pins a missed barrel/kill to the second. Missing OCR reads (None/nan) are skipped."""
    ok = ~np.isnan(ge); gt, ge = gt[ok], ge[ok]; start = None
    for t, e in zip(lt, le):
        if np.isnan(e) or t < 1.0: continue
        w = (gt >= t - lag) & (gt <= t + 0.05)
        if not w.any(): continue
        if e > np.max(ge[w]) + max(tol, 0.05 * abs(np.min(ge))):  # counts are relative to the start (<= 0)
            start = t if start is None else start
            if t - start >= need: return start, f"enemies {e:.0f} vs {np.max(ge[w]):.0f}"
        else: start = None
    return None


def enemies(src, t0=0.0, step=0.5):
    """Enemy counter curve (t, count) in battle time from a guide video (t0 = its battle start) or a run folder."""
    import kills
    c = np.array([(t - t0, np.nan if k is None else k) for t, k in kills.curve(src, step)], float).reshape(-1, 2)
    c = c[c[:, 0] >= 0]; k = c[:, 1].copy()
    for i in range(len(k)):  # median of 3 drops single OCR misreads
        w = c[max(0, i - 1):i + 2, 1]; w = w[~np.isnan(w)]; k[i] = np.median(w) if len(w) else np.nan
    ok = ~np.isnan(k)
    if ok.any(): k = k - np.nanmax(k[ok][:4])  # enemies left minus the start count: the game's start count differs between versions (N7: 60 in the video, 56 now)
    return c[:, 0], k


def culprits(plan, f):
    """Moves that start before a mistake at time f, latest first: the nearest is checked first, then earlier ones."""
    return [i for i, m in enumerate(plan["moves"]) if m["t0"] < f + 0.3][::-1]


def measure(guide, plan, i, lt, lx, ltg, tol_t=0.05, tol_x=0.01):
    """Compare our execution of move i with the guide's own frames: (dt, dx, reason) corrections, [] if it matched.
    Arrival = first time the troop is at the move's end spot; the guide got there at its move end (t1, battle clock).
    dt cancels our lateness, dx cancels how far we stood from the guide's spot (live units -> guide units)."""
    m0, m = guide["moves"][i], plan["moves"][i]
    nxt = plan["moves"][i + 1]["t0"] if i + 1 < len(plan["moves"]) else lt[-1]
    h = (lt >= m["t1"]) & (lt <= min(m["t1"] + 0.4, nxt))
    if not h.any(): return []
    spot = float(np.median(ltg[h]))  # the target the replay sent for the guide's end spot
    w = (lt >= m["t0"]) & (lt <= nxt) & ~np.isnan(lx)
    near = lt[w][np.abs(lx[w] - spot) <= 0.015]
    out = []
    if len(near):
        late = float(near[0] - m0["t1"])
        if abs(late) >= tol_t:
            dt = float(np.clip(-round(late / 0.05) * 0.05, -0.4, 0.4))
            out.append((dt, 0.0, f"arrived {late:+.2f}s vs the video (there at {m0['t1']:.2f}s): start {-dt:.2f}s {'earlier' if dt < 0 else 'later'}"))
        st = (lt >= near[0]) & (lt <= min(near[0] + 0.5, nxt)) & ~np.isnan(lx)
    else:
        st = (lt >= m["t1"] + 0.2) & (lt <= nxt) & ~np.isnan(lx)  # never got there: how far off did it stop?
    if st.any() and abs(m["x1"]) > 0.05:
        err = float(np.median(lx[st])) - spot; kx = spot / m["x1"]
        if abs(err) >= tol_x and kx > 0.3:
            dx = round(-err / kx / 0.005) * 0.005
            out.append((0.0, dx, f"stood {err:+.3f} from the video's spot: aim {dx:+.3f} (video units)"))
    if len(near) and i + 1 < len(plan["moves"]):  # left the spot before the video did (N8 crossbow barrel): next move later
        away = lt[w & (lt > near[0])][np.abs(lx[w & (lt > near[0])] - spot) > 0.02]
        g1 = guide["moves"][i + 1]; lag = 0.02 / max(abs(g1["v"]), 0.1)  # time the troop takes to get 0.02 away
        early = float(g1["t0"] - (away[0] - lag)) if len(away) else 0.0
        if early >= tol_t:
            dt = float(np.clip(round(early / 0.05) * 0.05, 0.05, 0.4))
            out.append((dt, 0.0, f"left the spot {early:.2f}s before the video (it leaves at {guide['moves'][i + 1]['t0']:.2f}s): next move {dt:.2f}s later", i + 1))
    return out


def run(stage, d, meta, video, play, tries=60):
    """play(meta) -> (won, log_csv) runs one try with meta["moves"]. Returns True once a try wins.
    Each change is measured: the moves before the first mistake are compared with the video, nearest first, and the
    first one that was executed differently (late, early, off the spot) is corrected by the measured amount. Moves
    that matched the video are left alone (the cause is earlier). Only if every move before the mistake matched
    within 0.05 s / 0.01 does it try small shifts around the mistake, nearest move first."""
    base = os.path.splitext(meta["moves"])[0]; st_path = base + f".tune_{d}{stage}.json"
    best_path, work = base + ".tuned.json", base + ".try.json"
    guide = json.load(open(meta["moves"])); plan = guide
    state = {"best": None, "why": "", "tried": [], "log": []}
    if os.path.exists(st_path) and os.path.exists(best_path):  # resume
        state = json.load(open(st_path)); plan = json.load(open(best_path))
    gt, ga = guide_army(video, meta); et, ge = enemies(video, meta["t0"]); live = {}

    def attempt(p, label):
        json.dump(p, open(work, "w"), indent=1)
        won, log = play(dict(meta, moves=work))
        if won: json.dump(p, open(best_path, "w"), indent=1); return 1e9, "VICTORY", None
        lt, lx, ltg, la = read_live(log)
        f, why = frontier(lt, lx, ltg, la, gt, ga); live["lane"] = None
        if (~np.isnan(ge)).any():  # the guide shows an enemy counter (N8's recording doesn't: skip that OCR)
            ef = enemy_frontier(*enemies(os.path.dirname(log)), et, ge)
            if ef and ef[0] < f: f, why = ef
        try:  # barrel numbers vs the video at the same second: the only signal for a missed barrel (army area can't see it)
            import labels; nm = labels.first_mismatch(video, meta, os.path.dirname(log), t1=f + 0.5)
            if nm and nm[0] < f: f, why = nm; live["lane"] = float(nm[1].split(" at ")[1].split(":")[0]) * meta.get("roadw", 1.0)
        except Exception as e: print(f"    numbers: {e}", flush=True)
        import redgate; rg = redgate.touches(os.path.dirname(log))  # Brian: a red gate worse than -5 kills every regular soldier
        if rg: print(f"    red gates touched {rg}", flush=True)
        if rg and rg[0][0] < f: f, why = rg[0][0] - 0.3, f"red gate -{rg[0][1]}"
        print(f"  {label}: behind the guide at {f:.1f}s ({why})", flush=True)
        return f, why, (lt, lx, ltg)

    def save():
        json.dump(state, open(st_path, "w"), indent=1); json.dump(plan, open(best_path, "w"), indent=1)

    f, why, live["best"] = attempt(plan, "current moves"); lane = live.get("lane")
    f2, why2, lv2 = attempt(plan, "current moves again")  # runs vary (N8: crossbow barrel broken in 1 of 4): the earlier mistake counts
    if f2 < f: f, why, live["best"] = f2, why2, lv2
    else: live["lane"] = lane
    state.update(best=f, why=why)  # measured fresh: the run the next fix is based on
    save()
    for _ in range(tries):
        if state["best"] >= 1e9 or live["best"] is None: break
        ids = culprits(plan, state["best"]); cands = []; under = []
        if live.get("lane") is not None:  # a barrel we're behind on: first the move that parks under that barrel's lane
            under = [i for i, m in enumerate(plan["moves"]) if m["t0"] < state["best"] and abs(m["x1"] - live["lane"]) < 0.1]
            ids = under[-1:] + [i for i in ids if i not in under[-1:]]
        for i in ids:
            ms = measure(guide, plan, i, *live["best"])
            if live.get("lane") is not None and i in under[-1:]: ms = [c for c in ms if c[0] <= 0 or len(c) > 3]  # barrel behind: arrive earlier / stand closer / leave later
            ms = [(c[3] if len(c) > 3 else i, c[0], c[1], c[2]) for c in ms]  # (move, dt, dx, reason)
            cands = [(j, dt, dx, r) for j, dt, dx, r in ms if [j, dt, dx] not in state["tried"]]
            if cands: break
            print(f"  move {i} ({plan['moves'][i]['t0']:.2f}s): {'its measured fix was tried, no gain' if ms else 'matched the video'}", flush=True)
        if not cands:  # all moves before the mistake matched the video: small shifts, nearest move first
            cands = [(i, dt, dx, "small shift near the mistake") for i in ids[:2] for dt, dx in DTS if [i, dt, dx] not in state["tried"]]
        if not cands: print("no fix found for the first mistake", flush=True); break
        i, dt, dx, reason = cands[0]; state["tried"].append([i, dt, dx])
        p = __import__("moves").adjust(plan, i, dt, dx, vmax=VMAX)
        if p is None: print(f"  move {i}: {reason} needs more than top speed or overlaps, skipped", flush=True); save(); continue
        f, why, lv = attempt(p, f"move {i} ({plan['moves'][i]['t0']:.2f}s): {reason}")
        if f > state["best"] + 0.3:
            f2, why2, lv2 = attempt(p, "  confirm") if f < 1e9 else (f, why, None)  # a lucky try doesn't count: must repeat
            if min(f, f2) > state["best"] + 0.3:
                plan = p; live["best"] = lv2 or lv; state.update(best=min(f, f2), why=why2 if f2 < f else why, tried=[])
                state["log"].append([i, dt, dx, reason, state["best"]]); print(f"KEPT: now with the guide until {state['best']:.1f}s", flush=True)
        save()
    return state["best"] >= 1e9
