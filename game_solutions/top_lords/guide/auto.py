"""Stage number -> guide video -> plan -> live replay until victory (Top Lords Breakout).

    python -m game_solutions.top_lords.guide.auto 46 [--difficulty hard] [--tries 30] [--video URL] [--start map|tryagain]

Steps: find_guides (yt-dlp search) -> download -> count_survivors -> pick_guide -> build_plan (track troop +
road divider, battle-relative) -> play_stage (replay_held.py: held finger, 17 px @ 60 Hz, LESSONS.md rules) until
the result screen says VICTORY; the winning run is saved under timelines/.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
GAME = os.path.dirname(HERE)
VIDEOS = os.path.abspath(os.path.join(ROOT, "..", "videos"))  # downloads stay out of git
sys.path.insert(0, HERE)
from vworld import divider_x  # noqa: E402
from road import road_center, road_span, wall_x, half_at  # noqa: E402

KX = 0.72  # guide-video world units -> MEmu world units (road walls 0.152-0.874 video vs 0.25-0.76 MEmu)


def ytdlp(*args):
    return subprocess.run([sys.executable, "-m", "yt_dlp", *args], capture_output=True, text=True).stdout


GUIDE_CHANNELS = ["UCp6S9Vq1hObHRSd_dUEgSKg",  # PIRX Parx: "Top Lords Breakout: Hard Stage 47 - 99.81%" shorts, Hard 41-48 + Nightmare
                  "UCtnZYHqbxTj27-ue1CPFYtw",  # Look It Up Here: "... Hard Stage 47 | Walkthrough"
                  "UCeA-F4u2rxbegeovYnOPccA"]  # [ENTO] alliance breakouts: "Top Lords nightmare stage 8" (Brian's pick, not in search)


def find_guides(stage, difficulty="hard", n=50):
    """Search YouTube; keep videos whose title names this stage and difficulty. Newest/most-viewed first."""
    seen, out = set(), []
    queries = [f"ytsearch{n}:{q}" for q in (f"Top Lords Breakout {difficulty} stage {stage}", f"Top Lords Breakout: {difficulty} Stage {stage}",
               f"Top Lords Breakout {difficulty} {stage}", f"Top Lords breakout {stage}", f"Top Lords {difficulty} stage {stage}")]
    queries.append(f"https://www.youtube.com/results?search_query=Top+Lords+Breakout+{difficulty}+Stage+{stage}&sp=EgIYAQ%3D%3D")  # short videos only (Shorts)
    channels = set(GUIDE_CHANNELS)
    for q in queries:
        for line in ytdlp("--flat-playlist", "--playlist-end", str(n), "--print", "%(channel_id)s|%(title)s", q).splitlines():
            cid, title = (line.split("|", 1) + [""])[:2]
            if cid.startswith("UC") and "top lords" in title.lower(): channels.add(cid)
    queries += [f"https://www.youtube.com/channel/{c}/{tab}" for c in sorted(channels) for tab in ("shorts", "videos")]  # guide channels' own uploads
    for q in queries:  # (L47: the best guide, 0zR04fctXQs "Top Lords Breakout: Hard Stage 47 - 99.81%", was outside the first 30 of one query)
        for line in ytdlp("--flat-playlist", "--playlist-end", str(n), "--print", "%(id)s|%(view_count)s|%(title)s", q).splitlines():
            vid, views, title = (line.split("|", 2) + ["", ""])[:3]
            if vid in seen or not title_matches(title, stage, difficulty): continue
            seen.add(vid); out.append({"id": vid, "views": int(views) if views.isdigit() else 0, "title": title})
    picks = json.load(open(os.path.join(GAME, "guides.json"))).get(f"{difficulty.lower()} {stage}", [])
    for vid in picks:  # hand-picked guides (search never returns some of them)
        if vid not in seen: seen.add(vid); out.append({"id": vid, "views": 0, "title": f"(hand-picked) {difficulty} stage {stage}"})
    return sorted(out, key=lambda g: -g["views"])


def title_matches(title, stage, difficulty):
    t = title.lower()
    return "top lords" in t and bool(re.search(rf"(stage|level|lv\.?)\s*{stage}\b", t)) and difficulty.lower() in t and "chapter" not in t


def download(vid, name):
    d = os.path.join(VIDEOS, name); os.makedirs(d, exist_ok=True); p = os.path.join(d, name + ".mp4")
    if not os.path.exists(p):
        info = ytdlp("-f", "bv*[ext=mp4]/b", "-o", p, "--print", "after_move:%(upload_date)s", f"https://www.youtube.com/watch?v={vid}")
        open(os.path.join(d, "upload_date.txt"), "w").write(info.strip())
    return p


def game_crop(video):
    """(x0, x1) of the phone picture inside a pillarboxed/landscape recording, as fractions of the width."""
    v = open_video(video); n = int(v.get(7)); cols = []
    for k in np.linspace(0.2, 0.8, 7):
        v.set(1, int(n * k)); ok, f = v.read()
        if ok: cols.append((f.max(2) > 30).mean(0))
    c = np.median(cols, 0) > 0.3; xs = np.flatnonzero(c)
    return (xs[0] / len(c), (xs[-1] + 1) / len(c)) if len(xs) else (0.0, 1.0)


def open_video(video):
    """GPU video decoding (D3D11/DXVA on Windows) where the driver offers it, CPU otherwise."""
    v = cv2.VideoCapture(video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
    return v if v.isOpened() else cv2.VideoCapture(video)


def frames_at(video, times):
    """{t: frame} for video times t, in one forward pass: a seek (set) costs ~0.5 s per call on these files."""
    v = open_video(video); fps = v.get(5) or 30; want = sorted(set(round(t * fps) for t in times if t >= 0)); got, i = {}, -1
    for k in want:
        while i < k:
            if not v.grab(): return {t: got.get(round(t * fps)) for t in times}
            i += 1
        ok, f = v.retrieve(); got[k] = f if ok else None
    return {t: got.get(round(t * fps)) for t in times}


def frames(video, step=0.1, crop=None):
    v = open_video(video); fps = v.get(5); i, nxt = -1, 0.0
    while True:
        if not v.grab(): return
        i += 1; t = i / fps
        if t + 1e-6 < nxt: continue  # skipped frames are only grabbed, not converted
        ok, f = v.retrieve(); nxt += step
        if not ok: return
        if crop: W = f.shape[1]; f = f[:, int(crop[0] * W):int(crop[1] * W)]
        yield t, f


def troop_x(f):
    """Troop x (fraction of width): green HP bars, else blue cloth, in the lower half."""
    H, W = f.shape[:2]; hsv = cv2.cvtColor(f[int(.5 * H):int(.85 * H)], cv2.COLOR_BGR2HSV)
    gx = np.nonzero(cv2.inRange(hsv, (40, 140, 140), (80, 255, 255)))[1]; bx = np.nonzero(cv2.inRange(hsv, (100, 170, 90), (125, 255, 255)))[1]
    return np.median(gx) / W if len(gx) > 200 else (np.median(bx) / W if len(bx) > 300 else np.nan)


def troop_group(f, last, y0=.55, y1=.92):
    """Troop x = median of the blue unit group nearest the last x, among groups at least 30% the size of the biggest
    (soldiers on barrels and blue props are small; median of all blue drifts toward them when the army spreads)."""
    H, W = f.shape[:2]; m = cv2.inRange(cv2.cvtColor(f[int(y0 * H):int(y1 * H)], cv2.COLOR_BGR2HSV), (100, 170, 90), (125, 255, 255))
    if cv2.countNonZero(m) <= 0.0003 * H * W: return np.nan
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((int(.02 * H), int(.06 * W)), np.uint8)))
    px = np.bincount(lab[m > 0], minlength=n)  # real blue pixels per group: dilation made thin tree shadows look big (N8 guide)
    big = px[1:].max(); ks = [k for k in range(1, n) if px[k] >= 0.3 * big]
    k = min(ks, key=lambda k: abs(cen[k][0] / W - last)) if not np.isnan(last) else max(ks, key=lambda k: st[k, 4])
    return float(np.median(np.nonzero((lab == k) & (m > 0))[1])) / W


def blue_area(f, y0=.55, y1=.85):
    H, W = f.shape[:2]; m = cv2.inRange(cv2.cvtColor(f[int(y0 * H):int(y1 * H)], cv2.COLOR_BGR2HSV), (100, 170, 90), (125, 255, 255))
    return cv2.countNonZero(m) / float(W * W)


def hud_red(f):
    """Share of red pixels in the top HUD (skull + enemy counter): > 0.01 only while a battle runs (not map/splash/result)."""
    H, W = f.shape[:2]; c = cv2.cvtColor(f[:int(.14 * H), int(.35 * W):int(.70 * W)], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(c, (0, 120, 120), (8, 255, 255)) | cv2.inRange(c, (172, 120, 120), (180, 255, 255)); return cv2.countNonZero(m) / m.size


def wall_track(t, wall):
    """Wall x per frame on wall stages. The camera pans with the troop, so the wall really moves (N12: 0.49 <-> 0.68 in
    ~0.6 s; the old mode filter took that for misreads and froze a stale wall, world x off by 0.19). wall_x needs road on
    both sides of a narrow strip (divider_x also took the road-edge snow, live 0.81); gaps are interpolated in time."""
    ok = ~np.isnan(wall)
    return np.interp(t, t[ok], wall[ok]) if ok.any() else wall


def battle_span(t, run, min_len=3.0):
    """(t0, end) of the battle from the per-frame battle-HUD flags. Starts at the first HUD stretch of >= min_len s:
    a guide can open on an earlier try's result screen, whose red bar looks like the HUD for a moment (N14)."""
    if not run.any(): return 0.0, float(t[-1])
    e = np.diff(np.r_[0, run.astype(int), 0]); a, b = np.where(e == 1)[0], np.where(e == -1)[0] - 1
    k = next((i for i in range(len(a)) if t[b[i]] - t[a[i]] >= min_len), int(np.argmax(t[b] - t[a])))
    return max(0.0, float(t[a[k]]) - 0.2), float(t[b[-1]]) + 0.2


_TRACKS = {}
def track(video, step=0.1):
    """Battle-relative track: rows (t, x, div). t = 0 at the first battle frame (HUD enemy counter on screen). step 0 = every frame."""
    if (video, step) in _TRACKS: return _TRACKS[video, step]
    cache = f"{video}.track{step}.npz"  # on disk: every auto run re-reads the same guides; stale once auto.py changes
    if os.path.exists(cache) and os.path.getmtime(cache) > max(os.path.getmtime(__file__), os.path.getmtime(video)):
        z = np.load(cache, allow_pickle=True); r, m = z["r"], z["meta"].item(); m["wallpan"] = wallpan(r, m); _TRACKS[video, step] = (r, m); return _TRACKS[video, step]
    crop = game_crop(video); rows = []; last = np.nan
    for t, f in frames(video, step, crop):
        x = troop_group(f, last); last = x if not np.isnan(x) else last
        a, b = road_span(f); rows.append((t, x, divider_x(f) or np.nan, hud_red(f), (a + b) / 2, b - a, wall_x(f), *(half_at(f).get(k, np.nan) for k in "LR")))
    r = np.array(rows, float); bat = r[:, 3] > 0.01
    roadc = np.mean(~np.isnan(r[bat, 6])) < 0.25  # no white middle wall on this stage (L46): road centre between the snow edges
    if roadc: r[:, 2] = r[:, 4]  # (L47: wall seen in 51% of frames, the end-phase army covers it)
    else: r[:, 2] = wall_track(r[:, 0], r[:, 6])
    roadw = float(np.nanmedian(r[bat, 5])); halfw = None if roadc else [float(np.nanmedian(r[bat, 7])), float(np.nanmedian(r[bat, 8]))]  # wall stages: wall-to-edge width per side at the troop depth
    nw = max(1, int(round(0.5 / np.median(np.diff(r[:, 0])))))
    run = np.convolve(r[:, 3] > 0.01, np.ones(nw), "same") >= nw  # 0.5 s of battle HUD in a row
    t0, end = battle_span(r[:, 0], run)
    r = r[(r[:, 0] >= t0) & (r[:, 0] <= end), :3]; r[:, 0] -= t0
    _TRACKS[video, step] = (r, {"crop": [float(crop[0]), float(crop[1])], "t0": float(t0), "battle_len": float(end - t0), "roadc": bool(roadc), "roadw": roadw, "halfw": halfw})
    np.savez(cache, r=_TRACKS[video, step][0], meta=np.array(_TRACKS[video, step][1], dtype=object))
    r, m = _TRACKS[video, step]; m["wallpan"] = wallpan(r, m)
    return _TRACKS[video, step]


def wallpan(r, meta):  # the camera pans the wall sideways (N12 0.49 <-> 0.63): live play must keep reading it
    return bool(not meta.get("roadc") and np.nanpercentile(r[:, 2], 95) - np.nanpercentile(r[:, 2], 5) > 0.06)


def count_survivors(video):
    """Soldiers alive just before the win, in units of the starting soldier (blue area ratio)."""
    r, meta = track(video); crop = meta["crop"]; t0 = meta["t0"]; L = meta["battle_len"]; meta = dict(meta)
    start, end = [], []
    for t, f in frames(video, 0.1, crop):
        bt = t - t0
        if 0.5 <= bt <= 2.5: start.append(blue_area(f))
        if L - 2.0 <= bt <= L - 0.3: end.append(blue_area(f))
    one = np.median(start) if start else np.nan
    return float(np.median(end) / one) if end and one else float("nan"), meta


def pick_guide(cands):
    """Most survivors; ties (within 10%) -> newest upload."""
    best = max(c["survivors"] for c in cands)
    tied = [c for c in cands if c["survivors"] >= 0.9 * best]
    return max(tied, key=lambda c: c.get("date", ""))


def build_plan(video, out_csv):
    """Write the guide world CSV the replay reads (t, x, div in the guide's own screen fractions)."""
    r, meta = track(video); meta = dict(meta)
    np.savetxt(out_csv, r, delimiter=",", fmt="%.4f", header="t,x,div", comments="")
    w = KX * (r[:, 1] - r[:, 2]); t = r[:, 0]; ok = ~np.isnan(w)
    # end phase = last >=5 s stretch pinned near one wall: hold still there (no corrections), like every guide
    endt, i = 99.0, 0
    while i < len(t):
        j = i
        while j + 1 < len(t) and ok[j + 1] and abs(w[j + 1] - w[i]) < 0.08: j += 1
        if ok[i] and t[j] - t[i] >= 5 and abs(w[i]) > 0.3 and t[j] > 0.6 * t[-1]: endt = float(t[i])
        i = j + 1
    meta.update(endt=endt, end_side=1 if endt < 99 and np.nanmedian(w[t >= endt]) > 0 else -1)
    return meta


def is_victory(img_path):
    """Result screen: VICTORY has the cyan Return button and no yellow Try Again."""
    f = cv2.imread(img_path)
    if f is None: return False
    H, W = f.shape[:2]
    def mean(x0, x1, y0, y1): return f[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)].reshape(-1, 3).mean(0)
    b, g, r = mean(.40, .60, .845, .87)  # Return button centre
    yb, yg, yr = mean(.27, .40, .84, .875)  # Try Again button
    return b > 150 and g > 150 and r < 140 and not (yr > 190 and yg > 150 and yr - yb > 50)


def deviation_summary(log_csv, plan_csv):
    """One line per try: how long it lasted, first divergence from the guide, and how often each rule overrode it."""
    import deviation as dv
    rows = dv.read_log(log_csv); ref = float(np.nanmedian([r[3] for r in rows if 1.5 <= r[0] <= 2.0] or [np.nan]))
    tv, wv = dv.plan_world(plan_csv); dev = dv.deviations(rows, tv - 0.1, wv, ref)
    last = max((r[0] for r in rows if not np.isnan(r[1])), default=0)
    first = next((d for d in dev if d[5] and d[0] > 2.5), None); rules = {}
    for d in dev:
        for r in d[4].split():
            if r != "follow": rules[r] = rules.get(r, 0) + 1
    line = f"  survived {last:.1f}s, off-guide {sum(d[5] for d in dev)}/{len(dev)} half-seconds, first at {first[0] if first else '-'}s ({first[4] if first else ''}), rules {rules}"
    try:
        lt = np.array([float(l.split(",")[0]) for l in open(log_csv)]); lx = np.array([float(l.split(",")[1] or "nan") for l in open(log_csv)])
        g = np.loadtxt(plan_csv, delimiter=",", skiprows=1, usecols=(0, 1)); T = min(last, g[-1, 0])
        (n1, d1), (n2, d2) = path_stats(lt, lx, T), path_stats(g[:, 0], g[:, 1], T)
        flag = "  TOO MANY MOVES" if n1 > 1.1 * n2 + 1 or d1 > 1.1 * d2 else ""
        line += f"\n  movement to {T:.0f}s: ours {n1} direction changes, {d1:.2f} screen travelled; video {n2}, {d2:.2f}{flag}"
        if T > 14:  # the spike/gate stretch Brian watches (N13 13-30 s)
            k1, k2 = (lt >= 13) & (lt <= 30), (g[:, 0] >= 13) & (g[:, 0] <= 30); T2 = min(T, 30) - 13
            (m1, e1), (m2, e2) = path_stats(lt[k1] - 13, lx[k1], T2), path_stats(g[k2, 0] - 13, g[k2, 1], T2)
            line += f"\n  movement 13-{13 + T2:.0f}s: ours {m1} direction changes, {e1:.2f} travelled; video {m2}, {e2:.2f}"
        runs, cur = [], []  # each spike hold: the finger px must not change (Brian: no left/right on spikes)
        for l in open(log_csv):
            c = l.rstrip().split(",")
            if len(c) > 6 and "HOLD" in c[6]: cur.append(float(c[6].split()[-1]))
            elif cur: runs.append(cur); cur = []
        if cur: runs.append(cur)
        if runs:
            sp = [max(r) - min(r) for r in runs]
            line += f"\n  spike holds: finger span {' / '.join(f'{v:.0f}' for v in sp)} px" + ("  FINGER MOVED ON SPIKES" if max(sp) > 1 else " (still)")
    except Exception as e: line += f"\n  movement check failed: {e}"
    return line


def path_stats(t, x, T, thr=0.03, dt=0.1):
    """Brian: never add movements the video doesn't make. Direction changes (> thr screen) and distance between turns, up to T s."""
    m = (t <= T) & ~np.isnan(x)
    if m.sum() < 2: return 0, 0.0
    tt = np.arange(0, T, dt); k = np.convolve(np.interp(tt, t[m], x[m]), np.ones(3) / 3, "same")[1:-1]  # smooth single-frame tracker noise
    e = [k[0]]; d = 0; n = 0
    for v in k[1:]:
        if d >= 0 and v < e[-1] - thr: d = -1; n += 1; e.append(v)
        elif d <= 0 and v > e[-1] + thr: d = 1; n += 1; e.append(v)
        elif (d >= 0 and v > e[-1]) or (d <= 0 and v < e[-1]): e[-1] = v
    return n - 1 if n else 0, float(np.sum(np.abs(np.diff(e))))


def play_stage(stage, plan_csv, meta, tries, start="tryagain", difficulty="hard"):
    env = dict(os.environ, STEP=os.environ.get("STEP", "17"), RATIO="1.07", HOLDUNTIL=os.environ.get("HOLDUNTIL", "6"), WALL="0" if meta.get("roadc") else "0.08", DODGE="1", ARMYW="1" if meta.get("roadc") else "0", EARLY=os.environ.get("EARLY", "0.25"), SSHIFT="0", BXOFF="0",
               OPENAIM="0", SKIPTAP="0", ENDT=str(meta.get("endt", 99)), ENDSIDE=str(meta.get("end_side", 1)))
    if start != "tryagain": env["STARTTAP"] = start
    env.update(WALLGUIDE="1", DODGEGUIDE="1", CLAMP="1", CARDPRESS=os.environ.get("CARDPRESS", "0"), OPENLEAD=os.environ.get("OPENLEAD", "0.15"))  # a finger pressed during the card is never honoured (tested N8: troop frozen); first move on the guide's time  # follow the guide's side of the wall, no dodge from boxes the guide breaks, stay in its range
    if not meta.get("roadc") and not meta.get("wallpan"): env["DIVLOCK"] = "1"  # a panning camera moves the wall: locking it made N12 fixes add -0.25 bias at 7 s
    if isinstance(meta.get("halfw"), list) and not meta.get("roadc"): env["GUIDE_HALF"] = ",".join(f"{h:.4f}" for h in meta["halfw"])
    if meta.get("roadc"): env["ROADC"] = "1"; env["GUIDE_ROADW"] = f"{meta['roadw']:.4f}"  # wall stages: the wall splits the road, keep KX 0.72
    if meta.get("moves"): env["MOVES"] = meta["moves"]  # exact guide moves (moves.py): replaces the rule layers
    if meta.get("moves"): env["COACH"] = os.path.join(GAME, "timelines", f"coach_{stage}_{difficulty}.json")  # Coach page pins (studio/coach.py)
    env["TL"] = f"breakout_{stage}_{difficulty}"; os.makedirs(os.path.join(GAME, "timelines", "tries"), exist_ok=True); env["TL"] = "tries/" + env["TL"]
    py = sys.executable; end = f"{meta['battle_len'] + 1:.1f}"
    for k in range(1, tries + 1):
        n = f"{stage}{k + int(os.environ.get("TRY0", "0")):03d}"
        subprocess.run([py, "-u", os.path.join(HERE, "replay_held.py"), n, os.environ.get("LEAD", "0.1"), "0.05", "0", "-0.1", "60", "0.4", plan_csv, "0", end, "0.7", "3", "0"],
                       cwd=ROOT, env=env, stdin=subprocess.DEVNULL)
        env.pop("STARTTAP", None)  # later tries start from Try Again
        if os.path.exists(os.path.join(ROOT, "screens", "coach_stop")): print(f"try {k}: stopped from the Coach page", flush=True); return None
        shot = os.path.join(ROOT, "screens", f"lvl36_run{n}", "end.jpg")
        won = is_victory(shot); print(f"try {k}: {'VICTORY' if won else 'defeat'}", flush=True)
        try: print(deviation_summary(os.path.join(ROOT, "screens", f"lvl36_run{n}", "log.csv"), plan_csv), flush=True)
        except Exception as e: print("deviation summary failed:", e)
        try: import cleanup; cleanup.trim_videos(stage, difficulty, int(os.environ.get("KEEPVIDEOS", "10")))
        except Exception as e: print("video trim failed:", e, flush=True)
        if won:
            dst = os.path.join(GAME, "timelines", f"breakout_{stage}_{difficulty}.json")
            json.dump({"stage": stage, "difficulty": difficulty, "plan": os.path.basename(plan_csv), "run": n, "env": {k2: env[k2] for k2 in
                       ("STEP", "RATIO", "HOLDUNTIL", "WALL", "DODGE", "ENDT", "ENDSIDE", "EARLY", "WALLGUIDE", "DODGEGUIDE", "CLAMP", "DIVLOCK", "ROADC", "GUIDE_HALF", "ARMYW", "MOVES", "BACKLASH", "LEAD") if k2 in env}, "meta": meta}, open(dst, "w"), indent=1)
            shutil.copy(os.path.join(ROOT, "screens", f"lvl36_run{n}", "log.csv"), dst.replace(".json", ".win_log.csv"))
            shutil.copy(plan_csv, dst.replace(".json", ".guide.csv"))
            if meta.get("moves"): shutil.copy(meta["moves"], dst.replace(".json", ".moves.json"))
            if os.environ.get("CLEANUP", "1") == "1":  # stage passed: drop its other runs, tries and guide downloads (cleanup.py)
                try: import cleanup; cleanup.after_win(stage, difficulty)
                except Exception as e: print("cleanup failed:", e, flush=True)
            return k
    return None


def guide_title(video, meta):
    """(difficulty, stage) read from the guide's own battle title (OCR), to refuse a guide of another stage."""
    from campaign import read_title
    v = cv2.VideoCapture(video); seen = []
    for dt in (1.0, 3.0, 6.0, 10.0):
        v.set(0, (meta["t0"] + dt) * 1000); ok, f = v.read()
        if not ok: continue
        W = f.shape[1]; f = f[:, int(meta["crop"][0] * W):int(meta["crop"][1] * W)]
        t = read_title(cv2.resize(f, (800, int(800 * f.shape[0] / f.shape[1]))))
        if t: seen.append(t)
    if not seen:  # recordings cropped above the battle title: read the result screen at the end instead
        from studio.puzzle import _tesseract
        n = v.get(7) / v.get(5)
        for dt in (3.0, 2.0, 1.0, 0.5):
            v.set(0, (n - dt) * 1000); ok, f = v.read()
            if not ok: continue
            g = cv2.cvtColor(f[:int(.35 * f.shape[0])], cv2.COLOR_BGR2GRAY)
            m = re.search(r"(hard|nightmare|prologue)\s*stage\s*(\d+)", _tesseract().image_to_string(cv2.threshold(g, 200, 255, 1)[1], config="--psm 6").lower())
            if m: seen.append((m.group(1), int(m.group(2))))
    return max(set(seen), key=seen.count) if seen else None


def bot_lock():
    """Only one bot drives the emulator: a second auto run exits while the first is alive."""
    p = os.path.join(ROOT, "screens", ".bot.lock"); os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        pid = int(open(p).read() or 0)
        alive = pid and subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout.count(str(pid)) > 0
        if alive and pid != os.getpid(): sys.exit(f"another bot is running (pid {pid}); stop it first")
    open(p, "w").write(str(os.getpid()))


def play_once(stage, plan_csv, start, d):
    """One try per call for tune.py: (meta) -> (won, log.csv path)."""
    st = [start]
    def play(meta):
        os.environ["TRY0"] = str(int(os.environ.get("TRY0", "0")) + 1)
        k = play_stage(stage, plan_csv, meta, 1, st[0], d); st[0] = "tryagain"
        return bool(k), os.path.join(ROOT, "screens", f"lvl36_run{stage}{1 + int(os.environ['TRY0']):03d}", "log.csv")
    return play


def solve(stage, d, tries=30, video=None, candidates=4, start="tryagain", tune=False):
    """Guide search -> plan -> replay until VICTORY. Returns the winning try number, None, or "no-guide"."""
    if video and os.environ.get("QUICK") == "1":  # Coach: reuse the guide analysis of the last run (it takes a minute or more)
        vid = re.sub(r".*(?:v=|shorts/|youtu\.be/)", "", video).split("&")[0]; dd = os.path.join(VIDEOS, f"lvl{stage}{d[0]}_{vid}")
        if os.path.exists(os.path.join(dd, "meta.json")):
            meta = json.load(open(os.path.join(dd, "meta.json"))); print("quick start: cached guide analysis", flush=True)
            return play_stage(stage, os.path.join(dd, "plan_world.csv"), meta, tries, start, d)
    if video: cands = [{"id": re.sub(r".*(?:v=|shorts/|youtu\.be/)", "", video).split("&")[0], "views": 0, "title": video}]
    else: cands = find_guides(stage, d)[:candidates]
    if not cands: print(f"no guide video found for {d} stage {stage}", flush=True); return "no-guide"
    for c in cands:
        c["path"] = download(c["id"], f"lvl{stage}{d[0]}_{c['id']}")
        c["date"] = open(os.path.join(os.path.dirname(c["path"]), "upload_date.txt")).read().strip()
        c["survivors"], meta0 = count_survivors(c["path"]); c["title_seen"] = guide_title(c["path"], meta0)
        print(f"{c['id']}  {c['date']}  views {c['views']}  survivors {c['survivors']:.1f}  {c['title'][:60]}  battle title {c['title_seen']}", flush=True)
    cands = [c for c in cands if c["title_seen"] == (d, stage) or (c["title_seen"] is None and os.environ.get("TITLE_CHECKED") == c["id"])]  # TITLE_CHECKED=<id>: title checked by eye (OCR misses small landscape crops). Refuse footage of another stage/difficulty
    if not cands: print(f"no guide whose battle title reads {d} stage {stage}", flush=True); return "no-guide"
    g = pick_guide(cands); plan = os.path.join(os.path.dirname(g["path"]), "plan_world.csv"); meta = build_plan(g["path"], plan)
    meta["guide"] = g["id"]
    if os.environ.get("MOVEMODE", "1") == "1":  # MOVEMODE=0: old per-frame follow with rule layers
        import moves; meta["moves"] = plan.replace("plan_world.csv", "moves.json"); moves.from_video(g["path"], meta["moves"])
        sh = os.path.join(os.path.dirname(plan), "spikeholds.json")  # where the video stands still on spikes (Brian: no moves there)
        if not os.path.exists(sh):
            import landmarks; json.dump(landmarks.spike_holds(g["path"], meta["t0"], plan), open(sh, "w"))
        sf = os.path.join(os.path.dirname(plan), "spikefields.json")  # every field reaching the army: only the video's moves there
        if not os.path.exists(sf):
            import landmarks; json.dump(landmarks.spike_fields(g["path"], meta["t0"], plan), open(sf, "w"))
        mv_ = json.load(open(meta["moves"])); mv_["spikeholds"] = json.load(open(sh)); mv_["spikefields"] = json.load(open(sf)); print("spike fields:", mv_["spikefields"], flush=True); json.dump(mv_, open(meta["moves"], "w")); print("spike holds:", mv_["spikeholds"], flush=True)
        ed = os.path.join(GAME, "timelines", f"edits_{stage}_{d}.json")  # hand edits survive the rebuild above (e.g. "waits")
        if os.path.exists(ed):
            mv_ = json.load(open(meta["moves"])); e_ = json.load(open(ed)); mv_.update({k: v for k, v in e_.items() if k != "shift"})
            for t0_, t1_, dx_ in e_.get("shift", []):  # [[t0, t1, dx]] guide units: aim a part of the army (e.g. the 8-arrow hero) under a target
                mv_["keys"] = [[a_, b_ + dx_ * float(np.clip(min(a_ - t0_, t1_ - a_) / 0.3, 0, 1))] for a_, b_ in mv_["keys"]]  # 0.3 s ramps
                mv_["holds"] = [[h_[0], h_[1], h_[2] + dx_] if t0_ + 0.3 <= h_[0] and h_[1] <= t1_ - 0.3 else h_ for h_ in mv_["holds"]]
            json.dump(mv_, open(meta["moves"], "w")); print("moves edits:", ed, flush=True)
    print("guide:", g["id"], "meta:", meta, flush=True)
    json.dump(meta, open(os.path.join(os.path.dirname(plan), "meta.json"), "w"))  # QUICK=1 replays start from this
    if tune and meta.get("moves"):
        import tune as tn
        return 1 if tn.run(stage, d, meta, g["path"], play_once(stage, plan, start, d), tries) else None
    k = play_stage(stage, plan, meta, tries, start, d)
    print(f"WON {d} {stage} on try {k}" if k else f"no win in {tries} tries", flush=True)
    return k


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage", type=int, nargs="?"); ap.add_argument("--difficulty", default="hard")
    ap.add_argument("--tries", type=int, default=30); ap.add_argument("--video", help="skip the search: this YouTube id/url")
    ap.add_argument("--start", default="tryagain", help='"tryagain" (result screen) or "x,y" of the stage node on the map')
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--tune", action="store_true", help="fix the first mistake vs the guide one move at a time (tune.py)")
    ap.add_argument("--next", action="store_true", help="find the next unfinished (orange) stage on the map and win it")
    ap.add_argument("--campaign", action="store_true", help="win every unfinished stage of --difficulty (or 'all': hard then nightmare)")
    a = ap.parse_args(); bot_lock()
    if a.stage is not None: return solve(a.stage, a.difficulty, a.tries, a.video, a.candidates, a.start, a.tune)
    import campaign
    diffs = ["hard", "nightmare"] if a.difficulty == "all" else [a.difficulty]
    campaign.run(diffs, lambda s, d, t, start="tryagain": solve(s, d, t, start=start, tune=a.tune), tries=a.tries, once=a.next)


if __name__ == "__main__":
    main()
