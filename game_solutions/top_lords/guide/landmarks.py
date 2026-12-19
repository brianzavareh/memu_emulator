"""Fit the video -> our screen x mapping (KX, offset) from landmarks seen in both at the same battle time:
spike pads and barrels, measured from the road centre (no-wall stages) or the wall. Road widths are the fallback."""
import glob, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent"))
import perceive as P
from boxes import boxes
from road import wall_x
from auto import road_span


def marks(f):
    """[(x, y_bottom, kind)] screen fractions."""
    f = cv2.resize(f, (800, 1280))
    return [((a + b) / 2, d, "spike") for a, b, c, d in P.spikes(f)] + [(x, y, "barrel") for x, y, w in boxes(f)]


def ref(f, roadc):
    if roadc: a, b = road_span(f); return (a + b) / 2
    w = wall_x(f); return None if np.isnan(w) else w


def fit(video_frames, our_frames, roadc, dy=0.04):
    """video_frames / our_frames: {t: BGR frame} at the same battle times. Returns (kx, off, n pairs) for
    x_ours - ref_ours = kx * (x_vid - ref_vid) + off, or None with fewer than 6 pairs."""
    gv, go = [], []
    for t in sorted(set(video_frames) & set(our_frames)):
        fv, fo = video_frames[t], our_frames[t]; rv, ro = ref(fv, roadc), ref(fo, roadc)
        if rv is None or ro is None: continue
        mv, mo = marks(fv), marks(fo)
        for xv, yv, kv in mv:  # pair each video landmark with the one of the same kind at about the same height
            c = [(abs(yo - yv), xo) for xo, yo, ko in mo if ko == kv and abs(yo - yv) < dy]
            if c: gv.append(xv - rv); go.append(min(c)[1] - ro)
    if len(gv) < 6: return None
    gv, go = np.array(gv), np.array(go)
    for _ in range(2):  # drop wrong pairings (another barrel of the row) and refit
        A = np.c_[gv, np.ones_like(gv)]; k, o = np.linalg.lstsq(A, go, rcond=None)[0]; r = np.abs(go - (k * gv + o))
        keep = r < max(0.03, 2.5 * np.median(r)); gv, go = gv[keep], go[keep]
    A = np.c_[gv, np.ones_like(gv)]; k, o = np.linalg.lstsq(A, go, rcond=None)[0]
    return float(k), float(o), int(len(gv))


def from_run(video, t0, run_dir, roadc, step=0.5):
    """Fit from a saved try (t*.jpg) against the guide video (battle starts at t0 s in the video)."""
    import auto
    fs = sorted(glob.glob(os.path.join(run_dir, "t*.jpg")))
    ours = {}
    for p in fs:
        t = round(float(os.path.basename(p)[1:-4]) / step) * step
        if t not in ours and 1.0 <= t: ours[t] = cv2.imread(p)
    vid = auto.frames_at(video, [t0 + t for t in ours]); vid = {round(k - t0, 3): v for k, v in vid.items()}
    ours = {round(k, 3): v for k, v in ours.items()}
    return fit(vid, ours, roadc)


def spike_holds(video, t0, plan_csv, hw=0.07, army=(0.62, 0.85), step=0.2):
    """Brian: when the video goes onto spikes, stand exactly where it stands and don't move until it leaves.
    [[t_start, t_end, world_x]] battle times where the video's army is on a spike pad; world x = x - reference (guide units)."""
    import auto
    p = np.loadtxt(plan_csv, delimiter=",", skiprows=1); T = p[:, 0]; on = []
    ts = list(np.arange(0.0, T[-1], step)); fr = auto.frames_at(video, [t0 + t for t in ts])
    for t in ts:
        f = fr.get(t0 + t)
        if f is None: on.append(False); continue
        i = int(np.argmin(np.abs(T - t))); x = p[i, 1]
        on.append(any(y1 > army[0] and y0 < army[1] and x + hw > a and x - hw < b for a, b, y0, y1 in P.spikes(cv2.resize(f, (800, 1280)))))
    out = []; i = 0
    while i < len(ts):
        if not on[i]: i += 1; continue
        j = i
        while j + 1 < len(ts) and (on[j + 1] or (j + 2 < len(ts) and on[j + 2])): j += 1  # bridge one missed read
        if ts[j] - ts[i] >= 0.6:
            m = (T >= ts[i]) & (T <= ts[j]); out.append([round(ts[i], 2), round(ts[j] + step, 2), round(float(np.median(p[m, 1] - p[m, 2])), 4)])
        i = j + 1
    return out


def spike_fields(video, t0, plan_csv, army=(0.62, 0.85), step=0.2, t1=None):
    """Every spike field that reaches the army in the guide: [[t_reach, t_past, x0, x1, on]] (battle time, screen x of the
    field relative to the road centre in guide units, on = the video's army stands on it). Brian: around every field the
    finger only does the video's own moves."""
    import auto
    p = np.loadtxt(plan_csv, delimiter=",", skiprows=1); T = p[:, 0]; t1 = t1 or float(T[-1])
    ts = list(np.arange(0.0, t1, step)); fr = auto.frames_at(video, [t0 + t for t in ts]); tracks = []
    for t in ts:
        f = fr.get(t0 + t)
        if f is None: continue
        f = cv2.resize(f, (800, 1280)); rc = ref(f, True) or 0.5
        for a, b, y0, y1 in P.spikes(f):
            if not (y1 > army[0] and y0 < army[1]): continue
            a, b = a - rc, b - rc
            tr = next((k for k in tracks if t - k[1] <= 2 * step + 1e-6 and min(b, k[3]) - max(a, k[2]) > 0), None)
            if tr: tr[1] = t; tr[2] = min(tr[2], a); tr[3] = max(tr[3], b)
            else: tracks.append([t, t, a, b])
    out = []
    for ta, tb, a, b in tracks:
        if tb - ta < 0.3: continue  # one-frame misread
        m = (T >= ta) & (T <= tb + step); vx = p[m, 1] - p[m, 2] if m.any() else np.array([np.nan])
        hw = 0.07
        on = bool(np.nanmedian(((vx + hw > a) & (vx - hw < b)).astype(float)) > 0.5)
        out.append([round(float(ta), 2), round(float(tb + step), 2), round(float(a), 3), round(float(b), 3), on])
    return sorted(out)
