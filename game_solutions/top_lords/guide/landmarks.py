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
