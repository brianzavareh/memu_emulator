"""On-screen number labels (barrel hits left, red "-N" / blue "+N" gates) and a guide-vs-run comparison at the same second.

    python labels.py <frame.png>                       -> labels
    python labels.py <guide.png> <live.png>            -> mismatches

label = (x, y, value, kind): x relative to the road centre in road widths, y as a fraction of the frame height,
kind "red" (gate on a red sign), "blue" (gate on a blue sign) or "barrel" (anything else). Generic: no stage data.
"""
import os, re, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import road

_T = None


def _ocr(img):
    global _T
    if _T is None:
        from studio.puzzle import _tesseract
        _T = _tesseract()
    s = _T.image_to_string(img, config="--psm 7 -c tessedit_char_whitelist=0123456789").strip()
    return int(s) if re.fullmatch(r"\d{1,4}", s) else None


def labels(f, y0=0.12, y1=0.9):
    """Number labels on the road. White digits with a dark outline: small white blobs whose box isn't mostly white."""
    H, W = f.shape[:2]; band = f[int(y0 * H):int(y1 * H)]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 215), (180, 45, 255))
    n, lab, st, _ = cv2.connectedComponentsWithStats(white)
    keep = np.zeros_like(white)
    for k in range(1, n):  # digit-sized blobs only (snow is big, sparks are tiny)
        x, y, w, h, a = st[k]
        if 0.008 * H <= h <= 0.04 * H and w <= 0.05 * W and a >= 0.3 * w * h * 0.4: keep[lab == k] = 255
    groups = cv2.dilate(keep, np.ones((max(3, int(.008 * H)), max(3, int(.012 * W))), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(groups)
    try: a_, b_ = road.road_span(f)
    except Exception: a_, b_ = 0.0, 1.0
    rc, rw = (a_ + b_) / 2, max(b_ - a_, 0.3)
    out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if h < 0.01 * H or w > 0.12 * W: continue
        pad = int(0.3 * h); crop = band[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        around = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV); notwhite = (around[..., 1] > 60) | (around[..., 2] < 190)
        if notwhite.mean() < 0.25: continue  # inside snow
        col = around[..., 1] > 60; hue = np.median(around[..., 0][col]) if col.any() else 0; sat = np.median(around[..., 1][col]) if col.mean() > 0.2 else 0
        kind = "red" if (hue < 8 or hue > 170) and sat > 120 else "blue" if 95 < hue < 130 and sat > 120 else "barrel"
        m = 255 - keep[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        v = _ocr(cv2.resize(m, None, fx=60 / m.shape[0], fy=60 / m.shape[0]))
        if v is None: continue
        if abs(((x + w / 2) / W - rc) / rw) > 0.5: continue  # off the road (snow props)
        out.append((((x + w / 2) / W - rc) / rw, (y + h / 2) / H + y0, v, kind))
    return sorted(out, key=lambda l: (round(l[1], 2), l[0]))


def yfit(g, l, xtol=0.08):
    """Live y -> guide y (cameras/aspect differ): fit on labels with the same value, kind and x; identity if < 2 pairs."""
    p = [(ly, gy) for lx, ly, lv, lk in l for gx, gy, gv, gk in g if lv == gv and lk == gk and abs(lx - gx) < xtol]
    if len({round(ly, 2) for ly, _ in p}) < 2: return (1.0, 0.0)
    ly, gy = np.array(p).T; a, b = np.polyfit(ly, gy, 1)
    return (a, b) if 0.5 < a < 1.6 else (1.0, 0.0)


def compare(guide, live, ab=(1.0, 0.0), lane=0.12, ymin=0.3, ytol=0.08):  # lanes ~0.18 apart; label x shifts ~0.1 between cameras
    """Front barrel per lane (the next one to reach the troop), guide vs ours: "behind" if ours has more hits left, or
    ours is a barrel the guide already broke (our front sits clearly nearer than the guide's front). Text lines."""
    g = labels(guide) if not isinstance(guide, list) else guide
    l = labels(live) if not isinstance(live, list) else live
    a, b = ab; l = [(x, a * y + b, v, k) for x, y, v, k in l]
    def fronts(ls):
        out = {}
        for x, y, v, k in sorted([q for q in ls if q[3] == "barrel" and q[1] >= ymin], key=lambda q: -q[1]):
            if not any(abs(x - fx) < lane for fx in out): out[x] = (y, v)
        return out
    gf, lf, out = fronts(g), fronts(l), []
    for lx, (ly, lv) in lf.items():
        c = [gx for gx in gf if abs(gx - lx) < lane]
        if not c: continue  # lane outside the guide's view / no barrel there: no evidence
        gy, gv = gf[min(c, key=lambda gx: abs(gx - lx))]
        if abs(gy - ly) < ytol and lv > gv: out.append(f"barrel at {lx:+.2f}: guide {gv} vs ours {lv}")
        elif ly > gy + ytol: out.append(f"barrel at {lx:+.2f}: guide broke it vs ours {lv}")
    return out


def first_mismatch(video, meta, run_dir, step=0.5, t1=None):
    """First battle time a label mismatch persists over 2 samples (one OCR misread is not a mistake). (t, text) or None.
    The live->guide y map is fitted once over the whole run (labels with the same value, kind and x)."""
    import glob
    fr = sorted(glob.glob(os.path.join(run_dir, "t*.jpg"))); ft = np.array([float(os.path.basename(p)[1:-4]) for p in fr])
    if not len(fr): return None
    import auto
    ts = list(np.arange(1.0, min(ft.max(), t1 or 1e9), step)); fv = auto.frames_at(video, [t + meta["t0"] for t in ts]); jobs = []
    for t in ts:
        g = fv.get(t + meta["t0"])
        if g is None: break
        W = g.shape[1]; jobs.append((t, g[:, int(meta["crop"][0] * W):int(meta["crop"][1] * W)], fr[int(np.argmin(abs(ft - t)))]))
    from concurrent.futures import ThreadPoolExecutor  # Tesseract runs as a subprocess: threads use all CPU cores
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        pairs = list(ex.map(lambda j: (j[0], labels(j[1]), labels(cv2.imread(j[2]))), jobs))
    m = [(ly, gy) for _, g, l in pairs for lx, ly, lv, lk in l for gx, gy, gv, gk in g if lv == gv and lk == gk and abs(lx - gx) < 0.05]
    ab = (1.0, 0.0)
    if len(m) >= 4:
        ly, gy = np.array(m).T; a, b = np.polyfit(ly, gy, 1); r = np.abs(a * ly + b - gy)
        a, b = np.polyfit(ly[r < 0.03], gy[r < 0.03], 1) if (r < 0.03).sum() >= 3 else (a, b); ab = (a, b)
    prev = {}
    for t, g, l in pairs:
        now = {}
        for line in compare(g, l, ab=ab):
            key = line.split(":")[0]; now[key] = line
            if key in prev: return float(t - step), prev[key]
        prev = now
    return None


if __name__ == "__main__":
    fs = [cv2.imread(p) for p in sys.argv[1:3]]
    if len(fs) == 1: [print(f"{x:+.2f} {y:.2f} {v} {k}") for x, y, v, k in labels(fs[0])]
    else:
        print("guide", labels(fs[0])); print("live ", labels(fs[1])); print("\n".join(compare(*fs)) or "no mismatch")


def barrel_table(samples, troop_y, lanes=(-0.19, 0.0, 0.19), lane_w=0.09, gone=2, seen=3):
    """Barrels per lane from (t, labels) samples: [(lane, t_seen, t_end, last_value, "broken"|"passed")].
    The front barrel of a lane is followed by its y; it ended when the lane's front is missing or jumps back up the road
    for `gone` samples (OCR flicker): broken if it ended above the troop line, passed if it got there.
    Barrels read in fewer than `seen` samples are OCR noise."""
    out = []
    for lx in lanes:
        cur, miss = None, 0  # cur = [t_seen, t_last, y_last, values, n]
        for t, ls in samples:
            fr = [(y, v) for x, y, v, k in ls if k == "barrel" and abs(x - lx) < lane_w and y < troop_y + 0.05]
            f = max(fr) if fr else None
            if cur and (f is None or f[0] < cur[2] - 0.08):
                miss += 1
                if miss >= gone:
                    if cur[4] >= seen: out.append((lx, cur[0], cur[1], min(cur[3][-3:]), "passed" if cur[2] > troop_y - 0.1 else "broken"))
                    cur, miss = None, 0
                if cur: continue
            miss = 0
            if f: cur = [cur[0], t, f[0], cur[3] + [f[1]], cur[4] + 1] if cur else [t, t, f[0], [f[1]], 1]
    return sorted(out, key=lambda r: r[2])


def table_of(src, meta=None, step=0.25, t1=40):
    """Barrel table of a guide video (meta: t0, crop) or a run folder of t*.jpg frames, battle time."""
    import glob, auto
    from concurrent.futures import ThreadPoolExecutor
    if os.path.isdir(src):
        fr = sorted(glob.glob(os.path.join(src, "t*.jpg"))); ft = np.array([float(os.path.basename(p)[1:-4]) for p in fr])
        ts = list(np.arange(0.5, min(ft.max(), t1), step)); get = lambda t: cv2.imread(fr[int(np.argmin(abs(ft - t)))])
        imgs = {t: get(t) for t in ts}
    else:
        ts = list(np.arange(0.5, min(meta["battle_len"], t1), step)); fv = auto.frames_at(src, [t + meta["t0"] for t in ts])
        imgs = {t: fv[t + meta["t0"]] for t in ts if fv.get(t + meta["t0"]) is not None}
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        samples = list(ex.map(lambda t: (t, labels(imgs[t])), [t for t in ts if t in imgs]))
    return samples
