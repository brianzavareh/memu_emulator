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


def compare(guide, live, xtol=0.08, ytol=0.06, ab=None):
    """Labels that differ: same kind, nearest x (and y within ytol: cameras differ a little). Returns text lines.
    A barrel label the guide no longer shows but we still show = we didn't break it ("guide gone")."""
    g, l = labels(guide) if not isinstance(guide, list) else guide, labels(live) if not isinstance(live, list) else live
    a, b = ab or yfit(g, l, xtol)
    top = min((gy for _, gy, _, _ in g), default=0.12)  # guide may show less of the road ahead: compare only what it shows
    l = [(lx, a * ly + b, lv, lk) for lx, ly, lv, lk in l if a * ly + b >= max(top - 0.02, 0.2)]  # far rows: text too small to OCR
    out, used = [], set()
    for lx, ly, lv, lk in l:
        c = [(abs(gx - lx) + abs(gy - ly), i) for i, (gx, gy, gv, gk) in enumerate(g) if gk == lk and i not in used and abs(gx - lx) < xtol and abs(gy - ly) < ytol]
        if not c:
            if lk == "barrel": out.append(f"{lk} at {lx:+.2f}: guide gone (broken) vs ours {lv}")
            continue
        i = min(c)[1]; used.add(i)
        if lv > g[i][2] and lk == "barrel": out.append(f"{lk} at {lx:+.2f}: guide {g[i][2]} vs ours {lv}")  # behind only: more hits left
    return out


def first_mismatch(video, meta, run_dir, step=0.5, t1=None):
    """First battle time a label mismatch persists over 2 samples (one OCR misread is not a mistake). (t, text) or None.
    The live->guide y map is fitted once over the whole run (labels with the same value, kind and x)."""
    import glob
    fr = sorted(glob.glob(os.path.join(run_dir, "t*.jpg"))); ft = np.array([float(os.path.basename(p)[1:-4]) for p in fr])
    if not len(fr): return None
    v = cv2.VideoCapture(video); pairs = []
    for t in np.arange(1.0, min(ft.max(), t1 or 1e9), step):
        v.set(0, (t + meta["t0"]) * 1000); ok, g = v.read()
        if not ok: break
        W = g.shape[1]; g = g[:, int(meta["crop"][0] * W):int(meta["crop"][1] * W)]
        pairs.append((t, labels(g), labels(cv2.imread(fr[int(np.argmin(abs(ft - t)))]))))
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
