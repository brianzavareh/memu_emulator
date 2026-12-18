"""Red gates worse than -5 (Brian: -80 kills every regular soldier at once; -1..-5 is fine).

    python -m game_solutions.top_lords.guide.redgate <run_dir> [...]   # touches per saved try

A touch = a red sign with value >= 6 at the troop line whose span overlaps the army (troop x +- half width)."""
import glob, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import labels, road

BAD = 6  # signs read without the minus: 6 means -6


def screen_gates(f, ylo=0.0, yhi=1.0):
    """[(x, y, value)] of red signs >= BAD, x/y as screen fractions."""
    a, b = road.road_span(f); rc, rw = ((a + b) / 2, max(b - a, 0.3)) if not np.isnan(a) else (0.5, 1.0)
    return [(x * rw + rc, y, v) for x, y, v, k in labels.labels(f) if k == "red" and v and v >= BAD and ylo <= y <= yhi]


def touches(run_dir, troop_y=(0.66, 0.80), half=0.06):
    """[(t, value)] of bad red gates that reached the troop line over the army in a saved try, one per gate."""
    L = np.array([[float(p or "nan") for p in l.split(",")[:2]] for l in open(os.path.join(run_dir, "log.csv"))])
    out = []
    for p in sorted(glob.glob(os.path.join(run_dir, "t*.jpg"))):
        t = float(os.path.basename(p)[1:-4]); i = np.argmin(np.abs(L[:, 0] - t)); x = L[i, 1]
        if np.isnan(x): continue
        for gx, gy, gw, v in fast_gates(cv2.imread(p)):
            if v is not None and v >= BAD and troop_y[0] <= gy <= troop_y[1] and abs(gx - x) < gw / 2 + half \
                    and not any(t - t2 < 1.5 for t2, v2 in out): out.append((t, v))
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]: print(d, touches(d))


def fast_gates(f, y0=0.35, y1=0.82):
    """Live: [(x, y, w, value or None)] of red signs, screen fractions (red box detection + one OCR per sign, ~0.1 s)."""
    from studio.puzzle import _tesseract
    H, W = f.shape[:2]; hsv = cv2.cvtColor(f[int(y0 * H):int(y1 * H)], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 140, 110), (7, 255, 255)) | cv2.inRange(hsv, (173, 140, 110), (180, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m); out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if not (0.08 * W < w < 0.45 * W and 1.4 < w / max(h, 1) < 6 and a > 0.35 * w * h): continue  # sign fill ~0.5 (white digits, border)
        c = hsv[y:y + h, x:x + w]; wh = cv2.inRange(c, (0, 0, 200), (180, 60, 255))
        txt = _tesseract().image_to_string(255 - wh, config="--psm 7 -c tessedit_char_whitelist=0123456789")
        d = "".join(ch for ch in txt if ch.isdigit()); out.append(((x + w / 2) / W, (y + h / 2) / H + y0, w / W, int(d) if d else None))
    return out


def clear_of(tgt, gates, half, y=(0.55, 0.76)):
    """Screen x for the troop that keeps the army (tgt +- half) off every bad gate near the troop line, moved the least."""
    for gx, gy, gw, v in gates:
        if v is None or v < BAD or not (y[0] <= gy <= y[1]): continue  # unread: likely a red enemy clump, not a sign
        lo, hi = gx - gw / 2 - half - 0.02, gx + gw / 2 + half + 0.02
        if lo < tgt < hi: tgt = lo if tgt - lo < hi - tgt else hi
    return tgt
