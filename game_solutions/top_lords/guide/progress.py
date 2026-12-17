"""Progress pictures for the owner: guide frame vs our frame at the same battle second, numbers read drawn on both.

    python progress.py <video> <meta.json> <run_dir> <out.jpg> t [t ...]
"""
import glob, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import auto, labels


def draw(f, w=400):
    f = cv2.resize(f, (w, int(w * f.shape[0] / f.shape[1]))); H, W = f.shape[:2]
    try: a, b = __import__("road").road_span(f)
    except Exception: a, b = 0.0, 1.0
    for x, y, v, k in labels.labels(f):
        px, py = int(((a + b) / 2 + x * max(b - a, 0.3)) * W), int(y * H)
        c = {"red": (0, 0, 255), "blue": (255, 120, 0)}.get(k, (0, 220, 255))
        cv2.rectangle(f, (px - 22, py - 14), (px + 22, py + 14), c, 2); cv2.putText(f, str(v), (px - 20, py - 18), 0, 0.55, c, 2)
    return f


def pair(video, meta, run_dir, ts, out, w=400):
    fr = sorted(glob.glob(os.path.join(run_dir, "t*.jpg"))); ft = np.array([float(os.path.basename(p)[1:-4]) for p in fr])
    fv = auto.frames_at(video, [t + meta["t0"] for t in ts]); rows = []
    for t in ts:
        g = fv.get(t + meta["t0"]); l = cv2.imread(fr[int(np.argmin(abs(ft - t)))])
        if g is None or l is None: continue
        W = g.shape[1]; g = draw(g[:, int(meta["crop"][0] * W):int(meta["crop"][1] * W)], w); l = draw(l, w)
        h = max(g.shape[0], l.shape[0]); g, l = (cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, 0) for x in (g, l))
        for x, s in ((g, f"video {t:.1f}s"), (l, f"ours {t:.1f}s")): cv2.putText(x, s, (8, 30), 0, 0.8, (255, 255, 255), 3)
        rows.append(np.hstack([g, l]))
    if rows: cv2.imwrite(out, np.hstack(rows) if len(rows) <= 2 else np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 70])


if __name__ == "__main__":
    pair(sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3], [float(t) for t in sys.argv[5:]], sys.argv[4])
