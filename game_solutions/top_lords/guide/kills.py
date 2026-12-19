"""Read the remaining-enemies counter (skull HUD) over time, for a guide video or a run folder of t*.jpg frames.
Usage: kills.py <video.mp4|run_dir> [step_s] -> prints t,count. Gives a progress curve to see where a run falls behind."""
import cv2, glob, os, re, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from studio.puzzle import _tesseract
tess = _tesseract()
VIDEO_BOX, RUN_BOX = (.45, .60, .095, .122), (.47, .585, .062, .094)  # x0,x1,y0,y1: counter digits

def read(f, box):
    H, W = f.shape[:2]; c = f[int(box[2] * H):int(box[3] * H), int(box[0] * W):int(box[1] * W)]
    c = cv2.resize(c, None, fx=80 / c.shape[0], fy=80 / c.shape[0])
    m = 255 - cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2HSV), (0, 0, 190), (180, 70, 255))  # white digits -> black on white
    s = re.sub(r"\D", "", tess.image_to_string(m, config="--psm 7 -c tessedit_char_whitelist=0123456789"))
    return int(s) if s and int(s) <= 400 else None

def find_box(f):
    """The enemy counter (white digits on the red bar right of the skull) in this recording's layout, or None.
    Recordings differ (HUD cropped, at the very top, or lower): find the bar instead of a fixed box."""
    H, W = f.shape[:2]; top = cv2.cvtColor(f[:int(.2 * H)], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(top, (0, 120, 120), (8, 255, 255)) | cv2.inRange(top, (172, 120, 120), (180, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m); best = None
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if 0.1 * W < w < 0.45 * W and 1.8 < w / max(h, 1) < 6 and abs(x + w / 2 - W / 2) < 0.2 * W and a > 0.5 * w * h:
            if best is None or a > best[4]: best = (x, y, w, h, a)
    if best is None: return None
    x, y, w, h, _ = best; return ((x + 0.3 * w) / W, (x + w) / W, y / H, (y + h) / H)


def curve(src, step=0.5):
    out = []
    if os.path.isdir(src):
        fr = sorted(glob.glob(os.path.join(src, "t*.jpg"))); ft = np.array([float(os.path.basename(p)[1:-4]) for p in fr])
        for t in np.arange(0, ft.max(), step): out.append((t, read(cv2.imread(fr[int(np.argmin(abs(ft - t)))]), RUN_BOX)))
    else:
        import auto
        v = cv2.VideoCapture(src); n = v.get(7) / v.get(5); ts = list(np.arange(0, n, step)); fr = auto.frames_at(src, ts)
        boxes = [find_box(fr[t]) for t in ts[len(ts) // 4:len(ts) // 4 + 10] if fr.get(t) is not None]
        boxes = [b for b in boxes if b]; box = tuple(np.median(boxes, axis=0)) if boxes else VIDEO_BOX
        for t in ts:
            if fr.get(t) is not None: out.append((t, read(fr[t], box)))
    return out

if __name__ == "__main__":
    for t, k in curve(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.5): print(f"{t:.1f},{k if k is not None else ''}")
