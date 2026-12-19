# side-by-side: video frame vs live frame at the same battle time. usage: sbs.py rundir out.jpg t1 t2 ...
import cv2, glob, numpy as np, sys, os
run, outp, ts = sys.argv[1], sys.argv[2], [float(a) for a in sys.argv[3:]]
v = cv2.VideoCapture(os.environ.get("GUIDE", r"C:\Users\erfan\Downloads\Android_bot\videos\lvl36\lvl36.mp4")); T0V = float(os.environ.get("T0V", "1.70"))
fr = sorted(glob.glob(f"{run}/t*.jpg")); ft = np.array([float(os.path.basename(f)[1:-4]) for f in fr]); cols = []
for t in ts:
    v.set(cv2.CAP_PROP_POS_MSEC, (t + T0V) * 1000); ok, a = v.read()
    if os.environ.get("CROP"): c0, c1 = map(float, os.environ["CROP"].split(",")); a = a[:, int(c0 * a.shape[1]):int(c1 * a.shape[1])]  # landscape recordings: game x span (meta crop)
    a = cv2.resize(a, (240, 520))
    b = cv2.resize(cv2.imread(fr[int(np.argmin(abs(ft - t)))]), (325, 520))
    c = np.hstack([a, b]); cv2.putText(c, f"{t:.1f}s", (5, 510), 0, 0.7, (0, 0, 255), 2); cols.append(c)
rows = [np.hstack(cols[i:i+4]) for i in range(0, len(cols), 4)]
w = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
cv2.imwrite(outp, np.vstack(rows))
