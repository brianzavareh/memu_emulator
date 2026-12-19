# For live frames at t, find the guide time whose enemy/barrel layout (top of road) matches best -> live clock offset vs video.
# usage: align.py rundir guide.mp4 t0v
import cv2, glob, os, sys, numpy as np
run, guide, T0V = sys.argv[1], sys.argv[2], float(sys.argv[3])
def feat(f, x0, x1):
    H, W = f.shape[:2]; g = cv2.cvtColor(cv2.resize(f[int(.12*H):int(.45*H), int(x0*W):int(x1*W)], (60, 50)), cv2.COLOR_BGR2GRAY).astype(float)
    return (g - g.mean()) / (g.std() + 1e-6)
v = cv2.VideoCapture(guide); fps = v.get(5); vt, vf = [], []; i = -1
while True:
    ok, f = v.read(); i += 1
    if not ok or i / fps > T0V + 40: break
    if i % 3 == 0: vt.append(i / fps - T0V); vf.append(feat(f, 0.152, 0.874))  # video road walls
fr = sorted(glob.glob(f"{run}/t*.jpg"))
for p in fr:
    t = float(os.path.basename(p)[1:-4])
    if abs(t * 2 - round(t * 2)) > 0.11 or t > 30: continue
    a = feat(cv2.imread(p), 0.25, 0.76)  # MEmu road walls
    win = [k for k in range(len(vt)) if abs(vt[k] - t) < 4]; s = [float((a * vf[k]).mean()) for k in win]; k = win[int(np.argmax(s))]
    print(f"live {t:5.1f}s ~ video {vt[k]:5.2f}s  (offset {vt[k] - t:+.2f}, corr {max(s):.2f})")
