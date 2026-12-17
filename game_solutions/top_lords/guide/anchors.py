"""Anchors: where the troop stands relative to the barrels/gates, guide vs our runs, in road widths (same for both).

    python anchors.py <guide_dir> <t1> [run_dir ...]

guide_dir holds the video, its meta.json and track (auto.track cache). Objects come from on-screen number labels
(labels.py) in the guide and in each run at the same second; the troop from the guide track / the run's log.csv.
Per 0.5 s it prints: guide troop x, the object it is under (nearest label in front, value, offset troop - object),
then for each run the troop x, the same object's x/value there and the run's offset. A run is OFF the anchor when
its offset differs from the guide's by more than 0.04 road widths; labels with other values = different breaks.
"""
import glob, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto, labels


def guide_troop(gdir):
    v = glob.glob(os.path.join(gdir, "*.mp4"))[0]; meta = json.load(open(os.path.join(gdir, "meta.json")))
    r = np.load(v + ".track0.npz", allow_pickle=True)["r"]; return v, meta, r[:, 0], (r[:, 1] - r[:, 2]) / meta["roadw"]


def run_troop(rdir, road_w):
    L = [l.split(",") for l in open(os.path.join(rdir, "log.csv"))]; L = [p for p in L if p[1] and p[4]]
    return np.array([float(p[0]) for p in L]), np.array([(float(p[1]) - float(p[4])) / road_w for p in L])


def under(ls, x, ymin=0.25):
    """Nearest label in front of the troop (any kind), (x, y, v, kind), or None."""
    c = [l for l in ls if l[1] >= ymin]
    return min(c, key=lambda l: abs(l[0] - x) + 0.3 * (1 - l[1])) if c else None


def main():
    gdir, t1, runs = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
    v, meta, gt, gx = guide_troop(gdir); ts = list(np.arange(0.5, t1 + 1e-6, 0.5))
    fv = auto.frames_at(v, [t + meta["t0"] for t in ts])
    crop = lambda f: f[:, int(meta["crop"][0] * f.shape[1]):int(meta["crop"][1] * f.shape[1])]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        G = dict(zip(ts, ex.map(lambda t: labels.labels(crop(fv[t + meta["t0"]])), ts)))
        R = []
        for r in runs:
            fr = sorted(glob.glob(os.path.join(r, "t*.jpg"))); ft = np.array([float(os.path.basename(p)[1:-4]) for p in fr])
            R.append(dict(zip(ts, ex.map(lambda t: labels.labels(cv2.imread(fr[int(np.argmin(abs(ft - t)))])), ts))))
    rw = float(os.environ.get("LIVE_ROADW", "0.584"))  # live road width (screen fraction) = KX * guide roadw
    rt = [run_troop(r, rw) for r in runs]
    for t in ts:
        x = float(np.interp(t, gt, gx)); o = under(G[t], x)
        s = f"{t:4.1f} guide {x:+.2f}" + (f" under {o[2]}{o[3][0]}@{o[0]:+.2f} off {x - o[0]:+.2f}" if o else " (nothing ahead)")
        for (lt, lx), Rl, r in zip(rt, R, runs):
            if t > lt[-1]: continue
            y = float(np.interp(t, lt, lx)); s += f" | {os.path.basename(r)[-4:]} {y:+.2f}"
            if o:
                m = [l for l in Rl[t] if l[3] == o[3] and abs(l[0] - o[0]) < 0.08]
                if m: q = min(m, key=lambda l: abs(l[0] - o[0])); s += f" {q[2]}@{q[0]:+.2f} off {y - q[0]:+.2f}" + (" OFF" if abs((y - q[0]) - (x - o[0])) > 0.04 else "")
                else: s += f" off {y - o[0]:+.2f}" + (" OFF" if abs(y - x) > 0.04 else "")
        print(s, flush=True)


if __name__ == "__main__":
    main()
