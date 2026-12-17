"""Breakout campaign: find unfinished (orange) stages on the chapter map, open each, win it with auto.solve.

Start on "The Great Expedition" Breakout map. Stage number + difficulty are read from the battle title (OCR).
"""
import os, re, sys, time
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pin  # noqa: F401,E402  (MEmu instance 0, no memuc calls)
from stage_map import UI, orange_nodes  # noqa: E402

RAND = np.random.default_rng()


def tap(c, x, y, jitter=0.006):
    c.tap(0, int((x + RAND.uniform(-jitter, jitter)) * 800), int((y + RAND.uniform(-jitter, jitter)) * 1280))
    time.sleep(RAND.uniform(1.0, 1.6))


def shot(c):
    return cv2.cvtColor(np.array(c.take_screenshot_image(0)), cv2.COLOR_RGB2BGR)


def read_title(f):
    """('hard'|'nightmare'|'prologue', stage) from the 'Breakout Hard Stage 46' title at the top of a battle, or None."""
    from studio.puzzle import _tesseract
    H, W = f.shape[:2]
    for y0, y1 in ((0, .045), (.035, .09)):  # MEmu title band; taller phones in guide videos put it lower
        g = cv2.cvtColor(f[int(y0 * H):int(y1 * H), int(.15 * W):int(.85 * W)], cv2.COLOR_BGR2GRAY)
        bw = cv2.threshold(cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 200, 255, cv2.THRESH_BINARY_INV)[1]
        m = re.search(r"(hard|nightmare|prologue)\s*stage\s*(\d+)", _tesseract().image_to_string(bw, config="--psm 7").lower())
        if m: return m.group(1), int(m.group(2))
    return None


def result_shown(f):
    """Defeat (yellow Try Again) or victory (cyan Return) screen."""
    H, W = f.shape[:2]
    b, g, r = f[int(.84 * H):int(.875 * H), int(.27 * W):int(.40 * W)].reshape(-1, 3).mean(0)
    b2, g2, r2 = f[int(.845 * H):int(.87 * H), int(.40 * W):int(.60 * W)].reshape(-1, 3).mean(0)
    return bool((r > 190 and g > 150 and r - b > 50) or (b2 > 150 and g2 > 150 and r2 < 140))


def chapter_key(f):
    H, W = f.shape[:2]; return cv2.resize(cv2.cvtColor(f[int(.14 * H):int(.19 * H), int(.3 * W):int(.7 * W)], cv2.COLOR_BGR2GRAY), (32, 6)).astype(int)


def same(a, b): return np.abs(a - b).mean() < 6


def find_orange(c, skip):
    """Page through chapters until one shows an orange node not in skip. Returns (x, y) or None."""
    for direction in ("next_chapter", "prev_chapter"):
        last = None
        for _ in range(15):
            f = shot(c); key = chapter_key(f)
            for n in orange_nodes(f):
                if not any(same(key, k) and abs(n[0] - x) < .03 and abs(n[1] - y) < .03 for k, x, y in skip): return n, key
            if last is not None and same(key, last): break  # first/last chapter reached
            last = key; tap(c, *UI[direction])
    return None, None


def leave_battle(c):
    """Back to the chapter map from a battle or its result screen."""
    for _ in range(40):
        f = shot(c)
        if result_shown(f): tap(c, 0.075, 0.93); return  # back arrow on the result screen
        if read_title(f) is None: return
        time.sleep(0.5)


def run(diffs, solve, tries=30, once=False):
    from android_controller import BlueStacksController
    c = BlueStacksController(); c.connect_adb(0); done, skipped = [], []
    for d in diffs:
        tap(c, *UI["difficulty"][d]); skip = []
        while True:
            node, key = find_orange(c, skip)
            if node is None: print(f"{d}: no unfinished stage left", flush=True); break
            tap(c, *node); title = None
            for _ in range(10):
                title = read_title(shot(c))
                if title: break
                time.sleep(0.3)
            if not title: print("could not read the stage title; skipping this node", flush=True); skip.append((key, *node)); leave_battle(c); continue
            dd, stage = title; print(f"== {dd} stage {stage}", flush=True)
            tap(c, 0.075, 0.9375)  # leave at once (back arrow, no dialog): the guide isn't ready, an idle battle is a wasted try
            for _ in range(20):
                if read_title(shot(c)) is None: break
                time.sleep(0.3)
            t0 = time.time(); k = solve(stage, dd, tries, start=f"{int(node[0] * 800)},{int(node[1] * 1280)}")  # battle starts from the map node
            if isinstance(k, int):
                done.append((dd, stage, k, round((time.time() - t0) / 60, 1))); tap(c, *UI["return"])
            else:
                skipped.append((dd, stage, k or f"no win in {tries}")); skip.append((key, *node)); leave_battle(c)
            print("won:", done, "skipped:", skipped, flush=True)
            if once: return done, skipped
    return done, skipped
