"""One frame -> what is on the road. Generic for every Breakout stage (no stage data).

Objects: dicts with kind ("barrel", "red", "blue", "enemy"), x (road-relative: 0 = road centre, +-0.5 = road edges),
y (fraction of frame height, troop line ~0.70), w (width in road widths) and:
  barrel: hp (number on it, None if unread), reward ("hero" gold icon on top, "units" blue soldiers on top, or None)
  red/blue: value (red is negative: -80 means 80 soldiers lost on contact)
  enemy: n (rough soldier count from area), fire (a flame in hand: throws at our troop from range)
"""
import os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "guide")); sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
import road  # noqa: E402

TOP, BOTTOM = 0.10, 0.80  # HUD (title, boss bar) above, troop + buttons below
TROOP_Y = 0.68  # things reach our troop at this frame height


def _hsv(f): return cv2.cvtColor(f, cv2.COLOR_BGR2HSV)


def red_mask(hsv, s=110, v=150):
    return cv2.inRange(hsv, (0, s, v), (6, 255, 255)) | cv2.inRange(hsv, (165, s, v), (180, 255, 255))


def blue_sign_mask(hsv): return cv2.inRange(hsv, (100, 150, 170), (118, 255, 255))


def span(f):
    a, b = road.road_span(f)
    return (0.0, 1.0) if np.isnan(a) else (a, b)


class Spans:
    """Road edges per height band: the road narrows toward the top (perspective), so lane x must use the edges at
    the object's own height. Bands without a clean reading fall back to the nearest band below/above."""
    def __init__(self, f, step=0.04):
        self.step = step; self.rows = {}
        for y in np.arange(TOP, BOTTOM + 1e-6, step):
            a, b = road.road_span(f, y, y + step)
            if not np.isnan(a) and b - a > 0.2: self.rows[round(float(y), 3)] = (a, b)
        self.base = road.road_span(f)

    def at(self, y):
        if not self.rows: return (0.0, 1.0) if np.isnan(self.base[0]) else self.base
        k = min(self.rows, key=lambda r: abs(r + self.step / 2 - y)); return self.rows[k]


def span(f): return Spans(f)


def _rel(px, W, sp, y=0.7):
    a, b = sp.at(y) if isinstance(sp, Spans) else sp; return (px / W - (a + b) / 2) / max(b - a, 0.2)


def _w(px, W, sp, y):
    a, b = sp.at(y) if isinstance(sp, Spans) else sp; return px / W / max(b - a, 0.2)


def read_number(f, box):
    """White digits inside a box (x, y, w, h px) -> int or None (Tesseract, digits only)."""
    x, y, w, h = box; c = f[max(0, y):y + h, max(0, x):x + w]
    if c.size == 0: return None
    m = cv2.inRange(_hsv(c), (0, 0, 205), (180, 60, 255))
    if cv2.countNonZero(m) < 8: return None
    m = cv2.copyMakeBorder(cv2.resize(255 - m, None, fx=60 / max(h, 1), fy=60 / max(h, 1), interpolation=cv2.INTER_CUBIC), 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    try:
        from labels import _ocr
        return _ocr(m)
    except Exception:
        return None


def signs(f, hsv=None, sp=None, ocr=True):
    """Red "-N" and blue "+N" gates: filled rectangles, wider than tall."""
    H, W = f.shape[:2]; hsv = _hsv(f) if hsv is None else hsv; sp = sp or span(f); out = []
    for kind, m in (("red", red_mask(hsv)), ("blue", blue_sign_mask(hsv))):
        m[:int(TOP * H)] = 0; m[int(TROOP_Y * H):] = 0  # our blue army below the troop line looks like a blue gate
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((max(3, H // 90), max(3, W // 60)), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        for k in range(1, n):
            x, y, w, h, a = st[k]
            if w < 0.06 * W or h < 0.015 * H or not 1.3 < w / h < 10.0 or a < 0.4 * w * h: continue  # N13 last gate -428 spans the road: w/h ~7
            v = read_number(f, (x + w // 8, y + h // 8, w - w // 4, h - h // 4)) if ocr else None
            yc = (y + h / 2) / H
            out.append(dict(kind=kind, x=_rel(x + w / 2, W, sp, yc), y=(y + h) / H, w=_w(w, W, sp, yc),
                            value=None if v is None else (-v if kind == "red" else v), box=(x, y, w, h), fill=round(a / (w * h), 2)))
    out += wide_red_gates(f, hsv, sp, ocr, out)
    return out


def wide_red_gates(f, hsv, sp, ocr, found):
    """A pale (translucent) red gate across most of the road (N13 last -443: s ~90, v ~115). It touches the red horde behind
    it, so it is found as a band of rows that are mostly red, not as a blob."""
    H, W = f.shape[:2]; m = red_mask(hsv, 70, 90); m[:int(TOP * H)] = 0; m[int(TROOP_Y * H):] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
    rows = np.flatnonzero(m.mean(1) / 255 > 0.35); out = []
    if not len(rows): return out
    for g in np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1):
        y, h = int(g[0]), int(g[-1] - g[0] + 1)
        if not 0.015 * H <= h <= 0.09 * H: continue
        cols = np.flatnonzero(m[y:y + h].mean(0) / 255 > 0.5)
        if len(cols) < 0.3 * W: continue
        x, w = int(cols[0]), int(cols[-1] - cols[0] + 1)
        if any(o["kind"] == "red" and abs(o["box"][1] - y) < h and o["box"][0] < x + w and o["box"][0] + o["box"][2] > x for o in found): continue
        v = read_number(f, (x + w // 8, y + h // 8, w - w // 4, h - h // 4)) if ocr else None
        yc = (y + h / 2) / H
        out.append(dict(kind="red", x=_rel(x + w / 2, W, sp, yc), y=(y + h) / H, w=_w(w, W, sp, yc), value=None if v is None else -v,
                        box=(x, y, w, h), fill=1.0))
    return out


def barrels(f, hsv=None, sp=None, ocr=True):
    """Barrels: solid orange wood; hp = number on the barrel; reward = icon on top."""
    H, W = f.shape[:2]; hsv = _hsv(f) if hsv is None else hsv; sp = sp or span(f); out = []
    m = cv2.inRange(hsv, (8, 110, 90), (22, 255, 235)); m[:int(TOP * H)] = 0; m[int(BOTTOM * H):] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < 0.0012 * H * W or not 0.6 < w / max(h, 1) < 2.0 or a < 0.45 * w * h: continue
        top = hsv[max(0, y - h):y, x:x + w]  # reward icon sits on the barrel
        gold = cv2.countNonZero(cv2.inRange(top, (20, 120, 180), (35, 255, 255))) if top.size else 0
        blue = cv2.countNonZero(cv2.inRange(top, (100, 170, 90), (125, 255, 255))) if top.size else 0
        rew = "units" if blue > 0.08 * w * h else "hero" if gold > 0.05 * w * h else None
        hp = read_number(f, (x, y + h // 4, w, h // 2)) if ocr else None
        yc = (y + h / 2) / H
        out.append(dict(kind="barrel", x=_rel(x + w / 2, W, sp, yc), y=(y + h) / H, w=_w(w, W, sp, yc), hp=hp, reward=rew, box=(x, y, w, h)))
    return out


UNIT_AREA = 0.0009  # one enemy soldier's red area as a fraction of the frame (800x1280); refined by learn.py


def enemies(f, hsv=None, sp=None, skip=()):
    """Enemy groups: red armour/shields on the road (outside sign boxes). fire = bright flame next to the group."""
    H, W = f.shape[:2]; hsv = _hsv(f) if hsv is None else hsv; sp = sp or span(f)
    m = red_mask(hsv, 100, 80); m[:int(TOP * H)] = 0; m[int(BOTTOM * H):] = 0
    for (x, y, w, h) in skip: m[max(0, y - 4):y + h + 4, max(0, x - 4):x + w + 4] = 0
    a, b = sp.at(0.6) if isinstance(sp, Spans) else sp; m[:, :max(0, int((a - 0.05) * W))] = 0; m[:, int((b + 0.05) * W):] = 0
    flame = cv2.inRange(hsv, (8, 120, 235), (30, 255, 255))  # yellow-orange, very bright (fire); barrel wood is darker
    g = cv2.dilate(m, np.ones((max(3, H // 60), max(3, W // 25)), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g); out = []
    for k in range(1, n):
        x, y, w, h, _ = st[k]; area = cv2.countNonZero(m[y:y + h, x:x + w] & (lab[y:y + h, x:x + w] == k).astype(np.uint8) * 255)
        if area < 0.3 * UNIT_AREA * H * W: continue
        fire = cv2.countNonZero(flame[y:y + h, x:x + w]) > 0.002 * H * W * 0.1
        yc = (y + h / 2) / H
        out.append(dict(kind="enemy", x=_rel(x + w / 2, W, sp, yc), y=(y + h) / H, w=_w(w, W, sp, yc),
                        n=max(1, int(round(area / (UNIT_AREA * H * W)))), fire=bool(fire), box=(x, y, w, h)))
    return out


def scene(f, ocr=True):
    """Everything on the road in one frame: {"objects": [...], "wall": x or None, "span": (a, b)}."""
    hsv = _hsv(f); sp = span(f); s = signs(f, hsv, sp, ocr); b = barrels(f, hsv, sp, ocr)
    e = enemies(f, hsv, sp, skip=[o["box"] for o in s + b])
    wx = road.wall_x(f); H, W = f.shape[:2]
    for x0, x1, y0, y1 in spikes(f):
        yc = (y0 + y1) / 2
        e.append(dict(kind="spike", x=_rel((x0 + x1) / 2 * W, W, sp, yc), y=y1, w=_w((x1 - x0) * W, W, sp, yc)))
    return {"objects": s + b + e, "wall": None if np.isnan(wx) else _rel(wx * W, W, sp, 0.5), "span": sp.at(P_TROOP := TROOP_Y)}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        sc = scene(cv2.imread(p)); print(p, "wall", sc["wall"], "span", sc["span"])
        for o in sorted(sc["objects"], key=lambda o: -o["y"]):
            print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k != "box"})


def bosses(f):
    """Bosses carry a floating health bar with an "xN" lives count (red, turning orange/yellow as it drops) above them;
    red gates are thick boxes, the bar is long and thin. -> [{x0, x1 (screen fractions of the body), y_bar, y_bottom, rider}]
    rider: pale-gold armoured horseman (throws green poison straight down its own lane, N12/N15 end boss)."""
    H, W = f.shape[:2]; hsv = _hsv(f)
    m = red_mask(hsv, 150, 150) | cv2.inRange(hsv, (8, 150, 180), (32, 255, 255))
    m[:int(0.08 * H)] = 0; m[int(BOTTOM * H):] = 0  # top-centre HUD shows the stage boss count: not a boss on the road
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, max(3, W // 100)), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m); out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if not (0.09 * W < w < 0.4 * W and 0.006 * H < h < 0.033 * H and w / h > 3.5 and a > 0.6 * w * h): continue  # N14 mid-boss bar merges with its "x8" tag: 0.195 x 0.0297 W/H
        cx = (x + w / 2) / W; half = max(0.09, 0.6 * w / W)
        x0, x1, yb = max(0.0, cx - half), min(1.0, cx + half), min(1.0, (y + h) / H + 0.17)
        body = hsv[y + h:int(yb * H), int(x0 * W):int(x1 * W)]
        gold = cv2.countNonZero(cv2.inRange(body, (14, 60, 170), (26, 200, 255))) if body.size else 0
        out.append(dict(x0=x0, x1=x1, y_bar=y / H, y_bottom=yb, rider=bool(gold > 0.04 * body.shape[0] * body.shape[1]) if body.size else False))
    return out


def poison(f):
    """Green poison pools on the road (lethal while they last, ~0.8 s): [(x0, x1, y0, y1)] screen fractions."""
    H, W = f.shape[:2]; m = cv2.inRange(_hsv(f), (38, 90, 90), (85, 255, 255)); m[:int(TOP * H)] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    return [(x / W, (x + w) / W, y / H, (y + h) / H) for x, y, w, h, a in st[1:] if a > 0.004 * H * W]


def spikes(f):
    """Spike fields: dark brown floor tiles with grey cones at the road edges, scrolling down like barrels; often two
    back to back. [(x0, x1, y0, y1)] screen fractions. (Barrel wood is brighter and more saturated.)"""
    H, W = f.shape[:2]; m = cv2.inRange(_hsv(f), (12, 50, 55), (22, 115, 115)); m[:int(TOP * H)] = 0; m[int(0.92 * H):] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((max(3, H // 60), max(3, W // 30)), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m); hsv = _hsv(f); out = []
    for x, y, w, h, a in st[1:]:
        if a < 0.006 * H * W or w < 0.08 * W or a < 0.4 * w * h: continue
        cones = cv2.inRange(hsv[y:y + h, x:x + w], (0, 0, 75), (180, 35, 200))  # grey steel cones on the tiles (dark barrel sides have none)
        if cv2.countNonZero(cones) > 0.05 * w * h: out.append((x / W, (x + w) / W, y / H, (y + h) / H))
    return out
