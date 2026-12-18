# Road centre x (fraction of width) from the snow on both sides: works on stages without the white middle wall.
import cv2, numpy as np


def road_center(f, lo=0.62, hi=0.72):
    a, b = road_span(f, lo, hi); return (a + b) / 2


def road_span(f, lo=0.62, hi=0.72):
    """(left, right) road edges as width fractions, or (nan, nan)."""
    H, W = f.shape[:2]; hsv = cv2.cvtColor(f[int(lo * H):int(hi * H)], cv2.COLOR_BGR2HSV)
    snow = ((hsv[..., 2] > 185) & (hsv[..., 1] < 60)).mean(0) > 0.5
    road = np.flatnonzero(~snow)
    if not len(road): return np.nan, np.nan
    runs = np.split(road, np.flatnonzero(np.diff(road) > 3) + 1); run = max(runs, key=len)
    return (run[0] / W, run[-1] / W) if len(run) > 0.3 * W else (np.nan, np.nan)


def wall_x(f, lo=0.45, hi=0.55):
    """x of the white middle wall (a snow-coloured strip with road on both sides), or nan when the stage has none."""
    H, W = f.shape[:2]; hsv = cv2.cvtColor(f[int(lo * H):int(hi * H)], cv2.COLOR_BGR2HSV)
    snow = np.r_[True, ((hsv[..., 2] > 185) & (hsv[..., 1] < 60)).mean(0) > 0.5, True]
    e = np.flatnonzero(np.diff(snow.astype(np.int8)))  # alternating road-start / road-end edges
    roads = list(zip(e[::2], e[1::2]))
    for (a0, a1), (b0, b1) in zip(roads, roads[1:]):
        if a1 - a0 > 0.1 * W and b1 - b0 > 0.1 * W and 0.02 * W < b0 - a1 < 0.1 * W: return (a1 + b0) / 2 / W
    return float("nan")



def half_sides(f, lo=0.45, hi=0.55):
    """Wall stages: {"L": wall - left snow edge, "R": right snow edge - wall} (width fractions), only for sides whose
    snow edge is on screen. The wall is off-centre (N12: 0.38 / 0.31), so compare side by side."""
    H, W = f.shape[:2]; hsv = cv2.cvtColor(f[int(lo * H):int(hi * H)], cv2.COLOR_BGR2HSV)
    snow = np.r_[True, ((hsv[..., 2] > 185) & (hsv[..., 1] < 60)).mean(0) > 0.5, True]
    e = np.flatnonzero(np.diff(snow.astype(np.int8)))
    roads = [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a > 0.1 * W]  # road runs (px), screen edge counts as snow
    out = {}
    for (a0, a1), (b0, b1) in zip(roads, roads[1:]):
        if 0.02 * W < b0 - a1 < 0.1 * W:  # a wall between two road runs
            if a0 > 2: out["L"] = (a1 - a0) / W
            if b1 < W - 2: out["R"] = (b1 - b0) / W
    return out


def half_at(f, y=0.73):
    """Half-road widths per side at the troop's depth y: road edges and wall are straight lines on screen, so the
    width is linear in y; read at two bands above the wall's end and extrapolate (a recording's perspective differs)."""
    a, b = half_sides(f, 0.38, 0.44), half_sides(f, 0.46, 0.52)
    return {k: b[k] + (b[k] - a[k]) * (y - 0.49) / 0.08 for k in a if k in b}


def half_road(f, lo=0.45, hi=0.55):
    """Median of half_sides (old callers)."""
    h = list(half_sides(f, lo, hi).values()); return float(np.median(h)) if h else float("nan")
