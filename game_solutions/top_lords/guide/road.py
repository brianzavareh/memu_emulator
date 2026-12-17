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


def half_road(f, lo=0.45, hi=0.55):
    """Wall stages: road width from the middle wall to the snow edge, on a side whose edge is on screen (fraction of
    width), or nan. Guide vs live ratio = the recording's zoom (KX); the camera pan hides one edge at a time."""
    H, W = f.shape[:2]; hsv = cv2.cvtColor(f[int(lo * H):int(hi * H)], cv2.COLOR_BGR2HSV)
    snow = np.r_[True, ((hsv[..., 2] > 185) & (hsv[..., 1] < 60)).mean(0) > 0.5, True]
    e = np.flatnonzero(np.diff(snow.astype(np.int8)))
    roads = [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a > 0.1 * W]  # road runs (px), screen edge counts as snow
    out = []
    for (a0, a1), (b0, b1) in zip(roads, roads[1:]):
        if 0.02 * W < b0 - a1 < 0.1 * W:  # a wall between two road runs
            if a0 > 2: out.append((a1 - a0) / W)  # left half with its snow edge on screen
            if b1 < W - 2: out.append((b1 - b0) / W)
    return float(np.median(out)) if out else float("nan")
