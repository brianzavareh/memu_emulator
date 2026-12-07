"""
Where the cube is: its rotation and on-screen projection, fitted to the faint edge lines the game
draws along the cube's edges (they show even when strokes cover most of the faces).

Model: corners at (+-1, +-1, +-1) in cube units, x right, y up, z toward the camera. A point p is
seen at  (cx, cy) + s * (X, -Y) / (1 - k * Z)  where (X, Y, Z) = R p and k = cube half-size /
camera distance (the perspective). A face with outward normal n faces the camera when
(R n)_z > k.
"""
from itertools import product

import cv2
import numpy as np

from game_solutions.cube_away.detect import arrow_mask

CORNERS = np.array(list(product((-1, 1), repeat=3)), float)
# faces: outward normal, and the corner indices around it (in order)
FACES = []
for axis in range(3):
    for sign in (-1, 1):
        n = np.zeros(3)
        n[axis] = sign
        u, v = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
        ring = [n + a * u + b * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        FACES.append((n, [int(np.argmin(np.abs(CORNERS - c).sum(axis=1))) for c in ring]))


def rotation(rvec) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]


def project(params, pts: np.ndarray) -> np.ndarray:
    """Cube-unit points (N, 3) -> screen (N, 2) for params (rx, ry, rz, cx, cy, s, k)."""
    R = rotation(params[:3])
    cx, cy, s, k = params[3:]
    q = pts @ R.T
    f = s / (1 - k * q[:, 2])
    return np.stack([cx + f * q[:, 0], cy - f * q[:, 1]], axis=1)


def visible_faces(params):
    """Indices of the faces turned toward the camera."""
    R = rotation(params[:3])
    return [i for i, (n, _) in enumerate(FACES) if (R @ n)[2] > params[6]]


def evidence(img: np.ndarray) -> np.ndarray:
    """Pixels of the cube's edge lines: a little darker and bluer than the plain background."""
    b, g, r = (img[..., i].astype(int) for i in range(3))
    m = ((b < 241) & (g < 231) & (r < 216) & (img.min(axis=2) > 150)).astype(np.uint8)
    m[cv2.dilate(arrow_mask(img), np.ones((7, 7), np.uint8)) > 0] = 0  # strokes' soft outlines
    return m


BACKGROUND = np.array([246, 236, 220])  # BGR of the plain background around the shape


def silhouette(img: np.ndarray):
    """Outline (1 px) of the shape when its faces are filled in (dense levels show the white
    strokes of the far faces through the near ones, so the faces look white and the faint edge
    lines are lost among them). None when the faces are see-through (sparse levels): then the
    edge lines are the evidence."""
    m = (np.abs(img.astype(int) - BACKGROUND).max(axis=2) > 6).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.contourArea(cv2.convexHull(cs[0]))
    if hull < 1 or cv2.contourArea(cs[0]) / hull < 0.95:  # the outline of a convex shape
        return None
    out = np.zeros_like(m)
    cv2.drawContours(out, cs, -1, 1, 1)
    return out


def hull_outline(img: np.ndarray) -> np.ndarray:
    """Outline (1 px) of the convex hull of everything that isn't plain background: the shape's
    outline even when cleared parts of its faces look like background (a cube is convex)."""
    m = (np.abs(img.astype(int) - BACKGROUND).max(axis=2) > 6).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # specks
    out = np.zeros_like(m)
    pts = cv2.findNonZero(m)
    if pts is not None:
        cv2.polylines(out, [cv2.convexHull(pts)], True, 1, 1)
    return out


def _segments(params, scale, outline=False) -> np.ndarray:
    """The drawn wireframe as line segments (k, 2, 2): the outline, or the visible faces' edges."""
    pts = project(params, CORNERS) * scale
    if outline:
        ring = cv2.convexHull(pts.astype(np.float32))[:, 0]
        return np.stack([ring, np.roll(ring, -1, axis=0)], axis=1)
    segs = []
    for i in visible_faces(params):
        ring = pts[FACES[i][1]]
        segs += [(ring[j], ring[(j + 1) % 4]) for j in range(4)]
    return np.array(segs, float).reshape(-1, 2, 2)


_last_edges = (None, None)


def edge_mask(img: np.ndarray):
    """(mask, outline): the pixels a pose is fitted to (see Fitter), worked out on the part of
    the screen the shape covers only, and kept for the last image (a turn fits it 3-4 times)."""
    global _last_edges
    if _last_edges[0] is img:
        return _last_edges[1]
    fg = cv2.absdiff(img, np.full_like(img, BACKGROUND)).max(axis=2) > 6
    out, outline = np.zeros(img.shape[:2], np.uint8), False
    pts = cv2.findNonZero(fg.astype(np.uint8))
    if pts is not None:
        x, y, w, h = cv2.boundingRect(pts)
        x0, y0 = max(0, x - 12), max(0, y - 12)
        crop = img[y0:y + h + 12, x0:x + w + 12]
        m = silhouette(crop)
        outline = m is not None
        if m is None:  # the edge lines, and the outline: with few strokes left the lines are faint
            m = evidence(crop) | hull_outline(crop)
        out[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
    _last_edges = (img, (out, outline))
    return out, outline


class Fitter:
    """Scores a pose against one screenshot's edge lines (at half resolution unless asked)."""
    CAP = 12.0

    def __init__(self, img: np.ndarray, scale: float = 0.5):
        self.SCALE = scale
        m, self.outline = edge_mask(img)
        small = cv2.resize(m, None, fx=self.SCALE, fy=self.SCALE, interpolation=cv2.INTER_AREA) > 0
        self.shape = small.shape
        self.pts = np.argwhere(small)[:, ::-1].astype(np.float32)  # (x, y) of edge pixels
        if len(self.pts) > 1500:  # plenty to place the lines; keeps the cost quick
            self.pts = self.pts[np.random.default_rng(0).choice(len(self.pts), 1500, replace=False)]
        self.to_edges = np.minimum(cv2.distanceTransform((~small).astype(np.uint8) * 255, cv2.DIST_L2, 3),
                                   self.CAP)
        ys, xs = np.nonzero(m)
        self.guess = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2,
                      max(xs.max() - xs.min(), ys.max() - ys.min()) / 3.4) if len(xs) else None

    def cost(self, params) -> float:
        """Mean (capped) distance both ways between the drawn wireframe and the edge pixels."""
        if not (0.02 < params[6] < 0.5 and params[5] > 20):
            return 1e9
        segs = _segments(params, self.SCALE, self.outline)
        if not len(segs) or not len(self.pts):
            return 1e9
        # wire -> edges: sample the segments about every pixel
        p0, d = segs[:, 0], segs[:, 1] - segs[:, 0]
        lens = np.linalg.norm(d, axis=1)
        t = np.concatenate([np.arange(int(L) + 1) / max(L, 1) for L in lens])
        k = np.repeat(np.arange(len(segs)), [int(L) + 1 for L in lens])
        on = np.round(p0[k] + d[k] * t[:, None]).astype(int)
        h, w = self.shape
        inside = (on[:, 0] >= 0) & (on[:, 0] < w) & (on[:, 1] >= 0) & (on[:, 1] < h)
        a = np.where(inside, self.to_edges[np.clip(on[:, 1], 0, h - 1), np.clip(on[:, 0], 0, w - 1)], self.CAP).mean()
        # edges -> wire: distance of each edge pixel to the nearest segment
        q = self.pts[:, None, :] - p0[None]
        u = np.clip((q * d[None]).sum(-1) / np.maximum((d * d).sum(-1), 1e-9)[None], 0, 1)
        dist = np.linalg.norm(q - u[..., None] * d[None], axis=-1).min(axis=1)
        b = np.minimum(dist, self.CAP).mean()
        return float(a + b)


def fit(img: np.ndarray, glob=None, tries: int = 300, seed: int = 0, fixed: bool = False):
    """(params, cost) of the pose that best explains the edge lines, searched from random
    rotations. glob = (cx, cy, s, k) from an earlier fit of the same level keeps those fixed."""
    from scipy.optimize import minimize
    f = Fitter(img)
    if f.guess is None:
        return None, 1e9
    rng = np.random.default_rng(seed)
    base = np.array([*f.guess, 0.15]) if glob is None else np.asarray(glob, float)
    cands = []
    for _ in range(tries):
        q = rng.normal(size=4)
        rvec = cv2.Rodrigues(_quat_to_matrix(q / np.linalg.norm(q)))[0].ravel()
        p = np.array([*rvec, *base])
        if glob is None:  # the size on screen depends on the view: a face-on cube spans ~2.4 s
            p[5] = f.guess[2] * rng.uniform(1.0, 1.5)
        cands.append((f.cost(p), p))
    cands.sort(key=lambda c: c[0])
    best = (1e9, None)
    for _, p in cands[:8 if glob is None else 4]:
        if glob is None:
            r = minimize(f.cost, p, method="Nelder-Mead",
                         options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 1500, "initial_simplex": _simplex(p)})
            x = r.x
        else:
            r = minimize(lambda rv: f.cost(np.array([*rv, *base])), p[:3], method="Nelder-Mead",
                         options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 600,
                                  "initial_simplex": _simplex(p)[:4, :3]})
            x = np.array([*r.x, *base])
        if r.fun < best[0]:
            best = (r.fun, x)
    return refine(img, best[1], fixed), best[0]


def fit_near(img: np.ndarray, guess, fixed: bool = False):
    """(params, cost) refined from a predicted pose (the last one turned by the drag), keeping
    (cx, cy, s, k). Only valid when the prediction is within ~25 degrees."""
    from scipy.optimize import minimize
    f = Fitter(img)
    base = np.asarray(guess, float)[3:]
    r = minimize(lambda rv: f.cost(np.array([*rv, *base])), np.asarray(guess, float)[:3], method="Nelder-Mead",
                 options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 600,
                          "initial_simplex": _simplex(np.asarray(guess, float))[:4, :3]})
    return refine(img, np.array([*r.x, *base]), fixed), float(r.fun)


def refine(img: np.ndarray, params, fixed: bool = False) -> np.ndarray:
    """Polish a pose at full resolution: cell positions need it to a pixel or two. fixed: the
    rotation only, (cx, cy, s, k) are known (they don't change within a level): quicker."""
    from scipy.optimize import minimize
    f = Fitter(img, scale=1.0)
    if fixed:
        rest = np.asarray(params[3:], float)
        simplex = np.vstack([params[:3]] + [params[:3] + np.eye(3)[i] * 0.02 for i in range(3)])
        r = minimize(lambda rv: f.cost(np.array([*rv, *rest])), params[:3], method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 300, "initial_simplex": simplex})
        return np.array([*r.x, *rest])
    steps = np.array([0.02, 0.02, 0.02, 3, 3, 3, 0.01])
    simplex = np.vstack([params] + [params + np.eye(7)[i] * steps[i] for i in range(7)])
    return minimize(f.cost, params, method="Nelder-Mead",
                    options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 800, "initial_simplex": simplex}).x


# the 24 rotations that map the cube onto itself
SYMMETRIES = [m for m in (np.array(p) * np.array(s)[:, None] for p in
              [np.eye(3)[list(o)] for o in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))]
              for s in product((-1, 1), repeat=3)) if np.linalg.det(m) > 0]


def closest(R: np.ndarray, R_pred: np.ndarray) -> np.ndarray:
    """The rotation among R's cube-symmetric equivalents (same picture) nearest to R_pred."""
    return max((R @ S for S in SYMMETRIES), key=lambda Q: float(np.trace(Q.T @ R_pred)))

def _simplex(p):
    steps = np.array([0.15, 0.15, 0.15, 15, 15, 15, 0.05])
    return np.vstack([p] + [p + np.eye(7)[i] * steps[i] for i in range(7)])


def _quat_to_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
