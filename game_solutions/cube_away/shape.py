"""
Shapes made of equal blocks (level 9 on: steps, inner corners, walls), and fitting their pose.

A shape is a set of unit blocks (voxels) (i, j, k) on a lattice of dims (X, Y, Z). In model
units (as pose.py: x right, y up, z toward the camera) its bounding box is centred on the origin
and its longest side spans -1..1, so a block is h = 2 / max(dims) wide; a plain cube is the one
block (0, 0, 0) with dims (1, 1, 1), exactly pose.py's cube.

Every block face with no block next to it is a tile: a square of the surface, read as an m x m
grid like a cube face. Tiles in one plane with the same outward normal (a "plane") join flat;
the game draws faint lines only where planes meet (convex and concave edges) and around the
outline, which is what poses are fitted to (render the shape, compare the lines).
"""
from itertools import product
from typing import Dict, List, Tuple

import cv2
import numpy as np

from game_solutions.cube_away import pose
from game_solutions.cube_away.detect import arrow_mask

NORMALS = [n for n, _ in pose.FACES]  # face index -> outward unit normal, as pose.FACES
WALL = ("wall",)  # in a ray: a block's wall stands in the way


def _normal_index(vec) -> int:
    return int(np.argmax([float(n @ vec) for n in NORMALS]))


class Shape:
    def __init__(self, voxels, dims, blank=(), n=None):
        self.dims = tuple(int(d) for d in dims)
        self.blank = frozenset(int(f) for f in blank)  # face directions the level draws no arrows on
        self.n = n  # cells per tile side, when known
        self.voxels = set(tuple(int(a) for a in v) for v in voxels)
        self.h = 2.0 / max(self.dims)
        self.origin = -np.array(self.dims, float) * self.h / 2  # min corner of block (0, 0, 0)
        # tiles: (block, face index); ring: the 4 corners, in pose.FACES order for that normal
        self.tiles: List[Tuple[Tuple[int, int, int], int]] = []
        rings = []
        for v in sorted(self.voxels):
            centre = self.block_centre(v)
            for fi, (n, ring) in enumerate(pose.FACES):
                if tuple(np.add(v, n).astype(int)) in self.voxels:
                    continue
                self.tiles.append((v, fi))
                rings.append(centre + pose.CORNERS[ring] * self.h / 2)
        self.rings = np.array(rings).reshape(-1, 4, 3)
        # plane of each tile: (face index, position along the normal)
        keys = [(fi, round(float(self.rings[t, 0] @ NORMALS[fi]) / self.h * 2)) for t, (_, fi) in enumerate(self.tiles)]
        ids = {k: i for i, k in enumerate(sorted(set(keys)))}
        self.plane = np.array([ids[k] for k in keys])
        self.by_normal = {fi: [t for t, (_, f) in enumerate(self.tiles) if f == fi] for fi in range(6)}
        self.blank_tiles = {t for t, (_, f) in enumerate(self.tiles) if f in self.blank}
        # render label (plane id + 1) -> whether arrows can be drawn there (0: off the shape)
        self.inked_plane = np.zeros(len(ids) + 1, bool)
        for t, (_, f) in enumerate(self.tiles):
            self.inked_plane[self.plane[t] + 1] = f not in self.blank
        self._across = {}

    # ---- the surface as cells -----------------------------------------------------------------
    def frame(self, t: int):
        """origin corner, u (col axis), v (row axis) (half a tile side long), outward normal."""
        ring = self.rings[t]
        return ring[0], (ring[1] - ring[0]) / 2, (ring[3] - ring[0]) / 2, NORMALS[self.tiles[t][1]]

    def locate(self, p, fi: int, n: int):
        """The cell (tile, row, col) of the surface facing fi that point p lies on, or None."""
        p = np.asarray(p, float)
        for t in self.by_normal[fi]:
            c0, u, v, nrm = self.frame(t)
            q = p - c0
            if abs(q @ nrm) > 1e-6:
                continue
            a, b = (q @ u) / (u @ u) / 2, (q @ v) / (v @ v) / 2  # 0..1 across the tile
            if -1e-9 <= a < 1 - 1e-9 and -1e-9 <= b < 1 - 1e-9:
                return t, min(int(b * n), n - 1), min(int(a * n), n - 1)
        return None

    def cell_point(self, cell, n: int) -> np.ndarray:
        t, r, c = cell
        c0, u, v, _ = self.frame(t)
        return c0 + (2 * (c + 0.5) / n) * u + (2 * (r + 0.5) / n) * v

    def step(self, t: int, d: int) -> np.ndarray:
        """Unit vector of direction d (0 up, 1 right, 2 down, 3 left) on tile t."""
        _, u, v, _ = self.frame(t)
        s = [-v, u, v, -u][d]
        return s / np.linalg.norm(s)

    def across(self, cell, d: int, n: int):
        """(next cell, how): the surface cell next to cell in direction d. how is "flat" (same
        plane), "up" (a wall rises there: an inner corner) or "over" (the surface turns down
        over an outer edge, like a cube's)."""
        key = (cell, d, n)
        if key in self._across:
            return self._across[key]
        t = cell[0]
        nrm, s = NORMALS[self.tiles[t][1]], self.step(t, d)
        cs = self.h / n
        p = self.cell_point(cell, n)
        q = p + s * cs
        if self.solid(q + nrm * cs / 4):
            out = self.locate(p + s * cs / 2 + nrm * cs / 2, _normal_index(-s), n), "up"
        elif self.solid(q - nrm * cs / 4):
            out = self.locate(q, self.tiles[t][1], n), "flat"
        else:
            out = self.locate(p + s * cs / 2 - nrm * cs / 2, _normal_index(s), n), "over"
        self._across[key] = out
        return out

    def ray(self, head, d: int, n: int) -> list:
        """Cells a head pointing d passes over before it leaves the shape; WALL last if a wall
        stands in its way (it never leaves: arrows can't pass the blocks' walls). Past an outer
        edge it flies on straight, and a block there stops it too."""
        out, cell = [], head
        while True:
            nxt, how = self.across(cell, d, n)
            if how == "flat":
                out.append(nxt)
                cell = nxt
                continue
            if how == "up":
                return out + [WALL]
            t = cell[0]
            nrm, s, cs = NORMALS[self.tiles[t][1]], self.step(t, d), self.h / n
            p = self.cell_point(cell, n) + nrm * cs / 4
            for k in range(1, 4 * max(self.dims) * n):
                x = p + s * cs * k / 2
                if np.abs(x).max() > 1.01:
                    return out
                if self.solid(x):
                    return out + [WALL]
            return out

    def block_centre(self, v) -> np.ndarray:
        return self.origin + (np.array(v, float) + 0.5) * self.h

    def solid(self, p) -> bool:
        """The point (model units) is inside a block."""
        idx = np.floor((np.asarray(p, float) - self.origin) / self.h).astype(int)
        return tuple(idx) in self.voxels

    @staticmethod
    def cube():
        return Shape({(0, 0, 0)}, (1, 1, 1))

    @staticmethod
    def heights(cols: Dict[Tuple[int, int], int], dims):
        """A shape of columns standing on the floor: cols[(i, k)] = height in blocks."""
        return Shape({(i, j, k) for (i, k), hgt in cols.items() for j in range(hgt)}, dims)

    def visible(self, params, shape_hw):
        """Fraction of each tile the camera sees: 0 turned away, below 1 partly hidden behind
        other blocks (filled pixels against the tile's projected area, ~1% over when all seen)."""
        lab = self.render(params, shape_hw, by_tile=True)
        counts = np.bincount(lab.ravel(), minlength=len(self.tiles) + 1)[1:].astype(float)
        c = pose.project(params, self.rings.reshape(-1, 3)).reshape(-1, 4, 2)
        x, y = c[..., 0], c[..., 1]
        area = 0.5 * np.abs((x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(axis=1))
        return counts / np.maximum(area, 1.0)

    def symmetries(self):
        """The cube's rotations (pose.SYMMETRIES) that map the shape onto itself: views they
        relate look the same, so only those are in doubt when telling sides apart."""
        cs = np.array([self.block_centre(v) for v in self.voxels])
        key = {tuple(np.round(c / self.h * 2).astype(int)) for c in cs}
        return [S for S in pose.SYMMETRIES if {tuple(np.round(S @ c / self.h * 2).astype(int)) for c in cs} == key]

    def to_json(self):
        return {"dims": list(self.dims), "voxels": sorted(list(v) for v in self.voxels), "blank": sorted(self.blank), "n": self.n}

    @staticmethod
    def from_json(d):
        return Shape([tuple(v) for v in d["voxels"]], d["dims"], d.get("blank", ()), d.get("n"))

    # ---- drawing ------------------------------------------------------------------------------
    def render(self, params, shape_hw, scale=1.0, offset=(0, 0), by_tile=False):
        """Label image: plane id + 1 where that plane is the nearest surface, 0 elsewhere (by_tile:
        tile index + 1). Tiles drawn far to near (equal blocks on a lattice: depth orders them)."""
        R = pose.rotation(params[:3])
        h, w = shape_hw
        out = np.zeros((h, w), np.int32)
        corners = pose.project(params, self.rings.reshape(-1, 3)).reshape(-1, 4, 2)
        corners = (corners - np.array(offset, float)) * scale
        depth = (self.rings.mean(axis=1) @ R.T)[:, 2]
        k = params[6]
        order = np.argsort(depth)  # far first
        for t in order:
            fi = self.tiles[t][1]
            # front-facing: the normal points toward the camera's eye (perspective)
            c = R @ self.rings[t].mean(axis=0)
            nrm = R @ NORMALS[fi]
            eye = np.array([0, 0, 1 / k]) - c
            if nrm @ eye <= 0:
                continue
            cv2.fillConvexPoly(out, np.round(corners[t] * 16).astype(np.int32), int(t if by_tile else self.plane[t]) + 1,
                               lineType=cv2.LINE_8, shift=4)
        return out


_last = (None, None)


def shape_edges(img: np.ndarray) -> np.ndarray:
    """Edge pixels of a shape: the faint lines the game draws where planes meet, and the
    shape's own outline (not its convex hull: a shape with steps isn't convex)."""
    global _last
    if _last[0] is img:
        return _last[1]
    fg = (cv2.absdiff(img, np.full_like(img, pose.BACKGROUND)).max(axis=2) > 6).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    out = pose.evidence(img)
    cs, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cs:
        cv2.drawContours(out, [max(cs, key=cv2.contourArea)], -1, 1, 1)
    _last = (img, out)
    return out


def boundaries(labels: np.ndarray) -> np.ndarray:
    """Pixels where the label changes (to another plane or the background)."""
    b = np.zeros(labels.shape, bool)
    b[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    b[1:, :] |= labels[1:, :] != labels[:-1, :]
    return b


class ShapeFitter:
    """Scores a pose of a shape against one screenshot's edge lines, like pose.Fitter, with the
    lines the shape shows from that pose (hidden parts left out)."""
    CAP = 12.0
    NEAR = 4.0
    INK = 10.0  # per fraction of the arrows' ink falling outside the shape's front tiles

    def __init__(self, img: np.ndarray, shape: Shape, scale: float = 0.5, near: float = NEAR):
        self.shape, self.scale, self.near = shape, scale, near
        m = shape_edges(img)
        ys, xs = np.nonzero(m)
        pad = 40
        self.off = (max(0, xs.min() - pad), max(0, ys.min() - pad)) if len(xs) else (0, 0)
        x1, y1 = (min(m.shape[1], xs.max() + pad), min(m.shape[0], ys.max() + pad)) if len(xs) else m.shape[::-1]
        crop = m[self.off[1]:y1, self.off[0]:x1]
        small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) > 0
        self.hw = small.shape
        self.pts = np.argwhere(small)
        if len(self.pts) > 2000:
            self.pts = self.pts[np.random.default_rng(0).choice(len(self.pts), 2000, replace=False)]
        self.to_edges = np.minimum(cv2.distanceTransform((~small).astype(np.uint8) * 255, cv2.DIST_L2, 3), self.CAP)
        # black strokes are drawn only on tiles facing the camera (far ones show through white):
        # a pose that leaves some outside the shape's front is wrong, however well its lines fit
        ink = cv2.resize(arrow_mask(img)[self.off[1]:y1, self.off[0]:x1], None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA) > 0
        self.ink = np.argwhere(ink)
        if len(self.ink) > 2000:
            self.ink = self.ink[np.random.default_rng(1).choice(len(self.ink), 2000, replace=False)]
        self.guess = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2,
                      max(xs.max() - xs.min(), ys.max() - ys.min()) / 3.4) if len(xs) else None

    def cost(self, params) -> float:
        if not (0.02 < params[6] < 0.5 and params[5] > 20):
            return 1e9
        lab = self.shape.render(params, self.hw, self.scale, self.off)
        b = boundaries(lab)
        if not b.any():
            return 1e9
        wire = np.argwhere(b)
        a = self.to_edges[wire[:, 0], wire[:, 1]].mean()
        # edge pixels far from every drawn line are mostly strokes' outlines on slanted faces:
        # a low cap keeps them from pulling the lines
        to_wire = np.minimum(cv2.distanceTransform((~b).astype(np.uint8) * 255, cv2.DIST_L2, 3), self.near)
        c = to_wire[self.pts[:, 0], self.pts[:, 1]].mean()
        # (nor on a side the level leaves blank: level 9 draws on 3 sides only)
        out = float((~self.shape.inked_plane[lab[self.ink[:, 0], self.ink[:, 1]]]).mean()) if len(self.ink) else 0.0
        return float(a + c + self.INK * out)


def fit(img, shape: Shape, tries: int = 200, seed: int = 0, glob=None, keep: int = 6, rolls=(0,), short: int = 0, coarse: bool = False):
    """(params, cost) of the shape's likeliest pose, searched from upright views (each rolled by
    the angles in `rolls`, degrees) and random rotations. short: first polish that many of the
    likeliest a little (a start a few degrees off can rank below wrong poses), then the best.
    coarse: score far edge pixels in full (a wide basin around the pose; refine() then fits
    tight)."""
    from scipy.optimize import minimize
    f = ShapeFitter(img, shape, near=ShapeFitter.CAP if coarse else ShapeFitter.NEAR)
    if f.guess is None:
        return None, 1e9
    rng = np.random.default_rng(seed)
    base = np.array([*f.guess, 0.15]) if glob is None else np.asarray(glob, float)
    cands = []
    # upright views first (a level starts with its shape standing, seen from above at a slant),
    # then any rotation
    rots = [pose.rotation([0, 0, np.radians(c)]) @ pose.rotation([np.radians(a), 0, 0]) @ pose.rotation([0, np.radians(b), 0])
            for c in rolls for a in range(-50, 51, 10) for b in range(0, 360, 15)]
    for _ in range(tries):
        q = rng.normal(size=4)
        rots.append(pose._quat_to_matrix(q / np.linalg.norm(q)))
    for Rm in rots:
        rvec = cv2.Rodrigues(Rm)[0].ravel()
        p = np.array([*rvec, *base])
        if glob is None:
            p[5] = f.guess[2] * rng.uniform(1.0, 1.5)
        cands.append((f.cost(p), p))
    cands.sort(key=lambda c: c[0])
    if short:
        polished = []
        for _, p in cands[:short]:
            r = minimize(f.cost, p, method="Nelder-Mead",
                         options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 150, "initial_simplex": pose._simplex(p)})
            polished.append((r.fun, r.x))
        cands = sorted(polished, key=lambda c: c[0])
    best = (1e9, None)
    for _, p in cands[:keep]:
        r = minimize(f.cost, p, method="Nelder-Mead",
                     options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 1500, "initial_simplex": pose._simplex(p)})
        if r.fun < best[0]:
            best = (r.fun, r.x)
    return best[1], best[0]


def fit_near(img, shape: Shape, guess, fixed: bool = False, iters: int = 800, retry=None):
    """(params, cost) polished at full resolution from a predicted pose (the last one turned by
    the drag); fixed: the rotation only ((cx, cy, s, k) don't change within a level). First in
    a wide basin (far edge pixels scored in full), then tight. retry: a cost above which to start
    once more from the other end of the perspective range and keep the better fit."""
    def near(g):
        p, _ = refine(img, shape, np.asarray(g, float), iters, fixed, step=0.06, scale=0.5, near=ShapeFitter.CAP)
        return refine(img, shape, p, iters, fixed, step=0.02)
    p, c = near(guess)
    if retry is not None and c > retry and not fixed:
        # a face-on view shows few lines and trades perspective for turn: the fit can settle on
        # the wrong k and put a tile's cells a whole cell off (level 9's inner corner: k 0.16 for
        # ~0.1, cost 6.1; from k 0.06 it found 4.5, and its readings agreed with other views)
        g = np.array(guess, float)
        g[6] = 0.06 if g[6] > 0.09 else 0.13
        q, c2 = near(g)
        if c2 < c:
            p, c = q, c2
    return p, c


def refine(img, shape: Shape, params, iters: int = 800, fixed: bool = False, step: float = 0.02,
           scale: float = 1.0, near: float = ShapeFitter.NEAR):
    """Polish a pose (at full resolution unless scale)."""
    from scipy.optimize import minimize
    f = ShapeFitter(img, shape, scale=scale, near=near)
    params = np.asarray(params, float)
    if fixed:
        rest = params[3:]
        simplex = np.vstack([params[:3]] + [params[:3] + np.eye(3)[i] * step for i in range(3)])
        r = minimize(lambda rv: f.cost(np.array([*rv, *rest])), params[:3], method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": iters, "initial_simplex": simplex})
        return np.array([*r.x, *rest]), float(r.fun)
    steps = np.array([step, step, step, 3, 3, 3, 0.01])
    simplex = np.vstack([params] + [params + np.eye(7)[i] * steps[i] for i in range(7)])
    r = minimize(f.cost, params, method="Nelder-Mead",
                 options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": iters, "initial_simplex": simplex})
    return r.x, r.fun
