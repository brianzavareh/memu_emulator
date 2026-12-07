"""
Cube Away (3D arrows puzzle) bot: clears the level that is open on screen.

1. Survey: find the cube's 3D pose from its edge lines (pose.py), turn each face toward the
   camera, flatten it and read it as a grid (faces.py).
2. Model and plan: join the cells into arrows over the whole cube and work out an order in which
   every arrow can leave (model.py). Nothing is tapped unless the reading is complete and
   consistent (arrows match the game's counter, every arrow has a head, the plan finishes).
3. Play: tap the arrows in that order, turning the cube to show each one; after every tap the
   counter must drop by one, else stop.
Run:  python -m game_solutions.cube_away.automation  [vm_index] [--levels N]
      (--levels 3 plays three levels, tapping NEXT in between; --levels 0 keeps going)
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from android_controller import BlueStacksController
from game_solutions.cube_away import faces, model, pose, shape as shapes
from game_solutions.cube_away.model import STEPS, Level, across_edge, cell_point, drop_cells, face_axes
from game_solutions.cube_away.trace import TRACE

COUNTER = (520, 232, 660, 305)   # x0, y0, x1, y1 of the "arrows left" number (1080x1920 screen)
SHAPE_ROWS = (560, 1420)         # screen rows the shape is drawn in
HINT_CLOSE = (960, 490)          # X of the hint dialog the game opens on its own
# Drags on empty space turn the cube about the screen's axes (measured): a drag right by p px
# turns it by DEG_PER_PX * p degrees about the vertical axis, a drag down about the horizontal,
# a diagonal one about the axis across it. Swipes of 400 ms turn 0.26-0.33 deg/px; quicker ones
# fling the cube on by a varying amount.
DEG_PER_PX = 0.28
H_ROW, V_COL = 560, 100          # the strip above the shape and the left margin
MAX_STEP = 110                   # degrees per drag, so each new pose is found near the predicted one
GOOD_VIEW = 0.75                 # a face is tapped only when its normal is this frontal
FIRST_FIT_OK = 7.0               # a block shape's first fit above this cost is searched wider (right ones: 3-6.6, level 9)
POLY_RETRY = 4.0                 # ... a near fit above this cost tries another perspective start (shapes.fit_near)
TURN_MAX = 3.5                   # a tile flattened this many degrees turned comes from a pose that's off: not read
MIN_DRAG = 40                    # px: shorter drags don't turn the shape at all
LAST_POSE = Path(__file__).parent / "misses" / "last_pose.npy"  # a block shape's last pose: a run started mid-level picks up there
AGREE = 0.75                     # two views' readings of a tile agree when they share this much of their cells
READ_VIEW = 0.8                  # ... and read only from a view this straight (slanted views blur cells)
SHOW_VIEW = 0.2                  # a face turned this far toward the camera shows ink near its edges
SEE_ALL = 0.97                   # a block shape's tile is read or tapped only when this much of it is in sight
SHAPES = Path(__file__).parent / "shapes.json"  # level number -> its shape, for levels that aren't one cube
NEAR_OK = 4.0                    # a pose found near the prediction is kept if it fits the edges this well (x the first fit)
# (the fit's cost is no measure of a pose's quality: stroke clutter on slanted faces raises it
# while the pose is right, so taps are checked against the screen instead, see Cube.confirms)


def drag(controller, vm_index, x0, y0, x1, y1):
    with TRACE("drag"):
        controller.execute_adb_command(vm_index, f"input swipe {x0} {y0} {x1} {y1} 400")
    with TRACE("settle"):
        time.sleep(0.2)  # the game eases the turn in (0.15 s was enough with 400 ms swipes)


def screenshot(controller, vm_index):
    """The screen, after closing a dialog if one dims it (the game offers hints when idle)."""
    img = None
    for _ in range(3):
        with TRACE("screenshot"):
            shot = controller.take_screenshot_image(vm_index, refresh_display=False)
        if shot is None:
            return None
        img = cv2.cvtColor(np.array(shot.convert("RGB")), cv2.COLOR_RGB2BGR)
        if img[1300, 40].astype(int).sum() > 500 or _next_shown(img):  # no hint dialog
            return img
        controller.tap(vm_index, *HINT_CLOSE)
        time.sleep(0.8)
    return img


def shape_only(img):
    out = img.copy()  # blank the bars and buttons (the hint bulb is red too)
    out[:SHAPE_ROWS[0]] = pose.BACKGROUND
    out[SHAPE_ROWS[1]:] = pose.BACKGROUND
    return out


def arrows_left(img) -> int:
    """The counter under the level bar, or -1 when it can't be read (e.g. level finished)."""
    from studio.puzzle import _tesseract
    if not (img[250, 460] > 225).all():  # the counter's white pill (the home screen shows a "40/40" bar there)
        return -1
    x0, y0, x1, y1 = COUNTER
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    ink = ((hsv[..., 1] > 80) & (hsv[..., 2] > 120)).astype(np.uint8) * 255  # blue digits
    if ink.mean() < 2:
        return -1
    ink = cv2.copyMakeBorder(255 - ink, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    text = _tesseract().image_to_string(ink, config="--psm 7 -c tessedit_char_whitelist=0123456789").strip()
    return int(text) if text.isdigit() else -1


def level_number(img) -> int:
    """N of the "LEVEL N" in the top bar (white letters), or -1."""
    from studio.puzzle import _tesseract
    ink = (img[125:200, 700:1030] > 225).all(axis=2).astype(np.uint8) * 255
    if ink.mean() < 2:
        return -1
    ink = cv2.copyMakeBorder(255 - ink, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    text = _tesseract().image_to_string(ink, config="--psm 7").upper()
    digits = "".join(ch for ch in text.split("LEVEL")[-1] if ch.isdigit())
    return int(digits) if digits else -1


def level_shape(number: int) -> "shapes.Shape":
    """The level's shape: one cube, unless shapes.json lists it (block shapes, level 9 on)."""
    table = json.loads(SHAPES.read_text()) if SHAPES.exists() else {}
    return shapes.Shape.from_json(table[str(number)]) if str(number) in table else shapes.Shape.cube()


class Cube:
    """The live cube: its pose on screen, kept in step with every drag."""

    def __init__(self, controller, vm_index, solid=None):
        self.c, self.vm = controller, vm_index
        self.img = screenshot(controller, vm_index)
        TRACE.shot(self.img, "start")
        # the level's shape: one cube, or blocks (tiles: the block faces, a cube's are its 6 faces)
        self.solid = solid or shapes.Shape.cube()
        self.poly = len(self.solid.voxels) > 1
        self.syms = self.solid.symmetries()
        shape = shape_only(self.img)
        if self.poly:
            with TRACE("first fit"):
                self._find_poly()
        else:
            judge = pose.Fitter(shape, scale=1.0)
            # the first fit searches every pose and size; a few tries, keep the best
            best = None
            with TRACE("first fit"):
                for s in range(6):  # stop early once one fits well
                    p = pose.fit(shape, seed=s)[0]
                    if p is not None and (best is None or judge.cost(p) < judge.cost(best)):
                        best = p
                    if best is not None and judge.cost(best) < (2.5 if s < 2 else 6.0):  # each try ~4 s
                        break
            self.params = best
            if self.params is None:
                raise RuntimeError("can't find the cube's edges")
            self.base_cost = judge.cost(self.params)
        self.glob = self.params[3:].copy()
        self.vis = self.solid.visible(self.params, self.img.shape[:2])
        print(f"cube found (fit {self.base_cost:.2f})", flush=True)
        self.rate = DEG_PER_PX  # refined as it turns
        # (cx, cy, s, k) don't change within a level: fitted with the rotation over the first
        # turns, then fixed to their median (the rotation alone fits 3x quicker)
        self.globs, self.fixed = [], False
        self.careful = True  # full pose search after every turn (while reading faces)

    def _find_poly(self) -> None:
        """A block shape's pose from scratch: from upright views first (a level starts with its
        shape standing), then rolled ones. A view of mostly blank sides (or from below) shows too
        few lines to fit (level 9, a run resumed mid-level: fit 7.8-12, tiles mislabelled): there
        the arrows show white, seen through from behind, so half a turn brings the drawn sides
        round; a straight-on view of them fits loosely too: turn a little off it."""
        nudges = [(-120, 120), (240, 0), (0, -240), (-240, 0)]
        if LAST_POSE.exists():  # the view hasn't moved since the last run, most likely
            saved = np.load(LAST_POSE)
            if len(saved) == 8 and int(saved[7]) == len(self.solid.tiles):
                params, cost = shapes.fit_near(shape_only(self.img), self.solid, saved[:7], retry=POLY_RETRY)
                if cost <= 1.3 * FIRST_FIT_OK and _angle(pose.rotation(params[:3]), pose.rotation(saved[:3])) <= 10:  # (staying put backs a looser fit)
                    self.params, self.base_cost = params, cost
                    return
        flips = [(640, 0), (0, 320), (640, 0), (0, 320)]  # half a turn alone may bring back the blank sides (from below)
        for attempt in range(8):
            shape = shape_only(self.img)
            p, _ = shapes.fit(shape, self.solid, tries=0, coarse=True, rolls=(-30, -15, 0, 15, 30))
            params, cost = shapes.refine(shape, self.solid, p) if p is not None else (None, 1e9)
            if cost > FIRST_FIT_OK and p is not None:
                p, _ = shapes.fit(shape, self.solid, tries=0, coarse=True, rolls=tuple(range(-90, 91, 15)))
                q, c2 = shapes.refine(shape, self.solid, p)
                if c2 < cost:
                    params, cost = q, c2
            if cost <= FIRST_FIT_OK:
                self.params, self.base_cost = params, cost
                self._keep_pose()
                return
            band = self.img[SHAPE_ROWS[0]:SHAPE_ROWS[1]].astype(int)
            black, white = int((band.max(axis=2) < 90).sum()), int((band.min(axis=2) > 248).sum())
            dx, dy = (flips if white > black and flips else nudges).pop(0) if flips or nudges else (0, 0)
            print(f"  no clear fit of the shape in this view ({cost:.2f}, ink {black} black {white} white); turning", flush=True)
            if not (dx or dy):
                break
            x0, y0 = (60 if dx > 0 else 1020, H_ROW) if dx else (V_COL, H_ROW + 20 if dy > 0 else 1400)
            drag(self.c, self.vm, x0, y0, x0 + dx, y0 + dy)
            self.img = screenshot(self.c, self.vm)
            TRACE.shot(self.img, "looking for the shape")
        raise RuntimeError("can't find the shape's pose")

    def _keep_pose(self) -> None:
        LAST_POSE.parent.mkdir(exist_ok=True)
        np.save(LAST_POSE, np.array([*self.params, len(self.solid.tiles)]))

    @property
    def R(self):
        return pose.rotation(self.params[:3])

    def normal(self, fi: int) -> np.ndarray:
        """Outward normal of tile fi (model units)."""
        return shapes.NORMALS[self.solid.tiles[fi][1]]

    def facing(self, fi: int) -> float:
        return float((self.R @ self.normal(fi))[2])

    def readable(self, fi: int) -> bool:
        """Tile fi is turned straight enough to read, and no block hides any of it."""
        return self.facing(fi) >= READ_VIEW and self.vis[fi] >= SEE_ALL

    def sees(self, fi: int) -> bool:
        """Tile fi is turned well enough toward the camera to check and tap, all of it in sight."""
        return self.facing(fi) >= GOOD_VIEW and self.vis[fi] >= SEE_ALL

    def turn(self, deg_x: float, deg_y: float) -> None:
        """Turn the cube by deg_x about the screen's horizontal axis and deg_y about its vertical
        one, together: one drag on empty space turns it about the axis across the drag (measured:
        a diagonal drag is a single turn about one axis in the screen's plane). Long turns go in
        steps small enough that the pose after each is found near the predicted one (so which
        side is which is never in doubt)."""
        rv = np.array([deg_x, deg_y], float)
        size = float(np.linalg.norm(rv))
        while size > 4:
            step = min(size, MAX_STEP if not self.poly else 60)  # (a block shape's fit is found less far off)
            self._drag_turn(rv * step / np.linalg.norm(rv))
            size -= step

    def _drag_turn(self, rv) -> None:
        rate = self.rate
        dx, dy = rv[1] / rate, rv[0] / rate  # a drag right turns about y, a drag down about x
        fit_in = min(1.0, 900 / max(abs(dx), 1e-9), 800 / max(abs(dy), 1e-9))  # stays on the screen
        dx, dy = int(round(dx * fit_in)), int(round(dy * fit_in))
        x0 = 60 if dx > 0 else (1020 if dx < 0 else V_COL)  # start on empty space at the sides
        y0 = H_ROW if dy == 0 else (H_ROW + 20 if dy > 0 else 1400)
        length = float(np.hypot(dx, dy))
        if 0 < length < MIN_DRAG:  # the game ignores short drags (20 px: no turn, 40 px: 10 deg):
            # past the turn by MIN_DRAG, then back
            ex, ey = int(round(dx * MIN_DRAG / length)), int(round(dy * MIN_DRAG / length))
            drag(self.c, self.vm, x0, y0, x0 + dx + ex, y0 + dy + ey)
            bx = 60 if -ex > 0 else (1020 if -ex < 0 else V_COL)
            by = H_ROW if ey == 0 else (H_ROW + 20 if -ey > 0 else 1400)
            drag(self.c, self.vm, bx, by, bx - ex, by - ey)
        else:
            drag(self.c, self.vm, x0, y0, x0 + dx, y0 + dy)
        R_old = self.R
        R_pred = pose.rotation(np.radians([dy * rate, dx * rate, 0.0])) @ R_old
        self.img = screenshot(self.c, self.vm)
        # (a block shape's fit keeps (cx, cy, s, k) free: fixing them to an early median left
        # later poses 10-20 px off, level 9)
        guess = np.array([*cv2.Rodrigues(R_pred)[0].ravel(), *(self.params[3:] if self.poly else self.glob)])
        # search all poses as well as near the prediction, and keep whichever fits the edges
        # best: a near-only fit can settle a few pixels off, which misreads cells
        shape = shape_only(self.img)
        if self.poly:  # (a full search is slow for blocks; the screen checks every tap anyway)
            with TRACE("fit near"):
                params, cost = shapes.fit_near(shape, self.solid, guess, retry=POLY_RETRY)
        else:
            with TRACE("fit near"):
                near = pose.fit_near(shape, guess, self.fixed)[0]
                judge = pose.Fitter(shape, scale=1.0)
            params = near
            if self.careful or judge.cost(near) > NEAR_OK * self.base_cost:  # reading needs the exact pose; tapping only near
                with TRACE("fit wide"):
                    wide = pose.fit(shape, self.glob, fixed=self.fixed)[0]
                params = min((near, wide), key=judge.cost)
            cost = judge.cost(params)
        # the same picture from a rotation the shape maps onto itself: take the one nearest the prediction
        def nearest(params):
            R = max((pose.rotation(params[:3]) @ S for S in self.syms), key=lambda Q: float(np.trace(Q.T @ R_pred)))
            return R, np.degrees(np.arccos(np.clip((np.trace(R.T @ R_pred) - 1) / 2, -1, 1)))
        R, off = nearest(params)
        if self.poly and cost > FIRST_FIT_OK:  # a poor fit is often a wrong one (level 9: 8-17 after
            # a turn, the tiles' readings then came out turned): an upright search near here too
            with TRACE("fit wide"):
                w, _ = shapes.fit(shape, self.solid, tries=0, coarse=True, rolls=(-15, 0, 15))
                w, cw = shapes.refine(shape, self.solid, w) if w is not None else (None, 1e9)
            if w is not None and cw < cost and nearest(w)[1] <= 30:
                params, cost = w, cw
                R, off = nearest(params)
        if off > 30 and self.poly:  # the wide first step wandered off (few arrows left show few
            # lines): a tight fit right at the prediction, if it fits nearly as well
            with TRACE("fit near"):
                p2, c2 = shapes.refine(shape, self.solid, guess)
            R2, off2 = nearest(p2)
            if off2 <= 30 and c2 <= 1.15 * cost:
                params, cost, R, off = p2, c2, R2, off2
        if off > 30 and self.poly and len(self.syms) == 1:  # find it afresh (no turn of it looks like another)
            print(f"  lost track of the shape (turn off by {off:.0f} deg); finding it again", flush=True)
            with TRACE("first fit"):
                self._find_poly()
            self.vis = self.solid.visible(self.params, self.img.shape[:2])
            TRACE.shot(self.img, "found again")
            return
        if off > 30:  # which side is which would be a guess: don't trust this view
            raise RuntimeError(f"lost track of the cube's sides (turn off by {off:.0f} deg)")
        self.params = np.array([*cv2.Rodrigues(R)[0].ravel(), *params[3:]])
        self.vis = self.solid.visible(self.params, self.img.shape[:2])
        if self.poly:
            self._keep_pose()
        if not self.fixed:
            self.globs.append(params[3:])
            if len(self.globs) >= 5:
                self.glob, self.fixed = np.median(self.globs, axis=0), True
        # learn the drag rate from what the turn really did, along the drag
        length = float(np.hypot(dx, dy))
        done = float(np.degrees(cv2.Rodrigues(R @ R_old.T)[0].ravel()[:2]) @ np.array([dy, dx]) / max(length, 1e-9))
        if length > 40 and done > 0:
            self.rate = float(np.clip(0.7 * rate + 0.3 * done / length, *((0.26, 0.33) if self.poly else (0.15, 0.6))))
        print(f"  turned {np.round(rv).astype(int).tolist()} deg ({dx:+d}, {dy:+d} px), now {self.rate:.3f} deg/px,"
              f" fit {cost:.2f}", flush=True)
        TRACE.shot(self.img, f"turned {dx:+d} {dy:+d}")

    def goto(self, R_target) -> None:
        """Turn the shape to the rotation R_target exactly (any view, roll included): three drags,
        about the screen's x, y, then x axis again (every rotation is one such sequence)."""
        D = np.asarray(R_target) @ self.R.T  # the turn still to do, in screen axes
        b = np.degrees(np.arccos(np.clip(D[0, 0], -1, 1)))
        if abs(np.sin(np.radians(b))) < 1e-6:  # a turn about x alone
            a, c = np.degrees(np.arctan2(D[2, 1], D[1, 1])), 0.0
        else:
            a, c = np.degrees(np.arctan2(D[1, 0], -D[2, 0])), np.degrees(np.arctan2(D[0, 1], D[0, 2]))
        self.turn(c, 0)
        self.turn(0, b)
        self.turn(a, 0)

    def face_front(self, fi: int, tilt: float = 20, fresh: bool = False, show=()) -> None:
        """Turn so face fi faces the camera, tilted by `tilt` degrees both ways: with two more
        faces in view the pose fit is firm (a face seen dead on is a bare square, which leaves
        the fit unsure of the tilt). fresh: from another tilt than the nearest, even when the face
        is in view already (a second look at a doubtful reading). show: faces to keep in view
        too, as far as a tilt can (to check the screen past those edges, see clear_way)."""
        self.aim(self.normal(fi), tilt, fresh=fresh, show=[self.normal(f) for f in show], see=fi)

    def aim(self, direction, tilt: float = 20, ok: float = 0.82, fresh: bool = False, show=(), see=None) -> None:
        """Turn the model direction (from the cube's centre) toward the camera, tilted by `tilt`
        degrees both ways, in one drag where the rate holds (it varies ~10%, then a short second
        one). Already turned toward the camera by ok (cosine) or more: no turn (each costs ~1.5 s).
        Any face-on view (a face's normal) or edge view (two faces' normals added) is one move.
        Of the four tilts, one where no block hides tile `see`, then the one showing most of the
        directions in `show`, then the nearest. A tile in an inner corner may be hidden in part
        from all four: then smaller tilts, or none, as well."""
        direction = np.asarray(direction, float) / np.linalg.norm(direction)
        if self.poly:
            return self._aim_upright(direction, ok, fresh, show, see)

        def tilts(deg, pairs):
            s = np.tan(np.radians(deg))
            return [np.array([a * s, b * s, 1.0]) / np.linalg.norm([a * s, b * s, 1.0]) for a, b in pairs]
        diag = [(a, b) for a in (-1, 1) for b in (-1, 1)]
        goals = tilts(tilt, diag)
        if fresh:  # the second nearest of the four tilts, and go there even if in view now
            t = self.R @ direction
            goals = sorted(goals, key=lambda g: -float(g @ t))[1:2]
            ok = 0.995
        more = [] if fresh or see is None or not self.poly else             tilts(tilt, [(1, 0), (-1, 0), (0, 1), (0, -1)]) + tilts(tilt / 2, diag) + [np.array([0.0, 0.0, 1.0])]

        def shown(R):
            return sum(float((R @ m)[2]) >= SHOW_VIEW for m in show)

        def seen(R):
            if see is None or not self.poly:
                return True
            p = np.array([*cv2.Rodrigues(R)[0].ravel(), *self.params[3:]])
            return bool(self.solid.visible(p, self.img.shape[:2])[see] >= SEE_ALL)

        for _ in range(4 if not fresh else 1):
            t = self.R @ direction
            moves = [(g, pose.rotation(np.radians([*_screen_turn(t, g), 0.0])) @ self.R, k < len(goals))
                     for k, g in enumerate(goals + more)]
            g, R, _ = max(moves, key=lambda gm: (seen(gm[1]), shown(gm[1]), gm[2], float(gm[0] @ t)))
            if t[2] >= ok and seen(self.R) and shown(self.R) >= shown(R):
                return
            self.turn(*_screen_turn(t, g))
    def _aim_upright(self, direction, ok, fresh, show, see) -> None:
        """aim for a block shape: only upright views (a turn about the shape's up axis, then a
        tilt toward or away from the camera, as a level starts). Rolled views fit the shape's
        lines poorly, the tracking drifted there and lost the shape (level 9)."""
        def angle(R):
            return float(np.degrees(np.arccos(np.clip((np.trace(R @ self.R.T) - 1) / 2, -1, 1))))

        def fine(R):
            f = float((R @ direction)[2])
            p = np.array([*cv2.Rodrigues(R)[0].ravel(), *self.params[3:]])
            return ok <= f <= 0.985 and (see is None or self.solid.visible(p, self.img.shape[:2])[see] >= SEE_ALL)

        def shown(R):
            return sum(float((R @ m)[2]) >= SHOW_VIEW for m in show)
        rx = lambda a: pose.rotation(np.radians([a, 0.0, 0.0]))
        ry = lambda a: pose.rotation(np.radians([0.0, a, 0.0]))
        views = [rx(p) @ ry(y) for y in range(0, 360, 15) for p in (-60, -45, -30, -15, 0, 15, 30, 45, 60)]
        good = [R for R in views if fine(R)] or [max(views, key=lambda R: float((R @ direction)[2]))]
        upright = abs(self.R[0, 1]) < 0.17  # the shape's up axis shows no sideways lean (10 degrees)
        if not fresh and upright and fine(self.R) and shown(self.R) >= max(map(shown, good)):
            return
        good = [R for R in good if not fresh or angle(R) >= 15] or good
        T = min(good, key=lambda R: (-shown(R), float((R @ direction)[2]) < 0.9, angle(R)))  # straight enough to read well
        # tilt level, turn about the up axis, tilt again (goto's general three turns may go the
        # long way round, over the top: level 9)
        p1, p2 = (float(np.degrees(np.arctan2(M[2, 1], M[1, 1]))) for M in (self.R, T))
        y1, y2 = (float(np.degrees(np.arctan2(M[0, 2], M[0, 0]))) for M in (rx(-p1) @ self.R, rx(-p2) @ T))
        yaw = (y2 - y1 + 180) % 360 - 180
        if abs(yaw) < 4:
            self.turn(p2 - p1, 0)
        else:
            self.turn(-p1, 0)
            self.turn(0, yaw)
            self.turn(p2, 0)

    def flat(self, fi: int) -> np.ndarray:
        """Face fi as a square picture, rows and columns along its model axes."""
        pts = pose.project(self.params, self.solid.rings[fi]).astype(np.float32)
        S, M = faces.SIZE, faces.MARGIN  # with a margin of the next faces, see faces.align
        H = cv2.getPerspectiveTransform(pts, np.float32([[M, M], [S + M, M], [S + M, S + M], [M, S + M]]))
        return cv2.warpPerspective(self.img, H, (S + 2 * M, S + 2 * M))

    def screen_point(self, cell, n):
        x, y = pose.project(self.params, cell_point(cell, n)[None])[0]
        return int(round(x)), int(round(y))

    def ink_at(self, cell, n, r: int = 3) -> bool:
        """Arrow ink (black, or red/coloured) on screen near the cell's centre (last screenshot)."""
        x, y = self.screen_point(cell, n)
        patch = self.img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        return bool(patch.size) and bool(faces.ink_mask(patch).any())

    def cell_px(self, cell, n) -> float:
        """A cell's side on screen now (its shorter one), px."""
        _, u, v, _ = face_axes(cell[0])
        p = cell_point(cell, n)
        a, b, c = pose.project(self.params, np.array([p, p + u * 2 / n, p + v * 2 / n]))
        return float(min(np.linalg.norm(b - a), np.linalg.norm(c - a)))

    def ink_near(self, cell, n, frac: float = 0.3) -> bool:
        """Arrow ink within frac of a cell of the cell's centre on screen. Saying a cell is empty
        is what lets a tap through, so look wide: on level 9's big cells, a pose and a drawing a
        little off put a stroke 0.4 cell from where the cell's centre projects (a blocked arrow
        was tapped after a 3 px look there said "empty")."""
        return self.ink_at(cell, n, max(1, int(frac * self.cell_px(cell, n))))

    def empty_cells(self, cells, n) -> set:
        """Of these border cells, those the screen shows without ink, each looked at along its
        edge with both faces turned halfway toward the camera: there a stroke just inside one
        face and one just inside the other sit well apart (seen from the front of one face, the
        other face's strokes along the edge hug it, and a pose a few pixels off mixes them)."""
        by_edge = {}
        for x in cells:
            fi, r, c = x
            d = next((d for d, (dr, dc) in enumerate(STEPS) if not (0 <= r + dr < n and 0 <= c + dc < n)), None)
            if d is not None:
                by_edge.setdefault(tuple(sorted((fi, across_edge(x, d, n)[0]))), []).append(x)
        empty = set()
        for (a, b), xs in sorted(by_edge.items()):
            self.aim(self.normal(a) + self.normal(b), tilt=12, ok=0.93)
            empty |= {x for x in xs if not self.ink_near(x, n)}
        return empty

    def ghosts_of(self, twins, n) -> set:
        """Of each pair of edge twins (Level.edge_twins), the cell the screen shows empty."""
        empty = self.empty_cells({x for pair in twins for x in pair}, n)
        # both inked: two strokes side by side; neither: unsure
        return {(x if x in empty else y) for x, y in twins if (x in empty) != (y in empty)}

    def confirms(self, level, arrow, exits, gone, n) -> bool:
        """The screen agrees with the reading: ink on every cell of the arrow, none on its ways
        out (cells of tiles turned well toward the camera, in full sight; arrows tapped since are
        ignored)."""
        skip = gone | set(arrow.cells)
        return (all(self.ink_at(x, n) for x in arrow.cells if self.sees(x[0]))
                and not any(self.ink_near(x, n) for head, d in exits for x in level.ray(head, d)
                            if x not in gone and self.sees(x[0]))
                and all(self.clear_way(level, head, d, skip, n) for head, d in exits))

    def can_check(self, level, arrow, exits, gone, n):
        """The view shows what confirms needs for these ways out (every head's, see _can_check):
        True, False (the view doesn't show it) or None (ink past an edge: wait)."""
        got = [self._can_check(level, e, gone, n) for e in exits]
        return False if False in got else (None if None in got else True)

    def _can_check(self, level, exit_, gone, n):
        """The head's tile and the tiles of its way out turned well toward the camera, in full
        sight. A head on its tile's border pointing off it, or a stroke that goes on over the
        edge, its width misread on a slanted view (level 8: a tap hit an arrow whose real head
        was on the next face, and blocked)? Then the next tile must be in view too and show no
        ink just past the edge (a stroke going on has some there; another arrow's end across the
        edge leaves a gap, but is let wait too). Not a disagreement with the reading: a view that
        shows it is wanted (see face_front's show). Returns True, False (the view doesn't show
        it) or None (ink past the edge: wait)."""
        head, d = exit_
        ray = level.ray(head, d)
        if not self.sees(head[0]) or not all(self.sees(x[0]) for x in ray):
            return False
        if ray:
            return True
        across = across_edge(head, d, n)
        if across in gone:
            return True
        if self.facing(across[0]) < SHOW_VIEW or self.vis[across[0]] < SEE_ALL:
            return False
        _, u, v, _ = face_axes(head[0])
        edge = cell_point(head, n) + [-v, u, v, -u][d] / n
        inward = -self.normal(head[0]) * (self.solid.h / n)  # one cell into the next tile, square to the edge
        pts = edge[None] + np.arange(0.1, 0.5, 0.04)[:, None] * inward[None]
        h, w = self.img.shape[:2]
        inked = any(not (0 <= x < w and 0 <= y < h) or faces.ink_mask(self.img[y:y + 1, x:x + 1]).any()
                    for x, y in np.round(pose.project(self.params, pts)).astype(int))
        return None if inked else True  # None: in view, and something goes on past the edge

    def clear_way(self, level, head, d, skip, n) -> bool:
        """No ink anywhere on the line the head leaves by, up to the shape's edge: not only at
        the cell centres (level 8: on a grid read one size off, a blocking stroke passed between
        them and a blocked arrow was tapped). Ink in cells of `skip` (already gone) is ignored."""
        fi = head[0]
        _, u, v, _ = face_axes(fi)
        step = [-v, u, v, -u][d] * (2 / n)  # one cell along the way out
        ts = np.arange(0.7, len(level.ray(head, d)) + 0.4, 0.1)  # cells from the head's centre
        pts = cell_point(head, n)[None] + ts[:, None] * step[None]
        xy = np.round(pose.project(self.params, pts)).astype(int)
        h, w = self.img.shape[:2]
        r = int(0.12 * self.cell_px(head, n))  # a band, not a line: the pose may be a little off
        for p, (x, y) in zip(pts, xy):
            if model.SHAPE.locate(p, self.solid.tiles[fi][1], n) in skip:
                continue
            if not (0 <= x < w and 0 <= y < h) or faces.ink_mask(self.img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]).any():
                return False
        return True


def past_edge(level, exit_, n) -> int:
    """The tile a head's way runs off onto (the next tile over the edge it leaves by)."""
    head, d = exit_
    return across_edge((level.ray(head, d) or [head])[-1], d, n)[0]


def _screen_turn(t, g):
    """(deg about x, deg about y): the turn about an axis in the screen's plane (one drag) that
    takes the view direction t to g. The axis is square to t - g (both end the same distance
    along it) and to the view direction."""
    axis = np.array([-(t - g)[1], (t - g)[0], 0.0])
    if np.linalg.norm(axis) < 1e-9:
        return np.zeros(2)
    axis /= np.linalg.norm(axis)
    tp, gp = t - (t @ axis) * axis, g - (g @ axis) * axis
    return axis[:2] * np.degrees(np.arctan2(axis @ np.cross(tp, gp), tp @ gp))


def read_known(known, gone, n, ghosts=()):
    """Level from the faces read so far, without the arrows already taken out (a face not seen
    since still shows them), nor ghosts (cells the screen showed empty, see Level.edge_twins).
    Returns (level, problems, occupied): occupied maps every inked cell to its arrow's index,
    or -1 for ink that isn't part of a clean arrow (it blocks too)."""
    level = Level(n, {fi: faces.read_face(faces.align(faces.ink_mask(f), n), n) for fi, f in known.items()})
    for fi, g in level.readings.items():
        drop_cells(g, [x[1:] for x in ghosts if x[0] == fi], n)
    problems = level.build()
    level.arrows = [a for a in level.arrows if not any(x in gone for x in a.cells)]
    occupied = {(fi, r, c): -1 for fi, g in level.readings.items() for r, c in zip(*np.nonzero(g["occ"]))
                if (fi, r, c) not in gone}
    for i, a in enumerate(level.arrows):
        for x in a.cells:
            occupied[x] = i
    return level, problems, occupied


STROKE_PER_CELL = 0.40  # a stroke is this wide for a cell (measured on levels 4 and 5)


def grid_n(known, sure: bool = False):
    """Cells per face side. Each face with ink votes for its likeliest size whose stroke width
    fits a cell (with few arrows left a coarse grid also lines up with the ink, but its strokes
    are far too thin for its cells). None until 3 faces agree (level 8: two faces' reading
    together picked 19 for 20, and a tap went wrong) unless sure (every face read): then
    the most votes, else the fewest reading problems."""
    masks = [m for m in (faces.ink_mask(f) for f in known.values()) if m.sum() > 2000]
    votes = Counter()
    for m in masks:
        for n in faces.grid_sizes([m])[:3]:
            if abs(faces.read_face(faces.align(m, n), n)["stroke"] / (faces.SIZE / n) - STROKE_PER_CELL) < 0.06:
                votes[n] += 1
                break
    top = votes.most_common(2)
    if top and top[0][1] >= 3 and (len(top) < 2 or top[0][1] >= 2 * top[1][1]):
        return top[0][0]
    if not sure:
        return None
    if top and (len(top) < 2 or top[0][1] > top[1][1]):
        return top[0][0]
    masks = masks or [faces.ink_mask(f) for f in known.values()]  # faces cleared of ink tell nothing

    def width(n):
        return np.median([faces.read_face(faces.align(m, n), n)["stroke"] for m in masks]) / (faces.SIZE / n)
    cands = faces.grid_sizes(masks)[:12]
    # with little ink left the right size can rank low (level 6, 14 arrows: 17 not in the top 6)
    fits = [n for n in cands if abs(width(n) - STROKE_PER_CELL) < 0.06][:3] or cands[:1]
    return min(fits, key=lambda n: len(read_known(known, set(), n)[1]))

def _save_survey(flats, **state) -> None:
    """Keep the flattened faces of a reading that didn't add up, to improve the reader."""
    import pickle
    out = Path(__file__).parent / "misses"
    out.mkdir(exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    (out / f"survey_{stamp}.pkl").write_bytes(pickle.dumps(flats))
    if state:  # what else the reading depended on (cells tapped away, cells shown empty, grid)
        (out / f"survey_{stamp}_state.pkl").write_bytes(pickle.dumps(state))
    shape = next(iter(flats.values())).shape if flats else (faces.SIZE, faces.SIZE, 3)
    keys = sorted(flats) if len(flats) > 6 else range(6)  # a cube's 6 faces in place; else the tiles read
    tiles = [flats[fi] if fi in flats else np.full(shape, 255, np.uint8) for fi in keys]
    tiles += [np.full(shape, 255, np.uint8)] * (-len(tiles) % 3)
    cv2.imwrite(str(out / f"survey_{stamp}.png"), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


NEXT_BUTTON = (332, 1394)  # green NEXT on the "Completed!" screen (the orange x2 next to it plays an ad)


PLAY_BUTTON = (540, 1280)  # green PLAY on the home screen


def _green(px) -> bool:
    b, g, r = px.astype(int)
    return g > 120 and g > r + 60 and g > b + 60


def _play_shown(img) -> bool:
    """The home screen's big PLAY button: green, red (hard levels) or purple (very hard)."""
    hsv = cv2.cvtColor(img[1240:1241, [330, 750]], cv2.COLOR_BGR2HSV)[0]
    return bool(((hsv[:, 1] > 120) & (hsv[:, 2] > 150)).all() and abs(int(hsv[0, 0]) - int(hsv[1, 0])) < 10)


def _next_shown(img) -> bool:
    return _green(img[NEXT_BUTTON[1], NEXT_BUTTON[0]])


def next_level(controller, vm_index) -> bool:
    """On the "Completed!" screen, tap NEXT and wait for the new level's counter."""
    for _ in range(20):  # the screen fades in
        shot = controller.take_screenshot_image(vm_index, refresh_display=False)
        if _next_shown(cv2.cvtColor(np.array(shot.convert("RGB")), cv2.COLOR_RGB2BGR)):
            break
        time.sleep(0.5)
    else:
        print("Error: no NEXT button on screen.")
        return False
    controller.tap(vm_index, *NEXT_BUTTON)
    # NEXT leads to the home screen's level path (tap PLAY there), sometimes after an ad: wait
    # it out, up to 2 minutes; if an ad still holds the screen after 40 s, try Back every 15 s
    t0, last_back = time.time(), 0.0
    while time.time() - t0 < 120:
        time.sleep(1.0)
        img = screenshot(controller, vm_index)
        if _play_shown(img):
            controller.tap(vm_index, *PLAY_BUTTON)
        elif arrows_left(img) > 0:
            return True
        elif time.time() - t0 > 40 and time.time() - last_back > 15:
            controller.execute_adb_command(vm_index, "input keyevent KEYCODE_BACK")
            last_back = time.time()
    print("Error: the next level didn't start (an ad or a new screen?).")
    return False


def main(vm_index: int = 0, levels: int = 1, trace: bool = False) -> int:
    """Clear the open level; with levels > 1 go on to the next ones (0: until something stops it)."""
    controller = BlueStacksController()
    if not controller.connect_adb(vm_index):
        print(f"Error: cannot connect to BlueStacks instance {vm_index} over ADB.")
        return 1
    played = 0
    img = screenshot(controller, vm_index)
    if _next_shown(img):  # started on a "Completed!" screen
        if not next_level(controller, vm_index):
            return 1
    elif _play_shown(img):  # started on the home screen
        controller.tap(vm_index, *PLAY_BUTTON)
        time.sleep(2.0)
    while True:
        if play_level(controller, vm_index, trace):
            return 1
        played += 1
        if levels and played >= levels:
            return 0
        if not next_level(controller, vm_index):
            return 1


def play_level(controller, vm_index, trace: bool = False) -> int:
    """Clear the level on screen; prints where the time went (trace: also keeps a log and a
    picture of every step in traces/<time>/)."""
    TRACE.start(Path(__file__).parent / "traces" / time.strftime('%Y%m%d_%H%M%S') if trace else None)
    try:
        return _play_level(controller, vm_index)
    finally:
        print(TRACE.summary(), flush=True)
        if TRACE.folder:
            print(f"trace: {TRACE.folder}")


DRY = None  # a folder: a test run that taps nothing, and draws each tap it would make there


def _show_tap(cube, level, arrow, exits, cell, n, path) -> None:
    """Draw an arrow as read (green, heads as dots), its ways out (red) and the tap (blue ring)."""
    out = cube.img.copy()
    pts = np.array([cube.screen_point(x, n) for x in arrow.cells], np.int32)
    cv2.polylines(out, [pts], False, (0, 200, 0), 5)
    for head, d in exits:
        cv2.circle(out, cube.screen_point(head, n), 12, (0, 200, 0), -1)
        way = [cube.screen_point(x, n) for x in level.ray(head, d)]
        for x, y in way:
            cv2.circle(out, (x, y), 6, (0, 0, 255), -1)
    cv2.circle(out, cube.screen_point(cell, n), 22, (255, 0, 0), 4)
    cv2.imwrite(str(path), out)


def _look_at(cube, unseen, looked) -> bool:
    """Turn to read the nearest tile not read yet. False when every one of them was turned to
    three times already and still not read (never spin on views that don't show it)."""
    left = [fi for fi in unseen if looked[fi] < 3]
    if not left:
        print(f"Error: tiles {sorted(unseen)} can't be brought into full view to read.")
        return False
    fi = max(left, key=cube.facing)
    looked[fi] += 1
    print(f"  turning to read tile {fi}", flush=True)
    cube.face_front(fi)
    return True


def _angle(A, B) -> float:
    """Degrees between two rotations."""
    return float(np.degrees(np.arccos(np.clip((np.trace(A @ B.T) - 1) / 2, -1, 1))))


def _grid_text(cells, n) -> str:
    return "/".join("".join("#" if (r, c) in cells else "." for c in range(n)) for r in range(n))


def _cells_read(flat, n) -> frozenset:
    """The inked cells (row, col) of a tile's flattened picture."""
    occ = faces.read_face(faces.align(faces.ink_mask(flat), n), n)["occ"]
    return frozenset(zip(*map(lambda a: a.tolist(), np.nonzero(occ))))


def _agreed(reads, fi, gone):
    """(flat, sure) of a tile from its readings in several views [(cells, flat, facing, view)].
    Readings agree when they share most cells (a cell more or less at a border is how exactly
    a view was flattened; a whole reading a cell off shares few: the strokes are a cell wide).
    The largest group of agreeing views wins, its straightest view's picture is used; sure once
    two views agree and no other group is as large. Cells tapped out since don't count."""
    out = {(r, c) for f, r, c in gone if f == fi}
    keys = [frozenset(cells) - out for cells, _, _, _ in reads]

    def same(a, b):
        return len(a | b) == 0 or len(a & b) >= AGREE * len(a | b)
    groups = [[j for j in range(len(keys)) if same(keys[i], keys[j])] for i in range(len(keys))]
    top = max(groups, key=lambda g: (len(g), max(reads[j][2] for j in g)))
    rivals = [g for g in groups if not set(g) & set(top)]
    flat = max((reads[j] for j in top), key=lambda r: r[2])[1]
    return flat, len(top) >= 2 and all(len(g) < len(top) for g in rivals)


def _play_level(controller, vm_index) -> int:
    left = arrows_left(screenshot(controller, vm_index))
    if left < 0:
        print("Error: no Cube Away level on screen (can't read the arrows-left counter).")
        return 1
    print(f"{left} arrows to clear")
    t0 = time.time()
    number = level_number(screenshot(controller, vm_index))
    solid = level_shape(number)
    model.set_shape(solid)
    if len(solid.voxels) > 1:
        print(f"level {number}: a shape of {len(solid.voxels)} blocks, {len(solid.tiles)} tiles", flush=True)
    cube = Cube(controller, vm_index, solid)
    cube.careful = False
    tiles = [t for t in range(len(solid.tiles)) if t not in solid.blank_tiles]  # the ones to read
    looked = Counter()  # turns made to read each tile
    # cells per tile side: known for block shapes (shapes.json); else read off the faces (with few
    # arrows left a coarse grid lines up too: level 9 resumed with 5 left read 4x4, and a tap missed)
    known, seen, gone, n = {}, {}, set(), solid.n
    best = {}  # how straight on each tile's reading was seen (facing)
    # block shapes: each tile's reading from every view it was read in. A face-on view can put a
    # tile's cells a whole cell off (level 9's inner corner; the strokes still sit on cell lines,
    # so nothing looks wrong): an arrow is tapped only where two views agree (see _agreed)
    views_of = {}
    blank = {t: np.full((faces.SIZE + 2 * faces.MARGIN,) * 2 + (3,), pose.BACKGROUND, np.uint8)
             for t in solid.blank_tiles}  # sides with no arrows: read as empty, never turned to
    ghosts, checked, checked_cells, stale = set(), set(), set(), {}
    edge_wait = set()  # heads of arrows that may go on over an edge (see Cube.can_check)  # cells the screen showed empty; what was looked at
    step, idle, still, moves = 0, 0, 0, -1
    while True:
        # a round that neither turned nor tapped changes nothing: never spin on one view
        now_moves = TRACE.count["drag"] + TRACE.count["tap"]
        still = still + 1 if now_moves == moves else 0
        moves = now_moves
        if still > 3:
            print("Error: stuck on one view (nothing to turn to or tap).")
            _save_survey({**stale, **known}, gone=gone, ghosts=ghosts, n=n)
            return 1
        # read every face that is turned well toward the camera now
        step += 1
        with TRACE("flatten"):
            for fi in tiles:
                if cube.poly and n and cube.readable(fi):
                    f = cube.flat(fi)
                    if abs(faces.turn(faces.ink_mask(f))) > TURN_MAX:
                        print(f"  tile {fi} flattens turned here: pose off, not read", flush=True)
                        continue
                    view = cube.params.tobytes()  # a view counts once (a fresh screenshot after taps replaces it)
                    views_of[fi] = [v for v in views_of.get(fi, []) if v[3] != view] + [(_cells_read(f, n), f, cube.facing(fi), view)]
                    known[fi], seen[fi] = _agreed(views_of[fi], fi, gone)[0], step
                # the straightest view's reading wins (a slanted one reads a little off at the
                # borders, and arrows then break into pieces there; level 9)
                elif cube.readable(fi) and cube.facing(fi) >= best.get(fi, 0) - 0.03:
                    known[fi], seen[fi], best[fi] = cube.flat(fi), step, cube.facing(fi)
        if not known:
            cube.face_front(max(tiles, key=cube.facing))  # the nearest face
            continue
        if n is None:  # fixed for the level once found (what was taken out is kept as cells)
            unseen = [fi for fi in tiles if fi not in known]
            with TRACE("grid size"):
                n = grid_n(known, sure=not unseen)
            if n is None:  # the faces read so far don't agree enough: read another
                if not _look_at(cube, unseen, looked):
                    return 1
                continue
            print(f"grid {n}x{n}", flush=True)
        with TRACE("read faces"):
            level, problems, occupied = read_known({**blank, **known}, gone, n, ghosts)
        if DRY is not None:  # what was read, for a look afterwards
            import pickle
            pickle.dump({"views_of": views_of, "known": known, "gone": gone, "ghosts": ghosts, "n": n},
                        open(Path(DRY) / "reading.pkl", "wb"))
        # an arrow is safe to tap when the whole of it is read, one end is clearly a head and
        # the head's way off the face is clear (taking one out never blocks another)
        safe = [i for i, a in enumerate(level.arrows)
                if a.heads and not a.partial and not a.unclear and level.exits(a, occupied, i)]
        unsure = Counter()  # tiles whose readings don't agree yet, with the safe arrows they hold up
        if cube.poly:
            doubtful_tiles = {fi for fi in views_of if not _agreed(views_of[fi], fi, gone)[1]}
            for i in safe:
                a = level.arrows[i]
                on = {x[0] for x in a.cells} | {x[0] for h, d in level.exits(a, occupied, i) for x in level.ray(h, d)}
                unsure.update(on & doubtful_tiles)
            safe = [i for i in safe if not ({x[0] for x in level.arrows[i].cells}
                                             | {x[0] for h, d in level.exits(level.arrows[i], occupied, i) for x in level.ray(h, d)}) & doubtful_tiles]
        # tapped only where the head's face is turned toward the camera, so the screen can
        # confirm the way out before the tap
        checks = {i: cube.can_check(level, level.arrows[i], level.exits(level.arrows[i], occupied, i), gone, n) for i in safe}
        for i in safe:  # something goes on past the edge: wait for that arrow until the faces are read again
            if checks[i] is None and level.arrows[i].heads[0][0] not in edge_wait:
                edge_wait.add(level.arrows[i].heads[0][0])
                print(f"  waiting on {level.arrows[i].cells[0]}..{level.arrows[i].cells[-1]}: ink past the edge its head points at", flush=True)
        safe = [i for i in safe if level.arrows[i].heads[0][0] not in edge_wait]
        in_view = [i for i in safe if checks[i] is True]
        if in_view:
            # An arrow is gone the moment it's tapped (it flies off along its clear way, over
            # no other arrow), so tap every safe one in view, then those that this frees, and
            # so on, in one quick run; check the counter once at the end.
            tapped, doubted, done = 0, set(), set()
            while in_view:
                for i in in_view:
                    a = level.arrows[i]
                    exits = level.exits(a, occupied, i)
                    if not cube.confirms(level, a, exits, gone, n):  # the screen disagrees: read again
                        print(f"  not tapping {a.cells[0]}..{a.cells[-1]} head {exits[0][0]}: the screen disagrees", flush=True)
                        doubted.update(x[0] for x in a.cells)
                        continue
                    head = exits[0][0]
                    # on a tile in full sight (a hidden cell's spot on screen shows a block in front)
                    # away from other arrows' strokes: a tap a little off then still lands on this
                    # arrow (level 9: a head tap hit the stroke just past it, a blocked arrow)
                    def crowd(x):
                        return sum(occupied.get((x[0], x[1] + dr, x[2] + dc), i) != i for dr, dc in STEPS)
                    cell = max(a.cells, key=lambda x: (cube.sees(x[0]), -crowd(x), x == head, cube.facing(x[0])))
                    ways = " ".join(f"{h}->{'urdl'[d]}" for h, d in exits)
                    if DRY is not None:  # a test run: draw the tap instead (the arrow counts as gone)
                        shown = Path(DRY) / f"tap{left - tapped:03d}.png"
                        _show_tap(cube, level, a, exits, cell, n, shown)
                        print(f"  would tap {a.cells[0]}..{a.cells[-1]} heads {ways}: {shown.name}", flush=True)
                    else:
                        if TRACE.folder:  # what was tapped and why, for review
                            _show_tap(cube, level, a, exits, cell, n, TRACE.folder / f"tap{left - tapped:03d}.png")
                        with TRACE("tap"):
                            controller.tap(vm_index, *cube.screen_point(cell, n))
                        print(f"  tap {a.cells[0]}..{a.cells[-1]} heads {ways}", flush=True)
                    gone.update(a.cells)
                    for x in a.cells:
                        occupied.pop(x, None)
                    tapped += 1
                    with TRACE("tap gap"):
                        time.sleep(0.08)
                done |= set(in_view)
                in_view = [i for i, a in enumerate(level.arrows)
                           if i not in done and a.cells[0] not in gone and a.heads and not a.partial
                           and not a.unclear and level.exits(a, occupied, i)
                           and cube.can_check(level, a, level.exits(a, occupied, i), gone, n) is True]
            for fi in doubted:  # read those faces afresh (the old reading kept for a survey)
                stale[fi] = known.pop(fi, stale.get(fi))
                best.pop(fi, None)
                views_of.pop(fi, None)
            if doubted:
                print(f"  screen disagrees with the reading on faces {sorted(doubted)}; reading again", flush=True)
            if not tapped:
                idle += 1
                if idle > 6:
                    print("Error: the screen keeps disagreeing with the reading.")
                    _save_survey({**stale, **known}, gone=gone, ghosts=ghosts, n=n)
                    return 1
                cube.turn(0, (15, -15)[idle % 2])  # a slightly different view
                continue
            idle = 0
            if DRY is not None:  # nothing really left the screen
                left -= tapped
                print(f"{left} left ({time.time() - t0:.0f} s, test run)", flush=True)
                if left <= 0:
                    break
                continue
            with TRACE("wait counter"):
                time.sleep(0.6)
            cube.img = screenshot(controller, vm_index)
            TRACE.shot(cube.img, f"tapped {tapped}")
            with TRACE("counter ocr"):
                now = arrows_left(cube.img)
            if now == -1:
                break
            if now != left - tapped:
                print(f"Error: tapped {tapped} arrows but the counter went {left} -> {now}; stopping.")
                _save_survey({**stale, **known}, gone=gone, ghosts=ghosts, n=n)
                return 1
            left = now
            edge_wait.clear()  # what was past those edges may be gone now
            best.clear()  # the next look at a tile replaces its reading, however straight (an arrow
            # read only in part leaves the rest behind as ink: level 9 stalled on such leftovers)
            print(f"{left} left ({time.time() - t0:.0f} s)", flush=True)
            continue
        # Where to turn. What was read stays known (only our own taps change the cube, and we
        # know what they took out), so a face is looked at again only to tap there or to
        # re-read a doubtful spot.
        if safe:  # show the face holding the most safe arrows; a near face is worth a couple more
            votes = Counter(level.arrows[i].heads[0][0][0] for i in safe)
            fi = max(votes, key=lambda fi: votes[fi] + 2 * cube.facing(fi))
            # heads leaving over an edge at once: the next face in view too, to check there
            exits = [e for i in safe for e in level.exits(level.arrows[i], occupied, i)]
            show = [past_edge(level, e, n) for e in exits if e[0][0] == fi and not level.ray(*e)]
            cube.face_front(fi, show=show)
            continue
        unseen = [fi for fi in tiles if fi not in known]
        if unseen:  # the nearest face not read yet
            if not _look_at(cube, unseen, looked):
                _save_survey({**stale, **known}, gone=gone, ghosts=ghosts, n=n)
                return 1
            continue
        # every face read and nothing safe: some reading is off. First, strokes read on both
        # sides of an edge: look at that edge to see which side they are on
        twins = [(x, y) for x, y in level.edge_twins() if (x, y) not in checked]
        if twins:
            checked.update(twins)
            found = cube.ghosts_of(twins, n)
            ghosts |= found
            print(f"  {len(twins)} cells read on both sides of an edge; the screen shows {len(found)} of them empty", flush=True)
            continue
        # and bits of strokes at a border that don't make an arrow (what's left of the next
        # face's strokes along the edge): look along the edge whether they are there
        border = {0, n - 1}
        bits = {x for a in level.arrows if not a.heads or a.unclear
                for x in a.cells if (x[1] in border or x[2] in border)}
        bits |= {x for x, i in occupied.items() if i == -1 and (x[1] in border or x[2] in border)}
        bits -= checked_cells
        if bits:
            checked_cells |= bits
            found = cube.empty_cells(bits, n)
            ghosts |= found
            print(f"  {len(bits)} doubtful border cells; the screen shows {len(found)} of them empty", flush=True)
            if found:
                continue
        # then look again where it doesn't add up, first where a doubtful reading holds up the
        # most arrows (the graph of which arrow waits for which: follow each clean arrow's
        # blockers down to the ones that aren't read clean)
        idle += 1
        doubtful = {i for i, a in enumerate(level.arrows) if a.partial or a.unclear or not a.heads}
        holds = Counter()
        for i, a in enumerate(level.arrows):
            if i in doubtful:
                continue
            for b in level.blockers(a, occupied, i):
                if b == -1:  # stray ink on the head's way: re-read that face
                    holds[a.heads[0][0][0]] += 1
                elif b in doubtful:
                    holds.update({x[0] for x in level.arrows[b].cells})
        doubt = Counter(x[0] for x in level.bad)
        doubt.update(x[0] for i in doubtful for x in level.arrows[i].cells)
        doubt.update(x[0] for x in edge_wait)
        doubt.update(unsure)  # a second view of a tile read from one only, or a third where two disagree
        holds.update(unsure)
        if holds:
            print(f"  waiting on doubtful readings on faces {dict(holds)}", flush=True)
        if idle > (10 if cube.poly else 6) or not doubt:  # (a block shape's tiles need two views each)
            print(f"Error: no arrow is safe to tap as read ({len(level.arrows)} arrows read, {left} left).")
            for p in problems[:10]:
                print("  ", p)
            _save_survey({**stale, **known}, gone=gone, ghosts=ghosts, n=n)
            return 1
        fi = max(doubt, key=lambda f: (holds[f], -seen[f]))  # holding up most, then read longest ago
        print(f"  looking again at face {fi}" + (f" (read in {len(views_of[fi])} views: "
              + ", ".join(_grid_text(v[0], n) for v in views_of[fi]) + ")" if fi in views_of else ""), flush=True)
        cube.face_front(fi, tilt=(12, 22, 6)[idle % 3], fresh=True)  # each look from another side
    print(f"Level cleared in {time.time() - t0:.0f} s.")
    return 0

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Clear Cube Away levels.")
    ap.add_argument("vm_index", nargs="?", type=int, default=0)
    ap.add_argument("--levels", type=int, default=1,
                    help="levels to play, tapping NEXT between them (0 = keep going)")
    ap.add_argument("--trace", action="store_true",
                    help="keep a timed log and a picture of every step in game_solutions/cube_away/traces/")
    args = ap.parse_args()
    sys.exit(main(args.vm_index, args.levels, args.trace))
