"""Object selection helpers for the capture tool: GrabCut (quick), Segment Anything (precise), magic wand."""
import os
from typing import List, Optional, Sequence

import cv2
import numpy as np

SAM_MODEL = os.environ.get("STUDIO_SAM_MODEL", "sam2.1_b.pt")
_sam = None


def grabcut(img_bgr: np.ndarray, rect: Optional[Sequence[int]], points: List[dict], iterations: int = 5) -> np.ndarray:
    """rect = (x, y, w, h) around the object; points = [{x, y, label}] with label 1 = object, 0 = background."""
    h, w = img_bgr.shape[:2]
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    if rect:
        x, y, rw, rh = [int(v) for v in rect]
        mask[max(0, y):y + rh, max(0, x):x + rw] = cv2.GC_PR_FGD
    elif points:
        # No rectangle: treat a generous area around the clicked object points as "maybe object".
        fg = [p for p in points if p.get("label", 1)] or points
        xs, ys = [p["x"] for p in fg], [p["y"] for p in fg]
        r = max(20, int(0.08 * max(h, w)))
        mask[max(0, min(ys) - r):max(ys) + r, max(0, min(xs) - r):max(xs) + r] = cv2.GC_PR_FGD
    else:
        raise ValueError("Draw a box or click the object first")
    rad = max(2, min(h, w) // 200)
    for p in points:
        cv2.circle(mask, (int(p["x"]), int(p["y"])), rad, cv2.GC_FGD if p.get("label", 1) else cv2.GC_BGD, -1)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, mask, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def sam_available() -> bool:
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


def sam(img_bgr: np.ndarray, rect: Optional[Sequence[int]], points: List[dict]) -> np.ndarray:
    """Segment Anything via ultralytics (pip install ultralytics). Model downloads on first use."""
    global _sam
    if _sam is None:
        from ultralytics import SAM
        _sam = SAM(SAM_MODEL)
    kw = {}
    if rect:
        x, y, w, h = [int(v) for v in rect]
        kw["bboxes"] = [x, y, x + w, y + h]
    if points:
        # Nested lists = all points describe one object.
        kw["points"] = [[[int(p["x"]), int(p["y"])] for p in points]]
        kw["labels"] = [[int(p.get("label", 1)) for p in points]]
    if not kw:
        raise ValueError("Draw a box or click the object first")
    res = _sam(img_bgr, verbose=False, **kw)[0]
    if res.masks is None:
        return np.zeros(img_bgr.shape[:2], np.uint8)
    m = res.masks.data.cpu().numpy().any(axis=0)
    if m.shape != img_bgr.shape[:2]:
        m = cv2.resize(m.astype(np.uint8), (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.where(m, 255, 0).astype(np.uint8)


def magic_wand(img_bgr: np.ndarray, x: int, y: int, tolerance: int = 24, contiguous: bool = True) -> np.ndarray:
    """Select pixels with a colour close to the clicked pixel."""
    h, w = img_bgr.shape[:2]
    if not contiguous:
        diff = np.abs(img_bgr.astype(np.int16) - img_bgr[y, x].astype(np.int16)).max(axis=2)
        return np.where(diff <= tolerance, 255, 0).astype(np.uint8)
    ff = np.zeros((h + 2, w + 2), np.uint8)
    t = (tolerance,) * 3
    cv2.floodFill(img_bgr.copy(), ff, (int(x), int(y)), 0, t, t, 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
    return ff[1:-1, 1:-1]


def cut_out(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Crop to the selection's bounding box and return BGRA with everything outside it transparent."""
    ys, xs = np.nonzero(mask > 127)
    if len(xs) == 0:
        raise ValueError("Selection is empty")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    out = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2BGRA)
    out[:, :, 3] = np.where(mask[y0:y1, x0:x1] > 127, 255, 0)
    return out
