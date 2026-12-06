"""Scale-tolerant template matching that honours a template's transparent background."""
from typing import List, Optional, Sequence, Tuple, Dict, Any

import cv2
import numpy as np



def load_template(path: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return (bgr, mask). mask is None when the image has no transparent pixels."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), None
    if img.shape[2] == 4:
        alpha = img[:, :, 3]
        bgr = np.ascontiguousarray(img[:, :, :3])
        if alpha.min() >= 250:
            return bgr, None
        return bgr, np.where(alpha > 127, 255, 0).astype(np.uint8)
    return img, None


def _scales(scale_min: float, scale_max: float, step: float) -> List[float]:
    scale_min, scale_max = max(0.05, min(scale_min, scale_max)), max(scale_min, scale_max)
    n = max(1, int(np.ceil(np.log(scale_max / scale_min) / np.log(1 + step))) + 1)
    scales = set(np.round(np.geomspace(scale_min, scale_max, n), 4).tolist())
    if scale_min <= 1.0 <= scale_max:
        scales.add(1.0)
    return sorted(scales)


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter or 1)


def _scan(screen, tpl, mask, scales, threshold, max_results):
    sh, sw = screen.shape[:2]
    out: List[Dict[str, Any]] = []
    for s in scales:
        w, h = int(round(tpl.shape[1] * s)), int(round(tpl.shape[0] * s))
        if w < 4 or h < 4 or w > sw or h > sh:
            continue
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        t = tpl if s == 1.0 else cv2.resize(tpl, (w, h), interpolation=interp)
        m = None if mask is None else (mask if s == 1.0 else cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST))
        if m is not None and cv2.countNonZero(m) < 8:
            continue
        res = cv2.matchTemplate(screen, t, cv2.TM_CCOEFF_NORMED, mask=m)
        # Masked correlation is undefined (inf/nan) on flat patches; treat those as no match.
        res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
        res[res > 1.0001] = 0.0
        for _ in range(max_results):
            _, score, _, (x, y) = cv2.minMaxLoc(res)
            if score < threshold:
                break
            out.append({"x": x, "y": y, "w": w, "h": h, "score": float(score), "scale": round(s, 4)})
            res[max(0, y - h // 2):y + h // 2 + 1, max(0, x - w // 2):x + w // 2 + 1] = 0.0
    return out


def _nms(cands: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for c in sorted(cands, key=lambda c: c["score"], reverse=True):
        box = (c["x"], c["y"], c["w"], c["h"])
        if all(_iou(box, (k["x"], k["y"], k["w"], k["h"])) < 0.3 for k in kept):
            kept.append(c)
            if len(kept) >= limit:
                break
    return kept


def find_all(
    screen_bgr: np.ndarray,
    template_path: str,
    threshold: float = 0.8,
    scale_min: float = 0.5,
    scale_max: float = 2.0,
    scale_step: float = 0.06,
    region: Optional[Sequence[int]] = None,
    max_results: int = 30,
) -> List[Dict[str, Any]]:
    """
    Find every occurrence of the template at any scale in [scale_min, scale_max].

    Returns matches sorted best first: {x, y, w, h, cx, cy, score, scale} in screen pixels.
    region: optional (x, y, w, h) of the screen to search.
    """
    tpl, mask = load_template(template_path)
    ox, oy = 0, 0
    if region:
        ox, oy, rw, rh = [int(v) for v in region]
        screen_bgr = screen_bgr[oy:oy + rh, ox:ox + rw]

    # Coarse pass on a downscaled screen, then refine each hit at full resolution.
    f = int(np.clip(min(tpl.shape[:2]) * scale_min / 12, 1, 4))
    scales = _scales(scale_min, scale_max, scale_step)
    # Grayscale keeps the coarse pass ~3x cheaper; colour is checked in the refine pass.
    small = cv2.cvtColor(cv2.resize(screen_bgr, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    coarse = _scan(small, cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY), mask, [s / f for s in scales], threshold - 0.15, max(5, max_results * 2))
    candidates = []
    sh, sw = screen_bgr.shape[:2]
    for c in _nms(coarse, max_results * 3):
        s = c["scale"] * f
        pad_x, pad_y = c["w"] * f // 2 + 2 * f, c["h"] * f // 2 + 2 * f
        x0, y0 = max(0, c["x"] * f - pad_x), max(0, c["y"] * f - pad_y)
        x1, y1 = min(sw, (c["x"] + c["w"]) * f + pad_x), min(sh, (c["y"] + c["h"]) * f + pad_y)
        near = [v for v in scales if s / (1 + scale_step) ** 2 <= v <= s * (1 + scale_step) ** 2] or [s]
        for r in _scan(screen_bgr[y0:y1, x0:x1], tpl, mask, near, threshold, 1):
            r["x"] += x0
            r["y"] += y0
            candidates.append(r)

    kept = _nms(candidates, max_results)
    for k in kept:
        k["x"] += ox
        k["y"] += oy
        k["cx"] = k["x"] + k["w"] // 2
        k["cy"] = k["y"] + k["h"] // 2
    return kept


def find_best(screen_bgr: np.ndarray, template_path: str, threshold: float = 0.8, **kw) -> Optional[Dict[str, Any]]:
    found = find_all(screen_bgr, template_path, threshold, max_results=1, **kw)
    return found[0] if found else None


def bot_matcher(screenshot, template_path: str, threshold: float):
    """Adapter with the Bot(matcher=...) signature: PIL screenshot -> (x, y, w, h) or None."""
    bgr = cv2.cvtColor(np.array(screenshot.convert("RGB")), cv2.COLOR_RGB2BGR)
    m = find_best(bgr, template_path, threshold)
    return (m["x"], m["y"], m["w"], m["h"]) if m else None
