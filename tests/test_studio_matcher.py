"""Offline check: transparent template is found at other scales on a different background."""
import os, sys, tempfile, time
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from studio.matcher import find_all


def make_coin(size=60):
    img = np.zeros((size, size, 4), np.uint8)
    c = size // 2
    cv2.circle(img, (c, c), c - 2, (0, 200, 255, 255), -1)
    cv2.circle(img, (c, c), c // 2, (0, 120, 200, 255), 3)
    cv2.putText(img, "$", (c - 10, c + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 60, 120, 255), 2)
    return img


def paste(screen, sprite, x, y):
    h, w = sprite.shape[:2]
    a = sprite[:, :, 3:4] / 255.0
    roi = screen[y:y + h, x:x + w]
    roi[:] = (sprite[:, :, :3] * a + roi * (1 - a)).astype(np.uint8)


def test_finds_scaled_coins_on_noisy_background():
    rng = np.random.default_rng(0)
    screen = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    screen = cv2.GaussianBlur(screen, (15, 15), 0)
    cv2.rectangle(screen, (0, 0), (600, 400), (90, 40, 40), -1)  # flat area
    coin = make_coin()
    spots = [(100, 100, 1.0), (900, 500, 0.6), (1500, 700, 1.7)]
    for x, y, s in spots:
        paste(screen, cv2.resize(coin, None, fx=s, fy=s), x, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "coin.png")
        cv2.imwrite(path, coin)
        t = time.time()
        found = find_all(screen, path, threshold=0.8)
        elapsed = time.time() - t
    centers = [(f["cx"], f["cy"]) for f in found]
    for x, y, s in spots:
        exp = (x + int(30 * s), y + int(30 * s))
        assert any(abs(cx - exp[0]) <= 4 and abs(cy - exp[1]) <= 4 for cx, cy in centers), (exp, found)
    assert len(found) == 3, found
    print(f"ok: {len(found)} matches in {elapsed:.2f}s", [(f['cx'], f['cy'], round(f['score'], 3), f['scale']) for f in found])


if __name__ == "__main__":
    test_finds_scaled_coins_on_noisy_background()
