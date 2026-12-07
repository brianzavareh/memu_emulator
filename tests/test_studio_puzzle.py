"""Offline check: read a rendered sudoku (OCR) and a coloured Crowns-style board, then solve and play."""
import os, shutil, sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from studio import puzzle

PUZZLE = [
    "53..7....", "6..195...", ".98....6.", "8...6...3", "4..8.3..1",
    "7...2...6", ".6....28.", "...419..5", "....8..79",
]


def render_sudoku(x0=60, y0=300, cell=80):
    img = Image.new("RGB", (900, 1400), (250, 250, 245))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 48)
    except OSError:
        font = ImageFont.load_default(48)
    for i in range(10):
        w = 4 if i % 3 == 0 else 1
        d.line([(x0 + i * cell, y0), (x0 + i * cell, y0 + 9 * cell)], fill=(30, 30, 30), width=w)
        d.line([(x0, y0 + i * cell), (x0 + 9 * cell, y0 + i * cell)], fill=(30, 30, 30), width=w)
    for r, row in enumerate(PUZZLE):
        for c, ch in enumerate(row):
            if ch != ".":
                d.text((x0 + c * cell + cell / 2, y0 + r * cell + cell / 2), ch, fill=(20, 20, 60), font=font, anchor="mm")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), [x0, y0, 9 * cell, 9 * cell]


def test_sudoku_read_solve_play():
    if not shutil.which("tesseract") and not os.environ.get("TESSERACT_CMD"):
        print("skip: tesseract not installed"); return
    img, rect = render_sudoku()
    cfg = {**puzzle.DEFAULT_CONFIG, "board": rect, "screen": [900, 1400],
           "buttons": {str(i): [100 * i, 1300] for i in range(1, 10)}}
    board = puzzle.read_board(img, cfg)
    expected = [[int(ch) if ch != "." else None for ch in row] for row in PUZZLE]
    assert board["digits"] == expected, board["digits"]
    moves = puzzle.solve(board, cfg, ".")
    assert len(moves) == sum(row.count(".") for row in PUZZLE)
    taps = []

    class Ctl:
        def tap(self, vm, x, y): taps.append((x, y))
    puzzle.play(Ctl(), 0, (900, 1400), moves[:2], cfg, lambda s: None, lambda: 0)
    first = moves[0]
    r, c = first["cell"]
    assert taps[0] == (60 + c * 80 + 40, 300 + r * 80 + 40) and taps[1] == (100 * first["value"], 1300), taps
    print("ok sudoku", len(moves), "moves")


def test_colour_regions_and_crowns():
    regions = [[0, 0, 0, 0], [1, 1, 2, 2], [1, 3, 3, 2], [1, 3, 3, 2]]
    colors = [(200, 120, 90), (90, 200, 120), (120, 90, 200), (220, 220, 100)]
    img = np.full((600, 600, 3), 255, np.uint8)
    for r in range(4):
        for c in range(4):
            cv2.rectangle(img, (100 + c * 100, 100 + r * 100), (200 + c * 100, 200 + r * 100), colors[regions[r][c]], -1)
            cv2.rectangle(img, (100 + c * 100, 100 + r * 100), (200 + c * 100, 200 + r * 100), (0, 0, 0), 2)
    cfg = {**puzzle.DEFAULT_CONFIG, "board": [100, 100, 400, 400], "rows": 4, "cols": 4,
           "read_digits": False, "read_colors": True, "solver": "crowns"}
    board = puzzle.read_board(img, cfg)
    assert board["colors"] == regions, board["colors"]
    moves = puzzle.solve(board, cfg, ".")
    cells = sorted(tuple(m["cell"]) for m in moves)
    assert len(cells) == 4 and len({r for r, _ in cells}) == 4 and len({c for _, c in cells}) == 4, cells
    print("ok crowns", cells)


if __name__ == "__main__":
    test_sudoku_read_solve_play()
    test_colour_regions_and_crowns()
