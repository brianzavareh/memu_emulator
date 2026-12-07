"""
Puzzle boards: read a grid from a screenshot (cell colours -> regions, digits via Tesseract OCR),
solve it with a per-game solver, and turn the answer into taps.

Per-game config lives in game_solutions/<game>/board.json (edited in the Studio's Puzzle tab).
A custom solver is game_solutions/<game>/solver.py with  def solve(board: dict) -> list[dict].
"""
import importlib.util
import json
import math
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

DEFAULT_CONFIG: Dict[str, Any] = {
    "board": None,            # [x, y, w, h] of the grid on the screenshot
    "screen": None,           # [w, h] of the screenshot the board was marked on
    "rows": 9,
    "cols": 9,
    "read_digits": True,
    "read_colors": False,
    "inset": 0.18,            # part of each cell edge ignored when reading (grid lines)
    "color_tolerance": 22,    # colour distance (Lab) under which cells count as the same region
    "solver": "sudoku",       # sudoku | crowns | custom (solver.py in the game folder)
    "taps": 1,                # taps per cell when a move has no button (e.g. 2 = crown in Crowns)
    "buttons": {},            # name -> [x, y], e.g. the number pad "1".."9"
    "move_delay": {"min": 0.05, "max": 0.12},
}

CUSTOM_SOLVER_STUB = '''"""Custom solver for this game, used by Bot Studio's Puzzle tab and the "Solve puzzle" macro step."""


def solve(board):
    """
    board = {
        "rows": int, "cols": int,
        "digits": [[int or None]],    # numbers read from each cell (if enabled)
        "colors": [[int]],            # region / colour id of each cell (if enabled)
        "palette": ["#rrggbb", ...],  # colour of each id
    }
    Return a list of moves, each one of:
        {"cell": [row, col]}                    -> tap the cell (board.json "taps" times)
        {"cell": [row, col], "taps": 2}         -> tap it twice
        {"cell": [row, col], "button": "5"}     -> tap the cell, then the button named "5"
        {"button": "undo"}                      -> tap a button only
        {"cell": [r, c], "drag_to": [r2, c2]}   -> drag between cells
    Add "value" to show the answer on the board preview.
    """
    return []
'''


def load_config(game_dir: str) -> Dict[str, Any]:
    path = os.path.join(game_dir, "board.json")
    cfg = dict(DEFAULT_CONFIG)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def save_config(game_dir: str, cfg: Dict[str, Any]) -> None:
    with open(os.path.join(game_dir, "board.json"), "w", encoding="utf-8") as f:
        json.dump({k: cfg.get(k, v) for k, v in DEFAULT_CONFIG.items()}, f, indent=2)


def _tesseract():
    import pytesseract
    cmd = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    # Admin install, or a per-user copy (installer extracted without admin rights)
    for win in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")):
        if not cmd and os.path.isfile(win):
            cmd = win
    if not cmd:
        raise RuntimeError("Tesseract OCR not found. Install it (Windows: UB Mannheim installer) or set TESSERACT_CMD.")
    pytesseract.pytesseract.tesseract_cmd = cmd
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # we already run one tesseract per cell in parallel
    return pytesseract


def board_rect(cfg: Dict[str, Any], screen_w: int, screen_h: int) -> List[float]:
    """Board rect scaled to this screen's size (in case the resolution changed)."""
    x, y, w, h = cfg["board"]
    if cfg.get("screen"):
        sx, sy = screen_w / cfg["screen"][0], screen_h / cfg["screen"][1]
        x, y, w, h = x * sx, y * sy, w * sx, h * sy
    return [x, y, w, h]


def cell_center(cfg: Dict[str, Any], rect: List[float], r: int, c: int):
    x, y, w, h = rect
    return int(x + (c + 0.5) * w / cfg["cols"]), int(y + (r + 0.5) * h / cfg["rows"])


def _ocr_digit(cell_gray: np.ndarray) -> Optional[int]:
    """Cell -> number, or None for an empty cell."""
    bg = np.median(np.concatenate([cell_gray[0], cell_gray[-1], cell_gray[:, 0], cell_gray[:, -1]]))
    ink = np.abs(cell_gray.astype(np.int16) - int(bg)) > 60
    if ink.mean() < 0.015:
        return None
    ys, xs = np.nonzero(ink)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    bw = np.where(ink, 0, 255).astype(np.uint8)  # black text on white, whatever the theme
    txt = ""
    # Tesseract is picky about glyph size on single characters, so try a few sizes / modes.
    for height, psm in ((40, 7), (30, 8), (60, 13)):
        scale = height / bw.shape[0]
        im = cv2.resize(bw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        im = cv2.copyMakeBorder(im, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        txt = _tesseract().image_to_string(im, config=f"--psm {psm} -c tessedit_char_whitelist=0123456789").strip()
        if txt.isdigit():
            break
    return int(txt) if txt.isdigit() else None


def read_board(img: np.ndarray, cfg: Dict[str, Any]) -> Dict[str, Any]:
    if not cfg.get("board"):
        raise ValueError("Mark the board on a screenshot first")
    rows, cols, inset = int(cfg["rows"]), int(cfg["cols"]), float(cfg.get("inset", 0.18))
    x, y, w, h = board_rect(cfg, img.shape[1], img.shape[0])
    cw, ch = w / cols, h / rows
    cells = []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = int(x + (c + inset) * cw), int(y + (r + inset) * ch)
            x1, y1 = int(x + (c + 1 - inset) * cw), int(y + (r + 1 - inset) * ch)
            cells.append(img[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)])
    out: Dict[str, Any] = {"rows": rows, "cols": cols, "digits": None, "colors": None, "palette": []}

    if cfg.get("read_colors"):
        tol = float(cfg.get("color_tolerance", 22))
        centers: List[np.ndarray] = []
        ids = []
        for cell in cells:
            lab = cv2.cvtColor(cell, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
            v = np.median(lab, axis=0)
            dist = [float(np.linalg.norm(v - k)) for k in centers]
            if dist and min(dist) < tol:
                ids.append(int(np.argmin(dist)))
            else:
                centers.append(v)
                ids.append(len(centers) - 1)
        out["colors"] = [ids[r * cols:(r + 1) * cols] for r in range(rows)]
        pal = cv2.cvtColor(np.array([centers], np.uint8), cv2.COLOR_LAB2RGB)[0]
        out["palette"] = ["#%02x%02x%02x" % tuple(int(v) for v in p) for p in pal]

    if cfg.get("read_digits"):
        grays = [cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY) for cell in cells]
        with ThreadPoolExecutor(8) as pool:  # one tesseract process per cell, in parallel
            vals = list(pool.map(_ocr_digit, grays))
        out["digits"] = [vals[r * cols:(r + 1) * cols] for r in range(rows)]
    return out


# ---- solvers ------------------------------------------------------------------
def solve_sudoku(board: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Any n x n sudoku whose boxes are sqrt(n) square (4x4, 9x9, 16x16)."""
    g = [list(row) for row in board["digits"]]
    n = len(g)
    b = int(math.isqrt(n))
    if b * b != n:
        raise ValueError(f"Sudoku must be 4x4, 9x9 or 16x16, got {n}x{n}")
    full = (1 << (n + 1)) - 2
    rows, cols, boxes = [0] * n, [0] * n, [0] * n
    empty = []
    for r in range(n):
        for c in range(n):
            v = g[r][c]
            if v:
                bit = 1 << v
                k = (r // b) * b + c // b
                if rows[r] & bit or cols[c] & bit or boxes[k] & bit:
                    raise ValueError(f"Board conflicts at row {r + 1}, column {c + 1}: check the digits read")
                rows[r] |= bit; cols[c] |= bit; boxes[k] |= bit
            else:
                empty.append((r, c))

    def bt() -> bool:
        best, best_opts, best_n = -1, 0, n + 1
        for i, (r, c) in enumerate(empty):  # most constrained empty cell first
            if g[r][c]:
                continue
            opts = full & ~(rows[r] | cols[c] | boxes[(r // b) * b + c // b])
            cnt = bin(opts).count("1")
            if cnt < best_n:
                best, best_opts, best_n = i, opts, cnt
                if cnt <= 1:
                    break
        if best < 0:
            return True
        r, c = empty[best]
        k = (r // b) * b + c // b
        for v in range(1, n + 1):
            bit = 1 << v
            if best_opts & bit:
                g[r][c] = v; rows[r] |= bit; cols[c] |= bit; boxes[k] |= bit
                if bt():
                    return True
                g[r][c] = None; rows[r] &= ~bit; cols[c] &= ~bit; boxes[k] &= ~bit
        return False

    if not bt():
        raise ValueError("No solution: check the digits read")
    return [{"cell": [r, c], "button": str(g[r][c]), "value": g[r][c]} for r, c in empty]


def solve_crowns(board: Dict[str, Any]) -> List[Dict[str, Any]]:
    from game_solutions.crowns.solver import solve_crowns_puzzle
    if not board.get("colors"):
        raise ValueError("Crowns needs 'read colours' turned on")
    sol = solve_crowns_puzzle(board["rows"], board["cols"], board["colors"])
    if not sol:
        raise ValueError("No solution: check the regions read (colour tolerance)")
    return [{"cell": [r, c], "value": "👑"} for r, c in sol]


SOLVERS: Dict[str, Callable[[Dict[str, Any]], List[Dict[str, Any]]]] = {"sudoku": solve_sudoku, "crowns": solve_crowns}


def solve(board: Dict[str, Any], cfg: Dict[str, Any], game_dir: str) -> List[Dict[str, Any]]:
    name = cfg.get("solver", "sudoku")
    if name != "custom":
        return SOLVERS[name](board)
    path = os.path.join(game_dir, "solver.py")
    if not os.path.isfile(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(CUSTOM_SOLVER_STUB)
        raise ValueError(f"Created {path}: write your solve(board) there")
    spec = importlib.util.spec_from_file_location("custom_solver", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.solve(board) or [])


def play(controller, vm: int, screen_size, moves: List[Dict[str, Any]], cfg: Dict[str, Any],
         sleep: Callable[[float], None], delay: Callable[[], float]) -> None:
    """Tap the moves on the device. sleep() should raise to stop early."""
    rect = board_rect(cfg, *screen_size) if cfg.get("board") else None
    buttons = cfg.get("buttons") or {}

    def button(name: str):
        if str(name) not in buttons:
            raise ValueError(f"Button '{name}' is not defined in the Puzzle tab")
        bx, by = buttons[str(name)]
        if cfg.get("screen"):  # buttons were picked on a screenshot that may differ in size
            bx, by = bx * screen_size[0] / cfg["screen"][0], by * screen_size[1] / cfg["screen"][1]
        controller.tap(vm, int(bx), int(by))

    for m in moves:
        if m.get("cell") is not None:
            x, y = cell_center(cfg, rect, *m["cell"])
            if m.get("drag_to") is not None:
                x2, y2 = cell_center(cfg, rect, *m["drag_to"])
                controller.swipe(vm, x, y, x2, y2, 400)
            else:
                for i in range(int(m.get("taps") or (1 if "button" in m else cfg.get("taps", 1)))):
                    if i:
                        sleep(0.08)
                    controller.tap(vm, x, y)
        if m.get("button") is not None:
            sleep(0.04)
            button(m["button"])
        sleep(delay())
