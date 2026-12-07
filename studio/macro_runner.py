"""Runs a macro (JSON steps made in the Studio's step editor) against a BlueStacks instance."""
import json
import os
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from studio import matcher

KEYCODES = {"back": 4, "home": 3, "enter": 66, "menu": 82, "app_switch": 187, "delete": 67, "escape": 111}


class StopMacro(Exception):
    """Raised to end the run (stop step, Stop button, or a step that fails with on_fail = stop)."""


class StepFailed(Exception):
    pass


def rand_range(r: Any, default: float = 0.0) -> float:
    """A number, or {min, max} -> uniform random value."""
    if r is None or r == "":
        return default
    if isinstance(r, (int, float)):
        return float(r)
    lo, hi = float(r.get("min", default)), float(r.get("max", r.get("min", default)))
    return random.uniform(min(lo, hi), max(lo, hi))


class MacroRunner:
    def __init__(self, controller, vm_index: int, game_dir: str, log: Callable[[str], None] = print,
                 stop_event: Optional[threading.Event] = None, on_step: Callable[[str], None] = lambda _id: None):
        self.c = controller
        self.vm = vm_index
        self.game_dir = game_dir
        self.log = log
        self.stop = stop_event or threading.Event()
        self.on_step = on_step
        self.defaults: Dict[str, Any] = {}
        self.depth = 0

    # ---- helpers -------------------------------------------------------
    def sleep(self, seconds: float) -> None:
        if seconds > 0 and self.stop.wait(seconds):
            raise StopMacro("stopped")
        if self.stop.is_set():
            raise StopMacro("stopped")

    def screen(self) -> np.ndarray:
        img = self.c.take_screenshot_image(self.vm, refresh_display=False)
        if img is None:
            raise StepFailed("screenshot failed")
        return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

    def template_path(self, name: str) -> str:
        path = os.path.join(self.game_dir, "templates", name if name.endswith(".png") else name + ".png")
        if not os.path.isfile(path):
            raise StepFailed(f"template '{name}' not found")
        return path

    def find(self, t: Dict[str, Any], screen: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
        """All matches for a template target, best first."""
        d = self.defaults
        found = matcher.find_all(
            self.screen() if screen is None else screen,
            self.template_path(t["template"]),
            threshold=float(t.get("threshold") or d.get("threshold", 0.8)),
            scale_min=float(t.get("scale_min") or d.get("scale_min", 0.5)),
            scale_max=float(t.get("scale_max") or d.get("scale_max", 2.0)),
            region=t.get("region") or None,
            max_results=int(t.get("max_results") or 30),
        )
        return found

    def resolve(self, t: Dict[str, Any], what: str = "target") -> List[Tuple[int, int]]:
        """Target -> list of screen points. Template targets wait up to `timeout` seconds to appear."""
        if not t:
            raise StepFailed(f"{what} is not set")
        if t.get("kind", "template") == "point":
            pts = [(int(t["x"]), int(t["y"]))]
        else:
            deadline = time.time() + rand_range(t.get("timeout"), 0)
            while True:
                found = self.find(t)
                if found or time.time() >= deadline:
                    break
                self.sleep(rand_range(t.get("poll"), 0.5))
            if not found:
                raise StepFailed(f"'{t['template']}' not seen")
            pick = t.get("pick", "best")
            if pick == "random":
                found = [random.choice(found)]
            elif pick in ("left", "right", "top", "bottom"):
                key = {"left": lambda m: m["cx"], "right": lambda m: -m["cx"],
                       "top": lambda m: m["cy"], "bottom": lambda m: -m["cy"]}[pick]
                found = [min(found, key=key)]
            elif pick != "all":
                found = found[:1]
            self.log(f"  found '{t['template']}' x{len(found)} (score {found[0]['score']:.2f}, scale {found[0]['scale']:.2f})")
            pts = [(m["cx"], m["cy"]) for m in found]
        ox, oy, j = int(t.get("offset_x") or 0), int(t.get("offset_y") or 0), int(t.get("jitter") or 0)
        return [(x + ox + random.randint(-j, j), y + oy + random.randint(-j, j)) for x, y in pts]

    def check(self, cond: Dict[str, Any]) -> bool:
        """Condition {type: seen | not_seen | any_seen | all_seen, targets: [template targets]}."""
        targets = cond.get("targets") or ([cond["target"]] if cond.get("target") else [])
        screen = self.screen()
        seen = [bool(self.find(t, screen)) for t in targets]
        kind = cond.get("type", "seen")
        if kind == "not_seen":
            return not any(seen)
        if kind == "all_seen":
            return all(seen) and bool(seen)
        return any(seen)

    def solve_puzzle(self, s: Dict[str, Any]) -> None:
        """Read the board from the live screen, solve it with the game's solver and tap the answer."""
        from studio import puzzle
        cfg = puzzle.load_config(self.game_dir)
        screen = self.screen()
        try:
            moves = s.get("moves")
            if moves is None:
                board = puzzle.read_board(screen, cfg)
                self.log(f"  board read: {board['rows']}x{board['cols']}")
                moves = puzzle.solve(board, cfg, self.game_dir)
            self.log(f"  playing {len(moves)} moves")
            delay = cfg.get("move_delay")
            puzzle.play(self.c, self.vm, (screen.shape[1], screen.shape[0]), moves, cfg, self.sleep,
                        lambda: rand_range(delay, 0.05))
        except (ValueError, RuntimeError) as e:
            raise StepFailed(str(e))

    # ---- running -------------------------------------------------------
    def run_macro(self, macro: Dict[str, Any]) -> None:
        self.defaults = {**(self.defaults if self.depth else {}), **macro.get("defaults", {})}
        self.log(f"▶ macro '{macro.get('name', '?')}'")
        self.run_steps(macro.get("steps", []))

    def run_steps(self, steps: List[Dict[str, Any]]) -> None:
        for step in steps:
            if self.stop.is_set():
                raise StopMacro("stopped")
            if step.get("enabled", True) is False:
                continue
            self.on_step(step.get("id", ""))
            for _ in range(max(1, int(step.get("repeat") or 1))):
                try:
                    self.exec(step)
                except StepFailed as e:
                    action = step.get("on_fail", "continue")
                    self.log(f"  ✗ {step.get('type')}: {e} → {action}")
                    if action == "stop":
                        raise StopMacro(str(e))
                    if action == "retry":
                        for i in range(int(step.get("retries") or 3)):
                            self.sleep(rand_range(step.get("retry_delay"), 1.0))
                            try:
                                self.exec(step)
                                break
                            except StepFailed as e2:
                                self.log(f"  ✗ retry {i + 1}: {e2}")
                        else:
                            if step.get("stop_after_retries", True):
                                raise StopMacro(f"{step.get('type')} failed after retries")
                    break
                self.sleep(rand_range(step.get("delay_after"), 0))

    def exec(self, s: Dict[str, Any]) -> None:
        t = s.get("type")
        label = s.get("label") or t
        self.log(f"• {label}")
        vm, c = self.vm, self.c
        if t in ("tap", "double_tap"):
            for x, y in self.resolve(s.get("target")):
                for _ in range(max(1, int(s.get("count") or 1))):
                    c.tap(vm, int(x), int(y))
                    if t == "double_tap":
                        self.sleep(0.08)
                        c.tap(vm, int(x), int(y))
                    self.sleep(rand_range(s.get("interval"), 0.05))
        elif t == "long_press":
            for x, y in self.resolve(s.get("target")):
                c.long_press(vm, int(x), int(y), int(rand_range(s.get("duration_ms"), 1000)))
        elif t in ("swipe", "drag"):
            sources = self.resolve(s.get("from"), "from")
            dur = int(rand_range(s.get("duration_ms"), 300 if t == "swipe" else 800))
            for x1, y1 in sources:
                if s.get("direction"):
                    dist = rand_range(s.get("distance"), 300)
                    dx, dy = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}[s["direction"]]
                    x2, y2 = x1 + dx * dist, y1 + dy * dist
                else:
                    x2, y2 = self.resolve(s.get("to"), "to")[0]
                # input swipe with a long duration holds the finger down, which games treat as drag & drop.
                c.swipe(vm, int(x1), int(y1), int(x2), int(y2), dur)
                self.sleep(rand_range(s.get("interval"), 0.1))
        elif t == "wait":
            secs = rand_range(s.get("seconds"), 1)
            self.log(f"  waiting {secs:.2f}s")
            self.sleep(secs)
        elif t == "wait_for":
            cond = s.get("condition") or {"type": "seen", "targets": s.get("targets", [])}
            deadline = time.time() + rand_range(s.get("timeout"), 10)
            while not self.check(cond):
                if time.time() >= deadline:
                    raise StepFailed("timed out")
                self.sleep(rand_range(s.get("poll"), 0.5))
        elif t == "if":
            branch = "then" if self.check(s.get("condition", {})) else "else"
            self.log(f"  → {branch}")
            self.run_steps(s.get(branch) or [])
        elif t == "loop":
            times = int(s.get("times") or 0)  # 0 = until condition / forever
            until = s.get("until")
            max_secs = rand_range(s.get("max_seconds"), 0)
            start, i = time.time(), 0
            while (times == 0 or i < times) and not (max_secs and time.time() - start > max_secs):
                if until and until.get("targets") and self.check(until):
                    self.log("  loop condition met")
                    break
                i += 1
                self.log(f"  loop #{i}")
                self.run_steps(s.get("steps") or [])
        elif t == "key":
            code = s.get("keycode") or KEYCODES.get(s.get("key", "back"), 4)
            c.input_manager.key_event(vm, int(code), c.config.adb_port_base)
        elif t == "text":
            c.input_manager.text(vm, str(s.get("text", "")), c.config.adb_port_base)
        elif t == "call":
            path = os.path.join(self.game_dir, "macros", f"{s.get('macro')}.json")
            if not os.path.isfile(path):
                raise StepFailed(f"macro '{s.get('macro')}' not found")
            with open(path, encoding="utf-8") as f:
                sub = json.load(f)
            if self.depth > 10:
                raise StopMacro("macro calls nested too deep")
            saved = self.defaults
            self.depth += 1
            try:
                self.run_macro(sub)
            finally:
                self.depth -= 1
                self.defaults = saved
        elif t == "screenshot":
            folder = os.path.join(self.game_dir, "screenshots")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, time.strftime("run_%Y%m%d_%H%M%S.png"))
            cv2.imwrite(path, self.screen())
            self.log(f"  saved {os.path.basename(path)}")
        elif t == "solve_puzzle":
            self.solve_puzzle(s)
        elif t == "log":
            self.log(f"  {s.get('message', '')}")
        elif t == "stop":
            raise StopMacro(s.get("message") or "stop step")
        else:
            raise StepFailed(f"unknown step type '{t}'")
