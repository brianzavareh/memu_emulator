"""
Small bot framework for template-driven auto farming.

    bot = Bot(controller, vm_index=0, templates_dir="templates/mygame")
    bot.wait_for("start.png") and bot.tap_if_seen("start.png")
    bot.run({"battle.png": Bot.TAP, "out_of_energy.png": Bot.STOP})

Templates are image files cropped from a screenshot at the game's resolution.
"""

import random
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Tuple, Union

from PIL import Image

from android_controller.image_utils import ImageProcessor

Point = Tuple[int, int]
# matcher(screenshot, template_path, threshold) -> (x, y, w, h) or None.
# Swap in e.g. a multi-scale matcher without touching the bot.
Matcher = Callable[[Image.Image, str, float], Optional[Tuple[int, int, int, int]]]


class Bot:
    TAP = "tap"    # run() handler: tap the match
    STOP = "stop"  # run() handler: stop the loop

    def __init__(
        self,
        controller,
        vm_index: int = 0,
        templates_dir: Union[str, Path] = ".",
        threshold: float = 0.8,
        delay: Tuple[float, float] = (0.4, 1.0),
        tap_jitter: int = 3,
        matcher: Optional[Matcher] = None,
    ):
        self.controller = controller
        self.vm_index = vm_index
        self.templates_dir = Path(templates_dir)
        self.threshold = threshold
        self.delay = delay
        self.tap_jitter = tap_jitter
        self.matcher = matcher or ImageProcessor.find_template
        self.running = False

    # --- basics -----------------------------------------------------------

    def sleep(self, low: Optional[float] = None, high: Optional[float] = None) -> None:
        """Random human-ish pause, default range is self.delay."""
        lo, hi = (low, high) if low is not None else self.delay
        time.sleep(random.uniform(lo, hi if hi is not None else lo))

    def screenshot(self) -> Optional[Image.Image]:
        # refresh_display=False: no wake-up swipe on every frame
        return self.controller.take_screenshot_image(self.vm_index, refresh_display=False)

    def _path(self, template: str) -> str:
        p = Path(template)
        return str(p if p.is_absolute() or p.exists() else self.templates_dir / p)

    def find(self, template: str, screen: Optional[Image.Image] = None,
             threshold: Optional[float] = None) -> Optional[Point]:
        """Center of `template` on screen, or None."""
        if screen is None:
            screen = self.screenshot()
        if screen is None:
            return None
        bbox = self.matcher(screen, self._path(template), threshold or self.threshold)
        return ImageProcessor.get_center(bbox) if bbox else None

    def tap(self, point: Point) -> bool:
        j = self.tap_jitter
        x, y = point[0] + random.randint(-j, j), point[1] + random.randint(-j, j)
        return self.controller.tap(self.vm_index, int(x), int(y))

    # --- the three helpers ------------------------------------------------

    def wait_for(self, templates: Union[str, Iterable[str]], timeout: float = 10.0,
                 interval: float = 0.5, threshold: Optional[float] = None
                 ) -> Optional[Tuple[str, Point]]:
        """Wait until any of `templates` shows up. Returns (template, center) or None on timeout."""
        names = [templates] if isinstance(templates, str) else list(templates)
        end = time.monotonic() + timeout
        while True:
            screen = self.screenshot()
            for name in names:
                pt = self.find(name, screen, threshold)
                if pt:
                    return name, pt
            if time.monotonic() >= end:
                return None
            time.sleep(interval)

    def tap_if_seen(self, template: str, screen: Optional[Image.Image] = None,
                    threshold: Optional[float] = None, then_sleep: bool = True) -> bool:
        """Tap `template` if it is on screen now. True if tapped."""
        pt = self.find(template, screen, threshold)
        if not pt:
            return False
        ok = self.tap(pt)
        if then_sleep:
            self.sleep()
        return ok

    def retry(self, action: Callable[[], object], attempts: int = 3,
              delay: Optional[Tuple[float, float]] = None) -> object:
        """Call `action` until it returns truthy (and doesn't raise). Returns last result."""
        result = None
        for i in range(attempts):
            try:
                result = action()
                if result:
                    return result
            except Exception as e:  # a flaky adb call shouldn't kill a long farm run
                print(f"[bot] attempt {i + 1}/{attempts} failed: {e}")
            if i < attempts - 1:
                self.sleep(*(delay or self.delay))
        return result

    # --- state loop -------------------------------------------------------

    def run(self, states: Dict[str, Union[str, Callable[["Bot", Point], object]]],
            max_loops: Optional[int] = None, idle_timeout: Optional[float] = 60.0,
            on_idle: Optional[Callable[["Bot"], object]] = None,
            interval: float = 0.5) -> int:
        """
        Screenshot -> first matching template (dict order = priority) -> its handler.

        Handler is Bot.TAP, Bot.STOP, or fn(bot, center); a fn returning Bot.STOP stops.
        If nothing matches for `idle_timeout` s, call `on_idle(bot)` (or stop if None).
        Returns the number of handled matches. Call bot.stop() from a handler to end.
        """
        self.running = True
        handled = loops = 0
        last_hit = time.monotonic()
        try:
            while self.running and (max_loops is None or loops < max_loops):
                loops += 1
                screen = self.screenshot()
                hit = next(((n, p) for n in states if (p := self.find(n, screen))), None) if screen else None
                if hit:
                    name, pt = hit
                    last_hit = time.monotonic()
                    handled += 1
                    action = states[name]
                    print(f"[bot] {name} at {pt}")
                    if action == Bot.STOP:
                        break
                    if action == Bot.TAP:
                        self.tap(pt)
                    elif action(self, pt) == Bot.STOP:
                        break
                    self.sleep()
                    continue
                if idle_timeout is not None and time.monotonic() - last_hit > idle_timeout:
                    if on_idle is None:
                        print(f"[bot] nothing matched for {idle_timeout}s, stopping")
                        break
                    on_idle(self)
                    last_hit = time.monotonic()
                time.sleep(interval)
        finally:
            self.running = False
        return handled

    def stop(self) -> None:
        self.running = False
