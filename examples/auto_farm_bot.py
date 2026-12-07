"""
Minimal auto-farm bot: start battle -> wait for it to end -> collect -> repeat.

Put these crops (from a screenshot of YOUR game) in examples/templates/farm/:
    battle.png        button that starts a battle
    victory.png       shown when the battle ends
    ok.png            any "OK"/"Collect" popup button
    no_energy.png     shown when you're out of energy (bot stops)

Run:  python examples/auto_farm_bot.py [vm_index]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from android_controller import BlueStacksController, Bot


def on_victory(bot: Bot, point):
    bot.tap(point)
    # Rewards popup sometimes lags; give it a few seconds, retry the tap twice.
    bot.retry(lambda: bot.wait_for("ok.png", timeout=5) and bot.tap_if_seen("ok.png"), attempts=2)


def main():
    vm_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    controller = BlueStacksController()
    if not controller.connect_adb(vm_index):
        sys.exit(f"Could not connect to BlueStacks instance {vm_index}")

    bot = Bot(controller, vm_index, templates_dir=Path(__file__).parent / "templates" / "farm")

    # Dict order = priority: stop conditions first.
    runs = bot.run(
        {
            "no_energy.png": Bot.STOP,
            "victory.png": on_victory,
            "ok.png": Bot.TAP,
            "battle.png": Bot.TAP,
        },
        idle_timeout=120,                 # nothing recognised for 2 min...
        on_idle=lambda b: b.controller.back(b.vm_index),  # ...press Back to unstick
    )
    print(f"Done, handled {runs} screens.")


if __name__ == "__main__":
    main()
