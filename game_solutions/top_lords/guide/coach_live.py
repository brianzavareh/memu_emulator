"""Live view for the Coach page: replay_held.py publishes the battle clock and the army x to screens/coach_state.json.
Read-only: the bot never pauses or freezes the game for the page (Dec 18: freezing the emulator crashed the game)."""
import json, os

STATE = os.path.join("screens", "coach_state.json")


def write_json(path, d):
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(d, f)
    os.replace(tmp, path)


def publish(state):
    try: write_json(STATE, state)
    except OSError: pass  # the page is reading it right now (Windows locks it): the next one comes in 30 ms
