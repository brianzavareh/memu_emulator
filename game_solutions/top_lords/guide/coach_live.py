"""Live coaching for replay_held.py: freeze the emulator at Brian's pins (or when he presses Pause on the Coach page),
wait for his nudge, go on. Files under screens/: coach_ctl.json (page -> bot: {"seq", "cmd": "pause"|"go", "x"}) and
coach_state.json (bot -> page). The emulator is frozen by suspending its VM process, so the game clock stops too."""
import ctypes, json, os, subprocess, time

CTL, STATE = os.path.join("screens", "coach_ctl.json"), os.path.join("screens", "coach_state.json")
VM_EXE = {"memu": "MEmuHeadless.exe", "ldplayer": "Ld9BoxHeadless.exe", "bluestacks": "HD-Player.exe"}


def vm_pids():
    exe = VM_EXE.get(os.environ.get("EMULATOR", "memu"), "MEmuHeadless.exe")
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {exe}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
    return [int(l.split('","')[1]) for l in out.splitlines() if l.startswith('"') and '","' in l]


def vm_pause(on):
    """Suspend (on=True) or resume the emulator's VM process. Returns an error text, or "" when it worked.
    MEmu runs elevated: an unelevated Studio gets 'access denied' (then start Studio from an admin terminal)."""
    nt, k32 = ctypes.windll.ntdll, ctypes.windll.kernel32
    pids = vm_pids()
    if not pids: return "emulator VM process not found"
    for pid in pids:
        h = k32.OpenProcess(0x0800, False, pid)  # PROCESS_SUSPEND_RESUME
        if not h: return f"access denied to pid {pid}: run Studio as administrator"
        r = (nt.NtSuspendProcess if on else nt.NtResumeProcess)(h); k32.CloseHandle(h)
        if r: return f"NtSuspend/Resume status {r:#x}"
    return ""


def write_json(path, d):
    tmp = path + ".tmp"; json.dump(d, open(tmp, "w")); os.replace(tmp, path)


def read_ctl():
    try: return json.load(open(CTL))
    except (OSError, ValueError): return {}


class Coach:
    def __init__(self, pins, live):
        self.todo = sorted(float(p["t0"]) for p in pins) if live else []
        self.live = live; self.seq = read_ctl().get("seq", 0); self.mt = 0.0

    def want_pause(self, g):
        """True at the next pin (guide time g) or when the page asked for a pause."""
        if self.todo and g >= self.todo[0]: self.todo.pop(0); return True
        try: mt = os.stat(CTL).st_mtime
        except OSError: return False
        if mt == self.mt: return False
        self.mt = mt; c = read_ctl()
        if c.get("seq", 0) > self.seq and c.get("cmd") == "pause": self.seq = c["seq"]; return True
        return False

    def wait(self, state):
        """Freeze, publish state (frame path, times, troop), wait for "go". Returns Brian's army x (screen 0-1) or None."""
        err = vm_pause(True)
        write_json(STATE, dict(state, paused=True, pause_error=err)); x = None
        try:
            while True:
                c = read_ctl()
                if c.get("seq", 0) > self.seq and c.get("cmd") == "go": self.seq = c["seq"]; x = c.get("x"); break
                time.sleep(0.05)
        finally:
            vm_pause(False)
        write_json(STATE, dict(state, paused=False)); return x


def save_pin(path, g, span, x):
    """Brian's live nudge -> a pin in the stage's coach file (replaces a pin that starts within 0.3 s)."""
    d = json.load(open(path)) if os.path.exists(path) else {"pins": []}
    old = next((p for p in d["pins"] if abs(p["t0"] - g) < 0.3), None)
    if old: old["x"] = round(x, 4)
    else: d["pins"].append({"t0": round(g, 3), "t1": round(g + span, 3), "x": round(x, 4)})
    d["pins"].sort(key=lambda p: p["t0"]); write_json(path, d)
