# usage: hold36.py N [lead] [k] [xoff] [tshift]  - closed-loop replay of the video troop x with one held finger (monkey --port)
import pin
import os, sys, time, json, threading, subprocess, cv2, numpy as np
from android_controller import BlueStacksController
N = sys.argv[1]; LEAD = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
GAIN = float(sys.argv[3]) if len(sys.argv) > 3 else 0.35; XOFF = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
TSHIFT = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
SETTLE = float(sys.argv[6]) if len(sys.argv) > 6 else 0.35
VID = sys.argv[8] if len(sys.argv) > 8 else r"C:\Users\erfan\Downloads\Android_bot\videos\lvl36\track_world.csv"; T0V = float(sys.argv[9]) if len(sys.argv) > 9 else 1.70
KX = 0.72  # video screen width -> MEmu screen width (road 0.722 vs 0.51 of width, divider pan 0.193 vs 0.144)
TEND = float(sys.argv[10]) if len(sys.argv) > 10 else 61.9
d = np.genfromtxt(VID, delimiter=","); d = d[(d[:, 0] >= T0V) & (d[:, 0] <= TEND) & ~np.isnan(d[:, 1]) & ~np.isnan(d[:, 2])]
tv = d[:, 0] - T0V; wv = np.array([np.median(KX * (d[max(0, i-1):i+2, 1] - d[max(0, i-1):i+2, 2])) for i in range(len(d))]) + XOFF  # troop x relative to road divider, MEmu screen units
xv = wv
EARLY = float(os.environ.get("EARLY", "0"))  # reach the barrel lane this much earlier than the guide, leave on time
SSHIFT = float(os.environ.get("SSHIFT", "0")); SSEND = float(os.environ.get("SSEND", "6")); BXOFF = float(os.environ.get("BXOFF", "0"))
WALL = float(os.environ.get("WALL", "0.07")); WALLUNTIL = float(os.environ.get("WALLUNTIL", "99"));  # late on the enemy mass covers the wall, the guide stands centre 36.6-39.6 s
DODGE = os.environ.get("DODGE", "1") == "1"; ENDT = float(os.environ.get("ENDT", "99")); ENDSIDE = float(os.environ.get("ENDSIDE", "1"))  # end phase start (L36: 42.3)
from boxes import contact_risk, boxes
OPENAIM = float(os.environ.get("OPENAIM", "0")); OPENOFF = float(os.environ.get("OPENOFF", "0"))
def target(t):
    sh = TSHIFT + SSHIFT * float(np.clip((SSEND - t) / 2, 0, 1))  # opening: our world runs ~0.9 s behind the guide's clock (its barrels start closer)
    w = float(np.interp(t + sh, tv, wv)); we = float(np.interp(t + sh + EARLY, tv, wv))
    w = max(w, we) if EARLY and we > 0.08 else w
    return w + BXOFF if w > 0.08 else w  # a bit right under barrels: the 8-arrow spread soldier stands left in the group
json.dump({"video": os.path.basename(VID), "t0_video": T0V, "lead": LEAD, "gain": GAIN, "xoff": XOFF, "tshift": TSHIFT, "input": "held finger via monkey --port, world x = troop - divider", "max_step": float(sys.argv[6]) if len(sys.argv) > 6 else 40,
           "path": [[round(float(a), 2), round(float(x), 3)] for a, x in zip(tv[::3], wv[::3])]},
          open(f"game_solutions/top_lords/timelines/{os.environ.get('TL', 'breakout_36_hard')}.try{N}.json", "w"), indent=0)
c = BlueStacksController(); c.connect_adb(0); A = c.adb_manager.adb_path
out = f"screens/lvl36_run{N}"; os.makedirs(out, exist_ok=True); log = open(f"{out}/log.csv", "w")
LAST_F = [None]  # newest frame: the game video (recorder.py) writes it at a steady 30 fps
def grab():
    im = c.take_screenshot_image(0, refresh_display=False); LAST_F[0] = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR); return LAST_F[0]
LASTX = [0.497]
import moves as mv  # pick_troop (tracker); MOVES mode imports it again, harmless
TROOP = {"hw": 0.03, "top": 0.66}
def troop(f):
    """Troop x = blue cluster nearest the last troop x (blue archer icons on barrels pass through the same band)."""
    H, W = f.shape[:2]; m = cv2.inRange(cv2.cvtColor(f[int(.62*H):int(.85*H)], cv2.COLOR_BGR2HSV), (100, 170, 90), (125, 255, 255))
    if cv2.countNonZero(m) <= 30: return None, 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((1, int(.06 * W)), np.uint8)))  # merge units into groups
    cnt = np.bincount(lab[m > 0], minlength=n)[1:]  # blue pixels per blob (not the dilated area)
    k = mv.pick_troop([c[0] / W for c in cen[1:]], cnt, LASTX[0], TROOP.get("n"))
    if k is None: return None, 0  # nothing near the troop and nothing army-sized: don't jump to a barrel icon
    ys, xs = np.nonzero((lab == k + 1) & (m > 0)); TROOP["n"] = len(xs)
    TROOP["hw"] = float(np.percentile(xs, 90) - np.percentile(xs, 10)) / 2 / W; TROOP["top"] = .62 + float(np.percentile(ys, 5)) / H  # army extent for box contact
    LASTX[0] = float(np.median(xs)) / W; return LASTX[0], len(xs)
DIVLOCK = os.environ.get("DIVLOCK") == "1"; WALLGUIDE = os.environ.get("WALLGUIDE") == "1"
DODGEGUIDE = os.environ.get("DODGEGUIDE") == "1"; CLAMP = os.environ.get("CLAMP") == "1"
ROADC = os.environ.get("ROADC") == "1"  # stage without the white middle wall: use the road centre between the snow edges
from road import road_center, road_span, wall_x
from vworld import divider_x
def divider(f):
    if ROADC: c0 = road_center(f); return None if np.isnan(c0) else c0
    w = wall_x(f)  # the same detector as the guide track (auto.wall_track)
    return None if np.isnan(w) else w

import socket
subprocess.run([A, "-s", "127.0.0.1:21503", "forward", "tcp:1080", "tcp:1080"], stdin=subprocess.DEVNULL)
# monkey --port exits when its client disconnects and dies with its adb shell: keep one adb shell open for the run
subprocess.run([A, "-s", "127.0.0.1:21503", "shell", "pkill -f com.android.commands.monkey"], stdin=subprocess.DEVNULL)
MP = subprocess.Popen([A, "-s", "127.0.0.1:21503", "shell", "monkey --port 1080"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.run([A, "-s", "127.0.0.1:21503", "shell", "for i in $(seq 60); do netstat -ln | grep -q ':1080 ' && break; sleep 0.25; done"], stdin=subprocess.DEVNULL)
sk = None
for i_ in range(120):  # MEmu's adb drops now and then (WinError 10054): renew the forward and the monkey server, don't start blind
    try: sk = socket.create_connection(("127.0.0.1", 1080), 1); sk.sendall(b"wake\n"); r = sk.recv(64)
    except Exception: r = b""
    if r: break
    sk = None
    if i_ % 20 == 19:
        subprocess.run([A, "connect", "127.0.0.1:21503"], stdin=subprocess.DEVNULL, capture_output=True)
        subprocess.run([A, "-s", "127.0.0.1:21503", "forward", "tcp:1080", "tcp:1080"], stdin=subprocess.DEVNULL)
        MP = subprocess.Popen([A, "-s", "127.0.0.1:21503", "shell", "monkey --port 1080"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.25)
if sk is None: sys.exit("touch server (monkey) unreachable: no try started")
MKL = threading.Lock()
def mk(cmd):
    with MKL: sk.sendall((cmd + "\n").encode()); sk.recv(64)
FY = 920; MAXS = float(sys.argv[6]) if len(sys.argv) > 6 else 40
PRE = float(sys.argv[7]) if len(sys.argv) > 7 else 0.4  # finger goes down this long after Try Again (the guide is already moving during the intro)
HOLDFROM = float(sys.argv[12]) if len(sys.argv) > 12 else 15.0; HOLDMAX = float(sys.argv[11]) if len(sys.argv) > 11 else 1.2  # max seconds to wait under an unbroken barrel before following the guide away
WINDUP = os.environ.get("WINDUP", "0") == "1"  # 1 = integrate only when settled (broke the start: bias must absorb the camera pan)
MAXS_LATE = float(os.environ.get("MAXS_LATE", "60"))  # finger step limit after the opening (dashes need ~1.5 world/s)
EDGEGRIP = os.environ.get("EDGEGRIP", "1") == "1"
HOLDUNTIL = float(os.environ.get("HOLDUNTIL", "99"))  # later waits overshoot: arrows in flight finish the barrel, and extra ones hit red signs
def barrel_ahead(f, x):  # orange barrel wood in the troop's column, between the troop and mid-screen
    H, W = f.shape[:2]; a, b = int((x - .05) * W), int((x + .05) * W)
    m = cv2.inRange(cv2.cvtColor(f[int(.30*H):int(.66*H), max(a, 0):b], cv2.COLOR_BGR2HSV), (8, 110, 90), (22, 255, 235))
    return int(np.count_nonzero(m)) > 300
AIM = float(sys.argv[13]) if len(sys.argv) > 13 else 1.0  # 1 = steer to the nearest barrel's x while the guide is in the barrel lane
def nearest_barrel_x(f, div):  # x of the lowest barrel blob right of the road divider, or None
    H, W = f.shape[:2]; y0, y1 = int(.15*H), int(.66*H); x0 = int(min(max(div + .03, 0), 1) * W)
    m = cv2.inRange(cv2.cvtColor(f[y0:y1, x0:], cv2.COLOR_BGR2HSV), (8, 110, 90), (22, 255, 235))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    k, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best = [(cen[i][1], cen[i][0]) for i in range(1, k) if st[i, cv2.CC_STAT_AREA] > 250]
    return (max(best)[1] + x0) / W if best else None
def splash(f):  # "Reclaim the Land" intro card: saturated blue sky at the top (battle top is snow, sat ~55)
    H = f.shape[0]; return cv2.cvtColor(f[int(.03*H):int(.25*H)], cv2.COLOR_BGR2HSV)[..., 1].mean() > 110
CARDPRESS = float(os.environ.get("CARDPRESS", "0")); pressed = False; fx = 400.0
SKIPTAP = os.environ.get("SKIPTAP") == "1"; skipped = False  # try to skip the intro card
def try_again_shown(f):  # yellow Try Again button at (270,1100) of 800x1280
    H, W = f.shape[:2]; b, g, r = f[int(.84*H):int(.875*H), int(.27*W):int(.40*W)].reshape(-1, 3).mean(0)
    b2, g2, r2 = f[int(.84*H):int(.875*H), int(.60*W):int(.73*W)].reshape(-1, 3).mean(0)  # and the cyan Return beside it (b 208 g 196 r 111):
    return sunday_defeat(f) or r > 190 and g > 150 and r - b > 50 and b2 > 170 and g2 > 160 and r2 < 150  # a yellow patch alone was the city screen: a blind tap sent a caravan
def sunday_defeat(f):  # Sunday Breakout or helping a teammate: one Try Again at (400,1100), dark overlay on both sides of it
    H, W = f.shape[:2]; m = lambda x0, x1: f[int(.84*H):int(.875*H), int(x0*W):int(x1*W)].reshape(-1, 3).mean(0)
    (b, g, r), sl, sr = m(.40, .60), m(.20, .33), m(.67, .80)
    gb, gg, gr = f[int(.532*H):int(.551*H), int(.70*W):int(.735*W)].reshape(-1, 3).mean(0)  # cyan Go button: a $4.99 offer popup also has a yellow picture at (400,1100)
    return r > 190 and g > 150 and r - b > 50 and sl.max() < 90 and sr.max() < 90 and gb > 170 and gg > 160 and gr < 160
w0 = time.perf_counter()
START = os.environ.get("STARTTAP")  # "x,y": start from the stage map node instead of the Try Again button
while not START and not try_again_shown(grab()):
    if time.perf_counter() - w0 > float(os.environ.get("TRYWAIT", "15")): print("Try Again button not on screen"); os._exit(1)  # Coach: waits for a battle in progress to end
    if os.path.exists(os.path.join("screens", "coach_stop")): print("stopped from the Coach page before the battle"); os._exit(1)
    time.sleep(0.2)
from recorder import Recorder, DeviceRecorder, first_after
REC = DeviceRecorder(A, "127.0.0.1:21503", f"{out}/game.mp4").begin()  # the game display itself, from the tap to the result screen
if not REC.proc: REC = Recorder(f"{out}/game.mp4", LAST_F).begin()  # no screenrecord: the grabbed frames at 30 fps
c.tap(0, *(map(int, START.split(","))) if START else ((400, 1100) if sunday_defeat(LAST_F[0]) else (270, 1100))); tap_t = time.perf_counter(); print("tapped Try Again"); seen = False
while True:
    ga = time.perf_counter(); f = grab(); sp = splash(f); seen |= sp
    if seen and not sp: break
    if sp: last_sp = ga
    if SKIPTAP and sp and not skipped: mk("tap 400 640"); skipped = True; print(f"tapped the card at {time.perf_counter() - tap_t:.2f}s")
    if CARDPRESS and sp:  # the guide is already moving when the card ends: press and drag during the card
        if not pressed and time.perf_counter() - tap_t > 0.3: mk("touch down 400 920"); pressed = True; fx = 400.0
        elif pressed and fx < CARDPRESS: fx = min(fx + 15, CARDPRESS); mk(f"touch move {int(fx)} 920")
    if time.perf_counter() - tap_t > (6 if not seen else 20) or os.path.exists(os.path.join("screens", "coach_stop")):
        print("splash not seen" if not seen else "splash never ended"); REC.end(); os._exit(1)
    time.sleep(0.01)
t0 = (last_sp + ga) / 2  # the card ended between the last card frame and this one (a grab takes ~33 ms): the middle halves the error
T0TAP = t0 - tap_t; SYNCD = None; print(f"battle start (splash ended) {t0 - tap_t:.2f}s after tap, +-{(ga - last_sp) / 2 * 1000:.0f} ms")
from road import wall_x, half_at
LIM = [-9.0, 9.0]  # reachable troop world x on this screen: targets beyond it only wind the closed loop up (N8: guide hugs the wall)
def calibrate():  # off the start path (it cost ~0.1 s before the first move): wall check + road-width scale
    global wv, KX
    _lw = not np.isnan(wall_x(grab()))
    if _lw == ROADC: print(f"WARNING: live screen {'has' if _lw else 'has no'} a middle wall but ROADC={int(ROADC)} (from the guide)")
    if os.environ.get("GUIDE_ROADW"):  # scale guide x to this screen by the road widths (guide recordings differ in aspect)
        best = 0.0  # widest road of ~1 s: units/barrels on the edge only ever narrow it (N7: 0.53 vs 0.78); applied at once, refined
        for _ in range(9):
            a_, b_ = road_span(grab())
            if b_ - a_ > best and 0.4 < (b_ - a_) / float(os.environ["GUIDE_ROADW"]) < 1.2:
                best = b_ - a_; k_ = best / float(os.environ["GUIDE_ROADW"]); wv = wv * k_ / KX; KX = k_
                pad = float(os.environ.get("LIMPAD", "0.08")); LIM[:] = [a_ - lastdiv + pad, b_ - lastdiv - pad]  # troop centre stops ~0.08 inside the road edge (a lone troop gets closer: N2 guide at 0.04)
            time.sleep(0.1)
        print(f"reachable world x {LIM[0]:.2f}..{LIM[1]:.2f}")
        print(f"KX {KX:.3f}")
    elif os.environ.get("GUIDE_HALF"):  # wall stage: scale by the wall-to-edge widths at the troop depth, side by side
        g_ = [float(v) for v in os.environ["GUIDE_HALF"].split(",")]; h_ = {"L": [], "R": []}
        for _ in range(9):
            for k, v in half_at(grab()).items(): h_[k].append(v)
            time.sleep(0.1)
        ks = [np.median(h_[k]) / g for k, g in zip("LR", g_) if h_[k] and g > 0]
        if ks and 0.4 < np.median(ks) < 1.2: k_ = float(np.median(ks)); wv = wv * k_ / KX; KX = k_  # L36 0.70/0.74, N12 0.75/0.74
        print(f"KX {KX:.3f} (wall stage, sides {[round(float(k), 3) for k in ks]})")
OPENLEAD = float(os.environ.get("OPENLEAD", "0"))  # extra lead in the first 1.5 s: the guide is often already moving when the card ends
MOVES = os.environ.get("MOVES")  # move list from moves.py: replay the guide's moves exactly, no rule layers
SYNC = None; SYNC2 = None; SYNCD2 = None
if MOVES:
    import moves as mv
    from auto import blue_area
    MP_ = json.load(open(MOVES))
    COACH = os.environ.get("COACH")  # Coach page pins (studio/coach.py): Brian's "be here then" waypoints override the moves
    CD = json.load(open(COACH)) if COACH and os.path.exists(COACH) else {}; PINS = CD.get("pins", [])
    COACHED = bool(CD.get("keys"))
    SYNC2 = CD.get("sync_wall")  # [time on Brian's line when the red key wall reaches screen row 0.60, window s]: the world runs at the army's own pace (N14: 3.8-4.8 s after the banner)
    SYNC = CD.get("sync")  # [banner time on Brian's line, window s, start offset s]: optional, per stage
    if SYNC and len(SYNC) > 2: t0 -= SYNC[2]; print(f"clock: start offset {SYNC[2]:+.2f}s (the banner sync measured it)")  # N14: -0.40..-0.49 s every try: the moves before the banner ran that late
    CLEAD = float(CD.get("lead", 0.06))  # s the finger goes ahead of Brian's line: the game's reaction, 0.06 s on one clock (the bot's
    # log, N13 18:58). The older 0.13-0.17 s readings included ~0.05-0.1 s of our own loop delay. Fixed every try; "lead" in the coach file  # Brian's path, the whole stage: no spike holds/fields, barrel waits, box dodges, kicks, threat guard
    if COACHED: MP_ = mv.coach_plan(MP_, CD["keys"]); PINS = []; print(f"coach: Brian's path exactly, {len(CD['keys'])} points, no automatic rules")
    if PINS: MP_ = mv.apply_pins(MP_, PINS); print(f"coach: {len(PINS)} pins")
    _kt, _kx = np.array(MP_["keys"]).T
    def _hold_windows():  # Brian: no move at all on spikes. Per video spike hold: (no-guard from, locked from, until, x): no guard from
        out = []  # 1.2 s before; the finger is locked once the plan's last move onto the field is done, until the video's next move
        for z0, z1, zx in MP_.get("spikeholds", []):
            ch = [i for i in range(1, len(_kt)) if abs(_kx[i] - _kx[i - 1]) > 0.005]
            arr = max([_kt[i] for i in ch if _kt[i] < z0] + [z0 - 1.2]); nxt = min([_kt[i] for i in ch if _kt[i] > z1] + [z1 + 1.0])
            out.append((z0 - 1.2, min(arr, z0), nxt, zx))
        return out
    FIELDW = [(f[0] - 1.2, f[1]) for f in MP_.get("spikefields", [])]  # around every field: the video's own moves only
    HOLDW = _hold_windows(); print("spike hold windows (no guard from, locked from, until, x):", [tuple(round(float(v), 2) for v in w) for w in HOLDW])
    _vmax = float(os.environ.get("STEP", "20")) * 60 / 800 * float(os.environ.get("RATIO", "1.07")) / KX  # guide units/s the game follows
    if COACHED:  # his timing stays: a too-fast piece is followed as fast as the finger can, never re-timed
        for a_, b_, r_ in mv.too_fast(MP_["keys"], _vmax): print(f"coach: {a_:.2f}-{b_:.2f} s is {r_:.1f}x faster than the game follows")
    else: _kt, _kx = mv.feasible(_kt, _kx, vmax=_vmax)  # video moves: too-fast ones arrive later
    HOLDS = MP_["holds"]; FIXED = set(); SEEN = []; PREV = [None]; DIR = [0]; DIR0 = [0]; KICKED = set(); NH = []; BACKLASH = float(os.environ.get("BACKLASH", "0"))
    def target(t): return KX * float(np.interp(t + TSHIFT - DELAY[0], _kt, _kx)) + XOFF  # KX read per call: calibrate() sets it in the background
    print(f"moves mode: {len(MP_['moves'])} moves, {len(HOLDS)} holds")
    BOXW = MP_.get("boxdodge", [])  # [[guide t0, t1]]: dodge unbroken barrels about to touch the army (N14 6.4-8 s: the stacked column killed 2-6 soldiers)
    WAITS = MP_.get("waits", [])  # [[guide t, max wait s]]: leave a barrel only once its reward joined the army (barrel HP timing varies per try)
DELAY = [0.0]; WDONE = {}; AH = []; LT = [0.0]; CATCHUP = float(os.environ.get("CATCHUP", "0.6"))
AGENT = os.environ.get("AGENT")  # stage map json (may not exist yet): live perceive + re-plan (agent/live.py) instead of a fixed move list
REDGUARD = os.environ.get("REDGUARD", "1") == "1" and not (MOVES and COACHED)  # never let the army touch a red gate worse than -5 (-80 kills every regular soldier); a coached path already avoids what Brian wants avoided
if REDGUARD or AGENT:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent"))
    import live as AG
if AGENT and MOVES:
    LIVE = AG.Live(AGENT, json.loads(os.environ.get("AGENT_PARAMS", "{}")), road_w=float(os.environ.get("AGENT_ROADW", "0.59")), keys=MP_["keys"])
    def target(t): return KX * LIVE.target(t + TSHIFT) + XOFF
    A1 = []; print("agent mode: live map + re-planning")
bias = 0.0; lastdiv = divider(f) or 0.635  # camera at battle start (0.562 seen); finger origin must use it
RATIO = float(os.environ.get("RATIO", "1.07"))  # troop world move per finger move (measured with honoured 20 px steps)
STEP = float(os.environ.get("STEP", "20"))  # the game ignores finger moves faster than ~20 px per 16 ms frame (measured)
VF = {"cur": 400.0, "want": 400.0, "off": 0.0, "hold": False}  # virtual (unbounded) finger x; real x = cur - off
def grip(x):  # finger down at mid-screen; remember the troop's world x there
    global fx, W0, gx0
    with MKL:
        sk.sendall(b"touch up\n"); sk.recv(64); sk.sendall(f"touch down 400 {FY}\n".encode()); sk.recv(64)
        VF.update(cur=400.0, want=400.0, off=0.0)
    fx = 400.0; W0 = x - lastdiv; gx0 = x
def streamer():  # 60 Hz finger: at most STEP px per frame; re-grip at the screen edge without stopping (the drag is relative)
    nxt = time.perf_counter()
    while True:
        nxt += 1 / 60; time.sleep(max(0, nxt - time.perf_counter()))
        if VF["hold"]: continue
        if VF.get("fn"): VF["want"] = VF["fn"](time.perf_counter())  # coached: the finger from Brian's line at every 60 Hz tick, not every ~65 ms loop step
        d = float(np.clip(VF["want"] - VF["cur"], -STEP, STEP))
        if abs(d) < 1: continue
        with MKL:
            new = VF["cur"] + d; real = new - VF["off"]
            if real < 15 or real > 785:
                sk.sendall(b"touch up\n"); sk.recv(64); sk.sendall(f"touch down 400 {FY}\n".encode()); sk.recv(64)
                VF["off"] = VF["cur"] - 400; real = new - VF["off"]
            sk.sendall(f"touch move {int(real)} {FY}\n".encode()); sk.recv(64); VF["cur"] = new
hold_used = 0.0
if pressed:  # keep the held finger; anchor its position to where the troop is now
    f = grab(); x0, _ = troop(f); dv0 = divider(f) or lastdiv; lastdiv = dv0
    x0 = 0.497 if x0 is None or (MOVES and COACHED) else x0; W0 = x0 - dv0 - (fx - 400) * RATIO / 800; gx0 = -9; print(f"after card: troop x {x0:.3f}, finger {fx:.0f}")
else: grip(0.497)  # the troop always starts at x 0.497
TH = []; GH = []; VIDEO_SPIKES = os.environ.get("VIDEO_SPIKES", "1") == "1"
def _deep_red(name):  # a red gate worse than -5 near the army: the video had already shot it blue (N13 last gate, N14 -80 at 13.5 s; video +75 with ~100
    try: return name.startswith("red") and float(name[3:]) < -5  # soldiers, ours -397 with ~20): dodge it even in the video's lane
    except ValueError: return False
FRZ = [0.0, -9.0, None]; HOLDPX = [None, None, 0.0, False]; LOCK = False; TGT = [None]  # TGT: the plan target (screen x) for the spike rule
def threat_watch():  # red gates / boss lanes / poison / spike pads, ~0.16 s per read with a gate in view: off the 50 Hz control loop
    while True:
        try:
            f_ = grab(); now = time.perf_counter(); th = AG.threats(f_, TROOP["top"], os.environ.get("BOSSGUARD", "1") == "1", LASTX[0], TROOP["hw"], TGT[0]); keep = []
            for l, r, nm in th:
                v = int(nm[3:]) if nm.startswith("red") and nm[3:].lstrip("-").isdigit() else None
                if v is not None:
                    GH.append((now, (l + r) / 2, v))
                    # a gate we are shooting up (the video walks through it once it turns blue, N13 middle gate): don't dodge it
                    if any(abs(c - (l + r) / 2) < 0.08 and now - 2.0 < t_ < now - 0.6 and v - v_ >= 8 for t_, c, v_ in GH): continue
                keep.append((l, r, nm))
            del GH[:-200]
            TH[:] = keep
        except Exception: TH.clear()
        time.sleep(0.05)
if MOVES and REDGUARD: threading.Thread(target=threat_watch, daemon=True).start()
threading.Thread(target=streamer, daemon=True).start(); threading.Thread(target=calibrate, daemon=True).start()
last_img = -1.0; missing = 0
import coach_live
PINS = PINS if MOVES else []
CO = [-1.0] if os.environ.get("COACH") else None  # never pauses or touches the game: the page only watches
STOPF = os.path.join("screens", "coach_stop")  # Coach page Stop (studio/coach.py): end here, still save the video
TMAX = max(63, CD["keys"][-1][0] + 1) if MOVES and CD.get("keys") else 63  # N14 lasts ~69 s: a fixed 63 s cap let go of the army 6 s before the end
while True:
    t = time.perf_counter() - t0
    if t > TMAX: break
    if os.path.exists(STOPF): print(f"stopped from the Coach page at {t:.1f}s"); break
    f = grab(); x, n = troop(f); dv = divider(f); act = ""
    if SYNC and abs(t - SYNC[0]) < SYNC[1] and mv.red_banner(f):  # the game's own clock: start detection drifts +-0.3 s (N14 banner 9.4-9.8 s), once only
        SYNCD = round(t - SYNC[0], 3); t0 += t - SYNC[0]; print(f"clock synced on the ENEMY AHEAD banner: {t - SYNC[0]:+.2f}s"); SYNC = None; t = time.perf_counter() - t0
    if SYNC2 and SYNC is None and abs(t - SYNC2[0]) < SYNC2[1] and mv.red_wall_low(f):  # once, after the banner sync
        SYNCD2 = round(t - SYNC2[0], 3); t0 += t - SYNC2[0]; print(f"clock synced on the key wall: {t - SYNC2[0]:+.2f}s"); SYNC2 = None; t = time.perf_counter() - t0
    tgt = target(t + LEAD + CLEAD) if MOVES and COACHED else target(t + LEAD + (OPENLEAD if t < 1.5 else 0))  # coached: the finger, ahead of Brian's line (where the army should be) by the game's reaction
    if DIVLOCK and t > 2.0: dv = None  # camera settles in the first ~1.5 s, then stays: later readings are army/boss white bits (L47)
    if dv is not None and (not DIVLOCK or abs(dv - lastdiv) < 0.05): lastdiv = dv  # army/boss white bits misread as the wall (L47 0.49, 0.87): the camera only pans slowly
    if CO and t - CO[0] >= 0.03:  # Coach page live pointer: battle clock (wall time of its start) and the army x, read-only
        CO[0] = t; coach_live.publish({"run": os.path.basename(out), "start": time.time() - t, "t": round(t, 3), "g": round(t + LEAD + TSHIFT - DELAY[0], 3), "troop": x, "div": lastdiv, "kx": KX})
    if MOVES and COACHED:  # Brian: his path only. The finger is set by the path and the clock alone; the army reading is only logged
        missing = 0 if x is not None else missing + 1
        if missing > 40: print(f"troop gone at {t:.1f}s"); break
        if not VF.get("fn"): VF["fn"] = lambda now: mv.coach_want(target(now - t0 + LEAD + CLEAD), W0, RATIO, LIM)  # W0 read at each call
        VF["hold"] = False; want = mv.coach_want(tgt, W0, RATIO, LIM)  # logged: the finger the 60 Hz thread aims at, at exactly t
        log.write(f"{t:.2f},{'' if x is None else round(x, 3)},{n},{float(np.clip(tgt, *LIM)):.3f},{'' if dv is None else round(dv, 3)},0.000,{want:.0f},{blue_area(f):.5f}\n"); log.flush()
        if t - last_img >= 0.2: last_img = t; cv2.imwrite(f"{out}/t{t:05.1f}.jpg", cv2.resize(f, (400, 640)), [cv2.IMWRITE_JPEG_QUALITY, 80])
        time.sleep(0.02); continue
    if x is None:
        missing += 1
        if MOVES: VF["want"] = 400 + (float(np.clip(tgt, *LIM)) - W0 + bias) * 800 / RATIO  # troop hidden (effects): keep playing the moves
        if missing > 40: print(f"troop gone at {t:.1f}s"); break
    else:
        missing = 0
        wnow = x - lastdiv; holding = False
        if AIM and tgt > 0.08 and not MOVES:
            bx = nearest_barrel_x(f, lastdiv)
            if bx is not None and abs((bx - lastdiv) - tgt) < 0.12: tgt = bx - lastdiv; act = "aim "
        if t < OPENAIM and tgt > 0.08 and not MOVES:  # opening: stand exactly under the visible barrel column (1, 3, 5), not the mapped guide spot
            bb = [b for b in boxes(f) if b[0] > lastdiv]
            if bb: tgt = min(bb, key=lambda b: -b[1])[0] + OPENOFF - lastdiv; act += "openaim "
        graw = tgt  # the guide's own position (before any rule)
        if MOVES:  # open loop through each move; one correction per hold, once the troop has settled there
            tgt = float(np.clip(tgt, *LIM))  # past the road edge the finger would only wind up and leave late
            if AGENT:
                A1.append(blue_area(f)); HOLDS = LIVE.holds()
                LIVE.observe(t, f, wnow / float(os.environ.get("AGENT_ROADW", "0.59")), A1[-1] / max(np.median(A1[:15]), 1e-5))
            gsh = t + LEAD + TSHIFT - DELAY[0]; SPK = next((w for w in HOLDW if w[0] <= gsh <= w[2]), None)  # N13: the video steps onto pad A ~1 s early
            LOCK = SPK is not None and gsh >= SPK[1]
            if SPK is None and any(a_ <= gsh <= b_ for a_, b_ in FIELDW): SPK = (0, 99, 0, 0); act += "field "  # plan only: no guard/fix/kick
            if LOCK: tgt = float(np.clip(KX * SPK[3] + XOFF, *LIM)); act += "spikehold "  # Brian: any left/right move on spikes kills
            TGT[0] = tgt + lastdiv
            FLD = SPK is not None and SPK[0] == 0  # in a spike-field window (not a planned hold): only still-red gates are dodged (N14 13.5 s -80)
            if REDGUARD and (not SPK or FLD):  # no guard at all around a planned spike hold: arrive at the video's x before the pads, then freeze
                lim = LIM if LIM[1] < 5 else [road_span(f)[0] - lastdiv + 0.06, road_span(f)[1] - lastdiv - 0.06]
                if not np.isnan(lim[0]):
                    tgt2, note = AG.guard(f, tgt, x, TROOP["hw"], lastdiv, lim, army_top=TROOP["top"], th=[z for z in TH if (not FLD or _deep_red(z[2])) and (not VIDEO_SPIKES or (z[2] not in ("spike", "onspike", "box") or (z[2] == "box" and any(a_ <= gsh <= b_ for a_, b_ in BOXW))) and (z[2] == "box" or (_deep_red(z[2]) or not (z[0] < TGT[0] + TROOP["hw"] and z[1] > TGT[0] - TROOP["hw"]))))])
                    # with a video, a threat in the lane the video itself stands in at this time is one it survives (it shoots the gate up
                    # or the hit is harmless there): no dodge (N13 18.45 s red-52, 22.2 s boss lane); dodge only where the video is clear  # with a video, where to stand at spikes
                    # comes from the video only (its holds); the guard's spike freeze snapped the finger to the troop reading (N13 13.0-13.7 s:
                    # 418 <-> 155 px four times) and the box dodge flickered (20.6-21.9 s: 7 nudges) where the video stands still
                    if note: tgt = tgt2; act += note
            mode = "plan" if LOCK else ("guard" if not SPK and not VIDEO_SPIKES and any(z[2] == "onspike" for z in TH) else None)
            if mode:  # the finger stays where the freeze began (following the noisy troop reading made 6-10 extra turns on N13 pads);
                SPK = SPK or [0, 0, 0]  # a planned hold always freezes at the video's x (N13: the guard's freeze on the pad behind kept
                if t - FRZ[1] > 0.3 or (mode == "plan" and FRZ[2] != mode): FRZ[0] = tgt; FRZ[2] = mode  # the army 0.15 left of the middle gate); no fixes/kicks
                FRZ[1] = t; tgt = FRZ[0]; FRZ[2] = mode  # still on the pad after the planned hold: stay where the plan put us (N13 16.8 s: +0.18 step)
            AH.append((t, blue_area(f)))
            for w in WAITS:
                if w[0] in WDONE or t + LEAD + TSHIFT - DELAY[0] < w[0]: continue
                old = [a for tt, a in AH if t - 2.5 < tt < t - 1.0]; now = [a for tt, a in AH if tt > t - 0.3]
                start = WDONE.setdefault(("s", w[0]), t)
                if (old and np.median(now) > 1.4 * np.percentile(old, 20)) or t - start > w[1]: WDONE[w[0]] = t - start; act += f"waitbarrel{t - start:.2f} "; break
                DELAY[0] = t + LEAD + TSHIFT - w[0]; tgt = float(np.clip(target(t + LEAD), *LIM)); act += "waitbarrel "; break
            if DELAY[0] > 0 and "waitbarrel " not in act and not SPK:  # after a barrel wait, run the plan faster until it is back on the
                DELAY[0] = max(0.0, DELAY[0] - (t - LT[0]) * CATCHUP)  # world clock (gates and pads arrive on time: a fixed delay desynced N12)
            LT[0] = t
            g = t + LEAD + TSHIFT - DELAY[0]; h = mv.hold_at(HOLDS, g)
            if h is not None and not SPK and not COACHED and h[0] not in FIXED and h[0] + LEAD + 0.15 < g < h[1] - 0.1:  # early: a short stop under a barrel can't wait 0.3 s
                if not NH or 0.67 < n / np.median(NH[-10:]) < 1.5: SEEN.append(wnow)  # blob merged with the blue gate (N2 14.6 s, n x2.8) or split by enemies (7.8 s, n /3) reads the troop 0.05-0.08 off: such fixes dragged it off the gate / crossbow barrel
                if len(SEEN) >= 2:
                    err = float(np.clip(KX * h[2] + XOFF, *LIM)) - float(np.median(SEEN)); FIXED.add(h[0]); SEEN.clear()
                    if abs(err) > 0.03: bias = float(np.clip(bias + err, -0.25, 0.25)); act = f"fix{err:+.3f} "
            elif h is None: SEEN.clear()
            NH.append(n)
            for k in [k for k in MP_.get("kicks", []) if k[0] <= g and tuple(k) not in KICKED and not SPK]:  # measured one-time slip (troop goes further than the finger), e.g. N2 6.1 s -0.14
                bias += KX * k[1]; KICKED.add(tuple(k)); act += f"kick{k[1]:+.2f} "
            if PREV[0] is not None and abs(tgt - PREV[0]) > 0.008 and not LOCK: DIR[0] = 1 if tgt > PREV[0] else -1  # 1e-4 caught KX calibration jitter at 0.1 s (N2: +12 px, troop moved, fix -0.019); 1e-3 let 0.001 plan jitter flip the 25 px backlash (N13 19.5 s)
            if DIR[0] and not DIR0[0]: DIR0[0] = DIR[0]
            PREV[0] = tgt  # BACKLASH (px): the game swallows the first finger px after a direction change (small moves undershoot)
            want = 400 + (tgt - W0 + bias) * 800 / RATIO + BACKLASH / 2 * (DIR[0] - DIR0[0])
            if LOCK:  # the finger px itself is frozen (bias, backlash or KX recalibration can't move it either); 'HOLD' marks it for the check
                if HOLDPX[0] is None or HOLDPX[1] != SPK[1]: HOLDPX[:] = [want, SPK[1], t, False]
                want = HOLDPX[0]; act += "HOLD "  # no slack before the first reversal: a fresh finger moves the troop at once (N2 first move overshot 0.017)
            if abs(x - gx0) < 0.01 and abs(fx - 400) > 80 and t < 3: grip(x); act += "regrip "
            VF["hold"] = False; VF["want"] = want; fx = VF["cur"] - VF["off"]; act += f"{want:.0f}"
            log.write(f"{t:.2f},{round(x, 3)},{n},{tgt:.3f},{round(lastdiv, 3) if DIVLOCK else '' if dv is None else round(dv, 3)},{bias:.3f},{act},{blue_area(f):.5f}\n"); log.flush()  # army size for tune.py
            if t - last_img >= 0.2: last_img = t; cv2.imwrite(f"{out}/t{t:05.1f}.jpg", f if AGENT else cv2.resize(f, (400, 640)), [cv2.IMWRITE_JPEG_QUALITY, 80])  # agent: full size, the map builder reads the numbers
            time.sleep(0.02); continue
        if WALL and t < WALLUNTIL and abs(tgt) < WALL:
            side = (1 if graw >= 0 else -1) if WALLGUIDE and abs(graw) > 0.02 else (1 if wnow >= 0 else -1)  # WALLGUIDE: the guide's side (L47 stands just right of it)
            tgt = WALL * side; act += "wall "  # stay on the side we are on (no dithering across the wall)  # never park under the white middle wall: its arrows are lost
        endp = t > ENDT
        if endp and tgt * ENDSIDE > 0.25: tgt = 0.65 * ENDSIDE; act += "park "  # end phase: pinned against the right wall like all guides, no jitter toward the enemy mass
        if DODGE and not endp:
            aw = os.environ.get("ARMYW") == "1"  # big armies (L46) are wider and taller than L36's
            hw = TROOP["hw"] if aw else 0.03; top = min(.66, TROOP["top"]) if aw else .66
            risk = [b for b in contact_risk(f, x, troop_top=top, half=hw) if b[1] > min(0.60, top - .06)]  # live box about to reach the troop: soldiers touching it die
            if DODGEGUIDE: risk = [b for b in risk if abs(graw + lastdiv - b[0]) > b[2] / 2 + 0.05]  # the guide stands under it: it breaks it in time, stay
            if risk:
                b = max(risk, key=lambda b: b[1]); side = 1 if x >= b[0] else -1
                tgt = (b[0] + side * (b[2] / 2 + hw + 0.05)) - lastdiv; act += "dodge "
        tgt = float(np.clip(tgt, *LIM))
        if CLAMP: tgt = float(np.clip(tgt, wv.min() - 0.03, wv.max() + 0.03)) if not endp else tgt  # never further out than the guide ever went
        if HOLDFROM < t < HOLDUNTIL and wnow > 0.08 and tgt < wnow - 0.06 and hold_used < (HOLDMAX if t < 10 else float(os.environ.get("HOLDLATE", HOLDMAX))) and barrel_ahead(f, x):  # guide leaves the barrel lane but our barrel still stands
            holding = True; hold_used += 0.04; act = "hold "
        elif wnow < 0.05: hold_used = 0.0
        if holding: pass  # stay put: finger not moved
        elif lastdiv is not None and not (t > ENDT) and (abs(tgt - (x - lastdiv)) < 0.08 or not WINDUP): bias = float(np.clip(bias + GAIN * (tgt - (x - lastdiv)), -0.25, 0.25))
        if abs(x - gx0) < 0.01 and abs(fx - 400) > 80 and t < 3: grip(x); act = "regrip "  # touch was dropped
        want = 400 + (tgt - W0 + bias) * 800 / RATIO
        VF["hold"] = holding; VF["want"] = want; fx = VF["cur"] - VF["off"]; act += f"{want:.0f}"
    log.write(f"{t:.2f},{'' if x is None else round(x, 3)},{n},{tgt:.3f},{'' if dv is None else round(dv, 3)},{bias:.3f},{act}\n"); log.flush()
    if t - last_img >= 0.2: last_img = t; cv2.imwrite(f"{out}/t{t:05.1f}.jpg", cv2.resize(f, (400, 640)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    time.sleep(0.02)
VF["fn"] = None; VF["hold"] = True  # the streamer stops before the finger lifts
mk("touch up")
if AGENT and MOVES: LIVE.close(out)
time.sleep(2); cv2.imwrite(f"{out}/end.jpg", grab()); time.sleep(1.5)  # the video shows the result screen too
nf = REC.end(); vt0 = round(REC.start - t0, 3) if nf else None  # battle time = video time + video_t0; guide clock = battle time + lead
if nf and isinstance(REC, DeviceRecorder):  # its start delay isn't known: find the intro card's end in the video, as the bot did live
    try: s = first_after(f"{out}/game.mp4", splash); vt0 = -round(s, 3) if s is not None else vt0
    except Exception as e: print("video sync failed:", e)
json.dump({"kx": KX, "xoff": XOFF, "moves": MOVES, "pins": len(PINS), "coach": os.environ.get("COACH"), "tl": os.environ.get("TL"),
           "video_t0": vt0, "video": type(REC).__name__ if nf else None, "lead": LEAD + TSHIFT, "start_after_tap": round(T0TAP, 3), "sync": SYNCD, "sync_wall": SYNCD2}, open(f"{out}/meta.json", "w"))
print("done"); os._exit(0)
