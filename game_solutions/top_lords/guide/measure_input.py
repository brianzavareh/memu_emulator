# Measure input latency and troop max lateral speed in a live battle. Runs hold37.py's setup (monkey, retry, grip) then:
# A: one finger jump 400->640; B: back to 400 in 12 small steps (one per ~16 ms); C: one jump 400->160. Logs every frame.
import sys, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hold37.py")).read()
src = src[:src.index("last_img = -1.0; missing = 0")]
sys.argv = ["hold37.py", "999", "0.3", "0.05", "0", "-0.1", "60", "0.4", r"C:\Users\erfan\Downloads\Android_bot\videos\lvl36b\lvl36b_world.csv", "0", "60.5", "0.7", "3", "0"]
exec(compile(src, "hold37.py", "exec"))
rows = []
def rec(dur, tag):
    e = time.perf_counter() + dur
    while time.perf_counter() < e:
        f = grab(); ts = time.perf_counter() - t0; x, n = troop(f); dv = divider(f); rows.append((round(ts, 4), tag, x, dv))
def phase(tag, moves):
    ts = time.perf_counter() - t0
    for m in moves: mk(m); time.sleep(0.016) if len(moves) > 1 else None
    rows.append((round(ts, 4), tag + "_sent", None, None)); rec(1.2, tag)
rec(0.4, "idle")
def dash(tag, step, gap, frm, to):
    ts = time.perf_counter() - t0; n = int(abs(to - frm) / step); d = step if to > frm else -step
    for i in range(1, n + 1):
        mk(f"touch move {frm + d * i} 920")
        if gap: time.sleep(gap)
    ts2 = time.perf_counter() - t0
    rows.append((round(ts, 4), tag + "_sent", round(ts2, 4), None)); rec(0.7, tag)
x = 400
for step, gap in ((20, 0.016), (40, 0.016), (80, 0.016), (120, 0.016), (20, 0.0), (40, 0.0)):
    dash(f"R{step}g{int(gap*1000)}", step, gap, 400, 640); dash(f"L{step}g{int(gap*1000)}", step, gap, 640, 400)
mk("touch up")
open("C:/Users/erfan/AppData/Local/Temp/claude/s/082587584990/measure2.csv", "w").write("\n".join(",".join("" if v is None else str(v) for v in r) for r in rows))
print("frames", len(rows)); os._exit(0)
