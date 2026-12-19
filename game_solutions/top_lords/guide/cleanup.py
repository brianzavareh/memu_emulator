"""Free disk space once a stage is won (Brian: keep only what replays the pass, plus one video of it).

Kept: the winning run folder (log.csv, end.jpg, game.mp4, meta.json; its picture frames go), the stage's timelines
(breakout_<s>_<d>.*, coach_, edits_) and the winning guide's download folder. Dropped: every other run folder of the
stage, its try files (timelines/[tries/]breakout_<s>_<d>.try*.json) and the other guide downloads of the stage.
Runs auto.py calls this after a VICTORY; for stages won earlier, list first:

    python cleanup.py            # dry run: what would go for every won stage, and the space freed
    python cleanup.py 13 nightmare --delete
"""
import glob, json, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.dirname(HERE); ROOT = os.path.dirname(os.path.dirname(GAME))
SCREENS = os.path.join(ROOT, "screens"); VIDEOS = os.path.join(os.path.dirname(ROOT), "videos"); TL = os.path.join(GAME, "timelines")
OTHER = {"hard": "nightmare", "nightmare": "hard"}


def won(stage, d):
    f = os.path.join(TL, f"breakout_{stage}_{d}.json")
    return json.load(open(f)) if os.path.exists(f) else None


def known_stages():
    """Stage numbers that have any data: an old run name is read with the longest of these that fits."""
    s = {int(m.group(1)) for p in os.listdir(TL) for m in [re.match(r"(?:breakout|coach|edits)_(\d+)_", p)] if m}
    if os.path.isdir(VIDEOS): s |= {int(m.group(1)) for p in os.listdir(VIDEOS) for m in [re.match(r"lvl(\d+)[hn]_", p)] if m}
    return s


def run_owner(name, stages):
    """(stage, difficulty or None) of a run folder lvl36_run<stage><try, 3+ digits>; meta.json "tl" names both (new runs)."""
    m = os.path.join(SCREENS, name, "meta.json")
    try:
        tl = json.load(open(m)).get("tl") or ""; k = re.search(r"breakout_(\d+)_(hard|nightmare)", tl)
        if k: return int(k.group(1)), k.group(2)
    except (OSError, ValueError): pass
    digits = name[len("lvl36_run"):]
    fits = [s for s in stages if digits.startswith(str(s)) and len(digits) - len(str(s)) >= 3]
    return (max(fits, key=lambda s: len(str(s))), None) if fits else (None, None)


def plan(stage, d):
    """[(path, bytes)] to delete for a won stage. Empty if it isn't won."""
    w = won(stage, d)
    if not w: return []
    keep_runs = {f"lvl36_run{won(s, dd).get('run')}" for s, dd in won_stages()}  # any stage's winning run
    other_open = not won(stage, OTHER[d]) and glob.glob(os.path.join(VIDEOS, f"lvl{stage}{OTHER[d][0]}_*"))  # the other difficulty is being worked on
    out, stages = [], known_stages()
    for p in sorted(glob.glob(os.path.join(SCREENS, "lvl36_run*"))):
        if not os.path.isdir(p): continue
        name = os.path.basename(p); s, dd = run_owner(name, stages)
        if s != stage or (dd and dd != d) or (dd is None and other_open): continue
        if name == f"lvl36_run{w.get('run')}":  # the winning run: its game video replaces the picture frames (older wins have none: keep them)
            if os.path.exists(os.path.join(p, "game.mp4")): out += [(f, os.path.getsize(f)) for f in glob.glob(os.path.join(p, "t*.jpg"))]
        elif name not in keep_runs: out.append((p, size(p)))
    for f in glob.glob(os.path.join(TL, f"breakout_{stage}_{d}.try*.json")) + glob.glob(os.path.join(TL, "tries", f"breakout_{stage}_{d}.try*.json")):
        out.append((f, os.path.getsize(f)))
    gid = (w.get("meta") or {}).get("guide")
    if gid:  # other guide downloads of this stage (the winning one is what replays the pass)
        for p in glob.glob(os.path.join(VIDEOS, f"lvl{stage}{d[0]}_*")):
            if os.path.isdir(p) and os.path.basename(p) != f"lvl{stage}{d[0]}_{gid}": out.append((p, size(p)))
    return out


def size(p):
    return sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(p) for f in fs) if os.path.isdir(p) else os.path.getsize(p)


def delete(items):
    for p, _ in items:
        try: shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
        except OSError as e: print("cleanup: could not delete", p, e)
    return sum(b for _, b in items)


def trim_videos(stage, d, keep=20):
    """After each try: game videos (~35 MB a run) only for the stage's newest `keep` runs; older runs keep log and pictures."""
    stages = known_stages() | {stage}; w = won(stage, d) or {}; vids = []
    for p in glob.glob(os.path.join(SCREENS, "lvl36_run*", "game.mp4")):
        name = os.path.basename(os.path.dirname(p)); s, dd = run_owner(name, stages)
        if s == stage and dd in (d, None) and name != f"lvl36_run{w.get('run')}": vids.append(p)
    for p in sorted(vids, key=os.path.getmtime)[:-keep] if len(vids) > keep else []:
        try: os.remove(p)
        except OSError as e: print("cleanup: could not delete", p, e)


def after_win(stage, d):
    """auto.py: the stage was just won."""
    freed = delete(plan(stage, d)); print(f"cleanup: freed {freed / 1e6:.0f} MB for {d} {stage}", flush=True)


def won_stages():
    return sorted({(int(m.group(1)), m.group(2)) for f in os.listdir(TL) for m in [re.fullmatch(r"breakout_(\d+)_(hard|nightmare)\.json", f)] if m})


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--delete"]
    todo = [(int(a[0]), a[1])] if len(a) >= 2 else won_stages()
    total = 0
    for s, d in todo:
        items = plan(s, d); b = sum(x[1] for x in items); total += b
        runs = sum(1 for p, _ in items if os.path.basename(p).startswith("lvl36_run")); frames = sum(1 for p, _ in items if p.endswith(".jpg"))
        tries = sum(1 for p, _ in items if ".try" in p); guides = sum(1 for p, _ in items if os.path.basename(p).startswith("lvl") and VIDEOS in p)
        print(f"{d} {s}: {b / 1e6:.0f} MB  ({runs} run folders, {frames} winning-run frames, {tries} try files, {guides} other guide downloads)")
        if "--delete" in sys.argv: delete(items)
    print(f"total {total / 1e6:.0f} MB" + ("" if "--delete" in sys.argv else "  (dry run: nothing deleted)"))
