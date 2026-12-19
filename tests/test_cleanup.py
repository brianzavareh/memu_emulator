import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "game_solutions" / "top_lords" / "guide"))
import cleanup  # noqa: E402


def test_cleanup_keeps_only_the_pass(tmp_path, monkeypatch):
    screens, videos, tl = tmp_path / "screens", tmp_path / "videos", tmp_path / "tl"
    for d in (screens, videos, tl / "tries"): d.mkdir(parents=True)
    for k, v in dict(SCREENS=str(screens), VIDEOS=str(videos), TL=str(tl)).items(): monkeypatch.setattr(cleanup, k, v)
    (tl / "breakout_13_nightmare.json").write_text(json.dumps({"run": "13002", "meta": {"guide": "abc"}}))
    (tl / "breakout_1_hard.json").write_text(json.dumps({"run": "1300"}))  # another stage's win is never touched
    (tl / "coach_13_nightmare.json").write_text("{}"); (tl / "edits_13_nightmare.json").write_text("{}")
    (tl / "tries" / "breakout_13_nightmare.try13001.json").write_text("{}")
    def run(name, files, meta=None):
        p = screens / name; p.mkdir()
        for f in files: (p / f).write_bytes(b"x" * 10)
        if meta: (p / "meta.json").write_text(json.dumps(meta))
    run("lvl36_run13001", ["log.csv", "t000.2.jpg"])                       # lost try of N13
    run("lvl36_run13002", ["log.csv", "end.jpg", "game.mp4", "t000.2.jpg"])  # the win
    run("lvl36_run13003", ["log.csv"], {"tl": "tries/breakout_13_hard"})     # hard 13: not this stage
    run("lvl36_run1300", ["log.csv"])                                       # stage 1's win
    run("lvl36_run14001", ["log.csv"])                                      # another stage
    (videos / "lvl13n_abc").mkdir(); (videos / "lvl13n_xyz").mkdir(); (videos / "lvl13n_xyz" / "v.mp4").write_bytes(b"v")
    gone = {os.path.relpath(p, tmp_path).replace(os.sep, "/") for p, _ in cleanup.plan(13, "nightmare")}
    assert gone == {"screens/lvl36_run13001", "screens/lvl36_run13002/t000.2.jpg", "tl/tries/breakout_13_nightmare.try13001.json", "videos/lvl13n_xyz"}
    cleanup.delete(cleanup.plan(13, "nightmare"))
    assert sorted(os.listdir(screens / "lvl36_run13002")) == ["end.jpg", "game.mp4", "log.csv"] and (videos / "lvl13n_abc").is_dir()
    assert cleanup.plan(14, "nightmare") == []  # not won: nothing goes
    for i in range(4):  # N14 tries: only the newest 2 keep their video
        run(f"lvl36_run1410{i}", ["log.csv", "game.mp4"]); os.utime(screens / f"lvl36_run1410{i}" / "game.mp4", (1000 + i, 1000 + i))
    cleanup.trim_videos(14, "nightmare", keep=2)
    assert [os.path.exists(screens / f"lvl36_run1410{i}" / "game.mp4") for i in range(4)] == [False, False, True, True]
    assert (screens / "lvl36_run14100" / "log.csv").exists() and (screens / "lvl36_run13002" / "game.mp4").exists()
