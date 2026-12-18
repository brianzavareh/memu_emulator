import json
import numpy as np
from fastapi.testclient import TestClient

from studio import coach
from studio.server import app


def test_coach_stage_runs_pins(tmp_path, monkeypatch):
    game, screens, videos = tmp_path / "top_lords", tmp_path / "screens", tmp_path / "videos"
    (game / "timelines").mkdir(parents=True); (videos / "lvl15n_abc").mkdir(parents=True)
    (game / "guides.json").write_text(json.dumps({"_note": "x", "nightmare 15": ["abc"]}))
    (videos / "lvl15n_abc" / "moves.json").write_text(json.dumps({"keys": [[0, 0.0], [5, 0.2], [30, 0.2]], "holds": []}))
    run = screens / "lvl36_run15001"; run.mkdir(parents=True)
    # t, troop x, n, target world x, divider, bias, act, army: target = 0.8 x the move list
    run.joinpath("log.csv").write_text("".join(f"{t:.2f},{0.5 + 0.16 * t / 5:.3f},100,{0.8 * 0.2 * t / 5:.3f},0.5,0,x,0.01\n" for t in np.arange(0.1, 5, 0.1)))
    run.joinpath("t001.0.jpg").write_bytes(b"jpg")
    for k, v in dict(GAME=game, SCREENS=screens, VIDEOS=videos).items(): monkeypatch.setattr(coach, k, v)
    c = TestClient(app)
    assert c.get("/api/coach/stages").json() == [{"stage": 15, "difficulty": "nightmare", "won": False, "moves": True, "edited": False, "accepted": 0}]
    s = c.get("/api/coach/stage/nightmare/15").json()
    assert s["guide"] == "abc" and [r["name"] for r in s["runs"]] == ["lvl36_run15001"]
    r = c.get("/api/coach/runs/lvl36_run15001", params={"stage": 15, "d": "nightmare"}).json()
    assert abs(r["kx"] - 0.8) < 0.01 and r["frames"] == [1.0] and r["rows"][0][3] == 0.5
    assert c.get("/api/coach/runs/lvl36_run15001/t001.0.jpg").content == b"jpg"
    assert c.get("/api/coach/runs/lvl36_run15001/..%2Fx.jpg").status_code in (400, 404)
    f = game / "timelines" / "coach_15_nightmare.json"
    assert c.put("/api/coach/stage/nightmare/15/keys", json={"keys": [[0, 0], [0, 1]]}).status_code == 400  # times must increase
    assert c.put("/api/coach/stage/nightmare/15/keys", json={"keys": [[0, 0.0], [4, -0.1], [30, -0.1]], "stops": [4]}).json()["ok"]
    cl = coach.coach_live; cl.save_pin(str(f), 10.0, 1.0, 0.3)  # a live nudge on top of Brian's path
    s = c.get("/api/coach/stage/nightmare/15").json()
    assert s["video_keys"][1] == [5, 0.2] and s["stops"] == [4.0] and abs(np.interp(10.5, *np.array(s["keys"]).T) - 0.3) < 1e-6
    assert c.post("/api/coach/stage/nightmare/15/accept", json={"until": 6, "run": "lvl36_run15001"}).json()["version"] == 1
    d = json.loads(f.read_text())
    assert d["accepted_until"] == 6 and d["stops"] == [] and d["versions"][0]["keys"] == d["keys"]
    assert c.get("/api/coach/stages").json()[0]["accepted"] == 6


def test_live_pauses_at_pins_and_on_request(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); (tmp_path / "screens").mkdir()
    cl = coach.coach_live
    co = cl.Coach([{"t0": 2.0, "t1": 3.0, "x": 0.1}], live=True)
    assert not co.want_pause(1.9) and co.want_pause(2.03) and not co.want_pause(2.1)
    cl.write_json(cl.CTL, {"seq": 1, "cmd": "pause"})
    assert co.want_pause(2.2) and not co.want_pause(2.3)
    f = str(tmp_path / "coach.json")
    cl.save_pin(f, 2.05, 1.0, -0.2); cl.save_pin(f, 6.0, 1.0, 0.3)
    assert json.load(open(f))["pins"] == [{"t0": 2.05, "t1": 3.05, "x": -0.2}, {"t0": 6.0, "t1": 7.0, "x": 0.3}]
