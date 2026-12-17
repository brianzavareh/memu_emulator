import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "game_solutions", "top_lords", "guide"))
import moves


def _path(t):
    """Hold 0 until 2.0, move to +0.2 by 2.5, hold until 5.0, move to -0.1 by 6.0 (bend at 5.5), hold."""
    return np.interp(t, [0, 2.0, 2.5, 5.0, 5.5, 6.0, 9], [0, 0, 0.2, 0.2, 0.0, -0.1, -0.1])


def test_extract_finds_exact_moves_in_noisy_track():
    rng = np.random.default_rng(1); t = np.arange(0, 9, 1 / 30)
    x = _path(t) + rng.normal(0, 0.003, len(t))
    x[100] = 0.4; x[200:203] = np.nan  # tracker jump to a barrel icon, lost frames
    p = moves.extract(t, x)
    assert len(p["moves"]) == 2
    a, b = p["moves"]
    assert abs(a["t0"] - 2.0) < 0.07 and abs(a["t1"] - 2.5) < 0.07 and abs(a["x1"] - 0.2) < 0.006
    assert abs(b["t0"] - 5.0) < 0.07 and abs(b["t1"] - 6.0) < 0.07 and abs(b["x1"] + 0.1) < 0.006
    kt, kx = np.array(p["keys"]).T
    assert np.abs(np.interp(t, kt, kx) - _path(t)).max() < 0.03  # replay path matches the guide, bend included
    h = moves.hold_at(p["holds"], 3.5); assert h and abs(h[2] - 0.2) < 0.006  # holds are flat (no copied jitter)
    assert moves.hold_at(p["holds"], 2.25) is None


def test_feasible_starts_fast_moves_early():
    kt, kx = moves.feasible([0, 1.0, 1.1, 3], [0, 0, 0.3, 0.3], vmax=1.0)
    assert abs(kt[1] - 0.8) < 1e-9 and kt[2] == 1.1  # arrives on time, leaves 0.2 s earlier
