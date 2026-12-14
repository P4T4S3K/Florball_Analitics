import numpy as np
import pandas as pd

from floorball_ai.config import AnalysisSettings
from floorball_ai.match import Period
from floorball_ai.shifts import (
    apply_shift_corrections, clip_to_periods, compute_shifts, merge_observations, player_stats,
)


def obs(key, start, end, step=1.0, holes=()):
    ts = np.arange(start, end, step)
    for a, b in holes:
        ts = ts[(ts < a) | (ts > b)]
    return pd.DataFrame({"player_key": key, "t": ts})


def test_merge_observations_bridges_short_gaps():
    ts = np.r_[np.arange(0, 30), np.arange(45, 60), np.arange(120, 150)]
    assert merge_observations(ts, gap=20) == [(0, 59), (120, 149)]


def test_clip_to_periods():
    per = [Period(start=0, end=100), Period(start=200, end=300)]
    assert clip_to_periods([(50, 250)], per) == [(50, 100, 1), (200, 250, 2)]


def test_individual_goalkeeper_full_period(match):
    match.periods = [Period(start=0, end=600)]
    o = obs("home:1", 0, 600, step=2, holes=[(100, 115)])  # krátký výpadek ze záběru
    sh = compute_shifts(o, match, AnalysisSettings(), 600)
    g = sh[sh.player_key == "home:1"]
    assert len(g) == 1 and g.duration.iloc[0] > 590


def test_line_rotation(match):
    """Pětky se střídají po 60 s; každý hráč je vidět jen občas (sledující kamera)."""
    rng = np.random.default_rng(0)
    rows = []
    for k in range(10):
        line = ["10", "11", "12", "13", "14"] if k % 2 == 0 else ["20", "21", "22", "23", "24"]
        for t in np.arange(k * 60, k * 60 + 58, 1.0):
            for n in line:
                if rng.random() < 0.35:
                    rows.append((f"home:{n}", t))
    o = pd.DataFrame(rows, columns=["player_key", "t"])
    s = AnalysisSettings()
    sh = compute_shifts(o, match, s, 600)
    p10 = sh[sh.player_key == "home:10"].sort_values("start")
    assert len(p10) == 5
    assert all(sh.method[sh.player_key == "home:10"] == "formace")
    assert abs(p10.duration.sum() - 300) < 40
    p20 = sh[sh.player_key == "home:20"]
    # pětky se nepřekrývají
    for a in p10.itertuples():
        for b in p20.itertuples():
            assert min(a.end, b.end) - max(a.start, b.start) < s.line_bin_s * 3
    stats = player_stats(sh, match)
    assert stats.set_index("player_key").loc["home:10", "střídání"] == 5


def test_corrections(match):
    o = obs("home:1", 0, 100)
    sh = compute_shifts(o, match, AnalysisSettings(), 100)
    start = float(sh.start.iloc[0])
    sh2 = apply_shift_corrections(sh, [
        {"kind": "shift_delete", "player_key": "home:1", "start": start},
        {"kind": "shift_add", "player_key": "home:10", "start": 10, "end": 50, "period": 1},
    ])
    assert list(sh2.player_key) == ["home:10"] and sh2.duration.iloc[0] == 40
