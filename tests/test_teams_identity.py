import numpy as np
import pandas as pd

from floorball_ai.features import color_feature
from floorball_ai.identity import assign_identities
from floorball_ai.jersey_ocr import vote
from floorball_ai.teams import default_role_map, cluster_summary, fit_team_clusters, summarize_tracks


def shirt(bgr, rng):
    img = np.zeros((40, 24, 3), np.uint8) + np.array(bgr, np.uint8)
    return np.clip(img + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)


def test_team_clustering_separates_colors():
    rng = np.random.default_rng(1)
    colors = {0: (200, 40, 30), 1: (30, 30, 210), 2: (240, 240, 240), 3: (20, 20, 20)}  # modrá, červená, bílá, černá
    rows, feats = [], []
    for tid in range(40):
        c = tid % 4
        for f in range(10):
            rows.append((f, f / 25, tid, 0, 0, 20, 60, 0.9))
            feats.append(color_feature(shirt(colors[c], rng)))
    det = pd.DataFrame(rows, columns=["frame", "t", "track_id", "x1", "y1", "x2", "y2", "conf"])
    labels, km = fit_team_clusters(np.stack(feats), 4)
    tracks = summarize_tracks(det, labels)
    truth = tracks.track_id % 4
    # každá skutečná barva odpovídá právě jednomu clusteru
    assert pd.crosstab(truth, tracks.cluster).astype(bool).sum(axis=1).eq(1).all()
    assert tracks.cluster.nunique() == 4
    summ = cluster_summary(tracks, km)
    assert set(default_role_map(summ).values()) >= {"home", "away"}


def test_vote():
    assert vote([(10, 0.9), (10, 0.8), (16, 0.3)])[0] == 10
    assert vote([(10, 0.9), (16, 0.85)])[0] is None  # nerozhodné
    assert vote([(77, 0.99)], allowed={10, 11})[0] is None
    assert vote([(10, 0.2)])[0] is None  # málo hlasů


def _tracks():
    return pd.DataFrame({
        "track_id": [1, 2, 3, 4, 5],
        "n_det": [100, 80, 50, 40, 30],
        "t_start": [0, 50, 10, 0, 0],
        "t_end": [40, 90, 30, 100, 100],
        "mean_h": 100.0,
        "sitting_share": [0, 0, 0, 0.9, 0],
        "cluster": [0, 0, 0, 0, 2],
        "cluster_share": 1.0,
    })


def test_assign_identities(match):
    ocr = {1: [(10, 0.9), (10, 0.8)], 2: [(10, 0.95)], 3: [(10, 0.99)], 4: [(11, 0.9)]}
    roles = {0: "home", 1: "away", 2: "referee"}
    out = assign_identities(_tracks(), roles, ocr, match).set_index("track_id")
    assert out.loc[1, "player_key"] == "home:10" and out.loc[1, "status"] == "identified"
    assert out.loc[2, "player_key"] == "home:10"  # nepřekrývá se s 1 -> spojeno
    assert out.loc[3, "status"] == "conflict"  # překryv s tracklety 1 se stejným číslem, slabší
    assert out.loc[4, "status"] == "bench"
    assert out.loc[5, "status"] == "ignored"
    manual = {3: "away:20", 1: "ignore"}
    out = assign_identities(_tracks(), roles, ocr, match, manual=manual).set_index("track_id")
    assert out.loc[3, "player_key"] == "away:20" and out.loc[3, "source"] == "manual"
    assert out.loc[1, "status"] == "ignored"
