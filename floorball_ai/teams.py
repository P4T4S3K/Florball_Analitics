"""Rozpoznání týmů podle barvy dresu (KMeans nad barevnými rysy) a souhrn tracků."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

ROLES = ["home", "away", "home_gk", "away_gk", "referee", "ignore"]
ROLE_LABELS = {
    "home": "Domácí – hráč",
    "away": "Hosté – hráč",
    "home_gk": "Domácí – brankář",
    "away_gk": "Hosté – brankář",
    "referee": "Rozhodčí",
    "ignore": "Ignorovat (diváci, trenéři…)",
}


def fit_team_clusters(features: np.ndarray, n_clusters: int = 4, sample: int = 20000, seed: int = 0):
    """Vrátí (labels pro každou detekci, model)."""
    if len(features) == 0:
        return np.zeros(0, int), None
    k = max(1, min(n_clusters, len(features)))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(features), size=min(sample, len(features)), replace=False)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(features[idx])
    return km.predict(features), km


def summarize_tracks(det: pd.DataFrame, labels: np.ndarray, sitting_aspect: float = 1.3) -> pd.DataFrame:
    """Jeden řádek na track: délka, čas, převažující cluster (hlasování), podíl sedících detekcí."""
    d = det.copy()
    d["cluster"] = labels
    d["h"] = d["y2"] - d["y1"]
    d["sitting"] = (d["h"] / (d["x2"] - d["x1"]).clip(lower=1)) < sitting_aspect
    g = d.groupby("track_id")
    vote = (
        d.groupby(["track_id", "cluster"]).size().rename("n").reset_index()
        .sort_values(["track_id", "n"], ascending=[True, False])
        .drop_duplicates("track_id").set_index("track_id")
    )
    out = pd.DataFrame(
        {
            "n_det": g.size(),
            "t_start": g["t"].min(),
            "t_end": g["t"].max(),
            "mean_h": g["h"].mean(),
            "sitting_share": g["sitting"].mean(),
        }
    )
    out["cluster"] = vote["n"].index.map(vote["cluster"]).astype(int)
    out["cluster_share"] = (vote["n"] / out["n_det"]).values
    return out.reset_index()


def cluster_summary(tracks: pd.DataFrame, km) -> pd.DataFrame:
    """Přehled clusterů s orientační barvou dresu (pro UI)."""
    import cv2

    rows = []
    for c, grp in tracks.groupby("cluster"):
        color = "#888888"
        if km is not None:
            lab = np.clip(km.cluster_centers_[c][-3:] / 0.5 * 255, 0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(lab.reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
            color = "#{:02x}{:02x}{:02x}".format(int(bgr[2]), int(bgr[1]), int(bgr[0]))
        rows.append({"cluster": int(c), "tracks": len(grp), "detections": int(grp["n_det"].sum()), "color": color})
    return pd.DataFrame(rows).sort_values("detections", ascending=False).reset_index(drop=True)


def default_role_map(summary: pd.DataFrame) -> dict[int, str]:
    """Dva největší clustery = domácí a hosté, zbytek = ignorovat (uživatel upraví v UI)."""
    roles: dict[int, str] = {}
    for i, c in enumerate(summary["cluster"]):
        roles[int(c)] = "home" if i == 0 else "away" if i == 1 else "ignore"
    return roles


def role_side(role: str) -> str | None:
    if role.startswith("home"):
        return "home"
    if role.startswith("away"):
        return "away"
    return None
