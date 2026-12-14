"""MVP 2: přiřazení tracků (trackletů) ke konkrétním hráčům ze soupisky.

Tracklet → (tým podle barvy dresu) + (číslo z OCR) → hráč. Více trackletů stejného hráče
se tím přirozeně spojí. Ruční opravy mají vždy přednost.
"""
from __future__ import annotations

import pandas as pd

from .jersey_ocr import vote
from .match import MatchConfig
from .teams import role_side

IGNORE = "ignore"


def _allowed_numbers(match: MatchConfig, side: str, goalkeeper: bool) -> set[int] | None:
    players = [p for p in match.team(side).players if p.is_goalkeeper == goalkeeper]
    return {p.number for p in players} or None


def assign_identities(
    tracks: pd.DataFrame,
    role_map: dict[int, str],
    ocr_readings: dict[int, list],
    match: MatchConfig,
    manual: dict[int, str] | None = None,
    ocr_min_score: float = 0.6,
    bench_sitting_share: float = 0.6,
    overlap_tolerance_s: float = 2.0,
) -> pd.DataFrame:
    """Vrátí tracks rozšířené o: role, side, number, ocr_score, ocr_conf, player_key, source, status.

    manual: track_id -> "home:10" | "ignore" | "home" / "away" (jen tým, bez hráče)
    status: identified | team_only | bench | ignored | conflict
    """
    manual = manual or {}
    out = tracks.copy()
    cols = {k: [] for k in ("role", "side", "number", "ocr_score", "ocr_conf", "player_key", "source", "status")}

    for r in out.itertuples(index=False):
        tid = int(r.track_id)
        role = role_map.get(int(r.cluster), IGNORE)
        side = role_side(role)
        gk = role.endswith("_gk")
        number, score, conf = None, 0.0, 0.0
        if side:
            allowed = _allowed_numbers(match, side, gk)
            number, score, conf, _ = vote(ocr_readings.get(tid, []), allowed, ocr_min_score)
            if number is None and gk and allowed and len(allowed) == 1:
                number, conf = next(iter(allowed)), 0.5  # jediný brankář na soupisce
        key = f"{side}:{number}" if side and number is not None else None
        source = "auto"
        if role == IGNORE or role == "referee":
            status = "ignored"
        elif side is None:
            status = "ignored"
        elif r.sitting_share > bench_sitting_share:
            status = "bench"
            key = None
        else:
            status = "identified" if key else "team_only"

        m = manual.get(tid)
        if m:
            source = "manual"
            if m == IGNORE:
                status, key = "ignored", None
            elif ":" in m:
                key = m
                side, num = m.split(":")
                number, status = int(num), "identified"
            elif m in ("home", "away"):
                side, key, number, status = m, None, None, "team_only"

        for k, v in zip(cols, (role, side, number, score, conf, key, source, status)):
            cols[k].append(v)

    for k, v in cols.items():
        out[k] = v
    out["number"] = out["number"].astype("Int64")
    return _resolve_conflicts(out, overlap_tolerance_s)


def _resolve_conflicts(tracks: pd.DataFrame, tol: float) -> pd.DataFrame:
    """Hráč nemůže být ve stejný čas ve dvou trackletech: slabší přiřazení se zruší."""
    tracks = tracks.copy()
    ident = tracks[tracks["status"] == "identified"]
    for key, grp in ident.groupby("player_key"):
        if len(grp) < 2:
            continue
        # silnější první: ruční > automatické, pak skóre OCR
        grp = grp.assign(_prio=(grp["source"] == "manual").astype(int) * 1e6 + grp["ocr_score"])
        grp = grp.sort_values("_prio", ascending=False)
        kept: list[tuple[float, float]] = []
        for idx, r in grp.iterrows():
            clash = any(min(r.t_end, e) - max(r.t_start, s) > tol for s, e in kept)
            if clash and r.source != "manual":
                tracks.loc[idx, ["status", "player_key"]] = ["conflict", None]
            else:
                kept.append((r.t_start, r.t_end))
    return tracks
