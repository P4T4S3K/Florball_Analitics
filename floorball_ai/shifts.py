"""Odhad času na hřišti a střídání.

Sledující kamera nevidí celé hřiště, proto "hráč není v záběru" ≠ "hráč je na střídačce".
Postup:
  * individuálně: výskyty hráče se spojí do intervalů, mezery do `gap_tolerance` se překlenou;
  * po formacích (pětkách): pětka je na hřišti, když je v okolním okně vidět dostatečný podíl
    jejích členů; v každém okamžiku je na hřišti nejvýše jedna pětka daného týmu.
    Hráč formace pak dostane směny své pětky (pokud byl během směny aspoň jednou viděn).
  * vše se ořízne na třetiny.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

from .config import AnalysisSettings
from .match import MatchConfig, Period

Interval = tuple[float, float]


def merge_observations(times: np.ndarray, gap: float, pad: float = 0.0) -> list[Interval]:
    """Seřazené časy výskytů -> intervaly (mezery <= gap se spojí)."""
    if len(times) == 0:
        return []
    times = np.sort(np.asarray(times, float))
    out = []
    start = prev = times[0]
    for t in times[1:]:
        if t - prev > gap:
            out.append((start - pad, prev + pad))
            start = t
        prev = t
    out.append((start - pad, prev + pad))
    return out


def merge_intervals(intervals: list[Interval], gap: float = 0.0) -> list[Interval]:
    if not intervals:
        return []
    iv = sorted(intervals)
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def clip_to_periods(intervals: list[Interval], periods: list[Period], min_len: float = 0.0):
    """Vrací [(start, end, číslo_třetiny)]."""
    out = []
    for s, e in intervals:
        for i, p in enumerate(periods, start=1):
            cs, ce = max(s, p.start), min(e, p.end)
            if ce - cs >= max(min_len, 1e-9):
                out.append((cs, ce, i))
    return out


def line_presence(
    obs: dict[str, np.ndarray], members: list[str], t0: float, t1: float, bin_s: float, window_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pro časové biny vrátí podíl členů pětky viděných v okně ±window/2."""
    bins = np.arange(t0, t1 + bin_s, bin_s)
    seen = np.zeros((len(members), len(bins)), bool)
    half = window_s / 2
    for i, m in enumerate(members):
        ts = np.sort(obs.get(m, np.zeros(0)))
        if len(ts) == 0:
            continue
        lo = np.searchsorted(ts, bins - half, side="left")
        hi = np.searchsorted(ts, bins + half, side="right")
        seen[i] = hi > lo
    return bins, seen.mean(axis=0) if len(members) else np.zeros(len(bins))


def _mask_to_intervals(bins: np.ndarray, mask: np.ndarray, bin_s: float) -> list[Interval]:
    out, start = [], None
    for t, m in zip(bins, mask):
        if m and start is None:
            start = t
        elif not m and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, bins[-1] + bin_s))
    return out


def compute_shifts(
    observations: pd.DataFrame,
    match: MatchConfig,
    settings: AnalysisSettings,
    video_duration: float,
    obs_step: float = 0.0,
) -> pd.DataFrame:
    """observations: sloupce player_key, t (jeden řádek = hráč viděn v čase t).

    Vrací směny: player_key, start, end, duration, period, method, confidence.
    """
    periods = match.periods or [Period(start=0, end=video_duration)]
    t0, t1 = min(p.start for p in periods), max(p.end for p in periods)
    obs = {k: g["t"].to_numpy() for k, g in observations.groupby("player_key")} if len(observations) else {}
    gap, bin_s = settings.gap_tolerance_s, settings.line_bin_s
    pad = obs_step / 2

    rows = []

    def add(key: str, ivs, method: str):
        ts = np.sort(obs.get(key, np.zeros(0)))
        for s, e, per in clip_to_periods(ivs, periods, settings.min_shift_s):
            # jistota = podíl binů směny, ve kterých byl hráč skutečně viděn
            nb = max(1, int(math.ceil((e - s) / bin_s)))
            hit = np.unique(((ts[(ts >= s) & (ts <= e)] - s) // bin_s).astype(int)).size
            rows.append((key, s, e, e - s, per, method, min(1.0, hit / nb * 3)))

    for side in ("home", "away"):
        team = match.team(side)
        lines: dict[str, list[str]] = defaultdict(list)
        for p in team.players:
            if p.line and not p.is_goalkeeper:
                lines[p.line].append(f"{side}:{p.number}")

        # 1) formace
        line_names = sorted(lines)
        if line_names:
            supports = []
            for ln in line_names:
                bins, sup = line_presence(obs, lines[ln], t0, t1, bin_s, settings.line_window_s)
                supports.append(sup)
            sup = np.vstack(supports)
            active = sup >= settings.line_min_support
            # nejvýše jedna pětka naráz: vyhrává nejvyšší podpora
            best = np.argmax(np.where(active, sup, -1), axis=0)
            any_active = active.any(axis=0)
            for li, ln in enumerate(line_names):
                mask = any_active & (best == li)
                ivs = merge_intervals(_mask_to_intervals(bins, mask, bin_s), gap=min(gap, 10.0))
                for key in lines[ln]:
                    ts = obs.get(key, np.zeros(0))
                    mine = [(s, e) for s, e in ivs if np.any((ts >= s - gap) & (ts <= e + gap))]
                    if mine:
                        add(key, mine, "formace")
                    else:  # formace se nepodařilo zachytit -> záložně individuálně
                        add(key, merge_observations(ts, gap, pad), "individuálně")

        # 2) hráči bez formace (brankáři, nezařazení)
        in_lines = {k for ks in lines.values() for k in ks}
        for p in team.players:
            key = f"{side}:{p.number}"
            if key in in_lines:
                continue
            add(key, merge_observations(obs.get(key, np.zeros(0)), gap, pad), "individuálně")

    return pd.DataFrame(rows, columns=["player_key", "start", "end", "duration", "period", "method", "confidence"])


def apply_shift_corrections(shifts: pd.DataFrame, corrections: list[dict]) -> pd.DataFrame:
    """Ruční opravy: {"kind": "shift_delete", "player_key", "start"} / {"kind": "shift_add", ...}."""
    df = shifts.copy()
    for c in corrections:
        if c["kind"] == "shift_delete":
            m = (df["player_key"] == c["player_key"]) & ((df["start"] - c["start"]).abs() < 1.0)
            df = df[~m]
        elif c["kind"] == "shift_add":
            s, e = float(c["start"]), float(c["end"])
            df = pd.concat(
                [df, pd.DataFrame([{
                    "player_key": c["player_key"], "start": s, "end": e, "duration": e - s,
                    "period": c.get("period", 0), "method": "ručně", "confidence": 1.0,
                }])],
                ignore_index=True,
            )
    return df.sort_values(["player_key", "start"]).reset_index(drop=True)


def player_stats(shifts: pd.DataFrame, match: MatchConfig) -> pd.DataFrame:
    rows = []
    for side, p in match.all_players():
        key = f"{side}:{p.number}"
        s = shifts[shifts["player_key"] == key]
        toi = float(s["duration"].sum())
        rows.append({
            "player_key": key,
            "tým": match.team(side).name,
            "číslo": p.number,
            "hráč": p.name,
            "formace": p.line or "",
            "pozice": p.position or "",
            "odehraný_čas_s": round(toi, 1),
            "střídání": int(len(s)),
            "průměrné_střídání_s": round(toi / len(s), 1) if len(s) else 0.0,
            "jistota": round(float((s["confidence"] * s["duration"]).sum() / toi), 2) if toi else 0.0,
        })
    return pd.DataFrame(rows)
