"""Export statistik do Excelu a CSV."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .match import MatchConfig, format_time


def _readable(stats: pd.DataFrame, shifts: pd.DataFrame, cfg: MatchConfig):
    names = {f"{side}:{p.number}": (cfg.team(side).name, p.number, p.name) for side, p in cfg.all_players()}
    st = stats.drop(columns=["player_key"]).copy()
    st.insert(st.columns.get_loc("odehraný_čas_s") + 1, "odehraný_čas", st["odehraný_čas_s"].map(format_time))
    sh = shifts.copy()
    sh["tým"] = sh["player_key"].map(lambda k: names.get(k, ("?",))[0])
    sh["číslo"] = sh["player_key"].map(lambda k: names.get(k, (None, None))[1])
    sh["hráč"] = sh["player_key"].map(lambda k: names.get(k, (None, None, k))[2])
    sh["začátek"] = sh["start"].map(format_time)
    sh["konec"] = sh["end"].map(format_time)
    sh = sh.rename(columns={"duration": "délka_s", "period": "třetina", "method": "metoda", "confidence": "jistota"})
    sh = sh[["tým", "číslo", "hráč", "třetina", "začátek", "konec", "délka_s", "metoda", "jistota"]]
    sh["délka_s"] = sh["délka_s"].round(1)
    sh["jistota"] = sh["jistota"].round(2)
    return st, sh


def to_excel_bytes(stats: pd.DataFrame, shifts: pd.DataFrame, tracks: pd.DataFrame, cfg: MatchConfig) -> bytes:
    st, sh = _readable(stats, shifts, cfg)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(
            {"položka": ["Zápas", "Datum", "Domácí", "Hosté"],
             "hodnota": [cfg.name, cfg.date or "", cfg.home.name, cfg.away.name]}
        ).to_excel(xw, sheet_name="Zápas", index=False)
        st.to_excel(xw, sheet_name="Hráči", index=False)
        sh.to_excel(xw, sheet_name="Střídání", index=False)
        tracks.to_excel(xw, sheet_name="Tracklety", index=False)
    return buf.getvalue()


def export_all(out_dir: str | Path, stats, shifts, tracks, cfg: MatchConfig) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st, sh = _readable(stats, shifts, cfg)
    paths = [out / "hraci.csv", out / "stridani.csv", out / "statistiky.xlsx"]
    st.to_csv(paths[0], index=False, encoding="utf-8-sig")
    sh.to_csv(paths[1], index=False, encoding="utf-8-sig")
    paths[2].write_bytes(to_excel_bytes(stats, shifts, tracks, cfg))
    return paths
