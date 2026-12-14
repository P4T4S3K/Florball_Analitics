"""Popis zápasu: týmy, soupisky, formace, třetiny. Načítání z YAML / CSV."""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml
from pydantic import BaseModel, Field, field_validator

from .config import AnalysisSettings

Side = Literal["home", "away"]


def parse_time(value: str | float | int | None) -> float | None:
    """'1:02:03', '12:30', '75.5' -> sekundy."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    parts = [float(p) for p in str(value).strip().split(":")]
    secs = 0.0
    for p in parts:
        secs = secs * 60 + p
    return secs


def format_time(seconds: float | None) -> str:
    if seconds is None or pd.isna(seconds):
        return ""
    seconds = max(0.0, float(seconds))
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class Player(BaseModel):
    name: str
    number: int
    line: str | None = None  # formace / pětka ("1", "2", ...); brankář bez formace
    position: str | None = None  # "G" = brankář, "D", "F" ...

    @field_validator("line", mode="before")
    @classmethod
    def _line_str(cls, v):
        if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "":
            return None
        v = str(v).strip()
        return v[:-2] if v.endswith(".0") else v

    @property
    def is_goalkeeper(self) -> bool:
        return (self.position or "").upper().startswith(("G", "B"))  # G / B(rankář)


class Team(BaseModel):
    name: str
    players: list[Player] = Field(default_factory=list)

    def player_by_number(self, number: int) -> Player | None:
        return next((p for p in self.players if p.number == number), None)


class Period(BaseModel):
    start: float  # čas ve videu [s]
    end: float

    @field_validator("start", "end", mode="before")
    @classmethod
    def _t(cls, v):
        return parse_time(v)


class MatchConfig(BaseModel):
    name: str
    date: str | None = None
    video: str
    home: Team
    away: Team
    period_length_min: float = 20.0
    periods: list[Period] = Field(default_factory=list)  # prázdné = celé video
    settings: AnalysisSettings = Field(default_factory=AnalysisSettings)

    def team(self, side: Side) -> Team:
        return self.home if side == "home" else self.away

    def player_key(self, side: Side, number: int) -> str:
        return f"{side}:{number}"

    def all_players(self) -> list[tuple[Side, Player]]:
        return [("home", p) for p in self.home.players] + [("away", p) for p in self.away.players]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MatchConfig":
        path = Path(path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        video = Path(raw["video"])
        if not video.is_absolute():
            raw["video"] = str((path.parent / video).resolve())
        for side in ("home", "away"):
            roster = raw[side].get("roster_csv")
            if roster:
                p = Path(roster)
                if not p.is_absolute():
                    p = path.parent / p
                raw[side]["players"] = [pl.model_dump() for pl in read_roster(p.read_text(encoding="utf-8"))]
                raw[side].pop("roster_csv")
        return cls.model_validate(raw)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), allow_unicode=True, sort_keys=False)


_COLS = {
    "name": ("name", "jmeno", "jméno", "hrac", "hráč", "player"),
    "number": ("number", "cislo", "číslo", "dres", "#", "no"),
    "line": ("line", "formace", "petka", "pětka", "lajna"),
    "position": ("position", "pozice", "post"),
}


def read_roster(text: str) -> list[Player]:
    """Soupiska z CSV (oddělovač , nebo ;). Sloupce: jméno, číslo, formace, pozice."""
    sep = ";" if text.count(";") > text.count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str).fillna("")
    rename = {}
    for col in df.columns:
        key = re.sub(r"\s+", "", col.strip().lower())
        for target, aliases in _COLS.items():
            if key in aliases:
                rename[col] = target
    df = df.rename(columns=rename)
    if "name" not in df or "number" not in df:
        raise ValueError("Soupiska musí obsahovat sloupce 'jméno' a 'číslo'.")
    players = []
    for _, r in df.iterrows():
        if not str(r["number"]).strip():
            continue
        players.append(
            Player(
                name=str(r["name"]).strip(),
                number=int(float(r["number"])),
                line=r.get("line") or None,
                position=(r.get("position") or None),
            )
        )
    return players
