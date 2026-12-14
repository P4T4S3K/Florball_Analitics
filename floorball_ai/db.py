"""Úložiště: SQLite přes SQLAlchemy (schéma přenositelné na PostgreSQL)."""
from __future__ import annotations

import datetime as dt
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, delete, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .config import data_dir


class Base(DeclarativeBase):
    pass


def _now():
    return dt.datetime.now()


class Match(Base):
    __tablename__ = "match"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    date: Mapped[str | None] = mapped_column(String(20), nullable=True)
    video_path: Mapped[str] = mapped_column(Text)
    workdir: Mapped[str] = mapped_column(Text)
    config_yaml: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(30), default="nový")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


class Player(Base):
    __tablename__ = "player"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id", ondelete="CASCADE"), index=True)
    key: Mapped[str] = mapped_column(String(20))  # "home:10"
    side: Mapped[str] = mapped_column(String(10))
    team_name: Mapped[str] = mapped_column(String(100))
    name: Mapped[str] = mapped_column(String(100))
    number: Mapped[int] = mapped_column(Integer)
    line: Mapped[str | None] = mapped_column(String(10), nullable=True)
    position: Mapped[str | None] = mapped_column(String(10), nullable=True)


class Tracklet(Base):
    __tablename__ = "tracklet"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id", ondelete="CASCADE"), index=True)
    track_id: Mapped[int] = mapped_column(Integer)
    n_det: Mapped[int] = mapped_column(Integer)
    t_start: Mapped[float] = mapped_column(Float)
    t_end: Mapped[float] = mapped_column(Float)
    cluster: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(20))
    side: Mapped[str | None] = mapped_column(String(10), nullable=True)
    number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ocr_score: Mapped[float] = mapped_column(Float, default=0.0)
    ocr_conf: Mapped[float] = mapped_column(Float, default=0.0)
    player_key: Mapped[str | None] = mapped_column(String(20), nullable=True)
    source: Mapped[str] = mapped_column(String(10))
    status: Mapped[str] = mapped_column(String(20))


class Shift(Base):
    __tablename__ = "shift"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id", ondelete="CASCADE"), index=True)
    player_key: Mapped[str] = mapped_column(String(20))
    start: Mapped[float] = mapped_column(Float)
    end: Mapped[float] = mapped_column(Float)
    duration: Mapped[float] = mapped_column(Float)
    period: Mapped[int] = mapped_column(Integer)
    method: Mapped[str] = mapped_column(String(20))
    confidence: Mapped[float] = mapped_column(Float)


class Correction(Base):
    __tablename__ = "correction"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("match.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(30))  # cluster_role | track_assign | shift_add | shift_delete
    payload: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_now)


@lru_cache(maxsize=4)
def _sessionmaker(url: str):
    engine = create_engine(url, future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def db_url(path: Path | None = None) -> str:
    return f"sqlite:///{path or data_dir() / 'floorball.db'}"


def session(url: str | None = None) -> Session:
    return _sessionmaker(url or db_url())()


# --- pomocné funkce -------------------------------------------------------

def list_matches(s: Session) -> list[Match]:
    return list(s.scalars(select(Match).order_by(Match.created_at.desc())))


def add_correction(s: Session, match_id: int, kind: str, payload: dict) -> None:
    s.add(Correction(match_id=match_id, kind=kind, payload=payload))
    s.commit()


def corrections(s: Session, match_id: int, kind: str | None = None) -> list[dict]:
    q = select(Correction).where(Correction.match_id == match_id).order_by(Correction.id)
    if kind:
        q = q.where(Correction.kind == kind)
    return [{"kind": c.kind, **c.payload, "_id": c.id} for c in s.scalars(q)]


def delete_correction(s: Session, correction_id: int) -> None:
    s.execute(delete(Correction).where(Correction.id == correction_id))
    s.commit()


def replace_rows(s: Session, model, match_id: int, df: pd.DataFrame) -> None:
    s.execute(delete(model).where(model.match_id == match_id))
    cols = {c.name for c in model.__table__.columns} - {"id"}
    for rec in df.to_dict("records"):
        clean = {k: (None if pd.isna(v) else v) for k, v in rec.items() if k in cols}
        s.add(model(match_id=match_id, **clean))
    s.commit()


def table(s: Session, model, match_id: int) -> pd.DataFrame:
    rows = s.scalars(select(model).where(model.match_id == match_id)).all()
    cols = [c.name for c in model.__table__.columns]
    return pd.DataFrame([{c: getattr(r, c) for c in cols} for r in rows], columns=cols)


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
