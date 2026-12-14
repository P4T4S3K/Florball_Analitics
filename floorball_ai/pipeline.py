"""Orchestrace analýzy zápasu: detekce → týmy → OCR → identita → střídání."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from . import db
from .config import data_dir
from .detect_track import run_detection_tracking
from .identity import assign_identities
from .jersey_ocr import ocr_available, read_track_numbers
from .match import MatchConfig
from .shifts import apply_shift_corrections, compute_shifts, player_stats
from .teams import cluster_summary, default_role_map, fit_team_clusters, summarize_tracks

ProgressFn = Callable[[float, str], None]


def _noop(p: float, msg: str) -> None:
    pass


def models_dir() -> Path:
    d = data_dir() / "models"
    d.mkdir(exist_ok=True)
    return d


# --- zápas ----------------------------------------------------------------

def create_match(cfg: MatchConfig, video_file: str | Path | None = None, copy_video: bool = False) -> int:
    """Založí zápas v DB a pracovní adresář. Video se volitelně zkopíruje do adresáře zápasu."""
    with db.session() as s:
        m = db.Match(name=cfg.name, date=cfg.date, video_path=cfg.video, workdir="", config_yaml="")
        s.add(m)
        s.commit()
        workdir = data_dir() / "matches" / f"{m.id:04d}"
        workdir.mkdir(parents=True, exist_ok=True)
        src = Path(video_file or cfg.video)
        if copy_video:
            dst = workdir / f"video{src.suffix.lower() or '.mp4'}"
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
            cfg = cfg.model_copy(update={"video": str(dst)})
        m.workdir = str(workdir)
        m.video_path = cfg.video
        m.config_yaml = cfg.to_yaml()
        s.commit()
        _write_players(s, m.id, cfg)
        (workdir / "match.yaml").write_text(m.config_yaml, encoding="utf-8")
        return m.id


def load(match_id: int) -> tuple[db.Match, MatchConfig]:
    with db.session() as s:
        m = s.get(db.Match, match_id)
        if m is None:
            raise KeyError(f"Zápas {match_id} neexistuje")
        return m, MatchConfig.model_validate(yaml.safe_load(m.config_yaml))


def update_config(match_id: int, cfg: MatchConfig) -> None:
    with db.session() as s:
        m = s.get(db.Match, match_id)
        m.config_yaml = cfg.to_yaml()
        m.name, m.date = cfg.name, cfg.date
        s.commit()
        _write_players(s, match_id, cfg)
        Path(m.workdir, "match.yaml").write_text(m.config_yaml, encoding="utf-8")


def _write_players(s, match_id: int, cfg: MatchConfig) -> None:
    rows = [
        {"key": f"{side}:{p.number}", "side": side, "team_name": cfg.team(side).name, "name": p.name,
         "number": p.number, "line": p.line, "position": p.position}
        for side, p in cfg.all_players()
    ]
    db.replace_rows(s, db.Player, match_id, pd.DataFrame(rows))


def set_status(match_id: int, status: str) -> None:
    with db.session() as s:
        s.get(db.Match, match_id).status = status
        s.commit()


def delete_match(match_id: int) -> None:
    with db.session() as s:
        m = s.get(db.Match, match_id)
        if m is None:
            return
        workdir = Path(m.workdir)
        for model in (db.Shift, db.Tracklet, db.Player, db.Correction):
            s.query(model).filter(model.match_id == match_id).delete()
        s.delete(m)
        s.commit()
    if workdir.exists() and workdir.is_relative_to(data_dir()):
        shutil.rmtree(workdir)


# --- analýza --------------------------------------------------------------

def analyze(match_id: int, progress: ProgressFn = _noop, force: bool = False) -> dict:
    m, cfg = load(match_id)
    wd = Path(m.workdir)
    st = cfg.settings

    if force or not (wd / "detections.parquet").exists():
        set_status(match_id, "detekce")
        run_detection_tracking(cfg.video, wd, st, lambda p, t: progress(0.75 * p, t), models_dir())

    progress(0.76, "Rozpoznávání týmů podle barvy dresu…")
    run_team_clustering(wd, st.n_clusters, st.sitting_aspect)

    if st.ocr_enabled and (force or not (wd / "ocr.json").exists()):
        if ocr_available():
            set_status(match_id, "OCR")
            run_ocr(wd, lambda p, t: progress(0.78 + 0.17 * p, t))
        else:
            progress(0.95, "EasyOCR není nainstalován – čísla dresů se nečtou (pip install easyocr).")

    progress(0.96, "Přiřazení hráčů a výpočet střídání…")
    result = recompute(match_id)
    set_status(match_id, "hotovo")
    progress(1.0, "Analýza dokončena.")
    return result


def run_team_clustering(wd: Path, n_clusters: int, sitting_aspect: float) -> pd.DataFrame:
    det = pd.read_parquet(wd / "detections.parquet")
    feats = np.load(wd / "features.npy")
    labels, km = fit_team_clusters(feats, n_clusters)
    tracks = summarize_tracks(det, labels, sitting_aspect)
    tracks.to_parquet(wd / "tracks.parquet", index=False)
    cluster_summary(tracks, km).to_parquet(wd / "clusters.parquet", index=False)
    return tracks


def run_ocr(wd: Path, progress: ProgressFn = _noop) -> dict:
    from .config import resolve_device

    crop_index = json.loads((wd / "crops.json").read_text())
    gpu = resolve_device("auto").startswith("cuda")
    readings = read_track_numbers(wd / "crops", crop_index, gpu=gpu, progress=progress)
    (wd / "ocr.json").write_text(json.dumps({str(k): v for k, v in readings.items()}))
    return readings


# --- přepočet po opravách --------------------------------------------------

def role_map(wd: Path, corr: list[dict]) -> dict[int, str]:
    rm = default_role_map(pd.read_parquet(wd / "clusters.parquet"))
    for c in corr:
        if c["kind"] == "cluster_role":
            rm[int(c["cluster"])] = c["role"]
    return rm


def recompute(match_id: int) -> dict:
    m, cfg = load(match_id)
    wd = Path(m.workdir)
    with db.session() as s:
        corr = db.corrections(s, match_id)
    info = json.loads((wd / "video_info.json").read_text())
    tracks = pd.read_parquet(wd / "tracks.parquet")
    ocr = {}
    if (wd / "ocr.json").exists():
        ocr = {int(k): [tuple(x) for x in v] for k, v in json.loads((wd / "ocr.json").read_text()).items()}
    manual = {int(c["track_id"]): c["value"] for c in corr if c["kind"] == "track_assign" and c.get("value")}

    ident = assign_identities(
        tracks, role_map(wd, corr), ocr, cfg, manual=manual, ocr_min_score=cfg.settings.ocr_min_score
    )
    det = pd.read_parquet(wd / "detections.parquet", columns=["track_id", "t"])
    obs = det.merge(
        ident.loc[ident["status"] == "identified", ["track_id", "player_key"]], on="track_id"
    )[["player_key", "t"]]

    duration = info["frame_count"] / info["fps"]
    shifts = compute_shifts(obs, cfg, cfg.settings, duration, obs_step=info["stride"] / info["fps"])
    shifts = apply_shift_corrections(shifts, [c for c in corr if c["kind"].startswith("shift_")])
    stats = player_stats(shifts, cfg)

    with db.session() as s:
        db.replace_rows(s, db.Tracklet, match_id, ident)
        db.replace_rows(s, db.Shift, match_id, shifts)
    ident.to_parquet(wd / "identities.parquet", index=False)
    return {"tracks": ident, "shifts": shifts, "stats": stats}


def results(match_id: int) -> dict:
    """Načte uložené výsledky bez přepočtu."""
    _, cfg = load(match_id)
    with db.session() as s:
        shifts = db.table(s, db.Shift, match_id)
        tracks = db.table(s, db.Tracklet, match_id)
    return {"tracks": tracks, "shifts": shifts, "stats": player_stats(shifts, cfg), "config": cfg}
