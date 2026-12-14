"""Nastavení analýzy a cesty k datům."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_TRACKER = PACKAGE_DIR / "trackers" / "floorball_botsort.yaml"


def data_dir() -> Path:
    """Kořenový adresář s daty (zápasy, databáze). Lze změnit proměnnou FLOORBALL_AI_DATA."""
    d = Path(os.environ.get("FLOORBALL_AI_DATA", Path.cwd() / "data")).resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_device(device: str = "auto") -> str:
    """Vybere zařízení pro inferenci: CUDA (NVIDIA), MPS (Apple) nebo CPU."""
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover - torch chybí / rozbitá instalace
        pass
    return "cpu"


class AnalysisSettings(BaseModel):
    # Detekce + tracking
    model: str = Field("yolo11n.pt", description="YOLO váhy (yolo11n/s/m.pt nebo vlastní florbalový model)")
    device: str = "auto"
    imgsz: int = 960
    conf: float = 0.3
    frame_stride: int | Literal["auto"] = "auto"  # zpracovat každý N-tý snímek
    tracker: str = str(DEFAULT_TRACKER)
    min_track_detections: int = 5  # kratší tracky se ignorují (šum)
    min_box_height_frac: float = 0.04  # menší boxy (diváci v dálce) se zahodí
    max_frames: int | None = None  # pro rychlé testy

    # Výřezy pro OCR a galerii
    crops_per_track: int = 6

    # Týmy
    n_clusters: int = 4  # tým A, tým B, brankáři/rozhodčí...
    sitting_aspect: float = 1.3  # h/w pod touto hodnotou = pravděpodobně sedící (střídačka)

    # OCR
    ocr_enabled: bool = True
    ocr_min_score: float = 0.6  # minimální součet vah hlasů pro přijetí čísla

    # Střídání
    gap_tolerance_s: float = 25.0
    min_shift_s: float = 5.0
    line_window_s: float = 6.0
    line_bin_s: float = 1.0
    line_min_support: float = 0.4  # podíl členů pětky, který musí být vidět

    def effective_stride(self, device: str) -> int:
        if self.frame_stride != "auto":
            return max(1, int(self.frame_stride))
        return 1 if device.startswith("cuda") else 3
