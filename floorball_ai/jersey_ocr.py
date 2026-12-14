"""Čtení čísel dresů (EasyOCR, jen číslice) a hlasování v rámci tracku."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _reader(gpu: bool):
    import easyocr  # volitelná závislost

    return easyocr.Reader(["en"], gpu=gpu, verbose=False)


def ocr_available() -> bool:
    try:
        import easyocr  # noqa: F401

        return True
    except Exception:
        return False


def read_numbers(crop_bgr: np.ndarray, gpu: bool = False) -> list[tuple[int, float]]:
    """Vrátí kandidáty (číslo, jistota) z výřezu hráče."""
    h, w = crop_bgr.shape[:2]
    region = crop_bgr[int(0.1 * h) : int(0.7 * h)]  # číslo bývá na zádech / hrudi
    if region.size == 0:
        return []
    scale = max(1.0, 160.0 / region.shape[0])
    if scale > 1:
        region = cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    out = []
    for _, text, conf in _reader(gpu).readtext(region, allowlist="0123456789", detail=1):
        text = text.strip()
        if not text or len(text) > 2:
            continue
        n = int(text)
        if 1 <= n <= 99:
            out.append((n, float(conf)))
    return out


def vote(readings: list[tuple[int, float]], allowed: set[int] | None = None, min_score: float = 0.6):
    """Vážené hlasování. Vrací (číslo | None, skóre, jistota 0–1, hlasy)."""
    votes: dict[int, float] = defaultdict(float)
    for n, c in readings:
        if allowed and n not in allowed:
            continue
        votes[n] += c
    if not votes:
        return None, 0.0, 0.0, {}
    ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
    best, score = ranked[0]
    total = sum(votes.values())
    confidence = score / total if total else 0.0
    if score < min_score or confidence < 0.6:  # nerozhodné hlasování se nepřijme
        return None, score, confidence, dict(votes)
    return best, score, confidence, dict(votes)


def read_track_numbers(crops_dir: Path, crop_index: dict, gpu: bool = False, progress=None) -> dict[int, list]:
    """OCR všech uložených výřezů. Vrací track_id -> [(číslo, jistota), ...]."""
    result: dict[int, list] = {}
    items = list(crop_index.items())
    for i, (tid, files) in enumerate(items):
        readings = []
        for f in files:
            img = cv2.imread(str(crops_dir / f["file"]))
            if img is not None:
                readings.extend(read_numbers(img, gpu=gpu))
        result[int(tid)] = readings
        if progress and i % 5 == 0:
            progress(i / max(1, len(items)), f"Čtení čísel dresů: track {i + 1}/{len(items)}")
    return result
