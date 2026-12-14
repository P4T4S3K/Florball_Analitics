"""Výřezy hráčů a barevné rysy dresu pro rozpoznání týmů."""
from __future__ import annotations

import cv2
import numpy as np

H_BINS, S_BINS = 12, 3
# 12×3 hue/sat histogram barevných pixelů + podíl bílé/šedé/černé + průměr Lab
FEATURE_DIM = H_BINS * S_BINS + 3 + 3


def clip_box(box, w: int, h: int):
    x1, y1, x2, y2 = box
    return max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))


def torso_crop(frame: np.ndarray, box) -> np.ndarray | None:
    """Horní část těla (dres): ~15–55 % výšky boxu, středních 60 % šířky."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clip_box(box, w, h)
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 8:
        return None
    tx1, tx2 = x1 + int(0.2 * bw), x2 - int(0.2 * bw)
    ty1, ty2 = y1 + int(0.15 * bh), y1 + int(0.55 * bh)
    crop = frame[ty1:ty2, tx1:tx2]
    return crop if crop.size else None


def player_crop(frame: np.ndarray, box, pad: float = 0.05) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1, x2, y2 = clip_box((x1 - px, y1 - py, x2 + px, y2 + py), w, h)
    crop = frame[y1:y2, x1:x2]
    return crop.copy() if crop.size else None


def color_feature(crop_bgr: np.ndarray) -> np.ndarray:
    """Popis barvy dresu, odolný vůči osvětlení (normalizovaný, délka FEATURE_DIM)."""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    hch, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    n = max(1, len(hch))
    colored = (s > 60) & (v > 50)
    hist = np.zeros((H_BINS, S_BINS), np.float32)
    if colored.any():
        hb = np.minimum((hch[colored] / 180.0 * H_BINS).astype(int), H_BINS - 1)
        sb = np.minimum(((s[colored] - 60) / (256 - 60) * S_BINS).astype(int), S_BINS - 1)
        np.add.at(hist, (hb, sb), 1.0)
    hist = hist.ravel() / n
    white = float(np.sum(~colored & (v > 170))) / n
    gray = float(np.sum(~colored & (v > 70) & (v <= 170))) / n
    black = float(np.sum(~colored & (v <= 70))) / n
    lab_mean = lab.mean(axis=0) / 255.0
    feat = np.concatenate([hist, [white, gray, black], lab_mean * 0.5]).astype(np.float32)
    return feat


def sharpness(crop_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop_quality(crop_bgr: np.ndarray) -> float:
    """Skóre pro výběr výřezů k OCR: velikost × ostrost."""
    h, w = crop_bgr.shape[:2]
    return float(h * w) ** 0.5 * np.log1p(sharpness(crop_bgr))
