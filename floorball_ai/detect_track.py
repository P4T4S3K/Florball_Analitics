"""MVP 1: detekce hráčů (YOLO) a sledování (BoT-SORT s kompenzací pohybu kamery).

Jeden průchod videem vytvoří:
  detections.parquet – frame, t, track_id, x1, y1, x2, y2, conf
  features.npy       – barevné rysy dresu pro každý řádek detekcí
  crops/             – nejlepší výřezy každého tracku (OCR čísel + galerie v UI)
"""
from __future__ import annotations

import heapq
import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from .config import AnalysisSettings, resolve_device
from .features import FEATURE_DIM, color_feature, crop_quality, player_crop, torso_crop
from .video import probe

ProgressFn = Callable[[float, str], None]


def _noop(p: float, msg: str) -> None:  # pragma: no cover
    pass


def load_model(settings: AnalysisSettings, models_dir: Path | None = None):
    from ultralytics import YOLO

    weights = settings.model
    if models_dir is not None and not Path(weights).exists() and (models_dir / weights).exists():
        weights = str(models_dir / weights)
    return YOLO(weights)


def run_detection_tracking(
    video_path: str | Path,
    out_dir: str | Path,
    settings: AnalysisSettings,
    progress: ProgressFn = _noop,
    models_dir: Path | None = None,
) -> pd.DataFrame:
    out_dir = Path(out_dir)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    info = probe(video_path)
    device = resolve_device(settings.device)
    stride = settings.effective_stride(device)
    model = load_model(settings, models_dir)
    person_cls = [k for k, v in model.names.items() if v in ("person", "player", "hrac", "goalkeeper")]
    classes = person_cls or None

    total = info.frame_count // stride if info.frame_count else 0
    if settings.max_frames:
        total = min(total, settings.max_frames) if total else settings.max_frames

    rows: list[tuple] = []
    feats: list[np.ndarray] = []
    best_crops: dict[int, list] = {}  # track_id -> min-heap (quality, frame, counter, crop)
    counter = 0

    progress(0.0, f"Detekce a tracking ({device}, každý {stride}. snímek)…")
    results = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker=settings.tracker,
        classes=classes,
        conf=settings.conf,
        imgsz=settings.imgsz,
        device=device,
        vid_stride=stride,
        verbose=False,
    )
    for i, res in enumerate(results):
        if settings.max_frames and i >= settings.max_frames:
            break
        frame_idx = i * stride
        t = frame_idx / info.fps
        frame = res.orig_img
        fh = frame.shape[0]
        boxes = res.boxes
        if boxes is not None and boxes.id is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            for box, tid, c in zip(xyxy, ids, confs):
                x1, y1, x2, y2 = (float(v) for v in box)
                if (y2 - y1) < settings.min_box_height_frac * fh:
                    continue
                torso = torso_crop(frame, box)
                feat = color_feature(torso) if torso is not None else np.zeros(FEATURE_DIM, np.float32)
                rows.append((frame_idx, t, int(tid), x1, y1, x2, y2, float(c)))
                feats.append(feat)

                crop = player_crop(frame, box)
                if crop is not None and crop.shape[0] >= 24:
                    q = crop_quality(crop)
                    heap = best_crops.setdefault(int(tid), [])
                    counter += 1
                    item = (q, frame_idx, counter, crop)
                    if len(heap) < settings.crops_per_track:
                        heapq.heappush(heap, item)
                    elif q > heap[0][0]:
                        heapq.heapreplace(heap, item)
        if total and i % 10 == 0:
            progress(min(0.99, i / total), f"Detekce a tracking: snímek {frame_idx}/{info.frame_count}")

    det = pd.DataFrame(rows, columns=["frame", "t", "track_id", "x1", "y1", "x2", "y2", "conf"])
    feat_arr = np.stack(feats) if feats else np.zeros((0, FEATURE_DIM), np.float32)

    # Odstranit krátké (šumové) tracky
    counts = det["track_id"].value_counts()
    keep_ids = set(counts[counts >= settings.min_track_detections].index)
    mask = det["track_id"].isin(keep_ids).to_numpy()
    det = det[mask].reset_index(drop=True)
    feat_arr = feat_arr[mask]

    # Uložit výřezy
    crop_index = {}
    for tid, heap in best_crops.items():
        if tid not in keep_ids:
            continue
        files = []
        for k, (q, fidx, _, crop) in enumerate(sorted(heap, reverse=True)):
            fn = crops_dir / f"{tid}_{k}.jpg"
            cv2.imwrite(str(fn), crop)
            files.append({"file": fn.name, "frame": int(fidx), "quality": float(q)})
        crop_index[int(tid)] = files

    det.to_parquet(out_dir / "detections.parquet", index=False)
    np.save(out_dir / "features.npy", feat_arr)
    (out_dir / "crops.json").write_text(json.dumps(crop_index))
    (out_dir / "video_info.json").write_text(
        json.dumps({**info.__dict__, "stride": stride, "device": device})
    )
    progress(1.0, f"Hotovo: {len(det)} detekcí, {len(keep_ids)} tracků.")
    return det
