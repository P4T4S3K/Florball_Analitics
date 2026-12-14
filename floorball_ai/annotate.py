"""Anotované video a snímky: boxy, tým, číslo, jméno hráče."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .match import MatchConfig, format_time
from .video import probe, to_browser_mp4

COLORS = {  # BGR
    "home": (230, 120, 30),
    "away": (40, 40, 220),
    "home_gk": (255, 200, 80),
    "away_gk": (60, 140, 255),
    "referee": (40, 40, 40),
    "ignore": (160, 160, 160),
}


def _labels(ident: pd.DataFrame, cfg: MatchConfig) -> dict[int, tuple[str, tuple]]:
    names = {f"{side}:{p.number}": p.name for side, p in cfg.all_players()}
    out = {}
    for r in ident.itertuples(index=False):
        role = r.role if r.status not in ("ignored",) else "ignore"
        if r.status == "identified" and r.player_key:
            num = r.player_key.split(":")[1]
            text = f"#{num} {names.get(r.player_key, '')}".strip()
        elif r.status == "bench":
            text = f"T{r.track_id} lavička"
        else:
            text = f"T{r.track_id}"
        out[int(r.track_id)] = (text, COLORS.get(role, COLORS["ignore"]))
    return out


def draw(frame: np.ndarray, boxes: pd.DataFrame, labels: dict) -> np.ndarray:
    scale = max(0.4, frame.shape[0] / 1400)
    for r in boxes.itertuples(index=False):
        text, color = labels.get(int(r.track_id), (f"T{r.track_id}", COLORS["ignore"]))
        p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
        cv2.rectangle(frame, p1, p2, color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(frame, (p1[0], p1[1] - th - 6), (p1[0] + tw + 4, p1[1]), color, -1)
        cv2.putText(frame, text, (p1[0] + 2, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return frame


def render_video(
    video: str | Path, det: pd.DataFrame, ident: pd.DataFrame, cfg: MatchConfig, out_path: str | Path,
    start: float = 0.0, duration: float = 60.0, max_width: int = 1280,
) -> Path:
    info = probe(video)
    labels = _labels(ident, cfg)
    f0 = int(start * info.fps)
    f1 = min(info.frame_count, int((start + duration) * info.fps)) if info.frame_count else f0 + int(duration * info.fps)
    det = det[(det["frame"] >= f0 - 10) & (det["frame"] <= f1)]
    by_frame = {f: g for f, g in det.groupby("frame")}
    keys = np.array(sorted(by_frame))
    sc = min(1.0, max_width / info.width) if info.width else 1.0
    size = (int(info.width * sc), int(info.height * sc))

    tmp = Path(out_path).with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, size)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for f in range(f0, f1):
        ok, frame = cap.read()
        if not ok:
            break
        if len(keys):
            i = np.searchsorted(keys, f, side="right") - 1
            if i >= 0 and f - keys[i] <= 10:
                frame = draw(frame, by_frame[keys[i]], labels)
        cv2.putText(frame, format_time(f / info.fps), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if sc != 1.0:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        writer.write(frame)
    cap.release()
    writer.release()
    out = to_browser_mp4(tmp, out_path)
    tmp.unlink(missing_ok=True)
    return out


def annotated_frame(video: str | Path, det: pd.DataFrame, ident: pd.DataFrame, cfg: MatchConfig, frame_idx: int):
    from .video import read_frame

    frame = read_frame(video, frame_idx)
    if frame is None:
        return None
    boxes = det[det["frame"] == frame_idx]
    return cv2.cvtColor(draw(frame, boxes, _labels(ident, cfg)), cv2.COLOR_BGR2RGB)
