"""Práce s videem: metadata, převod pro prohlížeč, výřez klipu."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video nelze otevřít: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    info = VideoInfo(
        path=str(path),
        fps=float(fps),
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    return info


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def to_browser_mp4(src: str | Path, dst: str | Path) -> Path:
    """Překóduje video do H.264 (přehratelné v prohlížeči). Bez FFmpeg vrátí původní soubor."""
    src, dst = Path(src), Path(dst)
    if not ffmpeg_available():
        if src != dst:
            shutil.copyfile(src, dst)
        return dst
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst


def cut_clip(src: str | Path, dst: str | Path, start: float, duration: float) -> Path:
    """Vyřízne klip (H.264) – základ pro budoucí video sestřihy."""
    if not ffmpeg_available():
        raise RuntimeError("FFmpeg není nainstalován.")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(src),
        "-t", f"{duration:.2f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-an", str(dst),
    ]
    subprocess.run(cmd, check=True)
    return Path(dst)


def read_frame(path: str | Path, frame_idx: int):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None
