"""Vytáhne snímky z videa pro anotaci vlastního florbalového datasetu (hráči, brankáři, rozhodčí, míček).

Příklad:
    python tools/extract_frames.py zapas.mp4 dataset/images --every 5 --max 500
Snímky pak anotujte (např. CVAT, Label Studio) ve formátu YOLO a dotrénujte:
    yolo detect train data=floorball.yaml model=yolo11s.pt imgsz=1280 epochs=100
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--every", type=float, default=5.0, help="interval v sekundách")
    ap.add_argument("--max", type=int, default=1000)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(a.every * fps)))
    stem, n, idx = Path(a.video).stem, 0, 0
    while n < a.max:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imwrite(str(out / f"{stem}_{idx:07d}.jpg"), frame)
        n, idx = n + 1, idx + step
    print(f"Uloženo {n} snímků do {out}")


if __name__ == "__main__":
    main()
