"""Příkazová řádka: floorball-ai analyze / render / list / app."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .match import MatchConfig, format_time


def _progress(p: float, msg: str) -> None:
    print(f"\r[{p * 100:5.1f} %] {msg[:90]:<90}", end="", flush=True)


def cmd_analyze(a) -> None:
    from . import pipeline
    from .export import export_all

    cfg = MatchConfig.from_yaml(a.match)
    if a.max_frames:
        cfg.settings.max_frames = a.max_frames
    if a.stride:
        cfg.settings.frame_stride = a.stride
    if a.model:
        cfg.settings.model = a.model
    if a.no_ocr:
        cfg.settings.ocr_enabled = False
    mid = pipeline.create_match(cfg)
    res = pipeline.analyze(mid, _progress)
    print()
    m, _ = pipeline.load(mid)
    out = Path(a.out or Path(m.workdir) / "export")
    paths = export_all(out, res["stats"], res["shifts"], res["tracks"], cfg)
    st = res["stats"]
    print(f"\nZápas #{mid}: {len(res['tracks'])} trackletů, "
          f"{(res['tracks']['status'] == 'identified').sum()} identifikováno.")
    if len(st):
        view = st.assign(čas=st["odehraný_čas_s"].map(format_time))[["tým", "číslo", "hráč", "čas", "střídání", "jistota"]]
        print(view.to_string(index=False))
    print("\nExport:", *map(str, paths), sep="\n  ")


def cmd_render(a) -> None:
    import pandas as pd

    from . import pipeline
    from .annotate import render_video

    m, cfg = pipeline.load(a.match_id)
    wd = Path(m.workdir)
    det = pd.read_parquet(wd / "detections.parquet")
    ident = pd.read_parquet(wd / "identities.parquet")
    out = Path(a.out or wd / f"annotated_{int(a.start)}.mp4")
    render_video(cfg.video, det, ident, cfg, out, a.start, a.duration)
    print(out)


def cmd_list(a) -> None:
    from . import db

    with db.session() as s:
        for m in db.list_matches(s):
            print(f"#{m.id:<4} {m.status:<10} {m.date or '':<12} {m.name}")


def cmd_app(a) -> None:
    app = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.maxUploadSize", "8192", "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal", *a.args]))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="floorball-ai", description="Floorball AI Analytics")
    sub = p.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyze", help="Analyzovat zápas podle YAML popisu")
    an.add_argument("match", help="match.yaml (viz examples/)")
    an.add_argument("--out", help="adresář pro export CSV/Excel")
    an.add_argument("--max-frames", type=int, help="zpracovat jen N snímků (test)")
    an.add_argument("--stride", type=int, help="zpracovat každý N-tý snímek")
    an.add_argument("--model", help="YOLO váhy, např. yolo11s.pt")
    an.add_argument("--no-ocr", action="store_true", help="nečíst čísla dresů")
    an.set_defaults(func=cmd_analyze)

    r = sub.add_parser("render", help="Vytvořit anotované video")
    r.add_argument("match_id", type=int)
    r.add_argument("--start", type=float, default=0.0)
    r.add_argument("--duration", type=float, default=60.0)
    r.add_argument("--out")
    r.set_defaults(func=cmd_render)

    sub.add_parser("list", help="Seznam zápasů").set_defaults(func=cmd_list)
    ap = sub.add_parser("app", help="Spustit webové rozhraní (Streamlit)")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    ap.set_defaults(func=cmd_app)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
