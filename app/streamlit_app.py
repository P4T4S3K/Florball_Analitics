"""Floorball AI Analytics – webové rozhraní (Streamlit), spuštění: floorball-ai app"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from floorball_ai import db, pipeline
from floorball_ai.config import AnalysisSettings, data_dir, resolve_device
from floorball_ai.export import export_all, to_excel_bytes
from floorball_ai.jersey_ocr import ocr_available
from floorball_ai.match import MatchConfig, Period, Player, Team, format_time, parse_time, read_roster
from floorball_ai.teams import ROLE_LABELS, ROLES
from floorball_ai.video import probe

st.set_page_config(page_title="Floorball AI Analytics", page_icon="🏑", layout="wide")

PAGES = ["Nový zápas", "Analýza", "Kontrola", "Výsledky"]
STATUS_LABELS = {
    "identified": "identifikován",
    "team_only": "jen tým",
    "bench": "střídačka?",
    "ignored": "ignorován",
    "conflict": "konflikt",
}
EMPTY_ROSTER = pd.DataFrame({"jméno": pd.Series(dtype=str), "číslo": pd.Series(dtype="Int64"),
                             "formace": pd.Series(dtype=str), "pozice": pd.Series(dtype=str)})


# ---------------------------------------------------------------- pomocné

def roster_df(team: Team) -> pd.DataFrame:
    if not team.players:
        return EMPTY_ROSTER.copy()
    return pd.DataFrame([{"jméno": p.name, "číslo": p.number, "formace": p.line or "", "pozice": p.position or ""}
                         for p in team.players]).astype({"číslo": "Int64"})


def df_to_players(df: pd.DataFrame) -> list[Player]:
    out = []
    for r in df.fillna("").to_dict("records"):
        if str(r.get("číslo", "")).strip() == "":
            continue
        out.append(Player(name=str(r.get("jméno", "")).strip() or f"#{int(r['číslo'])}", number=int(r["číslo"]),
                          line=str(r.get("formace", "")).strip() or None,
                          position=str(r.get("pozice", "")).strip() or None))
    return out


def periods_df(periods: list[Period]) -> pd.DataFrame:
    return pd.DataFrame({"začátek": [format_time(p.start) for p in periods],
                         "konec": [format_time(p.end) for p in periods]}, dtype=str)


def df_to_periods(df: pd.DataFrame) -> list[Period]:
    out = []
    for r in df.fillna("").to_dict("records"):
        s, e = parse_time(r.get("začátek")), parse_time(r.get("konec"))
        if s is not None and e is not None and e > s:
            out.append(Period(start=s, end=e))
    return out


def settings_editor(s: AnalysisSettings, key: str) -> AnalysisSettings:
    c1, c2, c3, c4 = st.columns(4)
    models = ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"]
    if s.model not in models:
        models.append(s.model)
    model = c1.selectbox("Model", models, index=models.index(s.model), key=f"{key}_model",
                         help="n = nejrychlejší (CPU), s/m = přesnější (GPU). Lze zadat i vlastní florbalový model.")
    device = c2.selectbox("Zařízení", ["auto", "cpu", "cuda:0", "mps"],
                          index=["auto", "cpu", "cuda:0", "mps"].index(s.device) if s.device in
                          ["auto", "cpu", "cuda:0", "mps"] else 0, key=f"{key}_dev",
                          help=f"auto = {resolve_device('auto')}")
    stride = c3.selectbox("Každý N-tý snímek", ["auto", 1, 2, 3, 4, 5, 6],
                          index=["auto", 1, 2, 3, 4, 5, 6].index(s.frame_stride), key=f"{key}_stride",
                          help="auto = 1 na GPU, 3 na CPU")
    imgsz = c4.selectbox("Rozlišení detekce", [640, 960, 1280], index=[640, 960, 1280].index(s.imgsz)
                         if s.imgsz in (640, 960, 1280) else 1, key=f"{key}_imgsz",
                         help="Vyšší = lepší detekce vzdálených hráčů, pomalejší.")
    c1, c2, c3, c4 = st.columns(4)
    gap = c1.number_input("Tolerance mezery [s]", 5.0, 120.0, float(s.gap_tolerance_s), 1.0, key=f"{key}_gap",
                          help="Jak dlouho smí hráč zmizet ze záběru, aniž by to bylo bráno jako střídání.")
    min_shift = c2.number_input("Min. délka střídání [s]", 0.0, 60.0, float(s.min_shift_s), 1.0, key=f"{key}_min")
    n_clusters = c3.number_input("Počet barevných skupin", 2, 8, int(s.n_clusters), key=f"{key}_ncl",
                                 help="Typicky 4: domácí, hosté, brankáři, rozhodčí.")
    ocr = c4.checkbox("Číst čísla dresů (OCR)", s.ocr_enabled, key=f"{key}_ocr", disabled=not ocr_available(),
                      help=None if ocr_available() else "Nainstalujte: pip install easyocr")
    return s.model_copy(update=dict(model=model, device=device, frame_stride=stride, imgsz=imgsz,
                                    gap_tolerance_s=gap, min_shift_s=min_shift, n_clusters=int(n_clusters),
                                    ocr_enabled=bool(ocr and ocr_available())))


def player_options(cfg: MatchConfig) -> dict[str, str]:
    opts = {"": "automaticky", "ignore": "ignorovat", "home": f"jen tým: {cfg.home.name}",
            "away": f"jen tým: {cfg.away.name}"}
    for side, p in cfg.all_players():
        opts[f"{side}:{p.number}"] = f"{cfg.team(side).name} #{p.number} {p.name}"
    return opts


def player_name(cfg: MatchConfig, key: str | None) -> str:
    if not isinstance(key, str) or ":" not in key:
        return ""
    side, num = key.split(":")
    p = cfg.team(side).player_by_number(int(num))
    return f"#{num} {p.name if p else ''}".strip()


def recompute(mid: int) -> None:
    with st.spinner("Přepočítávám…"):
        pipeline.recompute(mid)


# ---------------------------------------------------------------- sidebar

with db.session() as s:
    matches = db.list_matches(s)

st.sidebar.title("🏑 Floorball AI")
if "_goto" in st.session_state:
    st.session_state.page, st.session_state.match_id = st.session_state.pop("_goto")
match_labels = {m.id: f"#{m.id} {m.name} ({m.date or '–'})" for m in matches}
if "match_id" not in st.session_state or st.session_state.match_id not in match_labels:
    st.session_state.match_id = matches[0].id if matches else None
if matches:
    st.sidebar.selectbox("Zápas", list(match_labels), format_func=match_labels.get, key="match_id")
if "page" not in st.session_state:
    st.session_state.page = PAGES[1] if matches else PAGES[0]
page = st.sidebar.radio("Stránka", PAGES, key="page")
st.sidebar.caption(f"Zařízení: **{resolve_device('auto')}** · OCR: {'ano' if ocr_available() else 'ne'}")
st.sidebar.caption(f"Data: `{data_dir()}`")

mid: int | None = st.session_state.match_id
if page != "Nový zápas" and mid is None:
    st.info("Zatím nemáte žádný zápas. Založte ho na stránce **Nový zápas**.")
    st.stop()


# ---------------------------------------------------------------- 1. nový zápas

def page_new() -> None:
    st.header("Nový zápas")
    c1, c2 = st.columns([3, 1])
    name = c1.text_input("Název zápasu", placeholder="FBC Domácí – SK Hosté")
    date = c2.date_input("Datum", dt.date.today(), format="DD.MM.YYYY")
    c1, c2 = st.columns(2)
    home_name = c1.text_input("Domácí tým", "Domácí")
    away_name = c2.text_input("Hostující tým", "Hosté")

    st.subheader("Video")
    src = st.radio("Zdroj videa", ["Cesta k souboru na disku (doporučeno pro velká videa)", "Nahrát soubor"],
                   horizontal=True)
    video_path, upload = None, None
    if src.startswith("Cesta"):
        video_path = st.text_input("Cesta k videu", placeholder=r"C:\Videa\zapas.mp4 nebo /home/user/zapas.mp4")
    else:
        upload = st.file_uploader("Video zápasu (MP4)", type=["mp4", "mov", "mkv", "avi"])

    st.subheader("Soupisky")
    st.caption("Sloupce: jméno, číslo, formace (1, 2, 3… – pro odhad střídání po pětkách), pozice (G = brankář). "
               "Lze nahrát CSV (oddělovač ; nebo ,).")
    rosters = {}
    for col, side, tname in zip(st.columns(2), ("home", "away"), (home_name, away_name)):
        with col:
            st.markdown(f"**{tname}**")
            csv = st.file_uploader(f"CSV soupiska – {tname}", type=["csv", "txt"], key=f"csv_{side}")
            base = roster_df(Team(name=tname, players=read_roster(csv.getvalue().decode("utf-8-sig")))) if csv \
                else EMPTY_ROSTER
            rosters[side] = st.data_editor(base, num_rows="dynamic", key=f"roster_{side}_{csv.name if csv else ''}",
                                           width="stretch")

    st.subheader("Třetiny")
    c1, c2 = st.columns([1, 3])
    plen = c1.number_input("Délka třetiny [min]", 1.0, 30.0, 20.0, 1.0)
    c2.caption("Začátek a konec každé třetiny **v čase videa** (m:ss nebo h:mm:ss). Prázdné = analyzuje se celé video.")
    per = c2.data_editor(pd.DataFrame({"začátek": ["", "", ""], "konec": ["", "", ""]}), num_rows="dynamic",
                         key="periods_new")

    with st.expander("Nastavení analýzy"):
        settings = settings_editor(AnalysisSettings(), "new")

    if st.button("Založit zápas", type="primary"):
        if not name.strip():
            st.error("Vyplňte název zápasu.")
            return
        if upload is None and not (video_path and Path(video_path).exists()):
            st.error("Zadejte existující cestu k videu nebo video nahrajte.")
            return
        if upload is not None:
            tmp_dir = data_dir() / "uploads"
            tmp_dir.mkdir(exist_ok=True)
            video_path = tmp_dir / upload.name
            video_path.write_bytes(upload.getbuffer())
        try:
            cfg = MatchConfig(name=name.strip(), date=date.isoformat(), video=str(video_path),
                              home=Team(name=home_name, players=df_to_players(rosters["home"])),
                              away=Team(name=away_name, players=df_to_players(rosters["away"])),
                              period_length_min=plen, periods=df_to_periods(per), settings=settings)
        except Exception as e:  # noqa: BLE001
            st.error(f"Chybná data: {e}")
            return
        new_id = pipeline.create_match(cfg, copy_video=upload is not None)
        if upload is not None:
            Path(video_path).unlink(missing_ok=True)
        st.session_state._goto = ("Analýza", new_id)
        st.rerun()


# ---------------------------------------------------------------- 2. analýza

def page_analyze(mid: int) -> None:
    m, cfg = pipeline.load(mid)
    wd = Path(m.workdir)
    st.header(f"Analýza – {cfg.name}")
    try:
        info = probe(cfg.video)
        c = st.columns(4)
        c[0].metric("Délka videa", format_time(info.duration))
        c[1].metric("Rozlišení", f"{info.width}×{info.height}")
        c[2].metric("FPS", f"{info.fps:.0f}")
        c[3].metric("Stav", m.status)
    except FileNotFoundError:
        st.error(f"Video nenalezeno: {cfg.video}")
        return

    with st.expander("Upravit zápas (soupisky, třetiny, nastavení)", expanded=m.status == "nový"):
        c1, c2 = st.columns(2)
        home = c1.data_editor(roster_df(cfg.home), num_rows="dynamic", key=f"ed_home_{mid}", width="stretch")
        away = c2.data_editor(roster_df(cfg.away), num_rows="dynamic", key=f"ed_away_{mid}", width="stretch")
        st.caption("Třetiny v čase videa (prázdné = celé video):")
        per = st.data_editor(periods_df(cfg.periods) if cfg.periods else
                             pd.DataFrame({"začátek": [""], "konec": [""]}),
                             num_rows="dynamic", key=f"ed_per_{mid}")
        settings = settings_editor(cfg.settings, f"ed_{mid}")
        c1, c2 = st.columns([1, 4])
        if c1.button("Uložit změny"):
            cfg = cfg.model_copy(update=dict(
                home=Team(name=cfg.home.name, players=df_to_players(home)),
                away=Team(name=cfg.away.name, players=df_to_players(away)),
                periods=df_to_periods(per), settings=settings))
            pipeline.update_config(mid, cfg)
            if (wd / "tracks.parquet").exists():
                pipeline.recompute(mid)
            st.success("Uloženo.")
        if c2.button("🗑️ Smazat zápas"):
            pipeline.delete_match(mid)
            st.session_state.pop("match_id", None)
            st.rerun()

    done = (wd / "detections.parquet").exists()
    device = resolve_device(cfg.settings.device)
    stride = cfg.settings.effective_stride(device)
    st.markdown(
        f"Pipeline: **detekce hráčů** (YOLO) → **sledování** (BoT-SORT s kompenzací pohybu kamery) → "
        f"**týmy** podle barvy dresu → **čísla dresů** (OCR) → **identifikace** → **střídání**. "
        f"Zařízení `{device}`, každý {stride}. snímek."
    )
    if device == "cpu":
        st.info("Běží na CPU – analýza celého zápasu může trvat dlouho (desítky minut až hodiny). "
                "Pro rychlejší běh zvyšte 'Každý N-tý snímek' nebo použijte počítač s NVIDIA GPU.")
    force = st.checkbox("Znovu spustit i detekci (jinak se použije uložený výsledek)", value=False,
                        disabled=not done)
    if st.button("▶️ Spustit analýzu", type="primary"):
        bar = st.progress(0.0, text="Připravuji…")
        try:
            pipeline.analyze(mid, lambda p, t: bar.progress(min(1.0, max(0.0, p)), text=t), force=force)
        except Exception as e:  # noqa: BLE001
            pipeline.set_status(mid, "chyba")
            st.exception(e)
            return
        st.success("Hotovo. Pokračujte na stránku **Kontrola**.")

    if (wd / "tracks.parquet").exists():
        res = pipeline.results(mid)
        t = res["tracks"]
        c = st.columns(5)
        c[0].metric("Tracklety", len(t))
        for i, stt in enumerate(["identified", "team_only", "bench", "conflict"], start=1):
            c[i].metric(STATUS_LABELS[stt], int((t["status"] == stt).sum()))


# ---------------------------------------------------------------- 3. kontrola

def crop_path(wd: Path, tid: int, k: int = 0) -> Path:
    return wd / "crops" / f"{tid}_{k}.jpg"


def page_review(mid: int) -> None:
    m, cfg = pipeline.load(mid)
    wd = Path(m.workdir)
    st.header(f"Kontrola – {cfg.name}")
    if not (wd / "tracks.parquet").exists():
        st.info("Nejdřív spusťte analýzu.")
        return
    tab_teams, tab_tracks, tab_shifts, tab_log = st.tabs(["Týmy", "Hráči / tracklety", "Střídání", "Historie oprav"])
    with db.session() as s:
        corr = db.corrections(s, mid)

    # --- týmy
    with tab_teams:
        st.caption("Každá skupina = podobná barva dresu. Přiřaďte skupinám roli. Brankáři mívají jinou barvu.")
        clusters = pd.read_parquet(wd / "clusters.parquet")
        tracks = pd.read_parquet(wd / "tracks.parquet")
        rm = pipeline.role_map(wd, corr)
        role_opts = {r: ROLE_LABELS[r].replace("Domácí", cfg.home.name).replace("Hosté", cfg.away.name) for r in ROLES}
        with st.form("roles"):
            new_roles = {}
            for r in clusters.itertuples(index=False):
                c1, c2, c3 = st.columns([1, 2, 5])
                c1.markdown(f"<div style='width:48px;height:48px;border-radius:8px;background:{r.color};"
                            f"border:1px solid #999'></div>", unsafe_allow_html=True)
                new_roles[r.cluster] = c2.selectbox(
                    f"Skupina {r.cluster} ({r.tracks} tracků)", ROLES, index=ROLES.index(rm.get(r.cluster, "ignore")),
                    format_func=role_opts.get, key=f"role_{mid}_{r.cluster}")
                sample = tracks[tracks["cluster"] == r.cluster].nlargest(8, "n_det")["track_id"]
                imgs = [str(crop_path(wd, t)) for t in sample if crop_path(wd, t).exists()]
                if imgs:
                    c3.image(imgs, width=60)
            if st.form_submit_button("Uložit role skupin", type="primary"):
                with db.session() as s:
                    for c, role in new_roles.items():
                        if role != rm.get(c):
                            db.add_correction(s, mid, "cluster_role", {"cluster": int(c), "role": role})
                recompute(mid)
                st.rerun()

    # --- tracklety
    res = pipeline.results(mid)
    t = res["tracks"].sort_values("n_det", ascending=False)
    with tab_tracks:
        opts = player_options(cfg)
        manual = {int(c["track_id"]): c["value"] for c in corr if c["kind"] == "track_assign"}
        c1, c2, c3 = st.columns([2, 2, 1])
        status_filter = c1.multiselect("Stav", list(STATUS_LABELS), default=["team_only", "identified", "conflict"],
                                       format_func=STATUS_LABELS.get)
        min_len = c2.slider("Min. počet detekcí", 1, int(max(2, t["n_det"].max())), 10)
        per_page = 24
        sel = t[t["status"].isin(status_filter) & (t["n_det"] >= min_len)]
        pages = max(1, int(np.ceil(len(sel) / per_page)))
        pg = c3.number_input("Strana", 1, pages, 1)
        st.caption(f"{len(sel)} trackletů. Přiřaďte hráče tam, kde OCR číslo nepřečetlo nebo se spletlo. "
                   f"Tracklety stejného hráče se spojí automaticky.")
        chunk = sel.iloc[(pg - 1) * per_page: pg * per_page]
        with st.form(f"tracks_{pg}"):
            choices = {}
            cols = st.columns(6)
            for i, r in enumerate(chunk.itertuples(index=False)):
                with cols[i % 6]:
                    p = crop_path(wd, r.track_id)
                    if p.exists():
                        st.image(str(p), width="stretch")
                    num = f"OCR #{r.number}" if pd.notna(r.number) and r.source == "auto" else "OCR –"
                    st.caption(f"**T{r.track_id}** · {format_time(r.t_start)}–{format_time(r.t_end)} · "
                               f"{r.n_det} det · {num} · {STATUS_LABELS.get(r.status, r.status)}"
                               + (f"<br>→ {player_name(cfg, r.player_key)}" if isinstance(r.player_key, str) else ""),
                               unsafe_allow_html=True)
                    cur = manual.get(int(r.track_id), "")
                    choices[int(r.track_id)] = st.selectbox(
                        "Hráč", list(opts), index=list(opts).index(cur) if cur in opts else 0,
                        format_func=opts.get, key=f"tr_{mid}_{r.track_id}", label_visibility="collapsed")
            if st.form_submit_button("Uložit opravy", type="primary"):
                with db.session() as s:
                    for tid, val in choices.items():
                        if val != manual.get(tid, ""):
                            db.add_correction(s, mid, "track_assign", {"track_id": tid, "value": val})
                recompute(mid)
                st.rerun()

    # --- střídání
    with tab_shifts:
        shifts = res["shifts"]
        keys = [f"{side}:{p.number}" for side, p in cfg.all_players()]
        if not keys:
            st.info("Soupisky jsou prázdné – doplňte je na stránce Analýza.")
        else:
            labels = {k: f"{cfg.team(k.split(':')[0]).name} {player_name(cfg, k)}" for k in keys}
            key = st.selectbox("Hráč", keys, format_func=labels.get)
            ps = shifts[shifts["player_key"] == key].sort_values("start")
            for r in ps.itertuples(index=False):
                c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
                c1.write(f"{r.period}. třetina · {format_time(r.start)} – {format_time(r.end)}")
                c2.write(f"{format_time(r.duration)} ({r.method})")
                c3.progress(float(min(1.0, r.confidence)), text=f"jistota {r.confidence:.0%}")
                if c4.button("Smazat", key=f"del_{mid}_{key}_{r.start}"):
                    with db.session() as s:
                        db.add_correction(s, mid, "shift_delete", {"player_key": key, "start": float(r.start)})
                    recompute(mid)
                    st.rerun()
            with st.form("add_shift"):
                c1, c2, c3 = st.columns(3)
                s0 = c1.text_input("Začátek (čas videa)", placeholder="12:30")
                s1 = c2.text_input("Konec", placeholder="13:15")
                per = c3.number_input("Třetina", 1, 4, 1)
                if st.form_submit_button("Přidat střídání"):
                    a, b = parse_time(s0), parse_time(s1)
                    if a is None or b is None or b <= a:
                        st.error("Neplatný čas.")
                    else:
                        with db.session() as s:
                            db.add_correction(s, mid, "shift_add",
                                              {"player_key": key, "start": a, "end": b, "period": int(per)})
                        recompute(mid)
                        st.rerun()

    # --- historie
    with tab_log:
        if not corr:
            st.caption("Zatím žádné opravy.")
        for c in reversed(corr):
            c1, c2 = st.columns([6, 1])
            payload = {k: v for k, v in c.items() if k not in ("kind", "_id")}
            c1.write(f"`{c['kind']}` {json.dumps(payload, ensure_ascii=False)}")
            if c2.button("Vrátit", key=f"undo_{c['_id']}"):
                with db.session() as s:
                    db.delete_correction(s, c["_id"])
                recompute(mid)
                st.rerun()


# ---------------------------------------------------------------- 4. výsledky

def timeline(shifts: pd.DataFrame, cfg: MatchConfig, side: str) -> go.Figure:
    fig = go.Figure()
    team = cfg.team(side)
    order = sorted(team.players, key=lambda p: (p.line or "z", p.number))
    palette = ["#2a6fdb", "#e8833a", "#2bb673", "#9b59b6", "#c0392b", "#7f8c8d"]
    lines = sorted({p.line or "–" for p in order})
    for p in order:
        key = f"{side}:{p.number}"
        s = shifts[shifts["player_key"] == key]
        label = f"#{p.number} {p.name}"
        color = palette[lines.index(p.line or "–") % len(palette)]
        fig.add_trace(go.Bar(
            y=[label] * len(s), x=s["duration"], base=s["start"], orientation="h", marker_color=color,
            name=f"formace {p.line}" if p.line else "bez formace", legendgroup=p.line or "–", showlegend=False,
            hovertext=[f"{format_time(a)}–{format_time(b)} ({format_time(d)}), {m}"
                       for a, b, d, m in zip(s["start"], s["end"], s["duration"], s["method"])],
            hoverinfo="text+y"))
    for per in cfg.periods:
        fig.add_vrect(x0=per.start, x1=per.end, fillcolor="#888", opacity=0.07, line_width=0)
    labels = [f"#{p.number} {p.name}" for p in order]
    end = max([pp.end for pp in cfg.periods] + ([float(shifts["end"].max())] if len(shifts) else [60.0]))
    step = next((x for x in (10, 30, 60, 120, 300, 600, 900) if end / x <= 10), 1200)
    ticks = np.arange(0, end + step, step)
    fig.update_layout(barmode="overlay", height=60 + 26 * max(1, len(order)), margin=dict(l=10, r=10, t=10, b=30),
                      xaxis=dict(title="čas videa", range=[0, end], tickvals=ticks,
                                 ticktext=[format_time(x) for x in ticks]),
                      yaxis=dict(type="category", categoryorder="array", categoryarray=labels[::-1],
                                 range=[-0.5, len(labels) - 0.5]), bargap=0.3)
    return fig


def page_results(mid: int) -> None:
    m, cfg = pipeline.load(mid)
    wd = Path(m.workdir)
    st.header(f"Výsledky – {cfg.name}")
    if not (wd / "tracks.parquet").exists():
        st.info("Nejdřív spusťte analýzu.")
        return
    res = pipeline.results(mid)
    stats, shifts, tracks = res["stats"], res["shifts"], res["tracks"]
    st.caption("Odehraný čas je **odhad** z videa (zejména u sledující kamery). Sloupec *jistota* ukazuje, jak velkou "
               "část střídání byl hráč skutečně vidět. Chyby opravte na stránce Kontrola.")

    for side in ("home", "away"):
        st.subheader(cfg.team(side).name)
        sv = stats[stats["player_key"].str.startswith(side)].copy()
        sv["odehraný_čas"] = sv["odehraný_čas_s"].map(format_time)
        sv["průměrné_střídání"] = sv["průměrné_střídání_s"].map(format_time)
        st.dataframe(sv[["číslo", "hráč", "formace", "pozice", "odehraný_čas", "střídání", "průměrné_střídání",
                         "jistota"]],
                     hide_index=True, width="stretch",
                     column_config={"jistota": st.column_config.ProgressColumn("jistota", min_value=0, max_value=1)})
        if len(shifts):
            st.plotly_chart(timeline(shifts, cfg, side), width="stretch", key=f"tl_{side}")

    st.subheader("Anotované video")
    c1, c2, c3 = st.columns([1, 1, 2])
    start = c1.text_input("Od (čas videa)", "0:00")
    dur = c2.number_input("Délka [s]", 5, 600, 30)
    out = wd / "annotated_preview.mp4"
    if c3.button("Vytvořit náhled"):
        from floorball_ai.annotate import render_video

        with st.spinner("Renderuji…"):
            render_video(cfg.video, pd.read_parquet(wd / "detections.parquet"),
                         pd.read_parquet(wd / "identities.parquet"), cfg, out, parse_time(start) or 0.0, float(dur))
    if out.exists():
        st.video(str(out))

    with st.expander("Trajektorie v obraze (smysluplné jen u statické kamery)"):
        det = pd.read_parquet(wd / "detections.parquet")
        ident = tracks[tracks["status"] == "identified"][["track_id", "player_key"]]
        d = det.merge(ident, on="track_id")
        if d.empty:
            st.caption("Žádní identifikovaní hráči.")
        else:
            keys = sorted(d["player_key"].unique())
            pick = st.multiselect("Hráči", keys, default=keys[:3], format_func=lambda k: player_name(cfg, k))
            info = json.loads((wd / "video_info.json").read_text())
            fig = go.Figure()
            for k in pick:
                dk = d[d["player_key"] == k].sort_values("t")
                fig.add_trace(go.Scattergl(x=(dk.x1 + dk.x2) / 2, y=dk.y2, mode="markers",
                                           marker=dict(size=4, opacity=0.5), name=player_name(cfg, k)))
            fig.update_layout(xaxis=dict(range=[0, info["width"]]),
                              yaxis=dict(range=[info["height"], 0], scaleanchor="x"), height=500,
                              margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width="stretch")

    st.subheader("Export")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Excel (hráči, střídání, tracklety)", to_excel_bytes(stats, shifts, tracks, cfg),
                       file_name=f"floorball_{mid}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if c2.button("Uložit CSV do složky zápasu"):
        paths = export_all(wd / "export", stats, shifts, tracks, cfg)
        st.success("Uloženo: " + ", ".join(str(p) for p in paths))


if page == "Nový zápas":
    page_new()
elif page == "Analýza":
    page_analyze(mid)
elif page == "Kontrola":
    page_review(mid)
else:
    page_results(mid)
