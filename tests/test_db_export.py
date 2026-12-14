import pandas as pd
import yaml

from floorball_ai import db
from floorball_ai.export import export_all
from floorball_ai.match import MatchConfig, read_roster
from floorball_ai.shifts import player_stats


def test_read_roster_czech_headers():
    ps = read_roster("jméno;číslo;formace;pozice\nJan;1;;G\nPetr;10;1;F\n")
    assert [p.number for p in ps] == [1, 10] and ps[0].is_goalkeeper and ps[1].line == "1"


def test_match_yaml_roundtrip(match):
    again = MatchConfig.model_validate(yaml.safe_load(match.to_yaml()))
    assert again == match


def test_db_and_export(match, tmp_path):
    s = db.session(db.db_url(tmp_path / "t.db"))
    m = db.Match(name="x", video_path="v", workdir=str(tmp_path), config_yaml=match.to_yaml())
    s.add(m)
    s.commit()
    shifts = pd.DataFrame([{"player_key": "home:10", "start": 0.0, "end": 45.0, "duration": 45.0, "period": 1,
                            "method": "formace", "confidence": 0.8}])
    db.replace_rows(s, db.Shift, m.id, shifts)
    db.add_correction(s, m.id, "track_assign", {"track_id": 3, "value": "home:10"})
    assert db.table(s, db.Shift, m.id).duration.iloc[0] == 45.0
    assert db.corrections(s, m.id)[0]["value"] == "home:10"
    stats = player_stats(shifts, match)
    paths = export_all(tmp_path / "exp", stats, shifts, pd.DataFrame({"track_id": [1]}), match)
    assert all(p.exists() for p in paths)
    x = pd.read_excel(paths[2], sheet_name="Hráči")
    assert x.loc[x["číslo"] == 10, "odehraný_čas"].iloc[0] == "0:45"
