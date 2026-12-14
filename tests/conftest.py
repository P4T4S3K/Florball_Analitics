import pytest

from floorball_ai.match import MatchConfig, Player, Team


def roster(prefix):
    players = [Player(name=f"{prefix} G", number=1, position="G")]
    for line, nums in (("1", [10, 11, 12, 13, 14]), ("2", [20, 21, 22, 23, 24])):
        players += [Player(name=f"{prefix} {n}", number=n, line=line, position="F") for n in nums]
    return players


@pytest.fixture
def match(tmp_path):
    return MatchConfig(
        name="Test", video=str(tmp_path / "v.mp4"),
        home=Team(name="Domácí", players=roster("H")), away=Team(name="Hosté", players=roster("A")),
    )


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FLOORBALL_AI_DATA", str(tmp_path / "data"))
