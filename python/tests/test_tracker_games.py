"""``tracker_games`` names the leaders of a saved Leaders game."""

from py7wonders_ml import tracker_games

MIDAS, CAESAR = 32, 0


def action(leader: int, **changes) -> dict:
    return {"kind": "recruit", "card": None, "leader": leader, "left": 0, "right": 0, "free": "paid", "probability": 0.5, **changes}


def record() -> dict:
    steps = [
        {"type": "draft", "hand": [MIDAS, CAESAR], "keep": CAESAR},
        {"type": "recruit", "hand": [MIDAS, CAESAR], "plays": [
            {"seat": 0, "kind": "recruit", "leader": MIDAS, "left": 0, "right": 0},
            {"seat": 1, "kind": "discard", "leader": None, "left": 0, "right": 0},
        ]},
    ]
    return {
        "game": {"players": [{"name": n, "wonder": w} for w, n in enumerate("abc")], "viewer": 0, "leaders": True, "expertLeaders": False, "steps": steps, "hand": None, "leaderHand": None},
        "decisions": {
            "0": {"actions": [action(CAESAR, kind="keep"), action(MIDAS, kind="keep")]},
            "1": {"actions": [action(MIDAS), action(CAESAR), action(MIDAS, kind="discard")]},
        },
    }


def test_leader_steps_are_named(monkeypatch):
    monkeypatch.setattr(tracker_games, "score", lambda game, names: None)
    draft, recruit = tracker_games.dump(record())["steps"]
    assert draft["plays"] == {"a": "keep Caesar"}
    assert [m["move"] for m in draft["decision"]["moves"] if m.get("played")] == ["keep Caesar"]
    assert recruit["hand"] == ["Midas", "Caesar"]
    assert recruit["plays"] == {"a": "recruit Midas", "b": "discard ?"}
    assert [m["move"] for m in recruit["decision"]["moves"] if m.get("played")] == ["recruit Midas"]
