"""The tracker when BGA's log is not what it expects: the game page takes over
(invented players and ids)."""

import random

import pytest

from py7wonders_ml import bga_page, bga_table, bga_watch, tracker_check, tracker_cli
from py7wonders_ml.bga_table import Checks, Reading

RING = ["11", "12", "13"]
SETUP = {
    "players": {player: {"name": name, "wonder": wonder} for player, name, wonder in zip(RING, ("Ada", "Bo", "Cleo"), (1, 2, 3))},
    "playerorder": RING,
    "neighbours": {"left": "12", "right": "13"},
    "leaders": False,
    "edifice": False,
}


def card(id_: int, engine: int, **place) -> dict:
    return {"id": id_, "type": str(tracker_check.BGA_TYPE[engine]), **place}


def page(hand=(0, 1, 2, 3, 4, 13), state=30, **changes) -> dict:
    players = {player: {"wonder": wonder, "coin": 5, "wonderStep": 0, "victory": 0, "defeat": 0} for player, wonder in zip(RING, (1, 2, 3))}
    tableau = [card(90 + seat, engine, location="tableau", locationArg=int(player)) for seat, (player, engine) in enumerate(zip(RING, (14, 15, 16)))]
    shown = {"players": players, "tableau": tableau, "hand": {str(k): card(k, engine) for k, engine in enumerate(hand)}, "age": 1, "discardCount": 0, "gamestate": {"id": state, "active_player": "11"}, "cardChosen": {"card_id": None}, "packet": 7}
    return {**shown, **changes}


def packets(*notes: dict) -> list[dict]:
    return [{"channel": "/table/t1", "packet_id": str(number), "data": [note]} for number, note in enumerate(notes, 1)]


def state(number: int, active: str = "11") -> dict:
    return {"type": "gameStateChange", "args": {"id": number, "active_player": active}, "log": ""}


def waiting(*players: str) -> dict:
    return {"type": "gameStateMultipleActiveUpdate", "args": list(players), "log": ""}


def test_the_page_gives_the_turn_the_hand_and_the_cities():
    shown = bga_page.snapshot(page(), RING, 0, [])
    assert (shown["age"], shown["turn"], shown["pile"]) == (1, 2, None)
    assert shown["hands"][0] == [0, 1, 2, 3, 4, 13]
    assert [seat["cards"] for seat in shown["seats"]] == [[14], [15], [16]]
    players = page()["players"]
    players["12"].update(victory=122, defeat=1)
    won = bga_page.snapshot(page(players=players), RING, 0, [])["seats"][1]
    assert (won["victories"], won["defeats"]) == ([2, 2, 1], 1)  # a digit per age, Age I last


def test_a_choice_already_made_does_not_move_the_turn():
    shown = bga_page.snapshot(page(hand=(0, 1, 2, 3, 4), cardChosen={"card_id": 77}), RING, 0, [])
    assert shown["turn"] == 2


def test_a_page_without_a_hand_or_of_another_shape_is_refused():
    with pytest.raises(bga_page.PageError, match="no hand"):
        bga_page.snapshot(page(hand=()), RING, 0, [])
    with pytest.raises(bga_page.PageError, match="changed"):
        bga_page.snapshot({**page(), "players": {}}, RING, 0, [])


def test_the_neighbour_holds_what_you_passed():
    seats = [{"cards": [14]}, {"cards": []}, {"cards": []}]
    dealt = [[0, 1, 2, 3, 4, 13, 14]]
    assert bga_page.passed_on(dealt, seats, 0, 2, 1)[1] == [0, 1, 2, 3, 4, 13]
    assert bga_page.passed_on(dealt, seats, 0, 2, 2)[2] == [0, 1, 2, 3, 4, 13]  # Age II passes the other way


def test_a_log_that_does_not_add_up_gives_way_to_the_page():
    for log in (packets(state(30)), packets({"type": "cardsPlayed", "args": {}, "log": ""}, state(30))):
        reading = bga_table.read_log(SETUP, log, "11")
        assert reading.trouble is not None
        settled = bga_table.settle(reading, SETUP, log, "11", page())
        assert settled.hand == [0, 1, 2, 3, 4, 13] and settled.game["snapshot"]["turn"] == 2
        assert settled.trouble == reading.trouble


def test_an_unreadable_page_leaves_the_log_as_it_was():
    reading = Reading(None, None, "broken")
    assert bga_table.settle(reading, SETUP, packets(state(30)), "11", {"players": {}}) is reading


def test_whose_turn_it_is():
    assert bga_table.my_turn(packets(waiting("11", "12"), state(30)), "11")
    assert not bga_table.my_turn(packets(waiting("11", "12"), state(30), waiting("12")), "11")
    assert bga_table.my_turn(packets(state(38, "11")), "11") and not bga_table.my_turn(packets(state(38, "12")), "11")
    assert not bga_table.my_turn(packets(state(40)), "11")


def test_the_page_is_read_once_a_turn_and_at_once_in_trouble():
    checks, fine = Checks(), Reading({}, [])
    log = packets(state(30))
    assert not checks.due(fine, log)  # advice first
    assert checks.due(fine, log)
    checks.checked(log)
    assert not checks.due(fine, log)
    broken = Reading({}, [], "trouble")
    more = packets(state(30), state(40))
    assert checks.due(broken, more)
    checks.checked(more)
    assert not checks.due(broken, more)  # the same log again: nothing new to learn


def test_the_screen_never_waits_in_silence():
    from test_tracker_cli import table_model, text

    model = table_model(hand=None)
    model.your_turn = True
    assert "BGA waits for you" in text(tracker_cli.render(model, 100, 30, now=0.0))
    model.trouble, model.outdated = "BGA waits for you, the log does not", True
    shown = text(tracker_cli.render(model, 100, 30, now=0.0))
    assert "goes by the table as BGA shows it" in shown and "the tracker was updated" in shown


def test_a_dead_server_is_started_again(monkeypatch):
    answers = [tracker_cli.ServerDown("gone"), {}]
    client = tracker_cli.Client("http://127.0.0.1:9")

    def get(path):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(client, "get", get)
    started = []
    monkeypatch.setattr(tracker_cli, "start_server", lambda c: started.append(c) or "process")
    monkeypatch.setattr(tracker_cli, "stop_server", lambda process: started.append("stopped"))
    server = tracker_cli.OwnServer(client)
    assert server.ensure() and started == [client]
    assert not server.ensure()
    server.stop()
    server.stop()
    assert started == [client, "stopped"]


@pytest.mark.skipif(not tracker_check.TABLES.is_dir(), reason="no recorded tables here")
@pytest.mark.parametrize("damage", [False, True])
def test_recorded_tables_always_have_advice(damage):
    import collections

    rng, counts = random.Random(4), collections.Counter()
    paths = bga_watch.record_paths(tracker_check.TABLES)
    for path in rng.sample(paths, 80):
        table = tracker_check.live_table(bga_watch.read_record(path), rng) if tracker_check.bga_games.finished_base_game(bga_watch.read_record(path)) else None
        turns = [] if table is None else [truth for truth in table.truths if truth is not None and truth["next"] == "turn"]
        if len(turns) == 18:
            assert tracker_check.check(table, rng, damage, counts) is None, path.name
    assert counts["waits"] > 200
