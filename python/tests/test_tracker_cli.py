"""The terminal tracker's pure parts: what it asks, the search's gate and
race, the bars and their easing, BGA's table lists, which open table to
join, and the screen from canned events (invented names and ids).

    cd python && uv run python -m pytest tests/test_tracker_cli.py
"""

import pytest

import queue
import threading

from py7wonders_ml import bga_table, scene_motion, tracker_cli, wonder_scenes
from py7wonders_ml.tracker_cli import (
    App,
    Lobby,
    Catalog,
    LobbyTable,
    Model,
    Search,
    Seek,
    Table,
    big_title,
    choose,
    confidence,
    chart_lines,
    ease,
    gated_leader,
    headline,
    parse_lobby,
    parse_tables,
    parse_keys,
    pick,
    prediction,
    question,
    rejection,
    render,
    play_name,
    row_name,
    science_counts,
    search_progress,
    search_started,
    seat_state,
    table_tab,
    turn_ages,
)

CATALOG = Catalog(
    cards={
        0: ("Lumber Yard", 1, "brown", [{"kind": "produce", "n": 1, "names": ["wood"]}]),
        1: ("Altar", 1, "blue", [{"kind": "points", "n": 3, "names": []}]),
        2: ("East Trading Post", 1, "yellow", [{"kind": "discount", "n": 1, "names": ["right", "brown"]}]),
        3: ("Barracks", 1, "red", [{"kind": "shields", "n": 1, "names": []}]),
    },
    boards={0: ("Alexandria", "day"), 1: ("Alexandria", "night"), 2: ("Babylon", "day"), 3: ("Babylon", "night"), 4: ("Rhodos", "day")},
)
PLAYERS = [{"name": "Ada", "wonder": 0}, {"name": "Bo", "wonder": 2}, {"name": "Cleo", "wonder": 4}]


def seat(hand_size: int = 3) -> dict:
    points = {c: 0 for c in ("military", "treasury", "wonder", "civilian", "science", "commercial", "guild")}
    return {"wonder": 0, "stages_built": 0, "stages_total": 3, "coins": 3, "shields": 0, "hand_size": hand_size, "cards": [0], "points": {**points, "total": 1}}


def table_model(next_: str = "turn", acting=(0, 1, 2), hand=(0, 1, 3), steps=None, choosing=False) -> Model:
    view = {"next": next_, "age": 1, "turn": 2, "acting": list(acting), "seats": [seat(), seat(), seat()]}
    game = {"players": PLAYERS, "viewer": 0, "steps": [{"type": "turn"}] if steps is None else steps, "hand": None, "bga": {"table": "1", "gameserver": "1"}}
    return Model(CATALOG, phase="following", game=game, view=view, hand=None if hand is None else list(hand), choosing_side=choosing)


def result(score: float, z: float, spread: float = 0.01, win: float = 0.5) -> dict:
    return {"win": win, "points": 50.0, "rank": score, "score": score, "spread": spread, "z": z, "seats": [win, 0.7 * (1 - win), 0.3 * (1 - win)]}


def moves(*probabilities: float) -> list[dict]:
    return [{"kind": "build", "card": i, "left": 0, "right": 0, "free": "paid", "probability": p} for i, p in enumerate(probabilities)]


# ---- What to ask ----


def test_every_leader_step_asks_once_your_leaders_are_known():
    model = table_model("draft")
    model.view["leader_draft"] = [1, 2]
    assert question(model) is None
    model.game["leaderHand"] = [1]
    assert question(model) is None
    model.game["leaderHand"] = [1, 2]
    assert question(model)[2]["game"]["leaderHand"] == [1, 2]
    for step in ("recruit", "leader_power"):
        assert question(table_model(step))[0] == "search"
        assert question(table_model(step, acting=(1,))) is None


def test_leader_moves_are_named_by_the_leader():
    catalog = Catalog(CATALOG.cards, CATALOG.boards, {7: "Midas"})
    game = {"players": [{"name": "You"}, {"name": "Bo"}, {"name": "Cleo"}], "viewer": 0}
    move = {"card": None, "leader": 7, "left": 0, "right": 0, "free": "paid"}
    assert headline(catalog, {**move, "kind": "keep"}, game)[:2] == ("keep", "Midas")
    assert headline(catalog, {**move, "kind": "discard"}, game) == ("discard", "Midas", "for 3 coins")
    assert row_name(catalog, {**move, "kind": "recruit"}, game) == ("Midas", "recruit")
    assert row_name(catalog, {**move, "kind": "wonder", "stage": 1, "left": 2}, game) == ("Wonder 2", "bury Midas, 2 to Bo")


def test_edifice_moves_say_what_joins_and_what_is_lost():
    catalog = Catalog(CATALOG.cards, CATALOG.boards, edifices={3: "Belvedere", 7: "Factory", 11: "Concentric Castle"})
    game = {"players": PLAYERS, "viewer": 0, "edifices": [3, 7, 11]}
    move = {"card": 1, "stage": 1, "left": 0, "right": 0, "free": "paid"}
    assert headline(catalog, {**move, "kind": "wonder_join"}, game)[:2] == ("build", "Wonder 2 join")
    assert headline(catalog, {**move, "kind": "wonder"}, game)[:2] == ("build", "Wonder 2")
    assert row_name(catalog, {**move, "kind": "wonder_second_join", "effect": "coins", "pawnAge": 3}, game) == ("Wonder 2 join", "coins, pawn to III, bury Altar")
    assert play_name(catalog, "wonder_join", None, False) == "wonder, joined"
    pick = {"card": None, "left": 0, "right": 0, "free": "paid"}
    assert headline(catalog, {**pick, "kind": "age", "picked": [2]}, game) == ("join", "Age II", "pawn to Factory")
    assert headline(catalog, {**pick, "kind": "card", "picked": [2]}, {**game, "bga": {}})[:2] == ("lose", "West Trading Post")
    assert headline(catalog, {**pick, "kind": "tokens", "picked": [1, 0, 1]}, game)[:2] == ("lose", "1 Age I + 1 Age III")
    assert question(table_model("choose"))[0] == "search"
    assert question(table_model("choose", acting=(1,))) is None


def test_a_full_hand_on_your_turn_asks_a_search_with_it():
    endpoint, _, body = question(table_model())
    assert endpoint == "search"
    assert body["game"]["hand"] == [0, 1, 3]


def test_no_search_before_the_hand_fits_or_while_others_act():
    assert question(table_model(hand=(0, 1))) is None  # BGA's hand lags the table
    assert question(table_model(hand=None)) is None
    assert question(table_model(acting=(1,))) is None  # Babylon's extra turn, say


def test_a_discard_build_asks_without_a_hand():
    endpoint, _, body = question(table_model("discard_build", acting=(0,), hand=None))
    assert endpoint == "search"
    assert body["game"]["hand"] is None


def test_the_side_pick_asks_sides_keyed_by_board_not_side():
    model = table_model(steps=[], choosing=True)
    endpoint, key, body = question(model)
    assert endpoint == "sides"
    assert body["game"]["steps"] == []
    model.game = {**model.game, "players": [{**PLAYERS[0], "wonder": 1}, *PLAYERS[1:]]}  # Night placeholder
    assert question(model)[1] == key


def test_a_finished_game_asks_the_odds():
    assert question(table_model("game_over", acting=()))[0] == "odds"


# ---- The search ----


def test_the_gate_keeps_the_top_move_until_another_beats_it_at_z_above_one():
    results = [result(0.50, 0.0), result(0.55, 1.0)]
    assert gated_leader(results, 0) == 0  # z = 1 is not enough
    results[1] = result(0.55, 1.01)
    assert gated_leader(results, 0) == 1
    assert gated_leader([result(0.5, 0.0), None], 0) == 0  # an unsearched move never leads


def test_progress_keeps_the_latest_results_and_marks_moves_out():
    search = search_started("k", {"type": "start", "value": 0.6, "actions": moves(0.7, 0.2, 0.1), "worlds": 128}, started=0.0)
    first = [result(0.70, 0.0), result(0.40, -6.0, spread=0.02), None]
    search_progress(search, {"type": "progress", "worlds": 64, "results": first}, now=1.0)
    assert search.out_at == [None, 64, None]
    # The leader's floor falls below the second move's ceiling: back in the race.
    second = [result(0.60, 0.0, spread=0.06), result(0.45, -2.0, spread=0.02), None]
    search_progress(search, {"type": "progress", "worlds": 128, "results": second}, now=2.0)
    assert search.out_at == [None, None, None]
    assert search.results == second and search.seconds == 2.0
    with pytest.raises(AssertionError):
        search_progress(search, {"type": "progress", "worlds": 128, "results": second}, now=3.0)


def test_confidence_is_the_network_alone_until_two_moves_are_searched():
    search = Search("k", 0.0, actions=moves(0.8, 0.2))
    assert confidence(search) == (0.8, "network")
    search.results = [result(0.6, 0.0), result(0.5, -2.0)]
    sure, source = confidence(search)
    assert source == "search" and sure == pytest.approx(0.977, abs=1e-3)


# ---- Drawing ----


def cells(line) -> str:
    return "".join(t for t, _ in line)


def test_a_chart_writes_every_turn_over_its_column_and_fits():
    lines = ["".join(t for t, _ in line) for line in chart_lines([25, 100, 0, 60], [1, 1, 2, 2], 60, 10)]
    top = next(line for line in lines if "100" in line and "#" not in line.split("100")[-1])
    assert "100" in top
    assert all(any(f"{value}" in line for line in lines) for value in (25, 60))
    assert "Age I " in lines[-1] and "Age II" in lines[-1]
    many = chart_lines([50 + k % 3 for k in range(24)], [1 + k // 8 for k in range(24)], 70, 10)
    assert all(sum(len(t) for t, _ in line) <= 70 for line in many)


def test_easing_starts_bars_at_the_left_and_settles_on_the_goal():
    shown: dict = {}
    targets = {(0, "score"): (0.6, 0.2), (0, "win"): (0.4, 0.4)}
    ease(shown, targets, 0.0)
    assert shown == {(0, "score"): 0.2, (0, "win"): 0.4}
    ease(shown, targets, 0.25)
    assert 0.2 < shown[(0, "score")] < 0.6
    for _ in range(40):
        ease(shown, targets, 0.1)
    assert shown[(0, "score")] == 0.6  # snapped shut: a settled screen stops changing


# ---- Words ----


def test_moves_name_who_is_paid_and_bga_swaps_the_trading_posts():
    game = {"players": PLAYERS, "viewer": 0}
    move = {"kind": "build", "card": 2, "left": 2, "right": 1, "free": "paid"}
    assert headline(CATALOG, move, game) == ("build", "East Trading Post", "pay 2 coins to Bo, 1 to Cleo")
    assert row_name(CATALOG, move, {**game, "bga": {}}) == ("West Trading Post", "2 to Bo, 1 to Cleo")
    wonder = {"kind": "wonder", "card": 1, "stage": 1, "left": 0, "right": 0, "free": "chain"}
    verb, title, detail = headline(CATALOG, wonder, game)
    assert (verb, title) == ("build", "Wonder 2") and "bury Altar" in detail and "free by chain" in detail
    assert headline(CATALOG, {"kind": "discard", "card": 1, "left": 0, "right": 0, "free": "paid"}, game) == ("discard", "Altar", "for 3 coins")
    taken = {"kind": "build", "card": 3, "left": 0, "right": 0, "free": "discard"}
    assert headline(CATALOG, taken, game)[2].split() == "in the pile age I red, 1 shields".split()
    assert headline(CATALOG, taken, {**game, "pile": [0, 0, 3, 1]})[2].startswith("3rd card in the pile")
    assert row_name(CATALOG, taken, {**game, "pile": [3]}) == ("Barracks", "1st in the pile")
    assert [tracker_cli.pile_place(card, list(range(22))) for card in (1, 10, 11, 20)] == ["2nd", "11th", "12th", "21st"]


def test_table_list_is_checked_as_page_data():
    me, tables = parse_tables({"me": "42", "tables": [{"id": "900", "gameserver": "7", "turnBased": False, "players": 4}]})
    assert me == "42" and tables == [Table("900", "7", False, 4)]
    assert parse_tables({"me": "42", "tables": []}) == ("42", [])
    for bad in (None, {"error": "log in to BGA in your browser first"}, {"me": "", "tables": []}, {"me": "42", "tables": [{"id": "9x", "gameserver": "7"}]}):
        with pytest.raises(bga_table.TableError):
            parse_tables(bad)


def tab(id_: str, url: str, active: bool = False) -> dict:
    return {"id": id_, "url": f"https://boardgamearena.com/{url}", "active": active}


def test_the_tables_tab_is_found_by_its_table_id():
    other, lobby_page, game = tab("a", "tableview?table=9001", True), tab("b", "gamepanel?game=sevenwonders&table=900"), tab("c", "tableview?table=900")
    assert table_tab([other, lobby_page, game], "900") == ("c", True)
    assert table_tab([other, lobby_page], "900") == ("b", False)
    assert table_tab([other], "900") is None
    assert table_tab([game, tab("d", "7/sevenwonders?table=900", True)], "900") == ("d", True)  # the active one
    assert table_tab([{"id": "e", "url": "https://notboardgamearena.com/tableview?table=900"}], "900") is None


def test_a_started_game_uses_the_tab_the_table_has(monkeypatch):
    calls: list[tuple] = []
    tabs: list[dict] = []
    monkeypatch.setattr(tracker_cli, "ardia_call", lambda method, params: tabs if method == "list_tabs" else calls.append((method, params.get("tab"))))
    table = Table("900", "7", False, 4)
    tabs[:] = [tab("b", "tableview?table=900")]
    tracker_cli.show_table(table)
    assert calls == [("activate_tab", "b")]
    calls.clear()
    tabs[:] = [tab("b", "table?table=900")]
    tracker_cli.show_table(table)
    assert calls == [("navigate", "b"), ("activate_tab", "b")]
    calls.clear()
    tabs.clear()
    tracker_cli.show_table(table)
    assert calls == [("new_tab", None)]


# ---- Seeking: which open table to join ----

BASE_OPTIONS = {"100": "1", "102": "1", "105": "1", "106": "1", "200": "1", "201": "0", "206": "0", "209": "0"}


def lobby(id_: str = "500", seats: int = 4, filled: int = 1, **changes) -> LobbyTable:
    fields = dict(id=id_, game="1131", status="open", gameserver="0", seats_min=seats, seats=seats, filled=filled, options=dict(BASE_OPTIONS), group=False, tournament=False, cancelled=False, seated=False)
    return LobbyTable(**{**fields, **changes})


def test_a_real_time_base_game_with_any_sides_is_accepted():
    assert rejection(lobby()) is None
    assert rejection(lobby(options={})) is None  # options left out sit at BGA's default: no expansions
    assert rejection(lobby(options={**BASE_OPTIONS, "100": "2"})) is None  # players choose their sides
    assert rejection(lobby(options={**BASE_OPTIONS, "200": "5", "204": "300"})) is None  # a fixed clock
    assert rejection(lobby(options={**BASE_OPTIONS, "201": "2"})) is None  # arena mode


def test_a_game_that_takes_days_is_never_joined():
    assert rejection(lobby(status="asyncopen", options={**BASE_OPTIONS, "200": "12"})) == "turn-based"
    assert rejection(lobby(status="asyncopen", options={})) == "turn-based"
    for speed in ("9", "10", "12", "17", "21"):  # even if BGA called the table real-time
        assert rejection(lobby(options={**BASE_OPTIONS, "200": speed})) == f"option 200 is {speed}"
    assert choose([lobby("1", 3, status="asyncopen"), lobby("2", 7)], set()).id == "2"


def test_three_to_seven_players_only():
    assert rejection(lobby(seats=3)) is None
    assert rejection(lobby(seats=7)) is None
    assert rejection(lobby(seats=2)) == "can start with 2 players"
    assert rejection(lobby(seats=8)) == "takes 8 players"
    assert rejection(lobby(seats_min=2, seats=4)) == "can start with 2 players"  # it may start at two


def test_expansions_and_extra_wonders_rule_a_table_out():
    for option, value in (("102", "2"), ("103", "2"), ("104", "2"), ("105", "2")):
        assert rejection(lobby(options={**BASE_OPTIONS, option: value})) == f"option {option} is {value}"


def test_an_unknown_option_or_value_rules_a_table_out():
    assert rejection(lobby(options={**BASE_OPTIONS, "110": "1"})) == "unknown option 110"  # Cities, say
    assert rejection(lobby(options={**BASE_OPTIONS, "200": "99"})) == "option 200 is 99"
    assert rejection(lobby(options={**BASE_OPTIONS, "204": "fast"})) == "option 204 is fast"


def test_tables_that_cannot_be_joined_are_ruled_out():
    assert rejection(lobby(filled=3, seats=4)) is None
    assert rejection(lobby(filled=4, seats=4)) == "full"
    assert rejection(lobby(game="1")) == "another game"
    assert rejection(lobby(status="setup")) == "not open (setup)"
    for flag in ("group", "tournament", "cancelled", "seated"):
        assert rejection(lobby(**{flag: True})) is not None


def test_the_choice_is_the_fewest_seats_then_the_fewest_open():
    seven, three_empty, three_half, four = lobby("1", 7, 6), lobby("2", 3, 1), lobby("3", 3, 2), lobby("4", 4, 3)
    assert choose([seven, three_empty, three_half, four], set()) == three_half
    assert choose([seven, three_empty, three_half, four], {"3"}) == three_empty  # it refused a join
    assert choose([lobby("9", 3, 1), lobby("8", 3, 1)], set()).id == "8"  # then the older table
    assert choose([lobby("5", 2, 1), lobby("6", options={"105": "2"})], set()) is None


def test_a_lobby_row_that_does_not_parse_is_skipped_but_one_of_yours_must_parse():
    row = {"id": "500", "game": "1131", "status": "open", "gameserver": "0", "seatsMin": 4, "seats": 4, "filled": 1, "options": {"100": "1"}, "group": False, "tournament": False, "cancelled": False, "seated": False}
    parsed = parse_lobby({"me": "42", "open": [row, {**row, "seats": "4"}, {**row, "options": {"100": 1}}, {**row, "id": "x"}], "mine": []})
    assert [table.id for table in parsed.open] == ["500"] and parsed.mine == []
    with pytest.raises(bga_table.TableError):
        parse_lobby({"me": "42", "open": [], "mine": [{**row, "seated": "yes"}]})
    with pytest.raises(bga_table.TableError):
        parse_lobby({"error": "BGA would not list tables"})


def test_seeking_waits_while_you_sit_at_a_table():
    assert seat_state([]) == ("free", [])
    assert seat_state([lobby(status="finished", seated=True)]) == ("free", [])
    waiting = lobby(seated=True)
    assert seat_state([waiting]) == ("waiting", [waiting])
    playing = lobby(status="play", seated=True)
    assert seat_state([waiting, playing]) == ("playing", [playing])
    other = lobby(game="1", status="play", seated=True)
    assert seat_state([other])[0] == "blocked"
    assert seat_state([lobby(game="1", status="asyncplay", seated=True)])[0] == "free"  # turn-based elsewhere
    for status in ("asyncplay", "asyncopen"):  # nor does a slow 7 Wonders game hold you up
        assert seat_state([lobby(status=status, seated=True)])[0] == "free"


def seek_app() -> App:
    """An App with nothing running: seek_step's events land in its inbox."""
    app = App.__new__(App)
    app.inbox, app.stops, app.behind = queue.Queue(), {}, set()
    return app


def events(app: App) -> list[tuple]:
    return [app.inbox.get_nowait() for _ in range(app.inbox.qsize())]


def test_a_seek_step_joins_the_chosen_table_and_records_it(monkeypatch):
    joined, recorded = [], []
    monkeypatch.setattr(tracker_cli, "join_table", joined.append)
    monkeypatch.setattr(tracker_cli.bga_own, "add", lambda me, table: recorded.append((me, table)))
    app, refused = seek_app(), set()
    assert app.seek_step(Lobby("42", [lobby("7", 5, 1), lobby("8", 3, 1)], []), refused, threading.Event())
    assert joined == ["8"] and recorded == [("42", "8")]
    assert [e for e in events(app) if e[0] == "joined"] == [("joined", "42", lobby("8", 3, 1), True)]


def test_a_refused_join_is_remembered_and_seeking_goes_on(monkeypatch):
    def refuse(table):
        raise bga_table.TableError("the table is full")

    monkeypatch.setattr(tracker_cli, "join_table", refuse)
    monkeypatch.setattr(tracker_cli.bga_own, "add", lambda me, table: pytest.fail("recorded a table it did not join"))
    app, refused = seek_app(), set()
    assert not app.seek_step(Lobby("42", [lobby("8", 3, 1)], []), refused, threading.Event())
    assert refused == {"8"} and not [e for e in events(app) if e[0] == "joined"]


def test_no_join_while_you_sit_at_a_table(monkeypatch):
    monkeypatch.setattr(tracker_cli, "join_table", lambda table: pytest.fail("joined while seated"))
    app = seek_app()
    assert not app.seek_step(Lobby("42", [lobby("8", 3, 1)], [lobby("1", game="1", status="play", seated=True)]), set(), threading.Event())
    assert app.seek_step(Lobby("42", [lobby("8", 3, 1)], [lobby("2", seated=True)]), set(), threading.Event())
    assert events(app)[-1] == ("joined", "42", lobby("2", seated=True), False)  # waits for it to start
    assert app.seek_step(Lobby("42", [], [lobby("3", status="play", seated=True)]), set(), threading.Event())
    assert events(app)[-1] == ("found", "42", [Table("3", "0", False, 4)])  # follows it at once


# ---- The screen ----


def searched_model() -> Model:
    model = table_model()
    model.still = True
    _, key, _ = question(model)
    model.search = search_started(key, {"type": "start", "value": 0.6, "actions": moves(0.6, 0.3, 0.1), "worlds": 128}, started=0.0)
    search_progress(model.search, {"type": "progress", "worlds": 64, "results": [result(0.5, 0.0), result(0.6, 2.5, win=0.7), result(0.3, -3.0)]}, now=1.5)
    return model


def text(lines) -> str:
    return "\n".join("".join(t for t, _ in line) for line in lines)


def test_the_screen_shows_the_gated_pick_and_fits_any_terminal():
    model = searched_model()
    assert pick(model.search) == 1
    for width, height in ((140, 60), (108, 50), (89, 49), (100, 30), (60, 16), (40, 8)):
        for details in (False, True):
            model.details = details
            lines = render(model, width, height, now=2.0)
            assert len(lines) == height
            assert all(sum(len(t) for t, _ in line) <= width for line in lines)
            assert text(lines).isascii()
    model.details = False
    assert "BUILD ALTAR" in text(render(model, 40, 8, now=2.0))  # the pick survives the smallest screen
    full = text(render(model, 100, 30, now=2.0))
    assert "70% to win" in full and "Ada" in full and "q quit" in full and "64 of 128 games" in full


def test_the_scene_goes_first_then_the_large_letters():
    model = searched_model()
    scene = "".join(char for char, _ in wonder_scenes.scene("Alexandria", "day")[8]).strip()
    large = "".join(t for t, _ in big_title("Altar", 108)[2]).strip()
    tall, middle, short = (text(render(model, 108, height, now=2.0)) for height in (60, 30, 14))
    assert scene in tall and large in tall
    assert scene not in middle and large in middle
    assert large not in short and "BUILD ALTAR" in short
    assert all("70% to win" in screen for screen in (tall, middle, short))


def test_large_letters_wrap_shrink_and_give_up():
    assert len(big_title("Dispensary", 108)) == 9
    assert all(sum(len(t) for t, _ in line) <= 89 for line in big_title("Chamber of Commerce", 89))
    assert big_title("Fortifications", 40) is None
    narrow = big_title("Shipowners", 87)  # too wide for the full letters, not for the narrow ones
    assert "8" in text(narrow) and text(big_title("Shipowners", 120)) != text(narrow)
    letters = tracker_cli.narrow_letters.NARROW
    names = [*"abcdefghiklmnopqrstuvwxyz", *"ABCDEFGHIJKLMNOPQRSTUVWXYZ", *"01234"]
    assert set(letters) == set(names) and all(row.isascii() for rows in letters.values() for row in rows)
    assert big_title("Fortifications", 40) is None
    assert big_title("Caf\u00e9", 108) is None


def test_a_discard_never_looks_like_a_build():
    model = searched_model()
    shown = text(render(model, 108, 60, now=2.0))
    assert "B U I L D" not in shown  # the letters alone mean build
    model.search.actions[1] = {**model.search.actions[1], "kind": "discard"}
    shown = text(render(model, 108, 60, now=2.0))
    large = lambda word: "".join(t for t, _ in big_title(word, 108)[2]).strip()  # noqa: E731
    assert large("Discard") in shown and large("Altar") not in shown
    band = " ".join(t for line in render(model, 108, 60, now=2.0) for t, style in line if style == "band")
    assert band.split() == "Altar 70% to win 50 points for 3 coins".split()
    assert "DISCARD ALTAR" in text(render(model, 40, 12, now=2.0))


def test_what_the_pick_costs_is_on_the_band():
    model = searched_model()
    model.search.actions[1] = {**model.search.actions[1], "left": 2}
    for width, height in ((108, 60), (60, 16), (40, 12)):
        band = " ".join(t for line in render(model, width, height, now=2.0) for t, style in line if style == "band")
        assert "pay 2 coins to Bo" in band


def test_held_space_shows_every_number():
    model = searched_model()
    model.details = True
    shown = text(render(model, 108, 60, now=2.0))
    assert "EVERY MOVE SEARCHED" in shown and "vs best" in shown and "top rival" in shown
    first = next(line for line in shown.splitlines() if line.strip().startswith("> "))
    assert "Altar" in first and "70.0%" in first and "best" in first
    assert "gears" in shown and "any" not in shown.split("EVERY PLAYER")[1].split("points now")[0]


def test_science_is_counted_per_symbol():
    cards = {1: ("A", 1, "green", [{"kind": "science", "n": 1, "names": ["gear"]}]), 2: ("B", 1, "green", [{"kind": "science", "n": 1, "names": ["tablet"]}]), 3: ("C", 3, "purple", [{"kind": "science_any", "n": 1, "names": []}])}
    assert science_counts(Catalog(cards=cards, boards={}), [1, 1, 2, 3]) == {"gear": 2, "compass": 0, "tablet": 1, "any": 1}


def test_a_lone_turn_belongs_to_the_age_it_ends():
    whole, alone = {"type": "turn", "plays": [{}, {}, {}]}, {"type": "turn", "plays": [{}]}
    steps = [whole] * 6 + [alone] + [whole] * 6
    assert turn_ages(steps, [0, 5, 6, 7, 12, 13]) == [1, 1, 1, 2, 2, 3]


def test_the_end_says_who_won_by_how_much():
    model = table_model("game_over", acting=())
    for seat_, total in zip(model.view["seats"], (62, 43, 43)):
        seat_["points"]["total"] = total
    shown = text(render(model, 108, 60, now=2.0))
    assert "62 points" in shown and "19 ahead of Bo and Cleo" in shown
    model.view["seats"][1]["points"]["total"] = 70
    assert "8 behind Bo" in text(render(model, 108, 60, now=2.0))
    model.view["seats"][1]["points"]["total"] = 62  # coins break the tie
    model.view["seats"][1]["coins"] = 9
    assert "level with Bo, fewer coins" in text(render(model, 108, 60, now=2.0))


# ---- Keys ----


def test_keys_are_told_apart_and_releases_seen():
    assert parse_keys("q ") == ([("press", "q"), ("press", " ")], "")
    assert parse_keys("\x1b[32;1:3u") == ([("release", " ")], "")
    assert parse_keys("\x1b[32;1:2u\x1b[32u") == ([("press", " "), ("press", " ")], "")
    assert parse_keys("\x1b[?3u") == ([(tracker_cli.RELEASES, "")], "")
    assert parse_keys("\x1b[?0u") == ([], "")  # understood, but no releases
    assert parse_keys("\x1b[99;5u") == ([("press", "\x03")], "")  # Ctrl+C
    assert parse_keys("\x1b[A\x1b[1;1:3A") == ([], "")  # an arrow is no key of ours


def test_a_key_sequence_split_between_reads_is_joined():
    events, rest = parse_keys("s\x1b[32;1")
    assert events == [("press", "s")]
    assert parse_keys(rest + ":3u") == ([("release", " ")], "")


def test_the_chart_keeps_the_searchs_own_number():
    app = bare_app()
    app.model.search = search_started("k", {"type": "start", "value": 0.6, "actions": moves(1.0), "worlds": 64}, started=0.0)
    app.apply_stream("search", "k", {"type": "progress", "worlds": 64, "results": [result(0.6, 0.0, win=0.7)]}, 1.0)
    app.apply(("chances", 1, [0.9, 0.05, 0.05]))
    app.apply(("chances", 0, [0.4, 0.3, 0.3]))
    assert app.model.history[1][0] == 0.7 and app.model.history[0][0] == 0.4


def bare_app() -> App:
    app = App.__new__(App)
    app.model, app.stops, app.inbox, app.space_at = table_model(), {}, queue.Queue(), float("-inf")
    app.behind, app.asked, app.ticket = set(), None, 0
    return app


def test_space_is_held_where_releases_are_reported_and_switches_elsewhere():
    app = bare_app()
    app.key(tracker_cli.RELEASES, "")
    app.space(True, 0.0)
    app.space(True, 0.5)
    assert app.model.details
    app.space(False, 0.6)
    assert not app.model.details
    app = bare_app()
    for now in (0.0, 0.5, 0.55, 0.6):  # one long press: the key repeats
        app.space(True, now)
    assert app.model.details
    app.space(True, 2.0)
    assert not app.model.details


def test_seats_show_their_chances_and_how_their_last_plays_rate():
    model = table_model(acting=())  # waiting: the last search's chances stay up
    model.chances = [0.5, 0.35, 0.15]
    model.ratings = {
        1: {"seat": 1, "kind": "build", "card": 1, "rating": 1.0, "place": 1, "best": {"kind": "build", "card": 1}, "people": {"probability": 0.62, "predicted": True, "likeliest": {"kind": "build", "card": 1, "probability": 0.62}}},
        2: {"seat": 2, "kind": "discard", "card": None, "rating": 0.1, "place": 4, "best": {"kind": "build", "card": 3}, "people": {"probability": 0.08, "predicted": False, "likeliest": {"kind": "wonder", "card": None, "probability": 0.5}}},
    }
    model.details = True
    model.expected = {}
    rows = text(render(model, 108, 60, now=2.0)).splitlines()
    (bo, bo_play), (cleo, cleo_play) = ([row for row in rows if name in row] for name in ("Bo", "Cleo"))
    assert "35%" in bo and "15%" in cleo
    assert bo_play.split() == "Bo Altar the same 62% the same -".split()
    assert cleo_play.split() == "Cleo discard Barracks 8% wonder stage -".split()


def test_plays_are_rated_once_a_turn_and_late_ratings_are_dropped():
    app = bare_app()
    asked = []
    app.spawn = lambda role, target: asked.append(role)
    app.rate_plays(app.model.game)
    app.rate_plays(app.model.game)
    assert asked == ["rate"]
    app.apply(("rated", 0, 0, [{"seat": 1, "people": None}], None))  # an earlier turn's
    assert app.model.ratings == {}
    app.apply(("rated", 1, 0, [{"seat": 1, "people": None}], None))
    assert app.model.ratings == {1: {"seat": 1, "people": None}}


def test_predictions_add_up_over_the_game_without_forced_plays():
    def people(probability, predicted, options=5):
        return {"probability": probability, "predicted": predicted, "options": options}

    model = table_model(acting=())
    model.expected = {0: {1: people(0.6, True)}, 1: {1: people(0.2, False)}, 2: {1: people(1.0, True, options=1)}}
    assert prediction(model, 1) == (1, 2, pytest.approx(0.4))
    assert prediction(model, 2) is None
    model.view["next"], model.details = "game_over", True
    row = next(line for line in text(render(model, 89, 49, now=2.0)).splitlines() if "1 of 2" in line)
    assert "Bo" in row and "40%" in row


def test_the_waiting_screens_say_what_is_going_on():
    model = Model(CATALOG, find_next_at=17.0)
    assert "next check in 7 s" in text(render(model, 100, 30, now=10.0))
    model = Model(CATALOG, phase="choosing", tables=[Table("1", "1", False, 3), Table("2", "1", True, 4)])
    shown = text(render(model, 100, 30, now=0.0))
    assert "1  3 players" in shown and "turn-based" in shown
    model = Model(CATALOG, phase="seeking", seek=Seek(doing="no table to join yet", detail="12 open, 3 the engine plays", read_at=9.0))
    shown = text(render(model, 60, 16, now=10.0))
    assert "no table to join yet" in shown and "3 the engine plays" in shown


# ---- Motion ----


def test_scenes_move_little_and_stay_ascii():
    for name in wonder_scenes.WONDERS:
        for side in ("day", "night"):
            board = (name, side)
            assert scene_motion.frame(board, None) == [list(row) for row in wonder_scenes.scene(*board)]
            frames = [scene_motion.frame(board, 20 + k / 10) for k in range(80)]
            changed = sum(a != b for one, two in zip(frames, frames[1:]) for r, q in zip(one, two) for a, b in zip(r, q))
            assert 0 < changed / 79 < 0.05 * wonder_scenes.WIDTH * wonder_scenes.HEIGHT
            colours = wonder_scenes.palette(*board)
            assert all(char.isascii() and char.isprintable() and (char == " " or key in colours) for row in frames[-1] for char, key in row)


def test_the_lighthouse_draws_whole_rows_at_every_angle():
    colours = wonder_scenes.palette(*scene_motion.LIGHTHOUSE)
    ships = [scene_motion.Ship(berth, 3 + berth % 5, berth < 3) for berth in range(len(scene_motion.BERTHS))]
    for mode in ("dark", "turning", "fixed"):
        for t in [None, *(k / 10 for k in range(75))]:
            rows = scene_motion.lighthouse(mode, ships, t)
            assert len(rows) == wonder_scenes.HEIGHT and all(len(row) == wonder_scenes.WIDTH for row in rows)
            assert all(char.isascii() and (char == " " or key in colours) for row in rows for char, key in row)


def test_the_lighthouse_keeps_its_tower():
    drawn = scene_motion.lighthouse("dark", [], None)
    painted = wonder_scenes.scene(*scene_motion.LIGHTHOUSE)
    for y in (0, 1, *range(4, scene_motion.SEA)):
        assert [drawn[y][x][0] for x in scene_motion.TOWER] == [painted[y][x][0] for x in scene_motion.TOWER]


def test_the_lamp_flares_only_as_the_beam_passes_you():
    def flare(t):  # the long ray crosses the lamp's row on both sides
        row = scene_motion.lighthouse("turning", [], t)[2]
        return row[scene_motion.LAMP[0] - 8][0] in "-=" and row[scene_motion.LAMP[0] + 8][0] in "-="

    assert flare(scene_motion.TURN_S / 4)
    assert not any(flare(scene_motion.TURN_S * share) for share in (0, 0.1, 0.5, 0.75))


def test_a_table_keeps_its_ship_while_it_is_open():
    first = tracker_cli.berths({}, [("a", 3, True), ("b", 4, False)])
    second = tracker_cli.berths(first, [("c", 3, True), ("b", 4, False)])
    assert second["b"] == first["b"] and second["c"] == first["a"]
    many = [(str(i), 3, i == 30) for i in range(31)]
    assert "30" in tracker_cli.berths({}, many) and len(tracker_cli.berths({}, many)) == len(scene_motion.BERTHS)


def test_new_advice_settles_and_the_band_never_waits():
    model = searched_model()
    model.still = False
    tracker_cli.watch_title(model, 100.0)
    settled = text(render(model, 108, 60, now=101.5))
    fresh = text(render(model, 108, 60, now=100.2))
    letters = "".join(t for t, _ in big_title("Altar", 108)[2]).strip()
    assert letters in settled and letters not in fresh
    assert "70% to win" in fresh
    tracker_cli.watch_title(model, 102.0)
    assert model.title_since == 100.0  # the same move: nothing settles again


# ---- When to look for a table ----


def test_seeking_waits_for_enter_and_s_stops_it():
    app = bare_app()
    spawned = []
    app.spawn = lambda role, target: spawned.append(role)
    app.model = Model(CATALOG, phase="seeking", seek=Seek(doing=tracker_cli.READY, over=True))
    assert "ENTER find a table" in text(render(app.model, 100, 30, now=0.0))
    app.key("press", " ")
    assert spawned == []
    app.key("press", "\r")
    assert spawned == ["find"] and not app.model.seek.over
    app.key("press", "s")
    assert app.model.seek.over
    app.apply(("seek", {"read": True, "doing": "no table to join yet"}))  # the last read, too late
    assert app.model.seek.doing == "stopped looking"


def test_enter_after_a_game_looks_for_the_next_one_only():
    app = bare_app()
    spawned = []
    app.spawn = lambda role, target: spawned.append(role)
    app.key("press", "\r")  # mid-game: nothing
    assert spawned == [] and app.model.phase == "following"
    app.model = table_model("game_over", acting=())
    app.model.table, app.model.holds = Table("7", "1", False, 3), True
    app.key("press", "\r")
    assert spawned == ["find"]
    assert app.model.phase == "seeking" and app.model.game is None and app.model.holds
    # BGA may still list the finished table as running: it is not followed again.
    app.seek_step(Lobby("42", [], [lobby("7", status="play", seated=True)]), set(), threading.Event())
    assert not any(event[0] == "found" for event in events(app))


def test_a_stop_just_before_joining_joins_nothing(monkeypatch):
    monkeypatch.setattr(tracker_cli, "join_table", lambda table: pytest.fail("joined after the stop"))
    stop = threading.Event()
    stop.set()
    assert seek_app().seek_step(Lobby("42", [lobby("8", 3, 1)], []), set(), stop)


# ---- Leaving a table ----


def waiting_app(monkeypatch, mine, leave) -> App:
    """An app waiting at table 8, with BGA's answers canned."""
    app = bare_app()
    app.model = Model(CATALOG, phase="seeking", seek=Seek())
    app.spawn = lambda role, target: target(threading.Event()) if role == "find" and app.model.phase == "joined" else None
    monkeypatch.setattr(tracker_cli, "read_lobby", lambda want_open: Lobby("42", [], mine))
    monkeypatch.setattr(tracker_cli, "leave_table", leave)
    app.watch_joined("42", lobby("8", 3, 1, seated=True), False)
    return app


def test_x_leaves_a_waiting_table_and_never_takes_it_again(monkeypatch):
    left = []
    app = waiting_app(monkeypatch, [lobby("8", 3, 1, seated=True)], left.append)
    assert "x leave, find another" in text(render(app.model, 100, 30, now=0.0))
    app.key("press", "x")
    app.key("press", "x")  # twice: once is enough
    assert left == ["8"]
    app.apply(app.inbox.get_nowait())
    assert app.model.phase == "seeking" and not app.model.seek.over
    monkeypatch.setattr(tracker_cli, "join_table", lambda table: pytest.fail(f"joined {table} again"))
    assert not app.seek_step(Lobby("42", [lobby("8", 3, 1)], [lobby("8", 3, 1, seated=True)]), set(), threading.Event())


def test_x_follows_a_game_that_has_just_started_instead_of_leaving(monkeypatch):
    app = waiting_app(monkeypatch, [lobby("8", status="play", seated=True)], lambda table: pytest.fail("left a running game"))
    app.key("press", "x")
    assert app.inbox.get_nowait()[0] == "found"


def test_a_refused_leave_keeps_the_seat(monkeypatch):
    def refuse(table):
        raise bga_table.TableError("no")

    app = waiting_app(monkeypatch, [lobby("8", 3, 1, seated=True)], refuse)
    app.key("press", "x")
    app.apply(app.inbox.get_nowait())
    assert app.model.phase == "joined" and "could not leave: no" in text(render(app.model, 100, 30, now=0.0))
    assert tracker_cli.can_leave(app.model)


def test_x_does_nothing_in_a_game(monkeypatch):
    monkeypatch.setattr(tracker_cli, "leave_table", lambda table: pytest.fail("left a running game"))
    app = bare_app()
    app.spawn = lambda role, target: pytest.fail("started something")
    app.key("press", "x")
    assert app.model.phase == "following"


# ---- Starting the server ----


def test_only_a_server_on_this_machine_is_started():
    with pytest.raises(tracker_cli.ServerDown, match="another machine"):
        tracker_cli.start_server(tracker_cli.Client("http://192.0.2.1:8765"))


def test_a_server_that_stops_while_starting_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(tracker_cli, "SERVER_LOG", tmp_path / "server.log")
    monkeypatch.setattr(tracker_cli.sys, "executable", "/usr/bin/false")
    with pytest.raises(tracker_cli.ServerDown, match="stopped while starting"):
        tracker_cli.start_server(tracker_cli.Client("http://127.0.0.1:9"))
