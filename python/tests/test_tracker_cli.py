"""The terminal tracker's pure parts: what it asks, the search's gate and
race, the bars and their easing, BGA's table lists, which open table to
join, and the screen from canned events (invented names and ids).

    cd python && uv run python -m pytest tests/test_tracker_cli.py
"""

import pytest

import queue
import threading

from py7wonders_ml import bga_table, tracker_cli
from py7wonders_ml.tracker_cli import (
    App,
    Lobby,
    Catalog,
    LobbyTable,
    Model,
    Search,
    Seek,
    Table,
    bar,
    big_title,
    choose,
    confidence,
    ease,
    gated_leader,
    headline,
    parse_lobby,
    parse_tables,
    pick,
    prediction,
    question,
    rejection,
    render,
    row_name,
    search_progress,
    search_started,
    seat_state,
    table_tab,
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
    return {"wonder": 0, "stages_built": 0, "stages_total": 3, "coins": 3, "shields": 0, "hand_size": hand_size, "points": {**points, "total": 1}}


def table_model(next_: str = "turn", acting=(0, 1, 2), hand=(0, 1, 3), steps=None, choosing=False) -> Model:
    view = {"next": next_, "age": 1, "turn": 2, "acting": list(acting), "seats": [seat(), seat(), seat()]}
    game = {"players": PLAYERS, "viewer": 0, "steps": [{"type": "turn"}] if steps is None else steps, "hand": None, "bga": {"table": "1", "gameserver": "1"}}
    return Model(CATALOG, phase="following", game=game, view=view, hand=None if hand is None else list(hand), choosing_side=choosing)


def result(score: float, z: float, spread: float = 0.01, win: float = 0.5) -> dict:
    return {"win": win, "points": 50.0, "rank": score, "score": score, "spread": spread, "z": z, "seats": [win, 0.7 * (1 - win), 0.3 * (1 - win)]}


def moves(*probabilities: float) -> list[dict]:
    return [{"kind": "build", "card": i, "left": 0, "right": 0, "free": "paid", "probability": p} for i, p in enumerate(probabilities)]


# ---- What to ask ----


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


def test_a_bar_spans_its_width_and_its_whisker_narrows_with_the_spread():
    wide = bar(0.5, 0.05, 30, ("", "dim", "faint"))
    narrow = bar(0.5, 0.01, 30, ("", "dim", "faint"))
    assert len(cells(wide)) == len(cells(narrow)) == 30
    assert cells(wide).count("─") > cells(narrow).count("─") > 0
    solid = lambda line: sum(len(t) for t, style in line if style == "" and "█" in t)  # noqa: E731
    assert solid(wide) < solid(narrow)  # the solid part reaches the bottom of the interval
    # The axis ends: a speck at RANK_LOW and below, full at RANK_HIGH and above.
    assert cells(bar(0.0, 0.0, 10, ("", "", ""))).strip() == "▏"
    assert cells(bar(0.9, 0.0, 10, ("", "", ""))) == "█" * 10
    assert "─" not in cells(bar(0.5, 0.05, 30, ("faint", "faint", "")))  # no whisker style: none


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
    game = {"players": PLAYERS, "viewer": 0, "bga": {}}
    move = {"kind": "build", "card": 2, "left": 2, "right": 1, "free": "paid"}
    assert headline(CATALOG, move, game) == ("BUILD WEST TRADING POST", "pay 2 coins to Bo · 1 to Cleo")
    assert row_name(CATALOG, move, game, wide=True) == ("West Trading Post", " · 2 to Bo · 1 to Cleo")
    assert row_name(CATALOG, move, game, wide=False) == ("West Trading Post", "")
    wonder = {"kind": "wonder", "card": 1, "stage": 1, "left": 0, "right": 0, "free": "chain"}
    assert headline(CATALOG, wonder, game) == ("WONDER STAGE 2", "bury Altar · free by chain")
    assert row_name(CATALOG, wonder, game, wide=False) == ("W2 Altar", "")  # stages told apart by the card
    title, detail = headline(CATALOG, {**move, "free": "discard"}, {"players": PLAYERS, "viewer": 0})
    assert title == "BUILD EAST TRADING POST FROM THE PILE" and "yellow card" in detail
    assert headline(CATALOG, {**move, "kind": "discard"}, game)[0] == "DISCARD WEST TRADING POST"


# ---- BGA ----


def test_table_list_is_checked_as_page_data():
    me, tables = parse_tables({"me": "42", "tables": [{"id": "900", "gameserver": "7", "turnBased": False, "players": 4}]})
    assert me == "42" and tables == [Table("900", "7", False, 4)]
    assert parse_tables({"me": "42", "tables": []}) == ("42", [])
    for bad in (None, {"error": "log in to BGA in your browser first"}, {"me": "", "tables": []}, {"me": "42", "tables": [{"id": "9x", "gameserver": "7"}]}):
        with pytest.raises(bga_table.TableError):
            parse_tables(bad)


def test_the_tables_tab_is_found_by_its_table_id():
    table = Table("900", "7", False, 4)
    tabs = [
        {"id": "a", "url": "https://boardgamearena.com/7/sevenwonders?table=9001", "active": False},
        {"id": "b", "url": "https://boardgamearena.com/table?table=900", "active": False},  # the lobby
        {"id": "c", "url": "https://boardgamearena.com/7/sevenwonders?table=900", "active": False},
        {"id": "d", "url": "https://en.boardgamearena.com/7/sevenwonders?table=900", "active": True},
    ]
    assert table_tab(tabs, table) == "d"
    assert table_tab(tabs[:3], table) == "c"
    assert table_tab(tabs[:2], table) is None


# ---- Seeking: which open table to join ----

BASE_OPTIONS = {"100": "1", "102": "1", "105": "1", "106": "1", "200": "1", "201": "0", "206": "0", "209": "0"}


def lobby(id_: str = "500", seats: int = 4, filled: int = 1, **changes) -> LobbyTable:
    fields = dict(id=id_, game="1131", status="open", gameserver="0", seats_min=seats, seats=seats, filled=filled, options=dict(BASE_OPTIONS), group=False, tournament=False, cancelled=False, seated=False)
    return LobbyTable(**{**fields, **changes})


def test_a_base_game_table_with_any_sides_and_speed_is_accepted():
    assert rejection(lobby()) is None
    assert rejection(lobby(options={})) is None  # options left out sit at BGA's default: no expansions
    assert rejection(lobby(options={**BASE_OPTIONS, "100": "2"})) is None  # players choose their sides
    assert rejection(lobby(status="asyncopen", options={**BASE_OPTIONS, "200": "17"})) is None  # one move a day
    assert rejection(lobby(options={**BASE_OPTIONS, "200": "5", "204": "300"})) is None  # a fixed clock
    assert rejection(lobby(options={**BASE_OPTIONS, "201": "2"})) is None  # arena mode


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
    playing = lobby(status="asyncplay", seated=True)
    assert seat_state([waiting, playing]) == ("playing", [playing])
    other = lobby(game="1", status="play", seated=True)
    assert seat_state([other])[0] == "blocked"
    assert seat_state([lobby(game="1", status="asyncplay", seated=True)])[0] == "free"  # turn-based elsewhere


def seek_app() -> App:
    """An App with nothing running: seek_step's events land in its inbox."""
    app = App.__new__(App)
    app.inbox, app.stops = queue.Queue(), {}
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
    _, key, _ = question(model)
    model.search = search_started(key, {"type": "start", "value": 0.6, "actions": moves(0.6, 0.3, 0.1), "worlds": 128}, started=0.0)
    search_progress(model.search, {"type": "progress", "worlds": 64, "results": [result(0.5, 0.0), result(0.6, 2.5, win=0.7), result(0.3, -3.0)]}, now=1.5)
    return model


def text(lines) -> str:
    return "\n".join("".join(t for t, _ in line) for line in lines)


def test_the_screen_shows_the_gated_pick_and_fits_any_terminal():
    model = searched_model()
    assert pick(model.search) == 1
    for width, height in ((100, 30), (60, 16), (40, 8), (30, 4)):
        lines = render(model, width, height, now=2.0)
        assert len(lines) == height
        assert all(sum(len(t) for t, _ in line) <= width for line in lines)
        assert "BUILD ALTAR" in text(lines)  # the pick survives the smallest screen
    full = text(render(model, 100, 30, now=2.0))
    assert "70% to win" in full and "Ada" in full and "q quit" in full and "64 of 128 worlds" in full
    assert "  out" in full  # the third move fell out of the race


def test_the_pick_is_in_block_letters_where_they_fit():
    assert text(big_title("BUILD ALTAR", 89, 49)).splitlines()[0].strip().startswith("█▀▄ █ █ █ █")
    assert len(big_title("BUILD ALTAR", 89, 32)) == 3
    assert big_title("BUILD ALTAR", 89, 31) == [[("     BUILD ALTAR", "accent")]]  # too short
    longest = big_title("DISCARD CHAMBER OF COMMERCE", 89, 49)
    assert len(longest) == 6 and all(len(row) <= 89 for row in text(longest).splitlines())
    assert len(big_title("BUILD CAFÉ", 89, 49)) == 1  # a letter without blocks


def test_what_the_pick_costs_is_on_a_label():
    model = searched_model()
    model.search.actions[1] = {**model.search.actions[1], "left": 2}
    for width, height in ((89, 49), (60, 16)):
        labels = [t for line in render(model, width, height, now=2.0) for t, style in line if style == "banner"]
        assert labels == [" pay 2 coins to Bo "]


def test_rows_stay_in_the_networks_order_and_the_marker_follows_the_gate():
    model = searched_model()
    rows = [line for line in text(render(model, 100, 30, now=2.0)).splitlines() if "%" in line and "█" in line and "to win" not in line]
    assert [row.split()[1 if row.lstrip().startswith("▸") else 0] for row in rows] == ["Lumber", "Altar", "West"]
    assert sum("▸" in row for row in rows) == 1 and "▸ Altar" in "\n".join(rows)
    model.search.results[1] = result(0.6, 0.9, win=0.7)  # no longer past the gate
    shown = text(render(model, 100, 30, now=2.0))
    assert "BUILD LUMBER YARD" in shown and "▸ Lumber Yard" in shown


def test_seats_show_their_chances_and_how_their_last_plays_rate():
    model = table_model(acting=())  # waiting: the last search's chances stay up
    model.chances = [0.5, 0.35, 0.15]
    model.ratings = {
        1: {"seat": 1, "kind": "build", "card": 1, "rating": 1.0, "place": 1, "best": {"kind": "build", "card": 1}, "people": {"probability": 0.62, "predicted": True, "likeliest": {"kind": "build", "card": 1, "probability": 0.62}}},
        2: {"seat": 2, "kind": "discard", "card": None, "rating": 0.1, "place": 4, "best": {"kind": "build", "card": 3}, "people": {"probability": 0.08, "predicted": False, "likeliest": {"kind": "wonder", "card": None, "probability": 0.5}}},
    }
    rows = text(render(model, 100, 30, now=2.0)).splitlines()
    (bo, bo_play), (cleo, cleo_play) = ([row for row in rows if name in row] for name in ("Bo", "Cleo"))
    assert "35%" in bo and "15%" in cleo
    assert bo_play.split() == "Bo Altar its pick 62% · predicted it".split()
    assert cleo_play.split() == "Cleo discard 10% · prefers Barracks 8% · expected wonder stage".split()


def test_plays_are_rated_once_a_turn_and_late_ratings_are_dropped():
    app = App.__new__(App)
    app.model, app.stops, app.inbox = table_model(), {}, queue.Queue()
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
    assert "1 of 2 · 40% avg" in text(render(model, 89, 49, now=2.0))
    model.view["next"] = "game_over"
    assert "1 of 2 · 40% avg" in text(render(model, 89, 49, now=2.0))


def test_the_waiting_screens_say_what_is_going_on():
    model = Model(CATALOG, find_next_at=17.0)
    assert "next check in 7 s" in text(render(model, 100, 30, now=10.0))
    model = Model(CATALOG, phase="choosing", tables=[Table("1", "1", False, 3), Table("2", "1", True, 4)])
    shown = text(render(model, 100, 30, now=0.0))
    assert "2 tables" in shown and "turn-based" in shown
    model = Model(CATALOG, phase="seeking", seek=Seek(doing="no table to join yet", detail="12 open · 3 the engine plays", read_at=9.0))
    shown = text(render(model, 60, 16, now=10.0))
    assert "no table to join yet" in shown and "3 the engine plays" in shown
