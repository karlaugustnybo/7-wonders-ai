"""Play real BGA tables through the tracker as if the viewer sat there live.

    cd python && uv run python -m py7wonders_ml.tracker_check --seconds 50

Run it after any change to how a table is read (``bga_table``, ``bga_games``,
``bga_page``, the Rust tracker). Every recorded table is fed to it update by
update from a random seat. The records are a spectator's, so the viewer's
private notes are made up to match the finished game, in the order BGA sends
them. At each update BGA waits for the viewer, the hand must be right and the
table must be ready for advice. With ``--break``, one update of each table is
also damaged (dropped, or a play turned into something unknown): the table
must then come from BGA's page and still be the right one.

It writes nothing and reads no BGA page: the page is made from the finished
game's state, as BGA would show it.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import collections  # noqa: E402
import copy  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import py7wonders  # noqa: E402

from . import bga_games, bga_own, bga_page, bga_table, bga_watch  # noqa: E402

TABLES = Path(__file__).resolve().parents[2] / "data" / "bga-live" / "tables"
BGA_TYPE = {engine: kind for kind, engine in bga_games.BGA_CARD_TYPES.items()}
TELLING = ("cardsPlayed", "gameStateChange", "message")  # notes after which a table may look different


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tables", type=Path, default=TABLES, help="folder of bga_watch table records")
    ap.add_argument("--seconds", type=float, default=50.0, help="how long to go on")
    ap.add_argument("--seed", type=int, default=0, help="which tables, seats and damage")
    ap.add_argument("--break", dest="damage", action="store_true", help="damage each log once: the page must take over")
    args = ap.parse_args(argv)
    rng, own = random.Random(args.seed), bga_own.load()
    paths = bga_watch.record_paths(args.tables)
    rng.shuffle(paths)
    ends = time.monotonic() + args.seconds
    counts: collections.Counter = collections.Counter()
    troubles: collections.Counter = collections.Counter()
    examples: dict[str, str] = {}
    for path in paths:
        if time.monotonic() > ends:
            break
        record = bga_watch.read_record(path)
        if own.holds(record) or not bga_games.finished_base_game(record):
            continue
        table = live_table(record, rng)
        if table is None:
            counts["unusable"] += 1
            continue
        counts["tables"] += 1
        found = check(table, rng, args.damage, counts)
        if found is not None:
            troubles[found] += 1
            examples.setdefault(found, path.name)
    print(f"{counts['tables']} tables, {counts['waits']} updates with BGA waiting for you, {counts['page']} answered from the page, {counts['unusable']} records unusable")
    print(f"{sum(troubles.values())} tables in trouble ({sum(troubles.values()) / max(counts['tables'], 1):.2%})")
    for trouble, count in troubles.most_common(20):
        print(f"{count:5d}  {trouble}  e.g. {examples[trouble]}")


class LiveTable:
    """A finished table as the viewer's own log, and how it really stood."""

    def __init__(self, setup: dict, me: str, packets: list[dict], states: list[dict]):
        self.setup, self.me, self.packets, self.states = setup, me, packets, states


def live_table(record: dict, rng: random.Random) -> LiveTable | None:
    packets = sorted(record["packets"], key=lambda packet: int(packet["packet_id"]))
    notes = [note for packet in packets for note in packet["data"]]
    try:
        ring, board = bga_games.seat_ring(record, notes), bga_games.boards(notes)
    except bga_games.Skip:
        return None
    if set(ring) - set(board):
        return None
    viewer = rng.randrange(len(ring))
    names = {str(player["id"]): player["name"] for player in record["table"]["players"]}
    setup = {
        "players": {player: {"name": names.get(player, player), "wonder": board[player]} for player in ring},
        "playerorder": ring,
        "neighbours": {"left": ring[(viewer + 1) % len(ring)], "right": ring[viewer - 1]},
        "leaders": False,
        "edifice": False,
    }
    try:
        game, _ = bga_table.game_from(setup, packets, ring[viewer])
        states = turn_states(game)
    except (bga_table.TableError, ValueError):
        return LiveTable(setup, ring[viewer], packets, [])
    return LiveTable(setup, ring[viewer], with_private_notes(packets, ring[viewer], states), states)


def turn_states(game: dict) -> list[dict]:
    """The view before every turn all seats play, with the viewer's hand and
    the card they played from it."""
    wonders = [player["wonder"] for player in game["players"]]
    steps, viewer = [bga_games.step_tuple(step) for step in game["steps"]], game["viewer"]
    states = []
    for index, step in enumerate(game["steps"]):
        if step["type"] != "turn" or len(step["plays"]) == 1:
            continue
        view = py7wonders.table_view(py7wonders.track(wonders, viewer, steps, None, before=index, last_card_first=True), viewer)
        play = next((play for play in step["plays"] if play["seat"] == viewer), None)
        hidden = play is None or play["card"] is None
        # A card played face down is the first of the hand: the replay deals
        # its guess in the order it is played.
        states.append({**view, "played": view["hand"][0] if hidden else play["card"]})
    return states


def with_private_notes(packets: list[dict], me: str, states: list[dict]) -> list[dict]:
    """The viewer's notes as BGA mixes them in: a hand right before the update
    that opens its turn, the choice right before the one that plays it."""
    out: list[dict] = []
    turn, card_id, chosen = 0, 1000, None
    for packet in packets:
        states_told = [note["args"].get("id") for note in packet["data"] if note["type"] == "gameStateChange" and isinstance(note["args"], dict)]
        private = []
        if bga_games.STATE_PLAY in states_told and chosen is not None:
            private.append({"type": "cardChosen", "args": {"card_id": chosen}, "log": ""})
            chosen = None
        if bga_page.STATE_PLAY in states_told and turn < len(states):
            hand = [(card_id + place, card) for place, card in enumerate(states[turn]["hand"])]
            card_id += len(hand)
            chosen = next(number for number, card in hand if card == states[turn]["played"])
            private.append({"type": "newHand", "args": {"cards": [{"id": str(number), "type": str(BGA_TYPE[card])} for number, card in hand]}, "log": ""})
            turn += 1
        number = 10 * int(packet["packet_id"])
        if private:
            out.append({"channel": f"{bga_table.PRIVATE_CHANNEL}{me}", "packet_id": str(number - 5), "data": private})
        out.append({**packet, "packet_id": str(number)})
    return out


def check(table: LiveTable, rng: random.Random, damage: bool, counts: collections.Counter) -> str | None:
    """The first thing that would have cost the viewer their advice."""
    if not table.states:
        return "the finished log does not replay"
    packets = damaged(table.packets, rng) if damage else table.packets
    for end in range(1, len(packets) + 1):
        packet, seen = packets[end - 1], packets[:end]
        if str(packet["channel"]).startswith(bga_table.PRIVATE_CHANNEL) or not any(note["type"] in TELLING for note in packet["data"]):
            continue
        state = bga_table.latest_state(seen)
        if state is None or int(state["id"]) != bga_page.STATE_PLAY or not bga_table.my_turn(seen, table.me):
            continue
        # Which turn it really is, whatever became of the log.
        turn = sum(note["type"] == "newHand" for part in seen for note in part["data"]) - 1
        if turn >= len(table.states):
            continue
        counts["waits"] += 1
        truth = table.states[turn]
        reading = bga_table.read_log(table.setup, seen, table.me)
        if damage or reading.trouble is not None:
            reading = bga_table.settle(reading, table.setup, seen, table.me, page_of(table, truth, seen))
        problem = wrong(reading, truth, damage)
        if problem is not None:
            return re.sub(r"\d+", "#", problem)
        counts["page"] += "snapshot" in reading.game
    return None


def wrong(reading: bga_table.Reading, truth: dict, damage: bool) -> str | None:
    if reading.game is None:
        return f"no table: {reading.trouble}"
    if reading.trouble is not None and "snapshot" not in reading.game:
        return f"not answered: {reading.trouble}"
    if reading.trouble is not None and not damage:
        return f"needed the page: {reading.trouble}"
    game, viewer = reading.game, reading.game["viewer"]
    if sorted(reading.hand or []) != sorted(truth["hand"]):
        return f"the wrong hand on turn {truth['turn']}"
    wonders = [player["wonder"] for player in game["players"]]
    try:
        if "snapshot" in game:
            view = py7wonders.table_view(bga_page.table(wonders, viewer, game["snapshot"], reading.hand), viewer)
        else:
            view = bga_table.replayed(game, reading.hand)
    except ValueError as error:
        return f"advice fails: {error.args[-1]}"
    if viewer not in view["acting"]:
        return "the viewer is not to play"
    for mine, real in zip(view["seats"], truth["seats"], strict=True):
        for key in ("coins", "stages_built", "shields", "military_points"):
            if mine[key] != real[key]:
                return f"a seat's {key} are wrong"
        if sorted(mine["cards"]) != sorted(real["cards"]):
            return "a seat's cards are wrong"
    return None


def page_of(table: LiveTable, truth: dict, packets: list[dict]) -> dict:
    """BGA's page for the table as it really stands."""
    ring = table.setup["playerorder"]
    tableau, players = [], {}
    for player, seat in zip(ring, truth["seats"], strict=True):
        tableau += [{"type": str(BGA_TYPE[card]), "location": "tableau", "locationArg": player} for card in seat["cards"]]
        won, lost = seat["victories"], seat["defeats"]
        players[player] = {"wonder": table.setup["players"][player]["wonder"], "coin": seat["coins"], "wonderStep": seat["stages_built"], "victory": won[0] + 10 * won[1] + 100 * won[2], "defeat": lost}
    hand = [{"id": str(place), "type": str(BGA_TYPE[card])} for place, card in enumerate(truth["hand"])]
    return {
        "players": players,
        "tableau": tableau,
        "hand": hand,
        "age": truth["age"],
        "discardCount": truth["discarded"],
        "gamestate": {"id": bga_page.STATE_PLAY},
        "cardChosen": {"card_id": None},
        "packet": bga_table.last_packet(packets),
    }


def damaged(packets: list[dict], rng: random.Random) -> list[dict]:
    """The log with one played turn dropped, or one of its notes made strange."""
    turns = [index for index, packet in enumerate(packets) if any(note["type"] == "cardsPlayed" for note in packet["data"])]
    hit = rng.choice(turns)
    if rng.random() < 0.5:
        kept = [note for note in packets[hit]["data"] if note["type"] in ("gameStateChange", "gameStateMultipleActiveUpdate", "newWonders")]
        return [*packets[:hit], {**packets[hit], "data": kept}, *packets[hit + 1 :]]
    strange = copy.deepcopy(packets[hit])
    if rng.random() < 0.3:  # a note of a known kind with nothing in it
        rng.choice([note for note in strange["data"] if note["type"] in ("cardsPlayed", "coinDelta", "coinFromTo")])["args"] = {}
        return [*packets[:hit], strange, *packets[hit + 1 :]]
    note = rng.choice([note for note in strange["data"] if note["type"] in ("cardsPlayed", "coinDelta", "wonderBuild", "coinFromTo")])
    note["type"] = "somethingNew"
    return [*packets[:hit], strange, *packets[hit + 1 :]]


if __name__ == "__main__":
    main()
