"""Play real BGA tables through the tracker as if the viewer sat there live.

    cd python && uv run python -m py7wonders_ml.tracker_check --seconds 50

Run it after any change to how a table is read (``bga_table``, ``bga_games``,
``bga_page``, the Rust tracker). Every recorded table is fed to it update by
update from a random seat. The records are a spectator's, so the viewer's
private notes are made up to match the finished game, in the order BGA sends
them. At each update BGA waits for the viewer, the hand must be right and the
table must be ready for advice. With ``--break``, one update of each table is
also damaged (dropped, or a play turned into something unknown): the table
must then come from BGA's page and still be the right one. ``--leaders``
plays tables of the Leaders expansion instead, ``--additional`` base-game
tables dealt with the additional wonders (Carthage), ``--edifice`` tables of
the Edifice expansion.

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

from . import bga_games, bga_leaders, bga_leaders_live, bga_own, bga_page, bga_table, bga_watch, split  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"
TABLES = DATA / "bga-live" / "tables"
EXPANSION_TABLES = DATA / "bga-snapshots" / "2026-12-18" / "tables"
BGA_TYPE = {engine: kind for kind, engine in bga_games.BGA_CARD_TYPES.items()}
LEADER_TYPE = {engine: kind for kind, engine in bga_leaders.LEADERS.items()}
ROMA_NIGHT = {wonder for wonder, name, side, *_ in py7wonders.leader_catalog(False)[1] if (name, side) == ("Roma", "night")}
EDIFICE_NUMBER = {engine: number for number, engine in bga_page.BGA_EDIFICES.items()}
LEADER_CARD_IDS = 5000  # where the made-up ids of leader cards start, clear of the age cards'
TELLING = ("cardsPlayed", "gameStateChange", "message")  # notes after which a table may look different


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tables", type=Path, help="folder of bga_watch table records")
    kinds = ap.add_mutually_exclusive_group()
    kinds.add_argument("--leaders", action="store_true", help="tables of the Leaders expansion")
    kinds.add_argument("--additional", action="store_true", help="base-game tables dealt with the additional wonders")
    kinds.add_argument("--edifice", action="store_true", help="tables of the Edifice expansion")
    ap.add_argument("--seconds", type=float, default=50.0, help="how long to go on")
    ap.add_argument("--seed", type=int, default=0, help="which tables, seats and damage")
    ap.add_argument("--break", dest="damage", action="store_true", help="damage each log once: the page must take over")
    args = ap.parse_args(argv)
    rng, own = random.Random(args.seed), bga_own.load()
    variants = None
    if args.leaders:
        variants = split.REPLAYABLE["leaders-all"]  # the app follows none with Edifice too
    elif args.additional:
        variants = split.REPLAYABLE["additional-wonders"]
    elif args.edifice:
        variants = split.REPLAYABLE["edifice"]
    paths = bga_watch.record_paths(args.tables or (TABLES if variants is None else EXPANSION_TABLES))
    rng.shuffle(paths)
    ends = time.monotonic() + args.seconds
    counts: collections.Counter = collections.Counter()
    troubles: collections.Counter = collections.Counter()
    examples: dict[str, str] = {}
    for path in paths:
        if time.monotonic() > ends:
            break
        record = bga_watch.read_record(path)
        if own.holds(record) or not (bga_games.finished_base_game(record) if variants is None else finished_expansion_game(record, variants)):
            continue
        table = leaders_table(record, rng) if args.leaders else live_table(record, rng)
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


def finished_expansion_game(record: dict, variants) -> bool:
    """A finished table of one of ``variants`` outside the test split, which stays sealed."""
    return bool(record.get("complete")) and split.variant(record) in variants and split.split_of(record["table"]["id"]) != "test"


class LiveTable:
    """A finished table as the viewer's own log, and how it really stood:
    for each packet the view it opens to the viewer, if it asks them to play."""

    def __init__(self, setup: dict, me: str, packets: list[dict], truths: list[dict | None]):
        assert len(packets) == len(truths)
        self.setup, self.me, self.packets, self.truths = setup, me, packets, truths


def table_setup(record: dict, ring: list[str], board: dict[str, int], viewer: int, expert: bool | None = None, edifices: list[int] | None = None) -> dict:
    """What BGA's game page says of the table; ``expert`` is None without
    Leaders, ``edifices`` without Edifice."""
    names = {str(player["id"]): player["name"] for player in record["table"]["players"]}
    return {
        "players": {player: {"name": names.get(player, player), "wonder": board[player]} for player in ring},
        "playerorder": ring,
        "neighbours": {"left": ring[(viewer + 1) % len(ring)], "right": ring[viewer - 1]},
        "leaders": expert is not None,
        "expert": bool(expert),
        "edifice": edifices is not None,
        "edifices": {str(age): {"id": EDIFICE_NUMBER[card]} for age, card in enumerate(edifices or [], 1)},
    }


def live_table(record: dict, rng: random.Random) -> LiveTable | None:
    packets = sorted(record["packets"], key=lambda packet: int(packet["packet_id"]))
    notes = [note for packet in packets for note in packet["data"]]
    try:
        ring, board = bga_games.seat_ring(record, notes), bga_games.boards(notes)
        edifices = bga_games.edifices(notes) if bga_games.plays_edifice(record) else None
    except bga_games.Skip:
        return None
    if set(ring) - set(board):
        return None
    viewer = rng.randrange(len(ring))
    setup = table_setup(record, ring, board, viewer, edifices=edifices)
    try:
        game, *_ = bga_table.game_from(setup, packets, ring[viewer])
        states, penalties = turn_states(game)
    except (bga_table.TableError, ValueError):
        return LiveTable(setup, ring[viewer], packets, [None] * len(packets))
    return LiveTable(setup, ring[viewer], *with_private_notes(packets, ring[viewer], states, penalties=penalties))


def leaders_table(record: dict, rng: random.Random) -> LiveTable | None:
    packets = sorted(record["packets"], key=lambda packet: int(packet["packet_id"]))
    notes = [note for packet in packets for note in packet["data"]]
    try:
        ring, board = bga_games.seat_ring(record, notes), bga_games.boards(notes)
        if set(ring) - set(board):
            return None
        game = bga_leaders.convert(record)
        bga_leaders.replay(game)
    except (bga_games.Skip, ValueError):
        return None  # no dataset has it either
    viewer = rng.randrange(len(ring))
    setup = table_setup(record, ring, board, viewer, game["expert"])
    first_hand_told = rng.random() < 0.5  # whether BGA's log holds the first draft hand
    return LiveTable(setup, ring[viewer], *with_private_notes(packets, ring[viewer], *leaders_states(game, viewer), first_hand_told))


def leaders_states(game: dict, viewer: int) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """The views before every turn, draft round, recruitment and leader power
    of the viewer's. What nobody saw is the tracker's one guess for the whole
    game. ``played`` is the card or leader used, ``drawn`` what Roma got."""
    steps, players = game["steps"], len(game["wonders"])
    tables = [bga_leaders.replay(game, before=index) for index in range(len(steps))]
    views = [py7wonders.table_view(table, viewer) for table in tables]
    found: dict[str, list[dict]] = {"turn": [], "draft": [], "recruit": [], "leader_power": []}
    for index, (step, view) in enumerate(zip(steps, views, strict=True)):
        plays = step.get("plays", [])
        lone = step["type"] == "turn" and len(plays) == 1
        if step["type"] not in found or lone or (step["type"] == "leader_power" and viewer not in view["acting"]):
            continue
        after = views[index + 1] if index + 1 < len(views) else view
        gained, lost = difference(after["leader_hand"], view["leader_hand"]), difference(view["leader_hand"], after["leader_hand"])
        if step["type"] == "draft":
            played, gained = gained[0], []
        elif step["type"] == "turn":
            card = next((play["card"] for play in plays if play["seat"] == viewer), None)
            played = card if card is not None else face_down_card(steps, tables, views, index, viewer, players)
        else:
            played = lost[0] if lost else None
        found[step["type"]].append({**view, "played": played, "drawn": gained})
    return found["turn"], found["draft"], found["recruit"], found["leader_power"]


def face_down_card(steps: list[dict], tables: list, views: list[dict], index: int, viewer: int, players: int) -> int:
    """The card that left the viewer's hand: the hand they passed on shows it."""
    hand = views[index]["hand"]
    receiver = (viewer + (-1 if views[index]["age"] == 2 else 1)) % players
    for later in range(index + 1, len(steps)):
        if steps[later]["type"] == "turn":
            lone = len(steps[later]["plays"]) == 1
            if lone and steps[later]["plays"][0]["seat"] == viewer:
                return difference(hand, views[later]["hand"])[0]  # Babylon keeps its last card
            if not lone and len(hand) > 2:
                return difference(hand, py7wonders.table_view(tables[later], receiver)["hand"])[0]
    return hand[0]


def difference(cards: list[int], others: list[int]) -> list[int]:
    return list((collections.Counter(cards) - collections.Counter(others)).elements())


def turn_states(game: dict) -> tuple[list[dict], list[dict]]:
    """The view before every turn all seats play, with the viewer's hand and
    the card they played from it, and before every Edifice penalty some seat
    has a choice in. ``joined`` tells which Ages' Edifices each seat paid for."""
    wonders = [player["wonder"] for player in game["players"]]
    steps, viewer = [bga_games.step_tuple(step) for step in game["steps"]], game["viewer"]
    states: list[dict] = []
    penalties: list[dict] = []
    joined = [[False] * len(bga_page.AGES) for _ in wonders]
    for index, step in enumerate(game["steps"]):
        penalty = step["type"] == "choose" and not bga_games.is_pawn(step)
        if not penalty and step["type"] != "turn":
            continue
        view = py7wonders.table_view(
            py7wonders.track(wonders, viewer, steps, None, before=index, last_card_first=True, edifices=game.get("edifices")), viewer
        )
        view["joined"] = copy.deepcopy(joined)
        if penalty:
            if any(len(picks) > 1 for picks in view["picks"]):
                penalties.append({**view, "played": None})
            continue
        for play in step["plays"]:
            if play["kind"] in bga_games.JOIN_KINDS.values():
                joined[play["seat"]][view["age"] - 1] = True
        if len(step["plays"]) == 1:
            continue  # Babylon's extra turn
        play = next((play for play in step["plays"] if play["seat"] == viewer), None)
        hidden = play is None or play["card"] is None
        # A card played face down is the first of the hand: the replay deals
        # its guess in the order it is played.
        states.append({**view, "played": view["hand"][0] if hidden else play["card"]})
    return states, penalties


def with_private_notes(
    packets: list[dict],
    me: str,
    turns: list[dict],
    drafts: list[dict] | None = None,
    recruits: list[dict] | None = None,
    powers: list[dict] | None = None,
    first_hand_told: bool = True,
    penalties: list[dict] | None = None,
) -> tuple[list[dict], list[dict | None]]:
    """The viewer's notes as BGA mixes them in: a hand right before the update
    that opens its turn, the choice right before the one that plays it. With
    them, the view each update opens to the viewer."""
    out: list[dict] = []
    truths: list[dict | None] = []
    waiting = {bga_page.STATE_PLAY: list(turns), bga_leaders_live.STATE_DRAFT: list(drafts or []), bga_leaders_live.STATE_RECRUIT: list(recruits or []), bga_page.STATE_PENALTY: list(penalties or [])}
    asked = list(powers or [])
    card_id = 1000
    choice: dict | None = None  # the note that tells the viewer's pick for what is open
    opened: dict | None = None
    for packet in packets:
        states = [note["args"] for note in packet["data"] if note["type"] == "gameStateChange" and isinstance(note["args"], dict)]
        told = [int(state["id"]) for state in states if state.get("id") is not None]
        plays = any(note["type"] == "cardsPlayed" for note in packet["data"])
        private = []
        if choice is not None and (plays or bga_leaders_live.STATE_DRAFT_ROUND_ENDS in told):
            private.append(choice)
            if opened is not None and opened.get("drawn"):
                private.append(leader_note("leadersReceived", opened["drawn"]))
            choice = opened = None
        truth = None
        for state in told:
            if state in waiting and waiting[state]:
                truth = {**waiting[state].pop(0), "state": state}
            elif state in (bga_leaders_live.STATE_ROMA_RECRUITS, bga_leaders_live.STATE_ENTOMB) and str(states[-1].get("active_player")) == me and asked:
                truth = {**asked.pop(0), "state": state}
        if truth is not None:
            opened = truth
            if truth["state"] == bga_page.STATE_PLAY:
                hand = [(card_id + place, card) for place, card in enumerate(truth["hand"])]
                card_id += len(hand)
                chosen = next(number for number, card in hand if card == truth["played"])
                choice = {"type": "cardChosen", "args": {"card_id": chosen}, "log": ""}
                private.append({"type": "newHand", "args": {"cards": [{"id": str(number), "type": str(BGA_TYPE[card])} for number, card in hand]}, "log": ""})
            elif truth["state"] == bga_leaders_live.STATE_DRAFT:
                choice = {"type": "leaderChosen", "args": {"card": leader_card(truth["played"])}, "log": ""}
                truth["untold"] = truth["turn"] == 1 and not first_hand_told
                if not truth["untold"]:
                    private.append(leader_note("newLeaderHand", truth["leader_draft"]))
            else:
                if truth["state"] == bga_leaders_live.STATE_RECRUIT:
                    private.append(leader_note("newLeaderHand", truth["leader_hand"], noRotation=True))
                if truth["played"] is not None:
                    choice = {"type": "cardChosen", "args": {"card_id": LEADER_CARD_IDS + truth["played"], "isLeader": True}, "log": ""}
        number = 10 * int(packet["packet_id"])
        if private:
            out.append({"channel": f"{bga_table.PRIVATE_CHANNEL}{me}", "packet_id": str(number - 5), "data": private})
            truths.append(None)
        out.append({**packet, "packet_id": str(number)})
        truths.append(truth)
    return out, truths


def leader_card(leader: int) -> dict:
    return {"id": str(LEADER_CARD_IDS + leader), "type": str(LEADER_TYPE[leader])}


def leader_note(kind: str, leaders: list[int], **args) -> dict:
    return {"type": kind, "args": {"cards": [leader_card(leader) for leader in leaders], **args}, "log": ""}


def check(table: LiveTable, rng: random.Random, damage: bool, counts: collections.Counter) -> str | None:
    """The first thing that would have cost the viewer their advice."""
    if not any(table.truths):
        return "the finished log does not replay"
    packets = damaged(table.packets, rng) if damage else table.packets
    truth = None
    for end in range(1, len(packets) + 1):
        packet, seen = packets[end - 1], packets[:end]
        # What the update opens, whatever became of the log.
        truth = table.truths[end - 1] or truth
        if str(packet["channel"]).startswith(bga_table.PRIVATE_CHANNEL) or not any(note["type"] in TELLING for note in packet["data"]):
            continue
        state = bga_table.latest_state(seen)
        if truth is None or state is None or int(state["id"]) != truth["state"] or not bga_table.my_turn(seen, table.me):
            continue
        counts["waits"] += 1
        reading = bga_table.read_log(table.setup, seen, table.me)
        if damage or reading.trouble is not None:
            reading = bga_table.settle(reading, table.setup, seen, table.me, page_of(table, truth, seen))
        problem = wrong(reading, truth, damage or truth.get("untold", False))
        if problem is not None:
            return re.sub(r"\d+", "#", problem)
        counts["page"] += "snapshot" in reading.game
    return None


def wrong(reading: bga_table.Reading, truth: dict, page_due: bool) -> str | None:
    if reading.game is None:
        return f"no table: {reading.trouble}"
    if reading.trouble is not None and "snapshot" not in reading.game:
        return f"not answered: {reading.trouble}"
    if reading.trouble is not None and not page_due:
        return f"needed the page: {reading.trouble}"
    game, viewer = reading.game, reading.game["viewer"]
    if truth["next"] == "turn" and sorted(reading.hand or []) != sorted(truth["hand"]):
        return f"the wrong hand on turn {truth['turn']}"
    leaders = {"draft": truth["leader_draft"], "recruit": truth["leader_hand"]}.get(truth["next"])
    if sorted(reading.leader_hand or []) != sorted(leaders or []):
        return f"the wrong leaders to {truth['next']}"
    wonders = [player["wonder"] for player in game["players"]]
    try:
        if "snapshot" in game:
            view = py7wonders.table_view(bga_page.table(wonders, viewer, game["snapshot"], reading.hand), viewer)
        else:
            view = bga_table.replayed(game, reading.hand if truth["next"] == "turn" else None, reading.leader_hand)
    except ValueError as error:
        return f"advice fails: {error.args[-1]}"
    if viewer not in view["acting"]:
        return "the viewer is not to play"
    if view["next"] != truth["next"]:
        return f"{view['next']} in place of {truth['next']}"
    if sorted(view["picks"][viewer]) != sorted(truth["picks"][viewer]):
        return "the wrong picks to choose from"
    for seat, (mine, real) in enumerate(zip(view["seats"], truth["seats"], strict=True)):
        # The page does not say how many leaders the others hold: Roma may have passed up a recruitment.
        unsure = "snapshot" in game and seat != viewer and wonders[seat] in ROMA_NIGHT
        for key in ("coins", "stages_built", "second_effects", "shields", "military_points", "leader_hand_size", "pawns", "debts"):
            if mine[key] != real[key] and not (unsure and key == "leader_hand_size"):
                return f"a seat's {key} are wrong"
        for key in ("cards", "leaders"):
            if sorted(mine[key]) != sorted(real[key]):
                return f"a seat's {key} are wrong"
    return None


def page_of(table: LiveTable, truth: dict, packets: list[dict]) -> dict:
    """BGA's page for the table as it really stands."""
    ring = table.setup["playerorder"]
    tableau, players, effects = [], {}, {}
    for player, seat in zip(ring, truth["seats"], strict=True):
        tableau += [{"type": str(BGA_TYPE[card]), "location": "tableau", "locationArg": player} for card in seat["cards"]]
        won, lost = seat["victories"], seat["defeats"]
        effects[str(table.setup["players"][player]["wonder"])] = {str(stage + 1): 1 + (seat["second_effects"] >> stage & 1) for stage in range(seat["stages_total"])}
        players[player] = {"wonder": table.setup["players"][player]["wonder"], "coin": seat["coins"], "wonderStep": seat["stages_built"], "victory": won[0] + 10 * won[1] + 100 * won[2], "defeat": lost}
        owed = seat["debts"]
        players[player]["debt"] = str(owed[0] + 10 * owed[1] + 100 * owed[2])
    hand = [{"id": str(place), "type": str(BGA_TYPE[card])} for place, card in enumerate(truth["hand"])]
    leaders = None
    if table.setup["leaders"]:
        entombed = {player: seat["entombed"] for player, seat in zip(ring, truth["seats"], strict=True)}
        leaders = {
            "hand": [leader_card(leader) for leader in truth["leader_draft"]],
            "player": [leader_card(leader) for leader in truth["leader_hand"]],
            "played": [{**leader_card(leader), "location": "played", "playerId": player} for player, seat in zip(ring, truth["seats"], strict=True) for leader in seat["leaders"]],
            "buried": [leader_card(leader) for leader in entombed.pop(table.me)],
            "otherPlayerBuried": {player: len(gone) for player, gone in entombed.items() if gone},
        }
    edifices, participation = {}, {}
    if table.setup["edifice"]:
        edifices = {str(age): {"id": EDIFICE_NUMBER[card], "tokens": left} for age, (card, left, _) in enumerate(truth["edifices"], 1)}
        for player, seat, joined in zip(ring, truth["seats"], truth["joined"], strict=True):
            participation[player] = {str(age): {"participated": joined[age - 1], "tokens": seat["pawns"][age - 1]} for age in bga_page.AGES}
    return {
        "players": players,
        "edifices": edifices,
        "edifice_participation": participation,
        "tableau": tableau,
        "hand": hand,
        "age": truth["age"],
        "discardCount": truth["discarded"],
        "gamestate": {"id": truth["state"], "active_player": table.me, "multiactive": [table.me]},
        "leaders": leaders,
        "chosenEffectsSides": effects,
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
