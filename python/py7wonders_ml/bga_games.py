"""Finished Board Game Arena tables as games the table tracker can replay.

``bga_watch`` (run by the user, never from here) saves each live table it
follows as notification packets. A spectator sees every face-up build,
which seat built a wonder stage or discarded (not the card), the coins each
seat paid its neighbours, wars and final scores, but no hands. ``convert``
turns a finished base-game table into ``py7wonders.track``'s steps, so the
engine rebuilds the game with each hidden card guessed consistently with
the whole log.

What the log does not say outright:

- Seating. The table list's ``order`` is not the ring. Each age's wars pair
  every seat with its two neighbours, which gives the ring but not its
  direction. Three sources give the direction, and all that speak must
  agree. First, the seating ``bga_watch`` read off a running game's page:
  ``playerorder`` is seat order. Second, the order of each packet's
  per-player notes, which BGA emits in seat order; this orients every
  table. Third, a seat holding one trading post buys raw resources for
  1 coin from that side only, for a card or a wonder stage. On BGA the
  West post discounts the right neighbour, in the engine's terms
  (``BGA_CARD_TYPES``). The posts alone left 19% of tables unoriented, nearly
  all with one seat holding both posts.
- Boards. ``newWonders`` names them when players pick sides; otherwise the
  final score's wonder-stage elements carry the board id, and a seat whose
  built stages all go unscored is on Alexandria or Babylon (Night). A seat
  that built no stage never shows its board there; when it is the only such
  seat, the one leftover board that replays to BGA's final scores is its
  board (``fitted_board``), else the table is skipped. A stage logged with a
  ``side`` is one of Carthage's (BGA's additional wonders), whose builder
  picks one of two effects.
- Correctness. A rebuilt game must end on BGA's final scores.
- Builds. ``cardsPlayed`` lists each turn's face-up builds; the log lines
  miss some (Olympia's free builds log none). A turn that ran game state 36
  and no play state is Halikarnassos building from the discard pile.
- Edifice. A stage's builder who joins the Age's Edifice logs
  ``edificeParticipation``. What the players then pick is a ``choose`` step:
  the Age of Ur's pawn, and the card or victory tokens an unfinished Edifice
  takes. Each Age's Edifice is named when a seat joins it or at its end.

Names never leave this module: a converted game holds seats only.

    cd python && uv run python -m py7wonders_ml.bga_games ../data/bga-live/tables
"""

from __future__ import annotations

import argparse
import collections
import re
from pathlib import Path

import py7wonders

from . import bga_own, bga_watch

# BGA board id: 1-7 the Day sides, 8-14 the Night sides, in this order.
BOARD_ORDER = ("Gizah", "Babylon", "Olympia", "Rhodos", "Ephesos", "Alexandria", "Halikarnassos")
# The additional wonders' board. Edifice tables deal it too, and Ur.
CARTHAGE = "Carthage"
BGA_CARTHAGE_DAY, BGA_CARTHAGE_NIGHT = 21, 28
UR = "Ur"
BGA_UR_DAY, BGA_UR_NIGHT = 20, 27
BGA_BABYLON_NIGHT = BOARD_ORDER.index("Babylon") + 1 + len(BOARD_ORDER)
BGA_ALEXANDRIA_NIGHT = BOARD_ORDER.index("Alexandria") + 1 + len(BOARD_ORDER)
# BGA card type -> engine card id, read off plays BGA logs by name (base game, 80 cards).
BGA_CARD_TYPES = {
    **{t: t - 1 for t in range(1, 51)},
    **{t: t + 19 for t in range(51, 61)},
    **{t: t - 11 for t in range(61, 70)},
    70: 60, 71: 61, 72: 62, 73: 63, 74: 65, 75: 66, 76: 67, 77: 68, 78: 69, 79: 59, 80: 64,
    # BGA's West Trading Post (20) discounts the neighbour that passes Age I
    # hands to you, the engine's East post: the other way round from the
    # engine, where West discounts the seat you pass to. Mapped by effect,
    # a seated player's private log (every hand they held) replays to BGA's
    # final scores; mapped by name, it breaks. A spectator's log replays
    # either way, mirrored, so this mapping also passes hands the way BGA does.
    19: 19, 20: 18,
}
STAGE_KINDS = ("wonder", "wonder_second")  # a stage play's kind, by the effect it is built for
JOIN_KINDS = {"wonder": "wonder_join", "wonder_second": "wonder_second_join"}  # the same, joining the Age's Edifice
SECOND_EFFECT = 2  # a wonderBuild note's ``side`` when the builder took a stage's second effect
BANK = "0"  # the payee of a resource bought from the bank (Bilkis)
STATE_PLAY = 35  # seats choose their cards
STATE_DISCARD_BUILD = 36
TURNS = 18  # six per age
AGES = 3
TOKEN_AGES = {"1": 0, "3": 1, "5": 2}  # a victory token's points -> the Age that gave it
OLYMPIA_ERROR = re.compile(r"seat (\d+) cannot build .+ free with Olympia", re.IGNORECASE)
RETRIES_MAX = 8  # Olympia flags to clear, one per refused build
HOTSEAT_PREFIX = "_hotseat"  # BGA's names for the extra seats one player runs at a hotseat table
# Per-player notes BGA emits in seat order within a packet, with the key
# that names the player (see ``note_order_votes``).
NOTE_ORDER_KINDS = {"coinDelta": "player_id", "setPlayerCounter": "playerId"}


class Skip(Exception):
    """A table this converter cannot rebuild; the message says why."""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Count the BGA tables that convert and replay.")
    ap.add_argument("tables", help="folder of bga_watch table records")
    args = ap.parse_args(argv)
    outcomes: collections.Counter = collections.Counter()
    own = bga_own.load()
    for path in bga_watch.record_paths(Path(args.tables)):
        outcomes[outcome(path, own)] += 1
    for reason, count in outcomes.most_common():
        print(f"{count:5d}  {reason}")


def outcome(path: Path, own: bga_own.Own) -> str:
    try:
        record = bga_watch.read_record(path)
    except (OSError, EOFError, ValueError):
        return "unreadable (the watcher may be writing it)"
    if own.holds(record):
        return "your own table (kept out: see bga_own)"
    if not finished_base_game(record):
        return "not a finished base game"
    try:
        game = convert(record)
        replay(game)
    except Skip as error:
        return f"skipped: {error}"
    except ValueError as error:
        return "no game fits: " + re.sub(r"\d+", "#", str(error.args[-1]))[:80]
    return "replays"


def finished_base_game(record: dict) -> bool:
    # Records saved before the watcher labelled tables carry only the options.
    labels = record.get("labels") or bga_watch.labels(record["table"]["options"])
    return bool(record.get("complete")) and bool(labels.get("base_game")) and not labels.get("expansions")


def convert(record: dict) -> dict:
    """``{"wonders", "steps", "scores", "skipped", "elo"}`` in seat order
    (seat ``p + 1`` sits on ``p``'s left), steps as JSON-like dicts.
    ``skipped`` lists the seats BGA skipped a turn for (a timeout or a quit);
    their later moves may be BGA's, not the player's. ``elo`` is each seat's
    BGA rating when the table was watched (-1 when missing)."""
    if any(player["name"].startswith(HOTSEAT_PREFIX) for player in record["table"]["players"]):
        # One person plays every hotseat seat, and the log names them apart from the table's list.
        raise Skip("a hotseat table")
    notes = [note for packet in record["packets"] for note in packet["data"]]
    cycle = seat_ring(record, notes)
    seat = {player: index for index, player in enumerate(cycle)}
    steps = list(turns(notes, seat))
    board = boards(notes)
    for player in set(cycle) - set(board):
        extra_turns = any(step["type"] == "turn" and [p["seat"] for p in step["plays"]] == [seat[player]] for step in steps)
        found = unscored_board(notes, player, extra_turns)
        if found is not None:
            board[player] = found
    unknown = [player for player in cycle if player not in board]
    if len(unknown) == 1 and not built_stage(notes, unknown[0]):
        board[unknown[0]] = fitted_board(record, notes, cycle, board, unknown[0])
    elif unknown:
        raise Skip("a seat's board is unknown")
    return assemble(record, notes, cycle, board)


def assemble(record: dict, notes: list[dict], cycle: list[str], board: dict[str, int]) -> dict:
    """``convert``'s game once every seat's board is known. Builds fresh
    steps each call, as ``replay`` clears Olympia flags in place."""
    if any(board[player] not in BOARDS for player in cycle):
        raise Skip("a board of another expansion")
    if len({BOARD_NAMES[board[player]] for player in cycle}) < len(cycle):
        raise Skip("two seats share a board")
    seat = {player: index for index, player in enumerate(cycle)}
    wonders = [BOARDS[board[player]] for player in cycle]
    steps = babylon_last(chosen_pawns(list(turns(notes, seat)), wonders), wonders)
    olympia = {s for s, wonder in enumerate(wonders) if wonder in OLYMPIA}
    for step in steps:
        for play in step.get("plays", []):
            play["olympia"] = play["olympia"] and play["seat"] in olympia
    if sum(step["type"] == "turn" for step in steps) < TURNS:
        raise Skip("fewer than 18 turns")
    skipped = sorted({seat[str(note["args"]["player_id"])] for note in notes if note["type"] == "skipTurnOfPlayer"})
    elo = {str(player["id"]): int(player.get("elo") or -1) for player in record["table"]["players"]}
    game = {"wonders": wonders, "steps": steps, "scores": final_scores(notes, cycle), "skipped": skipped, "elo": [elo.get(player, -1) for player in cycle]}
    return {**game, "edifices": edifices(notes)} if plays_edifice(record) else game


def expansions(record: dict) -> list[str]:
    return (record.get("labels") or bga_watch.labels(record["table"]["options"]))["expansions"]


def deals_carthage(record: dict) -> bool:
    """Whether the table was dealt from the additional wonders' boards too."""
    return "additional-wonders" in expansions(record) or plays_edifice(record)


def plays_edifice(record: dict) -> bool:
    return "edifice" in expansions(record)


def edifices(notes: list[dict]) -> list[int]:
    """The three Ages' Edifices as engine ids. Each is named when a seat
    joins it, or at its Age's end when it is not finished."""
    found: dict[int, int] = {}
    for note in notes:
        if note["type"] == "edificeParticipation":
            found[int(note["args"]["age"])] = EDIFICES[note["args"]["edifice_name"]]
        elif note["type"] == "edificeNotFinished":
            found[int(note["args"]["age"])] = EDIFICES[note["args"]["edificeName"]]
    if sorted(found) != list(range(1, AGES + 1)):
        raise Skip("an Age's Edifice is unknown")
    return [found[age] for age in range(1, AGES + 1)]


def built_stage(notes: list[dict], player: str) -> bool:
    return any(note["type"] == "wonderBuild" and str(note["args"]["player_id"]) == player for note in notes)


def fitted_board(record: dict, notes: list[dict], cycle: list[str], board: dict[str, int], player: str) -> int:
    """The one board left over for ``player``, a seat that built no stage,
    with which the whole game replays to BGA's final scores. Its starting
    resource is all such a seat's board changes, and both sides share it, so
    the Day side stands in. On train tables with every board known, hiding
    one such seat's board and fitting it found the true board in all 407
    tables where one board fit; 47 of 454 had several fits and are skipped."""
    if final_scores(notes, cycle) is None:
        raise Skip("a seat's board is unknown")
    used = {BOARD_NAMES.get(known) for known in board.values()}
    days = [index + 1 for index in range(len(BOARD_ORDER))]
    if deals_carthage(record):
        days.append(BGA_CARTHAGE_DAY)
    if plays_edifice(record):
        days.append(BGA_UR_DAY)
    fits = []
    for day in days:
        if BOARD_NAMES[day] in used:
            continue
        try:
            replay(assemble(record, notes, cycle, {**board, player: day}))
        except (Skip, ValueError):
            continue
        fits.append(day)
    if len(fits) != 1:
        raise Skip("a seat's board is unknown" if not fits else "several boards fit a seat that built no stage")
    return fits[0]


def replay(game: dict, before: int | None = None, fill_seed: int | None = None, step_tuple=None, **variant):
    """The engine's state after ``game`` (or just before step ``before``).
    The face-down cards are the tracker's guess: lowest ids first, or a
    uniform draw seeded by ``fill_seed`` (keep it fixed across one game's
    ``before`` values so its positions share one guess).
    A card BGA logged no line for is Olympia's free build when the power
    covers it, else a card that cost nothing: clear the flag the engine
    refuses and try again. Raises ValueError(step, message) when no game fits.
    A whole game must also end on BGA's final scores, which checks the
    seating, boards and builds the log only implies. An expansion
    (``bga_leaders``) passes its own ``step_tuple`` and ``track`` flags."""
    as_tuple = step_tuple or base_step_tuple
    if "edifices" in game:
        variant["edifices"] = game["edifices"]
    for _ in range(RETRIES_MAX):
        try:
            state = py7wonders.track(
                game["wonders"], 0, [as_tuple(s) for s in game["steps"]], None, before=before, fill_seed=fill_seed, **variant
            )
            if before is None:
                # Both None (no final score from BGA, an unfinished rebuild)
                # would compare equal, so each must be present.
                if game["scores"] is None:
                    raise Skip("BGA lists no final score for every seat")
                rebuilt = engine_scores(state, len(game["wonders"]))
                if rebuilt is None:
                    raise Skip("the rebuilt game does not finish")
                if rebuilt != game["scores"]:
                    raise Skip("the rebuilt game's scores differ from BGA's")
            return state
        except ValueError as error:
            step, message = error.args if len(error.args) == 2 else (None, str(error))
            match = OLYMPIA_ERROR.search(message)
            if step is None or match is None:
                raise
            seat = int(match.group(1))
            plays = [p for p in game["steps"][step]["plays"] if p["seat"] == seat and p["olympia"]]
            assert len(plays) == 1, "the engine refused an Olympia build the log did not flag"
            plays[0]["olympia"] = False
    raise Skip("too many Olympia builds refused")


def engine_scores(state, players: int) -> list[int] | None:
    env = py7wonders.SevenWondersEnv(players=players, seed=0)
    env.restore(state)
    result = env.result()
    return None if result is None else [int(score) for score in result["scores"]]


def step_tuple(step: dict) -> tuple:
    if step["type"] == "discard_build":
        return ("discard_build", step["seat"], step["card"])
    if step["type"] == "choose":
        return ("choose", [(p["seat"], p["kind"], p["picked"]) for p in step["picks"]])
    plays = [(p["seat"], p["kind"], p["card"], p["left"], p["right"], p["olympia"]) for p in step["plays"]]
    return ("turn", None, plays, [])


base_step_tuple = step_tuple


def seat_ring(record: dict, notes: list[dict]) -> list[str]:
    """Player ids in seat order: the ring from the war pairs, its direction
    from every source that gives one (``ring_direction``)."""
    ids = [str(player["id"]) for player in record["table"]["players"]]
    neighbours = collections.defaultdict(set)
    for note in notes:
        if note["type"] == "warVictory":
            a, b = str(note["args"]["player_id"]), str(note["args"]["neighbour_id"])
            neighbours[a].add(b)
            neighbours[b].add(a)
    if not all(len(neighbours[i]) == min(2, len(ids) - 1) for i in ids):
        raise Skip("war pairs do not form a ring")
    cycle = [ids[0], min(neighbours[ids[0]])]
    while len(cycle) < len(ids):
        cycle.append(next(x for x in neighbours[cycle[-1]] if x != cycle[-2]))
    if cycle[0] not in neighbours[cycle[-1]]:
        raise Skip("war pairs do not form a ring")
    return cycle if ring_direction(record, notes, cycle) else [cycle[0], *cycle[:0:-1]]


def ring_direction(record: dict, notes: list[dict], cycle: list[str]) -> bool:
    """Whether ``cycle`` runs in seat order. Three sources, each of which
    may be silent: the seating ``bga_watch`` read off the running game's
    page, the order of per-player notes, and trading-post purchases. Every
    source that speaks must agree, else the table is skipped."""
    verdicts = {}
    order = (record.get("seating") or {}).get("playerorder")
    if order:
        verdicts["seating"] = cycle_runs_with(order, cycle)
    note_with, note_against = note_order_votes(record, cycle)
    if note_with != note_against:
        verdicts["note order"] = note_with > note_against
    agree, disagree = orientation_votes(record, notes, cycle)
    if agree and disagree:
        raise Skip("trading posts disagree on the ring's direction")
    if agree or disagree:
        verdicts["trading posts"] = agree > 0
    if not verdicts:
        raise Skip("nothing orients the ring")
    if len(set(verdicts.values())) > 1:
        raise Skip("the seating, note order and trading posts disagree on the ring's direction")
    return next(iter(verdicts.values()))


def cycle_runs_with(order: list[str], cycle: list[str]) -> bool:
    """Whether ``order``, read as a ring, runs the same way as ``cycle``
    (True) or the other way (False). Raises Skip when it is neither."""
    if sorted(order) != sorted(cycle):
        raise Skip("BGA's seating names other players than the war pairs")
    start = order.index(cycle[0])
    turned = order[start:] + order[:start]
    if turned == cycle:
        return True
    if [turned[0], *turned[:0:-1]] == cycle:
        return False
    raise Skip("BGA's seating does not match the war pairs")


def note_order_votes(record: dict, cycle: list[str]) -> tuple[int, int]:
    """Packets whose per-player notes run with / against ``cycle``.

    BGA emits a packet's per-player notes (``NOTE_ORDER_KINDS``) seat by
    seat in seat order. A packet with one such note for every player
    votes; about 30 do per game. A few packets fit neither direction or
    the wrong one, so only the majority counts. On 10,416 tables the
    trading posts orient, the majority always agreed with them, by at
    least 22 votes; it orients every table they leave open."""
    votes = [0, 0]
    players = set(cycle)
    for packet in record["packets"]:
        for kind, key in NOTE_ORDER_KINDS.items():
            ids = [str(note["args"].get(key)) for note in packet["data"] if note["type"] == kind and isinstance(note["args"], dict)]
            seen = list(dict.fromkeys(ids))
            if len(seen) != len(cycle) or set(seen) != players:
                continue
            try:
                votes[0 if cycle_runs_with(seen, cycle) else 1] += 1
            except Skip:
                continue  # a packet in neither direction says nothing
    return votes[0], votes[1]


def orientation_votes(record: dict, notes: list[dict], cycle: list[str]) -> tuple[int, int]:
    """Discounted raw purchases, for a card or a wonder stage, by a seat
    holding exactly one trading post, as (agree, disagree) with ``cycle``
    read as seat order. Only the trading posts discount raw goods in the base
    game, so a purchase at 1 coin per icon names the post's side. Posts are
    read off ``cardsPlayed``, which also lists Olympia's unlogged builds."""
    name_id = {player["name"]: str(player["id"]) for player in record["table"]["players"]}
    seat = {player: index for index, player in enumerate(cycle)}
    discounts = collections.defaultdict(set)  # player -> sides their posts discount
    votes = [0, 0]
    for note in notes:
        kind, args = note["type"], note["args"]
        if not isinstance(args, dict):
            continue
        if kind == "cardsPlayed":
            for card in played_cards(args):
                side = RAW_DISCOUNTS.get(BGA_CARD_TYPES[int(card["type"])])
                if card["location"] == "tableau" and side is not None:
                    discounts[str(card["locationArg"])].add(side)
        elif kind == "coinDelta" and logged_play(note.get("log", "")) in ("build", "wonder"):
            buyer = str(args["player_id"])
            if len(discounts[buyer]) != 1:
                continue
            (side,) = discounts[buyer]
            for seller, icons, cost in raw_purchases(args, name_id):
                if cost == icons:
                    left = (seat[seller] - seat[buyer]) % len(cycle) == 1
                    votes[left != (side == "left")] += 1
    return votes[0], votes[1]


def raw_purchases(args: dict, name_id: dict[str, str]):
    """(seller id, raw icons bought, coins paid) for each raw-only trade
    behind a play's coins."""
    trades = ((args.get("with") or {}).get("args") or {}).get("trades")
    for trade in (trades or {}).get("args", {}).values():
        if "player" not in trade["args"]:
            continue  # bought from the bank
        icons = re.findall(r"sicon_(\w)", trade["args"]["ress"])
        if icons and set(icons) <= set("WSCO"):
            cost = int(re.match(r"\d+", str(trade["args"]["cost"])).group())
            seller = re.sub(r"<[^>]+>", "", trade["args"]["player"])
            if seller not in name_id:
                raise Skip("a trade with someone not at the table")  # renamed since
            yield name_id[seller], len(icons), cost


def played_cards(args: dict) -> list[dict]:
    cards = args["cards"]
    return list(cards.values()) if isinstance(cards, dict) else cards


def boards(notes: list[dict]) -> dict[str, int]:
    board: dict[str, int] = {}
    for note in notes:
        if note["type"] == "newWonders":
            board.update({str(k): int(v) for k, v in note["args"]["wonders"].items()})
    finals = [note["args"] for note in notes if note["type"] == "updateScore" and note["args"].get("showTable")]
    for player, score in (finals[-1]["playerScores"] if finals else {}).items():
        ids = {e["objectId"] for e in score["scoringElements"].get("wonder") or [] if e.get("objectType") == "wonder-stage"}
        if len(ids) == 1:
            board.setdefault(str(player), ids.pop())
    for note in notes:
        # Only Carthage's stages offer a choice: stage 2 by Day, both by Night.
        if note["type"] == "wonderBuild" and note["args"].get("side") is not None:
            night = note["args"]["step"] == 1
            board.setdefault(str(note["args"]["player_id"]), BGA_CARTHAGE_NIGHT if night else BGA_CARTHAGE_DAY)
        # Ur (Day) scores its first stage, so the final score names it; Ur (Night)'s stages score nothing.
        elif note["type"] == "wonderParticipation":
            board.setdefault(str(note["args"]["player_id"]), BGA_UR_NIGHT)
    return board


def unscored_board(notes: list[dict], player: str, extra_turns: bool) -> int | None:
    """The board of a seat that built wonder stages yet has none listed in
    the final score, or None. Only stages that score nothing go unlisted:
    the first two of Alexandria (Night) and the first of Babylon (Night),
    whose power shows as a turn with the last card at each later age end.
    On tables whose boards are known this held for every such seat."""
    finals = [note["args"] for note in notes if note["type"] == "updateScore" and note["args"].get("showTable")]
    score = finals[-1]["playerScores"].get(player) if finals else None
    if score is None or score["scoringElements"].get("wonder"):
        return None
    built = max((note["args"]["step"] for note in notes if note["type"] == "wonderBuild" and str(note["args"]["player_id"]) == player), default=0)
    if built == 0:
        return None  # no stage: the side never shows
    if extra_turns:
        return BGA_BABYLON_NIGHT if built == 1 else None
    return BGA_ALEXANDRIA_NIGHT if built <= 2 else None


def final_scores(notes: list[dict], cycle: list[str]) -> list[int] | None:
    finals = [note["args"] for note in notes if note["type"] == "updateScore" and note["args"].get("showTable")]
    if not finals or set(finals[-1]["playerScores"]) != set(cycle):
        return None
    return [int(finals[-1]["playerScores"][player]["score"]) for player in cycle]


DISCARD_DECLINED = "want to pick any card from the discard"  # in BGA's log of a declined discard build


def turns(notes: list[dict], seat: dict[str, int], declines: bool = False, cards: dict[int, int] | None = None):
    """Each turn, discard build and Edifice choice as a step, in order. A
    turn ends with ``cardsPlayed``; its tableau cards are the face-up builds.
    With ``declines``, a discard build someone passed up is a step with card
    None. The datasets leave it out: such a table does not replay and is
    skipped, and which tables are in must not change under a running
    evaluation. ``cards`` is ``built_cards`` of the whole game, for a caller
    that passes only some of its notes."""
    cards = built_cards(notes) if cards is None else cards
    choices: list[dict] = []  # picks since the last cardsPlayed
    plays: dict[int, dict] = {}
    picker = None  # who BGA last asked to pick from the discard pile
    states: list[int] = []
    for note in notes:
        kind, args = note["type"], note["args"]
        if not isinstance(args, dict):
            continue
        if kind == "gameStateChange" and isinstance(args.get("id"), int):
            states.append(args["id"])
            if args["id"] == STATE_DISCARD_BUILD:
                picker = seat.get(str(args.get("active_player")))
        elif declines and kind == "message" and DISCARD_DECLINED in str(note.get("log", "")):
            if picker is None:
                raise Skip("a declined discard build without a builder")
            yield {"type": "discard_build", "seat": picker, "card": None}
            states = []
        elif kind == "coinDelta" and "player_id" in args and args.get("player_name") is not None:
            logged = logged_play(note.get("log", ""))
            if logged is not None:
                entry = plays.setdefault(seat[str(args["player_id"])], {})
                if entry.get("kind", logged) != logged:
                    raise Skip("a seat plays twice in one turn")
                entry["kind"] = logged
        elif kind == "wonderBuild" and args.get("side") == SECOND_EFFECT:
            plays.setdefault(seat[str(args["player_id"])], {})["second"] = True
        elif kind == "edificeParticipation":
            plays.setdefault(seat[str(args["player_id"])], {})["joins"] = True
        elif (pick := edifice_pick(note, seat, cards)) is not None:
            choices.append(pick)
        elif kind == "buildingChained":
            entry = plays.setdefault(seat[str(args["player_id"])], {})
            if entry.get("kind", "build") != "build":
                raise Skip("a seat chains a card and plays another")
            entry["kind"] = "build"
        elif kind == "coinFromTo":
            for transfer in args["list"]:
                if str(transfer["to"]) == BANK:
                    continue  # the engine prices the bank's resource itself
                payer, payee = seat[str(transfer["from"])], seat[str(transfer["to"])]
                side = neighbour_side(payer, payee, len(seat))
                entry = plays.setdefault(payer, {})
                entry[side] = entry.get(side, 0) + int(transfer["qt"])
        elif kind == "cardsPlayed":
            yield from choose_steps(choices)
            choices = []
            built = [(seat[str(c["locationArg"])], BGA_CARD_TYPES[int(c["type"])]) for c in played_cards(args) if c["location"] == "tableau"]
            if STATE_DISCARD_BUILD in states and STATE_PLAY not in states:
                if plays or len(built) > 1:
                    raise Skip("a discard build with other plays")
                for s, card in built:
                    yield {"type": "discard_build", "seat": s, "card": card}
            else:
                yield from turn_step(plays, built)
            plays, states = {}, []
    yield from choose_steps(choices)


def built_cards(notes: list[dict]) -> dict[int, int]:
    """BGA's id of each card seen built -> its engine id."""
    played = [note["args"] for note in notes if note["type"] == "cardsPlayed" and not note["args"].get("isLeaders")]
    return {int(card["id"]): BGA_CARD_TYPES[int(card["type"])] for args in played for card in played_cards(args)}


def edifice_pick(note: dict, seat: dict[str, int], cards: dict[int, int]) -> dict | None:
    """What a note says a seat picked at an Edifice table, or None. BGA logs
    a pick with only one possibility the same way."""
    kind, args = note["type"], note["args"]
    if kind == "wonderParticipation":
        return {"seat": seat[str(args["player_id"])], "kind": "age", "picked": [int(args["age"])]}
    if kind == "edificeDiscard":
        card = cards.get(int(args["card_id"]))
        if card is None:
            raise Skip("an Edifice takes a card nobody built")
        return {"seat": seat[str(args["player_id"])], "kind": "card", "picked": [card]}
    if kind == "victoryTokenLoose" and "name" not in args:  # with a leader's name, it is Telesilla's loss
        lost = [0] * AGES
        for points in re.findall(r"sicon_victory(\d)", args["tokensDiv"]):
            lost[TOKEN_AGES[points]] += 1
        return {"seat": seat[str(args["player_id"])], "kind": "tokens", "picked": lost}
    return None


def choose_steps(picks: list[dict]):
    """The picks since the last turn as the engine takes them: Ur's pawn,
    then every seat's penalty at once."""
    pawns = [pick for pick in picks if pick["kind"] == "age"]
    penalties = sorted((pick for pick in picks if pick["kind"] != "age"), key=lambda pick: pick["seat"])
    yield from ({"type": "choose", "picks": [pawn]} for pawn in pawns)
    if penalties:
        yield {"type": "choose", "picks": penalties}


def chosen_pawns(steps: list[dict], wonders: list[int]) -> list[dict]:
    """Without the pawns of Ur (Night), whose stages name the Age themselves."""
    night = BOARDS[BGA_UR_NIGHT]
    return [step for step in steps if not (is_pawn(step) and wonders[step["picks"][0]["seat"]] == night)]


def is_pawn(step: dict) -> bool:
    return step["type"] == "choose" and step["picks"][0]["kind"] == "age"


def turn_step(plays: dict[int, dict], built: list[tuple[int, int]]):
    for s, card in built:
        entry = plays.setdefault(s, {})
        if entry.get("kind", "build") != "build":
            raise Skip("a seat builds a card and plays another")
        # BGA logs no line for a card Olympia builds with its free power.
        entry.update(olympia="kind" not in entry, kind="build", card=card)
    if any("kind" not in entry for entry in plays.values()):
        raise Skip("a seat logged a build that cardsPlayed lacks")
    if plays:
        yield {
            "type": "turn",
            "plays": [
                {"seat": s, "kind": stage_kind(e), "card": e.get("card"), "left": e.get("left", 0), "right": e.get("right", 0), "olympia": e.get("olympia", False)}
                for s, e in sorted(plays.items())
            ],
        }


def stage_kind(entry: dict) -> str:
    """The kind of a play, by the effect a stage is built for and whether
    its builder joins the Edifice."""
    kind = STAGE_KINDS[1] if entry.get("second") else entry["kind"]
    if not entry.get("joins"):
        return kind
    if kind not in JOIN_KINDS:
        raise Skip("a seat joins an Edifice without a wonder stage")
    return JOIN_KINDS[kind]


def logged_play(log: str) -> str | None:
    if "plays ${card_name}" in log:
        return "build"  # the card comes from cardsPlayed
    if "build a Wonder step" in log:
        return "wonder"
    if "discards a card" in log:
        return "discard"
    return None  # coins from a card or a stage, not a play


def babylon_last(steps: list[dict], wonders: list[int]) -> list[dict]:
    """The engine places Ur's pawn, builds from the discard pile, then plays
    Babylon (Night)'s extra turn; BGA logs the extra turn before the build."""
    out = list(steps)
    for i in range(len(out) - 1):
        first, second = out[i], out[i + 1]
        lone_turn = first["type"] == "turn" and len(first["plays"]) == 1
        if lone_turn and (second["type"] == "discard_build" or is_pawn(second)) and wonders[first["plays"][0]["seat"]] == BOARDS[BGA_BABYLON_NIGHT]:
            out[i], out[i + 1] = second, first
    return out


def neighbour_side(payer: int, payee: int, count: int) -> str:
    if (payer + 1) % count == payee:
        return "left"
    if (payer - 1) % count == payee:
        return "right"
    raise Skip("coins paid to a seat that is not a neighbour")


def board_ids() -> dict[int, int]:
    wonders = [*py7wonders.catalog()[1], *py7wonders.additional_boards(), *py7wonders.edifice_catalog()[1]]
    wonder_id = {(name, side): index for index, name, side in wonders}
    out = {}
    for k, name in enumerate(BOARD_ORDER):
        out[k + 1] = wonder_id[(name, "day")]
        out[k + 8] = wonder_id[(name, "night")]
    out[BGA_CARTHAGE_DAY] = wonder_id[(CARTHAGE, "day")]
    out[BGA_CARTHAGE_NIGHT] = wonder_id[(CARTHAGE, "night")]
    out[BGA_UR_DAY] = wonder_id[(UR, "day")]
    out[BGA_UR_NIGHT] = wonder_id[(UR, "night")]
    return out


def raw_discounts() -> dict[int, str]:
    """Engine card id -> the side whose raw goods it discounts."""
    cards, _wonders = py7wonders.catalog()
    return {
        index: effect[2][0]
        for index, _name, _age, _color, effects in cards
        for effect in effects
        if effect[0] == "discount" and effect[2][1] == "raw"
    }


BOARDS = board_ids()
EDIFICES = {name: index for index, name, *_ in py7wonders.edifice_catalog()[0]}
# BGA board id -> the board's name, which both its sides share.
BOARD_NAMES = {
    **{index + 1 + night * len(BOARD_ORDER): name for night in (0, 1) for index, name in enumerate(BOARD_ORDER)},
    BGA_CARTHAGE_DAY: CARTHAGE,
    BGA_CARTHAGE_NIGHT: CARTHAGE,
    BGA_UR_DAY: UR,
    BGA_UR_NIGHT: UR,
}
OLYMPIA = (BOARDS[3], BOARDS[10])
RAW_DISCOUNTS = raw_discounts()
assert sorted(RAW_DISCOUNTS.values()) == ["left", "right"], "base game: one trading post per side"


if __name__ == "__main__":
    main()
