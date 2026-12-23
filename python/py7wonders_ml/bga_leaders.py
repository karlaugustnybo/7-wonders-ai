"""Rebuild games of BGA's Leaders expansion in the engine, from anyone's seat.

usage: cd python && uv run python -m py7wonders_ml.bga_leaders ../data/bga-snapshots/2026-12-18/tables

``bga_games`` for Leaders tables, with or without the Expert deck: it reads
the seating, the boards and the card turns; this module adds what the
expansion logs.

- Recruitment. ``cardsPlayed`` with ``isLeaders`` ends it and lists the
  leaders recruited; the log lines before it tell who sold a leader or
  built a wonder stage with one.
- Roma (Night) recruits again after a stage (game state 50), and Abu Simbel
  entombs a recruited leader (``leaderBuried``).
- The draft, and leaders sold or used for a stage, stay hidden. The tracker
  fills them in (``leaders_unseen``).

A game converts to ``bga_games.convert``'s dict with ``expert`` (the Expert
deck is in play) and the leader steps: ``draft``, ``recruit`` and
``leader_power``. It counts only if it replays to BGA's final scores.
"""

from __future__ import annotations

import argparse
import collections
import re
from pathlib import Path

import py7wonders

from . import bga_games, bga_own, bga_watch
from .bga_games import Skip

DRAFT_ROUNDS = 4
STATE_ROMA_RECRUITS = 50
# BGA board id -> engine wonder id, the expansion's boards after the base game's.
LEADER_BOARDS = {30: ("Abu Simbel", "day"), 37: ("Abu Simbel", "night"), 31: ("Roma", "day"), 38: ("Roma", "night")}
# BGA leader card type 1-49, in order; 35 on are the Expert deck.
LEADER_ORDER = (
    "Amytis", "Plato", "Maecenas", "Imhotep", "Justinian", "Hiram", "Phidias", "Hammurabi", "Nebuchadnezzar", "Cleopatra",
    "Nefertiti", "Solomon", "Zenobia", "Sappho", "Bilkis", "Leonidas", "Pericles", "Hannibal", "Croesus", "Xenophon",
    "Midas", "Varro", "Archimedes", "Praxiteles", "Aristotle", "Pythagoras", "Ptolemy", "Euclid", "Nero", "Alexander",
    "Ramses", "Hypatia", "Vitruvius", "Caesar", "Aganice", "Enheduanna", "Nitocris", "Gorgo", "Telesilla", "Tomyris",
    "Cynisca", "Agrippina", "Makeda", "Hatshepsut", "Berenice", "Cornelia", "Theano", "Phryne", "Eurypyle",
)  # fmt: skip
# The variants converted (``split.variant``), and whether the Expert deck is in play.
VARIANTS = {
    "+".join([*boards, deck]): deck == "leaders-expert"
    for boards in ((), ("force-new-wonders",), ("additional-wonders",), ("additional-wonders", "force-new-wonders"), ("edifice",), ("edifice", "force-new-wonders"))
    for deck in ("leaders", "leaders-expert")
}
RECRUIT_AGES = 3
UNPAID_BUILD = re.compile(r"seat (\d+) cannot build .+ paying 0 left and 0 right")
FREE_RETRIES_MAX = 6  # at most one free first and last card per age


def leader_ids() -> dict[int, int]:
    """BGA leader card type -> engine leader id."""
    leaders, _boards = py7wonders.leader_catalog(expert=True)
    by_name = {name: index for index, name, _cost, _effects in leaders}
    return {kind: by_name[name] for kind, name in enumerate(LEADER_ORDER, start=1)}


def board_ids() -> dict[int, int]:
    _leaders, boards = py7wonders.leader_catalog()
    by_name = {(name, side): index for index, name, side in boards}
    return {**bga_games.BOARDS, **{board: by_name[key] for board, key in LEADER_BOARDS.items()}}


LEADERS = leader_ids()
BOARDS = board_ids()
# BGA board id -> the board's name, the Day side of each before its Night side.
BOARD_NAMES = {
    **bga_games.BOARD_NAMES,
    **{board: name for board, (name, _side) in sorted(LEADER_BOARDS.items(), key=lambda item: item[1][1])},
}
RAMSES = LEADERS[LEADER_ORDER.index("Ramses") + 1]
SOLOMON = LEADERS[LEADER_ORDER.index("Solomon") + 1]
GUILDS = {index for index, _name, _age, colour, _effects in py7wonders.catalog()[0] if colour == "purple"}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Count the BGA Leaders tables that convert and replay.")
    ap.add_argument("tables", type=Path, help="folder of bga_watch table records")
    ap.add_argument("--limit", type=int, default=1_000_000)
    args = ap.parse_args(argv)
    from . import split

    outcomes: collections.Counter = collections.Counter()
    own = bga_own.load()
    for path in bga_watch.record_paths(args.tables):
        record = bga_watch.read_record(path)
        # The test split stays sealed: not even counted.
        if not record.get("complete") or split.variant(record) not in VARIANTS or split.split_of(record["table"]["id"]) == "test":
            continue
        outcomes[outcome(record, own)] += 1
        if sum(outcomes.values()) >= args.limit:
            break
    for reason, count in outcomes.most_common():
        print(f"{count:5d}  {reason}")


def outcome(record: dict, own: bga_own.Own) -> str:
    if own.holds(record):
        return "your own table (kept out: see bga_own)"
    try:
        replay(convert(record))
    except Skip as error:
        return f"skipped: {error}"
    except ValueError as error:
        return "no game fits: " + re.sub(r"\d+", "#", str(error.args[-1]))[:100]
    return "replays"


def convert(record: dict) -> dict:
    """The game as ``bga_games.convert`` gives it, with its leader steps."""
    if any(player["name"].startswith(bga_games.HOTSEAT_PREFIX) for player in record["table"]["players"]):
        raise Skip("a hotseat table")
    notes = [note for packet in record["packets"] for note in packet["data"]]
    cycle = bga_games.seat_ring(record, notes)
    board = bga_games.boards(notes)
    unknown = [player for player in cycle if player not in board]
    if len(unknown) > 1:
        raise Skip("several seats' boards are unknown")
    if unknown:
        board = {**board, unknown[0]: fitted_board(record, notes, cycle, board, unknown[0])}
    return assemble(record, notes, cycle, board)


def fitted_board(record: dict, notes: list[dict], cycle: list[str], board: dict[str, int], player: str) -> int:
    """The board of the one seat BGA names none for, with which the game
    replays to BGA's final scores. A seat without a wonder stage shows only
    its starting resource, which both sides of a board share: then the Day
    side stands in."""
    if bga_games.final_scores(notes, cycle) is None:
        raise Skip("a seat's board is unknown")
    used = {BOARD_NAMES.get(known) for known in board.values()}
    fits = []
    for candidate, name in BOARD_NAMES.items():
        undealt = (name == bga_games.CARTHAGE and not bga_games.deals_carthage(record)) or (name == bga_games.UR and not bga_games.plays_edifice(record))
        if name in used or undealt:
            continue
        try:
            replay(assemble(record, notes, cycle, {**board, player: candidate}))
        except (Skip, ValueError):
            continue
        fits.append(candidate)
    same_board = len({BOARD_NAMES[fit] for fit in fits}) == 1
    if len(fits) == 1 or (same_board and not bga_games.built_stage(notes, player)):
        return fits[0]
    raise Skip("no board fits the unknown seat" if not fits else "several boards fit the unknown seat")


def assemble(record: dict, notes: list[dict], cycle: list[str], board: dict[str, int]) -> dict:
    """``convert``'s game once every seat's board is known."""
    from . import split

    seat = {player: index for index, player in enumerate(cycle)}
    if any(board[player] not in BOARDS for player in cycle):
        raise Skip("a board of another expansion")
    wonders = [BOARDS[board[player]] for player in cycle]
    steps = engine_order(bga_games.chosen_pawns(list(leader_turns(notes, seat)), wonders), wonders)
    free_builds(steps, wonders)
    if sum(step["type"] == "turn" for step in steps) < bga_games.TURNS:
        raise Skip("fewer than 18 turns")
    if sum(step["type"] == "recruit" for step in steps) != RECRUIT_AGES:
        raise Skip("not three recruitments")
    skipped = sorted({seat[str(note["args"]["player_id"])] for note in notes if note["type"] == "skipTurnOfPlayer"})
    elo = {str(player["id"]): int(player.get("elo") or -1) for player in record["table"]["players"]}
    game = {
        "wonders": wonders,
        "expert": VARIANTS[split.variant(record)],
        "steps": steps,
        "scores": bga_games.final_scores(notes, cycle),
        "skipped": skipped,
        "elo": [elo.get(player, -1) for player in cycle],
    }
    return {**game, "edifices": bga_games.edifices(notes)} if bga_games.plays_edifice(record) else game


def leader_turns(notes: list[dict], seat: dict[str, int]):
    """Every step in BGA's order: the hidden draft, then recruitments, leader
    powers, card turns and discard builds. A block of notes ends with
    ``cardsPlayed`` or ``leaderBuried``."""
    for _ in range(DRAFT_ROUNDS):
        yield {"type": "draft"}
    block: list[dict] = []
    cards = bga_games.built_cards(notes)
    for note in notes:
        kind, args = note["type"], note["args"]
        if kind == "leaderBuried":
            play = {"seat": seat[str(args["player_id"])], "kind": "entomb", "leader": LEADERS[int(args["cardType"])], "left": 0, "right": 0}
            yield {"type": "leader_power", "plays": [play]}
            continue  # the block's other notes belong to the turn that follows
        block.append(note)
        if kind != "cardsPlayed":
            continue
        if args.get("isLeaders"):
            picks = [bga_games.edifice_pick(earlier, seat, cards) for earlier in block]
            yield from bga_games.choose_steps([pick for pick in picks if pick is not None])
            yield leader_step(block, seat)
        else:
            yield from bga_games.turns(block, seat, declines=True, cards=cards)
        block = []
    yield from bga_games.turns(block, seat, declines=True, cards=cards)  # a build declined on the last turn


def leader_step(block: list[dict], seat: dict[str, int]) -> dict:
    """A recruitment, or Roma's extra one, from the notes that lead to it."""
    states = [note["args"]["id"] for note in block if note["type"] == "gameStateChange" and isinstance(note["args"], dict) and "id" in note["args"]]
    recruited = {seat[str(card["playerId"])]: LEADERS[int(card["type"])] for card in bga_games.played_cards(block[-1]["args"])}
    second: set[int] = set()  # who took the second effect of the stage they built
    joins: set[int] = set()  # who joined the Age's Edifice with it
    plays: dict[int, dict] = {s: {"kind": "recruit", "leader": leader} for s, leader in recruited.items()}
    for note in block:
        kind, args = note["type"], note["args"]
        if not isinstance(args, dict):
            continue
        if kind == "coinDelta" and args.get("player_name") is not None:
            log = str(note.get("log", ""))
            played = "wonder" if "build a Wonder step" in log else "discard" if "discards a leader" in log else None
            if played is not None:
                if plays.setdefault(seat[str(args["player_id"])], {"kind": played, "leader": None})["kind"] != played:
                    raise Skip("a seat plays two leaders at once")
        elif kind == "wonderBuild" and args.get("side") == bga_games.SECOND_EFFECT:
            second.add(seat[str(args["player_id"])])
        elif kind == "edificeParticipation":
            joins.add(seat[str(args["player_id"])])
        elif kind == "coinFromTo":
            for transfer in args["list"]:
                if str(transfer["to"]) == bga_games.BANK:
                    continue
                payer, payee = seat[str(transfer["from"])], seat[str(transfer["to"])]
                side = bga_games.neighbour_side(payer, payee, len(seat))
                if payer not in plays:
                    raise Skip("a seat pays without playing a leader")
                plays[payer][side] = plays[payer].get(side, 0) + int(transfer["qt"])
    for s in second | joins:
        if plays.get(s, {}).get("kind") != "wonder":
            raise Skip("a stage's effect without its stage")
        plays[s]["kind"] = bga_games.stage_kind({"kind": "wonder", "second": s in second, "joins": s in joins})
    return {
        "type": "leader_power" if STATE_ROMA_RECRUITS in states else "recruit",
        "plays": [{"seat": s, "left": 0, "right": 0, **play} for s, play in sorted(plays.items())],
    }


def engine_order(steps: list[dict], wonders: list[int], babylon_first: bool = False) -> list[dict]:
    """The steps after a turn as the engine resolves them: leader powers,
    Ur's pawn, builds from the discard pile, Babylon (Night)'s extra turn,
    then the penalties of an unfinished Edifice. BGA
    lets Babylon play first, and may build before a power. A followed table
    keeps Babylon first (``Log.last_card_first``)."""
    babylon = {s for s, wonder in enumerate(wonders) if wonder == BOARDS[bga_games.BGA_BABYLON_NIGHT]}
    babylon_place = 0.7 if babylon_first else 2

    def place(step: dict) -> float:
        if step["type"] == "choose":
            return 0.5 if bga_games.is_pawn(step) else 3
        return {"leader_power": 0, "discard_build": 1}.get(step["type"], babylon_place)

    out: list[dict] = []
    after: list[dict] = []  # what followed the last whole turn or recruitment
    for step in steps:
        lone = step["type"] == "turn" and len(step["plays"]) == 1 and step["plays"][0]["seat"] in babylon
        if step["type"] in ("leader_power", "choose", "discard_build") or lone:
            after.append(step)
            continue
        out += joined(sorted(after, key=place))
        after = []
        out.append(step)
    return solomon_first(out + joined(sorted(after, key=place)))


def solomon_first(steps: list[dict]) -> list[dict]:
    """Of two builds from the pile in one step, Solomon's comes first in the
    engine (official FAQ), Halikarnassos' on BGA."""
    out = list(steps)
    recruiters: set[int] = set()  # who recruited Solomon in the step the builds belong to
    for i, step in enumerate(out):
        if step["type"] in ("recruit", "leader_power"):
            recruiters = {play["seat"] for play in step["plays"] if play["kind"] == "recruit" and play["leader"] == SOLOMON}
        elif step["type"] == "turn":
            recruiters = set()
        elif step["type"] == "discard_build" and step["seat"] in recruiters and out[i - 1]["type"] == "discard_build":
            out[i - 1], out[i] = out[i], out[i - 1]
    return out


def joined(steps: list[dict]) -> list[dict]:
    """Powers of different seats after one turn are one step in the engine."""
    out: list[dict] = []
    for step in steps:
        last = out[-1] if out else None
        if last is not None and last["type"] == step["type"] == "leader_power" and not {p["seat"] for p in last["plays"]} & {p["seat"] for p in step["plays"]}:
            out[-1] = {"type": "leader_power", "plays": sorted(last["plays"] + step["plays"], key=lambda play: play["seat"])}
        else:
            out.append(step)
    return out


def free_builds(steps: list[dict], wonders: list[int]) -> None:
    """Flag the builds a power made free: Olympia's, for cards BGA logs no
    line for, and guilds built after Ramses was recruited."""
    olympia = {s for s, wonder in enumerate(wonders) if wonder in bga_games.OLYMPIA}
    ramses: set[int] = set()
    for step in steps:
        for play in step.get("plays", []):
            if step["type"] == "turn":
                play["olympia"] = (play["olympia"] and play["seat"] in olympia) or (play["kind"] == "build" and play["card"] in GUILDS and play["seat"] in ramses)
            elif play["leader"] == RAMSES:
                (ramses.add if play["kind"] == "recruit" else ramses.discard)(play["seat"])


def replay(game: dict, before: int | None = None, fill_seed: int | None = None):
    """``bga_games.replay`` for a Leaders game."""
    leaders = {"leaders": True, "expert_leaders": game["expert"], "leaders_unseen": True}
    for _ in range(FREE_RETRIES_MAX):
        try:
            return bga_games.replay(game, before=before, fill_seed=fill_seed, step_tuple=step_tuple, **leaders)
        except ValueError as error:
            # BGA logs some of Olympia's free builds like paid ones that cost nothing.
            step, message = error.args if len(error.args) == 2 else (None, str(error))
            match = UNPAID_BUILD.search(message)
            if step is None or match is None or game["wonders"][int(match.group(1))] not in bga_games.OLYMPIA:
                raise
            (play,) = [play for play in game["steps"][step]["plays"] if play["seat"] == int(match.group(1))]
            if play["olympia"] or play.get("retried"):
                raise
            play.update(olympia=True, retried=True)
    raise Skip("too many free builds logged as paid")


def step_tuple(step: dict) -> tuple:
    if step["type"] == "draft":
        return ("draft", [], None)
    if step["type"] in ("recruit", "leader_power"):
        plays = [(p["seat"], p["kind"], p["leader"], p["left"], p["right"]) for p in step["plays"]]
        return ("recruit", [], plays, []) if step["type"] == "recruit" else ("leader_power", plays)
    return bga_games.step_tuple(step)


if __name__ == "__main__":
    main()
