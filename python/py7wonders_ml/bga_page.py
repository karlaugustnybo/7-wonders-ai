"""A BGA table as its game page shows it now: the second source beside the log.

``bga_table`` replays the table's log, which knows the most but fails on a play
it cannot explain. The page (``gamedatas``) knows only how things stand, but
is always right about it: the cities, coins, stages and the viewer's hand.
``snapshot`` reads it into what ``py7wonders.table_state`` rebuilds a table
from, ``differences`` checks a replayed log against it.
"""

from __future__ import annotations

import collections

import py7wonders

from . import bga_games, bga_leaders, bga_leaders_live

STATE_PLAY = 30  # every seat picks a card
STATE_LAST_CARD = 38  # Babylon (Night) plays its last card
LEADER_POWER_STATES = (bga_leaders_live.STATE_ROMA_RECRUITS, bga_leaders_live.STATE_ENTOMB)
STATE_PENALTY = 45  # seats pick the card an unfinished Edifice takes
STATE_OVER = 99
HAND_SIZE = 7
AGES = (1, 2, 3)
# BGA Edifice id -> its engine id: BGA numbers them Age by Age.
BGA_EDIFICES = {
    number: bga_games.EDIFICES[name]
    for number, name in enumerate(
        (
            *("Artisan District", "Belvedere", "Curtain Wall", "Money Changer", "Outpost"),
            *("Factory", "Amphitheater", "Auction House", "Staging Camp", "River Port"),
            *("Gold Reserves", "Archives", "Concentric Castle", "Agora", "Military School"),
        ),
        1,
    )
}


class PageError(Exception):
    """The page does not show a table this module can read."""


def rows(value) -> list:
    """PHP sends a list, an object keyed by id, or an empty list for either."""
    return list(value.values()) if isinstance(value, dict) else list(value or [])


def edifice_cards(edifices) -> list[int]:
    """The three Ages' Edifices, by engine id."""
    return [BGA_EDIFICES[number] for number in sorted(int(edifice["id"]) for edifice in rows(edifices))]


def penalty_open(state: dict) -> bool:
    """Whether BGA waits for what an unfinished Edifice takes from some seats.
    No recorded table shows the state in which they choose tokens, so that one
    is known by its arguments."""
    args = state.get("args")
    return int(state["id"]) == STATE_PENALTY or (isinstance(args, dict) and "tokensToDiscard" in args)


def snapshot(page: dict, ring: list[str], viewer: int, dealt: list[list[int]], told: dict | None = None) -> dict:
    """The table on ``page`` for the seats in ``ring``. ``dealt`` holds the
    viewer's hands of this age from the log, oldest first, as far as it told
    them: the neighbours now hold what is left of them. ``told`` is what only
    the log knows of a Leaders table (``bga_leaders_live.told``), None at a
    base-game one; its draft has no snapshot."""
    try:
        cards = collections.defaultdict(list)
        for card in rows(page["tableau"]):
            if str(card["location"]) == "tableau":
                cards[str(card["locationArg"])].append(bga_games.BGA_CARD_TYPES[int(card["type"])])
        players = {str(key): value for key, value in page["players"].items()}
        # The effect each stage was, or would be, built for: 1 or 2 by board and stage.
        effects = page.get("chosenEffectsSides") or {}
        seats = []
        for player in ring:
            about = players[player]
            sides = effects.get(str(about["wonder"])) or {}
            wins = int(about["victory"])  # a digit per age, the first age last
            seats.append(
                {
                    "cards": sorted(cards[player]),
                    "stages": int(about["wonderStep"]),
                    "secondEffects": sum(1 << stage for stage in range(int(about["wonderStep"])) if str(sides.get(str(stage + 1))) == "2"),
                    "coins": int(about["coin"]),
                    "victories": [wins % 10, wins // 10 % 10, wins // 100 % 10],
                    "defeats": int(about["defeat"]),
                }
            )
        state = int(page["gamestate"]["id"])
        hand = {str(card["id"]): bga_games.BGA_CARD_TYPES[int(card["type"])] for card in rows(page["hand"])}
        age = min(3, int(page["age"]))
        discarded = int(page["discardCount"])
        chosen = (page.get("cardChosen") or {}).get("card_id")
        leaders = None if told is None else leaders_shown(page, ring, viewer, seats, told)
        edifices = edifices_shown(page, ring, seats) if page.get("edifices") else None
    except (KeyError, TypeError, ValueError) as error:
        raise PageError(f"BGA's game page has changed: {error!r}") from error
    held = len(hand) + (chosen is not None and str(chosen) not in hand)
    asked = str(page["gamestate"].get("active_player")) == ring[viewer]
    pile = None
    # The turn just played; a leader's power may come before the age's first.
    first = 0 if told is not None and told["recruited"] else 1
    turn_played = first if first == 0 and not held else min(HAND_SIZE - 1, max(first, HAND_SIZE - held))
    if state == STATE_OVER:
        turn = 0
    elif state == bga_leaders_live.STATE_RECRUIT and leaders is not None:
        turn, leaders["step"] = 0, "recruit"
    elif state in LEADER_POWER_STATES and asked and leaders is not None:
        turn, leaders["step"] = turn_played, "leader_power"
    elif edifices is not None and penalty_open(page["gamestate"]) and ring[viewer] in map(str, rows(page["gamestate"].get("multiactive"))):
        turn, edifices["step"] = 0, "penalty"
    elif state == bga_games.STATE_DISCARD_BUILD and asked:
        args = page["gamestate"].get("args")
        pile = [bga_games.BGA_CARD_TYPES[int(card["type"])] for card in rows(args.get("cards") if isinstance(args, dict) else None)]
        turn = turn_played
    elif state == STATE_LAST_CARD:
        turn = HAND_SIZE
    elif held:
        turn = HAND_SIZE + 1 - held
    else:
        raise PageError("BGA's game page shows no hand yet")
    hands: list[list[int]] = [[] for _ in ring]
    if turn and pile is None and (leaders is None or leaders["step"] is None):
        hands = passed_on(dealt, seats, viewer, turn, age)
        hands[viewer] = sorted(hand.values()) if turn <= HAND_SIZE - 1 or asked else []
    return {"age": age, "turn": turn, "seats": seats, "hands": hands, "discarded": discarded, "pile": pile, "leaders": leaders, "edifices": edifices}


def leaders_shown(page: dict, ring: list[str], viewer: int, seats: list[dict], told: dict) -> dict:
    """The viewer's leaders, with each seat's own put in ``seats``. Which
    leaders the others entombed only the log says; the page counts them."""
    shown = page["leaders"]
    recruited = collections.defaultdict(list)
    for card in rows(shown["played"]):
        recruited[str(card["playerId"])].append(bga_leaders.LEADERS[int(card["type"])])
    for player, seat in zip(ring, seats, strict=True):
        seat["leaders"] = recruited[player]
        seat["entombed"] = list(told["entombed"].get(player, []))
    seats[viewer]["entombed"] = leader_types(shown.get("buried"))
    return {"expert": told["expert"], "hand": sorted(leader_types(shown["player"])), "seen": told["seen"], "step": None}


def edifices_shown(page: dict, ring: list[str], seats: list[dict]) -> dict:
    """The Edifices and the pawns left on them, with each seat's own pawns
    and debts put in ``seats``."""
    shown = sorted(rows(page["edifices"]), key=lambda edifice: int(edifice["id"]))
    held = page.get("edifice_participation") or {}
    for player, seat in zip(ring, seats, strict=True):
        ages = held.get(player) or {}
        joined = [ages.get(str(age)) or {} for age in AGES]
        debts = int(page["players"][player].get("debt") or 0)  # a digit per Age, the first Age last
        seat["pawns"] = [int(age.get("tokens") or 0) for age in joined]
        seat["participated"] = [bool(int(age.get("participated") or 0)) for age in joined]
        seat["debts"] = [debts % 10, debts // 10 % 10, debts // 100]
    return {"cards": edifice_cards(shown), "pawnsLeft": [int(edifice["tokens"]) for edifice in shown], "step": None}


def leader_types(cards) -> list[int]:
    return [bga_leaders.LEADERS[int(card["type"])] for card in rows(cards)]


def passed_on(dealt: list[list[int]], seats: list[dict], viewer: int, turn: int, age: int) -> list[list[int]]:
    """What the viewer still knows of the other hands: the hand they held on
    turn ``t`` is ``turn - t`` seats on, less what has been built from it. A
    read, not a proof: a card built elsewhere may be another copy."""
    hands: list[list[int]] = [[] for _ in seats]
    step = -1 if age == 2 else 1
    for held_on, cards in enumerate(dealt[: turn - 1], 1):
        distance = turn - held_on
        if distance >= len(seats):
            continue  # it has come round, and a later sighting tells more
        left = list(cards)
        for back in range(distance):  # the viewer first, then each seat it passed
            city = seats[(viewer + step * back) % len(seats)]["cards"]
            built = next((card for card in left if card in city), None)
            if built is not None:
                left.remove(built)
        hands[(viewer + step * distance) % len(seats)] = left[: HAND_SIZE + 1 - turn]
    return hands


def table(wonders: list[int], viewer: int, shown: dict, hand: list[int] | None = None):
    """The engine's state for a ``snapshot``, with ``hand`` in place of the
    viewer's if given. ValueError says what no game could have."""
    hands = [list(cards) for cards in shown["hands"]]
    if hand is not None:
        hands[viewer] = hand
    seats = [(seat["cards"], seat["stages"], seat["coins"], seat["victories"], seat["defeats"], seat.get("secondEffects", 0)) for seat in shown["seats"]]
    leaders = shown.get("leaders")  # a base game saved before there were any has none
    if leaders is not None:
        each = [(seat["leaders"], seat["entombed"]) for seat in shown["seats"]]
        leaders = (leaders["expert"], leaders["hand"], leaders["seen"], leaders["step"], each)
    edifices = shown.get("edifices")
    if edifices is not None:
        each = [(seat["pawns"], seat["participated"], seat["debts"]) for seat in shown["seats"]]
        edifices = (edifices["cards"], edifices["pawnsLeft"], edifices["step"], each)
    return py7wonders.table_state(wonders, viewer, shown["age"], shown["turn"], seats, hands, shown["discarded"], pile=shown["pile"], leaders=leaders, edifices=edifices)


def differences(view: dict, shown: dict, hand: list[int] | None, viewer: int) -> list[str]:
    """How a replayed log's ``table_view`` differs from the page, in words;
    empty when they agree. A name stands for its card: both ages' Press count
    as the same."""
    found = []
    leaders, edifices = shown["leaders"], shown["edifices"]
    step = leaders["step"] if leaders is not None else None
    penalty = edifices is not None and edifices["step"] is not None
    over = shown["turn"] == 0 and shown["pile"] is None and step is None and not penalty
    due = "choose" if penalty else step or "turn"
    if over != (view["next"] == "game_over"):
        found.append("whether the game is over")
    elif not over and shown["pile"] is None and (view["next"] != due or (view["age"], view["turn"]) != (shown["age"], shown["turn"])):
        found.append(f"the turn: {view['next']} {view['age']}.{view['turn']}, not {due} {shown['age']}.{shown['turn']}")
    for index, (seat, real) in enumerate(zip(view["seats"], shown["seats"], strict=True)):
        if sorted(seat["cards"]) != real["cards"]:
            found.append(f"seat {index}'s cards")
        if seat["stages_built"] != real["stages"]:
            found.append(f"seat {index}'s stages: {seat['stages_built']}, not {real['stages']}")
        if seat["second_effects"] != real["secondEffects"]:
            found.append(f"seat {index}'s choice of a stage's effect")
        if seat["coins"] != real["coins"]:
            found.append(f"seat {index}'s coins: {seat['coins']}, not {real['coins']}")
        if leaders is not None and sorted(seat["leaders"]) != sorted(real["leaders"]):
            found.append(f"seat {index}'s leaders")
        if edifices is not None and (seat["pawns"], seat["debts"]) != (real["pawns"], real["debts"]):
            found.append(f"seat {index}'s pawns or debts")
    if edifices is not None and [(card, left) for card, left, _ in view["edifices"]] != list(zip(edifices["cards"], edifices["pawnsLeft"])):
        found.append("the pawns left on the Edifices")
    if step is not None and sorted(view["leader_hand"]) != leaders["hand"]:
        found.append("your leaders")
    mine = shown["hands"][viewer]
    if mine and shown["pile"] is None and sorted(hand or []) != mine:
        found.append("your hand")
    return found
