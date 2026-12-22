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

from . import bga_games

STATE_PLAY = 30  # every seat picks a card
STATE_LAST_CARD = 38  # Babylon (Night) plays its last card
STATE_OVER = 99
HAND_SIZE = 7


class PageError(Exception):
    """The page does not show a table this module can read."""


def rows(value) -> list:
    """PHP sends a list, an object keyed by id, or an empty list for either."""
    return list(value.values()) if isinstance(value, dict) else list(value or [])


def snapshot(page: dict, ring: list[str], viewer: int, dealt: list[list[int]]) -> dict:
    """The table on ``page`` for the seats in ``ring``. ``dealt`` holds the
    viewer's hands of this age from the log, oldest first, as far as it told
    them: the neighbours now hold what is left of them."""
    try:
        cards = collections.defaultdict(list)
        for card in rows(page["tableau"]):
            if str(card["location"]) == "tableau":
                cards[str(card["locationArg"])].append(bga_games.BGA_CARD_TYPES[int(card["type"])])
        players = {str(key): value for key, value in page["players"].items()}
        seats = []
        for player in ring:
            about = players[player]
            wins = int(about["victory"])  # a digit per age, the first age last
            seats.append(
                {
                    "cards": sorted(cards[player]),
                    "stages": int(about["wonderStep"]),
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
    except (KeyError, TypeError, ValueError) as error:
        raise PageError(f"BGA's game page has changed: {error!r}") from error
    held = len(hand) + (chosen is not None and str(chosen) not in hand)
    pile = None
    if state == STATE_OVER:
        turn = 0
    elif state == bga_games.STATE_DISCARD_BUILD and str(page["gamestate"].get("active_player")) == ring[viewer]:
        args = page["gamestate"].get("args")
        pile = [bga_games.BGA_CARD_TYPES[int(card["type"])] for card in rows(args.get("cards") if isinstance(args, dict) else None)]
        turn = min(HAND_SIZE - 1, max(1, HAND_SIZE - held))
    elif state == STATE_LAST_CARD:
        turn = HAND_SIZE
    elif held:
        turn = HAND_SIZE + 1 - held
    else:
        raise PageError("BGA's game page shows no hand yet")
    hands: list[list[int]] = [[] for _ in ring]
    if turn and pile is None:
        hands = passed_on(dealt, seats, viewer, turn, age)
        hands[viewer] = sorted(hand.values()) if turn <= HAND_SIZE - 1 or str(page["gamestate"].get("active_player")) == ring[viewer] else []
    return {"age": age, "turn": turn, "seats": seats, "hands": hands, "discarded": discarded, "pile": pile}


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
    seats = [(seat["cards"], seat["stages"], seat["coins"], seat["victories"], seat["defeats"]) for seat in shown["seats"]]
    return py7wonders.table_state(wonders, viewer, shown["age"], shown["turn"], seats, hands, shown["discarded"], pile=shown["pile"])


def differences(view: dict, shown: dict, hand: list[int] | None, viewer: int) -> list[str]:
    """How a replayed log's ``table_view`` differs from the page, in words;
    empty when they agree. A name stands for its card: both ages' Press count
    as the same."""
    found = []
    over = shown["turn"] == 0
    if over != (view["next"] == "game_over"):
        found.append("whether the game is over")
    elif not over and shown["pile"] is None and (view["next"] != "turn" or (view["age"], view["turn"]) != (shown["age"], shown["turn"])):
        found.append(f"the turn: {view['next']} {view['age']}.{view['turn']}, not {shown['age']}.{shown['turn']}")
    for index, (seat, real) in enumerate(zip(view["seats"], shown["seats"], strict=True)):
        if sorted(seat["cards"]) != real["cards"]:
            found.append(f"seat {index}'s cards")
        if seat["stages_built"] != real["stages"]:
            found.append(f"seat {index}'s stages: {seat['stages_built']}, not {real['stages']}")
        if seat["coins"] != real["coins"]:
            found.append(f"seat {index}'s coins: {seat['coins']}, not {real['coins']}")
    mine = shown["hands"][viewer]
    if mine and shown["pile"] is None and sorted(hand or []) != mine:
        found.append("your hand")
    return found
