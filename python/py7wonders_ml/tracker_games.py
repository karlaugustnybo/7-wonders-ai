"""Print a game the table-tracker saved (``data/tracker-games/``, see
``tracker_api.save_game``) as JSON with names in place of ids, for analysis.

    uv run python -m py7wonders_ml.tracker_games            # the newest game
    uv run python -m py7wonders_ml.tracker_games GAME.json
    uv run python -m py7wonders_ml.tracker_games --list

The output has the seats, the models the app advised with and the step each
started at, the score when the log reaches the end, and one entry per step:
its age and turn, the viewer's hand, every seat's move, and for the viewer's
decisions what the network gave each move and what the search found. The
move the viewer played is marked ``played``. Moves are in the network's
order of probability; the search results ride on the same rows.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import py7wonders  # noqa: E402

from . import bga_games  # noqa: E402
from .tracker_api import GAMES_DIR, STAGE_PLAYS, BadGame, track  # noqa: E402

TURNS_PER_AGE = 6
CATEGORIES = ["civilian", "military", "treasury", "science", "commercial", "guild", "wonder", "total"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("game", nargs="?", help="a saved game (default: the newest)")
    ap.add_argument("--list", action="store_true", help="list the saved games, newest last")
    args = ap.parse_args(argv)
    found = sorted(GAMES_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if args.list:
        for path in found:
            print(path)
        return
    if args.game is None and not found:
        raise SystemExit(f"no saved games in {GAMES_DIR}; the tracker server saves them as you play")
    path = Path(args.game) if args.game is not None else found[-1]
    print(json.dumps(dump(json.loads(path.read_text())), indent=1))


# Leaders have ids of their own; the Expert deck holds the standard one.
LEADERS = {leader: name for leader, name, *_ in py7wonders.leader_catalog(expert=True)[0]}


def dump(record: dict) -> dict:
    """The saved ``record`` with card, board and seat names filled in."""
    game = record["game"]
    cards_raw, wonders_raw = py7wonders.catalog()
    wonders_raw = [*wonders_raw, *py7wonders.leader_catalog()[1], *py7wonders.additional_boards(), *py7wonders.edifice_catalog()[1]]
    cards = {i: name for i, name, *_ in cards_raw}
    wonders = {i: f"{name} ({side})" for i, name, side in wonders_raw}
    names = [p["name"] for p in game["players"]]
    viewer = game["viewer"]
    decisions = record.get("decisions", {})
    turns = turn_labels(game)
    steps = []
    for index, step in enumerate(game["steps"]):
        entry: dict = {"step": index, "type": step["type"], "turn": turns.get(index)}
        if step["type"] in ("turn", "recruit", "leader_power"):
            held = cards if step["type"] == "turn" else LEADERS
            entry["hand"] = None if step.get("hand") is None else [held[c] for c in step["hand"]]
            entry["plays"] = {names[p["seat"]]: play_text(p, cards, names) for p in step["plays"]}
            if step.get("drawn"):
                entry["drawn"] = [LEADERS[leader] for leader in step["drawn"]]
            played = next((p for p in step["plays"] if p["seat"] == viewer), None)
        elif step["type"] == "draft":
            entry["hand"] = [LEADERS[leader] for leader in step["hand"]]
            played = {"kind": "keep", "leader": step["keep"], "seat": viewer}
            entry["plays"] = {names[viewer]: play_text(played, cards, names)}
        elif step["type"] == "choose":
            entry["plays"] = {names[p["seat"]]: play_text(p, cards, names) for p in step["picks"]}
            played = next((p for p in step["picks"] if p["seat"] == viewer), None)
        else:
            entry["play"] = {k: v for k, v in step.items() if k != "type"}
            played = None
        decision = decisions.get(str(index))
        if decision is not None:
            entry["decision"] = decision_text(decision, played, cards, names, viewer)
        steps.append(entry)
    return {
        "players": [{"seat": i, "name": n, "wonder": wonders.get(p["wonder"], p["wonder"])} for i, (n, p) in enumerate(zip(names, game["players"]))],
        "viewer": names[viewer],
        "left_of_seat_is_seat_plus_one": True,
        "models": record.get("models", []),
        "score": score(game, names),
        "steps": steps,
        # A decision for the step after the log: advice the app gave but nobody played yet.
        "pending": decisions.get(str(len(game["steps"]))),
    }


def decision_text(decision: dict, played: dict | None, cards: dict[int, str], names: list[str], viewer: int) -> dict:
    actions = decision.get("actions") or []
    search = decision.get("search") or {}
    results = search.get("results") or [None] * len(actions)
    rows = []
    for action, result in zip(actions, results):
        row = {"move": action_text(action, cards, names, viewer), "network": round(action["probability"], 4)}
        if result is not None:
            row.update({k: round(v, 4) for k, v in result.items()})
        if played is not None and same_move(action, played):
            row["played"] = True
        rows.append(row)
    rows.sort(key=lambda r: -r["network"])
    out = {"model": decision.get("model"), "value": decision.get("value"), "moves": rows}
    if search:
        out["search"] = {k: v for k, v in search.items() if k != "results"}
    return out


def same_move(action: dict, play: dict) -> bool:
    if action.get("picked") != play.get("picked"):
        return False
    # A leader's move has no card, a card's no leader, and a draft pick no payment.
    if action["kind"] != play["kind"] or action["card"] != play.get("card") or action.get("leader") != play.get("leader"):
        return False
    return action["left"] == play.get("left", 0) and action["right"] == play.get("right", 0)


def action_text(action: dict, cards: dict[int, str], names: list[str], viewer: int) -> str:
    text = play_text({**action, "seat": viewer}, cards, names)
    if action["kind"] in STAGE_PLAYS:
        effect = f" for {action['effect']}" if "effect" in action else ""
        effect += ", joining the Edifice" if action["kind"] in bga_games.JOIN_KINDS.values() else ""
        effect += f", pawn to Age {action['pawnAge']}" if "pawnAge" in action else ""
        text = text.replace(f"{action['kind']} ", f"wonder stage {action.get('stage', 0) + 1}{effect} with ", 1)
    return text + (f" [free: {action['free']}]" if action.get("free") not in (None, "paid") else "")


def play_text(play: dict, cards: dict[int, str], names: list[str]) -> str:
    if "picked" in play:
        return pick_text(play["kind"], play["picked"], cards)
    if play.get("leader") is not None:
        card = LEADERS[play["leader"]]
    else:
        card = "?" if play.get("card") is None else cards[play["card"]]
    players = len(names)
    seat = play["seat"]
    paid = [f"{coins} to {names[(seat + side) % players]}" for side, coins in ((1, play.get("left", 0)), (-1, play.get("right", 0))) if coins]
    return f"{play['kind']} {card}" + (f" ({', '.join(paid)})" if paid else "")


def pick_text(kind: str, picked: list[int], cards: dict[int, str]) -> str:
    """An Edifice's choice: Ur's pawn, or what a penalty takes."""
    if kind == "age":
        return f"pawn joins the Age {picked[0]} Edifice"
    if kind == "card":
        return f"loses {cards[picked[0]]}"
    return "loses victory tokens: " + ", ".join(f"{count} of Age {age}" for age, count in enumerate(picked, 1) if count)


def turn_labels(game: dict) -> dict[int, str]:
    """``A2T3`` for each turn step by its log index; discard builds are
    steps of their own and do not count as turns."""
    turns = [i for i, step in enumerate(game["steps"]) if step["type"] == "turn"]
    return {index: f"A{n // TURNS_PER_AGE + 1}T{n % TURNS_PER_AGE + 1}" for n, index in enumerate(turns)}


def score(game: dict, names: list[str]) -> dict | str:
    try:
        view = py7wonders.table_view(track({**game, "hand": None}), game["viewer"])
    except BadGame as error:
        return f"the log does not replay: step {error.step}: {error.message}"
    if view["next"] != "game_over":
        return f"not over: {view['next']}, age {view['age']}"
    categories = [*CATEGORIES, "edifice"] if game.get("edifices") else CATEGORIES
    return {name: {c: seat["points"][c] for c in categories} for name, seat in zip(names, view["seats"])}


if __name__ == "__main__":
    main()
