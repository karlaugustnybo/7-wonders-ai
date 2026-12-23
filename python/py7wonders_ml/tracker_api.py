"""Local API for the table-tracker app: rebuild a real game from one seat's
log and advise that seat with a network, optionally searching.

    uv run python -m py7wonders_ml.tracker_api --port 8765

The app keeps the log; every request carries it whole and the server
replays it from scratch (``py7wonders.track``), so editing history is only
editing the log. Endpoints (JSON):

    GET  /api/catalog             cards, wonder boards and leaders for the pickers
    POST /api/state   {game}      the table, or the first step no game fits
    POST /api/options {game, seat, card}   how a seat could play a card now
    POST /api/leader_options {game, seat, leader}   how it could play a leader
    GET  /api/models              checkpoints the app may advise with, and
                                  the default model and rollout opponents
                                  per player count
    POST /api/advice  {game, model}   the network's probability per move
    POST /api/search  {game, model, worlds, moves, rollouts}   JSON lines:
                                  the moves, then running results after each
                                  chunk of worlds for the network's top
                                  ``moves``; all but ``game`` are optional
                                  (``SEARCH_SETTINGS`` per player count);
                                  ``rollouts`` is who plays the
                                  other seats (``PATH@T`` or ``self@T``,
                                  optionally ``^WEIGHT:ANCHOR``)
                                  When the picked move could pay either
                                  neighbour at the same cost, a last
                                  ``payment`` line says whom to pay.
    POST /api/sides   {game, model, worlds, rollouts}   JSON lines: the
                                  viewer's board's Day and Night ids, then
                                  running results per side, before turn one
    POST /api/review  {game, model, step}   how the network rates the other
                                  seats' plays on one drafting turn (a log
                                  index; the last without ``step``), and
                                  what the people model expected
    POST /api/odds    {game, model, worlds, after}   JSON lines: the positions, then
                                  every seat's chance of winning at each
                                  drafting turn, as the network plays it out
    POST /api/games   {game}      the saved games, newest first, and which
                                  one ``game`` is
    POST /api/games/open   {id}   a saved game's log
    POST /api/games/delete {id}   forget a saved game
    POST /api/bga     {link} or {table, gameserver}   a BGA table you play
                                  at, as a game with your hands, and your
                                  hand on the turn in progress
                                  (``bga_table``; read through Ardia)

A game is ``{players: [{name, wonder}], viewer, steps: [...], hand,
leaders, leaderHand}``; a step is ``{type: "turn", hand, plays: [{seat,
kind, card, left, right, olympia}], drawn}`` or ``{type: "discard_build",
seat, card}``. A Leaders game (``leaders: true``) also has ``{type:
"draft", hand, keep}``, ``{type: "recruit", hand, plays: [{seat, kind,
leader, left, right}], drawn}`` and ``{type: "leader_power", plays}``;
``drawn`` lists the leaders the viewer drew (Roma), and ``leaderHand`` the
viewer's leaders on the leader step now being played; ``expertLeaders``
says the Expert leaders are in the deck. Its advice comes from networks of
its own (``LEADERS_MODEL``), on leader steps too: such a move names a
``leader`` in place of a card. A viewer who plays an additional wonder is
advised by others again (``ADDITIONAL_MODEL``, ``LEADERS_ADDITIONAL_MODEL``).

An Edifice game lists the three Ages' ``edifices``, by their ids in the
catalog, and has a network of its own too (``EDIFICE_MODEL``). A stage that
joins the Age's Edifice is a play of kind ``wonder_join`` (or
``wonder_second_join``), and what players then pick is a step ``{type:
"choose", picks: [{seat, kind, picked}]}``: an ``age`` for Ur's pawn
(``[2]``), or for a penalty a ``card`` given back (``[card]``) or victory
``tokens`` per Age (``[1, 1, 0]``). Such a move has ``picked`` in place of a
card. A stage of Ur (Day) that takes a pawn of any Age says which one the
network would take (``pawnAge``), since BGA asks for it with the play. No
network plays Leaders and Edifice together.

With
``--web DIR`` (default ``tracker/web/dist`` when built) the server also
serves the app itself.

Every request that carries a game saves its log to ``data/tracker-games/``,
one file per game; advice and search also save what they said for the step,
with the model (``save_game``). The app's games tab lists, reopens and
deletes them. ``python -m py7wonders_ml.tracker_games``
prints a saved game with names in place of ids, for analysis.

The server is single-threaded and binds to localhost: one person, one
table, and a search already uses the process's two cores. A search runs in
chunks, so a request that comes while one streams waits at most a chunk
once the app has closed the stream.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import mimetypes  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from http import HTTPStatus  # noqa: E402
from http.server import BaseHTTPRequestHandler, HTTPServer  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import NamedTuple  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net, bga_games, bga_page, bga_table, people_label, trainer  # noqa: E402
from .personas import Persona  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# B-ref advises. It ties y5 (f9-bref-pikl: -0.9 ± 4.4 with piKL rollouts),
# and it is our own rebuild, so the app moves off y5.
MODEL_DEFAULT = REPO / "checkpoints_hub" / "bref1-forks-a" / "best.pt"
SELF = "self"  # in a rollouts spec: the advising network itself


class SearchSettings(NamedTuple):
    """How the search runs at one player count: worlds per move, the
    network's top moves searched (None for all), and who plays the other
    seats in the rollouts (a ``parse_rollouts`` spec)."""

    worlds: int
    moves: int | None
    rollouts: str


# The other seats as a people fit with a pinch of the advising network
# (piKL-like rollouts). Against the planning field, which matches real 4p
# tables, they beat people-a sampled at T=0.3 at every count: +4.3 at 4p
# (f9), +11.3 at 3p, +3.9 at 5p, +3.6 at 6p and +0.8 at 7p (f11). The fit is
# pf5-a-bref, fine-tuned from B-ref, which ties pf2-a (from y5) here (f14),
# so the app holds no y5 weights.
PIKL_ROLLOUTS = "checkpoints_hub/pf5-a-bref/best.pt@1^0.05:checkpoints_hub/bref1-forks-a/best.pt"
# The search per player count, the best measured against a human-like field
# (EXPERIMENTS.md). Searching 1024 worlds in place of 256 gains nothing
# (f11-fixed-1k). The top 8 moves beat the top 4 at every count: +2.7,
# +0.6, +2.1, +2.6 and +2.8 at 3-7p (tk8-34, tk8-567; about +2.2 pooled),
# for 2.4 s in place of 1.2 s on a 7p first turn here. The app has no
# settings: the server picks these, gated at z = 1 client-side (f10).
SEARCH_SETTINGS = {players: SearchSettings(256, 8, PIKL_ROLLOUTS) for players in range(3, 8)}
# In a base game the viewer plays at an additional wonder (Carthage), a
# fine-tune of B-ref that knows that board advises: +3.2 ± 2.5 there over
# B-ref, which it only ties in any other seat (EXPERIMENTS.md, 2026-12-23).
ADDITIONAL_MODEL = "checkpoints_hub/aw1-forks/best.pt"
ADDITIONAL_ROLLOUTS = f"checkpoints_hub/pf5-a-bref/best.pt@1^0.05:{ADDITIONAL_MODEL}"
ADDITIONAL_SEARCH_SETTINGS = {players: SearchSettings(256, 8, ADDITIONAL_ROLLOUTS) for players in range(3, 8)}
ADDITIONAL_BOARDS = frozenset(index for index, _, _ in py7wonders.additional_boards())
# A Leaders game has networks of its own, whose inputs hold the leaders too.
# The second is the first trained on with Carthage in the deal, and advises
# only a viewer who plays it: a clear gain there without search, a small one
# under it, and nothing gained in other seats. The search settings are the
# base game's.
LEADERS_MODEL = "checkpoints_hub/ld3-forks-a/best.pt"
LEADERS_ROLLOUTS = f"checkpoints_hub/lpf3-a/best.pt@1^0.05:{LEADERS_MODEL}"
LEADERS_SEARCH_SETTINGS = {players: SearchSettings(256, 8, LEADERS_ROLLOUTS) for players in range(3, 8)}
LEADERS_ADDITIONAL_MODEL = "checkpoints_hub/ld4-all-a/latest.pt"
LEADERS_ADDITIONAL_ROLLOUTS = f"checkpoints_hub/lpf3-a/best.pt@1^0.05:{LEADERS_ADDITIONAL_MODEL}"
LEADERS_ADDITIONAL_SEARCH_SETTINGS = {players: SearchSettings(256, 8, LEADERS_ADDITIONAL_ROLLOUTS) for players in range(3, 8)}
# An Edifice game's networks read the Edifices too. Such a table always deals
# Carthage and Ur, so one network advises in every seat.
EDIFICE_MODEL = "checkpoints_hub/ed1-a/best.pt"
EDIFICE_ROLLOUTS = f"checkpoints_hub/epf1-a/best.pt@1^0.05:{EDIFICE_MODEL}"
EDIFICE_SEARCH_SETTINGS = {players: SearchSettings(256, 8, EDIFICE_ROLLOUTS) for players in range(3, 8)}
PICK_Z = 1.0  # the search's pick must beat the network's top move at z > this (the clients' SEARCH_Z)
# When either neighbour could be paid at the same cost, the network's list
# offers one split: the most to the neighbour with more points. Playing both
# out for the picked move and keeping the better is worth about +0.9 strength
# a game at 3-5 players (EXPERIMENTS.md, "Who gets the coins"). Both splits
# meet the same worlds and the same luck, so few worlds tell them apart.
PAYMENT_WORLDS = 256
TEMPERATURE_MAX = 100.0  # beyond it a softmax is uniform; above it the request is broken
# An anchor nudges the rollout network (piKL, ``Persona``); past 1 it would
# outweigh it, and then that network should play instead.
ANCHOR_WEIGHT_MAX = 1.0
GAMES_DIR = REPO / "data" / "tracker-games"  # every logged game; private (friends' names), gitignored
BODY_BYTES_MAX = 1 << 20  # a whole game log is a few kilobytes
PLAYERS_MIN, PLAYERS_MAX = 3, 7
EXPANSION_SEARCH_SETTINGS = (ADDITIONAL_SEARCH_SETTINGS, LEADERS_SEARCH_SETTINGS, LEADERS_ADDITIONAL_SEARCH_SETTINGS, EDIFICE_SEARCH_SETTINGS)
for settings in (SEARCH_SETTINGS, *EXPANSION_SEARCH_SETTINGS):
    assert sorted(settings) == list(range(PLAYERS_MIN, PLAYERS_MAX + 1)), "a player count has no search settings"
# A point is worth this much rank score in the search: enough to split moves
# that all win (or all lose) every world, too little to trade a place for
# points (ten points weigh as much as losing a place in 1 world of 300 at 4p).
POINTS_TIEBREAK = 1e-4
# The search's win share for a move is too sure of itself at real tables: a
# move shown at 5% wins about 11% of the time, one shown at 86% about 78%.
# The app shows win = sigmoid(a logit(share) + b), fitted on base-v2 val
# for piKL rollouts at 256 worlds (EXPERIMENTS.md, "Calibrated win
# chances", c2). c4 refits it for the app's current rollouts.
WIN_CALIBRATION = (0.77, -0.04)
# The kinds of table, by the width of what a network reads there: each
# expansion adds inputs, so a network plays only the kind it was trained on.
BASE, LEADERS, EDIFICE = "base", "Leaders", "Edifice"
TABLE_KINDS = {py7wonders.VecEnv(1, leaders=leaders, edifice=edifice).observation_size: kind for kind, leaders, edifice in ((BASE, "off", False), (LEADERS, "standard", False), (EDIFICE, "off", True))}


class NightShares(NamedTuple):
    """How often people pick a board's Night side on BGA: overall, per board
    and per player count."""

    mean: float
    boards: dict[str, float]
    players: dict[int, float]


# Carthage, one of BGA's additional wonders, at base and Leaders tables: 713
# seats of additional-v1's train split.
CARTHAGE_NIGHT_SHARE = 0.562
# Fitted on the train splits of base-v2 (41,391 seats), leaders-v1 (5,874) and
# edifice-v1 (14,326), and added as log-odds (``night_share``). On base-v2's
# val it beats the old 81% constants, read off newWonders tables, by 0.07 nats
# a seat. Rating would help as much again but the app does not know it. The
# side comparison deals the other seats' sides from it, since everyone picks
# at once and no one sees the others' choice.
NIGHT_SHARES = {
    BASE: NightShares(
        0.674,
        {"Alexandria": 0.624, "Babylon": 0.716, "Carthage": CARTHAGE_NIGHT_SHARE, "Ephesos": 0.718, "Gizah": 0.690, "Halikarnassos": 0.671, "Olympia": 0.604, "Rhodos": 0.691},
        {3: 0.674, 4: 0.632, 5: 0.763, 6: 0.719, 7: 0.771},
    ),
    LEADERS: NightShares(
        0.711,
        {"Abu Simbel": 0.366, "Alexandria": 0.683, "Babylon": 0.766, "Carthage": CARTHAGE_NIGHT_SHARE, "Ephesos": 0.824, "Gizah": 0.782, "Halikarnassos": 0.758, "Olympia": 0.689, "Rhodos": 0.808, "Roma": 0.706},
        {3: 0.688, 4: 0.698, 5: 0.730, 6: 0.745, 7: 0.762},
    ),
    EDIFICE: NightShares(
        0.659,
        {"Alexandria": 0.775, "Babylon": 0.686, "Carthage": 0.188, "Ephesos": 0.953, "Gizah": 0.892, "Halikarnassos": 0.867, "Olympia": 0.758, "Rhodos": 0.355, "Ur": 0.489},
        {3: 0.624, 4: 0.660, 5: 0.637, 6: 0.667, 7: 0.686},
    ),
}
SIDES = ("day", "night")
# The two effects a stage offers, by board and stage index: the builder takes
# the first with a "wonder" play, the second with "wonder_second". What the
# stage gives either way is left out.
STAGE_CHOICES = {
    ("Carthage", "day"): {1: ("7 coins", "1 shield")},
    ("Carthage", "night"): {0: ("7 coins", "2 shields"), 1: ("a build from the discard", "any science symbol")},
}
# The stage plays, by the effect the stage is built for and whether its
# builder joins the Age's Edifice.
STAGE_PLAYS = (*bga_games.STAGE_KINDS, *bga_games.JOIN_KINDS.values())
# Ur (Day)'s second stage takes a pawn of the Age its builder picks, after
# the turn; BGA asks for the Age with the play, so the advice names it.
PAWN_STAGE = ("Ur", "day", 1)
PAWN_WORLDS = 32  # worlds the Age is averaged over; it rests on little that is hidden
# Where an Edifice move's own features say it picks an Age, and which
# (``engine::schema_edifice``: 4 on joining, 3 on what is picked, 3 Ages).
PAWN_FEATURES = slice(action_net.ACTION_FEATURES_V3 + 7, action_net.ACTION_FEATURES_V3 + 10)
# Worlds per side: a side is picked once a game, and 2048 worlds take 2 s at
# four seats, 4 s at seven; there a gap of 0.01 in rank score (0 to 1) is
# about z = 1.
SIDES_WORLDS_DEFAULT = 2048
WORLDS_MAX = 1 << 20  # chunks keep memory flat; this only bounds a runaway request
MOVES_MAX = 1000  # more than any hand has; above it the request is broken, not big
SEAT_PATTERN = re.compile(r"\bseat (\d+)")
GAME_ID_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}-[0-9a-f]{10}")  # a saved game's file stem
GAMES_LIST_MAX = 500  # each listed game is replayed; years of evenings fit
# Only the running server saves (``main`` turns it on). A script or test that
# imports this module and calls the advisor on a cut-down log would otherwise
# overwrite the real game with that prefix.
saving = False


class BadGame(ValueError):
    """A request no game fits: ``step`` is the log index it failed at."""

    def __init__(self, step: int | None, message: str):
        super().__init__(message)
        self.step = step
        self.message = message


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default=str(MODEL_DEFAULT), help="network that advises in a base game, but for a viewer at an additional wonder (an action-scoring checkpoint)")
    ap.add_argument("--rollouts", help=f"who plays the other seats in the search's rollouts of a base game at every player count, in place of SEARCH_SETTINGS: PATH@TEMPERATURE, or {SELF}@TEMPERATURE for the advising network, either optionally ^WEIGHT:ANCHOR (the network at ANCHOR's logits added at WEIGHT)")
    ap.add_argument("--web", default=str(REPO / "tracker" / "web" / "dist"), help="built app to serve, if present")
    ap.add_argument("--until-stdin-closes", action="store_true", help="stop when the program that started this server is gone")
    ap.add_argument("--no-save", action="store_true", help="save no games (a second server for tests, beside the real one)")
    args = ap.parse_args(argv)
    global saving
    saving = not args.no_save
    model = Path(args.model).resolve()
    assert model.is_file(), f"{model} is missing; fetch it from the hub (AGENTS.md) or pass --model"
    Handler.advisor = Advisor(str(model.relative_to(REPO)) if model.is_relative_to(REPO) else str(model), args.rollouts)
    for path in base_files(Handler.advisor.rollouts_specs()):
        assert (REPO / path).is_file(), f"{path} is missing; fetch it from the hub (AGENTS.md) or pass --rollouts"
    for path in (*Handler.advisor.advisors(), *Handler.advisor.rollouts_paths()):
        if not (REPO / path).is_file():
            print(f"{path} is missing: the expansion it plays gets no advice until it is fetched from the hub (AGENTS.md)", file=sys.stderr, flush=True)
    web = Path(args.web)
    Handler.web = web if (web / "index.html").is_file() else None
    server = HTTPServer((args.host, args.port), Handler)
    if args.until_stdin_closes:
        threading.Thread(target=exit_with_stdin, daemon=True).start()
    serving = f", app from {Handler.web}" if Handler.web else " (API only; run the app with bun)"
    print(f"tracker API on http://{args.host}:{args.port}{serving}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def exit_with_stdin() -> None:
    """End the process once stdin closes, which the system does for whoever
    held its other end, even if that was killed. At once, mid-search too:
    saved games are written whole or not at all."""
    while sys.stdin.buffer.read(4096):
        pass
    os._exit(0)


# ---- Requests ----------------------------------------------------------------


def catalog() -> dict:
    cards, wonders = py7wonders.catalog()
    leaders, leader_wonders = py7wonders.leader_catalog(expert=True)
    basic = {leader[0] for leader in py7wonders.leader_catalog()[0]}
    boards = [*wonders, *py7wonders.additional_boards()]
    edifices, edifice_wonders = py7wonders.edifice_catalog()
    return {
        "cards": [
            {"id": i, "name": n, "age": a, "colour": c, "effects": [{"kind": k, "n": m, "names": ns} for k, m, ns in e]}
            for i, n, a, c, e in cards
        ],
        "wonders": [{"id": i, "name": n, "side": s} for i, n, s in boards],
        "leaders": [
            {"id": i, "name": n, "cost": c, "expert": i not in basic, "effects": [{"kind": k, "n": m, "names": ns} for k, m, ns in e]}
            for i, n, c, e in leaders
        ],
        "leaderWonders": [{"id": i, "name": n, "side": s} for i, n, s in leader_wonders],
        # What finishing it gives everyone who joined, and what it takes from the rest.
        "edifices": [
            {"id": i, "name": n, "age": a, "cost": c, "effects": [{"kind": k, "n": m, "names": ns} for k, m, ns in e], "penalty": {"kind": kind, "n": m, "colour": colour or None}}
            for i, n, a, c, e, (kind, m, colour) in edifices
        ],
        "edificeWonders": [{"id": i, "name": n, "side": s} for i, n, s in edifice_wonders],
    }


def table_state(body: dict) -> dict:
    """The table after the log, or the first failing step with the table
    just before it, so the app can still show where the game stood."""
    game = body.get("game")
    try:
        state = track(game)
    except BadGame as error:
        reply: dict = {"error": {"step": error.step, "message": error.message}}
        if error.step is not None:
            try:
                before = {**game, "steps": game["steps"][: error.step], "hand": None, "leaderHand": None}
                reply["view"] = view(track(before), game)
            except BadGame:
                pass  # the prefix fails too, e.g. a bad player list: no table to show
        return reply
    return {"view": view(state, game)}


def play_options(body: dict) -> dict:
    game = body.get("game")
    state = track(game)
    seat = checked_int(body.get("seat"), "seat", 0, len(game["players"]) - 1)
    card = body.get("card")
    card = None if card is None else checked_int(card, "card", 0, 10_000)
    try:
        options = py7wonders.play_options(state, seat, card)
    except ValueError as error:
        raise BadGame(None, str(error)) from None
    effects = stage_effects(state, seat)
    return {"options": [{"kind": k, "left": left, "right": right, "free": f, **effects.get(k, {})} for k, left, right, f in options]}


def leader_options(body: dict) -> dict:
    game = body.get("game")
    state = track(game)
    seat = checked_int(body.get("seat"), "seat", 0, len(game["players"]) - 1)
    leader = body.get("leader")
    leader = None if leader is None else checked_int(leader, "leader", 0, 10_000)
    try:
        options = py7wonders.leader_play_options(state, seat, leader)
    except ValueError as error:
        raise BadGame(None, str(error)) from None
    effects = stage_effects(state, seat)
    return {"options": [{"kind": k, "left": left, "right": right, **effects.get(k, {})} for k, left, right in options]}


def stage_effects(state, seat: int) -> dict[str, dict]:
    """What to add to a stage play of ``seat``'s now, by its kind: the
    ``effect`` it is built for, if its next stage offers two."""
    *board, stage = next_stage(state, seat)
    choice = STAGE_CHOICES.get(tuple(board), {}).get(stage)
    if choice is None:
        return {}
    effects = {kind: {"effect": effect} for kind, effect in zip(bga_games.STAGE_KINDS, choice, strict=True)}
    return {**effects, **{bga_games.JOIN_KINDS[kind]: effect for kind, effect in effects.items()}}


def next_stage(state, seat: int) -> tuple[str, str, int]:
    """``seat``'s board, its side, and the index of the stage it builds next."""
    city = py7wonders.table_view(state, seat)["seats"][seat]
    name, side = next((name, side) for index, name, side in all_boards() if index == city["wonder"])
    return name, side, city["stages_built"]


def all_boards() -> list[tuple[int, str, str]]:
    """Every board of every expansion: its id, name and side."""
    return [*py7wonders.catalog()[1], *py7wonders.leader_catalog()[1], *py7wonders.additional_boards(), *py7wonders.edifice_catalog()[1]]


def track(game, before: int | None = None) -> py7wonders.GameState:
    """Replay ``game`` with the engine; ``BadGame`` names the step no game
    fits. With ``before``, the table just before that step, its hidden
    cards guessed from the whole log; the game then carries no hand."""
    if not isinstance(game, dict):
        raise BadGame(None, "the request carries no game")
    players = game.get("players")
    if not isinstance(players, list) or not PLAYERS_MIN <= len(players) <= PLAYERS_MAX:
        raise BadGame(None, f"a table seats {PLAYERS_MIN} to {PLAYERS_MAX} players")
    names = [str(p.get("name") or f"Seat {i + 1}") if isinstance(p, dict) else f"Seat {i + 1}" for i, p in enumerate(players)]
    wonders = [p.get("wonder") if isinstance(p, dict) else None for p in players]
    if not all(isinstance(w, int) and 0 <= w < 256 for w in wonders):
        raise BadGame(None, "every player needs a wonder board")
    viewer = checked_int(game.get("viewer"), "viewer", 0, len(players) - 1)
    raw_steps = game.get("steps")
    if not isinstance(raw_steps, list):
        raise BadGame(None, "steps must be a list")
    steps = [step_tuple(step, index) for index, step in enumerate(raw_steps)]
    hand = game.get("hand")
    leaders = game.get("leaders", False)
    if not isinstance(leaders, bool):
        raise BadGame(None, "leaders must be true or false")
    expert_leaders = game.get("expertLeaders", False)
    if not isinstance(expert_leaders, bool):
        raise BadGame(None, "expertLeaders must be true or false")
    leader_hand = game.get("leaderHand")
    edifices = game.get("edifices")
    if edifices is not None and (not isinstance(edifices, list) or len(edifices) != bga_games.AGES):
        raise BadGame(None, "edifices lists one Edifice per Age")
    # The pile BGA shows while the viewer builds from it; it belongs to the log's end only.
    pile = game.get("pile") if before is None else None
    if before is None and game.get("snapshot") is not None:
        # BGA's log did not add up: the table as its page shows it (``bga_page``).
        try:
            return bga_page.table(wonders, viewer, game["snapshot"], card_list(hand, len(steps)) if hand is not None else None)
        except (KeyError, TypeError, ValueError) as error:
            raise BadGame(None, f"the table as BGA shows it does not fit either: {error}") from None
    try:
        return py7wonders.track(
            wonders,
            viewer,
            steps,
            card_list(hand, len(steps)) if hand is not None else None,
            leaders=leaders,
            leader_hand=leader_list(leader_hand, len(steps)) if leader_hand is not None else None,
            before=before,
            pile=card_list(pile, len(steps)) if pile is not None else None,
            # BGA's order at an age's end; games typed in follow the rules.
            last_card_first=game.get("lastCardFirst") is True,
            expert_leaders=expert_leaders,
            edifices=None if edifices is None else [checked_int(edifice, "edifice", 0, 255) for edifice in edifices],
        )
    except ValueError as error:
        if len(error.args) == 2 and isinstance(error.args[0], int):
            step, message = error.args
            raise BadGame(step, named(message, names)) from None
        raise BadGame(None, named(str(error), names)) from None


def step_tuple(step, index: int) -> tuple:
    """A JSON step as the tuple ``py7wonders.track`` takes."""
    if not isinstance(step, dict):
        raise BadGame(index, "a step must be an object")
    kind = step.get("type")
    if kind == "turn":
        plays = step.get("plays")
        if not isinstance(plays, list):
            raise BadGame(index, "a turn lists its plays")
        hand = step.get("hand")
        return (
            "turn",
            None if hand is None else card_list(hand, index),
            [play_tuple(play, index) for play in plays],
            leader_list(step.get("drawn", []), index),
        )
    if kind == "draft":
        keep = step.get("keep")
        return (
            "draft",
            leader_list(step.get("hand"), index),
            # None: a followed table's log may not tell what you kept.
            None if keep is None else checked_int(keep, "kept leader", 0, 10_000, index),
        )
    if kind == "recruit":
        return (
            "recruit",
            leader_list(step.get("hand"), index),
            leader_plays(step.get("plays"), index),
            leader_list(step.get("drawn", []), index),
        )
    if kind == "leader_power":
        return ("leader_power", leader_plays(step.get("plays"), index))
    if kind == "discard_build":
        return (
            "discard_build",
            checked_int(step.get("seat"), "seat", 0, PLAYERS_MAX - 1, index),
            None if step.get("card") is None else checked_int(step["card"], "card", 0, 10_000, index),
        )
    if kind == "choose":
        picks = step.get("picks")
        if not isinstance(picks, list):
            raise BadGame(index, "a choice lists its picks")
        return ("choose", [pick_tuple(pick, index) for pick in picks])
    raise BadGame(index, f"unknown step type {kind!r}")


def pick_tuple(pick, index: int) -> tuple:
    if not isinstance(pick, dict):
        raise BadGame(index, "a pick must be an object")
    picked = pick.get("picked")
    if not isinstance(picked, list):
        raise BadGame(index, "a pick lists what it picks")
    return (
        checked_int(pick.get("seat"), "seat", 0, PLAYERS_MAX - 1, index),
        str(pick.get("kind")),
        [checked_int(value, "pick", 0, 10_000, index) for value in picked],
    )


def play_tuple(play, index: int) -> tuple:
    if not isinstance(play, dict):
        raise BadGame(index, "a play must be an object")
    card = play.get("card")
    return (
        checked_int(play.get("seat"), "seat", 0, PLAYERS_MAX - 1, index),
        str(play.get("kind")),
        None if card is None else checked_int(card, "card", 0, 10_000, index),
        checked_int(play.get("left", 0), "coins left", 0, 100, index),
        checked_int(play.get("right", 0), "coins right", 0, 100, index),
        bool(play.get("olympia", False)),
    )


def leader_plays(plays, index: int) -> list[tuple]:
    if not isinstance(plays, list):
        raise BadGame(index, "a leader step lists its plays")
    return [leader_play_tuple(play, index) for play in plays]


def leader_play_tuple(play, index: int) -> tuple:
    if not isinstance(play, dict):
        raise BadGame(index, "a play must be an object")
    leader = play.get("leader")
    return (
        checked_int(play.get("seat"), "seat", 0, PLAYERS_MAX - 1, index),
        str(play.get("kind")),
        None if leader is None else checked_int(leader, "leader", 0, 10_000, index),
        checked_int(play.get("left", 0), "coins left", 0, 100, index),
        checked_int(play.get("right", 0), "coins right", 0, 100, index),
    )


def leader_list(leaders, index: int) -> list[int]:
    if not isinstance(leaders, list):
        raise BadGame(index, "leaders come as a list")
    return [checked_int(leader, "leader", 0, 10_000, index) for leader in leaders]


def card_list(cards, index: int) -> list[int]:
    if not isinstance(cards, list):
        raise BadGame(index, "a hand is a list of cards")
    return [checked_int(card, "card", 0, 10_000, index) for card in cards]


def checked_int(value, what: str, low: int, high: int, step: int | None = None) -> int:
    # bool is an int in Python; a JSON true is not a seat.
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise BadGame(step, f"{what} must be a whole number from {low} to {high}")
    return value


def named(message: str, names: list[str]) -> str:
    """The engine's "seat N" as the player's name."""

    def name(match: re.Match) -> str:
        seat = int(match.group(1))
        return names[seat] if seat < len(names) else match.group(0)

    return SEAT_PATTERN.sub(name, message)


def view(state, game: dict) -> dict:
    return py7wonders.table_view(state, game["viewer"])


# ---- Advice ------------------------------------------------------------------


class Advisor:
    """The network's view of the viewer's moves, and a search over them.

    The search plays the network's top moves to the end in the same
    determinized worlds (common random numbers, so deal luck cancels in the
    comparison): the viewer greedy, the other seats played by the rollout
    opponents. It runs in chunks of worlds and reports the running per-move
    win rate, mean points, mean rank score and paired z-score against the
    network's top move after each, so memory stays flat however many worlds
    are asked for and the app can show the search as it goes, or stop it.
    """

    def __init__(self, default: str, rollouts_override: str | None = None):
        self.default = default
        # In place of every player count's SEARCH_SETTINGS rollouts (--rollouts);
        # expansion games keep theirs, since no network reads both tables.
        self.rollouts_override = rollouts_override
        self.loaded: dict[str, torch.nn.Module] = {}  # models load on first use, so the app starts at once

    def model_path(self, body: dict) -> str:
        if body.get("model"):
            return body["model"]
        match table_kind(body["game"]):
            case "Leaders":
                return LEADERS_ADDITIONAL_MODEL if plays_additional(body) else LEADERS_MODEL
            case "Edifice":
                return EDIFICE_MODEL
        return ADDITIONAL_MODEL if plays_additional(body) else self.default

    def advisors(self) -> tuple[str, ...]:
        """The networks that advise, one per kind of game (``model_path``)."""
        return self.default, ADDITIONAL_MODEL, LEADERS_MODEL, LEADERS_ADDITIONAL_MODEL, EDIFICE_MODEL

    def network(self, body: dict):
        return self.load_for(self.model_path(body), body)

    def load_for(self, path: str, body: dict):
        """The network at ``path``, which must read the request's kind of
        table (``TABLE_KINDS``)."""
        model = self.load(path)
        plays, kind = TABLE_KINDS[model.config["obs_size"]], table_kind(body["game"])
        if plays != kind:
            raise BadGame(None, f"{path} plays {plays} games, not {kind} ones")
        return model

    def rollout_opponents(self, body: dict, model) -> tuple[str, Persona]:
        """The spec of who plays the other seats in the rollouts and that
        persona: a listed network (or ``self``, the advising one) at a
        softmax temperature, 0 for greedy, optionally anchored to another
        listed network (``parse_rollouts``). Without one in the request,
        the player count's ``SEARCH_SETTINGS`` pick it."""
        override = self.rollouts_override if table_kind(body["game"]) == BASE else None
        spec = body.get("rollouts") or override or search_settings(body).rollouts
        rollouts = parse_rollouts(spec)
        network = model if rollouts.path == SELF else self.load_for(rollouts.path, body)
        anchor = None
        if rollouts.anchor_path:
            anchor = model if rollouts.anchor_path == SELF else self.load_for(rollouts.anchor_path, body)
        for path, other in ((rollouts.path, network), (rollouts.anchor_path, anchor)):
            if other is None:
                continue
            if action_net.plays_canonical(other) != action_net.plays_canonical(model):
                raise BadGame(None, f"{path} and the advising network describe payments differently")
            if action_net.uses_pass_gain(other) and not action_net.uses_pass_gain(model):
                raise BadGame(None, f"{path} reads pass gain, which the advising network's tables do not carry")
        if anchor is not None:
            # Persona asserts these; a request that breaks them is the app's error.
            if action_net.uses_pass_gain(anchor) != action_net.uses_pass_gain(network):
                raise BadGame(None, f"{rollouts.anchor_path} and {rollouts.path} read the actions differently")
            if anchor.config.get("style"):
                raise BadGame(None, f"{rollouts.anchor_path} reads a style, which an anchor is not given")
        return spec, Persona(network, rollouts.temperature, anchor=anchor, anchor_weight=rollouts.anchor_weight)

    def load(self, path: str):
        if path not in (*self.advisors(), *self.rollouts_paths()) and path not in {m["path"] for m in models(self.default, self.rollouts_specs())["models"]}:
            raise BadGame(None, f"unknown model {path}")
        if path not in self.loaded:
            try:
                model = action_net.load(str(REPO / path))
            except Exception as error:  # a legacy or broken checkpoint: tell the app, keep serving
                raise BadGame(None, f"{path} does not load as an action-scoring network: {error}") from None
            while len(self.loaded) >= MODELS_LOADED_MAX:
                self.loaded.pop(next(iter(self.loaded)))
            self.loaded[path] = model
        return self.loaded[path]

    def rollouts_specs(self) -> dict[int, str]:
        """Who plays the other seats in a base game's rollouts, per player count."""
        return {players: self.rollouts_override or settings.rollouts for players, settings in SEARCH_SETTINGS.items()}

    def rollouts_paths(self) -> list[str]:
        """The files the rollouts of every kind of game play with."""
        own = {players: [table[players].rollouts for table in EXPANSION_SEARCH_SETTINGS] for players in SEARCH_SETTINGS}
        specs = [*self.rollouts_specs().values(), *itertools.chain(*own.values())]
        return list(dict.fromkeys(path for spec in specs for path in rollouts_files(parse_rollouts(spec))))

    def prepare(self, body: dict):
        """The model, the rebuilt table in a one-table VecEnv, and the
        viewer's moves with the network's probabilities and value."""
        game = body.get("game")
        state = track(game)
        viewer = game["viewer"]
        model = self.network(body)
        venv, moves = network_moves(model, state, len(game["players"]), [viewer])
        actions, value = moves[viewer]
        if actions and next_stage(state, viewer) == PAWN_STAGE:
            name_pawn_ages(model, venv, viewer, actions)
        return model, venv if actions else None, actions, value

    def review(self, body: dict) -> dict:
        """How the network rates every other seat's play on a drafting turn
        (log index ``step``, by default the last), replayed from the table
        just before it.

        The others' hands there are the tracker's consistent guess, so the
        rating is approximate. Moves are grouped by card and kind (payments
        merged); a face-down play is rated as the best card it could have
        been. ``rating`` is the play's probability over the best group's, so
        1 means the network's own pick. ``people`` is what the people model,
        the persona who plays the others in the search, expected
        (``expect_play``)."""
        game = body.get("game")
        if not isinstance(game, dict):
            raise BadGame(None, "the request carries no game")
        game = {**game, "hand": None, "leaderHand": None}
        track(game)  # the whole log must fit before any part of it is rated
        steps = game["steps"]
        if body.get("step") is not None:
            index = checked_int(body["step"], "step", 0, len(steps) - 1)
            if steps[index].get("type") != "turn":
                raise BadGame(index, "that step is not a drafting turn")
        else:
            index = next((i for i in range(len(steps) - 1, -1, -1) if steps[i].get("type") == "turn"), None)
        if index is None:
            return {"step": None, "seats": []}
        viewer = game["viewer"]
        others = [p for p in steps[index]["plays"] if p["seat"] != viewer]
        state = track(game, before=index)
        players, seats = len(game["players"]), [p["seat"] for p in others]
        model = self.network(body)
        _, moves = network_moves(model, state, players, seats)
        _, persona = self.rollout_opponents(body, model)
        _, expected = network_moves(persona.model, state, players, seats, persona)
        ratings = []
        for play in others:
            seat = play["seat"]
            if moves[seat][0]:
                ratings.append({**rate_play(play, moves[seat][0]), "people": expect_play(play, expected[seat][0])})
        return {"step": index, "seats": ratings}

    def advise(self, body: dict) -> dict:
        """The network alone: a probability per move and its value."""
        _, _, actions, value = self.prepare(body)
        save_game(body, self.decision(body, actions, value))
        return {"value": value, "actions": actions}

    def decision(self, body: dict, actions: list[dict], value: float | None) -> dict:
        """What the saved game keeps of the advice for this step."""
        return {"model": self.model_path(body), "hand": body["game"].get("hand"), "leaderHand": body["game"].get("leaderHand"), "value": value, "actions": actions}

    def search(self, body: dict):
        """Yield the search's progress: first the moves, then the running
        per-move results after every chunk of worlds. The caller stops it
        by closing the generator.

        ``moves`` (null for all) searches only the network's most likely
        moves; the rest get a null result, so time goes where it matters.
        ``worlds`` and ``moves`` left out of the request are the player
        count's ``SEARCH_SETTINGS``. A search that runs to its end closes
        with a ``payment`` event if its pick has a choice of whom to pay."""
        model, venv, actions, value = self.prepare(body)
        rollouts, opponents = self.rollout_opponents(body, model)
        settings = search_settings(body)
        worlds = checked_int(body.get("worlds", settings.worlds), "worlds", 1, WORLDS_MAX)
        moves_max = body.get("moves", settings.moves)
        if moves_max is not None:
            moves_max = checked_int(moves_max, "moves", 1, MOVES_MAX)
        searched_count = min(moves_max or len(actions), len(actions))
        yield {"type": "start", "value": value, "actions": actions, "worlds": worlds, "moves": searched_count, "rollouts": rollouts}
        if not actions:
            return
        last: list[dict] = []  # the latest progress event, kept however the search ends
        payment = None
        try:
            yield from self.search_worlds(body, model, opponents, venv, actions, worlds, moves_max, last)
            payment = choose_payment(model, opponents, venv, body["game"], actions, search_pick(actions, last[0]["results"]))
            if payment is not None:
                # The saved decision lists the pick as it was advised.
                actions[payment["move"]].update(left=payment["left"], right=payment["right"])
                yield payment
        finally:
            # A stopped search is saved too, with the worlds it reached.
            search = {
                "worlds": last[0]["worlds"] if last else 0,
                "asked": worlds,
                "moves": moves_max,
                "rollouts": rollouts,
                "results": last[0]["results"] if last else None,
                "payment": payment,
            }
            save_game(body, {**self.decision(body, actions, value), "search": search})

    def search_worlds(self, body: dict, model, opponents: Persona, venv, actions: list[dict], worlds: int, moves_max: int | None, last: list[dict]):
        """The search's progress events; ``last`` holds the latest one.
        Moves are compared by ``score``: the rank score plus
        ``POINTS_TIEBREAK`` per point, so when every move wins (or loses)
        every world, points still pick one. Each searched move's ``z`` is
        its paired z-score of that score against the network's top move over
        the shared worlds (0 for the top move): the search arena keeps the
        top move unless another beats it at z > 1; ``spread`` is the score's
        standard error; ``seats`` is every seat's chance of winning after it."""
        viewer, players = body["game"]["viewer"], len(body["game"]["players"])
        count = len(actions)
        # Stable, so ties keep the network's order.
        order = np.argsort([-a["probability"] for a in actions], kind="stable")
        searched = np.sort(order[: moves_max or count])
        searched_count = len(searched)
        top = int(np.searchsorted(searched, order[0]))  # the network's top move among the searched
        chunk = max(1, min(worlds, CHUNK_TABLES // searched_count))
        totals = np.zeros((3, searched_count))  # wins, points, rank score per searched move
        seat_wins = np.zeros((searched_count, players))  # each seat's wins per searched move, ties split
        scores = np.zeros((2, searched_count))  # score, summed and squared, for the standard error
        differences = np.zeros((2, searched_count))  # score minus the top move's, summed and squared
        rng = np.random.default_rng()
        seed = int(rng.integers(2**40))
        done = 0
        while done < worlds:
            size = min(chunk, worlds - done)
            forced = np.repeat(searched, size)
            # World w gets the same seed under every move: common random numbers.
            seeds = np.tile(np.arange(done, done + size), searched_count) + seed
            branch = venv.branch([0] * len(forced), [viewer] * len(forced), seeds.tolist())
            ranks, points = rollout(model, opponents, branch, viewer, forced, count, rng)
            ranks = ranks.reshape(searched_count, size, players)
            seat_wins += [win_shares(of_move) * size for of_move in ranks]
            rank, points = ranks[:, :, viewer], points.reshape(searched_count, size)
            totals += [(rank == 1.0).sum(1), points.sum(1), rank.sum(1)]
            score = rank + POINTS_TIEBREAK * points
            scores += [score.sum(1), (score**2).sum(1)]
            difference = score - score[top]
            differences += [difference.sum(1), (difference**2).sum(1)]
            done += size
            mean = totals / done
            score_mean = scores[0] / done
            spread = np.sqrt(np.maximum(scores[1] / done - score_mean**2, 0) / done)
            z = paired_z(differences, done)
            win = calibrated_win(mean[0], done)
            results: list[dict | None] = [None] * count
            for i, w, wr, p, r, sc, e, zi, seats in zip(searched, win, mean[0], mean[1], mean[2], score_mean, spread, z, seat_wins / done):
                results[i] = {"win": float(w), "win_raw": float(wr), "points": float(p), "rank": float(r), "score": float(sc), "spread": float(e), "z": float(zi), "seats": seat_chances(seats, viewer, float(w))}
            event = {"type": "progress", "worlds": done, "results": results}
            last[:] = [event]
            yield event


    def sides(self, body: dict):
        """Yield the viewer's board's two sides compared, as ``search``
        compares moves: first the sides' wonder ids, then the running
        per-side results after every chunk of worlds. The caller stops it by
        closing the generator.

        Both sides play the same worlds from the very start: every hand,
        the viewer's too, dealt afresh (the side is picked before the first
        hand is seen), and the other seats' sides drawn by ``night_share``
        whatever the log says, as no one knows them yet. The viewer plays
        the network greedy, the other seats the rollout opponents. A side's
        ``z`` is its paired z-score of the score against Day's."""
        game = body.get("game")
        if not isinstance(game, dict):
            raise BadGame(None, "the request carries no game")
        if game.get("steps"):
            raise BadGame(None, "a board's side is picked before the first turn")
        game = {**game, "steps": [], "hand": None, "leaderHand": None, "snapshot": None}
        track(game)  # the seats and boards must make a game
        model = self.network(body)
        rollouts, opponents = self.rollout_opponents(body, model)
        worlds = checked_int(body.get("worlds", SIDES_WORLDS_DEFAULT), "worlds", 1, WORLDS_MAX)
        # A game that names a board its table does not deal failed to replay above.
        name_of = {index: name for index, name, _ in all_boards()}
        wonder_id = {(name, side): index for index, name, side in all_boards()}
        viewer = game["viewer"]
        names = [name_of[player["wonder"]] for player in game["players"]]
        yield {"type": "start", "board": names[viewer], "sides": [wonder_id[(names[viewer], side)] for side in SIDES], "worlds": worlds, "rollouts": rollouts}
        yield from self.sides_worlds(model, opponents, game, names, wonder_id, worlds)

    def sides_worlds(self, model, opponents: Persona, game: dict, names: list[str], wonder_id: dict, worlds: int):
        """The side comparison's progress events (see ``sides``)."""
        viewer, players = game["viewer"], len(names)
        kind = table_kind(game)
        night_shares = np.array([night_share(name, players, kind) for name in names])
        chunk = max(1, min(worlds, CHUNK_TABLES // len(SIDES)))
        totals = np.zeros((3, len(SIDES)))  # wins, points, rank score per side
        scores = np.zeros((2, len(SIDES)))  # score, summed and squared
        differences = np.zeros((2, len(SIDES)))  # score minus Day's, summed and squared
        states: dict[tuple, object] = {}  # a start per side pattern; there are at most 2^players
        rng = np.random.default_rng()
        seed = int(rng.integers(2**40))
        done = 0
        canonical, pass_gain = action_net.plays_canonical(model), action_net.uses_pass_gain(model)
        while done < worlds:
            size = min(chunk, worlds - done)
            night = rng.random((size, players)) < night_shares
            # Rows: every world under Day, then the same worlds under Night.
            night = np.concatenate([night, night])
            night[:, viewer] = np.repeat([False, True], size)
            patterns, table = np.unique(night, axis=0, return_inverse=True)
            venv = py7wonders.VecEnv(len(patterns), players=players, seed=0, canonical_payments=canonical, pass_gain=pass_gain, threads=trainer.observe_threads(), **table_options(kind))
            for index, pattern in enumerate(patterns):
                key = tuple(pattern.tolist())
                if key not in states:
                    wonders = [wonder_id[(name, SIDES[at_night])] for name, at_night in zip(names, key)]
                    states[key] = track({**game, "players": [{"wonder": wonder} for wonder in wonders]})
                venv.load(index, states[key])
            # World w gets the same seed under both sides: common random numbers.
            seeds = np.tile(np.arange(done, done + size), len(SIDES)) + seed
            branch = venv.branch(table.reshape(-1).tolist(), [viewer] * len(seeds), seeds.tolist(), deal=True)
            ranks, points = rollout(model, opponents, branch, viewer, None, 0, rng)
            rank, points = ranks[:, viewer].reshape(len(SIDES), size), points.reshape(len(SIDES), size)
            totals += [(rank == 1.0).sum(1), points.sum(1), rank.sum(1)]
            score = rank + POINTS_TIEBREAK * points
            scores += [score.sum(1), (score**2).sum(1)]
            difference = score - score[0]
            differences += [difference.sum(1), (difference**2).sum(1)]
            done += size
            mean = totals / done
            score_mean = scores[0] / done
            spread = np.sqrt(np.maximum(scores[1] / done - score_mean**2, 0) / done)
            z = paired_z(differences, done)
            results = [
                {"win": float(w), "points": float(p), "rank": float(r), "score": float(sc), "spread": float(e), "z": float(zi)}
                for w, p, r, sc, e, zi in zip(mean[0], mean[1], mean[2], score_mean, spread, z)
            ]
            yield {"type": "progress", "worlds": done, "results": results}

    def odds(self, body: dict):
        """Yield every seat's chance of winning as the network sees it, at
        the start of each drafting turn in the log and at the table now:
        first the positions, then one position's chances at a time.
        ``after`` leaves out the turns before that log index.

        A position's chance is the share of ``worlds`` determinized worlds
        (the viewer's view: the others' hands and later deals resampled)
        that a seat wins with the network greedy in every seat; a tie
        splits the win. All positions share the world seeds, so a jump in
        a line is the play in between, not new deal luck. A finished game
        ends on its real result."""
        game = body.get("game")
        if not isinstance(game, dict):
            raise BadGame(None, "the request carries no game")
        game = {**game, "hand": None, "leaderHand": None}
        state = track(game)  # the whole log must fit before any part of it is played out
        worlds = checked_int(body.get("worlds", ODDS_WORLDS_DEFAULT), "worlds", 1, CHUNK_TABLES)
        model = self.network(body)
        players, viewer, steps = len(game["players"]), game["viewer"], game["steps"]
        table = py7wonders.table_view(state, viewer)
        over = table["next"] == "game_over"
        indices = [i for i, step in enumerate(steps) if step.get("type") == "turn"]
        if table["next"] == "turn":
            indices.append(len(steps))
        after = checked_int(body.get("after", 0), "after", 0, len(steps))
        # Without a log that replays, only the table now can be played out.
        indices = [i for i in indices if i >= (len(steps) if game.get("snapshot") else after)]
        positions = [*indices, len(steps)] if over else indices
        yield {"type": "start", "worlds": worlds, "positions": positions}
        seed = int(np.random.default_rng().integers(2**40))
        canonical = action_net.plays_canonical(model)
        for k, index in enumerate(indices):
            venv = py7wonders.VecEnv(1, players=players, seed=0, canonical_payments=canonical, pass_gain=action_net.uses_pass_gain(model), threads=trainer.observe_threads(), **table_options(table_kind(game)))
            venv.load(0, track(game, before=index) if index < len(steps) else state)
            branch = venv.branch([0] * worlds, [viewer] * worlds, (np.arange(worlds) + seed).tolist())
            yield {"type": "position", "index": k, "win": win_shares(play_out(model, branch)).tolist()}
        if over:
            keys = [(seat["points"]["total"], seat["coins"]) for seat in table["seats"]]
            winners = [key == max(keys) for key in keys]
            yield {"type": "position", "index": len(indices), "win": [w / sum(winners) for w in winners]}


def play_out(model, branch) -> np.ndarray:
    """Play every branch table to the end, the network greedy in every
    seat; each seat's rank score, ``[tables, players]``."""
    tables, players = branch.num_envs, branch.players
    slots = trainer.acting_hand_slots(model)
    rank = np.full((tables, players), np.nan, np.float32)
    for _ in range(trainer.ROLLOUT_STEPS_MAX):
        rows, seat_index = trainer.observe_rows(branch, None, half=False, hand_slots=slots)
        choices = np.full(tables * players, -1, np.int32)
        choices[seat_index] = trainer.greedy_act(model, rows)[0].numpy()
        done, rank_score, _ = trainer.step(branch, choices)
        finished = done & np.isnan(rank[:, 0])
        rank[finished] = rank_score[finished]
        if not np.isnan(rank).any():
            return rank
    raise AssertionError(f"play-outs did not finish in {trainer.ROLLOUT_STEPS_MAX} steps")


def win_shares(rank: np.ndarray) -> np.ndarray:
    """Each seat's share of the wins over ``rank`` (``[tables, players]``
    rank scores): the best rank score wins its table, a tie splits it."""
    best = rank == rank.max(1, keepdims=True)
    return (best / best.sum(1, keepdims=True)).mean(0)


def seat_chances(shares: np.ndarray, viewer: int, viewer_win: float) -> list[float]:
    """Every seat's chance of winning, summing to 1: the viewer's as shown
    for the move (``viewer_win``, calibrated), the rest divided among the
    others by their ``shares`` of the wins (evenly if they won no world)."""
    others = shares.copy()
    others[viewer] = 0.0
    if others.sum() == 0.0:
        others = np.where(np.arange(len(shares)) == viewer, 0.0, 1.0)
    chances = others / others.sum() * (1.0 - viewer_win)
    chances[viewer] = viewer_win
    return chances.tolist()


def night_share(board: str, players: int, kind: str) -> float:
    """The chance a person at a ``players``-seat table of ``kind`` picks
    ``board``'s Night side: the board's and the player count's shares added
    as log-odds around the overall share (``NIGHT_SHARES``)."""
    shares = NIGHT_SHARES[kind]
    logit = lambda share: np.log(share / (1 - share))  # noqa: E731
    odds = logit(shares.boards[board]) + logit(shares.players[players]) - logit(shares.mean)
    return float(1 / (1 + np.exp(-odds)))


MODELS_LOADED_MAX = 3  # a few MB each: the advisor, the rollout opponents and one more stay instant
# Worlds per position for the win chances: one chunk of tables, so a 3-age
# game's 19 positions take a few seconds, and a chance is good to about
# +-3 points (one standard error at 50%).
ODDS_WORLDS_DEFAULT = 256
MODELS_LISTED_MAX = 300
# Tables per search chunk. Measured on 512 worlds, 3 and 7 players: chunks
# of 256 to 4096 tables take the same total time, so the smallest wins: an
# update every 0.1-0.2 s and half the memory of one big branch.
CHUNK_TABLES = 256


def search_settings(body: dict) -> SearchSettings:
    """The search for the request's player count; the game is already
    checked (``track``), so its count is one the table covers."""
    additional = plays_additional(body)
    settings = ADDITIONAL_SEARCH_SETTINGS if additional else SEARCH_SETTINGS
    match table_kind(body["game"]):
        case "Leaders":
            settings = LEADERS_ADDITIONAL_SEARCH_SETTINGS if additional else LEADERS_SEARCH_SETTINGS
        case "Edifice":
            settings = EDIFICE_SEARCH_SETTINGS
    return settings[len(body["game"]["players"])]


def plays_additional(body: dict) -> bool:
    """Whether the viewer of the request's game, already checked, plays one
    of BGA's additional wonders."""
    game = body["game"]
    return game["players"][game["viewer"]]["wonder"] in ADDITIONAL_BOARDS


def table_kind(game: dict) -> str:
    """The kind of table a game, already checked, is played at (``TABLE_KINDS``)."""
    leaders, edifice = game.get("leaders", False), game.get("edifices") is not None
    if leaders and edifice:
        raise BadGame(None, "no network plays Leaders and Edifice together")
    return LEADERS if leaders else EDIFICE if edifice else BASE


def table_options(kind: str) -> dict:
    """``VecEnv``'s options for tables loaded from a game of ``kind``. The
    leaders it names are only dealt from, so they need not be the game's."""
    return {"leaders": "standard" if kind == LEADERS else "off", "edifice": kind == EDIFICE}


def models(default: str, rollouts: dict[int, str]) -> dict:
    """Action-scoring checkpoints the app may pick, as paths relative to
    the repo: the bench networks, then every run's, newest first. Label
    shards, value nets and legacy networks are left out; a checkpoint is
    memory-mapped to read its architecture, so listing stays fast."""
    found = sorted(REPO.glob("bench/*.pt"))
    runs = [p for root in ("checkpoints", "checkpoints_hub") for p in (REPO / root).rglob("*.pt") if not p.name.startswith("labels-")]
    found += sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)
    networks = [p for p in found if is_action_network(p)]
    return {
        "default": default,
        "rollouts": {str(players): spec for players, spec in rollouts.items()},
        "models": [{"path": str(p.relative_to(REPO))} for p in networks[:MODELS_LISTED_MAX]],
    }


class Rollouts(NamedTuple):
    """A parsed rollouts spec: ``PATH@TEMPERATURE[^WEIGHT:ANCHOR]``."""

    path: str  # a listed network, or SELF
    temperature: float
    anchor_weight: float  # 0 without an anchor
    anchor_path: str  # "" without an anchor


def parse_rollouts(spec) -> Rollouts:
    """Parse who plays the other seats in the rollouts; a broken spec is the
    request's error (``BadGame``). The anchor's logits are added at WEIGHT
    to the network's before the temperature, as ``search_arena``'s
    ``^WEIGHT:ANCHOR`` (piKL, ``Persona``)."""
    form = "PATH@TEMPERATURE, optionally ^WEIGHT:ANCHOR"
    if not isinstance(spec, str):
        raise BadGame(None, f"rollouts must be {form}")
    head, caret, anchored = spec.partition("^")
    weight_text, colon, anchor_path = anchored.partition(":")
    path, at, temperature_text = head.rpartition("@")
    try:
        temperature = float(temperature_text)
        anchor_weight = float(weight_text) if caret else 0.0
    except ValueError:
        raise BadGame(None, f"rollouts {spec!r} must be {form}") from None
    if not at or not path:
        raise BadGame(None, f"rollouts {spec!r} must be {form}")
    if not 0 <= temperature <= TEMPERATURE_MAX:
        raise BadGame(None, f"rollouts {spec!r}: the temperature is 0 to {TEMPERATURE_MAX:g}")
    if caret:
        if not colon or not anchor_path:
            raise BadGame(None, f"rollouts {spec!r}: an anchor is ^WEIGHT:PATH")
        if not 0 < anchor_weight <= ANCHOR_WEIGHT_MAX:
            raise BadGame(None, f"rollouts {spec!r}: an anchor's weight is above 0 and at most {ANCHOR_WEIGHT_MAX:g}")
    return Rollouts(path, temperature, anchor_weight, anchor_path)


def rollouts_files(rollouts: Rollouts) -> list[str]:
    """The checkpoint files a rollouts spec plays with, ``self`` left out."""
    return [path for path in (rollouts.path, rollouts.anchor_path) if path and path != SELF]


def base_files(specs: dict[int, str]) -> list[str]:
    """The files a base game's rollouts play with, by ``specs`` per player count."""
    return list(dict.fromkeys(path for spec in specs.values() for path in rollouts_files(parse_rollouts(spec))))


def is_action_network(path: Path) -> bool:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:  # a broken or foreign file is not offered; it never was a network
        return False
    return isinstance(checkpoint, dict) and checkpoint.get("architecture") in action_net.ARCHITECTURES


def calibrated_win(share: np.ndarray, worlds: int) -> np.ndarray:
    """The win chance the app shows for each move's win ``share`` over
    ``worlds`` worlds (``WIN_CALIBRATION``). A share of 0 or 1 is moved half
    a world inward first, so a move that won no world still shows a chance."""
    assert worlds >= 1, "a win share needs a world"
    a, b = WIN_CALIBRATION
    edge = 0.5 / worlds
    clipped = np.clip(share, edge, 1.0 - edge)
    return 1.0 / (1.0 + np.exp(-(a * np.log(clipped / (1.0 - clipped)) + b)))


def paired_z(differences: np.ndarray, worlds: int) -> np.ndarray:
    """Per move: the z-score of its mean paired difference from the top
    move, from the summed differences and squares [2, moves] over
    ``worlds`` shared worlds. The top move against itself scores 0; a
    constant nonzero difference is certain."""
    if worlds < 2:
        return np.zeros(differences.shape[1])
    mean = differences[0] / worlds
    variance = np.maximum(differences[1] / worlds - mean**2, 0) * worlds / (worlds - 1)
    return mean / np.maximum(np.sqrt(variance / worlds), 1e-9)


def search_pick(actions: list[dict], results: list[dict | None]) -> int:
    """The move the clients show as the search's pick: the best score if it
    beats the network's top move at z > ``PICK_Z``, else that top move."""
    top = max(range(len(actions)), key=lambda i: actions[i]["probability"])
    best = max((i for i, result in enumerate(results) if result is not None), key=lambda i: results[i]["score"])
    return best if best == top or results[top] is None or results[best]["z"] > PICK_Z else top


def other_split(state, players: int, viewer: int, move: dict) -> tuple[int, int] | None:
    """The split of ``move``'s trade, as coins (left, right), that costs the
    same and moves the most coins to the other neighbour; None if there is
    no choice."""
    if move["left"] + move["right"] == 0:
        return None
    env = py7wonders.SevenWondersEnv(players=players, seed=0)
    env.reset()
    env.restore(state)
    plans = []
    stage = move["kind"] in STAGE_PLAYS
    kind, item = ("wonder_leader", move["leader"]) if "leader" in move else ("wonder" if stage else move["kind"], move["card"])
    for action in env.legal_actions(viewer):
        if action[0] == kind and action[1] == item and (not stage or people_label.logged_kind(action) == move["kind"]):
            plans.append(action[2] if kind == "build" else action[3])
    listed = next(plan for plan in plans if (plan[3], plan[4], plan[5]) == (move["left"], move["right"], move["free"]))
    # A plan is (.., .., coins in all, coins left, coins right, how it is free).
    equal = {(plan[3], plan[4]) for plan in plans if plan[2] == listed[2] and plan[5] == listed[5]} - {(move["left"], move["right"])}
    return max(equal, key=lambda split: (abs(split[0] - move["left"]), split)) if equal else None


def choose_payment(model, opponents: Persona, venv, game: dict, actions: list[dict], index: int) -> dict | None:
    """Whom move ``index`` should pay when either neighbour costs the same:
    a ``payment`` event with the better split, the other one (``instead``)
    and the score between them, or None when there is no choice."""
    viewer, players, move = game["viewer"], len(game["players"]), actions[index]
    other = other_split(track(game), players, viewer, move)
    if other is None:
        return None
    splits = ((move["left"], move["right"]), other)
    half = CHUNK_TABLES // 2  # both splits of a world play in one batch
    assert PAYMENT_WORLDS % half == 0, "whole batches of worlds"
    seed = int(np.random.default_rng().integers(2**40))
    noise = TwinNoise(half * players)
    totals = np.zeros(2)
    for first in range(0, PAYMENT_WORLDS, half):
        seeds = np.tile(np.arange(first, first + half), 2) + seed
        branch = venv.branch([0] * CHUNK_TABLES, [viewer] * CHUNK_TABLES, seeds.tolist())
        ranks, points = rollout(model, opponents, branch, viewer, np.full(CHUNK_TABLES, index), len(actions), noise, np.repeat(np.array(splits), half, 0))
        totals += (ranks[:, viewer] + POINTS_TIEBREAK * points).reshape(2, half).sum(1)
    score = totals / PAYMENT_WORLDS
    best = int(score[1] > score[0])  # level: as the network lists it
    (left, right), instead = splits[best], splits[1 - best]
    return {"type": "payment", "move": index, "left": left, "right": right, "instead": {"left": instead[0], "right": instead[1]}, "gain": float(score[best] - score[1 - best]), "worlds": PAYMENT_WORLDS}


class TwinNoise:
    """The opponents' sampling noise for a batch whose second half replays
    the first: a seat and its twin draw the same, so the halves differ only
    by what was changed. ``rollout`` sets ``rows``, the batch rows asked for."""

    def __init__(self, half: int):
        self.half = half  # rows (table x players) in each half
        self.rng = np.random.default_rng()
        self.rows = np.zeros(0, int)

    def gumbel(self, size: tuple[int, int]) -> np.ndarray:
        assert size[0] == len(self.rows), "noise is drawn for the rows asked for"
        return self.rng.gumbel(size=(self.half, size[1]))[self.rows % self.half]


def rollout(
    model, opponents: Persona, branch, viewer: int, forced: np.ndarray | None, count: int, rng, paid: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Play each branch table to the end, the viewer's first move forced
    (unless ``forced`` is None) and then the network greedy for the viewer,
    ``opponents`` in the other seats; every seat's rank score
    (``[tables, players]``) and the viewer's points.
    ``count`` is how many moves the viewer has first, checked when forced;
    ``paid`` ``[tables, 2]`` is how that move's coins go left and right."""
    assert paid is None or forced is not None, "a payment belongs to a forced move"
    players = branch.players
    tables = branch.num_envs
    roots = np.arange(tables) * players + viewer
    on_roots = np.zeros(tables * players, bool)
    on_roots[roots] = True
    slots = max(trainer.acting_hand_slots(network) for network in [model, *opponents.networks()])
    rank = np.full((tables, players), np.nan, np.float32)
    points = np.full(tables, np.nan, np.float32)
    for t in range(trainer.ROLLOUT_STEPS_MAX):
        rows, seat_index = trainer.observe_rows(branch, None, half=False, hand_slots=slots)
        choices = np.full(tables * players, -1, np.int32)
        mine = on_roots[seat_index]
        if mine.any():
            choices[seat_index[mine]] = trainer.greedy_act(model, rows.select(torch.from_numpy(np.nonzero(mine)[0])))[0].numpy()
        if not mine.all():
            theirs = np.nonzero(~mine)[0]
            if isinstance(rng, TwinNoise):
                rng.rows = seat_index[theirs]
            choices[seat_index[theirs]] = opponents.act(rows.select(torch.from_numpy(theirs)), rng)
        if t == 0 and forced is not None:
            row_of_seat = np.full(tables * players, -1)
            row_of_seat[seat_index] = np.arange(len(seat_index))
            assert (row_of_seat[roots] >= 0).all(), "the viewer does not act in a world"
            assert (rows.counts.numpy()[row_of_seat[roots]] == count).all(), "a world changed the viewer's moves"
            choices[roots] = forced
        payments = [(int(row), int(left), int(right)) for row, (left, right) in zip(roots, paid)] if t == 0 and paid is not None else None
        done, rank_score, scores = trainer.step(branch, choices, payments)
        finished = done & np.isnan(points)
        rank[finished] = rank_score[finished]
        points[finished] = scores[finished, viewer]
        if not np.isnan(points).any():
            return rank, points
    raise AssertionError(f"rollouts did not finish in {trainer.ROLLOUT_STEPS_MAX} steps")


def network_moves(model, state, players: int, seats: list[int], persona: Persona | None = None):
    """The network's view of ``seats`` at ``state``: a one-table VecEnv
    holding it (None when no seat acts), and per seat its moves, each with
    the network's probability, and the network's value (None when the seat
    has no move). With ``persona``, whose network ``model`` is, the
    probabilities are the ones it draws its moves from."""
    canonical = action_net.plays_canonical(model)
    moves = {seat: (describe_actions(state, players, seat, canonical), None) for seat in seats}
    acting = sorted(seat for seat, (actions, _) in moves.items() if actions)
    if not acting:
        return None, moves
    table = py7wonders.table_view(state, 0)
    venv = py7wonders.VecEnv(
        1,
        players=players,
        seed=0,
        canonical_payments=canonical,
        pass_gain=action_net.uses_pass_gain(model),
        threads=trainer.observe_threads(),
        leaders="standard" if state.leaders else "off",
        edifice=bool(table["edifices"]),
        # GPU rollouts from this table need its boards' content.
        additional_wonders=any(city["wonder"] in ADDITIONAL_BOARDS for city in table["seats"]),
    )
    venv.load(0, state)
    encode = np.zeros(players, bool)
    encode[acting] = True
    rows, seat_index = trainer.observe_rows(venv, encode, half=False, hand_slots=trainer.acting_hand_slots(model))
    assert seat_index.tolist() == acting, "a seat with moves was not observed"
    with torch.no_grad():
        logits, value = trainer.flat_forward(model, rows)
    if persona is not None and persona.temperature > 0:
        logits = torch.as_tensor(persona.logits(rows) / persona.temperature)
    ids = rows.action_ids.numpy()
    for row, seat in enumerate(acting):
        actions = moves[seat][0]
        first, count = int(rows.offsets[row]), int(rows.counts[row])
        assert count == len(actions), "the network sees a different number of moves than the engine lists"
        listed = [network_id(venv, action) for action in actions]
        assert ids[first : first + count].tolist() == listed, "the network's moves are in another order"
        probability = torch.softmax(logits[first : first + count].float(), 0).cpu().numpy()
        for action, p in zip(actions, probability):
            action["probability"] = float(p)
        moves[seat] = (actions, float(value[row]))
    return venv, moves


def network_id(venv, action: dict) -> int:
    """The id a network knows ``action``'s card, leader or pick by. The
    picks that name no card share one."""
    if "leader" in action:
        return venv.first_leader_id + action["leader"]
    if "picked" in action:
        return FIRST_REMOVED_ID + action["picked"][0] if action["kind"] == "card" else PICK_ID
    return action["card"] + 1


FIRST_REMOVED_ID, PICK_ID = (py7wonders.edifice_content()[name] for name in ("first_removed_id", "pick_id"))


def name_pawn_ages(model, venv, viewer: int, actions: list[dict]) -> None:
    """Add to each stage move of ``viewer``'s the Age whose pawn the network
    would take for it (``pawnAge``, 1-3; ``PAWN_STAGE``). The engine asks
    once every seat has played, so each move is played in ``PAWN_WORLDS``
    worlds, the network in the other seats, and its probabilities averaged."""
    stages = [index for index, action in enumerate(actions) if action["kind"] in STAGE_PLAYS]
    if not stages:
        return
    players, tables = venv.players, len(stages) * PAWN_WORLDS
    # The same worlds under every move, so moves differ by what they change.
    branch = venv.branch([0] * tables, [viewer] * tables, np.tile(np.arange(PAWN_WORLDS), len(stages)).tolist())
    roots = np.arange(tables) * players + viewer
    forced = np.repeat(stages, PAWN_WORLDS)
    ages = np.zeros((tables, bga_games.AGES))
    for step in range(PAWN_STEPS_MAX):
        rows, seat_index = trainer.observe_rows(branch, None, half=False, hand_slots=trainer.acting_hand_slots(model))
        with torch.no_grad():
            logits = trainer.flat_forward(model, rows)[0].float().numpy()
        features, offsets, counts = rows.action_features.float().numpy(), rows.offsets.numpy(), rows.counts.numpy()
        choices = np.full(tables * players, -1, np.int32)
        for seat, first, count in zip(seat_index, offsets, counts):
            scores = logits[first : first + count]
            choices[seat] = int(scores.argmax())
            picks = features[first : first + count, PAWN_FEATURES]
            if seat % players == viewer and picks.any() and step > 0:
                chances = np.exp(scores - scores.max())
                ages[seat // players] += chances / chances.sum() @ picks
        if step == 0:
            choices[roots] = forced
        trainer.step(branch, choices)
        if ages.any(1).all():
            break
    else:
        raise AssertionError(f"Ur's pawn was not asked for within {PAWN_STEPS_MAX} steps")
    for index, of_move in zip(stages, ages.reshape(len(stages), PAWN_WORLDS, -1).sum(1)):
        actions[index]["pawnAge"] = int(of_move.argmax()) + 1


PAWN_STEPS_MAX = 4  # the turn, a build from the discard pile, Babylon's last card, then the pawn


def rate_play(play: dict, actions: list[dict]) -> dict:
    """One seat's logged play against the network's moves for it (see
    ``Advisor.review``): its rating, its place among the card-and-kind
    groups, and the network's own pick."""
    groups: dict[tuple[str, int], float] = {}
    for action in actions:
        key = (action["kind"], action["card"])
        groups[key] = groups.get(key, 0.0) + action["probability"]
    ranked = sorted(groups.items(), key=lambda item: -item[1])
    best_key, best_probability = ranked[0]
    if play.get("card") is None:
        # Face down: the best card this seat could have played that way.
        mine = [p for (kind, _), p in groups.items() if kind == play["kind"]]
        probability = max(mine, default=0.0)
    else:
        probability = groups.get((play["kind"], play["card"]))
        assert probability is not None, f"seat {play['seat']}'s logged play is not among its legal moves"
    place = 1 + sum(1 for _, p in ranked if p > probability)
    return {
        "seat": play["seat"],
        "kind": play["kind"],
        "card": play.get("card"),
        "probability": probability,
        "rating": probability / best_probability,
        "place": place,
        "count": len(ranked),
        "best": {"kind": best_key[0], "card": best_key[1]},
    }


def expect_play(play: dict, actions: list[dict]) -> dict:
    """The chance the people model gave one seat's play, and the play it
    thought most likely. Plays are told apart as the table sees them: a
    build by its card, a wonder stage or discard face down (card null)."""
    groups: dict[tuple[str, int | None], float] = {}
    for action in actions:
        key = (action["kind"], action["card"] if action["kind"] == "build" else None)
        groups[key] = groups.get(key, 0.0) + action["probability"]
    played = (play["kind"], play["card"] if play["kind"] == "build" else None)
    assert played in groups, f"seat {play['seat']}'s logged play is not among its legal moves"
    likeliest = max(groups, key=lambda key: groups[key])
    return {"probability": groups[played], "predicted": played == likeliest, "options": len(groups), "likeliest": {"kind": likeliest[0], "card": likeliest[1], "probability": groups[likeliest]}}


LEADER_KINDS = ("keep", "recruit", "entomb", "discard_leader", "wonder_leader")  # the engine's moves with a leader
# The ones the log calls by the same name as a card's.
LEADER_PLAY_KINDS = {"discard_leader": "discard", "wonder_leader": "wonder"}


def describe_actions(state, players: int, viewer: int, canonical: bool) -> list[dict]:
    """The viewer's legal moves in the order the network scores them. A
    move on a leader step has the ``leader`` it plays and no card; its kind
    is the log's ("keep", "recruit", "discard", "wonder" or "entomb"). A
    stage's second effect is a move of its own, "wonder_second"; where a
    stage offers two, ``effect`` says which. Joining the Age's Edifice makes
    another of each. At an Edifice's choice a move has what it ``picked``,
    as the log keeps it, and no card."""
    env = py7wonders.SevenWondersEnv(players=players, seed=0)
    env.reset()
    env.restore(state)
    effects = stage_effects(state, viewer)
    actions = []
    for action in env.legal_actions(viewer, canonical=canonical):
        kind, card = action[0], action[1]
        if kind == "choose":
            actions.append({"kind": action[1], "card": None, "picked": picked(action), "left": 0, "right": 0, "free": "paid"})
            continue
        described = {"kind": kind, "card": card, "left": 0, "right": 0, "free": "paid"}
        if kind in LEADER_KINDS:
            kind = LEADER_PLAY_KINDS.get(kind, kind)
            described.update(kind=kind, card=None, leader=action[1])
        if kind == "build" or kind == "wonder":
            payment = action[2] if kind == "build" else action[3]
            described.update(left=payment[3], right=payment[4], free=payment[5])
        if kind == "wonder":
            described.update(stage=action[2], kind=people_label.logged_kind(action))
            described.update(effects.get(described["kind"], {}))
        actions.append(described)
    return actions


def picked(action: tuple) -> list[int]:
    """What the engine's ``("choose", kind, value)`` picks, as the log keeps
    it: an Age as 1-3, a card, or victory tokens per Age."""
    _, kind, value = action
    if kind == "tokens":
        return list(value)
    return [value + 1 if kind == "age" else value]


# ---- Saved games ---------------------------------------------------------------


def save_game(body: dict, decision: dict | None = None) -> None:
    """Keep the game ``body`` carries in ``GAMES_DIR``, one file per game,
    so later requests about the same game overwrite it.

    The file is ``{game, models, decisions}``: the log, each model the app
    advised with and the step it started at, and per step the viewer
    decided on (by log index) what the network and the search said. A
    ``decision`` merges into that step's entry, so the search's results
    join the advice. A game is known by its boards, the viewer and the
    viewer's first hand, so renaming a seat keeps the file. A log that is
    only the start of the saved one leaves the saved steps alone: a stale
    tab, or undo, must not cut a game short; the next step that differs
    replaces them. A failed write
    is reported and never fails the request: the app works from its own
    copy of the log. Does nothing outside the server (``saving``)."""
    if not saving:
        return
    game = body.get("game")
    digest = game_digest(game)
    if digest is None:
        return
    assert isinstance(game, dict)
    steps = game["steps"]
    try:
        GAMES_DIR.mkdir(parents=True, exist_ok=True)
        found = sorted(GAMES_DIR.glob(f"*-{digest}.json"))
        target = found[0] if found else GAMES_DIR / f"{datetime.date.today().isoformat()}-{digest}.json"
        record = json.loads(target.read_text()) if found else {"models": [], "decisions": {}}
        saved = record.get("game", {}).get("steps")
        kept = saved if isinstance(saved, list) and len(saved) > len(steps) and saved[: len(steps)] == steps else steps
        record["game"] = {**game, "steps": kept, "hand": None, "leaderHand": None}
        if decision is not None:
            step = str(len(steps))
            record["decisions"][step] = {**record["decisions"].get(step, {}), **decision}
            model = decision.get("model")
            if model is not None and (not record["models"] or record["models"][-1]["model"] != model):
                record["models"].append({"step": len(steps), "model": model})
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(record))
        temporary.replace(target)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"could not save the game to {GAMES_DIR}: {error}", file=sys.stderr, flush=True)


def game_digest(game) -> str | None:
    """What a game is known by: its boards, the viewer and the viewer's
    first hand. None before a hand is typed, or for no game at all."""
    if not isinstance(game, dict):
        return None
    steps = game.get("steps")
    if not isinstance(steps, list):
        return None
    # A Leaders game starts with the draft, so its first hand is of leaders.
    first = steps[0].get("hand") if steps and isinstance(steps[0], dict) else game.get("hand") or game.get("leaderHand")
    if not first:
        return None
    players = game.get("players")
    wonders = [p.get("wonder") for p in players] if isinstance(players, list) and all(isinstance(p, dict) for p in players) else None
    identity = json.dumps([wonders, game.get("viewer"), first], sort_keys=True)
    return hashlib.sha1(identity.encode()).hexdigest()[:10]


def saved_games(body: dict) -> dict:
    """The newest ``GAMES_LIST_MAX`` saved games, each replayed for where it
    stands, and ``current``: the id of the game ``body`` carries, if saved."""
    paths = sorted(GAMES_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    digest = game_digest(body.get("game"))
    current = next((p.stem for p in paths if digest is not None and p.stem.endswith(f"-{digest}")), None)
    return {"games": [game_summary(p) for p in paths[:GAMES_LIST_MAX]], "current": current, "more": len(paths) > GAMES_LIST_MAX}


def game_summary(path: Path) -> dict:
    """One row of the games list. A file that does not read or replay is
    still listed, with ``error``, so it can be deleted from the app."""
    entry: dict = {"id": path.stem, "date": path.stem[:10], "players": [], "wonders": [], "viewer": 0, "next": None, "age": 0, "turn": 0, "totals": None, "error": None}
    try:
        game = json.loads(path.read_text())["game"]
        entry["players"] = [str(p["name"]) for p in game["players"]]
        entry["wonders"] = [int(p["wonder"]) for p in game["players"]]
        entry["viewer"] = int(game["viewer"])
        state = track({**game, "hand": None, "leaderHand": None})
    except BadGame as error:
        entry["error"] = error.message
        return entry
    except (OSError, ValueError, KeyError, TypeError) as error:
        entry["error"] = f"the file does not read: {error}"
        return entry
    table = py7wonders.table_view(state, entry["viewer"])
    entry.update(next=table["next"], age=table["age"], turn=table["turn"])
    if table["next"] == "game_over":
        entry["totals"] = [seat["points"]["total"] for seat in table["seats"]]
    return entry


def open_game(body: dict) -> dict:
    path = saved_path(body)
    try:
        return {"game": json.loads(path.read_text())["game"]}
    except (OSError, ValueError, KeyError) as error:
        raise BadGame(None, f"the saved game does not read: {error}") from None


def delete_game(body: dict) -> dict:
    path = saved_path(body)
    try:
        path.unlink()
    except OSError as error:
        raise BadGame(None, f"could not delete the saved game: {error}") from None
    return {"deleted": path.stem}


def saved_path(body: dict) -> Path:
    """The file of the saved game ``body["id"]`` names; ids are file stems,
    checked so a request cannot reach outside ``GAMES_DIR``."""
    game_id = body.get("id")
    if not isinstance(game_id, str) or GAME_ID_PATTERN.fullmatch(game_id) is None:
        raise BadGame(None, "no such saved game")
    path = GAMES_DIR / f"{game_id}.json"
    if not path.is_file():
        raise BadGame(None, f"no saved game {game_id}")
    return path


def follow_table(body: dict) -> dict:
    """A BGA table the viewer plays at, as the app's log (``bga_table``)."""
    try:
        return bga_table.follow(body)
    except bga_table.TableError as error:
        raise BadGame(None, str(error)) from None


# ---- HTTP --------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    advisor: Advisor
    web: Path | None = None
    routes = {
        "/api/state": table_state,
        "/api/options": play_options,
        "/api/leader_options": leader_options,
        "/api/games": saved_games,
        "/api/games/open": open_game,
        "/api/games/delete": delete_game,
        "/api/bga": follow_table,
    }

    def do_GET(self) -> None:
        if self.path == "/api/catalog":
            self.reply(HTTPStatus.OK, catalog())
        elif self.path == "/api/models":
            self.reply(HTTPStatus.OK, models(self.advisor.default, self.advisor.rollouts_specs()))
        elif self.web is not None and not self.path.startswith("/api/"):
            self.serve_file()
        else:
            self.reply(HTTPStatus.NOT_FOUND, {"error": {"step": None, "message": "no such endpoint"}})

    def do_POST(self) -> None:
        routes = {**self.routes, "/api/advice": self.advisor.advise, "/api/review": self.advisor.review}
        handler = routes.get(self.path)
        streams = {"/api/search": self.advisor.search, "/api/odds": self.advisor.odds, "/api/sides": self.advisor.sides}
        if handler is None and self.path not in streams:
            self.reply(HTTPStatus.NOT_FOUND, {"error": {"step": None, "message": "no such endpoint"}})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= BODY_BYTES_MAX:
            self.reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": {"step": None, "message": "the body is empty or too large"}})
            return
        try:
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise BadGame(None, "the body must be a JSON object")
            save_game(body)  # the log; advice and search add their decision
            if handler is None:
                self.stream(streams[self.path](body))
            else:
                self.reply(HTTPStatus.OK, handler(body))
        except json.JSONDecodeError:
            self.reply(HTTPStatus.BAD_REQUEST, {"error": {"step": None, "message": "the body is not JSON"}})
        except BadGame as error:
            self.reply(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": {"step": error.step, "message": error.message}})
        except OSError:
            raise  # the app went away
        except Exception as error:  # noqa: BLE001 - a dropped connection would hide what went wrong
            traceback.print_exc()
            self.reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"step": None, "message": f"the server failed: {error!r}"}})

    def stream(self, events) -> None:
        """Send ``events`` as JSON lines as they come. A bad request fails
        before the first line, as JSON; the app closing the connection
        stops the search after the chunk in progress."""
        first = next(events)  # raises BadGame before anything is sent
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for event in itertools.chain([first], events):
                self.wfile.write(json.dumps(event).encode() + b"\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the app moved on; nobody is waiting for the rest
        finally:
            events.close()

    def serve_file(self) -> None:
        """A file of the built app; unknown paths get index.html (one page)."""
        assert self.web is not None
        relative = self.path.split("?", 1)[0].lstrip("/") or "index.html"
        target = (self.web / relative).resolve()
        if not target.is_relative_to(self.web.resolve()) or not target.is_file():
            target = self.web / "index.html"
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def reply(self, status: HTTPStatus, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:
        pass  # one line per request would drown the console during play


if __name__ == "__main__":
    main()
