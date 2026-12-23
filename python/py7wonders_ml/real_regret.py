"""Does the app's search judge real human moves correctly?

usage: cd python && uv run python -m py7wonders_ml.real_regret export \\
           --snapshot ../data/bga-snapshots/2026-12-18 --dataset base-v2 --split val --out GAMES.json.gz
       cd python && uv run python -m py7wonders_ml.real_regret judge --games GAMES.json.gz --out DIR \\
           [--worlds 64] [--candidates 4] [--games-max N] [--skip N] [--minutes M]
           [--model PATH] [--rollouts SPEC] [--continuation y5|people] [--device cpu|cuda]
           [--pick-candidates 8 --pick-worlds 256 --rollout-device gpu]
       on molab: trainer real-regret --games hf:people/base-v2/base-v2-val-games.json.gz ... (--out is the run folder)

``export`` writes a dataset split's games as ``bga_games.convert`` returns
them: boards, every seat's plays, final scores, skipped seats and ratings,
with no names, player ids or table ids, so a train or validation file can go
to Hugging Face and the search can run on molab. Test is never exported.

``judge`` replays each game. At every human decision it searches, as the app
does (y5 advising, ``--rollouts`` in the other seats, common random numbers
from that seat's view), the network's top moves plus the move the person
made. Per decision it saves each searched move's per-world rank score and
points, which one the person played, the network's value, and the seat's real
final points and rank. Games are numbered, seats are indices. ``--out`` is a folder
with one file per game: a stopped run keeps every finished game, and the hub
mirror stores each once. ``val_rating.stream_decisions`` reads the folder.

``--rollouts`` is a field spec with one persona (``search_arena.load_field``:
``PATH@T`` or ``PATH@T^WEIGHT:ANCHOR``). ``--continuation`` picks who plays
the judged seat after its searched move: y5 greedy, as the app assumes (you
follow the advice from then on), or the rollout persona, as a person would go
on playing. ``--worlds 0`` skips the search and records only the moves.

``--pick-candidates K`` (with ``--rollout-device gpu``) separates the advisor
from the ruler. The app's own search picks first: the network's top K moves
on ``--pick-worlds`` worlds, the network playing on greedily, ``--rollouts``
in the other seats, gated at z > 1 against the top move. The advice of its
top 4 and top K, after 32 to ``--pick-worlds`` worlds, gated at z = 1, 1.5
and 2, is saved per variant (``advice``: name -> index into ``searched``,
e.g. ``top8@256`` or ``top8@256z1.5``). Then a fixed ruler scores the
top move, the person's move and every variant's advice on ``--worlds`` fresh
worlds with ``--continuation``. ``val_rating --advisor NAME`` reads a variant
from all of the ruler's worlds, so every variant is judged by the same ruler.
The ruler scores every one of the pick's top K moves and the person's, and
the record keeps the pick's per-candidate means and covariance after 64, 128
and 256 worlds (``pick``, ``pick_stats``), so any pick rule can be scored
offline on the same ruler. ``--ruler-rollouts SPEC`` adds a second ruler
(``held_rank``, ``held_points``) whose persona shares no weights with the
advisor's rollouts, so a model error the advisor exploits is not graded by
the same model.

A Leaders game (an export of a ``leaders`` dataset) is judged the same way,
its recruitments and leader powers included; the draft is not, since the log
hides it. ``--additional-model`` and ``--additional-rollouts`` name the
advisor of a seat at one of BGA's additional wonders, as the app has one of
its own there; the held-out ruler stays the same. At an Edifice game what players
pick after a stage or at an Age's end (``choose`` steps) is judged too.

Spectator logs show no face-down card (wonder stages, discards, each age's
last card), so the replay guesses those lowest id first and a searched move
may use a card the person never held. ``proven`` marks per searched move
whether its card is one the log shows leaving that hand face up.
"""
import argparse
import gzip
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import py7wonders
import torch

from py7wonders_ml import action_net, bga_games, bga_own, bga_watch, resources, search_arena, split, trainer
from py7wonders_ml.people_label import chosen, played_leader_moves, played_moves
from py7wonders_ml.tracker_api import ADDITIONAL_BOARDS, REPO, network_moves, rollout

LEADER_STEPS = ("recruit", "leader_power")  # the draft's picks stay hidden
JUDGED_STEPS = ("turn", *LEADER_STEPS, "choose")
MOVE_FIELDS = ("kind", "card", "leader", "picked", "stage", "free", "left", "right")


class Advisor(NamedTuple):
    """Who the app has advise a seat: the network, and the persona that
    plays the other seats in its search."""

    model: action_net.ActionScoringNet
    opponents: object


def main(argv: list[str] | None = None) -> None:
    resources.apply_limits()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    exporter = sub.add_parser("export")
    exporter.add_argument("--snapshot", required=True)
    exporter.add_argument("--dataset", required=True, help="a dataset version, NAME or its path from the snapshot folder (../../bga-datasets/NAME/NAME)")
    exporter.add_argument("--split", choices=("train", "val"), required=True)
    exporter.add_argument("--out", required=True)
    judge_ap = sub.add_parser("judge")
    judge_ap.add_argument("--games", required=True, help="an export's file")
    judge_ap.add_argument("--out", required=True)
    judge_ap.add_argument("--worlds", type=int, default=64)
    judge_ap.add_argument("--candidates", type=int, default=4)
    judge_ap.add_argument("--games-max", type=int, default=1_000_000)
    judge_ap.add_argument("--skip", type=int, default=0)
    judge_ap.add_argument("--minutes", type=float, default=0.0, help="stop after the game that passes this (0: no limit)")
    judge_ap.add_argument("--model", default=str(REPO / "checkpoints_hub/y5-heavy-forks/best.pt"))
    judge_ap.add_argument("--rollouts", default=str(REPO / "checkpoints_hub/people-a/best.pt") + "@0.3")
    judge_ap.add_argument("--continuation", choices=["y5", "people"], default="y5")
    judge_ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    judge_ap.add_argument("--pick-candidates", type=int, default=0, help="the app's search picks among this many top moves first (0: the old judge)")
    judge_ap.add_argument("--pick-worlds", type=int, default=256)
    judge_ap.add_argument("--rollout-device", choices=["cpu", "gpu"], default="cpu", help="gpu: play the rollouts on gpu_engine (needed by --pick-candidates)")
    judge_ap.add_argument("--ruler-rollouts", default=None, help="a second ruler's persona (with --pick-candidates), held out from --rollouts")
    judge_ap.add_argument("--additional-model", default=None, help="the network that advises a seat at an additional wonder (with --pick-candidates)")
    judge_ap.add_argument("--additional-rollouts", default=None, help="its search's persona (default: --rollouts)")
    judge_ap.add_argument("--fill-seed", type=int, default=None, help="draw each game's face-down cards uniformly with this seed (default: lowest ids first)")
    args = ap.parse_args(argv)
    if args.command == "export":
        export(args)
    else:
        judge(args)


def export(args) -> None:
    """Write the split's games, anonymous, as gzipped JSON."""
    snapshot = Path(args.snapshot)
    dataset = split.load(snapshot / f"{args.dataset}.json")
    split.assert_converter_matches(dataset)
    own = bga_own.load()
    games = []
    for table in split.tables(dataset, args.split):
        record = bga_watch.read_record(snapshot / "tables" / f"{table}{bga_watch.RECORD_SUFFIX}")
        assert not own.holds(record), "a dataset holds one of the user's own tables"
        game = split.converter(split.variant(record)).convert(record)
        text = json.dumps(game)
        for player in record["table"]["players"]:
            assert f'"{player["name"]}"' not in text, "a converted game names a player"
        games.append(game)
    with gzip.open(args.out, "wt") as f:
        json.dump({"dataset": dataset["name"], "split": args.split, "games": games}, f)
    print(f"real_regret export: {len(games)} {args.split} games of {dataset['name']} to {args.out}", flush=True)


def judge(args) -> None:
    with gzip.open(args.games, "rt") as f:
        exported = json.load(f)
    assert exported["split"] in ("train", "val"), "test games are never judged here"
    assert args.pick_candidates == 0 or args.rollout_device == "gpu", "the wide judge plays GPU rollouts"
    assert args.pick_candidates == 0 or args.pick_candidates >= PICK_TOP_SMALL, "the pick's variants include its top 4"
    assert args.pick_worlds >= PICK_WORLDS[0], "the pick's variants start at 32 worlds"
    assert args.ruler_rollouts is None or args.pick_candidates, "a second ruler belongs to the wide judge"
    if args.rollout_device == "gpu":
        from py7wonders_ml import gpu_rollout

        gpu_rollout.share_device(args.device)
    model = action_net.load(args.model).to(args.device).eval()
    styles = search_arena.rollout_personas(args.rollouts, model, args.device, {})
    assert len(styles) == 1, "real_regret plays the rollouts with one persona"
    opponents = styles[0]
    if args.ruler_rollouts:
        held = search_arena.rollout_personas(args.ruler_rollouts, model, args.device, {})
        assert len(held) == 1, "the held-out ruler plays one persona"
        args.held_ruler = held[0]
    assert args.additional_model is None or args.pick_candidates, "a second advisor belongs to the wide judge"
    advisor = Advisor(model, opponents)
    additional = advisor if args.additional_model is None else load_additional(args)
    rng = np.random.default_rng(0)
    decisions = 0
    start = time.time()
    games = exported["games"][args.skip : args.skip + args.games_max]
    for number, game in enumerate(games, start=args.skip + 1):
        if args.pick_candidates:
            records = judge_game_wide(args, advisor, game, number, rng, additional=additional)
        else:
            records = judge_game(args, model, opponents, game, number, rng)
        write_game(args, exported["split"], number, records)
        decisions += len(records)
        print(f"game {number} ({len(game['wonders'])}p) done: {decisions} decisions, {time.time() - start:.0f} s", flush=True)
        if 0 < args.minutes <= (time.time() - start) / 60:
            print(f"stopping after {args.minutes} minutes", flush=True)
            break


def write_game(args, split: str, number: int, records: list[dict]) -> None:
    """One game's decisions, one dict each, as a file of its own in ``args.out``.

    Never one growing file: ``hub_sync`` uploads a changed file whole and the
    hub keeps every version, which once filled its 100 GB."""
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"game-{number:04d}.tmp"
    with open(partial, "w") as f:
        json.dump({"args": public_args(args), "split": split, "decisions": records}, f)
    os.replace(partial, partial.with_suffix(".json"))


def public_args(args) -> dict:
    return {k: v for k, v in vars(args).items() if k != "held_ruler"}


def load_additional(args) -> Advisor:
    model = action_net.load(args.additional_model).to(args.device).eval()
    (opponents,) = search_arena.rollout_personas(args.additional_rollouts or args.rollouts, model, args.device, {})
    return Advisor(model, opponents)


def game_fill_seed(args, number: int) -> int | None:
    """The tracker's seed for game ``number``'s face-down cards: one per game,
    so all of its positions share one guess, and none without ``--fill-seed``."""
    return None if args.fill_seed is None else args.fill_seed * 1_000_003 + number


def judge_game(args, model, opponents, game: dict, number: int, rng) -> list[dict]:
    """The searched decisions of one game, every seat's."""
    assert "expert" not in game, "the narrow judge knows the base game only"
    canonical = action_net.plays_canonical(model)
    fill_seed = game_fill_seed(args, number)
    bga_games.replay(game, fill_seed=fill_seed)  # raises on a game the engine cannot replay
    players = len(game["wonders"])
    scores = np.array(game["scores"], float)
    ranks = np.array([1.0 + (scores > s).sum() for s in scores])  # 1 = best, ties share
    records = []
    for k, step in enumerate(game["steps"]):
        if step["type"] != "turn":
            continue
        state = bga_games.replay(game, before=k, fill_seed=fill_seed)
        seats = [p["seat"] for p in step["plays"] if p["seat"] not in game["skipped"]]
        venv, moves = network_moves(model, state, players, seats)
        if venv is None:
            continue
        env = py7wonders.SevenWondersEnv(players=players, seed=0)
        env.reset()
        env.restore(state)
        for play in step["plays"]:
            seat = play["seat"]
            if seat not in seats:
                continue
            actions, value = moves[seat]
            count = len(actions)
            if count < 2:
                continue
            legal = env.legal_actions(seat, canonical=canonical)
            assert len(legal) == count, "the engine and the network list different moves"
            played = played_moves(legal, play, canonical)
            if not played:
                continue
            probability = np.array([a["probability"] for a in actions])
            human = max(played, key=lambda i: probability[i])  # the payment variant the network likes best
            order = np.argsort(-probability, kind="stable")
            searched = sorted(set(order[: args.candidates].tolist()) | {human})
            rank, points = search_moves(args, model, opponents, venv, seat, searched, count, rng)
            records.append({
                "game": number, "seat": seat, "turn": k, "players": players, "elo": game["elo"][seat],
                "searched": searched, "human": searched.index(human), "top": searched.index(int(order[0])),
                "played_set": [searched.index(i) for i in played if i in searched],
                "probability": probability[searched].tolist(), "value": value,
                "moves": [{key: actions[i][key] for key in ("kind", "card", "stage", "free", "left", "right") if key in actions[i]} for i in searched],
                "rank": rank.tolist(), "points": points.tolist(),
                "final_points": float(scores[seat]), "final_rel": float(scores[seat] - scores.mean()),
                "final_rank": float(ranks[seat]),
            })
    return records


PICK_TOP_SMALL = 4  # the old judge's breadth, kept as a variant
PICK_WORLDS = (32, 64, 128, 256)  # the pick's variants read its first worlds
# The pick's gates: the app's z = 1 (no suffix), and stricter ones, since
# more candidates give noise more chances to clear a gate (wj: top 4 beat top 8).
PICK_GATES = (1.0, 1.5, 2.0)
PICK_STATS_WORLDS = (64, 128, 256)  # the pick's means and covariance are kept after these many worlds


def judge_game_wide(args, advisor: Advisor, game: dict, number: int, rng, states: dict | None = None, additional: Advisor | None = None) -> list[dict]:
    """``judge_game`` with the advisor apart from the ruler (``--pick-candidates``).
    ``states`` (the synthetic control, ``synthetic_val``) gives the true
    table before each judged step in place of the rebuild. ``additional``
    advises the seats at an additional wonder (default: ``advisor``)."""
    replay = split.replayer(game).replay
    fill_seed = game_fill_seed(args, number)
    replay(game, fill_seed=fill_seed)  # raises on a game the engine cannot replay
    turns = age_turns(game)
    advised: dict[int, tuple[Advisor, set[int]]] = {}  # each advisor once, with its seats
    for seat, wonder in enumerate(game["wonders"]):
        theirs = additional if additional is not None and wonder in ADDITIONAL_BOARDS else advisor
        advised.setdefault(id(theirs), (theirs, set()))[1].add(seat)
    records = []
    for k, step in enumerate(game["steps"]):
        if step["type"] not in JUDGED_STEPS:
            continue
        state = replay(game, before=k, fill_seed=fill_seed) if states is None else states[k]
        for theirs, seats in advised.values():
            plays = [p for p in step["picks" if step["type"] == "choose" else "plays"] if p["seat"] in seats and p["seat"] not in game["skipped"]]
            if plays:
                records.extend(judge_position(args, theirs, game, number, k, plays, state, turns, rng))
    return records


def judge_position(args, advisor: Advisor, game: dict, number: int, k: int, plays: list[dict], state, turns: dict, rng) -> list[dict]:
    """The decisions behind ``plays``, one advisor's seats at step ``k``.
    Every seat's pick plays as one GPU batch, then every seat's scoring."""
    from py7wonders_ml.val_rating import advice_index

    model, opponents = advisor
    canonical = action_net.plays_canonical(model)
    players = len(game["wonders"])
    step = game["steps"][k]["type"]
    scores = np.array(game["scores"], float)
    ranks = np.array([1.0 + (scores > s).sum() for s in scores])  # 1 = best, ties share
    records = []
    venv, moves = network_moves(model, state, players, [p["seat"] for p in plays])
    if venv is None:
        return []
    env = py7wonders.SevenWondersEnv(players=players, seed=0)
    env.reset()
    env.restore(state)
    open_ = []  # (seat, order, human, played, probability, value, actions)
    for play in plays:
        seat = play["seat"]
        actions, value = moves[seat]
        if len(actions) < 2:
            continue
        legal = env.legal_actions(seat, canonical=canonical)
        assert len(legal) == len(actions), "the engine and the network list different moves"
        if step == "choose":
            played = [legal.index(chosen(play))]
        else:
            played = played_leader_moves(legal, play) if step in LEADER_STEPS else played_moves(legal, play, canonical)
        if not played:
            continue
        probability = np.array([a["probability"] for a in actions])
        human = max(played, key=lambda i: probability[i])  # the payment variant the network likes best
        order = np.argsort(-probability, kind="stable")
        open_.append((seat, order, human, played, probability, value, actions))
    if not open_:
        return []
    # The app's pick: its top K, best first, so index 0 is the top move.
    picks = [order[: args.pick_candidates].tolist() for _, order, *_ in open_]
    picked = gpu_worlds(model, opponents, venv, [(o[0], m, len(o[6])) for o, m in zip(open_, picks)], args.pick_worlds, rng, roots_persona=False)
    for (seat, order, human, played, probability, value, actions), pick, (rank, points) in zip(open_, picks, picked):
        proven = proven_cards(game, turns, k, seat) if step == "turn" else Counter()
        hand = env.hand(seat)
        for card, copies in proven.items():
            assert hand.count(card) >= copies, "a card the log shows leaving a hand is in the replayed hand"
        advice = {}
        for top_k in sorted({PICK_TOP_SMALL, args.pick_candidates}):  # a variant's name says its breadth, not this decision's move count
            for worlds in (w for w in PICK_WORLDS if w <= args.pick_worlds):
                for gate in PICK_GATES:
                    choice = advice_index(rank[:top_k, :worlds], points[:top_k, :worlds], 0, gate)
                    advice[f"top{top_k}@{worlds}" + ("" if gate == 1.0 else f"z{gate:g}")] = pick[choice]
        searched = sorted({int(human), *pick})
        records.append({
            "game": number, "seat": seat, "turn": k, "players": players, "elo": game["elo"][seat],
            "searched": searched, "human": searched.index(human), "top": searched.index(int(order[0])),
            "played_set": [searched.index(i) for i in played if i in searched],
            "advice": {name: searched.index(i) for name, i in advice.items()},
            "pick": [searched.index(i) for i in pick], "pick_stats": pick_stats(rank, points),
            "proven": [proven[actions[i].get("card")] > 0 for i in searched],
            "hand_cards": len(hand), "hand_proven": sum(proven.values()),
            "probability": probability[searched].tolist(), "value": value, "step": step,
            "moves": [{key: actions[i][key] for key in MOVE_FIELDS if key in actions[i]} for i in searched],
            "final_points": float(scores[seat]), "final_rel": float(scores[seat] - scores.mean()),
            "final_rank": float(ranks[seat]),
        })
    opened = records[-len(open_):]
    ruled = gpu_worlds(model, opponents, venv, [(o[0], r["searched"], len(o[6])) for o, r in zip(open_, opened)], args.worlds,
                       rng, roots_persona=args.continuation == "people")
    for record, (rank, points) in zip(opened, ruled):
        record["rank"], record["points"] = rank.tolist(), points.tolist()
    if args.ruler_rollouts:
        ruled = gpu_worlds(model, args.held_ruler, venv, [(o[0], r["searched"], len(o[6])) for o, r in zip(open_, opened)],
                           args.worlds, rng, roots_persona=args.continuation == "people")
        for record, (rank, points) in zip(opened, ruled):
            record["held_rank"], record["held_points"] = rank.tolist(), points.tolist()
    return records


def pick_stats(rank: np.ndarray, points: np.ndarray) -> dict[str, dict]:
    """The pick's rank score (points break ties) per candidate after its
    first 64, 128 and 256 worlds: mean [K] and covariance [K, K] over
    worlds, enough for any paired pick rule."""
    score = rank + 1e-4 * points
    out = {}
    for worlds in (w for w in PICK_STATS_WORLDS if w <= score.shape[1]):
        part = score[:, :worlds].astype(np.float64)
        out[str(worlds)] = {"mean": np.round(part.mean(1), 6).tolist(), "cov": np.round(np.cov(part, ddof=1), 7).tolist()}
    return out


def age_turns(game: dict) -> dict[int, tuple[int, int]]:
    """Each turn step's (age 1-3, turn 1-7): six turns an age, and a turn
    only some seats play after the sixth (Babylon's extra turn) is turn 7."""
    players = len(game["wonders"])
    out, age, turn = {}, 1, 0
    for k, step in enumerate(game["steps"]):
        if step["type"] != "turn":
            continue
        if len(step["plays"]) == players:
            turn += 1
            if turn > 6:
                age, turn = age + 1, 1
        else:
            assert turn == 6, "a turn only some seats play follows an age's sixth"
            turn = 7
        out[k] = (age, turn)
    assert age == 3, "a game has three ages"
    return out


def proven_cards(game: dict, turns: dict[int, tuple[int, int]], k: int, seat: int) -> Counter:
    """The cards the log shows in ``seat``'s hand at turn step ``k``: those
    later built face up from that hand, by whichever seat holds it then.
    Hands pass left (to seat + 1) in ages I and III, right in age II; the
    hand's last card goes to Babylon's extra turn or the discard pile."""
    players = len(game["wonders"])
    age, turn = turns[k]
    step_of = {at: index for index, at in turns.items()}
    direction = 1 if age in (1, 3) else -1
    proven = Counter()
    for later in range(turn, 8):
        index = step_of.get((age, later))
        if index is None:
            continue  # no extra turn this age
        holder = (seat + direction * (min(later, 6) - min(turn, 6))) % players
        for play in game["steps"][index]["plays"]:
            if play["seat"] == holder and play["kind"] == "build":
                proven[play["card"]] += 1
    return proven


def gpu_worlds(model, opponents, venv, decisions: list[tuple[int, list[int], int]], worlds: int, rng, roots_persona: bool):
    """Rank score and points [moves, worlds] for each decision (seat, its
    moves, its move count) at ``venv``'s table 0, its moves sharing worlds
    (common random numbers), all decisions played as GPU batches. The other
    seats play ``opponents``; the root plays on as it too with
    ``roots_persona``, else ``model`` greedy (the app's search)."""
    from py7wonders_ml import gpu_rollout

    seat, forced, counts, seeds = [], [], [], []
    for root, moves, count in decisions:
        base = int(rng.integers(2**40))
        for move in moves:
            seat += [root] * worlds
            forced += [move] * worlds
            counts += [count] * worlds
            seeds += range(base, base + worlds)
    seat, forced, counts = np.array(seat), np.array(forced), np.array(counts)
    rank, points = np.empty(len(seat), np.float32), np.empty(len(seat), np.float32)
    batch = trainer.GPU_SEARCH_TABLES_MAX
    for first in range(0, len(seat), batch):
        part = slice(first, min(len(seat), first + batch))
        branches = [
            venv.branch([0] * len(seat[s]), seat[s].tolist(), seeds[s])
            for s in (slice(a, min(part.stop, a + trainer.BRANCH_TABLES_MAX)) for a in range(part.start, part.stop, trainer.BRANCH_TABLES_MAX))
        ]
        continuation = np.zeros((part.stop - part.start, venv.players), np.int64)
        rank[part], points[part] = gpu_rollout.rollout_results(
            model, branches, seat[part], forced[part], counts[part], [opponents], continuation, rng=rng, roots_persona=roots_persona
        )
    out, at = [], 0
    for _, moves, _ in decisions:
        size = len(moves) * worlds
        out.append((rank[at : at + size].reshape(len(moves), worlds), points[at : at + size].reshape(len(moves), worlds)))
        at += size
    return out


def search_moves(args, model, opponents, venv, seat: int, searched: list[int], count: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Rank score and points [moves, worlds] of each searched move, the
    moves sharing worlds."""
    if args.worlds == 0:
        return np.zeros((len(searched), 0)), np.zeros((len(searched), 0))
    forced = np.repeat(searched, args.worlds)
    seed = int(rng.integers(2**40))
    seeds = (np.tile(np.arange(args.worlds), len(searched)) + seed).tolist()
    branch = venv.branch([0] * len(forced), [seat] * len(forced), seeds)
    if args.continuation == "y5":
        ranks, points = rollout(model, opponents, branch, seat, forced, count, rng)
        rank = ranks[:, seat]
    else:
        rank, points = rollout_people(opponents, branch, seat, forced, count, rng)
    return rank.reshape(len(searched), args.worlds), points.reshape(len(searched), args.worlds)


def rollout_people(opponents, branch, viewer, forced, count, rng):
    """tracker_api.rollout with every seat, the viewer's later moves too,
    played by ``opponents``; only the viewer's first move is forced."""
    players, tables = branch.players, branch.num_envs
    roots = np.arange(tables) * players + viewer
    slots = max(trainer.acting_hand_slots(network) for network in opponents.networks())
    rank = np.full(tables, np.nan, np.float32)
    points = np.full(tables, np.nan, np.float32)
    for t in range(trainer.ROLLOUT_STEPS_MAX):
        rows, seat_index = trainer.observe_rows(branch, None, half=False, hand_slots=slots)
        choices = np.full(tables * players, -1, np.int32)
        choices[seat_index] = opponents.act(rows, rng)
        if t == 0:
            row_of_seat = np.full(tables * players, -1)
            row_of_seat[seat_index] = np.arange(len(seat_index))
            assert (row_of_seat[roots] >= 0).all(), "the viewer does not act in a world"
            assert (rows.counts.numpy()[row_of_seat[roots]] == count).all(), "a world changed the viewer's moves"
            choices[roots] = forced
        done, rank_score, scores = trainer.step(branch, choices)
        finished = done & np.isnan(rank)
        rank[finished] = rank_score[finished, viewer]
        points[finished] = scores[finished, viewer]
        if not np.isnan(rank).any():
            return rank, points
    raise AssertionError(f"rollouts did not finish in {trainer.ROLLOUT_STEPS_MAX} steps")


if __name__ == "__main__":
    main()
