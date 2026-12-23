"""Can the val judge see past the spectator's missing cards? A synthetic control.

usage: cd python && uv run python -m py7wonders_ml.synthetic_val --out OUT.json \\
           --people SPEC --variant true|lowest|seeded [--games 125] [--skip 0] [--seed 0] \\
           [the wide judge's options: --model --rollouts --ruler-rollouts --worlds --pick-candidates ...]
       on molab: trainer synthetic-val ... (--out is the run folder)

BGA spectator logs hide every face-down card, so ``real_regret`` judges a
rebuilt table whose hidden cards are guesses (``bga_games.replay``). Here a
people model plays every seat, sampling its moves, so the real hands are
known. Each game is written as ``real_regret export`` writes a val game,
face-down cards unseen, with the true table kept before every turn. The
wide judge then scores the same decisions on one of three tables:
``true`` (the real one), ``lowest`` (the tracker's old guess) or ``seeded``
(a uniform guess, ``--fill-seed``). The games and the judge's random numbers
depend only on ``--seed`` and the game's number, so the three variants run
as separate jobs and pair game by game. ``val_rating`` reads the output with
``--games`` set to the companion ``games.json.gz`` this writes (every seat
rated 1500).

``--people pikl@LAMBDA:SPEC`` seats ``search_arena``'s planner instead, with
its defaults: the field that matches real tables. Its direct results against
the app are ``search_arena``'s, so the pair checks ``val_rating`` against a
known answer. The games file keeps each seat's move odds (``odds``, by step
and seat): the policy whose average move a played one is measured from.

``--people A|B|C --elo a,b,c`` seats a mixed table, as real ones are: each
seat draws one of the players and carries its rating.

``--leaders`` plays Leaders tables, the Expert deck in half of them, at the
player counts of leaders-all-v1's val split. Their logs hide what BGA's do:
the draft, and a leader sold or built under a stage. ``--edifice`` plays
Edifice tables at the player counts of edifice-v1's val split.

The rebuild is unbiased for the val number when ``lowest`` or ``seeded``
reads what ``true`` reads; Astra's 40-game control (review #4) found
``lowest`` adds 3.2 points of regret per seat that is not there.
"""

import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import py7wonders

from py7wonders_ml import action_net, bga_games, personas, real_regret, resources, search_arena, split, trainer
from py7wonders_ml.tracker_api import network_moves

# The val split's player counts (base-v2 val, 1000 tables), so the control
# weighs counts as the val number does.
PLAYER_COUNTS = {3: 169, 4: 588, 5: 178, 6: 35, 7: 30}
LEADERS_PLAYER_COUNTS = {3: 71, 4: 169, 5: 142, 6: 10, 7: 28}  # leaders-all-v1 val, 420 tables
EDIFICE_PLAYER_COUNTS = {3: 11, 4: 403, 5: 4, 6: 2}  # edifice-v1 val, 420 tables
# A game has 3 ages of at most 7 turns plus discard builds (with Leaders a
# draft, three recruitments and powers, with Edifice pawns and penalties); a
# loop past this is a broken engine, not a long game.
STEPS_MAX = 60
SEEN_LEADERS = ("recruit", "entomb")  # the log names no other leader played
ELO = 1500
VARIANTS = ("true", "lowest", "seeded")


def main(argv: list[str] | None = None) -> None:
    resources.apply_limits()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--people", required=True, help="who plays every seat: a network, sampled at T = 1, or pikl@LAMBDA:SPEC; A|B|... draws one per seat")
    ap.add_argument("--elo", help=f"the players' ratings, one per --people entry (default {ELO})")
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--games", type=int, default=125)
    ap.add_argument("--skip", type=int, default=0, help="start at this game number, so parts of one seed tile")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--leaders", action="store_true", help="play the Leaders expansion")
    ap.add_argument("--edifice", action="store_true", help="play the Edifice expansion")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after the game that passes this (0: no limit)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--ruler-rollouts", default=None)
    ap.add_argument("--worlds", type=int, default=64)
    ap.add_argument("--pick-candidates", type=int, default=8)
    ap.add_argument("--pick-worlds", type=int, default=256)
    ap.add_argument("--continuation", choices=["y5", "people"], default="people")
    ap.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    assert args.games > 0, "judge at least one game"
    assert not (args.leaders and args.edifice), "the GPU engine does not play Leaders and Edifice together"
    args.rollout_device = "gpu"
    args.fill_seed = args.seed + 1 if args.variant == "seeded" else None

    from py7wonders_ml import gpu_rollout

    gpu_rollout.share_device(args.device)
    model = action_net.load(args.model).to(args.device).eval()
    people = seated_players(args)
    (opponents,) = search_arena.rollout_personas(args.rollouts, model, args.device, {})
    if args.ruler_rollouts:
        (args.held_ruler,) = search_arena.rollout_personas(args.ruler_rollouts, model, args.device, {})
    judge(args, model, people, opponents)


def judge(args, model, people, opponents) -> None:
    advisor = real_regret.Advisor(model, opponents)
    out = Path(args.out)
    games, records = [], []
    start = time.time()
    for number in range(args.skip + 1, args.skip + args.games + 1):
        game_rng = np.random.default_rng([args.seed, number])
        try:
            game, states = play_game(people, game_rng, number, args.leaders, args.edifice)
        except (ValueError, bga_games.Skip) as error:
            # The spectator's log does not rebuild (the tracker misplaced a face-down card); val leaves such games out too.
            print(f"game {number} left out: {error}", flush=True)
            games.append(None)
            continue
        games.append(game)
        # The judge's random numbers depend on the game alone, so the variants pair.
        judge_rng = np.random.default_rng([args.seed, number, 1])
        true_states = states if args.variant == "true" else None
        records.extend(real_regret.judge_game_wide(args, advisor, game, number, judge_rng, states=true_states))
        print(f"game {number} ({len(game['wonders'])}p) done: {len(records)} decisions, {time.time() - start:.0f} s", flush=True)
        write_atomic(out, {"args": public_args(args), "split": "synthetic", "decisions": records})
        write_games(out.with_name(out.stem + "-games.json.gz"), games, args.skip)
        if 0 < args.minutes <= (time.time() - start) / 60:
            print(f"stopping after {args.minutes} minutes", flush=True)
            break


class Mixed:
    """Several players and their ratings; each seat of a game draws one."""

    def __init__(self, players: list, elo: list[int]):
        assert len(players) == len(elo), "one rating per player"
        self.players = players
        self.elo = elo


def seated_players(args):
    """``--people``: a network, ``Planning``, or ``Mixed`` for several."""
    specs = args.people.split("|")
    players = [Planning(args, spec) if spec.startswith(search_arena.PIKL) else personas.network(spec, args.device, {}).eval() for spec in specs]
    if len(players) == 1:
        assert args.elo is None, "--elo rates a mix's players"
        return players[0]
    assert args.elo is not None, "a mixed table needs --elo"
    return Mixed(players, [int(rating) for rating in args.elo.split(",")])


class Planning:
    """``pikl@LAMBDA:SPEC`` in every seat, as ``search_arena`` seats it: the
    same parser, so the same candidates, worlds and playouts by default."""

    def __init__(self, args, spec: str):
        self.options = search_arena.parse_args(["--model", args.model, "--opponent", spec, "--device", args.device, "--rollout-device", "gpu"])
        (self.planner,) = search_arena.load_field(spec, args.device).styles
        self.network = self.planner.persona.model
        networks = self.planner.networks()
        assert len({action_net.uses_pass_gain(network) for network in networks}) == 1, "the planner's networks read different features"
        self.hand_slots = max(trainer.acting_hand_slots(network) for network in networks)

    def draw(self, venv, rng, seats: np.ndarray | None = None) -> dict[int, tuple[int, np.ndarray]]:
        """Per acting seat of ``venv``'s one table (of ``seats``, a mask, if
        given): the move drawn and the odds it was drawn from, over the
        seat's legal moves."""
        rows, seat_index = trainer.observe_rows(venv, seats, half=False, hand_slots=self.hand_slots)
        options = self.options
        planned = search_arena.planned(options, self.planner, venv, rows, seat_index, options.pikl_candidates, options.pikl_worlds, rng)
        odds = [np.ones(1)] * len(rows)  # a seat with one move plays it
        value = search_arena.candidate_means(planned.per_world, planned.valid)
        score = np.where(planned.valid, planned.prior + value / self.planner.kl, -np.inf)
        weight = np.exp(score - score.max(1, keepdims=True))
        for i, row in enumerate(planned.open_rows):
            odds[row] = np.zeros(int(rows.counts[row]))
            odds[row][planned.candidates[i][planned.valid[i]]] = (weight[i] / weight[i].sum())[planned.valid[i]]
        return {int(seat): (int(planned.choice[row]), odds[row]) for row, seat in enumerate(seat_index)}


def play_game(people, rng, number: int, leaders: bool = False, edifice: bool = False) -> tuple[dict, dict]:
    """One game with ``people`` (a network, or ``Planning``) drawing every
    seat's move: the val export's dict (face-down cards unseen), with the
    odds the moves were drawn from, and the true table before each judged
    step, by step index."""
    mixed = people if isinstance(people, Mixed) else Mixed([people], [ELO])
    player_counts = LEADERS_PLAYER_COUNTS if leaders else EDIFICE_PLAYER_COUNTS if edifice else PLAYER_COUNTS
    counts = np.array(list(player_counts.values()), float)
    players = int(rng.choice(list(player_counts), p=counts / counts.sum()))
    # A single player draws no seating, so its games stay as they were.
    seating = rng.integers(len(mixed.players), size=players) if len(mixed.players) > 1 else np.zeros(players, int)
    networks = [player.network if isinstance(player, Planning) else player for player in mixed.players]
    canonical = action_net.plays_canonical(networks[0])
    assert all(action_net.plays_canonical(network) == canonical for network in networks), "the players list different payments"
    # The base game draws nothing more, so its games stay as they were.
    expert = leaders and bool(rng.integers(2))
    env = py7wonders.SevenWondersEnv(players=players, seed=int(rng.integers(2**31)), wonder_sides="random", leaders=leaders, expert_leaders=expert, edifice=edifice)
    env.reset()
    wonders = [int(env.observation(seat)["self"]["wonder"]) for seat in range(players)]
    steps, states, odds = [], {}, {}
    for _ in range(STEPS_MAX):
        if env.is_done():
            break
        state = env.snapshot()
        moves, drawn = {}, {}
        for index, player in enumerate(mixed.players):
            mine = np.nonzero(seating == index)[0].tolist()
            venv, theirs = network_moves(networks[index], state, players, mine)
            moves.update(theirs)
            if isinstance(player, Planning) and venv is not None:
                acting = np.array([bool(moves[seat][0]) if seat in mine else False for seat in range(players)])
                drawn.update(player.draw(venv, rng, acting))
        joint, plays, step_odds = [None] * players, [], {}
        for seat in range(players):
            actions = moves[seat][0]
            if not actions:
                continue
            legal = env.legal_actions(seat, canonical=canonical)
            assert len(legal) == len(actions), "the engine and the people model list different moves"
            if seat in drawn:
                chosen, probability = drawn[seat]
            else:
                probability = np.array([a["probability"] for a in actions])
                probability = probability / probability.sum()
                chosen = int(rng.choice(len(actions), p=probability))
            assert len(probability) == len(actions), "one probability per move"
            step_odds[seat] = [round(float(p), 6) for p in probability]
            joint[seat] = legal[chosen]
            plays.append(logged_play(seat, actions[chosen]))
        assert plays, "a game that is not over has a seat to act"
        if "picked" in plays[0]:
            states[len(steps)] = state
            odds[len(steps)] = step_odds
            steps.append({"type": "choose", "picks": plays})
        elif plays[0]["kind"] == "keep":
            steps.append({"type": "draft"})
        elif "leader" in plays[0]:
            # Every seat recruits; Roma's and Abu Simbel's powers are theirs alone.
            states[len(steps)] = state
            odds[len(steps)] = step_odds
            steps.append({"type": "recruit" if len(plays) == players else "leader_power", "plays": plays})
        elif is_discard_build(plays):
            steps.append({"type": "discard_build", "seat": plays[0]["seat"], "card": plays[0]["card"]})
        else:
            states[len(steps)] = state
            odds[len(steps)] = step_odds
            steps.append({"type": "turn", "plays": plays})
        env.step(joint)
    assert env.is_done(), f"game {number} ran past {STEPS_MAX} steps"
    scores = [int(score) for score in env.result()["scores"]]
    game = {"wonders": wonders, "steps": steps, "scores": scores, "skipped": [], "elo": [mixed.elo[index] for index in seating], "odds": odds}
    if leaders:
        game["expert"] = expert
    if edifice:
        game["edifices"] = [index for index, _, _ in py7wonders.table_view(env.snapshot(), 0)["edifices"]]
    split.replayer(game).replay(game)  # the spectator's log must rebuild to the real scores
    return game, states


def logged_play(seat: int, action: dict) -> dict:
    """What a spectator sees of ``action``: its kind and coins, and the card
    only when it is built face up. ``free`` keeps the discard-build mark for
    ``is_discard_build`` and is dropped from the log. A leader's play names
    the leader where BGA does, and an Edifice's pick is seen by all."""
    if "picked" in action:
        return {"seat": seat, "kind": action["kind"], "picked": action["picked"]}
    if "leader" in action:
        seen = action["kind"] in SEEN_LEADERS
        return {"seat": seat, "kind": action["kind"], "leader": action["leader"] if seen else None, "left": action["left"], "right": action["right"]}
    face_up = action["kind"] == "build"
    return {
        "seat": seat, "kind": action["kind"], "card": action["card"] if face_up else None,
        "left": action["left"], "right": action["right"], "olympia": face_up and action["free"] == "wonder",
        "free": action["free"],
    }


def is_discard_build(plays: list[dict]) -> bool:
    """Halikarnassos' build from the pile: one seat, free by discard."""
    discard = [p["free"] == "discard" for p in plays]
    assert not any(discard) or len(plays) == 1, "a discard build is played alone"
    return any(discard)


def write_atomic(path: Path, body: dict) -> None:
    partial = path.with_suffix(".tmp")
    with open(partial, "w") as f:
        json.dump(body, f)
    os.replace(partial, path)


def write_games(path: Path, games: list[dict], skip: int) -> None:
    """The games as ``real_regret export`` writes them, padded so that game
    number n (1-based, as the judge numbers it) sits at index n - 1."""
    clean = [g and {**g, "steps": [strip_free(s) for s in g["steps"]]} for g in games]
    padded = [None] * skip + clean
    partial = path.with_suffix(".tmp")
    with gzip.open(partial, "wt") as f:
        json.dump({"dataset": "synthetic", "split": "synthetic", "games": padded}, f)
    os.replace(partial, path)


def strip_free(step: dict) -> dict:
    if "plays" not in step:
        return step
    return {**step, "plays": [{k: v for k, v in p.items() if k != "free"} for p in step["plays"]]}


def public_args(args) -> dict:
    return {k: v for k, v in vars(args).items() if k != "held_ruler"}


if __name__ == "__main__":
    main()
