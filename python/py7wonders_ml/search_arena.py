"""Decision-time search in a table arena: does a network play better when it
searches each decision with rollouts it plays itself?

    cd python && uv run python -m py7wonders_ml.search_arena \\
        --model ../checkpoints_hub/frozen/r2d-canonical.pt \\
        --opponent ../checkpoints_hub/frozen/r2d-final.pt --players 3 --tables 120

One seat per table, rotating with the table, is the searching agent; the
other seats play ``--opponent``: a network, a built-in bot ("greedy",
"heuristic", "tuned", "random"), or ``mix:A|B|...``, which seats
the k-th player after the searcher with the (k-1)-th entry, cycling, as the
strength arena's mixed tables do. A network plays greedily; ``PATH@1``
samples its softmax at temperature 1 (varied, a stand-in for people) and
``PATH+red`` builds every red card it can (a denial bot; colours stack,
``PATH+brown+grey``). Search is the trainer's ``exit``
search: the top ``--candidates`` policy moves, each played to the end in
``--worlds`` determinized worlds, or with ``--mcts SIMS`` its IS-MCTS.
``--candidates 1`` turns search off and gives the baseline on the same
deals, so compare the runs pairwise.

The deals are held out from training but are not the strength arena's, so
the numbers are comparable to each other, not to the leaderboard.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import cProfile  # noqa: E402
import pstats  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net  # noqa: E402
from .trainer import (  # noqa: E402
    BRANCH_TABLES_MAX,
    acting_hand_slots,
    add_rollout_args,
    mcts_search,
    observe_threads,
    observe_rows,
    policy_act,
    root_heads,
    sample_moves,
    search,
    step,
)

DEAL_BASE = 950_000_000  # above the trainer's seeds and away from the arena's
ROUND_TABLES_MAX = 1024  # VecEnv's limit on tables
BUILTINS = ("greedy", "heuristic", "tuned")  # deterministic, so VecEnv.agent_choices plays them
RANDOM = "random"  # uniform over the legal moves, drawn here
BOTS = BUILTINS + (RANDOM,)
MIX = "mix:"
# Columns of VecEnv.finished_breakdowns; guild points count as commercial.
BREAKDOWN = ("civilian", "military", "treasury", "science", "commercial", "wonder", "total")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = action_net.load(args.model).to(args.device)
    field = load_field(args.opponent, args.device)
    # Rollouts play on the branches the searcher's own observation encodes.
    rollout_model = action_net.load(args.rollout_model).to(args.device) if args.rollout_model else model
    assert action_net.plays_canonical(rollout_model) == action_net.plays_canonical(model), "--rollout-model must match --model's payments"
    assert not action_net.uses_pass_gain(rollout_model) or action_net.uses_pass_gain(model), "--rollout-model reads pass gain --model does not"
    assert not (args.mcts and args.rollout_model), "--rollout-model applies to candidate rollouts, not IS-MCTS"
    # Who the rollouts play in the other seats: the rollout network itself
    # unless a stand-in is named; a clairvoyant search plays the real opponent.
    if args.clairvoyant:
        assert len(field.styles) == 1 and isinstance(field.styles[0], Network), "a clairvoyant search models one opponent network"
        assert field.styles[0].temperature == 0 and not field.styles[0].hoards, "a clairvoyant search models a greedy network"
    modelled = field.styles[0].model if args.clairvoyant else None
    if args.rollout_opponent:
        modelled = action_net.load(args.rollout_opponent).to(args.device)
        assert action_net.plays_canonical(modelled) == action_net.plays_canonical(model), "--rollout-opponent must match --model's payments"
        assert not action_net.uses_pass_gain(modelled) or action_net.uses_pass_gain(model), "--rollout-opponent reads pass gain --model does not"
    for players in args.players:
        start = time.perf_counter()
        profiler = cProfile.Profile() if args.profile else None
        if profiler:
            profiler.enable()
        rank, points, others, breakdown = play(args, model, rollout_model, field, modelled, players, rng)
        if profiler:
            profiler.disable()
            pstats.Stats(profiler).sort_stats("tottime").print_stats(25)
        n = len(rank)
        half_width = 196 * rank.std(ddof=1) / np.sqrt(n)
        print(
            f"{players}p  tables={n}  strength={100 * rank.mean():.1f} ± {half_width:.1f}"
            f"  win={100 * (rank == 1.0).mean():.1f}%  points={points.mean():.1f}"
            f"  opponents={others.mean():.1f}  ({time.perf_counter() - start:.0f} s)",
            flush=True,
        )
        print("    points by category: " + "  ".join(f"{name} {breakdown[:, i].mean():.1f}" for i, name in enumerate(BREAKDOWN[:-1])), flush=True)
        if args.out:
            np.savez(f"{args.out}-{players}p.npz", rank=rank, points=points, others=others, breakdown=breakdown)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.search_arena")
    ap.add_argument("--model", required=True, help="the searching network")
    ap.add_argument("--opponent", required=True, help=f"every other seat: a network PATH[@TEMPERATURE][+COLOUR...], one of {', '.join(BOTS)}, or {MIX}A|B|... per seat")
    ap.add_argument("--wonder-sides", choices=("day", "night", "random"), default="day", help="boards dealt; random flips a coin per board")
    ap.add_argument(
        "--rollout-model",
        help="network that plays (and with --rollout-depth, values) the rollouts; --model still picks the candidates",
    )
    ap.add_argument("--players", default="3,7", help="comma-separated player counts")
    ap.add_argument("--tables", type=int, default=120, help="games per player count")
    ap.add_argument("--candidates", type=int, default=4, help="1: no search (baseline)")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument(
        "--clairvoyant",
        action="store_true",
        help="a ceiling, not a player: search sees every hand, every later deal and the opponents' network (pass --worlds 1)",
    )
    # Naming --opponent's own file here exploits the benchmark opponent: a
    # diagnostic of how much predicting the opponents limits search, never
    # a strength result. Any other network is an honest stand-in.
    ap.add_argument(
        "--rollout-opponent",
        help="network that plays the other seats in the rollouts (default: the rollout network); hands and deals stay sampled",
    )
    add_rollout_args(ap)
    ap.add_argument("--seed", type=int, default=0, help="search randomness; deals are fixed")
    ap.add_argument("--out", help="save per-table results to OUT-<players>p.npz for paired comparison")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--profile", action="store_true", help="print where each player count's time went (cProfile, by own time)")
    args = ap.parse_args(argv)
    args.players = [int(p) for p in args.players.split(",")]
    assert args.candidates * args.worlds <= BRANCH_TABLES_MAX, "one decision forks too many worlds"
    if args.clairvoyant:
        # Every world is the real game and all play is greedy, so a second world repeats the first.
        assert args.worlds == 1, "a clairvoyant search needs one world per candidate"
        assert args.search_worlds_max == 0, "a clairvoyant search has nothing left to resolve"
        assert not args.mcts, "a clairvoyant search plays candidate rollouts"
    assert not (args.rollout_opponent and args.mcts), "--rollout-opponent plays candidate rollouts"
    assert not (args.rollout_opponent and args.clairvoyant), "a clairvoyant search plays the real opponent"
    return args


class Network:
    """A network opponent: greedy, or with ``temperature`` sampling its
    softmax (varied and mistake-prone, a stand-in for people). With
    ``hoards`` it builds every card of those colours it legally can: its
    builds of them get ``HOARD_BONUS`` on their logits (a denial bot)."""

    def __init__(self, model, temperature: float, hoards: tuple[int, ...]):
        assert temperature >= 0, "a temperature is not negative"
        self.model = model
        self.temperature = temperature
        self.hoards = hoards


# Schema v3's colour one-hot (schema_v3.rs COLORS) follows the 4-way action kind, build first.
ACTION_COLOURS = ("brown", "grey", "blue", "yellow", "red", "green", "purple", "black")
ACTION_COLOUR_FIRST = 4
HOARD_BONUS = 20.0  # past any logit gap: +3 barely changed the champion's play


class Field:
    """``--opponent`` parsed: the distinct opponents (``styles``: a
    ``Network``, or a built-in's name) and, per seat after the searcher, its
    style's index (``seats``, cycled over the table)."""

    def __init__(self, styles: list, seats: list[int]):
        assert len(seats) > 0, "no opponent named"
        self.styles = styles
        self.seats = np.array(seats)

    def networks(self) -> list:
        return [style.model for style in self.styles if isinstance(style, Network)]


def load_field(spec: str, device) -> Field:
    """Each name is a bot, or ``PATH[@TEMPERATURE][+COLOUR...]``: a network,
    sampled at that temperature, building every card of those colours."""
    names = spec.removeprefix(MIX).split("|") if spec.startswith(MIX) else [spec]
    keys = [name if name in BOTS else name.removeprefix("ckpt:") for name in names]
    distinct = list(dict.fromkeys(keys))
    models: dict[str, object] = {}
    styles = []
    for key in distinct:
        if key in BOTS:
            styles.append(key)
            continue
        path, *colours = key.split("+")
        path, _, temperature = path.partition("@")
        unknown = set(colours) - set(ACTION_COLOURS)
        assert not unknown, f"unknown colours {sorted(unknown)} in {key}"
        if path not in models:
            models[path] = action_net.load(path).to(device)
        hoards = tuple(ACTION_COLOURS.index(colour) for colour in colours)
        styles.append(Network(models[path], float(temperature or 0), hoards))
    return Field(styles, [distinct.index(key) for key in keys])


def play(args, model, rollout_model, field: Field, modelled, players: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One game per table; returns the searcher's rank score and points, the
    mean points of its opponents, and the searcher's points by category
    (``BREAKDOWN``), per table.

    ``VecEnv`` holds at most ``ROUND_TABLES_MAX`` tables, so larger counts
    play in rounds. Table ``t`` always gets deal ``DEAL_BASE + t`` and seat
    ``t % players``, so a run's first N tables match any shorter run's."""
    rounds = [
        play_round(args, model, rollout_model, field, modelled, players, start, min(ROUND_TABLES_MAX, args.tables - start), rng)
        for start in range(0, args.tables, ROUND_TABLES_MAX)
    ]
    rank, points, others, breakdown = (np.concatenate(parts) for parts in zip(*rounds))
    assert len(rank) == args.tables
    assert (breakdown[:, -1] == points).all(), "breakdown total disagrees with the score"
    return rank, points, others, breakdown


def play_round(
    args, model, rollout_model, field: Field, modelled, players: int, start: int, count: int, rng
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    canonical = action_net.plays_canonical(model)
    networks = [model, *field.networks()]
    pass_gain = any(action_net.uses_pass_gain(network) for network in networks)
    hand_slots = max(acting_hand_slots(network) for network in networks)
    venv = py7wonders.VecEnv(
        num_envs=count,
        players=players,
        seed=DEAL_BASE + start,
        wonder_sides=args.wonder_sides,
        canonical_payments=canonical,
        pass_gain=pass_gain,
        threads=observe_threads(),
    )
    tables = venv.num_envs
    # Per (table, seat): -1 for the searcher, else the index of the style playing it.
    after = (np.arange(players)[None, :] - ((start + np.arange(tables)) % players)[:, None]) % players
    roles = np.where(after == 0, -1, field.seats[(after - 1) % len(field.seats)]).ravel()
    searcher = roles < 0
    # The random bot's draws depend only on the deals, not on --seed.
    bot_rng = np.random.default_rng(DEAL_BASE + start)
    rank = np.full(tables, np.nan)
    points = np.full(tables, np.nan)
    others = np.full(tables, np.nan)
    breakdown = np.zeros((tables, len(BREAKDOWN)), np.float32)
    # Every table plays one deal; tables re-dealt after finishing are ignored.
    for _ in range(64):
        if not np.isnan(rank).any():
            break
        rows, seat_index = observe_rows(venv, None, half=False, hand_slots=hand_slots)
        choices = np.full(tables * players, -1, np.int32)
        mine = searcher[seat_index]
        for style_index, style in enumerate(field.styles):
            theirs = np.nonzero(roles[seat_index] == style_index)[0]
            if len(theirs) > 0:
                choices[seat_index[theirs]] = opponent_act(style, venv, rows, seat_index, theirs, bot_rng)
        choices[seat_index[mine]] = choose(args, model, rollout_model, modelled, venv, rows, seat_index, np.nonzero(mine)[0], rng)
        done, rank_score, scores = step(venv, choices)
        finished = np.frombuffer(venv.finished_breakdowns(), np.int16).reshape(tables, players, len(BREAKDOWN))
        for e in np.nonzero(done & np.isnan(rank))[0]:
            seat = (start + e) % players
            rank[e] = rank_score[e, seat]
            points[e] = scores[e, seat]
            others[e] = (scores[e].sum() - scores[e, seat]) / (players - 1)
            breakdown[e] = finished[e, seat]
    assert not np.isnan(rank).any(), "a table did not finish"
    return rank, points, others, breakdown


def opponent_act(style, venv, rows, seat_index: np.ndarray, theirs: np.ndarray, bot_rng) -> np.ndarray:
    """Moves for rows ``theirs``, all played by one opponent ``style``.
    Sampled networks draw from ``bot_rng`` like the random bot, so their
    draws do not depend on the search's randomness."""
    if isinstance(style, Network):
        picked = rows.select(torch.from_numpy(theirs))
        if style.temperature == 0 and not style.hoards:
            return policy_act(style.model, picked, sample=False)[0].numpy()
        logits = root_heads(style.model, picked)[0]
        features = picked.action_features.numpy()
        build = features[:, 0] == 1
        colour = features[:, ACTION_COLOUR_FIRST : ACTION_COLOUR_FIRST + len(ACTION_COLOURS)].argmax(1)
        logits = logits + HOARD_BONUS * (build & np.isin(colour, style.hoards))
        return sample_moves(logits, picked.counts.numpy(), picked.offsets.numpy(), style.temperature, bot_rng)
    if style == RANDOM:
        return bot_rng.integers(rows.counts.numpy()[theirs])
    return np.frombuffer(venv.agent_choices(style), np.int32)[seat_index[theirs]]


def choose(args, model, rollout_model, modelled, venv, rows, seat_index: np.ndarray, mine: np.ndarray, rng) -> np.ndarray:
    """The searcher's move for rows ``mine``: greedy, or searched in chunks
    that fit one branch. ``modelled`` plays the other seats in the rollouts
    (None: the rollout network)."""
    choice = policy_act(model, rows.select(torch.from_numpy(mine)), sample=False)[0].numpy()
    if args.candidates == 1 and not args.mcts:
        return choice
    open_rows = np.nonzero(rows.counts.numpy()[mine] > 1)[0]
    # IS-MCTS forks one world per row per simulation; rollouts fork candidates x worlds.
    chunk = BRANCH_TABLES_MAX if args.mcts else BRANCH_TABLES_MAX // (args.candidates * args.worlds)
    for start in range(0, len(open_rows), chunk):
        part = open_rows[start : start + chunk]
        picked = rows.select(torch.from_numpy(mine[part]))
        if args.mcts:
            choice[part] = mcts_search(model, venv, picked, seat_index[mine[part]], args, rng)[0]
        else:
            choice[part] = search(
                model, venv, picked, seat_index[mine[part]], args, rng, rollout_model=rollout_model, opponent=modelled, future=args.clairvoyant
            )[0]
    return choice


if __name__ == "__main__":
    main()
