"""Decision-time search in a table arena: does a network play better when it
searches each decision with rollouts it plays itself?

    cd python && uv run python -m py7wonders_ml.search_arena \\
        --model ../checkpoints_hub/frozen/r2d-canonical.pt \\
        --opponent ../checkpoints_hub/frozen/r2d-final.pt --players 3 --tables 120

One seat per table, rotating with the table, is the searching agent; the
other seats play ``--opponent``: a network, a built-in bot ("greedy",
"heuristic", "tuned", "random"), or ``mix:A|B|...``, whose entries take
the opponent seats in turn, table after table (``seat_roles``), so a mix
longer than a table still plays. A network plays greedily; ``PATH@1``
samples its softmax at temperature 1 (varied, a stand-in for people) and
``PATH+red`` builds every red card it can (a denial bot; colours stack,
``PATH+brown+grey``). ``persona:FILE.json`` seats a saved persona (see
``personas``). ``spoil:PATH`` seats a spoiler: it searches like the
searcher, with network PATH and ``--spoiler-candidates`` x
``--spoiler-worlds``, but scores each move by the searcher's rank score,
negated, so it plays only to sink the player under test (hate-drafting,
military against it, kingmaking). ``rival:PATH`` searches the same way
but plays to finish ahead of the searcher (1 ahead, 1/2 level, 0 behind),
whatever the other seats do: it must also build its own game.
``spoil@W:PATH`` scores (1 - W) x its own rank score minus W x the
searcher's, so W = 0.5 weighs winning and sinking the searcher alike
(``spoil:`` is W = 1). A mix places any of them: ``mix:spoil:A|B`` at
3p, or with six entries at 7p the entry's position is its distance from
the searcher. Search is the trainer's ``exit``
search: the top ``--candidates`` policy moves, each played to the end in
``--worlds`` determinized worlds, or with ``--mcts SIMS`` its IS-MCTS.
``--candidates 1`` turns search off and gives the baseline on the same
deals, so compare the runs pairwise.

``--rollout-personas`` (the same syntax as ``--opponent``, networks and
personas only) plays the other seats in the rollouts with those personas,
one drawn per seat of each world: Pluribus's continuation strategies, so
the search plans against several ways the table may play on, not only
its own network's. ``--rollout-robust BETA`` gives each world one persona
for every seat and scores a move by its soft minimum over them.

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

from . import action_net, personas  # noqa: E402
from .personas import Persona  # noqa: E402
from .trainer import (  # noqa: E402
    BRANCH_TABLES_MAX,
    acting_hand_slots,
    add_rollout_args,
    mcts_search,
    observe_threads,
    observe_rows,
    policy_act,
    search,
    step,
)

DEAL_BASE = 950_000_000  # above the trainer's seeds and away from the arena's
ROUND_TABLES_MAX = 1024  # VecEnv's limit on tables
BUILTINS = ("greedy", "heuristic", "tuned")  # deterministic, so VecEnv.agent_choices plays them
RANDOM = "random"  # uniform over the legal moves, drawn here
BOTS = BUILTINS + (RANDOM,)
MIX = "mix:"
PERSONA = "persona:"
SPOIL = "spoil:"
RIVAL = "rival:"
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
        assert len(field.styles) == 1 and isinstance(field.styles[0], Persona), "a clairvoyant search models one opponent network"
        assert field.styles[0].plain(), "a clairvoyant search models a greedy network"
    modelled = field.styles[0].model if args.clairvoyant else None
    if args.rollout_opponent:
        modelled = action_net.load(args.rollout_opponent).to(args.device)
        assert action_net.plays_canonical(modelled) == action_net.plays_canonical(model), "--rollout-opponent must match --model's payments"
        assert not action_net.uses_pass_gain(modelled) or action_net.uses_pass_gain(model), "--rollout-opponent reads pass gain --model does not"
    args.personas = rollout_personas(args.rollout_personas, model, args.device) if args.rollout_personas else None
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
    ap.add_argument("--opponent", required=True, help=f"every other seat: a network PATH[@TEMPERATURE][+COLOUR...], {PERSONA}FILE.json, one of {', '.join(BOTS)}, or {MIX}A|B|... per seat")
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
    ap.add_argument(
        "--rollout-personas",
        help=f"continuations for the other seats in the rollouts, as --opponent but networks and {PERSONA}FILE.json only; one drawn per seat of each world",
    )
    ap.add_argument(
        "--rollout-robust",
        type=float,
        default=0.0,
        help="with --rollout-personas: one persona per world, and a move scores the soft minimum (this sharpness, on rank score) of its mean under each",
    )
    add_rollout_args(ap)
    ap.add_argument("--spoiler-candidates", type=int, default=4, help="a spoil: or rival: seat's candidate moves")
    ap.add_argument("--spoiler-worlds", type=int, default=256, help="a spoil: or rival: seat's worlds per candidate")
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
    if args.rollout_personas:
        assert not args.rollout_opponent, "--rollout-personas replaces --rollout-opponent"
        assert args.rollout_opponent_temperature == 0, "personas carry their own temperatures"
        assert not args.mcts, "--rollout-personas plays candidate rollouts"
        assert not args.clairvoyant, "a clairvoyant search plays the real opponent"
    assert args.rollout_robust == 0 or args.rollout_personas, "--rollout-robust scores a move per persona"
    assert args.spoiler_candidates >= 2, "a spoiler searches between moves"
    assert args.spoiler_candidates * args.spoiler_worlds <= BRANCH_TABLES_MAX, "one spoiler decision forks too many worlds"
    return args


def rollout_personas(spec: str, model, device) -> list:
    """``--rollout-personas`` parsed, a mix's entries in order: naming one
    twice draws it twice as often."""
    field = load_field(spec, device)
    styles = [field.styles[index] for index in field.seats]
    for style in styles:
        assert isinstance(style, Persona), "rollout personas are networks or personas, not built-in bots"
        assert action_net.plays_canonical(style.model) == action_net.plays_canonical(model), "a rollout persona must match --model's payments"
        assert not action_net.uses_pass_gain(style.model) or action_net.uses_pass_gain(model), "a rollout persona reads pass gain --model does not"
    return styles


class Spoiler:
    """A ``spoil:`` seat: ``model`` searches to lower the searcher's rank,
    blended with its own by ``spite`` (``spoil@SPITE:``); with ``rival``
    (``rival:``), to finish ahead of the searcher."""

    def __init__(self, model, rival: bool, spite: float):
        assert 0 <= spite <= 1, "spite is a weight in [0, 1]"
        self.model = model
        self.rival = rival
        self.spite = spite


class Field:
    """``--opponent`` parsed: the distinct opponents (``styles``: a
    ``Persona``, or a built-in's name) and the mix's entries as style
    indices (``seats``, handed out by ``seat_roles``)."""

    def __init__(self, styles: list, seats: list[int]):
        assert len(seats) > 0, "no opponent named"
        self.styles = styles
        self.seats = np.array(seats)

    def networks(self) -> list:
        return [style.model for style in self.styles if isinstance(style, (Persona, Spoiler))]


def load_field(spec: str, device) -> Field:
    """Each name is a bot, ``persona:FILE.json``, or
    ``PATH[@TEMPERATURE][+COLOUR...]``: a network, sampled at that
    temperature, building every card of those colours."""
    names = spec.removeprefix(MIX).split("|") if spec.startswith(MIX) else [spec]
    keys = [name if name in BOTS else name.removeprefix("ckpt:") for name in names]
    distinct = list(dict.fromkeys(keys))
    models: dict[str, object] = {}
    styles = []
    for key in distinct:
        if key in BOTS:
            styles.append(key)
            continue
        if key.startswith(PERSONA):
            styles.append(personas.load(key.removeprefix(PERSONA), device, models))
            continue
        if key.startswith(RIVAL):
            styles.append(Spoiler(personas.network(key.removeprefix(RIVAL), device, models), rival=True, spite=1.0))
            continue
        if key.startswith(SPOIL.removesuffix(":")):
            # spoil:PATH or spoil@SPITE:PATH
            head, _, path = key.partition(":")
            spite = float(head.removeprefix("spoil@")) if head.startswith("spoil@") else 1.0
            assert head in ("spoil", f"spoil@{head.removeprefix('spoil@')}"), f"unknown spoiler {head}"
            styles.append(Spoiler(personas.network(path, device, models), rival=False, spite=spite))
            continue
        path, *colours = key.split("+")
        path, _, temperature = path.partition("@")
        unknown = set(colours) - set(personas.COLOURS)
        assert not unknown, f"unknown colours {sorted(unknown)} in {key}"
        bias = personas.named_vector({f"build_{colour}": personas.HOARD_BONUS for colour in colours}, personas.DESCRIPTORS)
        styles.append(Persona(personas.network(path, device, models), float(temperature or 0), bias))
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
    assert all(action_net.plays_canonical(network) == canonical for network in networks), "every network must match --model's payments"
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
    table_index = start + np.arange(tables)
    roles = seat_roles(field, players, table_index, table_index % players)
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
            if len(theirs) == 0:
                continue
            if isinstance(style, Spoiler):
                target = (start + seat_index[theirs] // players) % players  # the searcher's seat
                choices[seat_index[theirs]] = spoil(args, style, venv, rows, seat_index, theirs, target, bot_rng)
            else:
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


def seat_roles(field: Field, players: int, table_index: np.ndarray, seat: np.ndarray) -> np.ndarray:
    """Per (table, seat), flattened: -1 for ``seat``, the player under test,
    else the index of the style playing it. The mix's entries take the
    opponent seats in turn, from the seat after ``seat`` and on through the
    next table, so each entry plays an equal share of seats. A mix whose
    length divides players - 1 seats every table alike."""
    after = (np.arange(players)[None, :] - seat[:, None]) % players
    turn = table_index[:, None] * (players - 1) + after - 1
    return np.where(after == 0, -1, field.seats[turn % len(field.seats)]).ravel()


def opponent_act(style, venv, rows, seat_index: np.ndarray, theirs: np.ndarray, bot_rng) -> np.ndarray:
    """Moves for rows ``theirs``, all played by one opponent ``style``.
    Sampled personas draw from ``bot_rng`` like the random bot, so their
    draws do not depend on the search's randomness."""
    assert not isinstance(style, Spoiler), "a spoiler searches; search_arena's play_round seats it"
    if isinstance(style, Persona):
        return style.act(rows.select(torch.from_numpy(theirs)), bot_rng)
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
                model,
                venv,
                picked,
                seat_index[mine[part]],
                args,
                rng,
                rollout_model=rollout_model,
                opponent=modelled,
                future=args.clairvoyant,
                personas=args.personas,
                robust=args.rollout_robust,
            )[0]
    return choice


def spoil(args, spoiler: Spoiler, venv, rows, seat_index: np.ndarray, theirs: np.ndarray, target: np.ndarray, rng) -> np.ndarray:
    """A spoiler's moves for rows ``theirs``: the search of ``choose``, with
    its own budget, scoring each move by row ``i``'s ``target[i]`` seat's
    rank score, negated, or for a rival by finishing ahead of it. It draws from ``rng`` (search_arena passes the
    deal-seeded generator) and plays its own network in every rollout seat."""
    budget = argparse.Namespace(**{**vars(args), "candidates": args.spoiler_candidates, "worlds": args.spoiler_worlds, "search_worlds_max": 0})
    model = spoiler.model
    choice = policy_act(model, rows.select(torch.from_numpy(theirs)), sample=False)[0].numpy()
    open_rows = np.nonzero(rows.counts.numpy()[theirs] > 1)[0]
    chunk = BRANCH_TABLES_MAX // (budget.candidates * budget.worlds)
    for start in range(0, len(open_rows), chunk):
        part = open_rows[start : start + chunk]
        picked = rows.select(torch.from_numpy(theirs[part]))
        choice[part] = search(model, venv, picked, seat_index[theirs[part]], budget, rng, target=target[part], rival=spoiler.rival, spite=spoiler.spite)[0]
    return choice


if __name__ == "__main__":
    main()
