"""The play-time agent, a network and its rollout search, in a table arena:
how well does it play against a field, and does search help?

    cd python && uv run python -m py7wonders_ml.search_arena \\
        --model ../checkpoints_hub/y5-heavy-forks/best.pt \\
        --opponent ../bench/champion.pt@1 --players 3 --tables 320 --out ../runs/a
    cd python && uv run python -m py7wonders_ml.search_arena compare A-3p.npz B-3p.npz

One seat per table, rotating with the table, is the searching agent; the
other seats play ``--opponent``: a network, a built-in bot ("greedy",
"heuristic", "tuned", "random"), or ``mix:A|B|...``, whose entries take
the opponent seats in turn, table after table (``seat_roles``), so a mix
longer than a table still plays. A network plays greedily; ``PATH@1``
samples its softmax at temperature 1 (varied, a stand-in for people) and
``PATH+red`` builds every red card it can (a denial bot; colours stack,
``PATH+brown+grey``). ``persona:FILE.json`` seats a saved persona (see
``personas``).

Hostile seats search too, with network PATH and ``--spoiler-candidates`` x
``--spoiler-worlds``. ``spoil:PATH`` scores each move by the searcher's
rank score, negated: it plays only to sink the player under test
(hate-drafting, military against it, kingmaking). ``spoil@W:PATH`` scores
(1 - W) x its own rank score minus W x the searcher's, so W = 0.5 weighs
winning and spoiling alike and W = 0 is a searching opponent with no
hostility. ``rival:PATH`` plays to finish ahead of the searcher (1 ahead,
1/2 level, 0 behind), whatever the other seats do. A mix places them:
``mix:spoil:A|B`` at 3p, or with six entries at 7p the entry's position
is its distance from the searcher.

``pikl@LAMBDA:SPEC`` seats a people model that plans one move ahead
(piKL, Jacob et al. 2022): ``SPEC`` is a sampled network name as above
(``PATH@T...``, ``&DRAWS`` included). Its top ``--pikl-candidates`` moves
are each played to the end in ``--pikl-worlds`` worlds by its own network
(or ``--pikl-rollout``), greedy in every seat, and it draws a move with probability proportional to
exp(logit / T + value / LAMBDA): the people policy tilted toward moves that
pay off. A large LAMBDA plays ``SPEC``; a small one, its search's best move.

The search is ``trainer.search``: the top ``--candidates`` policy moves,
each played to the end in ``--worlds`` determinized worlds by the network,
gated by ``--search-z``. ``--candidates 1`` turns it off and gives the
baseline on the same deals. The other seats in the rollouts play the
network greedily, sampled at ``--rollout-opponent-temperature``, or
``--rollout-personas`` (as ``--opponent``, networks and personas only, one
drawn per seat of each world: Pluribus's continuation strategies);
``--rollout-robust BETA`` gives each world one persona and scores a move
by its soft minimum over them. ``--rollout-self PATH`` plays the
searcher's own later moves in its rollouts with another network, greedy
(GPU rollouts only): how much the continuation's strength matters.
``--inner-candidates K`` makes the search two-ply (GPU rollouts with
personas only): in each world the searcher's next move is itself searched
over its top K moves x ``--inner-worlds``, from its view of that world. A
rollout persona may not share an
opponent's weights: a search that models the real opponents measures a
leak, not strength. Without personas the rollouts play ``--model``, so a
field of ``--model`` itself is the same leak; read it as an upper bound.

Two diagnostics measure ceilings, not strength, and their results must be
labelled as such. ``--allow-leak`` lets the rollout personas be the
field's own networks: the search models its opponents perfectly (up to
the planners' own playouts), which bounds what better people models can
add. ``--see hands`` keeps every seat's real hand in the searcher's
worlds (later ages still dealt afresh); ``--see game`` plays the real
game, later deals included, so only the opponents' own sampling is left
unknown. The field's planners and spoilers always search honestly.

Table ``t`` gets deal ``DEAL_BASE + t`` and seat ``t % players`` in every
run, so ``compare`` pairs runs table by table. The deals are held out from
training but are not the strength arena's.

``--field-rating R`` (run and ``compare``) also prints the BGA rating the
searcher would settle at against people who play like the field. BGA rates
a table as one two-player Elo game per pair of seats, and the strength is
the searcher's mean score over those pairs, so the rating is
``R + 400 log10(s / (1 - s))``. For the planning field (f7-l003),
``PLANNING_FIELD_RATING`` is the mean rating of the
people at the user's own base-game 4p tables, where the field reproduces
the app's real results (EXPERIMENTS.md, "Expected BGA rating").
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import NamedTuple  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net, gpu_engine, personas  # noqa: E402
from .personas import Persona  # noqa: E402
from .trainer import (  # noqa: E402
    BRANCH_TABLES_MAX,
    GPU_SEARCH_TABLES_MAX,
    LEADER_DECKS,
    acting_hand_slots,
    observe_threads,
    observe_rows,
    candidate_means,
    policy_act,
    sample_moves,
    search,
    search_tables_max,
    search_worlds,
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
PIKL = "pikl@"
# Columns of VecEnv.finished_breakdowns; guild points count as commercial.
BREAKDOWN = ("civilian", "military", "treasury", "science", "commercial", "wonder", "total")
# The BGA rating of the people the judging field stands for (f7-l003,
# pikl@0.03:pf2-b-e120@1^0.05:big-ppo-shaping-2): the user's base-game 4p
# opponents averaged 1559 when the app, judged here at 0.626, scored
# 0.679 ± 0.127 against them (26 games).
PLANNING_FIELD_RATING = 1560


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["compare"]:
        compare(argv[1:])
        return
    args = parse_args(argv)
    if args.rollout_device == "gpu":
        from . import gpu_rollout

        gpu_rollout.share_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    models: dict[str, object] = {}
    model = personas.network(args.model, args.device, models)
    field = load_field(args.opponent, args.device, models)
    if args.pikl_rollout:
        for style in field.styles:
            if isinstance(style, Planner):
                style.rollout = personas.network(args.pikl_rollout, args.device, models)
    args.personas = rollout_personas(args.rollout_personas, model, args.device, models) if args.rollout_personas else None
    args.rollout_self = personas.network(args.rollout_self, args.device, models) if args.rollout_self else None
    if args.rollout_self is not None:
        opponents = {weights_digest(network) for network in field.networks()}
        assert weights_digest(args.rollout_self) not in opponents, "the searcher's continuation plays an opponent's own network"
    args.rollout_bury_model = personas.network(args.rollout_bury, args.device, models) if args.rollout_bury else None
    if args.personas and not args.allow_leak:
        # By weights, not by object: a persona archive saves its own copy of
        # the network it styles (a1b's model.pt is the champion's weights).
        opponents = {weights_digest(network) for network in field.networks()}
        mine = {weights_digest(network) for persona in args.personas for network in persona.networks()}
        if args.rollout_bury_model is not None:
            mine.add(weights_digest(args.rollout_bury_model))
        assert not mine & opponents, "a rollout persona plays an opponent's own network"
    if args.allow_leak or args.see != "own":
        print(f"DIAGNOSTIC, not strength: see={args.see} allow_leak={args.allow_leak}", flush=True)
    for players in args.players:
        start = time.perf_counter()
        outcome = play(args, model, field, players, rng)
        rank, points, others, breakdown = outcome.rank, outcome.points, outcome.others, outcome.breakdown
        n = len(rank)
        half_width = 196 * rank.std(ddof=1) / np.sqrt(n)
        print(
            f"{players}p  tables={n}  strength={100 * rank.mean():.1f} ± {half_width:.1f}"
            f"  win={100 * (rank == 1.0).mean():.1f}%  points={points.mean():.1f}"
            f"  opponents={others.mean():.1f}  ({time.perf_counter() - start:.0f} s)",
            flush=True,
        )
        if args.field_rating is not None:
            print(f"    expected BGA rating {rating_interval(rank, args.field_rating)}", flush=True)
        print("    points by category: " + "  ".join(f"{name} {breakdown[:, i].mean():.1f}" for i, name in enumerate(BREAKDOWN[:-1])), flush=True)
        # What each opponent earns for itself: does a hostile seat pay for its spite?
        for style_index, name in enumerate(field.names):
            mine = outcome.roles == style_index
            if mine.any():
                seat_rank = outcome.seat_rank[mine]
                print(
                    f"    {name}: seats={mine.sum()}  strength={100 * seat_rank.mean():.1f}"
                    f"  win={100 * (seat_rank == 1.0).mean():.1f}%  points={outcome.seat_points[mine].mean():.1f}",
                    flush=True,
                )
        if args.out:
            np.savez(f"{args.out}-{players}p.npz", **outcome._asdict())


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.search_arena")
    ap.add_argument("--model", required=True, help="the searching network (hf:PATH fetches it)")
    ap.add_argument(
        "--opponent",
        required=True,
        help=f"every other seat: a network PATH[@TEMPERATURE][+COLOUR...], {PERSONA}FILE.json, {SPOIL}PATH, spoil@W:PATH, {RIVAL}PATH, one of {', '.join(BOTS)}, or {MIX}A|B|... per seat",
    )
    ap.add_argument("--players", default="3,7", help="comma-separated player counts")
    ap.add_argument("--tables", type=int, default=120, help="games per player count")
    ap.add_argument("--wonder-sides", choices=("day", "night", "random"), default="day", help="boards dealt; random flips a coin per board")
    ap.add_argument("--leaders", choices=LEADER_DECKS, default="off", help="play the Leaders expansion; random shuffles the Expert leaders into half the deals")
    ap.add_argument("--additional-wonders", action="store_true", help="deal Carthage among the boards, as BGA's additional wonders do")
    ap.add_argument("--edifice", action="store_true", help="play the Edifice expansion, which deals Carthage and Ur among the boards")
    ap.add_argument("--seat-additional", action="store_true", help="the searcher sits at the additional wonder (Carthage); of the --tables dealt, those without one are left out")
    ap.add_argument("--candidates", type=int, default=4, help="1: no search (baseline)")
    ap.add_argument("--worlds", type=int, default=256, help="worlds per candidate")
    # The tie probe (x6a): the policy's pick between close moves was right
    # only half the time, so the search overrides it only where worlds agree.
    ap.add_argument("--search-z", type=float, default=1.0, help="keep the policy's top move unless the best candidate beats it by this paired z-score")
    ap.add_argument(
        "--search-worlds-max",
        type=int,
        default=0,
        help="search more when unsure: a decision still undecided after --worlds worlds plays --worlds more, up to this many (trainer.SEARCH_STOP_Z)",
    )
    ap.add_argument(
        "--rollout-opponent-temperature",
        type=float,
        default=0.0,
        help="the other seats in the rollouts sample the network at this temperature (0: greedy)",
    )
    ap.add_argument(
        "--rollout-device",
        choices=["cpu", "gpu"],
        default="cpu",
        help="gpu: the searcher's and pikl@ seats' rollouts run on gpu_engine, on --device (spoilers stay on VecEnv)",
    )
    ap.add_argument(
        "--rollout-personas",
        help=f"the other seats in the rollouts, as --opponent but networks and {PERSONA}FILE.json only; one drawn per seat of each world",
    )
    ap.add_argument(
        "--rollout-robust",
        type=float,
        default=0.0,
        help="with --rollout-personas: one persona per world, and a move scores the soft minimum (this sharpness, on rank score) of its mean under each",
    )
    ap.add_argument(
        "--rollout-self",
        help="the network that plays the searcher's own later moves in its rollouts, greedy (default: --model; GPU rollouts only)",
    )
    ap.add_argument(
        "--inner-candidates",
        type=int,
        default=0,
        help="two-ply search: each world searches the searcher's next move over this many candidates (0: one ply; GPU rollouts with personas)",
    )
    ap.add_argument("--inner-worlds", type=int, default=16, help="with --inner-candidates: worlds per inner candidate")
    ap.add_argument(
        "--allow-leak",
        action="store_true",
        help="diagnostic: rollout personas may share the field's weights (a perfect opponent model), not a strength result",
    )
    ap.add_argument(
        "--see",
        choices=("own", "hands", "game"),
        default="own",
        help="diagnostic: the searcher's worlds keep every real hand (hands) or are the real game, later deals included (game)",
    )
    ap.add_argument("--spoiler-candidates", type=int, default=4, help="a hostile seat's candidate moves")
    ap.add_argument("--spoiler-worlds", type=int, default=256, help="a hostile seat's worlds per candidate")
    ap.add_argument("--pikl-candidates", type=int, default=4, help="a pikl@ seat's candidate moves")
    ap.add_argument("--pikl-worlds", type=int, default=64, help="a pikl@ seat's worlds per candidate")
    ap.add_argument("--pikl-rollout", help="the network that plays a pikl@ seat's playouts (default: its own people network)")
    ap.add_argument(
        "--rollout-bury",
        help="network that picks which card a rollout persona's discard or wonder stage buries; the persona keeps its odds of each kind (GPU rollouts)",
    )
    ap.add_argument(
        "--soft-margin",
        type=float,
        default=0.0,
        help="score each world by pairwise wins smoothed with normal margin noise of SD S x sqrt(turns left) in place of the rank score (GPU rollouts)",
    )
    ap.add_argument("--seed", type=int, default=0, help="search randomness; deals are fixed")
    ap.add_argument("--field-rating", type=float, help=f"the field's BGA rating; prints the searcher's expected rating ({PLANNING_FIELD_RATING} for the planning field)")
    ap.add_argument("--out", help="save per-table results to OUT-<players>p.npz for compare")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    args.players = [int(p) for p in args.players.split(",")]
    assert args.candidates >= 1, "--candidates 1 is no search"
    assert not args.seat_additional or args.additional_wonders or args.edifice, "--seat-additional needs --additional-wonders or --edifice"
    assert args.candidates * args.worlds <= BRANCH_TABLES_MAX, "one decision forks too many worlds"
    if args.search_worlds_max:
        assert args.search_worlds_max > args.worlds, "--search-worlds-max is above --worlds"
        assert args.search_worlds_max % args.worlds == 0, "worlds are added --worlds at a time"
    assert args.rollout_opponent_temperature >= 0, "a temperature is not negative"
    if args.rollout_personas:
        assert args.rollout_opponent_temperature == 0, "personas carry their own temperatures"
    assert args.rollout_robust == 0 or args.rollout_personas, "--rollout-robust scores a move per persona"
    assert args.spoiler_candidates >= 2, "a hostile seat searches between moves"
    assert args.spoiler_candidates * args.spoiler_worlds <= BRANCH_TABLES_MAX, "one hostile decision forks too many worlds"
    assert args.pikl_candidates >= 2, "a pikl@ seat searches between moves"
    assert args.pikl_candidates * args.pikl_worlds <= BRANCH_TABLES_MAX, "one pikl@ decision forks too many worlds"
    # trainer.search also reads the trainer's experimental rollout flags; the
    # arena plays the play-time search: full network rollouts, fixed worlds
    # unless --search-worlds-max.
    args.rollout, args.rollout_depth, args.value_model, args.rollout_sample = "network", 0, None, False
    assert not args.allow_leak or args.rollout_personas, "--allow-leak names the rollout personas"
    assert not args.rollout_self or args.rollout_device == "gpu", "--rollout-self plays GPU rollouts"
    assert not args.rollout_bury or args.rollout_device == "gpu", "--rollout-bury plays GPU rollouts"
    assert not args.rollout_bury or args.rollout_personas, "--rollout-bury picks rollout personas' buried cards"
    assert args.soft_margin >= 0, "a margin's noise is not negative"
    assert args.soft_margin == 0 or args.rollout_device == "gpu", "--soft-margin scores GPU rollouts"
    if args.inner_candidates:
        assert args.inner_candidates >= 2, "an inner search chooses between moves"
        assert args.inner_worlds >= 1, "an inner search plays worlds"
        assert args.inner_candidates * args.inner_worlds <= GPU_SEARCH_TABLES_MAX, "one inner decision forks too many worlds"
        assert args.rollout_device == "gpu", "--inner-candidates plays GPU rollouts"
        assert args.rollout_personas, "--inner-candidates plays persona opponents"
        assert not args.rollout_self, "a two-ply search plays its own network on"
        assert args.rollout_robust == 0, "a two-ply search averages its worlds"
    if args.see != "own":
        assert args.search_worlds_max == 0, "a diagnostic search plays fixed worlds"
    args.search_oracle = args.see != "own"
    args.search_future = args.see == "game"
    args.quiet = False  # say how far a long arena is
    return args


def compare(argv: list[str]) -> None:
    """Paired comparison of ``--out`` files over their shared first tables:
    each run's strength, win rate and points, then each minus the first."""
    ap = argparse.ArgumentParser(prog="py7wonders_ml.search_arena compare")
    ap.add_argument("runs", nargs="+", help="OUT-<players>p.npz files of one player count; the first is the reference")
    ap.add_argument("--field-rating", type=float, help="the field's BGA rating; adds each run's expected rating")
    parsed = ap.parse_args(argv)
    paths = parsed.runs
    runs = [np.load(path) for path in paths]
    n = min(len(run["rank"]) for run in runs)
    assert n >= 2, "a paired interval needs two shared tables"
    print(f"shared tables: {n}")
    for path, run in zip(paths, runs):
        rank, points = run["rank"][:n], run["points"][:n]
        rating = "" if parsed.field_rating is None else f"  rating {rating_interval(rank, parsed.field_rating)}"
        print(f"  strength {100 * rank.mean():5.1f}  win {100 * (rank == 1.0).mean():4.1f}%  points {points.mean():4.1f}{rating}  {path}")
    for path, run in zip(paths[1:], runs[1:]):
        rank = 100 * (run["rank"][:n] - runs[0]["rank"][:n])
        points = run["points"][:n] - runs[0]["points"][:n]
        print(f"  minus first: strength {paired_interval(rank)}  points {paired_interval(points)}  {path}")


def paired_interval(diff: np.ndarray) -> str:
    return f"{diff.mean():+.1f} ± {1.96 * diff.std(ddof=1) / np.sqrt(len(diff)):.1f}"


def expected_rating(score: float, field_rating: float) -> float:
    """The Elo rating whose expected pairwise score against players rated
    ``field_rating`` is ``score`` (BGA: one two-player game per pair)."""
    assert 0.0 < score < 1.0, "a rating needs a score strictly between 0 and 1"
    return field_rating + 400.0 * np.log10(score / (1.0 - score))


def rating_interval(rank: np.ndarray, field_rating: float) -> str:
    """The expected rating with the strength's 95% interval mapped through
    it (the field's own rating is taken as exact). Bounds clip at a score
    of 0.001 and 0.999."""
    assert len(rank) >= 2, "an interval needs two tables"
    half_width = 1.96 * rank.std(ddof=1) / np.sqrt(len(rank))
    low, mid, high = (float(np.clip(s, 0.001, 0.999)) for s in (rank.mean() - half_width, rank.mean(), rank.mean() + half_width))
    return f"{expected_rating(mid, field_rating):.0f} [{expected_rating(low, field_rating):.0f}, {expected_rating(high, field_rating):.0f}]"


def weights_digest(network) -> str:
    """A network's identity for the leak check: equal weights, equal digest,
    whichever file they were loaded from."""
    digest = hashlib.sha256()
    for name, tensor in network.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def rollout_personas(spec: str, model, device, models: dict) -> list:
    """``--rollout-personas`` parsed, a mix's entries in order: naming one
    twice draws it twice as often."""
    field = load_field(spec, device, models)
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


class Planner:
    """A ``pikl@LAMBDA:`` seat: ``persona`` (a sampled people model)
    tilted toward the moves its search values, by ``kl`` (LAMBDA)."""

    def __init__(self, persona: Persona, kl: float):
        assert kl > 0, "piKL's lambda is positive"
        assert persona.temperature > 0, "piKL tilts a sampled people policy: PATH@T"
        self.persona = persona
        self.kl = kl
        self.rollout = persona.model  # who plays its playouts (--pikl-rollout)

    def networks(self) -> list:
        return [*self.persona.networks(), self.rollout]


class Field:
    """``--opponent`` parsed: the distinct opponents (``styles``: a
    ``Persona``, or a built-in's name) and the mix's entries as style
    indices (``seats``, handed out by ``seat_roles``), and each style's
    name in the spec (``names``, ``#n`` for its nth drawn latent)."""

    def __init__(self, styles: list, seats: list[int], names: list[str]):
        assert len(seats) > 0, "no opponent named"
        assert len(names) == len(styles), "one name per style"
        self.styles = styles
        self.seats = np.array(seats)
        self.names = names

    def networks(self) -> list:
        out = []
        for style in self.styles:
            if isinstance(style, Persona):
                out.extend(style.networks())
            elif isinstance(style, Spoiler):
                out.append(style.model)
            elif isinstance(style, Planner):
                out.extend(style.networks())
        return out


def load_field(spec: str, device, models: dict | None = None) -> Field:
    """Each name is a bot, ``persona:FILE.json``, a hostile seat, or
    ``PATH[@TEMPERATURE][+COLOUR[=BONUS]...][~RATING][&DRAWS][^WEIGHT:ANCHOR]``: a
    network, sampled at that temperature, building every card of those
    colours, playing a player of that BGA rating (a people model that reads
    one), with ``DRAWS`` style latents from its bank taking its seats in
    turn (a people model that reads one), with the network at ``ANCHOR``
    added at ``WEIGHT`` (``Persona``'s anchor), e.g.
    ``hf:people/best.pt@1~1650&64^0.05:hf:strong/best.pt``. ``models``
    caches networks by path, so one file loads once across fields."""
    names = spec.removeprefix(MIX).split("|") if spec.startswith(MIX) else [spec]
    keys = [name if name in BOTS else name.removeprefix("ckpt:") for name in names]
    distinct = list(dict.fromkeys(keys))
    models = {} if models is None else models
    styles, entries = [], {}
    for key in distinct:
        entries[key] = list(range(len(styles), len(styles) + 1))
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
        if key.startswith(PIKL):
            # pikl@LAMBDA:SPEC; SPEC may hold its own ":" (an anchor).
            head, _, spec = key.partition(":")
            drawn = [Planner(persona, float(head.removeprefix(PIKL))) for persona in network_personas(spec, device, models)]
        else:
            drawn = network_personas(key, device, models)
        entries[key] = list(range(len(styles), len(styles) + len(drawn)))
        styles.extend(drawn)
    lists = [entries[key] for key in keys]
    rounds = max(len(entry) for entry in lists)
    assert rounds == 1 or not any(isinstance(style, Spoiler) for style in styles), "a mix with spoilers places them by position; draw no latents in it"
    styled = {index: key if len(entry) == 1 else f"{key}#{n}" for key, entry in entries.items() for n, index in enumerate(entry)}
    # Each entry keeps an equal share of seats; one with draws cycles through them.
    return Field(styles, [entry[turn % len(entry)] for turn in range(rounds) for entry in lists], [styled[index] for index in range(len(styles))])


def network_personas(key: str, device, models: dict) -> list[Persona]:
    """The personas one ``PATH...`` name of ``load_field`` plays: one, or
    one per latent drawn with ``&DRAWS``."""
    key, _, anchored = key.partition("^")
    weight, _, anchor_path = anchored.partition(":")
    assert bool(weight) == bool(anchor_path), f"an anchor is WEIGHT:PATH in {key}^{anchored}"
    anchor = personas.network(anchor_path, device, models) if anchor_path else None
    key, _, draws = key.partition("&")
    key, _, rating = key.partition("~")
    path, *colours = key.split("+")
    path, _, temperature = path.partition("@")
    # "+green" builds every green card it can; "+green=3" adds 3 to their logits, a taste its other reasons can outweigh.
    bonus = {colour: float(weight or personas.HOARD_BONUS) for colour, _, weight in (part.partition("=") for part in colours)}
    unknown = set(bonus) - set(personas.COLOURS)
    assert not unknown, f"unknown colours {sorted(unknown)} in {key}"
    bias = personas.named_vector({f"build_{colour}": weight for colour, weight in bonus.items()}, personas.DESCRIPTORS)
    network = personas.network(path, device, models)
    latents = [None] if not draws else list(draw_latents(network, int(draws)))
    return [
        Persona(network, float(temperature or 0), bias, anchor=anchor, anchor_weight=float(weight or 0), rating=float(rating) if rating else None, latent=latent)
        for latent in latents
    ]


def draw_latents(network, draws: int) -> np.ndarray:
    """``draws`` rows of ``network``'s latent bank [draws, latent], the same
    ones every run (seed 0), without repeats while the bank lasts."""
    assert draws > 0, "draw at least one latent"
    assert network.config.get("latent_bank"), "this network keeps no latent bank (people.py --latent)"
    bank = network.latent_bank.detach().cpu().numpy()
    rows = np.random.default_rng(0).choice(len(bank), draws, replace=draws > len(bank))
    return bank[rows]


class Outcome(NamedTuple):
    """``play``'s results, one row per table."""

    rank: np.ndarray  # the searcher's rank score
    points: np.ndarray  # the searcher's points
    others: np.ndarray  # its opponents' mean points
    breakdown: np.ndarray  # the searcher's points by category (BREAKDOWN) [tables, categories]
    roles: np.ndarray  # who sat where [tables, players]: -1 the searcher, else a style index (seat_roles)
    seat_rank: np.ndarray  # every seat's rank score [tables, players]
    seat_points: np.ndarray  # every seat's points [tables, players]
    board: np.ndarray  # the searcher's board, by engine id


def play(args, model, field: Field, players: int, rng) -> Outcome:
    """One game per table, with the searcher's results and every seat's.

    ``VecEnv`` holds at most ``ROUND_TABLES_MAX`` tables, so larger counts
    play in rounds. Table ``t`` always gets deal ``DEAL_BASE + t`` and seat
    ``t % players``, so a run's first N tables match any shorter run's. With
    ``--seat-additional`` the searcher sits at the additional wonder instead,
    and tables dealt without one are missing from the results."""
    rounds = [
        play_round(args, model, field, players, start, min(ROUND_TABLES_MAX, args.tables - start), rng)
        for start in range(0, args.tables, ROUND_TABLES_MAX)
    ]
    outcome = Outcome(*(np.concatenate(parts) for parts in zip(*rounds)))
    assert len(outcome.rank) == args.tables or args.seat_additional
    assert len(outcome.rank) > 0, "no table was dealt the additional wonder"
    assert (outcome.breakdown[:, -1] == outcome.points).all(), "breakdown total disagrees with the score"
    searcher = outcome.roles == -1
    assert (searcher.sum(1) == 1).all(), "one searcher per table"
    assert (outcome.seat_rank[searcher] == outcome.rank).all(), "the searcher's seat disagrees with its rank"
    return outcome


def play_round(args, model, field: Field, players: int, start: int, count: int, rng) -> Outcome:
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
        leaders=args.leaders,
        additional_wonders=args.additional_wonders,
        edifice=args.edifice,
    )
    for network in networks:
        action_net.fit_to_tables(network, venv)
    if args.candidates > 1:
        # The search's rollouts may play networks no seat does: a base-game one must read these tables too.
        rollout_only = [network for persona in args.personas or [] for network in persona.networks()]
        for network in [*rollout_only, args.rollout_self, args.rollout_bury_model]:
            if network is not None:
                action_net.fit_to_tables(network, venv)
    tables = venv.num_envs
    table_index = start + np.arange(tables)
    boards = seat_boards(venv)
    seat, played = table_index % players, np.ones(tables, bool)
    if args.seat_additional:
        additional = np.isin(boards, [board for board, _, _ in py7wonders.additional_boards()])
        seat, played = additional.argmax(1), additional.any(1)
    roles = seat_roles(field, players, table_index, seat)
    searcher = roles < 0
    # The random bot's draws depend only on the deals, not on --seed.
    bot_rng = np.random.default_rng(DEAL_BASE + start)
    rank = np.full(tables, np.nan)
    points = np.full(tables, np.nan)
    others = np.full(tables, np.nan)
    breakdown = np.zeros((tables, len(BREAKDOWN)), np.float32)
    seat_rank = np.full((tables, players), np.nan)
    seat_points = np.full((tables, players), np.nan)
    # Every table plays one deal; tables re-dealt after finishing are ignored.
    started = time.perf_counter()
    for turn in range(64):
        if not np.isnan(rank[played]).any():
            break
        # A long arena prints nothing else until it ends; this line shows it is alive.
        if not args.quiet:
            print(f"    turn {turn}  tables finished {played.sum() - np.isnan(rank[played]).sum()}/{played.sum()}  ({time.perf_counter() - started:.0f} s)", flush=True)
        rows, seat_index = observe_rows(venv, None, half=False, hand_slots=hand_slots)
        choices = np.full(tables * players, -1, np.int32)
        choices[seat_index] = 0  # tables left out take any legal move, so they cost no search
        played_row = played[seat_index // players]
        mine = searcher[seat_index] & played_row
        for style_index, style in enumerate(field.styles):
            theirs = np.nonzero((roles[seat_index] == style_index) & played_row)[0]
            if len(theirs) == 0:
                continue
            if isinstance(style, Spoiler):
                target = seat[seat_index[theirs] // players]  # the searcher's seat
                choices[seat_index[theirs]] = spoil(args, style, venv, rows, seat_index, theirs, target, bot_rng)
            elif isinstance(style, Planner):
                choices[seat_index[theirs]] = plan(args, style, venv, rows, seat_index, theirs, bot_rng)
            else:
                choices[seat_index[theirs]] = opponent_act(style, venv, rows, seat_index, theirs, bot_rng)
        choices[seat_index[mine]] = choose(args, model, venv, rows, seat_index, np.nonzero(mine)[0], rng)
        done, rank_score, scores = step(venv, choices)
        finished = np.frombuffer(venv.finished_breakdowns(), np.int16).reshape(tables, players, len(BREAKDOWN))
        for e in np.nonzero(done & np.isnan(rank))[0]:
            rank[e] = rank_score[e, seat[e]]
            points[e] = scores[e, seat[e]]
            others[e] = (scores[e].sum() - scores[e, seat[e]]) / (players - 1)
            breakdown[e] = finished[e, seat[e]]
            seat_rank[e] = rank_score[e]
            seat_points[e] = scores[e]
    assert not np.isnan(rank[played]).any(), "a table did not finish"
    board = boards[np.arange(tables), seat]
    outcome = Outcome(rank, points, others, breakdown, roles.reshape(tables, players), seat_rank, seat_points, board)
    return Outcome(*(column[played] for column in outcome))


def seat_boards(venv) -> np.ndarray:
    """Every seat's board, by engine id [tables, players]."""
    words = np.frombuffer(venv.export_states(), np.int32).reshape(venv.num_envs, -1)
    first = gpu_engine.HEADER_WORDS
    return words[:, first : first + venv.players * gpu_engine.SEAT_WORDS : gpu_engine.SEAT_WORDS].copy()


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
    assert not isinstance(style, (Spoiler, Planner)), "a searching seat is seated by search_arena's play_round"
    if isinstance(style, Persona):
        return style.act(rows.select(torch.from_numpy(theirs)), bot_rng)
    if style == RANDOM:
        return bot_rng.integers(rows.counts.numpy()[theirs])
    return np.frombuffer(venv.agent_choices(style), np.int32)[seat_index[theirs]]


def choose(args, model, venv, rows, seat_index: np.ndarray, mine: np.ndarray, rng) -> np.ndarray:
    """The searcher's move for rows ``mine``: greedy, or searched in chunks
    that fit one search round (``search_tables_max``)."""
    choice = policy_act(model, rows.select(torch.from_numpy(mine)), sample=False)[0].numpy()
    if args.candidates == 1:
        return choice
    open_rows = np.nonzero(rows.counts.numpy()[mine] > 1)[0]
    chunk = search_tables_max(args) // (args.candidates * args.worlds)
    for start in range(0, len(open_rows), chunk):
        part = open_rows[start : start + chunk]
        picked = rows.select(torch.from_numpy(mine[part]))
        choice[part] = search(model, venv, picked, seat_index[mine[part]], args, rng, personas=args.personas, robust=args.rollout_robust)[0]
    return choice


# The field's own searches never take the searcher's diagnostic (--see), its continuation or its second ply.
HONEST = {"search_oracle": False, "search_future": False, "rollout_self": None, "inner_candidates": 0}
# The searcher's rollout experiments; a field seat's own search keeps plain rollouts.
PLAIN = {"rollout_bury_model": None, "soft_margin": 0.0}


def spoil(args, spoiler: Spoiler, venv, rows, seat_index: np.ndarray, theirs: np.ndarray, target: np.ndarray, rng) -> np.ndarray:
    """A spoiler's moves for rows ``theirs``: the search of ``choose``, with
    its own budget, scoring each move by row ``i``'s ``target[i]`` seat's
    rank score, negated, or for a rival by finishing ahead of it. It draws
    from ``rng`` (the deal-seeded generator) and plays its own network in
    every rollout seat."""
    # GPU rollouts value the root only, so a spoiler's search stays on VecEnv.
    budget = argparse.Namespace(
        **{**vars(args), "candidates": args.spoiler_candidates, "worlds": args.spoiler_worlds, "search_worlds_max": 0, "rollout_device": "cpu", **HONEST, **PLAIN}
    )
    model = spoiler.model
    choice = policy_act(model, rows.select(torch.from_numpy(theirs)), sample=False)[0].numpy()
    open_rows = np.nonzero(rows.counts.numpy()[theirs] > 1)[0]
    chunk = BRANCH_TABLES_MAX // (budget.candidates * budget.worlds)
    for start in range(0, len(open_rows), chunk):
        part = open_rows[start : start + chunk]
        picked = rows.select(torch.from_numpy(theirs[part]))
        choice[part] = search(model, venv, picked, seat_index[theirs[part]], budget, rng, target=target[part], rival=spoiler.rival, spite=spoiler.spite)[0]
    return choice


def plan(args, planner: Planner, venv, rows, seat_index: np.ndarray, theirs: np.ndarray, rng) -> np.ndarray:
    """A ``pikl@`` seat's moves for rows ``theirs``: among its persona's top
    ``--pikl-candidates`` moves, one drawn with probability proportional to
    exp(logit / T + mean rank score / lambda), the means over
    ``--pikl-worlds`` shared worlds played out by ``planner.rollout``
    (the persona's network unless ``--pikl-rollout``), greedy, without the
    persona's anchor or inputs. Rows with one move play it.
    It draws from ``rng``, the deal-seeded generator."""
    picked = rows.select(torch.from_numpy(theirs))
    return planned(args, planner, venv, picked, seat_index[theirs], args.pikl_candidates, args.pikl_worlds, rng).choice


class Planned(NamedTuple):
    """``planned``'s result per row: the move drawn, and for the rows with a
    choice (``open_rows``) the candidates [N, K] (best prior first), which
    exist, their prior scores (logit / T, -inf where missing) and the rank
    score of each in each world [N, worlds, K]."""

    choice: np.ndarray
    open_rows: np.ndarray
    candidates: np.ndarray
    valid: np.ndarray
    prior: np.ndarray
    per_world: np.ndarray


def planned(args, planner: Planner, venv, rows, seat_index: np.ndarray, candidates_count: int, worlds: int, rng) -> Planned:
    """``plan`` for every row of ``rows``, keeping what the planner saw, so
    ``offline_exit`` can label positions with the planner's distribution:
    softmax(prior + mean / lambda) over the candidates."""
    persona = planner.persona
    counts, offsets = rows.counts.numpy(), rows.offsets.numpy()
    logits = persona.logits(rows)
    choice = sample_moves(logits, counts, offsets, persona.temperature, rng)
    open_rows = np.nonzero(counts > 1)[0]
    candidates, prior = top_logits(logits, counts, offsets, candidates_count)
    candidates, prior = candidates[open_rows], prior[open_rows] / persona.temperature
    valid = np.isfinite(prior)
    per_world = np.full((len(open_rows), worlds, candidates_count), np.nan)
    budget = argparse.Namespace(**{**vars(args), "candidates": candidates_count, "worlds": worlds, "search_worlds_max": 0, **HONEST, **PLAIN})
    chunk = search_tables_max(budget) // (candidates_count * worlds)
    for start in range(0, len(open_rows), chunk):
        part = np.arange(start, min(len(open_rows), start + chunk))
        chosen = (candidates[part], valid[part])
        _, _, per_world[part] = search_worlds(planner.rollout, venv, rows.select(torch.from_numpy(open_rows[part])), seat_index[open_rows[part]], budget, rng, chosen=chosen)
        value = candidate_means(per_world[part], valid[part])
        # Gumbel-max over exp(prior + value / lambda); invalid candidates stay -inf.
        score = prior[part] + value / planner.kl + rng.gumbel(size=value.shape)
        choice[open_rows[part]] = candidates[part, score.argmax(1)]
    return Planned(choice, open_rows, candidates, valid, prior, per_world)


def top_logits(logits: np.ndarray, counts: np.ndarray, offsets: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per row of the flat ``logits``: its ``k`` highest-scored moves, best
    first, and their logits [N, k], -inf where a row has fewer moves."""
    slots = np.arange(max(int(counts.max()), k))
    legal = slots[None, :] < counts[:, None]
    scores = np.where(legal, logits[np.minimum(offsets[:, None] + slots[None, :], len(logits) - 1)], -np.inf)
    candidates = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return candidates, np.take_along_axis(scores, candidates, 1)


if __name__ == "__main__":
    main()
