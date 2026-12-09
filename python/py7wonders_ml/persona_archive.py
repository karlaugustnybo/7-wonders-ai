"""A quality-diversity archive of personas: varied opponents that still play
well enough to be worth facing.

    cd python && uv run python -m py7wonders_ml.persona_archive search \\
        --model ../bench/champion.pt --opponent ../bench/champion.pt \\
        --players 3 --minutes 25 --out ../runs/archive
    cd python && uv run python -m py7wonders_ml.persona_archive match ../runs/archive \\
        --bga ../data/bga-top-players --players 3 --size 6

``search`` runs MAP-Elites over personas of one network (see ``personas``):
a temperature, biases on the kind of move, and a style when the network
reads one. Each candidate sits one rotating seat on its own tables against
``--opponent`` (``search_arena``'s field syntax), and its games place it in
a cell of a grid over science points, military points and wonder stages
(``GRID``). A cell keeps its strongest candidate above ``--strength-min``;
each generation mutates elites drawn from the filled cells. The elites are
then replayed on ``--final-tables`` fresh tables each, which fixes their
cells and strength, and saved as persona JSONs that ``persona:FILE`` seats.

``match`` picks the field of ``--size`` elites (repeats allowed, as
weights) whose pooled games come closest to Board Game Arena's top players
per category (Wasserstein-1 over each measure's spread), and prints it as a
``mix:`` spec. The BGA games are first edition, strong players, and played
against people rather than this field, so the match is a direction, not a
fit.

A genome is one vector: log temperature, the biases after the temperature
(``logits / T + bias . descriptors``, so a bias moves play by the same
amount at any temperature), then the style weights.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net, bga_live, personas  # noqa: E402
from .personas import DESCRIPTORS, Persona  # noqa: E402
from .search_arena import BREAKDOWN, ROUND_TABLES_MAX, load_field, opponent_act, seat_roles  # noqa: E402
from .trainer import STYLE_TERM_SHARE, STYLE_WEIGHT_MAX, acting_hand_slots, observe_rows, observe_threads, root_heads, sample_moves, step  # noqa: E402

# Deals: above search_arena's (950M on) and apart from each other, so the
# final pass never replays a deal the search selected on.
SEARCH_DEAL_BASE = 960_000_000
FINAL_DEAL_BASE = 980_000_000
STEPS_MAX = 64  # a game is about 18 decisions, a few more with extra turns
MEASURES = ("strength", *BREAKDOWN[:-1], "points", "stages", "discards")
# Bin edges per grid measure (a candidate's mean over its tables). Science
# and military span what a 3p champion field reaches; three stages is a
# day board finished.
GRID = (
    ("science", (4, 8, 13, 19, 26, 34)),
    ("military", (-2, 1, 4, 7, 10, 13)),
    ("stages", (0.75, 1.25, 1.75, 2.25, 2.75)),
)
TEMPERATURE_MIN = 0.05  # all but greedy; the plain network's genome
TEMPERATURE_MAX = 10.0
BIAS_MAX = 5.0  # +5 after the temperature makes a move kind nearly certain
INIT_TEMPERATURE = (0.2, 8.0)  # log-uniform between
INIT_ACTIVE_SHARE = 0.3  # chance that a first-generation genome biases each descriptor
INIT_BIAS_SD = 1.0
MUTATE_SHARE = 0.3  # chance that a mutation moves each bias or style weight
MUTATE_LOG_TEMPERATURE_SD = 0.3
MUTATE_BIAS_SD = 0.5
MUTATE_STYLE_SD = 0.3
# Measures `match` compares with BGA, and the BGA columns that make each.
BGA_COLUMNS = {
    "civilian": ("VP from Civilian Structures",),
    "military": ("VP from Military Conflicts (Victory)", "VP from Military Conflicts (Defeat)"),
    "treasury": ("VP from Treasury Contents",),
    "science": ("VP from Scientific Structures",),
    "commercial": ("VP from Commercial Structures", "VP from Guilds"),  # BREAKDOWN counts guilds here
    "wonder": ("VP from Wonder",),
    "stages": ("Constructed stages of the Wonder",),
    "discards": ("Cards discarded",),
}
QUANTILES = np.linspace(0.005, 0.995, 100)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "search":
        search(args)
    else:
        match(args)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.persona_archive")
    commands = ap.add_subparsers(dest="command", required=True)
    run = commands.add_parser("search", help="build the archive")
    run.add_argument("--model", required=True, help="the network every persona plays")
    run.add_argument("--opponent", required=True, help="the other seats, in search_arena's --opponent syntax")
    run.add_argument("--players", type=int, default=3)
    run.add_argument("--wonder-sides", choices=("day", "night", "random"), default="day")
    run.add_argument("--candidates", type=int, default=32, help="genomes per generation")
    run.add_argument("--tables", type=int, default=32, help="games per candidate per generation")
    run.add_argument("--generations", type=int, default=1_000_000)
    run.add_argument("--minutes", type=float, default=20.0, help="search budget; the final pass runs after it")
    run.add_argument("--strength-min", type=float, default=30.0, help="rank score x 100 an elite must reach")
    run.add_argument("--final-tables", type=int, default=256, help="games per elite in the final pass")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", required=True, help="folder for archive.json, elites.npz and personas/")
    run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    pick = commands.add_parser("match", help="pick the field closest to BGA's players")
    pick.add_argument("archive", help="a search's --out folder")
    pick.add_argument("--bga", required=True, help="folder holding <date>/7wonders_<players>.csv")
    pick.add_argument("--bga-live", help="also bga_watch's folder (holding tables/): finished live base-game tables, read as they are now")
    pick.add_argument("--bga-live-only", action="store_true", help="match the live tables alone, without --bga's top players")
    pick.add_argument("--elo-min", type=int, default=0, help="live tables whose every player is rated at least this")
    pick.add_argument("--players", type=int, default=3)
    pick.add_argument("--size", type=int, default=6, help="field entries, repeats allowed")
    args = ap.parse_args(argv)
    if args.command == "search":
        assert args.candidates > 0, "--candidates must be positive"
        assert 0 < args.tables <= ROUND_TABLES_MAX, f"--tables must be in 1..{ROUND_TABLES_MAX}"
        assert args.final_tables >= args.tables, "--final-tables below --tables measures elites worse than the search did"
    else:
        assert args.size > 0, "--size must be positive"
    return args


def search(args) -> None:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = action_net.load(args.model).to(args.device)
    field = load_field(args.opponent, args.device)
    width = 1 + len(DESCRIPTORS) + model.config.get("style", 0)
    elites: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}  # cell -> (genome, mean measures)
    deadline = time.perf_counter() + 60 * args.minutes
    deal = SEARCH_DEAL_BASE
    for generation in range(args.generations):
        if time.perf_counter() > deadline:
            break
        if elites:
            genomes = mutate(np.stack([genome for genome, _ in elites.values()]), args.candidates, rng)
        else:
            genomes = initial_genomes(args.candidates, width, rng)
        means = evaluate(args, model, field, genomes, args.tables, deal, rng).mean(1)
        deal += len(genomes) * args.tables
        added = sum(insert(elites, genome, row, args.strength_min) for genome, row in zip(genomes, means))
        strength = np.array([row[0] for _, row in elites.values()]) if elites else np.zeros(1)
        print(
            f"generation {generation}  added {added}  cells {len(elites)}"
            f"  strength best {strength.max():.1f} median {np.median(strength):.1f}"
            f"  candidates' strength {means[:, 0].mean():.1f}",
            flush=True,
        )
    final(args, model, field, [genome for genome, _ in elites.values()], width, rng, out)


def initial_genomes(count: int, width: int, rng) -> np.ndarray:
    """``count`` genomes: the plain network first, then random habits."""
    genomes = np.zeros((count, width))
    genomes[:, 0] = rng.uniform(*np.log(INIT_TEMPERATURE), size=count)
    bias = genomes[:, 1 : 1 + len(DESCRIPTORS)]
    bias[:] = rng.normal(0, INIT_BIAS_SD, bias.shape) * (rng.random(bias.shape) < INIT_ACTIVE_SHARE)
    style = genomes[:, 1 + len(DESCRIPTORS) :]
    style[:] = rng.uniform(0, STYLE_WEIGHT_MAX, style.shape) * (rng.random(style.shape) < STYLE_TERM_SHARE)
    genomes[0] = plain_genome(width)
    return clip(genomes)


def plain_genome(width: int) -> np.ndarray:
    genome = np.zeros(width)
    genome[0] = np.log(TEMPERATURE_MIN)
    return genome


def mutate(parents: np.ndarray, count: int, rng) -> np.ndarray:
    """``count`` children of parents drawn uniformly (MAP-Elites selection)."""
    children = parents[rng.integers(len(parents), size=count)].copy()
    children[:, 0] += rng.normal(0, MUTATE_LOG_TEMPERATURE_SD, count)
    rest = children[:, 1:]
    sd = np.full(rest.shape[1], MUTATE_STYLE_SD)
    sd[: len(DESCRIPTORS)] = MUTATE_BIAS_SD
    rest += rng.normal(0, 1, rest.shape) * sd * (rng.random(rest.shape) < MUTATE_SHARE)
    return clip(children)


def clip(genomes: np.ndarray) -> np.ndarray:
    genomes[:, 0] = np.clip(genomes[:, 0], np.log(TEMPERATURE_MIN), np.log(TEMPERATURE_MAX))
    genomes[:, 1 : 1 + len(DESCRIPTORS)] = np.clip(genomes[:, 1 : 1 + len(DESCRIPTORS)], -BIAS_MAX, BIAS_MAX)
    genomes[:, 1 + len(DESCRIPTORS) :] = np.clip(genomes[:, 1 + len(DESCRIPTORS) :], 0, STYLE_WEIGHT_MAX)
    return genomes


def cell(means: np.ndarray) -> tuple:
    return tuple(int(np.searchsorted(edges, means[MEASURES.index(name)], side="right")) for name, edges in GRID)


def insert(elites: dict, genome: np.ndarray, means: np.ndarray, strength_min: float) -> bool:
    """Keep ``genome`` if it reaches the floor and beats its cell's elite."""
    if means[0] < strength_min:
        return False
    key = cell(means)
    if key in elites and elites[key][1][0] >= means[0]:
        return False
    elites[key] = (genome, means)
    return True


def evaluate(args, model, field, genomes: np.ndarray, tables: int, deal: int, rng) -> np.ndarray:
    """Per genome and table, ``MEASURES`` for the persona's seat [K, tables, M].
    Candidate k's table t gets deal ``deal + k * tables + t``."""
    per_round = max(1, ROUND_TABLES_MAX // tables)
    blocks = [
        play_block(args, model, field, genomes[start : start + per_round], tables, deal + start * tables, rng)
        for start in range(0, len(genomes), per_round)
    ]
    return np.concatenate(blocks)


def play_block(args, model, field, genomes: np.ndarray, tables: int, deal: int, rng) -> np.ndarray:
    players = args.players
    count = len(genomes) * tables
    networks = [model, *field.networks()]
    venv = py7wonders.VecEnv(
        num_envs=count,
        players=players,
        seed=deal,
        wonder_sides=args.wonder_sides,
        canonical_payments=action_net.plays_canonical(model),
        pass_gain=any(action_net.uses_pass_gain(network) for network in networks),
        threads=observe_threads(),
    )
    hand_slots = max(acting_hand_slots(network) for network in networks)
    seat = (np.arange(count) % tables) % players
    roles = seat_roles(field, players, np.arange(count), seat)
    candidate = np.arange(count) // tables
    # The random bot's and sampled personas' draws depend only on the deals.
    bot_rng = np.random.default_rng(deal)
    measures = np.full((count, len(MEASURES)), np.nan)
    moves = np.zeros((count, 2))  # wonder stages, discards
    for _ in range(STEPS_MAX):
        live = np.isnan(measures[:, 0])
        if not live.any():
            break
        rows, seat_index = observe_rows(venv, None, half=False, hand_slots=hand_slots)
        choices = np.full(count * players, -1, np.int32)
        for style_index, style in enumerate(field.styles):
            theirs = np.nonzero(roles[seat_index] == style_index)[0]
            if len(theirs) > 0:
                choices[seat_index[theirs]] = opponent_act(style, venv, rows, seat_index, theirs, bot_rng)
        mine = np.nonzero(roles[seat_index] < 0)[0]
        if len(mine) > 0:
            table = seat_index[mine] // players
            pick, chosen = persona_act(model, genomes, rows.select(torch.from_numpy(mine)), candidate[table], rng)
            choices[seat_index[mine]] = pick
            # Tables re-dealt after their first game play on, uncounted.
            counted = live[table]
            np.add.at(moves, table[counted], chosen[counted][:, :2])
        done, rank_score, _ = step(venv, choices)
        finished = np.frombuffer(venv.finished_breakdowns(), np.int16).reshape(count, players, len(BREAKDOWN))
        for e in np.nonzero(done & live)[0]:
            measures[e] = [100 * rank_score[e, seat[e]], *finished[e, seat[e], :-1], finished[e, seat[e], -1], *moves[e]]
    assert not np.isnan(measures).any(), "a table did not finish"
    return measures.reshape(len(genomes), tables, len(MEASURES))


def persona_act(model, genomes: np.ndarray, rows, candidate: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Each row's move, sampled by its candidate's genome (``candidate``
    indexes ``genomes`` per row), and the chosen move's descriptors."""
    genome = genomes[candidate]
    style = genome[:, 1 + len(DESCRIPTORS) :]
    if style.shape[1] > 0:
        rows = rows.select(torch.arange(len(rows)))
        rows.obs = torch.cat([rows.obs, torch.from_numpy(style.astype(np.float32))], 1)
    logits = root_heads(model, rows)[0]
    counts, offsets = rows.counts.numpy(), rows.offsets.numpy()
    row_of_move = np.repeat(np.arange(len(rows)), counts)
    descriptors = personas.descriptors(rows.action_features.float().numpy())
    temperature = np.exp(genome[row_of_move, 0])
    bias = genome[row_of_move, 1 : 1 + len(DESCRIPTORS)]
    scaled = logits / temperature + (descriptors * bias).sum(1)
    pick = sample_moves(scaled, counts, offsets, 1.0, rng)
    return pick, descriptors[offsets + pick]


def to_persona(genome: np.ndarray, model) -> Persona:
    temperature = float(np.exp(genome[0]))
    style = genome[1 + len(DESCRIPTORS) :]
    return Persona(model, temperature, genome[1 : 1 + len(DESCRIPTORS)] * temperature, style if len(style) else None)


def final(args, model, field, genomes: list[np.ndarray], width: int, rng, out: Path) -> None:
    """Replay the elites and the plain network on fresh deals, re-cell them
    and save what still clears the floor."""
    genomes = np.stack([plain_genome(width), *genomes])
    measures = evaluate(args, model, field, genomes, args.final_tables, FINAL_DEAL_BASE, rng)
    means = measures.mean(1)
    kept: dict[tuple, int] = {}
    for index in range(1, len(genomes)):
        key = cell(means[index])
        if means[index, 0] >= args.strength_min and (key not in kept or means[kept[key], 0] < means[index, 0]):
            kept[key] = index
    chosen = [0, *sorted(kept.values(), key=lambda i: cell(means[i]))]
    names = ["plain", *("-".join(f"{name}{bin_}" for (name, _), bin_ in zip(GRID, cell(means[i]))) for i in chosen[1:])]
    shutil.copyfile(args.model, out / "model.pt")
    (out / "personas").mkdir(exist_ok=True)
    entries = []
    for name, index in zip(names, chosen):
        summary = {measure: round(float(value), 2) for measure, value in zip(MEASURES, means[index])}
        spec = personas.to_spec(to_persona(genomes[index], model), "../model.pt", note=json.dumps(summary))
        (out / "personas" / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")
        entries.append({"name": name, **summary})
    print(f"final: {len(chosen) - 1} of {len(genomes) - 1} elites kept, {args.final_tables} tables each")
    for entry in entries:
        print("  " + "  ".join(f"{key} {value}" for key, value in entry.items()), flush=True)
    meta = {"players": args.players, "opponent": args.opponent, "model": args.model, "measures": MEASURES, "elites": entries}
    (out / "archive.json").write_text(json.dumps(meta, indent=1) + "\n")
    np.savez(out / "elites.npz", names=np.array(names), measures=measures[chosen].astype(np.float32))


def match(args) -> None:
    archive = Path(args.archive)
    data = np.load(archive / "elites.npz")
    names, measures = list(data["names"]), data["measures"]
    columns = [MEASURES.index(name) for name in BGA_COLUMNS]
    games = load_bga(Path(args.bga), args.players)
    if args.bga_live:
        live, report = bga_live.load_seats(Path(args.bga_live), args.players, args.elo_min)
        print(report)
        games = live if args.bga_live_only else np.concatenate([games, live])
    scale = games.std(0)
    assert (scale > 0).all(), "a BGA measure does not vary"
    chosen: list[int] = []
    for _ in range(args.size):
        costs = [distance(pooled(measures, [*chosen, e], columns), games, scale).mean() for e in range(len(names))]
        chosen.append(int(np.argmin(costs)))
    plain = measures[names.index("plain")][:, columns]
    field = pooled(measures, chosen, columns)
    print(f"BGA {args.players}p: {len(games)} seats; field of {args.size} from {len(names)} personas")
    print(f"  {'measure':<11} {'BGA':>6} {'plain':>6} {'field':>6}   W1/sd plain  field")
    for j, name in enumerate(BGA_COLUMNS):
        a, b = distance(plain, games, scale)[j], distance(field, games, scale)[j]
        print(f"  {name:<11} {games[:, j].mean():6.1f} {plain[:, j].mean():6.1f} {field[:, j].mean():6.1f}   {a:11.3f}  {b:5.3f}")
    print(f"  mean W1/sd: plain {distance(plain, games, scale).mean():.3f}, field {distance(field, games, scale).mean():.3f}")
    folder = archive.resolve() / "personas"
    print("mix:" + "|".join(f"persona:{folder / names[e]}.json" for e in chosen))


def pooled(measures: np.ndarray, chosen: list[int], columns: list[int]) -> np.ndarray:
    return np.concatenate([measures[e][:, columns] for e in chosen])


def distance(sample: np.ndarray, games: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per measure, Wasserstein-1 between ``sample`` and ``games`` over the
    BGA spread, from matched quantiles."""
    return np.abs(np.quantile(sample, QUANTILES, axis=0) - np.quantile(games, QUANTILES, axis=0)).mean(0) / scale


def load_bga(folder: Path, players: int) -> np.ndarray:
    """Every seat of every BGA game at ``players`` [N, len(BGA_COLUMNS)]."""
    paths = sorted(folder.glob(f"*/7wonders_{players}.csv"))
    assert paths, f"no 7wonders_{players}.csv under {folder}"
    rows = []
    for path in paths:
        with path.open(newline="") as handle:
            for record in csv.DictReader(handle):
                record = {key.strip(): value for key, value in record.items() if key}
                if not record.get("Place"):
                    continue  # the blank row between games
                rows.append([sum(float(record[column]) for column in columns) for columns in BGA_COLUMNS.values()])
    return np.array(rows)


if __name__ == "__main__":
    main()
