"""How closely a simulated field plays like real BGA tables.

    cd python && uv run python -m py7wonders_ml.fidelity \\
        --field ../checkpoints_hub/people-b/best.pt@0.3 --players 4 --tables 400

Every seat is played by the field (``search_arena``'s ``--opponent`` forms,
so a ``mix:`` seats several models in turn). Tables are dealt from the
search arena's deals. The real group's share of Night seats is played on
Night tables, the rest on Day tables, since side decides the stages'
timing (VecEnv draws sides per table, not per seat at a chosen share).
Each seat is measured as
``bga_eda`` measures a real one, and each measure is compared with the
targets' group by W1/sd: the mean gap between the two quantile functions,
over the real spread (docs/roadmap.md, Phase 1a "Fidelity"). ``--group``
picks the group, e.g. ``4p/elo1500-1600``; by default it is the player count.

The engine scores guilds with the commercial cards, so the simulated
``points_commercial`` holds both, and the real side is reported as their
sum's mean only (the targets keep no joint quantiles). ``won`` is
reported by mean, not W1.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net  # noqa: E402
from .bga_eda import AGES, CATEGORIES, COLOURS, QUANTILES  # noqa: E402
from .personas import DESCRIPTORS, descriptors  # noqa: E402
from .search_arena import BREAKDOWN, DEAL_BASE, ROUND_TABLES_MAX, load_field, opponent_act  # noqa: E402
from .trainer import acting_hand_slots, observe_rows, observe_threads, step  # noqa: E402

STEPS_MAX = 64  # a game is 18 turns plus a few extra ones
TURNS_PER_AGE = 6
TARGETS_DEFAULT = Path(__file__).resolve().parents[2] / "bench" / "fidelity-base-v2.json"
CARD_AGE = {index: age for index, _name, age, _colour, _effects in py7wonders.catalog()[0]}
CARD_COLOUR = {index: colour for index, _name, _age, colour, _effects in py7wonders.catalog()[0]}
# Measures by mean only: binary, or without matching real quantiles.
MEAN_ONLY = ("won", "night", "points_commercial")
WONDER = DESCRIPTORS.index("wonder")
DISCARD = DESCRIPTORS.index("discard")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--field", required=True, help="who plays every seat (search_arena --opponent forms)")
    ap.add_argument("--players", type=int, required=True)
    ap.add_argument("--tables", type=int, default=400)
    ap.add_argument("--targets", default=str(TARGETS_DEFAULT), help="bga_eda's output")
    ap.add_argument("--group", default=None, help="the targets' group (default: NNp)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default=None, help="also write the comparison here")
    args = ap.parse_args(argv)
    assert 0 < args.tables <= ROUND_TABLES_MAX, f"--tables is 1 to {ROUND_TABLES_MAX}"
    targets = json.loads(Path(args.targets).read_text())
    group = args.group or f"{args.players}p"
    assert group in targets["groups"], f"no group {group} in {args.targets}"
    field = load_field(args.field, args.device)
    night_tables = round(targets["groups"][group]["night"]["mean"] * args.tables)
    parts = [simulate(field, args.players, count, sides) for count, sides in ((night_tables, "night"), (args.tables - night_tables, "day")) if count > 0]
    seats = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    rows = compare(seats, targets["groups"][group])
    report(args, group, targets["groups"][group]["seats"], rows)
    if args.json:
        Path(args.json).write_text(json.dumps({"field": args.field, "players": args.players, "tables": args.tables, "group": group, "rows": rows}, indent=1) + "\n")


def simulate(field, players: int, tables: int, sides: str) -> dict[str, np.ndarray]:
    """Play ``tables`` first games with the field in every seat, every board
    on ``sides``; per measure, one value per seat."""
    networks = field.networks()
    venv = py7wonders.VecEnv(
        num_envs=tables,
        players=players,
        seed=DEAL_BASE,
        wonder_sides=sides,
        canonical_payments=any(action_net.plays_canonical(network) for network in networks),
        pass_gain=any(action_net.uses_pass_gain(network) for network in networks),
        threads=observe_threads(),
    )
    hand_slots = max((acting_hand_slots(network) for network in networks), default=0)
    seat_count = tables * players
    # The mix's entries take the seats in turn, so each plays an equal share.
    roles = field.seats[np.arange(seat_count) % len(field.seats)]
    bot_rng = np.random.default_rng(DEAL_BASE)
    counts = {f"cards_{colour}_age{age}": np.zeros(seat_count) for colour in COLOURS for age in AGES}
    counts.update({f"{kind}_age{age}": np.zeros(seat_count) for kind in ("discard", "wonder") for age in AGES})
    turn = np.full(tables, -1)
    finished = np.zeros((tables, players, len(BREAKDOWN)))
    scores = np.full((tables, players), np.nan)
    rank_scores = np.zeros((tables, players))
    for _ in range(STEPS_MAX):
        live = np.isnan(scores[:, 0])
        if not live.any():
            break
        rows, seat_index = observe_rows(venv, None, half=False, hand_slots=hand_slots)
        choices = np.full(seat_count, -1, np.int32)
        for style_index, style in enumerate(field.styles):
            theirs = np.nonzero(roles[seat_index] == style_index)[0]
            if len(theirs) > 0:
                choices[seat_index[theirs]] = opponent_act(style, venv, rows, seat_index, theirs, bot_rng)
        # A turn every seat plays; Babylon's extra turn and Halikarnassos'
        # discard build are played by one seat and stay in the same age.
        acting = np.bincount(seat_index // players, minlength=tables)
        turn += acting == players
        count_moves(rows, seat_index, choices, players, turn, live, counts)
        done, rank_score, final = step(venv, choices)
        breakdowns = np.frombuffer(venv.finished_breakdowns(), np.int16).reshape(tables, players, len(BREAKDOWN))
        first = done & live
        finished[first] = breakdowns[first]
        scores[first] = final[first]
        rank_scores[first] = rank_score[first]
    assert not np.isnan(scores).any(), "a table did not finish"
    seats = measures(finished, scores, rank_scores, counts)
    seats["night"] = np.full(seat_count, float(sides == "night"))
    return seats


def count_moves(rows, seat_index, choices, players, turn, live, counts) -> None:
    """Add each chosen move of a table's first game to ``counts``: a build
    by its card's colour and age, a discard or stage by the turn's age."""
    picks = rows.offsets.numpy() + choices[seat_index]
    kinds = descriptors(rows.action_features[picks].float().numpy())
    cards = rows.action_ids.numpy()[picks] - 1
    for row, seat in enumerate(seat_index):
        table = seat // players
        if not live[table]:
            continue
        age = min(int(turn[table]) // TURNS_PER_AGE + 1, AGES[-1])
        if kinds[row, WONDER]:
            counts[f"wonder_age{age}"][seat] += 1
        elif kinds[row, DISCARD]:
            counts[f"discard_age{age}"][seat] += 1
        else:
            card = int(cards[row])
            counts[f"cards_{CARD_COLOUR[card]}_age{CARD_AGE[card]}"][seat] += 1


def measures(finished, scores, rank_scores, counts) -> dict[str, np.ndarray]:
    """The seats' measures under ``bga_eda``'s names."""
    out = {f"points_{name}": finished[:, :, i].ravel() for i, name in enumerate(BREAKDOWN[:-1])}
    out["points_total"] = scores.ravel()
    out["points_relative"] = (scores - scores.mean(1, keepdims=True)).ravel()
    # Beat every other seat, ties broken as the engine breaks them.
    out["won"] = (rank_scores.ravel() == 1.0).astype(float)
    out.update(counts)
    return out


def compare(seats: dict[str, np.ndarray], real: dict) -> list[dict]:
    """Per measure: real and simulated mean, and W1/sd where it applies."""
    rows = []
    for key, target in real.items():
        if key == "seats" or key not in seats:
            continue
        simulated = seats[key]
        row = {"measure": key, "real": target["mean"], "simulated": round(float(simulated.mean()), 3), "w1_sd": None}
        if key == "points_commercial":
            row["real"] = round(target["mean"] + real["points_guild"]["mean"], 3)
        elif key not in MEAN_ONLY and target["sd"] > 0:
            # Inner quantiles only: the extremes are single games.
            ours = np.quantile(simulated, QUANTILES)[1:-1]
            theirs = np.array(target["quantiles"])[1:-1]
            row["w1_sd"] = round(float(np.abs(ours - theirs).mean() / target["sd"]), 3)
        rows.append(row)
    return rows


def report(args, group: str, real_seats: int, rows: list[dict]) -> None:
    print(f"fidelity: {args.field} at {args.players}p, {args.tables} tables, against {group} ({real_seats} real seats)")
    print(f"  {'measure':<20} {'real':>7} {'sim':>7}  W1/sd")
    for row in rows:
        w1 = "" if row["w1_sd"] is None else f"{row['w1_sd']:.3f}"
        print(f"  {row['measure']:<20} {row['real']:7.2f} {row['simulated']:7.2f}  {w1}")
    scored = [row["w1_sd"] for row in rows if row["w1_sd"] is not None]
    points = [row["w1_sd"] for row in rows if row["w1_sd"] is not None and row["measure"].startswith("points_")]
    print(f"  mean W1/sd: all {np.mean(scored):.3f} ({len(scored)} measures), points {np.mean(points):.3f}")


if __name__ == "__main__":
    main()
