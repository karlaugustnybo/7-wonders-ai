"""Expansion curriculum training (Phase 22).

Trains a single policy/value network across progressively richer expansion
configurations, warm-starting each stage from the previous stage's checkpoint:

    base
    -> base + leaders
    -> base + cities
    -> base + leaders + cities
    -> base + all (leaders + cities + armada + edifice)
    -> mixed configurations (random subset per iteration)

Research question (spec Phase 22):

    "Does curriculum training produce a stronger universal policy than
     training on all expansion combinations from scratch?"

Each stage trains for ``iterations_per_stage`` self-play iterations, then the
model checkpoint is passed to the next stage. Metrics (win rate, average score)
are tracked per stage and a curriculum log is saved to disk.

Usage::

    PYTHONPATH=python .venv/bin/python -m py7wonders_ml.curriculum \
        --players 7 --games-per-stage 32 --iterations-per-stage 20 --eval-games 30
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from .env_utils import expansion_label
from .evaluate import evaluate_neural_vs_baseline
from .model import PolicyValueNetwork
from .selfplay_train import load_compatible_state_dict, self_play_update


# Stage definitions: (name, expansion flags). Stage 6 samples a random subset
# of expansions for each iteration ("mixed configurations", spec Phase 22).
CURRICULUM_STAGES = [
    ("base", {}),
    ("base+leaders", {"leaders": True}),
    ("base+cities", {"cities": True}),
    ("base+leaders+cities", {"leaders": True, "cities": True}),
    ("base+all", {"leaders": True, "cities": True, "armada": True, "edifice": True}),
    ("mixed", None),  # special: random configuration per iteration
]


def _sample_mixed_flags(rng: np.random.Generator) -> dict:
    """Sample a random expansion configuration for the mixed stage."""
    flag_names = ["leaders", "cities", "armada", "edifice"]
    # Always base; randomly include a non-empty subset of expansions so the
    # mixed stage sees a variety of configurations (sometimes base-only too).
    chosen = [f for f in flag_names if rng.random() < 0.5]
    return {f: True for f in chosen}


def train_curriculum(
    players: int = 7,
    games_per_stage: int = 32,
    iterations_per_stage: int = 20,
    eval_games: int = 30,
    device: torch.device | None = None,
    checkpoint_dir: str = "checkpoints/curriculum",
    seed: int = 0,
    lr: float = 1e-3,
    max_actions: int = 512,
    hidden: int = 256,
    temperature: float = 1.0,
    temp_decay: float = 0.98,
    min_temperature: float = 0.3,
    value_loss_weight: float = 0.1,
    entropy_weight: float = 0.01,
):
    """Progressive curriculum training across expansion combinations.

    Args:
        players: Number of players per game.
        games_per_stage: Self-play games collected per iteration in each stage.
        iterations_per_stage: Self-play iterations per stage.
        eval_games: Games used to evaluate each stage against the random baseline.
        checkpoint_dir: Where to store per-stage checkpoints and the log.
        seed: Base RNG seed.

    Returns:
        (model, log) where ``log`` is a list of per-stage metric dicts.
    """
    device = device or torch.device("cpu")
    os.makedirs(checkpoint_dir, exist_ok=True)

    model = PolicyValueNetwork(
        obs_size=369, max_actions=max_actions, hidden=hidden
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    log = []
    state_dict = None

    print(f"Curriculum training: {len(CURRICULUM_STAGES)} stages, "
          f"{iterations_per_stage} iters/stage, {games_per_stage} games/iter")
    print(f"Players: {players}, Eval games/stage: {eval_games}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    for stage_idx, (name, flags) in enumerate(CURRICULUM_STAGES, 1):
        stage_seed = seed + stage_idx * 1_000_000
        stage_dir = os.path.join(checkpoint_dir, f"stage{stage_idx}_{name}")
        os.makedirs(stage_dir, exist_ok=True)

        print(f"=== Stage {stage_idx}/{len(CURRICULUM_STAGES)}: {name} ===")

        # Warm-start from the previous stage.
        if state_dict is not None:
            load_compatible_state_dict(model, state_dict)
            print(f"  Warm-started from previous stage checkpoint")

        rng = np.random.default_rng(stage_seed)
        current_temp = temperature
        stage_t0 = time.time()

        for it in range(1, iterations_per_stage + 1):
            if flags is None:
                # Mixed stage: sample a random configuration this iteration.
                iter_flags = _sample_mixed_flags(rng)
            else:
                iter_flags = flags

            metrics = self_play_update(
                model,
                optimizer,
                players=players,
                games_per_iter=games_per_stage,
                base_seed=stage_seed + it * 100000,
                device=device,
                temperature=current_temp,
                value_loss_weight=value_loss_weight,
                entropy_weight=entropy_weight,
                max_actions=max_actions,
                **iter_flags,
            )
            current_temp = max(current_temp * temp_decay, min_temperature)

            iter_label = expansion_label(**iter_flags)
            print(
                f"  [{name}] iter {it:3d}/{iterations_per_stage} "
                f"cfg={iter_label:24s} "
                f"policy={metrics['policy_loss']:.4f} "
                f"value={metrics['value_loss']:.4f} "
                f"avg_score={metrics['avg_score']:.1f}"
            )

        stage_t1 = time.time()

        # Evaluate the stage's final model on its own configuration. For the
        # mixed stage, evaluate on the base+all configuration as a common
        # reference point (or base if expansions aren't available).
        if flags is None:
            eval_flags = {"leaders": True, "cities": True, "armada": True, "edifice": True}
        else:
            eval_flags = dict(flags)

        eval_result = evaluate_neural_vs_baseline(
            model,
            baseline="random",
            players=players,
            num_games=eval_games,
            seed=stage_seed + 999999,
            device=device,
            neural_seats=1,
            **eval_flags,
        )

        # Save this stage's checkpoint.
        ckpt_path = os.path.join(stage_dir, "model.pt")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "stage": stage_idx,
                "stage_name": name,
                **eval_result,
            },
            ckpt_path,
        )

        # Carry the model forward to the next stage.
        state_dict = {k: v.detach().clone() for k, v in model.state_dict().items()}

        stage_entry = {
            "stage_index": stage_idx,
            "stage_name": name,
            "eval_config": expansion_label(**eval_flags),
            "win_rate": eval_result["win_rate"],
            "avg_rank": eval_result["avg_rank"],
            "avg_score": eval_result["avg_score"],
            "games": eval_result["games"],
            "stage_time_s": stage_t1 - stage_t0,
        }
        log.append(stage_entry)

        print(
            f"  -> eval vs random: win_rate={eval_result['win_rate']:.3f} "
            f"avg_rank={eval_result['avg_rank']:.2f} "
            f"avg_score={eval_result['avg_score']:.1f} "
            f"({stage_t1 - stage_t0:.1f}s)"
        )
        print(f"  Saved checkpoint to {ckpt_path}")
        print()

    # Save the final universal model and the curriculum log.
    final_path = os.path.join(checkpoint_dir, "curriculum_model.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "stages": len(CURRICULUM_STAGES),
            "log": log,
        },
        final_path,
    )

    log_path = os.path.join(checkpoint_dir, "curriculum_log.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)

    print(f"Curriculum complete. Final model: {final_path}")
    print(f"Curriculum log: {log_path}")

    # Summary table.
    print("\n=== Curriculum summary ===")
    print(f"{'Stage':<22} {'WinRate':>8} {'AvgRank':>8} {'AvgScore':>9}")
    for entry in log:
        print(
            f"{entry['stage_name']:<22} "
            f"{entry['win_rate']:>8.3f} "
            f"{entry['avg_rank']:>8.2f} "
            f"{entry['avg_score']:>9.1f}"
        )

    return model, log


def main():
    from .resources import apply_limits

    apply_limits()  # 2 cores, 4 GB: see AGENTS.md
    parser = argparse.ArgumentParser(description="7 Wonders expansion curriculum training")
    parser.add_argument("--players", type=int, default=7)
    parser.add_argument("--games-per-stage", type=int, default=32)
    parser.add_argument("--iterations-per-stage", type=int, default=20)
    parser.add_argument("--eval-games", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/curriculum")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--temp-decay", type=float, default=0.98)
    args = parser.parse_args()

    train_curriculum(
        players=args.players,
        games_per_stage=args.games_per_stage,
        iterations_per_stage=args.iterations_per_stage,
        eval_games=args.eval_games,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        lr=args.lr,
        temperature=args.temperature,
        temp_decay=args.temp_decay,
    )


if __name__ == "__main__":
    main()
