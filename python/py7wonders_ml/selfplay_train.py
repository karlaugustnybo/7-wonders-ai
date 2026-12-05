"""REINFORCE/A2C training loop for self-play (Phase 12).

Trains a PolicyValueNetwork via self-play:
1. Play N games with the current network (exploration via temperature sampling).
2. Compute advantages from final rewards.
3. Update policy (REINFORCE) and value (MSE) heads.
4. Repeat.

The deliverable (spec Phase 12): "Neural agent clearly outperforms random baseline."
Evaluation is in `evaluate.py`.
"""

import argparse
import time
import os

import numpy as np
import torch
import torch.nn.functional as F

from .env_utils import expansion_label, make_env
from .model import PolicyValueNetwork
from .selfplay import collect_self_play_batch
from .evaluate import evaluate_agent


def build_legal_mask_batch(num_legal: list[int], max_actions: int, device: torch.device):
    batch = len(num_legal)
    mask = torch.zeros(batch, max_actions, dtype=torch.bool, device=device)
    for i, n in enumerate(num_legal):
        mask[i, :n] = True
    return mask


def load_compatible_state_dict(model: PolicyValueNetwork, state_dict: dict | None):
    """Load a state dict into ``model`` copying only tensors with matching shapes.

    This is used by curriculum training (Phase 22) to transfer a checkpoint
    between stages. Layers whose shape changed (e.g. if the observation size
    differs across expansion configurations) are skipped so the new stage keeps
    a valid initialization for those layers while retaining the rest.
    """
    if state_dict is None:
        return
    own = model.state_dict()
    compatible = {}
    for k, v in state_dict.items():
        if k in own and own[k].shape == v.shape:
            compatible[k] = v
    model.load_state_dict(compatible, strict=False)


def self_play_update(
    model: PolicyValueNetwork,
    optimizer: torch.optim.Optimizer,
    *,
    players: int,
    games_per_iter: int,
    base_seed: int,
    device: torch.device,
    temperature: float,
    value_loss_weight: float,
    entropy_weight: float,
    max_actions: int,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Run one self-play iteration: collect a batch and take a gradient step.

    Returns a dict of metrics for this iteration. Used by ``train_self_play``
    and the curriculum "mixed" stage (Phase 22) which varies the expansion
    configuration per iteration.
    """
    model.eval()
    t0 = time.time()

    batch = collect_self_play_batch(
        model,
        num_games=games_per_iter,
        players=players,
        base_seed=base_seed,
        device=device,
        explore=True,
        temperature=temperature,
        leaders=leaders,
        cities=cities,
        armada=armada,
        edifice=edifice,
        babel=babel,
    )

    t1 = time.time()

    # Prepare training tensors
    n = len(batch["observations"])
    obs = torch.from_numpy(batch["observations"]).to(device)
    actions = torch.from_numpy(batch["actions"]).to(device)
    num_legal = batch["num_legal"]
    returns = torch.from_numpy(batch["returns"]).to(device)
    legal_mask = build_legal_mask_batch(num_legal, max_actions, device)

    # Normalise returns (advantage)
    returns_mean = returns.mean()
    returns_std = returns.std().clamp(min=1e-6)
    advantages = (returns - returns_mean) / returns_std

    # Train
    model.train()
    optimizer.zero_grad()

    logits, values = model(obs)
    logits = logits.masked_fill(~legal_mask, -1e9)
    log_probs = F.log_softmax(logits, dim=-1)

    policy_loss = -(log_probs.gather(1, actions.unsqueeze(1)).squeeze(1) * advantages).mean()
    value_loss = F.mse_loss(values, returns)

    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1).mean()
    entropy_loss = -entropy

    loss = policy_loss + value_loss_weight * value_loss + entropy_weight * entropy_loss

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    t2 = time.time()

    return {
        "decisions": n,
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "avg_score": float(batch["returns"].mean()),
        "avg_value": float(batch["values"].mean()),
        "collect_time": t1 - t0,
        "train_time": t2 - t1,
    }


def train_self_play(
    players: int = 7,
    games_per_iter: int = 32,
    iterations: int = 50,
    lr: float = 1e-3,
    max_actions: int = 512,
    hidden: int = 256,
    temperature: float = 1.0,
    temp_decay: float = 0.98,
    min_temperature: float = 0.3,
    value_loss_weight: float = 0.1,
    entropy_weight: float = 0.01,
    eval_every: int = 10,
    eval_games: int = 50,
    device: torch.device | None = None,
    seed: int = 0,
    checkpoint_dir: str = "checkpoints",
    init_state_dict: dict | None = None,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Self-play training loop with REINFORCE + value head.

    Args:
        init_state_dict: Optional model state dict to initialise from (used by
            the curriculum trainer to warm-start a stage from the previous one).
            Only parameters with matching shapes are transferred.
        leaders, cities, armada, edifice, babel: expansion flags forwarded to
            the self-play environment when enabled.
    """
    device = device or torch.device("cpu")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Size the model dynamically from the env's schema instead of hardcoding
    # 369: expansion configs use the v2 observation tensor (510 floats).
    sample_env = make_env(
        players=players, seed=0,
        leaders=leaders, cities=cities, armada=armada,
        edifice=edifice, babel=babel,
    )
    obs_size = sample_env.observation_size_current()
    model = PolicyValueNetwork(
        obs_size=obs_size, max_actions=max_actions, hidden=hidden
    ).to(device)
    load_compatible_state_dict(model, init_state_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    label = expansion_label(leaders, cities, armada, edifice, babel)
    print(f"Self-play training: {iterations} iterations, {games_per_iter} games/iter")
    print(f"Players: {players}, Config: {label}, Temperature: {temperature} (decay {temp_decay})")
    print(f"Observation size: {obs_size}, max actions: {max_actions}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    best_win_rate = 0.0
    current_temp = temperature

    for it in range(1, iterations + 1):
        metrics = self_play_update(
            model,
            optimizer,
            players=players,
            games_per_iter=games_per_iter,
            base_seed=seed + it * 100000,
            device=device,
            temperature=current_temp,
            value_loss_weight=value_loss_weight,
            entropy_weight=entropy_weight,
            max_actions=max_actions,
            leaders=leaders,
            cities=cities,
            armada=armada,
            edifice=edifice,
            babel=babel,
        )

        # Decay temperature
        current_temp = max(current_temp * temp_decay, min_temperature)

        print(
            f"Iter {it:3d}/{iterations} | "
            f"games={games_per_iter} "
            f"decisions={metrics['decisions']} "
            f"temp={current_temp:.2f} | "
            f"policy={metrics['policy_loss']:.4f} "
            f"value={metrics['value_loss']:.4f} "
            f"entropy={metrics['entropy']:.4f} | "
            f"avg_score={metrics['avg_score']:.1f} "
            f"collect={metrics['collect_time']:.1f}s "
            f"train={metrics['train_time']:.1f}s"
        )

        # Periodic evaluation
        if it % eval_every == 0 or it == iterations:
            print(f"\n--- Evaluation at iteration {it} ---")
            win_rate, avg_rank, avg_score_eval = evaluate_agent(
                model, players=players, num_games=eval_games,
                seed=seed + 999999, device=device,
                leaders=leaders, cities=cities, armada=armada,
                edifice=edifice, babel=babel,
            )
            print(
                f"vs random: win_rate={win_rate:.3f} "
                f"avg_rank={avg_rank:.2f} "
                f"avg_score={avg_score_eval:.1f}"
            )

            if win_rate > best_win_rate:
                best_win_rate = win_rate
                ckpt_path = os.path.join(checkpoint_dir, "best_model.pt")
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "obs_size": model.obs_size,
                    "max_actions": model.max_actions,
                    "iteration": it,
                    "win_rate": win_rate,
                    "avg_rank": avg_rank,
                    "avg_score": avg_score_eval,
                    "config": expansion_label(leaders, cities, armada, edifice, babel),
                }, ckpt_path)
                print(f"  New best! Saved to {ckpt_path}")
            print()

    # Save final model
    final_path = os.path.join(checkpoint_dir, "final_model.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "obs_size": model.obs_size,
        "max_actions": model.max_actions,
        "iteration": iterations,
        "config": expansion_label(leaders, cities, armada, edifice, babel),
    }, final_path)
    print(f"Final model saved to {final_path}")
    print(f"Best win rate vs random: {best_win_rate:.3f}")

    return model


def main():
    from .resources import apply_limits

    apply_limits()  # 2 cores, 4 GB: see AGENTS.md
    parser = argparse.ArgumentParser(description="7 Wonders self-play training")
    parser.add_argument("--players", type=int, default=7)
    parser.add_argument("--games-per-iter", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--temp-decay", type=float, default=0.98)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-games", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--leaders", action="store_true", help="Enable Leaders expansion")
    parser.add_argument("--cities", action="store_true", help="Enable Cities expansion")
    parser.add_argument("--armada", action="store_true", help="Enable Armada expansion")
    parser.add_argument("--edifice", action="store_true", help="Enable Edifice expansion")
    parser.add_argument("--babel", action="store_true", help="Enable Babel expansion")
    args = parser.parse_args()

    model = train_self_play(
        players=args.players,
        games_per_iter=args.games_per_iter,
        iterations=args.iterations,
        lr=args.lr,
        temperature=args.temperature,
        temp_decay=args.temp_decay,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        leaders=args.leaders,
        cities=args.cities,
        armada=args.armada,
        edifice=args.edifice,
        babel=args.babel,
    )


if __name__ == "__main__":
    main()
