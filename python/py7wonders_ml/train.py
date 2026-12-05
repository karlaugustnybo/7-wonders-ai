"""Training loop for supervised bootstrap (Phase 11).

Trains a PolicyNetwork to imitate the action selection from generated games.
Validates the full pipeline: data generation → tensor encoding → model training.

Usage:
    .venv/bin/python -m py7wonders_ml.train --games 200 --epochs 10
"""

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import play_and_collect
from .model import PolicyNetwork, PolicyValueNetwork


def build_legal_mask_batch(num_legal: list[int], max_actions: int) -> torch.Tensor:
    """Build a (batch, max_actions) boolean mask from per-sample legal counts."""
    batch = len(num_legal)
    mask = torch.zeros(batch, max_actions, dtype=torch.bool)
    for i, n in enumerate(num_legal):
        mask[i, :n] = True
    return mask


def train_policy(
    observations: np.ndarray,
    action_indices: np.ndarray,
    num_legal: list[int],
    rewards: np.ndarray,
    obs_size: int,
    max_actions: int = 512,
    hidden: int = 256,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    val_split: float = 0.1,
):
    """Train a policy network with cross-entropy loss."""
    n = len(observations)
    perm = np.random.permutation(n)
    val_n = max(1, int(n * val_split))
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]

    train_obs = torch.from_numpy(observations[train_idx])
    train_actions = torch.from_numpy(action_indices[train_idx])
    train_mask = build_legal_mask_batch(
        [num_legal[i] for i in train_idx], max_actions
    )
    val_obs = torch.from_numpy(observations[val_idx])
    val_actions = torch.from_numpy(action_indices[val_idx])
    val_mask = build_legal_mask_batch(
        [num_legal[i] for i in val_idx], max_actions
    )

    model = PolicyNetwork(obs_size, max_actions, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    print(f"Training data: {len(train_idx)} samples, val: {val_n}")
    print(f"Observation size: {obs_size}, max actions: {max_actions}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for start in range(0, len(train_idx), batch_size):
            end = min(start + batch_size, len(train_idx))
            batch_obs = train_obs[start:end]
            batch_actions = train_actions[start:end]
            batch_mask = train_mask[start:end]

            logits = model(batch_obs)
            # Mask illegal actions
            logits = logits.masked_fill(~batch_mask, float("-inf"))
            loss = loss_fn(logits, batch_actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * (end - start)
            preds = logits.argmax(dim=-1)
            train_correct += (preds == batch_actions).sum().item()
            train_total += end - start

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for start in range(0, val_n, batch_size):
                end = min(start + batch_size, val_n)
                batch_obs = val_obs[start:end]
                batch_actions = val_actions[start:end]
                batch_mask = val_mask[start:end]
                logits = model(batch_obs)
                logits = logits.masked_fill(~batch_mask, float("-inf"))
                loss = loss_fn(logits, batch_actions)
                val_loss += loss.item() * (end - start)
                preds = logits.argmax(dim=-1)
                val_correct += (preds == batch_actions).sum().item()
                val_total += end - start

        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train_loss={train_loss / train_total:.4f} "
            f"train_acc={train_correct / train_total:.3f} | "
            f"val_loss={val_loss / val_total:.4f} "
            f"val_acc={val_correct / val_total:.3f}"
        )

    return model


def train_policy_value(
    observations: np.ndarray,
    action_indices: np.ndarray,
    num_legal: list[int],
    rewards: np.ndarray,
    obs_size: int,
    max_actions: int = 512,
    hidden: int = 256,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    val_split: float = 0.1,
):
    """Train a policy+value network."""
    n = len(observations)
    perm = np.random.permutation(n)
    val_n = max(1, int(n * val_split))
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]

    train_obs = torch.from_numpy(observations[train_idx])
    train_actions = torch.from_numpy(action_indices[train_idx])
    train_rewards = torch.from_numpy(rewards[train_idx])
    train_mask = build_legal_mask_batch(
        [num_legal[i] for i in train_idx], max_actions
    )
    val_obs = torch.from_numpy(observations[val_idx])
    val_actions = torch.from_numpy(action_indices[val_idx])
    val_rewards = torch.from_numpy(rewards[val_idx])
    val_mask = build_legal_mask_batch(
        [num_legal[i] for i in val_idx], max_actions
    )

    model = PolicyValueNetwork(obs_size, max_actions, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"Training policy+value: {len(train_idx)} train, {val_n} val")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total = 0

        for start in range(0, len(train_idx), batch_size):
            end = min(start + batch_size, len(train_idx))
            batch_obs = train_obs[start:end]
            batch_actions = train_actions[start:end]
            batch_rewards = train_rewards[start:end]
            batch_mask = train_mask[start:end]

            logits, values = model(batch_obs)
            logits = logits.masked_fill(~batch_mask, float("-inf"))
            policy_loss = F.cross_entropy(logits, batch_actions)
            value_loss = F.mse_loss(values, batch_rewards)
            loss = policy_loss + 0.01 * value_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * (end - start)
            total_policy_loss += policy_loss.item() * (end - start)
            total_value_loss += value_loss.item() * (end - start)
            total += end - start

        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"loss={total_loss / total:.4f} "
            f"policy={total_policy_loss / total:.4f} "
            f"value={total_value_loss / total:.6f}"
        )

    return model


def main():
    from .resources import apply_limits

    apply_limits()  # 2 cores, 4 GB: see AGENTS.md
    parser = argparse.ArgumentParser(description="7 Wonders supervised bootstrap")
    parser.add_argument("--games", type=int, default=200, help="Number of games to generate")
    parser.add_argument("--players", type=int, default=7, help="Players per game")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--max-actions", type=int, default=512, help="Max action space size")
    parser.add_argument("--mode", choices=["policy", "policy_value"], default="policy")
    parser.add_argument("--leaders", action="store_true", help="Enable Leaders expansion")
    parser.add_argument("--cities", action="store_true", help="Enable Cities expansion")
    parser.add_argument("--armada", action="store_true", help="Enable Armada expansion")
    parser.add_argument("--edifice", action="store_true", help="Enable Edifice expansion")
    parser.add_argument("--babel", action="store_true", help="Enable Babel expansion")
    args = parser.parse_args()

    print(f"Generating {args.games} games with {args.players} players...")
    t0 = time.time()
    data = play_and_collect(
        num_games=args.games,
        players=args.players,
        seed=args.seed,
        leaders=args.leaders,
        cities=args.cities,
        armada=args.armada,
        edifice=args.edifice,
        babel=args.babel,
    )
    obs = data["observations"]
    actions = data["action_indices"]
    num_legal = data["num_legal"]
    rewards = data["rewards"]
    obs_size = data["obs_size"]
    t1 = time.time()
    print(f"Generated {len(obs)} decisions in {t1 - t0:.1f}s")
    print(f"Observation shape: {obs.shape} (obs_size={obs_size})")
    print(f"Action indices range: [{actions.min()}, {actions.max()}]")
    print(f"Reward stats: mean={rewards.mean():.3f}, min={rewards.min():.3f}, max={rewards.max():.3f}")
    print()

    if args.mode == "policy":
        model = train_policy(
            obs, actions, num_legal, rewards,
            obs_size=obs_size,
            max_actions=args.max_actions,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
    else:
        model = train_policy_value(
            obs, actions, num_legal, rewards,
            obs_size=obs_size,
            max_actions=args.max_actions,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )

    print("\nSupervised bootstrap complete!")
    print(f"Final model: {sum(p.numel() for p in model.parameters()):,} parameters")


if __name__ == "__main__":
    main()
