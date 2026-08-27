# 7 Wonders AI — Build & Test Guide

## Prerequisites

- Rust toolchain (stable, >= 1.75). Install via `rustup`.
- On macOS if `cargo` is not on PATH, prepend the toolchain bin:
  ```
  export PATH="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin:$PATH"
  ```

## Build

```sh
cargo build                          # debug
cargo build --release                # optimized (LTO, codegen-units=1)
```

## Test

```sh
cargo test --all                     # all crates
cargo test -p engine                 # engine crate only
cargo test -p simulator              # simulator crate only (includes stress tests)
cargo test -p content                # content crate only
cargo test -p agents                 # agents crate only

# Test with expansions
cargo test -p simulator -- --test-threads=1
```

## Lint

```sh
cargo clippy --all-targets          # must be warning-free
cargo fmt --all -- --check          # formatting check
```

## Benchmark

```sh
cargo build --release -p simulator
./target/release/benchmark --games 100000 --players 7 --seed 1 --tournament-games 0
./target/release/benchmark --games 50000 --players 3 --seed 1 --tournament-games 0
./target/release/benchmark --games 1000 --players 7 --tournament-games 200  # with tournament
./target/release/benchmark --games 1000 --players 7 --leaders --cities
```

## Python Bindings

```sh
# Create venv and install maturin
python3 -m venv .venv
.venv/bin/pip install maturin

# Build and install the Python extension (PyO3)
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1  # needed for Python 3.14+
.venv/bin/maturin develop

# Run Python tests
.venv/bin/python python/test_bindings.py
```

Usage:

```python
import py7wonders

# Step-by-step
env = py7wonders.SevenWondersEnv(players=7, seed=42)
env.reset()
actions = env.legal_actions(player=0)
env.step(actions)  # one action per player
obs = env.observation(player=0)
result = env.result()

# Auto-play with built-in agents
env = py7wonders.SevenWondersEnv(players=7, seed=42, agents=["random"]*7)
env.play()
result = env.result()

# Batched environments for RL
batch = py7wonders.SevenWondersBatch(num_envs=64, players=7, seed=0, agents=["random"]*7)
batch.play()
results = batch.results()
```

## ML Training (Phase 11)

```sh
# Install PyTorch (CPU)
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Supervised bootstrap: generate games and train a policy network
PYTHONPATH=python .venv/bin/python -m py7wonders_ml.train --games 200 --players 7 --epochs 20 --mode policy

# Policy + value network
PYTHONPATH=python .venv/bin/python -m py7wonders_ml.train --games 200 --players 7 --epochs 20 --mode policy_value
```

## Self-Play Training (Phase 12)

```sh
# Train via self-play with REINFORCE + value head
cd python && ../.venv/bin/python -m py7wonders_ml.selfplay_train --players 3 --games-per-iter 16 --iterations 30 --eval-every 10 --eval-games 30

# Evaluate a checkpoint against random baseline
cd python && ../.venv/bin/python -c "
import torch
from py7wonders_ml.model import PolicyValueNetwork
from py7wonders_ml.evaluate import evaluate_neural_vs_baseline
model = PolicyValueNetwork(); model.load_state_dict(torch.load('checkpoints/best_model.pt', weights_only=False)['model_state_dict'])
r = evaluate_neural_vs_baseline(model, players=3, num_games=100, seed=999)
print(f'Win rate: {r[\"win_rate\"]:.3f}')
"
```

## Search Prototype (Phase 14)

```sh
# Evaluate MCTS (perfect info) vs neural vs random
cd python && ../.venv/bin/python -c "
import torch
from py7wonders_ml.model import PolicyValueNetwork
from py7wonders_ml.search import evaluate_mcts_vs_neural_vs_random
model = PolicyValueNetwork(); model.load_state_dict(torch.load('checkpoints/best_model.pt', weights_only=False)['model_state_dict'])
r = evaluate_mcts_vs_neural_vs_random(model, players=3, num_games=30, seed=777, mcts_simulations=50)
print(f'MCTS: {r[\"mcts_win_rate\"]:.3f}  Neural: {r[\"neural_win_rate\"]:.3f}  Random: {r[\"random_win_rate\"]:.3f}')
"
```

## Workspace Layout

```
crates/
  engine/     — rules engine (types, state, payment, actions, scoring, RNG, schema)
  content/    — base-game card & wonder definitions, deck builder
  agents/     — baseline agents (random, greedy, heuristic)
  simulator/  — game runner, tournament, benchmark binary
  py7wonders/ — Python bindings (PyO3/maturin)
docs/
  rules/      — saved expansion rulebooks (Leaders, Cities, Armada, Edifice, Babel)
  references.md — catalog of all rules sources
references/
  7wonders-cpp/ — C++ reference implementation (differential testing oracle)
python/
  test_bindings.py — Python binding smoke tests
  py7wonders_ml/   — ML training (data gen, model, train loop)
```

## Key Design Notes

- Coins for neighbor purchases go to the BANK, not the neighbor.
- Production is a capability — not consumed when paying.
- Science scoring: sum of squares of symbol counts (no per-set bonus); wildcards assigned optimally.
- Deterministic RNG: xoshiro256** with Lemire range method.
- `PaymentPlan` uses `FreeReason` enum (`Paid`, `Chain`, `Credit`).
- Effect application is two-phase per turn: structural phase first, then coin phase (`CoinsPer` resolved against post-build state).
