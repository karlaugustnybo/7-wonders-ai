# 7 Wonders AI

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/karlaugustnybo/7-wonders-ai/blob/main/notebooks/7wonders_ml.py)
[![Train on molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/karlaugustnybo/7-wonders-ai/blob/main/notebooks/train_molab.py)

A Rust implementation of the 7 Wonders board game rules engine, simulator, and
AI platform. Implements the base game (3–7 players) plus all five expansions —
Leaders, Cities, Armada, Edifice, and Babel — with deterministic simulation,
payment/economy resolution, simultaneous action selection, full Ages I–III
lifecycle, and civilian/science/military/coin scoring.

## Status

**v0.3 — Expansion Engine**: complete rules engine with all 6 expansions, baseline agents,
deterministic simulation, Python bindings with expansion support, ML training infrastructure
(curriculum, interpretability, strategy discovery, report generation).

- 82 Rust tests pass across all crates.
- 21 Python binding tests pass.
- Clippy clean (no warnings).
- All expansion combinations tested (10k-game stress test + 8-combo expansion stress test).
- ~14,500 games/sec (base, 7 players) / ~15,200 games/sec (all expansions, 7 players), single core, Second Edition rules; see BENCHMARK.md.
- Action-scoring policy trained on molab (`notebooks/train_molab.py`); imitation alone reaches heuristic parity (BENCHMARK.md).

## Quick Start

```sh
# Build and test
cargo test --all
cargo clippy --all-targets

# Run the benchmark (protocol, baselines and leaderboard: BENCHMARK.md)
cargo build --release -p simulator
./target/release/perf --quick
./target/release/benchmark --games 100000 --players 7
./target/release/benchmark --games 1000 --players 7 --leaders --cities --armada

# Differential testing (validates against C++ reference)
cargo run -p simulator --bin diff_test
```

## Python Setup

```sh
# Create .venv, install deps, and build the extension (rebuilds when Rust changes)
uv sync

# Run binding tests
uv run python python/test_bindings.py

# Launch the interactive ML notebook
uv run marimo edit notebooks/7wonders_ml.py
```

## Crates

| Crate | Description |
|-------|-------------|
| `engine` | Core rules: types, state, payment engine, action resolution, scoring, deterministic RNG, naval combat |
| `content` | Base + expansion card/wonder definitions (Leaders, Cities, Armada, Edifice, Babel) |
| `agents` | Baseline agents: `RandomAgent`, `GreedyAgent`, `HeuristicAgent` (with leader recruitment strategy) |
| `simulator` | Game runner, tournaments, benchmark binary, differential testing |
| `py7wonders` | Python bindings (PyO3/maturin) with expansion flag support and schema v1/v2 |

## Expansions

Expansions are enabled per-game via `ExpansionSet` flags on the `GameConfig`. Each
expansion layers additional cards, boards, and mechanics on top of the base
game; combinations are supported and tested.

```rust
let mut config = GameConfig::standard(7);
config.expansions.leaders = true;
config.expansions.cities = true;
config.expansions.armada = true;
config.starting_coins = 6; // Leaders requires 6 starting coins
```

In Python:

```python
env = py7wonders.SevenWondersEnv(
    players=7, seed=42,
    leaders=True, cities=True, armada=True,
    agents=["random"] * 7,
)
env.reset()
env.play()
result = env.result()
```

### Expansion Summary

| Expansion | Key Mechanics |
|-----------|--------------|
| **Leaders** (Phase 17) | 36 leader cards, leader draft, recruitment phase, leader effects, 2 wonders (Roma, Abu Simbel) |
| **Cities** (Phase 18) | 27 black cards, debt tokens, diplomacy, mask science, 3 guilds, 2 wonders (Petra, Byzantium) |
| **Armada** (Phase 19) | Fleet tracks, naval construction, global naval combat, boarding, 24 cards, 1 wonder (Siracusa) |
| **Edifice** (Phase 20) | 15 communal edifice cards, participation pawns, success/failure rewards, 2 wonders (Ur, Carthage) |
| **Babel** (Phase 21) | 24 Babel tiles, Great Projects, global rule modifications, participation tokens |

## Architecture

- **Deterministic**: xoshiro256** RNG with Lemire range method — same seed always produces the same game.
- **Payment engine**: max-flow over choice slots to determine resource producibility; enumerates all strategically distinct (left, right) purchase distributions.
- **Simultaneous resolution**: all players select actions, then all are validated and applied in a two-phase effect pipeline (structural effects first, then coin resolution against post-build state).
- **Declarative content**: card and wonder data is defined in code, easily adjustable.
- **Expansion content modules**: `content/src/leaders.rs`, `cities.rs`, `armada.rs`, `edifice.rs`, `babel.rs`.
- **Expansion engine support**: leader recruitment, naval combat, edifice participation, babel tiles, debt/diplomacy.
- **Python ML modules**: `model.py`, `train.py`, `selfplay.py`, `selfplay_train.py`, `evaluate.py`, `search.py`, `ismcts.py`, `curriculum.py`, `interpret.py`, `discovery.py`, `report.py`, `population.py`, `exploration.py`.
- **Schema versioning**: observation/action schema v1 (base, 369 floats) and v2 (expansion-aware, 510 floats).

## ML Training

The Python ML infrastructure supports:

- **Supervised bootstrap**: generate games with heuristic agents, train a policy network to imitate.
- **Self-play REINFORCE**: policy/value network trained through self-play with temperature decay.
- **Expansion curriculum**: progressive training across expansion combinations (base → leaders → cities → all).
- **MCTS**: perfect-information Monte Carlo Tree Search with neural leaf evaluation.
- **ISMCTS**: imperfect-information search prototype (Phase 16).
- **Self-play populations**: diverse checkpoint populations to reduce strategic collapse.
- **Interpretability**: decision recording, card value analysis, counterfactual analysis, strategy clustering.
- **Strategy discovery**: automated search for statistically meaningful feature-outcome relationships.

## Workspace Layout

```
crates/
  engine/     — rules engine (types, state, payment, actions, scoring, RNG, schema, military, edifice)
  content/    — card & wonder definitions (base + all expansions)
  agents/     — baseline agents (random, greedy, heuristic)
  simulator/  — game runner, tournament, benchmark, diff_test binaries
  py7wonders/ — Python bindings (PyO3/maturin)
docs/
  rules/      — saved expansion rulebooks
references/
  7wonders-cpp/references/ — C++ reference CSV data (for differential testing)
python/
  test_bindings.py — Python binding tests
  py7wonders_ml/   — ML training (data gen, model, train, self-play, MCTS, ISMCTS, analytics)
notebooks/
  7wonders_ml.py   — interactive ML evaluation notebook (marimo)
```

## Key Design Notes

- Coins for neighbour purchases go to the NEIGHBOUR; card/wonder coin costs go to the bank.
- Production is a per-turn capability — available once per round, refreshed next round, no carry-over.
- Science scoring: sum of squares of symbol counts plus 7 per complete set; wildcards assigned optimally.
- Deterministic RNG: xoshiro256** with Lemire range method.
- `PaymentPlan` uses `FreeReason` enum (`Paid`, `Chain`, `Wonder`, `Discard`).
- Effect application is two-phase per turn: structural phase first, then coin phase (`CoinsPer` resolved against post-build state).

## License

MIT
