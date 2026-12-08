# 7 Wonders AI — Build & Test Guide

## Training runs on molab, always

All model training runs on molab (https://molab.marimo.io, RTX Pro 6000)
through `notebooks/train_molab.py`, never on this machine. Push the code
first: the notebook clones the repo from GitHub at a chosen ref, builds the
engine, trains, and mirrors the checkpoints to Hugging Face. Local work stays
small: builds, tests, the speed benchmark, and judging downloaded checkpoints
with the strength arena. A few-iteration trainer smoke test locally is fine.

**Step by step, including browser quirks: `docs/molab.md`.** Read it before
driving molab.

molab wipes every file a program writes when its server stops (idle for
90 minutes, or the 12-hour session cap). So the notebook runs the trainer
under `py7wonders_ml.hub_sync`, which mirrors the run directory every ten
minutes, and once more on exit or Stop, to the private Hugging Face repo
`Hourglass4566/7-wonders-checkpoints`. Each run is a folder there:
`best.pt`, `latest.pt`, `train.log`, and `command.txt` with the commit.
`--init` takes a path inside that repo, e.g. `imitate-…/best.pt`.

Open a workspace copy of the notebook (a `/notebooks/nb_…` URL), not the
GitHub-synced entry, which runs as a temporary session. Its Secrets panel
holds `HF_TOKEN`, a fine-grained token with read/write on that repo only;
secrets are not copied when a notebook is forked. Fetch a run locally with
(the token is in `~/.cache/huggingface/token`):

```sh
uvx --from huggingface_hub hf download Hourglass4566/7-wonders-checkpoints \
    --include '<run>/*' --local-dir checkpoints_hub
```

## Resource budget (hard limit)

Every command an agent runs here, whether build, test, benchmark or training, may use
at most **2 CPU cores and 4 GB of memory**. The machine is shared; exceeding
this slows down or freezes everything else.

- Cargo is capped at 2 jobs in `.cargo/config.toml`. Don't override `-j`.
- Run one heavy process at a time: no parallel training runs, no training
  alongside a full benchmark.
- Python entry points call `py7wonders_ml.resources.apply_limits()` first.
  It caps torch and BLAS at 2 threads and aborts the process (exit 137) when
  its memory footprint passes 4 GB. Add the call to any new training or
  eval script, and keep DataLoader `num_workers=0`.
- **Watch hidden memory.** macOS compresses and swaps memory without
  warning, so RSS in Activity Monitor or `ps` can look fine while gigabytes
  sit in the compressor or swap. Measure the physical footprint instead:
  `resources.footprint_mb()`, `/usr/bin/time -l` ("peak memory footprint"),
  or `footprint <pid>`. Check `sysctl vm.swapusage` before and after a long
  run. Size replay buffers, batch sizes and MCTS trees to stay well under
  4 GB.

## Prerequisites

- Rust toolchain (stable, >= 1.85, edition 2024). Install via `rustup`.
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

See **BENCHMARK.md** for the protocol: speed with a correctness fingerprint,
and strength measured in a seat-rotated arena with a leaderboard.

```sh
cargo build --release -p simulator
./target/release/perf --quick                       # speed vs bench/perf-baseline.json
cd python && uv run python -m py7wonders_ml.benchmark strength --agent ckpt:PATH --suite quick
cd python && uv run python -m py7wonders_ml.benchmark leaderboard
```

The older `./target/release/benchmark --games N --players 7 [--leaders ...]`
still reports raw throughput for one configuration.

## Python Bindings

```sh
# Create .venv, install dev + ML deps, and build the PyO3 extension.
# uv rebuilds the extension automatically when crates/**/*.rs changes.
uv sync

# Run Python tests
uv run python python/test_bindings.py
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

## Training

One trainer, `python/py7wonders_ml/trainer.py`, trains the action-scoring
policy (`action_net.py`: each legal action is scored from its schema-v3
features and a card embedding, so the network never indexes action
*positions*). It plays on `VecEnv`, a batched Rust environment.

Run it on molab (see the top of this file). The notebook runs, in order:

```sh
# 1. Imitate the teacher, `--teacher tuned` by default (online DAgger).
python -m py7wonders_ml.trainer imitate --out checkpoints_action/imitate
# 2. PPO against teacher opponents and itself, from the imitation checkpoint.
python -m py7wonders_ml.trainer selfplay --init checkpoints_action/imitate/best.pt \
    --out checkpoints_action/ppo
```

`--device` defaults to CUDA when present. On molab the notebook sets
`PY7W_RESOURCE_LIMITS=off`, the only switch that lifts the 2-core/4 GB
watchdog; never set it on this machine.

Experimental trainer options, each zero-initialised on `--init` so a
checkpoint plays as before until it learns: `--memory` (read the hands this
seat held this age, `VecEnv.hands`), `--oracle` (value head sees every
hidden hand while training), `--belief-coef` (predict hidden hands),
`--pass-gain` (actions describe what the card gives the next holder),
`--shaping`, `--rnad`, `--restart-share` (Go-Exploit), `imitate
--teacher-ckpt` (distil a network), `exit --gumbel --halving
--rollout-sample`. `trainer search-arena ...` runs `search_arena` from the
queue; `python -m py7wonders_ml.soup OUT A B ...` averages checkpoints.
`trainer label` writes self-play positions labelled by a wide rollout search
to shards, and `trainer fit --data SHARDS...` trains on them for several
epochs (offline ExIt, `offline_exit.py`). `trainer value --policy MODEL`
trains a separate value net (`value_net.py`) on fresh greedy self-play
outcomes; search scores cut rollouts with it via `--value-model PATH`
(with `--rollout-depth`), and `selfplay --critic PATH` uses it, frozen, as
PPO's baseline in place of the value head (pair with a low `--gae-lambda`).

Both modes keep `best.pt` by quick-arena strength. Accept a model only after
the standard suite and `benchmark compare NEW BEST` says `A stronger` (see
BENCHMARK.md).

`VecEnv` exchanges whole batches as bytes for `np.frombuffer`, releases the
GIL while stepping, and re-deals finished tables. `observe` returns actions
back to back (no padding) and encodes only the seats a mask selects:

```python
venv = py7wonders.VecEnv(num_envs=64, players=7, seed=0)
counts, obs, features, ids = venv.observe(mask)   # mask: uint8 bytes per seat, or None for all
done, rank_score, scores = venv.step(choices.astype(np.int32).tobytes())  # -1 = seat sits out
```

`VecEnv(threads=N)` splits `observe` over N threads (the trainer passes
torch's capped count). Search forks determinized copies with
`venv.branch(...)` and stops finished ones with `branch.retire(tables)`.

The older positional-head scripts (`train.py`, `selfplay_train.py`,
`curriculum.py`, `search.py`) remain only because the notebook uses them.
Retired networks live in `legacy.py` so their checkpoints still load; their
trainers are archived in `.retired/`.

## Workspace Layout

```
crates/
  engine/     — rules engine (types, state, payment, actions, scoring, RNG, schema)
  content/    — base-game card & wonder definitions, deck builder
  agents/     — agents: random, greedy, heuristic, tuned (CEM-tuned weights), rollout (Monte Carlo search)
  simulator/  — game runner, tournament, benchmark binary
  py7wonders/ — Python bindings (PyO3/maturin)
bench/        — perf baseline + history, strength history, champion.pt (arena opponent; see BENCHMARK.md)
docs/
  rules/official/ — CANON: official rulebooks (2nd ed.; Babel 1st ed.), fetched by fetch.py
  rules/      — third-party rule summaries (mostly 1st ed.; orientation only)
  references.md — catalog of all rules sources
  molab.md    — runbook: training on molab, checkpoints via Hugging Face
references/
  7wonders-cpp/ — C++ reference implementation (differential testing oracle)
python/
  test_bindings.py — Python binding smoke tests
  py7wonders_ml/   — trainer.py + action_net.py (the model and its trainer),
                     benchmark.py (strength arena), resources.py (2-core/4 GB limits),
                     legacy.py (old checkpoint classes), older notebook modules
```

## Key Design Notes

- Coins for neighbour purchases go to the NEIGHBOUR; card/wonder coin costs go to the bank.
- Production is a per-turn capability — available once per round, refreshed next round, no carry-over.
- Science scoring: sum of squares of symbol counts plus 7 per complete set; wildcards assigned optimally.
- Deterministic RNG: xoshiro256** with Lemire range method.
- `PaymentPlan` uses `FreeReason` enum (`Paid`, `Chain`, `Wonder`, `Discard`).
- A seat with no legal actions sits a step out (Babylon's extra turn, Halikarnassos' discard build). `advance` takes exactly the acting seats; Python passes `None` for the others.
- Card and board data is Second Edition. Each base Wonder has Day and Night sides; `GameConfig.wonder_sides` picks them.
- Effect application is two-phase per turn: structural phase first, then coin phase (`CoinsPer` resolved against post-build state).
