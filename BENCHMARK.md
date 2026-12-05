# Benchmark

Two numbers drive this project: how fast the simulator is and how well the
model plays. Both have a fixed protocol, a committed baseline, and an
append-only history in `bench/`. Every change that claims to make either
better must show it here.

All runs respect the project budget: **2 CPU cores, 4 GB memory** (see
AGENTS.md).

## 1. Speed — `perf`

```sh
cargo build --release -p simulator
./target/release/perf --quick      # inner loop, ~10 s
./target/release/perf              # full suite, ~40 s; compares to bench/perf-baseline.json
./target/release/perf --only rollout
```

Single-threaded fixed workloads, median of 5 repeats:

| workload | what it stresses |
|---|---|
| `random/base/3p`, `random/base/7p` | core rules loop: setup, legal actions, payment, advance, scoring |
| `random/all/7p` | all five expansions on |
| `heuristic/base/7p` | legal-action enumeration plus agent evaluation |
| `rollout/base/7p` | MCTS shape: clone a mid-Age-I state and play it out |

Each workload also prints a **fingerprint**: a hash of scores, ranks and
decision counts of its first 200 games. Quick and full runs share it.

Rules:

- **Fingerprint `ok`**: outcomes are identical, so the speed delta counts.
- **Fingerprint `CHANGED`** (exit code 1): game semantics or RNG consumption
  changed. That is not an optimization. Revert it, or, for a deliberate rules
  fix that is tested on its own, rebaseline with
  `--write-baseline --accept-semantics-change` and say so in the commit.
- Noise is about ±3 % (see the `spread` column). Treat smaller deltas as zero;
  confirm a win with a full run.
- After a real improvement: `./target/release/perf --log --write-baseline`
  and commit `bench/perf-baseline.json` and `bench/perf-history.jsonl`.

Python binding throughput matters for training too:

```sh
cd python && uv run python -m py7wonders_ml.benchmark env-speed
```

## 2. Strength — the arena

```sh
cd python
uv run python -m py7wonders_ml.benchmark strength --agent ckpt:PATH --suite quick   # ~5 s smoke check
uv run python -m py7wonders_ml.benchmark strength --agent ckpt:PATH --name NAME --log
uv run python -m py7wonders_ml.benchmark leaderboard
uv run python -m py7wonders_ml.benchmark compare NEW_NAME OLD_NAME
```

Agent specs: `random`, `greedy`, `heuristic` (Rust baselines), `ckpt:PATH`
(any checkpoint architecture in this repo, played as greedy argmax), or
`py:module:factory` for anything else (MCTS, ensembles). A factory returns an
object with `act(env, player) -> index into env.legal_actions(player)`.

Protocol (`standard` suite, base game):

| suite | games | role |
|---|---|---|
| `3p-vs-heuristic` | 200 deals × 3 seats | headline |
| `7p-vs-heuristic` | 100 deals × 7 seats | headline |
| `7p-vs-random` | 30 deals × 7 seats | sanity floor |

- **Duplicate format**: every deal is replayed with the candidate in every
  seat, so seat and card luck cancel.
- **Rank score** per game = fraction of opponents beaten, ties count half.
- **STRENGTH** = mean headline rank score × 100. **50 = heuristic parity**,
  100 = beats every heuristic opponent every game. The ± is a 95 % interval.
- Deal seeds start at 900,000,000. **Never train or tune on them.**
- `compare A B` is a paired test on identical deals. It resolves differences
  of about 1 point, far finer than comparing two STRENGTH intervals. Use it
  to accept or reject a new model.

Rules:

- A new model counts as an improvement only if `compare NEW BEST` says
  `A stronger`. Log every candidate you evaluate, including failures, so the
  history is honest.
- Pick checkpoints during training with the `quick` suite (the trainer does
  this itself). The older scripts' own win rates are not comparable to this
  number.
- Train on molab (see AGENTS.md); judge the downloaded checkpoints here.
- Once the best model passes about 80, the heuristic stops discriminating.
  Freeze the best checkpoint as `bench/champion.pt`, add a
  `vs-champion` suite with opponent `ckpt:bench/champion.pt` to `SUITES` in
  `python/py7wonders_ml/benchmark.py`, and bump its `SCHEMA`.

## Where things stand (2026-12-06, Second Edition rules)

Rules data moved to the Second Edition, so arena entries are tagged
`"rules": "2e"` and the leaderboard only shows entries for the current
rules. Bump `RULES` in `benchmark.py` whenever card, Wonder or scoring data
changes.

Speed (Apple Silicon, one core): about 34,500 games/s for base 3p, 14,500 for
base 7p, 15,200 for all expansions 7p, 11,800 for heuristic 7p. Slower than
the First Edition numbers because the new rules produce more payment options,
not because the code regressed. `VecEnv` (batched, GIL released) steps
about 10,000 7p games/s from Python; the old per-seat Python loop managed
about 1,000.

Strength (standard suite):

| agent | strength |
|---|---|
| heuristic | 50.0 |
| `action-imitate-v1` (action-scoring net, DAgger on the heuristic) | 50.8 ± 1.6 |
| greedy | 4.6 |
| random | 4.1 |

`action-imitate-v1` is statistically tied with the heuristic (`compare`:
+0.8 ± 1.6). Positional-head checkpoints from before (best about 30 under
the First Edition rules) are retired; `legacy.py` still loads them.

Legal actions: about 11 per decision on average and 45 at the 99th
percentile, with rare spikes of 270–340 because every payment split is its
own action. The action-scoring net scores each action from its features, so
the count only costs compute; the trainer stores actions ragged and groups
minibatches by width.

Next: PPO from `action-imitate-v1` on molab; accept only on `compare`
`A stronger`. Freeze a champion once strength passes about 80.
