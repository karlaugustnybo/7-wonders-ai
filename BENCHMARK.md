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
uv run python -m py7wonders_ml.benchmark strength --agent ckpt:PATH --suite counts  # 3–7 players; training deals only 3 and 7
uv run python -m py7wonders_ml.benchmark strength --agent ckpt:PATH --suite field   # vs the rival and mixed tables
uv run python -m py7wonders_ml.benchmark leaderboard
uv run python -m py7wonders_ml.benchmark compare NEW_NAME OLD_NAME
```

Agent specs: `random`, `greedy`, `heuristic`, `tuned`, `rollout` (Rust agents),
`ckpt:PATH` (any checkpoint architecture in this repo, played as greedy
argmax), or `py:module:factory` for anything else (MCTS, ensembles). A
factory returns an object with `act(env, player) -> index into
env.legal_actions(player)`.

Protocol (`standard` suite, base game, schema 3):

| suite | games | role |
|---|---|---|
| `3p-vs-champion` | 200 deals × 3 seats | headline |
| `7p-vs-champion` | 100 deals × 7 seats | headline |
| `7p-vs-tuned` | 30 deals × 7 seats | context: the tuned heuristic |
| `7p-vs-random` | 30 deals × 7 seats | sanity floor |

The champion is `bench/champion.pt`, a frozen copy of `big-ppo-shaping`
(PPO with `--shaping 0.5` from soup-w2, about 100 minutes on molab; its
`frozen_from` field names the source), played greedily. A standard run takes
about 20 s. The first champion, `action-ppo-v1`, is kept as
`bench/champion-ppo-v1.pt`. When the promo guilds and new expansion cards
joined the card list, its card embedding grew from 135 to 150 rows: the
base-card rows are unchanged, the three promo guilds got the mean of the
base guilds' embeddings, and the expansion rows are zero (the checkpoint's
`migrated` field records this and the original's hash). Base games never
deal those cards, so it plays exactly as trained.

- **Duplicate format**: every deal is replayed with the candidate in every
  seat, so seat and card luck cancel.
- **Rank score** per game = fraction of opponents beaten, ties count half.
- **STRENGTH** = mean headline rank score × 100. **50 = parity with the
  champion**, 100 = beats every champion opponent every game. The ± is a
  95 % interval.
- Deal seeds start at 900,000,000. **Never train or tune on them.**
- `compare A B` is a paired test on identical deals. It resolves differences
  of about 1 point, far finer than comparing two STRENGTH intervals. Use it
  to accept or reject a new model.
- Schemas 1 and 2 measured against the original heuristic and `tuned`. Their
  entries stay in the history; the leaderboard and `compare` only read the
  current schema.

The `field` suite was added when 75-point models beat the first champion
too easily to separate candidates. Its headline is `3p-vs-rival` and
`7p-vs-rival`, where the rival is `bench/rival.pt` (soup-w2, frozen the
same way as the champion), so its STRENGTH is 50 at parity with the rival.
`7p-mixed` seats the rival, the champion, `tuned`, `heuristic` and
`greedy` around the candidate, the same field from every seat; with
`3p-vs-tuned` and `4p-vs-rival` it is context, not headline. Field scores
are on their own scale: `compare` and `leaderboard` take `--suite field`.

Rules:

- A new model counts as an improvement only if `compare NEW BEST` says
  `A stronger`. Log every candidate you evaluate, including failures, so the
  history is honest.
- Pick checkpoints during training with the `quick` suite (the trainer does
  this itself). The older scripts' own win rates are not comparable to this
  number.
- Train on molab (see AGENTS.md); judge the downloaded checkpoints here.
- `bench/champion.pt` is the yardstick, so never overwrite it in place.
  `tuned` (`HeuristicWeights::TUNED`) is frozen too: it is the context suite
  and the trainer's default teacher. Changing either changes the numbers
  here, so bump `SCHEMA` and re-log the baselines if you ever do.
- Once the best agent passes about 80 again, freeze it as the new champion:
  copy the checkpoint to `bench/champion.pt`, bump `SCHEMA` in `benchmark.py`,
  and re-log every baseline with `--log`. A checkpoint is the right kind of
  champion: `rollout` is stronger but needs about 400 s as a single
  candidate, far too slow to fill six opponent seats.

## Where things stand (2026-12-07, Second Edition rules)

Schema 4 (2026-12-07) froze `big-ppo-shaping` as the champion: under schema 3
it scored 80.3 ± 1.4 against `action-ppo-v1`, and `compare` said `A stronger`
against soup-w2 (+4.4 standard, +7.6 field) and the PPO control (+3.0, +6.5).
Re-logged baselines (standard; field in brackets, 50 = soup-w2):

| agent | strength |
|---|---|
| `big-ppo-shaping` = champion | 50.0 (field 57.6 ± 1.9) |
| `s4b-control` (25-minute PPO from soup-w2) | 44.2 ± 1.9 (field 51.1 ± 1.9) |
| soup-w2 = rival | 43.1 ± 1.9 (field 50.0) |
| `action-ppo-v1` (the first champion) | 19.1 ± 1.4 |
| `tuned` | 11.2 ± 1.2 |
| heuristic | 4.5 ± 0.7 |
| greedy | 0.9 ± 0.3 |
| random | 0.0 ± 0.0 |

The rest of this section describes schema 3.

Arena entries are tagged with the rules they ran under, and the leaderboard
only shows entries for the current `RULES` in `benchmark.py`. The current tag
is `"2e.1"`: the audited Second Edition rules. Promo guilds are off by
default (`promos=True` deals them); `"2e-promos"` entries were logged with
them on, `"2e"` ones before the audit. Bump `RULES` whenever card, Wonder or
scoring data changes.

Speed (Apple Silicon, one core): about 31,500 games/s for base 3p, 14,200 for
base 7p, 6,900 for all expansions 7p, 9,800 for heuristic 7p. The rules audit
cost the expansion and heuristic workloads (the expansions now implement
leader powers, Cities and Armada fully), not the base game. `VecEnv` (batched, GIL released) steps
about 10,000 7p games/s from Python; the old per-seat Python loop managed
about 1,000.

Strength (standard suite, schema 3, rules `2e.1`):

| agent | strength | vs `tuned` (7p) |
|---|---|---|
| `action-ppo-v1` = champion (PPO from imitate-v1, 200 iterations) | 50.0 | 85.1 |
| `tuned` (heuristic with CEM-tuned weights, see below) | 30.3 ± 1.8 | 50.0 |
| heuristic | 9.9 ± 1.1 | 25.5 |
| greedy | 2.1 ± 0.4 | 3.2 |
| random | 0.2 ± 0.1 | 0.9 |

Under rules `2e`, `rollout-256` (Monte Carlo search over `tuned` playouts)
scored 65.6 ± 1.7 and `action-imitate-v1` 9.8 ± 1.0; neither is re-logged yet.

`action-ppo-v1` came from one molab run (`ppo-v1` in the HF repo) and was
accepted under schema 2 at 86.7 ± 1.3 against `tuned` (`compare` against
`tuned`: +36.7 ± 1.3; against `action-imitate-v1`: +66.0 ± 2.0). That
passed the freeze threshold, so it became the champion. `rollout` is the
strongest agent overall but costs about 400 s per standard run, so it serves
as a reference for how much search could add, not as a training opponent.
Positional-head checkpoints from before are retired; `legacy.py` still
loads them.

`tuned` is the heuristic's rules with every constant (`HeuristicWeights` in
`crates/agents`) tuned by the cross-entropy method against the frozen
heuristic on training deals (`compare tuned heuristic`: +34.6 ± 1.3). It
scores 63.0 a game at 3p and 55.8 at 7p against heuristic tables, where a
heuristic scores 51.9 and 44.7. `heuristic` itself stays frozen as the
tuner's opponent. `tuned` is the trainer's default teacher (`--teacher`).
Retune with

```sh
cargo build --release -p simulator
./target/release/tune --generations 60 --population 32 --elite 8 --deals 300  # ~4 min, 2 threads
./target/release/tune --evaluate-tuned --deals 2000                            # held-out check
```

and paste the printed weights into `HeuristicWeights::TUNED`. The tuner only
uses deal seeds below 900,000,000.

Legal actions: about 11 per decision on average and 45 at the 99th
percentile, with rare spikes of 270–340 because every payment split is its
own action. The action-scoring net scores each action from its features, so
the count only costs compute; the trainer stores actions ragged and groups
minibatches by width.

Next: imitate `tuned` (the new default teacher), then PPO from that, with the
champion among the opponents; accept only on `compare NEW action-ppo-v1`
`A stronger`. The trainer's quick eval now plays the champion too.
