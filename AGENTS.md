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

**`checkpoints_hub/` is a disposable cache, not an archive.** Hugging Face
holds every run, so the laptop keeps only what the code loads by local path:
y5-heavy-forks, bref1-forks-a, people-a, people-b, pf5-a-bref, aw1-forks, ld3-forks-a, ld4-all-a, lpf3-a, ed2-a, epf2-a, ppo-v1, r1-a-control,
s1b-td and big-ppo-shaping-2. Once a newly fetched model has been judged (strength,
compare), delete its folder locally unless it is the new best model or is
worth keeping for another stated reason, such as a script that now loads it.
Label shards (`labels-*.pt`, ~280 MB each) never stay after the run that
used them. Before deleting, check that the files are on the hub.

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
--rollout-sample`. `selfplay --sync-tables` re-deals every started table
each iteration, so no move is thrown away: 3.3x the baseline's
decisions/s, against 2.2x without it, at a little less strength per
decision with 512 tables. `trainer pipe-bench --base SHA` times old and new
trainer code alternately in one molab run. `trainer search-arena ...` runs `search_arena` from the
queue; `python -m py7wonders_ml.soup OUT A B ...` averages checkpoints.
`trainer label` writes self-play positions labelled by a wide rollout search
to shards, and `trainer fit --data SHARDS...` trains on them for several
epochs (offline ExIt, `offline_exit.py`); `label --games FILE --rollouts SPEC`
labels real BGA train positions (an export) in place of self-play. `label --rollout-device gpu`
plays its greedy network rollouts on `gpu_engine.py`, a torch port of
the base game that matches Rust exactly (`test_gpu_engine.py`;
`trainer gpu-bench` diffs and times it on molab), about 6x the CPU
labelling rate. `search-arena --rollout-device gpu` does the same for
the searcher's and `pikl@` seats' rollouts, persona fields included
(7.5x at 4p, 9.3x at 7p); spoilers stay on the CPU. `trainer value --policy MODEL`
trains a separate value net (`value_net.py`) on fresh greedy self-play
outcomes; search scores cut rollouts with it via `--value-model PATH`
(with `--rollout-depth`), and `selfplay --critic PATH` uses it, frozen, as
PPO's baseline in place of the value head (pair with a low `--gae-lambda`).

Both modes keep `best.pt` by quick-arena strength. Accept a model only after
the standard suite and `benchmark compare NEW BEST` says `A stronger` (see
BENCHMARK.md).

`--leaders standard|expert|random` (trainer and `search-arena`) plays the
Leaders expansion: `VecEnv(leaders=...)` makes the leader draft and every
recruitment ordinary steps, and appends `engine::schema_leaders`' columns to
the base game's. `action_net.fit_to_tables` grows a base-game checkpoint to
them with zero weights, so `--init` takes one. The strength check then plays
`--eval-opponent` at Leaders tables. `gpu_leaders.py` plays Leaders on the GPU
engine, so `--rollout-device gpu` works there too (`gpu_diff --leaders random`
checks it against Rust; run it after any change to a leader's rule).
People models for it are fitted on `split build --variant leaders`'s tables,
labelled by `people_label` like the base game's.

`--additional-wonders` (trainer and `search-arena`) adds BGA's additional
wonders, which is Carthage, to the boards dealt, at base and Leaders tables
alike. Some of its stages offer two effects: the second is a move of its own
(option 1 in the engine, play kind `wonder_second` in logs and labels). The GPU
engine plays it too (`gpu_diff --additional-wonders`). `split build --variant
additional-wonders` and `leaders-all` freeze datasets of those tables.

`--edifice` (trainer and `search-arena`) plays Edifice, which always deals
Carthage and Ur too. Joining the Age's Edifice makes another move of each
stage (play kinds `wonder_join`, `wonder_second_join`), and what players then
pick, a pawn's Age or what a penalty takes, is a step of its own (`choose`).
`engine::schema_edifice` appends its columns, and `gpu_edifice.py` plays it on
the GPU (`gpu_diff --edifice`), though not together with Leaders. `split build
--variant edifice` freezes train and val only: its test split is unread.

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

## Reviewing a real game

The table-tracker app (`tracker/web`, served with `tracker_api`) logs games
played against people. It has no search settings: the server picks them
per player count (`SEARCH_SETTINGS` in `tracker_api.py`), the best measured
against a human-like field. B-ref (bref1-forks-a, our own rebuild that ties
y5) advises and searches its top 8 moves x 256
worlds, gated at z = 1; the other seats in the rollouts are pf5-a-bref (a
people fit from B-ref) with a pinch of B-ref, the best measured at every
count (f11, f14). When the pick could pay either neighbour at the same cost,
the search closes by playing both splits out and says whom to pay
(`choose_payment`); the network's own list only ever pays the neighbour with
more points (`canonical_payments`). The server saves every game it sees to
`data/tracker-games/` (gitignored: it holds friends' names): the log after
each step, each model the app advised with and the step it started at, and
per decision the network's probabilities and the search's results (a
stopped search keeps the worlds it reached). To read one with names in
place of ids:

```sh
cd python && uv run python -m py7wonders_ml.tracker_games          # newest game, JSON
cd python && uv run python -m py7wonders_ml.tracker_games --list   # all saved games
```

A Leaders game is advised by networks of its own (`LEADERS_MODEL`,
`LEADERS_ROLLOUTS`: ld3-forks-a and lpf3-a), on every kind of step, the draft and
the recruitments included; a network for the other kind of table is refused.
Where the user plays Carthage, networks trained with it advise instead:
aw1-forks in a base game (`ADDITIONAL_MODEL`), ld4-all-a in a Leaders game
(`LEADERS_ADDITIONAL_MODEL`). In any other seat they gain nothing.
Every seat of an Edifice game is advised by ed2-a, with epf2-a in the rollouts
(`EDIFICE_MODEL`, `EDIFICE_ROLLOUTS`).

The app's games tab lists, reopens and deletes them. Analyse from that; `Advisor` in `tracker_api` reruns the network or the
search on any prefix of the log.

A game played on BGA can follow its table instead of being typed in: paste the
table's link on the new-game tab. `bga_table` reads the table through the
user's logged-in browser (`ardia browse`, session `bga-tracker`): seating and
boards from the game page, the user's hands and every seat's plays from the
history with their private channel. It works only at tables the user sits at,
and the app reads the table again every 3 s while the game runs. BGA's West
and East Trading Posts are swapped against the engine's (see
`bga_games.BGA_CARD_TYPES`). The log keeps the engine's cards, and the app
shows a followed game's posts under BGA's names (`bgaCatalog`).
Other seats' discards are face down in BGA's log, but while the user builds
from the pile BGA's state 36 lists all of it: the app passes it as the game's
`pile`, and the tracker pins the face-down discards to it (`Log.pile`).
At an age's end BGA has Babylon (Night) play its last card before
Halikarnassos picks from the pile, and so may add to it; the official rules,
and the engine, have the pick first. Only the tracker follows BGA there
(`Log.last_card_first`, a game's `lastCardFirst`): do not "fix" the engine,
which training uses. A pick someone declines is a `discard_build` with card
null.

A followed table has two sources. The log is replayed; BGA's game page
(`bga_page`) shows how things stand. `bga_table` holds the one against the
other once a turn, and at once when the log does not replay or shows no hand
while BGA waits for the user. Where they differ the page wins: the game then
carries a `snapshot`, which `tracker_api.track` rebuilds the table from
(`agents::snapshot`), and the packets go to `data/bga-trouble/` (gitignored) to
fix the reader by. **After any change to how a table is read, run**

```sh
cd python && uv run python -m py7wonders_ml.tracker_check            # real tables, as if live
cd python && uv run python -m py7wonders_ml.tracker_check --break    # with damaged logs
```

and both again with `--leaders`, which plays recorded Leaders tables, with
`--additional`, tables dealt with BGA's additional wonders, and with
`--edifice`. It plays
recorded tables update by update from a random seat; a handful in a thousand,
whose log no game explains, may need the page. Never fix the reader against one
live game alone.

A Leaders table is followed the same way (`bga_leaders_live` reads the user's
own leaders from their private notes). About 1 in 20 needs the page: BGA lets
a player skip Roma's and Abu Simbel's leader powers, and the engine does not.

An Edifice table is followed too, not typed in. Joining is a stage play of its
own, and what an Edifice then asks (Ur's pawn, a penalty) a `choose` step. BGA
asks Ur's builder for the pawn's Age together with the stage and the engine
only after the turn, so a stage move carries the Age to answer (`pawnAge`).
Leaders with Edifice is refused: no network is trained for it.

While a followed table's seats pick their sides, the app advises Day or
Night (`/api/sides`): both sides played out in the same 2048 worlds dealt
afresh (`VecEnv.branch(deal=True)`; BGA deals the first hand after the pick),
the other seats' sides drawn from how often people pick Night on BGA's
base game, by board and player count (`night_share`, 67% overall).

A terminal version, `tracker_cli` (`just cli`), is a client of the same server,
which it starts and stops itself if none is running: it
finds the BGA table the user sits at, brings its tab forward in Ardia and
follows it; `--seek`, once ENTER is pressed, first joins the smallest open base-game table (3 to
7 seats, any sides, real-time only; expansions and unknown options are skipped).
It never plays a move on BGA; x gives up the seat at a table that has not
started (never a running game) and looks for another. It draws in printable ASCII only: the scene
and colours of the user's wonder and side (`wonder_scenes`, baked by
`wonder_scenes_engrave`), large FIGlet letters (`figlet_letters`), then plain
numbers; holding SPACE shows every number (kitty keyboard protocol; elsewhere
SPACE switches). Below about 108x50 the scene goes first, then the letters.
`scene_motion` moves the scenes a little (`--still` stops it) and draws the
lighthouse of the waiting screen, where each ship is an open table.
`--saved ID [--step N | --end]` shows a saved game without a live table.

The user's own BGA games stay out of every dataset built from BGA: their
moves there follow the app's advice. Following a table records the user's
player id and the table in `data/bga-own/own.json` (`bga_own`, gitignored),
and every reader of `bga_watch` records (`people_label`, `bga_live`,
`bga_games`) skips a listed table or one the user sits at. A new reader must
do the same.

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
