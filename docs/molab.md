# Training on molab: the runbook

How an agent runs a training job on molab and gets the checkpoints back via
Hugging Face. AGENTS.md says why. This file says how, including the
browser quirks that cost time the first time round.

## The pieces

| what | where |
|---|---|
| Notebook (workspace copy, has the secret) | https://molab.marimo.io/notebooks/nb_FJ2w646ajfhyVsHZcALWSb ("train_molab.py") |
| Its source in the repo | `notebooks/train_molab.py` |
| Hardware | 4 CPU · 32 GiB · RTX Pro 6000 (shown top right, "Configure compute") |
| Checkpoint store | private HF model repo `Hourglass4566/7-wonders-checkpoints`, one folder per run |
| Write token on molab | `HF_TOKEN` in the notebook's Secrets panel (molab keeps it as `.env` next to the notebook) |
| Token on this machine | `~/.cache/huggingface/token` (read by `huggingface_hub` and `hf`) |
| Loss curves | Weights & Biases project `karlaugustkroghnybo/7-wonders`, one run per queue name, when `WANDB_API_KEY` is in the same `.env` |

Only touch that notebook. The user's other molab notebooks are theirs.
The GitHub-synced entry of the notebook runs as a temporary session without
the secret, so never train from it. A fork starts on CPU-only compute and
without the secret: set the GPU under "Configure compute", then add the
token as below.

## Before you start

1. **Push first.** The notebook clones GitHub at a ref (default `main`), so
   uncommitted or unpushed changes do not exist there.
2. **Sign-in.** molab needs the user's login. Open the notebook URL in the
   T3 preview browser. If it shows a sign-in page, ask the user to log in
   there; never ask for their password.
3. **The init checkpoint must be in the HF repo.** `--init` takes a path
   inside it (e.g. `imitate-v1/best.pt`), not a local path. To upload a
   local file, run from `python/`:
   ```sh
   uv run --with huggingface_hub python -c "from huggingface_hub import HfApi; \
     HfApi().upload_file(path_or_fileobj='PATH.pt', path_in_repo='RUN/best.pt', \
     repo_id='Hourglass4566/7-wonders-checkpoints')"
   ```

## The queue: drive runs from here (preferred)

Press **Build**, then **Start queue worker**, once per molab server. The
worker (`py7wonders_ml.molab_queue`) reads `queue.txt` from the HF repo every
minute, so after that no browser is needed:

```text
# NAME REF MODE ARGS...   (an argument hf:PATH is downloaded from the repo)
ppo-a main selfplay --init hf:champion-2e1/best.pt --iterations 200
ppo-b main selfplay --init hf:champion-2e1/best.pt --opponent hf:champion-2e1/best.pt
stop ppo-a
```

Edit the file locally and upload it as `queue.txt` (same `upload_file` call
as above). Each run gets its own git worktree at REF and its own copy of
that ref's engine (first on the run's `PYTHONPATH`), so push first; later
commits and runs at other refs never touch a running trainer. REF must
include `molab_build --target` (December 2026 or later). A name starts once: it is skipped when
`runs/NAME` exists or the repo already has a `NAME/` folder, so pick a fresh
name to rerun. At most four runs (`--slots`, one per molab core) train at once; the rest wait in file order. Starts, exits,
stops and errors go to `queue/worker.log` in the repo; a run that fails to
start leaves the error in `NAME/train.log`. The worker exits after 12 hours,
molab's session cap; a new server needs Build and Start queue worker again.

The server can also die early: without a connected browser tab, or when
molab reclaims an unresponsive sandbox ("Notebook stopped … reclaimed").
Notice it when the HF repo stops getting syncs (every run syncs every ten
minutes). To recover, press **Relaunch** in that dialog, run all cells with
the yellow run-all button at bottom right (cell outputs read "Model not
found for key" until then), then Build and Start queue worker. The new
worker reruns only queue entries without a folder, so re-queue interrupted
runs under fresh names; their last synced `best.pt` stays usable.

After a relaunch a button click may not run the cell that reads it: the
cell stays stale (yellow ▷) and still shows the dead server's output, such
as "Built …" or "Queue worker started (pid …)". Run the button's cell (▷ or
Shift+Enter), then the dependent cell's ▷ until it shows "Press **Build**"
or "Press **Start queue worker**", and only then click the button.

Several runs at once can also run the sandbox out of memory (a PPO run
holds about 5 GB, a label run about 83 MB per table at 7 players), and
molab then reclaims it. The worker logs `health:` lines with memory use
every five minutes and holds new starts while more than 60% is used.

## Running a job by hand

The notebook's cells, top to bottom: setup, intro, **Git ref + Build**, the
build log, the **start form**, the pid helpers, the start cell, the **Run +
Stop run** form, the stop cell, the **Logs** refresh control, and the logs.

1. **Build.** Set the ref if not `main`, click **Build**, and wait for
   "Built `<commit>`", which includes `cuda=True gpu=...` and each step's
   duration. `py7wonders_ml.molab_build` caches the compiled wheel in the HF
   repo under `wheels/<commit>-<python tag>/`, keyed by the last commit that
   touched `crates/`, `Cargo.*`, `pyproject.toml` or `.cargo/`. A hit (any
   server restart, or a Python-only commit) takes seconds. A miss installs
   rustup, compiles on every core and uploads the wheel. After a server
   restart you must press Build again: the clone and the install are gone.
2. **Set the run's settings in the form cell's code, not in the form.**
   Values typed into the form's text inputs through browser automation do
   not reliably reach the kernel; the Start click then runs with stale
   values (once that gave `--init i` and a 404). Edit the `value=` defaults
   in the cell code instead (`mode`, `name`, `init`, `extra`), run the cell
   with Shift+Enter, and check that the rendered form shows the new values.
   A human typing into the form is fine.
3. **Start.** Click **Start training**. The start cell prints
   `Started pid N into runs/<name>, mirrored to <repo>/<name>: <command>`.
   It refuses a run name that already exists, and more runs at once than
   the machine has CPU cores.
4. **Watch.** The logs cell shows the newest runs and only re-reads after
   its refresh: click the circular-arrow button next to "Logs" (it then
   refreshes every 15 s). Better: close the browser and watch from here
   (see below).
5. **Stop** a run early: pick it under **Run** and click **Stop run**. That
   sends SIGTERM to the trainer's process group, the trainer exits, and
   `hub_sync` uploads once more.

## Experiments: keep the GPU busy

The tables run on the CPU. `observe` used to pad every seat's actions to the
widest list of the step, and payment splits make that list hundreds long, so
`table` took about 85 % of each iteration (about 19 s of 22 s with four runs
side by side). It now returns actions back to back and encodes only the seats
a network plays, which makes `table` about 2–4 ms per step for 256 seven-player
tables. The default network (145k parameters) then leaves the GPU mostly idle.
Each iteration logs `seconds table=… act=… book=… update=…` to show where time
goes. Two ways to use the GPU:

- **Give the network more to do (first choice).** `--hidden` and `--depth`
  (linear layers per encoder, default 2) grow the model; matmuls use TF32 on
  CUDA. A wider model cannot start from a narrower checkpoint, so pair it
  with an imitate run first. More rows per update (`--games`, `--num-envs`
  up to 1024, `--minibatch-slots`) and more `--ppo-epochs` (bounded by
  `--kl-max`) also move work onto the GPU. Watch `act` and `update` grow
  while `table` stays small.
- **Run experiments side by side.** Start up to one run per CPU core (4 on
  molab), each with its own name and settings. Each trainer gets one CPU
  thread (`OMP_NUM_THREADS=1`) so they do not fight over cores.

A run ends with the log line `done; best quick strength X; checkpoints in ...`.
Rough timing: 200 selfplay iterations at `--num-envs 256` take about
10 minutes, quick-arena evals included. An eval plays all its games at once and batches the network on the training device; the old one-game-at-a-time eval took about 270 s per check on a busy molab server.

The private repo holds at most 100 GB, counting every old version of every
file. When it is full, uploads fail with "Private storage limit reached" in
`train.log`, and runs lose their results when the server stops (2026-12-23).
So a run must not rewrite a large file: write new files instead, as
`real_regret` does with one per game.

## Getting results without the browser

`hub_sync` uploads `best.pt`, `latest.pt`, `train.log` and `command.txt`
every ten minutes (HF rate-limits commits) and at exit, so poll HF from here instead of keeping the
notebook open:

```sh
# Which files has the run uploaded?
cd python && uv run --with huggingface_hub python -c "from huggingface_hub import HfApi; \
  print([f for f in HfApi().list_repo_files('Hourglass4566/7-wonders-checkpoints') if f.startswith('RUN/')])"

# Fetch the run (also refreshes train.log); checkpoints_hub/ is git-ignored.
uvx --from huggingface_hub hf download Hourglass4566/7-wonders-checkpoints \
    --include 'RUN/*' --local-dir checkpoints_hub
grep -E "strength|^done" checkpoints_hub/RUN/train.log
```

Put the poll in a background shell loop (download, `grep -q '^done;'`,
`sleep 30`, with an iteration cap) rather than sleeping in the foreground.

Then judge the checkpoint (BENCHMARK.md):

```sh
cd python
uv run python -m py7wonders_ml.benchmark strength --agent ckpt:../checkpoints_hub/RUN/best.pt --name NAME --log
uv run python -m py7wonders_ml.benchmark compare NAME action-ppo-v1   # or the current best
```

Then remove the run locally (`rm -r checkpoints_hub/RUN`) unless it is the new
best model or worth keeping for another reason; it stays on Hugging Face.
See "checkpoints_hub/ is a disposable cache" in AGENTS.md.

The trainer's own "quick arena strength" comes from the `benchmark.py` of the
commit it ran, so it is only comparable to local numbers under the same
`SCHEMA`.

## Driving molab from the T3 preview browser

- The notebook is a **cross-origin iframe**: `preview_evaluate` cannot read
  or change its DOM. Work from screenshots (`preview_snapshot` with
  `includeImage`) and click by coordinates.
- **Keys work, typing does not.** `preview_act` `type` fails ("requires
  editable target"). Send text one `press` per character, which also
  works inside the CodeMirror cell editor. Double-click is `click` with
  `clickCount: 2`; there is no `dblclick` action.
- **Scrolling:** press Escape to leave the editor (command mode), then
  PageDown/PageUp move about a screen. Arrow keys move the cursor in the
  editor, not the page.
- **Placing the cursor in code:** at 1280×800 a code character is about
  7.5 px wide and a line 17.6 px tall; aim between characters, then snapshot
  to confirm before typing.
- Shift+Enter runs the focused cell. A cell with unsaved edits shows a
  yellow run button at bottom right.
- A floating "Select" toolbar sits at the bottom centre and covers content;
  scroll so your target is above it.
- molab offers AI "Fix" suggestions on errors. Decline them; fix the real
  cause.
- A "Reconnected to an existing session" banner is normal after reopening.
  The kernel and its trainer are still alive; do not press **Restart**
  unless you mean to kill the kernel.
- Keep one notebook tab open while runs are going: long runs died early
  with no connected tab. Close it once nothing needs the server.
- A tab opened by an earlier agent session refuses actions ("belongs to
  another agent session"); open a new tab with `reuseExistingTab: false`.

## Secrets

- Never print, paste in chat, pass as a tool argument, or commit the token.
- If `HF_TOKEN` has to be (re)entered on molab, upload it as a file, since
  synthetic paste does not reach molab's fields in the T3 preview browser.
  Write it with the token read inside the command,
  `printf 'HF_TOKEN=%s\n' "$(cat ~/.cache/huggingface/token)" > /tmp/molab-env/.env`,
  open the Files panel (first sidebar icon), answer its upload picker with
  that path (`preview_act` `upload`), delete the local file, and re-run the
  setup cell, which loads `.env` from the notebook directory. Control+J
  opens the bottom panel with the Secrets tab, for checking.
- `WANDB_API_KEY` lives in the same `.env` (this machine has it in
  `~/Code/coreweave-workspace/.env`); write both lines into the uploaded file.
  The trainer logs every iteration and quick-arena eval to wandb only when
  the key is set, and `molab_build` installs `wandb` for each run. The queue
  worker hands its environment to every run, so after adding the key, re-run
  the setup cell and start a fresh worker (a server restart does both).
- The token is fine-grained, with read/write on this one repo only. A 401
  means a bad token; a 404 on download means a wrong path in the repo.

## Lifetimes and limits

- molab stops an idle server after 90 minutes and any session after
  12 hours, and wipes every file then. Only what reached HF survives, so an
  unfinished run loses at most ten minutes plus whatever the trainer had
  not yet saved (`best.pt` only changes at quick-arena evals).
- Every sync is one HF commit; checkpoints are about 0.6 MB each.
- `os.cpu_count()` reports 20 on the 4-CPU machine, so the queue worker
  allows 20 runs at once. Keep at most four live entries in `queue.txt`.
- On molab the notebook sets `PY7W_RESOURCE_LIMITS=off`. Never set it on
  this machine.
