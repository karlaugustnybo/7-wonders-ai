# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "huggingface_hub>=0.30",
#     "maturin>=1.16,<2.0",
#     "numpy>=1.24",
#     "python-dotenv>=1.0",
#     "torch>=2.0",
# ]
# ///
"""Train the action-scoring policy on a molab GPU machine.

Clones the repo from GitHub, builds the Rust engine (`py7wonders`), and runs
`py7wonders_ml.trainer` as a background process so training survives cell
re-runs. Judge the checkpoints locally with the standard arena (see
BENCHMARK.md); this notebook only trains.

molab deletes every file a program writes when its server stops, so each run
is mirrored to the private Hugging Face repo HF_REPO while it trains
(`py7wonders_ml.hub_sync`): `<run name>/best.pt`, `latest.pt`, `train.log` and
`command.txt`. The write token is HF_TOKEN in the notebook's `.env` (Secrets
panel), the one file molab keeps, so open the workspace copy of this notebook.

The 2-core/4 GB budget in AGENTS.md protects the shared development machine,
so it is switched off here with PY7W_RESOURCE_LIMITS=off.
"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path

    import marimo as mo

    REPO_URL = "https://github.com/karlaugustnybo/7-wonders-ai.git"
    REPO = Path.home() / "7-wonders-ai"
    from dotenv import load_dotenv

    # Durable copy of every run; the local runs/ is scratch that molab wipes.
    HF_REPO = "Hourglass4566/7-wonders-checkpoints"
    load_dotenv(mo.notebook_dir() / ".env")  # HF_TOKEN, kept by molab's Secrets panel
    # Each run's pid file lives in its directory. Both are wiped with the server
    # on purpose: a pid from a dead server could be reused by an unrelated process.
    RUNS = Path.home() / "runs"
    # Runs at once. Each steps its tables on about one CPU core; the GPU has
    # room for far more than the machine's cores can feed.
    RUNS_MAX = os.cpu_count() or 1
    return HF_REPO, REPO, REPO_URL, RUNS, RUNS_MAX, mo, os, subprocess, sys, time


@app.cell
def _(HF_REPO, mo):
    mo.md(rf"""
    # Train on molab

    1. **Build** clones the repo at the chosen ref and compiles the engine
       (seconds when the wheel for these Rust sources is cached on HF).
    2. **Start** runs a trainer in the background and mirrors its run to
       [{HF_REPO}](https://huggingface.co/{HF_REPO}) every ten minutes and at
       exit. Start several (up to one per CPU core) to run experiments side by
       side on the one GPU; the logs refresh below.
    3. **Download** a run locally with
       `uvx --from huggingface_hub hf download {HF_REPO} --include '<run>/*' --local-dir checkpoints_hub`
       and evaluate it with `benchmark strength --suite standard --log`.
    """)
    return


@app.cell
def _(mo):
    ref = mo.ui.text(value="main", label="Git ref")
    build_button = mo.ui.run_button(label="Build")
    mo.hstack([ref, build_button], justify="start")
    return build_button, ref


@app.cell
def _(HF_REPO, REPO, REPO_URL, build_button, mo, ref, subprocess, sys):
    mo.stop(not build_button.value, mo.md("Press **Build** to fetch and compile."))

    def run(cmd, cwd=None):
        """Run a setup command; raise with its output if it fails."""
        result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"{' '.join(map(str, cmd))} failed:\n{result.stdout}\n{result.stderr}")
        return result.stdout.strip()

    if not (REPO / ".git").exists():
        run(["git", "clone", REPO_URL, str(REPO)])
    run(["git", "fetch", "origin", ref.value], cwd=REPO)
    run(["git", "checkout", "--force", "FETCH_HEAD"], cwd=REPO)
    commit = run(["git", "log", "-1", "--format=%h %s"], cwd=REPO)

    # Downloads the wheel cached in HF_REPO for these Rust sources, or installs
    # rustup, compiles and caches it. Prints each step's duration.
    steps = run([sys.executable, "-m", "py7wonders_ml.molab_build", "--repo", HF_REPO], cwd=REPO / "python")

    machine = run(
        [
            sys.executable,
            "-c",
            "import os, torch, py7wonders; "
            "print(f'cpus={os.cpu_count()} cuda={torch.cuda.is_available()} '"
            "f'gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None} '"
            "f'obs={py7wonders.SevenWondersEnv.observation_size_v3()}')",
        ]
    )
    built = commit
    mo.md(f"Built `{commit}`  \n`{machine}`\n```\n{steps}\n```")
    return (built,)


@app.cell
def _(mo):
    worker_button = mo.ui.run_button(label="Start queue worker")
    worker_button
    return (worker_button,)


@app.cell
def _(HF_REPO, REPO, RUNS, built, mo, os, subprocess, sys, worker_button):
    # The worker starts and stops runs listed in queue.txt in the HF repo, so an
    # agent can drive experiments from its own machine without this browser.
    mo.stop(not worker_button.value, mo.md(f"Built `{built}`. Press **Start queue worker** to run `{HF_REPO}/queue.txt`."))
    worker_pid_file = RUNS / "worker.pid"
    if trainer_pid(worker_pid_file) is not None:
        worker_note = f"The queue worker is already running (pid {worker_pid_file.read_text()})."
    elif not os.environ.get("HF_TOKEN"):
        worker_note = "Add `HF_TOKEN` in the Secrets panel first."
    else:
        RUNS.mkdir(parents=True, exist_ok=True)
        worker = subprocess.Popen(
            [sys.executable, "-m", "py7wonders_ml.molab_queue", "--repo", HF_REPO],
            cwd=REPO / "python",
            stdout=open(RUNS / "worker.out", "w"),  # noqa: SIM115 - owned by the worker for its lifetime
            stderr=subprocess.STDOUT,
            start_new_session=True,  # survives this cell being re-run
        )
        worker_pid_file.write_text(str(worker.pid))
        worker_note = f"Queue worker started (pid {worker.pid}); it logs to `{HF_REPO}/queue/worker.log`."
    mo.md(worker_note)
    return


@app.cell
def _(mo):
    # A form submits every field together with the click. Separate widgets plus a
    # run button raced: a click could launch before typed text reached the kernel.
    start_form = (
        mo.md("{mode} {name} {init}\n\n{extra}")
        .batch(
            mode=mo.ui.dropdown(["imitate", "selfplay"], value="imitate", label="Mode"),
            name=mo.ui.text(value="", label="Run name (blank: mode and time)"),
            init=mo.ui.text(value="", label="--init, a file in the HF repo (e.g. imitate-20261206-0100/best.pt)"),
            extra=mo.ui.text_area(
                value="--iterations 200 --eval-every 10 --num-envs 256 --minibatch-slots 131072",
                label="Extra trainer arguments",
                full_width=True,
            ),
        )
        .form(submit_button_label="Start training")
    )
    start_form
    return (start_form,)


@app.function
def trainer_pid(pid_file):
    """The running trainer's pid, or None when no trainer is alive."""
    import os

    if not pid_file.exists():
        return None
    pid = int(pid_file.read_text())
    try:
        # The kernel is the trainer's parent: reap it if it exited, or it lingers
        # as a zombie that still answers kill(pid, 0).
        reaped, _ = os.waitpid(pid, os.WNOHANG)
        return None if reaped == pid else pid
    except ChildProcessError:
        pass  # started by an earlier kernel; fall back to a liveness probe
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    return pid


@app.function
def live_runs(runs):
    """Names of the runs whose trainer is still alive, oldest first."""
    if not runs.exists():
        return []
    dirs = sorted((d for d in runs.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
    return [d.name for d in dirs if trainer_pid(d / "trainer.pid") is not None]


@app.cell
def _(HF_REPO, REPO, RUNS, RUNS_MAX, built, mo, os, start_form, subprocess, sys, time):
    from huggingface_hub import hf_hub_download

    form = start_form.value
    name = None if form is None else form["name"].strip() or f"{form['mode']}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    live = live_runs(RUNS)
    started = None
    if form is None:
        start_note = f"Ready on `{built}`. Fill in the form and press **Start training**."
    elif not os.environ.get("HF_TOKEN"):
        # Without the token nothing leaves the machine, and a restart loses the run.
        start_note = "Add `HF_TOKEN` in the Secrets panel first."
    elif len(live) >= RUNS_MAX:
        start_note = f"{len(live)} runs are going ({', '.join(live)}), one per CPU core. Stop one first."
    elif (RUNS / name).exists():
        # A fresh directory per run: never let a new run overwrite an old run's best.pt.
        start_note = f"`runs/{name}` already exists. Pick another run name."
    else:
        run_dir = RUNS / name
        trainer = [sys.executable, "-m", "py7wonders_ml.trainer", form["mode"], "--out", str(run_dir)]
        if form["init"].strip():
            # Raises if the file is not in the repo: never start from the wrong weights.
            init_path = hf_hub_download(HF_REPO, form["init"].strip(), local_dir=RUNS.parent / "init")
            trainer += ["--init", init_path]
        # An extra argument `hf:PATH` names a file in the HF repo, e.g.
        # `--opponent hf:champion-2e1/best.pt`; it is downloaded and passed as a local path.
        trainer += [
            hf_hub_download(HF_REPO, arg.removeprefix("hf:"), local_dir=RUNS.parent / "init") if arg.startswith("hf:") else arg
            for arg in form["extra"].split()
        ]
        command = [sys.executable, "-m", "py7wonders_ml.hub_sync", "--repo", HF_REPO, "--dir", str(run_dir), "--", *trainer]
        run_dir.mkdir(parents=True)
        (run_dir / "command.txt").write_text(f"commit: {built}\n{' '.join(trainer[1:])}\n")
        log_file = open(run_dir / "train.log", "w")  # noqa: SIM115 - owned by the child process for its lifetime
        process = subprocess.Popen(
            command,
            cwd=REPO / "python",
            # One CPU thread per run so parallel runs do not oversubscribe the
            # cores; the network's work happens on the GPU.
            env={**os.environ, "PY7W_RESOURCE_LIMITS": "off", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1"},
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # survives this cell being re-run
        )
        (run_dir / "trainer.pid").write_text(str(process.pid))
        started = name
        start_note = f"Started pid {process.pid} into `runs/{name}`, mirrored to `{HF_REPO}/{name}`: `{' '.join(trainer[1:])}`"
    mo.md(start_note)
    return (started,)


@app.cell
def _(RUNS, mo, started):
    # Rebuilt when a run starts, so the newest run is offered.
    started
    running = live_runs(RUNS)
    stop_form = mo.ui.dropdown(running, value=running[-1] if running else None, label="Run").form(
        submit_button_label="Stop run"
    )
    stop_form
    return (stop_form,)


@app.cell
def _(RUNS, mo, os, stop_form):
    mo.stop(stop_form.value is None)
    stopped = trainer_pid(RUNS / stop_form.value / "trainer.pid")
    if stopped is not None:
        # hub_sync leads its own session: the trainer stops, the final upload runs.
        os.killpg(stopped, 15)
    mo.md(f"Stopped `{stop_form.value}` (pid {stopped})." if stopped is not None else f"`{stop_form.value}` is not running.")
    return


@app.cell
def _(mo):
    refresh = mo.ui.refresh(default_interval="15s", label="Logs")
    refresh
    return (refresh,)


@app.cell
def _(RUNS, RUNS_MAX, mo, refresh):
    refresh
    # The newest runs first, as many as can run at once.
    logs = sorted(RUNS.glob("*/train.log"), key=lambda p: p.stat().st_mtime, reverse=True)[:RUNS_MAX]
    alive = set(live_runs(RUNS))

    def tail(log):
        state = "running" if log.parent.name in alive else "stopped"
        lines = "\n".join(log.read_text().splitlines()[-20:])
        return f"`runs/{log.parent.name}` ({state})\n```\n{lines}\n```"

    mo.md("\n\n".join(tail(log) for log in logs) if logs else "No run started yet.")
    return


if __name__ == "__main__":
    app.run()
