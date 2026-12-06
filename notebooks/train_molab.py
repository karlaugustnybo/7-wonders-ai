# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "maturin>=1.16,<2.0",
#     "numpy>=1.24",
#     "torch>=2.0",
# ]
# ///
"""Train the action-scoring policy on a molab GPU machine.

Clones the repo from GitHub, builds the Rust engine (`py7wonders`), and runs
`py7wonders_ml.trainer` as a background process so training survives cell
re-runs. Download the checkpoints at the bottom and judge them locally with
the standard arena (see BENCHMARK.md); this notebook only trains.

Open it from your molab workspace ("Sync to workspace"), not as a temporary
GitHub session: only the notebook's own directory persists, and every run
writes its checkpoints and log to `runs/<name>/` there. The clone and build
live in the home directory and are redone after a server restart.

The 2-core/4 GB budget in AGENTS.md protects the shared development machine,
so it is switched off here with PY7W_RESOURCE_LIMITS=off.
"""

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import shutil
    import subprocess
    import sys
    import time
    from pathlib import Path

    import marimo as mo

    REPO_URL = "https://github.com/karlaugustnybo/7-wonders-ai.git"
    REPO = Path.home() / "7-wonders-ai"
    CARGO_BIN = Path.home() / ".cargo" / "bin"
    # Persistent: survives server restarts in a workspace notebook.
    RUNS = mo.notebook_dir() / "runs"
    CURRENT_RUN = RUNS / "current.txt"
    # Ephemeral on purpose: a pid from a dead server could be reused by an
    # unrelated process on the next one.
    PID_FILE = Path.home() / "train.pid"
    return CARGO_BIN, CURRENT_RUN, PID_FILE, REPO, REPO_URL, RUNS, mo, os, shutil, subprocess, sys, time


@app.cell
def _(mo):
    mo.md(r"""
    # Train on molab

    1. **Build** clones the repo at the chosen ref and compiles the engine
       (first build: a few minutes for Rust).
    2. **Start** runs the trainer in the background into `runs/<name>/`,
       which persists across server restarts; the log refreshes below.
    3. **Download** the checkpoints and evaluate them locally with
       `benchmark strength --suite standard --log`.
    """)
    return


@app.cell
def _(mo):
    ref = mo.ui.text(value="main", label="Git ref")
    build_button = mo.ui.run_button(label="Build")
    mo.hstack([ref, build_button], justify="start")
    return build_button, ref


@app.cell
def _(CARGO_BIN, REPO, REPO_URL, build_button, mo, os, ref, shutil, subprocess, sys):
    mo.stop(not build_button.value, mo.md("Press **Build** to fetch and compile."))

    build_env = {**os.environ, "PATH": f"{CARGO_BIN}{os.pathsep}{os.environ['PATH']}"}

    def run(cmd, cwd=None):
        """Run a setup command; raise with its output if it fails."""
        result = subprocess.run(cmd, cwd=cwd, env=build_env, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"{' '.join(map(str, cmd))} failed:\n{result.stdout}\n{result.stderr}")
        return result.stdout.strip()

    if not (REPO / ".git").exists():
        run(["git", "clone", REPO_URL, str(REPO)])
    run(["git", "fetch", "origin", ref.value], cwd=REPO)
    run(["git", "checkout", "--force", "FETCH_HEAD"], cwd=REPO)
    commit = run(["git", "log", "-1", "--format=%h %s"], cwd=REPO)

    if shutil.which("cargo", path=build_env["PATH"]) is None:
        run(["sh", "-c", "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"])
    # maturin compiles the PyO3 extension into this kernel's environment.
    run([sys.executable, "-m", "maturin", "build", "--release", "--out", str(REPO / "wheels")], cwd=REPO)
    wheels = sorted((REPO / "wheels").glob("py7wonders-*.whl"), key=lambda p: p.stat().st_mtime)
    if shutil.which("uv"):
        run(["uv", "pip", "install", "--python", sys.executable, "--force-reinstall", str(wheels[-1])])
    else:
        run([sys.executable, "-m", "pip", "install", "--force-reinstall", str(wheels[-1])])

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
    mo.md(f"Built `{commit}`  \n`{machine}`")
    return (built,)


@app.cell
def _(mo):
    # A form submits every field together with the click. Separate widgets plus a
    # run button raced: a click could launch before typed text reached the kernel.
    start_form = (
        mo.md("{mode} {name} {init}\n\n{extra}")
        .batch(
            mode=mo.ui.dropdown(["imitate", "selfplay"], value="imitate", label="Mode"),
            name=mo.ui.text(value="", label="Run name (blank: mode and time)"),
            init=mo.ui.text(value="", label="--init, under runs/ (e.g. imitate-20261206-0100/best.pt)"),
            extra=mo.ui.text_area(
                value="--iterations 200 --eval-every 10 --num-envs 256 --minibatch-slots 131072",
                label="Extra trainer arguments",
                full_width=True,
            ),
        )
        .form(submit_button_label="Start training")
    )
    stop_button = mo.ui.run_button(label="Stop training")
    mo.vstack([start_form, stop_button])
    return start_form, stop_button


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


@app.cell
def _(CURRENT_RUN, PID_FILE, REPO, RUNS, built, mo, os, start_form, subprocess, sys, time):
    mo.stop(start_form.value is None, mo.md(f"Ready on `{built}`. Fill in the form and press **Start training**."))
    running = trainer_pid(PID_FILE)
    mo.stop(running is not None, mo.md(f"Trainer pid {running} is still running. Stop it first."))
    form = start_form.value
    name = form["name"].strip() or f"{form['mode']}-{time.strftime('%Y%m%d-%H%M', time.gmtime())}"
    run_dir = RUNS / name
    # A fresh directory per run: never let a new run overwrite an old run's best.pt.
    mo.stop(run_dir.exists(), mo.md(f"`runs/{name}` already exists. Pick another run name."))
    command = [sys.executable, "-m", "py7wonders_ml.trainer", form["mode"], "--out", str(run_dir)]
    if form["init"].strip():
        init_path = RUNS / form["init"].strip()
        mo.stop(not init_path.is_file(), mo.md(f"No checkpoint at `runs/{form['init'].strip()}`."))
        command += ["--init", str(init_path)]
    command += form["extra"].split()
    run_dir.mkdir(parents=True)
    (run_dir / "command.txt").write_text(f"commit: {built}\n{' '.join(command[1:])}\n")
    log_file = open(run_dir / "train.log", "w")  # noqa: SIM115 - owned by the child process for its lifetime
    process = subprocess.Popen(
        command,
        cwd=REPO / "python",
        env={**os.environ, "PY7W_RESOURCE_LIMITS": "off", "PYTHONUNBUFFERED": "1"},
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # survives this cell being re-run
    )
    PID_FILE.write_text(str(process.pid))
    CURRENT_RUN.write_text(name)
    mo.md(f"Started pid {process.pid} into `runs/{name}`: `{' '.join(command[1:])}`")
    return


@app.cell
def _(PID_FILE, mo, os, stop_button):
    mo.stop(not stop_button.value)
    stopped = trainer_pid(PID_FILE)
    if stopped is not None:
        os.killpg(stopped, 15)  # the trainer leads its own session, so this stops only it
    mo.md(f"Stopped pid {stopped}." if stopped is not None else "No trainer is running.")
    return


@app.cell
def _(mo):
    refresh = mo.ui.refresh(default_interval="15s", label="Log")
    refresh
    return (refresh,)


@app.cell
def _(CURRENT_RUN, RUNS, mo, refresh):
    refresh
    current = CURRENT_RUN.read_text().strip() if CURRENT_RUN.exists() else None
    log = RUNS / current / "train.log" if current else None
    log_tail = "\n".join(log.read_text().splitlines()[-40:]) if log and log.exists() else "(no log yet)"
    mo.md(f"`runs/{current}`\n```\n{log_tail}\n```" if current else "No run started yet.")
    return


@app.cell
def _(RUNS, mo, refresh):
    refresh
    files = sorted([*RUNS.glob("*/*.pt"), *RUNS.glob("*/train.log")])
    # Read lazily: a byte payload would re-send every checkpoint on each refresh.
    downloads = [
        mo.download(
            data=lambda path=path: path.read_bytes(),
            filename=f"{path.parent.name}-{path.name}",
            label=str(path.relative_to(RUNS.parent)),
        )
        for path in files
    ]
    mo.vstack(downloads) if downloads else mo.md("No checkpoints yet.")
    return


if __name__ == "__main__":
    app.run()
