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
    from pathlib import Path

    import marimo as mo

    REPO_URL = "https://github.com/karlaugustnybo/7-wonders-ai.git"
    REPO = Path.home() / "7-wonders-ai"
    CARGO_BIN = Path.home() / ".cargo" / "bin"
    LOG = REPO / "python" / "checkpoints_action" / "train.log"
    return CARGO_BIN, LOG, Path, REPO, REPO_URL, mo, os, shutil, subprocess, sys


@app.cell
def _(mo):
    mo.md(r"""
    # Train on molab

    1. **Build** clones the repo at the chosen ref and compiles the engine
       (first build: a few minutes for Rust).
    2. **Start** runs the trainer in the background; the log refreshes below.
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
    mode = mo.ui.dropdown(["imitate", "selfplay"], value="imitate", label="Mode")
    out = mo.ui.text(value="checkpoints_action/imitate", label="Output dir (under python/)")
    init = mo.ui.text(value="", label="--init checkpoint (selfplay)")
    extra = mo.ui.text_area(
        value="--iterations 200 --eval-every 10 --num-envs 256 --minibatch-slots 131072",
        label="Extra trainer arguments",
        full_width=True,
    )
    start_button = mo.ui.run_button(label="Start training")
    mo.vstack([mo.hstack([mode, out, init], justify="start"), extra, start_button])
    return extra, init, mode, out, start_button


@app.cell
def _(LOG, REPO, built, extra, init, mo, mode, os, out, start_button, subprocess, sys):
    mo.stop(not start_button.value, mo.md(f"Ready on `{built}`. Press **Start training**."))
    command = [sys.executable, "-m", "py7wonders_ml.trainer", mode.value, "--out", out.value]
    if init.value.strip():
        command += ["--init", init.value.strip()]
    command += extra.value.split()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(LOG, "w")  # noqa: SIM115 - owned by the child process for its lifetime
    process = subprocess.Popen(
        command,
        cwd=REPO / "python",
        env={**os.environ, "PY7W_RESOURCE_LIMITS": "off", "PYTHONUNBUFFERED": "1"},
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # survives this cell being re-run
    )
    mo.md(f"Started pid {process.pid}: `{' '.join(command[1:])}`")
    return (process,)


@app.cell
def _(mo):
    refresh = mo.ui.refresh(default_interval="15s", label="Log")
    refresh
    return (refresh,)


@app.cell
def _(LOG, mo, refresh):
    refresh
    log_tail = "\n".join(LOG.read_text().splitlines()[-40:]) if LOG.exists() else "(no log yet)"
    mo.md(f"```\n{log_tail}\n```")
    return


@app.cell
def _(REPO, mo, refresh):
    refresh
    checkpoints = sorted((REPO / "python" / "checkpoints_action").glob("**/*.pt"))
    downloads = [
        mo.download(data=path.read_bytes(), filename=f"{path.parent.name}-{path.name}", label=str(path.relative_to(REPO)))
        for path in checkpoints
    ]
    mo.vstack(downloads) if downloads else mo.md("No checkpoints yet.")
    return


if __name__ == "__main__":
    app.run()
