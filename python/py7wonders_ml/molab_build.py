"""Install the ``py7wonders`` extension on molab, from a cached wheel when possible.

molab wipes its disk when the server stops, so every new server would
otherwise install rustup and compile the engine again. The wheel depends only
on the Rust sources and the Python/platform tag, so it is cached in the Hugging
Face repo under ``wheels/<key>-<tag>/``, where ``key`` is the last commit that
touched a build input. A restart on unchanged Rust code then downloads about a
megabyte instead of building; a Python-only commit reuses the wheel too.

    python -m py7wonders_ml.molab_build --repo USER/7-wonders-checkpoints

Run from a clean checkout (the notebook's build cell does this). Without
``HF_TOKEN`` it builds every time and caches nothing. Prints one line per
step with its duration.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from huggingface_hub import HfApi, hf_hub_download

REPO = Path(__file__).resolve().parents[2]
CARGO_BIN = Path.home() / ".cargo" / "bin"
# Everything that changes the compiled wheel. Python sources are not in it.
BUILD_INPUTS = ["crates", "Cargo.toml", "Cargo.lock", "pyproject.toml", ".cargo"]
# Packages a run needs beyond the notebook's header. molab installs the header
# only when a server starts, so a ref that needs a newer package installs it
# here, on the running server. A no-op once present.
RUNTIME_PACKAGES = ["wandb>=0.19", "nvidia-ml-py>=12"]  # nvidia-ml-py: GpuMonitor

T = TypeVar("T")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = REPO / "wheels"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    folder = f"wheels/{build_key()}-{python_tag()}"
    api = HfApi() if os.environ.get("HF_TOKEN") else None

    wheel = None
    if api is not None:
        wheel = timed("download cached wheel", lambda: download_wheel(api, args.repo, folder, out))
    if wheel is None:
        wheel = timed("build wheel", lambda: build_wheel(out))
        if api is not None:
            timed("upload wheel to cache", lambda: upload_wheel(api, args.repo, folder, wheel))
    timed("install wheel", lambda: install_wheel(wheel, args.target))
    timed("install runtime packages", lambda: install(RUNTIME_PACKAGES))
    print(f"installed {wheel.name} ({folder})")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, help="Hugging Face repo that holds the wheel cache")
    parser.add_argument(
        "--target",
        type=Path,
        help="install the engine into this directory (put it on PYTHONPATH) instead of the shared environment",
    )
    return parser.parse_args(argv)


def build_key() -> str:
    """The last commit that changed a build input, so unrelated commits share a wheel."""
    status = git("status", "--porcelain", "--", *BUILD_INPUTS)
    assert not status, f"build inputs have uncommitted changes, the cache key would lie:\n{status}"
    key = git("log", "-1", "--format=%h", "--", *BUILD_INPUTS)
    assert key, "no commit touches the build inputs"
    return key


def python_tag() -> str:
    """Interpreter and platform the wheel is built for, e.g. ``cp312-linux-x86_64``."""
    return f"cp{sys.version_info.major}{sys.version_info.minor}-{sysconfig.get_platform()}"


def download_wheel(api: HfApi, repo: str, folder: str, out: Path) -> Path | None:
    """The cached wheel in ``out``, or None on a cache miss."""
    files = [f for f in api.list_repo_files(repo) if f.startswith(f"{folder}/") and f.endswith(".whl")]
    if not files:
        print("cache miss")
        return None
    assert len(files) == 1, f"several wheels cached under {folder}: {files}"
    path = Path(hf_hub_download(repo, files[0], local_dir=out))
    # Keep the wheel's own file name: pip reads its tags from it.
    return path.rename(out / path.name)


def build_wheel(out: Path) -> Path:
    if shutil.which("cargo", path=build_path()) is None:
        timed("install rustup", lambda: run(["sh", "-c", "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"]))
    # .cargo/config.toml caps jobs at 2 for the shared development machine;
    # molab is a machine of its own, so use every core.
    env = {"CARGO_BUILD_JOBS": str(os.cpu_count() or 2)}
    run([sys.executable, "-m", "maturin", "build", "--release", "--out", str(out)], env)
    wheels = list(out.glob("py7wonders-*.whl"))
    assert len(wheels) == 1, f"expected one wheel in {out}, found {wheels}"
    return wheels[0]


def upload_wheel(api: HfApi, repo: str, folder: str, wheel: Path) -> None:
    # The wheel is installed either way; a failed upload only costs the next build.
    try:
        api.upload_file(
            path_or_fileobj=str(wheel),
            path_in_repo=f"{folder}/{wheel.name}",
            repo_id=repo,
            commit_message=f"Cache {folder}",
        )
    except Exception as error:  # noqa: BLE001 - any upload failure is non-fatal here
        print(f"wheel upload failed, not cached: {error}")


def install_wheel(wheel: Path, target: Path | None) -> None:
    """Into the shared environment, or into ``target`` so runs at different refs
    on one server each import their own engine. The wheel has no dependencies."""
    if target is None:
        install(["--force-reinstall", str(wheel)])
        return
    shutil.rmtree(target, ignore_errors=True)
    install(["--no-deps", "--target", str(target), str(wheel)])


def install(arguments: list[str]) -> None:
    if shutil.which("uv"):
        run(["uv", "pip", "install", "--python", sys.executable, *arguments])
    else:
        run([sys.executable, "-m", "pip", "install", *arguments])


def timed(step: str, action: Callable[[], T]) -> T:
    start = time.monotonic()
    result = action()
    print(f"{step}: {time.monotonic() - start:.1f} s", flush=True)
    return result


def build_path() -> str:
    return f"{CARGO_BIN}{os.pathsep}{os.environ['PATH']}"


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    """Run a build command; raise with its output if it fails."""
    result = subprocess.run(
        cmd,
        cwd=REPO,
        env={**os.environ, "PATH": build_path(), **(env or {})},
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{result.stdout}\n{result.stderr}")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


if __name__ == "__main__":
    sys.exit(main())
