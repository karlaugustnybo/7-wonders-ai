"""Project resource budget: 2 CPU cores and 4 GB of memory, per run.

Call ``apply_limits()`` at the top of any training/eval entry point, before
heavy work starts. It caps torch/BLAS threads at 2 and starts a watchdog that
kills the process once its memory footprint passes the limit.

Memory is measured as the *physical footprint* (macOS ``phys_footprint``,
Linux RSS + swap), which includes compressed and swapped-out pages. Plain RSS
hides those: on macOS a process can sit at a modest RSS while gigabytes sit in
the compressor or swap, so RSS alone is not a safe gauge.

The budget protects the shared development machine. A dedicated host (the
molab GPU machine) opts out with ``PY7W_RESOURCE_LIMITS=off``; nothing else
turns it off.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time

MAX_THREADS = 2
MAX_MEMORY_MB = 4096
LIMITS_ENV = "PY7W_RESOURCE_LIMITS"

_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
)

# macOS rusage_info_v4: 16-byte uuid, then uint64 fields. Indices of the
# fields we read (see <sys/resource.h>).
_RUSAGE_INFO_V4 = 4
_RI_PHYS_FOOTPRINT = 7
_RI_LIFETIME_MAX_PHYS_FOOTPRINT = 28


def _darwin_rusage() -> tuple[int, int] | None:
    """(current, lifetime peak) phys_footprint in bytes, or None."""
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    except OSError:
        return None
    buf = (ctypes.c_uint64 * 64)()  # larger than any rusage_info version
    if libc.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V4, ctypes.byref(buf)) != 0:
        return None
    fields = ctypes.cast(ctypes.addressof(buf) + 16, ctypes.POINTER(ctypes.c_uint64))
    return int(fields[_RI_PHYS_FOOTPRINT]), int(fields[_RI_LIFETIME_MAX_PHYS_FOOTPRINT])


def _linux_status() -> tuple[int, int] | None:
    try:
        with open("/proc/self/status") as f:
            kv = dict(line.split(":", 1) for line in f if ":" in line)
    except OSError:
        return None

    def kb(key: str) -> int:
        return int(kv.get(key, "0 kB").split()[0]) * 1024

    swap = kb("VmSwap")
    return kb("VmRSS") + swap, kb("VmHWM") + swap


def footprint_mb() -> tuple[float, float]:
    """(current, peak) memory footprint of this process in MB, incl. swap."""
    usage = _darwin_rusage() if sys.platform == "darwin" else _linux_status()
    if usage is None:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_b = peak if sys.platform == "darwin" else peak * 1024
        return peak_b / 2**20, peak_b / 2**20
    return usage[0] / 2**20, usage[1] / 2**20


def _watchdog(limit_mb: float, interval: float) -> None:
    while True:
        current, _ = footprint_mb()
        if current > limit_mb:
            sys.stderr.write(
                f"\n[resources] memory footprint {current:.0f} MB exceeds the "
                f"{limit_mb:.0f} MB project limit; aborting.\n"
            )
            sys.stderr.flush()
            os._exit(137)
        time.sleep(interval)


_applied = False


def apply_limits(
    threads: int = MAX_THREADS, memory_mb: float = MAX_MEMORY_MB, interval: float = 0.5
) -> None:
    """Cap compute threads and enforce the memory budget for this process.

    Thread env vars only affect libraries initialised afterwards, so call this
    before importing numpy/torch where possible; torch's own pools are capped
    directly. Child processes (e.g. DataLoader workers) are not covered: keep
    ``num_workers=0``.
    """
    global _applied
    if _applied:
        return
    _applied = True
    if os.environ.get(LIMITS_ENV) == "off":
        return
    for var in _THREAD_ENV:
        os.environ[var] = str(threads)
    if "torch" in sys.modules or _torch_importable():
        import torch

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # already set once the pool has started
    threading.Thread(target=_watchdog, args=(memory_mb, interval), daemon=True).start()


def _torch_importable() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def take_threads_arg(argv: list[str]) -> list[str]:
    """Remove ``--threads N`` from ``argv`` and give torch, and so ``VecEnv``,
    N threads; returns the remaining arguments.

    The molab queue worker starts every run with ``OMP_NUM_THREADS=1`` so
    parallel runs share the 4 cores, and this flag lets one run take more.
    Under the project budget N may not exceed ``MAX_THREADS``.
    """
    if "--threads" not in argv:
        return argv
    index = argv.index("--threads")
    assert index + 1 < len(argv), "--threads takes a count"
    threads = int(argv[index + 1])
    assert threads >= 1, f"--threads must be at least 1, got {threads}"
    if os.environ.get(LIMITS_ENV) != "off":
        assert threads <= MAX_THREADS, f"--threads {threads} exceeds the {MAX_THREADS}-thread project budget"
    import torch

    torch.set_num_threads(threads)
    return argv[:index] + argv[index + 2 :]


class GpuMonitor:
    """Whole-device GPU load, for the trainer's per-iteration log line.

    A daemon thread samples NVML's utilisation and memory every ``interval``
    seconds, so ``take()`` reports the mean busy share and the peak memory
    over the whole iteration rather than the instant after the update. Those
    are for the device, not this process, so with several runs on one GPU
    they show what is left; ``run_peak`` is this process's own peak.
    Construct it only when CUDA is in use; NVML comes with ``nvidia-ml-py``.
    """

    def __init__(self, interval: float = 0.5) -> None:
        import pynvml

        pynvml.nvmlInit()
        self._nvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self._lock = threading.Lock()
        self._busy_sum = 0
        self._samples = 0
        self._used_max = 0
        threading.Thread(target=self._sample, args=(interval,), daemon=True).start()

    def _sample(self, interval: float) -> None:
        while True:  # Runs for the life of the process, as a daemon.
            busy = self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
            used = self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used
            with self._lock:
                self._busy_sum += busy
                self._samples += 1
                self._used_max = max(self._used_max, used)
            time.sleep(interval)

    def take(self) -> str:
        """``gpu=B% gpu_mem_max=M/TGB run_peak=RGB``: since the last call,
        the device's mean busy share and peak memory in use; and this
        process's peak memory reserved by torch over its whole life."""
        import torch

        memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
        with self._lock:
            busy, samples, used_max = self._busy_sum, self._samples, self._used_max
            self._busy_sum = self._samples = 0
            self._used_max = 0
        # An iteration shorter than one interval has no samples yet.
        busy_text = f"{busy / samples:.0f}%" if samples else "n/a"
        used_max = max(used_max, memory.used)
        run_peak = torch.cuda.max_memory_reserved() / 2**30
        return (
            f"gpu={busy_text} gpu_mem_max={used_max / 2**30:.1f}/{memory.total / 2**30:.0f}GB"
            f" run_peak={run_peak:.1f}GB"
        )
