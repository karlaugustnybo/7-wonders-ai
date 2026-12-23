"""The queue worker's dependency rule: a run waits for the runs it reads.

    cd python && uv run --with huggingface_hub python -m pytest tests/test_molab_queue.py
"""

from py7wonders_ml.molab_queue import Entry, dependencies, schedule


def entry(name: str, *args: str) -> Entry:
    return Entry(name, "main", "selfplay", args)


def test_dependencies_are_hf_run_folders():
    e = entry("b", "--init", "hf:a/best.pt", "--opponent", "hf:frozen/x.pt", "--lr", "1e-4")
    assert dependencies(e) == {"a", "frozen"}
    assert dependencies(entry("c", "--iterations", "5")) == set()
    assert dependencies(entry("d", "--opponent", "mix:pikl@0.03:hf:a/best.pt@1^0.05:hf:b/latest.pt")) == {"a", "b"}


def test_waits_for_live_and_queued_runs():
    a = entry("a")
    b = entry("b", "--init", "hf:a/best.pt")
    c = entry("c", "--init", "hf:champion/best.pt")  # not a queued run: on the hub already
    ready, blocked = schedule([a, b, c], live=set(), failed=set())
    assert ready == [a, c]
    assert blocked == []
    ready, _ = schedule([b], live={"a"}, failed=set())
    assert ready == []
    # Once a has exited cleanly it is neither live nor pending.
    ready, _ = schedule([b], live=set(), failed=set())
    assert ready == [b]


def test_a_failed_dependency_blocks_for_good():
    b = entry("b", "--init", "hf:a/best.pt")
    ready, blocked = schedule([b], live=set(), failed={"a"})
    assert ready == []
    assert blocked == [b]
