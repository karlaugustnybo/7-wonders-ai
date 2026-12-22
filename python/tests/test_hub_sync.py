"""The last upload of a run carries files that exist nowhere else, so it is retried."""

import argparse
import os

import pytest

pytest.importorskip("huggingface_hub")  # only molab needs it: uv run --with huggingface_hub

from py7wonders_ml import hub_sync  # noqa: E402


class FlakyHub:
    def __init__(self, failures: int):
        self.failures, self.calls = failures, 0

    def upload_folder(self, folder_path, **_):
        self.calls += 1
        # As on molab, where hub_sync's own messages go to the log it uploads.
        os.utime(folder_path / "train.log", (self.calls, self.calls))
        if self.calls <= self.failures:
            raise ConnectionError("hub unreachable")


def upload_last(tmp_path, monkeypatch, failures: int) -> FlakyHub:
    monkeypatch.setattr(hub_sync, "FINAL_RETRY_S", 0.0)
    (tmp_path / "train.log").write_text("done")
    hub = FlakyHub(failures)
    hub_sync.upload_last(hub, argparse.Namespace(repo="repo", dir=tmp_path), {})
    return hub


def test_the_last_upload_is_tried_until_it_lands(tmp_path, monkeypatch):
    assert upload_last(tmp_path, monkeypatch, failures=0).calls == 1
    assert upload_last(tmp_path, monkeypatch, failures=3).calls == 4


def test_the_last_upload_gives_up_at_its_limit(tmp_path, monkeypatch, capsys):
    assert upload_last(tmp_path, monkeypatch, failures=1000).calls == hub_sync.FINAL_UPLOADS_MAX
    assert "only on this machine" in capsys.readouterr().err
