"""Average the weights of fine-tuned checkpoints (a model soup).

Runs fine-tuned from one checkpoint usually stay in one loss basin, where the
average of their weights can beat each of them (Wortsman et al. 2022).

    cd python && uv run python -m py7wonders_ml.soup OUT.pt A.pt B.pt [C.pt ...]

Every input must be the same architecture and size. A head that only some
inputs carry (the aux head) is dropped from the soup, since averaging it
with nothing would halve it.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from . import action_net  # noqa: E402

# Config keys that may differ between soup ingredients; the rest must match.
OPTIONAL_HEADS = {"aux_outputs": "aux_head."}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.soup")
    ap.add_argument("out", type=Path)
    ap.add_argument("inputs", nargs="+", type=Path)
    args = ap.parse_args(argv)
    assert len(args.inputs) >= 2, "a soup needs at least two checkpoints"
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in args.inputs]
    soup = average(ckpts)
    model = action_net.from_checkpoint(soup)
    action_net.save(model, args.out, soup_of=[str(p) for p in args.inputs])
    print(f"averaged {len(ckpts)} checkpoints into {args.out}")


def average(ckpts: list[dict]) -> dict:
    """A checkpoint dict whose weights are the mean of ``ckpts``'."""
    first = ckpts[0]
    config = dict(first["config"])
    dropped: list[str] = []
    for key, prefix in OPTIONAL_HEADS.items():
        if len({c["config"].get(key, 0) for c in ckpts}) > 1:
            config[key] = 0
            dropped.append(prefix)
    for c in ckpts:
        assert c["architecture"] == first["architecture"], "mixed architectures"
        for key, value in c["config"].items():
            if key not in OPTIONAL_HEADS:
                assert config.get(key) == value, f"config {key} differs: {config.get(key)} vs {value}"
    names = [n for n in first["model_state_dict"] if not any(n.startswith(p) for p in dropped)]
    weights = {}
    for name in names:
        tensors = [c["model_state_dict"][name].float() for c in ckpts]
        weights[name] = torch.stack(tensors).mean(0).to(first["model_state_dict"][name].dtype)
    return {"architecture": first["architecture"], "config": config, "model_state_dict": weights}


if __name__ == "__main__":
    main()
