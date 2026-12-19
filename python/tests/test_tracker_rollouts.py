"""The app's rollouts spec: PATH@TEMPERATURE, optionally ^WEIGHT:ANCHOR.

    cd python && uv run python -m pytest tests/test_tracker_rollouts.py
"""

import pytest

from py7wonders_ml.tracker_api import ANCHOR_WEIGHT_MAX, BadGame, Rollouts, parse_rollouts, rollouts_files

PEOPLE = "checkpoints_hub/pf2-a-e120/best.pt"
STRONG = "checkpoints_hub/y5-heavy-forks/best.pt"


def test_plain_and_anchored_specs_parse():
    assert parse_rollouts(f"{PEOPLE}@0.3") == Rollouts(PEOPLE, 0.3, 0.0, "")
    assert parse_rollouts("self@0") == Rollouts("self", 0.0, 0.0, "")
    anchored = parse_rollouts(f"{PEOPLE}@1^0.05:{STRONG}")
    assert anchored == Rollouts(PEOPLE, 1.0, 0.05, STRONG)
    assert rollouts_files(anchored) == [PEOPLE, STRONG]
    assert rollouts_files(parse_rollouts(f"self@1^0.05:{STRONG}")) == [STRONG]


@pytest.mark.parametrize("spec", [
    None,
    PEOPLE,  # no temperature
    "@0.3",  # no path
    f"{PEOPLE}@warm",
    f"{PEOPLE}@-0.1",
    f"{PEOPLE}@1^0.05",  # an anchor without a path
    f"{PEOPLE}@1^0.05:",
    f"{PEOPLE}@1^:{STRONG}",
    f"{PEOPLE}@1^0:{STRONG}",  # a zero weight is no anchor
    f"{PEOPLE}@1^{ANCHOR_WEIGHT_MAX * 2}:{STRONG}",
])
def test_broken_specs_are_the_requests_error(spec):
    with pytest.raises(BadGame):
        parse_rollouts(spec)


def test_anchor_weight_boundary():
    assert parse_rollouts(f"{PEOPLE}@1^{ANCHOR_WEIGHT_MAX}:{STRONG}").anchor_weight == ANCHOR_WEIGHT_MAX
    with pytest.raises(BadGame):
        parse_rollouts(f"{PEOPLE}@1^{ANCHOR_WEIGHT_MAX + 1e-6}:{STRONG}")
