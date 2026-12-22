"""The viewer's own leaders at a followed BGA table, from their private notes."""

from py7wonders_ml import bga_leaders_live as live
from py7wonders_ml.bga_leaders import LEADERS

TYPES = sorted(LEADERS)[:8]  # BGA's types of eight leaders
SEAT = {"71": 0, "72": 1, "73": 2}


def cards(*indices: int) -> dict:
    """BGA's cards for some of ``TYPES``; card ids are 100 + the index."""
    return {str(100 + i): {"id": str(100 + i), "type": str(TYPES[i])} for i in indices}


def leader(index: int) -> int:
    return LEADERS[TYPES[index]]


def note(kind: str, **args) -> dict:
    return {"type": kind, "args": args}


def deal(*indices: int, held: bool = False) -> dict:
    return note("newLeaderHand", cards=cards(*indices), noRotation=held)


def keep(index: int) -> dict:
    return note("leaderChosen", card=cards(index)[str(100 + index)])


def drafts(notes: list[dict]) -> list[dict]:
    found = live.read(notes, SEAT, viewer=0)
    return live.whole_log(found, [], [0, 2, 4], viewer=0)


WHOLE_DRAFT = [
    {"type": "draft", "hand": sorted(map(leader, hand)), "keep": leader(kept)}
    for hand, kept in (((0, 1, 2, 3), 0), ((4, 5, 6), 4), ((1, 2), 1), ((7,), 7))
]


def test_a_whole_draft_is_read_with_the_last_leader_nobody_is_asked_about():
    notes = [deal(0, 1, 2, 3), keep(0), deal(4, 5, 6), keep(4), deal(1, 2), keep(1), deal(0, 4, 1, 7, held=True)]
    assert drafts(notes) == WHOLE_DRAFT


def test_a_choice_told_after_the_next_hand_belongs_to_its_own_round():
    notes = [deal(0, 1, 2, 3), deal(4, 5, 6), keep(0), keep(4), deal(1, 2), keep(1), deal(0, 4, 1, 7, held=True)]
    assert drafts(notes) == WHOLE_DRAFT


def test_a_log_that_starts_after_the_first_hand_leaves_that_hand_empty():
    notes = [keep(0), deal(4, 5, 6), keep(4), deal(1, 2), keep(1), deal(0, 4, 1, 7, held=True)]
    assert drafts(notes) == [{**WHOLE_DRAFT[0], "hand": []}, *WHOLE_DRAFT[1:]]


def test_the_page_shows_the_draft_hand_the_log_lacks():
    own = live.read([], SEAT, viewer=0).own
    assert own.pending() is None
    own.show_draft({"hand": cards(0, 1, 2, 3), "player": {}})
    assert own.pending() == WHOLE_DRAFT[0]["hand"]
    own.show_draft({"hand": cards(4, 5, 6), "player": cards(0)})
    assert own.rounds_done() == 1
    assert own.pending() == WHOLE_DRAFT[1]["hand"]


def test_a_leader_played_face_down_is_named_by_the_choice():
    own = live.OwnLeaders(held={100: leader(0), 101: leader(1)}, chosen=101, drafted=True)
    step = {"type": "recruit", "plays": [{"seat": 0, "kind": "discard", "leader": None}, {"seat": 1, "kind": "discard", "leader": None}]}
    own.play(step, viewer=0)
    assert step["hand"] == sorted((leader(0), leader(1)))
    assert [play["leader"] for play in step["plays"]] == [leader(1), None]
    assert own.pending() == [leader(0)]


def test_a_face_down_leader_no_note_named_is_the_one_gone_from_the_next_hand():
    own = live.OwnLeaders(held={100: leader(0), 101: leader(1)}, drafted=True)
    play = {"seat": 0, "kind": "discard", "leader": None}
    own.play({"type": "recruit", "plays": [play]}, viewer=0)
    own.hand({101: leader(1)}, no_rotation=True)
    assert play["leader"] == leader(0)


def test_the_page_is_told_whether_the_recruitment_is_done():
    def packets(*states: int) -> list[dict]:
        return [{"packet_id": str(i), "data": [note("gameStateChange", id=state)]} for i, state in enumerate(states)]

    assert live.told(packets(live.STATE_RECRUIT, live.STATE_ENTOMB), expert=False)["recruited"]
    assert not live.told(packets(live.STATE_RECRUIT, live.STATE_TURN, live.STATE_ENTOMB), expert=False)["recruited"]
    buried = [{"packet_id": "1", "data": [note("leaderBuried", player_id=72, cardType=str(TYPES[3]))]}]
    assert live.told(buried, expert=True)["entombed"] == {"72": [leader(3)]}
