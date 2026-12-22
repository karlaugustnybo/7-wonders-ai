"""The Leaders side of a BGA table followed live, from the viewer's seat.

``bga_leaders`` reads what everyone at a Leaders table sees. The viewer's
private notes add their own leaders, which ``read`` puts together:

- ``newLeaderHand``: a hand passed to them in the draft, or, once the draft is
  over, the leaders they hold as an age begins (``noRotation``).
- ``leaderChosen``: the leader they kept from a draft hand. The last hand is a
  single leader, which nobody is asked about.
- ``leadersReceived``: what Roma (Night) drew from the box.
- ``cardChosen`` with ``isLeader``: the leader they play, face up or down.

BGA's log may start after the first draft hand was dealt. BGA's game page then
shows it (``OwnLeaders.show_draft``); without the page, that round is logged
with an empty hand and the leader kept from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import py7wonders

from . import bga_games, bga_leaders

DRAFT_ROUNDS = bga_leaders.DRAFT_ROUNDS
STATE_DRAFT = 17  # every seat keeps a leader from its hand
STATE_DRAFT_ROUND_ENDS = 18
STATE_AGE_STARTS = 20  # this state and later ones come after the draft
STATE_RECRUIT = 23  # every seat plays a leader
STATE_TURN = 30  # every seat plays a card
STATE_ROMA_RECRUITS = bga_leaders.STATE_ROMA_RECRUITS
STATE_ENTOMB = 55  # Abu Simbel buries a leader
DRAFT_STATES = (STATE_DRAFT, STATE_DRAFT_ROUND_ENDS)
LEADER_CHOICE_STATES = (STATE_RECRUIT, STATE_ROMA_RECRUITS)
FREE_FLAGS_MAX = bga_games.RETRIES_MAX + bga_leaders.FREE_RETRIES_MAX


@dataclass
class OwnLeaders:
    """The viewer's leaders as the notes tell them, by BGA card id."""

    known: dict[int, int] = field(default_factory=dict)  # every leader shown to them: card id -> leader
    dealt: dict[int, dict[int, int]] = field(default_factory=dict)  # draft round -> the hand
    kept: dict[int, int] = field(default_factory=dict)  # draft round -> the card kept
    held: dict[int, int] = field(default_factory=dict)  # in hand, not yet played
    drawn: dict[int, int] = field(default_factory=dict)  # from the box
    chosen: int | None = None  # the card picked for the step in progress
    drafted: bool = False
    unnamed: dict | None = None  # the last play whose leader no note named

    def hand(self, cards: dict[int, int], no_rotation: bool) -> None:
        if no_rotation or self.drafted or (len(cards) == DRAFT_ROUNDS and self.dealt):
            self.settle_draft(cards)
            if self.unnamed is not None:
                gone = set(self.held) - set(cards)
                if len(gone) == 1:
                    self.unnamed["leader"] = self.held[gone.pop()]
                self.unnamed = None
            self.held = dict(cards)
        else:
            self.dealt[DRAFT_ROUNDS - len(cards)] = cards

    def keep(self, card: int, leader: int) -> None:
        open_rounds = [draft_round for draft_round in range(DRAFT_ROUNDS) if draft_round not in self.kept]
        # A note may come after the next hand: the hand it is from says which round.
        rounds = [r for r in open_rounds if card in self.dealt.get(r, {})] or [r for r in open_rounds if r not in self.dealt]
        if rounds:
            self.kept[rounds[0]] = card
        self.held[card] = leader

    def show_draft(self, page_leaders: dict) -> None:
        """Take the open draft round from BGA's game page: the hand to pick
        from, and the leaders kept so far."""
        for card, leader in leader_cards(page_leaders["player"]).items():
            self.known[card] = leader
            if card not in self.kept.values():
                self.keep(card, leader)
        hand = leader_cards(page_leaders["hand"])
        if hand:
            self.known.update(hand)
            self.dealt[DRAFT_ROUNDS - len(hand)] = hand

    def settle_draft(self, held: dict[int, int]) -> None:
        """Work out what no note named, once the first whole hand shows: the
        last rounds first, as they leave the fewest leaders to choose from."""
        self.drafted = True
        left = [card for card in held if card not in self.kept.values() and card not in self.drawn]
        missing = [draft_round for draft_round in reversed(range(DRAFT_ROUNDS)) if draft_round not in self.kept]
        for draft_round in sorted(missing, key=lambda r: r not in self.dealt):  # hands seen before hands unseen
            card = next((card for card in left if card in self.dealt.get(draft_round, held)), None)
            if card is None:
                continue
            left.remove(card)
            self.kept[draft_round] = card
            self.held[card] = held[card]

    def rounds_done(self) -> int:
        return DRAFT_ROUNDS if self.drafted else max(max(self.dealt, default=0), len(self.kept))

    def pending(self) -> list[int] | None:
        """The leaders the viewer picks from now: the draft hand, or theirs."""
        cards = self.held if self.drafted else self.dealt.get(self.rounds_done(), {})
        return sorted(cards.values()) or None

    def play(self, step: dict, viewer: int) -> None:
        """Fill in the viewer's hand and leader, and take it from the hand."""
        if step["type"] == "recruit":
            step["hand"] = sorted(self.held.values())
        for play in step["plays"]:
            if play["seat"] != viewer:
                continue
            card = self.chosen if self.chosen in self.held else None
            if play["leader"] is not None and (card is None or self.held[card] != play["leader"]):
                card = next((held for held, leader in self.held.items() if leader == play["leader"]), None)
            if card is None:
                self.unnamed = play
            else:
                play["leader"] = self.held.pop(card)
        self.chosen = None


@dataclass
class LeaderNotes:
    """What ``read`` finds: the leader steps by the index of the note that
    ends each, the ``cardChosen`` notes that are leaders, and the viewer's."""

    steps: dict[int, dict]
    choices: set[int]
    own: OwnLeaders


def read(notes: list[dict], seat: dict[str, int], viewer: int) -> LeaderNotes:
    found = LeaderNotes({}, set(), OwnLeaders())
    own = found.own
    block: list[dict] = []  # since the last play, as ``bga_leaders.leader_turns`` reads it
    state = None
    for index, note in enumerate(notes):
        kind, args = note["type"], note["args"]
        if kind == "gameStateChange" and isinstance(args, dict) and args.get("id") is not None:
            state = int(args["id"])
            if state >= STATE_AGE_STARTS:
                own.settle_draft(own.held)
        elif kind == "newLeaderHand":
            cards = leader_cards(args["cards"])
            own.known.update(cards)
            own.hand(cards, bool(args.get("noRotation")))
        elif kind == "leaderChosen":
            ((card, leader),) = leader_cards([args["card"]]).items()
            own.known[card] = leader
            own.keep(card, leader)
        elif kind == "leadersReceived":
            cards = leader_cards(args["cards"])
            own.drawn.update(cards)
            own.held.update(cards)
        elif kind == "cardChosen" and (is_true(args.get("isLeader")) or state in LEADER_CHOICE_STATES):
            found.choices.add(index)
            own.chosen = int(args["card_id"])
        if kind == "leaderBuried":
            play = {"seat": seat[str(args["player_id"])], "kind": "entomb", "leader": bga_leaders.LEADERS[int(args["cardType"])], "left": 0, "right": 0}
            found.steps[index] = {"type": "leader_power", "plays": [play]}
            continue  # the block's other notes belong to the turn that follows
        block.append(note)
        if kind != "cardsPlayed":
            continue
        if args.get("isLeaders"):
            step = bga_leaders.leader_step(block, seat)
            own.play(step, viewer)
            found.steps[index] = step
        block = []
    return found


def told(packets: list[dict], expert: bool) -> dict:
    """What only the log says of a table BGA's page shows: which leaders each
    player entombed, those the viewer saw in the draft, and whether the
    recruitment is the last thing all seats played (``recruited``)."""
    entombed: dict[str, list[int]] = {}
    seen: set[int] = set()
    recruited = False
    for packet in sorted(packets, key=lambda p: int(p["packet_id"])):
        for note in packet["data"]:
            kind, args = note["type"], note["args"]
            if kind == "gameStateChange" and isinstance(args, dict) and args.get("id") is not None:
                state = int(args["id"])
                recruited = state == STATE_RECRUIT or (recruited and state != STATE_TURN)
            elif kind == "leaderBuried":
                entombed.setdefault(str(args["player_id"]), []).append(bga_leaders.LEADERS[int(args["cardType"])])
            elif kind == "newLeaderHand":
                seen.update(leader_cards(args["cards"]).values())
    return {"expert": expert, "entombed": entombed, "seen": sorted(seen), "recruited": recruited}


def leader_cards(cards) -> dict[int, int]:
    rows = cards.values() if isinstance(cards, dict) else cards
    return {int(card["id"]): bga_leaders.LEADERS[int(card["type"])] for card in rows}


def is_true(value) -> bool:
    """PHP sends a boolean as itself, a number or a string."""
    return str(value).lower() in ("1", "true")


def whole_log(found: LeaderNotes, steps: list[dict], wonders: list[int], viewer: int) -> list[dict]:
    """``steps`` (turns and leader steps in BGA's order) with the draft in
    front, Roma's draw on the stage that brought it, and leader powers where
    the engine plays them."""
    own = found.own
    draft = []
    for draft_round in range(own.rounds_done()):
        card = own.kept.get(draft_round)
        keep = None if card is None else own.known[card]
        last = draft_round == DRAFT_ROUNDS - 1 and keep is not None
        hand = [keep] if last else sorted(own.dealt.get(draft_round, {}).values())
        draft.append({"type": "draft", "hand": hand, "keep": keep})
    if own.drawn:
        attach_draw(steps, sorted(own.drawn.values()), viewer)
    return draft + bga_leaders.engine_order(steps, wonders, babylon_first=True)


def attach_draw(steps: list[dict], drawn: list[int], viewer: int) -> None:
    """Roma (Night) draws with its first stage, whatever was used for it."""
    for step in steps:
        if any(play["seat"] == viewer and play["kind"] in bga_games.STAGE_KINDS for play in step.get("plays", [])):
            step["drawn"] = drawn
            if step["type"] == "recruit":  # the hand from before the draw
                step["hand"] = [leader for leader in step["hand"] if leader not in drawn]
            return


def tracked(game: dict, hand: list[int] | None = None, leader_hand: list[int] | None = None):
    """The engine's table after a followed Leaders ``game``'s log."""
    return py7wonders.track(
        [player["wonder"] for player in game["players"]],
        game["viewer"],
        [step_tuple(step) for step in game["steps"]],
        hand,
        leaders=True,
        expert_leaders=game["expertLeaders"],
        leader_hand=leader_hand,
        pile=game.get("pile"),
        last_card_first=True,
    )


def step_tuple(step: dict) -> tuple:
    if step["type"] == "draft":
        return ("draft", step["hand"], step["keep"])
    if step["type"] == "recruit":
        kind, _hand, plays, _drawn = bga_leaders.step_tuple(step)
        return (kind, step["hand"], plays, step.get("drawn", []))
    if step["type"] == "turn":
        kind, _hand, plays, _drawn = bga_games.step_tuple(step)
        return (kind, step.get("hand"), plays, step.get("drawn", []))
    return bga_leaders.step_tuple(step)


def flag_free_builds(game: dict) -> None:
    """Flag the builds Olympia or Ramses made free. BGA's log does not always
    say, so a flag the engine refuses is cleared, and a build it finds unpaid
    is flagged, each once. A log that breaks for another reason is left as is."""
    wonders = [player["wonder"] for player in game["players"]]
    bga_leaders.free_builds(game["steps"], wonders)
    tried: set[tuple[int, int]] = set()
    for _ in range(FREE_FLAGS_MAX):
        try:
            tracked(game)
            return
        except ValueError as error:
            step, message = error.args if len(error.args) == 2 else (None, str(error))
        refused, unpaid = bga_games.OLYMPIA_ERROR.search(message), bga_leaders.UNPAID_BUILD.search(message)
        match = refused or unpaid
        if step is None or match is None:
            return
        player = int(match.group(1))
        if (step, player) in tried or (refused is None and wonders[player] not in bga_games.OLYMPIA):
            return
        tried.add((step, player))
        for play in game["steps"][step]["plays"]:
            if play["seat"] == player:
                play["olympia"] = refused is None
