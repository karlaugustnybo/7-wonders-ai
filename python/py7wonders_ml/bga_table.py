"""A Board Game Arena table you sit at, as the table tracker's game log.

The tracker app follows a live table from its link: ``follow`` fetches the
table through the user's own browser (``ardia browse``, logged in as them),
in a background tab of its own, and ``game`` turns it into the app's log.

Two BGA pages say everything a seated player knows:

- The game page's ``gamedatas``: names, boards (BGA ids, as in
  ``bga_games``), ``playerorder`` (the ring, one way round) and the viewer's
  ``neighbours``, which orient it.
- The notification history with the viewer's private channel: each turn's
  ``newHand`` (the viewer's hand) and ``cardChosen`` (the viewer's card,
  also when it goes under a wonder stage or is discarded), and the public
  plays ``bga_games.turns`` already reads. Before the first turn, while
  everyone picks a side (state ``CHOOSING_SIDE``), the boards are only
  placeholders; ``newWonders`` names them once all have picked.

Names stay on this machine: the app keeps them as the tracker always has.
BGA hears only the requests a player's own page makes, one sync at a time.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.parse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import py7wonders

from . import bga_games, bga_leaders, bga_leaders_live, bga_own, bga_page, bga_watch

ARDIA_SESSION = "bga-tracker"  # its own tab, apart from bga_watch's
TAB_MISSING_MARKERS = ("no tab", "is gone")
HOME_URL = "https://boardgamearena.com/"
GAP_MS = 400  # between the requests of one sync
SCRIPT_S_MAX = 90
TABLE_ID_DIGITS_MAX = 12
PRIVATE_CHANNEL = "/player/p"  # the history's channel for the viewer's own notes
SETUPS_MAX = 16  # tables whose seating and boards stay cached between syncs
# What reading a note that is not as expected raises: the page then answers.
MALFORMED = (AttributeError, IndexError, KeyError, TypeError, ValueError, AssertionError, StopIteration)
CHOOSING_SIDE = 10  # BGA's game state while every seat picks its board's side
TROUBLE_DIR = Path(__file__).resolve().parents[2] / "data" / "bga-trouble"  # private: players' names
TROUBLES_MAX = 50  # files kept there, the newest
PICK_DISCARD = 36  # BGA's game state while a seat builds from the discard pile
# BGA's game states that wait for one seat, and those that wait for all.
ONE_SEAT_BETWEEN_TURNS = (PICK_DISCARD, *bga_page.LEADER_POWER_STATES)
ACTIVE_PLAYER_STATES = (*ONE_SEAT_BETWEEN_TURNS, bga_page.STATE_LAST_CARD)
EVERY_SEAT_STATES = (bga_page.STATE_PLAY, bga_leaders_live.STATE_DRAFT, bga_leaders_live.STATE_RECRUIT)

FETCH_JS = """
const [tableId, known, gapMs, wantSetup, wantOptions] = %s;
// BGA sometimes lands a fresh tab on a language host (en.boardgamearena.com),
// where every request below fails to fetch: go back to the main host.
if (await page.evaluate(() => location.hostname) !== 'boardgamearena.com') {
  await page.goto('https://boardgamearena.com/');
}
// Each request is one short evaluate, so none runs into the 60 s cut-off.
const call = (url, kind) => page.evaluate(async ([url, kind]) => {
  try {
    const response = await fetch(url, {headers: {'X-Request-Token': window.bgaConfig.requestToken}, signal: AbortSignal.timeout(20000)});
    if (!response.ok) return {error: `BGA answered ${response.status}`};
    if (kind === 'json') return {body: await response.json()};
    // The game page sets up its client with gamedatas: cut that object out
    // here rather than send the whole page back.
    const text = await response.text();
    const setup = text.indexOf('gameui.completesetup(');
    if (setup < 0) return {error: 'BGA showed no game for this table: is it yours, and still on BGA?'};
    const start = text.indexOf('{', setup);
    let depth = 0, inString = false, escaped = false;
    for (let i = start; i < text.length; i++) {
      const ch = text[i];
      if (inString) { if (escaped) escaped = false; else if (ch === '\\\\') escaped = true; else if (ch === '"') inString = false; continue; }
      if (ch === '"') inString = true;
      else if (ch === '{') depth++;
      else if (ch === '}' && --depth === 0) {
        const data = JSON.parse(text.slice(start, i + 1));
        const players = Object.fromEntries(Object.entries(data.players).map(([id, p]) => [id, {name: p.name, wonder: p.wonder}]));
        return {body: {players, playerorder: data.playerorder, neighbours: data.neighbours, leaders: data.is_leaders, edifice: data.is_edifice, edifices: data.edifices, page: {
          players: data.players, tableau: data.tableau, hand: data.hand, age: data.age, discardCount: data.discardCount,
          gamestate: data.gamestate, cardChosen: data.cardChosen, chosenEffectsSides: data.chosenEffectsSides, leaders: data.leaders, edifices: data.edifices,
          edifice_participation: data.edifice_participation, packet: (data.notifications || {}).last_packet_id}}};
      }
    }
    return {error: 'could not read the game page'};
  } catch (error) {
    return {error: String(error).slice(0, 300)};
  }
}, [url, kind]);
let gameserver = known, options = null;
if (gameserver === null || wantOptions) {
  const info = await call(`/table/table/tableinfos.html?id=${tableId}`, 'json');
  if (info.error) return info;
  if (String(info.body.status) !== '1') return {error: 'BGA has no such table'};
  if (info.body.data.game_name !== 'sevenwonders') return {error: 'that table is not playing 7 Wonders'};
  gameserver = String(info.body.data.gameserver);
  options = Object.fromEntries(Object.entries(info.body.data.options ?? {}).map(([id, option]) => [id, String(option?.value ?? option)]));
  await sleep(gapMs);
}
let setup = {body: null};
if (wantSetup) {
  setup = await call(`/${gameserver}/sevenwonders?table=${tableId}`, 'page');
  if (setup.error) return setup;
  await sleep(gapMs);
}
const history = await call(`/${gameserver}/sevenwonders/sevenwonders/notificationHistory.html?table=${tableId}&from=0&privateinc=1&history=1`, 'json');
if (history.error) return history;
if (String(history.body.status) !== '1') return {error: 'BGA would not give the table history: ' + String(history.body.error).slice(0, 200)};
// BGA's pages name the logged-in player; the history's private channel says
// it too, but only once BGA has sent them a note of their own.
const me = await page.evaluate(() => String(window.current_player_id ?? ''));
return {gameserver, options, setup: setup.body, packets: history.body.data.data, me};
"""


# Seating and boards never change during a game, so later syncs fetch only the history.
SETUPS: dict[str, dict] = {}


class TableError(Exception):
    """A table the app cannot follow, or BGA could not be reached; the message says why."""


def follow(body: dict) -> dict:
    """``{"link"}`` or ``{"table", "gameserver"}`` ->
    ``{"game", "hand", "choosingSide", "bga"}``: the table's log as the app
    keeps it, the viewer's hand for the turn in progress (null when there is
    none yet), whether the seats are still picking their boards' sides (the
    boards then are placeholders: only each seat's board counts, not its
    side) and where to fetch it next time."""
    table, gameserver = table_address(body)
    setup = SETUPS.get(table)
    fetched = fetch(table, gameserver, setup is None)
    if setup is None:
        setup = {**fetched["setup"], "expert": expert_deck(fetched.get("options"))}
        while len(SETUPS) >= SETUPS_MAX:
            del SETUPS[next(iter(SETUPS))]
        SETUPS[table] = {key: value for key, value in setup.items() if key != "page"}
    if setup.get("leaders") and setup.get("edifice"):
        raise TableError("tables with both Leaders and Edifice cannot be followed: the tracker knows one at a time")
    me = viewer_id(fetched["packets"], str(fetched.get("me") or ""))
    # Labelled before anything else reads the table: see bga_own.
    bga_own.add(me, table)
    reading = checked_reading(table, setup, fetched, me)
    if reading.game is None:
        raise TableError(f"could not read the table's log: {reading.trouble}")
    return {
        "game": reading.game,
        "hand": reading.hand,
        "leaderHand": reading.leader_hand,
        "choosingSide": choosing_side(fetched["packets"]),
        "yourTurn": my_turn(fetched["packets"], me),
        "trouble": reading.trouble,
        "bga": {"table": table, "gameserver": fetched["gameserver"]},
    }


def checked_reading(table: str, setup: dict, fetched: dict, me: str) -> Reading:
    """The table from its log, held against BGA's page when that is due; the
    page's table where the two do not agree. ``fetched`` moves on with a
    second fetch."""
    reading = read_log(setup, fetched["packets"], me)
    if choosing_side(fetched["packets"]):
        return reading
    if table not in CHECKS:
        while len(CHECKS) >= SETUPS_MAX:
            del CHECKS[next(iter(CHECKS))]
        CHECKS[table] = Checks()
    checks = CHECKS[table]
    page = (fetched.get("setup") or {}).get("page")
    if page is None and checks.due(reading, fetched["packets"]):
        again = fetch(table, fetched["gameserver"], True)
        page, fetched["packets"] = again["setup"].get("page"), again["packets"]
        reading = read_log(setup, fetched["packets"], me)
    if page is not None:
        checks.checked(fetched["packets"])
        settled = settle(reading, setup, fetched["packets"], me, page)
        checks.settled = settled if settled is not reading else None
        if settled.trouble:
            keep_trouble(table, settled.trouble, setup, fetched["packets"], page)
    return checks.settled or reading


@dataclass
class Reading:
    """A table as read. ``trouble`` says what does not add up in its log,
    None if all does."""

    game: dict | None
    hand: list[int] | None
    trouble: str | None = None
    leader_hand: list[int] | None = None  # what the viewer picks a leader from now


@dataclass
class Checks:
    """When a followed table was last held against BGA's page."""

    at: int = -1  # turns and picks made by then
    seen: int = -1  # the same, at the last sync
    packet: int = -1  # the log's last packet at the last page
    settled: Reading | None = None  # what stands in for a log that does not add up

    def due(self, reading: Reading, packets: list[dict]) -> bool:
        """At once when the log does not add up (once per change of it), else
        once per turn, a sync after it began so that advice comes first."""
        plays, last = plays_made(packets), last_packet(packets)
        settled, self.seen = plays == self.seen, plays
        if reading.trouble is not None or self.settled is not None:
            return last != self.packet
        return settled and plays != self.at

    def checked(self, packets: list[dict]) -> None:
        self.at, self.packet = plays_made(packets), last_packet(packets)


CHECKS: dict[str, Checks] = {}


def plays_made(packets: list[dict]) -> int:
    return sum(note["type"] == "cardsPlayed" for packet in packets for note in packet["data"])


def last_packet(packets: list[dict]) -> int:
    return max((int(packet["packet_id"]) for packet in packets), default=0)


def read_log(setup: dict, packets: list[dict], me: str, page_leaders: dict | None = None) -> Reading:
    """The table as its log tells it, and whether that adds up by itself: the
    log replays, and when BGA waits for the viewer, so does the replay.
    ``page_leaders`` is the open draft round on BGA's page, for a log without it."""
    try:
        game, hand, leaders = game_from(setup, packets, me, page_leaders)
        game["pile"] = pile_seen(packets, me)
    except TableError as error:
        return Reading(None, None, str(error))
    except MALFORMED as error:
        return Reading(None, None, f"a note in the log has an unknown shape: {error!r}")
    if choosing_side(packets):
        return Reading(game, hand)
    try:
        view = replayed(game)
    except ValueError as error:
        return Reading(game, hand, f"the log does not fit: {error.args[-1]}")
    if my_turn(packets, me):
        viewer = game["viewer"]
        if viewer not in view["acting"]:
            return Reading(game, hand, "BGA waits for you, the log does not")
        if view["next"] == "turn" and len(hand or []) != view["seats"][viewer]["hand_size"]:
            return Reading(game, hand, "the log does not show your hand")
        if view["next"] == "choose":
            return Reading(game, hand)
        picks_leader = view["next"] in ("draft", "recruit")
        if picks_leader and len(leaders or []) != len(view["leader_draft"] or view["leader_hand"]):
            return Reading(game, hand, "the log does not show your leaders")
        try:
            replayed(game, hand if view["next"] == "turn" else None, leaders if picks_leader else None)
        except ValueError as error:
            return Reading(game, hand, f"your hand does not fit the log: {error.args[-1]}")
        return Reading(game, hand, leader_hand=leaders if picks_leader else None)
    return Reading(game, hand)


def replayed(game: dict, hand: list[int] | None = None, leader_hand: list[int] | None = None) -> dict:
    """The engine's view of the table after ``game``'s log."""
    if game["leaders"]:
        return py7wonders.table_view(bga_leaders_live.tracked(game, hand, leader_hand), game["viewer"])
    wonders = [player["wonder"] for player in game["players"]]
    steps = [bga_games.step_tuple(step) for step in game["steps"]]
    state = py7wonders.track(wonders, game["viewer"], steps, hand, pile=game.get("pile"), last_card_first=True, edifices=game.get("edifices"))
    return py7wonders.table_view(state, game["viewer"])


def settle(reading: Reading, setup: dict, packets: list[dict], me: str, page: dict) -> Reading:
    """``reading`` if BGA's page agrees with it, else the table as the page
    shows it: ``game["snapshot"]`` then stands in for the steps."""
    leaders = bool(setup.get("leaders"))
    state = latest_state(packets)
    state_id = int(state["id"]) if state is not None else None
    if leaders and state_id in bga_leaders_live.DRAFT_STATES:
        # Nothing lies on the table yet: all the log can miss is a draft hand.
        return reading if reading.trouble is None else read_log(setup, packets, me, page.get("leaders") or None)
    others_only = state_id in ONE_SEAT_BETWEEN_TURNS or (state is not None and bga_page.penalty_open(state))
    if reading.trouble is None and others_only and not my_turn(packets, me):
        return reading  # the page does not show whom the others wait for
    ring, viewer = seat_ring(setup, me)
    age = min(3, int(page.get("age") or 1))
    known_boards = bga_leaders.BOARDS if leaders else bga_games.BOARDS
    try:
        told = bga_leaders_live.told(packets, bool(setup.get("expert"))) if leaders else None
        shown = bga_page.snapshot(page, ring, viewer, hands_dealt(packets, age), told)
        wonders = [known_boards[int(page["players"][player]["wonder"])] for player in ring]
        bga_page.table(wonders, viewer, shown)  # it must make a table before it replaces one
    except (bga_page.PageError, *MALFORMED):
        return reading  # no better: whatever the log gave stands, trouble and all
    trouble = reading.trouble
    if trouble is None:
        if int(page.get("packet") or -1) != last_packet(packets):
            return reading  # the table moved on between the two: compare next time
        assert reading.game is not None
        found = bga_page.differences(replayed(reading.game), shown, reading.hand, viewer)
        if not found:
            return reading
        trouble = "BGA's page differs from the log: " + "; ".join(found)
    names = {str(key): value for key, value in setup["players"].items()}
    players = [{"name": str(names[player]["name"]), "wonder": wonder} for player, wonder in zip(ring, wonders)]
    steps = reading.game["steps"] if reading.game is not None else []
    game = {"players": players, "viewer": viewer, "steps": steps, "hand": None, "leaders": leaders, "lastCardFirst": True, "pile": shown["pile"], "snapshot": shown}
    if shown["edifices"] is not None:
        game["edifices"] = shown["edifices"]["cards"]
    if told is None:
        return Reading(game, shown["hands"][viewer] or None, trouble)
    game["expertLeaders"] = told["expert"]
    recruiting = shown["leaders"]["step"] == "recruit"
    return Reading(game, shown["hands"][viewer] or None, trouble, shown["leaders"]["hand"] if recruiting else None)


def hands_dealt(packets: list[dict], age: int) -> list[list[int]]:
    """The viewer's hands of ``age`` in the order BGA dealt them."""
    ages = card_ages()
    hands = []
    for packet in sorted(packets, key=lambda p: int(p["packet_id"])):
        for note in packet["data"]:
            if note["type"] == "newHand":
                hand = [bga_games.BGA_CARD_TYPES[int(card["type"])] for card in bga_games.played_cards(note["args"])]
                if hand and ages[hand[0]] == age:
                    hands.append(hand)
    return hands


@lru_cache(maxsize=1)
def card_ages() -> dict[int, int]:
    return {card: age for card, _, age, *_ in py7wonders.catalog()[0]}


def my_turn(packets: list[dict], me: str) -> bool:
    """Whether BGA is waiting for the viewer."""
    state = latest_state(packets)
    if state is None:
        return False
    if int(state["id"]) in ACTIVE_PLAYER_STATES:
        return str(state.get("active_player")) == me
    if int(state["id"]) not in EVERY_SEAT_STATES and not bga_page.penalty_open(state):
        return False
    waiting = None
    for packet in sorted(packets, key=lambda p: int(p["packet_id"])):
        for note in packet["data"]:
            if note["type"] == "gameStateMultipleActiveUpdate":
                waiting = [str(player) for player in bga_page.rows(note["args"])]
    return waiting is None or me in waiting


def keep_trouble(table: str, trouble: str, setup: dict, packets: list[dict], page: dict) -> None:
    """Keep what BGA sent when the log did not add up, to fix the reader by.
    The advice goes on without it, so a failed write only gets a line."""
    path = TROUBLE_DIR / f"{table}-{last_packet(packets)}.json"
    if path.exists():
        return
    try:
        TROUBLE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"trouble": trouble, "setup": setup, "packets": packets, "page": page}))
        for old in sorted(TROUBLE_DIR.glob("*.json"), key=lambda kept: kept.stat().st_mtime)[:-TROUBLES_MAX]:
            old.unlink()
    except OSError as error:
        print(f"could not keep the trouble with table {table}: {error}", file=sys.stderr, flush=True)


def table_address(body: dict) -> tuple[str, str | None]:
    if "link" in body:
        return parse_link(body["link"])
    table, gameserver = body.get("table"), body.get("gameserver")
    if not (
        isinstance(table, str) and table.isdigit() and len(table) <= TABLE_ID_DIGITS_MAX
    ):
        raise TableError("no BGA table to follow")
    if not (isinstance(gameserver, str) and gameserver.isdigit()):
        raise TableError("no BGA game server for the table")
    return table, gameserver


def parse_link(link) -> tuple[str, str | None]:
    """(table id, game server or None) from a BGA link or a bare table id.
    The game's own page (``/13/sevenwonders?table=…``) names its server;
    the lobby's (``/table?table=…``) leaves it to ``tableinfos``."""
    if not isinstance(link, str) or not link.strip():
        raise TableError("paste the link of a BGA table")
    text = link.strip()
    if text.isdigit() and len(text) <= TABLE_ID_DIGITS_MAX:
        return text, None
    url = urllib.parse.urlparse(text if "://" in text else "https://" + text)
    if not (url.hostname or "").endswith("boardgamearena.com"):
        raise TableError("that is not a Board Game Arena link")
    tables = urllib.parse.parse_qs(url.query).get("table", [])
    if (
        len(tables) != 1
        or not tables[0].isdigit()
        or len(tables[0]) > TABLE_ID_DIGITS_MAX
    ):
        raise TableError("the link names no table (it should end in ?table=…)")
    server = re.fullmatch(r"/(\d+)/sevenwonders/?", url.path)
    return tables[0], server.group(1) if server else None


def fetch(table: str, gameserver: str | None, setup: bool) -> dict:
    """The table's history, and its game page's ``setup`` when asked,
    fetched through the session's tab, opening it on BGA the first time."""
    source = FETCH_JS % json.dumps([table, gameserver, GAP_MS, setup, setup and table not in SETUPS])
    try:
        try:
            result = run_script(source)
        except bga_watch.ArdiaError as error:
            # The session never had a tab, or the user closed it: open a new one.
            if not any(marker in str(error) for marker in TAB_MISSING_MARKERS):
                raise
            bga_watch.ardia(["open", HOME_URL], session=ARDIA_SESSION)
            result = run_script(source)
    except FileNotFoundError as error:
        raise TableError(
            "the tracker reads BGA through Ardia's `ardia browse`, which is not installed"
        ) from error
    except bga_watch.ArdiaError as error:
        raise TableError(f"could not reach BGA through Ardia: {error}") from error
    if not isinstance(result, dict):
        raise TableError("Ardia returned nothing from BGA")
    if "error" in result:
        message = str(result["error"])
        if "requestToken" in message:
            message = "log in to BGA in your browser first"
        elif message.startswith("BGA answered"):
            message = f"{message} for table {table}: is the link right?"
        raise TableError(message)
    return result


def run_script(source: str):
    return bga_watch.run_script(source, timeout_s=SCRIPT_S_MAX, session=ARDIA_SESSION)


def expert_deck(options: dict | None) -> bool:
    """Whether the table's options put the Expert leaders in the deck."""
    return (options or {}).get(bga_watch.OPTION_LEADERS_DECK) == "2"


def game_from(
    setup: dict, packets: list[dict], me: str, page_leaders: dict | None = None
) -> tuple[dict, list[int] | None, list[int] | None]:
    """The app's game (players from the viewer's ring, boards, steps with
    the viewer's hands), the hand of the turn in progress, and at a Leaders
    table the leaders the viewer picks from."""
    leaders = bool(setup.get("leaders"))
    known_boards = bga_leaders.BOARDS if leaders else bga_games.BOARDS
    ring, viewer = seat_ring(setup, me)
    notes = [
        note
        for packet in sorted(packets, key=lambda p: int(p["packet_id"]))
        for note in packet["data"]
    ]
    # The game page is read once per table, maybe before the seats picked
    # their sides; the history's newWonders names the boards they picked.
    boards = {player: setup["players"][player]["wonder"] for player in ring}
    for note in notes:
        if note["type"] == "newWonders":
            boards.update({str(k): v for k, v in note["args"]["wonders"].items()})
    if not all(str(boards[player]).isdigit() and int(boards[player]) in known_boards for player in ring):
        raise TableError("a seat's board is not one the tracker knows")
    wonders = [known_boards[int(boards[player])] for player in ring]
    seat = {player: index for index, player in enumerate(ring)}
    edifices = bga_page.edifice_cards(setup["edifices"]) if setup.get("edifice") else None
    told = None
    try:
        if leaders:
            told = bga_leaders_live.read(notes, seat, viewer)
            if page_leaders is not None:
                told.own.show_draft(page_leaders)
        steps, hand = turns_with_hands(notes, seat, viewer, told, bga_games.built_cards(notes) if edifices is not None else {})
    except bga_games.Skip as error:
        raise TableError(f"could not read the table's log: {error}") from error
    if edifices is not None:
        steps = bga_games.chosen_pawns(steps, wonders)
        state = latest_state(packets)
        if state is not None and bga_page.penalty_open(state):
            steps, hand = without_open_penalty(steps), None
    steps = olympia_checked(steps, wonders, edifices) if told is None else bga_leaders_live.whole_log(told, steps, wonders, viewer)
    players = [
        {"name": str(setup["players"][player]["name"]), "wonder": wonder}
        for player, wonder in zip(ring, wonders)
    ]
    game = {
        "players": players,
        "viewer": viewer,
        "steps": steps,
        "hand": None,
        "leaders": leaders,
        # Babylon (Night) plays its last card before a pick from the pile here.
        "lastCardFirst": True,
    }
    if edifices is not None:
        game["edifices"] = edifices
    if told is None:
        return game, hand, None
    game["expertLeaders"] = bool(setup.get("expert"))
    bga_leaders_live.flag_free_builds(game)
    return game, hand, told.own.pending()


def without_open_penalty(steps: list[dict]) -> list[dict]:
    """The steps before an Edifice's penalty that some seats still have to
    choose: the engine takes every seat's pick at once."""
    if steps and steps[-1]["type"] == "choose" and not bga_games.is_pawn(steps[-1]):
        return steps[:-1]
    return steps


def choosing_side(packets: list[dict]) -> bool:
    """Whether the table is in BGA's side-picking state."""
    state = latest_state(packets)
    return state is not None and int(state["id"]) == CHOOSING_SIDE


def pile_seen(packets: list[dict], me: str) -> list[int] | None:
    """The whole discard pile as engine card ids while the viewer builds
    from it (BGA's ``PICK_DISCARD`` state lists it), else None. Other seats'
    discards are face down in the log, so only this pins them."""
    state = latest_state(packets)
    if state is None or int(state["id"]) != PICK_DISCARD:
        return None
    if str(state.get("active_player")) != me:
        return None
    args = state.get("args")
    # PHP sends an empty pile's args as a list.
    cards = args.get("cards", []) if isinstance(args, dict) else []
    try:
        return [bga_games.BGA_CARD_TYPES[int(card["type"])] for card in cards]
    except (KeyError, TypeError, ValueError) as error:
        raise TableError(f"could not read BGA's discard pile: {error!r}") from error


def latest_state(packets: list[dict]) -> dict | None:
    """The latest numbered state change on the table's channel."""
    states = [
        note["args"]
        for packet in sorted(packets, key=lambda p: int(p["packet_id"]))
        if not str(packet.get("channel")).startswith(PRIVATE_CHANNEL)
        for note in packet["data"]
        if note["type"] == "gameStateChange"
        and isinstance(note["args"], dict)
        and note["args"].get("id") is not None
    ]
    return states[-1] if states else None


def viewer_id(packets: list[dict], me: str) -> str:
    """The viewer's BGA player id: ``me``, the id BGA's page names, checked
    against the history's private channel (``/player/p<id>``), which carries
    only the viewer's own notes once there are any. Their neighbours alone
    cannot say it: at four seats, the player opposite has the same two."""
    ids = {
        str(packet.get("channel"))[len(PRIVATE_CHANNEL) :]
        for packet in packets
        if str(packet.get("channel")).startswith(PRIVATE_CHANNEL)
    }
    if len(ids) > 1:
        raise TableError("BGA's history holds more than one player's private moves")
    if not me.isdigit():
        raise TableError("BGA's page named no logged-in player: log in to BGA in your browser")
    if ids and ids != {me}:
        raise TableError("BGA's private moves are not the logged-in player's")
    return me


def seat_ring(setup: dict, me: str) -> tuple[list[str], int]:
    """Player ids in seat order (seat ``p + 1`` on ``p``'s left) and the
    viewer's seat. ``playerorder`` gives the ring one way round; the viewer's
    left neighbour says which way."""
    order = [str(player) for player in setup.get("playerorder") or []]
    neighbours = setup.get("neighbours") or {}
    left, right = str(neighbours.get("left")), str(neighbours.get("right"))
    count = len(order)
    if count < 3 or set(order) != set(setup["players"]):
        raise TableError("BGA listed no seating for this table")
    if me not in order:
        raise TableError("you are not seated at this table: follow a table you play at")
    viewer = order.index(me)
    if {order[viewer - 1], order[(viewer + 1) % count]} != {left, right}:
        raise TableError("your neighbours on BGA do not sit next to you in its seating")
    ring = (
        order
        if order[(viewer + 1) % count] == left
        else [*order[viewer::-1], *order[:viewer:-1]]
    )
    viewer = ring.index(order[viewer])
    assert ring[(viewer + 1) % count] == left, (
        "the ring puts the viewer's left neighbour on their left"
    )
    assert ring[viewer - 1] == right, (
        "the ring puts the viewer's right neighbour on their right"
    )
    return ring, viewer


def turns_with_hands(
    notes: list[dict],
    seat: dict[str, int],
    viewer: int,
    leaders: bga_leaders_live.LeaderNotes | None = None,
    built: dict[int, int] | None = None,
) -> tuple[list[dict], list[int] | None]:
    """``bga_games.turns`` with the viewer's hand on each turn they play
    and their own card under a wonder stage or a discard, then the newest
    hand they have not played from (the app checks its size against the
    table). A turn's notes end with its ``cardsPlayed``, and ``turns``
    starts afresh after each, so it reads one turn at a time.

    BGA sends the viewer's next ``newHand`` before the turn's
    ``cardsPlayed``, and once it plays for seats that left, the next
    turn's ``cardChosen`` too. Every card has its own id, so a choice
    belongs to the turn whose hand holds that card.

    A Leaders table's own steps (``leaders``) go in where they were played.
    ``built`` is the whole log's ``bga_games.built_cards``, which name the
    card an Edifice takes many turns later."""
    built = built or {}
    leader_steps = leaders.steps if leaders is not None else {}
    leader_choices = leaders.choices if leaders is not None else set()
    steps: list[dict] = []
    hands: list[
        dict[int, int]
    ] = []  # the turn's hand, then each dealt since: BGA card id -> engine card id
    choices: list[int] = []
    left_over = False  # hands[0] is what a play left, not a hand dealt
    start = 0
    for index, note in enumerate(notes):
        kind, args = note["type"], note["args"]
        if index in leader_steps:
            if kind == "cardsPlayed":  # a build declined before the new age is still to be told
                states_and_words = [told for told in notes[start:index] if told["type"] in ("gameStateChange", "message")]
                steps += bga_games.turns(states_and_words, seat, declines=True, cards=built)
                start = index + 1
            steps.append(leader_steps[index])
        elif index in leader_choices:
            continue
        elif kind == "newHand":
            if left_over and not any(card in hands[0] for card in choices):
                # Dealt late, after a pick from the discard pile: what was left
                # of the last hand has gone to the neighbour.
                hands = []
            left_over = False
            hands.append(
                {
                    int(card["id"]): bga_games.BGA_CARD_TYPES[int(card["type"])]
                    for card in bga_games.played_cards(args)
                }
            )
        elif kind == "cardChosen":
            choices.append(int(args["card_id"]))
        elif kind == "cardsPlayed":
            held = hands[0] if hands else {}
            chosen = next((card for card in reversed(choices) if card in held), None)
            for step in bga_games.turns(notes[start : index + 1], seat, declines=True, cards=built):
                if step["type"] == "turn":
                    viewer_plays(step, viewer, held, chosen)
                steps.append(step)
            newest = hands[-1] if hands else {}
            # Only if the viewer played from it: Babylon's extra turn comes after
            # the next age is dealt, and leaves the others' new hands whole.
            left_over = newest is held and chosen is not None
            if newest is held:
                # No hand followed (Babylon's extra turn, an age's end): what is left.
                newest = {
                    card: engine for card, engine in held.items() if card != chosen
                }
            hands = [newest] if newest else []
            left_over = left_over and bool(newest)
            choices = [card for card in choices if card in newest]
            start = index + 1
    # A discard build passed up since the last turn is a step of its own.
    steps += bga_games.turns(notes[start:], seat, declines=True, cards=built)
    if left_over and len(hands[0]) > 1:
        # Passed on already, and the next hand waits for a pick from the pile.
        return steps, None
    return steps, sorted(hands[-1].values()) if hands else None


def viewer_plays(
    step: dict, viewer: int, held: dict[int, int], chosen: int | None
) -> None:
    """Fill in the viewer's hand and card. Should BGA's private log miss
    the choice, or disagree with the public build, the turn keeps only
    what everyone saw, as for any other seat."""
    step["hand"] = None
    mine = [play for play in step["plays"] if play["seat"] == viewer]
    if not mine or chosen is None:
        return
    (play,) = mine
    if play["card"] is not None and play["card"] != held[chosen]:
        return
    play["card"] = held[chosen]
    step["hand"] = sorted(held.values())


def olympia_checked(steps: list[dict], wonders: list[int], edifices: list[int] | None = None) -> list[dict]:
    """Keep the free-build flag only where Olympia's power covers it. BGA
    logs no line for Olympia's free build, nor for a card that cost
    nothing, so a flag the engine refuses is cleared, one at a time, as
    ``bga_games.replay`` does for finished tables. A log that breaks for
    any other reason is left for the app, which shows the step."""
    olympia = {s for s, wonder in enumerate(wonders) if wonder in bga_games.OLYMPIA}
    for step in steps:
        for play in step.get("plays", []):
            play["olympia"] = play["olympia"] and play["seat"] in olympia
    for _ in range(bga_games.RETRIES_MAX):
        try:
            py7wonders.track(
                wonders, 0, [bga_games.step_tuple(step) for step in steps], None, last_card_first=True, edifices=edifices
            )
            return steps
        except ValueError as error:
            step, message = error.args if len(error.args) == 2 else (None, str(error))
            match = bga_games.OLYMPIA_ERROR.search(message)
            if step is None or match is None:
                return steps
            for play in steps[step]["plays"]:
                if play["seat"] == int(match.group(1)):
                    play["olympia"] = False
    return steps
