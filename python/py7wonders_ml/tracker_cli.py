"""The table tracker in a terminal, for a Board Game Arena game you play.

    cd python && uv run python -m py7wonders_ml.tracker_cli
    cd python && uv run python -m py7wonders_ml.tracker_cli --seek

It finds the 7 Wonders table you sit at on BGA through your logged-in
browser (Ardia, as ``bga_table`` reads tables), shows that table's tab in
Ardia, follows it as the web app does and shows the advice live: the pick
in large type, the search over the network's top moves as it streams (one
bar per move, with its uncertainty), win chance, points and how sure the
pick is; during the side pick, Day or Night. It never acts in a game on
BGA: you decide and click.

``--seek`` joins a table for you first. Every second it reads BGA's open
7 Wonders tables and joins one the engine can play (3 to 7 players, base
game, any wonder sides and speed; an option it does not know rules a table
out), the fewest seats first, then waits for the game to start and follows
it. It joins exactly one table, never creates one, and does not seek while
you sit at a 7 Wonders table or a real-time table of any game.

It is a client of the tracker server, which must be running:

    cd python && uv run python -m py7wonders_ml.tracker_api

The server does all the thinking (and saves the game, as for the app); this
process only reads BGA's table lists, talks HTTP and draws, so it imports no
torch. Requests carry only the game: the server picks the search settings.

``--saved ID --step N`` shows the advice for one turn of a saved game
instead (``tracker_games --list`` lists the ids), to check the screen
without a live table. Keys: q quits, r searches again, s stops the search,
a shows the details (every move, the network's share, rank score and z),
f shows the table's tab again, 1-9 pick a table, j seeks again.
"""

from __future__ import annotations

import argparse
import curses
import json
import locale
import math
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from . import bga_own, bga_table, bga_watch

SERVER_DEFAULT = "http://127.0.0.1:8765"
START_HINT = "start it from the repo: cd python && uv run python -m py7wonders_ml.tracker_api"
# A followed real-time table is read every 3 s, as the web app does: each
# read is one BGA request and about 0.6 s of the single-threaded server. A
# turn-based table moves in hours, so it is read ten times less often.
SYNC_S = 3.0
SYNC_TURN_BASED_S = 30.0
FIND_S = 10.0  # between looks for a table while you sit at none
FIND_S_MAX = 12 * 3600.0  # a look-out that long has been forgotten: stop asking BGA
REQUEST_S_MAX = 30.0  # a plain request: the server answers in well under a second
BGA_S_MAX = bga_table.SCRIPT_S_MAX + 30.0  # a table read waits on Ardia's script
BGA_SCRIPT_S_MAX = 60  # a table list or a join: two short requests in the page
STREAM_LINE_S_MAX = 120.0  # the first line waits for the model to load
ARDIA_CALL_S_MAX = 15.0
TICK_S = 0.1  # the screen's pace: ten frames a second, keys within a tenth

# Seeking. Open tables fill within seconds, so the lobby is read every
# second (two small requests through Ardia, about 0.3 s); a failed read
# waits twice as long as the last, up to 30 s, and success resets it.
SEEK_S = 1.0
SEEK_BACKOFF_S_MAX = 30.0
SEEK_S_MAX = 3600.0  # an hour without a table: stop, `j` seeks again
JOINED_S_MAX = 12 * 3600.0  # a joined table that never starts
JOINED_MISSING_MAX = 2  # reads in a row without the joined table: it is gone
PLAYERS_MIN, PLAYERS_MAX = 3, 7  # what the engine plays
# BGA table statuses. An open table is "open" (real-time) or "asyncopen"
# (turn-based); once full it passes through set-up states to "play" or
# "asyncplay". Statuses not named here count as a table still running.
OPEN_STATUSES = frozenset({"open", "asyncopen"})
PLAYING_STATUSES = frozenset({"play", "asyncplay"})
FINISHED_STATUSES = frozenset({"finished", "archive", "cancelled"})
# The table options the engine plays, per BGA option id: the values
# allowed. Ids and labels from /lobby/lobby/getGameOptionLabels.html and the
# table pages of game 1131 (December 2026). Any other option, or another
# value, rules the table out: an option we cannot name could change the game.
# A table's list leaves out some options at their default (expansions "No").
TABLE_OPTIONS = {
    "100": frozenset({"1", "2"}),  # wonder side: random, chosen by players
    "102": frozenset({"1"}),  # Edifice: no
    "103": frozenset({"1"}),  # wonders: only the included ones, no additional
    "104": frozenset({"1"}),  # force new wonders: no
    "105": frozenset({"1"}),  # Leaders: no
    "106": frozenset({"1", "2"}),  # Leaders deck: moot without Leaders
    # Game speed: real-time fast, normal, slow, fixed limit; no limit with
    # friends; turn-based at every pace.
    "200": frozenset({"0", "1", "2", "5", "9", "10", "11", "12", "13", "14", "15", "17", "19", "20", "21"}),
    "201": frozenset({"0", "1", "2"}),  # game mode: normal, friendly, arena
    "206": frozenset(str(hours) for hours in range(25)),  # playing hours: any window
    "209": frozenset({"0"}),  # unlabelled, "0" on every table seen
}
TIME_ALLOTTED_OPTION = "204"  # time per player at a fixed time limit: any clock

# The search's gate and race, as the web app's Advice.tsx draws them.
SEARCH_Z = 1.0  # the network's top move stands unless another beats it at z > this
SPREADS = 2  # a move is out once its score + this many spreads is below the leader's floor
RANK_LOW, RANK_HIGH = 0.2, 0.8  # rank scores mapped onto a bar's ends, as the web board
EASE_S = 0.25  # time constant of the bars' easing toward the latest chunk
CONFIDENCE_SQUARES = 10
LEANING, SURE = 0.65, 0.85
SLIP = 0.25  # below this share of the network's favourite, a play reads as a slip (as Review.tsx)
ROWS_SHOWN = 6
# Block letters for the pick: five pixel rows a letter, drawn two to a cell.
LETTERS = {
    "A": (".#.", "#.#", "###", "#.#", "#.#"), "B": ("##.", "#.#", "##.", "#.#", "##."), "C": (".##", "#..", "#..", "#..", ".##"),
    "D": ("##.", "#.#", "#.#", "#.#", "##."), "E": ("###", "#..", "##.", "#..", "###"), "F": ("###", "#..", "##.", "#..", "#.."),
    "G": (".###", "#...", "#.##", "#..#", ".###"), "H": ("#.#", "#.#", "###", "#.#", "#.#"), "I": ("#", "#", "#", "#", "#"),
    "J": ("..#", "..#", "..#", "#.#", ".#."), "K": ("#.#", "#.#", "##.", "#.#", "#.#"), "L": ("#..", "#..", "#..", "#..", "###"),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#"), "N": ("#..#", "##.#", "#.##", "#..#", "#..#"), "O": ("###", "#.#", "#.#", "#.#", "###"),
    "P": ("##.", "#.#", "##.", "#..", "#.."), "Q": ("###.", "#.#.", "#.#.", "#.#.", "####"), "R": ("##.", "#.#", "##.", "#.#", "#.#"),
    "S": ("###", "#..", "###", "..#", "###"), "T": ("###", ".#.", ".#.", ".#.", ".#."), "U": ("#.#", "#.#", "#.#", "#.#", "###"),
    "V": ("#.#", "#.#", "#.#", "#.#", ".#."), "W": ("#...#", "#...#", "#.#.#", "##.##", "#...#"), "X": ("#.#", "#.#", ".#.", "#.#", "#.#"),
    "Y": ("#.#", "#.#", ".#.", ".#.", ".#."), "Z": ("###", "..#", ".#.", "#..", "###"), " ": ("..", "..", "..", "..", ".."),
    "1": ("##", ".#", ".#", ".#", ".#"), "2": ("###", "..#", "###", "#..", "###"), "3": ("###", "..#", "###", "..#", "###"), "4": ("#.#", "#.#", "###", "..#", "..#"),
}  # fmt: skip
HALF_BLOCKS = {"..": " ", "#.": "▀", ".#": "▄", "##": "█"}  # upper and lower pixel
BIG_HEIGHT_MIN = (32, 36)  # terminal rows from which one, and two, lines of block letters fit
ROMAN = ("", "I", "II", "III")
TURNS_PER_AGE = 6
EIGHTHS = " ▏▎▍▌▋▊▉█"
SPARKS = " ▁▂▃▄▅▆▇█"
SIDE_NAMES = ("Day", "Night")
TRADING_POSTS = {"East Trading Post": "West Trading Post", "West Trading Post": "East Trading Post"}
CATEGORIES = ("military", "treasury", "wonder", "civilian", "science", "commercial", "guild")
WIDE = 80  # from this width on: the wide layout of mock C

Segment = tuple[str, str]  # text and a style: "", "bold", "dim", "faint", "accent", "soft", "error", "banner"
Line = list[Segment]
Key = tuple  # an eased value's name: ("worlds",), (move, "score"), ...


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default=SERVER_DEFAULT, help="the tracker server's address")
    ap.add_argument("--seek", action="store_true", help="join an open BGA table first: the fewest seats, any the engine plays")
    ap.add_argument("--saved", help="a saved game's id: show one of its turns instead of following BGA")
    ap.add_argument("--step", type=int, help="with --saved: the log index of the turn (default: the last turn you played)")
    args = ap.parse_args(argv)
    if args.step is not None and args.saved is None:
        ap.error("--step needs --saved")
    if args.seek and args.saved is not None:
        ap.error("--seek follows BGA; --saved shows a saved game")
    client = Client(args.server)
    try:
        catalog = Catalog.from_reply(client.get("/api/catalog"))
        review = review_game(client, args.saved, args.step) if args.saved else None
    except ServerDown:
        sys.exit(f"The tracker server is not running at {args.server}: {START_HINT}")
    except ServerError as error:
        sys.exit(f"The tracker server refused: {error}")
    app = App(client, catalog, review, seek=args.seek)
    locale.setlocale(locale.LC_ALL, "")
    # Ghostty's terminfo has `rep` (repeat a character), which ncurses sends
    # with only the last byte of a wide one: bars came out as "\ufffd". The plain
    # xterm entry has no `rep`, and every xterm-* terminal understands it.
    if os.environ.get("TERM", "").startswith("xterm-"):
        os.environ["TERM"] = "xterm-256color"
    try:
        curses.wrapper(app.run)
    except KeyboardInterrupt:
        pass
    finally:
        app.stop_all()


# ---- The server ----------------------------------------------------------------


class ServerDown(Exception):
    """The tracker server did not answer at all."""


class ServerError(Exception):
    """The server refused a request; the message is its own."""


class Client:
    """The tracker server's JSON API (``tracker_api``), over plain HTTP."""

    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def get(self, path: str) -> dict:
        return self.call(urllib.request.Request(self.base + path), REQUEST_S_MAX)

    def post(self, path: str, body: dict, timeout_s: float = REQUEST_S_MAX) -> dict:
        return self.call(self.request(path, body), timeout_s)

    def stream(self, path: str, body: dict, stop: threading.Event) -> Iterator[dict]:
        """The JSON lines of a streaming endpoint, until it ends or ``stop``
        is set. Closing the connection stops the server's work after the
        chunk in progress."""
        try:
            response = urllib.request.urlopen(self.request(path, body), timeout=STREAM_LINE_S_MAX)
        except urllib.error.HTTPError as error:
            raise ServerError(error_message(error)) from None
        except (urllib.error.URLError, ConnectionError) as error:
            raise ServerDown(str(error)) from None
        with response:
            for raw in response:
                if stop.is_set():
                    return
                if raw.strip():
                    yield json.loads(raw)

    def request(self, path: str, body: dict) -> urllib.request.Request:
        return urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")

    def call(self, request: urllib.request.Request, timeout_s: float) -> dict:
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise ServerError(error_message(error)) from None
        except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
            raise ServerDown(str(error)) from None


def error_message(error: urllib.error.HTTPError) -> str:
    try:
        return str(json.loads(error.read())["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return f"the server answered {error.code}"


@dataclass(frozen=True)
class Catalog:
    """Card and board names. ``cards`` maps a card id to (name, age, colour, effects)."""

    cards: dict[int, tuple[str, int, str, list[dict]]]
    boards: dict[int, tuple[str, str]]

    @classmethod
    def from_reply(cls, reply: dict) -> Catalog:
        cards = {int(c["id"]): (str(c["name"]), int(c["age"]), str(c["colour"]), list(c["effects"])) for c in reply["cards"]}
        boards = {int(w["id"]): (str(w["name"]), str(w["side"])) for w in reply["wonders"]}
        return cls(cards, boards)

    def card_name(self, card: int, bga: bool) -> str:
        """BGA's West Trading Post is the engine's East one and the other way
        round (``bga_games.BGA_CARD_TYPES``): a BGA game shows BGA's name."""
        name = self.cards[card][0]
        return TRADING_POSTS.get(name, name) if bga else name


def review_game(client: Client, saved: str, step: int | None) -> dict:
    """A saved game cut to one of the viewer's turns, with that turn's hand."""
    game = client.post("/api/games/open", {"id": saved})["game"]
    steps = game["steps"]
    if step is None:
        played = [i for i, s in enumerate(steps) if s.get("type") == "turn" and s.get("hand")]
        if not played:
            raise ServerError("that saved game has no turn with your hand")
        step = played[-1]
    if not 0 <= step < len(steps) or not steps[step].get("hand"):
        raise ServerError(f"step {step} is not a turn with your hand")
    return {**game, "steps": steps[:step], "hand": steps[step]["hand"], "pile": None}


# ---- BGA through Ardia -----------------------------------------------------------

# BGA sometimes lands a fresh tab on a language host, where the requests
# below fail: every script starts back on the main host.
MAIN_HOST_JS = """
if (await page.evaluate(() => location.hostname) !== 'boardgamearena.com') {
  await page.goto('https://boardgamearena.com/');
}
"""

# The tables the logged-in player sits at, from BGA's own table list (the
# lobby's request, as ``bga_watch`` makes it), cut down in the page.
FIND_JS = (
    "const gameId = %s;\n"
    + MAIN_HOST_JS
    + """
return await page.evaluate(async (gameId) => {
  const me = String(window.current_player_id ?? '');
  if (!(Number(me) > 0)) return {error: 'log in to BGA in your browser first'};
  try {
    const response = await fetch('/tablemanager/tablemanager/tableinfos.html', {
      method: 'POST',
      headers: {'Content-Type': 'application/x-www-form-urlencoded', 'X-Request-Token': window.bgaConfig.requestToken},
      body: new URLSearchParams({playerfilter: me, turninfo: 'false', matchmakingtables: 'false'}),
      signal: AbortSignal.timeout(20000),
    });
    const body = await response.json();
    if (String(body.status) !== '1') return {error: 'BGA would not list your tables'};
    const tables = Object.values(body.data.tables)
      .filter((t) => String(t.game_id) === gameId && /play$/.test(String(t.status)))
      .filter((t) => Object.values(t.players).some((p) => String(p.id) === me))
      .map((t) => ({id: String(t.id), gameserver: String(t.gameserver), turnBased: t.status === 'asyncplay', players: Object.keys(t.players).length}));
    return {me, tables};
  } catch (error) {
    return {error: String(error).slice(0, 300)};
  }
}, gameId);
"""
)

# The lobby, read every second while seeking: the open 7 Wonders tables (if
# asked) and every table the logged-in player sits at, fetched together.
# Each row is cut down in the page to what choosing needs; player ids never
# leave it, only whether the user sits at the table.
LOBBY_JS = (
    "const [gameId, wantOpen] = %s;\n"
    + MAIN_HOST_JS
    + """
return await page.evaluate(async ([gameId, wantOpen]) => {
  const me = String(window.current_player_id ?? '');
  if (!(Number(me) > 0)) return {error: 'log in to BGA in your browser first'};
  const list = async (params) => {
    const response = await fetch('/tablemanager/tablemanager/tableinfos.html', {
      method: 'POST',
      headers: {'Content-Type': 'application/x-www-form-urlencoded', 'X-Request-Token': window.bgaConfig.requestToken},
      body: new URLSearchParams({turninfo: 'false', matchmakingtables: 'false', ...params}),
      signal: AbortSignal.timeout(10000),
    });
    const body = await response.json();
    if (String(body.status) !== '1') throw new Error('BGA would not list tables');
    return Object.values(body.data.tables || {});
  };
  const row = (t) => ({
    id: String(t.id), game: String(t.game_id), status: String(t.status), gameserver: String(t.gameserver),
    seatsMin: Number(t.min_player), seats: Number(t.max_player), filled: Number(t.current_player_nbr),
    options: Array.isArray(t.options) ? {} : (t.options || {}),
    group: t.filter_group !== null && t.filter_group !== undefined && t.filter_group !== '',
    tournament: String(t.has_tournament) !== '0', cancelled: String(t.cancelled) !== '0',
    seated: Object.values(t.players || {}).some((p) => String(p.id) === me),
  });
  try {
    const [open, mine] = await Promise.all([
      wantOpen ? list({game: gameId, status: 'open'}) : Promise.resolve([]),
      list({playerfilter: me}),
    ]);
    return {me, open: open.map(row), mine: mine.map(row)};
  } catch (error) {
    return {error: String(error).slice(0, 300)};
  }
}, [gameId, wantOpen]);
"""
)

# Joining, as BGA's own lobby does it (its joinTable in main.js).
JOIN_JS = (
    "const tableId = %s;\n"
    + MAIN_HOST_JS
    + """
return await page.evaluate(async (tableId) => {
  try {
    const response = await fetch('/table/table/joingame.html', {
      method: 'POST',
      headers: {'Content-Type': 'application/x-www-form-urlencoded', 'X-Request-Token': window.bgaConfig.requestToken},
      body: new URLSearchParams({table: tableId, lobbyType: 'kintsugi'}),
      signal: AbortSignal.timeout(15000),
    });
    if (!response.ok) return {error: `BGA answered ${response.status}`};
    const body = await response.json();
    return String(body.status) === '1' ? {joined: true} : {error: String(body.error || 'BGA refused the join').slice(0, 200)};
  } catch (error) {
    return {error: String(error).slice(0, 200)};
  }
}, tableId);
"""
)


@dataclass(frozen=True)
class Table:
    """A table being played, as following needs it."""

    id: str
    gameserver: str
    turn_based: bool
    players: int


@dataclass(frozen=True)
class LobbyTable:
    """A row of BGA's table list: an open table, or one the user sits at.
    ``seats`` is the most players the table takes, ``filled`` the seats
    taken or held for invited players."""

    id: str
    game: str
    status: str
    gameserver: str
    seats_min: int
    seats: int
    filled: int
    options: dict[str, str]
    group: bool  # only a group's members or the creator's friends may join
    tournament: bool
    cancelled: bool
    seated: bool  # the user sits at it

    def playing(self) -> Table:
        return Table(self.id, self.gameserver, self.status.startswith("async"), self.seats)


@dataclass(frozen=True)
class Lobby:
    me: str
    open: list[LobbyTable]
    mine: list[LobbyTable]


def run_bga(source: str) -> object:
    """Run a script in the tracker's own Ardia tab, opening the tab if the
    session has none (as ``bga_table`` does)."""
    try:
        try:
            return bga_watch.run_script(source, timeout_s=BGA_SCRIPT_S_MAX, session=bga_table.ARDIA_SESSION)
        except bga_watch.ArdiaError as error:
            if not any(marker in str(error) for marker in bga_table.TAB_MISSING_MARKERS):
                raise
            bga_watch.ardia(["open", bga_table.HOME_URL], session=bga_table.ARDIA_SESSION)
            return bga_watch.run_script(source, timeout_s=BGA_SCRIPT_S_MAX, session=bga_table.ARDIA_SESSION)
    except FileNotFoundError as error:
        raise bga_table.TableError("the tracker reads BGA through Ardia's `ardia browse`, which is not installed") from error
    except bga_watch.ArdiaError as error:
        raise bga_table.TableError(f"could not reach BGA through Ardia: {error}") from error


def find_tables() -> tuple[str, list[Table]]:
    """The logged-in player's BGA id and the 7 Wonders tables they sit at
    that are being played."""
    return parse_tables(run_bga(FIND_JS % json.dumps(bga_watch.GAME_ID)))


def parse_tables(result) -> tuple[str, list[Table]]:
    """``FIND_JS``'s answer, checked: it comes from a web page."""
    me = checked_me(result)
    tables = []
    for row in result.get("tables") or []:
        table, server = str(row.get("id", "")), str(row.get("gameserver", ""))
        if not (is_table_id(table) and server.isdigit()):
            raise bga_table.TableError("BGA listed a table without an id or game server")
        tables.append(Table(table, server, bool(row.get("turnBased")), int(row.get("players") or 0)))
    return me, tables


def read_lobby(want_open: bool) -> Lobby:
    return parse_lobby(run_bga(LOBBY_JS % json.dumps([bga_watch.GAME_ID, want_open])))


def parse_lobby(result) -> Lobby:
    """``LOBBY_JS``'s answer, checked. An open table that does not parse is
    left out (it will not be joined); one the user sits at must parse, or
    whether they are seated is unknown."""
    me = checked_me(result)
    open_tables = [table for table in map(lobby_row, result.get("open") or []) if table is not None]
    mine = []
    for raw in result.get("mine") or []:
        table = lobby_row(raw)
        if table is None:
            raise bga_table.TableError("BGA listed one of your tables in a shape the tracker does not know")
        mine.append(table)
    return Lobby(me, open_tables, mine)


def lobby_row(row) -> LobbyTable | None:
    """One table-list row, or None if it is not what ``LOBBY_JS`` makes."""
    if not isinstance(row, dict):
        return None
    options = row.get("options")
    if not isinstance(options, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in options.items()):
        return None
    counts = [row.get("seatsMin"), row.get("seats"), row.get("filled")]
    if not all(isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= 99 for n in counts):
        return None
    table, game = str(row.get("id", "")), str(row.get("game", ""))
    if not (is_table_id(table) and game.isdigit()):
        return None
    flags = [row.get(name) for name in ("group", "tournament", "cancelled", "seated")]
    if not all(isinstance(flag, bool) for flag in flags):
        return None
    return LobbyTable(table, game, str(row.get("status", "")), str(row.get("gameserver", "")), *counts, dict(options), *flags)


def checked_me(result) -> str:
    if not isinstance(result, dict):
        raise bga_table.TableError("Ardia returned nothing from BGA")
    if "error" in result:
        raise bga_table.TableError(str(result["error"]))
    me = str(result.get("me", ""))
    if not me.isdigit():
        raise bga_table.TableError("BGA named no logged-in player")
    return me


def is_table_id(table: str) -> bool:
    return table.isdigit() and len(table) <= bga_table.TABLE_ID_DIGITS_MAX


def rejection(table: LobbyTable) -> str | None:
    """Why the engine cannot play ``table`` or it cannot be joined, or None
    if it can. Unknown options and values rule a table out."""
    if table.game != bga_watch.GAME_ID:
        return "another game"
    if table.status not in OPEN_STATUSES:
        return f"not open ({table.status})"
    if table.cancelled:
        return "cancelled"
    if table.tournament:
        return "a tournament table"
    if table.group:
        return "for a group or friends only"
    if table.seated:
        return "you sit at it"
    if table.seats_min < PLAYERS_MIN:
        return f"can start with {table.seats_min} players"
    if table.seats > PLAYERS_MAX:
        return f"takes {table.seats} players"
    if table.seats_min > table.seats:
        return "its seat counts do not add up"
    if table.filled >= table.seats:
        return "full"
    for option, value in sorted(table.options.items()):
        if option == TIME_ALLOTTED_OPTION:
            fits = value.isdigit()
        elif option in TABLE_OPTIONS:
            fits = value in TABLE_OPTIONS[option]
        else:
            return f"unknown option {option}"
        if not fits:
            return f"option {option} is {value}"
    return None


def choose(tables: list[LobbyTable], refused: set[str]) -> LobbyTable | None:
    """The table to join: one the engine plays, the fewest seats first
    (3 players before 7), then the fewest still open (it starts soonest),
    then the oldest; none that refused a join already."""
    fits = [table for table in tables if table.id not in refused and rejection(table) is None]
    return min(fits, key=lambda t: (t.seats, t.seats - t.filled, int(t.id)), default=None)


def seat_state(mine: list[LobbyTable]) -> tuple[str, list[LobbyTable]]:
    """Where the user sits, from their own tables: "playing" (7 Wonders
    tables being played, to follow), "waiting" (a 7 Wonders table not yet
    started), "blocked" (a real-time table of another game running) or
    "free" (seeking may join a table)."""
    running = [table for table in mine if table.status not in FINISHED_STATUSES]
    sevens = [table for table in running if table.game == bga_watch.GAME_ID]
    playing = [table for table in sevens if table.status in PLAYING_STATUSES]
    if playing:
        return "playing", playing
    if sevens:
        return "waiting", sevens[:1]
    realtime = [table for table in running if not table.status.startswith("async")]
    if realtime:
        return "blocked", realtime[:1]
    return "free", []


def join_table(table: str) -> None:
    """Take a seat at ``table``; TableError says why BGA refused."""
    assert is_table_id(table), "a BGA table id is digits"
    result = run_bga(JOIN_JS % json.dumps(table))
    if not isinstance(result, dict):
        raise bga_table.TableError("Ardia returned nothing from BGA")
    if result.get("joined") is not True:
        raise bga_table.TableError(str(result.get("error", "BGA did not say it joined")))


def table_url(table: Table) -> str:
    return f"https://boardgamearena.com/{table.gameserver}/sevenwonders?table={table.id}"


def table_tab(tabs: list[dict], table: Table) -> str | None:
    """The id of an Ardia tab showing ``table``'s game page, the active one first."""
    found = []
    for tab in tabs:
        url = urllib.parse.urlparse(str(tab.get("url", "")))
        if not (url.hostname or "").endswith("boardgamearena.com") or "sevenwonders" not in url.path:
            continue
        if urllib.parse.parse_qs(url.query).get("table") == [table.id]:
            found.append(tab)
    found.sort(key=lambda tab: not tab.get("active"))
    return str(found[0]["id"]) if found else None


def show_table(table: Table) -> str:
    """Switch Ardia to the table's tab, or open one: the game is played there."""
    tab = table_tab(ardia_call("list_tabs", {}), table)
    if tab is None:
        ardia_call("new_tab", {"url": table_url(table)})
        return "opened the table in Ardia"
    ardia_call("activate_tab", {"tab": tab})
    return "showing the table in Ardia"


def show_joined(table: str) -> str:
    """Open the joined table's lobby page, where BGA shows it filling."""
    ardia_call("new_tab", {"url": f"https://boardgamearena.com/table?table={table}"})
    return "opened the table in Ardia"


def ardia_call(method: str, params: dict):
    try:
        completed = subprocess.run(["ardia", "call", method, "--params", json.dumps(params), "--json"], capture_output=True, text=True, timeout=ARDIA_CALL_S_MAX, check=False)
    except FileNotFoundError as error:
        raise bga_table.TableError("Ardia's command line is not installed") from error
    except subprocess.TimeoutExpired as error:
        raise bga_table.TableError(f"Ardia did not answer {method}") from error
    if completed.returncode != 0:
        raise bga_table.TableError(f"Ardia refused {method}: {(completed.stdout + completed.stderr).strip()[-200:]}")
    return json.loads(completed.stdout)


# ---- What is on the table, and what to ask -------------------------------------------


@dataclass
class Search:
    """A search's running results, as the web app keeps them (``Searched``).
    ``shown`` holds what the screen draws: each value eased toward the
    latest results (``ease``)."""

    key: str
    started: float
    value: float | None = None
    actions: list[dict] = field(default_factory=list)
    total: int = 0
    worlds: int = 0
    results: list[dict | None] = field(default_factory=list)
    out_at: list[int | None] = field(default_factory=list)
    seconds: float = 0.0
    running: bool = True
    finished: bool = False  # ran to the end; a stopped search leaves the choice to you
    error: str | None = None
    shown: dict[Key, float] = field(default_factory=dict)


@dataclass
class Sides:
    key: str
    started: float = 0.0
    board: str = ""
    asked: int = 0
    worlds: int = 0
    results: list[dict] | None = None
    seconds: float = 0.0
    running: bool = True
    error: str | None = None
    shown: dict[Key, float] = field(default_factory=dict)


@dataclass
class Odds:
    key: str
    positions: list[int] = field(default_factory=list)
    win: list[list[float]] = field(default_factory=list)
    running: bool = True
    error: str | None = None


@dataclass
class Seek:
    """What seeking a table is doing, for the screen."""

    doing: str = "reading BGA's open tables"
    detail: str | None = None
    error: str | None = None  # the last read failed
    join_error: str | None = None  # the last join failed; stays until the next join
    next_at: float | None = None  # when a failed read is tried again
    read_at: float | None = None
    over: bool = False  # stopped: `j` seeks again


@dataclass
class Model:
    """Everything the screen shows; only the screen loop's thread changes it."""

    catalog: Catalog
    phase: str = "finding"  # seeking, joined, finding, choosing, following, review
    me: str | None = None  # the logged-in player's BGA id, once found
    seek: Seek | None = None
    tables: list[Table] = field(default_factory=list)
    find_error: str | None = None
    find_next_at: float | None = None
    table: Table | None = None
    note: str | None = None  # what became of showing the table's tab
    game: dict | None = None
    hand: list[int] | None = None
    choosing_side: bool = False
    view: dict | None = None
    state_error: str | None = None
    synced_at: float | None = None
    sync_error: str | None = None
    search: Search | None = None
    sides: Sides | None = None
    odds: Odds | None = None
    chances: list[float] | None = None  # every seat's, from the latest search's pick; kept while waiting
    ratings: dict[int, dict] = field(default_factory=dict)  # seat -> how the network rates its last play
    ratings_error: str | None = None
    expected: dict[int, dict[int, dict]] = field(default_factory=dict)  # log index of a turn -> seat -> what the people model expected
    rated_turns: int = 0  # turns in the log when the ratings were asked for
    show_all: bool = False


def question(model: Model) -> tuple[str, str, dict] | None:
    """What to ask the server about the table now: (endpoint kind, a key
    that changes when the question does, the request body), or None while
    the table waits on other seats. Mirrors when the web app shows Sides,
    Advice and, at the end, Odds."""
    game, view = model.game, model.view
    if game is None or view is None or model.state_error is not None:
        return None
    viewer = game["viewer"]
    if model.choosing_side and not game["steps"]:
        # The board counts, not its placeholder side.
        boards = [model.catalog.boards[p["wonder"]][0] for p in game["players"]]
        return "sides", json.dumps(["sides", boards, viewer]), {"game": {**game, "steps": [], "hand": None}}
    if view["next"] == "game_over":
        return "odds", json.dumps(["odds", game["steps"]]), {"game": {**game, "hand": None}}
    if viewer not in view["acting"]:
        return None
    if view["next"] == "discard_build":
        # The pile is public: no hand.
        asked = {**game, "hand": None}
        return "search", json.dumps(["search", asked]), {"game": asked}
    hand = model.hand
    if view["next"] == "turn" and hand is not None and len(hand) == view["seats"][viewer]["hand_size"]:
        asked = {**game, "hand": hand}
        return "search", json.dumps(["search", asked]), {"game": asked}
    return None


def search_started(key: str, event: dict, started: float) -> Search:
    """A search from its start event; ``started`` is when it was asked."""
    return Search(key, started, event.get("value"), list(event["actions"]), int(event["worlds"]))


def search_progress(search: Search, event: dict, now: float) -> None:
    """Add one progress event: the running results and which moves are out."""
    results, worlds = event["results"], int(event["worlds"])
    assert worlds > search.worlds, f"the search went from {search.worlds} to {worlds} worlds"
    assert len(results) == len(search.actions), "the search's results do not match its moves"
    search.out_at = next_out_at(results, search.out_at, worlds)
    search.results, search.worlds, search.seconds = results, worlds, now - search.started


def network_order(actions: list[dict]) -> list[int]:
    """Moves by the network's probability; ties keep the server's order."""
    return sorted(range(len(actions)), key=lambda i: -actions[i]["probability"])


def leader(results: list[dict | None]) -> int:
    """The searched move with the best score; ties go to the earlier move."""
    best, best_score = -1, -math.inf
    for i, result in enumerate(results):
        if result is not None and result["score"] > best_score:
            best, best_score = i, result["score"]
    if best < 0:
        raise ValueError("the search returned no results")
    return best


def gated_leader(results: list[dict | None], top: int) -> int:
    """The search's pick: its best move if that beats the network's top move
    at z > SEARCH_Z, else the top move (the web app's ``gatedLeader``)."""
    best = leader(results)
    if best != top and results[top] is not None and results[best]["z"] <= SEARCH_Z:
        return top
    return best


def next_out_at(results: list[dict | None], previous: list[int | None], worlds: int) -> list[int | None]:
    """Per move, the worlds count at which its interval fell below the
    leader's floor, or None while it is in the race (it can climb back)."""
    lead = results[leader(results)]
    floor = lead["score"] - SPREADS * lead["spread"]
    out: list[int | None] = []
    for i, result in enumerate(results):
        if result is None or result["score"] + SPREADS * result["spread"] >= floor:
            out.append(None)
        else:
            out.append(previous[i] if i < len(previous) and previous[i] is not None else worlds)
    return out


def pick(search: Search) -> int:
    """The move to play: the gated leader once there are results."""
    order = network_order(search.actions)
    if not order:
        raise ValueError("no moves")
    return gated_leader(search.results, order[0]) if search.results else order[0]


def confidence(search: Search) -> tuple[float, str]:
    """How sure the pick is, and whose read it is (the web app's
    ``confidence``): with two or more moves searched and the top move kept,
    the chance no rival really beats it; with another move picked, the chance
    it beats the runner-up; otherwise the network's own probability."""
    order = network_order(search.actions)
    top, lead = order[0], pick(search)
    network = (search.actions[lead]["probability"], "network")
    searched = [i for i, result in enumerate(search.results) if result is not None]
    if len(searched) < 2:
        return network
    if lead == top:
        rival = max(search.results[i]["z"] for i in searched if i != top)
        return normal_cdf(-rival), "search"
    first = search.results[lead]
    second = max((search.results[i] for i in searched if i != lead), key=lambda r: r["score"])
    spread = math.hypot(first["spread"], second["spread"])
    if spread == 0:
        return (1.0 if first["score"] > second["score"] else 0.5), "search"
    return normal_cdf((first["score"] - second["score"]) / spread), "search"


def normal_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def confidence_word(sure: float) -> str:
    return "coin flip" if sure < LEANING else "leaning" if sure < SURE else "sure"


# ---- Easing: the screen moves toward each chunk instead of jumping ----------------------
#
# The server sends a chunk of worlds every second or two (64 worlds of 256
# at four moves), so drawn as they come the bars would jump four times. The
# screen keeps a shown value per number and, every frame, closes a share of
# the gap to the latest chunk. A bar first grows from its left end.


def ease(shown: dict[Key, float], targets: dict[Key, tuple[float, float]], dt: float) -> None:
    """Move each shown value toward its target, (goal, start) per key: a new
    key starts at ``start``. The gap shrinks by e every ``EASE_S``; a tiny
    gap snaps shut, so a settled screen stops changing."""
    keep = math.exp(-max(dt, 0.0) / EASE_S)
    for key, (goal, start) in targets.items():
        value = shown.get(key, start)
        value = goal + (value - goal) * keep
        shown[key] = goal if abs(goal - value) <= 1e-3 * max(1.0, abs(goal)) else value


def search_targets(search: Search) -> dict[Key, tuple[float, float]]:
    targets: dict[Key, tuple[float, float]] = {("worlds",): (float(search.worlds), 0.0)}
    if search.actions:
        sure = confidence(search)[0]
        targets[("sure",)] = (sure, sure)
    for i, result in enumerate(search.results):
        if result is not None:
            targets.update(result_targets(i, result))
    return targets


def sides_targets(sides: Sides) -> dict[Key, tuple[float, float]]:
    targets: dict[Key, tuple[float, float]] = {("worlds",): (float(sides.worlds), 0.0)}
    for i, result in enumerate(sides.results or []):
        targets.update(result_targets(i, result))
    return targets


def result_targets(i: int, result: dict) -> dict[Key, tuple[float, float]]:
    return {
        (i, "score"): (result["score"], RANK_LOW),
        (i, "spread"): (result["spread"], result["spread"]),
        (i, "win"): (result["win"], result["win"]),
        (i, "points"): (result["points"], result["points"]),
    }


def ease_model(model: Model, dt: float) -> None:
    if model.search is not None:
        ease(model.search.shown, search_targets(model.search), dt)
    if model.sides is not None:
        ease(model.sides.shown, sides_targets(model.sides), dt)


# ---- Words ----------------------------------------------------------------------------


def headline(catalog: Catalog, move: dict, game: dict) -> tuple[str, str]:
    """The pick in large type and the line under it: ("BUILD CARAVANSERY",
    "pay 2 coins to Bo"), ("WONDER STAGE 2", "bury Altar · free by chain")."""
    card = catalog.card_name(move["card"], "bga" in game)
    if move["kind"] == "discard":
        return f"DISCARD {card.upper()}", "for 3 coins"
    if move["free"] == "discard":
        return f"BUILD {card.upper()} FROM THE PILE", discard_look(catalog, move["card"])
    paid = payment_text(move, game, pay=True)
    if move["kind"] == "wonder":
        return f"WONDER STAGE {move.get('stage', 0) + 1}", f"bury {card}" + (f" · {paid}" if paid else "")
    return f"BUILD {card.upper()}", paid


def row_name(catalog: Catalog, move: dict, game: dict, wide: bool) -> tuple[str, str]:
    """A move's row label and its dim tail: ("Caravansery", " · 2 to Bo");
    narrow screens drop the tail but keep wonder stages apart ("W2 Altar")."""
    card = catalog.card_name(move["card"], "bga" in game)
    if move["kind"] == "discard":
        return card, " · discard" if wide else " ✕"
    if move["free"] == "discard":
        return card, " · from the pile" if wide else ""
    if move["kind"] == "wonder":
        stage = move.get("stage", 0) + 1
        return (f"Wonder {stage}", f" · bury {card}") if wide else (f"W{stage} {card}", "")
    paid = payment_text(move, game, pay=False)
    return card, f" · {paid}" if wide and paid else ""


def payment_text(move: dict, game: dict, pay: bool) -> str:
    """Who the move pays: "pay 2 coins to Bo · 1 to Cleo" (``pay``) or
    "2 to Bo · 1 to Cleo"; "" without a trade."""
    if move["free"] == "chain":
        return "free by chain" if pay else "chain"
    if move["free"] == "wonder":
        return "free with Olympia" if pay else "Olympia"
    names = [p["name"] for p in game["players"]]
    seat, count = game["viewer"], len(names)
    parts = []
    if move["left"] > 0:
        parts.append(f"{move['left']} to {names[(seat + 1) % count]}")
    if move["right"] > 0:
        parts.append(f"{move['right']} to {names[(seat - 1) % count]}")
    if pay and parts:
        first, _, rest = parts[0].partition(" to ")
        parts[0] = f"pay {first} coin{'s' * (first != '1')} to {rest}"
    return " · ".join(parts)


def discard_look(catalog: Catalog, card: int) -> str:
    """BGA's pile shows card art without names: what the card looks like."""
    _, age, colour, effects = catalog.cards[card]
    said = ", ".join(effect_text(effect) for effect in effects)
    return f"in BGA's pile: the age {ROMAN[age]} {colour} card" + (f" · {said}" if said else "")


def effect_text(effect: dict) -> str:
    n, names = effect["n"], effect["names"]
    kind = effect["kind"]
    if kind == "produce":
        return f"{n} {names[0]}" if n > 1 else names[0]
    if kind == "choice":
        return "/".join(names)
    if kind in ("coins", "points", "shields"):
        return f"{n} {kind}"
    if kind in ("points_per", "coins_per"):
        return f"{n} {kind.split('_')[0]} per {' '.join(reversed(names))}"
    return " ".join([str(n)] * (n > 1) + names) or kind


def percent(x: float) -> str:
    return f"{round(x * 100)}%"


def signed(x: float) -> str:
    return f"{'+' if x >= 0 else '−'}{abs(x):.1f}"


def ago(then: float, now: float) -> str:
    return f"{max(0, round(now - then))} s"


# ---- Drawing pieces ---------------------------------------------------------------------


def bar(score: float, spread: float, width: int, styles: tuple[str, str, str]) -> Line:
    """A move's bar, ``width`` cells: rank score on RANK_LOW..RANK_HIGH.
    Solid up to the bottom of its interval, soft from there to the mean (in
    eighths), then a whisker to the top of the interval (score ± SPREADS
    spreads); the soft part and the whisker narrow as worlds come in.
    ``styles`` are (solid, soft, whisker); an empty whisker style draws none."""
    solid_style, soft_style, whisker_style = styles

    def cells(x: float) -> float:
        return min(1.0, max(0.0, (x - RANK_LOW) / (RANK_HIGH - RANK_LOW))) * width

    eighths = max(1, round(cells(score) * 8))  # a speck at the very least
    full, part = divmod(eighths, 8)
    solid = min(full, round(cells(score - SPREADS * spread)))
    used = full + (part > 0)
    whisker = max(0, round(cells(score + SPREADS * spread)) - used) if whisker_style else 0
    line: Line = [("█" * solid, solid_style), ("█" * (full - solid) + EIGHTHS[part].strip(), soft_style)]
    if whisker:
        line.append(("─" * whisker, whisker_style))
    line.append((" " * (width - used - whisker), ""))
    return line


def squares(sure: float) -> Line:
    filled = round(sure * CONFIDENCE_SQUARES)
    return [("█" * filled, "accent"), ("█" * (CONFIDENCE_SQUARES - filled), "faint")]


def spaced(left: Line, right: Line, width: int) -> Line:
    """``left`` and ``right`` on one line, ``right`` flush with the edge."""
    gap = width - sum(len(t) for t, _ in left) - sum(len(t) for t, _ in right)
    return left + [(" " * max(gap, 1), "")] + right


def cut(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(0, width - 1)] + "…"


def fit(line: Line, width: int) -> Line:
    """Cut a line to ``width`` columns; every character here is one column wide."""
    out: Line = []
    room = width
    for text, style in line:
        if room <= 0:
            break
        out.append((text[:room], style))
        room -= len(text[:room])
    return out


def margin(width: int) -> int:
    return 5 if width >= WIDE else 2


# ---- The screen: mock C, "Headline first" ------------------------------------------------
#
# The pick in large type with space around it, the moves as bars, the table
# on one line, the search's progress and the keys at the bottom. A section
# is (priority, place, lines): when the terminal is short, sections drop out
# from the least important up (spacing first), and "bottom" ones stay at the
# foot of the screen.

SPACING = 9  # the priority of blank lines: the first to go
Section = tuple[int, str, list[Line]]


def render(model: Model, width: int, height: int, now: float) -> list[Line]:
    sections = screen_sections(model, width, height, now)
    kept = allot([(priority, lines) for priority, _, lines in sections], height)
    top = [line for (_, place, lines), count in zip(sections, kept) if place == "top" for line in lines[:count]]
    bottom = [line for (_, place, lines), count in zip(sections, kept) if place == "bottom" for line in lines[:count]]
    lines = top + [[]] * max(0, height - len(top) - len(bottom)) + bottom
    return [fit(line, width) for line in lines[:height]]


def allot(sections: list[tuple[int, list[Line]]], height: int) -> list[int]:
    """How many lines of each section fit: the most important sections
    first (lowest priority number, then the earlier), whole if they fit,
    else the start of the first one that does not, if two or more lines of
    it fit; the rest drop out."""
    kept = [0] * len(sections)
    room = height
    for index in sorted(range(len(sections)), key=lambda i: (sections[i][0], i)):
        size = len(sections[index][1])
        if size <= room:
            kept[index] = size
        elif room >= 2:
            kept[index] = room
        else:
            continue
        room -= kept[index]
    return kept


def block_letters(text: str) -> list[str]:
    """``text`` as three rows of half blocks, a blank column between letters."""
    pixels = [".".join(LETTERS[letter][row] for letter in text) for row in range(5)] + [""]
    pixels[5] = "." * len(pixels[0])
    return ["".join(HALF_BLOCKS[upper + lower] for upper, lower in zip(pixels[row], pixels[row + 1])) for row in (0, 2, 4)]


def big_title(title: str, width: int, height: int) -> list[Line]:
    """The pick in block letters, on two lines if one is too narrow for it;
    in plain text where the terminal is too small or a letter has no blocks."""
    m = " " * margin(width)
    if not set(title) <= LETTERS.keys():
        return [[(m + title, "accent")]]
    words = title.split(" ")
    splits = [[title]] + [[" ".join(words[:i]), " ".join(words[i:])] for i in range(1, len(words))]
    for texts in splits:
        rows = [block_letters(text) for text in texts]
        if height >= BIG_HEIGHT_MIN[len(texts) - 1] and all(len(m + row[0]) <= width for row in rows):
            return [[(m + line, "accent")] for row in rows for line in row]
    return [[(m + title, "accent")]]


def gap(count: int) -> Section:
    return (SPACING, "top", [[] for _ in range(count)])


def screen_sections(model: Model, width: int, height: int, now: float) -> list[Section]:
    m = " " * margin(width)
    keys = (2, "bottom", [[(m + "  ·  ".join(keys_for(model, width)), "dim")]])
    if model.phase == "seeking":
        return seeking_sections(model, width, now) + [keys]
    if model.phase == "joined":
        return [gap(1), (0, "top", [[(m + "waiting for the table to start", "dim")], [], [(m + (model.seek.doing if model.seek else ""), "")]]), keys]
    if model.phase == "finding":
        return finding_sections(model, width, now) + [keys]
    if model.phase == "choosing":
        return choosing_sections(model, width) + [keys]
    return table_sections(model, width, height, now) + [keys]


def keys_for(model: Model, width: int) -> list[str]:
    keys = ["q quit"]
    if model.phase == "choosing":
        keys.append("1-9 pick a table")
    if model.phase in ("seeking", "joined") and model.seek is not None and model.seek.over:
        keys.append("j seek again")
    if model.phase in ("following", "review"):
        searching = model.search is not None and model.search.running
        keys += ["s stop" if searching else "r re-search", "a fewer" if model.show_all else "a details"]
    if model.table is not None and width >= WIDE:
        keys.append("f show table")
    return keys


def seeking_sections(model: Model, width: int, now: float) -> list[Section]:
    seek = model.seek
    assert seek is not None
    m = " " * margin(width)
    right: Line = [(f"read {ago(seek.read_at, now)} ago ", "dim"), ("●", "accent")] if seek.read_at else []
    lines: list[Line] = [[(m + "looking for a table to join", "dim")], [], [(m + seek.doing, "")]]
    if seek.detail:
        lines.append([(m + seek.detail, "dim")])
    if seek.error:
        wait = f" · trying again in {ago(now, seek.next_at)}" if seek.next_at and not seek.over else ""
        lines.append([(m + seek.error + wait, "error")])
    if seek.join_error:
        lines.append([(m + seek.join_error, "error")])
    return [(1, "top", [spaced([], right, width)]), gap(1), (0, "top", lines)]


def finding_sections(model: Model, width: int, now: float) -> list[Section]:
    m = " " * margin(width)
    lines: list[Line] = [[(m + "waiting for a table", "dim")], [], [(m + "Join or create a 7 Wonders table on BGA. This screen picks it up on its own.", "")]]
    if model.find_error:
        lines.append([(m + model.find_error, "error")])
    elif model.find_next_at is not None:
        lines.append([(m + f"next check in {ago(now, model.find_next_at)}", "dim")])
    return [gap(1), (0, "top", lines)]


def choosing_sections(model: Model, width: int) -> list[Section]:
    m = " " * margin(width)
    lines: list[Line] = [[(m + f"you sit at {len(model.tables)} tables · which one?", "dim")], []]
    for index, table in enumerate(model.tables[:9]):
        kind = "turn-based" if table.turn_based else "real-time"
        lines.append([(m + f"{index + 1}  ", "bold"), (f"{table.players} players · {kind}", ""), (f" · table {table.id}", "dim")])
    return [gap(1), (0, "top", lines)]


def table_sections(model: Model, width: int, height: int, now: float) -> list[Section]:
    game, view = model.game, model.view
    m = " " * margin(width)
    sections: list[Section] = [(1, "top", [header_line(model, width, now)])]
    if model.sync_error:
        sections.append((2, "top", [[(m + model.sync_error, "error")]]))
    if model.note:
        sections.append((6, "top", [[(m + model.note, "dim")]]))
    if model.state_error:
        return sections + [gap(2), (0, "top", [[(m + model.state_error, "error")]])]
    if game is None or view is None:
        return sections + [gap(2), (0, "top", [[(m + "reading the table…", "dim")]])]
    asked = question(model)
    if asked is not None and asked[0] == "sides":
        sections += sides_sections(model.sides, width, height, now)
    elif asked is not None and asked[0] == "odds":
        return sections + odds_sections(model, width)
    elif asked is not None and asked[0] == "search":
        sections += advice_sections(model, width, height, now)
    else:
        sections += [gap(2), (0, "top", [[(m + "waiting for the other seats", "dim")]])]
    # A narrow screen keeps its spacing before the seats, as mock C's small screen.
    if width < WIDE:
        return sections + [gap(3), (SPACING + 1, "top", seat_lines(model, width))]
    return sections + [gap(3), (4, "top", seat_rows(model, width)), gap(1), (5, "top", play_rows(model, width))]


def header_line(model: Model, width: int, now: float) -> Line:
    """Where the game is, and how fresh the read is: "Age II · turn 3 of 6 ·
    Halikarnassos Day · 5 coins ... synced 2 s ago ●"."""
    game, view = model.game, model.view
    wide = width >= WIDE
    left = "saved game" if model.phase == "review" else ""
    if game is not None and view is not None and "seats" in view:
        seat = view["seats"][game["viewer"]]
        board, side = model.catalog.boards[seat["wonder"]]
        age = ROMAN[view["age"]] if view["age"] < len(ROMAN) else str(view["age"])
        if model.choosing_side:
            left = f"choosing sides · {board} · {len(game['players'])} players"
        elif view["next"] == "game_over":
            left = "game over"
        elif wide:
            when = "discard build" if view["next"] == "discard_build" else f"turn {view['turn']} of {TURNS_PER_AGE}"
            left = f"Age {age} · {when} · {board} {side.capitalize()} · {seat['coins']} coins"
        else:
            left = f"Age {age} {view['turn']}/{TURNS_PER_AGE}"
    right: Line = []
    if model.sync_error:
        right = [("not synced ", "dim"), ("●", "error")]
    elif model.synced_at is not None:
        right = [(f"synced {ago(model.synced_at, now)} ago " if wide else f"{ago(model.synced_at, now)} ", "dim"), ("●", "accent")]
    return spaced([(left, "dim")], right, width)


def advice_sections(model: Model, width: int, height: int, now: float) -> list[Section]:
    search, game = model.search, model.game
    assert game is not None
    m = " " * margin(width)
    if search is None or not search.actions:
        if search is not None and search.error:
            message: Line = [(m + search.error, "error")]
        elif search is not None and not search.running:
            message = [(m + "no move to make", "dim")]
        else:
            message = [(m + "asking the network…", "dim")]
        return [gap(2), (0, "top", [message])]
    lead = pick(search)
    title, detail = headline(model.catalog, search.actions[lead], game)
    sections: list[Section] = [gap(2), (0, "top", big_title(title, width, height))]
    if detail:
        # What the move costs or buries is part of the advice: on a solid label.
        label = cut(detail, width - len(m) - 2)
        sections += [gap(1), (1, "top", [[(m, ""), (f" {label} ", "banner")]])]
    sections += [gap(1), (1, "top", [stats_line(search, lead, width)])]
    if search.error:
        sections.append((1, "top", [[(m + search.error, "error")]]))
    sections += [gap(2), (2, "top", move_rows(model, search, lead, width))]
    sections.append((3, "bottom", progress_lines(model, search, width, now)))
    return sections


def stats_line(search: Search, lead: int, width: int) -> Line:
    """ "41% to win     58.3 points     sure ████████▒▒ 84%" for the pick."""
    m = " " * margin(width)
    wide = width >= WIDE
    shown = search.shown
    sure = shown.get(("sure",), confidence(search)[0])
    meter: Line = [(confidence_word(sure) + " ", ""), *squares(sure), (f" {percent(sure)}", "")]
    sep = "     " if wide else " · "
    result = search.results[lead] if search.results else None
    if result is not None:
        win, points = shown.get((lead, "win"), result["win"]), shown.get((lead, "points"), result["points"])
        words: Line = [(m, ""), (percent(win), "bold"), (" to win" + sep, ""), (f"{points:.1f}", "bold"), (" points" if wide else " pts", ""), (sep, "")]
    else:
        prob = search.actions[lead]["probability"]
        beat = f"expects to beat {percent(search.value)} of the table" if search.value is not None and wide else "the network's pick"
        words = [(m, ""), (beat, ""), (sep, "")]
        meter = [(f"net {percent(prob)}", "")] if not wide else meter
    return words + meter


def move_rows(model: Model, search: Search, lead: int, width: int) -> list[Line]:
    """One row per move in the network's order, which the search never
    changes, so rows stay put while worlds come in: the label, the bar, win
    and points; with details also the network's share, rank score and z."""
    game = model.game
    assert game is not None
    wide, details = width >= WIDE, model.show_all
    order = network_order(search.actions)
    shown = [i for place, i in enumerate(order) if details or place < ROWS_SHOWN or i == lead]
    left = margin(width)
    name_width = max(10, min(30, width // 4)) if wide else max(8, min(14, width // 4))
    numbers_width = (8 + 7 + 7) if wide else 7
    numbers_width += 30 if details and wide else 0
    bar_width = max(6, min(44, width - left - name_width - 2 - numbers_width))
    rows: list[Line] = []
    for i in shown:
        rows.append(move_row(model, search, i, lead, (left, name_width, bar_width), wide, details))
    if len(order) > len(shown):
        rows.append([(" " * left + f"… {len(order) - len(shown)} more · a shows them", "faint")])
    return rows


def move_row(model: Model, search: Search, i: int, lead: int, widths: tuple[int, int, int], wide: bool, details: bool) -> Line:
    assert model.game is not None
    left, name_width, bar_width = widths
    move = search.actions[i]
    result = search.results[i] if search.results else None
    out = result is not None and search.out_at[i] is not None
    name, tail = row_name(model.catalog, move, model.game, wide)
    name = cut(name, name_width)
    tail = cut(tail, name_width - len(name)) if len(name) < name_width else ""
    faint = result is None and bool(search.results) or out
    marker: Line = [(" " * (left - 2), ""), ("▸ ", "accent")] if i == lead else [(" " * left, "")]
    label: Line = [(name, "faint" if faint else "bold" if i == lead else ""), (tail, "faint")]
    label.append((" " * (name_width - len(name) - len(tail) + 2), ""))
    if result is None:
        text = "not searched" if search.results else ""
        return marker + label + [(text, "faint")]
    shown = search.shown
    score, spread = shown.get((i, "score"), result["score"]), shown.get((i, "spread"), result["spread"])
    styles = ("faint", "faint", "") if out else ("accent", "soft", "faint") if i == lead else ("", "dim", "faint")
    win, points = shown.get((i, "win"), result["win"]), shown.get((i, "points"), result["points"])
    number_style = "faint" if out else "bold" if i == lead else ""
    line = marker + label + bar(score, spread, bar_width, styles) + [(f"{win * 100:6.1f}%", number_style)]
    if wide:
        line.append((f"{points:7.1f}", number_style))
    if details and wide:
        z = "" if i == pick_top(search) else f"z {max(-99.0, min(99.0, result['z'])):+.1f}"
        line.append((f"  net {percent(move['probability']):>4} beats {percent(result['rank']):>4} {z}", "dim"))
    elif wide and out:
        line.append(("  out", "faint"))
    return line


def pick_top(search: Search) -> int:
    return network_order(search.actions)[0]


def progress_lines(model: Model, search: Search, width: int, now: float) -> list[Line]:
    """A slim line under everything: worlds of the total and seconds while
    the search runs; when it is over, how it ended."""
    m = " " * margin(width)
    seconds = now - search.started if search.running else search.seconds
    worlds = round(search.shown.get(("worlds",), search.worlds))
    if search.running and not search.results:
        line: Line = [(m + f"searching {search.total} worlds · {seconds:.1f} s", "dim")]
    elif search.running:
        size = 20 if width >= WIDE else 10
        done = round(size * worlds / max(search.total, 1))
        line = [(m, ""), ("━" * done, "dim"), ("─" * (size - done), "faint"), (f"  {worlds} of {search.total} worlds · {seconds:.1f} s", "dim")]
    elif search.finished:
        line = [(m + f"{search.worlds} worlds · done in {search.seconds:.1f} s", "dim")]
    elif search.results:
        line = [(m + f"stopped at {search.worlds} of {search.total} worlds · {search.seconds:.1f} s", "dim")]
    else:
        line = [(m + "the network's pick, without search", "dim")]
    if model.show_all and search.results:
        searched = sum(r is not None for r in search.results)
        alive = sum(1 for i, r in enumerate(search.results) if r is not None and search.out_at[i] is None)
        source = confidence(search)[1]
        line.append((f" · {alive} of {searched} in the race · gate z > {SEARCH_Z:g} · sure: {source}", "dim"))
    return [line]


def sides_sections(sides: Sides | None, width: int, height: int, now: float) -> list[Section]:
    m = " " * margin(width)
    if sides is None or sides.results is None:
        if sides is not None and sides.error:
            return [gap(2), (0, "top", [[(m + sides.error, "error")]])]
        board = sides.board if sides is not None and sides.board else "your board"
        return [gap(2), (0, "top", [[(m + f"comparing {board}'s sides…", "dim")]])]
    day, night = sides.results
    lead = 1 if night["score"] > day["score"] else 0
    best, other = (night, day) if lead else (day, night)
    sure = normal_cdf(abs(night["z"]))
    wide = width >= WIDE
    title = f"{SIDE_NAMES[lead].upper()} SIDE"
    gain: Line = [(m, ""), (f"{signed(100 * (best['win'] - other['win']))}%", "bold"), (" wins · ", ""), (signed(best["points"] - other["points"]), "bold"), (f" points over {SIDE_NAMES[1 - lead]}", "")]
    meter: Line = [("     " if wide else " · ", ""), (confidence_word(sure) + " ", ""), *squares(sure), (f" {percent(sure)}", "")]
    bar_width = max(6, min(30, width - margin(width) - 8 - 16))
    rows: list[Line] = []
    for i in (lead, 1 - lead):
        shown, result = sides.shown, sides.results[i]
        styles = ("accent", "soft", "faint") if i == lead else ("", "dim", "faint")
        score, spread = shown.get((i, "score"), result["score"]), shown.get((i, "spread"), result["spread"])
        numbers = f"{shown.get((i, 'win'), result['win']) * 100:6.1f}%" + (f"{shown.get((i, 'points'), result['points']):7.1f}" if wide else "")
        rows.append([(m + f"{SIDE_NAMES[i]:<8}", "bold" if i == lead else ""), *bar(score, spread, bar_width, styles), (numbers, "bold" if i == lead else "")])
    worlds = round(sides.shown.get(("worlds",), sides.worlds))
    seconds = now - sides.started if sides.running else sides.seconds
    foot = f"{worlds} of {sides.asked} worlds · {seconds:.1f} s" if sides.running else f"{sides.worlds} worlds · done in {sides.seconds:.1f} s"
    return [
        gap(2),
        (0, "top", big_title(title, width, height)),
        gap(1),
        (1, "top", [gain + meter]),
        gap(1),
        (2, "top", rows),
        (3, "bottom", [[(m + foot + " · others' sides drawn from how BGA picks", "dim")]]),
    ]


def seat_where(offset: int, count: int) -> str:
    return "you" if offset == 0 else "left" if offset == 1 else "right" if offset == count - 1 else "across" if count == 4 else ""


def seat_rows(model: Model, width: int) -> list[Line]:
    """A row per seat, going round from you: its chance of winning and
    what it has."""
    game, view = model.game, model.view
    assert game is not None and view is not None
    m = " " * margin(width)
    count = len(game["players"])
    rows: list[Line] = [[(m + f"{'':<20}{'win':>5}{'':<25}{'people model predicted' if model.expected else ''}", "dim")]]
    for offset in range(count):
        seat = (game["viewer"] + offset) % count
        info, name = view["seats"][seat], game["players"][seat]["name"][:12]
        win = percent(model.chances[seat]) if model.chances else "–"
        has = f"{info['coins']}c {info['shields']} mil {info['points']['total']} pts"
        style = "bold" if offset == 0 else ""
        rows.append([(m + f"{seat_where(offset, count):<7}", "dim"), (f"{name:<13}", style), (f"{win:>5}", style), (f"   {has:<22}{prediction_text(model, seat)}", "dim")])
    return rows


def prediction(model: Model, seat: int) -> tuple[int, int, float] | None:
    """How the people model did on a seat's plays so far: how many it
    predicted (its top guess), of how many, and the mean chance it gave the
    plays made. Turns with a single option count for nothing."""
    plays = [seats[seat] for seats in model.expected.values() if seat in seats and seats[seat]["options"] > 1]
    if not plays:
        return None
    return sum(p["predicted"] for p in plays), len(plays), sum(p["probability"] for p in plays) / len(plays)


def prediction_text(model: Model, seat: int) -> str:
    found = prediction(model, seat)
    return "" if found is None else f"{found[0]} of {found[1]} · {percent(found[2])} avg"


def play_rows(model: Model, width: int) -> list[Line]:
    """A row per opponent's last play: the network's rating of it, and the
    chance the people model gave it. Their hands are the tracker's guess, so
    this is a read on the table, not a verdict."""
    game = model.game
    assert game is not None
    m, bga = " " * margin(width), "bga" in game
    if model.ratings_error:
        return [[(m + model.ratings_error, "error")]]
    rows: list[Line] = [[(m + f"{'last plays':<34}{'AI':<25}people model", "dim")]]
    for offset in range(1, len(game["players"])):
        seat = (game["viewer"] + offset) % len(game["players"])
        if seat not in model.ratings:
            continue
        rating = model.ratings[seat]
        played = cut(play_name(model.catalog, rating["kind"], rating["card"], bga), 20)
        if rating["place"] == 1:
            verdict, style = "its pick", "accent"
        else:
            best = play_name(model.catalog, rating["best"]["kind"], rating["best"]["card"], bga)
            verdict, style = f"{percent(rating['rating'])} · prefers {best}", "error" if rating["rating"] < SLIP else "dim"
        row: Line = [(m + f"{game['players'][seat]['name'][:12]:<13}", "dim"), (f"{played:<21}", ""), (f"{cut(verdict, 24):<25}", style)]
        people = rating["people"]
        if people is not None:
            likeliest = people["likeliest"]
            row.append((percent(people["probability"]), "bold"))
            if people["predicted"]:
                row.append((" · predicted it", "accent"))
            else:
                room = width - sum(len(text) for text, _ in row)
                row.append((cut(f" · expected {play_name(model.catalog, likeliest['kind'], likeliest['card'], bga)}", room), "dim"))
        rows.append(row)
    return rows if len(rows) > 1 else []


def play_name(catalog: Catalog, kind: str, card: int | None, bga: bool) -> str:
    if card is None:  # face down
        return "wonder stage" if kind == "wonder" else "discard"
    name = catalog.card_name(card, bga)
    return name if kind == "build" else f"wonder with {name}" if kind == "wonder" else f"discard {name}"


def seat_lines(model: Model, width: int) -> list[Line]:
    """The table on one line (two if it does not fit), for a narrow screen:
    "you Ada 41% 5c 2 mil 12 pts   left Bo …", going round from you."""
    game, view = model.game, model.view
    assert game is not None and view is not None
    m = " " * margin(width)
    count = len(game["players"])
    parts: list[Line] = []
    for offset in range(count):
        seat = (game["viewer"] + offset) % count
        info, name = view["seats"][seat], game["players"][seat]["name"][:12]
        where = seat_where(offset, count)
        win = f" {percent(model.chances[seat])}" if model.chances else ""
        label: Line = [(where + " ", "dim")] if where else []
        parts.append(label + [(name, "bold" if offset == 0 else ""), (win, ""), (f" {info['coins']}c {info['shields']} mil {info['points']['total']} pts", "dim")])
    lines: list[Line] = [[(m, "")]]
    for part in parts:
        size = sum(len(t) for t, _ in part)
        if sum(len(t) for t, _ in lines[-1]) + size + 3 > width and len(lines[-1]) > 1:
            lines.append([(m, "")])
        lines[-1] += ([("   ", "")] if len(lines[-1]) > 1 else []) + part
    return lines[:2]


def odds_sections(model: Model, width: int) -> list[Section]:
    game, view, odds = model.game, model.view, model.odds
    assert game is not None and view is not None
    m = " " * margin(width)
    order = sorted(range(len(view["seats"])), key=lambda s: -view["seats"][s]["points"]["total"])
    scores: list[Line] = [[(m + f"{'final':<14}" + "".join(f"{c[:4]:>6}" for c in CATEGORIES) + f"{'total':>7}", "dim")]]
    for seat in order:
        points = view["seats"][seat]["points"]
        style = "bold" if seat == game["viewer"] else ""
        scores.append([(m + f"{game['players'][seat]['name'][:14]:<14}" + "".join(f"{points[c]:>6}" for c in CATEGORIES) + f"{points['total']:>7}", style)])
    guessed: list[Line] = []
    if model.expected:
        guessed = [[(m + "plays the people model predicted", "dim")]]
        for seat, player in enumerate(game["players"]):
            if prediction(model, seat) is not None:
                guessed.append([(m + f"{player['name'][:14]:<14} ", ""), (prediction_text(model, seat), "dim")])
    chances: list[Line] = []
    if odds is not None and odds.error:
        chances = [[(m + odds.error, "error")]]
    elif odds is None or not odds.win:
        chances = [[(m + "chance of winning: playing the game out…", "dim")]]
    else:
        state = "" if not odds.running else f" (playing out {len(odds.win)} of {len(odds.positions)})"
        chances = [[(m + f"chance of winning, turn by turn{state}", "dim")]]
        for seat, player in enumerate(game["players"]):
            style = "bold" if seat == game["viewer"] else ""
            line = "".join(SPARKS[max(1, round(min(1.0, max(0.0, row[seat])) * 8))] for row in odds.win)
            chances.append([(m + f"{player['name'][:14]:<14} ", style), (line, "accent" if style else "dim"), (f" {percent(odds.win[-1][seat])}", style)])
    return [gap(2), (2, "top", scores), gap(1), (3, "top", chances), gap(1), (4, "top", guessed)]


# ---- The app: threads post events, the screen loop applies them ----------------------------


class App:
    """The screen loop owns the model. Workers (seeking or finding a table,
    following one, each question's stream) run in daemon threads and post
    events to ``inbox``; a stopped worker's late events are told apart by key."""

    def __init__(self, client: Client, catalog: Catalog, review: dict | None, seek: bool = False):
        self.client = client
        self.model = Model(catalog)
        self.inbox: queue.Queue[tuple] = queue.Queue()
        self.stops: dict[str, threading.Event] = {}  # one per running worker role
        self.asked: str | None = None  # the key of the question being streamed
        self.ticket = 0  # counts streams started, so a stopped one's late lines are dropped
        if review is not None:
            self.model.phase = "review"
            self.model.game = review
            self.model.hand = review["hand"]
            self.spawn("follow", lambda stop: self.read_state(review, stop, review["hand"]))
        elif seek:
            self.start_seeking()
        else:
            self.spawn("find", self.find_loop)

    def run(self, screen) -> None:
        curses.curs_set(0)
        curses.use_default_colors()
        styles = screen_styles()
        screen.timeout(int(TICK_S * 1000))
        drawn: list[Line] = []
        size = (0, 0)
        last = time.monotonic()
        while True:
            self.drain()
            key = screen.getch()
            if key != -1 and not self.key(key):
                return
            tick = time.monotonic()
            ease_model(self.model, tick - last)
            last = tick
            if screen.getmaxyx() != size or key == curses.KEY_RESIZE:
                size = screen.getmaxyx()
                screen.clear()
                drawn = []
            height, width = size
            lines = render(self.model, width, height, time.time())
            paint(screen, lines, drawn, styles, width, height)
            drawn = lines

    def key(self, key: int) -> bool:
        """Handle one key; False quits."""
        char = chr(key) if 0 <= key < 256 else ""
        model = self.model
        if char == "q":
            return False
        if char == "a":
            model.show_all = not model.show_all
        elif char == "s":
            self.stop("ask")  # its end event marks the search stopped
        elif char == "r":
            self.asked = None  # asks again, even the same question
            self.reask()
        elif char == "f" and model.table is not None:
            table = model.table
            self.spawn("show", lambda stop: self.post("note", self.try_show(lambda: show_table(table))))
        elif char == "j" and model.seek is not None and model.seek.over:
            self.start_seeking()
        elif char.isdigit() and model.phase == "choosing":
            index = int(char) - 1
            if 0 <= index < len(model.tables):
                self.follow(model.tables[index])
        return True

    # ---- Events ----

    def post(self, kind: str, *payload) -> None:
        self.inbox.put((kind, *payload))

    def drain(self) -> None:
        while True:
            try:
                event = self.inbox.get_nowait()
            except queue.Empty:
                break
            self.apply(event)
        self.reask()

    def apply(self, event: tuple) -> None:
        kind, model, now = event[0], self.model, time.time()
        if kind == "found":
            _, me, tables = event
            model.tables, model.find_error, model.me = tables, None, me
            if len(tables) == 1:
                self.follow(tables[0], me)
            elif len(tables) > 1:
                model.phase = "choosing"
        elif kind == "find_error":
            model.find_error = event[1]
        elif kind == "find_wait":
            model.find_next_at = event[1]
        elif kind == "seek":
            self.apply_seek(event[1], now)
        elif kind == "joined":
            self.watch_joined(*event[1:])
        elif kind == "note":
            model.note = event[1]
        elif kind == "synced":
            _, game, hand, choosing, state = event
            model.game, model.hand, model.choosing_side = game, hand, choosing
            model.view = state.get("view")
            model.state_error = state["error"]["message"] if "error" in state else None
            model.synced_at, model.sync_error = now, None
            if model.state_error is None:
                self.rate_plays(game)
        elif kind == "rated" and event[1] == model.rated_turns:
            _, _, step, ratings, error = event
            if error is not None:
                model.ratings_error = error
                return
            model.expected[step] = {r["seat"]: r["people"] for r in ratings}
            if not model.ratings:  # the last turn comes first
                model.ratings = {r["seat"]: r for r in ratings}
        elif kind == "sync_error":
            model.sync_error = event[1]
        elif kind == "stream" and event[1] == self.ticket:
            self.apply_stream(event[2], event[3], event[4], event[5])
        elif kind == "stream_end" and event[1] == self.ticket:
            self.end_stream(event[2], event[3], event[4], event[5])

    def apply_seek(self, change: dict, now: float) -> None:
        """A seek worker's news: fields of ``Seek`` to set; "read" marks a
        successful read of BGA."""
        seek = self.model.seek
        if seek is None:
            return
        if change.pop("read", False):
            seek.read_at, seek.error, seek.next_at = now, None, None
        for name, value in change.items():
            setattr(seek, name, value)

    def watch_joined(self, me: str, table: LobbyTable, show: bool) -> None:
        """Wait for a table the user sits at to start, showing its page in
        Ardia first if seeking just joined it."""
        self.model.phase, self.model.me = "joined", me
        if show:
            self.spawn("show", lambda stop: self.post("note", self.try_show(lambda: show_joined(table.id))))
        self.spawn("follow", lambda stop: self.joined_loop(me, table, stop))

    def apply_stream(self, endpoint: str, key: str, event: dict, now: float) -> None:
        model = self.model
        if endpoint == "search":
            if event["type"] == "start":
                model.search = search_started(key, event, model.search.started if model.search else now)
            elif model.search is not None:
                search_progress(model.search, event, now)
                model.chances = event["results"][pick(model.search)]["seats"]
        elif endpoint == "sides" and model.sides is not None:
            if event["type"] == "start":
                model.sides.board, model.sides.asked = event["board"], event["worlds"]
            else:
                model.sides.worlds, model.sides.results = event["worlds"], event["results"]
                model.sides.seconds = now - model.sides.started
        elif endpoint == "odds" and model.odds is not None:
            if event["type"] == "start":
                model.odds.positions = event["positions"]
            else:
                model.odds.win.append(event["win"])

    def rate_plays(self, game: dict) -> None:
        """Ask how the network rates the other seats' plays on the last turn,
        once per turn played, and what the people model expected on every
        earlier turn not asked about yet (all of them when following starts
        mid-game). One short request per turn, so a search never waits long."""
        indices = [i for i, step in enumerate(game["steps"]) if step["type"] == "turn"]
        turns = len(indices)
        model = self.model
        if turns == model.rated_turns:
            return
        model.rated_turns, model.ratings, model.ratings_error = turns, {}, None
        if turns == 0:
            return

        last = indices[-1]
        missing = [last] + [i for i in reversed(indices[:-1]) if i not in model.expected]

        def ask(stop: threading.Event) -> None:
            for step in missing:
                if stop.is_set():
                    return
                try:
                    self.post("rated", turns, step, self.client.post("/api/review", {"game": {**game, "hand": None}, "step": step})["seats"], None)
                except (ServerError, ServerDown, OSError) as error:
                    self.post("rated", turns, step, [], f"could not rate the plays: {error}")
                    return

        self.spawn("rate", ask)

    def end_stream(self, endpoint: str, key: str, error: str | None, stopped: bool) -> None:
        model = self.model
        current = {"search": model.search, "sides": model.sides, "odds": model.odds}[endpoint]
        if current is None or current.key != key:
            if endpoint == "search" and error is not None:
                model.search = Search(key, time.time(), running=False, error=error)
            return
        if isinstance(current, (Search, Sides)) and current.running:
            current.seconds = time.time() - current.started
        current.running = False
        current.error = error
        if isinstance(current, Search):
            current.finished = error is None and not stopped

    def reask(self) -> None:
        """Start the question the table poses now, if it changed."""
        asked = question(self.model)
        key = asked[1] if asked else None
        if key == self.asked:
            return
        self.stop("ask")
        self.asked = key
        if asked is None:
            return
        endpoint, key, body = asked
        model = self.model
        if endpoint == "search":
            model.search = Search(key, time.time())
        elif endpoint == "sides":
            model.sides = Sides(key, time.time())
        else:
            model.odds = Odds(key)
        self.ticket += 1
        ticket = self.ticket
        self.spawn("ask", lambda stop: self.stream(ticket, endpoint, key, body, stop))

    # ---- Workers ----

    def spawn(self, role: str, target: Callable[[threading.Event], None]) -> None:
        self.stop(role)
        stop = threading.Event()
        self.stops[role] = stop
        threading.Thread(target=target, args=(stop,), daemon=True, name=role).start()

    def stop(self, role: str) -> None:
        stop = self.stops.pop(role, None)
        if stop is not None:
            stop.set()

    def stop_all(self) -> None:
        for role in list(self.stops):
            self.stop(role)

    def follow(self, table: Table, me: str | None = None) -> None:
        model = self.model
        model.phase, model.table = "following", table
        model.chances, model.ratings, model.rated_turns, model.expected = None, {}, 0, {}
        me = me or model.me
        if me is not None:
            # Labelled before anything reads the table's moves (see bga_own);
            # the server labels it again on every read.
            bga_own.add(me, table.id)
        self.spawn("show", lambda stop: self.post("note", self.try_show(lambda: show_table(table))))
        self.spawn("follow", lambda stop: self.follow_loop(table, stop))

    def find_loop(self, stop: threading.Event) -> None:
        deadline = time.monotonic() + FIND_S_MAX
        while not stop.is_set() and time.monotonic() < deadline:
            try:
                me, tables = find_tables()
                self.post("found", me, tables)
                if tables:
                    return
            except bga_table.TableError as error:
                self.post("find_error", str(error))
            self.post("find_wait", time.time() + FIND_S)
            stop.wait(FIND_S)
        self.post("find_error", "Stopped looking for a table after 12 hours.")

    def start_seeking(self) -> None:
        self.model.phase, self.model.seek = "seeking", Seek()
        self.spawn("find", self.seek_loop)

    def seek_loop(self, stop: threading.Event) -> None:
        """Read the lobby every second and join one table, then wait for it
        to start (``joined_loop``). Follows a 7 Wonders table the user
        already plays at instead, and does not join while they sit at one
        or at a real-time table of any game."""
        deadline = time.monotonic() + SEEK_S_MAX
        backoff = 0.0
        refused: set[str] = set()
        while not stop.is_set() and time.monotonic() < deadline:
            started = time.monotonic()
            try:
                lobby = read_lobby(want_open=True)
            except bga_table.TableError as error:
                backoff = min(SEEK_BACKOFF_S_MAX, max(SEEK_S, 2 * backoff))
                self.post("seek", {"error": f"could not read the lobby: {error}", "next_at": time.time() + backoff})
                stop.wait(backoff)
                continue
            backoff = 0.0
            if self.seek_step(lobby, refused, stop):
                return
            stop.wait(max(0.0, SEEK_S - (time.monotonic() - started)))
        if not stop.is_set():
            self.post("seek", {"doing": "stopped seeking after an hour", "detail": None, "over": True})

    def seek_step(self, lobby: Lobby, refused: set[str], stop: threading.Event) -> bool:
        """Act on one lobby read; True once seeking is over (a table joined
        or found to follow)."""
        state, tables = seat_state(lobby.mine)
        if state == "playing":
            self.post("found", lobby.me, [table.playing() for table in tables])
            return True
        if state == "waiting":
            self.post("seek", {"read": True, "doing": f"you sit at a {tables[0].seats}-player table"})
            self.post("joined", lobby.me, tables[0], False)
            return True
        if state == "blocked":
            self.post("seek", {"read": True, "doing": "you sit at a real-time table of another game: not joining one", "detail": None})
            return False
        playable = [table for table in lobby.open if rejection(table) is None]
        table = choose(lobby.open, refused)
        detail = f"{len(lobby.open)} open · {len(playable)} the engine plays"
        if table is None:
            self.post("seek", {"read": True, "doing": "no table to join yet", "detail": detail})
            return False
        self.post("seek", {"read": True, "doing": f"joining a {table.seats}-player table ({table.filled} of {table.seats} seated)…", "detail": detail, "join_error": None})
        try:
            join_table(table.id)
        except bga_table.TableError as error:
            refused.add(table.id)
            self.post("seek", {"doing": "no table to join yet", "join_error": f"could not join a {table.seats}-player table: {error}"})
            return False
        # Labelled at once, before anything reads the table (see bga_own).
        bga_own.add(lobby.me, table.id)
        self.post("seek", {"doing": f"joined a {table.seats}-player table", "detail": None})
        self.post("joined", lobby.me, table, True)
        return True

    def joined_loop(self, me: str, joined: LobbyTable, stop: threading.Event) -> None:
        """Wait for the joined table to start, reading the user's own tables;
        then follow it. A table that disappears was cancelled or left."""
        interval = SYNC_TURN_BASED_S if joined.status.startswith("async") else SYNC_S
        deadline = time.monotonic() + JOINED_S_MAX
        missing, backoff = 0, 0.0
        while not stop.is_set() and time.monotonic() < deadline:
            try:
                mine = read_lobby(want_open=False).mine
            except bga_table.TableError as error:
                backoff = min(SEEK_BACKOFF_S_MAX, max(SEEK_S, 2 * backoff))
                self.post("seek", {"error": f"could not read your tables: {error}", "next_at": time.time() + backoff})
                stop.wait(backoff)
                continue
            backoff = 0.0
            row = next((table for table in mine if table.id == joined.id), None)
            missing = 0 if row is not None else missing + 1
            if row is not None and row.status in PLAYING_STATUSES:
                self.post("found", me, [row.playing()])
                return
            if missing >= JOINED_MISSING_MAX:
                self.post("seek", {"doing": "the table you joined is gone (cancelled, or you left it)", "over": True})
                return
            if row is not None:
                self.post("seek", {"read": True, "doing": f"{row.filled} of {row.seats} seated · {row.status}"})
            stop.wait(interval)
        if not stop.is_set():
            self.post("seek", {"doing": "the table did not start in 12 hours", "over": True})

    def follow_loop(self, table: Table, stop: threading.Event) -> None:
        """Read the table every few seconds until the game is over: BGA's log
        replaces the steps each time, as in the web app."""
        interval = SYNC_TURN_BASED_S if table.turn_based else SYNC_S
        address = {"table": table.id, "gameserver": table.gameserver}
        while not stop.is_set():
            started = time.monotonic()
            try:
                reply = self.client.post("/api/bga", address, BGA_S_MAX)
                address = reply["bga"]
                game = {**reply["game"], "bga": reply["bga"]}
                if self.read_state(game, stop, reply["hand"], reply["choosingSide"]):
                    return
            except ServerError as error:
                self.post("sync_error", f"could not read the table: {error}")
            except ServerDown:
                self.post("sync_error", f"the tracker server stopped answering; {START_HINT}")
            stop.wait(max(0.0, interval - (time.monotonic() - started)))

    def read_state(self, game: dict, stop: threading.Event, hand: list[int] | None = None, choosing: bool = False) -> bool:
        """Post the table after ``game``'s log; True once the game is over."""
        try:
            state = self.client.post("/api/state", {"game": {**game, "hand": None}})
        except (ServerError, ServerDown) as error:
            self.post("sync_error", f"could not replay the table: {error}")
            return False
        if not stop.is_set():
            self.post("synced", game, hand, choosing, state)
        return state.get("view", {}).get("next") == "game_over"

    def stream(self, ticket: int, endpoint: str, key: str, body: dict, stop: threading.Event) -> None:
        error = None
        try:
            for event in self.client.stream(f"/api/{endpoint}", body, stop):
                self.post("stream", ticket, endpoint, key, event, time.time())
        except ServerError as failure:
            error = str(failure)
        except ServerDown:
            error = f"the tracker server stopped answering; {START_HINT}"
        except (TimeoutError, OSError, ValueError) as failure:
            error = f"the {endpoint} stream broke: {failure}"
        self.post("stream_end", ticket, endpoint, key, error, stop.is_set())

    @staticmethod
    def try_show(show: Callable[[], str]) -> str:
        try:
            return show()
        except bga_table.TableError as error:
            return f"could not show the table in Ardia: {error}"


def screen_styles() -> dict[str, int]:
    """Curses attributes per style. Without colours: dim and faint are both
    A_DIM; the pick is bold."""
    styles = {"": curses.A_NORMAL, "bold": curses.A_BOLD, "dim": curses.A_DIM, "faint": curses.A_DIM, "accent": curses.A_BOLD, "soft": curses.A_NORMAL, "error": curses.A_BOLD, "banner": curses.A_REVERSE | curses.A_BOLD}
    if curses.has_colors():
        curses.init_pair(1, curses.COLOR_GREEN, -1)
        curses.init_pair(2, curses.COLOR_RED, -1)
        styles["accent"] = curses.color_pair(1) | curses.A_BOLD
        styles["soft"] = curses.color_pair(1) | curses.A_DIM
        styles["error"] = curses.color_pair(2)
        curses.init_pair(3, curses.COLOR_BLACK, curses.COLOR_GREEN)
        styles["banner"] = curses.color_pair(3) | curses.A_BOLD
    return styles


def paint(screen, lines: list[Line], drawn: list[Line], styles: dict[str, int], width: int, height: int) -> None:
    """Draw the rows of ``lines`` that differ from ``drawn``; the rest of the
    screen is left alone, so nothing flickers."""
    for row in range(height):
        line = lines[row] if row < len(lines) else []
        if row < len(drawn) and drawn[row] == line:
            continue
        try:
            screen.move(row, 0)
            screen.clrtoeol()
        except curses.error:
            continue
        column = 0
        for text, style in line:
            # The bottom-right cell cannot be written without scrolling.
            room = width - column - (1 if row == height - 1 else 0)
            if room <= 0:
                break
            try:
                screen.addstr(row, column, text[:room], styles.get(style, curses.A_NORMAL))
            except curses.error:
                break
            column += len(text[:room])
    screen.refresh()


if __name__ == "__main__":
    main()
