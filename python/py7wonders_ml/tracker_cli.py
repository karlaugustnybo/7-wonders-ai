"""The table tracker in a terminal, for a Board Game Arena game you play.

    cd python && uv run python -m py7wonders_ml.tracker_cli
    cd python && uv run python -m py7wonders_ml.tracker_cli --seek

It finds the 7 Wonders table you sit at on BGA through your logged-in
browser (Ardia, as ``bga_table`` reads tables), shows that table's tab in
Ardia, follows it as the web app does and shows the advice live: the pick
under your wonder's scene, the search over the network's top moves as it
streams, and every seat's chance of winning; during the side pick, Day or Night. It never acts in a game on
BGA: you decide and click. The scene and the large letters need about 108
columns and 50 rows; a smaller window keeps the numbers.

``--seek`` joins a table for you first, once you press ENTER (ENTER after a
game looks for the next one). Every second it reads BGA's open
7 Wonders tables and joins one the engine can play (3 to 7 players, base
game, any wonder sides, real-time only; an option it does not know rules a table
out), the fewest seats first, then waits for the game to start and follows
it. It joins exactly one table, never creates one, and does not seek while
you sit at a real-time table of any game.

It is a client of the tracker server (``tracker_api``). If none answers at
the address, this starts one and stops it again on the way out; one that was
already running is left alone. The server does all the thinking (and saves the game, as for the app); this
process only reads BGA's table lists, talks HTTP and draws, so it imports no
torch. Requests carry only the game: the server picks the search settings.

``--saved ID --step N`` shows the advice for one turn of a saved game
instead (``tracker_games --list`` lists the ids), to check the screen
without a live table. ``--end`` shows its end,
``--still`` stops the scenes' motion. Keys: hold SPACE for every
number, q quits, r searches again, s stops the search, f shows the table's
tab again, 1-9 pick a table, ENTER looks for a table to join and s stops
looking. At a table that has not started, x leaves it and looks for another.
"""

from __future__ import annotations

import argparse
import curses
import itertools
import json
import locale
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from . import bga_games, bga_own, bga_table, bga_watch, figlet_letters, narrow_letters, scene_motion, wonder_scenes

SERVER_DEFAULT = "http://127.0.0.1:8765"
SERVER_LOG = Path(tempfile.gettempdir()) / "7wonders-tracker-server.log"  # of a server started here
SERVER_START_S_MAX = 60.0  # it loads torch, which can take a while on a cold disk
SERVER_STOP_S_MAX = 5.0
UPDATE_CHECK_S = 10.0
TRACKER_FILES = ("tracker_cli.py", "tracker_api.py", "bga_table.py", "bga_page.py", "bga_games.py")  # a change here needs a restart
START_HINT = "quit and open this again to restart it"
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
LOBBY_PATHS = ("/table", "/gamepanel")  # BGA's pages of a table that are not the game
READY = "ENTER joins the real-time table with the fewest seats"
SEEK_BACKOFF_S_MAX = 30.0
SEEK_S_MAX = 3600.0  # an hour without a table: stop, ENTER seeks again
JOINED_S_MAX = 12 * 3600.0  # a joined table that never starts
JOINED_MISSING_MAX = 2  # reads in a row without the joined table: it is gone
PLAYERS_MIN, PLAYERS_MAX = 3, 7  # what the engine plays
# BGA table statuses. An open table is "open" (real-time) or "asyncopen"
# (turn-based); once full it passes through set-up states to "play" or
# "asyncplay". Statuses not named here count as a table still running.
OPEN_STATUS = "open"  # the only one joined: a turn-based game takes days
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
    # Game speed: real-time fast, normal, slow or a fixed limit. Not "9", no
    # limit at all, nor 10 and up, which are turn-based.
    "200": frozenset({"0", "1", "2", "5"}),
    "201": frozenset({"0", "1", "2"}),  # game mode: normal, friendly, arena
    "206": frozenset(str(hours) for hours in range(25)),  # playing hours: any window
    "209": frozenset({"0"}),  # unlabelled, "0" on every table seen
}
TIME_ALLOTTED_OPTION = "204"  # time per player at a fixed time limit: any clock

# The search's gate and race, as the web app's Advice.tsx draws them.
SEARCH_Z = 1.0  # the network's top move stands unless another beats it at z > this
LEADER_STEPS = ("draft", "recruit", "leader_power")
STEP_NAMES = {"discard_build": "discard build", "draft": "leader draft", "recruit": "recruit leaders", "leader_power": "leader power", "choose": "Edifice choice"}
STAGE_PLAYS = (*bga_games.STAGE_KINDS, *bga_games.JOIN_KINDS.values())  # every way to build a stage, joining the Age's Edifice or not
LEADER_KINDS = {"keep": "from this draft hand", "recruit": "into your city", "entomb": "in your wonder"}  # and the words beside each
SPREADS = 2  # a move is out once its score + this many spreads is below the leader's floor
EASE_S = 0.25  # time constant of the bars' easing toward the latest chunk
SLIP = 0.25  # below this share of the network's favourite, a play reads as a slip (as Review.tsx)
MOVES_SHOWN = 4  # on the main screen; the held one lists every searched move
ROMAN = ("", "I", "II", "III")
TURNS_PER_AGE = 6
SIDE_NAMES = ("Day", "Night")
TRADING_POSTS = {"East Trading Post": "West Trading Post", "West Trading Post": "East Trading Post"}
CATEGORY_TITLES = {"military": "military", "treasury": "coins", "wonder": "wonder", "civilian": "civic", "science": "science", "commercial": "trade", "guild": "guilds"}
CATEGORIES = tuple(CATEGORY_TITLES)
EDIFICE_TITLE = {"edifice": "edifice"}  # a column of its own, at Edifice tables only
WIDE = 80  # from this width on, rows also say how a move is paid or what a seat played
SCENE_WIDTH_MIN = 84  # a narrower window would cut into the wonder itself
BAND_SEP = "      "

Segment = tuple[str, str]  # text and a style: a palette key (``wonder_scenes``), "band" or ""
Line = list[Segment]
Key = tuple  # an eased value's name: ("worlds",), (move, "score"), ...


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default=SERVER_DEFAULT, help="the tracker server's address")
    ap.add_argument("--seek", action="store_true", help="join an open BGA table first, when you press ENTER: the fewest seats, any the engine plays")
    ap.add_argument("--saved", help="a saved game's id: show one of its turns instead of following BGA")
    ap.add_argument("--step", type=int, help="with --saved: the log index of the turn (default: the last turn you played)")
    ap.add_argument("--still", action="store_true", help="no motion in the scenes")
    ap.add_argument("--end", action="store_true", help="with --saved: the end of the game")
    args = ap.parse_args(argv)
    if args.end and (args.saved is None or args.step is not None):
        ap.error("--end needs --saved, without --step")
    if args.step is not None and args.saved is None:
        ap.error("--step needs --saved")
    if args.seek and args.saved is not None:
        ap.error("--seek follows BGA; --saved shows a saved game")
    client = Client(args.server)
    server = OwnServer(client)
    try:
        server.ensure()
        catalog = Catalog.from_reply(client.get("/api/catalog"))
        review = review_game(client, args.saved, args.step, args.end) if args.saved else None
        show(App(client, catalog, review, seek=args.seek, still=args.still, server=server))
    except ServerDown as error:
        sys.exit(f"No tracker server at {args.server}: {error}")
    except ServerError as error:
        sys.exit(f"The tracker server refused: {error}")
    except KeyboardInterrupt:
        pass  # while the server started
    finally:
        server.stop()


def newest_file() -> float:
    """When the tracker's own files last changed."""
    here = Path(__file__).parent
    return max((path.stat().st_mtime for path in (here / name for name in TRACKER_FILES) if path.exists()), default=0.0)


def show(app: App) -> None:
    """Run the screen until the user quits."""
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
        # Back to the terminal's own keys and colours, however the run ended.
        print(KEYS_OFF + "\x1b]104\x07", end="", flush=True)
        app.stop_all()


# ---- The server ----------------------------------------------------------------


class ServerDown(Exception):
    """The tracker server did not answer at all."""


class ServerError(Exception):
    """The server refused a request; the message is its own."""


class OwnServer:
    """The tracker server as this process needs it: one that answers, started
    here if there is none, and again if it dies during a game."""

    def __init__(self, client: Client):
        self.client = client
        self.process: subprocess.Popen | None = None

    def ensure(self) -> bool:
        """See to it that a server answers; True if one had to be started.
        ServerDown says why none could be."""
        try:
            self.client.get("/api/catalog")
            return False
        except ServerDown:
            self.stop()  # it may hang rather than be gone
            self.process = start_server(self.client)
            return True

    def stop(self) -> None:
        if self.process is not None:
            stop_server(self.process)
            self.process = None


def start_server(client: Client) -> subprocess.Popen:
    """Start the tracker server at ``client``'s address and wait until it
    answers. It stops when this process is gone, however that ends: it holds
    the other end of the server's stdin."""
    address = urllib.parse.urlparse(client.base)
    if address.hostname not in ("127.0.0.1", "localhost") or address.port is None:
        raise ServerDown("it runs on another machine, so start it there")
    if threading.current_thread() is threading.main_thread():  # not over a running screen
        print("Starting the tracker server ...", flush=True)
    with SERVER_LOG.open("w") as log:
        command = [sys.executable, "-m", "py7wonders_ml.tracker_api", "--port", str(address.port), "--until-stdin-closes"]
        server = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + SERVER_START_S_MAX
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise ServerDown(f"it stopped while starting; see {SERVER_LOG}")
            try:
                client.get("/api/catalog")
                return server
            except ServerDown:
                time.sleep(0.2)
        raise ServerDown(f"it did not answer within {SERVER_START_S_MAX:.0f} s; see {SERVER_LOG}")
    except BaseException:  # Ctrl+C too: never leave it running behind a failed start
        stop_server(server)
        raise


def stop_server(server: subprocess.Popen) -> None:
    server.terminate()
    try:
        server.wait(SERVER_STOP_S_MAX)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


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
    """Card, board and leader names. ``cards`` maps a card id to (name, age, colour, effects)."""

    cards: dict[int, tuple[str, int, str, list[dict]]]
    boards: dict[int, tuple[str, str]]
    leaders: dict[int, str] = field(default_factory=dict)
    edifices: dict[int, str] = field(default_factory=dict)

    @classmethod
    def from_reply(cls, reply: dict) -> Catalog:
        cards = {int(c["id"]): (str(c["name"]), int(c["age"]), str(c["colour"]), list(c["effects"])) for c in reply["cards"]}
        boards = {int(w["id"]): (str(w["name"]), str(w["side"])) for w in [*reply["wonders"], *reply["leaderWonders"], *reply["edificeWonders"]]}
        leaders, edifices = ({int(entry["id"]): str(entry["name"]) for entry in reply[key]} for key in ("leaders", "edifices"))
        return cls(cards, boards, leaders, edifices)

    def card_name(self, card: int, bga: bool) -> str:
        """BGA's West Trading Post is the engine's East one and the other way
        round (``bga_games.BGA_CARD_TYPES``): a BGA game shows BGA's name."""
        name = self.cards[card][0]
        return TRADING_POSTS.get(name, name) if bga else name

    def played_name(self, move: dict, bga: bool) -> str:
        """The leader a move on a leader step plays, else its card."""
        return self.card_name(move["card"], bga) if move.get("leader") is None else self.leaders[move["leader"]]


def review_game(client: Client, saved: str, step: int | None, end: bool = False) -> dict:
    """A saved game cut to one of the viewer's turns, with that turn's hand,
    or whole for its ``end``."""
    game = client.post("/api/games/open", {"id": saved})["game"]
    steps = game["steps"]
    if end:
        return {**game, "hand": None, "pile": None}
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

# Leaving a table that has not started, as BGA's own lobby does it (its
# leaveTable in main.js). With ``neutralized`` BGA refuses once the game runs:
# its site then asks to confirm the penalty and calls again without it, which
# nothing here ever does.
LEAVE_JS = (
    "const tableId = %s;\n"
    + MAIN_HOST_JS
    + """
return await page.evaluate(async (tableId) => {
  try {
    const response = await fetch('/table/table/quitgame.html', {
      method: 'POST',
      headers: {'Content-Type': 'application/x-www-form-urlencoded', 'X-Request-Token': window.bgaConfig.requestToken},
      body: new URLSearchParams({table: tableId, neutralized: 'true'}),
      signal: AbortSignal.timeout(15000),
    });
    if (!response.ok) return {error: `BGA answered ${response.status}`};
    const body = await response.json();
    return String(body.status) === '1' ? {left: true} : {error: String(body.error || 'BGA kept you at the table').slice(0, 200)};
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

    @property
    def turn_based(self) -> bool:
        return self.status.startswith("async")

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
    if table.turn_based:
        return "turn-based"
    if table.status != OPEN_STATUS:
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
    """Where the user sits, from their own real-time tables: "playing" (7
    Wonders tables being played, to follow), "waiting" (a 7 Wonders table not
    yet started), "blocked" (a table of another game running) or "free"
    (seeking may join a table). Turn-based games run on the side for days, so
    they do not count."""
    running = [table for table in mine if table.status not in FINISHED_STATUSES and not table.turn_based]
    sevens = [table for table in running if table.game == bga_watch.GAME_ID]
    playing = [table for table in sevens if table.status in PLAYING_STATUSES]
    if playing:
        return "playing", playing
    if sevens:
        return "waiting", sevens[:1]
    if running:
        return "blocked", running[:1]
    return "free", []


def join_table(table: str) -> None:
    """Take a seat at ``table``; TableError says why BGA refused."""
    assert is_table_id(table), "a BGA table id is digits"
    result = run_bga(JOIN_JS % json.dumps(table))
    if not isinstance(result, dict):
        raise bga_table.TableError("Ardia returned nothing from BGA")
    if result.get("joined") is not True:
        raise bga_table.TableError(str(result.get("error", "BGA did not say it joined")))


def leave_table(table: str) -> None:
    """Give up the seat at a ``table`` that has not started; TableError says
    why BGA refused."""
    assert is_table_id(table), "a BGA table id is digits"
    result = run_bga(LEAVE_JS % json.dumps(table))
    if not isinstance(result, dict):
        raise bga_table.TableError("Ardia returned nothing from BGA")
    if result.get("left") is not True:
        raise bga_table.TableError(str(result.get("error", "BGA did not say you left")))


def table_url(table: Table) -> str:
    return f"https://boardgamearena.com/{table.gameserver}/sevenwonders?table={table.id}"


def table_tab(tabs: list[dict], table: str) -> tuple[str, bool] | None:
    """The Ardia tab on a table and whether it shows the game itself, or None.
    The game goes before the table's lobby page, then the active tab. BGA has
    several addresses for both, so only the lobby's are named here."""
    found = []
    for tab in tabs:
        url = urllib.parse.urlparse(str(tab.get("url", "")))
        host = url.hostname or ""
        if host != "boardgamearena.com" and not host.endswith(".boardgamearena.com"):
            continue
        if urllib.parse.parse_qs(url.query).get("table") == [table]:
            found.append((url.path.rstrip("/") in LOBBY_PATHS, not tab.get("active"), str(tab["id"])))
    if not found:
        return None
    lobby, _, tab_id = min(found)
    return tab_id, not lobby


def show_table(table: Table) -> str:
    """Bring up the game in Ardia, in the tab the table already has: one left
    on its lobby page goes on to the game."""
    found = table_tab(ardia_call("list_tabs", {}), table.id)
    if found is None:
        ardia_call("new_tab", {"url": table_url(table)})
        return "opened the table in Ardia"
    tab, playing = found
    if not playing:
        ardia_call("navigate", {"tab": tab, "url": table_url(table)})
    ardia_call("activate_tab", {"tab": tab})
    return "showing the table in Ardia"


def show_joined(table: str) -> str:
    """Bring up the joined table's lobby page, where BGA shows it filling."""
    found = table_tab(ardia_call("list_tabs", {}), table)
    if found is None:
        ardia_call("new_tab", {"url": f"https://boardgamearena.com/table?table={table}"})
        return "opened the table in Ardia"
    ardia_call("activate_tab", {"tab": found[0]})
    return "showing the table in Ardia"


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
    over: bool = False  # not looking: ENTER starts
    tables: list[tuple[str, int, bool]] = field(default_factory=list)  # open tables: id, seats, whether the engine plays it
    berths: dict[str, int] = field(default_factory=dict)  # table id -> its ship's place on the screen, kept while it is open
    seated: tuple[int, int] | None = None  # once joined: seats taken, of how many
    joined: LobbyTable | None = None  # the table waited at; None while leaving it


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
    your_turn: bool = False  # BGA waits for you, whatever the replay says
    trouble: str | None = None  # what in BGA's log did not add up: the table then comes from its page
    outdated: bool = False  # the tracker's files changed since it started
    sync_error: str | None = None
    search: Search | None = None
    sides: Sides | None = None
    odds: Odds | None = None
    chances: list[float] | None = None  # every seat's, from the latest search's pick; kept while waiting
    ratings: dict[int, dict] = field(default_factory=dict)  # seat -> how the network rates its last play
    ratings_error: str | None = None
    expected: dict[int, dict[int, dict]] = field(default_factory=dict)  # log index of a turn -> seat -> what the people model expected
    rated_turns: int = -1  # turns in the log when the ratings were asked for
    history: dict[int, list[float]] = field(default_factory=dict)  # log index of a turn -> every seat's chance at its start
    details: bool = False  # SPACE is held: show every number
    holds: bool = False  # the terminal reports a key let go
    still: bool = False  # no motion
    title: str = ""  # the advice in large letters now, and since when
    title_since: float = -math.inf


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
    if view["next"] == "draft" and len(game.get("leaderHand") or []) != len(view["leader_draft"]):
        return None  # the hand you pick from is not known yet
    if view["next"] in ("discard_build", "choose", *LEADER_STEPS):
        # The pile and the city are public, and the game carries the leaders you hold: no hand.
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


def search_payment(search: Search, event: dict) -> None:
    """The pick could pay either neighbour the same: take the split the
    server found better, so the move reads and is logged with it."""
    search.actions[event["move"]].update(left=event["left"], right=event["right"])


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
        (i, "win"): (result["win"], 0.0),
        (i, "points"): (result["points"], result["points"]),
    }


def ease_model(model: Model, dt: float) -> None:
    if model.search is not None:
        ease(model.search.shown, search_targets(model.search), dt)
    if model.sides is not None:
        ease(model.sides.shown, sides_targets(model.sides), dt)


# ---- Words ----------------------------------------------------------------------------


def headline(catalog: Catalog, move: dict, game: dict) -> tuple[str, str, str]:
    """The pick as a verb, a title and what comes with it: ("build",
    "Caravansery", "pay 2 coins to Bo"), ("build", "Wonder 2", "bury Altar,
    free by chain")."""
    if "picked" in move:
        return pick_words(catalog, move, game)
    card = catalog.played_name(move, "bga" in game)
    if move["kind"] in LEADER_KINDS:
        return move["kind"], card, LEADER_KINDS[move["kind"]]
    if move["kind"] == "discard":
        return "discard", card, "for 3 coins"
    if move["free"] == "discard":
        return "build from the pile", card, discard_look(catalog, move["card"], game.get("pile"))
    paid = payment_text(move, game, pay=True) or "no trade needed"
    if move["kind"] in STAGE_PLAYS:
        effect = f"for {move['effect']}{BAND_SEP}" if "effect" in move else ""
        pawn = f"pawn to Age {ROMAN[move['pawnAge']]}{BAND_SEP}" if "pawnAge" in move else ""
        return "build", stage_name(move), f"{effect}{pawn}bury {card}{BAND_SEP}{paid}"
    return "build", card, paid


def row_name(catalog: Catalog, move: dict, game: dict) -> tuple[str, str]:
    """A move's row label and how it is made: ("Caravansery", "2 to Bo"),
    ("Wonder 2", "bury Altar")."""
    if "picked" in move:
        verb, title, detail = pick_words(catalog, move, game)
        return title, detail if move["kind"] == "age" else verb
    card = catalog.played_name(move, "bga" in game)
    if move["kind"] == "discard" or move["kind"] in LEADER_KINDS:
        return card, move["kind"]
    if move["free"] == "discard":
        place = pile_place(move["card"], game.get("pile"))
        return card, f"{place} in the pile" if place else "from the pile"
    paid = payment_text(move, game, pay=False)
    if move["kind"] in STAGE_PLAYS:
        effect = f"{move['effect']}, " if "effect" in move else ""
        pawn = f"pawn to {ROMAN[move['pawnAge']]}, " if "pawnAge" in move else ""
        return stage_name(move), f"{effect}{pawn}bury {card}" + (f", {paid}" if paid else "")
    return card, paid or "no trade"


def stage_name(move: dict) -> str:
    """ "Wonder 2", or "Wonder 2 join" where it also joins the Age's Edifice."""
    return f"Wonder {move.get('stage', 0) + 1}" + (" join" if move["kind"] in bga_games.JOIN_KINDS.values() else "")


def pick_words(catalog: Catalog, move: dict, game: dict) -> tuple[str, str, str]:
    """An Edifice's choice, as ``headline`` says it: the Age whose Edifice
    Ur's pawn joins, or what a penalty takes, a card or victory tokens."""
    picked = move["picked"]
    if move["kind"] == "age":
        age = picked[0]
        return "join", f"Age {ROMAN[age]}", f"pawn to {catalog.edifices[game['edifices'][age - 1]]}"
    if move["kind"] == "card":
        return "lose", catalog.card_name(picked[0], "bga" in game), "the Edifice's penalty"
    tokens = " + ".join(f"{count} Age {ROMAN[age]}" for age, count in enumerate(picked, 1) if count)
    return "lose", tokens, "victory tokens, the Edifice's penalty"


def payment_text(move: dict, game: dict, pay: bool) -> str:
    """Who the move pays: "pay 2 coins to Bo, 1 to Cleo" (``pay``) or
    "2 to Bo, 1 to Cleo"; "" without a trade."""
    if move["free"] == "chain":
        return "free by chain"
    if move["free"] == "wonder":
        return "free with Olympia"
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
    return ", ".join(parts)


def pile_place(card: int, pile: list[int] | None) -> str:
    """Where a card lies in the pile as BGA lists it, "4th", reading its rows
    from the top left; "" where the pile is not known."""
    if not pile or card not in pile:
        return ""
    place = pile.index(card) + 1
    return f"{place}{'th' if 10 < place % 100 < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(place % 10, 'th')}"


def discard_look(catalog: Catalog, card: int, pile: list[int] | None) -> str:
    """BGA's pile shows card art without names: which card it is, and what it
    looks like, as several can look the same."""
    _, age, colour, effects = catalog.cards[card]
    said = ", ".join(effect_text(effect) for effect in effects)
    place = pile_place(card, pile)
    return (f"{place} card in the pile" if place else "in the pile") + f"{BAND_SEP}age {ROMAN[age]} {colour}" + (f", {said}" if said else "")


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
    return f"{'+' if x >= 0 else '-'}{abs(x):.1f}"


def ago(then: float, now: float) -> str:
    return f"{max(0, round(now - then))} s"


# ---- Drawing pieces ---------------------------------------------------------------------
#
# The look is a terminal's own: printable ASCII only, one size of type, and
# the colours of the wonder you play (``wonder_scenes``).


def cut(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(0, width - 2)] + ".."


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


def length(line: Line) -> int:
    return sum(len(text) for text, _ in line)


def centred(line: Line, width: int) -> Line:
    return [(" " * max(0, (width - length(line)) // 2), "")] + line


def heading(title: str, right: str, width: int) -> Line:
    """A section's title, a rule and what its last column holds."""
    rule = width - 2 * MARGIN - len(title) - 1 - (len(right) + 1 if right else 0)
    return [(" " * MARGIN + title + " ", "accent"), ("-" * max(0, rule), "faint"), (" " + right if right else "", "secondary")]


def meter(share: float, width: int, style: str) -> Line:
    """``share`` (0 to 1) of a bracketed bar ``width`` columns wide."""
    room = max(1, width - 2)
    filled = min(room, max(0, round(share * room)))
    return [("[", "muted"), ("#" * filled, style), ("." * (room - filled), "faint"), ("]", "muted")]


def big_title(title: str, width: int) -> list[Line] | None:
    """``title`` in the largest lettering that fits, on two lines if one is
    too narrow; None where even the smaller font is too wide."""
    words = title.split(" ")
    splits = [[title]] + [[" ".join(words[:i]), " ".join(words[i:])] for i in range(1, len(words))]
    for font in (figlet_letters.ROMAN, narrow_letters.NARROW, figlet_letters.BIG):
        for texts in splits:
            blocks = [figlet_letters.lettering(text, font) for text in texts]
            if any(block is None or max(map(len, block)) > width - 2 for block in blocks):
                continue
            lines: list[Line] = []
            for block in blocks:
                left = " " * ((width - max(map(len, block))) // 2)
                lines += [[(left + row, "accent")] for row in block]
            return lines
    return None


def scene_lines(rows: scene_motion.Rows, width: int) -> list[Line]:
    """A scene, centred; a narrower window loses its edges."""
    left = max(0, (width - wonder_scenes.WIDTH) // 2)
    first = max(0, (wonder_scenes.WIDTH - width) // 2)
    lines: list[Line] = []
    for row in rows:
        line: Line = [(" " * left, "")]
        for key, cells in itertools.groupby(row[first : first + width], key=lambda cell: cell[1]):
            line.append(("".join(char for char, _ in cells), key))
        lines.append(line)
    return lines


@dataclass(frozen=True)
class Column:
    """A table's column. ``keep`` ranks it where the window is too narrow
    for all: the highest numbers go first."""

    title: str
    align: str  # "<" or ">"
    keep: int = 0


def table_lines(columns: list[Column], rows: list[Line], width: int, marked: int | None = None) -> list[Line]:
    """Aligned columns under their titles, spread over ``width``; the row
    ``marked`` gets a ">"."""
    kept = list(range(len(columns)))
    room = width - 2 * MARGIN - 2
    sizes = [max([len(column.title)] + [len(row[i][0]) for row in rows]) for i, column in enumerate(columns)]
    while len(kept) > 1 and sum(sizes[i] for i in kept) + 2 * (len(kept) - 1) > room:
        kept.remove(max(kept, key=lambda i: (columns[i].keep, i)))
    gap = min(6, (room - sum(sizes[i] for i in kept)) // max(1, len(kept) - 1))
    lines: list[Line] = []
    titles: Line = [(column.title, "secondary") for column in columns]
    for number, row in enumerate([titles, *rows]):
        line: Line = [(" " * MARGIN + ("> " if marked is not None and number == marked + 1 else "  "), "accent")]
        for i in kept:
            text, style = row[i]
            line += [(f"{text:{columns[i].align}{sizes[i]}}", style), (" " * gap, "")]
        lines.append(line)
    return lines


def chart_lines(values: list[int], ages: list[int], width: int, rows: int) -> list[Line]:
    """A column per turn, 0 to 100, with its number on top. ``ages`` is the
    age each column belongs to. Columns narrow to fit; then only a number
    that changed is written, as neighbours would touch."""
    room = width - 2 * MARGIN - 7
    step = max(2, min(8, room // max(1, len(values))))
    values, ages = values[-(room // step) :], ages[-(room // step) :]
    span = step * len(values) + 1
    levels = [round(value / 100 * rows) for value in values]
    grid = [[(" ", "")] * span for _ in range(rows + 2)]
    for row in (1, 1 + rows // 2, rows + 1):
        grid[row] = [("-", "faint")] * span
    for k, (value, level) in enumerate(zip(values, levels)):
        x = 1 + k * step
        style = "accent" if value >= 50 else "secondary" if value >= 20 else "loss"
        for r in range(level):
            for column in range(x, x + step - 1):
                grid[rows - r][column] = ("#", style)
        label = str(value)
        if step > 3 or k == 0 or values[k - 1] != value:
            at = min(span - len(label), x + max(0, (step - 1 - len(label)) // 2))
            for column, char in enumerate(label, at):
                grid[rows - level][column] = (char, "bright")
    lines: list[Line] = []
    marks = {1: "100 ", 1 + rows // 2: " 50 ", rows + 1: "  0 "}
    for r, cells in enumerate(grid):
        line: Line = [(" " * MARGIN + " " + marks.get(r, "    "), "secondary"), ("+" if r in marks else "|" if r else " ", "faint")]
        for style, group in itertools.groupby(cells, key=lambda cell: cell[1]):
            line.append(("".join(char for char, _ in group), style))
        lines.append(line)
    ticks = [" "] * (span + 8)
    for age in sorted(set(ages)):
        at = 1 + ages.index(age) * step
        ticks[at : at + 7] = f"Age {ROMAN[age]}".ljust(7)
    lines.append([(" " * (MARGIN + 6) + "".join(ticks).rstrip(), "accent")])
    return lines


def turn_ages(steps: list[dict], indices: list[int]) -> list[int]:
    """The age of the drafting turn at each log index (one may be the turn
    now being played, or the end). A turn of one play is Babylon's extra
    one, which ends its age."""
    ages = []
    for index in indices:
        whole = sum(step["type"] == "turn" and len(step["plays"]) > 1 for step in steps[:index])
        alone = index < len(steps) and len(steps[index].get("plays", [])) == 1
        ages.append(min(3, 1 + (whole - alone) // TURNS_PER_AGE))
    return ages


# ---- The screen ------------------------------------------------------------------------
#
# The wonder's scene, the advice in large letters, a bright band with what it
# is worth, then plain rows of numbers. Holding SPACE swaps all of it for the
# tables with everything (``detail_sections``). A section is (priority,
# lines): where the window is too short the scene goes first, then the large
# letters, then blank lines and the least important sections.

MARGIN = 2
SPACING = 9  # the priority of blank lines: the first to go
Section = tuple[int, list[Line]]
GAP: Section = (SPACING, [[]])
LOBBY_BOARD = scene_motion.LIGHTHOUSE  # before a table is found
MOTION_WRAP_S = 3600.0  # keeps the motion's sines exact however long the clock has run
SETTLE_S = 1.0  # how long new advice's letters take to settle


def render(model: Model, width: int, height: int, now: float) -> list[Line]:
    foot = [*trouble_lines(model), key_line(model, width)]
    room = max(0, height - len(foot))
    sections: list[Section] = []
    for scene, large in ((True, True), (False, True), (False, False)):
        sections = screen_sections(model, width, now, scene and width >= SCENE_WIDTH_MIN, large)
        if sum(len(lines) for priority, lines in sections if priority != SPACING) <= room:
            break
    kept = allot(sections, room)
    lines = [line for (_, section), count in zip(sections, kept) for line in section[:count]]
    lines += [[]] * (room - len(lines)) + foot
    return [fit(line, width) for line in lines[:height]]


def allot(sections: list[Section], height: int) -> list[int]:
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


def board_shown(model: Model) -> tuple[str, str]:
    """Whose scene and colours to show: the viewer's board. While the seats
    pick sides, the side that leads."""
    game = model.game
    if game is None:
        return LOBBY_BOARD
    name, side = model.catalog.boards[game["players"][game["viewer"]]["wonder"]]
    if model.choosing_side:
        side = SIDE_NAMES[leading_side(model.sides)].lower() if model.sides is not None and model.sides.results else "day"
    return (name, side) if name in wonder_scenes.WONDERS else LOBBY_BOARD


def screen_sections(model: Model, width: int, now: float, scene: bool, large: bool) -> list[Section]:
    asked = question(model) if model.phase in ("following", "review") else None
    if model.details and model.view is not None and model.game is not None and model.state_error is None:
        if asked is None or asked[0] != "sides":
            return detail_sections(model, width, now)
    seconds = None if model.still else now % MOTION_WRAP_S
    if model.phase not in ("following", "review"):
        top = [(1, scene_lines(lobby_scene(model, seconds), width))] if scene else []
        return top + lobby_sections(model, width, now, large)
    top = [(1, scene_lines(scene_motion.frame(board_shown(model), seconds), width))] if scene else []
    if model.state_error:
        return top + [GAP, (0, [centred([(model.state_error, "loss")], width)])]
    if model.game is None or model.view is None:
        return top + [GAP, (0, [centred([("reading the table ...", "secondary")], width)])]
    if asked is not None and asked[0] == "sides":
        return top + sides_sections(model.sides, width, now, large)
    if model.view["next"] == "game_over":
        return top + end_sections(model, width, large)
    return top + advice_sections(model, width, now, large) + [GAP, (3, seat_lines(model, width))]


def berths(kept: dict[str, int], tables: list[tuple[str, int, bool]]) -> dict[str, int]:
    """A place at sea for each open table, the joinable ones first where
    there are more tables than places. A table keeps its place."""
    shown = [table for table, _, _ in sorted(tables, key=lambda table: not table[2])][: len(scene_motion.BERTHS)]
    places = {table: kept[table] for table in shown if table in kept}
    free = (place for place in range(len(scene_motion.BERTHS)) if place not in places.values())
    return places | {table: next(free) for table in shown if table not in places}


def can_seek(model: Model) -> bool:
    """Whether ENTER looks for a table to join: when nothing is being looked
    for or played. A saved game under review stays just that."""
    if model.phase in ("seeking", "joined"):
        return model.seek is not None and model.seek.over
    return model.phase == "following" and model.view is not None and model.view["next"] == "game_over"


def can_leave(model: Model) -> bool:
    """Whether x gives up the seat: only at a table that has not started."""
    return model.phase == "joined" and model.seek is not None and model.seek.joined is not None and not model.seek.over


def key_line(model: Model, width: int) -> Line:
    keys = []
    if model.phase == "choosing":
        keys.append("1-9 pick a table")
    if can_seek(model):
        keys.append("ENTER next game" if model.phase == "following" else "ENTER find a table")
    elif model.phase == "seeking":
        keys.append("s stop looking")
    elif can_leave(model):
        keys.append("x leave, find another")
    if model.phase in ("following", "review") and (model.view is None or model.view["next"] != "game_over"):
        keys.append("s stop" if model.search is not None and model.search.running else "r search again")
    if model.table is not None and width >= WIDE:
        keys.append("f show table")
    keys.append("q quit")
    right: Line = [("    ".join(keys), "secondary")]
    left: Line = [(" " * MARGIN, "")]
    if model.phase in ("following", "review"):
        words = "all the numbers"
        action = ("let go to go back" if model.details else f"hold for {words}") if model.holds else ("go back" if model.details else words)
        left += [("[ SPACE ]", "band" if model.details else "accent"), (" " + action, "bright" if model.details else "secondary")]
    if length(left) + length(right) + MARGIN + 1 > width:
        return left if length(left) > MARGIN else left + right
    return left + [(" " * (width - MARGIN - length(left) - length(right)), "")] + right


def trouble_lines(model: Model) -> list[Line]:
    """What went wrong and does not stop the screen, above the keys."""
    troubles = [model.sync_error, model.search.error if model.search else None, model.ratings_error if model.details else None]
    if model.note and model.note.startswith("could not"):
        troubles.append(model.note)
    lines: list[Line] = [[(" " * MARGIN + trouble, "loss")] for trouble in troubles if trouble]
    if model.trouble and model.phase == "following":
        # The advice holds; only what the log would add to it is missing.
        lines.append([(" " * MARGIN + "BGA's log did not add up, so this goes by the table as BGA shows it", "secondary")])
        if model.details:
            lines.append([(" " * MARGIN + model.trouble, "muted")])
    if model.outdated:
        lines.append([(" " * MARGIN + "the tracker was updated: q, then start it again to use it", "gold")])
    return lines


def lobby_scene(model: Model, seconds: float | None) -> scene_motion.Rows:
    """The lighthouse: its beam turns while a table is looked for or waited
    for, and stays on your ship once you have a seat."""
    seek = model.seek
    if model.phase == "joined":
        size = seek.seated[1] if seek is not None and seek.seated else 3
        return scene_motion.lighthouse("fixed", [scene_motion.Ship(0, size, True)], seconds)
    if model.phase == "choosing" or seek is not None and seek.over:
        return scene_motion.lighthouse("dark", [], seconds)
    ships = [scene_motion.Ship(seek.berths[table], seats, joinable) for table, seats, joinable in seek.tables if table in seek.berths] if seek is not None else []
    return scene_motion.lighthouse("turning", ships, seconds)


def lobby_sections(model: Model, width: int, now: float, large: bool) -> list[Section]:
    """Before a table is followed: what is being waited for."""
    seek = model.seek
    title, lines = "Waiting", list[Line]()
    if model.phase == "choosing":
        title = "Which one"
        for index, table in enumerate(model.tables[:9]):
            kind = "turn-based" if table.turn_based else "real-time"
            lines.append([(f"{index + 1}  ", "accent"), (f"{table.players} players, {kind}", "bright"), (f"  table {table.id}", "secondary")])
    elif model.phase == "finding":
        lines.append([("Join or create a 7 Wonders table on BGA, and it shows up here.", "normal")])
        if model.find_error:
            lines.append([(model.find_error, "loss")])
        elif model.find_next_at is not None:
            lines.append([(f"next check in {ago(now, model.find_next_at)}", "secondary")])
    elif seek is not None:
        title = "Ready" if seek.over else "Seated" if model.phase == "joined" else "Looking"
        if model.phase == "joined" and seek.seated and not seek.over:
            lines += [*seat_marks(*seek.seated), []]
        lines.append([(seek.doing, "normal")])
        if seek.detail:
            lines.append([(seek.detail, "secondary")])
        if seek.error:
            wait = f", trying again in {ago(now, seek.next_at)}" if seek.next_at and not seek.over else ""
            lines.append([(seek.error + wait, "loss")])
        if seek.join_error:
            lines.append([(seek.join_error, "loss")])
        if seek.read_at and not seek.over:
            lines.append([(f"BGA read {ago(seek.read_at, now)} ago", "secondary")])
        if seek.berths and model.phase == "seeking" and not seek.over:
            lines += [[], [("each ship is an open table, the bright ones you can join", "muted")]]
        if seek.over:
            lines += [[], [("press ENTER to light the lamp", "accent")]]
    head = big_title(title, width) if large else None
    return [GAP, (0, head or [centred([(title.upper(), "accent")], width)]), GAP, (0, [centred(line, width) for line in lines])]


def seat_marks(filled: int, seats: int) -> list[Line]:
    """A table's seats, the taken ones lit."""
    taken = [seat < filled for seat in range(seats)]
    lines: list[Line] = []
    for full, empty in ((".---.", ".---."), ("( @ )", "(   )"), ("'---'", "'---'")):
        line: Line = []
        for seat, on in enumerate(taken):
            line.append((("   " if seat else "") + (full if on else empty), "accent" if on else "muted"))
        lines.append(line)
    return lines


def watch_title(model: Model, now: float) -> None:
    """Note when the advice names another move, for ``settling``."""
    title = ""
    asked = question(model)
    if asked is not None and asked[0] == "search" and model.search is not None and model.search.actions and model.game is not None:
        verb, name, _ = headline(model.catalog, model.search.actions[pick(model.search)], model.game)
        title = f"{verb} {name}"
    if title != model.title:
        model.title, model.title_since = title, now


def settling(lines: list[Line], seconds: float, width: int) -> list[Line]:
    """Large letters ``seconds`` after they changed: they settle from left to
    right out of loose dots, then stay as they are."""
    if seconds >= SETTLE_S:
        return lines
    settled: list[Line] = []
    for y, line in enumerate(lines):
        chars, column = [], 0
        for text, style in line:
            for char in text:
                grain = (column * 7 + y * 13) % 10 / 10
                left = 1.6 * seconds / SETTLE_S - 0.9 * column / width - 0.4 * grain  # below 0: not here yet
                loose = char != " " and left < 0.3
                chars.append((" " if left < 0 else ".:;+"[int(left / 0.3 * 4)] if loose else char, "secondary" if loose else style))
                column += 1
        settled.append([("".join(char for char, _ in group), style) for style, group in ((style, list(group)) for style, group in itertools.groupby(chars, key=lambda cell: cell[1]))])
    return settled


def title_sections(plain: str, title: str, band: str, width: int, large: bool) -> list[Section]:
    """``title`` in large letters over a bright band; where there is no room,
    ``plain`` in one line instead."""
    letters = big_title(title, width) if large else None
    if letters is None:
        head: list[Line] = [centred([(plain.upper(), "accent")], width)]
    else:
        head = letters
    # The band says what the move pays or buries, so it wraps before it is cut.
    parts: list[str] = []
    for part in band.split(BAND_SEP):
        if parts and len(parts[-1]) + len(BAND_SEP) + len(part) + 4 <= width:
            parts[-1] += BAND_SEP + part
        else:
            parts.append(part)
    return [(0, head), GAP, (0, [centred([(f"  {cut(part, width - 4)}  ", "band")], width) for part in parts])]


def advice_sections(model: Model, width: int, now: float, large: bool) -> list[Section]:
    """The pick and the best other moves, or what is being waited for."""
    game, search = model.game, model.search
    assert game is not None
    asked = question(model)
    if asked is None:
        words = "BGA waits for you: reading your hand ..." if model.your_turn else "waiting for the other seats"
        return [GAP, (0, [centred([(words, "accent" if model.your_turn else "secondary")], width)])]
    if search is None or not search.actions:
        words = "no move to make" if search is not None and not search.running and not search.error else "asking the network ..."
        return [GAP, (0, [centred([(words, "secondary")], width)])]
    lead = pick(search)
    verb, title, detail = headline(model.catalog, search.actions[lead], game)
    worth = ["the network's pick"]
    if search.results and search.results[lead] is not None:
        win, points = eased(search, lead, "win"), eased(search, lead, "points")
        worth = [f"{percent(win)} to win", f"{points:.0f} points"]
    # Large letters name what to build. A discard must never look like that:
    # they say so instead, and the band starts with the card.
    plain, parts = f"{verb} {title}", [*worth, detail]
    if search.actions[lead]["kind"] == "discard":
        title, parts = "Discard", [title, *parts]
    sections = title_sections(plain, title, BAND_SEP.join(parts), width, large)
    if large and not model.still:
        sections[0] = (0, settling(sections[0][1], now - model.title_since, width))
    return sections + [GAP, (2, move_lines(model, search, lead, width, now))]


def eased(found: Search | Sides, i: int, name: str) -> float:
    """A result's number on its way to the latest chunk's (``ease``)."""
    assert found.results
    return found.shown.get((i, name), found.results[i][name])


def ranked_moves(search: Search, lead: int) -> list[int]:
    """The pick, then the searched moves from the best score down, then the
    rest in the network's order."""
    order = network_order(search.actions)
    if search.results:
        order.sort(key=lambda i: -(search.results[i]["score"] if search.results[i] else -math.inf))
    return [lead] + [i for i in order if i != lead]


def move_lines(model: Model, search: Search, lead: int, width: int, now: float) -> list[Line]:
    """The best few different moves. A wonder stage shows once for each effect
    it offers, under the best card to bury."""
    game = model.game
    assert game is not None
    shown: list[int] = []
    seen = set()
    for i in ranked_moves(search, lead):
        move = search.actions[i]
        kind = move["kind"] if move["kind"] in STAGE_PLAYS else (move["kind"], move["card"], move.get("leader"), *move.get("picked", ()))
        if kind not in seen and len(shown) < MOVES_SHOWN and (not search.results or search.results[i] is not None):
            seen.add(kind)
            shown.append(i)
    state = f"{round(eased_worlds(search))} of {search.total} games   " if search.running else "" if search.finished else "stopped   "
    lines = [heading("YOUR MOVES", state + "win %", width)]
    for i in shown:
        name, how = row_name(model.catalog, search.actions[i], game)
        win = eased(search, i, "win") if search.results else None
        lines.append(share_line(">" if i == lead else " ", name, how, win, "accent" if i == lead else "secondary", i == lead, width))
    return lines


def eased_worlds(found: Search | Sides) -> float:
    return found.shown.get(("worlds",), float(found.worlds))


def share_line(mark: str, name: str, about: str, share: float | None, style: str, first: bool, width: int) -> Line:
    """A row of the main screen: a name, a word about it, a bar, its percent."""
    name_width, about_width = (17, 20) if width >= WIDE else (15, 0)
    line: Line = [(" " * MARGIN, ""), (f"{mark} ", "accent"), (f"{cut(name, name_width - 1):<{name_width}}", "bright" if first else "normal")]
    if about_width:
        line.append((f"{cut(about, about_width - 1):<{about_width}}", "secondary"))
    line += meter(share or 0.0, width - length(line) - 6 - MARGIN, style)
    return line + [(f"{percent(share) if share is not None else '-':>6}", "bright" if first else "normal")]


def seats_from_viewer(game: dict) -> list[int]:
    count = len(game["players"])
    return [(game["viewer"] + offset) % count for offset in range(count)]


def seat_lines(model: Model, width: int) -> list[Line]:
    """The table going round from you: each seat's last play and its chance
    of winning."""
    game, view = model.game, model.view
    assert game is not None and view is not None
    lines = [heading("THE TABLE", "win %", width)]
    for seat in seats_from_viewer(game):
        mine = seat == game["viewer"]
        info, rating = view["seats"][seat], model.ratings.get(seat)
        about = f"{info['coins']} coins, {info['shields']} shield{'s' * (info['shields'] != 1)}" if mine else ""
        if rating is not None:
            about = play_name(model.catalog, rating["kind"], rating["card"], "bga" in game)
        chance = model.chances[seat] if model.chances else None
        lines.append(share_line(" ", game["players"][seat]["name"], about, chance, "accent" if mine else "rival", mine, width))
    return lines


def leading_side(sides: Sides) -> int:
    assert sides.results is not None
    day, night = sides.results
    return 1 if night["score"] > day["score"] else 0


def sides_sections(sides: Sides | None, width: int, now: float, large: bool) -> list[Section]:
    if sides is None or sides.results is None:
        if sides is not None and sides.error:
            return [GAP, (0, [centred([(sides.error, "loss")], width)])]
        board = sides.board if sides is not None and sides.board else "your board"
        return [GAP, (0, [centred([(f"comparing {board}'s sides ...", "secondary")], width)])]
    lead = leading_side(sides)
    best, other = sides.results[lead], sides.results[1 - lead]
    sure = normal_cdf(abs(sides.results[1]["z"]))
    band = [f"{signed(100 * (best['win'] - other['win']))}% wins", f"{signed(best['points'] - other['points'])} points over {SIDE_NAMES[1 - lead]}", f"{percent(sure)} sure"]
    state = f"{round(eased_worlds(sides))} of {sides.asked} games   " if sides.running else ""
    lines = [heading("THE TWO SIDES", state + "win %", width)]
    for i in (lead, 1 - lead):
        about = f"{eased(sides, i, 'points'):.1f} points"
        lines.append(share_line(">" if i == lead else " ", SIDE_NAMES[i], about, eased(sides, i, "win"), "accent" if i == lead else "secondary", i == lead, width))
    return title_sections(f"pick {SIDE_NAMES[lead]}", SIDE_NAMES[lead], BAND_SEP.join(band), width, large) + [GAP, (2, lines)]


def standings(model: Model) -> list[int]:
    """The seats from first to last: points, then coins break a tie."""
    assert model.view is not None
    seats = model.view["seats"]
    return sorted(range(len(seats)), key=lambda s: (-seats[s]["points"]["total"], -seats[s]["coins"]))


def end_words(model: Model) -> tuple[str, str]:
    """The end's title and band: ("Victory", "62 points   19 ahead of Bo")."""
    game, view = model.game, model.view
    assert game is not None and view is not None
    keys = [(seat["points"]["total"], seat["coins"]) for seat in view["seats"]]
    viewer = game["viewer"]
    points = keys[viewer][0]
    others = [key for seat, key in enumerate(keys) if seat != viewer]
    won = keys[viewer] >= max(others)
    rival = max(others)[0]
    names = " and ".join(game["players"][s]["name"] for s in range(len(keys)) if s != viewer and keys[s][0] == rival)
    gap = abs(points - rival)
    place = f"{gap} {'ahead of' if won else 'behind'} {names}" if gap else f"level with {names}, {'more' if won else 'fewer'} coins"
    if keys[viewer] == max(others):
        return "Victory", BAND_SEP.join([f"{points} points", f"shared with {names}"])
    return ("Victory" if won else "Defeat"), BAND_SEP.join([f"{points} points", place])


def end_sections(model: Model, width: int, large: bool) -> list[Section]:
    game, view, odds = model.game, model.view, model.odds
    assert game is not None and view is not None
    title, band = end_words(model)
    if odds is None or not odds.win:
        words = odds.error if odds is not None and odds.error else "playing the game out ..."
        chart: list[Line] = [[(" " * MARGIN + "  " + words, "loss" if odds is not None and odds.error else "secondary")]]
    else:
        chart = own_chart(model, odds.positions[: len(odds.win)], odds.win, width, 10)
    most = max(1, max(seat["points"]["total"] for seat in view["seats"]))
    scores = [heading("FINAL SCORE", "points", width)]
    for seat in standings(model):
        mine, total = seat == game["viewer"], view["seats"][seat]["points"]["total"]
        line: Line = [(" " * MARGIN + "  " + f"{cut(game['players'][seat]['name'], 16):<17}", "bright" if mine else "normal")]
        line += meter(total / most, width - length(line) - 6 - MARGIN, "accent" if mine else "rival")
        scores.append(line + [(f"{total:>6}", "bright" if mine else "normal")])
    return title_sections(title, title, band, width, large) + [GAP, (3, [heading("YOUR WIN CHANCE, TURN BY TURN", "win %", width), *chart]), GAP, (2, scores)]


def own_chart(model: Model, positions: list[int], win: list[list[float]], width: int, rows: int) -> list[Line]:
    assert model.game is not None
    viewer = model.game["viewer"]
    return chart_lines([round(100 * chances[viewer]) for chances in win], turn_ages(model.game["steps"], positions), width, rows)


# ---- The screen while SPACE is held: every number --------------------------------------


def detail_sections(model: Model, width: int, now: float) -> list[Section]:
    game, view = model.game, model.view
    assert game is not None and view is not None
    board, side = board_shown(model)
    about = [f"{board} {side.capitalize()}", f"{len(game['players'])} players"]
    if view["next"] == "game_over":
        title, band = end_words(model)
        head = [title.upper(), *band.split(BAND_SEP), *about]
        sections = [(1, chance_table(model, width)), GAP, (2, score_table(model, width)), GAP, (3, prediction_table(model, width))]
    else:
        when = STEP_NAMES.get(view["next"]) or f"turn {view['turn']} of {TURNS_PER_AGE}"
        head = ["", f"Age {ROMAN[view['age']]}, {when}", *about]
        sections = []
        if question(model) is not None and model.search is not None and model.search.actions:
            lead = pick(model.search)
            verb, title, _ = headline(model.catalog, model.search.actions[lead], game)
            head[0] = f"{verb} {title}".upper()
            sure, source = confidence(model.search)
            head[2:2] = [(f"{percent(sure)} sure" if sure < 0.995 else "over 99% sure") + (" (network)" if source == "network" else ""), f"{model.search.worlds} games per move"]
            sections += [(1, move_table(model, model.search, lead, width)), GAP]
        sections += [(2, seat_table(model, width)), GAP, (3, play_table(model, width)), GAP]
        if model.history:
            indices = sorted(model.history)
            chart = own_chart(model, indices, [model.history[i] for i in indices], width, 8)
            sections.append((4, [heading("YOUR WIN CHANCE, TURN BY TURN", "win %", width), *chart]))
    line: Line = [(" " * MARGIN + head[0], "bright")]
    for part in filter(None, head[1:]):
        if length(line) + 4 + len(part) + MARGIN <= width:  # whole parts only
            line.append((("    " if length(line) > MARGIN else "") + part, "secondary"))
    return [(0, [line]), GAP, *sections]


def move_table(model: Model, search: Search, lead: int, width: int) -> list[Line]:
    game = model.game
    assert game is not None
    order, top = ranked_moves(search, lead), network_order(search.actions)[0]
    columns = [Column("move", "<"), Column("how", "<", 1), Column("win", ">"), Column("vs best", ">"), Column("points", ">", 2), Column("instinct", ">", 3), Column("z-score", ">", 5), Column("top rival", ">", 4)]
    rows: list[Line] = []
    for i in order:
        result = search.results[i] if search.results else None
        if search.results and result is None:
            continue
        name, how = row_name(model.catalog, search.actions[i], game)
        style = "bright" if i == lead else "normal"
        chance = search.actions[i]["probability"]
        cells: Line = [(name, style), (how, "secondary")]
        if result is None:
            cells += [("-", style)] * 3
        else:
            loss = 100 * (result["win"] - search.results[lead]["win"])
            cells += [(f"{100 * result['win']:.1f}%", style), ("best", "accent") if i == lead else (signed(loss), "loss" if loss <= -10 else "secondary"), (f"{result['points']:.1f}", style)]
        cells.append(("<1%" if 0.0005 < chance < 0.005 else percent(chance), style))
        if result is None:
            cells += [("-", style)] * 2
        else:
            rival = max((s for s in range(len(game["players"])) if s != game["viewer"]), key=lambda s: result["seats"][s])
            cells += [("--" if i == top else signed(max(-99.0, min(99.0, result["z"]))), style), (f"{game['players'][rival]['name'][:12]} {percent(result['seats'][rival])}", style)]
        rows.append(cells)
    skipped = len(order) - len(rows)
    return [heading("EVERY MOVE SEARCHED", f"{skipped} more not searched" if skipped else "", width), *table_lines(columns, rows, width, marked=0)]


def science_counts(catalog: Catalog, cards: list[int]) -> dict[str, int]:
    """How many of each science symbol a seat's cards show; "any" is a card
    that counts as whichever is best."""
    counts = dict.fromkeys(("gear", "compass", "tablet", "any"), 0)
    for card in cards:
        for effect in catalog.cards[card][3]:
            if effect["kind"] == "science":
                counts[effect["names"][0]] += effect["n"]
            elif effect["kind"] == "science_any":
                counts["any"] += effect["n"]
    return counts


def seat_table(model: Model, width: int) -> list[Line]:
    game, view = model.game, model.view
    assert game is not None and view is not None
    columns = [Column("player", "<"), Column("", "<", 5), Column("win", ">"), Column("coins", ">"), Column("shields", ">"), Column("stages", ">", 1), Column("gears", ">", 2), Column("compasses", ">", 2), Column("tablets", ">", 2), Column("any", ">", 3), Column("points now", ">", 4)]
    count = len(game["players"])
    science = [science_counts(model.catalog, seat["cards"]) for seat in view["seats"]]
    rows: list[Line] = []
    for offset, seat in enumerate(seats_from_viewer(game)):
        info, style = view["seats"][seat], "bright" if offset == 0 else "normal"
        where = "you" if offset == 0 else "left" if offset == 1 else "right" if offset == count - 1 else ""
        cells: Line = [(cut(game["players"][seat]["name"], 14), style), (where, "secondary"), (percent(model.chances[seat]) if model.chances else "-", style)]
        cells += [(str(info["coins"]), style), (str(info["shields"]), style), (f"{info['stages_built']} of {info['stages_total']}", style)]
        cells += [(str(n), "gold" if n else "muted") for n in science[seat].values()]
        rows.append([*cells, (str(info["points"]["total"]), style)])
    if not any(counts["any"] for counts in science):
        columns, rows = columns[:9] + columns[10:], [row[:9] + row[10:] for row in rows]
    return [heading("EVERY PLAYER", "", width), *table_lines(columns, rows, width)]


def play_table(model: Model, width: int) -> list[Line]:
    """The other seats' last plays: the network's own choice there, and the
    chance the people model gave the play. Their hands are the tracker's
    guess, so this is a read on the table, not a verdict."""
    game = model.game
    assert game is not None
    if not model.ratings:
        return []
    bga = "bga" in game
    columns = [Column("player", "<"), Column("played", "<"), Column("the AI wanted", "<"), Column("people play it", ">", 1), Column("people expected", "<", 3), Column("people right", ">", 2)]
    rows: list[Line] = []
    for seat in seats_from_viewer(game)[1:]:
        rating = model.ratings.get(seat)
        if rating is None:
            continue
        people, tally = rating["people"], prediction(model, seat)
        likeliest = people["likeliest"]
        same = rating["place"] == 1
        wanted = "the same" if same else play_name(model.catalog, rating["best"]["kind"], rating["best"]["card"], bga)
        expected = "the same" if people["predicted"] else play_name(model.catalog, likeliest["kind"], likeliest["card"], bga)
        cells: Line = [(cut(game["players"][seat]["name"], 14), "normal"), (cut(play_name(model.catalog, rating["kind"], rating["card"], bga), 20), "bright")]
        cells += [(cut(wanted, 20), "accent" if same else "loss" if rating["rating"] < SLIP else "normal"), (percent(people["probability"]), "normal")]
        rows.append([*cells, (cut(expected, 20), "accent" if people["predicted"] else "normal"), (f"{tally[0]} of {tally[1]}" if tally else "-", "normal")])
    return [heading("THEIR LAST PLAY", "", width), *table_lines(columns, rows, width)]


def chance_table(model: Model, width: int) -> list[Line]:
    """Every seat's chance at every turn, the last turns where not all fit."""
    game, odds = model.game, model.odds
    assert game is not None
    title = heading("EVERYONE'S WIN CHANCE, TURN BY TURN", "win %", width)
    if odds is None or not odds.win:
        return [title, [(" " * MARGIN + "  playing the game out ...", "secondary")]]
    fits = max(1, (width - 2 * MARGIN - 2 - 15) // 4)
    first = max(0, len(odds.win) - fits)
    ages = turn_ages(game["steps"], odds.positions)[first : len(odds.win)]
    marks = [" "] * (4 * len(ages) + 8)
    for k, age in enumerate(ages):
        if k == 0 or ages[k - 1] != age:
            marks[4 * k : 4 * k + 7] = f"Age {ROMAN[age]}".ljust(7)
    lines: list[Line] = [title, [(" " * (MARGIN + 2 + 15 + 1) + "".join(marks).rstrip(), "accent")]]
    for seat in standings(model):
        line: Line = [(" " * MARGIN + "  " + f"{cut(game['players'][seat]['name'], 14):<15}", "bright" if seat == game["viewer"] else "normal")]
        for chances in odds.win[first:]:
            value = round(100 * chances[seat])
            line.append((f"{value:>4}", "bright" if value >= 50 else "normal" if value >= 20 else "secondary" if value >= 5 else "muted"))
        lines.append(line)
    return lines


def score_table(model: Model, width: int) -> list[Line]:
    game, view = model.game, model.view
    assert game is not None and view is not None
    titles = CATEGORY_TITLES | (EDIFICE_TITLE if game.get("edifices") else {})
    columns = [Column("player", "<"), *(Column(title, ">", 1) for title in titles.values()), Column("total", ">")]
    best = {c: max(seat["points"][c] for seat in view["seats"]) for c in titles}
    rows: list[Line] = []
    for seat in standings(model):
        points, style = view["seats"][seat]["points"], "bright" if seat == game["viewer"] else "normal"
        cells: Line = [(cut(game["players"][seat]["name"], 14), style)]
        cells += [(str(points[c]), "gold" if points[c] == best[c] > 0 else "normal") for c in titles]
        rows.append([*cells, (str(points["total"]), "bright")])
    return [heading("WHERE THE POINTS CAME FROM", "best in gold", width), *table_lines(columns, rows, width)]


def prediction_table(model: Model, width: int) -> list[Line]:
    """How often the people model's top guess was the play a seat made."""
    game = model.game
    assert game is not None
    found = [(seat, tally) for seat in seats_from_viewer(game) if (tally := prediction(model, seat)) is not None]
    if not found:
        return []
    columns = [Column("player", "<"), Column("people model guessed right", ">"), Column("average chance it gave", ">", 1)]
    rows: list[Line] = [
        [(cut(game["players"][seat]["name"], 14), "normal"), (f"{right} of {count}", "bright"), (percent(chance), "normal")]
        for seat, (right, count, chance) in sorted(found, key=lambda item: -item[1][0] / item[1][1])
    ]
    return [heading("HOW PREDICTABLE THEY WERE", "", width), *table_lines(columns, rows, width)]


def prediction(model: Model, seat: int) -> tuple[int, int, float] | None:
    """How the people model did on a seat's plays so far: how many it
    predicted (its top guess), of how many, and the mean chance it gave the
    plays made. Turns with a single option count for nothing."""
    plays = [seats[seat] for seats in model.expected.values() if seat in seats and seats[seat]["options"] > 1]
    if not plays:
        return None
    return sum(p["predicted"] for p in plays), len(plays), sum(p["probability"] for p in plays) / len(plays)


def play_name(catalog: Catalog, kind: str, card: int | None, bga: bool) -> str:
    stage = "wonder, joined" if kind in bga_games.JOIN_KINDS.values() else "wonder"
    if card is None:  # face down
        return "wonder stage" if kind in bga_games.STAGE_KINDS else stage if kind in STAGE_PLAYS else "discard"
    name = catalog.card_name(card, bga)
    return name if kind == "build" else f"{stage} with {name}" if kind in STAGE_PLAYS else f"discard {name}"


# ---- The app: threads post events, the screen loop applies them ----------------------------


class App:
    """The screen loop owns the model. Workers (seeking or finding a table,
    following one, each question's stream) run in daemon threads and post
    events to ``inbox``; a stopped worker's late events are told apart by key."""

    def __init__(self, client: Client, catalog: Catalog, review: dict | None, seek: bool = False, still: bool = False, server: OwnServer | None = None):
        self.client = client
        self.server = server
        self.model = Model(catalog, still=still)
        self.inbox: queue.Queue[tuple] = queue.Queue()
        self.stops: dict[str, threading.Event] = {}  # one per running worker role
        self.asked: str | None = None  # the key of the question being streamed
        self.space_at = -math.inf  # when SPACE last came, to tell repeats from presses
        self.behind: set[str] = set()  # tables finished or left here: BGA may list them a little longer
        self.ticket = 0  # counts streams started, so a stopped one's late lines are dropped
        if review is not None:
            self.model.phase = "review"
            self.model.game = review
            self.model.hand = review["hand"]
            self.spawn("follow", lambda stop: self.read_state(review, stop, review["hand"]))
        elif seek:
            self.model.phase, self.model.seek = "seeking", Seek(doing=READY, over=True)
        else:
            self.spawn("find", self.find_loop)

    def run(self, screen) -> None:
        curses.curs_set(0)
        curses.start_color()
        curses.use_default_colors()
        styles = Styles()
        screen.keypad(False)  # sequences come as they are, for ``parse_keys``
        drawn: list[Line] = []
        size = (0, 0)
        typed = ""
        started, checked_at = newest_file(), time.monotonic()
        last = time.monotonic()
        print(KEYS_ON, end="", flush=True)
        while True:
            self.drain()
            codes = self.read_codes(screen)
            events, typed = parse_keys(typed + "".join(chr(code) for code in codes if code < 256))
            if not all(self.key(*event) for event in events):
                return
            tick = time.monotonic()
            ease_model(self.model, tick - last)
            watch_title(self.model, time.time())
            if tick >= checked_at + UPDATE_CHECK_S:
                checked_at, self.model.outdated = tick, newest_file() > started
            last = tick
            if styles.use(screen, board_shown(self.model)) or screen.getmaxyx() != size or curses.KEY_RESIZE in codes:
                size = screen.getmaxyx()
                screen.clear()
                drawn = []
            height, width = size
            lines = render(self.model, width, height, time.time())
            paint(screen, lines, drawn, styles.attributes, width, height)
            drawn = lines

    @staticmethod
    def read_codes(screen) -> list[int]:
        """What was typed: waits up to a tick for the first code, then takes
        the rest of what is there."""
        screen.timeout(int(TICK_S * 1000))
        codes = [screen.getch()]
        screen.timeout(0)
        while codes[-1] != -1 and len(codes) < KEYS_READ_MAX:
            codes.append(screen.getch())
        return [code for code in codes if code != -1]

    def key(self, kind: str, char: str) -> bool:
        """Handle one key event (``parse_keys``); False quits."""
        model = self.model
        if kind == RELEASES:
            model.holds = True
        elif char == " ":
            self.space(kind == "press", time.monotonic())
        if kind != "press":
            return True
        if char in ("q", "\x03"):
            return False
        if char in ENTER and can_seek(model):
            self.start_seeking()
        elif char == "x" and can_leave(model):
            self.leave_joined()
        elif char == "s" and model.phase == "seeking":
            self.stop("find")
            model.seek = Seek(doing="stopped looking", over=True)
        elif char == "s":
            self.stop("ask")  # its end event marks the search stopped
        elif char == "r":
            self.asked = None  # asks again, even the same question
            self.reask()
        elif char == "f" and model.table is not None:
            table = model.table
            self.spawn("show", lambda stop: self.post("note", self.try_show(lambda: show_table(table))))
        elif char.isdigit() and model.phase == "choosing":
            index = int(char) - 1
            if 0 <= index < len(model.tables):
                self.follow(model.tables[index])
        return True

    def space(self, down: bool, now: float) -> None:
        """Show every number while SPACE is held; where the terminal does
        not report releases, each press switches, and a held key's repeats
        count as one press."""
        if self.model.holds:
            self.model.details = down
        elif down:
            if now - self.space_at > SPACE_REPEAT_S:
                self.model.details = not self.model.details
            self.space_at = now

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
        elif kind == "left":
            self.behind.add(event[1])
            self.start_seeking()
        elif kind == "stayed":
            _, joined, error = event
            self.watch_joined(model.me or "", joined, False)
            assert model.seek is not None
            model.seek.doing, model.seek.join_error = "still at the table", f"could not leave: {error}"
        elif kind == "note":
            model.note = event[1]
        elif kind == "synced":
            _, game, hand, choosing, state = event
            model.game, model.hand, model.choosing_side = game, hand, choosing
            model.view = state.get("view")
            model.state_error = state["error"]["message"] if "error" in state else None
            model.synced_at, model.sync_error = now, None
            if model.state_error is None:
                if not choosing:  # until then the boards' sides are placeholders
                    self.rate_plays(game)
        elif kind == "revived":
            model.sync_error, self.asked = None, None
        elif kind == "told":
            _, model.your_turn, model.trouble = event
        elif kind == "chances":
            model.history.setdefault(event[1], event[2])  # a search's own number stands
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
        if seek is None or seek.over:  # stopped: a last read may still come in
            return
        if change.pop("read", False):
            seek.read_at, seek.error, seek.next_at = now, None, None
        for name, value in change.items():
            setattr(seek, name, value)
        if "tables" in change:
            seek.berths = berths(seek.berths, seek.tables)

    def watch_joined(self, me: str, table: LobbyTable, show: bool) -> None:
        """Wait for a table the user sits at to start, showing its page in
        Ardia first if seeking just joined it."""
        self.model.phase, self.model.me = "joined", me
        if self.model.seek is None:
            self.model.seek = Seek()
        self.model.seek.joined = table
        if show:
            self.spawn("show", lambda stop: self.post("note", self.try_show(lambda: show_joined(table.id))))
        self.spawn("follow", lambda stop: self.joined_loop(me, table, stop))

    def apply_stream(self, endpoint: str, key: str, event: dict, now: float) -> None:
        model = self.model
        if endpoint == "search":
            if event["type"] == "start":
                model.search = search_started(key, event, model.search.started if model.search else now)
            elif model.search is not None and event["type"] == "payment":
                search_payment(model.search, event)
            elif model.search is not None:
                search_progress(model.search, event, now)
                model.chances = event["results"][pick(model.search)]["seats"]
                if model.view is not None and model.game is not None and model.view["next"] == "turn":
                    model.history[len(model.game["steps"])] = model.chances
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
        over = model.view is not None and model.view["next"] == "game_over"
        missing = indices[-1:] + [i for i in reversed(indices[:-1]) if i not in model.expected]

        def ask(stop: threading.Event) -> None:
            for step in missing:
                if stop.is_set():
                    return
                try:
                    self.post("rated", turns, step, self.client.post("/api/review", {"game": {**game, "hand": None}, "step": step})["seats"], None)
                except (ServerError, ServerDown, OSError) as error:
                    self.post("rated", turns, step, [], f"could not rate the plays: {error}")
                    return
            if not over:  # the end screen asks for every turn itself
                self.read_chances(game, indices, stop)

        self.spawn("rate", ask)

    def read_chances(self, game: dict, indices: list[int], stop: threading.Event) -> None:
        """Every seat's chance at the start of each turn no search told, for the
        chart: the network's play-outs, as at the end of the game."""
        after = next((i for i in [*indices, len(game["steps"])] if i not in self.model.history), None)
        if after is None:
            return
        positions: list[int] = []
        try:
            for event in self.client.stream("/api/odds", {"game": {**game, "hand": None}, "after": after}, stop):
                if event["type"] == "start":
                    positions = event["positions"]
                else:
                    self.post("chances", positions[event["index"]], event["win"])
        except (ServerError, ServerDown, OSError, ValueError) as error:
            self.post("rated", len(indices), 0, [], f"could not play out the last turns: {error}")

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
        model.chances, model.ratings, model.rated_turns, model.expected, model.history = None, {}, -1, {}, {}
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
        """Look for a table, from a clean slate: the last game goes."""
        if self.model.table is not None:
            self.behind.add(self.model.table.id)
        self.stop_all()
        self.asked = None
        self.ticket += 1  # the last game's streams no longer count
        self.model = Model(self.model.catalog, phase="seeking", me=self.model.me, seek=Seek(), holds=self.model.holds, still=self.model.still, outdated=self.model.outdated)
        self.spawn("find", self.seek_loop)

    def leave_joined(self) -> None:
        """Give up the seat waited at, then look for another table."""
        seek = self.model.seek
        assert seek is not None and seek.joined is not None
        joined, seek.joined = seek.joined, None
        seek.doing, seek.detail, seek.join_error = "leaving the table ...", None, None
        self.stop("follow")
        self.spawn("find", lambda stop: self.leave(joined))

    def leave(self, joined: LobbyTable) -> None:
        """Leave ``joined`` unless it has started meanwhile: then follow it."""
        try:
            lobby = read_lobby(want_open=False)
            row = next((table for table in lobby.mine if table.id == joined.id), None)
            if row is not None and row.status in PLAYING_STATUSES:
                self.post("found", lobby.me, [row.playing()])
                return
            if row is not None:
                leave_table(joined.id)
        except bga_table.TableError as error:
            self.post("stayed", joined, str(error))
            return
        self.post("left", joined.id)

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
        state, tables = seat_state([table for table in lobby.mine if table.id not in self.behind])
        if state == "playing":
            self.post("found", lobby.me, [table.playing() for table in tables])
            return True
        if state == "waiting":
            self.post("seek", {"read": True, "doing": f"you sit at a {tables[0].seats}-player table", "seated": (tables[0].filled, tables[0].seats)})
            self.post("joined", lobby.me, tables[0], False)
            return True
        if state == "blocked":
            self.post("seek", {"read": True, "doing": "you sit at a real-time table of another game: not joining one", "detail": None})
            return False
        realtime = [table for table in lobby.open if not table.turn_based]
        playable = [table for table in realtime if rejection(table) is None]
        self.post("seek", {"tables": [(table.id, table.seats, table in playable) for table in realtime]})
        table = choose(realtime, refused | self.behind)
        detail = f"{len(realtime)} real-time table{'s' * (len(realtime) != 1)} open, {len(playable)} you can join"
        if table is None:
            self.post("seek", {"read": True, "doing": "no table to join yet", "detail": detail})
            return False
        self.post("seek", {"read": True, "doing": f"joining a {table.seats}-player table ({table.filled} of {table.seats} seated) ...", "detail": detail, "join_error": None})
        if stop.is_set():
            return True
        try:
            join_table(table.id)
        except bga_table.TableError as error:
            refused.add(table.id)
            self.post("seek", {"doing": "no table to join yet", "join_error": f"could not join a {table.seats}-player table: {error}"})
            return False
        # Labelled at once, before anything reads the table (see bga_own).
        bga_own.add(lobby.me, table.id)
        self.post("seek", {"doing": f"joined a {table.seats}-player table", "detail": None, "seated": (table.filled + 1, table.seats)})
        self.post("joined", lobby.me, table, True)
        return True

    def joined_loop(self, me: str, joined: LobbyTable, stop: threading.Event) -> None:
        """Wait for the joined table to start, reading the user's own tables;
        then follow it. A table that disappears was cancelled or left."""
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
                self.post("seek", {"read": True, "doing": f"{row.filled} of {row.seats} at the table", "seated": (row.filled, row.seats)})
            stop.wait(SYNC_S)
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
                game = {**reply["game"], "bga": reply["bga"], "leaderHand": reply["leaderHand"]}
                self.post("told", bool(reply.get("yourTurn")), reply.get("trouble"))
                if self.read_state(game, stop, reply["hand"], reply["choosingSide"]):
                    return
            except ServerError as error:
                self.post("sync_error", f"could not read the table: {error}")
            except ServerDown:
                self.post("sync_error", "the tracker server stopped answering: starting it again ...")
                self.revive()
            except Exception as error:  # noqa: BLE001 - a dead reader would freeze the screen without a word
                self.post("sync_error", f"reading the table failed, trying again: {error!r}")
            stop.wait(max(0.0, interval - (time.monotonic() - started)))

    def revive(self) -> None:
        """Start the server again and ask anew what it was asked."""
        if self.server is None:
            return
        try:
            self.server.ensure()
        except ServerDown as error:
            self.post("sync_error", f"the tracker server does not start: {error}")
            return
        self.post("revived")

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


# ---- The terminal: keys that can be held, and colours -----------------------------------
#
# Terminals with the kitty keyboard protocol (Ghostty, kitty, WezTerm ...) also
# report when a key is let go. Elsewhere SPACE switches the numbers on and off.

KEYS_ON = "\x1b[>3u\x1b[?u"  # tell keys apart, report releases; then ask whether it took
KEYS_OFF = "\x1b[<u"
KEY_SEQUENCE = re.compile(r"\x1b\[([?<>]?)([0-9:;]*)([A-Za-z~])")
KEY_SEQUENCE_START = re.compile(r"\x1b(\[[?<>]?[0-9:;]*)?$")
KEYS_READ_MAX = 256  # codes read in one go: a paste must not hold up the screen
ENTER = ("\r", "\n")
SPACE_REPEAT_S = 0.7  # a held key repeats faster than this where releases go unreported
RELEASES = "releases"  # the event that says this terminal reports releases


def parse_keys(typed: str) -> tuple[list[tuple[str, str]], str]:
    """The ("press" | "release", character) events in what the terminal
    sent, with (``RELEASES``, "") for its answer to ``KEYS_ON``, and the
    start of a sequence whose end has not come yet. Ctrl+C is "\\x03"."""
    events: list[tuple[str, str]] = []
    at = 0
    while at < len(typed):
        if typed[at] != "\x1b":
            events.append(("press", typed[at]))
            at += 1
            continue
        found = KEY_SEQUENCE.match(typed, at)
        if found is None:
            if KEY_SEQUENCE_START.match(typed, at):
                return events, typed[at:]
            at += 1  # a lone escape: no key of ours
            continue
        at = found.end()
        private, fields, final = found.groups()
        if final != "u":
            continue
        if private == "?":
            if fields.isdigit() and int(fields) & 2:
                events.append((RELEASES, ""))
            continue
        code, _, rest = fields.partition(";")
        modifiers, _, kind = rest.partition(";")[0].partition(":")
        code = code.partition(":")[0]
        if not code or int(code) > 0x10FFFF:
            continue
        held = int(modifiers) - 1 if modifiers else 0
        char = "\x03" if held & 4 and code == "99" else chr(int(code))
        events.append(("release" if kind == "3" else "press", char))
    return events, ""


COLOUR_FIRST = 64  # colour numbers from here on are ours while the tracker runs
BASIC = {"accent": 2, "rival": 6, "loss": 1, "gold": 3, "band": 2}  # the usual eight colours


class Styles:
    """Curses attributes per style name, in one board's colours. A terminal
    whose colours cannot be set gets the usual eight, and the scene in
    shades of its own."""

    def __init__(self):
        self.board: tuple[str, str] | None = None
        self.attributes: dict[str, int] = {}
        self.own = curses.has_colors() and curses.can_change_color() and curses.COLORS >= 256 and curses.COLOR_PAIRS >= 256

    def use(self, screen, board: tuple[str, str]) -> bool:
        """Switch to ``board``'s colours; True if that changed them."""
        if board == self.board:
            return False
        self.board = board
        colours = wonder_scenes.palette(*board)
        if self.own:
            numbers = {}
            for number, (key, colour) in enumerate(colours.items(), COLOUR_FIRST):
                red, green, blue = (round(int(colour[i : i + 2], 16) * 1000 / 255) for i in (1, 3, 5))
                curses.init_color(number, red, green, blue)
                curses.init_pair(number, number, COLOUR_FIRST + list(colours).index("background"))
                numbers[key] = curses.color_pair(number)
            band = COLOUR_FIRST + len(colours)
            order = list(colours)
            curses.init_pair(band, COLOUR_FIRST + order.index("background"), COLOUR_FIRST + order.index("accent"))
            self.attributes = {**numbers, "band": curses.color_pair(band), "": numbers["normal"]}
            screen.bkgd(" ", numbers["normal"])
        else:
            self.attributes = self.basic(colours)
        return True

    @staticmethod
    def basic(colours: dict[str, str]) -> dict[str, int]:
        """Eight colours and dim or bold: ramps end in 0 (dark) to 5 (light)."""
        shades = {"0": curses.A_DIM, "1": curses.A_DIM, "4": curses.A_BOLD, "5": curses.A_BOLD}
        attributes = {key: shades.get(key[-1], curses.A_NORMAL) for key in colours}
        attributes.update({"": curses.A_NORMAL, "bright": curses.A_BOLD, "secondary": curses.A_DIM, "muted": curses.A_DIM, "faint": curses.A_DIM})
        if curses.has_colors():
            for number, (key, colour) in enumerate(BASIC.items(), 1):
                curses.init_pair(number, curses.COLOR_BLACK if key == "band" else colour, colour if key == "band" else -1)
                attributes[key] = curses.color_pair(number)
        else:
            attributes["band"] = curses.A_REVERSE
        return attributes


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
