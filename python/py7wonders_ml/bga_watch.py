"""Watch live 7 Wonders tables on Board Game Arena and save their move logs.

A logged-in spectator can read a live table's notification history: every
built card by name, wonder stages and discards (card hidden, as at a real
table), trades with their cost, chains, wars and score breakdowns. This
watcher tracks every live table, expansions included, and labels each one
with its expansions so games can be filtered later.

Finding tables. BGA's table list returns at most 1000 tables, so older
turn-based ones fall outside it. Each cycle the watcher also looks up a few
players from tracked tables (each at most once a day) and adds their
unlisted 7 Wonders tables.

Fetching. A listed table is fetched again when its progression moves. A
table off the list has usually just ended: it gets one fetch at once, which
picks up the final turn and scoring. If the game has not ended it is
re-fetched on a timer, since turn-based games run for weeks off the list. A
table closes when its game ends, when a real-time one stays unfinished after
REALTIME_MISSING_MAX tries, or when a turn-based one shows no new move for
STALE_S.

It drives the user's logged-in browser through `ardia browse script`, so the
requests carry their session. Keep the pace gentle: per cycle one list
request, at most `--lookups` player lookups and `--fetches` history
requests, each `--gap-ms` apart.

    uv run python -m py7wonders_ml.bga_watch --hours 12
    uv run python -m py7wonders_ml.bga_watch --hours 120 --base-games 10000

Each table is one gzipped JSON file, `data/bga-live/tables/<id>.json.gz`
(gitignored), rewritten atomically after every fetch, so stopping the
watcher loses nothing. Gzip shrinks a record about 13 times (200 KB to
16 KB); the plain files filled the disk. Readers list and load records with
`record_paths` and `read_record`. `labels` on a record holds the expansions; `table.options` the raw
BGA option values. `seating`, read once from the running game's page, holds
BGA's `playerorder` and each player's `no` and `wonder`; tables first seen
after they ended have none.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

GAME_ID = "1131"
RECORD_SUFFIX = ".json.gz"
LIST_URL = f"https://boardgamearena.com/gametables?game={GAME_ID}&all"
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "bga-live"

# Table option ids and values, from /lobby/lobby/getGameOptionLabels.html and
# /gamelist/gamelist/gameDetails.html for game 1131.
OPTION_WONDER_SIDE = "100"  # "1" random, "2" chosen by players
OPTION_EDIFICE = "102"  # "2" = Edifice expansion
OPTION_ADDITIONAL_WONDERS = "103"  # "2" = wonders the base game lacks
OPTION_FORCE_NEW_WONDERS = "104"  # "2" = only the additional wonders
OPTION_LEADERS = "105"  # "2" = Leaders expansion
OPTION_LEADERS_DECK = "106"  # "2" = standard and expert leaders

GAME_END_STATE = 99  # BGA's framework state for a finished game.
# BGA fails for a few minutes around the turn of some hours (HTML in place
# of JSON, timeouts), and the network drops for half an hour when the Mac
# sleeps. Failed cycles back off, FAILURE_BACKOFF_S doubled per failure up to
# FAILURE_BACKOFF_S_MAX, and keep retrying until the deadline: an unattended
# run that gave up overnight lost more than any retry costs. A logged-out tab
# (the session can lapse while the Mac sleeps) fails the listing the same way,
# before any fetch, so the run waits for the user to log in again instead of
# counting every tracked table as missing.
FAILURE_BACKOFF_S = 60
FAILURE_BACKOFF_S_MAX = 16 * 60
# A fixed session name, so the watcher's tab is the same whoever starts it
# (launchd, a shell) and can be inspected with `ardia browse --session`.
ARDIA_SESSION = "bga-watch"
# A cycle takes a minute or two. One that runs far longer is wedged somewhere
# no timeout of ours catches (seen once after Ardia dropped its connection),
# so SIGALRM aborts it as an ardia failure and the tab is reopened.
CYCLE_S_MAX = 15 * 60
LOGGED_OUT_MARKER = "logged"
REALTIME_RETRY_S = 3600
REALTIME_MISSING_MAX = 3
TURN_BASED_RETRY_S = 3 * 3600
STALE_S = 7 * 24 * 3600
PLAYER_LOOKUP_EVERY_S = 24 * 3600
# The game page holds the seating (`playerorder`) and each seat's board,
# which the history alone leaves open for some tables (see bga_games).
SEATING_TRIES_MAX = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--hours", type=float, default=12.0, help="stop after this long"
    )
    parser.add_argument(
        "--games",
        type=int,
        default=None,
        help="stop once this many complete games are saved, counting earlier runs",
    )
    parser.add_argument(
        "--base-games",
        type=int,
        default=None,
        help="stop once this many complete base games (no expansions) are saved, counting earlier runs",
    )
    parser.add_argument(
        "--interval", type=float, default=60.0, help="seconds between cycles"
    )
    parser.add_argument(
        "--fetches", type=int, default=30, help="history requests per cycle, at most"
    )
    parser.add_argument(
        "--lookups", type=int, default=5, help="player lookups per cycle, at most"
    )
    parser.add_argument(
        "--gap-ms", type=int, default=1000, help="pause between requests"
    )
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    assert args.fetches > 0, "--fetches must be positive"
    assert args.lookups >= 0, "--lookups must not be negative"
    assert args.gap_ms >= 500, "--gap-ms below 500 is not gentle"
    assert args.games is None or args.games > 0, "--games must be positive"
    assert args.base_games is None or args.base_games > 0, (
        "--base-games must be positive"
    )

    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    # `launchctl remove` and `kill` send SIGTERM; exiting through SystemExit
    # lets the finally below close the watcher's tab in the user's browser.
    signal.signal(
        signal.SIGTERM, lambda _signal, _frame: sys.exit("stopped by SIGTERM")
    )
    signal.signal(signal.SIGALRM, raise_cycle_stalled)
    ardia(["open", LIST_URL])
    try:
        watch(args)
    finally:
        try:
            ardia(["close"])
        except ArdiaError as error:
            log(f"closing the tab failed: {error}")


def watch(args: argparse.Namespace) -> None:
    # Wall-clock time: the monotonic clock stops while the Mac sleeps, which
    # pushed a 12-hour run's end back by the length of the sleep.
    deadline = time.time() + args.hours * 3600
    # Loaded once: closed records never change, and reading every file each
    # cycle grew with the archive (618 MB after 3,000 tables).
    tracked, complete = load_tables(args.out)
    log(
        f"loaded {len(tracked)} open tables, {complete['games']} complete games, "
        f"{complete['base_games']} of them base games"
    )
    failures = 0
    while time.time() < deadline:
        if args.games is not None and complete["games"] >= args.games:
            log(f"reached {complete['games']} complete games")
            return
        if args.base_games is not None and complete["base_games"] >= args.base_games:
            log(f"reached {complete['base_games']} complete base games")
            return
        started = time.monotonic()
        try:
            signal.alarm(CYCLE_S_MAX)
            if failures > 0:
                # A timed-out script may still be running in the tab, and the
                # tab itself can wedge so that even a reload does not help.
                # Closing the session and opening a new tab drops both. Done
                # before the retry, not right after the failure, so a reopen
                # that fails while the network is down is simply tried again.
                ardia(["close"])
                ardia(["open", LIST_URL])
            complete += cycle(args, tracked)
            failures = 0
        except ArdiaError as error:
            failures += 1
            log(f"ardia failed ({failures} in a row): {error}")
        signal.alarm(0)
        wait_s = args.interval
        if failures > 0:
            wait_s = min(FAILURE_BACKOFF_S * 2**failures, FAILURE_BACKOFF_S_MAX)
        time.sleep(max(0.0, wait_s - (time.monotonic() - started)))
    log("deadline reached")


def cycle(args: argparse.Namespace, tracked: dict[str, dict]) -> collections.Counter:
    """Run one cycle, keep `tracked` to the open tables, return games ended."""
    now = time.time()
    live = {row["id"]: row for row in list_tables()}
    found = discover_tables(args, live, tracked, now)
    for row in found:
        # Saved now: their players are not looked up again for a day.
        tracked[row["id"]] = new_record(row)
        save_record(args.out, tracked[row["id"]])

    due = due_tables(live, tracked, now)[: args.fetches]
    plan = [
        [
            table_id,
            tracked_row(table_id, live, tracked)["gameserver"],
            tracked[table_id]["next_from"] if table_id in tracked else 0,
            wants_seating(tracked.get(table_id), live.get(table_id)),
        ]
        for table_id in due
    ]
    results = fetch_histories(plan, args.gap_ms) if plan else {}

    ended = collections.Counter()
    for table_id in due:
        record = tracked.get(table_id) or new_record(live[table_id])
        update_record(record, results[table_id], live.get(table_id), now)
        save_record(args.out, record)
        ended += completed(record)
        if record["closed"]:
            tracked.pop(table_id, None)
        else:
            tracked[table_id] = record
    log(
        f"listed {len(live)}, tracked {len(tracked)}, found {len(found)}, fetched {len(due)}, ended {ended['games']}"
    )
    return ended


def due_tables(
    live: dict[str, dict], tracked: dict[str, dict], now: float
) -> list[str]:
    """Tables to fetch this cycle, most urgent first.

    Order: tables that just left the list (their final turn is waiting), then
    listed real-time tables that moved, listed turn-based tables that moved,
    and tables off the list whose retry timer ran out, oldest fetch first.
    """
    just_left, moved_realtime, moved_turn_based, retry = [], [], [], []
    for table_id, record in tracked.items():
        if table_id in live:
            if record["progression_fetched"] == live[table_id]["progression"]:
                continue
            (
                moved_turn_based if live[table_id]["turn_based"] else moved_realtime
            ).append(table_id)
        elif record["missing"] == 0:
            just_left.append(table_id)
        else:
            retry_s = (
                TURN_BASED_RETRY_S
                if record["table"]["turn_based"]
                else REALTIME_RETRY_S
            )
            if now - record["fetched_at"] > retry_s:
                retry.append(table_id)
    new = [table_id for table_id in live if table_id not in tracked]
    new.sort(key=lambda table_id: live[table_id]["turn_based"])
    retry.sort(key=lambda table_id: tracked[table_id]["fetched_at"])
    return just_left + moved_realtime + new + moved_turn_based + retry


def wants_seating(record: dict | None, row: dict | None) -> bool:
    """Whether to read the game page for the seating: once per table, while
    it is listed (a game page exists only while the game runs), at most
    SEATING_TRIES_MAX times."""
    if row is None:
        return False
    if record is None:
        return True
    return "seating" not in record and record.get("seating_tries", 0) < SEATING_TRIES_MAX


def update_record(record: dict, result: dict, row: dict | None, now: float) -> None:
    if "seating" in result:
        record["seating"] = result["seating"]
    elif "seating_error" in result:
        record["seating_tries"] = record.get("seating_tries", 0) + 1
        record["errors"].append("seating: " + result["seating_error"][:300])
    if result.get("error"):
        if LOGGED_OUT_MARKER in result["error"]:
            sys.exit(f"stopping: BGA says {result['error']}")
        record["errors"].append(result["error"][:300])
    elif merge_packets(record, result["packets"]):
        record["moved_at"] = now
    record["complete"] = has_game_end(record["packets"])
    if row is not None:
        record["table"] = row
        record["labels"] = labels(row["options"])
        record["progression_fetched"] = row["progression"]
        record["missing"] = 0
    else:
        record["missing"] += 1
    record["fetched_at"] = now
    record["closed"] = record["complete"] or gave_up(record, now)


def gave_up(record: dict, now: float) -> bool:
    if record["missing"] == 0:
        return False
    if record["table"]["turn_based"]:
        return now - record["moved_at"] > STALE_S
    return record["missing"] >= REALTIME_MISSING_MAX


def discover_tables(
    args: argparse.Namespace, live: dict, tracked: dict, now: float
) -> list[dict]:
    """Look up players from tracked turn-based tables; return their unknown 7 Wonders tables."""
    if args.lookups == 0:
        return []
    looked_up_path = args.out / "players_looked_up.json"
    looked_up = (
        json.loads(looked_up_path.read_text()) if looked_up_path.exists() else {}
    )
    candidates = []
    for record in list(tracked.values()) + [{"table": row} for row in live.values()]:
        if not record["table"]["turn_based"]:
            continue
        for player in record["table"]["players"]:
            if now - looked_up.get(player["id"], 0) > PLAYER_LOOKUP_EVERY_S:
                candidates.append(player["id"])
    players = list(dict.fromkeys(candidates))[: args.lookups]
    if not players:
        return []
    rows = run_script(
        PLAYER_JS % json.dumps([players, args.gap_ms, GAME_ID]),
        timeout_s=60 + len(players) * 10,
    )
    for player_id in players:
        looked_up[player_id] = now
    write_atomic(looked_up_path, looked_up)
    unknown = {
        row["id"]: row
        for row in rows
        if row["id"] not in tracked and row["id"] not in live
    }
    return list(unknown.values())


def tracked_row(table_id: str, live: dict, tracked: dict) -> dict:
    return live[table_id] if table_id in live else tracked[table_id]["table"]


def labels(options: dict[str, str]) -> dict:
    """Name the expansions and variants a table plays with."""
    expansions = []
    if options.get(OPTION_EDIFICE) == "2":
        expansions.append("edifice")
    if options.get(OPTION_LEADERS) == "2":
        expansions.append(
            "leaders-expert" if options.get(OPTION_LEADERS_DECK) == "2" else "leaders"
        )
    if options.get(OPTION_ADDITIONAL_WONDERS) == "2":
        expansions.append("additional-wonders")
    if options.get(OPTION_FORCE_NEW_WONDERS) == "2":
        expansions.append("force-new-wonders")
    return {
        "base_game": not expansions,
        "expansions": expansions,
        "wonder_side": "chosen" if options.get(OPTION_WONDER_SIDE) == "2" else "random",
    }


def new_record(row: dict) -> dict:
    return {
        "table": row,
        "labels": labels(row["options"]),
        "first_seen": time.time(),
        "fetched_at": 0,
        "moved_at": time.time(),
        "progression_fetched": None,
        "next_from": 0,
        "packets": [],
        "errors": [],
        "missing": 0,
        "closed": False,
        "complete": False,
    }


def merge_packets(record: dict, packets: list[dict]) -> bool:
    """Append packets not seen yet; return whether any were new.

    `from` may return the last known packet again, so packets are matched by id.
    """
    seen = {int(packet["packet_id"]) for packet in record["packets"]}
    fresh = [packet for packet in packets if int(packet["packet_id"]) not in seen]
    record["packets"].extend(fresh)
    if record["packets"]:
        record["next_from"] = max(
            int(packet["packet_id"]) for packet in record["packets"]
        )
    return bool(fresh)


def has_game_end(packets: list[dict]) -> bool:
    for packet in packets:
        for note in packet.get("data", []):
            if note.get("type") != "gameStateChange":
                continue
            if int((note.get("args") or {}).get("id", -1)) == GAME_END_STATE:
                return True
    return False


def load_tables(out: Path) -> tuple[dict[str, dict], collections.Counter]:
    """Return the open records by table id and the counts of complete games."""
    records = {}
    complete = collections.Counter()
    for path in record_paths(out / "tables"):
        record = read_record(path)
        # Records written before labels and staleness tracking existed.
        record.setdefault("labels", labels(record["table"]["options"]))
        complete += completed(record)
        if record["closed"]:
            continue
        record.setdefault("missing", 0)
        record.setdefault("moved_at", record["fetched_at"])
        records[record["table"]["id"]] = record
    return records, complete


def completed(record: dict) -> collections.Counter:
    """Count a record toward the complete games and the complete base games."""
    complete = bool(record["complete"])
    return collections.Counter(
        games=complete, base_games=complete and record["labels"]["base_game"]
    )


def record_paths(folder: Path) -> list[Path]:
    """Every table record under `folder` (a `tables/` folder), sorted."""
    return sorted(folder.glob(f"*{RECORD_SUFFIX}"))


def read_record(path: Path) -> dict:
    """Load one table record. A damaged file raises OSError (BadGzipFile),
    EOFError or ValueError (JSONDecodeError)."""
    return json.loads(gzip.decompress(path.read_bytes()))


def save_record(out: Path, record: dict) -> None:
    path = out / "tables" / f"{record['table']['id']}{RECORD_SUFFIX}"
    temporary = path.with_name(path.name + ".tmp")
    # Level 6: nearly level 9's size at a fraction of its time.
    temporary.write_bytes(gzip.compress(json.dumps(record).encode(), compresslevel=6))
    os.replace(temporary, path)


def write_atomic(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value))
    os.replace(temporary, path)


# Shared by the game list and the player lookup, so both rows have one shape.
TABLE_ROW_JS = """
const tableRow = (t) => ({
  id: t.id, gameserver: t.gameserver, status: t.status, turn_based: t.status === 'asyncplay',
  progression: +t.progression, options: t.options || {}, unranked: t.unranked === '1',
  gamestart: t.gamestart,
  players: Object.values(t.players).map((p) => ({
    id: p.id, name: p.fullname, elo: p.rank, games: p.played, order: p.table_order, ai: p.is_ai === '1'})),
});
const listTables = async (params) => {
  const response = await fetch('/tablemanager/tablemanager/tableinfos.html', {
    method: 'POST',
    headers: {'Content-Type': 'application/x-www-form-urlencoded', 'X-Request-Token': window.bgaConfig.requestToken},
    body: new URLSearchParams({turninfo: 'false', matchmakingtables: 'false', ...params}),
    signal: AbortSignal.timeout(20000),
  });
  const body = await response.json();
  if (String(body.status) !== '1') throw new Error('table list: ' + JSON.stringify(body).slice(0, 300));
  return Object.values(body.data.tables);
};
"""

LIST_JS = (
    "return await page.evaluate(async (gameId) => {"
    + TABLE_ROW_JS
    # A visitor gets a negative id, a short public list and failed histories.
    + "  if (!(Number(window.current_player_id) > 0)) throw new Error('logged out of BGA');\n"
    + "  return (await listTables({game: gameId, status: 'playall'})).map(tableRow);\n}, %s);\n"
)

# The loops below run in the script's sandbox, one short page.evaluate per
# request: a single evaluate is cut off after 60 s whatever --timeout says
# (so each request also gets a 20 s abort),
# and sleep() there is not throttled the way timers in a background tab are.
PLAYER_JS = (
    "const [players, gapMs, gameId] = %s;\n"
    "const rows = [];\n"
    "for (const player of players) {\n"
    "  rows.push(...await page.evaluate(async ([player, gameId]) => {"
    + TABLE_ROW_JS
    + """
    const tables = await listTables({playerfilter: player});
    return tables.filter((t) => t.game_id === gameId && /play$/.test(t.status)).map(tableRow);
  }, [player, gameId]));
  await sleep(gapMs);
}
return rows;
"""
)

FETCH_JS = """
const [plan, gapMs] = %s;
const results = {};
// The game page (about 2 MB) is cut down to its seating in the page, so
// only that comes back. Only a running game has one: BGA serves no game
// page once the table has ended.
const readSeating = (url) => page.evaluate(async (url) => {
  try {
    const response = await fetch(url, {signal: AbortSignal.timeout(20000)});
    if (!response.ok) return {error: `BGA answered ${response.status}`};
    const text = await response.text();
    const setup = text.indexOf('gameui.completesetup(');
    if (setup < 0) return {error: 'no game page'};
    const start = text.indexOf('{', setup);
    let depth = 0, inString = false, escaped = false;
    for (let i = start; i < text.length; i++) {
      const ch = text[i];
      if (inString) { if (escaped) escaped = false; else if (ch === '\\\\') escaped = true; else if (ch === '"') inString = false; continue; }
      if (ch === '"') inString = true;
      else if (ch === '{') depth++;
      else if (ch === '}' && --depth === 0) {
        const data = JSON.parse(text.slice(start, i + 1));
        const players = Object.fromEntries(Object.entries(data.players).map(([id, p]) => [id, {no: p.no, wonder: p.wonder}]));
        return {seating: {playerorder: (data.playerorder || []).map(String), players}};
      }
    }
    return {error: 'could not read the game page'};
  } catch (error) {
    return {error: String(error).slice(0, 300)};
  }
}, url);
for (const [tableId, gameserver, from, wantSeating] of plan) {
  const url = `/${gameserver}/sevenwonders/sevenwonders/notificationHistory.html?table=${tableId}&from=${from}&privateinc=1&history=1`;
  results[tableId] = await page.evaluate(async (url) => {
    try {
      const response = await fetch(url, {
        headers: {'X-Request-Token': window.bgaConfig.requestToken},
        signal: AbortSignal.timeout(20000),
      });
      const body = await response.json();
      return String(body.status) === '1'
        ? {packets: body.data.data}
        : {error: String(body.error || JSON.stringify(body)).slice(0, 300)};
    } catch (error) {
      return {error: String(error).slice(0, 300)};
    }
  }, url);
  await sleep(gapMs);
  if (wantSeating) {
    const seating = await readSeating(`/${gameserver}/sevenwonders?table=${tableId}`);
    if (seating.error) results[tableId].seating_error = seating.error;
    else results[tableId].seating = seating.seating;
    await sleep(gapMs);
  }
}
return results;
"""


def list_tables() -> list[dict]:
    return run_script(LIST_JS % json.dumps(GAME_ID), timeout_s=60)


def fetch_histories(plan: list[list], gap_ms: int) -> dict[str, dict]:
    timeout_s = 60 + len(plan) * (gap_ms / 1000 + 5)
    timeout_s += sum(want_seating for *_, want_seating in plan) * (gap_ms / 1000 + 10)
    results = run_script(FETCH_JS % json.dumps([plan, gap_ms]), timeout_s=timeout_s)
    missing = [table_id for table_id, *_ in plan if table_id not in results]
    assert not missing, f"history results missing for {missing}"
    return results


class ArdiaError(RuntimeError):
    pass


def raise_cycle_stalled(_signal, _frame) -> None:
    raise ArdiaError(f"cycle ran past {CYCLE_S_MAX} s")


def run_script(source: str, timeout_s: float, session: str = ARDIA_SESSION):
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "script.js"
        output = Path(directory) / "out.json"
        script.write_text(source)
        ardia(
            [
                "script",
                str(script),
                "--timeout",
                f"{int(timeout_s)}s",
                "--out",
                str(output),
            ],
            timeout_s + 30,
            session,
        )
        if not output.exists():
            raise ArdiaError("script wrote no output")
        return json.loads(output.read_text())


def ardia(
    arguments: list[str], timeout_s: float = 60, session: str = ARDIA_SESSION
) -> None:
    try:
        completed = subprocess.run(
            ["ardia", "browse", "--session", session, *arguments],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise ArdiaError(f"timed out: {arguments[0]}") from error
    if completed.returncode != 0:
        raise ArdiaError((completed.stdout + completed.stderr).strip()[-500:])


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


if __name__ == "__main__":
    main()
