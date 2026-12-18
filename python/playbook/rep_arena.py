"""Arena runs as facts. usage: rep_arena.py

Reads DATA/arena-results.txt: one line per arena_one.py run, exactly as it prints them, so a new run is added with
`arena_one.py CAND FIELD N DEALS >> DATA/arena-results.txt`. A bot candidate is written without its "bot:" prefix.
Saves arena.{cand} vs {field} {deals}.wins / .points / .se per player count (wins is the candidate's share of firsts,
se the standard error of that share). Two runs with the same key are a programmer error: rerun, don't append twice.
"""
import re

from facts import Facts
from paths import DATA

LINE = re.compile(r"^(\S+) vs (\S+) (\d)p (\d+) deals: win ([\d.]+)% \(rel [\d.]+, ±([\d.]+)\), points ([\d.]+), mean rank [\d.]+$")


def main():
    facts = Facts("arena")
    for raw in (DATA / "arena-results.txt").read_text().splitlines():
        if not raw.strip():
            continue
        match = LINE.match(raw)
        assert match, f"unreadable arena line: {raw!r}"
        cand, field, n, deals, win, rel_se, points = match.groups()
        n = int(n)
        key = f"{cand.removeprefix('bot:')} vs {field} {deals}"
        facts.add(f"{key}.wins", float(win) / 100, n)
        facts.add(f"{key}.se", float(rel_se) / n, n)
        facts.add(f"{key}.points", float(points), n)
    facts.save()


if __name__ == "__main__":
    main()
