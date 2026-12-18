"""The user's own Board Game Arena tables, kept out of every dataset built
from BGA.

The user plays BGA with the table tracker's advice, so their moves there are
partly the AI's: a people model fitted on them would learn the AI back, and
a test on them would flatter it. ``bga_table.follow`` records the user's
player id and each table it follows in ``OWN_PATH``; every reader of
``bga_watch``'s table records skips a table whose id is listed or at which a
listed player sits, so games the app never followed stay out too.

The file is local and gitignored (``/data/bga-*/``) because it holds BGA ids.
It is ``{"players": [id, ...], "tables": [id, ...]}``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

OWN_PATH = Path(__file__).resolve().parents[2] / "data" / "bga-own" / "own.json"


@dataclass(frozen=True)
class Own:
    players: frozenset[str]
    tables: frozenset[str]

    def holds(self, record: dict) -> bool:
        """Whether a ``bga_watch`` table record is one of the user's tables."""
        table = record["table"]
        if str(table["id"]) in self.tables:
            return True
        return any(str(player["id"]) in self.players for player in table["players"])


def load(path: Path = OWN_PATH) -> Own:
    """The recorded ids; none before the app first follows a table."""
    if not path.exists():
        return Own(frozenset(), frozenset())
    data = json.loads(path.read_text())
    return Own(frozenset(map(str, data["players"])), frozenset(map(str, data["tables"])))


def add(player: str, table: str, path: Path = OWN_PATH) -> None:
    """Record the user's player id and a table they play at; writes only when
    either is new, so a sync every few seconds leaves the file alone."""
    assert player.isdigit(), "a BGA player id is digits"
    assert table.isdigit(), "a BGA table id is digits"
    own = load(path)
    if player in own.players and table in own.tables:
        return
    data = {"players": sorted(own.players | {player}), "tables": sorted(own.tables | {table})}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(temporary, path)  # a reader never sees half a file
