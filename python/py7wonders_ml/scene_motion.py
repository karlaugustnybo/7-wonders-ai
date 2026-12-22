"""Slow motion for the terminal tracker's scenes, and the lighthouse of its
waiting screen.

``frame(board, seconds)`` is a scene of ``wonder_scenes`` a moment later: stars
twinkle, water drifts, flames flicker, a sun breathes. Only a cell's shade
moves, seldom its character, and usually under one cell in fifty per frame, so
it stays at the edge of attention. ``lighthouse`` draws Alexandria by night
with a beam that turns while a table is looked for. Everything follows from
the time given, so a frame can be drawn again.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, floor, hypot, sin, tau
from random import Random

from .wonder_scenes import HEIGHT, WIDTH, Cell, scene

Board = tuple[str, str]
Rows = list[list[Cell]]

ASPECT = 2.1  # a cell is about this much taller than wide
SEA_TOP = 12  # no scene has sea above this row
FLAME_CELLS_MAX = 60  # a scene with more lit cells than this has a sun, not fires
FAMILIES = ("stone", "air", "light", "water")
# Where a scene's sun or moon is, (column, row), and what it is drawn with.
DISCS = {
    ("Rhodos", "day"): (52, 10, "light"),
    ("Rhodos", "night"): (57, 10, "air"),
    ("Ephesos", "day"): (99, 9, "air"),
    ("Gizah", "day"): (92, 6, "light"),
    ("Halikarnassos", "day"): (12, 5, "light"),
}
BOLT = (50, 23)  # Zeus' bolt runs from the first of these columns down to the second
SPARK_PERIOD_S = 2.8  # between two sparks down the bolt, each taking SPARK_S
SPARK_S = 0.8
SPARKS_PER_FLASH = 3  # every third spark lights the sky behind him
STORM_PERIOD_S = 9.0


@dataclass(frozen=True)
class Mover:
    """A cell that moves: how, and its own pace and phase (0 to 1)."""

    column: int
    row: int
    char: str
    family: str
    level: int
    kind: str
    pace: float
    phase: float


@lru_cache(maxsize=16)
def still(board: Board) -> tuple[tuple[Cell, ...], ...]:
    return scene(*board)


@lru_cache(maxsize=16)
def movers(board: Board) -> tuple[Mover, ...]:
    rows, random = still(board), Random(str(board))
    lit = sum(key.startswith("light") for row in rows for _, key in row)
    found = []
    for y, row in enumerate(rows):
        for x, (char, key) in enumerate(row):
            family, level = key[:-1], key[-1:]
            if char == " " or family not in FAMILIES:
                continue
            kind = cell_kind(board, rows, x, y, char, family, lit)
            if kind is not None:
                found.append(Mover(x, y, char, family, int(level), kind, random.random(), random.random()))
    return tuple(found)


def cell_kind(board: Board, rows, x: int, y: int, char: str, family: str, lit: int) -> str | None:
    name, _ = board
    if char in ".+*'`" and family != "stone" and y < 16 and all(rows[y][q][0] == " " for q in range(max(0, x - 3), min(WIDTH, x + 4)) if q != x):
        return "star"
    if family == "water":
        return "fall"
    if y >= SEA_TOP and char in "-=~" and family != "stone":
        return "swell"
    if name == "Olympia":
        return "bolt" if family == "light" else "glow" if family == "air" and x < 58 and y < 12 else None
    if board == ("Alexandria", "night"):
        return "beam" if family == "light" and x < 35 else "storm" if family == "air" and x > 60 and y < 16 else None
    if board in DISCS and family == DISCS[board][2]:
        return "disc"
    return "flame" if family == "light" and lit < FLAME_CELLS_MAX else None


def frame(board: Board, seconds: float | None) -> Rows:
    """The scene after ``seconds``; None is the scene at rest."""
    rows = [list(row) for row in still(board)]
    if seconds is None:
        return rows
    for mover in movers(board):
        char, shift = moved(board, mover, seconds)
        if shift or char != mover.char:
            level = max(0, min(5, mover.level + shift))
            rows[mover.row][mover.column] = (char, f"{mover.family}{level}")
    return rows


def crest(wave: float, high: float, low: float) -> int:
    return 1 if wave > high else -1 if wave < low else 0


def moved(board: Board, cell: Mover, t: float) -> tuple[str, int]:
    """A cell's character and how many shades lighter it is at ``t``."""
    x, y, char = cell.column, cell.row, cell.char
    if cell.kind == "star":
        return char, round(2.4 + 2.4 * sin(t * (0.5 + 0.9 * cell.pace) + cell.phase * tau)) - cell.level
    if cell.kind == "fall":
        return char, crest(sin(y * 1.5 - t * 2.6 + cell.phase), 0.75, -0.75)
    if cell.kind == "swell":
        # Now and then a small wave turns over: "-" to "~" and back.
        turned = char != "=" and chance(cell, floor(t * 0.8 + cell.phase * 9)) > 0.955
        wave = sin(x * 0.21 - t * 0.55 + y * 1.7) + 0.6 * sin(x * 0.07 + t * 0.31 + y)
        return ("~" if char == "-" else "-") if turned else char, crest(wave, 1.05, -1.15)
    if cell.kind == "flame":
        draw = chance(cell, floor(t * 6))
        return "*#%@+"[floor(draw * 97) % 5] if draw > 0.95 and char in "*#%@+" else char, crest(draw, 0.86, 0.14)
    if cell.kind == "disc":
        column, row, _ = DISCS[board]
        return char, crest(sin(hypot((x - column) / ASPECT, y - row) * 0.55 - t * 0.5), 0.86, -0.9)
    if cell.kind == "beam":
        return char, crest(sin((34 - x) * 0.22 - t * 1.6), 0.6, -0.75)
    if cell.kind == "bolt":
        # A shade under its brightest, so the spark running down it shows.
        along = (BOLT[0] - x) / (BOLT[0] - BOLT[1])
        spark = abs(t % SPARK_PERIOD_S / SPARK_S - along) < 0.12
        crackle = chance(cell, floor(t * 7)) > 0.93
        return "*" if spark and char == "#" else char, 0 if spark else -2 if crackle else -1
    if cell.kind == "glow":
        # The sky answers as a spark leaves the tip.
        since = t % (SPARK_PERIOD_S * SPARKS_PER_FLASH) - SPARK_S
        return char, int(0 <= since < 0.15 or 0.3 <= since < 0.4)
    assert cell.kind == "storm", f"no motion for {cell.kind}"
    since = (t + 3) % STORM_PERIOD_S  # two flashes, the second weaker
    flash = 2 if since < 0.1 else 1 if 0.22 <= since < 0.32 else 0
    return char, min(flash, 1) if cell.level < 2 else flash


def chance(cell: Mover, step: int) -> float:
    """A number from 0 to 1 for a cell, new at every ``step``."""
    value = sin(cell.column * 127.1 + cell.row * 311.7 + step * 74.7) * 43758.5453
    return value - floor(value)


# ---- The lighthouse --------------------------------------------------------------------

LIGHTHOUSE: Board = ("Alexandria", "night")
LAMP = (37, 3)  # the lamp's middle, (column, row)
TOWER = range(33, 48)  # columns of the tower above the sea
SEA = 16  # the first row of sea
TURN_S = 7.0  # one turn of the beam
FLARE_WIDTH = 0.3  # how far from facing you, in radians, the flare still shows
RAMP = " .,:;-=+*o%"
STARS = tuple((random.randrange(2, WIDTH - 2), random.randrange(14), random.random()) for random in [Random(5)] for _ in range(46))
# Berths for ships, (column, row of the hull): spread out and clear of the rock.
BERTHS = ((72, 17), (95, 20), (6, 19), (88, 18), (60, 19), (100, 16), (20, 20), (82, 14), (78, 20), (64, 15))
SMALL_SHIP = ("  |\\", "\\_|/")
LARGE_SHIP = ("  |\\ ", " /|)\\", "\\___/")
LARGE_SEATS = 5  # tables of this many seats and more are the larger ships


@dataclass(frozen=True)
class Ship:
    berth: int
    seats: int
    bright: bool


def lighthouse(mode: str, ships: list[Ship], seconds: float | None) -> Rows:
    """The lighthouse "dark" (its lamp glows), "turning", or "fixed" on the
    first ship. At rest (``seconds`` None) the beam lies to the right."""
    assert mode in ("dark", "turning", "fixed"), f"no lighthouse mode {mode}"
    t = seconds if seconds is not None else 0.0
    # The storm and the painted beam make way for a clear sky.
    rows = [[cell if y >= SEA or x in TOWER and (y not in (LAMP[1] - 1, LAMP[1]) or x > LAMP[0] - 3) else (" ", "background") for x, cell in enumerate(row)] for y, row in enumerate(frame(LIGHTHOUSE, seconds))]
    for number, (x, y, phase) in enumerate(STARS):
        if x not in TOWER and rows[y][x][0] == " ":
            rows[y][x] = ("." if number % 7 else "+", f"air{round(2.2 + 2.2 * sin(t * (0.4 + phase) + phase * tau))}")
    angle = tau * t / TURN_S if mode == "turning" else 0.0
    if mode != "dark":
        draw_beam(rows, angle, BERTHS[ships[0].berth] if mode == "fixed" and ships else None, t)
    glow = 5 if mode != "dark" else 1 + round(0.5 + 0.5 * sin(t * 0.9))
    for y in (LAMP[1] - 1, LAMP[1]):
        put(rows, LAMP[0] - 2, y, "|@@@|", f"light{glow}")
    for ship in ships:
        draw_ship(rows, ship, t)
    if mode == "turning":
        draw_flare(rows, angle)
    return rows


def draw_beam(rows: Rows, angle: float, target: tuple[int, int] | None, t: float) -> None:
    """A cone from the lamp, turning about the tower: it is longest across the
    view and short and wide towards you or away. With a ``target`` it points
    there and stays."""
    side = 1 if cos(angle) >= 0 else -1
    across = abs(cos(angle)) if target is None else 1.0
    reach, spread, slope = 70 * across, 0.13 + 0.1 * (1 - across), 0.0
    if target is not None:
        side = 1 if target[0] > LAMP[0] else -1
        slope = (target[1] - 1 - LAMP[1]) * ASPECT / abs(target[0] - LAMP[0])
        reach = abs(target[0] - LAMP[0]) * 1.35
    for y in range(SEA + 1):
        for distance in range(4, floor(reach)):
            x = LAMP[0] + side * distance
            if not 0 <= x < WIDTH:
                break
            off = abs(atan2((y - LAMP[1]) * ASPECT - distance * slope, distance)) / spread
            if off >= 1 or not (rows[y][x][0] == " " or rows[y][x][1].startswith("air")):
                continue
            grain = 0.8 + 0.3 * abs(sin(x * 0.9 + y * 2.3 + floor(t * 2)))
            light = (1 - off * off) * (1 - distance / reach) * grain
            if light > 0.06:
                rows[y][x] = (RAMP[min(10, floor(light * 11))], f"light{min(5, floor(light * 5.2))}")


def draw_flare(rows: Rows, angle: float) -> None:
    """A small star of light over the lamp as the beam sweeps past you, with a
    glint on the sea below."""
    away = abs((angle - tau / 4 + tau / 2) % tau - tau / 2)
    if away >= FLARE_WIDTH:
        return
    strength = 1 - away / FLARE_WIDTH
    column, row = LAMP[0], LAMP[1] - 0.5
    long, short = 3 + 10 * strength, 1 + 3 * strength
    for y in range(8):
        for x in range(floor(column - long), floor(column + long) + 1):
            dx, dy = x - column, y - row
            level, char = (1 - abs(dx) / long) * strength, "-"
            if abs(dy) > 0.6:  # above and below the long ray: a short one, two slants and a halo
                near = 1 - hypot(dx / ASPECT, dy) / short
                ray = abs(dx) < 1 or abs(abs(dx) - abs(dy) * ASPECT) < 1
                level = near * strength * (1 if ray else 0.55)
                char = "|" if abs(dx) < 1 else ("\\" if dx * dy > 0 else "/") if ray else "."
            elif abs(dx) < 3:
                char = "@"
            elif level > 0.55:
                char = "="
            if level > 0.1 and 0 <= x < WIDTH:
                rows[y][x] = (char, f"light{min(5, 1 + floor(level * 5))}")
    for y in range(SEA + 1, HEIGHT):
        half = round((HEIGHT - y) * 0.8 * strength)
        for x in range(column - half, column + half + 1):
            if rows[y][x][0] in "-~= " and (x + y) % 2:
                rows[y][x] = ("=", f"light{1 + round(3 * strength)}")


def draw_ship(rows: Rows, ship: Ship, t: float) -> None:
    x, y = BERTHS[ship.berth]
    x += round(1.2 * sin(t * 0.3 + x))
    shape = LARGE_SHIP if ship.seats >= LARGE_SEATS else SMALL_SHIP
    for up, line in enumerate(reversed(shape)):
        put(rows, x, y - up, line, "accent" if ship.bright else "muted")


def put(rows: Rows, x: int, y: int, text: str, key: str) -> None:
    for column, char in enumerate(text, x):
        if char != " " and 0 <= column < WIDTH and 0 <= y < HEIGHT:
            rows[y][column] = (char, key)
