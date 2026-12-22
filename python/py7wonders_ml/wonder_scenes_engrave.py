"""The drawings behind wonder_scenes.py: vector shapes, lit, then set in the
characters whose VT323 shape fits best. Edit a scene here and bake it into
wonder_scenes.py with uv run python -m py7wonders_ml.wonder_scenes_engrave."""

from io import StringIO
from math import cos, sin
from pathlib import Path
import os

for library in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[library] = "1"

import numpy as np  # noqa: E402 - The thread caps must precede the BLAS import.

# VT323 coverage sampled at 40px on a 3 by 5 grid, in hexadecimal.
COVERAGE = {
    " ": "000000000000000",
    ".": "0000000001a0020",
    ",": "0000000001a0190",
    ":": "0000600601a0020",
    ";": "0000600601a0190",
    "-": "000000372000000",
    "'": "040070000000000",
    "_": "000000000552223",
    "=": "000110694352000",
    "+": "0000606d4090000",
    "|": "0400c00b00d0070",
    "/": "0030670b0850700",
    "\\": "5009301a0084017",
    "*": "0001508d5383000",
    "#": "000bc7aa67a6000",
    "%": "000b575a1998112",
    "@": "2509a8a9a885122",
}

MATERIALS = ["stone", "air", "light", "water"]
INK = "abcdefghijklmnopqrstuvwx"
X, Y = np.meshgrid((np.arange(324) + 0.5) / 3, (np.arange(105) + 0.5) / 5)


class Plate:
    """Coordinates are terminal columns and rows, with fractional edge positions."""

    def __init__(self, night):
        self.night = night
        self.intensity = np.zeros_like(X)
        self.material = np.zeros_like(X, dtype=int)
        self.details = {}

    def expose(self, mask, tone, material=0):
        self.intensity[mask] = np.broadcast_to(tone, X.shape)[mask]
        self.material[mask] = material

    def shape(self, tone, *points, material=0):
        mask = np.zeros_like(X, dtype=bool)
        x, y = points[-1]
        for end_x, end_y in points:
            if end_y != y:
                slope = (end_x - x) / (end_y - y)
                mask ^= ((y > Y) != (end_y > Y)) & (X < x + (Y - y) * slope)
            x, y = end_x, end_y
        self.expose(mask, tone, material)

    def oval(self, tone, x, y, width, height, material=0):
        self.expose(((X - x) / width) ** 2 + ((Y - y) / height) ** 2 <= 1, tone, material)

    def rect(self, tone, left, top, right, bottom, material=0):
        self.expose((X >= left) & (Y >= top) & (X < right) & (Y < bottom), tone, material)

    def line(self, tone, width, *points, material=0):
        for (x, y), (end_x, end_y) in zip(points, points[1:]):
            dx, dy = end_x - x, (end_y - y) * 2.3
            offset = np.clip(((X - x) * dx + (Y - y) * 2.3 * dy) / (dx**2 + dy**2), 0, 1)
            self.expose(
                (X - x - offset * dx) ** 2 + ((Y - y) * 2.3 - offset * dy) ** 2 < width**2 / 4,
                tone,
                material,
            )

    def detail(self, x, y, text, colour):
        for index, ch in enumerate(text, x):
            if ch != " ":
                self.details[index, y] = ch, colour


def ramp(*stops, axis=X):
    return np.interp(axis, *zip(*stops))


def cells(samples):
    return samples.reshape(21, 5, 108, 3).transpose(0, 2, 1, 3).reshape(-1, 15)


def engrave(plate):
    # Compare both the shape of the stroke and the total light deposited.
    tone = cells(plate.intensity.clip(0, 1))
    material = cells(plate.material)
    weights = np.array([np.sum(tone * (material == i), axis=1) for i in range(len(MATERIALS))])
    inks = weights.argmax(axis=0)
    glyphs = " .,:;-'_=+|/\\*#%@"
    coverage = np.array([[int(v, 16) for v in COVERAGE[ch]] for ch in glyphs]) / 15
    values = np.array([0.22, 0.37, 0.53, 0.73, 0.92, 1.14])
    strokes = (coverage[:, None, :] * values[None, :, None]).reshape(-1, 15)
    target = tone * 0.43
    errors = (strokes**2).sum(axis=1)[None, :] - 2 * target @ strokes.T
    errors += 45 * (target.mean(axis=1)[:, None] - strokes.mean(axis=1)[None, :]) ** 2
    mean = tone.mean(axis=1)
    shade_ramp = " .:-+*##%@"
    shade_order = np.minimum((mean * 10.6).astype(int), 9)
    preference = np.array([glyphs.index(ch) for ch in shade_ramp])[shade_order]
    flat = (np.ptp(tone, axis=1) < 0.45) | (mean > 0.29)
    # Shadows are broken into open strokes. Reserve solid glyphs for highlights.
    for index, ch in enumerate(glyphs):
        if ch in "@%":
            errors[:, 6 * index : 6 * (index + 1)] += 0.7
    best = errors.argmin(axis=1)
    best[flat] = preference[flat] * 6 + np.minimum((mean[flat] * 6.25).astype(int), 5)
    # Reserve diagonals for a sloping boundary, never fill a band with slashes.
    for index in range(1, len(best) - 1):
        if glyphs[best[index] // 6] in "/\\" and (
            glyphs[best[index - 1] // 6] in "/\\" or glyphs[best[index + 1] // 6] in "/\\"
        ):
            best[index] = preference[index] * 6 + min(5, int(mean[index] * 6.25))
    best[mean < 0.06] = 0
    rows = []
    for y in range(21):
        row = []
        for x in range(108):
            i = y * 108 + x
            glyph, shade = divmod(best[i], 6)
            char = glyphs[glyph]
            key = INK[6 * inks[i] + shade]
            if (x, y) in plate.details:
                char, key = plate.details[x, y]
            if x < 2 or x >= 106:
                char = " "
            row.append(char + (key if char != " " else " "))
        rows.append("".join(row))
    return rows


def flame(p, x, y, size):
    def fire(value, points):
        p.shape(value, *[(x + dx * size, y + dy * size) for dx, dy in points], material=2)

    fire(
        0.64,
        [
            (-4, 0),
            (-6, -1.7),
            (-5, -3.3),
            (-4, -2.5),
            (-2, -4.4),
            (-3, -6.8),
            (1, -5.7),
            (3, -3.3),
            (5, -4.1),
            (5, -2.7),
            (6, -1.6),
            (4, 0),
        ],
    )
    fire(0.92, [(-3, 0), (-5, -1.5), (-2, -3), (-1, -5), (2, -2.2), (4, -3), (4, -0.9), (3, 0)])
    fire(1, [(-2, 0), (-2.6, -1.2), (-0.8, -3.6), (2, -1), (2, 0)])


def harbour(p):
    for x, y in ((7, 19), (25, 18), (73, 19), (91, 18), (38, 20), (59, 20)):
        p.detail(x, y, "---  ~~~---", "i")
    for x in (11, 89):
        p.shape(0.43, (x - 6, 17.4), (x + 8, 17.4), (x + 6, 18.3), (x - 4, 18.3), material=1)
        p.shape(0.45, (x - 4, 17), (x + 1, 13.8), (x + 1, 17), material=1)
        p.detail(x + 1, 14, "|", "j")
        p.detail(x + 1, 15, "|", "j")
        p.detail(x + 1, 16, "|", "j")
    if p.night:
        for x, y in ((12, 3), (20, 6), (26, 2), (75, 1), (82, 5), (100, 7), (89, 10), (24, 12)):
            p.detail(x, y, ".", "k")
    else:
        p.detail(79, 6, "__    __", "i")
        p.detail(81, 7, r"\__/", "j")
        p.detail(89, 4, "-v-", "i")


def celestial_disc(p):
    # The light source sits just inside the torch-side edge of the disc.
    x = (X - (56 if p.night else 54)) / 24
    y = (Y - 10.2) / 10.1
    radius = np.hypot(x, y)
    depth = np.sqrt(np.clip(1 - radius**2, 0, 1))
    material = 1 if p.night else 2
    p.expose(radius < 1.4, 0.39 * np.exp(-6 * (radius - 1)), material)
    if p.night:
        # A waxing moon, with three soft-edged basalt plains.
        tone = 0.52 + 0.48 * depth + 0.19 * x - 0.09 * y
        for u, v, size in ((0.53, -0.5, 0.23), (-0.62, 0.12, 0.19), (0.32, 0.63, 0.22)):
            tone -= 0.27 * np.exp(-((((x - u) ** 2 + (y - v) ** 2) / size**2) ** 2))
    else:
        tone = 0.37 + 0.54 * depth - 0.105 * x - 0.09 * y
    # Bounce light into the cutouts at the bow and the torch arm.
    backlight = 0.83 - 0.7 * np.minimum(
        ((x - 0.5) ** 2 + (y - 0.21) ** 2), ((x + 0.48) ** 2 + (y + 0.47) ** 2)
    )
    p.expose(radius <= 1, np.maximum(tone, backlight), material)


def quayside(p):
    p.rect(0, 25, 19, 84, 21)
    p.rect(ramp((33, 0.24), (43, 0.81), (64, 0.57), (73, 0.41)), 36, 19, 73, 20)
    p.rect(0.26, 34, 20, 75, 21)
    p.detail(37, 19, "====", "e")
    p.detail(68, 19, "====", "e")
    p.detail(33, 20, "/====   ====   =====  ====   =====   ====", "c")
    for x, y, marks in (
        (22, 19, "--  === ==="),
        (27, 20, "== --"),
        (74, 19, "==== == --"),
        (77, 20, "-- =="),
    ):
        p.detail(x, y, marks, "k" if p.night else "p")
    p.detail(31, 19, "= ==", "q")
    p.detail(30, 20, "==", "o")


def neighbours(mask):
    return (
        np.roll(mask, 1, axis=1)
        | np.roll(mask, -1, axis=1)
        | np.roll(mask, 1, axis=0)
        | np.roll(mask, -1, axis=0)
    )


def silhouette(p, draw, material, rim_light, spill=0):
    # Quantise the outline separately so a cell never mixes light and shadow.
    cutout = Plate(p.night)
    cutout.intensity.fill(1)
    draw(cutout)
    shadow = cells(cutout.intensity).mean(axis=1).reshape(21, 108) < 0.47

    def samples(mask):
        return mask.repeat(5, axis=0).repeat(3, axis=1)

    edge = neighbours(shadow)
    edge[19:] = False
    if spill:
        soft = neighbours(edge)
        soft[0] = False
        soft[19:] = False
        p.expose(samples(soft), np.maximum(p.intensity, spill), material)
    p.expose(samples(edge), np.maximum(p.intensity, rim_light), material)
    p.expose(samples(shadow), 0)


def colossus(p):
    # The bent elbow leaves a lit gap around the head.
    p.shape(
        0,
        (49, 7),
        (45, 6.6),
        (42, 5.4),
        (40, 3.8),
        (37, 4.1),
        (38, 6.1),
        (41, 7.8),
        (46, 9.3),
        (49, 9),
    )
    p.oval(0, 38.5, 4.3, 2.1, 1.1)
    p.shape(0, (32, 3.3), (38, 3.3), (39, 4), (40, 6), (38, 6), (37, 4))
    # Head, neck, shoulders and torso.
    p.oval(0, 53, 5, 3.1, 1.65)
    p.rect(0, 51.25, 5, 55.25, 7)
    for i in range(5):
        a = 0.12 + i * 0.72
        p.shape(
            0,
            (53 + 2.6 * cos(a - 0.24), 5 - 1.1 * sin(a - 0.24)),
            (53 + 7.5 * cos(a), 5 - 3.85 * sin(a)),
            (53 + 2.6 * cos(a + 0.24), 5 - 1.1 * sin(a + 0.24)),
        )
    # Cut the five points deep enough to separate even on the cell grid.
    for x, y, width in ((52, 1, 2), (48, 2, 2), (56, 2, 2), (50, 3, 6), (48, 4, 10)):
        p.rect(0, x, y, x + width, y + 1)
    p.shape(
        0,
        (46, 7),
        (51, 6.2),
        (55, 6.2),
        (61, 7),
        (64, 9.6),
        (67, 10.7),
        (65, 11.6),
        (61, 10.5),
        (59, 8.5),
        (57, 10.6),
        (58, 12),
        (54, 13.3),
        (48, 12.6),
        (49, 10.1),
    )
    # Weight on the near leg, opposite foot turned out.
    p.shape(
        0,
        (49, 11),
        (54, 12),
        (52, 15.2),
        (52, 16.3),
        (50, 18.6),
        (51, 19),
        (44, 19),
        (45, 18.4),
        (47, 18),
        (47, 15.6),
        (48, 14),
    )
    p.shape(
        0,
        (51.4, 12.5),
        (57, 11.2),
        (60, 14.4),
        (62, 15.4),
        (64, 18),
        (68, 18.6),
        (68, 19),
        (61.4, 19),
        (60, 17.2),
        (57, 15.8),
        (53, 14.3),
    )
    # Bow at the hip.
    p.line(0, 2, (63, 6), (70, 8), (72, 10.5), (71, 13.2), (65, 15.5))
    p.line(0, 1.45, (63, 6), (65, 15.5))
    p.oval(0, 65.5, 11.1, 1.8, 0.8)


def rhodos(p):
    celestial_disc(p)
    harbour(p)
    silhouette(p, colossus, material=1 if p.night else 2, rim_light=0.82)
    p.detail(39, 6, "\\", "c")
    p.detail(41, 7, "\\_", "c")
    p.detail(48, 13, "/", "c")
    p.detail(47, 15, "|", "c")
    quayside(p)
    flame(p, 34, 3.35, 0.59)
    p.line(0.61, 1.8, (34, 3.2), (38, 5.1))
    p.detail(30, 3, "=======", "e")
    p.detail(33, 2, "@@@", "r")
    p.detail(32, 0, "*", "q")
    p.detail(33, 0, ".", "p")
    p.detail(31, 2, "%#", "p")
    p.detail(36, 2, "#", "p")
    p.detail(33, 1, "@%", "q")
    p.detail(35, 4, "\\#", "e")


def zeus(p):
    # Head and wind-blown hair, with a triangular beard clear of the shoulder.
    p.oval(0, 57.5, 4.1, 4, 1.94)
    p.shape(
        0,
        (55, 3),
        (61, 3.4),
        (62.6, 4.7),
        (61.7, 4.7),
        (64, 6.9),
        (58, 5.0),
        (57, 7.4),
        (52, 6.5),
        (54, 5.3),
        (50.2, 5.7),
        (52.5, 4.6),
        (50, 4.7),
    )
    # Upper body turning towards the outstretched hand.
    p.shape(
        0,
        (44, 6.7),
        (53, 6),
        (62, 6.8),
        (69, 7),
        (73, 7),
        (75, 6.15),
        (81, 6.9),
        (78, 7.6),
        (76, 8.2),
        (73, 8.0),
        (67, 8.85),
        (61, 8.75),
        (58.5, 9.7),
        (56, 12.9),
        (47, 12.5),
        (48.5, 10),
        (46, 8.4),
    )
    p.shape(
        0,
        (48, 6.35),
        (47, 8.6),
        (40, 9.7),
        (37.5, 9.1),
        (33, 5.4),
        (34.6, 4),
        (40.4, 7.3),
        (44, 6.9),
    )
    p.oval(0, 33.6, 4.6, 2.6, 1.4)
    # Bent knee and kicking heel.
    p.shape(
        0,
        (53, 11),
        (64, 12.4),
        (70, 13),
        (71, 14.4),
        (71.6, 17.9),
        (77, 18.75),
        (77, 19),
        (68.3, 19),
        (66.2, 16.2),
        (66, 14.9),
        (56, 14.6),
        (50, 13.2),
    )
    p.shape(
        0,
        (48.3, 11.2),
        (55, 13),
        (50.1, 14.3),
        (43, 16.4),
        (38, 17.2),
        (36.5, 18.1),
        (38, 19),
        (30, 19),
        (33.4, 17.4),
        (38.6, 15.2),
        (41, 15),
        (45.2, 12.3),
    )


def temple_front(p):
    # The outer columns sit on the foreground step. The far pair start
    # a course higher and catch a narrower reflection of the bolt.
    stone = 0 if p.night else 1
    for direction in (1, -1):
        for near in (False, True):
            x = 54 - direction * (45 if near else 35)
            width = 4 if near else 3
            top, bottom = (3, 17) if near else (5, 15)
            offset = direction * (X - x) / width
            strength = (1 if direction == 1 else 0.83) * (1 if near else 0.86)
            light = strength * ramp((-1, 0.12), (-0.2, 0.41), (0.85, 0.91), (1, 0.77), axis=offset)
            light *= 1 - 0.23 * ((Y - 5) / 13) ** 2
            p.rect(light, x - width, top, x + width, bottom, stone)
            for y in range(top, bottom):
                for flute in range(-width, width, 2):
                    index = x + flute if direction == 1 else x - flute - 1
                    shade = 1 + (flute + width) // 2 + (0 if near else 1)
                    p.detail(index, y, "|", INK[stone * 6 + shade])
            for y, spread in (
                (top - 2, width + 2),
                (top - 1, width + 1),
                (bottom, width + 1),
                (bottom + 1, width + 2),
            ):
                p.detail(x - spread, y, "=" * (2 * spread), INK[stone * 6 + (4 if near else 3)])
            p.detail(x - width - 1, top - 1, "\\", INK[stone * 6 + 3])
            p.detail(x + width, top - 1, "/", INK[stone * 6 + 3])
    p.rect(ramp((3, 0.16), (30, 0.41), (51, 0.71), (79, 0.43), (105, 0.15)), 3, 19, 105, 20, stone)
    p.rect(ramp((3, 0.11), (52, 0.42), (105, 0.10)), 2, 20, 106, 21, stone)
    p.detail(25, 19, "=" * 58, "e")


def thunderer(p):
    temple_front(p)
    # A patch of storm light with an irregular contour and a dark surround.
    cloud = 0.06 * np.cos(0.39 * X + 0.88 * Y) + 0.042 * np.sin(Y * 1.6 - X * 0.52)
    radial = ((X - 54) / 32) ** 2 + ((Y - 10.7) / 13.7) ** 2
    sky = (0.91 - 0.74 * radial) + cloud
    penumbra = np.clip((30 - np.abs(X - 54)) * 0.13, 0, 1)
    sky *= penumbra * (1 if p.night else 0.94)
    sky *= np.clip((Y - 1) * 0.52, 0, 1)
    p.expose((X > 23) & (X < 85) & (Y > 1) & (Y < 19), sky, 1)
    silhouette(p, zeus, material=1, rim_light=0.7, spill=0.48)
    p.detail(53, 3, "\\/", "c")
    p.detail(55, 2, "\\/_", "d")
    # The bolt is a stepped zigzag on its own dark ground, so its angles stay
    # sharp. The glow resumes below it and draws the raised arm.
    p.shape(0.01, (22, 0), (56, 0), (53, 1.7), (47, 3.9), (39, 4.9), (36, 7), (30, 9), (22, 11))
    for y, x, text in (
        (0, 46, "/##/"),
        (1, 44, "/##/"),
        (2, 37, "_____/##/"),
        (3, 36, "/#######/"),
        (5, 27, "____/##/"),
        (6, 26, "/######/"),
        (7, 25, "/##/"),
        (8, 24, "/#/"),
        (9, 23, "//"),
    ):
        p.detail(x, y, text, "r")
    # The fist closes over the middle of the bolt.
    p.detail(33, 4, "(###)", "c")
    p.detail(35, 5, "\\##", "c")
    p.detail(60, 5, "\\", "c")


def water(p, top, centre, ink=1):
    for i in range(21 - top):
        for x in range(5, 102, 19):
            start = x + int(4 * sin(i * 2 + x))
            if abs(start - centre) > 9:
                p.detail(start, top + i, "----" if i % 2 else "---", INK[ink * 6 + 1])
        width = (6, 10, 5, 8, 4, 3)[i]
        p.detail(
            centre - width // 2 + int(2 * sin(i * 2)),
            top + i,
            "=" * width,
            INK[ink * 6 + 4 - i // 2],
        )


def alexandria(p):
    night = p.night
    if night:
        # A fan in the mist below the lantern. The outer edge fades into rain.
        reach = 37 - X
        offset = np.abs(Y - 3.1 - reach * 0.146)
        half_width = 0.23 + np.maximum(0, reach) * 0.19
        glow = 0.99 * (1 - np.clip(reach / 36, 0, 1) ** 1.35)
        p.expose((reach > 0) & (offset < half_width), glow * (1 - 0.58 * offset / half_width), 2)

        # A single forked stroke, well clear of the tower and empty horizon.
        flash = np.hypot((X - 83) / 23, (Y - 6) / 11)
        p.expose((flash < 1) & (Y < 16), 0.24 * (1 - flash**1.5) + 0.07, 1)
        p.line(1, 1.3, (91, 0), (79, 5.5), (86, 5), (75, 9.5), (80, 9), (68, 15.2), material=1)
        p.line(0.84, 1.01, (84, 3.2), (94, 5.4), (91, 6.6), (99, 10), material=1)
        p.line(0.83, 0.95, (80, 7.4), (71, 7.1), (73, 8.7), (61, 11), material=1)
    else:
        p.oval(0.60, 19, 6.2, 5.5, 2.4, 2)
        p.detail(65, 4, r"__    __", "j")
        p.detail(67, 5, r"\__/", "k")
        p.detail(77, 3, r"-v-", "j")
    water(p, 16, 56 if night else 22)
    # Let the lantern cut a small notch in the cone of light.
    p.shape(0.82, (34, 1.8), (37.5, 0), (41, 1.8))
    p.detail(35, 0, ".+#+.", "e")
    p.detail(34, 1, "/=====\\", "e")
    p.rect(0.18 if not night else 1, 35, 2, 40, 4, 2 if night else 0)
    for y in (2, 3):
        p.detail(35, y, "|   |", "f")
    for top, bottom, width in ((4, 9, 3.5), (9, 17, 5.5)):
        light = (X - 37.5) / width * (1 if night else -1)
        shade = np.interp(
            light, [-1.25, -0.68, 0.04, 0.05, 0.54, 1.25], [0.26, 0.41, 0.49, 0.74, 1, 0.62]
        )
        p.shape(
            shade,
            (37.5 - width, top),
            (37.5 + width, top),
            (38.5 + width, bottom),
            (36.5 - width, bottom),
        )
        p.rect(0.85, 36.5 - width, top, 38.5 + width, top + 0.95)
        p.rect(0.16, 37.5 - width, top + 1, 37.5 + width, top + 1.5)
    for y in (6, 11, 14):
        p.rect(0, 37, y, 38, y + 1.6)
        if night:
            p.detail(37, y, "#", "q")
    p.shape(
        ramp((22, 0.15), (30, 0.62), (37, 0.30), (45, 0.58), (53, 0.11)),
        (22, 19),
        (28, 17),
        (31, 16.8),
        (43, 16.8),
        (46, 17.3),
        (49, 17.3),
        (53, 19),
    )
    p.line(0.62, 1.4, (26, 17.8), (29, 16.8), (32, 16.8))
    p.detail(31, 16, "=============", "e")
    if night:
        p.detail(80, 5, "====", "k")
        p.detail(75, 9, "====", "k")
        p.detail(66, 19, "--~~  ~~----", "j")
        p.detail(8, 18, "--~~~", "j")
        return
    p.shape(0.62, (76, 15), (83, 10.4), (83, 15), material=1)
    p.shape(0.49, (85, 11), (90, 15), (85, 15), material=1)
    p.shape(0.49, (74, 15.4), (92, 15.4), (88, 17), (78, 17), material=1)
    p.detail(77, 17, "---====-----", "i")
    p.detail(77, 16, "\\__________/", "j")
    for y in range(10, 16):
        p.detail(84, y, "|", "k")


def garden(p, x, y, width):
    # Dense crowns in groups, leaving the rest of the ledge unplanted.
    green = ramp((x, 0.28), (x + width * 0.34, 0.57), (x + width * 0.72, 0.45), (x + width, 0.32))
    if p.night:
        green = ramp((x, 0.22), (x + width * 0.75, 0.59), (x + width, 0.41))
    p.oval(green, x + width / 2, y - 0.8, width * 0.53, 1.22, 1)
    p.oval(green + 0.05, x + width * 0.35, y - 1.6, width * 0.29, 1.18, 1)
    p.oval(green, x + width * 0.79, y - 1.4, width * 0.27, 0.98, 1)
    p.oval(green, x + 2, y, 2.4, 2.5, 1)
    p.oval(green, x + 5, y, 2.2, 1.6, 1)
    p.detail(x + 3, y - 1, "** *", "p")
    for index, length in ((1, 4), (3, 3), (5, 2)):
        p.line(0.53, 1.3, (x + index, y - 1), (x + index - 1, y + length - 1), material=1)
        p.detail(x + index - 1, y + length - 1, "v", "j")
    p.detail(x + width - 2, y, "v", "j")


def babylon(p):
    night = p.night
    if night:
        moon(p, 23, 4, 2.6, True)
    else:
        p.detail(24, 5, r"__    __", "i")
        p.detail(26, 6, r"\__/", "i")
        p.detail(15, 4, "-v-", "i")
    # The parapets project to the left as each course descends.
    for left, right, top in ((52, 88, 5), (30, 91, 10), (10, 95, 15)):
        corner = right - 10
        lit = 0.38 if night else 0.43
        p.rect(lit, left, top, corner, top + 5)
        p.rect(0.51 if night else 0.25, corner, top, right, top + 5)
        p.rect(lit + 0.15, left - 1, top, corner, top + 1)
        p.rect(lit + 0.075, left, top + 4, corner, top + 5)
        p.rect(0.62 if night else 0.34, corner, top, right + 1, top + 1)
        p.rect(0.12, left, top + 1, corner, top + 1.6)
        for x in range(corner - 7, corner - 28, -10):
            if x < left + 3:
                continue
            p.oval(0.05, x, top + 3.15, 3.2, 1.4)
            p.rect(0.05, x - 3.2, top + 3, x + 3.2, top + 5)
            if night:
                p.detail(x, top + 4, "*", "q")
    # A rooftop pavilion behind the tallest boughs.
    dome = ramp((60, 0.45), (72, 0.61), (82, 0.32)) if not night else ramp((60, 0.31), (78, 0.65))
    p.oval(dome, 71, 4.2, 11, 3.6)
    p.rect(0.12, 60, 3, 82, 5)
    p.rect(0.61, 59, 2.9, 83, 3.5)
    for x in (61, 66, 71, 76, 81):
        p.detail(x, 3, "|", "d")
        p.detail(x, 4, "|", "d")
    for x, y in ((85, 5), (40, 10), (34, 10), (18, 15), (76, 15), (89, 15)):
        p.shape(0.47, (x, y - 5.3), (x + 2.6, y), (x - 2.6, y), material=1)
    for x, y, width in (
        (51, 5, 10),
        (79, 5, 11),
        (31, 10, 16),
        (68, 10, 12),
        (11, 15, 20),
        (75, 15, 18),
    ):
        garden(p, x, y, width)
    # Water arcs out over each parapet, with foam only at the foot of the fall.
    for x, y, width in ((61, 5, 5), (55, 10, 7), (47, 15, 9)):
        current = ramp(
            (x - 6, 0.33),
            (x - 2, 0.94),
            (x + 1, 0.49),
            (x + width - 2, 0.85),
            (x + width, 0.39),
            axis=X + (Y - y) * 0.77,
        )
        p.shape(
            current,
            (x, y),
            (x + width, y),
            (x + width - 1, y + 1),
            (x + width - 2, y + 5),
            (x - 5, y + 5),
            (x - 4, y + 1.6),
            material=3,
        )
        p.oval(0.83, x - 3, y + 4.6, width, 0.38, 3)
        for j in range(1, 4):
            p.detail(x - 3 - j // 2, y + j, "|", "x")
            p.detail(x + width - 2, y + j, "|", "w")
        p.detail(x - width - 2, y + 4, "~" * (width * 2), "w")
    p.detail(15, 20, "-----   ====    -----    ~~~~--~~  ----        ----", "u")
    p.detail(58, 20, "----", "t")


def moon(p, x, y, radius, crescent=True, material=1):
    p.oval(0.14, x, y, 4.0 * radius, radius * 1.6, material)
    p.oval(0.86, x, y, 2.25 * radius, radius, material)
    if crescent:
        p.oval(0, x - radius, y - 0.5, 2.15 * radius, radius, material)
    for dx, dy in ((-19, -2), (14, -1), (-9, 6), (17, 5), (-15, 3), (8, -3)):
        p.detail(x + dx, y + dy, ".", "k")


def gizah(p):
    night = p.night
    if night:
        moon(p, 15, 3, 2.65, False)
        p.detail(78, 2, ".         +", "i")
        p.detail(67, 5, "+                  .", "j")
    else:
        p.oval(0.17, 95, 6, 10, 5, 2)
        p.oval(0.71, 95, 6, 5.9, 2.6, 2)
    for apex, top, height, brightness in ((79, 6, 8, 0.78), (48, 0.6, 15, 1)):
        for side in (-1, 1):
            lit = (side < 0) == night
            level = (0.94 if lit else 0.55) - 0.17 * (Y - top) / height
            value = brightness * (level + 0.085 * abs(X - apex) / (height * 2.15))
            p.shape(
                value,
                (apex, top),
                (apex + side * height * 2.15, top + height),
                (apex, top + height + 0.18),
                material=1 if night and lit else 0,
            )
    # Dunes, with an unbroken dark band beneath the pyramid.
    p.shape(
        0.21,
        (3, 17),
        (25, 16),
        (55, 18),
        (85, 15),
        (106, 14),
        (106, 19),
        (75, 17),
        (40, 20),
        (3, 21),
        material=1,
    )
    p.shape(0.34, (41, 21), (70, 17.4), (84, 18), (106, 20), (106, 21), (73, 19), material=1)
    p.detail(76, 16, "-----", "i")
    for x in (47, 52, 54, 60, 67, 70):
        p.detail(x, 16, ".", "q" if night else "c")
    p.detail(84, 15, "---------", "i")


def ephesos(p):
    night = p.night
    if night:
        moon(p, 11, 4, 3.3)
    else:
        p.oval(0.12, 98, 10, 7, 5, 1)
        p.oval(0.62, 99, 10, 4.9, 2.3, 1)
    # The long wall and portico meet at the nearest column.
    side = 0.8 if night else 0.63
    front = 0.66 if night else 0.89
    p.shape(side, (16, 8), (54, 4), (54, 7), (16, 10))
    p.shape(0.25, (16, 9), (54, 5.3), (54, 6.5), (16, 9.8))
    p.shape(front, (52, 4.4), (73, 0.1), (93, 4.4))
    p.shape(front * 0.62, (58, 4), (73, 1.4), (87, 4))
    p.rect(front, 53, 4, 92, 5)
    p.detail(53, 4, "=" * 39, "e")
    p.rect(0.26, 54, 5, 91, 6)
    p.rect(front * 0.91, 53, 6, 92, 7)
    for x in range(55, 92, 5):
        p.detail(x, 5, "##", "c" if night else "e")
    for x in (17, 20, 23, 27, 31, 36, 41, 47, 54, 60, 66, 72, 78, 84, 90):
        distance = max(0, 54 - x)
        top = 7 + round(distance * 0.068)
        foot = 16 - round(distance * 0.053)
        width = 1 if x < 32 else 2 if x < 52 else 3
        level = side if x < 53 else front
        p.rect(level * 0.72, x, top, x + width, foot)
        for y in range(top, foot):
            p.detail(x, y, "|", "e" if (x < 53) == night else "c")
        if width > 1:
            p.rect(level, x + 1, top, x + 2, foot)
        p.detail(x - 1, top, "=" * (width + 2), "d" if level < 0.7 else "f")
        p.detail(x - 1, foot - 1, "=" * (width + 2), "c" if level < 0.7 else "e")
    for i in range(5):
        x = 53 - 3 * i
        y = 16 + i
        p.shape(
            (side - 0.05 * i) * (0.64 if i % 2 else 1),
            (16 - i * 3, 14 + i),
            (x, y),
            (x, y + 1),
            (16 - i * 3, 15 + i),
        )
        p.detail(x - 2, y, "//", "e")
        if i % 2 == 1:
            p.detail(x, y, "=" * (92 + i * 3 - x), "c")
        p.detail(92 + i * 3, y, "\\\\", "d")
        if i % 2 == 0:
            p.detail(x, y, "#" * (92 + i * 3 - x), "edc"[i // 2] if not night else "ddc"[i // 2])
    if night:
        for x in (13, 96):
            flame(p, x, 14, 0.55)
            p.shape(0.65, (x - 4, 14), (x + 4, 14), (x + 1, 15), (x - 1, 15))
            p.rect(0.5, x - 1, 15, x + 1, 19)
    else:
        p.detail(10, 4, r"__    __", "i")
        p.detail(12, 5, r"\__/", "i")


def halikarnassos(p):
    night = p.night
    if night:
        moon(p, 81, 4, 3.7)
        p.detail(11, 5, "+", "j")
        p.detail(24, 2, ".", "k")
        p.detail(51, 3, ".", "i")
    else:
        p.oval(0.67, 12, 5, 6.3, 2.8, 2)
        p.detail(71, 5, "__    __", "j")
        p.detail(73, 6, r"\__/", "k")
        p.detail(65, 7, "-v-", "j")
    p.shape(
        0.25,
        (2, 13),
        (20, 12),
        (44, 13),
        (59, 12),
        (70, 13),
        (92, 12),
        (106, 13),
        (106, 14),
        (2, 14),
        material=1,
    )
    water(p, 15, 81 if night else 12, 1)
    for x, height in ((7, 6), (13, 8), (18, 5), (90, 5), (95, 9), (101, 7)):
        p.shape(0.56, (x, 20 - height), (x + 2.6, 19), (x, 20), (x - 2.6, 19), material=1)
        p.shape(0.38, (x, 20 - height), (x, 20), (x - 2.6, 19), material=1)
    for i in range(6):
        p.detail(52 + (i % 3) * 3, 14 + i, "~~   --" if i % 2 else "--   ~~~", "i")
        p.detail(
            77 + (i * 5) % 4,
            14 + i,
            "--~==~-" if i % 2 else "~~---",
            ("l" if i % 2 else "j") if night else "i",
        )
    for direction in (-1, 1):
        bright = (direction > 0) == night
        level = 0.82 if bright else 0.42
        p.shape(level, (36, 0.5), (36 + direction * 16, 8), (36, 8))
        for y in range(2, 8, 2):
            left = 36 if direction == 1 else 36 - y * 2
            p.rect(level - 0.14, left, y, left + y * 2, y + 0.5)
        for y in (8, 13, 17):
            p.detail(36 if direction > 0 else 19, y, "=" * 17, "f" if bright else "c")
        start = 36 if direction == 1 else 20
        p.rect(level - 0.03, start, 14, start + 16, 17)
        for x in range(start, start + 16, 4):
            p.rect(level, x, 9, x + 2, 13)
            for y in range(9, 13):
                p.detail(x + 1, y, "|", "f" if bright else "c")
        for x in (start + 4, start + 10):
            p.rect(0.16, x, 14, x + 2, 15)
            if night:
                p.detail(x, 14, "##", "q")
    p.rect(0.08, 39, 15, 43, 17)
    p.detail(39, 15, "/  \\", "b")
    for i in range(4):
        p.detail(37 + 2 * i, 17 + i, "/" + "=" * (7 + 2 * i) + "\\", "e" if not i % 2 else "c")


PAINTERS = {
    "Gizah": gizah,
    "Ephesos": ephesos,
    "Halikarnassos": halikarnassos,
    "Alexandria": alexandria,
    "Babylon": babylon,
    "Olympia": thunderer,
    "Rhodos": rhodos,
}


def bake():
    path = Path(__file__).with_name("wonder_scenes.py")
    source = path.read_text().split("# Engraved")[0]

    with StringIO() as out:
        out.write(
            source
            + "# Engraved by engrave.py. Each row holds the drawing followed by its ink keys.\n_ART = {\n"
        )
        for name, painter in PAINTERS.items():
            for side in ("day", "night"):
                p = Plate(side == "night")
                painter(p)
                out.write(f"    {(name, side)!r}: (\n")
                for row in engrave(p):
                    out.write(
                        f"        ({row[::2].rstrip()!r},\n         {row[1::2].rstrip()!r}),\n"
                    )
                out.write("    ),\n")
        out.write("}\n")
        path.write_text(out.getvalue())


if __name__ == "__main__":
    bake()
