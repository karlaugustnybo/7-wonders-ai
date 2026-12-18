"""Markdown tables for the guide, built from saved facts when gen_doc renders a template.

Templates call them as {{ T.name(F) }}. Each function only arranges facts; the numbers come from the
reports that saved them (facts.py), so a table changes when its report is rerun.
"""
import fmt
from fmt import ODD, at, bold, pct, num, span, spanpct, table

BOARDS = ("Alexandria", "Olympia", "Gizah", "Ephesos", "Halikarnassos", "Babylon", "Rhodos")
AGES = ("I", "II", "III")


def _odd_header(first=""):
    return fmt.count_header(ODD, first)


def opening(F):
    """First pick of the game: share of seats, their wins and points, and how often they end scientists."""
    rows = []
    for kind, label in (("double", "a double"), ("grey", "a grey"), ("brown", "a single brown"), ("green", "a green")):
        cells = [f"{pct(F[f'opening.{kind}.share'][n])}: wins {pct(F[f'opening.{kind}.wins'][n])}, "
                 f"{num(F[f'opening.{kind}.points'][n])}" for n in ODD]
        scientist = spanpct(at(F[f"opening.{kind}.scientist"]))
        rows.append([label, *cells, fmt.bold(scientist, min(at(F[f"opening.{kind}.scientist"])) > 0.75)])
    rare = [f"opening.{k}" for k in ("blue", "yellow", "red")]
    cells = []
    for n in ODD:
        shares = [F[f"{k}.share"][n] for k in rare]
        wins = [F[f"{k}.wins"][n] for k in rare]
        cells.append(f"{spanpct(shares)} each: wins {spanpct(wins)}")
    rows.append(["a blue, yellow or red", *cells, spanpct([x for k in rare for x in at(F[f"{k}.scientist"])])])
    return table(_odd_header("first pick") + ["ends as scientist"], rows)


GREEN_BUCKETS = ("1–2", "3–4", "5–6", "7–8", "9–10", "11+")


def green_take(F):
    """P(build a green | the best affordable one adds X points now), as a range over 3p/5p/7p."""
    rows = []
    for group, ages in (("scientists", AGES), ("others", ("II", "III"))):
        for age in ages:
            cells = [spanpct(at(F[f"green.{group}.{age}.{b}"], ODD)) for b in GREEN_BUCKETS]
            rows.append([f"{group}, Age {age}"] + [("" if c == "—" else c) for c in cells])
    return table(["", *(f"worth {b}" if i == 0 else b for i, b in enumerate(GREEN_BUCKETS))], rows)


def soldier_wars(F):
    counts = sorted(F["parts.war.I.win"])
    rows = [["soldier's shields at the end of the age"] + [span(at(F[f"parts.military.shields.{a}"])) for a in AGES]]
    cells = []
    for a in AGES:
        parts = [spanpct(at(F[f"parts.war.{a}.{k}"])).rstrip("%") for k in ("win", "tie", "loss")]
        cells.append(" / ".join(parts) + "%")
    rows.append(["soldier wins / ties / loses its wars"] + cells)
    rows.append(["won by 3+ shields"] + [spanpct(at(F[f"parts.war.{a}.by3"])) for a in AGES])
    assert counts == list(fmt.ALL_COUNTS)
    return table(["", "Age I", "Age II", "Age III"], rows)


GAPS = (("-2..-1", "−2..−1"), ("0", "0"), ("+1..2", "+1..+2"), ("≥+3", "+3 or more"))


def red_by_gap(F):
    rows = []
    for a in AGES:
        cells = []
        for key, _ in GAPS:
            soldier = spanpct(at(F[f"parts.red.{a}.{key}.military"]))
            scientist = spanpct(at(F[f"parts.red.{a}.{key}.science"]))
            cells.append("—" if soldier == "—" else (soldier if scientist == "—" else f"{soldier} / {scientist}"))
        rows.append([f"Age {a}"] + cells)
    return table(["gap", *(label for _, label in GAPS)], rows)


def shields_win(F):
    rows = []
    for a in AGES:
        cells = []
        for k in range(1, 9):
            values = [F[f"shields.{a}.{k}"].get(n) if f"shields.{a}.{k}" in F else None for n in ODD]
            if all(v is None for v in values):
                cells.append("")
                continue
            text = " / ".join("—" if v is None else f"{v * 100:.0f}" for v in values) + "%"
            cells.append(fmt.bold(text, min(v for v in values if v is not None) >= 0.8 and k == first_safe(F, a)))
        rows.append([f"Age {a}"] + cells)
    return table(["your shields", *(str(k) for k in range(1, 9))], rows)


def first_safe(F, age):
    """The fewest shields that win at least 80% of this age's wars at every count."""
    for k in range(1, 10):
        values = F.get(f"shields.{age}.{k}", {})
        if values and all(values.get(n) is not None and values[n] >= 0.8 for n in ODD):
            return k
    return None


def wonders(F):
    rows = []
    for b in BOARDS:
        per_age = [at(F[f"parts.stages.{b}.{a}"], ODD) for a in AGES]
        cells = [span(v, 2) for v in per_age]
        rows.append([b, *cells, spanpct(at(F[f"parts.stages.{b}.all3"], ODD)), span(at(F[f"parts.stages.{b}.wonder_points"], ODD))])
    return table(["", "Age I", "Age II", "Age III", "all 3 stages", "wonder pts"], rows)


def stage_by_pick(F):
    rows = []
    for a in AGES:
        cells = []
        for t in range(1, 7):
            key = f"stage.{a}.pick{t}"
            cells.append(spanpct(at(F[key], ODD)) if key in F else "—")
        rows.append([f"Age {a}"] + cells)
    return table(["pick", "1", "2", "3", "4", "5", "6 (last)"], rows)


def stage_by_price(F):
    rows = [[f"Age {a}"] + [spanpct(at(F[f"stage.{a}.price{p}"], ODD)) for p in (0, 2, 4)] for a in AGES]
    return table(["stage costs, in coins", "0", "2", "4+"], rows)


def winning(F):
    """The winner's score, the margin, and the chance to win by final score, per count."""
    counts = fmt.ALL_COUNTS
    p = lambda key, n: F[f"extra.{key}"][n]
    rows = [
        ["winner's score, median (p10–p90)"] + [f"{p('win_score.p50', n):.0f} ({p('win_score.p10', n):.0f}–{p('win_score.p90', n):.0f})" for n in counts],
        ["margin over 2nd, median"] + [f"{p('margin.median', n):.0f}" for n in counts],
        ["tables decided by ≤2 points"] + [pct(p("margin.le2", n)) for n in counts],
    ]
    for lo in (55, 60, 65, 70):
        rows.append([f"wins with {lo}–{lo + 4} points"] + [pct(p(f"win_at.{lo}", n)) for n in counts])
    return table(fmt.count_header(counts), rows)


TRADE_BUCKETS = ("≤ −6 (big buyer)", "−5 … −1", "0", "+1 … +5", "≥ +6 (big seller)")


def trade_net(F):
    """Wins and points by net trade (coins received from neighbours minus paid to them)."""
    counts = fmt.ALL_COUNTS
    rows = []
    for i, label in enumerate(TRADE_BUCKETS):
        cells = []
        for n in counts:
            wins = F[f"trade.net{i}.wins"][n]
            best = max(F[f"trade.net{k}.wins"][n] for k in range(len(TRADE_BUCKETS)))
            cells.append(fmt.bold(f"{pct(wins)}, {num(F[f'trade.net{i}.points'][n])}", wins == best))
        rows.append([label, *cells])
    return table(fmt.count_header(counts, "net trade per game"), rows)


def next_to(F):
    """Your wins and military points by a neighbour's board (5p / 7p), sorted by your wins."""
    def key(b):
        return sum(F[f"endcoins.next_to.{b}.wins"][n] * n for n in (5, 7))
    rows = []
    for b in sorted(BOARDS, key=key, reverse=True):
        w = F[f"endcoins.next_to.{b}.wins"]
        m = F[f"endcoins.next_to.{b}.military"]
        rows.append([b, pct(w[5]), pct(w[7]), f"{m[5]:+.1f} / {m[7]:+.1f}",
                     span(at(F[f"endcoins.next_to.{b}.shields"], (5, 7)))])
    return table(["neighbour's board", "your wins, 5p (even 20%)", "7p (even 14%)",
                  "your military points (5p / 7p)", "its shields"], rows)


TRACK_ROWS = (("Scientist", "I", "green"), ("Scientist", "II", "green"),
              ("Guild builder", "II", "coins"), ("Civic soldier", "II", "coins"), ("Merchant soldier", "II", "coins"))


def track(F):
    """Winners against the rest of the same style after Age I or II, on the field that separates them (5p; 3p and 7p differences)."""
    rows = []
    unit = {"green": "greens", "coins": "coins"}
    for style, age, field in TRACK_ROWS:
        w = F[f"track.{style}.{age}.{field}.winners"]
        r = F[f"track.{style}.{age}.{field}.rest"]
        sh_w = F[f"track.{style}.{age}.shields.winners"][5]
        sh_r = F[f"track.{style}.{age}.shields.rest"][5]
        extra = "" if field == "green" else f", {num(sh_w)} shields"
        rest_extra = "" if field == "green" else f", {num(sh_r)}"
        diff = " / ".join(f"{w[n] - r[n]:+.1f}" for n in ODD)
        rows.append([style, f"Age {age}", f"{num(w[5])} {unit[field]}{extra}", f"{num(r[5])}{rest_extra}", diff])
    return table(["Style", "after", "winners (5p)", "rest (5p)", "winners − rest, 3p / 5p / 7p"], rows)


def track_spread(F):
    """The largest winners − rest gap on cards, resources, stages and shields, any style, age and count."""
    gaps = [abs(F[f"track.{st}.{a}.{f}.winners"][n] - F[f"track.{st}.{a}.{f}.rest"][n])
            for st in fmt.STYLES for a in ("I", "II") for f in ("cards", "brown+grey", "stages", "shields") for n in ODD]
    return max(gaps)


def sci_per_table(F):
    """Share of tables with k scientists, and how often those scientists win; cells under 1% of tables are '—'."""
    counts = fmt.ALL_COUNTS
    rows = []
    for k in (1, 2, 3):
        share = F[f"parts.sci_per_table.{k}.share"]
        wins = F[f"parts.sci_per_table.{k}.wins"]
        cells = []
        for n in counts:
            if share.get(n, 0) < 0.01:
                cells.append("—")
                continue
            cells.append(f"{pct(share[n])}, " + fmt.bold(f"wins {pct(wins[n])}", wins[n] > 1.5 / n))
        rows.append([str(k), *cells])
    return table(fmt.count_header(counts, "scientists at the table"), rows)


BIG = (5, 6, 7)


def _wins_big(d):
    """Win shares at 5p / 6p / 7p as '31 / 23 / 20%'."""
    return " / ".join(f"{d[n] * 100:.0f}" for n in BIG) + "%"


def direction(F):
    """With exactly one scientist neighbour: wins and points by its side, for scientists and for everyone else."""
    rows = []
    for me, label in (("Scientist", "a scientist too"), ("other", "anything else")):
        cells = []
        for key in ("feeder", "fed"):
            wins = F[f"direction.{me}.{key}.wins"]
            points = fmt.mean(at(F[f"direction.{me}.{key}.points"], BIG))
            cells.append(f"{_wins_big(wins)}, {num(points)}")
        rows.append([label, *cells])
    return table(["you are (5p / 6p / 7p wins, even 20 / 17 / 14%; mean points)",
                  "scientist on your right (passes to you)", "scientist on your left (you pass to it)"], rows)


def sides(F):
    """Every seat's wins by the style of the neighbour on each side, 5p / 6p / 7p."""
    rows = [[style, _wins_big(F[f"direction.side.right.{style}.wins"]), _wins_big(F[f"direction.side.left.{style}.wins"])]
            for style in fmt.STYLES]
    return table(["neighbour's style (5p / 6p / 7p, even 20 / 17 / 14%)", "on your right", "on your left"], rows)


def denial(F):
    """How often y5 buries the green when it buries a card from a hand holding one, by the receiver's lane (3–7p range)."""
    rows = []
    for key, label in (("scientist", "buries the green, receiver is a scientist"), ("other", "buries the green, receiver is not")):
        rows.append([label, *(spanpct(at(F[f"denial.{age}.buries_green.{key}"])) for age in AGES)])
    return table(["hand holds a green; y5 buries a card", "Age I", "Age II", "Age III"], rows)


def side_gap(F, style):
    """Mean over 5–7p of (wins with this style on your right − on your left), in units of the even share."""
    return fmt.mean([(F[f"direction.side.right.{style}.wins"][n] - F[f"direction.side.left.{style}.wins"][n]) * n for n in BIG])


def pairs(F):
    """Two neighbours that both hold a double after Age I: how often both fight, and who wins (collect.py data)."""
    counts = fmt.ALL_COUNTS
    p = lambda key, n: F[f"pairs.{key}"][n]
    mm = "military+military"
    rows = [
        ["both of the pair go military"] + [pct(p("both_military.share", n)) for n in counts],
        ["the pair, when both fight: wins"] + [pct(p(f"{mm}.wins", n)) for n in counts],
        ["… their points (military points)"] + [f"{num(p(f'{mm}.points', n))} ({p(f'{mm}.military', n):+.1f})" for n in counts],
        ["outer seats that are scientists"] + [pct(p(f"{mm}.outer_science.share", n)) for n in counts],
        ["those outer scientists: wins"] + [fmt.bold(pct(p(f"{mm}.outer_science.wins", n)), p(f"{mm}.outer_science.wins", n) > 1.2 * p("scientists.wins", n)) for n in counts],
        ["all scientists, for comparison"] + [pct(p("scientists.wins", n)) for n in counts],
        ["a military + science pair: wins"] + [pct(p("military+science.wins", n)) for n in counts],
    ]
    return table(fmt.count_header(counts), rows)


WHEEL_COUNTS = (3, 4, 5)
COLOURS = ("brown", "grey", "blue", "green", "red", "yellow", "purple")


def wheel(F):
    """Share of passed cards still in the hand after one lap, by colour and age (3–5p, '—' under 200 cards)."""
    def cell(colour, n):
        values = [F[f"wheel.{a}.{colour}"][n] for a in AGES]
        return " / ".join("—" if v is None else fmt.bold(pct(v), v >= 0.8) for v in values)
    rows = [[colour, *(cell(colour, n) for n in WHEEL_COUNTS)] for colour in COLOURS]
    return table(["passed card survives a lap", "3p: Age I / II / III", "4p", "5p"], rows)


def wheel_cards(F, names):
    """The range of lap survival over 3–5p for these cards, pooling the counts where each was seen 300+ times."""
    return spanpct([v for name in names for v in F[f"wheel.card.{name}"].values()])


def _values_of(F, names):
    return [v for name in names for v in F[f"wheel.card.{name}"].values()]


def priorities(F, n=5, top=8):
    """The top Bradley-Terry cards per age for science and military seats at one count."""
    rows = [[age] + [" > ".join(F[f"cards.{age}.{lane}.ranked"][n][:top]) for lane in ("science", "military")] for age in AGES]
    return table(["Age", "Science seats", "Military seats"], rows)


DOUBLES = ("Timber Yard", "Clay Pit", "Excavation", "Forest Cave", "Tree Farm", "Mine")


def first_doubles(F):
    """Share of Age I first picks that are a double, per count."""
    return [sum(v for k, v in F["cards.I.first"][n].items() if k in DOUBLES) for n in fmt.ALL_COUNTS]


def first_top(F, age, n, skip=(), top=2):
    """The most common first picks of an age at one count, leaving out `skip` and non-card choices."""
    picks = {k: v for k, v in F[f"cards.{age}.first"][n].items() if k not in skip and k not in ("wonder", "discard")}
    return sorted(picks, key=lambda k: -picks[k])[:top]


GUILD_ROWS = (("Philosophers", "neighbours' greens"), ("Traders", "neighbours' yellows"), ("Spies", "neighbours' reds"),
              ("Magistrates", "neighbours' blues"), ("Craftsmens", "2 × neighbours' greys"),
              ("Builders", "stages, yours and neighbours'"), ("Shipowners", "your browns, greys, purples"),
              ("Workers", "neighbours' browns"))
GUILD_BUCKETS = ("3-4", "5-6", "7-8", "9-+")


def guild_take(F):
    """Take rate of an affordable guild by its value now: 5p, with 3p and 7p in brackets ('—' under 40 cases)."""
    def cell(name, bucket):
        d = F[f"guilds.{name} Guild.{bucket}"]
        main = d[5]
        text = "—" if main is None else bold(pct(main), main >= 0.6)
        if all(d[n] is None for n in (3, 5, 7)):
            return "—"
        side = ", ".join("—" if d[n] is None else f"{d[n] * 100:.0f}" for n in (3, 7))
        return f"{text} ({side})"
    rows = [[f"{name} ({counts})"] + [cell(name, b) for b in GUILD_BUCKETS] for name, counts in GUILD_ROWS]
    return table(["guild (counts)", "worth 3–4 now", "5–6", "7–8", "9+"], rows)


VALUE_ROWS = (("Philosophers Guild", "Philosophers"), ("Scientists Guild", "Scientists (the last wildcard's gain)"),
              ("Builders Guild", "Builders"), ("Magistrates Guild", "Magistrates"), ("Traders Guild", "Traders"),
              ("Shipowners Guild", "Shipowners"), ("Craftsmens Guild", "Craftsmens"), ("Workers Guild", "Workers"),
              ("Spies Guild", "Spies"), ("Lighthouse", "*Age III yellows, points only:* Lighthouse"),
              ("Chamber of Commerce", "Chamber of Commerce"), ("Haven", "Haven"), ("Ludus", "Ludus"), ("Arena", "Arena"))


def guild_value(F):
    """Mean final points of each guild and Age III yellow when built, 3p / 5p / 7p, and 5p's 10th–90th percentile."""
    guilds = [card for card, _ in VALUE_ROWS[:9]]
    best = {n: max(F[f"value.{c}.mean"][n] for c in guilds) for n in ODD}
    def cell(card, n):
        v = F[f"value.{card}.mean"].get(n)
        return "—" if v is None else bold(num(v), v == best[n])
    rows = []
    for card, label in VALUE_ROWS:
        p10, p90 = F[f"value.{card}.p10"][5], F[f"value.{card}.p90"][5]
        rows.append([label] + [cell(card, n) for n in ODD] + [f"{p10:.0f}–{p90:.0f}"])
    return table(["card", "3p", "5p", "7p", "5p range"], rows)


def night(F):
    """Day → Night wins for two styles and three boards, per count (points in brackets for the boards)."""
    counts = fmt.ALL_COUNTS
    rows = []
    for st in ("Scientist", "Guild builder"):
        d, nt = F[f"night.day.{st}.wins"], F[f"night.night.{st}.wins"]
        rows.append([f"{st} wins, Day → Night"] + [f"{pct(d[n])} → " + bold(pct(nt[n]), st == "Scientist") for n in counts])
    best = {n: max(F[f"night.night.board.{b}.wins"][n] for b in BOARDS) for n in counts}
    for b in ("Halikarnassos", "Alexandria", "Olympia"):
        w, p = F[f"night.night.board.{b}.wins"], F[f"night.night.board.{b}.points"]
        rows.append([f"{b} Night wins (pts)"] + [f"{bold(pct(w[n]), w[n] == best[n])} ({num(p[n])})" for n in counts])
    return table(fmt.count_header(counts), rows)


FIELDS = ("self", "tuned", "heuristic", "greedy")
FIELD_LABEL = {"self": "self-play", "tuned": "vs `tuned`", "heuristic": "vs `heuristic`", "greedy": "vs `greedy`", "champion": "vs `champion`"}


def weaker(F, n=5):
    """y5's style share and wins against each field at one count (its most common style in bold), then its overall result and the field's science."""
    rows = []
    top = {o: max(F[f"vs.{o}.{st}.share"][n] for st in fmt.STYLES) for o in FIELDS}
    for st in fmt.STYLES:
        shares = {o: F[f"vs.{o}.{st}.share"][n] for o in FIELDS}
        rows.append([st] + [bold(f"{pct(shares[o])}: {pct(F[f'vs.{o}.{st}.wins'][n])}", shares[o] == top[o]) for o in FIELDS])
    rows.append(["y5's wins, pts"] + [f"{pct(F[f'vs.{o}.wins'][n])}, {num(F[f'vs.{o}.points'][n])}" for o in FIELDS])
    rows.append(["opponents: scientists, greens per seat"] + [f"{pct(F[f'vs.{o}.field.science'][n])}, {num(F[f'vs.{o}.field.greens'][n])}" for o in FIELDS])
    return table([f"y5's style: share: wins ({n}p, even {fmt.even(n)})"] + [f"{FIELD_LABEL[o]}" for o in FIELDS], rows)


FIELD_KEYS = ("military", "treasury", "wonder", "civilian", "science", "commercial")


def fields(F, n=5):
    """y5's points by source against each field at one count, the field's mean, and y5's margin."""
    order = ("self", "champion", "tuned", "heuristic", "greedy")
    top = {k: max(F[f"fields.{o}.{k}"][n] for o in order) for k in FIELD_KEYS}
    low = {k: min(F[f"fields.{o}.{k}"][n] for o in order) for k in FIELD_KEYS}
    rows = []
    for o in order:
        label = "y5 (self-play)" if o == "self" else ("`champion` (an older net)" if o == "champion" else f"`{o}`")
        cells = [bold(num(F[f"fields.{o}.{k}"][n]), F[f"fields.{o}.{k}"][n] in (top[k], low[k]) and k in ("military", "treasury", "science", "commercial")) for k in FIELD_KEYS]
        rows.append([label] + cells + [num(F[f"fields.{o}.total"][n]), num(F[f"fields.{o}.field"][n]), fmt.sgn(F[f"fields.{o}.margin"][n])])
    return table(["field", "military", "coins", "wonder", "blue", "science", "commerce + guilds", "total", "field's mean",
                  "y5's margin over the best other seat"], rows)


MIXED_FIELD = "tuned,heuristic,greedy,champion"


def run(F, key, n=5):
    """'wins, points' of one arena run (arena-results.txt via rep_arena.py)."""
    return f"{pct(F[f'arena.{key}.wins'][n])}, {num(F[f'arena.{key}.points'][n])}"


def bot_scale(F):
    """The rule bot and a reference agent against `tuned` and y5, 3p / 5p / 7p (2,000 deals each)."""
    rows = [["`tuned` (our best hand-written agent)"] + [bold(run(F, "PlaybookBot vs tuned 2000", n) + " pts", True) for n in ODD],
            ["`heuristic` against `tuned`, for scale"] + [run(F, "heuristic vs tuned 2000", n) for n in ODD],
            ["y5"] + [run(F, "PlaybookBot vs y5 2000", n) + " pts" for n in ODD],
            ["`tuned` against y5, for scale"] + [run(F, "tuned vs y5 2000", n) for n in ODD]]
    return table(fmt.count_header(ODD, "bot against: wins, points"), rows)


# Each ablation removes one rule from PlaybookBot; the rule numbers are the "Thirteen rules" above.
ABLATIONS = (("NoStage", "stage values (a stage only as a last resort)", "8, 12"),
             ("NoPointsIII", "count points in Age III (use the card list)", "10"),
             ("NoResource", "resources before shields in Age I (both halves)", "7"),
             ("NoBrownBonus", "build the double or first brown (brown half)", "7"),
             ("NoBoughtRed", "skip a red that needs a neighbour's goods (red half)", "7"),
             ("NoFirstBrown", "the first single brown (doubles only)", "7"),
             ("NoLane", "the lane (one card list for all)", "1, 5"),
             ("NoCost", "coin cost of a purchase", "—"),
             ("NoScarceBrown", "Age II double brown nobody near makes", "—"),
             ("NoCaravansery", "open Age II with Caravansery", "9"),
             ("NoWarLate", "war points count less while the war can change", "10"),
             ("NoLastPickStage", "a stage on the age's last pick", "12"),
             ("NoKeepUp", "a red when a neighbour has as many shields", "7"),
             ("NoMilitary", "the whole shield-gap rule", "7"),
             ("NoGrowth", "Age III cards that count cards still to come", "10"),
             ("NoChain", "chain bonus", "—"))
ABLATION_FIELDS = ("y5", "tuned")


def ablation_loss(F, bot):
    """Points the bot loses without one rule, summed over y5 and `tuned` (5p, 2,000 deals each)."""
    return sum(F[f"arena.PlaybookBot vs {o} 2000.points"][5] - F[f"arena.{bot} vs {o} 2000.points"][5] for o in ABLATION_FIELDS)


def ablations(F):
    """PlaybookBot with one rule removed, 5p, ranked by the points it loses (2,000 shared deals per field)."""
    def cell(bot, field):
        delta = F[f"arena.{bot} vs {field} 2000.points"][5] - F[f"arena.PlaybookBot vs {field} 2000.points"][5]
        return f"{fmt.sgn(delta)} pts, {pct(F[f'arena.{bot} vs {field} 2000.wins'][5])}"
    ranked = sorted(ABLATIONS, key=lambda b: -ablation_loss(F, b[0]))
    rows = [[bold(label, ablation_loss(F, bot) >= 2), rule] + [cell(bot, o) for o in ABLATION_FIELDS] for bot, label, rule in ranked]
    return table(["removed", "rule", "against y5: points, wins (even 20%)", "against `tuned`: points, wins"], rows)


# The first rule bot (V1 in arena-results.txt), before rule 7 and the Age III count.
RULE_BOTS = (("GuildValueV1", "full playbook + guild rule"), ("PlaybookBotV1", "playbook without the guild rule"),
             ("NoStageV1", "no stage values"), ("NoLaneV1", "no lane choice"), ("NeverScienceV1", "never play science"),
             ("ReadTableV1", "science only if no neighbour has 2+ greens"))
RULE_FIELDS = ("y5", "champion", "tuned", "heuristic", "greedy", MIXED_FIELD)


def rule_fields(F):
    """Each rule bot against each 5p field: points and wins (1,000 deals; the no-stage and no-lane rows use 400 against y5)."""
    def cell(bot, field):
        for deals in (1000, 400):
            key = f"{bot} vs {field} {deals}"
            if f"arena.{key}.points" in F:
                text = f"{num(F[f'arena.{key}.points'][5])}, {pct(F[f'arena.{key}.wins'][5])}"
                return bold(text, bot == "NeverScienceV1" and field != MIXED_FIELD)
        return "—"
    rows = [[label] + [cell(bot, field) for field in RULE_FIELDS] for bot, label in RULE_BOTS]
    return table(["bot: points, wins (5p, even 20%)", "y5", "`champion`", "`tuned`", "`heuristic`", "`greedy`", "mixed"], rows)


def gain(F, bot, base, field, deals=1000):
    """Points the bot scores above its base bot against one 5p field."""
    return F[f"arena.{bot} vs {field} {deals}.points"][5] - F[f"arena.{base} vs {field} {deals}.points"][5]


MIXED_PAIRS = ("strong + strong", "strong + tuned", "greedy + strong", "tuned + tuned", "heuristic + tuned", "greedy + tuned", "greedy + greedy")


def _mixed_cell(F, tag, pair, field):
    key = f"mixed.{tag}.pair.{pair}.{field}"
    return F[key] if key in F else None


def mixed_pairs(F):
    """y5 at 3p and 7p mixed tables in a fixed seat rotation, by its two neighbours ('strong' = y5 or `champion`)."""
    rows = []
    for pair in MIXED_PAIRS:
        label = " + ".join(f"`{p}`" if p != "strong" else p for p in pair.split(" + "))
        result = [("—" if _mixed_cell(F, t, pair, "wins") is None else
                   f"{pct(_mixed_cell(F, t, pair, 'wins'))}, {num(_mixed_cell(F, t, pair, 'points'))}") for t in ("3", "7")]
        science = " / ".join("—" if _mixed_cell(F, t, pair, "science") is None else pct(_mixed_cell(F, t, pair, "science")) for t in ("3", "7"))
        military = " / ".join("—" if _mixed_cell(F, t, pair, "military") is None else fmt.sgn(_mixed_cell(F, t, pair, "military")) for t in ("3", "7"))
        rows.append([label, *result, science, military])
    return table(["y5's neighbours", "3p: wins (even 33%), pts", "7p: wins (even 14%), pts", "y5 science share (3p / 7p)", "y5 military points (3p / 7p)"], rows)


def mixed_random(F):
    """y5 at 5p mixed tables with every seat drawn at random, by its two neighbours, sorted by y5's wins."""
    pairs = [k[len("mixed.r5.pair."):-len(".wins")] for k in F if k.startswith("mixed.r5.pair.") and k.endswith(".wins")]
    pairs.sort(key=lambda p: F[f"mixed.r5.pair.{p}.wins"])
    sci = [F[f"mixed.r5.pair.{p}.science"] for p in pairs]
    mil = [F[f"mixed.r5.pair.{p}.military"] for p in pairs]
    rows = []
    for p in pairs:
        s, m = F[f"mixed.r5.pair.{p}.science"], F[f"mixed.r5.pair.{p}.military"]
        label = " + ".join(f"`{x}`" if x != "strong" else x for x in p.split(" + "))
        rows.append([label, f"{pct(F[f'mixed.r5.pair.{p}.wins'])}, {num(F[f'mixed.r5.pair.{p}.points'])}",
                     bold(pct(s), s in (max(sci), min(sci))), bold(fmt.sgn(m), m in (max(mil), min(mil)))])
    return table(["y5's neighbours at 5p", "wins (even 20%), pts", "science", "military"], rows)


NETWORKS = ("rollout", "ppo-v1", "r1-a", "s1b-td")
STYLE_BOTS = ("civic", "merchant", "guild", "wonder", "banker", "buyer", "chainer", "denier")
POOR_BOTS = tuple(f"{b}-poor" for b in ("science", "military") + STYLE_BOTS)


def mixed2_field(F):
    """Each agent's points per seat in the fully mixed field, 3p / 5p / 7p (a range for a group of agents)."""
    groups = (("y5 (the other copies)", ("y5",)), ("`champion`", ("champion",)), ("the other four networks", NETWORKS),
              ("science bot", ("science",)), ("`tuned`", ("tuned",)), ("the other eight full-strength style bots", STYLE_BOTS),
              ("`heuristic`", ("heuristic",)), ("military bot", ("military",)), ("poor style bots", POOR_BOTS),
              ("`greedy`", ("greedy",)), ("`random`", ("random",)))
    rows = [[label] + [span([F[f"mixed2.agent.{a}.points"][n] for a in agents]) for n in ODD] for label, agents in groups]
    return table(["agent: points per seat", "3p", "5p", "7p"], rows)


def mixed2_styles(F):
    """y5's styles in the fully mixed field: share, wins and points per count (best win rate in bold)."""
    best = {n: max(F[f"mixed2.y5.{st}.wins"][n] for st in fmt.STYLES) for n in ODD}
    rows = [[st] + [f"{pct(F[f'mixed2.y5.{st}.share'][n])}: " + bold(pct(F[f"mixed2.y5.{st}.wins"][n]), F[f"mixed2.y5.{st}.wins"][n] == best[n])
                    + f", {num(F[f'mixed2.y5.{st}.points'][n])}" for n in ODD] for st in fmt.STYLES]
    return table(fmt.count_header(ODD, "y5's style: share: wins, pts"), rows)


NEIGHBOURS = (("y5", "another y5", "the strongest opponent"), ("champion", "`champion`", ""),
              ("military", "military bot", "military {}"), ("tuned", "`tuned`", ""), ("science", "science bot", "science {}"),
              ("random", "`random`", ""))


def mixed2_neighbours(F):
    """y5's wins and points with an agent on at least one side, and what changes for y5."""
    rows = []
    for agent, label, note in NEIGHBOURS:
        cells = [f"{pct(F[f'mixed2.nb.{agent}.wins'][n])}, {num(F[f'mixed2.nb.{agent}.points'][n])}" for n in ODD]
        if agent == "military":
            note = "military " + " / ".join(fmt.sgn(F["mixed2.nb.military.military"][n]) for n in ODD)
        if agent == "science":
            note = "science " + " / ".join(pct(F["mixed2.nb.science.science"][n]) for n in ODD)
        rows.append([label, *cells, note])
    rows.append(["any neighbour (y5's average)"] + [f"{pct(F['mixed2.y5.wins'][n])}, {num(F['mixed2.y5.points'][n])}" for n in ODD] + [""])
    return table(fmt.count_header(ODD, "neighbour: y5's wins, pts") + ["what changes for y5"], rows)


def mixed2_agents(F, prefix="mixed2.nb."):
    """Every agent seen as a neighbour in the fully mixed field."""
    return sorted({k[len(prefix):].rsplit(".", 1)[0] for k in F if k.startswith(prefix)})


def one(d):
    """The value of a fact saved under a single sample size (n is the sample, not a player count)."""
    assert len(d) == 1, d
    return next(iter(d.values()))


def clusters(F):
    """The cluster names rep_mixclust.py chose, best-scoring first."""
    names = {k.split(".")[2] for k in F if k.startswith("mixclust.cluster.")}
    return sorted(names, key=lambda c: -one(F[f"mixclust.cluster.{c}.points"]))


def mixed_clusters(F):
    """The style clusters of the mixed tables: share of seats, results, and y5's results inside each."""
    rows = [[c, pct(one(F[f"mixclust.cluster.{c}.share"])), pct(one(F[f"mixclust.cluster.{c}.wins"])),
             pct(one(F[f"mixclust.cluster.{c}.even"])), num(one(F[f"mixclust.cluster.{c}.points"])),
             f"{pct(one(F[f'mixclust.within.y5.{c}.wins']))}, {num(one(F[f'mixclust.within.y5.{c}.points']))}"]
            for c in clusters(F)]
    return table(["cluster", "share of seats", "wins", "even share", "points", "y5 in it: wins, points"], rows)


def crowding(F):
    """y5's results by how many neighbours play in y5's own cluster, 3p / 5p / 7p."""
    labels = ("no neighbour", "one neighbour", "both neighbours")
    rows = [[labels[k]] + [f"{pct(F[f'mixclust.crowd.{k}.wins'][n])}, {num(F[f'mixclust.crowd.{k}.points'][n])} (n={F[f'mixclust.crowd.{k}.seats'][n]:,})"
                           for n in ODD] for k in range(3)]
    return table(fmt.count_header(ODD, "neighbours in y5's cluster: wins, points"), rows)


FIT_MODELS = (("bot", "rule bot (`PlaybookBot`)"), ("count", "counting scorer (points, coins, stage)"),
              ("full", "full scorer (`FitBot`)"), ("full-winners", "full scorer, winning seats only"),
              ("full-by-count", "full scorer, own weights per count"))


def fit_agreement(F):
    """Held-out share of decisions where each scorer picks what y5 picked."""
    rows = [[label] + [pct(F[f"fit.agree.{m}"][n]) for n in fmt.ALL_COUNTS] for m, label in FIT_MODELS]
    return table(["picks what y5 picks"] + [f"{n}p" for n in fmt.ALL_COUNTS], rows)


def fit_arena(F):
    """V1 rule bots, counting scorer and fitted scorer against y5 (3p 300, 5p 1,000, 7p 600 deals) and `tuned` (5p 1,000),
    then today's PlaybookBot (2,000 deals everywhere)."""
    def cell(bot, field, n):
        deals = 2000 if bot == "PlaybookBot" else {3: 300, 5: 1000, 7: 600}[n] if field == "y5" else 1000
        key = f"{bot} vs {field} {deals}"
        return run(F, key, n) if f"arena.{key}.points" in F else "—"
    bots = (("PlaybookBotV1", "first rule bot (V1)"), ("GuildValueV1", "V1 + guild rule"), ("BrownFirstV1", "+ brown rules (`BrownFirst`)"),
            ("CountBot", "counting scorer"), ("FitBot", "full scorer (`FitBot`)"),
            ("PlaybookBot", "today's `PlaybookBot` (2,000 deals)"))
    rows = [[label] + [cell(b, "y5", n) for n in ODD] + [cell(b, "tuned", 5)] for b, label in bots]
    return table(["bot: wins, points"] + [f"vs y5, {n}p" for n in ODD] + ["vs `tuned`, 5p"], rows)


FIT_FEATURES = ("priority", "resources", "red", "green", "purple", "blue", "points now", "science points now",
                "war points now", "coins to neighbours", "chain build", "discard", "stage", "stage on last pick")
FIT_COLUMNS = (("I", "all"), ("II", "science"), ("II", "military"), ("III", "science"), ("III", "military"))


def fit_weights(F):
    """A readable slice of FitBot's weights: per age and lane, in logit units per unit of the feature."""
    rows = [[f] + [fmt.sgn(F[f"fit.w.full.{a}.{lane}.{f}"], 2) for a, lane in FIT_COLUMNS] for f in FIT_FEATURES]
    return table(["feature"] + [f"{a}, {lane}" for a, lane in FIT_COLUMNS], rows)


STRONG_AGENTS = ("y5", "champion", "rollout", "ppo-v1")
OLDER_NETS = ("r1-a", "s1b-td")
LANE_BOTS = ("science", "military", "civic", "merchant", "guild")
HABIT_BOTS = ("wonder", "banker", "buyer", "chainer", "denier")


def board_clusters(F):
    """y5's cluster by board at the fully mixed tables (rep_mixclust.py), each row summing to 100%."""
    names = clusters(F)
    rows = []
    for board in sorted(BOARDS):
        shares = [one(F[f"mixclust.board.{board}.{c}"]) for c in names]
        rows.append([board] + [bold(pct(s), s == max(shares)) for s in shares])
    return table(["board"] + names, rows)


def avoidance(F):
    """Share of y5's games in each cluster with and without a neighbour who ends in it."""
    rows = [[c, pct(one(F[f"mixclust.avoid.{c}.without"])), pct(one(F[f"mixclust.avoid.{c}.with"]))] for c in clusters(F)]
    return table(["cluster", "no neighbour in it", "a neighbour in it"], rows)
