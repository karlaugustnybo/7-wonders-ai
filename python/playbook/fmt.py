"""Formatting helpers and the template renderer for the playbook's hand-written prose.

Templates write {{ expression }} with F (all facts, see facts.py) and the helpers below in scope.
{{ check(condition, "what the prose claims") }} renders as nothing and fails the build when the
condition stops holding, so a sentence like "science scores the most" is re-tested on every build.

Win rates are always shares of games won (ties for first count as wins). Per-count values print as
"48 / 35 / 26%" in 3p…7p order, followed by "(3p / 5p / 7p)" when not every count is present.
"""
import re
import textwrap

ALL_COUNTS = (3, 4, 5, 6, 7)
TEMPLATE = re.compile(r"\{\{(.+?)\}\}", re.S)
# A line holding only a check disappears with its newline, so checks can sit above the prose they guard.
CHECK_LINE = re.compile(r"^[ \t]*\{\{(\s*check\(.+?)\}\}[ \t]*\n", re.M)


def pct(x):
    return f"{x:.0%}"


def num(x, digits=1):
    return f"{x:,.{digits}f}"


def sgn(x, digits=1):
    """A signed number with a typographic minus, as the prose writes it."""
    return f"{x:+.{digits}f}".replace("-", "−")


def even(n):
    """The even share of wins at an n-player table."""
    return pct(1 / n)


def _label(d):
    counts = tuple(sorted(d))
    return "" if counts == ALL_COUNTS else " (" + " / ".join(f"{n}p" for n in counts) + ")"


def pcts(d):
    """A per-count dict of shares as '48 / 35 / 26%' plus a count label when not all five; None prints '—'."""
    return " / ".join("—" if d[n] is None else f"{d[n] * 100:.0f}" for n in sorted(d)) + "%" + _label(d)


def nums(d, digits=1):
    return " / ".join(num(d[n], digits) for n in sorted(d)) + _label(d)


ODD = (3, 5, 7)
STYLES = ("Scientist", "Guild builder", "Civic soldier", "Merchant soldier")


def _values(xs):
    """The numbers in a list or per-count dict; None marks a cell with too few cases and is skipped."""
    values = list(xs.values()) if isinstance(xs, dict) else list(xs)
    return [x for x in values if x is not None]


def at(d, counts=ALL_COUNTS):
    """The values of a per-count dict at the given counts, skipping counts it lacks."""
    return [d[n] for n in counts if n in d]


def span(xs, digits=1):
    """'low–high' of numbers; one value when they round the same, '—' when there are none."""
    values = _values(xs)
    if not values:
        return "—"
    low, high = num(min(values), digits), num(max(values), digits)
    return low if low == high else f"{low}–{high}"


def spanpct(xs):
    values = _values(xs)
    if not values:
        return "—"
    low, high = f"{min(values) * 100:.0f}", f"{max(values) * 100:.0f}"
    return f"{low}%" if low == high else f"{low}–{high}%"


def mean(xs):
    values = _values(xs)
    return sum(values) / len(values)


class Facts(dict):
    def __missing__(self, key):
        raise KeyError(f"no fact {key!r}: rerun the report that saves it (see facts.py)")


def render(text, facts, source):
    """Fill every {{ }} in `text`; return the text and the failed checks."""
    failures = []

    def check(condition, claim):
        if not condition:
            failures.append(f"{source}: {claim}")
        return ""

    import doc_tables  # Imported here because doc_tables builds on this module.

    scope = {"F": Facts(facts), "T": doc_tables, "table": table, "bold": bold, "pct": pct, "num": num, "sgn": sgn, "even": even, "pcts": pcts, "nums": nums,
             "span": span, "spanpct": spanpct, "at": at, "mean": mean, "ODD": ODD, "ALL": ALL_COUNTS,
             "STYLES": STYLES, "all": all, "any": any, "set": set, "sorted": sorted, "len": len, "round": round, "check": check, "max": max, "min": min, "abs": abs, "sum": sum}

    def fill(match):
        expression = " ".join(match.group(1).split())
        try:
            return str(eval(expression, scope))
        except Exception as error:
            raise SystemExit(f"{source}: {{{{ {expression} }}}} failed: {error}") from error

    text = CHECK_LINE.sub(lambda match: fill(match) and "", text)
    return TEMPLATE.sub(fill, text), failures


def table(header, rows):
    """A markdown table from a header list and row lists (cells already formatted)."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def count_header(counts, first=""):
    """Column headers '3p (even 33%)' for a table of win rates."""
    return [first] + [f"{n}p (even {even(n)})" for n in counts]


def bold(text, condition):
    return f"**{text}**" if condition else text


WIDTH = 80
LIST_ITEM = re.compile(r"^(\s*)([-*]|\d+\.) ")


def reflow(text):
    """Rewrap prose paragraphs and list items to WIDTH columns, so filled-in numbers leave no ragged lines.

    Tables, headings, code blocks, quotes and HTML stay as written. A paragraph is a run of non-blank
    lines; inside it, a line that starts a list item begins a new block wrapped with a hanging indent.
    """
    out = []
    in_code = False
    trailing = text[len(text.rstrip("\n")):]
    for paragraph in text.rstrip("\n").split("\n\n"):
        lines = paragraph.split("\n")
        if paragraph.lstrip().startswith("```") or in_code:
            in_code ^= paragraph.count("```") % 2 == 1
            out.append(paragraph)
            continue
        if any(line.lstrip().startswith(("|", "#", ">", "<", "    ")) for line in lines if line.strip()):
            out.append(paragraph)
            continue
        out.append("\n".join(_reflow_blocks(lines)))
    return "\n\n".join(out) + trailing


def _reflow_blocks(lines):
    blocks = []
    for line in lines:
        if LIST_ITEM.match(line) or not blocks:
            blocks.append([line])
        else:
            blocks[-1].append(line)
    wrapped = []
    for block in blocks:
        match = LIST_ITEM.match(block[0])
        first = match.group(0) if match else re.match(r"^\s*", block[0]).group(0)
        rest = " " * len(first) if match else first
        words = " ".join(line.strip() for line in block).split()
        if match:
            words = words[1:]  # The list marker is already in `first`.
        wrapped.extend(textwrap.wrap(" ".join(words), WIDTH, initial_indent=first, subsequent_indent=rest,
                                     break_long_words=False, break_on_hyphens=False))
    return wrapped
