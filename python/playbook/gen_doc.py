"""Assemble docs/play-like-y5.md from part1.md, notes.md, sec-N.md and the 5p pick trees,
and docs/play-like-y5-cheatsheet.md from cheat.md.

usage (from python/): PYTHONPATH=.:playbook uv run python playbook/gen_doc.py
The hand-written parts are templates: every number comes from the facts the reports saved (facts.py,
fmt.py). The build fails on a missing fact or a failed check, and lists the paragraphs whose text
changed since the last build so their prose can be reread.
"""
import re
import sys

import facts
import fmt
from paths import DATA, HERE, REPO

T = DATA
OUT = REPO / "docs" / "play-like-y5.md"
CHEAT_OUT = REPO / "docs" / "play-like-y5-cheatsheet.md"
NAMES = {3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven"}

FACTS = facts.load_all()
failures = []


def template(name):
    text, failed = fmt.render(open(HERE / "doc" / name).read(), FACTS, name)
    failures.extend(failed)
    return text


notes = {}
for block in template("notes.md").split("@@")[1:]:
    head, body = block.split("\n", 1)
    notes[int(head)] = body.strip()

parts = [template("part1.md").rstrip(), "", "## Part 2: Player count by player count", "",
         "Each section opens with what is special at that count, then y5's numbers: styles and where",
         "their points come from, cards per age, a turn-by-turn script, card priorities, boards,",
         "doubles, the science pay-off, wonder timing, and decision trees fitted to y5's choices.", ""]
for n in range(3, 8):
    sec = open(f"{T}/sec-{n}.md").read()
    sec = "\n".join(l for l in sec.splitlines() if not l.startswith("<!--")).strip()
    parts += [f"### {NAMES[n]} players", "", notes[n], "", sec, ""]

trees = open(f"{T}/out-trees-5.txt").read().splitlines()
start = next(i for i, l in enumerate(trees) if l.startswith("### The pick in Age I"))
scores = [re.search(r"accuracy (\d+)% \(majority class (\d+)%\)", l) for l in trees[start:]]
accuracy, majority = ([int(m.group(k)) for m in scores if m] for k in (1, 2))
assert accuracy, "no tree accuracies in out-trees-5.txt"
span = lambda xs: f"{min(xs)}–{max(xs)}%"
pick = "\n".join(re.sub(r"^### ", "#### ", l) for l in trees[start:]).strip()
parts += ["## Appendix: y5's pick trees at 5 players", "",
          "CART trees fitted to the *colour* y5 picks (or stage, or discard) from what is in the hand.",
          "\"Cheapest red price\" is the coins the cheapest red in the hand would cost; a colour that",
          "is not in the hand, or cannot be built, counts as 99. So \"cheapest red price ≤ 2\" reads",
          "\"a red you can build for 2 coins or less\". Leaves show y5's own split and the sample size.",
          f"Accuracy is modest ({span(accuracy)} against a {span(majority)} majority class): the trees are the skeleton of",
          "y5's choices, not the whole of them.", "", pick, ""]
parts += [template("tail.md").rstrip(), ""]
cheat = template("cheat.md").rstrip() + "\n"
if failures:
    sys.exit("checks failed; the prose no longer matches the data:\n  " + "\n  ".join(failures))
before = set(OUT.read_text().split("\n\n")) if OUT.exists() else set()
text = fmt.reflow("\n".join(parts))
changed = [p for p in text.split("\n\n") if p.strip() and p not in before]
OUT.write_text(text)
print(OUT, text.count("\n") + 1, "lines;", len(changed), "paragraphs changed since the last build")
for p in changed[:60]:
    print("  ~", p.strip().splitlines()[0][:100])
CHEAT_OUT.write_text(fmt.reflow(cheat))
print(CHEAT_OUT, cheat.count("\n"), "lines")
