## Caveats

- **Self-play, Day sides.** Unless a table says otherwise, every number is
  y5 against copies of itself. Against humans, who are weaker and play
  differently, the best lane shifts (see *Adapting*). The Night and
  opponent tables come from separate 1,500–2,000-deal runs, so their Day
  baselines differ slightly from the main data.
- **End states are partly selection.** "Scientists with 8+ greens win
  {{ pcts(F["rules.sci_final.8+.wins"]) }}" mixes good play with good deals. The decision trees and the table of
  reds by shield gap describe what y5 *does* in a state; the win rates of
  styles describe where its games *end up*.
- **Denial is correlational.** The receiver's lane is its final lane, so a
  scientist downstream is partly one that was passed greens.
- **Styles are rules, not clusters.** [strategy.md](strategy.md) Part 8
  used k-means and has different shares. The rules here are stable across
  counts and easy to apply at the table.
- **Halikarnassos' discard-pile builds** are left out of the per-age card
  statistics. They are free builds from the discard pile, not picks from
  the hand.
- **The rule bot is small.** One bot with hand-set weights. Its gap to y5
  says how much the playbook misses, not that
  {{ num(mean([F["general.points"][n] for n in ODD]) - mean(at(F["arena.PlaybookBot vs y5 2000.points"], ODD)), 0) }} points are out of reach.

## Updating and checking this guide

No number in this guide is typed by hand. The scripts live in
[`python/playbook/`](../python/playbook/) and the data in
`data/playbook/` (set `PLAYBOOK_DATA` to use another directory). The
raw game records (`*.pkl.gz`, `*.npz`) are gitignored; the facts, the
printouts and `arena-results.txt` are small and kept. Run everything from `python/` with
`PYTHONPATH=.:playbook uv run python playbook/SCRIPT.py`. The guide's
sources are `python/playbook/doc/part1.md`, `notes.md` (the per-count
intros) and `tail.md`, and `cheat.md` for the cheat sheet; edit those,
never the files in `docs/`.

1. **Collect.** Each collector plays y5 (`paths.Y5_PATH`) through
   `benchmark.opponent_agent`. To study another model, for example y5 with
   search on molab, change that one path and rerun.
   - `collect2.py N DEALS day d-N.pkl.gz`: every decision of y5 self-play
     (3,000 / 2,000 / 1,500 / 1,200 / 1,000 deals at 3–7p). Most reports
     read these.
   - `collect.py N DEALS SIDES OPPONENT c-N-SIDES-OPPONENT.pkl.gz`: final
     tableaux only, for Night sides, the double pairs and y5 in one seat
     against `tuned`, `heuristic`, `greedy` or `champion`.
   - `collect_mixed.py N DEALS mixed-N.pkl.gz [random]` and
     `collect_mixed2.py N DEALS mix2-N.pkl.gz` (the 30-agent fully mixed
     tables).
   - `collect_fit.py N DEALS FIRST_DEAL fit-N.pkl.gz`: every y5 decision
     with the features of each legal move (`pick_features.py`); `fit-N`
     from deal 20000, the held-out `fit-hold-N` from deal 30000.
   - `arena_one.py CANDIDATE FIELD PLAYERS DEALS >> arena-results.txt`:
     one rule-bot or agent run against a field. Append, never overwrite;
     `rep_arena.py` reads every line.
2. **Report.** Each `rep_*.py` prints one topic (its docstring says what)
   and saves the numbers the guide quotes as `data/playbook/facts/REPORT.json`
   (`facts.py`). Save the printout as `out-TOPIC.txt` so a later run can be
   diffed against it. `rep_rules.py` holds the numbers behind the thirteen
   rules and the per-count intros.
3. **Regenerate.** `rep_trees.py N > out-trees-N.txt` and
   `gen_md.py N > sec-N.md` (in the data directory) write each count's
   section; `bt_dump.py` refits the card strengths the rule bot uses, and
   `fit_scorer.py > out-fit.txt` refits `FitBot`'s weights
   (`fit-weights.json`) after either changes.
4. **Build.** `gen_doc.py` fills every double-braced expression in the three sources from
   the facts (`fmt.py` has the formatting helpers, `doc_tables.py` the
   tables), reflows the text and writes `docs/play-like-y5.md` and
   `docs/play-like-y5-cheatsheet.md`.
   - A missing fact stops the build and names the report to rerun.
   - Each comparison in the prose ("science scores the most", "below the
     even share") sits next to a `check(condition, "claim")` template that
     tests it on the new data. A failed check stops the build and quotes
     the claim. Fix the sentence, not the check, unless the check was
     wrong.
   - The build lists every paragraph whose text changed. Reread those: a
     number can move without breaking a check and still change what the
     sentence should say.

Every run is seeded by deal, so the same data reproduces the same guide.
