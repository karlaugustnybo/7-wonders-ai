# Play like y5

y5 (`checkpoints_hub/y5-heavy-forks/best.pt`) is our strongest network. This
is a playbook for a human who wants to play the way it does: general rules
first, then one section per player count with the numbers behind them.

Everything here comes from y5 playing itself on Day sides. That is
{{ nums(F["general.deals"], 0) }} deals at 3 / 4 / 5 / 6 / 7 players, logging every
decision (hand, what was affordable at what price, the move, and both
neighbours' state). [strategy.md](strategy.md) compares y5 with top human
players and explains *why* it plays this way; this file is the *how*.

How to read the numbers:

- **Wins** is the share of games a group of seats won (a shared first place
  counts). Compare it with the even share, one game in n: 33% at 3p, 25% at
  4p, 20% at 5p, 17% at 6p and 14% at 7p. A 5p group that wins 40% wins
  twice its share. For a group of 300 seats the standard error is about
  {{ num(100 * (1/3 * 2/3 / 300) ** 0.5, 0) }} percentage points at 3p and
  {{ num(100 * (1/7 * 6/7 / 300) ** 0.5, 0) }} at 7p; for the style and lane
  groups (thousands of seats) about 1.
- **Five numbers** joined by slashes, like 37 / 32 / 24 / 19 / 17%, are
  3p / 4p / 5p / 6p / 7p; fewer carry a label. — marks a cell with too few
  seats.
- **Points** are the average final score; y5 self-play averages
  {{ span(F["general.points"], 0) }}.
- **Lanes**: *science* = 4+ greens at the end; *military* = 2+ reds,
  otherwise; *neither* = the rest.
- **Styles** split the finished tableau with four rules a human can apply:
  **Scientist** 4+ greens; else **Guild builder** 2+ purples; else **Civic
  soldier** blues ≥ yellows; else **Merchant soldier**. (strategy.md Part 8
  used k-means instead; the groups are similar but the shares differ.)
- **Doubles** are the Age I either/or resource cards: Timber Yard, Clay Pit,
  Excavation, Forest Cave, Tree Farm, Mine.
- Win rates of end states mix cause and effect: a scientist with 8 greens
  won partly *because* the deal let it reach 8. Read them as "where y5's
  good games end up", not as pure causal effects.

## Part 1: The general playbook

### The game in one paragraph

*Source: `rep_script.py`, `rep_general.py` on the self-play decisions.*

y5 decides its lane by the end of Age I and almost never changes it. In Age I
it takes a double or a grey, then either greens (scientist) or reds and
browns (everyone else). In Age II it takes its two or three best cards
early: greens for the scientist, Caravansery and Stables for the others. It
then builds wonder stages on the last two or three picks. In Age III it
takes its point cards: greens, big blues, or guilds and Arena/Lighthouse.
The final pick is a stage or a discard. It never builds a wonder stage in
Age I unless it is Alexandria, and it almost never hate-builds. It denies
cards by burying them under its stages.

### Thirteen rules

*Source: `rep_rules.py` and the reports named in the sections below.*

1. **Pick a lane from the board and the first hand.** Halikarnassos,
   Ephesos and Babylon go science unless the first hand offers a double;
   every other board fights. This one decision is worth
   {{ num(F["arena.PlaybookBot vs y5 2000.points"][5] - F["arena.NoLane vs y5 2000.points"][5]) }} points a game to
   the rule bot below. The trees in each count section show y5's exact
   split.
2. **Commit by the end of Age I.** With two greens after Age I, y5 finishes
   a scientist {{ spanpct(F["rules.greens_I.2.scientist"]) }} of the time and wins {{ pcts(F["rules.greens_I.2.wins"]) }}
   ({{ span(F["rules.greens_I.2.points"]) }} points). One green is the trap: {{ pcts(F["rules.greens_I.1.wins"]) }}
   ({{ span(F["rules.greens_I.1.points"]) }} points), below the even share at every count and below
   no greens at all. Three or more: {{ pcts(F["rules.greens_I.3+.wins"]) }} ({{ span(F["rules.greens_I.3+.points"]) }} points).
{{ check(all(F["rules.greens_I.1.wins"][n] < 1 / n for n in ALL), "one green after Age I wins below even") }}
{{ check(all(F["rules.greens_I.1.wins"][n] < F["rules.greens_I.0.wins"][n] for n in ALL), "one green is worse than none") }}
{{ check(all(F["rules.greens_I.2.wins"][n] > 1 / n for n in ALL), "two greens win above even") }}
{{ check(all(F["rules.greens_I.3+.wins"][n] > F["rules.greens_I.2.wins"][n] for n in ALL), "three greens beat two") }}
3. **Science is all or nothing.** Scientists who reach 8+ greens win
   {{ pcts(F["rules.sci_final.8+.wins"]) }} ({{ span(F["rules.sci_final.8+.points"]) }} points); with 4–6 greens they win
   {{ pcts(F["rules.sci_final.4-6.wins"]) }} ({{ span(F["rules.sci_final.4-6.points"]) }} points), below the even share. If you
   cannot see a route to 8 greens, don't start.
{{ check(all(F["rules.sci_final.8+.wins"][n] > 1.5 / n for n in ALL), "8+ greens win well above even") }}
{{ check(all(F["rules.sci_final.4-6.wins"][n] < 1 / n for n in ALL), "4-6 greens win below even") }}
4. **One scientist per neighbourhood.** A guild builder between two
   scientists wins {{ pcts(F["direction.Guild builder.both.wins"]) }} ({{ span(F["direction.Guild builder.both.points"]) }} points), more than twice
   the even share. The only scientist at the table wins
   {{ pcts(F["rules.sci_table.1.wins"]) }}; a second scientist cuts each to {{ pcts(F["rules.sci_table.2.wins"]) }}.
{{ check(all(F["direction.Guild builder.both.wins"][n] > 2 / n for n in ALL), "guild builder between two scientists wins over twice even") }}
{{ check(all(F["rules.sci_table.2.wins"][n] < F["rules.sci_table.1.wins"][n] for n in (3, 4, 5, 6)), "a second scientist cuts the win rate") }}
5. **Doubles make a soldier or a guild builder.** With 2+ doubles after
   Age I, the guild builder wins {{ pcts(F["rules.doubles_I.2+.Guild builder.wins"]) }} ({{ span(F["rules.doubles_I.2+.Guild builder.points"]) }} points),
   the best style from that start. With no double the scientist is the best
   style ({{ pcts(F["rules.doubles_I.0.Scientist.wins"]) }}) and every other style wins below the
   even share.
{{ check(all(F["rules.doubles_I.2+.Guild builder.wins"][n] == max(F[f"rules.doubles_I.2+.{st}.wins"][n] for st in STYLES if F[f"rules.doubles_I.2+.{st}.wins"][n] is not None) for n in ALL), "guild builder is the best style with 2+ doubles") }}
{{ check(all(F["rules.doubles_I.0.Scientist.wins"][n] == max(F[f"rules.doubles_I.0.{st}.wins"][n] for st in STYLES) for n in ALL), "scientist is the best style with no double") }}
{{ check(all(F[f"rules.doubles_I.0.{st}.wins"][n] < 1 / n for st in STYLES[1:] for n in ALL), "other styles win below even with no double") }}
6. **Two double holders side by side both fight, and both lose.** See
   [the neighbour section](#neighbours-and-the-table).
7. **Doubles first, and resources before shields, in Age I.** With a double
   brown in hand y5 builds a brown {{ pct(F["brown.offer.double.y5"]) }} of the time, whatever else is on offer.
   A single brown is just a card: with none built yet and only singles on
   offer, y5 builds one {{ pct(F["brown.offer.first single.y5"]) }} of the time. Against a red it is different.
   When the hand offers both a red and a brown that y5 can build, it takes
   the brown {{ spanpct(F["brown.y5"]) }} of the time: a double brown {{ pct(F["brown.owned.no brown yet.double on offer.y5"]) }} of the time before its
   first brown and {{ pct(F["brown.owned.one brown.double on offer.y5"]) }} after it, its first single brown {{ pct(F["brown.owned.no brown yet.single only.y5"]) }}, and a brown over a
   red it would have to buy from a neighbour {{ pct(F["brown.red.bought.y5"]) }}. Otherwise, with a brown
   already built, no double on offer and a free red, it takes the red (the
   brown only {{ pct(F["brown.rest.y5"]) }}).
   Then **fight only to stay level, and stop when you are ahead.** y5's soldiers
   build an affordable red {{ spanpct(at(F["parts.red.I.-2..-1.military"])) }} of the time in Age I when 1–2 shields
   behind their stronger neighbour, and {{ spanpct(at(F["parts.red.I.0.military"])) }} when level. With 3+
   shields ahead in Age II they take it only {{ spanpct(at(F["parts.red.II.≥+3.military"])) }} of the time.
{{ check(min(at(F["parts.red.I.-2..-1.military"])) > max(at(F["parts.red.I.0.military"])), "soldiers build reds more when behind than level") }}
{{ check(min(F["brown.y5"][n] for n in ALL) > 0.5, "y5 takes the brown over the red in most Age I choices") }}
{{ check(F["brown.offer.double.y5"] > 0.8 and F["brown.offer.first single.y5"] < 0.4, "a double is nearly always built, a first single brown rarely") }}
{{ check(min(F[f"brown.{s}.y5"] for s in ("owned.no brown yet.double on offer", "owned.one brown.double on offer", "owned.no brown yet.single only", "red.bought")) > 0.7, "each brown rule holds 70%+ of the time") }}
{{ check(F["brown.rest.y5"] < 0.2, "otherwise y5 takes the red") }}
{{ check(max(at(F["parts.red.II.≥+3.military"])) < 0.25, "soldiers rarely build reds 3+ ahead") }}
8. **Age II is the wonder age.** Every board builds most of its stages in
   Age II ({{ span([F[f"parts.stages.{b}.II"][n] for b in T.BOARDS for n in ALL]) }} per seat), on the *last* picks: the final pick of Age II
   is a stage {{ spanpct([F["cards.II.last"][n]["wonder"] for n in ALL]) }} of the time. Only Alexandria starts in Age I.
{{ check(all(F["cards.II.last"][n]["wonder"] > 0.5 for n in ALL), "the last Age II pick is usually a stage") }}
9. **Age II opens with Caravansery** (the first pick
   {{ spanpct([F["cards.II.first"][n]["Caravansery"] for n in ALL]) }} of the time, taken {{ spanpct([F["cards.II.all.take"][n]["Caravansery"] for n in ALL]) }} of the time when affordable,
   {{ spanpct([F["cards.II.military.take"][n]["Caravansery"] for n in ALL]) }} by soldiers). Then Stables. A scientist opens Age II with Dispensary,
   Laboratory, School or Library.
{{ check(all(max(F["cards.II.first"][n], key=F["cards.II.first"][n].get) == "Caravansery" for n in ALL), "Caravansery is the most common first Age II pick") }}
{{ check(all(set(F["cards.II.science.ranked"][n][:4]) <= {"Dispensary", "Laboratory", "School", "Library", "Courthouse"} for n in ALL), "scientists rank the Age II greens first") }}
10. **Age III is for points: count them.** Add up what each move scores
    right now (the card's points, the science and war points it adds, three
    coins to a point) and take the largest. y5's pick is worth the most points
    now in {{ spanpct(at(F["disagree.III.top.y5"])) }} of its Age III decisions. Greens obey the count like
    everything else: a scientist offered a green takes it {{ pct(F["disagree.III.green.ahead.y5"]) }} of the time when it
    adds 2+ points more than the best other card, {{ pct(F["disagree.III.green.level.y5"]) }} when they are within a
    point, and {{ pct(F["disagree.III.green.behind.y5"]) }} when another card scores 2+ more. So scientists still
    take greens ({{ span(F["general.Scientist.III.green"]) }} in Age III), civic soldiers Senate, Pantheon, Palace,
    Gardens, Town Hall, guild builders 2+ guilds (Builders, Philosophers,
    Decorators, Shipowners), merchant soldiers Arena, Ludus, Lighthouse:
    those are the cards that score most for each.
{{ check(F["disagree.III.green.ahead.y5"] > 0.8 and F["disagree.III.green.behind.y5"] < 0.35, "greens follow the point count") }}
{{ check(min(at(F["disagree.III.top.y5"])) > 0.55, "y5 takes the top-points move in most Age III decisions") }}
11. **Bury what the next player needs.** When y5 builds a stage or discards
    from a hand holding a green, it buries the green
    {{ spanpct(F["denial.II.buries_green.scientist"]) }} of the time in Age II if the player it passes to is a
    scientist, against {{ spanpct(F["denial.II.buries_green.other"]) }} otherwise.
{{ check(all(F["denial.II.buries_green.scientist"][n] > F["denial.II.buries_green.other"][n] + 0.2 for n in ALL), "y5 buries greens far more when the receiver is a scientist") }}
12. **End with a stage or a discard, not a weak card.** The last Age III
    pick is a discard {{ spanpct([F["cards.III.last"][n]["discard"] for n in ALL]) }} of the time and a stage
    {{ spanpct([F["cards.III.last"][n]["wonder"] for n in ALL]) }} of the time. Discarding pays 3 coins (a point) and
    denies the card.
13. **Play the lane the table leaves open.** Against `tuned`, which plays
    science in {{ spanpct(at(F["vs.tuned.field.science"], ODD)) }} of its seats, y5's science share falls from
    {{ spanpct(at(F["vs.self.Scientist.share"], ODD)) }} to {{ spanpct(at(F["vs.tuned.Scientist.share"], ODD)) }} and it builds the guilds that score off its
    neighbours. At mixed tables it plays science in
    {{ spanpct([F[f"mixed.{t}.pair.strong + strong.science"] for t in ("3", "7", "r5")]) }} of games between two strong neighbours and {{ spanpct([F[f"mixed.{t}.pair.tuned + tuned.science"] for t in ("7", "r5")]) }}
    between two `tuned`, and its war points climb from {{ sgn(F["mixed.r5.pair.strong + strong.military"]) }} to {{ sgn(F["mixed.r5.pair.greedy + greedy.military"]) }} as
    its neighbours get weaker (see
    [Adapting](#adapting-night-sides-and-weaker-tables)).

### A decision tree for a human

*Source: summarises the sections below; the splits come from `rep_trees.py`.*

```
OPENING (Age I, pick 1)
├─ Board is Halikarnassos, Ephesos or Babylon?
│  ├─ no double in hand ............ SCIENCE: take a grey (Press/Glassworks/Loom) or a green
│  └─ double in hand ............... take the double; decide after pick 3
└─ Other board (Alexandria: either)
   ├─ double in hand ............... take it ({{ spanpct([F["cards.I.all.take"][n]["Timber Yard"] for n in ALL]) }} for Timber Yard) → SOLDIER
   └─ no double .................... take Lumber Yard / Ore Vein, or a green if both
                                     neighbours already took doubles

END OF AGE I: count your greens and doubles
├─ 2+ greens ....................... SCIENTIST. Never take reds again unless free.
├─ 1 green, a neighbour has 2+ ..... abandon science; play soldier
├─ 2+ doubles ...................... GUILD BUILDER: browns done, plan 2 guilds
├─ 1 double ........................ SOLDIER: keep level on shields, then blues or yellows
└─ nothing ......................... soldier; you will need trading posts

EVERY PICK (in this order)
1. A free chain build of your lane's colour → take it.
2. Age I: a double brown → take it. Never buy resources for a red.
3. Your lane's best affordable card (the priority lists per count) → take it,
   unless it costs more than about 4 coins to neighbours.
4. Soldier and 1–2 shields behind a neighbour (Age I–II) → take a red.
5. 3+ shields ahead → don't take a red.
6. Age II, last two or three picks → build a stage; bury the card the
   player you pass to wants (greens to a scientist, reds to a soldier).
7. Nothing good and no stage → discard for 3 coins.
8. Age III → the move worth the most points now (three coins a point);
   guilds, greens and blues are all counted the same way.
9. At 3–5p, of two cards you want, take the one that won't come back
   (doubles, Pantheon, Caravansery) and wait for the one that will
   (Glassworks, Press, Age II greys, Age III reds).

READ THE TABLE (any time)
├─ A neighbour collects greens ..... 3p, or it takes every green: stay out of science;
│                                    5–7p against an equal: keep going ({{ spanpct([F[f"direction.Scientist.{k}.wins"][n] for k in ("feeder", "fed") for n in (5, 6, 7)]) }} wins,
│                                    even 14–20%)
{{ check(all(F[f"direction.Scientist.{k}.wins"][n] > 1 / n for k in ("feeder", "fed") for n in (5, 6, 7)), "a scientist next to another still wins above even at 5-7p") }}
{{ check(all(F[f"direction.Scientist.{k}.wins"][3] < 1 / 3 for k in ("feeder", "fed")), "at 3p a scientist next to another loses") }}
├─ A neighbour never fights ........ take the cheap reds: that war is free
└─ Neighbour is Rhodos or Olympia .. expect to lose that war; score elsewhere
```

### Lanes and styles at every count

*Source: `rep_general.py`.*

{{ F["general.table.styles"] }}

{{ check(all(F["general.Scientist.wins"][n] == max(F[f"general.{st}.wins"][n] for st in ("Scientist", "Guild builder", "Civic soldier", "Merchant soldier")) for n in (3, 4, 5)), "science is the best style at 3-5p") }}
{{ check(all(F["general.Guild builder.wins"][n] >= F["general.Scientist.wins"][n] - 0.01 for n in (6, 7)), "guild builder matches science at 6-7p") }}
{{ check(all(F["general.Merchant soldier.wins"][n] == min(F[f"general.{st}.wins"][n] for st in ("Scientist", "Guild builder", "Civic soldier", "Merchant soldier")) for n in (3, 4, 5, 6, 7)), "merchant soldier is the worst style everywhere") }}
Science is the best lane at 3–5 players. At 6–7 it is matched by the guild
builder, because a big table has more scientists (two or three) splitting
the greens. The merchant soldier is the worst style at every count. y5
lands there when the soldier plan lacks resources, so treat it as a
fallback, not a plan.

### How many cards of each kind, per age

*Source: `rep_general.py`; card values `rep_percard.py`.*

Averages per seat at 5 players (the other counts are in their sections and
differ by at most {{ num(F["general.per_age.spread_max"]) }} card in any cell):

{{ F["general.table.per_age_5p"] }}

A 5p scientist ends with about {{ num(F["general.Scientist.final.green"][5]) }}
greens, {{ num(F["general.Scientist.final.grey"][5]) }} greys and
{{ num(F["general.Scientist.final.brown"][5]) }} browns. It buys the rest from
its neighbours ({{ num(F["general.Scientist.III.bought"][5]) }} cards for
{{ num(F["general.Scientist.III.paid"][5], 0) }} coins in Age III). Every other
style builds about {{ span([F[f"general.{st}.final.brown"][5] for st in ("Guild builder", "Civic soldier", "Merchant soldier")], 0) }}
browns, nearly all in Age I, and spends Age II on stages.
{{ check(all(F[f"general.{st}.I.brown"][5] / F[f"general.{st}.final.brown"][5] > 0.7 for st in ("Guild builder", "Civic soldier", "Merchant soldier")), "non-scientists build their browns in Age I") }}
{{ check(all(F[f"general.{st}.II.stage"][5] == max(F[f"general.{st}.II.{c}"][5] for c in ("brown", "grey", "blue", "green", "red", "yellow", "stage")) for st in ("Guild builder", "Civic soldier", "Merchant soldier")), "non-scientists spend Age II on stages") }}

**What one card is worth at the end.** Each scoring source divided by
the cards that feed it, over all three ages (3p / 5p / 7p, every style):

| | blue | scientist's green | soldier's red | stage |
|---|---|---|---|---|
| points per card | {{ span([F[f"percard.{st}.blue"][n] for st in STYLES for n in ODD]) }} | {{ span(at(F["percard.Scientist.green"])) }} | {{ span([F[f"percard.{st}.red"][n] for st in ("Civic soldier", "Merchant soldier") for n in ODD]) }} | {{ span([F[f"percard.{st}.stage"][n] for st in STYLES for n in ODD]) }} |

{{ check(abs(mean([F[f"percard.{st}.blue"][n] for st in STYLES for n in ODD]) - mean(at(F["percard.Scientist.green"]))) < 0.5, "a blue and a scientist's green are worth about the same") }}
{{ check(max(at(F["percard.Scientist.stage"])) < min(F[f"percard.{st}.stage"][n] for st in STYLES[1:] for n in ODD), "scientists' stages are worth less than other styles'") }}
{{ check(all(F[f"percard.Scientist.Babylon.share"][n] + F[f"percard.Scientist.Halikarnassos.share"][n] > 1.5 * 2 / 7 for n in ODD), "scientists sit on Babylon and Halikarnassos well above their share") }}
{{ check(all(F[f"percard.{st}.Gizah.stage"][5] == max(F[f"percard.{st}.{b}.stage"][5] for b in T.BOARDS) for st in STYLES[1:]), "Gizah's stages pay the most") }}
A blue and a scientist's green are worth about the same,
{{ num(mean([F[f"percard.{st}.blue"][n] for st in STYLES for n in ODD]), 0) }} points
each. A red is worth
{{ num(mean([F[f"percard.{st}.red"][n] for st in ("Civic soldier", "Merchant soldier") for n in ODD]), 0) }}
net (military points include the defeat tokens). A stage counts only its
printed points here. Scientists' stages average less
({{ span(at(F["percard.Scientist.stage"])) }} against
{{ span([F[f"percard.{st}.stage"][n] for st in STYLES[1:] for n in ODD]) }}) because
scientists crowd onto Babylon and Halikarnassos
({{ pct(F["percard.Scientist.Babylon.share"][5] + F["percard.Scientist.Halikarnassos.share"][5]) }}
of 5p scientists, against {{ pct(2 / 7) }} if every board were equally likely), whose middle stage gives a
science symbol or a discard build instead of points
({{ num(F["percard.Scientist.Babylon.stage"][5]) }} and
{{ num(F["percard.Scientist.Halikarnassos.stage"][5]) }} points per stage for 5p
scientists there). Gizah's stages pay the most:
{{ span([F[f"percard.{st}.Gizah.stage"][5] for st in STYLES[1:]]) }} points each at 5p.

### The first pick

*Source: `rep_opening.py`.*

The first card of the game is usually a resource, and it already says a
lot about the lane (share of seats, then their wins and points, then the
share that ends as a scientist, over all five counts):

{{ T.opening(F) }}

{{ check(min(at(F["opening.grey.scientist"])) > 0.75, "a grey opening ends scientist most of the time") }}
{{ check(all(F["opening.double.share"][n] == max(F[f"opening.{k}.share"][n] for k in ("double", "grey", "brown", "green", "blue", "yellow", "red")) for n in ALL), "a double is the most common first pick") }}
A grey first pick is a science opening: the greens are paid with papyrus,
glass and loom, and {{ spanpct(at(F["opening.grey.scientist"])) }} of seats that
open with a grey end with 4+ greens. A double opening keeps every lane open.
Opening with a blue, yellow or red is rare and usually means the hand had
nothing better.

{{ check(all(F["opening.both.double.share"][n] > 0.7 for n in ALL), "y5 takes the double over the green") }}
When a green and a double are both buildable on pick 1
({{ spanpct(at(F["opening.both.share"])) }} of seats), y5 takes the double
{{ spanpct(at(F["opening.both.double.share"])) }} of the time. The few greens it
takes instead win {{ pcts(F["opening.both.green.wins"]) }} of their games at
3–7p, against {{ pcts(F["opening.both.double.wins"]) }} for the doubles, and with
{{ span([F["opening.both.green.share"][n] * F["opening.both.share"][n] * F["general.seats"][n] for n in ALL], 0) }}
seats per count that difference is noise. There is no clear "right" answer
there: it's a lane decision, settled by board and neighbours (rules 1–5),
not by the first card.

### Science

*Source: `rep_parts.py` (Science), `rep_green.py`, `rep_cards.py`.*

{{ check(set(F["cards.I.science.ranked"][5][:3]) == {"Scriptorium", "Workshop", "Apothecary"}, "the three Age I greens top the 5p science list") }}
{{ check(set(F["cards.II.science.ranked"][5][:4]) == {"Dispensary", "Laboratory", "School", "Library"}, "the four Age II greens top the 5p science list") }}
{{ check(set(F["cards.III.science.ranked"][5][:6]) == {"Study", "Academy", "Observatory", "Lodge", "University", "Scientists Guild"}, "the Age III greens and the Scientists Guild top the 5p science list") }}
{{ check(all(F["parts.science.shapes_top2"][n][0] == [3, 2, 2] for n in ALL), "(3,2,2) is the most common final shape") }}
- **Timing.** The first green comes on Age I pick 1–3 in
  {{ spanpct(at(F["parts.science.first_green_by_pick3"])) }} of science seats.
  Greens after Age I / II / III: {{ span(at(F["parts.science.greens.I"])) }} /
  {{ span(at(F["parts.science.greens.II"])) }} / {{ span(at(F["parts.science.greens.III"])) }}.
- **Greys first.** Scientists end Age I with {{ span(at(F["parts.science.greys_after_I"])) }}
  greys, other seats with {{ span(at(F["parts.others.greys_after_I"])) }}. Press,
  Glassworks and Loom are the scientist's usual first pick; the greens follow
  because the scientist can then afford them.
- **Cards.** Age I: Scriptorium, Workshop, Apothecary. Age II: Dispensary,
  Laboratory, School, Library (taken
  {{ spanpct([F["cards.II.science.take"][5][c] for c in ("Dispensary", "Laboratory", "School", "Library")]) }}
  of the time when affordable at 5p). Age III: Study, Academy, Observatory,
  Lodge, University, plus the Scientists Guild
  ({{ spanpct([F["cards.III.science.take"][5][c] for c in ("Study", "Academy", "Observatory", "Lodge", "University", "Scientists Guild")]) }}
  at 5p).
- **Shapes.** The commonest final is (3,2,2), then (3,3,2) or (3,2,1): about
  {{ span(at(F["parts.science.sets"])) }} complete sets and
  {{ span(at(F["parts.science.points"]), 0) }} science points. Winners average
  {{ span(at(F["parts.science.points_winners"]), 0) }}.
- **Military.** Scientists end with {{ span(at(F["parts.science.shields.III"])) }}
  shields and lose {{ span([-x for x in at(F["parts.science.military_points"])]) }}
  points of war. They do not fight back.
- **What the next green is worth.** A green adds (new count)² − (old
  count)² points, plus 7 when it completes a set. With (2,2,1), a second
  tablet adds 3+7 = 10; a third compass when you have (2,1,1) adds 5. y5's
  take rate when a green is affordable, by what the best one adds right
  now (`rep_green.py`, 3p / 5p / 7p; "scientists" = seats that end with 4+
  greens; empty cells have under 80 cases):

{{ T.green_take(F) }}

{{ check(min(F[f"green.scientists.{a}.3–4"][n] for a in ("I", "II") for n in ODD) > 0.85, "scientists take nearly every green worth 3+ in Ages I-II") }}
{{ check(max(at(F["green.scientists.III.1–2"], ODD)) < 0.6, "in Age III scientists take only about half the small greens") }}
{{ check(max(at(F["green.others.II.1–2"], ODD) + at(F["green.others.III.1–2"], ODD)) < 0.05, "non-scientists almost never take a first green") }}
  In Ages I and II a scientist takes nearly every green worth 3 or more, because each one
  makes the later ones bigger. In Age III, with few picks left, it takes
  only about half of the small ones and passes
  {{ spanpct([1 - x for x in at(F["green.scientists.III.9–10"], ODD)]) }} of the
  9–10-point greens. When it passes an affordable green in Age III it takes
  a blue ({{ spanpct([F["green.scientists.III.instead"][n]["blue"] for n in ODD]) }}),
  another guild ({{ spanpct([F["green.scientists.III.instead"][n]["purple"] for n in ODD]) }}),
  a yellow ({{ spanpct([F["green.scientists.III.instead"][n]["yellow"] for n in ODD]) }}),
  the Scientists Guild ({{ spanpct([F["green.scientists.III.instead"][n]["Scientists Guild"] for n in ODD]) }},
  a wildcard often worth as much) or a stage
  ({{ spanpct([F["green.scientists.III.instead"][n]["wonder"] for n in ODD]) }}).
  Non-scientists take a green almost only when it's worth 3–4 points (their
  second or third green), not to deny.

### Military

*Source: `rep_parts.py` (Military), `rep_shields.py`.*

{{ T.soldier_wars(F) }}

{{ check(all(F["parts.war.III.by3"][n] > F["parts.war.III.win"][n] for n in ALL), "Age III wins are mostly big wins") }}
The soldier lane averages {{ sgn(min(at(F["parts.military.military_points"]))) }} to
{{ sgn(max(at(F["parts.military.military_points"]))) }} military points. When the
soldier wins an Age III war it usually wins by a lot. The extra reds come from
Age II (Stables, Archery Range, Walls, Training Ground), when the shields per
card double.

Chance of building a red, given one is affordable, by shields minus the
stronger neighbour (soldiers / scientists, range over 3–7p; — means under
30 cases):

{{ T.red_by_gap(F) }}

{{ check(min(at(F["parts.red.I.-2..-1.military"])) > 0.75, "a soldier behind in Age I almost always catches up") }}
{{ check(max(at(F["parts.red.III.0.military"])) < 0.35, "y5 rarely builds reds in Age III") }}
Read: in Age I a soldier who is behind almost always catches up. In Age III
y5 rarely builds reds at all (Arena and Ludus are yellow). The Age III wars
are decided by the Age II lead.

**How many shields win a war.** The chance of beating one neighbour,
by your total shields at the end of the age (y5 tables; 3p / 5p / 7p; bold
is the first total that wins 80% everywhere):

{{ T.shields_win(F) }}

So {{ T.first_safe(F, "I") }} shields win most Age I wars,
{{ T.first_safe(F, "II") }} win four in five Age II wars, and an Age III war
is a coin flip at 4–5 shields and safe only at {{ T.first_safe(F, "III") }} or
more. Ties (no tokens either way) end {{ spanpct(at(F["shields.I.ties"], (5, 7))) }}
of Age I wars at 5–7p and {{ pct(F["shields.I.ties"][3]) }} at 3p, but only
{{ spanpct(at(F["shields.II.ties"], ODD) + at(F["shields.III.ties"], ODD)) }} of later ones.
{{ check(all(0.4 <= F["shields.III.4"][n] <= 0.65 and 0.4 <= F["shields.III.5"][n] <= 0.65 for n in (5, 7)), "an Age III war is a coin flip at 4-5 shields (5-7p)") }}

### Wonders

*Source: `rep_parts.py` (Wonder stages), `rep_stage.py`, `rep_halik.py`.*

{{ T.wonders(F) }}

{{ check(all(F[f"parts.stages.{b}.II"][n] > F[f"parts.stages.{b}.I"][n] + F[f"parts.stages.{b}.III"][n] for b in T.BOARDS for n in ALL), "every board builds most stages in Age II") }}
{{ check(all(F["parts.stages.Alexandria.I"][n] == max(F[f"parts.stages.{b}.I"][n] for b in T.BOARDS) for n in ALL), "Alexandria builds the most Age I stages") }}
{{ check(all(max(F["cards.buried.II.wonder"][n], key=F["cards.buried.II.wonder"][n].get) == "brown" for n in ODD), "Age II stages bury browns most") }}
{{ check(all("green" in sorted(F["cards.buried.II.wonder"][n], key=F["cards.buried.II.wonder"][n].get)[-3:] for n in ODD), "greens are among the top three buried in Age II") }}
{{ check(all(set(sorted(F["cards.buried.III.wonder"][n], key=F["cards.buried.III.wonder"][n].get)[-2:]) == {"red", "green"} for n in (5, 7)), "Age III stages bury reds and greens at 5-7p") }}
{{ check(set(sorted(F["cards.buried.III.wonder"][3], key=F["cards.buried.III.wonder"][3].get)[-2:]) == {"purple", "green"}, "Age III stages bury greens and guilds at 3p") }}
(3p, 5p and 7p; stages built per age per seat.) The stage card is chosen to
deny. In Age II y5 buries mostly browns
({{ spanpct([F["cards.buried.II.wonder"][n]["brown"] for n in ODD]) }} of stage
cards) and greens ({{ spanpct([F["cards.buried.II.wonder"][n]["green"] for n in ODD]) }}).
In Age III it buries reds and greens at 5–7p
({{ spanpct([F["cards.buried.III.wonder"][n]["red"] for n in (5, 7)]) }} and
{{ spanpct([F["cards.buried.III.wonder"][n]["green"] for n in (5, 7)]) }}), the cards
a soldier or scientist downstream would take; at 3p it buries greens
({{ pct(F["cards.buried.III.wonder"][3]["green"]) }}) and guilds
({{ pct(F["cards.buried.III.wonder"][3]["purple"]) }}).

**When to build a stage.** How often y5 builds a stage when it can (3p,
5p, 7p):

{{ T.stage_by_pick(F) }}

{{ T.stage_by_price(F) }}

{{ check(all(F["stage.II.built1"][n] > 1.5 * F["stage.II.built0"][n] for n in ODD), "a second stage is built much more readily than a first") }}
So: in Age I, build a stage only if it costs nothing (most Age I stages
cost 4+ coins in purchases when they are possible at all). In Age II, the
stage takes over from pick 4–5 on. A free stage is built about half the
time, and once one stage is up y5 builds the next far more readily
({{ spanpct(at(F["stage.II.built1"], ODD)) }} against
{{ spanpct(at(F["stage.II.built0"], ODD)) }} with none). In Age III, the stage
is mostly the last-pick alternative to a discard.

{{ check(F["halik.colours"][3]["blue"] == max(F["halik.colours"][3].values()), "at 3p the pile pick is mostly a blue") }}
{{ check(all(set(F["halik.top_cards"][n][:2]) == {"Scriptorium", "Workshop"} for n in (5, 7)), "Scriptorium and Workshop top the pile at 5-7p") }}
{{ check(F["halik.Scientist.green"][3] < F["halik.Scientist.green"][5] < F["halik.Scientist.green"][7], "scientists take more greens from the pile at bigger tables") }}
**What Halikarnassos takes from the discard pile.** Of the free
discard-pile builds we can identify (those whose pile still holds an
earlier age's cards, {{ span(at(F["halik.builds"]), 0) }} per count), a
Halikarnassos scientist takes a green {{ pct(F["halik.Scientist.green"][3]) }} of
the time at 3p, {{ pct(F["halik.Scientist.green"][5]) }} at 5p and
{{ pct(F["halik.Scientist.green"][7]) }} at 7p; other Halikarnassos styles take a
green {{ spanpct([F[f"halik.{st}.green"][n] for st in STYLES[1:] for n in ODD]) }} of
the time. At 3p, where few greens get discarded, the pick is mostly a blue
({{ pct(F["halik.colours"][3]["blue"]) }} of all pile builds: Baths, Statue,
Theater, Aqueduct, Temple). At 5–7p the top cards are Scriptorium and
Workshop, the greens a scientist needs and the other seats discarded. The
pile offers a median of {{ num(F["halik.options_median"][3], 0) }} (3p),
{{ num(F["halik.options_median"][5], 0) }} (5p) or
{{ num(F["halik.options_median"][7], 0) }} (7p) buildable cards.

### Economy

*Source: `rep_parts.py` (Economy), `rep_endcoins.py`.*

{{ check(all(F[f"parts.coins.{st}.{a}"][3] < F[f"parts.coins.{st}.{a}"][5] for st in STYLES for a in ("I", "II", "III")), "every style is poorer at 3p than at 5p") }}
- **Coins rise as the game goes on.** At 5p scientists hold
  {{ " / ".join(num(F[f"parts.coins.Scientist.{a}"][5]) for a in ("I", "II", "III")) }}
  coins at the end of each age; merchant soldiers
  {{ " / ".join(num(F[f"parts.coins.Merchant soldier.{a}"][5]) for a in ("I", "II", "III")) }}.
  At 3p every style holds fewer coins at the end of every age.
{{ check(all(abs(F[f"parts.paid.{a}.left"][n] - F[f"parts.paid.{a}.right"][n]) < 0.3 for a in ("I", "II", "III") for n in ALL), "y5 pays both sides about equally") }}
- **Buying from neighbours** grows from {{ span(at(F["parts.paid.I.per_neighbour"])) }}
  coins per neighbour in Age I to {{ span(at(F["parts.paid.II.per_neighbour"])) }} in
  Age II and {{ span(at(F["parts.paid.III.per_neighbour"])) }} in Age III (per seat, 3–7p).
  y5 pays both sides about equally; it does not prefer the cheaper neighbour much.
{{ check(F["parts.trading_post_age_I"][3] > max(at(F["parts.trading_post_age_I"], (4, 5, 6, 7))), "trading posts are commonest at 3p") }}
- **Trading posts** are built by the end of Age I in {{ pct(F["parts.trading_post_age_I"][3]) }}
  of seats at 3p, {{ spanpct(at(F["parts.trading_post_age_I"], (4, 5, 6, 7))) }} at 4–7p.
{{ check(F["parts.coins_after_II_atleast10.wins"][3] < 1 / 3 + 0.02, "10+ coins after Age II is no edge at 3p") }}
{{ check(all(F["parts.coins_after_II_atleast10.wins"][n] > 1.1 / n for n in (5, 6, 7)), "10+ coins after Age II is an edge at 5-7p") }}
- **Coins after Age II**: seats with 10+ coins ({{ pcts(F["parts.coins_after_II_atleast10.share"]) }}
  of seats at 3–7p) win {{ pcts(F["parts.coins_after_II_atleast10.wins"]) }} (even
  33 / 25 / 20 / 17 / 14%). That is no edge at 3p and a clear one at 5–7p: money
  matters more at big tables because there is more to buy.
{{ check(all(F["endcoins.rank1"][n] > F["endcoins.rank4"][n] for n in (5, 7)) and F["endcoins.rank1"][3] > F["endcoins.rank3"][3], "winners finish with the most coins") }}
{{ check(all(F["endcoins.left4.wins"][n] > 1 / n for n in (5, 7)), "12+ coins at the end wins above the even share (5-7p)") }}
{{ check(all(F["endcoins.left0.wins"][n] < 0.7 / n for n in (5, 7)), "0-2 coins at the end wins well below the even share (5-7p)") }}
- **Coins left at the end are not waste.** Winners finish with the most:
  {{ num(F["endcoins.rank1"][3]) }} coins at 3p (last place {{ num(F["endcoins.rank3"][3]) }}),
  {{ num(F["endcoins.rank1"][5]) }} at 5p and {{ num(F["endcoins.rank1"][7]) }} at 7p
  (4th and below {{ num(F["endcoins.rank4"][5]) }} and {{ num(F["endcoins.rank4"][7]) }}).
  At 5p and 7p, {{ pcts({n: F["endcoins.left4.share"][n] for n in (5, 7)}) }} of seats end
  with 12+ coins and win {{ pcts({n: F["endcoins.left4.wins"][n] for n in (5, 7)}) }} (even
  20 / 14%); the {{ pcts({n: F["endcoins.left0.share"][n] for n in (5, 7)}) }} who end with
  0–2 win {{ pcts({n: F["endcoins.left0.wins"][n] for n in (5, 7)}) }}. Every 3 coins is a
  point, and a full purse in Age III means you bought what you needed. Don't
  spend coins just to empty them.

### Neighbours and the table

*Source: `rep_pairs.py` (on `collect.py` data), `rep_parts.py` (Neighbours), `rep_denial.py`, `rep_direction.py`, `rep_endcoins.py`.*

**Two neighbours with a double, side by side** ({{ num(min(at(F["pairs.deals"])), 0) }}
deals per count from `collect.py`, `rep_pairs.py`; "outer seats" are the other
neighbours of the pair):

{{ T.pairs(F) }}

{{ check(all(F["pairs.both_military.share"][n] > 0.4 for n in ALL), "a second double holder usually fights too") }}
{{ check(all(F["pairs.military+military.wins"][n] < 1 / n for n in ALL), "a pair that both fight both lose") }}
{{ check(F["pairs.military+military.outer_science.wins"][4] > 1.2 * F["pairs.scientists.wins"][4], "the scientist next to a fighting pair wins clearly more at 4p") }}
{{ check(all(F["pairs.military+military.outer_science.wins"][n] > F["pairs.scientists.wins"][n] + 0.015 for n in (3, 5)), "the scientist next to a fighting pair wins more at 3p and 5p") }}
{{ check(all(abs(F["pairs.military+military.outer_science.wins"][n] - F["pairs.scientists.wins"][n]) < 0.015 for n in (6, 7)), "at 6-7p the scientist next to a fighting pair wins about as much as any scientist") }}
{{ check(all(F["pairs.military+science.wins"][n] > 1.2 / n for n in ALL), "a split pair wins above the even share") }}
So yes: even when the neighbour is also fighting, y5 fights. The pair reaches
{{ span(at(F["pairs.military+military.shields_III"])) }} shields each by Age III,
{{ span(at(F["pairs.military+military.shield_gap_III"])) }} apart. Each still scores
{{ span(at(F["pairs.military+military.military"]), 0) }} military points, mostly against its *other*
neighbour, but the shields cost the picks that would have scored elsewhere,
and both lose (wins {{ pcts(F["pairs.military+military.wins"]) }}, below the even share;
{{ span(at(F["pairs.military+military.points"]), 0) }} points). The scientist next to them
wins more than scientists overall at 3–5p, by far the most at 4p; at 6–7p,
no more than any scientist. The better human play
for the second double holder is to split: take science or guilds and let the
neighbour arm alone (a split pair wins {{ pcts(F["pairs.military+science.wins"]) }},
{{ span(at(F["pairs.military+science.points"])) }} points).

**Scientists per table** (style counts; each cell is the share of tables,
then how often those scientists win):

{{ T.sci_per_table(F) }}

{{ check(all(F["parts.sci_per_table.1.wins"][n] > 2 * F["parts.sci_per_table.2.wins"][n] for n in ALL), "a lone scientist wins far more than one of two") }}
{{ check(all(F["parts.sci_per_table.1.wins"][n] > 2.2 / n for n in (4, 5, 6, 7)), "a lone scientist wins more than twice the even share at 4-7p") }}
{{ check(F["parts.sci_per_table.2.wins"][3] < 0.5 / 3 and F["parts.sci_per_table.2.wins"][4] < 0.85 / 4, "two scientists win below the even share at 3-4p") }}
{{ check(all(0.85 / n < F["parts.sci_per_table.2.wins"][n] < 1.45 / n for n in (5, 6, 7)), "two scientists win around the even share at 5-7p") }}
A lone scientist wins {{ pcts(F["parts.sci_per_table.1.wins"]) }} of its games, more
than twice the even share from 4p up. With a second scientist each wins
{{ pcts(F["parts.sci_per_table.2.wins"]) }}: around the even share at 5–7p, below it
at 4p and far below at 3p. Count the greens your neighbours
take in Age I before committing.

**Which side the scientist sits on.** Hands go left in Ages I and III, so
the neighbour on your right passes to you in two ages of three, and you
pass to the one on your left. With exactly one scientist neighbour
(`rep_direction.py`):

{{ T.direction(F) }}

{{ check(all(F["direction.Scientist.feeder.wins"][n] > F["direction.Scientist.fed.wins"][n] for n in T.BIG), "a scientist does better with the other scientist on its right (5-7p)") }}
{{ check(all(F["direction.other.feeder.wins"][n] > F["direction.other.fed.wins"][n] + 0.02 for n in (6, 7)), "non-scientists do better downstream of a scientist at 6-7p") }}
{{ check(abs(F["direction.other.feeder.wins"][5] - F["direction.other.fed.wins"][5]) < 0.02, "at 5p the side makes no difference for non-scientists") }}
{{ check(all(F[f"direction.Scientist.{k}.wins"][n] >= 0.95 / n for k in ("feeder", "fed") for n in T.BIG), "two scientists side by side both win at least about the even share at 5-7p") }}
{{ check(all(abs(F["direction.Scientist.feeder.science"][n] - F["direction.Scientist.fed.science"][n]) < 1.5 for n in T.BIG), "the downstream scientist's science points are about the same") }}
A scientist does better with the other scientist on its right, at each of
5–7p. For everyone else the scientist on the right is worth
{{ span([(F["direction.other.feeder.wins"][n] - F["direction.other.fed.wins"][n]) * 100 for n in (6, 7)], 0) }}
percentage points of wins at 6–7p, and nothing at 5p. Two scientists side by
side are not a problem at 5–7p: both win at least about the even share
({{ spanpct([F[f"direction.Scientist.{k}.wins"][n] for k in ("feeder", "fed") for n in T.BIG]) }},
against {{ T._wins_big(F["direction.Scientist.neither.wins"]) }} at 5p / 6p / 7p for scientists with no
scientist neighbour). The downstream one does better, but not through
science: its science points are about the same
(5p / 6p / 7p: {{ " / ".join(num(F["direction.Scientist.feeder.science"][n]) for n in T.BIG) }}
against {{ " / ".join(num(F["direction.Scientist.fed.science"][n]) for n in T.BIG) }}). At 3p the pair
is a disaster (wins {{ pct(F["direction.Scientist.feeder.wins"][3]) }} and
{{ pct(F["direction.Scientist.fed.wins"][3]) }}, even 33%) and at 4p it is below even
({{ pct(F["direction.Scientist.feeder.wins"][4]) }} and {{ pct(F["direction.Scientist.fed.wins"][4]) }},
against {{ pct(F["direction.Scientist.neither.wins"][4]) }} alone; even 25%).
{{ check(F["direction.Scientist.feeder.wins"][3] < 0.15 and F["direction.Scientist.fed.wins"][3] < 0.15, "two scientists side by side are a disaster at 3p") }}

The same split over every seat and every neighbour style (`rep_direction.py`,
your wins by the style of the neighbour on each side):

{{ T.sides(F) }}

{{ check(T.side_gap(F, "Scientist") > 0.1, "a scientist neighbour helps most on your right") }}
{{ check(T.side_gap(F, "Merchant soldier") < -0.15, "a merchant soldier neighbour hurts most on your right") }}
{{ check(all(abs(T.side_gap(F, st)) < 0.1 for st in ("Guild builder", "Civic soldier")), "guild builders and civic soldiers do not care which side they are on") }}
{{ check(abs(F["direction.merchant.right.browns"] - F["direction.merchant.left.browns"]) < 0.15 and abs(F["direction.merchant.right.greys"] - F["direction.merchant.left.greys"]) < 0.15, "Age I resources barely differ by the merchant's side") }}
{{ check(abs(F["direction.merchant.right.coins_after_II"] - F["direction.merchant.left.coins_after_II"]) < 0.7 and abs(F["direction.merchant.right.paid"] - F["direction.merchant.left.paid"]) < 0.7, "coins and purchases barely differ by the merchant's side") }}
Only two neighbours care which side they are on: a scientist helps most
when it passes to you, and a merchant soldier hurts most when it passes to
you. Seats with exactly one merchant soldier neighbour score
{{ num(F["direction.merchant.right.points"]) }} points with it on the right against
{{ num(F["direction.merchant.left.points"]) }} on the left. Their own Age I browns and
greys, coins after Age II and purchases barely differ by side (within
{{ num(max(abs(F[f"direction.merchant.left.{k}"] - F[f"direction.merchant.right.{k}"]) for k in ("browns", "greys"))) }}
cards and {{ num(max(abs(F[f"direction.merchant.left.{k}"] - F[f"direction.merchant.right.{k}"]) for k in ("coins_after_II", "paid"))) }} coins), so the cost is not an obvious shortage. You can't
choose your seat, but you can read it: with a merchant soldier on your
right, expect a below-average game whatever you play.

**Denial.** Non-scientists almost never build a green to stop the next
player: {{ spanpct([F[f"denial.{a}.builds_green.scientist"][n] for a in T.AGES for n in ALL]) }}
of the time when the receiver is a scientist, no more than the
{{ spanpct([F[f"denial.{a}.builds_green.other"][n] for a in T.AGES for n in ALL]) }} when it
isn't. Instead they bury greens under stages and discards:
{{ check(all(F[f"denial.{a}.builds_green.scientist"][n] <= F[f"denial.{a}.builds_green.other"][n] + 0.005 for a in T.AGES for n in ALL), "non-scientists build a green no more often when the receiver is a scientist") }}

{{ T.denial(F) }}

{{ check(all(F[f"denial.{a}.buries_green.scientist"][n] > F[f"denial.{a}.buries_green.other"][n] for a in T.AGES for n in ALL), "y5 buries the green more often when the receiver is a scientist") }}
{{ check(all(F["denial.II.buries_green.scientist"][n] - F["denial.II.buries_green.other"][n] >= 0.38 for n in (4, 5, 6, 7)), "the Age II gap is about 40 points at 4-7p") }}
(3–7p, {{ num(min(F[f"denial.{a}.buries_green.{k}.cases"][n] for a in T.AGES for k in ("scientist", "other") for n in ALL), 0) }}–{{ num(max(F[f"denial.{a}.buries_green.{k}.cases"][n] for a in T.AGES for k in ("scientist", "other") for n in ALL), 0) }}
decisions per cell. Hands go left in Ages I and III and right in Age II,
checked from the logged hands.) For reds in Age III there is no such
effect (receiver soldier {{ pcts(F["denial.III.buries_red.soldier"]) }} at 3–7p, against
{{ pcts(F["denial.III.buries_red.other"]) }}). The receiver's lane is its *final* lane, so
part of the green effect may run backwards: a scientist downstream is one
that received greens. The Age II gap
({{ span([(F["denial.II.buries_green.scientist"][n] - F["denial.II.buries_green.other"][n]) * 100 for n in (4, 5, 6, 7)], 0) }}
percentage points at 4–7p) is too large for that alone.
{{ check(all(abs(F["denial.III.buries_red.soldier"][n] - F["denial.III.buries_red.other"][n]) < 0.08 for n in ALL), "no red denial in Age III") }}

**Who sits next to you.** Your neighbours' boards change your result
more than most choices do, and not because their boards are strong. At 5p
and 7p (`rep_endcoins.py`):

{{ T.next_to(F) }}

{{ check(all(F[f"endcoins.own.{b}.wins"][n] < 1 / n for b in ("Rhodos", "Olympia") for n in (5, 7)), "Rhodos and Olympia are below-average boards at 5-7p") }}
{{ check(all(F[f"endcoins.next_to.{b}.wins"][n] < min(F[f"endcoins.next_to.{x}.wins"][n] for x in ("Halikarnassos", "Ephesos", "Alexandria", "Babylon")) for b in ("Rhodos", "Olympia") for n in (5, 7)), "Rhodos and Olympia neighbours do worst") }}
{{ check(all(F[f"endcoins.next_to.{b}.wins"][n] > 1 / n for b in ("Halikarnassos", "Ephesos") for n in (5, 7)), "Halikarnassos and Ephesos neighbours do better than even") }}
{{ check(max(at(F["endcoins.next_to.Halikarnassos.wins"], (3,)) + at(F["endcoins.next_to.Rhodos.wins"], (3,))) < 0.4 and max(F[f"endcoins.next_to.{b}.wins"][3] for b in T.BOARDS) - min(F[f"endcoins.next_to.{b}.wins"][3] for b in T.BOARDS) < 0.05, "at 3p the neighbour effect vanishes") }}
Rhodos and Olympia are themselves below-average boards (they win
{{ spanpct([F[f"endcoins.own.{b}.wins"][n] for b in ("Rhodos", "Olympia") for n in (5, 7)]) }}
at 5–7p), yet their neighbours do worst of all. Halikarnassos and Ephesos
neighbours do best. It is the wars: Rhodos' shields cost each neighbour
about {{ span([F["endcoins.next_to.Halikarnassos.military"][n] - F["endcoins.next_to.Rhodos.military"][n] for n in (5, 7)], 0) }}
military points against a Halikarnassos neighbour. Next to Rhodos or
Olympia, expect to lose that war and count on points elsewhere; next to
Halikarnassos or Ephesos, expect to win it. (At 3p every board neighbours
both others, so the effect vanishes: wins
{{ spanpct([F[f"endcoins.next_to.{b}.wins"][3] for b in T.BOARDS]) }} by neighbour, even 33%.)

### What it takes to win

*Source: `rep_extra.py`, `rep_ties.py`.*

{{ T.winning(F) }}

{{ check(F["extra.win_at.60"][3] > 0.5 and all(F["extra.win_at.65"][n] > 0.5 for n in (4, 5)) and all(F["extra.win_at.70"][n] > 0.5 for n in (6, 7)), "the score targets win most games") }}
{{ check(all(5 <= F["extra.win_score.p50"][n] - F["extra.points.median"][n] <= 12 for n in ALL), "a winner beats the median score by about 10") }}
A useful target: **60 at 3p, 65 at 4–5p, 70 at 6–7p** wins most games
against y5-strength players. The median score is {{ span(at(F["extra.points.median"]), 0) }},
so a winner beats the median by {{ span([F["extra.win_score.p50"][n] - F["extra.points.median"][n] for n in ALL], 0) }}
points. {{ spanpct(at(F["extra.margin.le2"])) }} of tables are decided by two points or
less, so the last coin and the last stage matter. The top score is tied in
{{ spanpct(at(F["ties.tied"])) }} of tables, and coins break the tie: the richer of the
tied players won {{ ", ".join(f'{F["ties.won_on_coins"][n]} of {F["ties.tied_count"][n]}' for n in ALL) }}
ties at 3–7p. Another reason not to spend coins for nothing.

### Am I on track?

*Source: `rep_track.py`.*

What a seat holds after Age I and Age II, for the seats that went on to
win against the rest of the same style (5p, with the difference at 3p,
5p and 7p):

{{ T.track(F) }}

{{ check(T.track_spread(F) <= 0.6, "cards, resources, stages and shields barely separate winners") }}
Card counts, browns and greys, stages and shields barely separate winners
from the rest at any count (within ±{{ num(T.track_spread(F)) }}). Two checks are enough:

{{ check(all(F["track.Scientist.II.green.winners"][n] >= 4.5 for n in ODD), "winning scientists have about five greens after Age II") }}
{{ check(all(F["track.Scientist.II.green.winners"][n] - F["track.Scientist.II.green.rest"][n] >= 0.7 for n in ODD), "winning scientists lead by about a green after Age II") }}
{{ check(all(8 <= F[f"track.{st}.II.coins.winners"][n] <= 10.5 for st in STYLES[1:] for n in (5, 7)), "winning non-scientists hold about 9 coins after Age II at 5-7p") }}
{{ check(all(F[f"track.{st}.II.shields.winners"][n] <= F[f"track.{st}.II.shields.rest"][n] + 0.2 for st in ("Civic soldier", "Merchant soldier") for n in (5, 7)), "winning soldiers do not have more shields at 5-7p") }}
- **Scientist: five greens after Age II.** Winners hold
  {{ nums({n: F["track.Scientist.II.green.winners"][n] for n in ODD}) }}, the rest
  {{ nums({n: F["track.Scientist.II.green.rest"][n] for n in ODD}) }}. Four is about the
  average, and it isn't enough.
- **Everyone else: about 9 coins after Age II at 5–7p.** Winning soldiers do
  *not* have more shields than losing ones (civic soldiers
  {{ num(F["track.Civic soldier.II.shields.winners"][5]) }} against
  {{ num(F["track.Civic soldier.II.shields.rest"][5]) }} at 5p). They have
  more money for Age III, when purchases cost 3+ coins a side. Part of
  this is effect, not cause: a seat that needed to buy less is one whose
  own resources fit its hands. At 3p money separates the seats much less
  ({{ span([F[f"track.{st}.II.coins.winners"][3] - F[f"track.{st}.II.coins.rest"][3] for st in STYLES[1:]]) }} coins).

### Trade balance: paying neighbours is fine

*Source: `rep_trade.py`.*

{{ check(all(F["trade.net0.wins"][n] > F["trade.net4.wins"][n] for n in ALL), "big buyers beat big sellers") }}
{{ check(all(F["trade.net0.wins"][n] > 1 / n for n in ALL), "big buyers win above the even share") }}
{{ check(all(F["trade.net4.wins"][n] < 1 / n for n in ALL), "big sellers win below the even share") }}
Over a game a seat pays its neighbours
{{ span([F[f"trade.{st}.paid"][n] for st in STYLES for n in ALL], 0) }} coins and receives
about as much back. Winners are the net *buyers*, not the sellers (net =
coins received from neighbours − coins paid to them; wins with the even
share in the header, then average points):

{{ T.trade_net(F) }}

{{ check(all(F["trade.Scientist.net"][n] < -2 for n in (4, 5, 6, 7)), "scientists run a trade deficit at 4-7p") }}
{{ check(all(abs(F["trade.Guild builder.net"][n]) < 1 for n in (4, 5, 6, 7)), "guild builders break even") }}
{{ check(all(F[f"trade.{st}.net"][n] > 1 for st in ("Civic soldier", "Merchant soldier") for n in (4, 5, 6, 7)), "soldiers earn from trade at 4-7p") }}
By style at 4–7p, scientists run a deficit of
{{ span([-F["trade.Scientist.net"][n] for n in (4, 5, 6, 7)]) }} coins, guild builders
break even, and both soldier styles earn
{{ span([F[f"trade.{st}.net"][n] for st in ("Civic soldier", "Merchant soldier") for n in (4, 5, 6, 7)]) }}.
Most of the gap is the lane: scientists buy, soldiers sell.
{{ check(all(abs(F[f"trade.resources{k}.wins"][n] - 1 / n) < 0.035 for k in ("2-3", "4-5") for n in ALL), "2-5 resource cards win about the even share") }}
The number of resource cards itself barely matters: seats that end with
2–3 browns and greys win {{ pcts(F["trade.resources2-3.wins"]) }}, with 4–5
{{ pcts(F["trade.resources4-5.wins"]) }}, both close to the even share. The
{{ spanpct(at(F["trade.resources6+.share"])) }} who end with 6+ win
{{ pcts(F["trade.resources6+.wins"]) }}. So the lesson is the negative one: income
from neighbours is not a reason to take a resource, and paying 2–4 coins
of trade for a better pick is normal for a winner.

### Chains, purchases and discards

*Source: `rep_extra.py`.*

{{ check(all(F["extra.chains5.wins"][n] > 1.3 / n for n in ALL), "5+ chains win well above the even share") }}
{{ check(all(F["extra.chains5.wins"][n] > 1.7 / n for n in (4, 5, 6, 7)), "5+ chains win about double the even share at 4-7p") }}
{{ check(all(F["extra.chains2-4.wins"][n] < 1 / n for n in ALL), "2-4 chains win below the even share") }}
- **Chains.** {{ spanpct(at(F["extra.chain_share.II"])) }} of Age II builds and
  {{ spanpct(at(F["extra.chain_share.III"])) }} of Age III builds are free chains. The
  most chained cards are {{ ", ".join(sorted({c for n in ALL for c in F["extra.chained_top"][n][:6]})) }}.
  Seats with 5+ chains win {{ pcts(F["extra.chains5.wins"]) }}, about twice the
  even share at 4–7p. Most of them are
  scientists, whose greens chain into each other. For anyone else chaining
  is not a goal in itself: 2–4 chains win {{ pcts(F["extra.chains2-4.wins"]) }}, below
  the even share.
{{ check(all(F["extra.price.I.0"][n] > 0.9 for n in ALL), "Age I builds almost never pay neighbours") }}
{{ check(all(F["extra.price.II.0"][n] > 0.65 for n in ALL), "most Age II builds pay neighbours nothing") }}
{{ check(all(F["extra.price.II.1"][n] + F["extra.price.II.2"][n] > (1 - F["extra.price.II.0"][n]) / 2 for n in ALL), "most paid Age II purchases cost 1-2 coins") }}
{{ check(all(F["extra.price.III.0"][n] < 0.5 for n in ALL), "most Age III builds pay neighbours") }}
- **Paying neighbours.** y5 almost never buys resources in Age I
  ({{ spanpct(at(F["extra.price.I.0"])) }} of paid builds cost the neighbours nothing). In
  Age II, {{ spanpct(at(F["extra.price.II.0"])) }} still cost nothing, and most of the rest
  cost 1–2 coins. In Age III the purchases come: {{ spanpct(at(F["extra.price.III.0"])) }}
  free, {{ spanpct(at(F["extra.price.III.2"])) }} for 2 coins,
  {{ spanpct(at(F["extra.price.III.4"])) }} for 4 coins, {{ spanpct(at(F["extra.price.III.6"])) }}
  for 6+. Stages are bought more readily: in Age III,
  {{ spanpct(at(F["extra.stage_price.III.4plus"])) }} of stages cost 4+ coins to neighbours.
  **Rule: be self-sufficient through Age II; spend the coins you saved in
  Age III.**
{{ check(all(F[f"extra.discard.{a}.poor"][n] > 2 * F[f"extra.discard.{a}.rich"][n] for a in ("I", "II", "III") for n in ALL), "y5 discards mostly when poor") }}
{{ check(max(at(F["extra.discard.II.stuck_share"]) + at(F["extra.discard.III.stuck_share"])) < 0.02, "having nothing buildable is rare") }}
- **Discards.** y5 discards {{ spanpct(at(F["extra.discard.I"]) + at(F["extra.discard.II"])) }}
  of picks in Ages I–II and {{ spanpct(at(F["extra.discard.III"])) }} in Age III. It
  discards mostly when it is poor: with 0–2 coins,
  {{ spanpct(at(F["extra.discard.I.poor"])) }} in Age I, {{ spanpct(at(F["extra.discard.II.poor"])) }}
  in Age II and {{ spanpct(at(F["extra.discard.III.poor"])) }} in Age III; with 6+ coins,
  {{ spanpct(at(F["extra.discard.I.rich"]) + at(F["extra.discard.II.rich"])) }} in Ages I–II.
  Having no card it can build is rare (under 2% of picks), but then y5
  discards {{ spanpct(at(F["extra.discard.II.stuck"]) + at(F["extra.discard.III.stuck"])) }}
  of the time in Ages II–III rather than building a stage.

### Wheeling: which cards come back (3–5 players)

*Source: `rep_wheel.py`.*

A hand of 7 comes back to you after one lap when fewer than 6 play: at 3p
picks 1–3 return as picks 4–6, at 4p picks 1–2 return as 5–6, and at 5p pick
1 returns as pick 6. Each other seat takes one card from it on the way, so on
average {{ pct(F["wheel.all"][3]) }} (3p), {{ pct(F["wheel.all"][4]) }} (4p) or
{{ pct(F["wheel.all"][5]) }} (5p) of the cards you pass are still there. Which ones
depends heavily on the card (y5 tables; bold is 80% or more):

{{ T.wheel(F) }}

{{ check(max(T._values_of(F, ["Timber Yard", "Clay Pit", "Excavation", "Forest Cave"])) <= 0.02, "the doubles almost never come back") }}
{{ check(max(T._values_of(F, ["Pantheon", "Caravansery", "Palace", "Senate", "Stables"])) < 0.25, "Pantheon, Caravansery, Palace, Senate and Stables rarely come back") }}
{{ check(min(T._values_of(F, ["Glassworks", "Press", "Marketplace", "Fortifications", "Siege Workshop", "East Trading Post", "West Trading Post"])) >= 0.5, "Glassworks, Press, Marketplace, Fortifications, Siege Workshop and the Trading Posts usually come back") }}
Cards that almost never come back: the doubles (Timber Yard, Clay Pit,
Excavation, Forest Cave: {{ T.wheel_cards(F, ["Timber Yard", "Clay Pit", "Excavation", "Forest Cave"]) }}),
Pantheon ({{ T.wheel_cards(F, ["Pantheon"]) }}), Caravansery ({{ T.wheel_cards(F, ["Caravansery"]) }}),
Palace, Senate and Stables ({{ T.wheel_cards(F, ["Palace", "Senate", "Stables"]) }}). Cards
that usually do: Glassworks and Press ({{ T.wheel_cards(F, ["Glassworks", "Press"]) }}, both
copies pooled), Marketplace ({{ T.wheel_cards(F, ["Marketplace"]) }}), Fortifications and
Siege Workshop ({{ T.wheel_cards(F, ["Fortifications", "Siege Workshop"]) }}), and the
Trading Posts ({{ T.wheel_cards(F, ["East Trading Post", "West Trading Post"]) }}).

{{ check(min(F["wheel.II.grey"][n] for n in T.WHEEL_COUNTS) >= 0.6, "Age II greys usually wheel") }}
{{ check(min(F["wheel.III.red"][n] for n in T.WHEEL_COUNTS) >= 0.55, "Age III reds usually wheel") }}
{{ check(max(F["wheel.III.blue"][n] for n in T.WHEEL_COUNTS) <= 0.35, "Age III blues rarely wheel") }}
So with two cards you want, take the one on the first list and expect the
other back. Age II greys wheel {{ spanpct(at(F["wheel.II.grey"], T.WHEEL_COUNTS)) }} of the
time, Age III reds {{ spanpct(at(F["wheel.III.red"], T.WHEEL_COUNTS)) }} (the military race is
mostly settled by then), and Age III blues rarely
({{ spanpct(at(F["wheel.III.blue"], T.WHEEL_COUNTS)) }}). Of what y5 builds on a returning
pick, {{ spanpct([F[f"wheel.deferred.{a}"][n] for a in T.AGES for n in T.WHEEL_COUNTS]) }} is
a card it could already afford the first time it held that hand, so it does
defer. We can't tell from the logs how often that was planned.

### Card priorities

*Source: `rep_cards.py`.*

Bradley-Terry strengths fitted on y5's choices among the cards it could
afford, at 5 players (each count's list is in its section; they differ
mainly in the 3p and 7p-only cards):

{{ T.priorities(F) }}

The strength is relative to *what else was affordable*, so a high-strength
card with a low take rate (Aqueduct {{ spanpct(at({n: v["Aqueduct"] for n, v in F["cards.II.all.take"].items()})) }}, Walls {{ spanpct(at({n: v["Walls"] for n, v in F["cards.II.all.take"].items()})) }} of the times
it is affordable, at most about half) is one y5 takes only when the hand
offers nothing better. The doubles have middling strength but the highest take rates
(Timber Yard {{ spanpct(at({n: v["Timber Yard"] for n, v in F["cards.I.all.take"].items()})) }}, {{ spanpct(at({n: v["Timber Yard"] for n, v in F["cards.I.military.take"].items()})) }} for soldiers; Tree Farm matches it at 6–7p),
because they are cheap and nearly always affordable.
{{ check(all(abs(F["cards.I.all.take"][n]["Tree Farm"] - F["cards.I.all.take"][n]["Timber Yard"]) < 0.02 for n in (6, 7)), "Tree Farm matches Timber Yard at 6-7p") }}
{{ check(all(F["cards.II.all.take"][n]["Aqueduct"] < 0.51 and F["cards.II.all.take"][n]["Walls"] < 0.51 for n in ALL), "Aqueduct and Walls are taken at most about half the time") }}
{{ check(all(F["cards.II.military.ranked"][n].index("Walls") < 4 and F["cards.II.military.ranked"][n].index("Aqueduct") < 4 for n in ALL), "Aqueduct and Walls rank high for soldiers") }}
{{ check(all(max(F["cards.I.all.take"][n], key=F["cards.I.all.take"][n].get) in T.DOUBLES for n in ALL), "a double has the highest Age I take rate") }}
{{ check(all(sorted(F["cards.I.all.take"][n].values())[-2] <= F["cards.I.all.take"][n]["Timber Yard"] for n in ALL), "Timber Yard is in the top two") }}

**First picks.** Age I: a double {{ spanpct(T.first_doubles(F)) }} of the time, then
{{ " or ".join(T.first_top(F, "I", 3, skip=T.DOUBLES)) }} at 3p and {{ " or ".join(T.first_top(F, "I", 7, skip=T.DOUBLES)) }} at 7p. Age II: Caravansery
{{ spanpct(at({n: v["Caravansery"] for n, v in F["cards.II.first"].items()})) }}, then {{ T.first_top(F, "II", 5, skip=("Caravansery",), top=1)[0] }}. Age III: the three most common first picks are always among
{{ ", ".join(sorted(set(c for n in ALL for c in T.first_top(F, "III", n, top=3)))) }} (Ludus only exists from 5p), with Ludus first at 7p.
{{ check(all(T.first_top(F, "II", n, top=1) == ["Caravansery"] for n in ALL), "Caravansery is the top Age II first pick") }}
{{ check(T.first_top(F, "III", 7, top=1) == ["Ludus"], "Ludus is the top Age III first pick at 7p") }}

### Which guild

*Source: `rep_guilds.py`, `rep_value.py`.*

A guild's value when you take it is mostly already on the table: the
neighbours' cards it counts. Below is how often y5 builds a guild it can
afford in Age III, by the points it would score *at that moment* (5p, all
seats; 3p and 7p in brackets). Value is counted from the cards built so
far, so it only grows:

{{ T.guild_take(F) }}

**Rule: take a guild when it is already worth 6 or more, and 7 or more for
Workers or Builders.** At equal points y5 prefers Philosophers and
discounts Workers (see the growth figures below). At 3p, y5 takes guilds less
often at most values. (— means under 40 cases. Scientists Guild
and Decorators Guild are not in the table: their value depends on your own
plan, not the table.)
{{ check(all(F[f"guilds.{g} Guild.5-6"][5] > 0.3 and F[f"guilds.{g} Guild.7-8"][5] > 0.75 for g in ("Philosophers", "Traders", "Spies", "Magistrates", "Craftsmens", "Shipowners")), "most guilds worth 7-8 are taken, 5-6 often") }}
{{ check(F["guilds.Workers Guild.7-8"][5] < 0.6 and F["guilds.Builders Guild.7-8"][5] < 0.75, "Workers and Builders need more") }}
{{ check(all(F["guilds.Philosophers Guild.5-6"][5] == max(F[f"guilds.{g} Guild.5-6"][5] for g, _ in T.GUILD_ROWS) for _ in [0]), "Philosophers taken most at 5-6") }}
{{ check(sum(F[f"guilds.{g} Guild.{b}"][3] < F[f"guilds.{g} Guild.{b}"][5] for g, _ in T.GUILD_ROWS for b in ("3-4", "5-6", "7-8") if F[f"guilds.{g} Guild.{b}"][3] is not None) >= 18, "3p takes guilds less often at most values") }}

What a guild ends up scoring when y5 builds it, counted from the final
tableaux (`rep_value.py`; mean points, 3p / 5p / 7p, with 5p's 10th–90th
percentile):

{{ T.guild_value(F) }}

After it is built a guild gains {{ span(at(F["value.growth.all"])) }} points on average, and the guilds
differ: Philosophers gains {{ span(at(F["value.growth.Philosophers Guild"])) }} (greens keep coming in Age III),
Magistrates, Traders, Builders and Shipowners {{ span([v for g in ("Magistrates", "Traders", "Builders", "Shipowners") for v in at(F[f"value.growth.{g} Guild"])]) }} (Shipowners counting
itself), Spies {{ span(at(F["value.growth.Spies Guild"])) }}, and Workers and Craftsmens almost nothing, because Age
III has no browns or greys. That is the likely reason y5 prefers
Philosophers at equal value and discounts Workers. The Age III yellows also
pay coins when built (Arena and Ludus 3 per stage or red, the others 1–2
per counted card), worth roughly another point or two, so they end at 4–6
points all told: below an Age III blue. Spies is the weakest guild at
every count, which fits y5 taking it only when the reds are already there.
Decorators scores 7 points if your wonder is complete and nothing
otherwise; every y5 seat that built it had finished its wonder
({{ spanpct(at(F["value.decorators.complete"])) }}), so it is a last pick after the final stage.
{{ check(all(F["value.growth.Workers Guild"][n] < 0.01 and F["value.growth.Craftsmens Guild"][n] < 0.01 for n in ALL), "Workers and Craftsmens gain almost nothing") }}
{{ check(all(F["value.growth.Philosophers Guild"][n] == max(F[f"value.growth.{g} Guild"][n] for g, _ in T.GUILD_ROWS) for n in ALL), "Philosophers gains the most") }}
{{ check(all(F["value.Spies Guild.mean"][n] == min(F[f"value.{g} Guild.mean"][n] for g, _ in T.GUILD_ROWS) for n in ALL), "Spies is the weakest guild everywhere") }}
{{ check(all(3.5 <= F[f"value.{c}.mean"][n] + 1 and F[f"value.{c}.mean"][n] + 1 <= 6 for c in ("Lighthouse", "Haven", "Ludus") for n in ALL if F[f"value.{c}.mean"].get(n) is not None), "yellows end at 4-6 with coins") }}

### Adapting: Night sides and weaker tables

*Source: `rep_night.py`, `rep_fields.py` (on `collect.py` data), `arena_one.py`, `rep_mixed.py`, `rep_mixed2.py`.*

Everything above is Day sides against y5 itself. Two changes move the plan.

**Night sides** (1,500 self-play deals per count, every board on Night)
make science stronger and two boards much weaker:

{{ T.night(F) }}

y5 does not change *how often* it plays each style on Night (the shares
move by at most {{ num(100 * max(abs(F[f"night.night.{st}.share"][n] - F[f"night.day.{st}.share"][n]) for st in STYLES for n in ALL), 0) }} points). The scientist scores
{{ span([F["night.night.Scientist.points"][n] - F["night.day.Scientist.points"][n] for n in ALL]) }} points more; the other styles score about the same
({{ sgn(min(F[f"night.night.{st}.points"][n] - F[f"night.day.{st}.points"][n] for st in STYLES[1:] for n in ALL)) }} to {{ sgn(max(F[f"night.night.{st}.points"][n] - F[f"night.day.{st}.points"][n] for st in STYLES[1:] for n in ALL)) }}) but win less, because the scientists beside
them now score more. On Night, lean harder on rule 1. Halikarnassos Night
is the best seat at 4–7p (Ephesos Night at 3p): take science and pull the
best green from the discard pile. Alexandria and Olympia Night are the
weakest seats at every count; Alexandria scores {{ span([F["night.day.board.Alexandria.points"][n] - F["night.night.board.Alexandria.points"][n] for n in ALL]) }} points less
than on Day, Olympia {{ span([F["night.day.board.Olympia.points"][n] - F["night.night.board.Olympia.points"][n] for n in ALL]) }} less.
{{ check(all(F["night.night.Scientist.wins"][n] > F["night.day.Scientist.wins"][n] for n in ALL), "science wins more on Night") }}
{{ check(all(F["night.night.Guild builder.wins"][n] < F["night.day.Guild builder.wins"][n] for n in ALL), "guild builders win less on Night") }}
{{ check(all(max(T.BOARDS, key=lambda b: F[f"night.night.board.{b}.wins"][n]) == "Halikarnassos" for n in (4, 5, 6, 7)), "Halikarnassos Night is the best seat at 4-7p") }}
{{ check(max(T.BOARDS, key=lambda b: F[f"night.night.board.{b}.wins"][3]) == "Ephesos", "Ephesos Night is the best seat at 3p") }}
{{ check(all(set(sorted(T.BOARDS, key=lambda b: F[f"night.night.board.{b}.wins"][n])[:2]) == {"Alexandria", "Olympia"} for n in ALL), "Alexandria and Olympia Night are the weakest") }}
{{ check(all(F["night.night.Scientist.points"][n] - F["night.day.Scientist.points"][n] >= 0.9 for n in ALL), "the scientist gains about a point") }}
{{ check(all(abs(F[f"night.night.{st}.points"][n] - F[f"night.day.{st}.points"][n]) < 0.6 for st in STYLES[1:] for n in ALL), "other styles score about the same") }}
{{ check(all(F[f"night.night.{st}.wins"][n] <= F[f"night.day.{st}.wins"][n] + 0.005 for st in STYLES[1:] for n in ALL), "other styles win less or the same") }}

**Weaker tables.** When y5 sits at a table of our hand-written agents, it
changes styles sharply (2,000 deals per field, one y5 seat; style share
and wins):

{{ T.weaker(F) }}

`tuned` plays science in {{ spanpct(at(F["vs.tuned.field.science"], ODD)) }} of its seats. y5 answers by *not*
joining: it builds guilds instead, and picks the guilds that score from
its neighbours. Magistrates (neighbours' blues) and Philosophers
(neighbours' greens) rise from {{ spanpct([F[f"vs.self.guild.{g} Guild"][n] for g in ("Magistrates", "Philosophers") for n in ODD]) }} of y5's games in self-play to
{{ spanpct([F[f"vs.tuned.guild.{g} Guild"][n] for g in ("Magistrates", "Philosophers") for n in ODD]) }}, and Decorators to {{ spanpct(at(F["vs.tuned.guild.Decorators Guild"], ODD)) }}. Against `greedy`, which plays almost no
science and loses its wars (its seats take {{ sgn(min(at(F["fields.greedy.field_military"], ODD))) }} to {{ sgn(max(at(F["fields.greedy.field_military"], ODD))) }} military points), y5 turns
merchant soldier and takes the undefended war points. The 3p and 7p fields
show the same pattern.
{{ check(all(F["vs.tuned.Scientist.share"][n] < 0.5 * F["vs.self.Scientist.share"][n] and F["vs.tuned.Guild builder.share"][n] > F["vs.self.Guild builder.share"][n] + 0.15 for n in ODD), "against tuned y5 drops science for guilds at every count") }}
{{ check(all(F["vs.greedy.Merchant soldier.share"][n] == max(F[f"vs.greedy.{st}.share"][n] for st in STYLES) for n in ODD), "against greedy y5 turns merchant soldier at every count") }}
{{ check(all(F["vs.greedy.field.science"][n] < 0.01 and F["fields.greedy.field_military"][n] < 0 for n in ODD), "greedy plays almost no science and loses its wars") }}

So rule 13: if both neighbours are going science, don't. Take the guilds
that score off them, and fight the side that cannot fight back.

**Where the points come from against weaker play** (`rep_fields.py`; y5's
points per game by source, 5p; "commerce" includes the guilds that count
cards):

{{ T.fields(F) }}

3p and 7p show the same shape. Against a strong table the points are
spread evenly and the best other seat is usually ahead of any given seat.
Against weaker tables y5 takes what that particular field gives away: the
wars and the coins against `greedy` (which never fights), commerce and
guilds against `tuned` (which crowds into science). It plays a different
game against each, so there is no single "weak table" plan.
{{ check(all(min(T.FIELDS + ("champion",), key=lambda o: F[f"fields.{o}.science"][n]) == "tuned" for n in ODD), "y5's science is lowest against tuned at every count") }}
{{ check(all(max(T.FIELDS + ("champion",), key=lambda o: F[f"fields.{o}.military"][n]) == "greedy" for n in ODD), "y5's military is highest against greedy at every count") }}
{{ check(all(max(T.FIELDS + ("champion",), key=lambda o: F[f"fields.{o}.commercial"][n]) == "tuned" for n in ODD), "y5's commerce is highest against tuned at every count") }}
{{ check(all(F["fields.self.margin"][n] < 0 and F["fields.champion.margin"][n] < 0 for n in ODD), "against strong tables the best other seat is ahead") }}

**Which rules still matter.** The first rule bot (before rules 7 and 10
were added; see "Testing the playbook" below), with one rule changed at a
time, against each field (5p, 1,000 deals each, points and wins; the mixed
field seats `tuned`, `heuristic`, `greedy` and `champion` together):

{{ T.rule_fields(F) }}

(The "without the guild rule" row against y5 is the 1,000-deal run; the
no-stage and no-lane rows against y5 are 400-deal runs, so
compare them with that run's base, {{ num(F["arena.PlaybookBotV1 vs y5 400.points"][5]) }}. The no-stage and no-lane bots are
built on the playbook without the guild rule, the last two rows on the
full playbook.)

- **Stages and the lane choice hold wherever the opponents compete.**
  Dropping stage values costs {{ span([-T.gain(F, "NoStageV1", "PlaybookBotV1", o) for o in ("tuned", "heuristic")]) }} points against `tuned` and `heuristic`,
  and dropping the lane {{ span([-T.gain(F, "NoLaneV1", "PlaybookBotV1", o) for o in ("tuned", "heuristic")]) }}. Against `greedy`, which barely competes,
  neither helps: the one-list bot even scores {{ num(T.gain(F, "NoLaneV1", "PlaybookBotV1", "greedy")) }} points more.
- **Science flips sign with the field.** Never playing science costs {{ span([-T.gain(F, "NeverScienceV1", "GuildValueV1", o) for o in ("y5", "champion")]) }}
  points against y5 and `champion`, and gains {{ span([T.gain(F, "NeverScienceV1", "GuildValueV1", o) for o in ("tuned", "heuristic", "greedy")]) }} points against
  `tuned`, `heuristic` and `greedy`. Against the mixed field it is a wash
  ({{ sgn(T.gain(F, "NeverScienceV1", "GuildValueV1", T.MIXED_FIELD)) }} points, {{ sgn(100 * (F[f"arena.NeverScienceV1 vs {T.MIXED_FIELD} 1000.wins"][5] - F[f"arena.GuildValueV1 vs {T.MIXED_FIELD} 1000.wins"][5]), 0) }} percentage points of wins). Against `tuned`, which plays science in
  about half its seats, the greens are contested. Why science also pays
  less against `heuristic` and `greedy` this data doesn't show; one
  candidate is that the soldier lane simply scores more there, since those
  fields defend poorly (y5 takes {{ span([F[f"fields.{o}.military"][n] for o in ("heuristic", "greedy") for n in ODD]) }} military points against them).
- A simple "read the neighbours" version (skip science when a neighbour
  has 2+ greens and you have fewer than 3) changed points by {{ sgn(min(T.gain(F, "ReadTableV1", "GuildValueV1", o) for o in T.RULE_FIELDS)) }} to {{ sgn(max(T.gain(F, "ReadTableV1", "GuildValueV1", o) for o in T.RULE_FIELDS)) }}
  and its wins by less than two standard errors everywhere: it gains nothing. What y5 reads
  is more than a green count.
- "Take a red in Age II–III when a neighbour has no shields" added
  {{ span([T.gain(F, "WarFreeV1", "GuildValueV1", o) for o in ("tuned", "greedy", T.MIXED_FIELD)]) }} points against `tuned`, `greedy` and the mixed field and nothing
  against y5, where it hardly ever fires. Small, but the right sign.
{{ check(all(T.gain(F, "NoStageV1", "PlaybookBotV1", o) < -3 and T.gain(F, "NoLaneV1", "PlaybookBotV1", o) < -1 for o in ("tuned", "heuristic")), "stages and lane hold against tuned and heuristic") }}
{{ check(T.gain(F, "NoLaneV1", "PlaybookBotV1", "greedy") > 0 and T.gain(F, "NoStageV1", "PlaybookBotV1", "greedy") < 1, "against greedy neither helps") }}
{{ check(all(T.gain(F, "NeverScienceV1", "GuildValueV1", o) < -1 for o in ("y5", "champion")), "never science costs against strong fields") }}
{{ check(all(T.gain(F, "NeverScienceV1", "GuildValueV1", o) > 0 for o in ("tuned", "heuristic", "greedy")), "never science gains against weak fields") }}
{{ check(abs(T.gain(F, "NeverScienceV1", "GuildValueV1", T.MIXED_FIELD)) < 0.5, "never science is a wash on the mixed field") }}
{{ check(all(T.gain(F, "WarFreeV1", "GuildValueV1", o) > 0 for o in ("tuned", "greedy", T.MIXED_FIELD)) and abs(T.gain(F, "WarFreeV1", "GuildValueV1", "y5")) < 0.05, "war-free rule: small gains, nothing vs y5") }}
{{ check(all(abs(F[f"arena.ReadTableV1 vs {o} 1000.wins"][5] - F[f"arena.GuildValueV1 vs {o} 1000.wins"][5]) < 2 * F[f"arena.GuildValueV1 vs {o} 1000.se"][5] for o in T.RULE_FIELDS), "read-the-table wins within 2 SE everywhere") }}

**Mixed tables: y5 reads its two neighbours.** Human tables mix
players of different strength and habit, so `collect_mixed.py` seats y5
at tables drawn from `tuned`, `heuristic`, `greedy`, `champion` and y5
(3,000 deals per count) and splits y5's games by who sits next to it
(`rep_mixed.py`; "strong" = y5 or `champion`):

{{ T.mixed_pairs(F) }}

(— means that pair doesn't occur in the fixed rotation.) A 5p rerun with
every seat drawn at random covers all pairs (3,000 deals; y5's wins and
points, science share and military points):

{{ T.mixed_random(F) }}

Three things move with the neighbours:

- **Science goes with strong neighbours.** The pair beside which y5
  plays the most science always includes a strong player: two strong at 7p
  and in the random 5p rerun ({{ pct(F["mixed.7.pair.strong + strong.science"]) }} and {{ pct(F["mixed.r5.pair.strong + strong.science"]) }} of games), a strong player and
  `heuristic` at 3p and 5p ({{ pct(F["mixed.3.pair.heuristic + strong.science"]) }} and {{ pct(F["mixed.5.pair.heuristic + strong.science"]) }}). Between two `tuned` it plays the
  least ({{ pct(F["mixed.7.pair.tuned + tuned.science"]) }} at 7p, {{ pct(F["mixed.r5.pair.tuned + tuned.science"]) }} at 5p), and `tuned` ends with 4+ greens in
  {{ spanpct([F[f"mixed.{t}.field.tuned.science"] for t in ("3", "7", "r5")]) }} of its seats. A neighbour who collects greens pushes y5 out of
  science, whatever their strength.
- **War points go with weak neighbours.** y5's military rises from
  {{ sgn(F["mixed.r5.pair.strong + strong.military"]) }} (two strong neighbours, 5p) to {{ sgn(F["mixed.r5.pair.greedy + greedy.military"]) }} (two `greedy`). Every weak
  neighbour is a war you win without trying.
- **`tuned` neighbours are the hardest weak ones**: y5 wins
  {{ pct(F["mixed.r5.pair.tuned + tuned.wins"]) }} next to two of them at 5p ({{ pct(F["mixed.7.pair.tuned + tuned.wins"]) }} at 7p), against {{ pct(F["mixed.r5.pair.greedy + greedy.wins"]) }} and {{ pct(F["mixed.7.pair.greedy + greedy.wins"]) }}
  next to two `greedy`. A competent opponent who plays one lane hard costs
  you more than its strength suggests.
{{ check(all("strong" in max((k for k in F if k.startswith(f"mixed.{t}.pair.") and k.endswith(".science")), key=lambda k: F[k]) for t in ("3", "5", "7", "r5")), "the top science pair includes a strong player") }}
{{ check(all(F[f"mixed.{t}.pair.strong + strong.science"] == max(F[k] for k in F if k.startswith(f"mixed.{t}.pair.") and k.endswith(".science")) for t in ("7", "r5")), "two strong is the top science pair at 7p and r5") }}
{{ check(F["mixed.3.pair.heuristic + strong.science"] == max(F[k] for k in F if k.startswith("mixed.3.pair.") and k.endswith(".science")), "heuristic + strong tops 3p") }}
{{ check(F["mixed.5.pair.heuristic + strong.science"] == max(F[k] for k in F if k.startswith("mixed.5.pair.") and k.endswith(".science")), "heuristic + strong tops 5p") }}
{{ check(F["mixed.7.pair.tuned + tuned.science"] == min(F[k] for k in F if k.startswith("mixed.7.pair.") and k.endswith(".science")), "two tuned is the bottom science pair at 7p") }}
{{ check(all(F[f"mixed.{t}.pair.strong + strong.military"] == min(F[k] for k in F if k.startswith(f"mixed.{t}.pair.") and k.endswith(".military")) for t in ("3", "7", "r5")), "y5 fights least between two strong players") }}
{{ check(F["mixed.r5.pair.tuned + tuned.wins"] == min(F[k] for k in F if k.startswith("mixed.r5.pair.") and k.endswith(".wins") and "strong" not in k), "two tuned is the hardest weak pair at 5p") }}
{{ check(F["mixed.r5.pair.tuned + tuned.science"] == min(F[k] for k in F if k.startswith("mixed.r5.pair.") and k.endswith(".science")), "y5 plays least science between two tuned") }}

Across all mixed tables y5's guild builders do best
({{ spanpct([F[f"mixed.{t}.style.Guild builder.wins"] for t in ("3", "5", "7")]) }} wins, {{ span([F[f"mixed.{t}.style.Guild builder.points"] for t in ("3", "5", "7")]) }} points), its scientists {{ spanpct([F[f"mixed.{t}.style.Scientist.wins"] for t in ("3", "5", "7")]) }}
and merchant soldiers {{ spanpct([F[f"mixed.{t}.style.Merchant soldier.wins"] for t in ("3", "5", "7")]) }}.
{{ check(all(F[f"mixed.{t}.style.Guild builder.wins"] == max(F[f"mixed.{t}.style.{st}.wins"] for st in STYLES) for t in ("3", "5", "7")), "guild builders do best at mixed tables") }}

So against human tables, which are mixed: keep the stage and guild rules,
choose the lane from the board and what your two neighbours actually do,
and don't assume a weaker table rewards the same lane as a strong one.

**Fully mixed tables: thirty kinds of opponent.** The tables above draw
from five agents, and at 3p and 7p in a fixed seat order. Real tables vary
more. `collect_mixed2.py` seats y5 once per table and fills every other
seat independently from 30 agents:

- y5 itself and five older networks (`champion`, `rollout`, `ppo-v1`,
  `r1-a`, `s1b-td`);
- the hand-written agents `tuned`, `heuristic`, `greedy` and `random`;
- ten style bots from `playbook_bot.py`, each the rule bot with one bias.
  Five push a lane (science, military, civic, merchant, guild) and one
  pushes wonder stages. Four have habits outside the lanes: the *banker*
  hoards coins, the *buyer* never builds its own resources and buys them,
  the *chainer* chases chains, and the *denier* takes the colour its
  receiver collects;
- a *poor* version of each style bot, which plays a random legal move 35%
  of the time.

(4,000 tables at 3p and 7p, 5,000 at 5p; `rep_mixed2.py`.) How the field
scores:

{{ T.mixed2_field(F) }}

Of the one-lane bots, science scores the most and military the least, at
every count. Denying the receiver's colour, chasing chains and hoarding
coins do no better than a plain wonder bias.
{{ check(all(max(("science", "military", "civic", "merchant", "guild"), key=lambda b: F[f"mixed2.agent.{b}.points"][n]) == "science" for n in ODD), "science bot scores most of the one-lane bots") }}
{{ check(all(min(("science", "military", "civic", "merchant", "guild"), key=lambda b: F[f"mixed2.agent.{b}.points"][n]) == "military" for n in ODD), "military bot scores least of the one-lane bots") }}
{{ check(all(F[f"mixed2.agent.{b}.points"][n] <= F["mixed2.agent.wonder.points"][n] + 0.3 for b in ("denier", "chainer", "banker") for n in ODD), "denier, chainer, banker no better than wonder") }}

In this field y5 wins {{ pcts(F["mixed2.y5.wins"]) }} and scores {{ span(at(F["mixed2.y5.points"], ODD)) }} points per game.
It keeps all four styles, and guild builder is its best one by win rate at
every count (share: wins, points):

{{ T.mixed2_styles(F) }}
{{ check(all(F["mixed2.y5.Guild builder.wins"][n] == max(F[f"mixed2.y5.{st}.wins"][n] for st in STYLES) for n in ODD), "guild builder is y5's best style in the full mix") }}
{{ check(all(F[f"mixed2.y5.{st}.share"][n] > 0.08 for st in STYLES for n in ODD), "y5 keeps all four styles") }}

Who sits next to y5 matters more than how strong the table is overall
(y5's wins and points with that agent on at least one side):

{{ T.mixed2_neighbours(F) }}

- **Strong neighbours cost the most.** Next to another copy of y5 it wins
  only {{ pcts(F["mixed2.nb.y5.wins"]) }}, {{ spanpct([1 - F["mixed2.nb.y5.wins"][n] / F["mixed2.y5.wins"][n] for n in ODD]) }} below its average, and scores
  {{ span([F["mixed2.y5.points"][n] - F["mixed2.nb.y5.points"][n] for n in ODD]) }} points less.
- **A dedicated soldier next to you costs as many points as a strong
  player.** With the military bot beside it, its war points fall to
  {{ sgn(min(at(F["mixed2.nb.military.military"], ODD))) }} to {{ sgn(max(at(F["mixed2.nb.military.military"], ODD))) }}, from {{ sgn(min(F[f"mixed2.nb.{a}.military"][n] for a in T.mixed2_agents(F) if not a.startswith("military") for n in ODD)) }} to {{ sgn(max(F[f"mixed2.nb.{a}.military"][n] for a in T.mixed2_agents(F) if not a.startswith("military") for n in ODD)) }} next to every other agent except the
  poor military bot. At 5p and 7p y5 then scores {{ span(at(F["mixed2.nb.military.points"], (5, 7))) }} points, less
  than next to another y5. The bot itself scores only {{ span(at(F["mixed2.agent.military.points"], ODD)) }}, so y5
  still beats it, but the war is gone.
- **A neighbour who hoards greens is a gift if you leave science to
  them.** Next to the science bot it scores {{ span(at(F["mixed2.nb.science.points"], ODD)) }}, its best result
  against any full-strength agent (only the poor science bot, which also
  hoards greens, matches it), and plays science itself in only
  {{ spanpct(at(F["mixed2.nb.science.science"], ODD)) }} of those games ({{ spanpct(at(F["mixed2.y5.Scientist.share"], ODD)) }} overall). Between two scientists y5 plays
  science in {{ spanpct(at(F["mixed2.nbstyle.Scientist + Scientist.science"], ODD)) }} of games and scores {{ span(at(F["mixed2.nbstyle.Scientist + Scientist.points"], ODD)) }}, its best pair of
  neighbour styles at every count. y5 does not fight its neighbours for
  greens.
- **The weakest neighbour is not the best one.** `random` beside y5 is
  worth fewer points to it than the science bot at every count.
- **Which side matters little.** Splitting by the neighbour's style on
  each side moves y5 by at most {{ num(max(abs(F[f"mixed2.side.right.{st}.points"][n] - F[f"mixed2.side.left.{st}.points"][n]) for st in STYLES for n in ODD)) }} points. Three styles show the same
  sign at every count: a scientist on your right (who passes to you in
  Ages I and III) is worth {{ span([F["mixed2.side.right.Scientist.points"][n] - F["mixed2.side.left.Scientist.points"][n] for n in ODD]) }} points more than one on your left,
  and a merchant soldier there {{ span([F["mixed2.side.right.Merchant soldier.points"][n] - F["mixed2.side.left.Merchant soldier.points"][n] for n in ODD]) }} more, while a civic soldier is
  worth {{ span([F["mixed2.side.left.Civic soldier.points"][n] - F["mixed2.side.right.Civic soldier.points"][n] for n in ODD]) }} more on your left.
{{ check(all(F["mixed2.nb.y5.wins"][n] == min(F[f"mixed2.nb.{a}.wins"][n] for a in T.mixed2_agents(F)) or F["mixed2.nb.champion.wins"][n] == min(F[f"mixed2.nb.{a}.wins"][n] for a in T.mixed2_agents(F)) for n in ODD), "strong neighbours cost the most wins") }}
{{ check(all(F["mixed2.nb.military.military"][n] == min(F[f"mixed2.nb.{a}.military"][n] for a in T.mixed2_agents(F)) for n in ODD), "the military bot takes the most war points") }}
{{ check(all(F["mixed2.nb.military.points"][n] < F["mixed2.nb.y5.points"][n] for n in (5, 7)), "next to the military bot y5 scores less than next to y5 at 5-7p") }}
{{ check(all(F["mixed2.nb.science.points"][n] == max(F[f"mixed2.nb.{a}.points"][n] for a in T.mixed2_agents(F) if not a.endswith("-poor")) for n in ODD), "science bot is the best full-strength neighbour") }}
{{ check(all(F["mixed2.nb.science-poor.points"][n] >= F["mixed2.nb.science.points"][n] - 0.5 for n in ODD), "the poor science bot matches it") }}
{{ check(all(F["mixed2.nbstyle.Scientist + Scientist.points"][n] == max(F[k][n] for k in F if k.startswith("mixed2.nbstyle.") and k.endswith(".points")) for n in ODD), "two scientists is y5's best pair") }}
{{ check(all(F["mixed2.nb.random.points"][n] < F["mixed2.nb.science.points"][n] for n in ODD), "random is worth less than the science bot") }}
{{ check(all(F[f"mixed2.side.right.{st}.points"][n] > F[f"mixed2.side.left.{st}.points"][n] for st in ("Scientist", "Merchant soldier") for n in ODD), "scientist and merchant soldier better on the right") }}
{{ check(all(F["mixed2.side.left.Civic soldier.points"][n] > F["mixed2.side.right.Civic soldier.points"][n] for n in ODD), "civic soldier better on the left") }}
{{ check(not all(F["mixed2.side.right.Guild builder.points"][n] > F["mixed2.side.left.Guild builder.points"][n] for n in ODD) and not all(F["mixed2.side.right.Guild builder.points"][n] < F["mixed2.side.left.Guild builder.points"][n] for n in ODD), "guild builder has no consistent side") }}

**Styles at the fully mixed tables, by clustering.** The styles above
are y5's own four. To compare every agent on one scale,
`rep_mixclust.py` clusters every seat's final tableau (cards per colour
plus stages) at these tables into {{ len(T.clusters(F)) }} groups, named by what they
hold most of. Over all three counts:

{{ T.mixed_clusters(F) }}

The strong agents don't have one style: y5, `champion`, `rollout` and
`ppo-v1` put at most {{ pct(max(T.one(F[f"mixclust.agent.{a}.top_share"]) for a in T.STRONG_AGENTS)) }} of their games in any one
cluster (the older `r1-a` and `s1b-td`: {{ spanpct([T.one(F[f"mixclust.agent.{a}.top_share"]) for a in T.OLDER_NETS]) }}). Each one-lane
bot lands in its own cluster in {{ spanpct([T.one(F[f"mixclust.agent.{a}.top_share"]) for a in T.LANE_BOTS]) }} of its games; the habit
bots (wonder, banker, buyer, chainer, denier) spread out like the strong
agents ({{ spanpct([T.one(F[f"mixclust.agent.{a}.top_share"]) for a in T.HABIT_BOTS]) }}), because a habit is not a lane. And the agent
matters more than the cluster: y5 wins {{ spanpct([T.one(F[f"mixclust.within.y5.{c}.wins"]) for c in T.clusters(F)]) }} in every cluster, more
than the best cluster's average. purple+brown (guilds on a resource base)
is y5's best cluster by wins; balanced, a little of everything, is its
worst.

**When y5 changes style.** Three things decide which cluster y5 ends
in. First, the board. Predicting y5's cluster from its board alone is
right {{ pct(T.one(F["mixclust.predict.board"])) }} of the time, against {{ pct(T.one(F["mixclust.predict.nothing"])) }} from always guessing the most common cluster. The player count adds nothing
({{ pct(T.one(F["mixclust.predict.count"])) }}):

{{ T.board_clusters(F) }}

Babylon, Ephesos and Halikarnassos (the science boards of rule 1) end in
green+grey most often. Gizah, Olympia and Rhodos almost never do
({{ spanpct([T.one(F[f"mixclust.board.{b}.green+grey"]) for b in ("Gizah", "Olympia", "Rhodos")]) }}), and fight instead. Alexandria leans to purple+brown.
Second, the neighbours. y5 is less likely to end in a cluster a
neighbour ends in, in every cluster but balanced:

{{ T.avoidance(F) }}

This is rule 4 and rule 13 at work: with a neighbour in green+grey, y5
lands there in {{ pct(T.one(F["mixclust.avoid.green+grey.with"])) }} of games, against {{ pct(T.one(F["mixclust.avoid.green+grey.without"])) }} without one. Both
sides choose as the game goes, so this shows that y5's style and its
neighbours' go apart, not who moves first. Adding the neighbours'
clusters to the board doesn't improve the prediction
({{ pct(T.one(F["mixclust.predict.board, count and neighbours"])) }}): there are too many combinations for the games we
have. Third, and largest, the deal. In {{ pct(1 - T.one(F["mixclust.predict.board"])) }} of games y5 ends outside its
board's usual cluster. The board and the neighbours leave that open; rules
2 and 5 show what steers it: the greens and doubles a deal brings in
Age I. The one-lane bots can't do this. They play their lane whatever
the board, the neighbours or the cards.
{{ check(all(max(T.clusters(F), key=lambda c: T.one(F[f"mixclust.board.{b}.{c}"])) == "green+grey" for b in ("Babylon", "Ephesos", "Halikarnassos")), "the science boards end in green+grey most often") }}
{{ check(all(T.one(F[f"mixclust.board.{b}.green+grey"]) < 0.06 for b in ("Gizah", "Olympia", "Rhodos")), "the fighting boards almost never end in science") }}
{{ check(max(T.clusters(F), key=lambda c: T.one(F[f"mixclust.board.Alexandria.{c}"])) == "purple+brown", "Alexandria leans to purple+brown") }}
{{ check(all(T.one(F[f"mixclust.avoid.{c}.with"]) < T.one(F[f"mixclust.avoid.{c}.without"]) - 0.02 for c in T.clusters(F) if c != "balanced"), "y5 is less likely in a neighbour's cluster") }}
{{ check(abs(T.one(F["mixclust.avoid.balanced.with"]) - T.one(F["mixclust.avoid.balanced.without"])) < 0.01, "balanced shows no avoidance") }}
{{ check(T.one(F["mixclust.predict.board"]) > T.one(F["mixclust.predict.nothing"]) + 0.08, "the board predicts y5's cluster") }}
{{ check(abs(T.one(F["mixclust.predict.count"]) - T.one(F["mixclust.predict.nothing"])) < 0.02, "the count adds nothing") }}
{{ check(T.one(F["mixclust.predict.board, count and neighbours"]) < T.one(F["mixclust.predict.board"]) + 0.02, "neighbours add nothing to the prediction") }}

Crowding is the clearest effect. With one neighbour in y5's own
cluster it scores {{ span([F["mixclust.crowd.0.points"][n] - F["mixclust.crowd.1.points"][n] for n in ODD]) }} points less, at every count
(two such neighbours are rare, {{ span([F["mixclust.crowd.2.seats"][n] for n in ODD], 0) }} games):

{{ T.crowding(F) }}
{{ check(all(T.one(F[f"mixclust.agent.{a}.top_share"]) < 0.4 for a in T.STRONG_AGENTS), "strong agents spread over clusters") }}
{{ check(all(T.one(F[f"mixclust.agent.{a}.top_share"]) > 0.7 for a in T.LANE_BOTS), "lane bots stay in one cluster") }}
{{ check(all(T.one(F[f"mixclust.agent.{a}.top_share"]) < 0.5 for a in T.HABIT_BOTS), "habit bots spread out") }}
{{ check(min(T.one(F[f"mixclust.within.y5.{c}.wins"]) for c in T.clusters(F)) > max(T.one(F[f"mixclust.cluster.{c}.wins"]) for c in T.clusters(F)), "y5 in its worst cluster beats every cluster's average") }}
{{ check(max(T.clusters(F), key=lambda c: T.one(F[f"mixclust.within.y5.{c}.wins"])) == "purple+brown", "purple+brown is y5's best cluster by wins") }}
{{ check(min(T.clusters(F), key=lambda c: T.one(F[f"mixclust.within.y5.{c}.wins"])) == "balanced", "balanced is y5's worst cluster") }}
{{ check(all(F["mixclust.crowd.1.points"][n] < F["mixclust.crowd.0.points"][n] - 1 for n in ODD), "a neighbour in y5's cluster costs over a point") }}

### Testing the playbook: a rule bot

*Source: `playbook_bot.py` with `arena_one.py`; results in `arena-results.txt`, read by `rep_arena.py`.*

To check that these rules carry y5's strength, `PlaybookBot` plays *only*
by them. In Ages I and II it picks a lane from board, doubles and greens
(rules 1, 5), then scores each card by the count's Bradley-Terry list for
that lane and age. On top of the list it builds the double or first brown
and skips a red bought from a neighbour (rule 7), takes a red when a
neighbour has as many shields, values stages per age and on an age's last
pick (rules 8, 12), opens Age II with Caravansery (rule 9) and prefers an
Age II double brown that nobody near makes. A coin paid costs a little and
a chain earns a little. In Age III it drops the list and counts points
(rule 10): each move's points now, war points weighted less while the war
can still change, a third of a point per coin. One seat plays the bot, the
other seats play the opponent, over the same 2,000 deals for every bot:

{{ T.bot_scale(F) }}

Thirteen rules and a card list beat every hand-written agent we have by a
wide margin. Against y5 they are still about {{ num(mean([F["general.points"][n] for n in ODD]) - mean(at(F["arena.PlaybookBot vs y5 2000.points"], ODD)), 0) }} points short of y5's own
average.

**The most important tactics.** Removing one rule at a time shows which
ones carry the bot (5p; base {{ T.run(F, "PlaybookBot vs y5 2000") }} against y5 and
{{ T.run(F, "PlaybookBot vs tuned 2000") }} against `tuned`; ranked by the points lost against both,
the bold rows lose 2 or more):

{{ T.ablations(F) }}

Four tactics carry the bot:

1. **Count points in Age III** (rule 10). The biggest single loss
   against y5, {{ num(-T.gain(F, "NoPointsIII", "PlaybookBot", "y5", 2000)) }} points, and {{ num(-T.gain(F, "NoPointsIII", "PlaybookBot", "tuned", 2000)) }} against `tuned`.
2. **Value wonder stages** (rules 8, 12). Without them the bot loses
   {{ num(-T.gain(F, "NoStage", "PlaybookBot", "y5", 2000)) }} points against y5 and {{ num(-T.gain(F, "NoStage", "PlaybookBot", "tuned", 2000)) }} against `tuned`, the most of any rule.
3. **Resources before shields in Age I** (rule 7). {{ num(-T.gain(F, "NoResource", "PlaybookBot", "y5", 2000)) }} points against y5,
   {{ num(-T.gain(F, "NoResource", "PlaybookBot", "tuned", 2000)) }} against `tuned`. The brown half (build the double or the first
   brown) carries most of it; skipping a bought red adds little on its own.
4. **Pick a lane** (rules 1, 5). {{ num(-T.gain(F, "NoLane", "PlaybookBot", "y5", 2000)) }} points against y5, {{ num(-T.gain(F, "NoLane", "PlaybookBot", "tuned", 2000)) }} against `tuned`.

Everything else moves the score by under a point against either field,
which at 2,000 shared deals is close to noise (one standard error of the
win share is about {{ pct(F["arena.PlaybookBot vs y5 2000.se"][5]) }} against y5). The coin cost, the Age II
browns and Caravansery help a little against y5 and not against `tuned`;
the shield-gap rule and keeping up help a little against `tuned` only; the
chain bonus and the first single brown add nothing the card lists don't
already give. Each removal is a model of what a player loses by ignoring
that rule while following all the others.
{{ check([b for b, _, _ in sorted(T.ABLATIONS, key=lambda b: -T.ablation_loss(F, b[0]))][:3] == ["NoStage", "NoPointsIII", "NoResource"], "stages, the Age III count and resources are the top three") }}
{{ check(all(T.gain(F, b, "PlaybookBot", o, 2000) < -0.9 for b in ("NoStage", "NoPointsIII", "NoResource", "NoLane") for o in T.ABLATION_FIELDS), "the four big rules each cost about a point or more against both fields") }}
{{ check(all(T.ablation_loss(F, b) < 1.5 for b, _, _ in T.ABLATIONS if b not in ("NoStage", "NoPointsIII", "NoResource", "NoBrownBonus", "NoLane")), "every other rule is worth under 1.5 points across both fields") }}
{{ check(T.ablation_loss(F, "NoBrownBonus") > 2 * T.ablation_loss(F, "NoBoughtRed"), "the brown half carries rule 7") }}
{{ check(all(F["arena.PlaybookBot vs tuned 2000.wins"][n] > 2.5 / n for n in ODD), "the bot beats tuned by a wide margin") }}

**How the bot got here.** The first version (V1 in `arena-results.txt`)
had only the lane, the card lists, stage values, a coin cost, a chain bonus
and the shield-gap rule. Its two later additions came from where it
disagreed with y5. Scoring a guild by the points it already earns helped
a little ({{ T.run(F, "GuildValueV1 vs y5 1000") }} against y5, against the plain bot's {{ T.run(F, "PlaybookBotV1 vs y5 1000") }});
the guild rule later became part of counting points in Age III. Rule 7 was
the most common disagreement: y5 takes the brown over the red in
{{ spanpct(F["brown.y5"]) }} of those Age I choices, and V1 had no rule for it. Adding it
(`BrownFirstV1`) scored {{ T.run(F, "BrownFirstV1 vs tuned 1000") }} against `tuned` (the guild-rule bot:
{{ T.run(F, "GuildValueV1 vs tuned 1000") }}). Changing the coin cost (0.06, 0.25) or the stage values
(lower, higher) on V1 moved its score by at most {{ num(max(abs(F[f"arena.{b}V1 vs y5 400.points"][5] - F["arena.PlaybookBotV1 vs y5 400.points"][5]) for b in ("CoinLow", "CoinHigh", "StageLow", "StageHigh", "Crowded"))) }} points.

The rest of the gap is in what the rules don't capture:
reading the hands that come round, sequencing picks so the best card still
arrives, and pricing purchases.

### A fitted scorer: closer to y5

*Source: `collect_fit.py`, `fit_scorer.py` (weights in `fit-weights.json`, details in `out-fit.txt`), `FitBot` and `CountBot` in `playbook_bot.py`.*

The rule bot picks what y5 picks in {{ spanpct(F["fit.agree.bot"]) }} of decisions. Where
they differ is concentrated: in Age I the agreement is {{ pct(F["fit.agree.bot.I"]) }}, against
{{ pct(F["fit.agree.bot.II"]) }} in Age II and {{ pct(F["fit.agree.bot.III"]) }} in Age III, and the most common difference is
the bot taking a red where y5 takes a brown ({{ pct(F["fit.pair.red.brown"]) }} of all decisions). A tree
on the decision's context (`out-fit.txt`) puts the worst of it in the
first picks of Age I, with six or seven cards in hand: y5 builds its
resources first and its shields later.

So `fit_scorer.py` fits a readable scorer to y5's picks instead. Each
legal move gets a few features (the points, science points and war points
it adds now, coins gained and paid, its colour, its rule-bot priority,
resources, chains, and when a stage is built), and the weights are fitted
by maximum likelihood separately for each age and lane, on {{ num(F["fit.decisions"], 0) }} decisions
at 3–7 players. Agreement with y5 on held-out deals:

{{ T.fit_agreement(F) }}

Counting points and coins alone barely beats the card lists. The full
scorer gets about two picks in three. Fitting only the seats that won, or
separate weights per player count, adds nothing. In the arena:

{{ T.fit_arena(F) }}

Against the first rule bot, `FitBot` was a big step: against `tuned` it
wins {{ pct(F["arena.FitBot vs tuned 1000.wins"][5]) }} where V1 wins {{ pct(F["arena.PlaybookBotV1 vs tuned 1000.wins"][5]) }}, and against y5 it closes
{{ num(F["arena.FitBot vs y5 1000.points"][5] - F["arena.PlaybookBotV1 vs y5 1000.points"][5]) }} of V1's {{ num(F["general.points"][5] - F["arena.PlaybookBotV1 vs y5 1000.points"][5]) }}-point gap at 5p. The counting scorer alone is worse
than V1, so the card lists carry knowledge that points and coins don't.
What the fit found then went back into the rules: build the brown (rule 7),
count points in Age III (rule 10), a stage on an age's last pick (rule 12).
With them today's `PlaybookBot` scores {{ num(F["arena.PlaybookBot vs y5 2000.points"][5]) }} points against y5 at 5p,
{{ sgn(F["arena.PlaybookBot vs y5 2000.points"][5] - F["arena.FitBot vs y5 1000.points"][5]) }} on `FitBot`, while staying a handful of readable rules. A slice of the weights (per point, coin,
resource or card; priority is the card list's log Bradley-Terry strength,
so +1 there makes a card e ≈ 2.7 times as likely):

{{ T.fit_weights(F) }}

How to read it: in Age I y5 buys resources and follows the card list, and
pays neighbours reluctantly. Later the current points count more, purple
dominates Age III, and a stage is worth building mainly on the last pick
of an age, when the alternative is a discard.
{{ check(all(F["fit.agree.full"][n] > F["fit.agree.bot"][n] + 0.07 for n in ALL), "the full scorer agrees with y5 far more than the rule bot") }}
{{ check(all(F["fit.agree.count"][n] < F["fit.agree.full"][n] - 0.05 for n in ALL), "counting alone is well below the full scorer") }}
{{ check(all(abs(F[f"fit.agree.{m}"][n] - F["fit.agree.full"][n]) < 0.02 for m in ("full-winners", "full-by-count") for n in ALL), "winners-only and per-count fits add nothing") }}
{{ check(F["fit.agree.bot.I"] < min(F["fit.agree.bot.II"], F["fit.agree.bot.III"]), "Age I has the least agreement") }}
{{ check(F["fit.pair.red.brown"] == max(F[k] for k in F if k.startswith("fit.pair.")), "red for brown is the most common difference") }}
{{ check(all(F["arena.FitBot vs y5 " + str(d) + ".points"][n] > F["arena.PlaybookBotV1 vs y5 " + str(d) + ".points"][n] + 2 for n, d in ((3, 300), (5, 1000), (7, 600))), "FitBot beats V1 against y5 at every count") }}
{{ check(F["arena.CountBot vs y5 1000.points"][5] < F["arena.PlaybookBotV1 vs y5 1000.points"][5], "counting alone is worse than V1") }}
{{ check(F["arena.PlaybookBot vs y5 2000.points"][5] > F["arena.FitBot vs y5 1000.points"][5], "today's rule bot passes FitBot against y5") }}
{{ check(F["fit.w.full.III.science.purple"] == max(F[f"fit.w.full.III.science.{c}"] for c in ("brown", "grey", "blue", "yellow", "red", "green", "purple")), "purple is the top colour in Age III") }}
{{ check(all(F[f"fit.w.full.{a}.{lane}.stage on last pick"] > 0 for a, lane in T.FIT_COLUMNS), "a stage on the last pick is always favoured") }}

