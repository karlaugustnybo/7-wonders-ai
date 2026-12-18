# Play like y5

y5 (`checkpoints_hub/y5-heavy-forks/best.pt`) is our strongest network. This is
a playbook for a human who wants to play the way it does: general rules first,
then one section per player count with the numbers behind them.

Everything here comes from y5 playing itself on Day sides. That is 3,000 / 2,000
/ 1,500 / 1,200 / 1,000 deals at 3 / 4 / 5 / 6 / 7 players, logging every
decision (hand, what was affordable at what price, the move, and both
neighbours' state). [strategy.md](strategy.md) compares y5 with top human
players and explains *why* it plays this way; this file is the *how*.

How to read the numbers:

- **Wins** is the share of games a group of seats won (a shared first place
  counts). Compare it with the even share, one game in n: 33% at 3p, 25% at 4p,
  20% at 5p, 17% at 6p and 14% at 7p. A 5p group that wins 40% wins twice its
  share. For a group of 300 seats the standard error is about 3 percentage
  points at 3p and 2 at 7p; for the style and lane groups (thousands of seats)
  about 1.
- **Five numbers** joined by slashes, like 37 / 32 / 24 / 19 / 17%, are 3p / 4p
  / 5p / 6p / 7p; fewer carry a label. — marks a cell with too few seats.
- **Points** are the average final score; y5 self-play averages 55–56.
- **Lanes**: *science* = 4+ greens at the end; *military* = 2+ reds, otherwise;
  *neither* = the rest.
- **Styles** split the finished tableau with four rules a human can apply:
  **Scientist** 4+ greens; else **Guild builder** 2+ purples; else **Civic
  soldier** blues ≥ yellows; else **Merchant soldier**. (strategy.md Part 8 used
  k-means instead; the groups are similar but the shares differ.)
- **Doubles** are the Age I either/or resource cards: Timber Yard, Clay Pit,
  Excavation, Forest Cave, Tree Farm, Mine.
- Win rates of end states mix cause and effect: a scientist with 8 greens won
  partly *because* the deal let it reach 8. Read them as "where y5's good games
  end up", not as pure causal effects.

## Part 1: The general playbook

### The game in one paragraph

*Source: `rep_script.py`, `rep_general.py` on the self-play decisions.*

y5 decides its lane by the end of Age I and almost never changes it. In Age I it
takes a double or a grey, then either greens (scientist) or reds and browns
(everyone else). In Age II it takes its two or three best cards early: greens
for the scientist, Caravansery and Stables for the others. It then builds wonder
stages on the last two or three picks. In Age III it takes its point cards:
greens, big blues, or guilds and Arena/Lighthouse. The final pick is a stage or
a discard. It never builds a wonder stage in Age I unless it is Alexandria, and
it almost never hate-builds. It denies cards by burying them under its stages.

### Thirteen rules

*Source: `rep_rules.py` and the reports named in the sections below.*

1. **Pick a lane from the board and the first hand.** Halikarnassos, Ephesos and
   Babylon go science unless the first hand offers a double; every other board
   fights. This one decision is worth 1.0 points a game to the rule bot below.
   The trees in each count section show y5's exact split.
2. **Commit by the end of Age I.** With two greens after Age I, y5 finishes a
   scientist 98–99% of the time and wins 37 / 32 / 24 / 19 / 17% (56.4–57.6
   points). One green is the trap: 18 / 17 / 11 / 6 / 7% (52.1–53.6 points),
   below the even share at every count and below no greens at all. Three or
   more: 63 / 74 / 60 / 53 / 39% (63.0–65.7 points).
3. **Science is all or nothing.** Scientists who reach 8+ greens win 59 / 61 /
   49 / 38 / 30% (61.8–63.3 points); with 4–6 greens they win 20 / 18 / 11 / 7 /
   7% (52.3–53.5 points), below the even share. If you cannot see a route to 8
   greens, don't start.
4. **One scientist per neighbourhood.** A guild builder between two scientists
   wins 83 / 54 / 74 / 68 / 59% (61.9–67.6 points), more than twice the even
   share. The only scientist at the table wins 46 / 57 / 46 / 45 / —%; a second
   scientist cuts each to 9 / 18 / 18 / 16 / 20%.
5. **Doubles make a soldier or a guild builder.** With 2+ doubles after Age I,
   the guild builder wins 54 / 36 / 29 / 26 / 27% (58.4–60.2 points), the best
   style from that start. With no double the scientist is the best style (38 /
   37 / 26 / 19 / 16%) and every other style wins below the even share.
6. **Two double holders side by side both fight, and both lose.** See [the
   neighbour section](#neighbours-and-the-table).
7. **Doubles first, and resources before shields, in Age I.** With a double
   brown in hand y5 builds a brown 83% of the time, whatever else is on offer. A
   single brown is just a card: with none built yet and only singles on offer,
   y5 builds one 28% of the time. Against a red it is different. When the hand
   offers both a red and a brown that y5 can build, it takes the brown 51–56% of
   the time: a double brown 100% of the time before its first brown and 95%
   after it, its first single brown 72%, and a brown over a red it would have to
   buy from a neighbour 93%. Otherwise, with a brown already built, no double on
   offer and a free red, it takes the red (the brown only 12%). Then **fight
   only to stay level, and stop when you are ahead.** y5's soldiers build an
   affordable red 80–84% of the time in Age I when 1–2 shields behind their
   stronger neighbour, and 48–55% when level. With 3+ shields ahead in Age II
   they take it only 4–18% of the time.
8. **Age II is the wonder age.** Every board builds most of its stages in Age II
   (1.3–2.3 per seat), on the *last* picks: the final pick of Age II is a stage
   58–64% of the time. Only Alexandria starts in Age I.
9. **Age II opens with Caravansery** (the first pick 15–25% of the time, taken
   63–76% of the time when affordable, 80–91% by soldiers). Then Stables. A
   scientist opens Age II with Dispensary, Laboratory, School or Library.
10. **Age III is for points: count them.** Add up what each move scores right
    now (the card's points, the science and war points it adds, three coins to a
    point) and take the largest. y5's pick is worth the most points now in 66%
    of its Age III decisions. Greens obey the count like everything else: a
    scientist offered a green takes it 90% of the time when it adds 2+ points
    more than the best other card, 55% when they are within a point, and 27%
    when another card scores 2+ more. So scientists still take greens (2.5–2.6
    in Age III), civic soldiers Senate, Pantheon, Palace, Gardens, Town Hall,
    guild builders 2+ guilds (Builders, Philosophers, Decorators, Shipowners),
    merchant soldiers Arena, Ludus, Lighthouse: those are the cards that score
    most for each.
11. **Bury what the next player needs.** When y5 builds a stage or discards from
    a hand holding a green, it buries the green 82–91% of the time in Age II if
    the player it passes to is a scientist, against 38–61% otherwise.
12. **End with a stage or a discard, not a weak card.** The last Age III pick is
    a discard 18–23% of the time and a stage 14–21% of the time. Discarding pays
    3 coins (a point) and denies the card.
13. **Play the lane the table leaves open.** Against `tuned`, which plays
    science in 44–63% of its seats, y5's science share falls from 32–36% to 6–7%
    and it builds the guilds that score off its neighbours. At mixed tables it
    plays science in 35–41% of games between two strong neighbours and 14–19%
    between two `tuned`, and its war points climb from +5.3 to +17.0 as its
    neighbours get weaker (see
    [Adapting](#adapting-night-sides-and-weaker-tables)).

### A decision tree for a human

*Source: summarises the sections below; the splits come from `rep_trees.py`.*

```
OPENING (Age I, pick 1)
├─ Board is Halikarnassos, Ephesos or Babylon?
│  ├─ no double in hand ............ SCIENCE: take a grey (Press/Glassworks/Loom) or a green
│  └─ double in hand ............... take the double; decide after pick 3
└─ Other board (Alexandria: either)
   ├─ double in hand ............... take it (73–82% for Timber Yard) → SOLDIER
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
│                                    5–7p against an equal: keep going (15–31% wins,
│                                    even 14–20%)
├─ A neighbour never fights ........ take the cheap reds: that war is free
└─ Neighbour is Rhodos or Olympia .. expect to lose that war; score elsewhere
```

### Lanes and styles at every count

*Source: `rep_general.py`.*

|  | 3p (even 33%) | 4p (even 25%) | 5p (even 20%) | 6p (even 17%) | 7p (even 14%) |
|---|---|---|---|---|---|
| **Scientist**: share, wins, points | 36%, **39%**, 57.0 | 34%, **35%**, 56.9 | 32%, **26%**, 56.9 | 31%, 18%, 56.9 | 32%, 16%, 57.0 |
| **Guild builder**: share, wins, points | 27%, 37%, 57.2 | 27%, 25%, 56.0 | 28%, 22%, 56.2 | 27%, **20%**, 57.4 | 23%, **17%**, 57.2 |
| **Civic soldier**: share, wins, points | 26%, 26%, 55.2 | 28%, 17%, 53.8 | 26%, 15%, 53.8 | 26%, 15%, 55.6 | 29%, 13%, 55.3 |
| **Merchant soldier**: share, wins, points | 11%, 25%, 54.2 | 11%, 12%, 52.2 | 15%, 12%, 53.3 | 16%, 11%, 54.7 | 16%, 9%, 54.3 |
| lane science / military / neither | 36 / 61 / 3% | 34 / 58 / 8% | 32 / 58 / 10% | 31 / 56 / 12% | 32 / 57 / 11% |
| mean points | 56.3 | 55.3 | 55.4 | 56.3 | 56.1 |

Science is the best lane at 3–5 players. At 6–7 it is matched by the guild
builder, because a big table has more scientists (two or three) splitting the
greens. The merchant soldier is the worst style at every count. y5 lands there
when the soldier plan lacks resources, so treat it as a fallback, not a plan.

### How many cards of each kind, per age

*Source: `rep_general.py`; card values `rep_percard.py`.*

Averages per seat at 5 players (the other counts are in their sections and
differ by at most 0.4 card in any cell):

| Style | Age | brown | grey | blue | green | red | yellow | purple | stage | discard |
|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | I | 1.0 | 1.2 | 0.7 | **1.9** | 0.2 | 0.8 |  | 0.1 | 0.2 |
|  | II | 0.6 | 0.3 | 0.5 | **2.2** | 0.3 | 0.5 |  | 1.5 | 0.2 |
|  | III |  |  | 0.8 | **2.5** | 0.4 | 0.6 | 0.9 | 0.6 | 0.2 |
| Guild builder | I | **2.5** | 0.3 | 0.9 | 0.1 | 1.1 | 0.7 |  | 0.3 | 0.1 |
|  | II | 0.7 | 0.5 | 0.7 | 0.1 | 0.8 | 0.9 |  | **2.1** | 0.1 |
|  | III |  |  | 1.2 | 0.1 | 0.6 | 1.2 | **2.3** | 0.3 | 0.3 |
| Civic soldier | I | **2.5** | 0.2 | 1.3 | 0.1 | 1.1 | 0.5 |  | 0.2 | 0.1 |
|  | II | 0.8 | 0.5 | 0.9 | 0.1 | 0.9 | 0.8 |  | **1.7** | 0.2 |
|  | III |  |  | **2.1** | 0.1 | 0.7 | 1.3 | 0.7 | 0.6 | 0.5 |
| Merchant soldier | I | **2.3** | 0.1 | 0.6 | 0.1 | 1.4 | 1.1 |  | 0.2 | 0.1 |
|  | II | 0.5 | 0.2 | 0.5 | 0.1 | 1.2 | 1.2 |  | **2.1** | 0.1 |
|  | III |  |  | 1.2 | 0.1 | 0.8 | **2.2** | 0.7 | 0.5 | 0.5 |

A 5p scientist ends with about 6.7 greens, 1.5 greys and 1.7 browns. It buys the
rest from its neighbours (2.0 cards for 7 coins in Age III). Every other style
builds about 3 browns, nearly all in Age I, and spends Age II on stages.

**What one card is worth at the end.** Each scoring source divided by the cards
that feed it, over all three ages (3p / 5p / 7p, every style):

| | blue | scientist's green | soldier's red | stage |
|---|---|---|---|---|
| points per card | 4.6–5.3 | 4.9–5.1 | 3.1–3.6 | 2.7–3.6 |

A blue and a scientist's green are worth about the same, 5 points each. A red is
worth 3 net (military points include the defeat tokens). A stage counts only its
printed points here. Scientists' stages average less (2.7–2.8 against 3.4–3.6)
because scientists crowd onto Babylon and Halikarnassos (57% of 5p scientists,
against 29% if every board were equally likely), whose middle stage gives a
science symbol or a discard build instead of points (2.3 and 2.7 points per
stage for 5p scientists there). Gizah's stages pay the most: 4.7–4.8 points each
at 5p.

### The first pick

*Source: `rep_opening.py`.*

The first card of the game is usually a resource, and it already says a lot
about the lane (share of seats, then their wins and points, then the share that
ends as a scientist, over all five counts):

| first pick | 3p (even 33%) | 5p (even 20%) | 7p (even 14%) | ends as scientist |
|---|---|---|---|---|
| a double | 47%: wins 35%, 56.6 | 51%: wins 19%, 55.4 | 52%: wins 16%, 56.6 | 12–15% |
| a grey | 23%: wins 37%, 56.9 | 14%: wins 25%, 56.7 | 17%: wins 16%, 56.5 | **79–84%** |
| a single brown | 15%: wins 26%, 55.3 | 15%: wins 18%, 54.2 | 11%: wins 12%, 55.1 | 8–17% |
| a green | 6%: wins 32%, 56.4 | 9%: wins 28%, 57.2 | 7%: wins 13%, 56.6 | **87–91%** |
| a blue, yellow or red | 1–5% each: wins 28–29% | 2–5% each: wins 11–16% | 2–6% each: wins 9–10% | 1–37% |

A grey first pick is a science opening: the greens are paid with papyrus, glass
and loom, and 79–84% of seats that open with a grey end with 4+ greens. A double
opening keeps every lane open. Opening with a blue, yellow or red is rare and
usually means the hand had nothing better.

When a green and a double are both buildable on pick 1 (18–21% of seats), y5
takes the double 74–85% of the time. The few greens it takes instead win 35 / 35
/ 25 / 17 / 12% of their games at 3–7p, against 35 / 26 / 22 / 20 / 19% for the
doubles, and with 92–265 seats per count that difference is noise. There is no
clear "right" answer there: it's a lane decision, settled by board and
neighbours (rules 1–5), not by the first card.

### Science

*Source: `rep_parts.py` (Science), `rep_green.py`, `rep_cards.py`.*

- **Timing.** The first green comes on Age I pick 1–3 in 71–76% of science
  seats. Greens after Age I / II / III: 1.7–2.0 / 4.1–4.4 / 6.7–7.1.
- **Greys first.** Scientists end Age I with 1.2–1.6 greys, other seats with
  0.2–0.4. Press, Glassworks and Loom are the scientist's usual first pick; the
  greens follow because the scientist can then afford them.
- **Cards.** Age I: Scriptorium, Workshop, Apothecary. Age II: Dispensary,
  Laboratory, School, Library (taken 65–83% of the time when affordable at 5p).
  Age III: Study, Academy, Observatory, Lodge, University, plus the Scientists
  Guild (41–67% at 5p).
- **Shapes.** The commonest final is (3,2,2), then (3,3,2) or (3,2,1): about
  1.5–1.6 complete sets and 33–36 science points. Winners average 43–45.
- **Military.** Scientists end with 1.8–2.2 shields and lose 1.0–2.7 points of
  war. They do not fight back.
- **What the next green is worth.** A green adds (new count)² − (old count)²
  points, plus 7 when it completes a set. With (2,2,1), a second tablet adds 3+7
  = 10; a third compass when you have (2,1,1) adds 5. y5's take rate when a
  green is affordable, by what the best one adds right now (`rep_green.py`, 3p /
  5p / 7p; "scientists" = seats that end with 4+ greens; empty cells have under
  80 cases):

|  | worth 1–2 | 3–4 | 5–6 | 7–8 | 9–10 | 11+ |
|---|---|---|---|---|---|---|
| scientists, Age I | 67–83% | 96–99% |  |  |  |  |
| scientists, Age II | 70–87% | 88–97% | 93–94% | 88–97% | 100% |  |
| scientists, Age III | 46–53% | 48–62% | 63–77% | 66–75% | 64–77% | 84–88% |
| others, Age II | 2–4% | 32–41% | 4% |  |  |  |
| others, Age III | 1–2% | 12–19% | 14–21% | 3–10% |  |  |

  In Ages I and II a scientist takes nearly every green worth 3 or more, because
  each one makes the later ones bigger. In Age III, with few picks left, it
  takes only about half of the small ones and passes 23–36% of the 9–10-point
  greens. When it passes an affordable green in Age III it takes a blue
  (31–44%), another guild (18–23%), a yellow (9–18%), the Scientists Guild
  (9–17%, a wildcard often worth as much) or a stage (9–13%). Non-scientists
  take a green almost only when it's worth 3–4 points (their second or third
  green), not to deny.

### Military

*Source: `rep_parts.py` (Military), `rep_shields.py`.*

|  | Age I | Age II | Age III |
|---|---|---|---|
| soldier's shields at the end of the age | 1.1–1.4 | 3.6–4.0 | 5.9–6.5 |
| soldier wins / ties / loses its wars | 55–64 / 16–28 / 16–20% | 67–70 / 7–9 / 23–25% | 66–70 / 6–8 / 24–28% |
| won by 3+ shields | 1% | 60–66% | 77–80% |

The soldier lane averages +10.3 to +11.0 military points. When the soldier wins
an Age III war it usually wins by a lot. The extra reds come from Age II
(Stables, Archery Range, Walls, Training Ground), when the shields per card
double.

Chance of building a red, given one is affordable, by shields minus the stronger
neighbour (soldiers / scientists, range over 3–7p; — means under 30 cases):

| gap | −2..−1 | 0 | +1..+2 | +3 or more |
|---|---|---|---|---|
| Age I | 80–84% / 12–24% | 48–55% / 6–9% | 47–54% / 16–37% | — |
| Age II | 53–63% / 12–17% | 59–69% / 28–75% | 45–53% / 29–54% | 4–18% |
| Age III | 23–26% / 13–21% | 24–32% / 20–29% | 16–21% / 18–22% | 3–6% / 3–6% |

Read: in Age I a soldier who is behind almost always catches up. In Age III y5
rarely builds reds at all (Arena and Ludus are yellow). The Age III wars are
decided by the Age II lead.

**How many shields win a war.** The chance of beating one neighbour, by your
total shields at the end of the age (y5 tables; 3p / 5p / 7p; bold is the first
total that wins 80% everywhere):

| your shields | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Age I | 36 / 43 / 52% | **100 / 85 / 86%** | — / 100 / 100% |  |  |  |  |  |
| Age II | 14 / 28 / 31% | 32 / 44 / 42% | 45 / 57 / 61% | 80 / 72 / 72% | **94 / 82 / 81%** | 100 / 93 / 92% | 100 / 98 / 93% | — / — / 94% |
| Age III | 5 / 9 / 14% | 15 / 22 / 23% | 27 / 37 / 37% | 42 / 49 / 52% | 52 / 56 / 60% | 66 / 65 / 69% | 87 / 74 / 76% | **92 / 81 / 82%** |

So 2 shields win most Age I wars, 5 win four in five Age II wars, and an Age III
war is a coin flip at 4–5 shields and safe only at 8 or more. Ties (no tokens
either way) end 25–28% of Age I wars at 5–7p and 16% at 3p, but only 5–8% of
later ones.

### Wonders

*Source: `rep_parts.py` (Wonder stages), `rep_stage.py`, `rep_halik.py`.*

|  | Age I | Age II | Age III | all 3 stages | wonder pts |
|---|---|---|---|---|---|
| Alexandria | 0.40–0.47 | 1.77–1.97 | 0.27–0.36 | 77–84% | 8.2–8.8 |
| Olympia | 0.10–0.18 | 1.90–2.33 | 0.43–0.63 | 80–90% | 8.5–9.3 |
| Gizah | 0.13–0.20 | 1.51–1.81 | 0.64–0.74 | 55–67% | 11.3–12.5 |
| Ephesos | 0.09–0.20 | 1.71–1.92 | 0.54–0.61 | 74–79% | 8.0–8.4 |
| Halikarnassos | 0.04–0.16 | 1.57–1.76 | 0.61–0.63 | 50–57% | 6.3–6.8 |
| Babylon | 0.04–0.13 | 1.47–1.56 | 0.51–0.57 | 27–43% | 4.7–5.9 |
| Rhodos | 0.12–0.20 | 1.34–1.71 | 0.45–0.51 | 39–52% | 5.7–6.6 |

(3p, 5p and 7p; stages built per age per seat.) The stage card is chosen to
deny. In Age II y5 buries mostly browns (23–32% of stage cards) and greens
(17–22%). In Age III it buries reds and greens at 5–7p (38–42% and 25%), the
cards a soldier or scientist downstream would take; at 3p it buries greens (41%)
and guilds (26%).

**When to build a stage.** How often y5 builds a stage when it can (3p, 5p, 7p):

| pick | 1 | 2 | 3 | 4 | 5 | 6 (last) |
|---|---|---|---|---|---|---|
| Age I | — | 0% | 1–3% | 4–5% | 8–11% | 12–22% |
| Age II | 6–8% | 11–17% | 21–25% | 37–42% | 56–57% | 77–83% |
| Age III | 4–9% | 5–12% | 9–12% | 19–25% | 32–41% | 52–63% |

| stage costs, in coins | 0 | 2 | 4+ |
|---|---|---|---|
| Age I | 30–34% | 21–33% | 2–5% |
| Age II | 46–53% | 38–41% | 29–31% |
| Age III | 21–26% | 19–25% | 18–20% |

So: in Age I, build a stage only if it costs nothing (most Age I stages cost 4+
coins in purchases when they are possible at all). In Age II, the stage takes
over from pick 4–5 on. A free stage is built about half the time, and once one
stage is up y5 builds the next far more readily (47–54% against 27–29% with
none). In Age III, the stage is mostly the last-pick alternative to a discard.

**What Halikarnassos takes from the discard pile.** Of the free discard-pile
builds we can identify (those whose pile still holds an earlier age's cards,
908–1,157 per count), a Halikarnassos scientist takes a green 38% of the time at
3p, 54% at 5p and 68% at 7p; other Halikarnassos styles take a green 1–14% of
the time. At 3p, where few greens get discarded, the pick is mostly a blue (51%
of all pile builds: Baths, Statue, Theater, Aqueduct, Temple). At 5–7p the top
cards are Scriptorium and Workshop, the greens a scientist needs and the other
seats discarded. The pile offers a median of 6 (3p), 8 (5p) or 10 (7p) buildable
cards.

### Economy

*Source: `rep_parts.py` (Economy), `rep_endcoins.py`.*

- **Coins rise as the game goes on.** At 5p scientists hold 4.6 / 7.3 / 11.4
  coins at the end of each age; merchant soldiers 5.1 / 7.4 / 21.9. At 3p every
  style holds fewer coins at the end of every age.
- **Buying from neighbours** grows from 0.2–0.4 coins per neighbour in Age I to
  1.6–2.0 in Age II and 3.1–3.6 in Age III (per seat, 3–7p). y5 pays both sides
  about equally; it does not prefer the cheaper neighbour much.
- **Trading posts** are built by the end of Age I in 48% of seats at 3p, 21–33%
  at 4–7p.
- **Coins after Age II**: seats with 10+ coins (17 / 29 / 31 / 34 / 35% of seats
  at 3–7p) win 33 / 29 / 24 / 21 / 17% (even 33 / 25 / 20 / 17 / 14%). That is
  no edge at 3p and a clear one at 5–7p: money matters more at big tables
  because there is more to buy.
- **Coins left at the end are not waste.** Winners finish with the most: 12.6
  coins at 3p (last place 10.4), 18.2 at 5p and 19.4 at 7p (4th and below 13.2
  and 14.7). At 5p and 7p, 64 / 66% (5p / 7p) of seats end with 12+ coins and
  win 23 / 17% (5p / 7p) (even 20 / 14%); the 4 / 4% (5p / 7p) who end with 0–2
  win 13 / 5% (5p / 7p). Every 3 coins is a point, and a full purse in Age III
  means you bought what you needed. Don't spend coins just to empty them.

### Neighbours and the table

*Source: `rep_pairs.py` (on `collect.py` data), `rep_parts.py` (Neighbours),
`rep_denial.py`, `rep_direction.py`, `rep_endcoins.py`.*

**Two neighbours with a double, side by side** (1,500 deals per count from
`collect.py`, `rep_pairs.py`; "outer seats" are the other neighbours of the
pair):

|  | 3p (even 33%) | 4p (even 25%) | 5p (even 20%) | 6p (even 17%) | 7p (even 14%) |
|---|---|---|---|---|---|
| both of the pair go military | 62% | 51% | 47% | 44% | 44% |
| the pair, when both fight: wins | 29% | 15% | 10% | 10% | 9% |
| … their points (military points) | 56.2 (+10.9) | 52.8 (+9.5) | 52.7 (+9.1) | 54.3 (+9.5) | 54.3 (+9.5) |
| outer seats that are scientists | 98% | 60% | 51% | 54% | 53% |
| those outer scientists: wins | 43% | **50%** | 28% | 19% | 16% |
| all scientists, for comparison | 39% | 35% | 26% | 18% | 16% |
| a military + science pair: wins | 42% | 31% | 26% | 21% | 18% |

So yes: even when the neighbour is also fighting, y5 fights. The pair reaches
5.8–7.0 shields each by Age III, 2.3–3.1 apart. Each still scores 9–11 military
points, mostly against its *other* neighbour, but the shields cost the picks
that would have scored elsewhere, and both lose (wins 29 / 15 / 10 / 10 / 9%,
below the even share; 53–56 points). The scientist next to them wins more than
scientists overall at 3–5p, by far the most at 4p; at 6–7p, no more than any
scientist. The better human play for the second double holder is to split: take
science or guilds and let the neighbour arm alone (a split pair wins 42 / 31 /
26 / 21 / 18%, 56.3–57.6 points).

**Scientists per table** (style counts; each cell is the share of tables, then
how often those scientists win):

| scientists at the table | 3p (even 33%) | 4p (even 25%) | 5p (even 20%) | 6p (even 17%) | 7p (even 14%) |
|---|---|---|---|---|---|
| 1 | 88%, wins 46% | 62%, **wins 57%** | 43%, **wins 46%** | 21%, **wins 45%** | 7%, **wins 44%** |
| 2 | 10%, wins 9% | 38%, wins 18% | 55%, wins 18% | 69%, wins 16% | 63%, wins 20% |
| 3 | — | — | 2%, wins 14% | 9%, wins 7% | 29%, wins 9% |

A lone scientist wins 46 / 57 / 46 / 45 / 44% of its games, more than twice the
even share from 4p up. With a second scientist each wins 9 / 18 / 18 / 16 / 20%:
around the even share at 5–7p, below it at 4p and far below at 3p. Count the
greens your neighbours take in Age I before committing.

**Which side the scientist sits on.** Hands go left in Ages I and III, so the
neighbour on your right passes to you in two ages of three, and you pass to the
one on your left. With exactly one scientist neighbour (`rep_direction.py`):

| you are (5p / 6p / 7p wins, even 20 / 17 / 14%; mean points) | scientist on your right (passes to you) | scientist on your left (you pass to it) |
|---|---|---|
| a scientist too | 31 / 23 / 20%, 57.4 | 26 / 17 / 15%, 56.5 |
| anything else | 17 / 18 / 16%, 56.4 | 18 / 13 / 11%, 55.3 |

A scientist does better with the other scientist on its right, at each of 5–7p.
For everyone else the scientist on the right is worth 5–6 percentage points of
wins at 6–7p, and nothing at 5p. Two scientists side by side are not a problem
at 5–7p: both win at least about the even share (15–31%, against 24 / 17 / 15%
at 5p / 6p / 7p for scientists with no scientist neighbour). The downstream one
does better, but not through science: its science points are about the same (5p
/ 6p / 7p: 29.4 / 30.9 / 31.7 against 30.9 / 30.9 / 32.2). At 3p the pair is a
disaster (wins 9% and 10%, even 33%) and at 4p it is below even (28% and 26%,
against 39% alone; even 25%).

The same split over every seat and every neighbour style (`rep_direction.py`,
your wins by the style of the neighbour on each side):

| neighbour's style (5p / 6p / 7p, even 20 / 17 / 14%) | on your right | on your left |
|---|---|---|
| Scientist | 28 / 26 / 22% | 28 / 22 / 18% |
| Guild builder | 18 / 13 / 13% | 18 / 16 / 13% |
| Civic soldier | 18 / 14 / 11% | 16 / 14 / 13% |
| Merchant soldier | 10 / 8 / 7% | 14 / 13 / 10% |

Only two neighbours care which side they are on: a scientist helps most when it
passes to you, and a merchant soldier hurts most when it passes to you. Seats
with exactly one merchant soldier neighbour score 53.4 points with it on the
right against 54.3 on the left. Their own Age I browns and greys, coins after
Age II and purchases barely differ by side (within 0.1 cards and 0.7 coins), so
the cost is not an obvious shortage. You can't choose your seat, but you can
read it: with a merchant soldier on your right, expect a below-average game
whatever you play.

**Denial.** Non-scientists almost never build a green to stop the next player:
1–4% of the time when the receiver is a scientist, no more than the 2–10% when
it isn't. Instead they bury greens under stages and discards:

| hand holds a green; y5 buries a card | Age I | Age II | Age III |
|---|---|---|---|
| buries the green, receiver is a scientist | 67–95% | 82–91% | 59–89% |
| buries the green, receiver is not | 54–81% | 38–61% | 45–60% |

(3–7p, 356–2,896 decisions per cell. Hands go left in Ages I and III and right
in Age II, checked from the logged hands.) For reds in Age III there is no such
effect (receiver soldier 28 / 49 / 55 / 55 / 52% at 3–7p, against 21 / 53 / 58 /
56 / 49%). The receiver's lane is its *final* lane, so part of the green effect
may run backwards: a scientist downstream is one that received greens. The Age
II gap (44–47 percentage points at 4–7p) is too large for that alone.

**Who sits next to you.** Your neighbours' boards change your result more than
most choices do, and not because their boards are strong. At 5p and 7p
(`rep_endcoins.py`):

| neighbour's board | your wins, 5p (even 20%) | 7p (even 14%) | your military points (5p / 7p) | its shields |
|---|---|---|---|---|
| Ephesos | 26% | 20% | +7.7 / +7.8 | 3.0–3.1 |
| Halikarnassos | 26% | 19% | +7.7 / +8.2 | 2.4–2.8 |
| Alexandria | 25% | 16% | +7.0 / +7.0 | 4.1 |
| Babylon | 21% | 16% | +6.6 / +6.6 | 3.8 |
| Gizah | 16% | 11% | +5.0 / +4.6 | 5.2–5.4 |
| Olympia | 13% | 10% | +3.8 / +3.8 | 5.5–5.7 |
| Rhodos | 13% | 9% | +1.4 / +1.7 | 6.4–6.6 |

Rhodos and Olympia are themselves below-average boards (they win 12–19% at
5–7p), yet their neighbours do worst of all. Halikarnassos and Ephesos
neighbours do best. It is the wars: Rhodos' shields cost each neighbour about 6
military points against a Halikarnassos neighbour. Next to Rhodos or Olympia,
expect to lose that war and count on points elsewhere; next to Halikarnassos or
Ephesos, expect to win it. (At 3p every board neighbours both others, so the
effect vanishes: wins 31–35% by neighbour, even 33%.)

### What it takes to win

*Source: `rep_extra.py`, `rep_ties.py`.*

|  | 3p (even 33%) | 4p (even 25%) | 5p (even 20%) | 6p (even 17%) | 7p (even 14%) |
|---|---|---|---|---|---|
| winner's score, median (p10–p90) | 61 (55–68) | 63 (57–72) | 65 (59–73) | 66 (60–74) | 67 (61–74) |
| margin over 2nd, median | 5 | 5 | 5 | 4 | 4 |
| tables decided by ≤2 points | 29% | 27% | 29% | 33% | 33% |
| wins with 55–59 points | 30% | 22% | 10% | 4% | 2% |
| wins with 60–64 points | 62% | 52% | 41% | 27% | 22% |
| wins with 65–69 points | 87% | 78% | 78% | 65% | 58% |
| wins with 70–74 points | 98% | 95% | 95% | 91% | 84% |

A useful target: **60 at 3p, 65 at 4–5p, 70 at 6–7p** wins most games against
y5-strength players. The median score is 55–56, so a winner beats the median by
5–11 points. 27–33% of tables are decided by two points or less, so the last
coin and the last stage matter. The top score is tied in 6–8% of tables, and
coins break the tie: the richer of the tied players won 175 of 187, 106 of 110,
89 of 92, 78 of 80, 78 of 82 ties at 3–7p. Another reason not to spend coins for
nothing.

### Am I on track?

*Source: `rep_track.py`.*

What a seat holds after Age I and Age II, for the seats that went on to win
against the rest of the same style (5p, with the difference at 3p, 5p and 7p):

| Style | after | winners (5p) | rest (5p) | winners − rest, 3p / 5p / 7p |
|---|---|---|---|---|
| Scientist | Age I | 2.2 greens | 1.7 | +0.4 / +0.4 / +0.4 |
| Scientist | Age II | 4.9 greens | 3.9 | +0.9 / +1.0 / +1.0 |
| Guild builder | Age II | 8.9 coins, 3.1 shields | 7.8, 2.9 | +0.3 / +1.0 / +1.2 |
| Civic soldier | Age II | 8.6 coins, 3.1 shields | 6.9, 3.3 | +0.4 / +1.7 / +1.7 |
| Merchant soldier | Age II | 9.0 coins, 3.9 shields | 7.2, 4.2 | +0.3 / +1.9 / +2.1 |

Card counts, browns and greys, stages and shields barely separate winners from
the rest at any count (within ±0.5). Two checks are enough:

- **Scientist: five greens after Age II.** Winners hold 4.9 / 4.9 / 5.0 (3p / 5p
  / 7p), the rest 4.0 / 3.9 / 4.0 (3p / 5p / 7p). Four is about the average, and
  it isn't enough.
- **Everyone else: about 9 coins after Age II at 5–7p.** Winning soldiers do
  *not* have more shields than losing ones (civic soldiers 3.1 against 3.3 at
  5p). They have more money for Age III, when purchases cost 3+ coins a side.
  Part of this is effect, not cause: a seat that needed to buy less is one whose
  own resources fit its hands. At 3p money separates the seats much less
  (0.3–0.4 coins).

### Trade balance: paying neighbours is fine

*Source: `rep_trade.py`.*

Over a game a seat pays its neighbours 9–13 coins and receives about as much
back. Winners are the net *buyers*, not the sellers (net = coins received from
neighbours − coins paid to them; wins with the even share in the header, then
average points):

| net trade per game | 3p (even 33%) | 4p (even 25%) | 5p (even 20%) | 6p (even 17%) | 7p (even 14%) |
|---|---|---|---|---|---|
| ≤ −6 (big buyer) | **39%, 57.5** | **37%, 58.1** | **28%, 58.0** | **23%, 58.4** | **20%, 58.2** |
| −5 … −1 | 37%, 56.8 | 30%, 56.4 | 23%, 56.2 | 22%, 57.4 | 16%, 56.9 |
| 0 | 37%, 56.8 | 29%, 55.8 | 26%, 56.5 | 17%, 57.0 | 18%, 57.0 |
| +1 … +5 | 32%, 55.8 | 21%, 54.1 | 17%, 54.5 | 14%, 55.7 | 11%, 55.2 |
| ≥ +6 (big seller) | 23%, 54.7 | 10%, 52.2 | 10%, 52.5 | 8%, 53.6 | 8%, 53.8 |

By style at 4–7p, scientists run a deficit of 2.9–3.5 coins, guild builders
break even, and both soldier styles earn 1.7–3.2. Most of the gap is the lane:
scientists buy, soldiers sell. The number of resource cards itself barely
matters: seats that end with 2–3 browns and greys win 36 / 27 / 21 / 18 / 14%,
with 4–5 31 / 24 / 19 / 16 / 15%, both close to the even share. The 5–10% who
end with 6+ win 24 / 20 / 20 / 12 / 12%. So the lesson is the negative one:
income from neighbours is not a reason to take a resource, and paying 2–4 coins
of trade for a better pick is normal for a winner.

### Chains, purchases and discards

*Source: `rep_extra.py`.*

- **Chains.** 21–27% of Age II builds and 23–30% of Age III builds are free
  chains. The most chained cards are Academy, Aqueduct, Courthouse, Dispensary,
  Library, Lighthouse, Lodge, Pantheon, Study, University. Seats with 5+ chains
  win 46 / 50 / 40 / 30 / 26%, about twice the even share at 4–7p. Most of them
  are scientists, whose greens chain into each other. For anyone else chaining
  is not a goal in itself: 2–4 chains win 29 / 22 / 16 / 12 / 10%, below the
  even share.
- **Paying neighbours.** y5 almost never buys resources in Age I (96–97% of paid
  builds cost the neighbours nothing). In Age II, 70–78% still cost nothing, and
  most of the rest cost 1–2 coins. In Age III the purchases come: 35–44% free,
  26–30% for 2 coins, 9–13% for 4 coins, 2–4% for 6+. Stages are bought more
  readily: in Age III, 16–24% of stages cost 4+ coins to neighbours. **Rule: be
  self-sufficient through Age II; spend the coins you saved in Age III.**
- **Discards.** y5 discards 2–4% of picks in Ages I–II and 5–7% in Age III. It
  discards mostly when it is poor: with 0–2 coins, 3–4% in Age I, 7–9% in Age II
  and 11–15% in Age III; with 6+ coins, 0–1% in Ages I–II. Having no card it can
  build is rare (under 2% of picks), but then y5 discards 45–87% of the time in
  Ages II–III rather than building a stage.

### Wheeling: which cards come back (3–5 players)

*Source: `rep_wheel.py`.*

A hand of 7 comes back to you after one lap when fewer than 6 play: at 3p picks
1–3 return as picks 4–6, at 4p picks 1–2 return as 5–6, and at 5p pick 1 returns
as pick 6. Each other seat takes one card from it on the way, so on average 60%
(3p), 45% (4p) or 33% (5p) of the cards you pass are still there. Which ones
depends heavily on the card (y5 tables; bold is 80% or more):

| passed card survives a lap | 3p: Age I / II / III | 4p | 5p |
|---|---|---|---|
| brown | 56% / 72% / — | 44% / 62% / — | 37% / 47% / — |
| grey | 65% / **90%** / — | 37% / 74% / — | 23% / 65% / — |
| blue | 74% / 62% / 31% | 56% / 39% / 18% | 29% / 24% / 10% |
| green | 55% / 32% / 65% | 46% / 25% / 53% | 40% / 13% / 44% |
| red | 34% / 34% / **81%** | 26% / 24% / 67% | 17% / 13% / 59% |
| yellow | 73% / 42% / 45% | 60% / 32% / 42% | 46% / 19% / 25% |
| purple | — / — / 64% | — / — / 40% | — / — / 20% |

Cards that almost never come back: the doubles (Timber Yard, Clay Pit,
Excavation, Forest Cave: 0–1%), Pantheon (1–10%), Caravansery (5%), Palace,
Senate and Stables (2–20%). Cards that usually do: Glassworks and Press (58–84%,
both copies pooled), Marketplace (71–77%), Fortifications and Siege Workshop
(64–83%), and the Trading Posts (54–75%).

So with two cards you want, take the one on the first list and expect the other
back. Age II greys wheel 65–90% of the time, Age III reds 59–81% (the military
race is mostly settled by then), and Age III blues rarely (10–31%). Of what y5
builds on a returning pick, 84–94% is a card it could already afford the first
time it held that hand, so it does defer. We can't tell from the logs how often
that was planned.

### Card priorities

*Source: `rep_cards.py`.*

Bradley-Terry strengths fitted on y5's choices among the cards it could afford,
at 5 players (each count's list is in its section; they differ mainly in the 3p
and 7p-only cards):

| Age | Science seats | Military seats |
|---|---|---|
| I | Workshop > Scriptorium > Apothecary > Glassworks > Press > Tavern > Loom > Altar | Barracks > Guard Tower > Stockade > Lumber Yard > Baths > Altar > Timber Yard > Excavation |
| II | Dispensary > Laboratory > Library > School > Courthouse > Vineyard > Bazar > Foundry | Aqueduct > Walls > Stables > Caravansery > Training Ground > Statue > Archery Range > Vineyard |
| III | Observatory > Lodge > Academy > Study > Scientists Guild > University > Pantheon > Senate | Ludus > Arena > Lighthouse > Senate > Gardens > Builders Guild > Magistrates Guild > Town Hall |

The strength is relative to *what else was affordable*, so a high-strength card
with a low take rate (Aqueduct 35–50%, Walls 22–30% of the times it is
affordable, at most about half) is one y5 takes only when the hand offers
nothing better. The doubles have middling strength but the highest take rates
(Timber Yard 73–82%, 86–94% for soldiers; Tree Farm matches it at 6–7p), because
they are cheap and nearly always affordable.

**First picks.** Age I: a double 47–54% of the time, then Press or Lumber Yard
at 3p and Press or Glassworks at 7p. Age II: Caravansery 15–25%, then Stables.
Age III: the three most common first picks are always among Arena, Ludus,
Palace, Pantheon, Senate (Ludus only exists from 5p), with Ludus first at 7p.

### Which guild

*Source: `rep_guilds.py`, `rep_value.py`.*

A guild's value when you take it is mostly already on the table: the neighbours'
cards it counts. Below is how often y5 builds a guild it can afford in Age III,
by the points it would score *at that moment* (5p, all seats; 3p and 7p in
brackets). Value is counted from the cards built so far, so it only grows:

| guild (counts) | worth 3–4 now | 5–6 | 7–8 | 9+ |
|---|---|---|---|---|
| Philosophers (neighbours' greens) | 15% (16, 20) | **63%** (58, 74) | **94%** (87, 96) | **100%** (94, 99) |
| Traders (neighbours' yellows) | 19% (10, 22) | 56% (44, 64) | **90%** (76, 93) | — |
| Spies (neighbours' reds) | 17% (13, 21) | 55% (31, 57) | **79%** (—, 83) | — |
| Magistrates (neighbours' blues) | 15% (10, 20) | 48% (38, 58) | **78%** (68, 91) | **93%** (75, 98) |
| Craftsmens (2 × neighbours' greys) | 14% (14, 18) | 46% (35, 50) | **86%** (59, 90) | **93%** (—, 98) |
| Builders (stages, yours and neighbours') | 19% (9, 17) | 43% (35, 48) | **66%** (61, 74) | **90%** (—, —) |
| Shipowners (your browns, greys, purples) | 11% (9, 14) | 36% (29, 49) | **80%** (60, 89) | — |
| Workers (neighbours' browns) | 11% (12, 14) | 26% (19, 25) | 51% (28, 51) | **80%** (—, 82) |

**Rule: take a guild when it is already worth 6 or more, and 7 or more for
Workers or Builders.** At equal points y5 prefers Philosophers and discounts
Workers (see the growth figures below). At 3p, y5 takes guilds less often at
most values. (— means under 40 cases. Scientists Guild and Decorators Guild are
not in the table: their value depends on your own plan, not the table.)

What a guild ends up scoring when y5 builds it, counted from the final tableaux
(`rep_value.py`; mean points, 3p / 5p / 7p, with 5p's 10th–90th percentile):

| card | 3p | 5p | 7p | 5p range |
|---|---|---|---|---|
| Philosophers | 8.2 | **9.1** | **9.1** | 6–12 |
| Scientists (the last wildcard's gain) | **8.9** | 8.6 | 8.6 | 5–12 |
| Builders | 7.5 | 7.9 | 7.7 | 6–9 |
| Magistrates | 6.9 | 7.2 | 8.1 | 5–9 |
| Traders | 6.0 | 6.6 | 7.2 | 5–9 |
| Shipowners | 6.3 | 6.9 | 6.4 | 5–9 |
| Craftsmens | 5.3 | 6.6 | 6.5 | 4–8 |
| Workers | 5.3 | 6.6 | 5.8 | 4–9 |
| Spies | 5.1 | 5.8 | 5.7 | 4–7 |
| *Age III yellows, points only:* Lighthouse | 4.1 | 4.4 | 4.4 | 3–6 |
| Chamber of Commerce | — | 4.2 | 4.1 | 2–6 |
| Haven | 3.9 | 3.7 | 3.3 | 2–5 |
| Ludus | — | 3.5 | 3.5 | 2–5 |
| Arena | 2.8 | 2.8 | 2.8 | 2–3 |

After it is built a guild gains 0.9–1.2 points on average, and the guilds
differ: Philosophers gains 2.1–2.4 (greens keep coming in Age III), Magistrates,
Traders, Builders and Shipowners 0.8–1.8 (Shipowners counting itself), Spies
0.7–1.0, and Workers and Craftsmens almost nothing, because Age III has no
browns or greys. That is the likely reason y5 prefers Philosophers at equal
value and discounts Workers. The Age III yellows also pay coins when built
(Arena and Ludus 3 per stage or red, the others 1–2 per counted card), worth
roughly another point or two, so they end at 4–6 points all told: below an Age
III blue. Spies is the weakest guild at every count, which fits y5 taking it
only when the reds are already there. Decorators scores 7 points if your wonder
is complete and nothing otherwise; every y5 seat that built it had finished its
wonder (100%), so it is a last pick after the final stage.

### Adapting: Night sides and weaker tables

*Source: `rep_night.py`, `rep_fields.py` (on `collect.py` data), `arena_one.py`,
`rep_mixed.py`, `rep_mixed2.py`.*

Everything above is Day sides against y5 itself. Two changes move the plan.

**Night sides** (1,500 self-play deals per count, every board on Night) make
science stronger and two boards much weaker:

|  | 3p (even 33%) | 4p (even 25%) | 5p (even 20%) | 6p (even 17%) | 7p (even 14%) |
|---|---|---|---|---|---|
| Scientist wins, Day → Night | 39% → **44%** | 35% → **38%** | 26% → **30%** | 18% → **21%** | 16% → **20%** |
| Guild builder wins, Day → Night | 37% → 33% | 25% → 22% | 22% → 19% | 20% → 18% | 18% → 16% |
| Halikarnassos Night wins (pts) | 44% (59.2) | **40%** (59.0) | **36%** (59.8) | **29%** (59.7) | **31%** (60.9) |
| Alexandria Night wins (pts) | 21% (53.9) | 16% (52.0) | 8% (50.7) | 6% (50.9) | 6% (51.4) |
| Olympia Night wins (pts) | 23% (54.7) | 11% (52.1) | 11% (52.9) | 10% (54.3) | 8% (54.4) |

y5 does not change *how often* it plays each style on Night (the shares move by
at most 2 points). The scientist scores 1.0–1.5 points more; the other styles
score about the same (−0.5 to +0.4) but win less, because the scientists beside
them now score more. On Night, lean harder on rule 1. Halikarnassos Night is the
best seat at 4–7p (Ephesos Night at 3p): take science and pull the best green
from the discard pile. Alexandria and Olympia Night are the weakest seats at
every count; Alexandria scores 2.9–4.3 points less than on Day, Olympia 0.7–1.8
less.

**Weaker tables.** When y5 sits at a table of our hand-written agents, it
changes styles sharply (2,000 deals per field, one y5 seat; style share and
wins):

| y5's style: share: wins (5p, even 20%) | self-play | vs `tuned` | vs `heuristic` | vs `greedy` |
|---|---|---|---|---|
| Scientist | **32%: 26%** | 6%: 75% | 17%: 94% | 11%: 100% |
| Guild builder | 28%: 22% | **54%: 84%** | **44%: 95%** | 26%: 100% |
| Civic soldier | 26%: 15% | 16%: 81% | 13%: 94% | 24%: 100% |
| Merchant soldier | 15%: 12% | 24%: 81% | 26%: 91% | **39%: 100%** |
| y5's wins, pts | 20%, 55.4 | 82%, 61.2 | 94%, 66.0 | 100%, 66.5 |
| opponents: scientists, greens per seat | 32%, 2.3 | 48%, 3.5 | 27%, 2.0 | 0%, 0.0 |

`tuned` plays science in 44–63% of its seats. y5 answers by *not* joining: it
builds guilds instead, and picks the guilds that score from its neighbours.
Magistrates (neighbours' blues) and Philosophers (neighbours' greens) rise from
11–14% of y5's games in self-play to 22–34%, and Decorators to 25–31%. Against
`greedy`, which plays almost no science and loses its wars (its seats take −2.5
to −0.7 military points), y5 turns merchant soldier and takes the undefended war
points. The 3p and 7p fields show the same pattern.

So rule 13: if both neighbours are going science, don't. Take the guilds that
score off them, and fight the side that cannot fight back.

**Where the points come from against weaker play** (`rep_fields.py`; y5's points
per game by source, 5p; "commerce" includes the guilds that count cards):

| field | military | coins | wonder | blue | science | commerce + guilds | total | field's mean | y5's margin over the best other seat |
|---|---|---|---|---|---|---|---|---|---|
| y5 (self-play) | 5.6 | 4.9 | 8.3 | 13.7 | 11.1 | 11.8 | 55.4 | 55.4 | −8.8 |
| `champion` (an older net) | **5.1** | **4.6** | 8.1 | 13.6 | **13.2** | **11.3** | 55.8 | 54.0 | −7.1 |
| `tuned` | 9.3 | 9.8 | 10.0 | 11.8 | **2.4** | **17.9** | 61.2 | 45.4 | +7.3 |
| `heuristic` | 12.8 | 12.8 | 9.0 | 9.6 | 6.7 | 15.0 | 66.0 | 41.7 | +15.2 |
| `greedy` | **17.6** | **14.4** | 6.9 | 10.8 | 4.3 | 12.4 | 66.5 | 26.3 | +34.3 |

3p and 7p show the same shape. Against a strong table the points are spread
evenly and the best other seat is usually ahead of any given seat. Against
weaker tables y5 takes what that particular field gives away: the wars and the
coins against `greedy` (which never fights), commerce and guilds against `tuned`
(which crowds into science). It plays a different game against each, so there is
no single "weak table" plan.

**Which rules still matter.** The first rule bot (before rules 7 and 10 were
added; see "Testing the playbook" below), with one rule changed at a time,
against each field (5p, 1,000 deals each, points and wins; the mixed field seats
`tuned`, `heuristic`, `greedy` and `champion` together):

| bot: points, wins (5p, even 20%) | y5 | `champion` | `tuned` | `heuristic` | `greedy` | mixed |
|---|---|---|---|---|---|---|
| full playbook + guild rule | 46.0, 6% | 46.6, 8% | 51.9, 38% | 55.5, 62% | 51.4, 97% | 50.8, 18% |
| playbook without the guild rule | 45.6, 5% | — | 50.9, 34% | 54.7, 59% | 50.7, 97% | — |
| no stage values | 44.5, 4% | — | 45.3, 17% | 50.5, 45% | 50.3, 97% | — |
| no lane choice | 42.0, 2% | — | 49.2, 29% | 51.8, 53% | 52.6, 99% | — |
| never play science | **44.3, 3%** | **44.0, 4%** | **53.6, 49%** | **55.9, 67%** | **53.0, 99%** | 50.5, 20% |
| science only if no neighbour has 2+ greens | 45.2, 5% | 45.9, 7% | 51.6, 38% | 55.5, 62% | 51.4, 97% | 50.5, 18% |

(The "without the guild rule" row against y5 is the 1,000-deal run; the no-stage
and no-lane rows against y5 are 400-deal runs, so compare them with that run's
base, 46.0. The no-stage and no-lane bots are built on the playbook without the
guild rule, the last two rows on the full playbook.)

- **Stages and the lane choice hold wherever the opponents compete.** Dropping
  stage values costs 4.2–5.6 points against `tuned` and `heuristic`, and
  dropping the lane 1.7–2.9. Against `greedy`, which barely competes, neither
  helps: the one-list bot even scores 1.9 points more.
- **Science flips sign with the field.** Never playing science costs 1.7–2.6
  points against y5 and `champion`, and gains 0.4–1.7 points against `tuned`,
  `heuristic` and `greedy`. Against the mixed field it is a wash (−0.3 points,
  +2 percentage points of wins). Against `tuned`, which plays science in about
  half its seats, the greens are contested. Why science also pays less against
  `heuristic` and `greedy` this data doesn't show; one candidate is that the
  soldier lane simply scores more there, since those fields defend poorly (y5
  takes 12.4–17.7 military points against them).
- A simple "read the neighbours" version (skip science when a neighbour has 2+
  greens and you have fewer than 3) changed points by −0.8 to +0.0 and its wins
  by less than two standard errors everywhere: it gains nothing. What y5 reads
  is more than a green count.
- "Take a red in Age II–III when a neighbour has no shields" added 0.1–0.5
  points against `tuned`, `greedy` and the mixed field and nothing against y5,
  where it hardly ever fires. Small, but the right sign.

**Mixed tables: y5 reads its two neighbours.** Human tables mix players of
different strength and habit, so `collect_mixed.py` seats y5 at tables drawn
from `tuned`, `heuristic`, `greedy`, `champion` and y5 (3,000 deals per count)
and splits y5's games by who sits next to it (`rep_mixed.py`; "strong" = y5 or
`champion`):

| y5's neighbours | 3p: wins (even 33%), pts | 7p: wins (even 14%), pts | y5 science share (3p / 7p) | y5 military points (3p / 7p) |
|---|---|---|---|---|
| strong + strong | 34%, 56.5 | 14%, 56.7 | 37% / 41% | +6.2 / +3.4 |
| strong + `tuned` | 50%, 57.6 | 26%, 59.3 | 29% / 33% | +8.3 / +7.4 |
| `greedy` + strong | 55%, 62.4 | 50%, 62.6 | 38% / 22% | +11.7 / +11.0 |
| `tuned` + `tuned` | — | 21%, 58.3 | — / 19% | — / +9.2 |
| `heuristic` + `tuned` | 92%, 66.6 | — | 15% / — | +13.9 / — |
| `greedy` + `tuned` | 96%, 66.8 | 39%, 61.9 | 12% / 26% | +14.1 / +12.1 |
| `greedy` + `greedy` | — | 63%, 66.5 | — / 21% | — / +16.9 |

(— means that pair doesn't occur in the fixed rotation.) A 5p rerun with every
seat drawn at random covers all pairs (3,000 deals; y5's wins and points,
science share and military points):

| y5's neighbours at 5p | wins (even 20%), pts | science | military |
|---|---|---|---|
| strong + strong | 22%, 56.2 | **35%** | **+5.3** |
| strong + `tuned` | 30%, 57.1 | 25% | +7.1 |
| `heuristic` + strong | 43%, 60.1 | 31% | +8.3 |
| `greedy` + strong | 43%, 60.3 | 31% | +10.4 |
| `tuned` + `tuned` | 54%, 59.4 | **14%** | +9.1 |
| `heuristic` + `tuned` | 60%, 62.4 | 22% | +9.5 |
| `greedy` + `tuned` | 64%, 62.9 | 18% | +12.2 |
| `heuristic` + `heuristic` | 66%, 64.3 | 24% | +12.1 |
| `greedy` + `greedy` | 66%, 66.5 | 24% | **+17.0** |
| `greedy` + `heuristic` | 68%, 65.4 | 19% | +14.5 |

Three things move with the neighbours:

- **Science goes with strong neighbours.** The pair beside which y5 plays the
  most science always includes a strong player: two strong at 7p and in the
  random 5p rerun (41% and 35% of games), a strong player and `heuristic` at 3p
  and 5p (42% and 30%). Between two `tuned` it plays the least (19% at 7p, 14%
  at 5p), and `tuned` ends with 4+ greens in 61–75% of its seats. A neighbour
  who collects greens pushes y5 out of science, whatever their strength.
- **War points go with weak neighbours.** y5's military rises from +5.3 (two
  strong neighbours, 5p) to +17.0 (two `greedy`). Every weak neighbour is a war
  you win without trying.
- **`tuned` neighbours are the hardest weak ones**: y5 wins 54% next to two of
  them at 5p (21% at 7p), against 66% and 63% next to two `greedy`. A competent
  opponent who plays one lane hard costs you more than its strength suggests.

Across all mixed tables y5's guild builders do best (40–74% wins, 61.7–63.9
points), its scientists 36–52% and merchant soldiers 26–67%.

So against human tables, which are mixed: keep the stage and guild rules, choose
the lane from the board and what your two neighbours actually do, and don't
assume a weaker table rewards the same lane as a strong one.

**Fully mixed tables: thirty kinds of opponent.** The tables above draw from
five agents, and at 3p and 7p in a fixed seat order. Real tables vary more.
`collect_mixed2.py` seats y5 once per table and fills every other seat
independently from 30 agents:

- y5 itself and five older networks (`champion`, `rollout`, `ppo-v1`, `r1-a`,
  `s1b-td`);
- the hand-written agents `tuned`, `heuristic`, `greedy` and `random`;
- ten style bots from `playbook_bot.py`, each the rule bot with one bias. Five
  push a lane (science, military, civic, merchant, guild) and one pushes wonder
  stages. Four have habits outside the lanes: the *banker* hoards coins, the
  *buyer* never builds its own resources and buys them, the *chainer* chases
  chains, and the *denier* takes the colour its receiver collects;
- a *poor* version of each style bot, which plays a random legal move 35% of the
  time.

(4,000 tables at 3p and 7p, 5,000 at 5p; `rep_mixed2.py`.) How the field scores:

| agent: points per seat | 3p | 5p | 7p |
|---|---|---|---|
| y5 (the other copies) | 59.3 | 60.0 | 61.0 |
| `champion` | 58.3 | 57.9 | 59.3 |
| the other four networks | 49.3–53.4 | 52.1–53.8 | 53.7–56.5 |
| science bot | 49.6 | 49.4 | 48.9 |
| `tuned` | 47.7 | 46.8 | 48.2 |
| the other eight full-strength style bots | 41.7–47.2 | 40.4–46.2 | 40.0–46.2 |
| `heuristic` | 43.1 | 41.0 | 41.3 |
| military bot | 40.8 | 37.2 | 39.6 |
| poor style bots | 34.1–37.9 | 32.9–37.3 | 33.0–37.3 |
| `greedy` | 33.7 | 33.4 | 32.4 |
| `random` | 21.9 | 23.0 | 23.0 |

Of the one-lane bots, science scores the most and military the least, at every
count. Denying the receiver's colour, chasing chains and hoarding coins do no
better than a plain wonder bias.

In this field y5 wins 85 / 70 / 58% (3p / 5p / 7p) and scores 61.0–61.8 points
per game. It keeps all four styles, and guild builder is its best one by win
rate at every count (share: wins, points):

| y5's style: share: wins, pts | 3p (even 33%) | 5p (even 20%) | 7p (even 14%) |
|---|---|---|---|
| Scientist | 32%: 80%, 63.1 | 25%: 65%, 62.2 | 27%: 56%, 62.4 |
| Guild builder | 29%: **90%**, 62.7 | 36%: **76%**, 61.9 | 32%: **68%**, 63.4 |
| Civic soldier | 30%: 88%, 60.7 | 27%: 70%, 59.7 | 28%: 55%, 60.0 |
| Merchant soldier | 9%: 84%, 58.4 | 13%: 65%, 58.4 | 12%: 46%, 57.5 |

Who sits next to y5 matters more than how strong the table is overall (y5's wins
and points with that agent on at least one side):

| neighbour: y5's wins, pts | 3p (even 33%) | 5p (even 20%) | 7p (even 14%) | what changes for y5 |
|---|---|---|---|---|
| another y5 | 48%, 59.4 | 43%, 59.1 | 34%, 59.2 | the strongest opponent |
| `champion` | 50%, 58.7 | 44%, 59.0 | 44%, 59.9 |  |
| military bot | 91%, 61.1 | 69%, 58.6 | 49%, 58.0 | military +2.5 / +3.3 / +2.8 |
| `tuned` | 85%, 61.7 | 67%, 60.1 | 60%, 61.2 |  |
| science bot | 86%, 65.1 | 76%, 64.8 | 62%, 64.5 | science 11% / 14% / 13% |
| `random` | 90%, 64.7 | 74%, 62.6 | 69%, 63.6 |  |
| any neighbour (y5's average) | 85%, 61.8 | 70%, 61.0 | 58%, 61.4 |  |

- **Strong neighbours cost the most.** Next to another copy of y5 it wins only
  48 / 43 / 34% (3p / 5p / 7p), 39–44% below its average, and scores 1.8–2.5
  points less.
- **A dedicated soldier next to you costs as many points as a strong player.**
  With the military bot beside it, its war points fall to +2.5 to +3.3, from
  +5.9 to +13.9 next to every other agent except the poor military bot. At 5p
  and 7p y5 then scores 58.0–58.6 points, less than next to another y5. The bot
  itself scores only 37.2–40.8, so y5 still beats it, but the war is gone.
- **A neighbour who hoards greens is a gift if you leave science to them.** Next
  to the science bot it scores 64.5–65.1, its best result against any
  full-strength agent (only the poor science bot, which also hoards greens,
  matches it), and plays science itself in only 11–14% of those games (25–32%
  overall). Between two scientists y5 plays science in 2–10% of games and scores
  63.9–66.1, its best pair of neighbour styles at every count. y5 does not fight
  its neighbours for greens.
- **The weakest neighbour is not the best one.** `random` beside y5 is worth
  fewer points to it than the science bot at every count.
- **Which side matters little.** Splitting by the neighbour's style on each side
  moves y5 by at most 1.2 points. Three styles show the same sign at every
  count: a scientist on your right (who passes to you in Ages I and III) is
  worth 0.2–0.9 points more than one on your left, and a merchant soldier there
  0.2–0.5 more, while a civic soldier is worth 0.4–0.5 more on your left.

**Styles at the fully mixed tables, by clustering.** The styles above are y5's
own four. To compare every agent on one scale, `rep_mixclust.py` clusters every
seat's final tableau (cards per colour plus stages) at these tables into 6
groups, named by what they hold most of. Over all three counts:

| cluster | share of seats | wins | even share | points | y5 in it: wins, points |
|---|---|---|---|---|---|
| purple+brown | 15% | 34% | 21% | 50.6 | 75%, 62.9 |
| green+grey | 17% | 26% | 21% | 49.9 | 66%, 62.9 |
| red+brown | 22% | 30% | 20% | 49.8 | 68%, 60.1 |
| blue | 16% | 12% | 20% | 44.0 | 68%, 61.0 |
| yellow+stages | 15% | 7% | 19% | 40.8 | 60%, 58.4 |
| balanced | 15% | 7% | 19% | 38.8 | 52%, 57.5 |

The strong agents don't have one style: y5, `champion`, `rollout` and `ppo-v1`
put at most 36% of their games in any one cluster (the older `r1-a` and
`s1b-td`: 43–55%). Each one-lane bot lands in its own cluster in 72–97% of its
games; the habit bots (wonder, banker, buyer, chainer, denier) spread out like
the strong agents (26–48%), because a habit is not a lane. And the agent matters
more than the cluster: y5 wins 52–75% in every cluster, more than the best
cluster's average. purple+brown (guilds on a resource base) is y5's best cluster
by wins; balanced, a little of everything, is its worst.

**When y5 changes style.** Three things decide which cluster y5 ends in. First,
the board. Predicting y5's cluster from its board alone is right 46% of the
time, against 34% from always guessing the most common cluster. The player count
adds nothing (34%):

| board | purple+brown | green+grey | red+brown | blue | yellow+stages | balanced |
|---|---|---|---|---|---|---|
| Alexandria | **37%** | 19% | 27% | 9% | 3% | 5% |
| Babylon | 14% | **45%** | 24% | 6% | 4% | 7% |
| Ephesos | 21% | **38%** | 24% | 6% | 3% | 8% |
| Gizah | 24% | 3% | **50%** | 14% | 6% | 3% |
| Halikarnassos | 17% | **49%** | 17% | 7% | 3% | 7% |
| Olympia | 28% | 2% | **56%** | 7% | 5% | 1% |
| Rhodos | 23% | 4% | **45%** | 15% | 9% | 5% |

Babylon, Ephesos and Halikarnassos (the science boards of rule 1) end in
green+grey most often. Gizah, Olympia and Rhodos almost never do (2–4%), and
fight instead. Alexandria leans to purple+brown. Second, the neighbours. y5 is
less likely to end in a cluster a neighbour ends in, in every cluster but
balanced:

| cluster | no neighbour in it | a neighbour in it |
|---|---|---|
| purple+brown | 27% | 11% |
| green+grey | 30% | 8% |
| red+brown | 38% | 29% |
| blue | 11% | 5% |
| yellow+stages | 6% | 2% |
| balanced | 5% | 5% |

This is rule 4 and rule 13 at work: with a neighbour in green+grey, y5 lands
there in 8% of games, against 30% without one. Both sides choose as the game
goes, so this shows that y5's style and its neighbours' go apart, not who moves
first. Adding the neighbours' clusters to the board doesn't improve the
prediction (46%): there are too many combinations for the games we have. Third,
and largest, the deal. In 54% of games y5 ends outside its board's usual
cluster. The board and the neighbours leave that open; rules 2 and 5 show what
steers it: the greens and doubles a deal brings in Age I. The one-lane bots
can't do this. They play their lane whatever the board, the neighbours or the
cards.

Crowding is the clearest effect. With one neighbour in y5's own cluster it
scores 2.0–2.9 points less, at every count (two such neighbours are rare, 10–48
games):

| neighbours in y5's cluster: wins, points | 3p (even 33%) | 5p (even 20%) | 7p (even 14%) |
|---|---|---|---|
| no neighbour | 86%, 62.2 (n=3,450) | 71%, 61.4 (n=3,919) | 60%, 62.1 (n=3,064) |
| one neighbour | 83%, 59.4 (n=540) | 67%, 59.4 (n=1,038) | 52%, 59.3 (n=888) |
| both neighbours | 100%, 56.8 (n=10) | 49%, 53.9 (n=43) | 52%, 56.5 (n=48) |

### Testing the playbook: a rule bot

*Source: `playbook_bot.py` with `arena_one.py`; results in `arena-results.txt`,
read by `rep_arena.py`.*

To check that these rules carry y5's strength, `PlaybookBot` plays *only* by
them. In Ages I and II it picks a lane from board, doubles and greens (rules 1,
5), then scores each card by the count's Bradley-Terry list for that lane and
age. On top of the list it builds the double or first brown and skips a red
bought from a neighbour (rule 7), takes a red when a neighbour has as many
shields, values stages per age and on an age's last pick (rules 8, 12), opens
Age II with Caravansery (rule 9) and prefers an Age II double brown that nobody
near makes. A coin paid costs a little and a chain earns a little. In Age III it
drops the list and counts points (rule 10): each move's points now, war points
weighted less while the war can still change, a third of a point per coin. One
seat plays the bot, the other seats play the opponent, over the same 2,000 deals
for every bot:

| bot against: wins, points | 3p (even 33%) | 5p (even 20%) | 7p (even 14%) |
|---|---|---|---|
| `tuned` (our best hand-written agent) | **89%, 61.9 pts** | **67%, 57.7 pts** | **55%, 57.7 pts** |
| `heuristic` against `tuned`, for scale | 8%, 45.8 | 4%, 40.9 | 3%, 41.5 |
| y5 | 9%, 49.7 pts | 9%, 49.4 pts | 6%, 49.2 pts |
| `tuned` against y5, for scale | 2%, 42.7 | 3%, 42.3 | 1%, 42.8 |

Thirteen rules and a card list beat every hand-written agent we have by a wide
margin. Against y5 they are still about 6 points short of y5's own average.

**The most important tactics.** Removing one rule at a time shows which ones
carry the bot (5p; base 9%, 49.4 against y5 and 67%, 57.7 against `tuned`;
ranked by the points lost against both, the bold rows lose 2 or more):

| removed | rule | against y5: points, wins (even 20%) | against `tuned`: points, wins |
|---|---|---|---|
| **stage values (a stage only as a last resort)** | 8, 12 | −1.8 pts, 7% | −4.8 pts, 51% |
| **count points in Age III (use the card list)** | 10 | −2.0 pts, 6% | −2.8 pts, 56% |
| **resources before shields in Age I (both halves)** | 7 | −1.2 pts, 8% | −3.2 pts, 48% |
| **build the double or first brown (brown half)** | 7 | −0.6 pts, 8% | −2.8 pts, 50% |
| **the lane (one card list for all)** | 1, 5 | −1.0 pts, 8% | −2.0 pts, 59% |
| coin cost of a purchase | — | −0.9 pts, 8% | −0.1 pts, 67% |
| war points count less while the war can change | 10 | −0.5 pts, 8% | −0.3 pts, 66% |
| a stage on the age's last pick | 12 | −0.2 pts, 9% | −0.5 pts, 66% |
| Age II double brown nobody near makes | — | −0.5 pts, 8% | +0.0 pts, 67% |
| a red when a neighbour has as many shields | 7 | +0.1 pts, 9% | −0.5 pts, 64% |
| the whole shield-gap rule | 7 | +0.1 pts, 9% | −0.5 pts, 64% |
| skip a red that needs a neighbour's goods (red half) | 7 | −0.2 pts, 9% | −0.1 pts, 66% |
| open Age II with Caravansery | 9 | −0.5 pts, 8% | +0.3 pts, 69% |
| Age III cards that count cards still to come | 10 | −0.1 pts, 9% | −0.1 pts, 67% |
| chain bonus | — | −0.1 pts, 9% | +0.0 pts, 68% |
| the first single brown (doubles only) | 7 | +0.0 pts, 9% | +0.1 pts, 68% |

Four tactics carry the bot:

1. **Count points in Age III** (rule 10). The biggest single loss against y5,
   2.0 points, and 2.8 against `tuned`.
2. **Value wonder stages** (rules 8, 12). Without them the bot loses 1.8 points
   against y5 and 4.8 against `tuned`, the most of any rule.
3. **Resources before shields in Age I** (rule 7). 1.2 points against y5, 3.2
   against `tuned`. The brown half (build the double or the first brown) carries
   most of it; skipping a bought red adds little on its own.
4. **Pick a lane** (rules 1, 5). 1.0 points against y5, 2.0 against `tuned`.

Everything else moves the score by under a point against either field, which at
2,000 shared deals is close to noise (one standard error of the win share is
about 1% against y5). The coin cost, the Age II browns and Caravansery help a
little against y5 and not against `tuned`; the shield-gap rule and keeping up
help a little against `tuned` only; the chain bonus and the first single brown
add nothing the card lists don't already give. Each removal is a model of what a
player loses by ignoring that rule while following all the others.

**How the bot got here.** The first version (V1 in `arena-results.txt`) had only
the lane, the card lists, stage values, a coin cost, a chain bonus and the
shield-gap rule. Its two later additions came from where it disagreed with y5.
Scoring a guild by the points it already earns helped a little (6%, 46.0 against
y5, against the plain bot's 5%, 45.6); the guild rule later became part of
counting points in Age III. Rule 7 was the most common disagreement: y5 takes
the brown over the red in 51–56% of those Age I choices, and V1 had no rule for
it. Adding it (`BrownFirstV1`) scored 56%, 54.9 against `tuned` (the guild-rule
bot: 38%, 51.9). Changing the coin cost (0.06, 0.25) or the stage values (lower,
higher) on V1 moved its score by at most 1.2 points.

The rest of the gap is in what the rules don't capture: reading the hands that
come round, sequencing picks so the best card still arrives, and pricing
purchases.

### A fitted scorer: closer to y5

*Source: `collect_fit.py`, `fit_scorer.py` (weights in `fit-weights.json`,
details in `out-fit.txt`), `FitBot` and `CountBot` in `playbook_bot.py`.*

The rule bot picks what y5 picks in 56–57% of decisions. Where they differ is
concentrated: in Age I the agreement is 53%, against 61% in Age II and 56% in
Age III, and the most common difference is the bot taking a red where y5 takes a
brown (3% of all decisions). A tree on the decision's context (`out-fit.txt`)
puts the worst of it in the first picks of Age I, with six or seven cards in
hand: y5 builds its resources first and its shields later.

So `fit_scorer.py` fits a readable scorer to y5's picks instead. Each legal move
gets a few features (the points, science points and war points it adds now,
coins gained and paid, its colour, its rule-bot priority, resources, chains, and
when a stage is built), and the weights are fitted by maximum likelihood
separately for each age and lane, on 271,909 decisions at 3–7 players. Agreement
with y5 on held-out deals:

| picks what y5 picks | 3p | 4p | 5p | 6p | 7p |
|---|---|---|---|---|---|
| rule bot (`PlaybookBot`) | 57% | 56% | 56% | 57% | 57% |
| counting scorer (points, coins, stage) | 58% | 58% | 59% | 60% | 60% |
| full scorer (`FitBot`) | 66% | 68% | 68% | 69% | 69% |
| full scorer, winning seats only | 67% | 68% | 68% | 69% | 69% |
| full scorer, own weights per count | 68% | 68% | 68% | 69% | 69% |

Counting points and coins alone barely beats the card lists. The full scorer
gets about two picks in three. Fitting only the seats that won, or separate
weights per player count, adds nothing. In the arena:

| bot: wins, points | vs y5, 3p | vs y5, 5p | vs y5, 7p | vs `tuned`, 5p |
|---|---|---|---|---|
| first rule bot (V1) | 4%, 45.9 | 5%, 45.6 | 2%, 45.0 | 34%, 50.9 |
| V1 + guild rule | 4%, 46.3 | 6%, 46.0 | 2%, 45.5 | 38%, 51.9 |
| + brown rules (`BrownFirst`) | 7%, 47.7 | 6%, 46.6 | 4%, 46.7 | 56%, 54.9 |
| counting scorer | — | 4%, 45.0 | — | 39%, 50.7 |
| full scorer (`FitBot`) | 9%, 50.7 | 8%, 48.7 | 5%, 49.2 | 57%, 54.8 |
| today's `PlaybookBot` (2,000 deals) | 9%, 49.7 | 9%, 49.4 | 6%, 49.2 | 67%, 57.7 |

Against the first rule bot, `FitBot` was a big step: against `tuned` it wins 57%
where V1 wins 34%, and against y5 it closes 3.1 of V1's 9.8-point gap at 5p. The
counting scorer alone is worse than V1, so the card lists carry knowledge that
points and coins don't. What the fit found then went back into the rules: build
the brown (rule 7), count points in Age III (rule 10), a stage on an age's last
pick (rule 12). With them today's `PlaybookBot` scores 49.4 points against y5 at
5p, +0.7 on `FitBot`, while staying a handful of readable rules. A slice of the
weights (per point, coin, resource or card; priority is the card list's log
Bradley-Terry strength, so +1 there makes a card e ≈ 2.7 times as likely):

| feature | I, all | II, science | II, military | III, science | III, military |
|---|---|---|---|---|---|
| priority | +2.88 | +1.02 | +1.47 | +0.62 | +1.26 |
| resources | +2.56 | +0.79 | +1.00 | +0.05 | +0.73 |
| red | +1.09 | +0.60 | +0.85 | +0.11 | −0.60 |
| green | +0.16 | +0.97 | +1.65 | +0.39 | +0.54 |
| purple | +0.00 | +0.00 | +0.00 | +2.38 | +2.18 |
| blue | +0.10 | +0.58 | +0.83 | +0.78 | +0.83 |
| points now | +0.34 | +0.51 | +0.28 | +1.01 | +1.38 |
| science points now | +0.16 | +0.51 | +1.68 | +0.94 | +1.62 |
| war points now | +0.34 | +0.16 | +0.25 | +0.39 | +0.57 |
| coins to neighbours | −2.10 | −0.80 | −0.40 | −0.57 | −0.61 |
| chain build | +0.00 | −0.07 | +0.31 | +0.83 | +0.92 |
| discard | −2.29 | −1.83 | −2.39 | −1.41 | +0.34 |
| stage | +0.02 | −0.89 | −0.63 | −2.26 | −3.65 |
| stage on last pick | +0.20 | +1.71 | +1.64 | +1.99 | +1.50 |

How to read it: in Age I y5 buys resources and follows the card list, and pays
neighbours reluctantly. Later the current points count more, purple dominates
Age III, and a stage is worth building mainly on the last pick of an age, when
the alternative is a discard.

## Part 2: Player count by player count

Each section opens with what is special at that count, then y5's numbers: styles
and where their points come from, cards per age, a turn-by-turn script, card
priorities, boards, doubles, the science pay-off, wonder timing, and decision
trees fitted to y5's choices.

### Three players

**What's different at 3 players.** Your two neighbours are the whole table: you
fight both opponents, and both of them pass you cards. Three things follow:

- **Exactly one scientist.** 88% of tables have one scientist, and it wins 46%
  (even 33%, 58.3 points). With two, each wins 9%. Of the seats with no
  scientist neighbour, 94% are the scientist themselves. The first seat that
  shows two greens owns science; everyone else stops.
- **Greys before greens.** The scientist's first pick is a grey 54% of the time
  (Press alone 24%) and a green only 15%; its second pick is a grey 49% of the
  time. At 3p every hand comes back to you three picks later, so the greens it
  passed are often still there.
- **Double holders fight each other.** With only three seats, two doubles are
  always adjacent. Both fight 62% of the time, and then each wins 29% (56.2
  points); the third seat is the scientist 98% of the time and wins 43%.

Also at 3p: trading posts are worth it (48% of seats build one in Age I, the
most of any count), the Theater and West Trading Post rank high for scientists,
and the scientist loses the most to war (−2.7 points). **Target 60 points**:
60–64 wins 62% of the time.

Wheeling is strongest here: 60% of the cards you pass come back three picks
later, including 90% of Age II greys, 81% of Age III reds and 74% of Age I
blues. The doubles, Caravansery and Pantheon almost never do (0–10%). At mixed
tables (y5 among weaker and stronger agents), y5's scientists are its weakest
style at 3p (52% wins, 62.1 points) and its guild builders the best (74%, 63.9
points): with one green-collecting neighbour there is no room for science.

3000 self-play deals, 9000 seats. Base win rate 33%; mean score 56.3.

**Lanes** (science = 4+ greens, military = 2+ reds otherwise): military 61%
(wins 31%, 56.0 pts), science 36% (wins 39%, 57.0 pts), neither 3% (wins 18%,
53.6 pts)

#### Styles and where their points come from

| Style | Seats | Wins | Points | Winners' points | civil | military | science | yellow+guild | wonder | coins | Main boards |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | 36% | 39% | 57.0 | 63.2 | 11.1 | -2.7 | 35.7 | 5.1 | 5.3 | 2.5 | Babylon 29%, Halikarnassos 25%, Ephesos 23% |
| Guild builder | 27% | 37% | 57.2 | 61.4 | 15.4 | 9.5 | 0.7 | 18.4 | 9.4 | 3.9 | Olympia 26%, Rhodos 19%, Alexandria 19% |
| Civic soldier | 26% | 26% | 55.2 | 60.2 | 22.6 | 10.6 | 0.9 | 8.0 | 9.3 | 3.8 | Gizah 25%, Rhodos 21%, Olympia 16% |
| Merchant soldier | 11% | 25% | 54.2 | 59.5 | 13.9 | 11.6 | 1.0 | 12.3 | 10.1 | 5.4 | Gizah 27%, Rhodos 25%, Olympia 20% |

#### Cards per age, per style (builds of each colour, stages and discards per seat; · = under 0.05)

| Style | Age | brown | grey | blue | green | red | yellow | purple | stage | discard | coins after | shields after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | I | 0.6 | 1.6 | 0.6 | 2.0 | 0.3 | 0.6 | · | · | 0.2 | 2.8 | 0.3 |
|  | II | 0.5 | 0.1 | 0.5 | 2.3 | 0.3 | 0.4 | · | 1.4 | 0.4 | 5.3 | 0.9 |
|  | III | · | · | 1.1 | 2.6 | 0.3 | 0.3 | 0.9 | 0.6 | 0.2 | 8.5 | 1.8 |
| Guild builder | I | 2.6 | 0.2 | 0.7 | 0.1 | 1.4 | 0.7 | · | 0.2 | 0.1 | 2.8 | 1.4 |
|  | II | 0.7 | 0.2 | 0.8 | 0.1 | 1.0 | 1.0 | · | 2.2 | 0.1 | 6.2 | 3.6 |
|  | III | · | · | 1.5 | 0.1 | 0.5 | 1.1 | 2.3 | 0.3 | 0.3 | 12.5 | 5.2 |
| Civic soldier | I | 2.4 | 0.2 | 1.0 | 0.1 | 1.3 | 0.6 | · | 0.2 | 0.1 | 2.9 | 1.3 |
|  | II | 0.8 | 0.2 | 1.0 | 0.1 | 1.1 | 0.9 | · | 1.8 | 0.2 | 5.8 | 3.6 |
|  | III | · | · | 2.3 | 0.1 | 0.7 | 1.0 | 0.7 | 0.6 | 0.5 | 12.5 | 5.9 |
| Merchant soldier | I | 2.3 | 0.1 | 0.6 | 0.1 | 1.4 | 1.2 | · | 0.1 | 0.2 | 2.9 | 1.4 |
|  | II | 0.6 | 0.1 | 0.5 | 0.1 | 1.0 | 1.4 | · | 2.2 | 0.1 | 6.2 | 3.9 |
|  | III | · | · | 1.5 | 0.1 | 0.8 | 2.0 | 0.8 | 0.5 | 0.5 | 17.1 | 6.3 |

#### Turn-by-turn script: the most common move on each pick (and the most common card)


| Age I pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | grey 54% (Press) | grey 49% (Press) | green 46% (Workshop) | green 49% (Scriptorium) | green 40% (Scriptorium) | green 26% (Scriptorium) |
| Guild builder | brown 84% (Timber Yard) | brown 55% (Clay Pit) | red 44% (Barracks) | red 38% (Stockade) | brown 28% (Stone Pit) | brown 28% (Stone Pit) |
| Civic soldier | brown 83% (Timber Yard) | brown 52% (Clay Pit) | red 42% (Barracks) | red 32% (Barracks) | blue 25% (Baths) | blue 31% (Baths) |
| Merchant soldier | brown 83% (Timber Yard) | brown 46% (Lumber Yard) | red 44% (Barracks) | red 35% (Barracks) | yellow 35% (Marketplace) | yellow 39% (East Trading Post) |

| Age II pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | green 60% (School) | green 63% (School) | green 58% (School) | green 29% (Laboratory) | stage 44% | stage 60% |
| Guild builder | yellow 43% (Caravansery) | red 29% (Stables) | stage 28% | stage 41% | stage 52% | stage 68% |
| Civic soldier | yellow 36% (Caravansery) | red 27% (Stables) | red 27% (Stables) | stage 37% | stage 42% | stage 60% |
| Merchant soldier | yellow 53% (Caravansery) | yellow 35% (Vineyard) | yellow 28% (Vineyard) | stage 46% | stage 56% | stage 68% |

| Age III pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | green 42% (Study) | green 45% (Study) | green 50% (Study) | green 46% (Observatory) | green 45% (Observatory) | green 37% (Academy) |
| Guild builder | blue 43% (Palace) | blue 42% (Palace) | purple 37% (Decorators Guild) | purple 45% (Decorators Guild) | purple 49% (Shipowners Guild) | purple 43% (Shipowners Guild) |
| Civic soldier | blue 60% (Pantheon) | blue 62% (Pantheon) | blue 52% (Town Hall) | blue 34% (Town Hall) | red 25% (Arsenal) | discard 26% |
| Merchant soldier | yellow 48% (Arena) | blue 40% (Palace) | yellow 40% (Lighthouse) | yellow 31% (Lighthouse) | red 26% (Arsenal) | discard 30% |

#### Card priorities (Bradley-Terry over the cards y5 could afford; best first)

| Age | Science seats take first | Military seats take first |
|---|---|---|
| I | Scriptorium > Workshop > Apothecary > West Trading Post > Press > Glassworks > Theater > Loom | Barracks > Guard Tower > Stockade > Timber Yard > Lumber Yard > Clay Pit > Altar > Stone Pit |
| II | Dispensary > School > Laboratory > Library > Courthouse > Vineyard > Aqueduct > Foundry | Walls > Aqueduct > Stables > Caravansery > Archery Range > Vineyard > Statue > Forum |
| III | Study > Academy > Scientists Guild > Observatory > Lodge > University > Traders Guild > Senate | Haven > Philosophers Guild > Lighthouse > Town Hall > Arena > Builders Guild > Palace > Decorators Guild |

#### Board × style: share of the board's seats in each style (wins)

| Board | Wins | Points | Scientist | Guild builder | Civic soldier | Merchant soldier |
|---|---|---|---|---|---|---|
| Alexandria | 34% | 56.8 | 39% (37%) | 35% (38%) | 22% (27%) | 5% (20%) |
| Babylon | 32% | 56.1 | 70% (38%) | 10% (22%) | 14% (16%) | 6% (18%) |
| Ephesos | 37% | 57.3 | 60% (41%) | 18% (34%) | 15% (28%) | 7% (23%) |
| Gizah | 32% | 56.3 | 7% (19%) | 28% (41%) | 44% (30%) | 21% (27%) |
| Halikarnassos | 38% | 57.3 | 64% (45%) | 14% (30%) | 18% (24%) | 4% (22%) |
| Olympia | 30% | 55.2 | 5% (21%) | 49% (36%) | 30% (24%) | 16% (28%) |
| Rhodos | 31% | 54.9 | 7% (13%) | 36% (42%) | 38% (28%) | 20% (25%) |

#### Doubles in the tableau after Age I × style

| Doubles after Age I | Seats | Wins | Scientist | Guild builder | Civic soldier | Merchant soldier |
|---|---|---|---|---|---|---|
| 0 | 37% | 33% | 71% (38%) | 11% (28%) | 12% (15%) | 7% (21%) |
| 1 | 59% | 32% | 17% (39%) | 36% (37%) | 34% (27%) | 14% (25%) |
| 2+ | 4% | 50% | 1% (-) | 49% (54%) | 42% (45%) | 9% (55%) |

#### Science: how many greens pay

| Greens at the end | Share of scientists | Wins | Points |
|---|---|---|---|
| 4 | 9% | 16% | 51.2 |
| 5 | 11% | 16% | 51.3 |
| 6 | 17% | 25% | 53.6 |
| 7 | 20% | 30% | 55.3 |
| 8+ | 42% | 59% | 62.0 |

| Greens after Age I | Seats | Ends a scientist | Wins |
|---|---|---|---|
| 0 | 59% | 0% | 31% |
| 1 | 11% | 60% | 18% |
| 2 | 22% | 99% | 37% |
| 3+ | 7% | 100% | 63% |

#### Wonder timing per board

| Board | Stages Age I / II / III | All 3 built | Wonder points | Last pick is a stage |
|---|---|---|---|---|
| Alexandria | 0.40 / 1.77 / 0.33 | 77% | 8.2 | 30% |
| Babylon | 0.04 / 1.48 / 0.51 | 27% | 4.7 | 24% |
| Ephesos | 0.09 / 1.86 / 0.55 | 75% | 8.0 | 30% |
| Gizah | 0.13 / 1.81 / 0.68 | 67% | 12.5 | 29% |
| Halikarnassos | 0.04 / 1.76 / 0.61 | 55% | 6.7 | 32% |
| Olympia | 0.10 / 2.33 / 0.43 | 90% | 9.3 | 30% |
| Rhodos | 0.12 / 1.71 / 0.45 | 49% | 6.4 | 20% |

#### Decision trees (CART fitted to y5's choices; leaves give y5's own share and result)

**Lane from the board and first hand: accuracy 75% (majority class 61%),
n=9000**

- if not Babylon:
  - if not Halikarnassos:
    - if not Ephesos: → **military** (military 82%, science 15%; n=5146; wins
      32%, 55.8 pts)
    - if Ephesos: → **science** (science 60%, military 37%; n=1251; wins 37%,
      57.3 pts)
  - if Halikarnassos:
    - if not double in first hand: → **science** (science 76%, military 22%;
      n=548; wins 40%, 57.6 pts)
    - if double in first hand: → **science** (science 55%, military 42%; n=726;
      wins 36%, 57.1 pts)
- if Babylon:
  - if not double in first hand:
    - if greys in first hand ≤ 1: → **science** (science 79%, military 19%;
      n=388; wins 34%, 56.3 pts)
    - if greys in first hand > 1: → **science** (science 91%, military 7%;
      n=187; wins 39%, 57.6 pts)
  - if double in first hand:
    - if greys in first hand ≤ 0: → **military** (military 53%, science 44%;
      n=240; wins 28%, 55.2 pts)
    - if greys in first hand > 0: → **science** (science 67%, military 31%;
      n=514; wins 30%, 55.9 pts)

**Style from the state after Age I: accuracy 66% (majority class 36%), n=9000**

- if greens ≤ 0:
  - if blues ≤ 0:
    - if yellows ≤ 0:
      - if greys ≤ 0: → **Guild builder** (Guild builder 56%, Civic soldier 33%,
        Merchant soldier 11%; n=568; wins 46%, 58.5 pts)
      - if greys > 0: → **Guild builder** (Guild builder 53%, Civic soldier 44%;
        n=179; wins 30%, 56.7 pts)
    - if yellows > 0:
      - if yellows ≤ 1: → **Guild builder** (Guild builder 47%, Merchant soldier
        27%, Civic soldier 25%; n=938; wins 32%, 56.0 pts)
      - if yellows > 1: → **Guild builder** (Guild builder 48%, Merchant soldier
        43%, Civic soldier 9%; n=310; wins 29%, 55.4 pts)
  - if blues > 0:
    - if yellows ≤ 1:
      - if blues ≤ 1: → **Civic soldier** (Civic soldier 46%, Guild builder 42%,
        Merchant soldier 12%; n=2071; wins 30%, 56.0 pts)
      - if blues > 1: → **Civic soldier** (Civic soldier 63%, Guild builder 31%,
        Merchant soldier 6%; n=811; wins 29%, 56.3 pts)
    - if yellows > 1:
      - if neighbours' greens ≤ 2: → **Merchant soldier** (Merchant soldier 43%,
        Guild builder 32%, Civic soldier 25%; n=277; wins 21%, 53.3 pts)
      - if neighbours' greens > 2: → **Civic soldier** (Civic soldier 37%,
        Merchant soldier 33%, Guild builder 30%; n=166; wins 27%, 56.4 pts)
- if greens > 0:
  - if neighbours' greens ≤ 1:
    - if greens ≤ 1:
      - if neighbours' greens ≤ 0: → **Scientist** (Scientist 86%, Guild builder
        6%, Civic soldier 6%; n=250; wins 28%, 53.2 pts)
      - if neighbours' greens > 0: → **Scientist** (Scientist 62%, Guild builder
        16%, Civic soldier 14%; n=164; wins 19%, 51.9 pts)
    - if greens > 1: → **Scientist** (Scientist 99%; n=2648; wins 43%, 58.0 pts)
  - if neighbours' greens > 1:
    - if greys ≤ 1:
      - if yellows ≤ 0: → **Scientist** (Scientist 40%, Civic soldier 37%, Guild
        builder 19%; n=156; wins 15%, 52.9 pts)
      - if yellows > 0: → **Scientist** (Scientist 45%, Civic soldier 20%, Guild
        builder 18%; n=310; wins 16%, 52.2 pts)
    - if greys > 1: → **Scientist** (Scientist 62%, Civic soldier 18%, Guild
      builder 12%; n=152; wins 9%, 51.4 pts)

### Four players

**What's different at 4 players.** This is science's best count: the lone
scientist wins **57%** (even 25%; 62% of tables) and scientists as a whole 35%.

- **Check your neighbours first.** With no scientist next to you, playing
  science wins 39%; with one, 27%.
- **Merchant soldier is at its worst here** (12%, 52.2 points). Without a strong
  Age I for resources, prefer civic or guilds.
- **Olympia and Rhodos are weak** here (18% and 18%). Halikarnassos is the best
  seat (34%).
- **Age II opens less often with Caravansery** (15%; Brickyard 10%).
- Age III priorities for soldiers start with Haven, Gardens, Arena.
- Picks 1–2 come back as picks 5–6 with 45% of their cards; Age II greys survive
  74%, Age III reds 67%, Age III blues only 18%.

**Target 65 points**: 60–64 wins 52% of the time, 65–69 wins 78%.

2000 self-play deals, 8000 seats. Base win rate 25%; mean score 55.3.

**Lanes** (science = 4+ greens, military = 2+ reds otherwise): military 58%
(wins 21%, 54.6 pts), science 34% (wins 35%, 56.9 pts), neither 8% (wins 12%,
53.3 pts)

#### Styles and where their points come from

| Style | Seats | Wins | Points | Winners' points | civil | military | science | yellow+guild | wonder | coins | Main boards |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | 34% | 35% | 56.9 | 64.4 | 9.4 | -1.6 | 33.8 | 6.0 | 5.9 | 3.5 | Halikarnassos 29%, Ephesos 26%, Babylon 25% |
| Guild builder | 27% | 25% | 56.0 | 63.7 | 13.9 | 8.2 | 1.0 | 19.6 | 9.0 | 4.2 | Olympia 22%, Alexandria 19%, Rhodos 19% |
| Civic soldier | 28% | 17% | 53.8 | 63.2 | 20.8 | 9.8 | 1.0 | 8.9 | 9.0 | 4.3 | Gizah 24%, Rhodos 22%, Olympia 18% |
| Merchant soldier | 11% | 12% | 52.2 | 61.8 | 11.7 | 11.1 | 1.3 | 12.6 | 9.7 | 5.7 | Rhodos 24%, Gizah 23%, Olympia 22% |

#### Cards per age, per style (builds of each colour, stages and discards per seat; · = under 0.05)

| Style | Age | brown | grey | blue | green | red | yellow | purple | stage | discard | coins after | shields after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | I | 0.9 | 1.3 | 0.6 | 1.9 | 0.3 | 0.8 | · | 0.1 | 0.2 | 4.0 | 0.3 |
|  | II | 0.7 | 0.2 | 0.4 | 2.3 | 0.3 | 0.5 | · | 1.5 | 0.2 | 7.0 | 0.9 |
|  | III | · | · | 0.9 | 2.5 | 0.4 | 0.5 | 0.9 | 0.6 | 0.2 | 11.4 | 2.0 |
| Guild builder | I | 2.6 | 0.3 | 0.8 | 0.1 | 1.2 | 0.7 | · | 0.3 | 0.1 | 3.7 | 1.2 |
|  | II | 0.9 | 0.3 | 0.7 | 0.1 | 0.9 | 1.0 | · | 2.0 | 0.1 | 7.7 | 3.2 |
|  | III | · | · | 1.3 | 0.1 | 0.5 | 1.1 | 2.3 | 0.4 | 0.3 | 13.6 | 4.9 |
| Civic soldier | I | 2.5 | 0.3 | 1.2 | 0.1 | 1.2 | 0.5 | · | 0.2 | 0.1 | 3.4 | 1.2 |
|  | II | 1.1 | 0.3 | 0.9 | 0.1 | 0.9 | 0.8 | · | 1.7 | 0.2 | 6.8 | 3.2 |
|  | III | · | · | 2.1 | 0.1 | 0.7 | 1.1 | 0.7 | 0.7 | 0.6 | 13.9 | 5.5 |
| Merchant soldier | I | 2.3 | 0.2 | 0.6 | 0.1 | 1.3 | 1.1 | · | 0.2 | 0.1 | 4.5 | 1.3 |
|  | II | 0.7 | 0.2 | 0.5 | 0.1 | 1.1 | 1.4 | · | 2.0 | 0.1 | 7.8 | 3.9 |
|  | III | · | · | 1.3 | 0.1 | 0.8 | 1.9 | 0.8 | 0.6 | 0.6 | 18.0 | 6.3 |

#### Turn-by-turn script: the most common move on each pick (and the most common card)


| Age I pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | grey 45% (Press) | grey 38% (Glassworks) | green 39% (Scriptorium) | green 40% (Scriptorium) | green 31% (Scriptorium) | green 23% (Scriptorium) |
| Guild builder | brown 83% (Timber Yard) | brown 59% (Excavation) | red 36% (Guard Tower) | red 32% (Guard Tower) | brown 26% (Stone Pit) | brown 25% (Stone Pit) |
| Civic soldier | brown 84% (Timber Yard) | brown 59% (Excavation) | red 37% (Guard Tower) | brown 29% (Lumber Yard) | blue 32% (Baths) | blue 33% (Baths) |
| Merchant soldier | brown 80% (Clay Pit) | brown 48% (Lumber Yard) | red 38% (Guard Tower) | red 33% (Guard Tower) | yellow 32% (East Trading Post) | yellow 30% (East Trading Post) |

| Age II pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | green 61% (Dispensary) | green 57% (Dispensary) | green 49% (Dispensary) | green 37% (Dispensary) | stage 47% | stage 66% |
| Guild builder | yellow 32% (Caravansery) | red 24% (Stables) | stage 22% | stage 37% | stage 55% | stage 66% |
| Civic soldier | brown 34% (Brickyard) | brown 26% (Brickyard) | red 21% (Stables) | stage 29% | stage 48% | stage 60% |
| Merchant soldier | yellow 45% (Caravansery) | yellow 29% (Vineyard) | red 27% (Archery Range) | stage 40% | stage 56% | stage 67% |

| Age III pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | green 47% (University) | green 45% (University) | green 50% (Study) | green 49% (University) | green 34% (University) | green 27% (Academy) |
| Guild builder | purple 38% (Builders Guild) | purple 43% (Philosophers Guild) | purple 41% (Builders Guild) | purple 43% (Decorators Guild) | purple 34% (Shipowners Guild) | purple 29% (Shipowners Guild) |
| Civic soldier | blue 58% (Senate) | blue 55% (Gardens) | blue 46% (Gardens) | blue 31% (Gardens) | red 23% (Circus) | discard 33% |
| Merchant soldier | yellow 42% (Arena) | yellow 39% (Lighthouse) | yellow 36% (Lighthouse) | yellow 36% (Lighthouse) | red 25% (Circus) | discard 36% |

#### Card priorities (Bradley-Terry over the cards y5 could afford; best first)

| Age | Science seats take first | Military seats take first |
|---|---|---|
| I | Workshop > Apothecary > Scriptorium > Glassworks > Press > Tavern > West Trading Post > Loom | Barracks > Guard Tower > Stockade > Lumber Yard > Excavation > Timber Yard > Clay Pit > Baths |
| II | Laboratory > Dispensary > Library > School > Courthouse > Vineyard > Bazar > Foundry | Aqueduct > Walls > Stables > Caravansery > Vineyard > Training Ground > Statue > Archery Range |
| III | Lodge > Observatory > Study > Academy > Scientists Guild > University > Pantheon > Senate | Haven > Gardens > Arena > Magistrates Guild > Town Hall > Builders Guild > Lighthouse > Senate |

#### Board × style: share of the board's seats in each style (wins)

| Board | Wins | Points | Scientist | Guild builder | Civic soldier | Merchant soldier |
|---|---|---|---|---|---|---|
| Alexandria | 24% | 54.9 | 34% (31%) | 36% (24%) | 24% (17%) | 6% (9%) |
| Babylon | 27% | 55.3 | 59% (38%) | 15% (12%) | 17% (10%) | 9% (9%) |
| Ephesos | 31% | 56.7 | 63% (35%) | 18% (28%) | 16% (19%) | 4% (12%) |
| Gizah | 23% | 55.7 | 5% (4%) | 31% (32%) | 47% (22%) | 17% (18%) |
| Halikarnassos | 34% | 56.8 | 69% (39%) | 12% (29%) | 15% (18%) | 4% (15%) |
| Olympia | 18% | 54.0 | 3% (17%) | 43% (23%) | 37% (17%) | 17% (10%) |
| Rhodos | 18% | 53.9 | 6% (17%) | 34% (26%) | 42% (15%) | 17% (10%) |

#### Doubles in the tableau after Age I × style

| Doubles after Age I | Seats | Wins | Scientist | Guild builder | Civic soldier | Merchant soldier |
|---|---|---|---|---|---|---|
| 0 | 36% | 28% | 67% (37%) | 12% (10%) | 14% (10%) | 7% (6%) |
| 1 | 53% | 22% | 19% (31%) | 34% (26%) | 34% (16%) | 13% (12%) |
| 2+ | 11% | 31% | 1% (-) | 43% (36%) | 45% (29%) | 11% (25%) |

#### Science: how many greens pay

| Greens at the end | Share of scientists | Wins | Points |
|---|---|---|---|
| 4 | 13% | 18% | 52.4 |
| 5 | 15% | 15% | 51.9 |
| 6 | 18% | 21% | 53.5 |
| 7 | 19% | 30% | 55.6 |
| 8+ | 35% | 61% | 63.3 |

| Greens after Age I | Seats | Ends a scientist | Wins |
|---|---|---|---|
| 0 | 59% | 0% | 21% |
| 1 | 15% | 56% | 17% |
| 2 | 22% | 98% | 32% |
| 3+ | 4% | 100% | 74% |

#### Wonder timing per board

| Board | Stages Age I / II / III | All 3 built | Wonder points | Last pick is a stage |
|---|---|---|---|---|
| Alexandria | 0.41 / 1.76 / 0.35 | 76% | 8.1 | 30% |
| Babylon | 0.06 / 1.51 / 0.56 | 32% | 5.1 | 27% |
| Ephesos | 0.13 / 1.85 / 0.59 | 75% | 8.2 | 34% |
| Gizah | 0.16 / 1.73 / 0.75 | 71% | 12.6 | 34% |
| Halikarnassos | 0.06 / 1.62 / 0.71 | 57% | 6.8 | 35% |
| Olympia | 0.13 / 2.19 / 0.55 | 92% | 9.4 | 34% |
| Rhodos | 0.13 / 1.58 / 0.49 | 43% | 6.0 | 23% |

#### Decision trees (CART fitted to y5's choices; leaves give y5's own share and result)

**Lane from the board and first hand: accuracy 73% (majority class 58%),
n=8000**

- if not Halikarnassos:
  - if not Ephesos:
    - if not Babylon: → **military** (military 79%, science 12%, neither 9%;
      n=4551; wins 21%, 54.6 pts)
    - if Babylon: → **science** (science 59%, military 33%, neither 7%; n=1158;
      wins 27%, 55.3 pts)
  - if Ephesos:
    - if not double in first hand: → **science** (science 76%, military 17%,
      neither 8%; n=501; wins 31%, 56.6 pts)
    - if double in first hand: → **science** (science 53%, military 40%, neither
      7%; n=627; wins 30%, 56.7 pts)
- if Halikarnassos:
  - if not double in first hand: → **science** (science 78%, military 16%,
    neither 6%; n=486; wins 37%, 57.4 pts)
  - if double in first hand:
    - if greys in first hand ≤ 0: → **science** (science 53%, military 41%,
      neither 6%; n=296; wins 28%, 55.8 pts)
    - if greys in first hand > 0: → **science** (science 70%, military 25%;
      n=381; wins 34%, 56.7 pts)

**Style from the state after Age I: accuracy 64% (majority class 34%), n=8000**

- if greens ≤ 0:
  - if blues ≤ 0:
    - if yellows ≤ 0:
      - if not Alexandria: → **Guild builder** (Guild builder 46%, Civic soldier
        40%, Merchant soldier 14%; n=465; wins 25%, 56.2 pts)
      - if Alexandria: → **Guild builder** (Guild builder 58%, Civic soldier
        35%, Merchant soldier 7%; n=197; wins 25%, 56.1 pts)
    - if yellows > 0:
      - if yellows ≤ 1: → **Guild builder** (Guild builder 49%, Merchant soldier
        28%, Civic soldier 22%; n=632; wins 19%, 54.4 pts)
      - if yellows > 1: → **Guild builder** (Guild builder 48%, Merchant soldier
        44%, Civic soldier 8%; n=275; wins 14%, 52.3 pts)
  - if blues > 0:
    - if yellows ≤ 1:
      - if blues ≤ 1: → **Civic soldier** (Civic soldier 48%, Guild builder 40%,
        Merchant soldier 11%; n=1825; wins 22%, 55.5 pts)
      - if blues > 1: → **Civic soldier** (Civic soldier 64%, Guild builder 32%;
        n=996; wins 23%, 54.9 pts)
    - if yellows > 1:
      - if shields minus stronger neighbour ≤ -1: → **Civic soldier** (Civic
        soldier 36%, Guild builder 36%, Merchant soldier 28%; n=148; wins 6%,
        50.7 pts)
      - if shields minus stronger neighbour > -1: → **Merchant soldier**
        (Merchant soldier 44%, Guild builder 34%, Civic soldier 22%; n=157; wins
        18%, 53.9 pts)
- if greens > 0:
  - if greens ≤ 1:
    - if reds ≤ 0:
      - if neighbours' greens ≤ 1: → **Scientist** (Scientist 66%, Guild builder
        19%, Civic soldier 9%; n=464; wins 13%, 52.1 pts)
      - if neighbours' greens > 1: → **Scientist** (Scientist 52%, Civic soldier
        24%, Guild builder 20%; n=164; wins 20%, 52.7 pts)
    - if reds > 0:
      - if yellows ≤ 0: → **Scientist** (Scientist 49%, Civic soldier 32%, Guild
        builder 14%; n=268; wins 22%, 52.4 pts)
      - if yellows > 0: → **Scientist** (Scientist 49%, Merchant soldier 18%,
        Guild builder 17%; n=307; wins 16%, 51.4 pts)
  - if greens > 1: → **Scientist** (Scientist 98%; n=2102; wins 39%, 58.0 pts)

### Five players

**What's different at 5 players.** 5p is Part 1's reference count: its
cards-per-age table, card priorities and bot ablations are all 5p. Science is
still the best lane (26% wins, even 20%), and the lone scientist wins 46%. With
two scientist neighbours, a guild builder wins **74%**. 43% of seats have no
scientist neighbour; for them, science (24%) is clearly better than any soldier
style (4–7%). **Target 65 points**: 65–69 wins 78%.

Only the first hand comes back (as pick 6), with 33% of its cards: Glassworks,
Press and Marketplace survive 58–71% of the time, the doubles and Pantheon
almost never (0–1%). At mixed tables y5's guild builders (55% wins, 61.7 points)
edge its scientists (52%, 62.9 points), and its soldiers trail (37–39%).

1500 self-play deals, 7500 seats. Base win rate 20%; mean score 55.4.

**Lanes** (science = 4+ greens, military = 2+ reds otherwise): military 58%
(wins 18%, 54.9 pts), science 32% (wins 26%, 56.9 pts), neither 10% (wins 11%,
53.5 pts)

#### Styles and where their points come from

| Style | Seats | Wins | Points | Winners' points | civil | military | science | yellow+guild | wonder | coins | Main boards |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | 32% | 26% | 56.9 | 65.8 | 9.3 | -1.0 | 33.0 | 5.9 | 6.2 | 3.5 | Halikarnassos 34%, Ephesos 27%, Babylon 23% |
| Guild builder | 28% | 22% | 56.2 | 66.0 | 13.2 | 7.2 | 1.0 | 20.4 | 9.3 | 5.2 | Alexandria 22%, Olympia 21%, Gizah 17% |
| Civic soldier | 26% | 15% | 53.8 | 64.6 | 20.9 | 8.8 | 0.9 | 9.2 | 8.9 | 5.1 | Rhodos 24%, Gizah 24%, Olympia 16% |
| Merchant soldier | 15% | 12% | 53.3 | 63.3 | 11.3 | 11.1 | 1.1 | 13.1 | 9.8 | 6.9 | Olympia 24%, Gizah 22%, Rhodos 21% |

#### Cards per age, per style (builds of each colour, stages and discards per seat; · = under 0.05)

| Style | Age | brown | grey | blue | green | red | yellow | purple | stage | discard | coins after | shields after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | I | 1.0 | 1.2 | 0.7 | 1.9 | 0.2 | 0.8 | · | 0.1 | 0.2 | 4.6 | 0.2 |
|  | II | 0.6 | 0.3 | 0.5 | 2.2 | 0.3 | 0.5 | · | 1.5 | 0.2 | 7.3 | 0.8 |
|  | III | · | · | 0.8 | 2.5 | 0.4 | 0.6 | 0.9 | 0.6 | 0.2 | 11.4 | 2.2 |
| Guild builder | I | 2.5 | 0.3 | 0.9 | 0.1 | 1.1 | 0.7 | · | 0.3 | 0.1 | 4.3 | 1.1 |
|  | II | 0.7 | 0.5 | 0.7 | 0.1 | 0.8 | 0.9 | · | 2.1 | 0.1 | 8.1 | 2.9 |
|  | III | · | · | 1.2 | 0.1 | 0.6 | 1.2 | 2.3 | 0.3 | 0.3 | 16.4 | 4.7 |
| Civic soldier | I | 2.5 | 0.2 | 1.3 | 0.1 | 1.1 | 0.5 | · | 0.2 | 0.1 | 4.0 | 1.1 |
|  | II | 0.8 | 0.5 | 0.9 | 0.1 | 0.9 | 0.8 | · | 1.7 | 0.2 | 7.2 | 3.3 |
|  | III | · | · | 2.1 | 0.1 | 0.7 | 1.3 | 0.7 | 0.6 | 0.5 | 16.3 | 5.6 |
| Merchant soldier | I | 2.3 | 0.1 | 0.6 | 0.1 | 1.4 | 1.1 | · | 0.2 | 0.1 | 5.1 | 1.4 |
|  | II | 0.5 | 0.2 | 0.5 | 0.1 | 1.2 | 1.2 | · | 2.1 | 0.1 | 7.4 | 4.2 |
|  | III | · | · | 1.2 | 0.1 | 0.8 | 2.2 | 0.7 | 0.5 | 0.5 | 21.9 | 6.6 |

#### Turn-by-turn script: the most common move on each pick (and the most common card)


| Age I pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | grey 37% (Press) | green 31% (Scriptorium) | green 37% (Scriptorium) | green 36% (Scriptorium) | green 34% (Scriptorium) | green 24% (Scriptorium) |
| Guild builder | brown 85% (Timber Yard) | brown 52% (Lumber Yard) | brown 34% (Lumber Yard) | brown 27% (Lumber Yard) | brown 30% (Stone Pit) | brown 27% (Clay Pool) |
| Civic soldier | brown 84% (Timber Yard) | brown 51% (Lumber Yard) | red 31% (Barracks) | blue 28% (Altar) | blue 31% (Baths) | brown 28% (Clay Pool) |
| Merchant soldier | brown 81% (Forest Cave) | brown 47% (Lumber Yard) | red 41% (Barracks) | red 31% (Guard Tower) | yellow 29% (Tavern) | yellow 27% (Marketplace) |

| Age II pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | green 64% (Dispensary) | green 54% (Laboratory) | green 42% (Laboratory) | green 30% (Dispensary) | stage 42% | stage 67% |
| Guild builder | yellow 34% (Caravansery) | red 22% (Stables) | stage 28% | stage 39% | stage 52% | stage 63% |
| Civic soldier | yellow 32% (Caravansery) | red 25% (Stables) | stage 22% | stage 31% | stage 43% | stage 58% |
| Merchant soldier | yellow 47% (Caravansery) | red 31% (Stables) | red 30% (Stables) | stage 40% | stage 53% | stage 65% |

| Age III pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | green 47% (Study) | green 45% (Study) | green 46% (University) | green 45% (Study) | green 41% (University) | green 27% (University) |
| Guild builder | purple 39% (Builders Guild) | purple 45% (Builders Guild) | purple 45% (Decorators Guild) | purple 40% (Shipowners Guild) | purple 39% (Shipowners Guild) | red 22% (Arsenal) |
| Civic soldier | blue 55% (Senate) | blue 53% (Senate) | blue 46% (Gardens) | blue 32% (Gardens) | red 24% (Arsenal) | discard 30% |
| Merchant soldier | yellow 54% (Arena) | yellow 47% (Arena) | yellow 42% (Lighthouse) | yellow 38% (Lighthouse) | red 26% (Siege Workshop) | discard 32% |

#### Card priorities (Bradley-Terry over the cards y5 could afford; best first)

| Age | Science seats take first | Military seats take first |
|---|---|---|
| I | Workshop > Scriptorium > Apothecary > Glassworks > Press > Tavern > Loom > Altar | Barracks > Guard Tower > Stockade > Lumber Yard > Baths > Altar > Timber Yard > Excavation |
| II | Dispensary > Laboratory > Library > School > Courthouse > Vineyard > Bazar > Foundry | Aqueduct > Walls > Stables > Caravansery > Training Ground > Statue > Archery Range > Vineyard |
| III | Observatory > Lodge > Academy > Study > Scientists Guild > University > Pantheon > Senate | Ludus > Arena > Lighthouse > Senate > Gardens > Builders Guild > Magistrates Guild > Town Hall |

#### Board × style: share of the board's seats in each style (wins)

| Board | Wins | Points | Scientist | Guild builder | Civic soldier | Merchant soldier |
|---|---|---|---|---|---|---|
| Alexandria | 17% | 54.3 | 27% (16%) | 42% (20%) | 23% (15%) | 8% (11%) |
| Babylon | 20% | 55.0 | 51% (28%) | 17% (15%) | 18% (12%) | 14% (10%) |
| Ephesos | 22% | 56.4 | 60% (25%) | 19% (19%) | 14% (17%) | 7% (8%) |
| Gizah | 19% | 55.5 | 2% (-) | 32% (24%) | 43% (17%) | 23% (16%) |
| Halikarnassos | 25% | 57.1 | 75% (29%) | 10% (19%) | 11% (14%) | 4% (6%) |
| Olympia | 19% | 54.6 | 2% (-) | 42% (25%) | 30% (16%) | 25% (13%) |
| Rhodos | 18% | 54.9 | 5% (20%) | 30% (27%) | 43% (15%) | 22% (11%) |

#### Doubles in the tableau after Age I × style

| Doubles after Age I | Seats | Wins | Scientist | Guild builder | Civic soldier | Merchant soldier |
|---|---|---|---|---|---|---|
| 0 | 33% | 20% | 62% (26%) | 15% (15%) | 15% (10%) | 9% (6%) |
| 1 | 55% | 19% | 20% (25%) | 32% (22%) | 30% (15%) | 17% (14%) |
| 2+ | 13% | 23% | 4% (25%) | 41% (29%) | 36% (22%) | 19% (14%) |

#### Science: how many greens pay

| Greens at the end | Share of scientists | Wins | Points |
|---|---|---|---|
| 4 | 13% | 9% | 51.9 |
| 5 | 15% | 8% | 51.7 |
| 6 | 18% | 15% | 54.5 |
| 7 | 20% | 21% | 56.3 |
| 8+ | 34% | 49% | 62.8 |

| Greens after Age I | Seats | Ends a scientist | Wins |
|---|---|---|---|
| 0 | 62% | 0% | 18% |
| 1 | 14% | 58% | 11% |
| 2 | 20% | 98% | 24% |
| 3+ | 4% | 100% | 60% |

#### Wonder timing per board

| Board | Stages Age I / II / III | All 3 built | Wonder points | Last pick is a stage |
|---|---|---|---|---|
| Alexandria | 0.45 / 1.97 / 0.27 | 84% | 8.8 | 31% |
| Babylon | 0.09 / 1.56 / 0.55 | 43% | 5.9 | 28% |
| Ephesos | 0.16 / 1.92 / 0.54 | 79% | 8.4 | 35% |
| Gizah | 0.20 / 1.76 / 0.64 | 65% | 12.3 | 33% |
| Halikarnassos | 0.12 / 1.66 / 0.63 | 57% | 6.8 | 35% |
| Olympia | 0.14 / 2.23 / 0.48 | 90% | 9.2 | 34% |
| Rhodos | 0.19 / 1.58 / 0.51 | 52% | 6.6 | 25% |

#### Decision trees (CART fitted to y5's choices; leaves give y5's own share and result)

**Lane from the board and first hand: accuracy 72% (majority class 58%),
n=7500**

- if not Halikarnassos:
  - if not Ephesos:
    - if not Babylon: → **military** (military 79%, neither 11%, science 9%;
      n=4286; wins 18%, 54.8 pts)
    - if Babylon: → **science** (science 51%, military 40%, neither 9%; n=1057;
      wins 20%, 55.0 pts)
  - if Ephesos:
    - if not double in first hand: → **science** (science 76%, military 15%,
      neither 10%; n=447; wins 23%, 56.6 pts)
    - if double in first hand: → **science** (science 48%, military 42%, neither
      10%; n=611; wins 21%, 56.2 pts)
- if Halikarnassos:
  - if not double in first hand: → **science** (science 84%, military 11%;
    n=450; wins 29%, 57.0 pts)
  - if double in first hand:
    - if greys in first hand ≤ 0: → **science** (science 60%, military 32%,
      neither 8%; n=360; wins 18%, 56.1 pts)
    - if greys in first hand > 0: → **science** (science 77%, military 15%,
      neither 8%; n=289; wins 30%, 58.5 pts)

**Style from the state after Age I: accuracy 61% (majority class 32%), n=7500**

- if greens ≤ 0:
  - if blues ≤ 1:
    - if yellows ≤ 0:
      - if blues ≤ 0: → **Guild builder** (Guild builder 51%, Civic soldier 30%,
        Merchant soldier 19%; n=530; wins 22%, 56.5 pts)
      - if blues > 0: → **Civic soldier** (Civic soldier 45%, Guild builder 45%,
        Merchant soldier 10%; n=965; wins 22%, 56.0 pts)
    - if yellows > 0:
      - if blues ≤ 0: → **Merchant soldier** (Merchant soldier 47%, Guild
        builder 41%, Civic soldier 12%; n=813; wins 14%, 53.9 pts)
      - if blues > 0: → **Guild builder** (Guild builder 38%, Civic soldier 31%,
        Merchant soldier 30%; n=1159; wins 14%, 53.9 pts)
  - if blues > 1:
    - if blues ≤ 2:
      - if yellows ≤ 0: → **Civic soldier** (Civic soldier 62%, Guild builder
        34%; n=569; wins 24%, 56.0 pts)
      - if yellows > 0: → **Civic soldier** (Civic soldier 53%, Guild builder
        32%, Merchant soldier 14%; n=453; wins 14%, 53.9 pts)
    - if blues > 2: → **Civic soldier** (Civic soldier 73%, Guild builder 26%;
      n=166; wins 25%, 56.1 pts)
- if greens > 0:
  - if greens ≤ 1:
    - if reds ≤ 0:
      - if not Halikarnassos: → **Scientist** (Scientist 60%, Guild builder 23%,
        Civic soldier 13%; n=471; wins 8%, 51.6 pts)
      - if Halikarnassos: → **Scientist** (Scientist 79%, Guild builder 8%,
        Civic soldier 8%; n=171; wins 10%, 53.1 pts)
    - if reds > 0:
      - if yellows ≤ 0: → **Scientist** (Scientist 49%, Civic soldier 28%, Guild
        builder 15%; n=218; wins 17%, 53.1 pts)
      - if yellows > 0: → **Scientist** (Scientist 48%, Merchant soldier 22%,
        Civic soldier 16%; n=221; wins 14%, 52.3 pts)
  - if greens > 1: → **Scientist** (Scientist 99%; n=1764; wins 30%, 58.4 pts)

### Six players

**What's different at 6 players.** Big tables have more scientists: two at 69%
of tables, three or more at 9%. Science falls to 18% wins (even 17%), and the
**guild builder is the best style** (20%, 57.4 points).

- **Gizah is a strong seat** at 6p (20%), the only count where it wins clearly
  more than the even share. It plays guilds and civic, almost never science
  (2%).
- **A lone scientist still wins 45%**, but that happens at only 21% of tables.
  Count the greens your neighbours take in Age I before you commit.
- With two scientist neighbours, a guild builder wins **68%**.
- The scientist's first Age II pick is a green 64% of the time, most often
  Library (21%). Tree Farm and Mine appear in Age I and are taken like the other
  doubles.

**Target 70 points**: 65–69 wins 65%, 70–74 wins 91%.

1200 self-play deals, 7200 seats. Base win rate 17%; mean score 56.3.

**Lanes** (science = 4+ greens, military = 2+ reds otherwise): military 56%
(wins 17%, 56.5 pts), science 31% (wins 18%, 56.9 pts), neither 12% (wins 10%,
54.2 pts)

#### Styles and where their points come from

| Style | Seats | Wins | Points | Winners' points | civil | military | science | yellow+guild | wonder | coins | Main boards |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | 31% | 18% | 56.9 | 67.2 | 9.5 | -1.6 | 33.0 | 6.4 | 6.2 | 3.4 | Halikarnassos 36%, Ephesos 26%, Babylon 23% |
| Guild builder | 27% | 20% | 57.4 | 67.8 | 14.2 | 7.3 | 1.0 | 20.3 | 9.3 | 5.2 | Olympia 22%, Alexandria 21%, Gizah 17% |
| Civic soldier | 26% | 15% | 55.6 | 65.9 | 22.5 | 8.9 | 0.7 | 9.4 | 8.9 | 5.1 | Gizah 23%, Rhodos 23%, Olympia 16% |
| Merchant soldier | 16% | 11% | 54.7 | 64.8 | 12.0 | 11.6 | 0.9 | 13.5 | 9.7 | 6.9 | Olympia 24%, Gizah 23%, Rhodos 22% |

#### Cards per age, per style (builds of each colour, stages and discards per seat; · = under 0.05)

| Style | Age | brown | grey | blue | green | red | yellow | purple | stage | discard | coins after | shields after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | I | 1.0 | 1.6 | 0.6 | 1.8 | 0.1 | 0.7 | · | 0.1 | 0.2 | 4.4 | 0.1 |
|  | II | 0.6 | 0.1 | 0.4 | 2.3 | 0.3 | 0.6 | · | 1.5 | 0.2 | 7.2 | 0.8 |
|  | III | · | · | 0.9 | 2.5 | 0.3 | 0.6 | 0.9 | 0.6 | 0.2 | 11.2 | 1.8 |
| Guild builder | I | 2.5 | 0.5 | 0.9 | 0.1 | 0.9 | 0.6 | · | 0.3 | 0.1 | 3.6 | 0.9 |
|  | II | 0.6 | 0.3 | 0.8 | 0.1 | 0.9 | 1.1 | · | 2.0 | 0.1 | 8.6 | 3.0 |
|  | III | · | · | 1.3 | 0.1 | 0.5 | 1.2 | 2.3 | 0.4 | 0.3 | 16.5 | 4.6 |
| Civic soldier | I | 2.5 | 0.4 | 1.3 | 0.1 | 0.9 | 0.5 | · | 0.3 | 0.1 | 3.5 | 0.9 |
|  | II | 0.7 | 0.3 | 1.1 | 0.1 | 1.0 | 1.0 | · | 1.7 | 0.2 | 7.6 | 3.3 |
|  | III | · | · | 2.2 | 0.1 | 0.7 | 1.3 | 0.7 | 0.6 | 0.4 | 16.2 | 5.3 |
| Merchant soldier | I | 2.3 | 0.3 | 0.7 | 0.1 | 1.2 | 1.1 | · | 0.3 | 0.1 | 4.5 | 1.2 |
|  | II | 0.4 | 0.1 | 0.5 | 0.1 | 1.3 | 1.5 | · | 1.9 | 0.1 | 8.4 | 4.2 |
|  | III | · | · | 1.3 | 0.1 | 0.8 | 2.2 | 0.7 | 0.5 | 0.4 | 21.8 | 6.6 |

#### Turn-by-turn script: the most common move on each pick (and the most common card)


| Age I pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | grey 55% (Press) | grey 36% (Glassworks) | green 39% (Scriptorium) | green 33% (Apothecary) | green 29% (Apothecary) | green 23% (Apothecary) |
| Guild builder | brown 84% (Tree Farm) | brown 57% (Excavation) | brown 36% (Lumber Yard) | brown 28% (Lumber Yard) | brown 25% (Stone Pit) | brown 25% (Clay Pool) |
| Civic soldier | brown 85% (Timber Yard) | brown 57% (Excavation) | brown 32% (Lumber Yard) | blue 31% (Altar) | blue 31% (Theater) | brown 26% (Stone Pit) |
| Merchant soldier | brown 83% (Tree Farm) | brown 49% (Lumber Yard) | red 36% (Barracks) | red 27% (Guard Tower) | yellow 25% (Marketplace) | yellow 27% (Marketplace) |

| Age II pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | green 64% (Library) | green 59% (Library) | green 42% (Laboratory) | green 29% (Laboratory) | stage 45% | stage 63% |
| Guild builder | yellow 44% (Caravansery) | yellow 26% (Caravansery) | stage 26% | stage 38% | stage 52% | stage 64% |
| Civic soldier | yellow 41% (Caravansery) | red 27% (Stables) | red 25% (Stables) | stage 30% | stage 45% | stage 56% |
| Merchant soldier | yellow 55% (Caravansery) | red 35% (Stables) | red 32% (Stables) | stage 37% | stage 52% | stage 64% |

| Age III pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | green 46% (Study) | green 45% (Study) | green 46% (Lodge) | green 45% (Lodge) | green 40% (Study) | green 32% (Study) |
| Guild builder | purple 42% (Builders Guild) | purple 45% (Builders Guild) | purple 45% (Builders Guild) | purple 43% (Shipowners Guild) | purple 32% (Shipowners Guild) | red 20% (Siege Workshop) |
| Civic soldier | blue 60% (Pantheon) | blue 56% (Senate) | blue 48% (Gardens) | blue 34% (Gardens) | red 21% (Circus) | discard 25% |
| Merchant soldier | yellow 54% (Arena) | yellow 43% (Lighthouse) | yellow 42% (Lighthouse) | yellow 34% (Lighthouse) | yellow 27% (Lighthouse) | discard 26% |

#### Card priorities (Bradley-Terry over the cards y5 could afford; best first)

| Age | Science seats take first | Military seats take first |
|---|---|---|
| I | Workshop > Scriptorium > Apothecary > Press > Glassworks > Tavern > West Trading Post > Theater | Barracks > Guard Tower > Stockade > Baths > Lumber Yard > Altar > Mine > Excavation |
| II | Dispensary > Laboratory > School > Library > Courthouse > Vineyard > Bazar > Foundry | Aqueduct > Walls > Stables > Training Ground > Caravansery > Vineyard > Statue > Archery Range |
| III | Observatory > Academy > Study > Scientists Guild > Lodge > University > Traders Guild > Senate | Ludus > Lighthouse > Town Hall > Arena > Gardens > Philosophers Guild > Senate > Builders Guild |

#### Board × style: share of the board's seats in each style (wins)

| Board | Wins | Points | Scientist | Guild builder | Civic soldier | Merchant soldier |
|---|---|---|---|---|---|---|
| Alexandria | 11% | 54.9 | 25% (9%) | 39% (13%) | 27% (11%) | 9% (9%) |
| Babylon | 17% | 56.2 | 50% (20%) | 18% (16%) | 18% (11%) | 15% (13%) |
| Ephesos | 18% | 56.6 | 58% (19%) | 20% (18%) | 15% (16%) | 8% (13%) |
| Gizah | 20% | 57.1 | 2% (-) | 31% (28%) | 42% (19%) | 25% (13%) |
| Halikarnassos | 20% | 57.6 | 77% (21%) | 8% (19%) | 11% (17%) | 4% (5%) |
| Olympia | 14% | 55.5 | 2% (-) | 41% (19%) | 30% (12%) | 27% (8%) |
| Rhodos | 18% | 56.3 | 4% (9%) | 30% (25%) | 41% (17%) | 24% (11%) |

#### Doubles in the tableau after Age I × style

| Doubles after Age I | Seats | Wins | Scientist | Guild builder | Civic soldier | Merchant soldier |
|---|---|---|---|---|---|---|
| 0 | 28% | 16% | 72% (19%) | 10% (9%) | 10% (9%) | 8% (6%) |
| 1 | 47% | 15% | 23% (17%) | 28% (17%) | 30% (13%) | 19% (11%) |
| 2+ | 25% | 22% | 4% (20%) | 42% (26%) | 36% (21%) | 18% (14%) |

#### Science: how many greens pay

| Greens at the end | Share of scientists | Wins | Points |
|---|---|---|---|
| 4 | 13% | 5% | 52.2 |
| 5 | 14% | 8% | 53.3 |
| 6 | 18% | 9% | 54.2 |
| 7 | 21% | 10% | 55.7 |
| 8+ | 33% | 38% | 62.6 |

| Greens after Age I | Seats | Ends a scientist | Wins |
|---|---|---|---|
| 0 | 63% | 0% | 17% |
| 1 | 16% | 66% | 6% |
| 2 | 18% | 99% | 19% |
| 3+ | 3% | 100% | 53% |

#### Wonder timing per board

| Board | Stages Age I / II / III | All 3 built | Wonder points | Last pick is a stage |
|---|---|---|---|---|
| Alexandria | 0.51 / 1.82 / 0.35 | 84% | 8.7 | 31% |
| Babylon | 0.12 / 1.59 / 0.58 | 47% | 6.2 | 29% |
| Ephesos | 0.21 / 1.85 / 0.53 | 78% | 8.3 | 34% |
| Gizah | 0.22 / 1.70 / 0.66 | 66% | 12.3 | 33% |
| Halikarnassos | 0.13 / 1.66 / 0.63 | 56% | 6.8 | 35% |
| Olympia | 0.19 / 2.10 / 0.54 | 89% | 9.1 | 35% |
| Rhodos | 0.22 / 1.56 / 0.49 | 53% | 6.7 | 27% |

#### Decision trees (CART fitted to y5's choices; leaves give y5's own share and result)

**Lane from the board and first hand: accuracy 71% (majority class 56%),
n=7200**

- if not Halikarnassos:
  - if not Ephesos:
    - if not Babylon: → **military** (military 78%, neither 14%, science 8%;
      n=4100; wins 16%, 56.0 pts)
    - if Babylon: → **science** (science 50%, military 38%, neither 12%; n=1033;
      wins 17%, 56.2 pts)
  - if Ephesos:
    - if not double in first hand: → **science** (science 71%, military 16%,
      neither 13%; n=328; wins 17%, 56.0 pts)
    - if double in first hand: → **science** (science 51%, military 37%, neither
      12%; n=689; wins 18%, 56.8 pts)
- if Halikarnassos:
  - if greys in first hand ≤ 1:
    - if not double in first hand: → **science** (science 82%, military 12%,
      neither 6%; n=206; wins 19%, 57.3 pts)
    - if double in first hand: → **science** (science 71%, military 22%, neither
      7%; n=553; wins 18%, 57.3 pts)
  - if greys in first hand > 1: → **science** (science 87%, military 9%; n=291;
    wins 24%, 58.5 pts)

**Style from the state after Age I: accuracy 61% (majority class 31%), n=7200**

- if greens ≤ 0:
  - if yellows ≤ 0:
    - if blues ≤ 1:
      - if blues ≤ 0: → **Guild builder** (Guild builder 49%, Civic soldier 31%,
        Merchant soldier 20%; n=527; wins 21%, 57.9 pts)
      - if blues > 0: → **Civic soldier** (Civic soldier 47%, Guild builder 40%,
        Merchant soldier 12%; n=969; wins 21%, 57.2 pts)
    - if blues > 1:
      - if blues ≤ 2: → **Civic soldier** (Civic soldier 60%, Guild builder 35%;
        n=594; wins 17%, 56.5 pts)
      - if blues > 2: → **Civic soldier** (Civic soldier 76%, Guild builder 24%;
        n=123; wins 14%, 55.8 pts)
  - if yellows > 0:
    - if blues ≤ 1:
      - if blues ≤ 0: → **Merchant soldier** (Merchant soldier 49%, Guild
        builder 39%, Civic soldier 11%; n=741; wins 14%, 55.8 pts)
      - if blues > 0: → **Guild builder** (Guild builder 35%, Merchant soldier
        34%, Civic soldier 30%; n=1073; wins 15%, 55.8 pts)
    - if blues > 1:
      - if not Gizah: → **Civic soldier** (Civic soldier 47%, Guild builder 38%,
        Merchant soldier 15%; n=367; wins 13%, 55.4 pts)
      - if Gizah: → **Civic soldier** (Civic soldier 57%, Guild builder 28%,
        Merchant soldier 15%; n=166; wins 14%, 56.4 pts)
- if greens > 0:
  - if greens ≤ 1:
    - if not Halikarnassos:
      - if yellows ≤ 0: → **Scientist** (Scientist 56%, Guild builder 23%, Civic
        soldier 17%; n=349; wins 7%, 53.1 pts)
      - if yellows > 0: → **Scientist** (Scientist 64%, Guild builder 13%,
        Merchant soldier 13%; n=494; wins 6%, 52.9 pts)
    - if Halikarnassos:
      - if coins ≤ 3: → **Scientist** (Scientist 72%, Civic soldier 14%, Guild
        builder 8%; n=120; wins 6%, 53.2 pts)
      - if coins > 3: → **Scientist** (Scientist 86%, Civic soldier 6%; n=181;
        wins 4%, 53.0 pts)
  - if greens > 1: → **Scientist** (Scientist 99%; n=1496; wins 24%, 58.6 pts)

### Seven players

**What's different at 7 players.** Science is crowded: 63% of tables have two
scientists and 30% three or more, where each wins 9% (even 14%). A lone
scientist is rare (7% of tables).

- **Guild builders are the best style** (17% wins). With two scientist
  neighbours they win **59%**. The top-ranked guilds are Builders, Magistrates,
  Traders, Philosophers.
- **Halikarnassos is the best seat** (21%), and on Night 31% (in the separate
  Night run, against 19% on Day).
- **Ludus is the soldiers' first Age III card**, then Lighthouse.
- Money matters at big tables: 10+ coins after Age II wins 17% against 13% with
  less (at 3p it makes no difference: 33% against 33%).

**Target 70 points**: 65–69 wins 58%, 70–74 wins 84%.

Your neighbours' boards matter most at big tables: next to Rhodos you win 9%
(+1.7 military points), next to Ephesos 20% (+7.8). At mixed tables y5's guild
builders (40%) and civic soldiers (37%) do at least as well as its scientists
(36%); between two strong neighbours y5 plays science 41% of the time and takes
only +3.4 military points.

1000 self-play deals, 7000 seats. Base win rate 14%; mean score 56.1.

**Lanes** (science = 4+ greens, military = 2+ reds otherwise): military 57%
(wins 14%, 56.0 pts), science 32% (wins 16%, 57.0 pts), neither 11% (wins 9%,
53.9 pts)

#### Styles and where their points come from

| Style | Seats | Wins | Points | Winners' points | civil | military | science | yellow+guild | wonder | coins | Main boards |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | 32% | 16% | 57.0 | 68.1 | 9.4 | -1.6 | 33.5 | 5.9 | 6.2 | 3.7 | Halikarnassos 34%, Ephesos 28%, Babylon 21% |
| Guild builder | 23% | 17% | 57.2 | 68.0 | 15.2 | 7.2 | 1.2 | 19.7 | 8.7 | 5.2 | Olympia 22%, Alexandria 22%, Gizah 16% |
| Civic soldier | 29% | 13% | 55.3 | 66.3 | 23.2 | 9.1 | 0.9 | 8.7 | 8.0 | 5.3 | Rhodos 23%, Gizah 22%, Olympia 17% |
| Merchant soldier | 16% | 9% | 54.3 | 65.2 | 12.4 | 11.9 | 0.9 | 12.9 | 9.0 | 7.1 | Olympia 23%, Rhodos 23%, Gizah 22% |

#### Cards per age, per style (builds of each colour, stages and discards per seat; · = under 0.05)

| Style | Age | brown | grey | blue | green | red | yellow | purple | stage | discard | coins after | shields after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Scientist | I | 0.9 | 1.3 | 0.7 | 1.7 | 0.2 | 0.9 | · | 0.1 | 0.2 | 4.9 | 0.2 |
|  | II | 0.5 | 0.2 | 0.5 | 2.3 | 0.3 | 0.6 | · | 1.5 | 0.2 | 7.7 | 0.8 |
|  | III | · | · | 0.8 | 2.6 | 0.3 | 0.6 | 0.8 | 0.6 | 0.3 | 12.1 | 1.8 |
| Guild builder | I | 2.3 | 0.4 | 1.1 | 0.1 | 1.0 | 0.7 | · | 0.3 | 0.1 | 4.4 | 1.0 |
|  | II | 0.6 | 0.3 | 1.0 | 0.1 | 0.9 | 1.1 | · | 1.9 | 0.1 | 8.7 | 3.0 |
|  | III | · | · | 1.2 | 0.1 | 0.6 | 1.1 | 2.3 | 0.4 | 0.3 | 16.5 | 4.8 |
| Civic soldier | I | 2.2 | 0.3 | 1.5 | 0.1 | 1.0 | 0.6 | · | 0.2 | 0.1 | 4.2 | 1.0 |
|  | II | 0.7 | 0.3 | 1.3 | 0.1 | 1.1 | 0.9 | · | 1.5 | 0.1 | 8.0 | 3.3 |
|  | III | · | · | 2.1 | 0.1 | 0.7 | 1.2 | 0.7 | 0.7 | 0.5 | 16.9 | 5.6 |
| Merchant soldier | I | 1.9 | 0.2 | 0.8 | 0.1 | 1.3 | 1.3 | · | 0.3 | 0.1 | 5.1 | 1.3 |
|  | II | 0.4 | 0.2 | 0.6 | 0.1 | 1.5 | 1.5 | · | 1.7 | 0.1 | 8.3 | 4.6 |
|  | III | · | · | 1.2 | 0.1 | 0.8 | 2.1 | 0.7 | 0.6 | 0.5 | 22.2 | 7.1 |

#### Turn-by-turn script: the most common move on each pick (and the most common card)


| Age I pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | grey 43% (Press) | green 36% (Scriptorium) | green 36% (Scriptorium) | green 31% (Workshop) | green 27% (Scriptorium) | green 23% (Workshop) |
| Guild builder | brown 81% (Timber Yard) | brown 48% (Lumber Yard) | brown 29% (Lumber Yard) | blue 26% (Baths) | blue 24% (Baths) | brown 22% (Clay Pool) |
| Civic soldier | brown 80% (Timber Yard) | brown 45% (Excavation) | blue 29% (Altar) | blue 36% (Well) | blue 34% (Well) | brown 22% (Stone Pit) |
| Merchant soldier | brown 76% (Clay Pit) | brown 34% (Lumber Yard) | red 39% (Barracks) | red 27% (Guard Tower) | yellow 28% (East Trading Post) | yellow 31% (East Trading Post) |

| Age II pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | green 65% (School) | green 56% (School) | green 44% (School) | green 32% (Dispensary) | stage 44% | stage 59% |
| Guild builder | yellow 37% (Caravansery) | yellow 24% (Caravansery) | stage 23% | stage 37% | stage 52% | stage 60% |
| Civic soldier | yellow 32% (Caravansery) | blue 25% (Aqueduct) | blue 27% (Statue) | stage 28% | stage 41% | stage 53% |
| Merchant soldier | yellow 50% (Caravansery) | red 40% (Stables) | red 35% (Training Ground) | stage 32% | stage 50% | stage 60% |

| Age III pick | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Scientist | green 51% (Study) | green 50% (Study) | green 50% (Study) | green 43% (Study) | green 38% (Observatory) | green 30% (Observatory) |
| Guild builder | purple 44% (Builders Guild) | purple 46% (Philosophers Guild) | purple 44% (Craftsmens Guild) | purple 38% (Shipowners Guild) | purple 33% (Shipowners Guild) | purple 23% (Shipowners Guild) |
| Civic soldier | blue 55% (Palace) | blue 53% (Pantheon) | blue 45% (Town Hall) | blue 30% (Gardens) | red 23% (Circus) | discard 30% |
| Merchant soldier | yellow 52% (Ludus) | yellow 45% (Lighthouse) | yellow 42% (Lighthouse) | yellow 34% (Lighthouse) | red 25% (Circus) | discard 29% |

#### Card priorities (Bradley-Terry over the cards y5 could afford; best first)

| Age | Science seats take first | Military seats take first |
|---|---|---|
| I | Workshop > Apothecary > Scriptorium > Glassworks > Press > Tavern > Theater > Loom | Barracks > Stockade > Guard Tower > Baths > Lumber Yard > Altar > Mine > Timber Yard |
| II | Dispensary > Laboratory > School > Library > Courthouse > Vineyard > Bazar > Foundry | Aqueduct > Walls > Training Ground > Stables > Caravansery > Statue > Archery Range > Temple |
| III | Study > Academy > Observatory > Lodge > Scientists Guild > University > Traders Guild > Pantheon | Ludus > Lighthouse > Builders Guild > Town Hall > Arena > Gardens > Palace > Senate |

#### Board × style: share of the board's seats in each style (wins)

| Board | Wins | Points | Scientist | Guild builder | Civic soldier | Merchant soldier |
|---|---|---|---|---|---|---|
| Alexandria | 14% | 55.6 | 27% (9%) | 36% (18%) | 28% (16%) | 9% (9%) |
| Babylon | 12% | 55.8 | 46% (15%) | 18% (16%) | 22% (7%) | 14% (10%) |
| Ephesos | 14% | 56.7 | 63% (14%) | 14% (18%) | 16% (16%) | 8% (10%) |
| Gizah | 14% | 56.4 | 3% (6%) | 26% (23%) | 46% (13%) | 24% (9%) |
| Halikarnassos | 21% | 57.7 | 77% (22%) | 8% (15%) | 11% (21%) | 3% (12%) |
| Olympia | 12% | 55.0 | 3% (-) | 36% (15%) | 36% (11%) | 25% (9%) |
| Rhodos | 12% | 55.5 | 5% (13%) | 24% (16%) | 46% (12%) | 25% (7%) |

#### Doubles in the tableau after Age I × style

| Doubles after Age I | Seats | Wins | Scientist | Guild builder | Civic soldier | Merchant soldier |
|---|---|---|---|---|---|---|
| 0 | 33% | 12% | 62% (16%) | 11% (6%) | 16% (5%) | 11% (5%) |
| 1 | 49% | 13% | 22% (16%) | 26% (16%) | 33% (12%) | 19% (7%) |
| 2+ | 18% | 22% | 4% (18%) | 37% (27%) | 43% (19%) | 16% (19%) |

#### Science: how many greens pay

| Greens at the end | Share of scientists | Wins | Points |
|---|---|---|---|
| 4 | 12% | 7% | 52.7 |
| 5 | 13% | 5% | 53.1 |
| 6 | 18% | 8% | 54.3 |
| 7 | 20% | 10% | 55.9 |
| 8+ | 36% | 30% | 61.8 |

| Greens after Age I | Seats | Ends a scientist | Wins |
|---|---|---|---|
| 0 | 63% | 0% | 14% |
| 1 | 17% | 69% | 7% |
| 2 | 17% | 98% | 17% |
| 3+ | 3% | 100% | 39% |

#### Wonder timing per board

| Board | Stages Age I / II / III | All 3 built | Wonder points | Last pick is a stage |
|---|---|---|---|---|
| Alexandria | 0.47 / 1.82 / 0.36 | 82% | 8.6 | 30% |
| Babylon | 0.13 / 1.47 / 0.57 | 42% | 5.8 | 27% |
| Ephesos | 0.20 / 1.71 / 0.61 | 74% | 8.0 | 31% |
| Gizah | 0.19 / 1.51 / 0.74 | 55% | 11.3 | 32% |
| Halikarnassos | 0.16 / 1.57 / 0.62 | 50% | 6.3 | 33% |
| Olympia | 0.18 / 1.90 / 0.63 | 80% | 8.5 | 32% |
| Rhodos | 0.20 / 1.34 / 0.50 | 39% | 5.7 | 23% |

#### Decision trees (CART fitted to y5's choices; leaves give y5's own share and result)

**Lane from the board and first hand: accuracy 71% (majority class 57%),
n=7000**

- if not Halikarnassos:
  - if not Ephesos:
    - if not Babylon: → **military** (military 78%, neither 13%, science 9%;
      n=4000; wins 13%, 55.6 pts)
    - if Babylon: → **science** (science 46%, military 44%, neither 10%; n=1000;
      wins 12%, 55.8 pts)
  - if Ephesos:
    - if not double in first hand: → **science** (science 79%, military 13%,
      neither 8%; n=384; wins 14%, 56.1 pts)
    - if double in first hand: → **science** (science 53%, military 38%, neither
      9%; n=616; wins 15%, 57.0 pts)
- if Halikarnassos:
  - if not double in first hand: → **science** (science 86%, military 9%; n=390;
    wins 21%, 57.6 pts)
  - if double in first hand:
    - if greys in first hand ≤ 0: → **science** (science 62%, military 32%,
      neither 6%; n=255; wins 20%, 57.4 pts)
    - if greys in first hand > 0: → **science** (science 78%, military 16%,
      neither 6%; n=355; wins 21%, 58.1 pts)

**Style from the state after Age I: accuracy 63% (majority class 32%), n=7000**

- if greens ≤ 0:
  - if blues ≤ 1:
    - if yellows ≤ 0:
      - if blues ≤ 0: → **Guild builder** (Guild builder 47%, Civic soldier 36%,
        Merchant soldier 17%; n=318; wins 22%, 58.4 pts)
      - if blues > 0: → **Civic soldier** (Civic soldier 50%, Guild builder 38%,
        Merchant soldier 12%; n=777; wins 20%, 57.8 pts)
    - if yellows > 0:
      - if yellows ≤ 1: → **Guild builder** (Guild builder 35%, Civic soldier
        32%, Merchant soldier 32%; n=1136; wins 12%, 55.5 pts)
      - if yellows > 1: → **Merchant soldier** (Merchant soldier 53%, Guild
        builder 32%, Civic soldier 15%; n=646; wins 8%, 54.3 pts)
  - if blues > 1:
    - if yellows ≤ 0:
      - if greys ≤ 0: → **Civic soldier** (Civic soldier 70%, Guild builder 27%;
        n=522; wins 16%, 57.2 pts)
      - if greys > 0: → **Civic soldier** (Civic soldier 58%, Guild builder 38%;
        n=184; wins 12%, 54.8 pts)
    - if yellows > 0:
      - if blues ≤ 2: → **Civic soldier** (Civic soldier 54%, Guild builder 24%,
        Merchant soldier 21%; n=680; wins 11%, 54.9 pts)
      - if blues > 2: → **Civic soldier** (Civic soldier 73%, Guild builder 23%;
        n=131; wins 10%, 53.6 pts)
- if greens > 0:
  - if greens ≤ 1:
    - if greys ≤ 0: → **Scientist** (Scientist 45%, Civic soldier 24%, Guild
      builder 16%; n=193; wins 15%, 54.9 pts)
    - if greys > 0:
      - if yellows ≤ 0: → **Scientist** (Scientist 62%, Civic soldier 18%, Guild
        builder 16%; n=344; wins 7%, 53.7 pts)
      - if yellows > 0: → **Scientist** (Scientist 80%, Guild builder 10%, Civic
        soldier 7%; n=637; wins 5%, 53.2 pts)
  - if greens > 1: → **Scientist** (Scientist 99%; n=1432; wins 21%, 58.6 pts)

## Appendix: y5's pick trees at 5 players

CART trees fitted to the *colour* y5 picks (or stage, or discard) from what is
in the hand. "Cheapest red price" is the coins the cheapest red in the hand
would cost; a colour that is not in the hand, or cannot be built, counts as 99.
So "cheapest red price ≤ 2" reads "a red you can build for 2 coins or less".
Leaves show y5's own split and the sample size. Accuracy is modest (59–63%
against a 22–33% majority class): the trees are the skeleton of y5's choices,
not the whole of them.

#### The pick in Age I: accuracy 63% (majority class 33%), n=45000
- if cheapest red price ≤ 2:
  - if turn ≤ 1:
    → **brown** (brown 66%, red 19%, grey 8%; n=966)
  - if turn > 1:
    - if cheapest green price ≤ 0:
      → **green** (green 45%, red 38%, grey 9%; n=587)
    - if cheapest green price > 0:
      - if turn ≤ 2:
        - if cheapest grey price ≤ 0:
          → **red** (red 61%, brown 19%, grey 17%; n=792)
        - if cheapest grey price > 0:
          → **red** (red 60%, brown 34%; n=1435)
      - if turn > 2:
        - if own greens ≤ 0:
          → **red** (red 84%, brown 8%; n=4888)
        - if own greens > 0:
          → **red** (red 54%, grey 12%, yellow 8%; n=809)
- if cheapest red price > 2:
  - if cheapest green price ≤ 0:
    - if cheapest grey price ≤ 0:
      - if turn ≤ 2:
        → **grey** (grey 39%, green 35%, brown 24%; n=808)
      - if turn > 2:
        → **green** (green 55%, grey 29%, brown 6%; n=646)
    - if cheapest grey price > 0:
      - if own greens ≤ 0:
        - if doubles ≤ 0:
          → **green** (green 76%, brown 21%; n=1500)
        - if doubles > 0:
          → **green** (green 48%, brown 23%, blue 11%; n=1007)
      - if own greens > 0:
        → **green** (green 100%; n=1147)
  - if cheapest green price > 0:
    - if cheapest brown price ≤ 1:
      - if cheapest blue price ≤ 2:
        - if turn ≤ 2:
          → **brown** (brown 65%, blue 15%, grey 13%; n=5789)
        - if turn > 2:
          → **blue** (blue 51%, brown 30%, yellow 10%; n=5503)
      - if cheapest blue price > 2:
        - if cheapest grey price ≤ 0:
          → **brown** (brown 52%, grey 35%, yellow 9%; n=3349)
        - if cheapest grey price > 0:
          → **brown** (brown 65%, yellow 21%; n=8257)
    - if cheapest brown price > 1:
      - if cheapest blue price ≤ 2:
        - if cheapest grey price ≤ 0:
          → **blue** (blue 51%, grey 32%, yellow 11%; n=1099)
        - if cheapest grey price > 0:
          → **blue** (blue 71%, yellow 18%; n=2819)
      - if cheapest blue price > 2:
        - if cheapest yellow price ≤ 0:
          → **yellow** (yellow 61%, grey 12%, stage 12%; n=2589)
        - if cheapest yellow price > 0:
          → **stage** (stage 30%, discard 29%, grey 25%; n=1010)

#### The pick in Age II: accuracy 59% (majority class 30%), n=45000
- if cheapest green price ≤ 0:
  - if own greens ≤ 0:
    - if cheapest blue price ≤ 4:
      → **blue** (blue 44%, stage 25%, red 12%; n=645)
    - if cheapest blue price > 4:
      - if coins ≤ 4:
        → **stage** (stage 41%, yellow 15%, red 15%; n=664)
      - if coins > 4:
        → **stage** (stage 53%, red 15%, grey 9%; n=563)
  - if own greens > 0:
    - if own greens ≤ 1:
      → **green** (green 81%, yellow 6%; n=973)
    - if own greens > 1:
      → **green** (green 96%; n=3678)
- if cheapest green price > 0:
  - if cheapest red price ≤ 4:
    - if cheapest yellow price ≤ 6:
      - if turn ≤ 1:
        - if cheapest red price ≤ 2:
          → **yellow** (yellow 47%, red 33%, brown 9%; n=1076)
        - if cheapest red price > 2:
          → **yellow** (yellow 54%, brown 16%, red 15%; n=723)
      - if turn > 1:
        - if cheapest red price ≤ 2:
          → **red** (red 53%, yellow 24%, stage 9%; n=1907)
        - if cheapest red price > 2:
          → **yellow** (yellow 32%, red 24%, stage 18%; n=847)
    - if cheapest yellow price > 6:
      - if cheapest blue price ≤ 0:
        - if free chain builds in hand ≤ 0:
          → **red** (red 46%, blue 43%, stage 5%; n=572)
        - if free chain builds in hand > 0:
          → **blue** (blue 42%, red 39%, brown 7%; n=633)
      - if cheapest blue price > 0:
        - if cheapest red price ≤ 2:
          → **red** (red 62%, stage 21%, brown 8%; n=3638)
        - if cheapest red price > 2:
          → **red** (red 32%, stage 32%, brown 22%; n=1723)
  - if cheapest red price > 4:
    - if cheapest blue price ≤ 0:
      - if cheapest yellow price ≤ 8:
        - if turn ≤ 2:
          → **yellow** (yellow 38%, blue 34%, brown 13%; n=795)
        - if turn > 2:
          → **blue** (blue 62%, yellow 20%, stage 9%; n=984)
      - if cheapest yellow price > 8:
        - if stage price ≤ 2:
          → **blue** (blue 58%, stage 35%; n=1275)
        - if stage price > 2:
          → **blue** (blue 70%, brown 11%, stage 8%; n=2246)
    - if cheapest blue price > 0:
      - if stage price ≤ 12:
        - if cheapest yellow price ≤ 8:
          → **yellow** (yellow 39%, stage 37%, brown 13%; n=6147)
        - if cheapest yellow price > 8:
          → **stage** (stage 72%, brown 13%, grey 6%; n=11195)
      - if stage price > 12:
        - if cheapest yellow price ≤ 4:
          → **yellow** (yellow 67%, brown 15%, grey 10%; n=1650)
        - if cheapest yellow price > 4:
          → **brown** (brown 32%, discard 32%, grey 27%; n=3066)

#### The pick in Age III: accuracy 62% (majority class 22%), n=45000
- if cheapest blue price ≤ 14:
  - if own greens ≤ 3:
    - if cheapest yellow price ≤ 2:
      - if cheapest purple price ≤ 8:
        - if own reds ≤ 2:
          → **blue** (blue 43%, purple 29%, yellow 25%; n=2545)
        - if own reds > 2:
          → **yellow** (yellow 47%, blue 33%, purple 19%; n=1145)
      - if cheapest purple price > 8:
        - if own reds ≤ 2:
          → **blue** (blue 59%, yellow 36%; n=1801)
        - if own reds > 2:
          → **yellow** (yellow 56%, blue 41%; n=1016)
    - if cheapest yellow price > 2:
      - if cheapest purple price ≤ 8:
        - if cheapest purple price ≤ 2:
          → **blue** (blue 52%, purple 44%; n=1770)
        - if cheapest purple price > 2:
          → **blue** (blue 64%, purple 28%; n=2301)
      - if cheapest purple price > 8:
        - if own greens ≤ 0:
          → **blue** (blue 89%; n=2783)
        - if own greens > 0:
          → **blue** (blue 69%, green 16%; n=644)
  - if own greens > 3:
    - if cheapest green price ≤ 8:
      - if cheapest blue price ≤ 2:
        - if cheapest purple price ≤ 12:
          → **green** (green 47%, blue 36%, purple 14%; n=574)
        - if cheapest purple price > 12:
          → **green** (green 56%, blue 38%; n=600)
      - if cheapest blue price > 2:
        - if cheapest purple price ≤ 10:
          → **green** (green 61%, purple 24%, blue 10%; n=610)
        - if cheapest purple price > 10:
          → **green** (green 76%, blue 12%, yellow 6%; n=848)
    - if cheapest green price > 8:
      - if cheapest blue price ≤ 0:
        → **blue** (blue 78%, purple 10%, yellow 6%; n=702)
      - if cheapest blue price > 0:
        → **blue** (blue 40%, purple 23%, yellow 14%; n=973)
- if cheapest blue price > 14:
  - if cheapest purple price ≤ 12:
    - if cheapest yellow price ≤ 4:
      - if own greens ≤ 2:
        - if cheapest yellow price ≤ 0:
          → **yellow** (yellow 55%, purple 39%; n=2632)
        - if cheapest yellow price > 0:
          → **purple** (purple 55%, yellow 34%; n=1405)
      - if own greens > 2:
        - if cheapest green price ≤ 8:
          → **green** (green 61%, purple 25%, yellow 12%; n=882)
        - if cheapest green price > 8:
          → **purple** (purple 47%, yellow 28%, stage 18%; n=661)
    - if cheapest yellow price > 4:
      - if free chain builds in hand ≤ 0:
        - if stage price ≤ 12:
          → **purple** (purple 53%, stage 32%, red 8%; n=1839)
        - if stage price > 12:
          → **purple** (purple 76%, red 14%, discard 7%; n=2733)
      - if free chain builds in hand > 0:
        - if cheapest red price ≤ 2:
          → **purple** (purple 48%, green 24%, red 15%; n=735)
        - if cheapest red price > 2:
          → **green** (green 70%, purple 27%; n=578)
  - if cheapest purple price > 12:
    - if cheapest yellow price ≤ 4:
      - if own greens ≤ 2:
        - if stage price ≤ 12:
          → **yellow** (yellow 62%, stage 26%, red 10%; n=1334)
        - if stage price > 12:
          → **yellow** (yellow 79%, red 13%, discard 6%; n=2440)
      - if own greens > 2:
        - if cheapest green price ≤ 12:
          → **green** (green 74%, yellow 19%; n=1198)
        - if cheapest green price > 12:
          → **yellow** (yellow 47%, stage 27%, red 17%; n=911)
    - if cheapest yellow price > 4:
      - if stage price ≤ 12:
        - if cheapest green price ≤ 0:
          → **green** (green 65%, stage 28%, red 6%; n=1228)
        - if cheapest green price > 0:
          → **stage** (stage 65%, red 21%, green 8%; n=2446)
      - if stage price > 12:
        - if cheapest red price ≤ 10:
          → **red** (red 58%, discard 26%, green 15%; n=3939)
        - if cheapest red price > 10:
          → **discard** (discard 62%, green 35%; n=1727)

## Caveats

- **Self-play, Day sides.** Unless a table says otherwise, every number is y5
  against copies of itself. Against humans, who are weaker and play differently,
  the best lane shifts (see *Adapting*). The Night and opponent tables come from
  separate 1,500–2,000-deal runs, so their Day baselines differ slightly from
  the main data.
- **End states are partly selection.** "Scientists with 8+ greens win 59 / 61 /
  49 / 38 / 30%" mixes good play with good deals. The decision trees and the
  table of reds by shield gap describe what y5 *does* in a state; the win rates
  of styles describe where its games *end up*.
- **Denial is correlational.** The receiver's lane is its final lane, so a
  scientist downstream is partly one that was passed greens.
- **Styles are rules, not clusters.** [strategy.md](strategy.md) Part 8 used
  k-means and has different shares. The rules here are stable across counts and
  easy to apply at the table.
- **Halikarnassos' discard-pile builds** are left out of the per-age card
  statistics. They are free builds from the discard pile, not picks from the
  hand.
- **The rule bot is small.** One bot with hand-set weights. Its gap to y5 says
  how much the playbook misses, not that 6 points are out of reach.

## Updating and checking this guide

No number in this guide is typed by hand. The scripts live in
[`python/playbook/`](../python/playbook/) and the data in `data/playbook/` (set
`PLAYBOOK_DATA` to use another directory). The raw game records (`*.pkl.gz`,
`*.npz`) are gitignored; the facts, the printouts and `arena-results.txt` are
small and kept. Run everything from `python/` with `PYTHONPATH=.:playbook uv run
python playbook/SCRIPT.py`. The guide's sources are
`python/playbook/doc/part1.md`, `notes.md` (the per-count intros) and `tail.md`,
and `cheat.md` for the cheat sheet; edit those, never the files in `docs/`.

1. **Collect.** Each collector plays y5 (`paths.Y5_PATH`) through
   `benchmark.opponent_agent`. To study another model, for example y5 with
   search on molab, change that one path and rerun.
   - `collect2.py N DEALS day d-N.pkl.gz`: every decision of y5 self-play (3,000
     / 2,000 / 1,500 / 1,200 / 1,000 deals at 3–7p). Most reports read these.
   - `collect.py N DEALS SIDES OPPONENT c-N-SIDES-OPPONENT.pkl.gz`: final
     tableaux only, for Night sides, the double pairs and y5 in one seat against
     `tuned`, `heuristic`, `greedy` or `champion`.
   - `collect_mixed.py N DEALS mixed-N.pkl.gz [random]` and `collect_mixed2.py N
     DEALS mix2-N.pkl.gz` (the 30-agent fully mixed tables).
   - `collect_fit.py N DEALS FIRST_DEAL fit-N.pkl.gz`: every y5 decision with
     the features of each legal move (`pick_features.py`); `fit-N` from deal
     20000, the held-out `fit-hold-N` from deal 30000.
   - `arena_one.py CANDIDATE FIELD PLAYERS DEALS >> arena-results.txt`: one
     rule-bot or agent run against a field. Append, never overwrite;
     `rep_arena.py` reads every line.
2. **Report.** Each `rep_*.py` prints one topic (its docstring says what) and
   saves the numbers the guide quotes as `data/playbook/facts/REPORT.json`
   (`facts.py`). Save the printout as `out-TOPIC.txt` so a later run can be
   diffed against it. `rep_rules.py` holds the numbers behind the thirteen rules
   and the per-count intros.
3. **Regenerate.** `rep_trees.py N > out-trees-N.txt` and `gen_md.py N >
   sec-N.md` (in the data directory) write each count's section; `bt_dump.py`
   refits the card strengths the rule bot uses, and `fit_scorer.py >
   out-fit.txt` refits `FitBot`'s weights (`fit-weights.json`) after either
   changes.
4. **Build.** `gen_doc.py` fills every double-braced expression in the three
   sources from the facts (`fmt.py` has the formatting helpers, `doc_tables.py`
   the tables), reflows the text and writes `docs/play-like-y5.md` and
   `docs/play-like-y5-cheatsheet.md`.
   - A missing fact stops the build and names the report to rerun.
   - Each comparison in the prose ("science scores the most", "below the even
     share") sits next to a `check(condition, "claim")` template that tests it
     on the new data. A failed check stops the build and quotes the claim. Fix
     the sentence, not the check, unless the check was wrong.
   - The build lists every paragraph whose text changed. Reread those: a number
     can move without breaking a check and still change what the sentence should
     say.

Every run is seeded by deal, so the same data reproduces the same guide.
