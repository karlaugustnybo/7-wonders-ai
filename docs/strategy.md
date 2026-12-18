# Strategy and Tactics

What strategy guides and strong human players say about base-game 7 Wonders,
and whether our best agents play that way. Part 1 is the catalogue, Part 2 the
human reference numbers, Part 3 the check against the agents (measured
2026-12-08 with `python -m py7wonders_ml.tactics`).

Most sources describe the **First Edition**; our engine plays the Second
Edition (Day/Night boards, slightly different cards). Treat card-specific
advice as approximate. The 2e Age I dual-resource cards are Tree Farm,
Excavation, Clay Pit, Timber Yard, Forest Cave and Mine.

For a playbook distilled from y5's own games (rules, decision trees and
per-count tables), see [play-like-y5.md](play-like-y5.md).

## Part 1: Catalogue

### Plan and commit

1. **Let the Wonder pick the plan.** Read your board's stage costs and powers
   before the first pick and play toward them: Rhodes military, Babylon,
   Halikarnassos and Ephesos science, Gizah points and wonder stages,
   Olympia blue cards or a free build per age. [MC, CM, BYP]
2. **Commit early to two or three scoring lines**, keep a fallback, and read
   the table: cards that come back around signal no competition, and
   neighbours' resources reveal their plans. [MC, BYP]
3. **Every card should score now, score later, or deny points.** [BYP]
4. **Benchmarks:** a scoring card is worth about 2.5 points in Age I, 4 in
   Age II, 6.5 in Age III. Plan for 60+ points to win (BGA winners average
   60.6). [CM, BYP]

### Resources and trade

5. **Take an Age I dual-resource card early**; they are usually gone after the
   second pick. Science players can rank them lower. [CM, MC]
6. **Resource count:** guides say 3–4 resource cards in Age I and 6–7 by the
   end of Age II, one of each grey and two of most browns. You need *access*
   to every resource, not production. [CM, MC]
7. **Don't overproduce.** Top BGA players lose more often when their raw
   materials are above the third quartile; buying a resource beats spending a
   pick on it. [SBG]
8. **Player count changes scarcity:** browns are scarcest at 3p and 7p, greys
   at 4p. At 3p and 7p build your own browns; at 4–5p trade. [BYP, MC]
9. **Take a Trading Post or Marketplace in Age I** towards the neighbour with
   resources; it halves trade costs and chains into a free Forum or
   Caravansery in Age II. [MC, CM, BYP]
10. **Who to pay:** pay the struggling neighbour, never the leader or a
    science player; if equal, pay the poorer one. [MC, CM]

### Coins

11. **Don't buy in Age I** unless you hold a trading post, and enter Age II
    with some coins. [MC, CM]
12. **Discard the last Age I card for 3 coins** if you are short. [CM, MC]
13. **Then spend:** "no one ever wins with money". [CM] The BGA data does
    not back it: top players who end with above-average coins win 36% at 3p
    (base 33%) and at or above base at 4–7p too (Part 6). [SBG, DM]

### Military

14. **Stay competitive; losing every war costs ~6 points** (top players with
    0 shields lose 5.83). One Age I shield halves that. [SBG, MC] Among top
    players it is the half-hearted fighter who loses: seats with 1+ red but
    below-average military win 24% at 3p (lose 76%), while seats with no red
    at all win 33%, the base rate. Opting out costs more at 5–7p (Part 6).
15. **Win by exactly enough.** Winning by one shield pays the same as by
    many; the sweet spot among top players is ~7 shields. [SBG, MC]
16. **Military pays most at 3p**, where you fight everyone and each win also
    takes points from a rival; it is weaker at 6–7p. [BYP, CM]
17. **Signal early, avoid arms races, drop out of a race you can't win.**
    Building military early in an age deters competitors. [MC, BYP]
18. **Late surge:** with no military, play a red card on the last picks of
    Age III to pass a neighbour sitting at 1–2 shields. [BYP]
19. **Age II matters:** among top-BGA winners, 13 and 15 military points
    are rare because both need an Age II loss. [SBG]

### Science

20. **All or nothing.** One green card is a point; science pays only in
    volume (2 full sets = 26 points, 3 = 48). Go hard or not at all. [CM, BYP]
21. **Start in Age I with two greens** (each needs one grey) and chain into
    Age II; abandon science if you get only one in Age I, if rivals chase it,
    or if it gets hate-drafted. [MC, CM]
22. **"Mad scientist":** among top BGA players, winners with above-average
    science build below-average everything else (raw materials, military,
    commerce, blue, guilds) and lean on chains. Only Halikarnassos B,
    Babylon B and Ephesos B are viable science boards. [SBG]

### Denial and discards

23. **Hate-draft only a strong science player**, not routinely. Denial pays
    most at 3p and in Age III; bury the card under a wonder stage or discard
    it. [CM, MC, BYP]
24. **In Age III, take the card with the best net value** (your gain plus the
    next holder's loss). [CM]
25. **Bury key guilds** (e.g. Scientists Guild against a science player). [BYP]
26. **Discards are rare at the top:** 0.71 per game among top BGA players. [SBG]

### Wonder and guilds

27. **About one wonder stage per age**, and keep a stage open late in Age III
    for a dead card. [BYP, CM]
28. **Guilds pay when neighbours specialise** (Spies vs military, Philosophers
    vs science) and when your own city is complete (Builders, Decorators). [BYP, MC]

### Blue

29. **Blue is the baseline**, taken when nothing scores more; chains such as
    Altar → Temple → Pantheon make it cheap. Don't go all-in on blue. [CM, MC]

## Part 2: Top human players

From Ruiz et al. ([SBG]): 4,566 three-player games of the top five BGA players
(March 2020, First Edition, 88% B sides). Per player per game:

| | mean | | mean |
|---|---|---|---|
| total | 53.8 | wonder stages | 2.57 |
| civilian points | 15.6 | chain builds | 2.69 |
| military victory / defeat | +8.1 / −2.6 | discards | 0.71 |
| science points | 11.9 (median 1, Q3 21) | coins paid to neighbours | 9.87 |
| treasury points | 3.6 | shields | 4.66 |
| wonder points | 6.9 | blue / green / red / yellow cards | 3.2 / 2.6 / 2.3 / 2.4 |
| yellow + guild points | 10.3 | brown / grey / guild cards | 2.6 / 1.0 / 1.2 |

Winners cluster into two profiles: military-driven (72% of winners: civilian,
guilds and ~13% of points from military) and mad scientists (28%, ~42% of
points from science).

## Part 3: Do our agents play like this?

Self-play tables (the agent in every seat, so every seat is a game among
equals), on the strength arena's held-out deals, Day boards. **y5** is the best
network (`checkpoints_hub/y5-heavy-forks/best.pt`); the champion
(`bench/champion.pt`) plays almost the same on every row, so it is not
listed. **tuned** is the CEM-tuned heuristic the networks were first imitated
from. 3p: 400 games; 7p: 100 games.

| | y5 3p | y5 7p | tuned 3p | tuned 7p | BGA top 3p |
|---|---|---|---|---|---|
| points (winner) | 56.2 (61.8) | 56.5 (67.4) | 51.3 | 48.2 | 53.8 (~60) |
| civilian / science / military | 15.4 / 13.3 / 5.6 | 15.4 / 11.6 / 5.7 | 18.4 / 15.0 / 5.1 | 16.4 / 10.9 / 5.2 | 15.6 / 11.9 / 5.6 |
| yellow+guild / wonder / coins | 10.3 / 8.1 / 3.6 | 11.0 / 7.8 / 5.0 | 6.3 / 4.1 / 2.5 | 7.6 / 3.7 / 4.4 | 10.3 / 6.9 / 3.6 |
| wonder stages | 2.50 | 2.41 | 1.42 | 1.28 | 2.57 |
| chain builds | 2.60 | 2.32 | 3.98 | 3.08 | 2.69 |
| discards | 0.74 | 0.73 | 0.47 | 0.52 | 0.71 |
| coins paid to neighbours | 9.7 | 11.9 | 15.6 | 16.9 | 9.87 |
| brown / grey cards | 2.45 / 0.88 | 2.31 / 0.90 | 2.24 / 1.48 | 2.24 / 1.28 | 2.6 / 1.0 |

**The headline: at 3p y5's averages are almost the top-BGA averages**, row for
row (treasury 3.55 vs 3.60, discards 0.74 vs 0.71, coins paid 9.7 vs 9.87,
chains 2.60 vs 2.69, stages 2.50 vs 2.57). `tuned` is far off on the same rows
(it overbuys, under-builds wonders and over-chains). PPO moved the networks from
the heuristic's profile to the human experts' profile without ever seeing a
human game.

### Tactic by tactic (y5)

| # | Tactic | Verdict | Evidence (3p / 7p) |
|---|---|---|---|
| 1, 22 | Wonder picks the plan | **Yes, strongly** | Military by board: Rhodes 12.9, Olympia 10.6, Gizah 8.1 vs Babylon 1.2, Halikarnassos 0.9. Science: Babylon 28.5, Halikarnassos 23.1, Ephesos 20.2 vs ≤2.4 on the military boards. Gizah earns the most wonder points (12.2), as BGA's Gizah A (12.3). |
| 5 | Dual card by pick 2 | **Yes** | Takes one on 85% / 82% of picks 1–2 where one is buildable (tuned 3%). |
| 6 | 3–4 resources in Age I, 6–7 by Age II | **No, and neither do top humans** | 2.5 in Age I, 3.3 by end of Age II. Top BGA players build 3.6 resource cards *all game*; the guides overstate this. |
| 7 | Don't overproduce | Yes at 3p | Seats above the brown Q3 win 30% (base 33%); 7p 21% (base 14%), where browns are scarcer (tactic 8). |
| 9 | Age I trading post | **Yes** | 62% / 41% of seats (tuned 25% / 21%). |
| 11 | Don't buy in Age I | **Yes** | 0.42 / 0.74 coins paid to neighbours in Age I (tuned 1.7 / 1.5). |
| 12 | Sell the last Age I card | Sometimes | 8% / 10% of Age I last picks (tuned 1%). |
| 13 | Spend, don't hoard | Same as humans | Ends with 11.7 / 16.1 coins; above-average coins win 38% / 18% (base 33% / 14%). Top humans with above-average coins also win at or above base (36% / 14%), so neither population is punished for coins. Treasury points 3.6 / 5.0 vs humans 3.6 / 4.5. |
| 14 | Stay competitive in war | **No: it opts out more** | 20% of seats build no red card (top humans 12%, tuned 2%). Those seats win 47% at 3p and 13% at 7p (base 33% / 14%); human no-red seats win 33% / 12%. They are the science seats. The 76% losing figure is humans with some but below-average military. |
| 15 | Win by exactly enough | Partly | Age I: 93% of double wins by the minimum. Age III: only 23% / 20% are minimal and 29% / 43% overshoot by 3+ (tuned overshoots less). |
| 16 | Military pays most at 3p | Not visible | Red-heavy seats win at base rate in both counts. |
| 17 | Drop out of a lost race | **Yes** | Seats that lost both Age II wars build 0.40 / 0.63 reds in Age III (tuned 0.93 / 1.42). |
| 19 | Age II wars decided | Yes | Ties: 6% in Age II vs 16% / 27% in Age I. |
| 20 | Science all or nothing | **Yes, more than humans** | Greens per seat 0 / 1 / 2–3 / 4+: 57% / 2% / 4% / 36% (tuned 12% / 8% / 31% / 50%). Dabblers (1–3) win 19% / 4%. |
| 21 | Two greens in Age I | Yes | Seats ending with 4+ greens built 2.05 / 1.83 in Age I; they average 36 / 34 science points with 1.5 full sets. |
| 22 | Mad scientist exists | **Yes, more common** | 24% / 21% of seats score 30+ science points (tuned 12% / 6%). |
| 23 | Hate-draft a science player | **Yes, and by burying** | Science player next in line, green in hand, passer not in science: removes a green 49% of the time in Age II, almost all by wonder stage or discard (46%). Baseline with no science player downstream: 20%, mostly by building it. Greens are the most-buried colour at 3p (29% of burials and discards). `tuned` never buries for denial (3%). |
| 23 | Denial strongest in Age III | **No** | Age III: 14% / 8%. The networks deny in Age II, when the science player is still building sets. |
| 26 | Discard rarely | Yes | 0.74 / 0.73 per game, as top humans. |
| 27 | One stage per age | **No: Age II-heavy** | Stages by age 0.14 / 1.83 / 0.52 (3p). It skips Age I stages, then builds most stages in Age II. |
| 27 | Stage for a dead last card | Yes | 28% / 30% of last picks go to a stage (tuned 20% / 17%). |

### What differs from the books

- **Science is more polarised than among humans.** Humans' median science
  score is 1 with Q3 21; y5's median is 0 with Q3 26 (3p) / 25 (7p). It almost never dabbles.
- **No-military seats are fine, as for top humans.** The guides' strongest
  rule (always fight) holds for neither: human no-red seats win at the base
  rate at 3p, and y5's win above it. y5 just opts out more often (20% of
  seats vs 12%). At 7p no-red and 4+ green seats win at about the base rate
  in both; only dabblers lose.
- **Denial happens in Age II, not Age III,** and it is done by burial, which
  the guides recommend but `tuned` never does.
- **Coins: no difference.** Final treasury matches top humans at 3p (3.6
  points), and in both populations above-average coins win at or above the
  base rate. (An earlier version of this file read the BGA "64% lose" as a
  penalty; it is 36% wins, above the 33% base.)
- **Resources:** the guides' 6–7 resource cards is wrong for strong play;
  both y5 and top humans build about half that.

## Part 4: Why it breaks the rules

Win rates by behaviour mix in the board and the deal. To get at causes,
`tactic_probe.py` replays single decisions. At each spot where y5 departs
from a human rule it snapshots the table and forces the human move instead
(y5's own best-scored move of that kind), then lets y5 finish the game in
every seat. The engine is deterministic, so the two branches share the deal
and the future hands. The table gives the forced move minus y5's move for the
probed seat: rank score ×100 (share of opponents beaten), points, and the
categories that moved. **Control** forces y5's second choice of any kind on
turns 2 and 5; it sets the scale for "a slightly worse move".

| Spot (3p, 600 deals) | n | Δ rank ×100 | Δ points | Forced move better | Where the points go |
|---|---|---|---|---|---|
| Control: second choice, Age I / II / III | 3600 each | −4.1 / −4.9 / −5.3 | −0.9 / −0.7 / −1.2 | 21% / 11% / 6% | |
| **War:** build the best red, seat ends with no red, Age I | 705 | −17.4 ± 1.8 | −6.3 | 16% | military +7.9, science −14.5 |
| … same, Age II / Age III | 513 / 1190 | −19.3 / −25.7 | −5.9 / −6.2 | 12% / 4% | military +4.0 / +2.3, science −6.4 / −4.5 |
| … seat ends with reds, Age I / II / III | 1730 / 1296 / 4155 | −9.3 / −9.7 / −11.7 | −1.5 / −1.7 / −2.4 | 21% / 17% / 6% | |
| **Deny**, Age II: y5 passed the green on; force a denial | 467 | −5.5 ± 1.8 | −2.1 | 16% | receiver science −5.5 |
| … Age II: y5 denied; force passing it on | 441 | −3.9 ± 1.7 | +0.7 | 16% | receiver science +7.4 |
| … Age III: y5 passed it on; force a denial | 1913 | −11.1 ± 0.7 | −3.0 | 6% | own civilian −2.2, yellow/guild −1.4; receiver science −3.5 |
| … Age III: y5 denied; force passing it on | 285 | −3.0 ± 1.4 | 0.0 | 7% | receiver science +2.6 |
| **Spend:** Age III, 6+ coins, y5 pays nobody; force the best paid build | 3273 | −9.1 ± 0.5 | −1.6 | 5–6% | treasury −0.8, the rest from weaker cards |
| **Early stage:** Age I, a stage is legal but skipped; force it, turns 2–6 | 3143 | −15 → −10 | −1.9 → −1.2 | 15–18% | military −1.3, science −1.5 |
| **Overshoot:** Age III, already ahead of both neighbours, y5 builds a red; force a non-red, lead 1–2 | 197 | −6.2 ± 2.2 | −0.8 | 8% | military −2.4 |
| … lead 3+ | 23 | −4.3 ± 7.6 | −0.7 | 4% | |

7p (150 deals) gives the same signs and similar sizes; the one exception is
Age III denial, where forcing a pass-on is a wash (+0.8 ± 1.5).

These numbers judge y5 against y5: they show its departures are consistent
with how it plays and with how its opponents respond, not that the human rule
is wrong against humans. Every forced move loses more than the control, so
none of the departures is a near-tie the network got wrong by chance.

**Skipping military.** At 3p, 97% of seats that end with no red have 4+
greens: they are the table's one scientist (Part 5). Forcing it to take a red in Age I buys 7.9
military points and costs 14.5 science points: the red takes a pick that
would have built a green or kept a chain alive, and science grows with the
square of the symbols, so one lost green costs more than a won war pays. In
Age III the trade is worse still (−25.7 rank), because the last reds cannot
win a war that was lost in Age II. Seats that do fight also lose from extra
reds (−9 to −12), so y5 is not under-investing in war in general. The human
"76% lose" figure is about seats with some but below-average military, not
seats with none: top humans with no red win 33% at 3p, the base rate. So the
human data agrees that opting out is fine for a scientist; y5 differs only in
doing it more often and winning more when it does.

**Denial in Age II, not Age III.** One denied green is worth more to the
science player's opponent in Age II: passing it on gives the receiver 7.4
science points in Age II but only 2.6 in Age III, because an Age II green
also chains into a free Age III green and leaves more picks to finish sets.
Denial also costs the denier more in Age III, where the alternative cards
are blues and guilds worth 2–3 points more than an Age II card. In Age II,
y5's denials and pass-ons are close to indifferent (−3.9 and −5.5, near the
control), so it denies about half the time; in Age III denial is clearly
wrong for it (−11.1), so it rarely denies. The guides' advice assumes the
last Age III greens complete a set; in y5's games the science player has
usually committed by then and one card changes less.

**Keeping coins.** Buying a card in Age III with 6+ coins loses 9 rank points.
The loss is mostly not the coins (treasury −0.8): the paid card is a worse
card than y5's free one (a chain, its own production, or a stage). It ends
with coins because its best plays are free, not because it saves. At 3p a
coin paid goes to one of the two players it must beat, so buying is dearer
than in a big game.

**No stages in Age I.** Forcing an affordable Age I stage costs 10–15 rank,
two to three times the control, largest on turns 2–4. The lost pick is
science or military tempo in the age where cards are cheapest. Stages wait
for Age II, when a hand has cards y5 would discard anyway.

**Overshooting in Age III.** y5 almost never builds a red when it is already
3+ shields ahead (23 spots in 600 games). The overshoot seen at the end
(29% of double wins by 3+) comes from reds built while the lead is 1–2,
where skipping the red costs 2.4 military points: the neighbours still have
turns to catch up. The final margin looks wasteful only in hindsight.

## Part 5: Tactics y5 uses that the guides don't describe

From `tactics.py` (400 deals at 3p, 100 at 7p):

1. **One scientist per table.** At 3p, 88% of tables have exactly one seat
   with 4+ greens; if seats chose independently at the same rate it would be
   44%. Two scientists at one table happen 10% of the time (25% expected),
   and then each wins 11%; a lone scientist wins 44%. The other two seats
   fight: 52% of tables have two seats with 3+ reds. At 7p science settles
   on two seats (61% of tables, 31% expected). y5 reads its neighbours and
   takes the niche they leave. The guides say "don't fight your neighbour
   for science" but not that a table converges to one scientist.
2. **Resources first, and the two double cards above all.** The first Age I
   pick is a brown 62% and a grey 16–25%. At 3p the deck holds only two
   double-resource cards, Timber Yard (stone or wood) and Clay Pit (clay or
   ore); the other four enter at 4–6 players. They are built 84% and 67% of
   the times they are buildable, more than any other card. Seats that get
   one build 3.1 resource cards; seats that get neither build 1.5, led by
   Lumber Yard (36%) and an Age II double (Foundry 21%, Brickyard 18%).
   Those seats are mostly the scientist (72% have 4+ greens, 5.4 greens on
   average), and they pay for later cards without resources: 1.6 chain
   builds in Age II and 2.4 in Age III (seats with a double: 0.7 / 1.1),
   three times the greys (1.5 vs 0.5) and 0.8 / 1.9 builds per age bought
   from neighbours. They end with fewer coins (8.8 vs 13.3) and win as often
   (33% and 55.6 points vs 34% and 56.2).
   Wood is the single card it takes soonest: Caravansery, the School line,
   several guilds and the wood-cost stages of Gizah, Rhodos, Ephesos and
   Olympia all need it. Babylon, which makes its own wood, builds Lumber Yard
   15% of the time; Gizah, Olympia and Rhodos 45–54%.
3. **Stack symbols rather than complete sets.** Scientists average 3.3 / 2.2
   / 1.6 of their three symbols; only 30% of their science points come from
   sets. The guides teach sets of three.
4. **Caravansery always, Forum often left.** At 3p each card is in the deck
   once. Caravansery is built in 96% of games, Forum in 57%. The guides rate
   them equally. Caravansery costs two wood, the most taken resource after
   the doubles, and gives any raw resource, which the stage costs need.
5. **Commercial cards that pay by count.** Vineyard (free, 1 coin per brown
   card of the seat and its neighbours) is built in 96% of games at 3p, where
   every seat builds browns. Arena (3 coins and 1 point per stage) is built in
   96%; y5 builds 2.5 stages, so it is worth about 5 points. Lighthouse (1
   coin and 1 point per own yellow) is built in 91% of games by seats that end
   with 4.1 yellows on average (all seats 2.4): about 4 coins and 4 points.
   Lighthouse builders win 26% and average 54.6 points (base 33% and 56.2), so
   it is a decent card for a trading seat, not a winning plan. Baths (3 points
   for a stone) is built in 48% of games: it costs an Age I pick, which y5
   spends on resources and greens. The per-pick take rates in
   `tactics.py` compare cards across ages and how long a card circulates;
   they are not a strength ranking.
6. **Age openers.** Age II opens on a yellow 32% of the time: Caravansery
   23%, Vineyard 9%, Forum 1%. Vineyard is built as often as Caravansery
   over Age II (0.32 per seat each), just later. Age III opens on a blue 42% /
   33% or a guild 12% / 20%.
7. **Discards late.** 44% / 56% of discards are in Age III and 45% / 55% on an
   age's last pick, where the card would otherwise go to a neighbour.

## Part 6: Player counts 3–7

Human figures are top BGA players from the SBGames 2019 dataset ([DM]:
about 4,500 / 2,600 / 670 / 230 / 380 games at 3/4/5/6/7p, First Edition).
y5 figures are 400 self-play deals per count. Win rates are against the base
rate 1/n (33 / 25 / 20 / 17 / 14%).

### Averages per seat

| | 3p | 4p | 5p | 6p | 7p |
|---|---|---|---|---|---|
| points, human / y5 | 53.8 / 56.2 | 52.6 / 55.3 | 52.6 / 55.2 | 52.6 / 56.2 | 51.8 / 56.1 |
| winner's points | 59.8 / 61.8 | 60.8 / 63.6 | 62.2 / 65.3 | 63.2 / 66.6 | 63.6 / 67.2 |
| science points | 11.9 / 13.3 | 11.0 / 12.3 | 10.3 / 11.1 | 10.2 / 10.9 | 10.0 / 11.4 |
| civilian points | 15.6 / 15.4 | 13.2 / 14.1 | 13.5 / 13.8 | 13.6 / 14.6 | 14.3 / 15.2 |
| treasury points | 3.6 / 3.6 | 4.1 / 4.1 | 4.4 / 4.8 | 4.4 / 4.9 | 4.5 / 5.0 |
| wonder stages | 2.57 / 2.50 | 2.69 / 2.46 | 2.69 / 2.51 | 2.72 / 2.52 | 2.59 / 2.41 |
| chain builds | 2.69 / 2.60 | 2.12 / 2.21 | 1.96 / 2.00 | 2.22 / 2.21 | 2.29 / 2.27 |
| discards | 0.71 / 0.74 | 0.60 / 0.66 | 0.59 / 0.68 | 0.58 / 0.62 | 0.62 / 0.73 |
| coins paid to neighbours | 9.9 / 9.7 | 10.0 / 10.5 | 10.2 / 10.7 | 9.4 / 10.4 | 10.1 / 11.8 |
| brown cards | 2.58 / 2.45 | 2.99 / 2.84 | 2.90 / 2.73 | 2.78 / 2.58 | 2.53 / 2.33 |

The economy (chains, discards, buying, browns, stages) matches top humans
at every count, as it did at 3p. Human military victory points are flat at
8.0–8.1; y5's net military is flat at 5.6.

### Behaviour and win rate, human / y5

| | 3p | 4p | 5p | 6p | 7p |
|---|---|---|---|---|---|
| seats with no red | 12 / 20% | 12 / 17% | 12 / 18% | 12 / 19% | 12 / 20% |
| … they win | 33 / 47% | 26 / 33% | 18 / 20% | 11 / 14% | 12 / 13% |
| below-average reds (1+ red) win | 24 / 23% | 23 / 29% | 19 / 25% | 15 / 19% | 13 / 17% |
| above-average reds win | 42 / 34% | 27 / 19% | 21 / 16% | 18 / 15% | 15 / 13% |
| 4+ greens win | 33 / 38% | 27 / 37% | 22 / 26% | 15 / 19% | 16 / 15% |
| 1–3 greens (dabblers) win | 26 / 19% | 17 / 8% | 13 / 8% | 11 / 6% | 7 / 7% |
| above-average coins win | 36 / 38% | 27 / 28% | 22 / 25% | 20 / 22% | 14 / 18% |
| browns above Q3 win | 30 / 30% | 21 / 24% | 22 / 30% | 18 / 20% | 12 / 22% |

Among winners:

| | 3p | 4p | 5p | 6p | 7p |
|---|---|---|---|---|---|
| 4+ greens | 33 / 41% | 33 / 51% | 31 / 41% | 25 / 35% | 33 / 34% |
| military victory ≥16 points | 33 / 30% | 31 / 25% | 35 / 34% | 39 / 36% | 41 / 40% |
| above-average reds | 65 / 52% | 56 / 34% | 56 / 34% | 53 / 37% | 56 / 40% |

What holds across counts:

- **Opting out of war pays only at 3–4p,** for both. Human no-red seats fall
  from base (3p) to below it at 6p; y5's fall from well above base to about
  base. y5 opts out more often at every count.
- **The guides' "military matters less at 6–7p" is not in either data set.**
  The share of winners with 16+ military victory points rises from 33% to
  41% (humans) and 30% to 40% (y5).
- **y5 is more science-led than humans, most of all at 4p** (51% of its
  winners are scientists vs 33%), and less military-led at 4–6p (34–37% of
  winners with above-average reds vs 53–56%). By 7p the two profiles meet.
- **Dabbling is worse for y5 than for humans** at every count: a seat with
  1–3 greens wins at under half the base rate from 4p on.
- **Coins and browns are not penalties** at any count, in either data set.

### Niches

y5 seats coordinate on who goes science and who goes war more than chance
would produce (chance = seats choosing independently at the same rate):

- **Scientists (4+ greens):** at 3p exactly one per table at 88% of tables
  (44% by chance). At 4p one at 60% and two at 38%; two at 57% (5p), 72%
  (6p) and 62% (7p, with 3+ at 31%). A lone scientist wins 44 / 60 / 50 /
  34 / 48%; one sharing the table wins 11 / 19 / 18 / 17 / 14%.
- **Soldiers (3+ reds):** two at 52% of 3p tables; three or more at 14 /
  31 / 47 / 73% of 4–7p tables.

### Probes at each count

The Part 4 probes (200 deals at 4–6p, 600 at 3p and 7p) keep their sign at
every count. The cost of each forced move, in rank-score points:

| probe | 3–7p |
|---|---|
| control (second choice) | −2.5 to −5 |
| forced red, seat ends with no red | −11 to −22 |
| forced red, seat that fights | −4.7 to −13; an extra Age I red at 5–7p is about the control |
| forced Age III denial | −11 to −14 |
| Age II denial, either way | about a tie |
| spend coins in Age III | −6 to −9 |
| early Age I wonder stage | −5 to −15, twice the control at 4–7p |
| Age III overshoot avoided, lead 1–2 | −2 to −9 |

Its habits move with the count but keep their shape: denial in Age II at
38–49% of chances vs Age III 7–14%; Age III double wins by 3+ shields
29 / 36 / 34 / 42 / 43%; an Age I trading post 62 / 44 / 32 / 33 / 39%;
a dual resource card on picks 1–2 at 80–86%; stages by age about 0.2 / 1.7
/ 0.5.

### How much the opening decides

`opening_luck` branches each seat 16 times from its own view at a few
points and lets greedy y5 play the copies out. Hands the seat has held stay
real; everything else is re-dealt. The share of win variance that is fixed
at that point is between-group variance over total (rank score in
brackets). "Boards only" branches from a neighbour's view, which re-deals
the seat's own hand too.

| | boards only | first hand seen | after 3 picks | after 6 | after 12 |
|---|---|---|---|---|---|
| 3p | 8% (9) | 7% (10) | 24% (26) | 30% (34) | 58% (64) |
| 4p | 10% (14) | 10% (15) | 30% (39) | 33% (42) | 56% (69) |
| 5p | 12% (16) | 12% (17) | 32% (41) | 34% (44) | 53% (69) |
| 6p | 11% (14) | 10% (15) | 25% (34) | 28% (39) | 49% (67) |
| 7p | 8% (13) | 8% (13) | 21% (31) | 27% (41) | 46% (65) |

The board draw fixes about a tenth of who wins; the opening hand adds
nothing measurable on top. By the end of Age I a quarter to a third is
fixed and half by mid Age III. These are upper bounds on luck: the later
columns also hold the seat's own earlier choices fixed, so they mix skill
already shown with cards dealt. With equal players the rest is decided by
picks still to come.

## Part 7: Roles, double cards and boards

1,000 y5 self-play deals per count. "Rel" is win rate over the base rate
1/n (1.00 = average).

### Every seat picks a lane

Almost every seat ends as a scientist (4+ greens) or a soldier (2+ reds, no
greens):

| | 3p | 4p | 5p | 6p | 7p |
|---|---|---|---|---|---|
| 4+ greens | 35% | 34% | 32% | 31% | 31% |
| … of which no red | 20% | 15% | 14% | 16% | 16% |
| 2+ reds, no green | 56% | 52% | 53% | 52% | 52% |
| neither (≤1 red and ≤3 greens), rel | 3%, 0.52 | 8%, 0.43 | 10%, 0.52 | 12%, 0.61 | 11%, 0.63 |

The remaining 5–7% are soldiers with 1–3 greens. The no-red seats are a subset of the scientists, which is why "no red" and
"4+ greens" percentages overlap rather than add. A seat with 1–3 greens
wins at 0.3–0.8 of base whatever its reds; a soldier almost never takes a
single green.

### A double card makes a soldier

| own Age I doubles | share 3p / 7p | reds | 3+ reds | 4+ greens | rel 3p / 7p |
|---|---|---|---|---|---|
| none | 38 / 33% | 1.1–1.5 | 16–25% | 62–72% | 0.99 / 0.85 |
| one | 58 / 49% | 2.4–2.8 | 48–68% | 16–22% | 0.98 / 0.91 |
| two or more | 4 / 18% | 2.7–3.2 | 54–87% | 0–4% | 1.42 / 1.54 |

Neighbours sort themselves the other way. A seat with no double whose
neighbours both hold one goes science most often (65–75%) and skips red at
39–53%; the double holders fight each other over it. A double holder whose
neighbours have none wins at 1.3–2.4× base (4–7p); one flanked by two
doubles wins at 0.7–0.8× and drifts to science (23%).

### When two neighbours both hold a double

Adjacent seats that both built an Age I double (1,500 deals per count):

| | 3p | 4p | 5p | 6p | 7p |
|---|---|---|---|---|---|
| both military | 62% | 51% | 47% | 44% | 44% |
| one military, one science | 28% | 33% | 31% | 30% | 32% |
| one military, one neither | 7% | 12% | 16% | 21% | 18% |
| both science | 2% | 2% | 2% | 2% | 2% |
| red cards in the pair | 5.6 | 5.4 | 5.3 | 5.0 | 5.2 |

When only one of the two holds a double the pair builds about 4.0 reds,
and the holder is the soldier (66% at 3p, 49–58% at 4–7p) while the
other goes science. So two double holders side by side usually arm against
each other; in about a third of pairs one of them takes science instead.

### Board strength

| | 3p | 4p | 5p | 6p | 7p | mean rel | points |
|---|---|---|---|---|---|---|---|
| Halikarnassos | 1.16 | 1.32 | 1.25 | 1.19 | 1.46 | **1.28** | 57.3 |
| Ephesos | 1.13 | 1.22 | 1.14 | 1.04 | 1.01 | 1.11 | 56.8 |
| Babylon | 0.89 | 1.07 | 1.09 | 1.00 | 0.88 | 0.99 | 55.6 |
| Gizah | 0.94 | 0.84 | 0.84 | 1.19 | 1.01 | 0.96 | 56.2 |
| Alexandria | 1.02 | 1.05 | 0.87 | 0.66 | 1.01 | 0.92 | 55.3 |
| Rhodos | 0.94 | 0.71 | 0.85 | 1.08 | 0.82 | 0.88 | 55.1 |
| Olympia | 0.93 | 0.78 | 0.96 | 0.84 | 0.82 | 0.87 | 54.9 |

One count's rel has a standard error of about 0.07; the mean about 0.03.
Halikarnassos (free builds from the discard pile, mostly greens) is the
best board at every count. The military boards Rhodos and Olympia are the
weakest. The best and worst boards differ by 2.5 points a game, matching
Part 6's finding that the board fixes about a tenth of who wins.

Top BGA players ([DM], First Edition, mostly B sides; wonder IDs mapped to
boards by their score profiles) also find Halikarnassos B the strongest
(1.18–1.64 rel), then Rhodes B (1.17–1.51) and Ephesos B (1.03–1.33), with
Babylon B the weakest (0.57–0.87). Rhodes B is a different board from
Rhodos Day; human A-side Rhodes is weak too (0.33–0.85, though all A sides
lose to B sides in that data).

## Part 8: Night sides, opponents and playstyles

### Day and Night sides

y5 has only trained on Day sides, so its Night play is untrained; the
network sees stage effects, not board names, so it is not blind to them.
With one random side per board (1,500 deals per count), Night seats win
0.99–1.09× base against Day seats; points are equal. Per board, rel win
Day → Night, range over 3–7p:

| board | Day | Night | note |
|---|---|---|---|
| Halikarnassos | 1.02–1.35 | **1.41–2.31** | the strongest seat in the game |
| Rhodos | 0.60–1.15 | 0.98–1.56 | Night equal at 3p, better at 4–7p |
| Gizah | 0.78–1.08 | 1.06–1.23 | Night better; +2 wonder points |
| Ephesos | 0.91–1.34 | 0.82–1.42 | about equal |
| Babylon | 0.83–0.95 | 0.80–1.15 | about equal; Night stages give no points |
| Olympia | 0.72–0.93 | 0.59–0.74 | Night worse |
| Alexandria | 0.68–1.03 | **0.41–0.52** | Night worst, 4–5 points down |

Lanes are the same on all-Night tables (science 33–37%, military 57–61%);
Night tables build about 0.2 fewer stages. Top BGA players ([DM]) play the
First Edition B side 88% of the time, and A-side seats mostly win 0.3–1.1× base
against them; there too Halikarnassos B leads.

### How much the strategy depends on the opponents

y5 in one rotating seat, the other seats played by another agent (2,000
deals per count, Day). "Same lane" compares the same deal and seat with
all-y5 self-play.

| opponents | y5 win, 3p / 5p / 7p | y5 science / military | opponents' science / military | same lane as self-play |
|---|---|---|---|---|
| y5 (self-play) | 34 / 22 / 15%, 56 pts | 32–38% / 56–59% | same | — |
| champion (older network) | 40 / 25 / 18%, 56–57 pts | 34–42% / 53–57% | 28–31% / 59–63% | 78–85% |
| tuned (hand-tuned agent) | 97 / 82 / 72%, 61–65 pts | 6–7% / 90–92% | 44–63% / 29–52% | 60–65% |
| heuristic | 98 / 94 / 88%, 66–70 pts | 17–23% / 77–82% | 27–40% / 26–47% | 68–72% |
| greedy | 100%, 62–67 pts | 11–20% / 79–87% | 0% / 1% | 66–70% |

Chance agreement is 44–57%. Against a table like itself y5 keeps its lane
about 80% of the time; against different players it changes lane in a
third of deals. It takes the lane the table leaves open: `tuned` goes science
at up to 63% of seats, so y5 becomes the soldier at 90%; `greedy` builds no
red, so y5 wins every war cheaply. The double rule survives every opponent
(double → military 67–93%).

### Four playstyles

k-means on each seat's card colours and stages (all counts, Day self-play)
gives four styles that a human can copy. "Rel" is wins over base.

| style | share | rel, pts | cards | typical board | Age I | Age II | Age III |
|---|---|---|---|---|---|---|---|
| **Scientist** | 33% | 1.15, 56.6 | 6.7 green, 1.7 grey, 0.8 red | Halikarnassos, Babylon, Ephesos | grey and green (Scriptorium, Apothecary, Workshop) | 2–3 green, 1–2 stages | 2–3 green, a guild |
| **Guild builder** | 21% | 1.16, 56.7 | 3.7 brown, 2.2 guild, 2.5 red | Alexandria, Olympia, Gizah | 2–3 brown, 1 red | a bit of everything, 2 stages | 2 guilds, blue |
| **Civic soldier** | 23% | 0.92, 55.4 | 5.0 blue, 2.6 red | Rhodos, Gizah | brown, blue (Altar), a red | blue, red | 2–3 big blues (Senate, Town Hall, Palace) |
| **Merchant soldier** | 24% | 0.73, 54.6 | 4.5 yellow, 3.5 red | Olympia, Gizah, Rhodos | brown, red, Tavern | Caravansery, reds, 2 stages | Lighthouse, Arena, a guild |

Which style pays depends on what Age I gave the seat:

| Age I doubles | Scientist | Merchant soldier | Civic soldier | Guild builder |
|---|---|---|---|---|
| none | 68% of seats, **1.19** | 14%, 0.40 | 11%, 0.53 | 8%, 0.64 |
| one | 19%, 1.08 | 29%, 0.72 | 27%, 0.86 | 25%, 1.07 |
| two or more | 3%, 0.84 | 27%, 1.08 | 35%, 1.31 | 36%, **1.63** |

And by board: the scientist wins 1.44× on Halikarnassos and 1.14× on
Babylon and Ephesos, but 0.40–0.55× on Gizah, Olympia and Rhodos, where the
guild builder wins 1.20–1.43×.

A human version:

1. **Read the board.** Halikarnassos, Babylon, Ephesos: plan science.
   Gizah, Olympia, Rhodos: plan resources, then guilds. Alexandria: either.
2. **Count doubles at the end of Age I.** None: go science, take greys and
   greens, skip red. Two or more: you are the builder; take browns, enough
   reds to win your wars, two guilds in Age III. One: fight, and lean
   towards guilds and blues rather than yellows.
3. **Look left and right.** If both neighbours hold doubles, you are the
   scientist. If a neighbour already goes science, don't.
4. **Never dabble.** A seat with 1–3 greens, or a pile of yellows with no
   plan, wins at about half the base rate.

The merchant soldier is what the soldier lane looks like when it lacks
resources: y5 ends there often but it is the weakest style, so a human
should treat it as a fallback rather than a plan. These are end states, so
part of each style's win rate is the deal that allowed it.

## Caveats

- **Search is not measured directly.** The strongest agent is y5 with
  z-gated rollout search; it keeps the network's move on most decisions
  (search_agree 0.91 for z = 2 ExIt labels), so its tactics are mostly
  these. The probe plays the greedy network.
- **Self-play only.** Against weaker tables (tuned, the champion) the
  network may play differently: an earlier network (soup-w2) ceded science
  to `tuned` at 7p (EXPERIMENTS.md #20).
- **Correlations, not causes.** Win rates by behaviour mix in the board and
  the deal (e.g. no-red seats are mostly on science boards).
- **Different games.** BGA data is First Edition, mostly B sides; ours is
  Second Edition Day sides. The 5–7p human samples are small (230–670
  games), so their win rates carry ±3–5 points of noise.
- **Counterfactuals are judged by y5 itself.** Part 4 forces one move and
  lets y5 play out the rest; a better finisher could value the human move
  more. The probe plays the greedy network, one continuation per spot.
- **Not measured:** who to pay (10), the late military surge (18), guild
  choice versus neighbours (25, 28), blue chains (29).

Rerun with:

```sh
cd python && uv run python -m py7wonders_ml.tactics --agent ckpt:PATH --players 3 --deals 400
cd python && uv run python -m py7wonders_ml.tactic_probe --agent ckpt:PATH --players 3 --deals 600
cd python && uv run python -m py7wonders_ml.opening_luck --agent ckpt:PATH --players 3 --tables 300 --worlds 16
```

The Part 6 human figures come from the `7wonders{3..7}players.csv` files in
[DM]: win = `Place` starts with "1st", points = the eight `VP from` columns,
cards from the colour columns, compared with their means and quartiles.

## Sources

- [SBG] Ruiz et al., "Towards playing AIs for 7 Wonders: main patterns and
  strategies for 3-player games", SBGames 2021.
  [PDF](https://www.sbgames.org/proceedings2021/ComputacaoFull/216981.pdf),
  data at github.com/dmag-ufsm/Mining.
- [DM] Assunção et al., "Data mining 7 Wonders, the board game", SBGames
  2019. [PDF](https://www.sbgames.org/sbgames2019/files/papers/ComputacaoShort/196631.pdf),
  data (top BGA players, 3–7p) at [github.com/dmag-ufsm/7wondersDataMinning](https://github.com/dmag-ufsm/7wondersDataMinning).
- [MC] [How to Win 7 Wonders: A Pro Player's Strategy Guide](https://meeplescorner.net/blogs/meeple-musings/how-to-win-7-wonders-a-pro-players-strategy-guide), Meeples Corner.
- [CM] [7 Wonders Strategy Guide](https://cardboardmountain.com/7-wonders-strategy/), Cardboard Mountain.
- [BYP] [7 Wonders: Intermediate Strategy & Gameplay Guide](https://boostyourplay.com/7-wonders-intermediate-strategy-gameplay-guide/), Boost Your Play (BGA score data).
