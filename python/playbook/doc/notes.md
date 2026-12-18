@@3
**What's different at 3 players.** Your two neighbours are the whole
table: you fight both opponents, and both of them pass you cards. Three things
follow:

- **Exactly one scientist.** {{ pct(F["rules.sci_tables.1.share"][3]) }} of tables have one scientist, and it
  wins {{ pct(F["rules.sci_table.1.wins"][3]) }} (even 33%, {{ num(F["rules.sci_table.1.points"][3]) }} points). With two, each wins
  {{ pct(F["rules.sci_table.2.wins"][3]) }}. Of the seats with no scientist neighbour,
  {{ pct(F["rules.sci_neighbours.0.Scientist.share"][3]) }} are the scientist themselves. The first seat that shows two
  greens owns science; everyone else stops.
- **Greys before greens.** The scientist's first pick is a grey
  {{ pct(F["rules.sci_open.I.1.grey"][3]) }} of the time ({{ F["rules.sci_open.I.1.top"][3] }} alone {{ pct(F["rules.sci_open.I.1.top.share"][3]) }}) and a green only
  {{ pct(F["rules.sci_open.I.1.green"][3]) }}; its second pick is a grey {{ pct(F["rules.sci_open.I.2.grey"][3]) }} of the time. At 3p every
  hand comes back to you three picks later, so the greens it passed are
  often still there.
- **Double holders fight each other.** With only three seats, two doubles
  are always adjacent. Both fight {{ pct(F["pairs.both_military.share"][3]) }} of the time, and then each wins
  {{ pct(F["pairs.military+military.wins"][3]) }} ({{ num(F["pairs.military+military.points"][3]) }} points); the third seat is the scientist
  {{ pct(F["pairs.military+military.outer_science.share"][3]) }} of the time and wins {{ pct(F["pairs.military+military.outer_science.wins"][3]) }}.
{{ check(F["rules.sci_tables.1.share"][3] > 0.8, "most 3p tables have one scientist") }}
{{ check(F["rules.sci_table.2.wins"][3] < 0.5 * F["rules.sci_table.1.wins"][3], "a second scientist at 3p is a disaster") }}
{{ check(F["rules.sci_open.I.1.grey"][3] > 2 * F["rules.sci_open.I.1.green"][3], "3p scientists open grey, not green") }}

Also at 3p: trading posts are worth it ({{ pct(F["rules.trading_post_I"][3]) }} of seats build one in Age I,
the most of any count), the Theater and West Trading Post rank high for
scientists, and the scientist loses the most to war
({{ sgn(F["rules.military.Scientist"][3]) }} points). **Target 60 points**: 60–64 wins {{ pct(F["rules.band.60-64.wins"][3]) }} of the time.
{{ check(F["rules.trading_post_I"][3] == max(F["rules.trading_post_I"].values()), "3p builds the most trading posts") }}
{{ check(F["rules.military.Scientist"][3] == min(F["rules.military.Scientist"].values()), "the 3p scientist loses the most to war") }}
{{ check({"Theater", "West Trading Post"} <= set(F["cards.I.science.ranked"][3][:8]), "Theater and West Trading Post rank high for 3p scientists") }}

Wheeling is strongest here: {{ pct(F["wheel.all"][3]) }} of the cards you pass come back three
picks later, including {{ pct(F["wheel.II.grey"][3]) }} of Age II greys, {{ pct(F["wheel.III.red"][3]) }} of Age III reds and
{{ pct(F["wheel.I.blue"][3]) }} of Age I blues. The doubles, Caravansery and Pantheon almost never
do ({{ spanpct([F[f"wheel.card.{c}"].get(3) for c in ("Timber Yard", "Clay Pit", "Excavation", "Forest Cave", "Caravansery", "Pantheon")]) }}). At mixed tables (y5 among weaker and stronger agents),
y5's scientists are its weakest style at 3p ({{ pct(F["mixed.3.style.Scientist.wins"]) }} wins, {{ num(F["mixed.3.style.Scientist.points"]) }} points)
and its guild builders the best ({{ pct(F["mixed.3.style.Guild builder.wins"]) }}, {{ num(F["mixed.3.style.Guild builder.points"]) }} points): with one
green-collecting neighbour there is no room for science.
{{ check(F["wheel.all"][3] == max(F["wheel.all"].values()), "wheeling is strongest at 3p") }}
{{ check(F["mixed.3.style.Scientist.wins"] == min(F[f"mixed.3.style.{st}.wins"] for st in STYLES), "scientists are y5's weakest mixed style at 3p") }}
{{ check(F["mixed.3.style.Guild builder.wins"] == max(F[f"mixed.3.style.{st}.wins"] for st in STYLES), "guild builders are y5's best mixed style at 3p") }}

@@4
**What's different at 4 players.** This is science's best count: the lone
scientist wins **{{ pct(F["rules.sci_table.1.wins"][4]) }}** (even 25%; {{ pct(F["rules.sci_tables.1.share"][4]) }} of tables) and scientists
as a whole {{ pct(F["general.Scientist.wins"][4]) }}.
{{ check(F["rules.sci_table.1.wins"][4] == max(v for v in F["rules.sci_table.1.wins"].values() if v is not None), "the lone scientist wins most at 4p") }}

- **Check your neighbours first.** With no scientist next to you, playing
  science wins {{ pct(F["rules.sci_neighbours.0.Scientist.wins"][4]) }}; with one, {{ pct(F["rules.sci_neighbours.1.Scientist.wins"][4]) }}.
- **Merchant soldier is at its worst here** ({{ pct(F["general.Merchant soldier.wins"][4]) }}, {{ num(F["general.Merchant soldier.points"][4]) }} points).
  Without a strong Age I for resources, prefer civic or guilds.
- **Olympia and Rhodos are weak** here ({{ pct(F["rules.board.Olympia.wins"][4]) }} and {{ pct(F["rules.board.Rhodos.wins"][4]) }}).
  Halikarnassos is the best seat ({{ pct(F["rules.board.Halikarnassos.wins"][4]) }}).
- **Age II opens less often with Caravansery** ({{ pct(F["cards.II.first"][4]["Caravansery"]) }}; Brickyard
  {{ pct(F["cards.II.first"][4]["Brickyard"]) }}).
- Age III priorities for soldiers start with {{ ", ".join(F["cards.III.military.ranked"][4][:3]) }}.
- Picks 1–2 come back as picks 5–6 with {{ pct(F["wheel.all"][4]) }} of their cards; Age II
  greys survive {{ pct(F["wheel.II.grey"][4]) }}, Age III reds {{ pct(F["wheel.III.red"][4]) }}, Age III blues only {{ pct(F["wheel.III.blue"][4]) }}.
{{ check(F["general.Merchant soldier.wins"][4] / (1 / 4) == min(F["general.Merchant soldier.wins"][n] * n for n in ALL), "merchant soldier is relatively worst at 4p") }}
{{ check(F["rules.board.Halikarnassos.wins"][4] == max(F[f"rules.board.{b}.wins"][4] for b in T.BOARDS), "Halikarnassos is the best 4p seat") }}
{{ check(all(F[f"rules.board.{b}.wins"][4] < 0.2 for b in ("Olympia", "Rhodos")), "Olympia and Rhodos win below even at 4p") }}
{{ check(F["cards.II.first"][4]["Caravansery"] == min(F["cards.II.first"][n]["Caravansery"] for n in ALL), "4p opens Age II with Caravansery least") }}

**Target 65 points**: 60–64 wins {{ pct(F["rules.band.60-64.wins"][4]) }} of the time, 65–69 wins {{ pct(F["rules.band.65-69.wins"][4]) }}.

@@5
**What's different at 5 players.** 5p is Part 1's reference count: its
cards-per-age table, card priorities and bot ablations are all 5p. Science
is still the best lane ({{ pct(F["general.Scientist.wins"][5]) }} wins, even 20%), and the lone scientist
wins {{ pct(F["rules.sci_table.1.wins"][5]) }}. With two scientist neighbours, a guild builder wins
**{{ pct(F["direction.Guild builder.both.wins"][5]) }}**. {{ pct(F["rules.sci_neighbours.0.seats"][5]) }} of seats have no scientist neighbour; for
them, science ({{ pct(F["rules.sci_neighbours.0.Scientist.wins"][5]) }}) is clearly better than any soldier style
({{ spanpct([F[f"rules.sci_neighbours.0.{st}.wins"][5] for st in ("Civic soldier", "Merchant soldier")]) }}). **Target 65 points**: 65–69 wins {{ pct(F["rules.band.65-69.wins"][5]) }}.
{{ check(all(F["rules.sci_neighbours.0.Scientist.wins"][5] > 2 * F[f"rules.sci_neighbours.0.{st}.wins"][5] for st in ("Civic soldier", "Merchant soldier")), "with no scientist neighbour science beats soldiering at 5p") }}

Only the first hand comes back (as pick 6), with {{ pct(F["wheel.all"][5]) }} of its cards:
Glassworks, Press and Marketplace survive {{ spanpct([F[f"wheel.card.{c}"][5] for c in ("Glassworks", "Press", "Marketplace")]) }} of the time, the
doubles and Pantheon almost never ({{ spanpct([F[f"wheel.card.{c}"].get(5) for c in ("Timber Yard", "Clay Pit", "Excavation", "Forest Cave", "Pantheon")]) }}). At mixed tables y5's guild
builders ({{ pct(F["mixed.5.style.Guild builder.wins"]) }} wins, {{ num(F["mixed.5.style.Guild builder.points"]) }} points) edge its scientists
({{ pct(F["mixed.5.style.Scientist.wins"]) }}, {{ num(F["mixed.5.style.Scientist.points"]) }} points), and its soldiers trail
({{ spanpct([F[f"mixed.5.style.{st}.wins"] for st in ("Civic soldier", "Merchant soldier")]) }}).
{{ check(F["mixed.5.style.Guild builder.wins"] > F["mixed.5.style.Scientist.wins"] > max(F[f"mixed.5.style.{st}.wins"] for st in ("Civic soldier", "Merchant soldier")), "5p mixed: guild builders, then scientists, then soldiers") }}

@@6
**What's different at 6 players.** Big tables have more scientists: two
at {{ pct(F["rules.sci_tables.2.share"][6]) }} of tables, three or more at {{ pct(F["rules.sci_tables.3+.share"][6]) }}. Science falls to
{{ pct(F["general.Scientist.wins"][6]) }} wins (even 17%), and the **guild builder is the best style**
({{ pct(F["general.Guild builder.wins"][6]) }}, {{ num(F["general.Guild builder.points"][6]) }} points).
{{ check(F["general.Guild builder.wins"][6] >= F["general.Scientist.wins"][6], "guild builder is the best 6p style") }}

- **Gizah is a strong seat** at 6p ({{ pct(F["rules.board.Gizah.wins"][6]) }}), the only count where it
  wins clearly more than the even share. It plays guilds and civic, almost
  never science ({{ pct(F["rules.board.Gizah.science"][6]) }}).
- **A lone scientist still wins {{ pct(F["rules.sci_table.1.wins"][6]) }}**, but that happens at only
  {{ pct(F["rules.sci_tables.1.share"][6]) }} of tables. Count the greens your neighbours take in Age I
  before you commit.
- With two scientist neighbours, a guild builder wins **{{ pct(F["direction.Guild builder.both.wins"][6]) }}**.
- The scientist's first Age II pick is a green {{ pct(F["rules.sci_open.II.1.green"][6]) }} of the time, most
  often {{ F["rules.sci_open.II.1.top"][6] }} ({{ pct(F["rules.sci_open.II.1.top.share"][6]) }}). Tree Farm and Mine appear in Age I and are
  taken like the other doubles.
{{ check(F["rules.board.Gizah.wins"][6] > 1.1 / 6 and all(F["rules.board.Gizah.wins"][n] < 1.1 / n for n in (3, 4, 5, 7)), "Gizah is above even only at 6p") }}

**Target 70 points**: 65–69 wins {{ pct(F["rules.band.65-69.wins"][6]) }}, 70–74 wins {{ pct(F["rules.band.70-74.wins"][6]) }}.

@@7
**What's different at 7 players.** Science is crowded:
{{ pct(F["rules.sci_tables.2.share"][7]) }} of tables have two scientists and {{ pct(F["rules.sci_tables.3+.share"][7]) }} three or more, where each
wins {{ pct(F["rules.sci_table.3+.wins"][7]) }} (even 14%). A lone scientist is rare
({{ pct(F["rules.sci_tables.1.share"][7]) }} of tables).

- **Guild builders are the best style** ({{ pct(F["general.Guild builder.wins"][7]) }} wins). With two scientist
  neighbours they win **{{ pct(F["direction.Guild builder.both.wins"][7]) }}**. The top-ranked
  guilds are {{ ", ".join([g.removesuffix(" Guild") for g in F["cards.III.all.ranked"][7] if g.endswith("Guild")][:4]) }}.
- **Halikarnassos is the best seat** ({{ pct(F["rules.board.Halikarnassos.wins"][7]) }}), and on Night
  {{ pct(F["night.night.board.Halikarnassos.wins"][7]) }} (in the separate Night run, against {{ pct(F["night.day.board.Halikarnassos.wins"][7]) }} on Day).
- **Ludus is the soldiers' first Age III card**, then {{ F["cards.III.military.ranked"][7][1] }}.
- Money matters at big tables: 10+ coins after Age II wins
  {{ pct(F["rules.coins_II.10+.wins"][7]) }} against {{ pct(F["rules.coins_II.0-9.wins"][7]) }} with less (at 3p it makes no difference:
  {{ pct(F["rules.coins_II.10+.wins"][3]) }} against {{ pct(F["rules.coins_II.0-9.wins"][3]) }}).
{{ check(all(F["rules.coins_II.10+.wins"][n] > 1.2 * F["rules.coins_II.0-9.wins"][n] for n in (4, 5, 6, 7)), "10+ coins after Age II wins more at 4-7p") }}
{{ check(abs(F["rules.coins_II.10+.wins"][3] - F["rules.coins_II.0-9.wins"][3]) < 0.02, "coins after Age II make no difference at 3p") }}
{{ check(F["general.Guild builder.wins"][7] >= F["general.Scientist.wins"][7], "guild builder is the best 7p style") }}
{{ check(F["rules.board.Halikarnassos.wins"][7] == max(F[f"rules.board.{b}.wins"][7] for b in T.BOARDS), "Halikarnassos is the best 7p seat") }}
{{ check(F["cards.III.military.ranked"][7][0] == "Ludus", "Ludus is the soldiers' first Age III card at 7p") }}
{{ check(F["rules.sci_table.3+.wins"][7] < 1 / 7, "three scientists win below even") }}

**Target 70 points**: 65–69 wins {{ pct(F["rules.band.65-69.wins"][7]) }}, 70–74 wins {{ pct(F["rules.band.70-74.wins"][7]) }}.

Your neighbours' boards matter most at big tables: next to Rhodos you win
{{ pct(F["endcoins.next_to.Rhodos.wins"][7]) }} ({{ sgn(F["endcoins.next_to.Rhodos.military"][7]) }} military points), next to Ephesos {{ pct(F["endcoins.next_to.Ephesos.wins"][7]) }} ({{ sgn(F["endcoins.next_to.Ephesos.military"][7]) }}).
At mixed tables y5's guild builders ({{ pct(F["mixed.7.style.Guild builder.wins"]) }}) and civic soldiers
({{ pct(F["mixed.7.style.Civic soldier.wins"]) }}) do at least as well as its scientists ({{ pct(F["mixed.7.style.Scientist.wins"]) }}); between two
strong neighbours y5 plays science {{ pct(F["mixed.7.pair.strong + strong.science"]) }} of the time and takes only
{{ sgn(F["mixed.7.pair.strong + strong.military"]) }} military points.
{{ check(min(F["mixed.7.style.Guild builder.wins"], F["mixed.7.style.Civic soldier.wins"]) >= F["mixed.7.style.Scientist.wins"], "7p mixed: guild and civic at least match science") }}
