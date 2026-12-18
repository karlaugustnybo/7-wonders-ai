# Play like y5: cheat sheet

One page from [the full guide](play-like-y5.md); every number is y5 self-play,
3p / 4p / 5p / 6p / 7p where five are given. Even share: 33 / 25 / 20 / 17 / 14%.

**If you remember four things** (points a rule bot loses without each, 5p,
against y5 / `tuned`): value wonder stages
({{ num(-T.gain(F, "NoStage", "PlaybookBot", "y5", 2000)) }} / {{ num(-T.gain(F, "NoStage", "PlaybookBot", "tuned", 2000)) }}), count points in Age III
({{ num(-T.gain(F, "NoPointsIII", "PlaybookBot", "y5", 2000)) }} / {{ num(-T.gain(F, "NoPointsIII", "PlaybookBot", "tuned", 2000)) }}), build browns before reds in Age I
({{ num(-T.gain(F, "NoResource", "PlaybookBot", "y5", 2000)) }} / {{ num(-T.gain(F, "NoResource", "PlaybookBot", "tuned", 2000)) }}), pick a lane
({{ num(-T.gain(F, "NoLane", "PlaybookBot", "y5", 2000)) }} / {{ num(-T.gain(F, "NoLane", "PlaybookBot", "tuned", 2000)) }}). Nothing else is worth a point.

**Before the first pick: choose a lane.**

- Halikarnassos, Ephesos or Babylon with no double in hand → **science**.
  Take a grey or a green.
- Any other board, or a double in hand → **fight**. Take the double, then
  browns and reds.
- Lane choice alone is worth
  {{ num(F["arena.PlaybookBot vs y5 2000.points"][5] - F["arena.NoLane vs y5 2000.points"][5]) }} points a game to a rule bot.

**After Age I: count your greens and doubles.**

| You have | Play | Wins |
|---|---|---|
| 2 greens | scientist; no more reds | {{ pcts(F["rules.greens_I.2.wins"]) }} |
| 3+ greens | scientist | {{ pcts(F["rules.greens_I.3+.wins"]) }} |
| 1 green | **trap**: drop science | {{ pcts(F["rules.greens_I.1.wins"]) }} |
| 2+ doubles | guild builder | {{ pcts(F["rules.doubles_I.2+.Guild builder.wins"]) }} |

{{ check(all(F["rules.greens_I.1.wins"][n] < 1 / n for n in ALL), "one green after Age I wins below even") }}
- Science pays only at 8+ greens: {{ pcts(F["rules.sci_final.8+.wins"]) }}. With 4–6 greens:
  {{ pcts(F["rules.sci_final.4-6.wins"]) }}.
- Don't copy a neighbour. At mixed tables y5 scores
  {{ span([F["mixclust.crowd.0.points"][n] - F["mixclust.crowd.1.points"][n] for n in ODD]) }} points less
  when one neighbour plays its style.
- A guild builder between two scientists wins
  {{ pcts(F["direction.Guild builder.both.wins"]) }}.
{{ check(all(F["mixclust.crowd.1.points"][n] < F["mixclust.crowd.0.points"][n] for n in ODD), "a neighbour in the same style costs points") }}

**Every pick, in order.**

1. A free chain build in your lane.
2. Your lane's best affordable card. In Age I, don't pay neighbours for
   it.
3. Age I, a red or a brown → the brown if it is a double, your first
   brown, or the red needs a neighbour's resources (y5: {{ spanpct(F["brown.y5"]) }} brown overall).
   Otherwise the red.
4. Soldier 1–2 shields behind in Age I → red
   ({{ spanpct(at(F["parts.red.I.-2..-1.military"])) }} of the time). 3+ ahead → no more reds.
5. Last two or three picks of Age II → a stage (the final pick is one
   {{ spanpct([F["cards.II.last"][n]["wonder"] for n in ALL]) }} of the time). Bury the card the next
   player wants.
6. Age III: points. Greens, big blues, guilds that already score, Arena,
   Lighthouse.
7. Nothing useful → stage or discard (3 coins).

**Openings by age.**

- **Age I:** a double or a grey, then your lane's colour.
- **Age II:** Caravansery is the most common first pick, then Stables.
  A scientist opens with Dispensary, Laboratory, School or Library.

**Score targets.**

| | 3p | 4p | 5p | 6p | 7p |
|---|---|---|---|---|---|
| 60–64 wins | {{ pct(F["rules.band.60-64.wins"][3]) }} | {{ pct(F["rules.band.60-64.wins"][4]) }} | {{ pct(F["rules.band.60-64.wins"][5]) }} | {{ pct(F["rules.band.60-64.wins"][6]) }} | {{ pct(F["rules.band.60-64.wins"][7]) }} |
| 65–69 wins | {{ pct(F["rules.band.65-69.wins"][3]) }} | {{ pct(F["rules.band.65-69.wins"][4]) }} | {{ pct(F["rules.band.65-69.wins"][5]) }} | {{ pct(F["rules.band.65-69.wins"][6]) }} | {{ pct(F["rules.band.65-69.wins"][7]) }} |
| 70–74 wins | {{ pct(F["rules.band.70-74.wins"][3]) }} | {{ pct(F["rules.band.70-74.wins"][4]) }} | {{ pct(F["rules.band.70-74.wins"][5]) }} | {{ pct(F["rules.band.70-74.wins"][6]) }} | {{ pct(F["rules.band.70-74.wins"][7]) }} |
