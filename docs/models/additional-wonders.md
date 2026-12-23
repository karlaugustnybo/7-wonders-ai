# BGA's additional wonders (Carthage): the network the app plays with

Released 2026-12-23. For Leaders games with Carthage see `leaders.md`.

| | |
|---|---|
| file | `aw1-forks/best.pt` on the hub, sha256 `7ffa9f20…` |
| start | B-ref (`bref1-forks-a/best.pt`) |
| commit | e03db4c; the command is in the run's `command.txt` |
| training | 5.2 h self-play with forks, Carthage dealt, seed 5, one RTX Pro 6000 |
| job | a base game in which the user plays Carthage; B-ref advises every other seat |
| data | no human games. The other seats in the search are the base game's `pf5-a-bref`, since a fit on `additional-v1` (1,150 train and 130 validation tables) gained next to nothing |

**Search.** As in the base game: the top 8 moves over 256 worlds, z > 1, the
other seats `pf5-a-bref@1^0.05:aw1-forks`.

**Results** (EXPERIMENTS.md, 2026-12-23), against the planning field with search:

| the searcher's seat | players | aw1-forks | B-ref | difference |
|---|---|---|---|---|
| Carthage | 4 | 69.4, 42.6% wins, 57.7 points | 66.4, 38.2%, 57.6 | +3.0 ± 4.6 |
| Carthage | 7 | 64.0, 24.4%, 59.6 | 60.6, 19.8%, 59.2 | +3.4 ± 2.8 |
| any, pooled over 4 and 7 | | | | −0.8 ± 2.0 |

- Carthage pooled: +3.2 ± 2.5.
- Without search it gains 12.0 / 6.8 / 6.9 on the Night side at 3 / 4 / 7
  players, and 5.5 / 0.5 / 3.6 on the Day side.
- **Estimated BGA rating at tables with an additional wonder: 1897
  [1823, 1973]**, from 130 validation tables, where the people themselves rate
  1541. Carthage's seat alone, which this network plays: 1807 [1714, 1907].
- pf5-a-bref on `additional-v1` validation: log-loss 1.000, top move 58.8%.

**Test set:** not evaluated.

**Known limits**
- Searched at 4 and 7 players only; 3, 5 and 6 are assumed alike.
- The rating is an estimate from people's finished games, checked on simulated
  players only.
- Ur, the other additional wonder, needs Edifice and is not played.
