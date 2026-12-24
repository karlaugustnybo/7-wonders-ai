# Leaders: the networks the app plays with

Released 2026-12-23. All runs are on the hub under their names, with the
command, commit and training log. Trained on molab, one RTX Pro 6000.

| | Advisor | Advisor at Carthage | People model |
|---|---|---|---|
| file | `ld3-forks-a/best.pt` | `ld4-all-a/latest.pt` | `lpf3-a/best.pt` |
| sha256 | `4c3365c0…` | `3bed5806…` | `e92ac3d0…` |
| start | B-ref → `ld1-self` (25 min) → `ld2-self` (5 h) | `ld3-forks-a/latest.pt` | `pf5-a-bref` |
| commit | c47b3c4 | 5d5e452 | 0f433ae |
| training | 5.6 h self-play with forks, seed 4 | 4 h, Carthage dealt too, seed 7 | half A of the train tables, within 15 min |
| job | every seat but Carthage | the user plays Carthage | the other seats in the search |

**Data.** The advisors saw no human games: they learn from self-play, half of
it with the Expert leaders, on both sides of the boards. The people model is
fitted on `leaders-all-v1` (snapshot 2026-12-18, converter 0f433ae): 3,450
train and 420 validation tables, of which this fit reads half the train tables.
`lpf3-b` reads the other half and plays the opponents in the arenas.

**Search.** The top 8 moves over 256 worlds; the pick must beat the network's
own first move at z > 1. The other seats play `lpf3-a@1^0.05:ADVISOR`.

**Results** (EXPERIMENTS.md, 2026-12-23; strength 50 is the average seat):

| check | 3 players | 4 players | 7 players |
|---|---|---|---|
| with search, against the planning field | 77.6, 64.1% wins, 70.2 points (field 61.2) | 74.3, 52.8%, 70.5 (62.5) | 68.9, 31.2%, 71.7 (64.9) |
| no search, at B-ref's table | 72.8 | 67.4 | 69.5 |
| no search, at the imitation network's table | 97.9, 96.1%, 78.3 (52.7) | 94.1, 86.0%, 73.9 (53.1) | 93.9, 78.2%, 75.8 (53.9) |

- The people model, on validation: log-loss 0.987, top move 60.1%.
- **Estimated BGA rating: 1833 [1768, 1897]**, from 419 validation tables,
  where the people themselves rate 1564. By player count from 3 to 7: 1904,
  1863, 1832, 1822, 1770. Carthage's seat alone: 1864 [1783, 1956].
  The 111 tables with Carthage seated, all seats: 1818 [1751, 1885].

**Test set:** not evaluated.

**Known limits**
- The rating is an estimate from people's finished games, checked on simulated
  players only. It leaves out what the app gains in the leader draft.
- The win chances the app shows are calibrated on the base game.
- Five more hours of this recipe were worth about 1 strength, so it has
  levelled off.
- BGA lets a player skip Roma's and Abu Simbel's leader powers; the engine, and
  so the training, does not.
