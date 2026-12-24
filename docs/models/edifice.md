# Edifice: the networks the app plays with

Released 2026-12-24. All runs are on the hub under their names, with the
command, commit and training log. Trained on molab, one RTX Pro 6000.

| | Advisor | People model |
|---|---|---|
| file | `ed2-a/best.pt` | `epf2-a/best.pt` |
| sha256 | `4b0f7e57…` | `07537fb7…` |
| start | B-ref → `aw1-forks` (5.2 h with Carthage) | `pf5-a-bref` |
| commit | ac3c444 | ac3c444 |
| training | 5 h self-play with forks, seed 1 | half A of the train tables, within 15 min |
| job | every seat | the other seats in the search |

**Data.** The advisor saw no human games. The people model is fitted on
`edifice-v2` (snapshot 2026-12-18, converter ac3c444): 3,600 train and 420
validation tables, of which this fit reads half the train tables. `epf2-b` reads
the other half and plays the opponents in the arenas, with `ed2-b`, trained
from a network that shares no weights with `ed2-a`.

**Search.** The top 8 moves over 256 worlds; the pick must beat the network's
own first move at z > 1. The other seats play `epf2-a@1^0.05:ed2-a`.

**Results** (EXPERIMENTS.md, 2026-12-23), with search against the planning
field; strength 50 is the average seat:

| players | strength | wins | points | the field's points | aw1-forks, the start |
|---|---|---|---|---|---|
| 3 | 75.5 | 62.5% | 55.4 | 48.1 | |
| 4 | 70.9 | 48.4% | 56.7 | 50.3 | 65.6 |
| 5 | 65.0 | 33.1% | 59.0 | 53.8 | |
| 6 | 63.8 | 30.9% | 58.1 | 53.7 | |
| 7 | 64.7 | 26.9% | 56.9 | 52.1 | 55.6 |

- The people model, on validation: log-loss 0.977, top move 61%.
- **Estimated BGA rating: 1847 [1783, 1909]**, from 420 validation tables, where
  the people themselves rate 1586. The seats with Carthage or Ur: 1869
  [1789, 1952].

**Test set:** not evaluated.

**Known limits**
- The rating is an estimate from people's finished games, checked on simulated
  players only.
- BGA's Edifice tables are nearly all for 4 players (403 of 420 in validation).
  So it is a 4-player rating, and the people model has hardly seen people at the
  other counts.
- The win chances the app shows are calibrated on the base game.
- Leaders with Edifice has no network; the app refuses such a table.
