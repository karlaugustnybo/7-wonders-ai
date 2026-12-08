# Research Notes

Findings from outside work that may shape training or evaluation. Each entry says
what was found, what it means for this project, and whether it is acted on.

## Human game data (checked 2026-12-06)

No public move-by-move dataset of base-game 7 Wonders exists. Board Game Arena
(BGA) holds the most online games, but:

- Its [terms](https://en.boardgamearena.com/legal?section=tosv) forbid obtaining
  user content "using automated methods (such as robots, spiders, etc.)" and any
  substantial extraction from its databases. Scraping replays is out.
- There is no official API or research-data program. The route that remains is
  emailing BGA to ask for anonymized logs for non-commercial research.
- Logs would show only chosen actions. Legal-action sets would have to be
  recovered by replaying through our engine, and BGA may not match our
  Second Edition card data.

Decision: use public aggregate statistics only. Ask BGA for logs only if human
imitation looks worth the work.

## ZeusAI (7 Wonders Duel)

[arXiv 2406.00741](https://arxiv.org/abs/2406.00741), "Learning to Play 7 Wonders
Duel Without Human Supervision". AlphaZero-style MCTS with a 92M-parameter
Transformer, about 420k self-play games, two players, no hidden information.
It does not cover hidden hands, simultaneous picks, or 3-7 players, and it uses
no human game logs. Three ideas transfer as evaluation checks; none is acted on yet.

1. **Sparse reward hides rare strategies.** With win/loss rewards, ZeusAI needed
   about 100k games to discover the science victory. Our risk is related but
   differs in cause: the `tuned` teacher may never play some strategy (heavy
   science, Babylon lines), and PPO started from the imitation checkpoint may never
   find it. Check how often each scoring category decides games for the model
   compared with the teacher.
2. **Compare strategy statistics with strong humans.** The paper checked victory
   types (61.7 / 21.4 / 16.9% civilian / scientific / military for ZeusAI against
   58.0 / 25.6 / 16.4% for strong BGA players) and wonder pick rates against figures
   from a BGA forum post. This is a cheap second signal beside the strength arena:
   does the model play like strong humans, not only beat the teacher?
3. **Seat bias.** In Duel the first player won 66.8% of AI self-play games against
   55.7% in human games, so strong play can magnify a seat advantage. The
   seat-rotated arena already cancels this, so no change is needed. The figures
   are for a two-player game and do not carry over directly to seven seats.

Training details that matter for expert iteration: up to 1,000 MCTS searches
per move in self-play and 5,000 in evaluation, the policy trained on the
search's visit distribution (a soft target), retraining every 3k games on the
latest ~100k, about 420k games in all. The science strategy appeared only
after ~100k games. The paper does not report the network's strength without
search.

Not transferable: the Transformer and their bounded-chance tree (it assumes no
hidden hands). Search at play time did transfer in another form: we now search
with determinized rollouts (z-gated, 4 candidates x 16-256 worlds), IS-MCTS
with value-head leaves, and rollouts cut short by the value head
(`--rollout-depth`). Rollouts beat MCTS here; see EXPERIMENTS.md. Our online
ExIt (4 x 16 hard labels, 25 min to 2 h) did not help; per label it used about
1/60 of ZeusAI's search, one-hot instead of soft targets, and far fewer games,
so it tested short, noisy ExIt rather than ExIt. The value-network minimax
they used to test rule variants is still unused here.

Follow-up (2026-12-08), item 1: the networks do play science. In 3p self-play
y5's winners score 18.7 science points on average and 39% of them take at
least 42% of their points from science (tuned: 33%). Item 2 is answered by
the Bettker et al. comparison below.

## Bettker et al., "Towards playing AIs for 7 Wonders" (SBGames 2021)

[Proceedings PDF](https://www.sbgames.org/proceedings2021/ComputacaoFull/216981.pdf).
Data mining of end-of-game statistics from 4,504 three-player BGA games among
the top five BGA players (2020), First Edition. No move logs and no playing
method, but it is the best public picture of strong 3p human play.

- All players: 53.8 points on average (Q3 59, so ~59 wins); science median 1,
  Q3 21, mean 11.9; civil 15.6, guilds 7.7, net military 5.6, wonder 6.9,
  treasury 3.6, commerce 2.6.
- Winners cluster into two styles (k-means on point shares): "mad scientist"
  (1,270 winners, 28%; ~42% of points from science) and military-driven
  (3,247, 72%; civil, guilds and military, ~2.5% science).
- Science is all-or-nothing and board-restricted: only 3-4 boards are viable
  for it among top players.

Comparison with our networks (2026-12-08, 3p self-play, 1,000 deals each,
Second Edition, guild points counted as commercial):

| | Avg points | Winner avg | Science median / Q3 / mean | Science-led winners (>= 20% from science); their science share |
|---|---|---|---|---|
| Top BGA humans | 53.8 | ~59 | 1 / 21 / 11.9 | 28% (cluster); ~42% |
| y5 | 56.3 | 61.7 | 0 / 28 / 13.5 | 43%; 67% |
| champion | 55.5 | 60.8 | 0 / 28 / 12.9 | 37%; 70% |
| tuned | 51.4 | 58.6 | 16 / 25 / 15.1 | 64%; 46% |

y5's point profile is close to the humans' (civil 15.4 vs 15.6, net military
5.6 vs 5.6, treasury 3.5 vs 3.6; commercial plus guilds 10.2 vs 10.3), with
the same all-or-nothing science, only more of it: more of its winners go for
science, and further (67% of their points against ~42%). Self-play tables
contest science less than humans, who sabotage it by discarding greens. The "networks never play science" worry from
#20 holds only against `tuned`, which contests every green card; against
itself the network splits into the same two winning styles humans use.
Searching y5 plays the same style as greedy y5 (3p, paired on 1,000 deals against the champion: 4 x 16 search changes science by +0.2 ± 0.9 points; 4 x 64 on 300 deals by -2.0 ± 1.6, with military +1.0 ± 0.9), so search finds
better moves within the style rather than a different strategy.

Decision: no science-specific work. Different editions make finer comparisons
unreliable.
