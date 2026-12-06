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

Not transferable: search at play time, the Transformer, and their bounded-chance
tree (it assumes no hidden hands). The value-network minimax used to test rule
variants is an idea for later, since we have no value-based search.
