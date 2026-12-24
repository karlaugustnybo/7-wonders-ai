# Experiment backlog (temporary)

Scratch list for waves 4+. Wave 4 screens run 25 minutes from
`hf:soup-w2/best.pt` (the new best, 75.9) with `--eval-every 0`, judged by
`benchmark strength --log` and `compare NAME soup-w2`. Delete this file once
the ideas are resolved.

Status: `todo` → `code` (written, smoke-tested locally) → `queued` → result.

| #  | Experiment | How | Status |
|----|------------|-----|--------|
| 11 | Model soup of the wave-2 runs from r2-d | `soup.py` | **done: 75.9, +1.9 ± 1.6 over s1b-league-aux** |
| 1  | Card memory: the hands this seat held this age, as card embeddings | `--memory` | **s4b: 73.7; -2.2 vs soup, -3.7 vs control (both B stronger)** |
| 4  | Oracle critic (PerfectDou): value head sees all hidden hands in training | `--oracle` | **s4b: 75.7; -0.2 vs soup, -1.6 vs control (n.s.); field +1.9 (A stronger)** |
| 14 | Belief head: predict every hidden hand (aux task; step 1 of learned belief) | `--belief-coef` | **s4b: 74.3; -1.6 vs soup (n.s.), -3.1 vs control; field +2.3 (A stronger)** |
| 2  | Pass gain: what the card would give the next holder | `--pass-gain` | **s4b: 74.7; -1.2 vs soup (n.s.), -2.7 vs control (B stronger)** |
| 7  | Potential-based shaping on running point margin | `--shaping` | **s4b: 77.2; +1.3 vs soup, -0.2 vs control (n.s.); field +2.3 (A stronger)** |
| 9  | R-NaD reward regularisation toward a moving reference | `--rnad` | **s4b: 75.1; -0.8 vs soup (n.s.), -2.3 vs control; field +3.6 (A stronger)** |
| 8  | Go-Exploit restarts from archived mid-game positions | `--restart-share` | **s4b: 72.4; -3.5 vs soup, -5.0 vs control; field -1.8 (n.s.)** |
| 6  | Exploiter: best response to the frozen soup | flags only (stage 2 later) | **s4b: 72.9; -3.0 vs soup, -4.5 vs control (B stronger); field +0.4 (n.s.): found nothing to exploit** |
| 10 | Distil the soup into EntityNet | `imitate --teacher-ckpt --arch entity` | **s4b: 75.2; -0.7 vs soup (n.s.), -2.1 vs control; field +0.6 (n.s.): copies the teacher, no gain** |
| 12 | Distil into a bigger MLP | `imitate --teacher-ckpt --hidden 256 --depth 3` | **s4b: 75.7; -0.2 vs soup, -1.6 vs control, field -0.1 (all n.s.): copies the teacher** |
| 15 | Sequential halving at the Gumbel root | `exit --gumbel --halving` | **s4b-halving (64 rows): 74.6 (3p 70.2% / 57.5 pts, 7p 27.7% / 53.5); -1.3 vs soup (n.s.), -2.8 vs control (B stronger); field -0.1 (n.s.)** |
| 17 | Sampled (not greedy) rollouts | `--rollout-sample` | **s4b: 74.6 (3p 68.5% / 56.5 pts, 7p 28.3% / 53.3); -1.3 vs soup (n.s.), -2.7 vs control; field -1.9 (n.s.)** |
| 13 | Search agent strength vs the champion | `trainer search-arena` | **done: rollouts 3p 81.9 (70.0%, 57.7 pts), 7p 71.8 (33.5%, 54.4); MCTS 32 3p 84.2, 7p 71.7; no search 77.4 / 69.8** |
| 5  | Gumbel ExIt | `exit --gumbel` | **wave 3: 70.9, -5.0 vs soup (10 iterations only)** |
| 18 | All player counts 3–7 | `--players 3,4,5,6,7` | **wave 3: 68.8, -7.1 vs soup** |
| 3  | (merged into 1) | — | — |
| —  | Control: plain PPO from soup-w2, 1,346 iterations | BASE flags | **s4b: 77.4; +1.4 ± 1.8 vs soup (n.s.); field +1.1 (n.s.)** |
| 16 | IS-MCTS: one tree over own moves, fresh world per simulation, value-head leaves | `--mcts SIMS --mcts-c` (exit, search-arena) | **arena, 32 sims: 3p 84.2 (win 73%, 59.3 pts) vs 77.4 without search; 7p 71.7 vs 69.8**; **s4b-exit-mcts (64 sims, 128 rows): 72.8 (3p 65.8% / 57.0 pts, 7p 28.9% / 52.9); -3.1 vs soup, -4.6 vs control (B stronger); search_agree 0.79, gain 0.016: the trained policy did not absorb the search gain in 25 min.** `--mcts-opponents tuned` (Rust agent plays simulated opponents, 2.4x faster at 7p): 3p 84.5, 7p 71.3, same as sampled. **Batch 5: 128 sims barely beat 32 (3p 85.2, 75.4% / 59.0 pts; 7p 71.3, 31.7% / 54.7); c=0.3: 3p 84.9, 7p 72.5 (33.8% / 55.1). s4b-exit-mcts-tuned (64 sims, 512 rows): 73.6 (3p 66.2% / 56.7, 7p 28.1% / 53.3); -2.3 vs soup, -3.8 vs control (B stronger). Verdict: MCTS helps as the playing agent (32 sims is enough), not as a 25-minute ExIt teacher.** |
| 19 | Arena opponents beyond the champion | `strength --suite field` (rival = soup-w2; mixed 7p tables) | **done; soup-w2 = 50, 74.4 on 7p-mixed** |
| 20 | 7p strategy analysis (what the net builds vs tuned) | `python -m py7wonders_ml.strategy` | **done: soup-w2 cedes science to tuned (see below)** |
| 21 | Science niche: does a science specialist beat a table of soup-w2s? | green-logit bias probe (not kept) | **no: +0.0 to -0.4 points** |

Wave 4 (s4-*) is void: molab reports 20 CPUs but has 4, so the worker ran
all 15 entries at once and each iteration took ~14 s instead of ~1 s. It is
rerun as s4b-* in four batches of four (local scheduler); the worker now
defaults to `--slots 4`. Before the rerun, `VecEnv.observe` got 27% faster
(each seat is encoded once per table, not once per viewer) and the root
heads are vectorised.

#20, soup-w2 vs tuned, 7p, 280 games (per game; candidate vs opponents):
science points 0.6 vs 12.1, green cards 0.2 vs 3.4, commercial+guild
points 19.9 vs 6.7, military 9.3 vs 4.5, wonder 9.0 vs 3.5, total 60.5 vs
47.0. It builds three browns in Age I, pays neighbours half as much, and
almost never chains. At 3p the science gap is 2.1 vs 16.3. The nets did
learn science and then dropped it: the tuned-imitation net (s1b-entity-
imitate) scores 10.9 science points, the champion 1.4, soup-w2 0.6 against
tuned. But against copies of itself soup-w2 scores 10 science points a game
(7p), so it is not blind to science: it leaves greens to a table that
competes for them. #21 confirmed there is no niche: soup-w2 with +1/+2/+4
added to green-build logits, against six soup-w2s, scored 52.9/52.9/52.6 vs
52.9 (280 games each), win 15/14/13% vs 14%.

Field vs standard: the field headline is head-to-head against soup-w2, so
a run fine-tuned from soup-w2 can gain there by exploiting it while losing
against the champion (R-NaD: +3.6 field, -2.3 vs control on standard).
Accept only what holds on both. 4 of 8 batch 1–2 runs are "A stronger" on
field at ~2σ, so expect some to be noise.

Caveats: `--shaping` makes the value head learn rank minus potential, so do
not search with a shaped checkpoint's value. `--oracle` models act with the
plain value; `exit` refuses `--oracle`.

## Large run: big-ppo-shaping (2026-12-07)

Plain PPO from soup-w2 with `--shaping 0.5`. Planned for 8 hours; the molab server stopped about 100 minutes in (last sync 06:25 CET), so it ran for about 10,400 iterations. Its best.pt scored **80.3 on the standard suite (3p 75.7% / 59.0 pts, 7p 35.0% / 55.5) and 57.6 on the field suite**. It is significantly stronger than soup-w2 (+4.4 standard, +7.6 field), s4b-control (+3.0 / +6.5) and s4b-shaping (+3.1 / +5.3). Its quick-arena strength was still rising at the last check (74.9 → 83.2), so longer PPO keeps paying off.

## Search and hidden information (2026-12-08, big-ppo-shaping-2 vs champion)

Search arena, one searching seat per table, deals 950M+ (comparable to each other only).

| Agent | 3p | 7p |
|---|---|---|
| greedy (no search) | 53.4 | 52.2 |
| MCTS 128, tuned opponents (x2b) | 56.5 | 51.3 |
| MCTS 128 + oracle (x5a) | 56.6 (38.4% / 56.0 pts) | 53.1 (15.1% / 55.8) |
| MCTS 128, shaped value corrected (x6e) | 56.9 (39.0% / 56.4) | 52.6 (15.7% / 55.8) |
| rollouts 4 x 16, network (x5b) | **62.1** (45.4% / 55.1 pts) | 53.0 (16.4% / 55.1) |
| rollouts + oracle (x5c) | 60.4 (44.0% / 55.1) | 55.0 (18.0% / 55.6) |
| rollouts 4 x 16, z-gated at 2 (x9a) | **67.8** (51.8% / 57.2) | **58.6** (20.7% / 57.1) |
| rollouts 2 x 32, ungated (x9c) | 66.0 (49.2% / 57.1) | 57.8 (18.2% / 56.9) |
| rollouts 4 x 16, z-gated at 1 (x9d) | **68.0** (50.9% / 57.0) | **60.3** (22.1% / 57.3) |
| x8a network, rollouts 4 x 16, z-gated at 1 (y2) | **69.8** (54.2% / 57.3) | **60.4** (22.2% / 57.3) |
| x8a network, rollouts 4 x 32, z-gated at 1 (y6) | **71.2** (55.9% / 57.4) | **61.8** (24.2% / 57.7) |
| y5 network, rollouts 4 x 16, z-gated at 1 (y7) | 69.2 (54.0% / 57.3) | 59.7 (21.4% / 57.2) |
| y5 network, rollouts 4 x 32, z-gated at 1, 7p only (y8) | - | **62.1** (23.6% / 57.9) |
| y5 network, rollouts 4 x 16, adaptive up to 128 worlds on close calls (y11) | 69.7 (54.4% / 57.3) | **63.0** (23.9% / 58.2) |
| y5 network, rollouts 4 x 256, reference, 320 tables (y10) | **74.7** (60.9% / 57.7) | **64.0** (24.7% / 58.3) |
| y5 picks, 64-wide distillation (y13) plays the rollouts, 4 x 16 (y15) | 68.7 (52.3% / 56.9) | 60.0 (20.5% / 57.1) |
| y5 picks, 32-wide distillation (y14) plays the rollouts, 4 x 16 (y16) | 70.5 (54.8% / 57.3) | 57.9 (18.8% / 56.6) |

Oracle minus normal rollouts, paired on the same deals: 3p -1.7 ± 2.2, 7p +2.1 ± 1.7. Seeing every hidden hand is worth about 2 rank points at 7p and nothing at 3p, so hidden information is not what limits play. Rollout search beats MCTS by 5.6 at 3p. One suspect: the shaped value head (it predicts rank - 0.5 x margin; fixed in bc65a48, rerun as x6e).

- x9a contradicts the gate simulation: z = 2 lifted 3p rollout search from 62.1 to 67.8 (+14.4 over greedy). The simulation compared only the top two moves; with four candidates, plain argmax over 16 worlds picks low-prior moves that were lucky (winner's curse), and the gate removes those. Sweep queued: z = 1 (x9d), z = 3 (x9e), and ungated 2 x 32 (x9c).
- Paired on the same 1920 deals, gated minus ungated rollouts (x9a - x5b): 3p **+5.8 ± 2.1**, 7p **+5.7 ± 1.6** (about +2 points per game). Over greedy that is +14.4 / +6.4. This is the strongest agent so far; it should replace MCTS as the play-time search.
- Same budget, two candidates and 32 worlds (x9c) nearly matches the gate: x9c - x5b +4.0 ± 2.1 (3p) / +4.9 ± 1.6 (7p); x9a - x9c +1.8 ± 2.0 / +0.8 ± 1.5, not significant. Both fixes work by cutting how often a noisy estimate overturns the policy, so the problem was winner's curse among noisy candidates, not missing candidates.
- Gate sweep (paired, same deals): z = 1 minus z = 2 is +0.2 ± 1.7 (3p) / **+1.7 ± 1.3 (7p)**; z = 1 minus ungated is +6.0 ± 2.0 / +7.4 ± 1.6. z = 1 is the best setting so far: +14.6 (3p) / +8.1 (7p) over greedy.
- A better network under the same search (y2 = x8a, x9d = bps2), paired: +1.7 ± 2.0 (3p) / +0.1 ± 1.5 (7p). x8a's +2.2 standard gain mostly washes out once the search corrects the moves it would have fixed.
- Doubling worlds to 32 (y6 - y2, paired): +1.5 ± 1.9 (3p) / **+1.5 ± 1.4 (7p)**, about +0.1 / +0.4 points per game for twice the compute. Search is near its returns plateau at 16 worlds; 32 is worth it only where time allows.
- The best network under the same search (y7 = y5, y2 = x8a, x9d = bps2), paired: y7 - y2 -0.5 ± 2.0 / -0.6 ± 1.5; y7 - x9d +1.2 ± 2.1 / -0.6 ± 1.5. Network gains of +2.7 standard points (bps2 to y5) vanish under search: rollouts dominate the decision, so better play now has to come from the search itself (more worlds, better-sampled worlds).
- 32 worlds on y5 (y8 - y7, paired, 7p): **+2.4 ± 1.4**, +0.6 points per game; y8 - y6 (x8a, 32 worlds) +0.3 ± 1.4. At 7p worlds buy strength, so search speed is strength.
- 256 worlds at 3p (y10 - y7, paired, first 320 tables): **+6.5 ± 4.7**, +0.6 points per game. Rollout noise still limits search at 16 worlds, so cheaper rollouts (more worlds per second) are the lever.
- Adaptive worlds (y11, 16 up to 128 on rows within |z| < 2): y11 - y7 +1.9 ± 3.1 (n.s.), y10 - y11 +3.8 ± 4.1 (n.s.). It spends its extra worlds on rows that stay undecided and misses most of what uniform 256 worlds gain: the calls that matter are not only the ones that look close after 16 worlds.
- At 7p adaptive pays: y11 - y7 **+5.9 ± 2.4**, +1.7 points per game; y11 - y8 (32 fixed) +2.2 ± 2.2. It is not cheap: per table (molab, shared) y7 0.56 s, y8 1.19 s, y11 3.3 s at 7p; at 3p y7 0.20 s, y11 1.14 s, y10 3.7 s. Not compute-matched against fixed worlds yet.
- 256 worlds at 7p (y10 - y7, first 320 tables): **+5.0 ± 3.4**, +1.2 points per game; y10 - y11 at 7p +0.0 ± 3.1. At 7p adaptive search matches 256 fixed worlds at about a third of the time (3.3 s vs 9.5 s per table); at 3p it does not.
- Small rollout networks: y5 distilled for 25 min into 64-wide/1-layer (44k params, agrees with y5 on 88.7% of moves, quick 50.4) and 32-wide/1-layer (21k params, 85.0%, quick 51.2; y5 quick 56.1). As rollout players under y5's search they lose nothing: y15 - y7 +0.9 ± 3.6 / +2.9 ± 2.6, y16 - y7 +2.7 ± 3.4 / +0.9 ± 2.6 (3p / 7p). A weaker greedy player still gives good rollout values. On molab's GPU this saves little time (the forward is ~10%); it matters for CPU or in-engine rollouts.
- Speed: y17 replays y12 (same tables, same 61.9) in 111 s instead of 152 s (1.37x) after the zero-copy observe, greedy argmax and allocation-free canonical payments. observe still takes 85 of 111 s, about 3.6 us per row on shared molab against 0.52 locally.
- With `--threads 4` and molab otherwise idle (y18, same games, same 61.9): **50 s, 3.0x y12**. observe 24 s, step 11.3 s (no faster than with 1 thread: 10.7 s; locally 2 threads give 1.4x, so suspect glibc allocator contention, unmeasured), tensor `.to` 6.1 s over 14k calls, the rest ~9 s. Fixing step and batching the transfers would make about 4x; 10x needs observe itself much cheaper (a cheaper feature set for rollouts, or fewer rollout steps).

### PPO's signal (local measurements, big-ppo-shaping-2, 64 tables x 8 forks)

- bps2 trained with `--self-play-share 0.25` and no `--opponent`, so 75% of tables seated one learner among tuned bots. From the deal it beats them 499 of 512 times at 3p: those games carry almost no signal.
- Its value head cannot tell those tables from self-play: at the deal it predicts 0.74 (3p) / 0.67 (7p) where self-play averages 0.51 / 0.47, worse than a constant baseline. It calibrates after Age I (0.50 vs 0.57).
- Forking a self-play position 8 ways (real hands, shared future decks) and subtracting the siblings' mean leaves residual variance 0.136 / 0.072 / 0.027 at the start of Age I / II / III (3p), against 0.221 / 0.139 / 0.085 for rank - V. At 7p: 0.081 / 0.053 / 0.015 vs 0.133 / 0.084 / 0.060. A same-position group baseline would cut PPO's noise 2-4x for later-age decisions.
- Test queued: x7a self-play only, x7b half self-play and half vs the champion, x7c control (bps2's flags), 100 min each from bps2.

### Are close calls ties? (tie probe, x6a / x6b, big-ppo-shaping-2 self-play)

Each probed decision plays the policy's top two moves on in the same 256 worlds (network greedy after), 1000 decisions per row. "Close" = top-2 logit gap < 1.0, which is about 10% of decisions. "Decided" = the paired difference has |z| > 2 (4.6% by chance). Differences in rank points.

| | true gap rms | decided | top better | second better |
|---|---|---|---|---|
| 3p close | 14.2 | 39.4% | 20.0% | 19.4% |
| 3p any | 19.1 | 52.5% | 39.0% | 13.5% |
| 7p close | 5.1 | 39.3% | 20.3% | 19.0% |
| 7p any | 9.1 | 61.3% | 49.9% | 11.4% |
| 3p close, oracle worlds | 16.3 | 41.9% | 21.9% | 20.0% |
| 7p close, oracle worlds | 9.6 | 41.9% | 20.6% | 21.3% |

- Close calls are not ties: 4 in 10 have a clear winner, and the policy picks it half the time. It is coin-flipping real decisions.
- The larger loss is outside close calls: on 11-14% of all decisions the second move is clearly better than the one the policy is sure of.
- Seeing the real hands barely changes this, so the gap is in the policy's judgment, not in hidden information.
- The signal exists but needs many shared worlds to resolve: per-decision se about 1.5 rank points at 256 worlds, so about 6 at 16. PPO's single noisy return per move cannot resolve it. Next: z-gated search (`--search-z`, 256871d) in the arena (x9a vs x5b, same deals) and as ExIt labels (x9b vs x6c); sibling-baseline PPO (`--fork-groups`, b0a5588, x8a vs x7a).
- MCTS's correction for the shaped value (x6e) moved it +0.4 / +1.3, within noise. Shaping is not why MCTS trails rollouts by 5 at 3p.
- Gate calibration (simulated from x6a's means and se, top two moves only, /tmp-script `gate_sim.py`): at 16 worlds plain argmax switches 26% of decisions and is right on 67% of switches (3p; 7p 29% / 61%). z = 2 switches 6% and is right on 97% (7p 3% / 94%). Expected gain per searched decision is highest without the gate (3p +2.3 rank points vs +1.8 at z = 2; 7p +0.5 vs +0.3), so at play time the gate should cost a little: expect x9a slightly below x5b. The gate's case is ExIt's labels, where plain search changes the move on ~40% of searched decisions (x6c search_agree 0.59-0.63) and x6c's first eval fell to 47.8 quick. More worlds help: 64 worlds make plain argmax right on 83% of switches (3p).

### PPO opponents (x7, 100 min each from big-ppo-shaping-2, best.pt by quick arena)

| Run | Standard | Field | vs bps2 standard / field |
|---|---|---|---|
| x7a self-play only (`--self-play-share 1.0`) | 54.2 (3p 36.2% / 56.3 pts, 7p 15.1% / 56.8) | **61.8** (3p 46.3% / 57.0, 7p 19.8% / 56.2) | +0.5 ± 2.1 / **+2.9 ± 2.2** |
| x7b half self-play, half vs champion (stopped at 90 of 100 min) | 53.8 (3p 37.7% / 56.2 pts, 7p 16.7% / 56.4) | 59.1 (3p 42.0% / 56.2, 7p 20.2% / 56.0) | +0.1 ± 2.2 / +0.2 ± 2.2 (x7b - x7c: +0.3 ± 2.2 / +0.3 ± 2.4) |
| x7c control (bps2's flags, 25% self-play) | 53.5 (3p 38.3% / 56.1, 7p 16.3% / 56.1) | 58.7 (3p 43.7% / 56.4, 7p 17.9% / 55.8) | -0.2 ± 2.2 / -0.2 ± 2.4 |

x7a vs x7c: standard +0.7 ± 2.1, field **+3.1 ± 2.3 (A stronger)**. Dropping the tables of one learner among tuned bots helps on field and costs nothing on standard. x7a never met the field rival (soup-w2), so the gain is not exploitation. It runs about half as many iterations per minute (all seats learn, 49k rows vs 20k). Not accepted (standard is a tie), but self-play only should be the default for later PPO.

Playing the champion on half the tables (x7b) gives nothing over the control; self-play only (x7a) is the better use of tables.

### ExIt and oracle distillation (x6c / x6d, 2 h from big-ppo-shaping-2, ungated 4 x 16 labels)

| Run | Standard | Field | vs bps2 (standard) |
|---|---|---|---|
| x6c ExIt | 52.0 (3p 33.3% / 55.0 pts, 7p 16.3% / 56.5) | 59.8 | -1.8 ± 2.2 |
| x6d ExIt, oracle search | 50.4 (3p 31.5% / 54.5, 7p 14.7% / 55.6) | 58.7 | **-3.3 ± 2.3 (bps2 stronger)** |
| x9b ExIt, labels z-gated at 2 (stopped at 89 of 120 min) | 53.5 (3p 37.3% / 55.7, 7p 15.1% / 56.4) | 59.3 | -0.3 ± 2.0 (field +0.4 ± 1.9) |

Oracle vs plain: -1.6 ± 2.1. Distilling an oracle search does not help: the oracle sees hands the student cannot, so its labels are partly unlearnable. Both ExIt runs changed the move on ~37% of searched decisions (search_agree 0.62-0.63), mostly noise per the gate results. x9b runs ExIt with z-gated labels.

Gated labels stop ExIt from hurting (x9b - x6c +1.5 ± 2.2) but it still does not improve on its start: search_agree 0.91, so only 9% of searched decisions get a new label, and those carry ~+0.03 rank each. ExIt at this budget is not worth GPU time; the search's strength stays at play time.

### Sibling-baseline PPO (x8a, `--fork-groups 64 --fork-size 8`, self-play only, 100 min from bps2)

| Run | Standard | Field | vs bps2 standard / field | vs x7a standard / field |
|---|---|---|---|---|
| x8a | **56.0** (3p 37.2% / 56.7 pts, 7p 16.0% / 56.9) | **62.1** (3p 46.5% / 57.0, 7p 21.0% / 56.8) | +2.2 ± 2.2 / **+3.2 ± 2.4** | +1.7 ± 2.1 / +0.3 ± 2.1 |
| y5 from x8a, `--fork-groups 128 --fork-size 16`, 110 min | **56.5** (3p 39.7% / 56.6 pts, 7p 17.3% / 56.9) | **62.5** (3p 46.7% / 57.2, 7p 20.7% / 56.5) | **+2.8 ± 2.2 / +3.6 ± 2.2** | y5 - x8a: +0.6 ± 2.0 / +0.4 ± 2.2 |
| y9 from y5, `--fork-size 32`, 45 min | 55.9 (3p 39.2% / 56.7 pts, 7p 16.3% / 56.9) | 61.8 (3p 47.2% / 57.1, 7p 21.4% / 56.4) | - | y9 - y5: -0.7 ± 1.9 / -0.7 ± 1.8 (n.s.) |
| y1b from x8a, x8a's flags, 125 min | 56.2 (3p 40.2% / 56.8 pts, 7p 17.0% / 56.7) | 59.9 (3p 44.2% / 56.7, 7p 21.0% / 56.3) | **+2.4 ± 2.2** / +1.0 ± 2.4 | y1b - y5: -0.3 ± 2.0 / **-2.6 ± 2.2 (y5 stronger)** |

The best network so far on both suites, though only field is significant against bps2. Forked rows are half of each batch and iterations take 2.2 s against x7a's 1.4 s, so it got about 60% of x7a's updates in the same time. Continued as y1 (from x8a). y4 tests whether the fork baseline lets PPO improve the 512-wide distillation, which plain PPO degraded (x3).

y5 (four times the forked rows, 82% of each batch) is the first network significantly stronger than bps2 on both suites, so it clears the acceptance bar against the previous best. Its gain over x8a is within noise: forks help, more forks help little. Continuing x8a with its own flags (y1b) did no better than x8a, and y5 beats it on field, so the extra forks are what kept improving. y4 (forks on the 512-wide distillation x1) drifted down on quick evals, 53.3 to 49.7, like plain PPO on that network (x3), so width is not the bottleneck PPO can use.

### Offline 256-world labels (ExIt paid once) — planned 2026-12-08

Why: online ExIt (x6c, x9b) failed with 4 x 16 one-hot labels used once. At 16
worlds one decision's estimate has a standard error of ~6 rank points, and
network gains vanish under search, so better play has to come from a network
that has absorbed a *strong* search. ZeusAI used ~60x more search per label,
soft targets and ~420k games. y10 showed 256 worlds resolve calls 16 cannot
(+6.5 at 3p).

How (`trainer label` / `trainer fit`, `offline_exit.py`):

1. **Label** (3p first): y5 plays greedy self-play; every open decision (or
   `--label-share`) is searched with 4 candidates x 256 worlds. Each shard
   stores the position, each candidate's mean rank score, its paired z
   against the top move, the game's outcome and a game id. One shard per
   15 min, mirrored to HF.
2. **Fit** from y5 on all shards, several epochs (the dataset is reused, not
   thrown away after one step). Policy target: y5's own distribution with
   the candidates' mass reweighted by `prior x exp(1.7 z)`, so undecided calls
   leave the policy alone and only resolved ones move it. Value target: the
   top move's mean over 256 worlds. Every 10th game is held out; the log
   reports held-out loss, agreement with the search's pick and value error.
   best.pt by held-out search gain (the search's mean for the network's move
   minus the prior top move's), since a quick arena swings ~3 between epochs.

Cost sketch: y10 ran 3.7 s per 3p table on shared molab, ~0.2 s per searched
decision; with `--threads 4` alone, ~0.07 s. 90 min gives ~50-80k labels.

Accept if the fitted network beats y5 on standard and field (`compare`), and
check that it still gains under search (y7-style 4 x 16 arena). If labels at
3p help, extend to 7p (where adaptive worlds match 256 at a third the cost).

| Run | What | Result |
|---|---|---|
| z1-label-3p-256 | 4 x 256 labels, 3p, 95 min, `--threads 4` | ~15.8 labels/s; shard 0 (15 min): 14.2k labels, 256 games. Search changes y5's top move on 11.3% of rows, mean \|z\| 3.4 |
| local fit, shard 0 only | 12k train / 1.4k held out, from y5 | Learns the search's corrections but over-generalises: held-out rows the search changed 0% -> 11% (lr 1e-4, 4 ep) / 20% (lr 1e-3, 12 ep; train 49%, memorising); rows it kept 100% -> 97% / 91%. Held-out gain +0.0018 of a 0.021 ceiling; quick 55-59 vs y5 56.1 (noise). Data-bound: wait for all shards |
| z1 final | all 7 shards | 82,304 labels, 1,472 games, 95 min (shard 3 slowed by z4 sharing the CPUs). Search changes y5's move on 11.5% of rows; those changes are confident (86% z > 2, median z 5.5) and large (median +0.13 rank score), spread over the game (Age I/II/III: 11/16/6% of rows changed, 26/39/35% of the gain) |
| z2a-fit-3p | 71k train / 7.9k held out, z-scale 1.7, lr 3e-4, 20 epochs | **No gain.** Held-out gain peaks +0.0005 (ceiling 0.022), agreement 0.881 -> 0.86, quick 53-58. Value MSE 0.047 -> 0.043 |
| z2b-fit-3p-z4 | same, z-scale 4 | **Worse.** Held-out gain -0.0002 to -0.0015, agreement 0.81 -> 0.77 |
| z8-fit-3p-z1z3 | z1 + z3: 354k train / 39k held out (5x z2a), from y5 | **No gain; data is not the bottleneck.** Held-out gain peaks +0.0007 (ceiling 0.0204) vs z2a +0.0005. Agreement 0.908 -> 0.888, value MSE 0.048 -> 0.044. Standard 55.8 (3p 56.8: 38.5% / 56.4 pts; 7p 54.8: 15.6% / 56.7), field 62.1 (3p 46.0% / 57.1; 4p 36.7% / 55.8; 7p 21.0% / 56.5); compare vs y5 -0.7 ± 1.4 / -0.4 ± 1.6, n.s. |

Suites (vs y5: standard 56.5, field 62.5): z2a standard 56.5 (3p 39.3% wins,
56.3 pts; 7p 16.7%, 56.7), compare -0.1 ± 1.7 n.s.; field 59.7, compare
-2.8 ± 1.7, y5 stronger. z2b standard 54.4, -2.1 ± 1.7 y5 stronger; field
60.5, -2.0 ± 1.9 y5 stronger. Not accepted.

Verdict so far: with ~80k labels the policy memorises the search's
corrections without generalising them (train loss falls, held-out flat).
ZeusAI used ~100x more games. z3-label-3p-64 collects ~4x more (cheaper)
labels for one more fit; z5a-d test whether the better value head helps a
value-cut search instead.

Value-cut rollouts (z5a-d, y5 + search vs 2 champions, 3p, 640 tables, 4 x 16,
`--search-z 1`, run concurrently):

| Run | Rollouts | Strength | Wins / points | Seconds |
|---|---|---|---|---|
| z5a | full games | 67.8 ± 2.8 | 50.6% / 57.0 | 109 |
| z5b | cut at 6 steps, y5's value | 68.9 ± 2.9 | 53.3% / 57.2 | 73 |
| z5c | cut at 12 steps, y5's value | 71.9 ± 2.8 | 56.7% / 57.6 | 104 |
| z5d | cut at 6 steps, z2a's value (fit on search means) | 68.8 ± 2.9 | 53.8% / 56.9 | 65 |

± is each run's 95% half-width; a difference between two runs has about
±4.0 (unpaired). Depth 12 minus full is +4.1, at the edge; 12 minus 6 is
+3.0, n.s. A cut can plausibly *help*: at 16 worlds the noisy tail of each
rollout is replaced by the value estimate, with a sweet spot between too
much trust in the value head (6) and too much tail noise (full). Depth 12
saves little time (104 vs 109 s), depth 6 ~1.5x (times rough: runs shared
the machine). Unresolved; needs ~4x the tables. z2a's better value MSE does
not show up as stronger search.

Settled with 2,560 tables (z6a-c, same deals; difference ±2.0):

| Run | Rollouts | Strength | Wins / points | Seconds |
|---|---|---|---|---|
| z6a | full games | 69.6 ± 1.4 | 54.1% / 57.3 | 407 |
| z6b | cut at 6 | 69.2 ± 1.4 | 53.5% / 57.4 | 253 |
| z6c | cut at 12 | 70.4 ± 1.4 | 54.9% / 57.4 | 378 |

Depth 12 minus full +0.8, minus depth 6 +1.2: all n.s. z5c's +4.1 was
noise. A depth-6 cut plays as well as full rollouts at 1.6x the speed, so
it is the cheap setting for labels and play-time search.

Shorter cuts (z7, same setup, 2,560 tables): the value head cannot stand in
for more than the last few steps.

| Cut at | 6 (z6b) | 5 | 4 | 3 | 2 | 1 |
|---|---|---|---|---|---|---|
| Strength | 69.2 | 67.4 | 64.1 | 60.9 | 56.1 | 45.4 |
| Wins / points | 53.5% / 57.4 | 51.4% / 57.3 | 47.3% / 56.8 | 43.0% / 56.5 | 38.7% / 56.3 | 29.0% / 55.0 |
| Seconds | 253 | 220 | 205 | 159 | 129 | 91 |

Depth 6 is the knee. Depth 1 (the value head right after each candidate
move) plays far *worse* than y5 without search (~57 here): the value head
cannot rank moves, the policy can. So search's edge comes from playing the
position out, and a value head trained on outcomes is the weak part of the
network.

### Science and style checks (2026-12-08, 3p)

Self-play, 1,000 deals each, `env.result()` breakdowns (guilds count as
commercial). Winners: average points; share of science-led winners (>= 20%
of points from science) and their science share.

| Agent | All seats avg | Winners avg | Science median / Q3 / mean | Science-led winners |
|---|---|---|---|---|
| y5 | 56.3 | 61.7 | 0 / 28 / 13.5 | 43%, 67% of points |
| champion | 55.5 | 60.8 | 0 / 28 / 12.9 | 37%, 70% |
| tuned | 51.4 | 58.6 | 16 / 25 / 15.1 | 64%, 46% |
| top BGA humans (Bettker 2021, 1st ed.) | 53.8 | ~59 | 1 / 21 / 11.9 | 28%, ~42% |

The network is not missing science: it has the humans' two winning styles,
with more and deeper science (self-play tables contest greens less).

Style under search (searching y5 vs greedy y5 against 2 champions, paired
on the same deals, `search_arena` breakdowns):
- 4 x 16, 1,000 deals: rank +12.4, points +0.58 ± 0.45; science +0.2 ± 0.9,
  wonder +0.3 ± 0.25, every other category within ± 0.1. Same style.
- 4 x 64, 300 deals: rank +16.6, points +1.2 ± 0.8; science -2.0 ± 1.6,
  military +1.0 ± 0.9, wonder +0.7 ± 0.4. If anything, more search leaves
  science slightly *less* often (science-led games 46% to 42%).

So search finds better moves within the same style, not a different
strategy. Training without search against search opponents would face the
same styles, only played better; low priority.

### Overfitting checks: opponents outside the lineage, denial (2026-12-08, local)

Worry: y5 learned tactics that only work against copies of itself. Scratch
scripts in `/tmp/q4/robust` (`robust.py`, `adapt.py`); same deals for every
candidate, seats rotated. "Sampled champion" plays the champion's softmax
(T = 1) instead of its argmax: varied, mistake-prone, human-ish.

Rank / win % / avg points:

| Opponents | tuned | ppo-v1 | champion | rival | y5 |
|---|---|---|---|---|---|
| 3p, 2 sampled champions (500 deals) | 8.8 / 3.3% / 43.4 | 16.2 / 7.3% / 47.1 | 52.1 / 35.3% / 55.9 | 43.1 / 26.9% / 54.2 | **57.0 / 40.7% / 56.8** |
| 3p, 2 tuned | 50.0 / 33.5% / 51.1 | 88.0 / 79.5% / 60.7 | 98.2 / 96.4% / 63.5 | 96.8 / 94.2% / 63.1 | **98.4 / 97.0% / 64.6** |
| 3p, 2 heuristic | 85.3 / 76.7% / 62.7 | 95.6 / 91.9% / 66.3 | 99.3 / 98.5% / 68.0 | 98.6 / 97.3% / 67.8 | **99.3 / 98.6% / 69.6** |
| 3p, 2 greedy | 99.3 / 98.8% / 52.6 | 99.7 / 99.3% / 56.8 | 99.9 / 99.7% / 59.3 | 99.8 / 99.7% / 56.7 | **100 / 99.9% / 61.4** |
| 5p, tuned + heuristic + sampled champ + greedy (200) | 58.8 / 6.2% / 51.1 | 70.4 / 14.8% / 55.1 | 78.1 / 29.7% / 59.6 | 75.4 / 23.2% / 57.7 | **80.3 / 36.7% / 61.5** |

y5 is best against every field, by the most points too.

Denial: 3p against two champions that build every card of one kind they
legally can (+20 on those logits; +3 barely changed their play). 300 deals.
y5's points by category (civilian / military / treasury / science /
commercial / wonder), rank:

| Opponents hoard | y5 mix | y5 rank, pts | champion rank, pts |
|---|---|---|---|
| nothing (plain champion) | 14.9 / 5.3 / 3.5 / 15.2 / 10.0 / 7.8 | 56.4, 56.8 | 50.0, 55.9 |
| science (green) | 19.2 / 9.6 / 4.1 / **5.1** / 12.2 / 8.6 | 77.3, 58.7 | 72.8, 57.9 |
| military (red) | 15.7 / **-0.1** / 4.1 / 19.6 / 10.1 / 7.5 | 71.6, 57.0 | 63.4, 55.3 |
| coins (yellow) | 15.4 / 7.6 / 3.2 / 15.5 / **9.3** / 6.8 | 75.3, 57.8 | 71.0, 56.7 |
| resources (brown, grey) | **13.1** / 7.4 / 3.0 / 17.5 / 11.0 / 7.8 | 80.8, 59.8 | 74.1, 58.2 |

y5 switches: science denied -> civilian +4.3, military +4.3; military denied
-> concedes the arms race, science +4.4. Its points hold or rise in every
case, and its edge over the champion *grows* (+4.3 to +8.2 rank) against
off-style tables, the opposite of a self-play specialist. Limits: every
opponent is a bot; no human games to test against.

Exploitability, z4-exploit-y5: 25 min PPO from y5 against tables of frozen
y5 only (lr 3e-4, kl-max 0.05, 2,207 iterations). Its training rank against
y5 fell from 0.48 to 0.44 and never rose. Greedy, against y5 tables: 3p rank
43.9 ± 0.9, 29.0% wins, 55.4 pts (mirror y5: 33.3%, 56.1); 7p 46.7 ± 1.0,
13.0% wins, 55.3 pts (mirror 14.3%, 56.5). PPO found nothing to exploit, as
with soup-w2 (s4b). A weak exploiter, but no cheap hole either.

### Training signal from y5 (w0-w3, 25 min each, queued 14:11 CET)

Question: can a better PPO signal teach the network the moves search finds?
Judged against y5 and against w0, the same-length continuation of y5's
recipe (a 25-min screen cannot be judged against a 10-hour model).

| Run | Change vs w0 | Result |
|---|---|---|
| w0-ctrl-y5-25 | y5's recipe, 128 x 16 forks | standard 55.6 (3p 37.7% / 56.3 pts, 7p 16.4% / 57.0); field 61.5. vs y5 -1.0 ± 1.7 / -1.0 ± 1.9 n.s. |
| w1-greedy-forks (bold) | `--fork-greedy`, 512 x 16 forks: copies sample one move, play on greedily; only that move trains | standard 55.3 (3p 38.8% / 56.7, 7p 14.4% / 56.8); field 62.2. vs y5 -1.3 / -0.3, vs w0 -0.3 / +0.7, all n.s. Half the iterations (198 vs 341) |
| w2-margin-reward (bold) | `--margin-reward 0.5`: reward = rank + 0.5 x final margin / 50 | standard 55.5 (3p 38.3% / 56.4, 7p 15.7% / 56.9); field 63.0. vs y5 -1.1 / +0.5, vs w0 -0.1 / +1.5, all n.s. |
| w3-big-batch | `--games 4096 --fork-groups 512`: 4x the data per update | standard 55.6 (3p 37.2% / 56.3, 7p 15.3% / 56.9); field 62.5. vs y5 -0.9 / -0.0, vs w0 +0.1 / +1.0, all n.s. 98 iterations |

The arena cannot tell 25-min runs apart. A finer probe (`/tmp/q4/probe/search_gain.py`,
not committed): on z1's 79k labelled positions, the 256-world search mean of
each network's move minus that of y5's move (x1000; ceiling ~+22; z2a's
fit on these labels reached +0.5 on held-out rows):

| Network | Gain | Moves changed vs y5 | Picks the search's move where it confidently differs |
|---|---|---|---|
| w0 control | -0.06 ± 0.37 | 12.0% | 9.4% |
| w1 greedy forks | -0.78 ± 0.37 | 12.8% | 10.0% |
| w2 margin reward | -0.06 ± 0.36 | 12.7% | 10.0% |
| y9 (45 min, forks 32) | -0.22 ± 0.38 | 13.6% | 10.9% |
| w3 big batch | +0.01 ± 0.33 | 9.2% | 8.0% |

PPO from y5 churns ~12% of moves in 25-45 min with zero net search gain:
the changes are as often worse as better. 4x the data per update (w3)
churns less (9%) but gains no more. That is the noisy-signal
diagnosis measured directly. Greedy forks are slightly worse (their
continuations are off-policy and deterministic, so one world decides).

### Night wonder sides (2026-12-08)

Until c2ea980 every training table and benchmark suite dealt Day boards
only. The v3 features describe each Wonder stage by its effects (no board
id), so a network can play Night boards zero-shot. New `sides` suite
(champion opponents, also never trained on Night) and `--wonder-sides`.

| y5 | 3p vs champion | 7p vs champion | 7p vs tuned |
|---|---|---|---|
| Day (standard) | 57.4 (39.7% / 56.6 pts) | 55.6 (17.3% / 56.9) | 91.1 (66.7%) |
| Random sides | 56.9 (40.5% / 57.3) | 52.9 (16.9% / 56.7) | 90.5 (64.3% / 61.5) |
| Night only | 55.3 (36.7% / 57.8) | - | - |

sides strength 54.9 vs standard 56.5. y5 transfers to Night boards with at
most a small loss (7p -2.7, within noise); against tuned, whose rules do not
care about sides, it loses nothing. w4-sides-random (25 min from y5 on
random sides; control w0) tests whether training on them adds anything.

w4 result (vs equal-length control w0): sides 54.9 vs 54.7 (+0.1 ± 1.9
n.s.); Night 3p 57.8 (40.0% / 58.4 pts) vs 51.7 (33.3% / 57.4), each
±3.6-3.9, borderline; standard 54.5 vs w0 55.6 (-1.1 ± 2.1 n.s.). Training
on random sides adds nothing measurable in 25 min. Keep `--wonder-sides
random` in label/fit runs for coverage; no dedicated run.

Other distribution gaps (checked 15:35 CET): `trainer label` takes one
player count, so all search labels (z1, z3, z9) are 3p while fits are
scored at 7p too. y5 trains on 3p and 7p only, but 4p vs rival matches 3p
(rank 0.641 vs 0.639); 5p/6p are never measured. VecEnv deals base game
only and v3 features cannot describe expansions (fine for a base-game
target).
a4bd4a0: `trainer label --players 3,7` plays one table group per count and
mixes them in each shard (local 1-min smoke: 3p 1/3, 7p 2/3 of rows; game
ids disjoint; fit runs).

### Next: search as the training signal (2026-12-08, 15:26 CET)

PPO's signal is exhausted from y5 (w0-w3, probe above). Plan: label with
search at scale, fit, relabel with the fitted network (offline ExIt rounds).
z8 (fit on z1 + z3, ~400k rows) tests whether held-out gain grows with data.
New label recipe (70fd803): adaptive worlds 16 -> 128 (`--search-worlds-max`),
rollouts cut at 6 steps, random sides; each row stores the worlds it played.
z9-label-3p-adaptive (95 min, `--threads 4`) measures its labels per hour
and mean worlds per row against z3 (fixed 64, 318k in 95 min). Also to try:
value targets from many depth-6 rollouts (reanalyse), since the value head
cannot rank moves (z7 depth 1: 45.4).

### Value head: targets or inputs? (2026-12-08, 15:45 CET, local probe on z1)

z1's 79k rows (3p, 256 worlds), held-out MSE against the search mean of
the top move. A single rollout varies 0.070 around that mean, so the
target's own noise is ~0.0003: a value function of the information state
could reach ~0.

| value estimate | MSE | Age I | Age II | Age III |
|---|---|---|---|---|
| constant | 0.096 | 0.043 | 0.089 | 0.155 |
| y5 head (shaped, as is) | 0.047 | 0.023 | 0.043 | 0.078 |
| fresh head on y5 state, search target | 0.047 | 0.021 | 0.040 | 0.079 |
| fresh head on y5 state, outcome target | 0.050 | 0.025 | 0.046 | 0.080 |
| wide MLP on raw obs (71k rows only) | 0.064 | 0.022 | 0.053 | 0.120 |

Cleaner targets buy 0.003; the error is ~170x the target noise and sits
in what the network computes from its inputs (R^2 only ~0.5 in Age III,
though each seat's running score is in the observation). So "better value
targets" alone will not fix depth-1 search. Next: does it fall with data
and width (value_scale.py: 1.5M outcome rows from y5 self-play), and is
the missing piece the hands seen this age (the search's determinizer
keeps them; y5's observation does not)? Queued z10a/b: search-arena at
depth 1 / 2 with z8's value head (fit on search means) vs z7's y5 value
(45.4 / 56.1).

Follow-ups (local, 15:45-16:00 CET):

| value estimate (same yardstick) | MSE |
|---|---|
| MLP 256 on obs, 100k outcome rows (y5 greedy 3p) | 0.066 |
| same, 400k rows | 0.054 |
| same, 1.5M rows | 0.043 |
| MLP 1024, 1.5M rows | 0.044 |
| `trainer value` 2 CPU min, 3p Day, minibatch 1024 (10M streamed rows) | **0.040**, still falling |
| `trainer value` 2 CPU min, 3p+7p random sides, minibatch 4096 | 0.046 (flat) |

Outcome MSE on held-out self-play, obs only 0.1152, + remembered hands
0.1156, + every hand 0.1147: the hands add nothing (as #1 `--memory`, #4
`--oracle` and x5 oracle search already suggested). The value head is
starved of data, not of inputs or target quality: PPO trains it through a
shared 128-wide state on shaped returns. 81795d8: `trainer value` (separate
MLP on fresh greedy self-play, best.pt by held-out search-mean MSE) and
`--value-model` for every rollout search. z11a-value-3p-day queued 15:57
(60 min, hidden 512, `--threads 2`; z9's later shards share the CPUs, so
read z9's throughput from its first shards).


Value nets in search (3p vs champion, 2560 tables, 4 candidates x 16
worlds, `--search-z 1`; rating with win share / avg points):

| leaf value | depth 1 | depth 2 | depth 3 |
|---|---|---|---|
| y5 head (z7) | 45.4 | 56.1 | 60.9 |
| z8 head, fit on search means (z10a/b) | 45.4 | 55.3 | |
| `trainer value` 2 min, greedy data (eval 0.040) | 41.9 ± 1.6 (25.9% / 54.3 pts) | | 59.8 ± 1.5 (43.0% / 56.0 pts) |
| same with `--explore 0.1` (eval 0.042) | 41.7 ± 1.5 (24.8% / 54.0 pts) | | |

A lower state-value MSE does not rank depth-1 candidates better: the
candidates' value gaps (~0.01-0.13) sit far below the per-state error
(std ~0.2), and what matters is whether the error is shared across
siblings, which an MSE on on-path states does not measure. Exploring
toward the candidates' successor positions did not help either.
At depth 3 the gap closes to noise (59.8 vs 60.9): the deeper the cut,
the less the leaf value matters, and this net is no better there either.
z11a (60 GPU min, hidden 512) gets the same depth 1 / 3 arenas.

### Sibling probe: does any value head rank a position's moves?

`/tmp/q4/probe/sibling_probe.py` (local, 16:15-16:27 CET): 28.6k roots
from y5 greedy 3p self-play, each of the top 4 moves played in 16 shared
worlds to the end. A head picks by its mean over worlds 0-7 of V(after the
move); the pick is scored by worlds 8-15's outcomes against the policy's
top move (rank score x100; true move values within a root spread std 10.5).

| pick by | gain over top move | moves changed |
|---|---|---|
| full rollouts, 8 worlds | **+2.92 ± 0.19** | 36% |
| y5 head | -0.70 ± 0.15 | 29% |
| `trainer value` 2 min, greedy / explore | -0.85 / -0.72 | 31% / 29% |
| fit here (23k roots), MSE only | -1.29 ± 0.18 | 35% |
| fit here, + 10 x sibling-difference loss | -0.74 to -0.81 | 30% |
| fit here, + 100 x sibling-difference loss | -0.59 ± 0.15 | 29% |
| same, 25% / 50% of the roots (beta 10) | -0.75 / -0.57 | |
| 2-min net fine-tuned, beta 10 / beta 0 | -0.88 / -1.05 | |

The yardstick matches the arena (depth 1 45.4 < no search ~57 < full
69.6) at a fraction of the cost. No value head beats the policy's own
ranking; fitting the differences helps (+0.5 over MSE) but only to y5's
level on 23k roots, with no clear slope over data. 449229b adds this as
`trainer value --siblings` (best.pt by the pick gain); z12a (beta 10, 8
worlds) and z12c (beta 100, 16 worlds) queued 16:28 for 60 min each, 30x
the local data.
z11a finished 16:58: best eval MSE ~0.036 (60 GPU min, 180M+ rows). z12a/c
after 20 min (pick gain, rollout ceiling in brackets): z12a beta 10
-0.79 -> -0.49 ± 0.07 (+2.1), z12c beta 100 flat ~-0.7 (+2.7). z12b
queued 16:59: z11a fine-tuned with beta 10, lr 3e-4, 45 min.

### Is memory the gap between search and the network?

Fits on search labels memorise the corrections without generalising (z2a,
z8: 5x data, held-out gain +0.0007 of 0.020), and value nets cannot rank
siblings. Both point at an information gap rather than capacity or data:
the search's worlds keep every hand the seat saw this age
(`agents::rollout::determinize`), and in 3p every hand returns to its seat,
so from turn 4 the search knows all hands; the network's observation has
none. #1 `--memory` failed under PPO's noisy signal, and hands did not lower
outcome MSE, but neither tested move ranking against search. 02d7bd7: label
shards keep remembered hands; `fit --memory`. z13-label-3p-memory queued
17:05 (z9 recipe, 75 min, `--threads 2`); then fit with and without
`--memory` on the same rows.

z12 at 17:10 CET (pick gain ± 0.07-0.09; rollout ceiling +2.0 at 8 worlds):
z11a itself (z12b chunk 0) **-0.26**, far better than y5's head (-0.70) or
the 2-min nets (-0.85): state-value training at scale (180M rows) does
help ranking, though the 1.5M-row MSE probe saw no width/data effect on
ranking. z12b (z11a + sibling loss) reaches -0.07 / +0.03 / -0.08 / -0.10
in chunks 1-5: level with the policy's own pick, not past it yet. Fresh
sibling nets lag: z12a -0.49 at 19 min, z12c (beta 100) -0.64 at 38 min.
z12 final (17:53): z12b (z11a + sibling loss, 45 min) levels at the
policy's pick from chunk 1 on: last 5 chunks mean +0.02, best +0.09
(± 0.07 each): parity, not past it. Fresh sibling nets stay behind: z12a
-0.59, z12c -0.48 (last 5). z14 queued 17:54: depth-1/2 search arenas
with z12b's value and depth 1 with z11a's (z7: 45.4 / 56.1 with y5's head).

z14 search arenas (3p vs champion, 2560 tables, 4 x 16, z 1), leaf value:

| leaf value | pick gain | depth 1 | depth 2 |
|---|---|---|---|
| y5 head (z7) | -0.70 | 45.4 | 56.1 |
| 2-min greedy net | -0.85 | 41.9 | |
| z11a (MSE, 60 GPU min) | -0.26 | 53.5 ± 1.5 (35.5% / 56.1 pts) | |
| z12b (z11a + sibling loss) | +0.02 | **55.9 ± 1.6 (38.6% / 56.5 pts)** | **63.4 ± 1.5 (46.5% / 57.0 pts)** |

The pick-gain yardstick orders the arena exactly. z12b at depth 2 (129 s)
beats y5's head at depth 3 (60.9); depth 1 now matches no search (~57)
instead of falling 12 below it. First value head that makes short search
work. Depth 3 / 6 with z12b queued 18:00.
z12b deeper (18:06): depth 3 **68.4 ± 1.4** (52.2% / 57.2 pts, 162 s) vs
y5's head 60.9; depth 6 **70.1 ± 1.4** (53.8% / 57.3 pts, 244 s) vs 69.2;
full games 69.6. With z12b, depth 3 matches full-game search: the value
net replaces the last ~15 steps of every rollout. It does not raise the
ceiling (the greedy rollouts set it), it makes reaching it cheap.

## z15: PPO with z12b as a frozen critic (queued 18:20 CET)

`selfplay --critic` (31eff7b) replaces the value head's baseline with z12b, so a
low `--gae-lambda` credits each move by the value change it caused. All runs are
3p Day (z12b only knows 3p), 25 min from y5, `--eval-every 0`.

| run | critic | λ |
|---|---|---|
| z15-control-3p | value head | 0.95 |
| z15a-critic-l95 | z12b | 0.95 |
| z15b-critic-l50 | z12b | 0.5 |
| z15c-critic-l0 | z12b | 0 (bold: pure one-step value change) |

Judge on 3p first (the runs never see 7p), then standard/field and compare vs y5.

molab reclaimed the sandbox at 18:43, 20 min into z15; `--eval-every 0` had saved
nothing, so the wave was lost. 044c4f0 writes latest.pt every 5 min. Rerun as
z15r-* from 19:13 (same flags), ahead of z16 and z17 in the queue.

### z15r results (19:43, standard suite, --log)

| run | λ | standard | 3p | 7p vs champion | vs y5 |
|---|---|---|---|---|---|
| z15r-control-3p | 0.95 | 54.8 ± 1.7 | 56.0 (39.7% / 56.6 pts) | 53.6 (14.7% / 56.6) | -1.7 ± 2.0 n.s. |
| z15ra-critic-l95 | 0.95 | 54.9 ± 1.7 | 57.2 (39.8% / 56.3) | 52.5 (15.1% / 56.1) | -1.6 ± 1.9 n.s.; vs control +0.0 ± 1.9 (3p +1.2 ± 3.2) |
| z15rb-critic-l50 | 0.5 | 52.9 ± 1.8 | 54.9 (37.5% / 56.8) | 51.0 (14.7% / 55.7) | -3.6 ± 2.3, y5 stronger |
| z15rc-critic-l0 | 0 | 48.9 ± 1.9 | 48.3 (32.3% / 56.1) | 49.5 (11.9% / 55.1) | (clearly worse) |

The lower λ, the worse: leaning on z12b's value changes hurts. A value head at
parity with the policy is not good enough to bootstrap from; its errors cost more
than the return's noise. The critic needs a clearly positive pick gain first
(z17, then a sibling fine-tune), or PPO is not the place it pays.

### z16: fit with and without memory on z13's labels (19:38-19:40)

310k train / 34k held-out rows, ceiling 0.0191. Both reach held-out gain
**0.0010** (plain and `--memory` identical; z8 +0.0007). Agreement with search's
pick falls 0.881 -> 0.866 in both. **Memory is not why the policy can't learn
search's picks**: the policy simply doesn't absorb them from offline labels.

### Next wave (queued 20:20 CET)

The capacity idea is already answered: distilling into 256x3 (#12) and
512-wide (x1) copied the teacher, and PPO on the 512-wide net degraded (x3,
y4). The "fit move differences" idea is mostly what `fit` already does: its
target is prior x exp(1.7 z) over paired worlds, which is relative by
construction. What the value net had and the policy fits lack is scale: 180M
rows against 71k-354k. Depth-3 search with z12b labels at about 1M decisions
per hour per slot (z14: 46k decisions in 162 s) against z13's 280k, at about
the same strength.

- z18a/b: depth 3 with z12b at full-game search's time, as 8 x 16 or 4 x 40.
- z19a/b: depth-3 z12b labels, 3p Day, 2 x 120 min (seeds 20/21), then a fit
  on ~10x z8's rows. If held-out gain still sits near +0.001, the policy
  cannot absorb search at any practical scale and search stays at play time.
- After z17: a 3+7p sibling fine-tune, then depth-3 search at 7p.
- z19a/b failed at start: label seeds stop at 19 (700M + 10M per seed must
  stay below the arena deals at 900M). Rerun as z19c/d with seeds 5/6.
- z20 (asked for): depth 6 with z12b at 8 x 16
  and 4 x 40, next to z18's depth-3 widths (depth 7-9 dropped: full games bound them).

z18/z20 (3p vs champion, 2560 tables, z 1, z12b leaf value):

| cut | 4 x 16 | 8 x 16 | 4 x 40 |
|---|---|---|---|
| depth 3 | 68.4 (52.2% / 57.2, 162 s) | 65.3 (48.7% / 56.4, 292 s) | 67.8 (51.8% / 57.1, 372 s) |
| depth 6 | 70.1 (53.8% / 57.3) | 69.2 (54.0% / 56.9, 483 s) | **71.2** (55.3% / 57.5, 645 s) |
| full games | 69.6 (54.1% / 57.3, 407 s) | | |

Width does not pay: 8 candidates lose 1-3 (the extra moves are ones the
policy rarely plays, and 16 worlds let one look best by luck); 40 worlds
are level with 16 (± 1.4 each). Depth 3 at 4 x 16 stays the cheap choice.
z19c/d label ~480k rows/hour each (mean 46 worlds, 32% past 16), half
what the arena timing suggested: ~2M rows by 22:25, ~6x z8.
z17 finished 21:40 CET: eval MSE 0.0331 on z1's 3p rows (z11a ~0.036),
1.15B rows. z21 queued 21:42: z17 + sibling loss (z12b recipe) at 3+7p, 60 min.
z19c/d done 22:25: 1.93M rows (16 shards). z21 done 22:45: pick gain from
z17's -0.16 to about +0.03 over the last 5 chunks (best +0.09, ± 0.05),
parity at 3+7p like z12b at 3p. Queued 22:56: z22 fit on all z19 shards
(120 min); z23 depth-3 arenas with z21 at 3p and 7p, and 7p full-game
search on the same tables (y7 at 7p: 59.7, 21.4% / 57.2).

z22 (fit on 1.93M depth-3 z12b labels, 20 epochs, done in 3 min): held-out
gain 0.0019 of a 0.0160 ceiling (12%), still creeping up at epoch 20;
z16 0.0010 / 0.0191 (5%), z8 0.0007 / 0.0204 (3%). Agreement 0.809 ->
0.813. Standard 57.0 ± 1.7 (3p 40.3% / 56.9 pts, 7p 16.4% / 56.9); compare
vs y5 +0.4 ± 1.8, n.s. More data helps the fit a little, roughly doubling
the gain per 5x rows, far too slowly to close a search gap of ~13.
z23b (3p, depth 3, z21 leaf): 68.3 ± 1.4 (52.0% / 57.2, 197 s), level with
z12b's 68.4: the 3+7p net loses nothing at 3p.
z23a/c (7p vs champion, 2560 tables, 4 x 16, z 1): depth 3 with z21 62.1 ±
1.2 (23.6% / 57.9 pts, 430 s); full games 60.2 ± 1.2 (21.5% / 57.3, 1029
s). Paired: depth 3 - full **+1.9 ± 1.2**, +0.6 points per game. At 7p
the cut search is stronger as well as 2.4x cheaper (y7 full at 7p: 59.7).
Local CPU per decision (one game, 2 threads): full 4 x 16 ~18 ms (3p) /
~31 ms (7p); depth 3 ~8 / ~13 ms; depth 6 with 4 x 1024 ~0.4 s / ~1.0 s.
Queued 23:18-23:21: z24 (3p) / z25 (7p) depth 3 with z21 at 4 x 256,
paired with z23b / z23a; z26 z21 + 90 min of sibling loss at 16 worlds
per root, lr 1e-4, 3+7p.
z27 queued 23:33: z20e (6 steps, 4 x 40) with z21 as leaf value.

Dead ReLUs in y5 (greedy self-play, 3p + 7p, 22k states / 212k actions):
encoders 0-9% dead; value head 17%; the scorer's hidden layer (state x
action -> logit) 34% dead and 60% firing on under 1% of actions, median
unit silent. The ranking layer runs on ~50 of its 128 units. Likely not
the plateau: the 512-wide distillation (4x the scorer units) was no
better (x1, x3, y4).

z24 (3p, depth 3, z21 leaf, 4 x 256): 67.4 ± 1.4 (51.0% / 57.1 pts, 2318 s).
Paired vs z23b (4 x 16, 68.3): -0.9 ± 1.0, points -0.15. 16x the worlds
buys nothing at 3p (12x the time).
z27 (3p, depth 6, z21 leaf, 4 x 40): 70.1 ± 1.4 (54.8% / 57.6 pts, 647 s).
Paired vs z20e (same, z12b leaf, 71.2): -1.2 ± 1.4, points +0.09: level;
the 3+7p z21 leaf matches the 3p-only z12b at depth 6 too.
z25 (7p, depth 3, z21 leaf, 4 x 256): 62.8 ± 1.2 (23.1% / 58.0 pts, 6304 s).
Paired vs z23a (4 x 16, 62.1): +0.7 ± 1.0, points +0.17 ± 0.22. n.s.;
16x the worlds buys nothing at 7p either (~15x the time).
z26 (z21 + 90 min sibling loss, 16 worlds, lr 1e-4, 3+7p, 28.7M rows):
pick gain last-5 mean +0.048 (z21 +0.035), best +0.19, all 29 chunks
+0.062; each chunk ± ~0.056, so a small, noisy edge over z21.
Queued 01:20 CET: z28 (z26 continued, 331 min) and z29 (1024-wide step-1
net from scratch, 3+7p, 331 min), both ending ~06:52 before the 12 h cap.
z28/z29 at 06:48 CET (both due to exit ~06:50): z28 (z26 continued, 98
chunks, 99.7M rows) pick gain last-5 +0.079, last-20 +0.061, all +0.064,
best +0.21 (z26 last-5 +0.048, z21 +0.035); no upward trend. z29
(1024 wide, from scratch, 3.0B rows) eval MSE 0.0329, flat at the end
(z17 at 512 wide: 0.0331): width buys ~0.0002.
z28/z29 final (exited 06:51 CET): z28 102 chunks, 103.8M rows, pick gain
last-5 +0.073, last-20 +0.075, all +0.064, best +0.214; z29 eval MSE 0.0329.
Old server hit its 12 h cap; fresh server up 07:21 CET (044c4f0). Queued
z28b (z28 latest.pt, sibling loss) and z29b (z29 latest.pt, 1024 wide), 95
min each, started 07:22-07:23 CET, ending ~08:58 before the 09:01 arenas.
z28b/z29b at 07:48 CET (HF mirror ~07:41): z28b 6 chunks, pick gain
+0.213, +0.165, +0.221, +0.137, +0.178, +0.134 (mean +0.175, each ± ~0.058;
z28 last-5 +0.073). z29b loaded z29 (chunk 0 eval MSE 0.0329) but drifted
to 0.0351-0.0360 within 2 chunks and stays there after 102 chunks: the
restart (fresh optimizer/lr) costs ~0.0025 of eval MSE so far.
z28b/z29b final: z29b exited 08:58 CET, 483 chunks, 964M rows, eval MSE
0.0328 (recovered from the restart drift; z29 0.0329, z17 0.0331). z28b
exited 09:01 CET, 34 chunks, 33.9M rows, pick gain last-5 +0.122, all
+0.139, best +0.277 (z28 last-5 +0.073, z26 +0.048, z21 +0.035).
z30a (3p, depth 3, z28b leaf, 4 x 16): 67.1 ± 1.5 (51.1% / 57.0 pts, 160 s).
Paired vs z23b (z21 leaf, 68.3): -1.2 ± 1.4, points -0.22 ± 0.21.
z30b (7p, depth 3, z28b leaf, 4 x 16): 62.3 ± 1.2 (23.2% / 57.9 pts, 373 s).
Paired vs z23a (z21 leaf, 62.1): +0.2 ± 0.8, points +0.07 ± 0.19.
The sibling loss raised pick gain 3.5x over z21 (+0.035 -> +0.122) but the
search plays no better: 3p slightly worse (points just under -0.2, at the
edge of significance), 7p level. Pick gain does not transfer to arena
strength at depth 3.

### Perfect-information ceiling (fdeaf67, local, 2026-12-09 ~00:30 CET)

`search-arena --clairvoyant --candidates 64 --worlds 1`: every move is played
to the end in the real game (every hand, every later deal) with champion
greedy in the other seats and y5 greedy for the searcher afterwards. The
forecast matched the real game on 64/64 (3p) and 32/32 (7p) tables, so this
is a one-step lookahead with an exact model: a lower bound on clairvoyant
play. y5 vs champion, deals 950M+ (first 1024 / 512 tables of the z-arenas).

| agent | 3p (1024 tables) | 7p (512 tables) |
|---|---|---|
| y5 greedy | 57.1 (39.8% / 56.7 pts) | 53.3 (15.4% / 56.1) |
| honest search, best so far (y10 4x256, 320 tables) | 74.7 (60.9% / 57.7) | 64.0 (24.7% / 58.3) |
| clairvoyant: cards + opponents' policy | **99.3** (98.6% / 60.1) | **93.6** (75.2% / 62.6) |
| cards only (opponents modelled as y5, one line) | 59.0 (43.4% / 55.0) | 45.5 (14.6% / 52.9) |

- Luck is not the ceiling: with full knowledge a one-step search wins 99% of 3p and 75% of 7p games.
- Knowing the cards alone is worth little and a single exact-cards line with the wrong opponent model is worse than greedy at 7p: the search overfits one forecast.
- The clairvoyant gain is knowing what the opponents will do. Earlier oracle runs (hands only) gave +0-2.

Opponent model split (local, 4 x 16, z 1, same tables; paired vs y5-modelled honest search):

| search knows | 3p (1024) | 7p (512) |
|---|---|---|
| sampled cards, opponents as y5 (honest) | 69.2 (54.5% / 57.2) | 61.3 (23.4% / 57.3) |
| sampled cards, opponents as champion (`--model-opponents`, diagnostic) | 88.1 (79.2% / 59.4): **+18.9 ± 2.4**, +2.2 pts | 63.5 (25.0% / 57.7): +2.2 ± 2.7, +0.5 pts |
| everything (`--clairvoyant`) | 99.3: +30.1 ± 2.3, +2.9 pts | 93.6: +32.3 ± 2.5, +5.4 pts |

- 3p: predicting the opponents is the larger gap (+19), the cards the smaller (+11). Part of the +19 is exploiting champion specifically.
- 7p: the opponent model barely matters (+2, n.s.); the gap is the cards (+30), mostly the later deals (hidden hands alone were +2 in x5c). Honest 7p search is close to what sampling the cards allows.

Honest stand-ins for the opponents (3p, 1024 tables, `--rollout-opponent`, paired vs y5-modelled 69.2):
rival 68.2 (53.0% / 57.0) **-1.0 ± 2.9**; x8a 70.7 (55.2% / 57.0) **+1.4 ± 2.6**; champion itself +18.9 ± 2.4.
Move agreement with champion's greedy move (3p / 7p): y5 74.0 / 75.6%, rival 71.5 / 73.1%, x8a 75.0 / 76.4%;
~82-86% where champion is sure (p > 0.9, 77% of moves), ~45% where it is not.
The +19 is exploiting champion specifically: no stand-in helps. Search with sampled cards and a general
opponent model is at its ceiling at both counts (3p ~70-75, 7p ~62-64 with more worlds).

## Best agent for real play (2026-12-09, molab, search_arena at 6c526da)

Research closed; question: the strongest agent at any cost per move. Searcher y5, z-gate 1,
paired on the same deals (950M+). Ladder vs champion on y10's 320 tables (y10 = 4 x 256):

| setting | 3p | 7p |
|---|---|---|
| y5 greedy | 55.8 (39.4% / 56.5) | 54.4 (16.6% / 56.4) |
| 4 x 256 (y10) | **74.7** (60.9% / 57.7) | 64.0 (24.7% / 58.3) |
| 4 x 1024 | 75.3 (62.5% / 57.7): +0.6 ± 3.4 | - |
| 4 x 256 -> 1024 on close calls | - | 67.2 (30.3% / 58.8): +3.2 ± 2.8 |
| 8 x 256 | 72.3 (58.4% / 57.3): -2.3 ± 4.6 | **68.8** (28.7% / 59.3): **+4.8 ± 3.2**, +1.0 pts |
| every legal move x 256 | 73.4 (59.1% / 57.4): -1.2 ± 4.5 | 67.3 (25.9% / 59.0): +3.3 ± 3.2 |
| 8 x 256 -> 1024 | - | 68.3 (29.1% / 59.3): -0.5 ± 2.7 vs 8 x 256 |
| x8a 4 x 256 (vs y5 4 x 256) | 72.3 (57.5% / 57.6): -2.3 ± 5.0 | 65.9 (27.2% / 59.2): +1.9 ± 3.2 |

- 3p saturates at 4 x 256; 7p wants 8 candidates (at 256 worlds the winner's curse that made
  wider search hurt at 16 worlds is gone) and saturates there. Correction to the section above:
  honest 7p search reaches ~68, not 62-64.
- x8a and y5 search equally; y5 stays.

Field, the chosen setting (3p 4 x 256, 4p+ 8 x 256) vs greedy y5 on the same tables:

| field | tables | greedy | search | paired |
|---|---|---|---|---|
| 3p vs rival | 320 | 61.6 (44.7% / 56.9) | 71.6 (56.2% / 56.9) | +9.9 ± 4.6, +0.0 pts |
| 4p vs rival | 160 | 57.5 (30.6% / 55.0) | 70.8 (46.9% / 56.3) | +13.3 ± 6.1, +1.3 pts |
| 7p vs rival | 160 | 57.9 (16.9% / 56.1) | 70.1 (28.1% / 59.2) | +12.2 ± 4.1, +3.1 pts |
| 7p mixed (rival, champion, tuned, heuristic, rival, greedy) | 320 | 80.1 (38.4% / 62.3) | 84.4 (46.6% / 63.9) | +4.3 ± 2.2, +1.6 pts |
| 5p vs champion | 160 | 56.5 (26.9% / 56.6) | 75.5 (48.8% / 59.0) | +19.1 ± 5.4, +2.4 pts |
| 6p vs champion | 160 | 53.0 (18.8% / 55.7) | 67.9 (31.9% / 58.5) | +14.9 ± 5.3, +2.9 pts |
| 3p random sides vs champion | 160 | 54.4 (38.1% / 56.9) | 68.4 (51.2% / 57.7) | +14.1 ± 7.2, +0.8 pts |
| 7p random sides vs champion | 160 | 53.2 (10.6% / 55.8) | 66.8 (27.5% / 59.7) | +13.6 ± 4.8, +3.9 pts |
| 3p night sides vs champion | 160 | 56.2 (38.1% / 57.0) | 76.9 (60.6% / 59.6) | +20.6 ± 6.4, +2.5 pts |
| 3p vs tuned | 160 | 96.9 (94.4% / 65.4) | 98.1 (96.2% / 64.3) | +1.2 ± 2.6, -1.0 pts |
| 7p vs tuned | 160 | 92.6 (71.2% / 62.2) | 93.4 (74.4% / 62.6) | +0.8 ± 2.5, +0.4 pts |
| 7p vs random | 64 | 100 (100% / 64.9) | 100 (100% / 65.4) | +0.0, +0.5 pts |

- Search gains +10 to +21 everywhere there is room, including other networks, mixed tables and
  boards training never dealt; the further from training (night sides), the larger the gain.
- Against the bots greedy is already at the ceiling; search costs nothing there.
- Rollouts model every opponent as y5 and still gain against bots and mixed tables.
- Local cost (CPU, 2 threads, two games batched): 4 x 256 ~0.2 s per move at 3p, 8 x 256 ~0.7 s at 7p.

Recommendation: y5, top 4 moves x 256 worlds at 3p, top 8 x 256 at 4-7p, keep the policy's
move unless the search beats it at z > 1. More worlds or candidates buy nothing measurable.

## Varied opponents, leagues and people (2026-12-09)

### Rollout opponents that sample (round h, search_arena, y5 4 x 256, 3p, 320 tables)

The search's rollouts play the other seats with the network itself. Letting those seats sample
at temperature T (`--rollout-opponent-temperature`), the root greedy:

| opponents at the table | greedy rollouts | T=0.5 | T=1 | T=5 | T=10 |
|---|---|---|---|---|---|
| champion@1 (sampled) | h1 71.4 (56.2% / 57.5) | h5 73.8 (58.4% / 57.7) | h2 74.6 (59.1% / 58.3) | **h11 79.1 (67.5% / 58.3): +7.7 ± 4.4** | h13 76.7 (61.9% / 58.2): +5.3 ± 4.6 |
| champion (greedy) | b1a 72.3 (8x256), b2a 75.3 (4x1024) | - | h6 78.0 (63.4% / 57.8) | **h12 81.9 (68.8% / 58.6): +9.5 ± 4.1 vs b1a** | - |
| 7p champion@1 | h3 66.7 (23.1% / 58.4) | - | h4 69.2 (28.1% / 59.0): +2.5 ± 4.3 | - | - |

- Noisy rollout opponents help even when the real opponents are greedy (h12), so it is not about
  modelling noisy opponents: varied continuations make a better estimate of a move's value.
  T=5 is the best tried; T=10 starts to lose it.

### Persona archive (a1b 3p, a2 7p; 20 min MAP-Elites over the champion, ceca23b)

- 3p: 13 elites kept of 89 at 256 tables each; strength 30-54 (plain 49.0). Science 7.4-14.7,
  military 0.6-7.1, civilian 10-25 points: the variety is mostly civilian against military.
  The search's best (79.7) was selection noise; the final pass is the honest number.
- 7p: 11 elites of 71; strength 34.6-54.2 (plain 48.6).
- Match to BGA top players (mean W1/sd over eight measures): 3p plain 0.138 -> field of 6 0.125
  (the champion already plays like them); 7p plain 0.219 -> field 0.148 (civilian, stages,
  discards closer).
- Live BGA tables (bga_live, 11 finished 3p base games so far): weaker players than the top-player
  CSV, science 7.4 against 11.9, wonder 9.2 against 6.9. Plain 0.266 -> field 0.247.

### Queued (c45b021 and earlier)

- p1/p2: persona rollouts, a mix of champion@5, +red, +green and greedy; p2 scores a move by the
  soft minimum over the four (`--rollout-robust 10`). p3: four archive personas. Pair with h11.
- L0/L1/L2 (25 min, 3p, from y5): control; league of past selves + y5 + champion by PFSP
  ((1 - x)^2, 35% self-play); L2 adds three archive personas.
- e1/e2 (50 min): exploiters of y5, from y5 and from the champion.
- s2-styles-bga (50 min, pairs s1-styles): style weights drawn from BGA seats' leanings.

Denial-bot opponents (3p, y5 4×256, 320 paired tables):

| opponents | rollouts | strength / win / points | paired |
|---|---|---|---|
| champion+red | greedy (h7) | 81.2 / 70.0% / 57.5 | — |
| champion+red | T=1 (h8) | 80.5 / 67.8% / 57.4 | −0.8 ± 3.7 |
| champion+green | greedy (h9) | 86.2 / 77.2% / 59.6 | — |
| champion+green | T=1 (h10) | 88.0 / 79.4% / 59.5 | +1.7 ± 3.0 |

T=1 rollouts neither help nor hurt against denial bots. Against green, y5's science falls to 4.2 (19.4 against red) and it shifts to civilian and military.

s1-styles (50 min, random styles on 75% of seats, pure self-play): plain quick strength 55.2 at its first eval, then drifting to 51.5 (y5 56.1); no plain gain. As a style dial it works (one s1 seat with one style term at 1.5 vs two y5, 64 tables 3p, strength / that category's points / total points): plain 49.2 / — / 56.7; civilian 38.7 / civ 24.2 (13.7 plain) / 55.5; military 53.1 / mil 10.3 (5.6) / 55.4; science 21.1 / sci 36.2 (14.8) / 51.4; commercial 48.4 / comm 12.7 (10.8) / 56.7; wonder 51.6 / wonder 8.4 (8.2) / 54.5. Wonder barely moves; pure science overcommits and loses. Queued a3-archive-styles3: MAP-Elites over s1's styles against y5.

Spoilers (682ce72): `spoil:PATH` seats a player that runs the searcher's rollout search but scores moves by the searcher's rank, negated. Local 3p check, greedy y5 (no search) vs spoil:y5 (4x32) + y5, 24 tables: 10.4 strength / 0% wins / 48.7 points (vs 47.9 / 37.5% / 55.5 without the spoiler). Baseline on the arena deals, greedy y5 vs two y5, 320 tables: 49.5 / 31.2% / 56.3 (k3, local). Queued k0 (search vs y5 field), k1 (search vs spoiler), k2 (no search vs spoiler) at 3p; k4/k5/k6 at 7p with the spoiler next to the searcher or three seats away.

p1-mix4 (persona rollouts: champion@5 | champion+red | champion+green | champion, vs champion@1): 85.5 / 74.7% / 59.2; vs h11 (y5 rollouts at T=5) +6.4 ± 3.8, points +0.8 ± 0.7; vs h1 (greedy) +14.1 ± 4.2. Caveat: every persona is champion.pt, the arena opponents' own network, so part of this is a leak. Queued p1b (same mix on y5) and p1c (champion@5 alone).

Kinds of hostility (fa70aed): `rival:` (finish ahead of the AI, ignore the rest), `spoil@W:` ((1-W) own rank - W AI's rank; @0 = searching opponent, no hostility). Local 3p smoke, greedy y5 vs kind (4x32) + y5, 24 tables (noisy, ±7-14): spoil 10.4 / 0% / 48.7; spoil@0.5 6.2 / 0% / 48.8; rival 16.7 / 4.2% / 49.4; spoil@0 (control) 29.2 / 12.5% / 52.3; no searcher 47.9 / 37.5% / 55.5. A searching opponent alone takes ~19 strength; hostility another ~13-23. Queued k7 (spoil@0.5), k8 (rival), k9 (spoil@0) with the AI searching 4x256, 320 tables.

Lean search_arena (3a68af7): play-time agent only, `compare A.npz B.npz` for paired results, and an assert that no rollout persona is an opponent's own network (the p1/p1c/p2 leak). molab reclaimed the sandbox at ~19:18 CET and took e1, e2, p2 and L0 with it; re-queued as e1r, e2r, p2r, L0r. L0 had never synced, so the worker restarted it too and L0r was stopped as a duplicate. Queue entries need the full commit SHA: `git fetch origin SHORT` fails.

p3-archive4 (four a1b archive personas, vs champion@1, 4x256, 320 tables): **87.2 / 77.5% / 59.2**; vs h11 +8.1 ± 4.0, points +0.9 ± 0.7; vs p1 +1.7 ± 3.2, points +0.0 ± 0.6. **Leaky after all**: a1b's model.pt has exactly the champion's weights (max abs diff 0), so p3's personas are the opponents' network with style biases, the same leak as p1. The 3a68af7 guard compared objects and missed it; a08f556 compares weight digests.

p4-archive-styles4 (clean: four a3 corners from s1-styles, science6-military0 | science0-military5 | science2-military3-stages4 | science4-military2-stages3): **77.5 / 64.4% / 57.4**; vs h11 -1.6 ± 4.4, points -0.9 ± 0.8 (n.s.); vs p3 -9.7 ± 3.9, points -1.8 ± 0.8. The clean persona test finds no gain over T=5 rollouts: p1/p3's +6-8 was the leak, modelling the real opponents. Extreme styles may also mismodel opponents who play to win.

L0/L1/L2 (25 min PPO from y5, 3p): greedy screens on 3000 paired deals (lean arena, `--candidates 1`). League runs do ~40% fewer updates in the same time (L0 1409, L1 878, L2 788).

| model | vs champion@1 | paired vs y5 | vs y5@1 / champion+red / champion+green | paired vs y5 |
|---|---|---|---|---|
| y5 (init) | 58.5 / 41.0% / 57.2 | — | 64.5 / 46.9% / 57.2 | — |
| L0 control | 59.0 / 41.3% / 56.9 | +0.5 ± 1.6, pts -0.3 ± 0.2 | 64.2 / 47.1% / 57.0 | -0.2 ± 1.4, pts -0.2 ± 0.2 |
| L1 league (PFSP, past selves + y5 + champion) | 57.8 / 40.1% / 57.0 | -0.7 ± 1.5, pts -0.2 ± 0.2 | 62.9 / 45.1% / 56.9 | -1.5 ± 1.4, pts -0.2 ± 0.2 |
| L2 league + 3 archive personas | 58.2 / 40.4% / 57.2 | -0.3 ± 1.5, pts +0.0 ± 0.2 | 64.3 / 47.0% / 57.2 | -0.1 ± 1.4, pts +0.1 ± 0.2 |

All level, on both fields. 25 minutes of PPO does not move y5, with or without a league; the league neither helps nor buys robustness to unfamiliar opponents at this length. L1 trails L0 by ~1.3 on the mixed field (n.s.).

a3-archive-styles3 (MAP-Elites over s1-styles vs y5, 20 min): 27 elites (a1b: 14), far wider than a1b. Science points range 0.5-34 (a1b 7-15) and military -2.4 to 10.9 (a1b 0.6-7.1). Strength 31-50; none beats its plain network (48.6 / 56.1 pts); the best is science2-military3-stages4 at 49.9 / 55.4 pts. Queued p4-archive-styles4: p3's search with four a3 corners (science6-military0, science0-military5, science2-military3-stages4, science4-military2-stages3).

k0-y5field3 (y5 search 4x256 vs two greedy y5, 320 tables): **86.7 / 76.9% / 60.1**; vs k3 (no search, same deals) +37.2 ± 4.5, points +3.8 ± 0.8. An upper bound: the rollouts play y5, the real opponents are y5. k2-spoil3-nosearch (greedy y5 vs spoil:y5 + y5): **6.6 / 0.9% / 49.1**; vs k3 -43.0 ± 4.4, points -7.2 ± 0.8. One searching spoiler takes almost every win and 7 points.

k1-spoil3 (y5 search 4x256 vs spoil:y5 + y5, same deals, finished 22:23 CET): **34.7 / 10.0% / 51.5** (opponents 55.3). Paired: vs k0 -52.0 ± 4.2, points -8.6 ± 0.8; vs k2 (no search) +28.1 ± 3.8, points +2.4 ± 0.8. Search earns back about half of what the spoiler takes, but a searching spoiler still sinks a searching player from 77% to 10% wins. Both k0 and k1 seat y5, which the rollouts model exactly (leak), so read the absolute levels as upper bounds; the spoiler's cost is the robust part.

k4-y5field7 (7p, y5 search 4x256 vs six greedy y5, 160 tables, finished 22:28 CET): **65.3 ± 4.7 / 25.6% / 59.5** (opponents 55.8). The 7p baseline for k5/k6 (a spoiler next to / across from the searcher); leaky like k0 (the field is y5), so an upper bound.

k5-spoil7-next / k6-spoil7-across (7p, same deals as k4, one spoil:y5 seat next to / three seats from the searcher): k5 **28.9 / 1.9% / 49.7**, vs k4 -36.5 ± 4.7, points -9.7 ± 1.3; k6 **48.3 / 6.2% / 56.6**, vs k4 -17.0 ± 4.8, points -2.8 ± 1.1. A hostile neighbour costs over three times the points one across the table does: it controls your trades and wars. Across, the spoiler mostly takes the win (25.6% -> 6.2%) while your points barely move.

s1/s2 plain play (greedy, no style input, vs champion@1, 3000 paired deals, pairs g0r y5 58.5 / 41.0% / 57.2): s1 best 57.1 / 39.6% / 56.8 (-1.3 ± 1.6, pts -0.4 ± 0.2); s2 best 54.3 / 37.6% / 56.6 (-4.2 ± 1.6, pts -0.5 ± 0.3). Style training costs plain strength. s2 style dial (64 tables, weight 1.5, best / latest; strength / own category / points): civilian 30.1 / 29.3 / 53.5 and 15.6 / 33.0 / 50.6; military 47.7 / 11.2 / 55.3 and 38.3 / 12.7 / 54.1; science 27.3 / 36.0 / 51.6 and 23.8 / 36.3 / 51.7; commercial 45.3 / 13.9 / 55.8 and 39.1 / 20.8 / 53.7; wonder 52.7 / 9.2 / 54.9 and 41.4 / 7.9 / 53.6. Steers like s1, harder on civilian and commercial, and more extreme with training.

e1r/e2r (50 min exploiters of y5, 3p+7p): learner rank vs y5 flat, e1r 0.482 -> 0.477, e2r 0.429 -> 0.435. Greedy vs two greedy y5, 3000 paired deals: y5 49.2 / 32.3% / 56.3, e1r 47.8 / 30.7% / 56.0 (-1.5 ± 1.6); champion 41.8 / 26.4% / 54.8, e2r 42.5 / 26.9% / 54.9 (+0.7 ± 1.7). No exploit found. s2 latest vs champion@1: 55.5 / 38.6% / 56.5 (-3.0 ± 1.7 vs y5).

p1c and p2r dropped from the queue (same leak); p2c-robust4-y5 replaces p2r with p1b's y5 personas and --rollout-robust 10 (a08f556).

**Rule for the search arena (2026-12-09).** Opponents must be held out from the search: never `--model` itself (rollouts play it without personas) and never a rollout persona's network, compared by weights. k0 (86.7 against y5 seats it predicts perfectly) and p1/p3 (+6-8 that the clean p4 lost) show how far a shared network inflates the score. Use the champion, style personas from other networks, spoilers and BGA-like opponents; read an own-network field as an upper bound.

## People models (2026-12-09, 2306f77)

`people.py`: fit y5 to BGA moves (`people_label` rebuilds each position with the table tracker; one row per human decision, loss = -log P(played set), since wonder stages and discards hide the card). Halves by table-id hash: people-a on half 0, people-b on half 1, each holding out every 10th game; the other half is the clean test. v1: 268 tables, 21,320 decisions.

| model | log-loss / top-1 on the other half |
|---|---|
| uniform | 2.04 / 17% |
| y5 raw | 10.6 / 50% (overconfident) |
| y5, one temperature fitted (T = 15.2) | 1.51 / 50% |
| people-a (best epoch 83 of 300) | 1.14 / 53.3% |
| people-b (best epoch 55) | 1.14 / 53.6% |
| people-a-anchor (KL to y5, 0.3) | held out 1.137 (people-a 1.119): no help |

How strong is a people field? Real BGA finished base games average 51.2 points at 4p (winner 59.9; 3p 51.3, 5p 51.6, 6p 51.2, 7p 52.4). Local 4p, people-b greedy in the tested seat against three people-b seats sampled at T (600 tables): opponents average 45.9 at T=1, 48.4 at 0.7, 49.5 at 0.5, 50.5 at 0.3, 51.0 at 0.15. So T=1 is weaker than people; **T≈0.3 matches human scores**, and the people-field tests (q0-q2, pp1) were switched to @0.3 before they started. Greedy y5 against people-b@1 at 4p: 86.5 / 70.5% / 58.7 (people-b itself 74.8 / 51.2% / 53.6).

v2 (2026-12-09 22:50 CET): the converter replays 313 of 412 finished base tables (bga_games: wonder-stage purchases orient the ring, unlabelled base games, unscored-stage boards, a final-score check); seats BGA skipped a turn for (timeouts, quits) are dropped. 24,427 decisions. Queued people-a2 / people-b2. Of 1,934 watched tables, 1,508 are unfinished or use expansions (Edifice, Leaders, extra wonders), which the engine cannot replay.

**Real tables play Night.** Of 313 converted BGA tables, 220 mix sides, 88 are all Night and 5 all Day: 961 of 1,348 seats (71%) play Night. The arena and training default to Day, the rarest real table. y5 plays Night zero-shot with a small loss (see Night wonder sides), but people tests should deal random sides: the people-b@0.3 field averages 50.9 there (Day 50.5; BGA 51.2), so T=0.3 holds. q0-q2 and pp0/pp1 now pass `--wonder-sides random`.

k9-search-opp3 (3p, one opponent runs the same 4x256 search for its own rank, no hostility; same deals as k0/k1): **64.8 / 45.9% / 55.8** (opponents 54.4). vs k0 (no searching opponent) -21.9 ± 4.5, points -4.3 ± 0.9; vs k1 (spoiler) +30.2 ± 4.8, points +4.3 ± 0.9. Half of the spoiler's cost is just a strong searching opponent; the hostility costs the other half.

people-a2 (v2, 313 tables): other half 1.139 / 53.0% top-1, the same as people-a on v1 (1.139 / 53.3%). 15% more tables does not visibly move the fit. people-b2: 1.129 / 53.9% (people-b 1.142 / 53.6%).

Tracker fix (crates/agents/src/tracker.rs, uncommitted with the rest of the tracker): when Halikarnassos (Night) built from the pile after an age's sixth turn and Babylon (Night) then took its extra turn, the six-turn solve treated Babylon's kept card as discarded and could hand it to the discard build; a seventh-turn wonder stage (card unseen) also left its card marked discarded. The solve now includes a logged extra turn from the start, and only unplayed seventh cards count as discarded. New test `rebuilds_spectator_logs_with_babylon_and_halikarnassos` (spectator logs, failed on the old tracker at seed 25). BGA conversion: 323 of 412 finished base tables (was 313); the one "no game fits" left is a discard build BGA skipped because nothing was buildable, which the log format cannot say.

q0-ppl3-nosearch (3p, greedy y5 vs two people-b@0.3 seats, random sides, 320 tables): **71.7 ± 3.9 / 56.2% / 57.6** (opponents 51.7; real 3p BGA 51.3, winners 59.0). The no-search baseline for q1 (h11 search) and q2 (people-a rollouts). The people-b field is held out from y5's weights, so this level is clean.

p2c-robust4-y5 (3p vs champion@1, p1b's y5 personas plus --rollout-robust 10, 320 tables): **77.7 / 62.8% / 57.6**. vs h11 -1.4 ± 4.1, points -0.7 ± 0.7; vs p1b -0.9 ± 3.5, points -0.2 ± 0.6. Robust rollouts are a tie: no gain from planning against a worst-case persona.

**ELO in the BGA data.** BGA ratings track results (1,399 seats, correlation 0.34 between rating and score): 1300-1400 46.0 points / 23% wins, 1400-1500 48.6 / 17%, 1500-1600 52.0 / 26%, 1600-1700 54.9 / 32%, 1700+ 56.9 / 35%. Median rating 1538, 90th percentile 1655. Shards v3 (`people/bga-v3.pt`, 25,371 decisions from 323 tables) carry each row's rating; `people.py --elo-min` fits and tests on strong rows only (6,529 rows at 1600+). y5's top-1 is 54.8% on 1600+ rows against 49.6% overall: strong players play more like the AI. Queued (bfe8bd2): people-a3/b3 (v3, all rows), people-a-1600ft / people-b-1600ft (fine-tune people-a2/b2 on 1600+ rows of their half), people-a-1600y (y5 straight to 1600+ rows). Next: calibrate a strong field to the 1600+ mean (about 55) and test the searcher against it.

k7-spoil-half3 (3p, one spoil@0.5:y5 seat, i.e. half own rank, half the searcher's loss; same deals as k0/k1/k9): **37.9 / 18.4% / 52.4** (opponents 55.3). vs k1 (full spoiler) -3.2 ± 4.2, points -0.9 ± 0.7: a half-hostile searcher hurts as much as a fully hostile one. vs k9 (searching, no hostility) -27.0 ± 4.8, points -3.4 ± 0.8.
k8-rival3 (one rival:y5 seat, plays to finish above the searcher): **45.5 / 25.0% / 53.3**. vs k1 +10.9 ± 4.5, points +1.8 ± 0.8; vs k9 -19.3 ± 4.8, points -2.5 ± 0.8. Any hostility toward the searcher costs it most of a searching opponent's damage again; a little spite is as bad as full spite.

people-a3 / people-b3 (v3: 323 tables, timed-out seats dropped, best epochs 56 / 70): other half 1.136 / 52.7% and 1.123 / 54.0% (v2: 1.139 / 53.0%, 1.129 / 53.9%). Small gain; people-b3 is the best people model. (The test sets differ slightly between v2 and v3.)

**Search against a human-like field (3p, random sides, two people-b@0.3 seats, 320 tables, same deals):**

| run | rollouts | strength | win | points | opponents | paired vs q0 |
|---|---|---|---|---|---|---|
| q0-ppl3-nosearch | greedy, no search | 71.7 | 56.2% | 57.6 | 51.7 | - |
| q1-ppl3-h11 | y5@5 (h11) | 88.9 | 81.2% | 60.2 | 51.0 | +17.2 ± 4.3, +2.6 ± 0.9 pts |
| q2-ppl3-roll-pplA | people-a@0.3 | **91.2** | **85.0%** | **61.0** | 49.8 | +19.5 ± 4.3, +3.4 ± 1.0 pts |

q2 vs q1: +2.3 ± 3.5, points +0.8 ± 0.8 (not significant). Search wins 81-85% of 3p games against opponents who score like real BGA players, and the field is held out from y5 (people-a and people-b are fitted on different tables). Rollouts that play like people lean harder into science (25.6 against 21.4): the people model rarely fights over science, and the search exploits it.

q0-ppl4-nosearch (4p, same field): **71.8 ± 3.4 / 45.6% / 57.2** (opponents 50.8).

**Strong-player fits (1600+) do not help.** Clean test is other-strong (1600+ rows of the other half). people-a-1600ft: init (people-a2) 1.034 / 57.6% -> best 1.031 / 57.7%; people-b-1600ft: 1.045 / 57.5% -> 1.050 / 58.4% at its best held-out epoch; people-a-1600y (y5 straight to 1600+ rows): 1.111 / 57.1%, worse than the all-rows models. Their held-out numbers are not clean: --heldout-every 5 puts rows people-a2/b2 trained on into the held-out set. 6.5k rows are too few, and the all-rows model already predicts strong players better (1.03 against 1.14 overall): they are more predictable, not different. A strong field needs another lever (an ELO input, or a stronger base) rather than a separate fit.

Rating as temperature (local probe, people-b3 on half 0, which it never trained on; best temperature per rating band, log-loss at T=1 -> best, top-1): below 1450, 2,677 rows: T 1.30, 1.240 -> 1.214, 50.0%; 1450-1550: T 1.19, 1.146 -> 1.137, 52.5%; 1550-1650: T 1.09, 1.067 -> 1.066, 56.6%; 1650+, 1,552 rows: T 1.00, 1.017, 57.4%. Stronger players pick the model's top move more often, but they are barely sharper (T 1.3 -> 1.0), and sharpening the field cannot reach their scores (T=0.15 averages 51.0 at 4p against 55 for 1600+). What separates strong players is which moves they choose, which 6.5k rows cannot teach. No strong field for now; the average field (people-b@0.3) stays the test.

q3-ppl3-roll-pplA-t1 (rollouts people-a@1, the calibrated prediction): **89.2 / 81.2% / 60.2** (opponents 50.1). vs q0 +17.5 ± 4.2, points +2.6 ± 0.9; vs q1 +0.3 ± 3.4; vs q2 -2.0 ± 3.2. The three rollout models (y5@5, people-a@0.3, people-a@1) tie against the people field; the search gain (+17 to +20) does not depend on modelling people.

q4-ppl3-roll-pplA-y5 (rollout personas people-a@1 | y5@5): **88.7 / 81.2% / 60.5**; vs q0 +17.0 ± 4.3, points +2.9 ± 0.9; vs q1 -0.2 ± 3.4; vs q2 -2.6 ± 3.0. Fourth tie: against the people field the rollout model does not matter. Settled; keep h11 (y5@5) at play time.
q2-ppl4-roll-pplA (4p, same field): **85.8 / 68.8% / 60.3** (opponents 49.7); vs q0-ppl4 +14.0 ± 3.6, points +3.1 ± 0.9.

q6-ppl3-z0 (as q1 but no gate: always the search's best): **87.8 / 80.6% / 58.7**; vs q1 (z 1) -1.1 ± 3.2, points -1.5 ± 0.8. The gate still earns its keep at 256 worlds; keep z 1.

pp1-ppo-vs-pplA / pp0-ppo-vs-y5 (50 min PPO from y5, 3p+4p, random sides, opponents people-a persona@0.3 / y5): quick arena vs champion falls from the first eval (pp0 53.5 -> 50-52 at the end; pp1 45-49). Queued greedy tests against the people field (q9-pp1-3p/4p with pp1 latest, q9-pp0-3p), paired with q0.

Tracker: the saved 2026-12-09 16:00 game (3p, lost 51 to 53) had been cut to its first 2 steps at 23:20 by the running server, which predates the prefix guard in save_game (server started 21:17, fix 21:23); restored from /tmp/7w-review/last.json. Old (greedy rollouts) and new (T=5) search differ on 3 of its 18 decisions (1 with the corrected seating), each worth about +0.1 rank score; building Haven on the last turn instead of discarding it gives 52, still second.

**PPO against the people model transfers to the held-out field.** Greedy, no search, people-b@0.3 field, random sides, paired with greedy y5 (q0) on the same deals:

| network | 3p | 4p |
|---|---|---|
| y5 (q0) | 71.7 / 56.2% / 57.6 | 71.8 / 45.6% / 57.2 |
| pp1 latest (PPO vs people-a persona@0.3, 50 min) | **78.4 / 65.0% / 59.4**: +6.7 ± 4.9, pts +1.8 ± 1.0 | **76.9 / 56.9% / 59.2**: +5.1 ± 3.9, pts +2.0 ± 1.1 |
| pp0 best (PPO vs y5, 50 min; control) | 73.9 / 59.7% / 57.8: +2.2 ± 4.6, pts +0.2 ± 0.9 | - |

Pooled over 3p and 4p: about +5.9 ± 3.1 strength, +1.9 ± 0.7 points. pp1 loses to the champion in the quick arena (45-49 against y5's ~53) but gains against people, and the control trained the same way against y5 does not, so it learns something about the people model's play. people-a and people-b are fitted on disjoint tables, but both start from y5 and share its quirks, so part of this may exploit the models rather than people. Queued: q10-pp1-search3 (does the gain survive search? pair with q1) and pp2-ppo-vs-pplA-long (150 min).

**Old search vs new search on the human-like field** (people-b@0.3, random sides, 320 tables, paired on the same deals):

| run | setting | result | paired |
|---|---|---|---|
| q8-ppl3-y5plain | y5, 4×256, z1, greedy rollouts (the old app search) | 80.7 / 69.4% / 59.1 | vs q0 (no search) +9.0 ± 4.6, pts +1.5 ± 0.9; vs q1 (T=5 rollouts) **−8.2 ± 3.5**, pts −1.1 ± 0.8 |
| q1-ppl4-h11 | y5, 4×256, z1, T=5 rollouts, 4p | 83.8 / 65.9% / 60.2 | vs q0-ppl4 +12.0 ± 3.6, pts +3.0 ± 0.9 |
| q5-ppl4-h11-8c | same, 8 candidates | 87.7 / 72.5% / 60.6 | vs q1-ppl4 +4.0 ± 2.9, pts +0.3 ± 0.8 (1.7× the time) |

So the T=5 rollouts (h11) are a real gain against people over the old greedy-rollout search, about +8 at 3p.
Eight candidates instead of four may add a little at 4p; it isn't significant yet.

**Search gate on the human-like field (3p).** q7-ppl3-z2 (z=2): 87.2 / 75.9% / 59.8. Paired: vs z1 (q1) −1.7 ± 3.0, pts −0.4 ± 0.7; vs z0 (q6) −0.6 ± 3.2, pts +1.1 ± 0.8.
z0, z1 and z2 are all within noise of each other. z1 is the nominal best, so it stays the default.

**PPO-vs-people under search.** q10-pp1-search3 (pp1 latest, 4×256, z1, T=5, 3p): 87.7 / 77.8% / 59.8. Paired: vs y5 with the same search (q1) −1.2 ± 3.7, pts −0.4 ± 0.9; vs pp1 greedy (q9) +9.2 ± 3.8.
pp1's greedy edge (+6.7) is gone once search sits on top: search already covers what PPO against the people model learned.

**Human-model rollout opponents, pooled.** People-a@0.3 rollouts (q2) vs y5@5 rollouts (q1): 3p +2.3 ± 3.5, pts +0.8 ± 0.8; 4p +2.0 ± 3.3, pts +0.1 ± 0.9.
Pooled that is about +2 ± 2.4, not significant. Queued q2/q1 again at 960 tables (3p) to settle it.
A concrete case from a real game (2026-12-09): simulated by y5, one opponent takes Town Hall 100%, while people-b3 gives that opponent's wonder stage 67%.
The real opponent built the wonder stage, Town Hall went round to the next seat, and that decided the game.
The same game, replayed with each search's real rule (4×256, z1, three seeds each; later moves as logged where legal):
- y5 greedy rollouts play Senate, the real game, lost 51–53.
- T=5 rollouts play Arena, then Lodge: lost 49–51.
- people-a@0.3 rollouts (q2) play Arena, then Palace: won 55–53. Lodge comes back round at turn 6.
- people-b3@0.3 rollouts play Senate: lost.
q2's Palace was y5's own pick, made because every move tied near 100% in its worlds. It won by luck, not foresight; one game is no evidence.

**Rollout temperature on the human-like field (3p, 4×256, z1).**

| T | result | vs T=5 (q1) | vs greedy (q8) |
|---|---|---|---|
| 2 (q11) | 86.3 / 78.1% / 59.5 | −2.6 ± 3.7, pts −0.7 | +5.6 ± 3.9 |
| 5 (q1) | 88.9 / 81.2% / 60.2 | — | +8.2 ± 3.5 |
| 10 (q12) | 86.8 / 78.4% / 59.6 | −2.1 ± 3.5, pts −0.6 | +6.1 ± 4.0 |

The curve is flat from 2 to 10. Any sampling beats greedy rollouts, and T=5 stays the default.

**512 worlds (q13-ppl3-w512, 3p, T=5):** 90.5 / 83.1% / 60.0. Paired vs 256 worlds (q1): +1.6 ± 2.9, pts −0.2 ± 0.8, at twice the time. Not worth it.
Queued q16-ppl3-8c, 8 candidates at 3p, to pool with the 4p result (+4.0 ± 2.9).

**Human-model rollouts settle ahead (3p, 960 tables, people-b@0.3 field).**

| run | rollout opponents | result |
|---|---|---|
| q14-ppl3-h11-960 | y5 at T=5 | 88.9 / 80.2% / 60.4 |
| q15-ppl3-pplA-960 | people-a at 0.3 | **92.5 / 86.9% / 61.4** |

Paired, q15 minus q14 is **+3.6 ± 1.8, pts +1.0 ± 0.5**. With the 4p 320-table result (+2.0 ± 3.3) that pools to about +3.3 ± 1.6.
Caveat: people-a and the people-b field are fitted to the same BGA population, so they agree with each other more than either agrees with a given friend.

**8 candidates at 3p (q16):** 87.4 / 78.1% / 59.4. Paired vs 4 candidates (q1): −1.5 ± 3.4, pts −0.8. With 4p (+4.0 ± 2.9) that pools to about +1.7 ± 2.2. Not worth the time; 4 stays.
**4p confirmation (960 tables, people-b@0.3 field):** y5 T=5 rollouts (q17) 85.3 / 68.4% / 60.3; people-a@0.3 rollouts (q18) 86.0 / 70.1% / 60.6. Paired q18 − q17: **+0.7 ± 1.8, pts +0.4 ± 0.5**, at 30% more time (8449 s vs 6494 s).
Pooling 3p (+3.6 ± 1.8), 4p (+0.7 ± 1.8) and the earlier 4p 320-table run (+2.0 ± 3.3) gives about **+2.1 ± 1.2**. The gain is real but small, and at 4p it is within noise.

**pp2 (PPO vs people-a, long) without search, people-b@0.3 field, 320 tables.**

| players | y5 greedy (q0) | pp2 greedy (q19) | paired pp2 − y5 |
|---|---|---|---|
| 3 | 71.7 / 56.2% / 57.6 | 79.7 / 69.1% / 60.7 | +8.0 ± 4.8, pts +3.1 ± 1.1 |
| 4 | 71.8 / 45.6% / 57.2 | 76.4 / 60.0% / 59.6 | +4.6 ± 4.4, pts +2.4 ± 1.0 |

At 3p pp2 ties pp1 (+1.2 ± 4.4, pts +1.3 ± 0.9), so the longer run bought little. The search is still ahead: y5 search with people-a rollouts is 92.5 at 3p. pp1's gain vanished under search (q10), so pp2 is only worth keeping as a no-search fallback.

## 2026-12-10: fresh BGA games as a test set

The watcher doubled the finished base games: 426 at the v3 snapshot, 882 now. The 456 new tables (327 games that replay, 24,554 decisions, 5,529 at 1600+) were seen by no model, so they test both halves.
Scores below are log-loss on the played moves (lower is better) and top-1. "best T" refits a temperature on the test rows themselves, an upper bound.

| model | all rows | 1600+ rows | best T (all) |
|---|---|---|---|
| uniform | 2.046 / 16.6% | 2.055 / 16.4% | |
| y5 | 10.72 / 48.4% | 9.37 / 53.9% | 15 → 1.545 |
| people-a (v1) | 1.168 / 52.5% | 1.077 / 56.2% | 1.19 → 1.152 |
| people-b (v1) | 1.169 / 51.9% | 1.085 / 56.0% | 1.19 → 1.158 |
| people-a-anchor | 1.180 / 52.5% | 1.088 / 56.8% | 0.97 → 1.180 |
| people-a2 | 1.160 / 52.5% | 1.075 / 56.3% | 1.19 → 1.146 |
| people-b2 | 1.154 / 52.5% | 1.069 / 56.5% | 1.19 → 1.144 |
| people-a3 | 1.158 / 52.4% | 1.079 / 56.3% | 1.19 → 1.148 |
| **people-b3** | **1.152 / 52.6%** | **1.064 / 56.4%** | 1.19 → 1.143 |
| people-a-1600ft | 1.166 / 52.6% | 1.074 / 56.8% | 1.27 → 1.146 |
| people-b-1600ft | 1.182 / 52.6% | 1.073 / 57.1% | 1.19 → 1.060 (1600+) |
| people-a-1600y | 1.267 / 51.5% | 1.147 / 56.3% | 1.36 → 1.214 |

- Every people model generalises to games played after it was fitted: the scores match the old held-out numbers. people-b3 stays the best.
- More data helped only a little: from v1 (268 games) to v3 the loss fell 0.015 nats.
- All people models are about 19% too sure on new games (best T 1.19). Sampling at T=0.3 for the field is unaffected, but a calibrated rollout model would use ~1.2× softer logits.
- The 1600+ fits help only on 1600+ rows, and only by a hair (b-1600ft 1.073 vs b3 1.064 raw).
- The field still matches real scores. Real new games average 52.7 points at 3p and 51.2 at 4p; the people-b@0.3 field averages 51.7 and 50.8. Players rated 1600+ average 55–56.

Next, the refit on all 882 tables (people/bga-v4.pt, 650 games, 49,925 decisions): people-a4 and people-b4 from y5, and people-b4-from3. Compare a4 vs a3 on the new games' half-1 rows and b4 vs b3 on their half-0 rows, which neither has seen.

## 2026-12-10: simple models for human moves (local)

Trained on bga-v3 (old tables), tested on the 456 new tables (24,554 decisions). Log-loss on the played moves / top-1 (ties split evenly). Scripts were in /tmp (simple_models.py, lgbm_model.py, net_mix.py); `people_baselines.py` now does this.

| model | train rows | all | 1600+ |
|---|---|---|---|
| uniform | | 2.046 / 16.6% | 2.055 / 16.4% |
| kind only (build/wonder/discard) | half 1 | 1.492 / 26.9% | 1.513 / 26.1% |
| card popularity (card × kind) | half 1 | 1.387 / 38.4% | 1.375 / 39.3% |
| conditional logit (action features + card) | half 1 | 1.295 / 45.1% | 1.284 / 46.8% |
| factorization machine (features × observation, rank 16) | half 1 | 1.201 / 49.7% | 1.147 / 52.4% |
| MLP from scratch | half 1 | 1.214 / 49.6% | 1.148 / 52.9% |
| gradient-boosted trees (pointwise, softmax per decision) | half 1 | 1.149 / 51.5% | 1.094 / 55.1% |
| people-b3 (y5 fine-tuned) | half 1 | 1.152 / 52.6% | 1.064 / 56.4% |
| factorization machine | both | 1.177 / 50.8% | 1.118 / 53.9% |
| MLP from scratch | both | 1.172 / 50.6% | 1.124 / 53.7% |
| **gradient-boosted trees** | both | **1.122 / 52.8%** | **1.060 / 56.6%** |
| mix: b3 + trees (half 1) | | 1.110 / 53.1% | 1.044 / 57.0% |
| **mix: b3 + trees (both)** | | **1.099 / 53.7%** | **1.029 / 57.3%** |
| mix: b3 + a3 | | 1.144 | 1.061 |
| mix: b3 + a3 + b2 + a2 | | 1.143 | 1.060 |

- On the same rows, plain gradient-boosted trees tie people-b3 overall and trail it on 1600+ players. On both halves they beat every network.
- The trees and the network are complementary. Averaging their probabilities gains 0.04–0.05 nats, against 0.008 from averaging networks, which is more than doubling the data gave the networks. The y5 init seems to keep the network near good play, and the trees catch human habits it misses.
- Networks from scratch (MLP, factorization machine) trail both: the y5 init is worth ~0.05 nats.
- Trap: the labeller lists the card a player built first among the builds (the guessed hand puts known cards first). Argmax ties then leak the answer: a kind-only model scored 83% top-1. Networks never tie, so their numbers stand, but any tie-breaking metric must split ties.
- Now committed as `people_baselines` (69c6ee1, scikit-learn in the ml group). With its own validation set the half-1 trees reach 1.142 / 52.3% (1600+ 1.084), and mixed with b3 1.105 / 53.4% (1600+ 1.037). Both halves: unchanged at 1.122.

## 2026-12-10: exploratory analysis of human play (BGA)

650 finished base games that replay (2,747 seats, 1,391 distinct players). Split: train 290 games / val 33 (every tenth older table by hash) / test 327 (finished after the v3 snapshot). Found on train, checked on test. Scripts: /tmp/q5/scripts/eda_build.py, eda.py, y5_agree.py.
"rel" is a seat's score minus its table's mean; "excess win" is the win rate minus 1/players.

- Players: median 1 game each; 106 players have 5+ games. Ratings: quartiles 1454 / 1532 / 1596, 24% of seats 1600+. Only 0.5% of seats timed out.
- Rating predicts results, consistently on test: 1300–1400 −3.6 rel / −15% excess win; 1600–1700 +2.2 / +9%; 1700+ +3.3 / +17%.
- People play y5's top move more as their rating rises (test): 41% (<1400), 45%, 50%, 54% (1600–1700), 55% (1700+). Train agrees. Independent evidence that y5's choices are what strong people do.
- Points (test, all): civilian 13.6, commercial+guild 10.3 (the engine folds guilds into commercial), science 10.7, wonder 7.4, military 5.5, treasury 4.1. Winners gain most from military (+3.4 over the rest) and science (+3.6), then commercial (+2.2).
- Our AI scores very differently. q17 (search, 4p): science 23.2, military 3.8. q15 (3p): science 26.1. Humans at 4p, 1600+: science 11–12, military 6–6.4, commercial 11–12. The AI is a science specialist.
- Science competition is real (test): seats with 5+ greens score 37.3 science when their neighbours built 0–2 greens, 30.5 with 3–5, and 27.7 with 6+, where the excess win turns negative (−5%). Train shows the same.
- Boards (relative score correlates 0.78 between train and test): Halikarnassos Night (+3.4 / +1.6) and Rhodos Night (+1.8 / +2.5) are strong; Olympia Night (−2.7 / −2.4) and Babylon Day (−2.4 / −3.7) are weak. Day sides are played less (BGA tables mostly pick Night).
- Playstyle clusters are weak. k-means on what a seat spent its turns on gives a validation silhouette of only 0.16 at k=2, falling with k. At k=4: commerce+military (yellow/red), resources+guilds, science, civilian (blue). Commerce+military does best (test +1.2 rel, +6% excess win) and is more common among 1600+ players (29% vs 15% below 1400); civilian-heavy is most common below 1400 (36%).
- Players barely keep a style: among 166 players with 4+ games, their usual cluster covers 54% of their games against 49% by chance. Styles follow the deal, so per-player personas are not worth building yet.
- Timing (unchanged train to test): wonder stages take 7% of age-1 turns, 19% of age 2, 16% of age 3; discards 2% / 3% / 5%.

## 2026-12-10: the tracker app plays the best human-field search

The app's search was the old one (greedy rollouts, every move, 512 worlds, no gate; q8 scored 80.7 on the people-b@0.3 field). Its defaults now match q15, the best measured there (92.5 / 86.9% / 61.4 at 3p): y5, top 4 moves x 256 worlds, z = 1 gate, people-a@0.3 playing the other seats in the rollouts. The rollout opponents (any listed network, or the advising one, at T 0 / 0.3 / 1 / 5) and the model are pickable in settings; every action network from the hub is listed.

## 2026-12-10: people-a4 / people-b4 refit on twice the data, clean test

v4 = the v3 tables plus the new tables (bga-new4). Each refit trains only on its seat half of v4, so the other half of the new tables is a clean test: people-a* is scored on half 1, people-b* on half 0. Script: /tmp/q5/scripts/people_test_half.py. Log-loss / top-1; "best T" refits a temperature on the test rows (an upper bound).

| model | rows | all | 1600+ | best T (all) |
|---|---|---|---|---|
| uniform | half 1 | 2.047 / 16.5% | 2.061 / 16.3% | |
| people-a3 | half 1 | 1.150 / 52.8% | 1.083 / 56.6% | 1.19 → 1.141 |
| **people-a4** | half 1 | **1.121 / 53.3%** | **1.044 / 56.8%** | 1.11 → 1.114 |
| people-b3 | half 0 | 1.161 / 52.2% | 1.065 / 56.3% | 1.19 → 1.150 |
| **people-b4** (from y5) | half 0 | **1.138 / 52.7%** | **1.040 / 57.7%** | 1.11 → 1.130 |
| people-b4-from3 (from b3) | half 0 | 1.138 / 52.7% | 1.041 / 57.4% | 1.19 → 1.130 |

- Doubling the data gains 0.023–0.029 nats overall and 0.025–0.039 on 1600+ players. Top-1 moves less (+0.5 pt).
- Starting from b3 instead of y5 changes nothing. The 1.077 seen in training was its validation split, which overlaps the old tables b3 had seen.
- The v3 models were slightly underconfident on new tables (best T 1.19). The v4 ones are better calibrated (1.11).
- The refits are not yet compared with the trees, which gained 0.05 when mixed with b3. The grouped-CV baseline runs (pb-cv-boost, pb-cv-leaves) are on molab.

## 2026-12-10: baselines tuned by grouped 5-fold CV (molab: pb-cv-boost, pb-cv-leaves)

Train/CV: all 323 v3 games (25,371 decisions), 5 folds grouped by game; each family keeps its lowest-CV setting (8 tries for tree families). Test: the new tables, once (24,554 decisions, 5,529 rated 1600+). Log-loss / top-1, ties split.

| model | best setting | CV loss | test all | test 1600+ |
|---|---|---|---|---|
| uniform | | | 2.046 / 16.6% | 2.055 / 16.4% |
| popularity | any weight decay | 1.374 ± 0.003 | 1.384 / 38.5% | 1.374 / 38.8% |
| CART | depth 8, leaf 100 | 1.290 ± 0.006 | 1.284 / 44.4% | 1.264 / 47.5% |
| logit | weight decay 0.1 | 1.277 ± 0.004 | 1.290 / 45.6% | 1.282 / 46.8% |
| random forest (100 trees) | sqrt features, leaf 20, unbounded depth | 1.219 ± 0.007 | 1.234 / 48.8% | 1.202 / 52.2% |
| **gradient-boosted trees** | 63 leaves, leaf 400, L2 10, all features | **1.111 ± 0.006** | **1.106 / 54.1%** | **1.041 / 57.6%** |
| people-b3 (earlier, same test) | | | 1.152 / 52.6% | 1.064 / 56.4% |

- Boosting beats everything, including the networks. The forest trails it by 0.13 nats, about as far as the logit trails the forest. A single CART tree is no better than the logit.
- The tuned trees, as an average of 5 fold models, gain 0.016 over the single-split trees (1.122). They prefer big leaves (400 rows) and strong L2: the data is small and noisy.
- The trees + b3/a3 mixture step first crashed: the queue resolves only whole `hf:` arguments. It was fixed in 4f2ed2d and rerun as pb-cv-mix:

| mixture (even, of probabilities) | test all | test 1600+ |
|---|---|---|
| people-b3 + tuned trees | **1.091 / 54.2%** | **1.019 / 58.2%** |
| people-a3 + tuned trees | 1.094 / 53.9% | 1.025 / 57.9% |
| (earlier) people-b3 + single-split trees | 1.099 / 53.7% | 1.029 / 57.3% |

- The best predictor of people so far is the mix of tuned trees and b3. It gains 0.015 over the trees alone and 0.061 over b3 alone. Tuning shrank the network's share of the gain: the trees now do most of the work.
- Next lead: tune trees on v4 and mix them with b4 or a4, scored on the half of the new tables that the network never saw.

## 2026-12-10: app rollout opponents, people-a3 vs people-a4 (molab r-ppla*)

The app's search (y5, top 4 x 256 worlds, z = 1 gate) on the same 960 deals per player count, against the held-out people-b4@0.3 field. Only the rollout opponent differs (T 0.3). Paired differences, 95% interval.

| players | rollout opponent | strength | win | points | field points |
|---|---|---|---|---|---|
| 3 | people-a3 | 91.7 | 85.5% | 62.5 | 50.4 |
| 3 | people-a4 | 92.8 | 87.3% | 62.6 | 50.5 |
| 3 | a4 − a3 | +1.1 ± 1.6 | | +0.1 ± 0.5 | |
| 4 | people-a3 | 87.8 | 72.1% | 61.3 | 49.8 |
| 4 | people-a4 | 87.2 | 72.3% | 61.3 | 49.8 |
| 4 | a4 − a3 | −0.7 ± 1.6 | | −0.0 ± 0.5 | |

- No difference. a4 predicts people 0.03–0.04 nats better, but the search scores the same. The app keeps people-a3.
- Within this range, a better prediction of people doesn't change which move the search picks. So the trees mix or its distillation (another 0.03 nats) is unlikely to pay off as a rollout opponent either.

## 2026-12-10: does the search judge real human moves correctly? (local, real_regret)

All 456 fresh BGA tables (finished after v3, so unseen by people-a); 327 replay, 1,343 seats, 24,549 decisions. At every human decision the app's search (y5, people-a@0.3 rollouts, 64 worlds) scores the network's top 4 moves plus the move played. Regret = the advice's mean points minus the human move's. The advice is picked on half the worlds and measured on the other half. Scripts: py7wonders_ml.real_regret, py7wonders_ml.real_regret_analysis; the results file was in /tmp and is gone (no names or table ids).

- People agree with the advice 49.6% of the time (with the network's top move 50.7%). They lose 0.80 search-points per decision, 14.6 per game.
- **The judgement transfers in direction, at about 0.4 of its size.** A seat's real score relative to its table against its regret relative to the table: slope −0.37 [−0.42, −0.31] (rank score −0.50). A seat's regret is reliable (split-half 0.93), so noise explains little: the corrected top-move slope is −0.44. Slopes run from −0.18 at 3p to −0.5 at 6–7p.
- By quintile of regret relative to the table: real relative points +4.7 / +1.6 / +0.3 / −1.8 / −4.7, wins 45% / 36% / 26% / 13% / 11%.
- So following the advice is worth roughly 0.4 × 14.6 ≈ 6 real points per game to an average BGA player (an extrapolation). For scale, winners average about +9 over their table.
- Regret falls with rating: 20.5 per game below 1400, 16.8, 13.1, 10.6 at 1600–1700, 12.0 at 1700+ (811 decisions). It is flat across the turns of an age.
- Calibration against real rank score: the network's value has r 0.45, about right on average (0.526 vs 0.519) and overconfident at the top (0.81 → 0.76). The search's estimate for the move played predicts better (r 0.59) but is optimistic by 0.07 overall (0.94 → 0.83 at the top). It assumes the seat plays y5 from then on.
- Why only 0.4: the rollouts continue the seat as y5 and the others as people-a. A point the search sees after a move needs y5's follow-up to collect, and real people do not supply it. So the search overstates the size of differences on human tables, but ranks moves in the right direction.

## 2026-12-10: is y5 the right continuation for the judged seat? (local, real_regret --continuation people)

The same search, but after the forced first move the judged seat plays as people-a@0.3 instead of y5 greedy. 57 games (243 seats) were run in both modes; the people run was cut at the 2h limit, so this is the shared subset.

| continuation | advice slope | top-move slope | search's rank estimate for the move played (real 0.522) |
|---|---|---|---|
| y5 (app) | −0.26 | −0.34 | 0.594 |
| people-a@0.3 | −0.22 | −0.34 | 0.494 |

- The continuation fixes the level (y5 is optimistic, people slightly pessimistic) but not the slope. So the bullet above is wrong about the cause: the 0.4 gap is not y5's follow-up. More likely the opponent model, or people adapting after a mistake (a lost card leads elsewhere, not to a lost point).
- For advising the user, y5 is the right continuation: the advice assumes they then play well, and it ranks moves the same.

## 2026-12-10: mistake catalogue, what people lose points on (local, mistakes.py)

From the same 24,549 decisions: each disagreement with the advice is grouped by what the person did against what the search advised. A move's type is its card colour, a wonder stage or a discard. Regret is in search points (cross-fitted as above). Scripts: py7wonders_ml.real_regret_mistakes, real_regret_transfer.

Costliest pairs, all players (19,619 regret points; age 1 30%, age 2 37%, age 3 33%):

| did → advised | share of regret | points each |
|---|---|---|
| brown → grey | 5.3% | 3.9 |
| brown → wonder stage | 4.2% | 2.1 |
| red → wonder stage | 4.2% | 2.2 |
| brown → green | 4.1% | 3.2 |
| brown → red | 3.1% | |
| brown → yellow | 2.4% | |
| red → purple | 2.1% | 3.7 |
| blue → wonder stage | 1.8% | 0.9 |

- 1600+ players (5,530 decisions, 0.60 per decision) make the same mistakes in a slightly different order: brown → green 6.2%, brown → grey 5.7%, red → wonder 4.8%, brown → wonder 3.7%.
- Advised cards people skip most costly: Press, Apothecary, Stables, Workshop, Scriptorium, Archery Range, Loom, Library, Glassworks. Played instead: Sawmill, Clay Pool, Quarry, Stone Pit, Ore Vein, Castrum.
- In short: too many brown resources, built instead of grey goods, early science and wonder stages; and red built instead of a wonder stage or a guild.

Does each kind of mistake cost real points? Seat-level regression of real relative points on the seat's regret per group (relative to its table), bootstrapped by game; −1 means a search point is a real point:

| group | real points per search point |
|---|---|
| brown played instead | −0.34 [−0.43, −0.24] |
| advised green | −0.20 [−0.32, −0.09] |
| advised wonder stage | −0.20 [−0.34, −0.07] |
| advised grey | −0.32 [−0.51, −0.13] |
| red played instead | −0.63 [−0.81, −0.46] |
| other | −0.52 [−0.59, −0.44] |

- All groups are real, but the search overrates the advised green and wonder-stage moves most: only 0.2 of their search value shows up at the table. Red-instead mistakes transfer best (0.6).
- In real points, the leaks rank: brown over-building (≈0.34 × its regret), then red instead of stages and guilds. The "build science early" advice is the least trustworthy part of the search's judgement on human tables.

## 2026-12-18: which BGA games the converter drops, and the ring's direction (local)

Of the 12,776 finished base games that reach the converter (`bga_games`),
10,401 replay. 2,375 (18.6%) are skipped as "no trading-post purchase
orients the ring": war pairs give the ring but not its direction, and only
a seat holding exactly one trading post that buys raw goods at 1 coin says
which way it runs. 2,116 of them are games where one seat holds **both**
posts (buys at 1 coin from both sides: no signal); 163 have no post at all.

**Bias.** Games where someone takes both posts are 19% of finished base
games but 3.1% of the kept set (326 of 10,401): 87% of them are dropped,
91% at 3-4 players. The kept set nearly never shows a seat taking the
second post. Keep rate by players: 3p 74%, 4p 79%, 5p 82%, 6p 81%, 7p 92%.
Elo barely moves (kept mean 1531, dropped 1522). The other 416 drops
(war ring, boards, discard builds, < 18 turns) are 48% tables with a
timeout or quitter, against 1.5% of kept ones. Before the converter,
turn-based base tables are complete 60% of the time against 99% for
real-time, so the set is 6% turn-based.

**Rules cannot orient those games.** Without a one-sided post, the rules
are mirror-symmetric: trade costs 2 from either side, Marketplace and guilds
count both neighbours. Every move and the final scores fit both directions;
only the hand passing differs, and spectators never see hands. Purchases at
2 coins from the side a single post does not cover add only 74 games.

**People-model likelihood** (`/tmp/bga_direction.py`). The tracker rebuilds
every hand from the cards later played out of it, so the two directions
give each seat different hands. Sum log P(played move) under people-a in
each direction. Validated on 296 recent kept games, mirrored with the two
posts swapped (same rules, only the passing differs):

| margin (log-likelihood) | games decided | right |
|---|---|---|
| any | 100% | 73% |
| > 3 | 61% | 83% |
| > 5 | 43% | 84% |

3p 59% right, 7p 8/8. A real signal but too weak to label by: wrong in one
of six even when sure. At most a soft orientation with a confidence.

**Fix going forward.** A running game's page (`gameui.completesetup`) gives
spectators `playerorder` and each player's `no` and board (no `neighbours`;
that field is the viewer's). An ended table has no game page. `bga_watch`
now reads it once per listed table into `record["seating"]` (at most
`SEATING_TRIES_MAX` tries). To check: that `playerorder` always runs the
same way as the posts' ring, then let `seat_ring` use it.

**Ideas not done.**
- Weight the kept games where one seat holds both posts up (~7x, 3.1% →
  19%) so the training mix matches the field. Cheap, high variance (326
  games stand for 2,442). Could weight per stratum (players x posts) the
  same way.
- Keep the 2,375 games with an arbitrary direction and a flag
  `orientation_known: false` (or the likelihood's guess and its margin),
  for uses where direction does not matter.

**Found: BGA's note order orients every game** (`/tmp/bga_note_order.py`).
Within a packet, BGA emits the per-player notes (`coinDelta`,
`setPlayerCounter`) seat by seat, going left round the ring. Each packet
that holds one such note for every player votes for a direction (about 30
packets per game). On all 10,416 kept games the majority agrees with the
trading posts, by at least 22 votes (median 31). A few packets per game
disagree or fit neither (likely packets spanning two resolutions), so take
the majority, not any one packet. It orients all 2,378 dropped games, by at
least 12 votes. Now in `bga_games.ring_direction` with the posts and
the watcher's seating; the filter then replays 12,803 tables (was
10,401), and no table has sources that disagree.

**`playerorder` checked** (`/tmp/bga_seating_check.py`, 17:15 CET): on the
29 finished games since the watcher change that the posts orient,
`playerorder` runs left round the ring in all 29. 230 tables read their
seating; 27 tables updated since then have none (first seen after they
ended), with no seating errors.

## 2026-12-18: Phase 0, dataset base-v2 (local)

Snapshot `data/bga-snapshots/2026-12-18` (26,603 records, gitignored).
`split.py build` freezes a dataset by table hash: buckets 0–79 train,
80–89 val, 90–99 test. Within a split it takes tables in hash order up
to a fixed count and keeps the surplus as a reserve. Test is sealed
(`--final-test`). The converter commit is recorded, and readers refuse a
dataset whose converter files changed since.

**base-v1 was superseded within the hour.** Labelling train crashed on a
table with no BGA final scores whose rebuild never finished: `replay`
compared `None == None` and kept it. Fixed in `bga_games.replay` (db147fa),
which dropped one table. base-v1 is kept only as
`base-v1.superseded.json`.

**base-v2** (converter db147fa): 10,000 / 1,000 / 1,000 base tables.
Eligible: train 10,248 of 10,700 complete (95.8%), val 1,282 of 1,325
(96.8%), test 1,308 of 1,357 (96.4%). Train drops: ring direction from war
pairs only 104, no game fits 99, several boards fit 85, unknown board 77,
the user's own tables 42, under 18 turns 32, hotseat 9, scores differ 3,
no final score 1.

Shards (`people_label`, schema v3 with seat, rating, turn, Night, score
and rank columns): train 752,773 decisions in 10 shards, val 75,752. Both
are on the hub under `people/base-v2/`. No test shard exists. Night is
68.6% of val decisions.

**Fidelity targets** (`bga_eda`, train, 41,391 seats; aggregates in
`bench/fidelity-base-v2.json`). Mean points per seat: 3p 52.8, 4p 51.2,
5p 51.9, 6p 51.6, 7p 51.9. By category: civilian 13.7, science 10.7,
commercial (guilds included) 10.2, wonder 7.4, military 5.5, treasury
4.1. 4p by rating: <1400 44.8 pts / 15% win, 1700+ 54.8 / 38%. Discards
per age 0.14 / 0.24 / 0.28; wonder stages per age 0.42 / 1.29 / 0.79.

## 2026-12-18: B-ref and the people learning curve (molab, from 19:21 CET)

**B-ref** is y5's recipe simplified and run at today's code on random
Day/Night sides (`docs/roadmap.md`, Phase 2): imitate the tuned bot, PPO
22,000 + 22,000 iterations with y5's flags and shaping, then 2,300 fork
iterations. The runs are bref1-imitate (fb3e4fa), then bref1-ppo-a/-b and
bref1-forks at f907010, where best.pt is judged on random sides
(`quick-random`). bref-imitate (Day only) was stopped after 3 minutes.
bref1-imitate: 100 iterations in 4 minutes, agreement 0.856, best quick-random
strength 11.6 (the tuned teacher's level); bref1-ppo-a started 19:28 CET.
The worker log and hub commits are in UTC.

bref1-ppo-a finished at 23:49 CET (22,000 iterations): best quick strength
54.0 against the champion, within y5's noisy 53-56 on the same arena.
Its quick strength by eval (every 2,000 iterations): 42.6, 44.7, 45.7,
52.9, 52.0, 50.9, 48.5, 52.1, 53.6, 52.5, 54.0, a plateau from 8,000 on.
So bref1-ppo-b (the same for 22,000 more) was stopped after 25 minutes and
bref1-forks-a starts from ppo-a's best instead; judge B-ref against y5 with
the standard suite and `compare` after it.

bref1-forks-a finished at 02:35 CET on 2026-12-19 (2,300 iterations, best quick-random
strength 56.9 at iteration ~1,700). Against y5, greedy, paired on the same
deals:

| suite | B-ref | y5 | `compare` B-ref - y5 |
|---|---|---|---|
| standard (Day boards) | 53.9 ± 1.8 | 56.5 ± 1.6 | -2.6 ± 2.2, y5 stronger |
| sides (random and Night boards) | 55.8 ± 1.7 | 54.9 ± 1.7 | +0.9 ± 2.1, not significant |

B-ref ties y5 on the boards people pick and loses a little on Day-only
tables, the boards y5 trained on: about what random sides should cost.
The Day loss is just past noise, so the missing PPO stage stays the first
suspect if the people-field test also falls short. That test (b1-*, queued
at 219813f) plays both on f4's field, 4p, random sides, 320 tables, with
the app's search (4 x 256, z = 1, people-a@0.3 rollouts) and without.

b1 results (people field pf2-b-e120@1^0.05:big-ppo-shaping-2, 4p, random
sides, the same 320 deals; strength / win / points):

| | B-ref | y5 |
|---|---|---|
| greedy | 73.6 / 49.4% / 58.1 | 70.5 / 46.2% / 57.5 |
| app's search | 83.4 / 65.6% / 59.9 | 85.9 / 69.1% / 59.6 |

Each gap is inside the ±2.6-3.6 intervals, and they point opposite ways
(the runs saved no per-table files, so no paired test). y5 with search
reproduces f4 exactly (69.1%, 59.6), as the same code and deals should.
**B-ref is accepted as the reference** with one exception to the rule:
it loses the Day-only standard suite by 2.6 ± 2.2, just past noise. Day
tables are 5 of 313 real BGA tables, and B-ref gains as much on random and
Night boards, so the gap reads as the price of training on random sides.

**People-model learning curve** (pf2-curve-NNN): y5 fine-tuned on half A
of base-v2 train, limited to the first N games, 30 epochs, judged on val.
Uniform play scores 2.044 val log-loss.

| train games | train rows | val log-loss | val top-1 |
|---|---|---|---|
| 600 | 20,595 | 1.0917 | 55.3% |
| 1,200 | 40,601 | 1.0643 | 56.2% |
| 2,500 | 84,906 | 1.0399 | 56.8% |
| 5,000 | 169,899 | 1.0206 | 57.6% |
| all of half A (~10,000) | 337,646 | **1.0033** | **58.3%** |

Each doubling of the data still gains 0.017-0.027 log-loss, shrinking
slowly, and every fit was still improving at epoch 30 (a fit of all
games takes 3 minutes on the GPU). So more data and more epochs both
help; the curve has not flattened at 10,000 games.

## 2026-12-18: Problem first, hypotheses 1 and 5 on the tracker games (local)

The 51 saved tracker games (`data/tracker-games`; 48 finished, 49 followed
from BGA) are the user's games behind the roadmap's real-vs-arena table.
The scripts print no names; per decision they compare the viewer's
logged play with the app's gated advice (`gatedLeader`: the network's top
move unless the search's best beats it at z > 1).

**Hypothesis 1 (advice not followed) is out.**
- The viewer played the gated advice in 876 of 880 decisions (99.5%).
  The search overrode the network's top move in 251 (28.5%), and 211
  of the moves played (24%) had network probability below 5%.
- Only 3 moves were played before the search finished.
- Settings did change often: 418 decisions (47.5%) ran the defaults
  (y5, 4 moves × 256 worlds, people-a@0.3 rollouts); the rest mostly
  1,000-8,000 worlds over 8 or all moves. All used y5 and people-a@0.3.
  The override rate barely moves with the setting (26% at 256 × 4,
  27-42% above).
- Games mostly at default settings: 24 games, win 41.7%, 58.2 points;
  mostly heavier search: 24 games, 33.3%, 56.0. Within noise, and both
  far below the arena (72% at 4p, 85% at 3p). Settings do not explain
  the gap.

**Hypothesis 5 (overconfident search) holds.** The advised move's search
win chance against the real result, all 869 searched decisions:

| predicted | decisions | predicted win | real win |
|---|---|---|---|
| 0.0-0.1 | 180 | 2.4% | 0.0% |
| 0.1-0.3 | 108 | 19.7% | 13.0% |
| 0.3-0.6 | 202 | 43.9% | 22.3% |
| 0.6-0.8 | 107 | 69.1% | 47.7% |
| 0.8-0.9 | 71 | 84.8% | 70.4% |
| 0.9-1.0 | 201 | 98.1% | 87.1% |

- Per game (48 games as the unit): predicted win minus real win is
  +0.13 ± 0.04 averaged over the game's decisions, and +0.08 ± 0.06 at
  the first decision. The predicted rank score is +0.058 ± 0.025 above
  the real one.
- The optimism is there from age 1 on (49% predicted, 38% real) and the
  same in each age. So it is not only end-game certainty: the rollouts
  expect the viewer to beat this field more often than it does.
- The search's own forecast (~50% at the first decision) is much closer
  to the real 38% than the arena's 72%. Both the arena field and the
  rollout field are too soft; the arena, with the same field on both
  sides of the search, compounds it.
- Next: hypothesis 3 (fidelity by rating band; the user's opponents
  average about 1,580) and a rollout field sampled from the full people
  distribution (T = 1) for calibration, as the roadmap says.

## 2026-12-18: Fidelity of the people field (local, `fidelity`)

New tool `python -m py7wonders_ml.fidelity --field SPEC --players N`: every
seat played by the field on the search arena's deals, Night tables at the
real group's Night share and Day tables for the rest, each seat measured as
`bga_eda` measures a real one, and W1/sd per measure against
`bench/fidelity-base-v2.json` (30 measures: points by category, colours by
age, discards and stages by age). 4p, 400 tables, against the 23,716 real
4p seats of base-v2 train (real: 51.2 points, 0.13 discards and 0.41
stages per seat in age I, 7.5 wonder points, 10.7 science):

| field | points | science | wonder pts | age-I discards | age-I stages | mean W1/sd | points W1/sd |
|---|---|---|---|---|---|---|---|
| people-b@0.15 | 52.0 | 12.6 | 5.4 | 0.01 | 0.10 | 0.163 | 0.179 |
| people-b@0.3 (the arena field) | 51.3 | 12.1 | 5.5 | 0.01 | 0.10 | 0.144 | 0.158 |
| people-b@0.5 | 50.3 | 11.4 | 5.7 | 0.02 | 0.15 | 0.138 | 0.150 |
| people-b@0.7 | 49.3 | 10.4 | 6.0 | 0.06 | 0.20 | 0.102 | 0.127 |
| people-b@1 | 47.7 | 9.2 | 6.6 | 0.14 | 0.29 | 0.094 | 0.141 |
| people-a@0.3 | 51.7 | 12.7 | 5.7 | 0.02 | 0.15 | 0.135 | 0.148 |
| people-a@1 | 47.4 | 9.2 | 6.6 | 0.13 | 0.30 | 0.094 | 0.163 |
| pf2-curve-100@0.3 (base-v2, half A, 30 ep) | 51.4 | 13.2 | 4.9 | 0.02 | 0.18 | 0.151 | 0.185 |
| pf2-curve-100@1 | 48.4 | 10.5 | 6.3 | 0.12 | 0.34 | **0.079** | **0.136** |

- T = 0.3 matches the mean score and nothing else: the field almost never
  discards, builds a quarter of the real age-I stages, scores 2 wonder
  points too few and 1.5-2 science points too many. That is the soft,
  science-heavy field the search learned to exploit (hypothesis 2).
- T = 1 gets the move mix right (age-I discards exactly) but plays 3-4
  points weaker than people.
- Min-p sampling (drop moves below m x the top move's probability, then
  T = 1; prototype, m = 0.05-0.3) slides along the same trade-off: cutting
  the tail also cuts the discards and stages. People's early stages and
  discards sit in the model's tail; the model itself under-rates them (even
  at T = 1, 0.29 age-I stages against 0.41).
- More data moves the model toward people: the base-v2 fit at T = 1 has
  the best fidelity yet (0.079) and is a point stronger than people-a/b at
  T = 1. The pf2-a/b-e120 fits (120 epochs) are next.
- Why per-move sampling is weaker than people at the same move mix is
  open. One guess: people's deviations are coherent within a game (a
  plan, a style), the model's are independent per move. Rating
  conditioning or a per-game style is the test.

## 2026-12-18: Hypothesis 2, real points by category (local)

The viewer's real points by category in the 48 finished tracker games,
against the arena's for the same agent on the people-b@0.3 field (q18, 4p,
960 tables):

| 4p | civilian | military | treasury | science | commercial + guild | wonder | total |
|---|---|---|---|---|---|---|---|
| arena agent (q18) | 11.7 | 4.2 | 4.1 | **23.9** | 9.8 | 6.9 | 60.6 |
| real viewer, 31 games | 13.7 | 7.4 | 3.8 | **14.4** | 10.6 | 7.1 | 57.1 |
| real opponents | 13.9 | 4.9 | 4.4 | 10.2 | 9.8 | 7.6 | 50.8 |

- The whole gap, and more, is science: 9.5 points fewer on real tables,
  partly made up by military (+3.2) and civilian (+2.0). The arena agent
  is a science specialist the real tables do not allow.
- Green cards built, all player counts: viewer 2.62 per game (33% of games
  with 4+), neighbours 1.92, the far seat at 4p 2.83; real 4p seats in
  base-v2 average 2.40, and the people-b@0.3 field builds the real rate
  (2.4). So real games do not see the viewer chase science and get denied
  green cards by neighbours building them; the search rarely goes deep
  science in the first place. Whether real opponents deny it earlier (by
  taking green cards before they pass, burying them in stages, or
  discarding them) is not visible from these counts.
- Next: log the arena agent's green builds per game in `search_arena`, so
  the two can be compared directly, and run the candidate fields
  (f1-f3, queued) to see which one cuts the arena's science to the real level.

## 2026-12-18: People fits at 120 epochs, and a piKL anchor (local fidelity)

pf2-a-e120 and pf2-b-e120 (molab): all of base-v2 train half A / half B,
120 epochs from y5-heavy-forks. Both peak near epoch 85 and overfit after:
pf2-a val 0.9914 / 58.9% top-1 (epoch 82), pf2-b val 0.9898 / 59.2%
(epoch 85; held-out half 0.9951). The 30-epoch fit was 1.0033 / 58.3%.

Fidelity at 4p, 400 tables, as above:

| field | points | age-I discards | age-I stages | mean W1/sd | points W1/sd |
|---|---|---|---|---|---|
| pf2-a-e120@0.3 | 50.3 | 0.03 | 0.21 | 0.137 | 0.170 |
| pf2-a-e120@0.7 | 49.3 | | | 0.104 | 0.136 |
| pf2-a-e120@1 | 47.8 | 0.16 | 0.35 | 0.095 | 0.145 |
| pf2-b-e120@1 | 47.9 | 0.15 | 0.34 | 0.088 | 0.132 |
| pf2-b-e120@1 ^0.02 big-ppo-shaping-2 | 49.2 | 0.13 | 0.30 | **0.065** | 0.103 |
| **pf2-b-e120@1 ^0.05 big-ppo-shaping-2** | **51.35** | 0.11 | 0.27 | 0.079 | **0.094** |
| pf2-b-e120@1 ^0.1 big-ppo-shaping-2 | 52.8 | | | 0.111 | 0.121 |
| pf2-b-e120@0.7 ^0.05 big-ppo-shaping-2 | 52.7 | | | 0.111 | |
| pf2-b-e120@1 ^0.25-2 big-ppo-shaping-2 | ~54.6 | | | | |

(real: 51.2 points, 0.13 discards and 0.41 stages per seat in age I.)

- Longer fits do not close the strength gap: at T = 1 they still score
  3.3 points below people, with the same move mix.
- piKL (Cicero's anchored sampling: the people model's logits plus beta x
  a strong net's logits, sampled at T = 1) does. At beta = 0.05 the field
  scores the real mean and keeps most of the move mix. Its distance from
  real tables is half the current arena field's (0.079 vs 0.144 mean, 0.094
  vs 0.158 on points). Small anchors move the score fast and the mix
  slowly: 0.05 x a policy's logits is a nudge among moves the people model
  already likes, not a switch to the strong net's choices.
- Now a field option: `PATH@T^WEIGHT:ANCHOR` (e1eb040). The held-out check
  counts the anchor, so it cannot share weights with the searcher or its
  rollout personas. Queued f4-ppl4-pikl: the app's agent against this
  field at 4p, to compare with the real 39% / 57.1 / 51.

## 2026-12-18: Hypotheses 3 (rating band) and 4 (app information and settings), local

**Hypothesis 4, ruled out.**
- 47 of the 48 finished tracker games end on exactly BGA's final scores
  for every seat (the converter rebuilds BGA's own tables, which must
  replay to BGA's scores). The last is off by 6 points summed over the
  seats. So the app tracked the real tables.
- The app's search (`tracker_api.search_worlds`) and the arena's
  (`trainer.search`) are the same procedure:
  - the policy's top 4 moves over 256 shared worlds;
  - y5 greedy for the viewer and people-a@0.3 for the others;
  - the top move kept unless another beats it at paired z > 1.

  The app breaks exact ties by 1e-4 x points. Its defaults match the
  arena's flags (Settings.tsx: 256 worlds, 4 moves), with no top 8 at 4p+.

**Hypothesis 3, first check: real tables differ by rating band.** The
piKL field (pf2-b-e120@1 ^0.05 big-ppo-shaping-2), 4p, 400 tables, against
each band of base-v2 train:

| real band | seats | real points | field points | mean W1/sd | points W1/sd |
|---|---|---|---|---|---|
| 1400-1500 | 8,476 | 49.0 | 51.3 | 0.135 | 0.176 |
| 1500-1600 | 8,340 | 52.4 | 51.3 | **0.081** | **0.097** |
| 1600-1700 | 4,886 | 54.3 | 51.3 | 0.115 | 0.178 |
| all 4p | 23,716 | 51.2 | 51.35 | 0.079 | 0.094 |

- The user's opponents average about 1,580, the band the field fits best,
  so a single-strength field is not obviously too soft for the user's
  tables on score alone. Whether it is too uniform (a mix of strong and
  weak seats, as real tables have) is what f4 and a mixed-beta field test.

## 2026-12-18: Side choice on BGA (local, base-v2)

Who picks Night, on base-v2's train split (41,391 seats; 67.4% Night),
scored on val (4,169 seats; 68.2% Night):

- By player count: 3p 67%, 4p 63%, 5p 76%, 6p 72%, 7p 77%.
- By rating band (<1400, 1400s, 1500s, 1600s, 1700+): 50%, 61%, 70%,
  76%, 77%. Stronger players pick Night more.
- By board: Alexandria 62%, Babylon 72%, Ephesos 72%, Gizah 69%,
  Halikarnassos 67%, Olympia 60%, Rhodos 69%.

| model (shares fitted on train) | val log-loss | mean p |
|---|---|---|
| the app's `NIGHT_SHARE` (newWonders, 81%) | 0.6827 | 0.808 |
| overall share | 0.6256 | 0.674 |
| board | 0.6204 | 0.674 |
| board + player count (log-odds) | 0.6103 | 0.676 |
| board + player count + rating | 0.5985 | 0.679 |

- The app's old constants were read off newWonders tables and overstate
  base-game Night picks by 14 points. They did worse than a single share.
- The app now draws the other seats' sides from board + player count
  (`tracker_api.night_share`). It does not know ratings, which would gain
  as much again.

## 2026-12-18: Fidelity across player counts (local, `fidelity`)

Does the piKL field (pf2-b-e120@1 ^0.05 big-ppo-shaping-2) fit every player
count, or only the 4p it was tuned on? 400 tables a count, against base-v2
train's seats at that count:

| players | real points | piKL points | piKL mean W1/sd | piKL points W1/sd | people-b@0.3 mean W1/sd |
|---|---|---|---|---|---|
| 3 | 52.8 | 53.9 | 0.098 | 0.110 | 0.171 |
| 4 | 51.2 | 51.35 | 0.079 | 0.094 | 0.144 |
| 5 | 52.0 | 52.0 | **0.060** | **0.048** | 0.114 |
| 6 | 51.6 | 52.4 | 0.075 | 0.068 | 0.145 |
| 7 | 51.9 | 52.5 | 0.073 | 0.070 | 0.118 |

- piKL is closer to real tables than the arena's field at every count,
  by 0.04-0.07. One β fits them all; no per-count tuning is needed.
- 3p fits worst: the field scores 1.1 points high, with 2 science points
  too many and 1.1 wonder points too few.
- At every count the field builds too few wonder stages, most of all in
  age I (7p: 0.30 against 0.45 a seat). People's early stages are the
  move the model under-rates (see the 120-epoch fits).
- Player-count conditioning has little room: the gap at 3p is the largest
  and is the same science/wonder bias as elsewhere.

## 2026-12-18: Are people models biased against wonder stages? (local, val)

Simulated fields build too few age-I wonder stages at every player count
(above). Is that a bias in the model's moves, or in the positions the
simulated games reach? Mean model probability on a kind of move against
the share people played, at the 75,752 real positions of base-v2 val
shard 00:

| model | age I wonder | age I discard | age II wonder | age II discard | age III wonder | age III discard |
|---|---|---|---|---|---|---|
| people (real) | 0.067 | 0.021 | 0.212 | 0.036 | 0.132 | 0.043 |
| pf2-b-e120 (T = 1) | 0.069 | 0.021 | 0.214 | 0.032 | 0.134 | 0.042 |
| pf2-b-e120 ^0.05 big-ppo-shaping-2 | 0.055 | 0.012 | 0.219 | 0.021 | 0.118 | 0.029 |
| y5-heavy-forks | 0.052 | 0.014 | 0.242 | 0.021 | 0.114 | 0.025 |

- At real positions the people model is calibrated on kinds of move,
  within 0.004 everywhere. Its age-I stages in simulation (0.34 a seat
  against 0.41) fall short because simulated games reach positions where
  stages are rarer, not because it under-rates them. Its independent
  per-move slips compound into games people do not play.
- The piKL anchor pulls the kinds toward the strong net's: age-I stages
  0.055 and discards 0.012, against people's 0.067 and 0.021. This is the
  part of the move mix that β = 0.05 gives up for the right score.
- So the fix is not a per-kind correction but coherence across a game
  (rating or style conditioning, tested by pf3), or an anchor that keeps
  the mix (an anchor trained on people's kinds of move).

## 2026-12-18: Hypothesis 5, which arena field predicts the real results? (molab, f1-f3)

The app's agent (y5, top 4 moves x 256 worlds, z = 1, people-a@0.3
rollouts) at 4p, 320 tables, random sides, against three candidate
fields. Real: the user's 31 finished 4p tracker games (win rate about
±9 points at one standard error).

| field (every opponent seat) | win | points | opponents | science | military | civilian | wonder |
|---|---|---|---|---|---|---|---|
| **real tables** | **39%** | **57.1** | **50.8** | **14.4** | 7.4 | 13.7 | 7.1 |
| people-b@0.3 (q18, the arena field) | 70.1% | 60.6 | 49.6 | 23.9 | 4.2 | 11.7 | 6.9 |
| f1: people-b@1 | 85.0% | 61.2 | 46.0 | 20.7 | 6.1 | 14.2 | 6.7 |
| f2: big-ppo-shaping-2 (strong net) | **46.6%** | **57.6** | 52.7 | 17.0 | 4.1 | 13.7 | 7.3 |
| f3: mix people-b@0.3, big-ppo-shaping-2, people-b@1 | 66.2% | 60.1 | 49.2 | 19.1 | 6.3 | 13.4 | 7.1 |

- Only the strong field puts the agent's win rate within one standard
  error of the real one, and it gets the agent's points (57.6 against
  57.1) and civilian points right. Its opponents score 2 points too many.
- Science tracks field strength: 20.7 against the weakest field, 17.0
  against the strongest, 14.4 for real. Weak opponents leave green cards
  to the agent; real ones do not.
- People at T = 1 are too weak: the agent wins 85%. A mix of seats is
  mostly as soft as its softest seats (66%).
- So real tables play the agent like a strong field, though their own
  score (50.8) is a people field's. The piKL field (f4, 51.35 points in
  fidelity) is the candidate with both; f4-f6 started 20:31 CET.

## 2026-12-18: Hypothesis 5, piKL fields (molab, f4-f6) and the search's own win chances (local)

The same agent and protocol as f1-f3:

| field | rollouts | win | points | opponents | science |
|---|---|---|---|---|---|
| **real tables** (31 games) | | **39%** | **57.1** | **50.8** | **14.4** |
| f2: big-ppo-shaping-2 | people-a@0.3 | 46.6% | 57.6 | 52.7 | 17.0 |
| f4: pf2-b-e120@1 ^0.05 big-ppo-shaping-2 | people-a@0.3 | 69.1% | 59.6 | 49.6 | 19.3 |
| f5: f4 with β 0.02 / 0.05 / 0.25 per seat | people-a@0.3 | 66.6% | 60.0 | 50.4 | 20.8 |
| f6: f4 | pf2-a-e120@1 ^0.05 y5 | 75.3% | 61.3 | 49.7 | 21.7 |

- The piKL field plays like people among themselves (fidelity 0.079,
  51.35 points) but the agent beats it as easily as the old T = 0.3
  field (69% against 70%). Fidelity on all-people tables does not
  predict how a field holds up against the agent.
- Human-like rollouts make the search stronger against a human-like
  field (f6 +6 points of win over f4) and push science further (21.7).
  The search exploits whatever its rollout model leaves open.

**The search's own win chances at the user's real positions.** For every
decision in the 48 finished tracker games: the search's win chance for
the move played (y5 greedy afterwards, people-a@0.3 for the others),
against the real result:

| | decisions 1-6 | 7-12 | 13-18 | games, real win |
|---|---|---|---|---|
| 3p predicted / real | 61% / 47% | 59% / 41% | 69% / 55% | 11, 45% |
| 4p predicted / real | 47% / 39% | 51% / 40% | 49% / 42% | 31, 40% |

- At 4p the search expects about 48% from the start (greedy play from
  then on), and the user wins 40%: optimistic by 8 points, about one
  standard error. In the arena the same search wins 70%.
- So on real tables the agent wins no more than its greedy continuation
  is predicted to, while in the arena search adds about 20 points of
  win. The search's gain is what fails to transfer: it finds edges
  against the rollout model that real people do not give (hypothesis
  2). c1/c2 (real-regret on val, T = 0.3 against piKL rollouts) measure
  that transfer directly.
- The one field that predicts the real result is the strong network,
  which gives the search no such edges.

**Without search (local, greedy y5, same 320 4p deals):**

| field | win | points | opponents | science | with search (f2/f4/q18) |
|---|---|---|---|---|---|
| **real tables, with search** | **39%** | **57.1** | **50.8** | **14.4** | |
| big-ppo-shaping-2 | 27.8% | 54.9 | 54.3 | 13.2 | 46.6% / 57.6 |
| piKL (pf2-b-e120@1 ^0.05) | **46.2%** | **57.5** | **51.0** | **15.8** | 69.1% / 59.6 |
| people-b@0.3 | 43.8% | 57.3 | 50.8 | 18.6 | 70.1% / 60.6 |

- y5 without search against the piKL field matches the real tables on
  points, opponents' points and science, and on wins within one standard
  error. At 3p too, the real 45% (11 games) is nearer greedy y5 against
  people (56%, q0) than the search (87%, q15).
- So the user's results look like y5's, not like y5 with search. Search
  adds 20-25 points of win in every arena field, strong or human-like,
  and none of it shows on real tables. Together with the search's own
  win chances (48% predicted at real positions, 40% real), this is the
  best-supported reading so far: **the search's gain does not transfer.**
  Its edges are against the rollout model, and real people do not give
  them.
- The arena can predict real results today as "greedy against the piKL
  field". It cannot yet say whether a search change helps on real
  tables; c1/c2 (real-regret transfer on val) is the test for that.

## 2026-12-18: Rating as a people-model input (molab pf3, local fidelity)

pf3-b-rating and pf3-b-ctrl: half B of base-v2 train, 120 epochs from
y5-heavy-forks, with and without the BGA rating as an input
(`people-fit --rating`, zero-initialised). Epoch 120, val log-loss:

| val band | rows' rating | control | rating input | change |
|---|---|---|---|---|
| all | | 0.9935 | **0.9793** | -0.014 |
| below 1400 | | 1.2837 | 1.2188 | **-0.065** |
| 1400-1500 | | 1.0764 | 1.0593 | -0.017 |
| 1500-1600 | | 0.9466 | 0.9445 | -0.002 |
| 1600-1700 | | 0.8945 | 0.8798 | -0.015 |
| 1700+ | | 0.8846 | 0.8646 | -0.020 |

Best held-out log-loss 0.9819 against 0.9957. Top-1 moves little (59.7%
against 59.4%). The rating is worth most where play is least like the
average: the weakest players.

Fidelity, 4p, 1,024 tables (piKL anchor big-ppo-shaping-2):

| field | against | points (real) | mean W1/sd | points W1/sd |
|---|---|---|---|---|
| control@1 | 1400-1500 | 48.0 (49.0) | 0.077 | 0.126 |
| rating 1450@1 | 1400-1500 | 46.8 (49.0) | 0.093 | 0.144 |
| control@1 | 1600-1700 | 48.0 (54.3) | 0.181 | 0.262 |
| rating 1650@1 | 1600-1700 | 49.8 (54.3) | 0.116 | 0.191 |
| rating 1650@1 ^0.05 | 1600-1700 | 52.4 (54.3) | 0.101 | 0.156 |
| rating 1580@1 | all 4p | 48.8 (51.2) | **0.069** | 0.112 |
| rating 1800 / 2000 / 2200 @1 | all 4p | 50.1 / 49.3 / 48.5 | 0.100 / 0.196 / 0.245 | |
| rating 1580@1 ^0.03 | all 4p | 50.9 | 0.072 | 0.083 |
| mix of ratings 1400 / 1580 / 1750, each ^0.05 | all 4p | **51.4** | 0.072 | **0.080** |
| piKL without rating (pf2-b-e120@1 ^0.05) | all 4p | 51.35 | 0.077 | 0.085 |

- Conditioning moves the simulated strength the right way but only 3
  points from 1450 to 1650, where real tables span 5. Above the data
  (1800+) the model breaks: it discards 4-5 times as often as people.
- The rating closes part of the gap to the strong band (0.181 to 0.116)
  and is the best single model at T = 1 (0.069). With a light anchor, a
  mix of ratings is as close to real tables as anything yet (0.072, and
  the mean score's W1 0.019), but only a little better than unrated piKL.
- Greedy y5 against fields with ratings, 4p, 320 tables: the mix with
  anchor 44.4% / 56.8 points (opponents 50.6), 1580 alone at T = 1 66.2%
  / 58.4 (48.0), 1750 with anchor 42.5% / 57.6 (52.0). Like the piKL
  field, near the user's real 39% / 57.1 / 50.8 without search.
- Verdict for 1a: keep the rating input (it predicts moves better and
  lets a field be set to a band), but it does not change the picture of
  hypothesis 5: these fields still play like people and the question is
  what the search gains against them.

## 2026-12-18: People-model capacity (molab pf4)

Half A of base-v2 train, 120 epochs, best epoch by held-out log-loss:

| init | weights | lr | best epoch | val log-loss | val top-1 |
|---|---|---|---|---|---|
| y5-heavy-forks (pf2-a-e120) | 145k | 1e-4 | 82 | **0.9914** | **58.9%** |
| fresh 128x2 | 145k | 3e-4 | 41 | 1.0048 | 58.4% |
| fresh 512x3 | 2.17M | 3e-4 | 14 | 1.0317 | 57.5% |

- The y5 start is worth 0.013 nats at the same size, and it overfits later.
- The wide network memorises half A: train log-loss falls to 0.13 while
  val climbs to 6.0 by epoch 120. Data, not capacity, limits people
  models at this size of dataset, so the y5 fine-tune stays. A bigger
  network would need regularisation or many more games first.
- So people models do need the agent. Their dependency on it
  (agent -> people -> agent) stays in the rebuild.

## 2026-12-18: Field settings re-chosen on validation targets

The piKL anchor (β = 0.05, T = 1) was chosen against train-split targets.
`bga_eda --split val` now writes `bench/fidelity-base-v2-val.json` (1000
games, 4169 seats; 4p mean 51.35 against train's 51.22), and the same
sweep runs against it (fidelity, 400 tables, anchor big-ppo-shaping-2).
Each cell: total points (real / simulated), points_total W1, mean W1 over
all measures, mean W1 over the points measures.

| field | 3p | 4p | 5p |
|---|---|---|---|
| pf2-b@1 | 53.0/49.6, 0.360, 0.091, 0.110 | 51.4/47.7, 0.420, 0.101, 0.145 | 51.9/48.2, 0.466, 0.091, 0.138 |
| pf2-b@1 ^0.02 | 53.0/51.7, 0.183, **0.060**, 0.094 | 51.4/49.6, 0.192, 0.076, 0.094 | 51.9/50.3, 0.213, **0.050**, 0.088 |
| **pf2-b@1 ^0.05** | 53.0/53.5, **0.044**, 0.074, **0.091** | 51.4/51.1, **0.053**, 0.082, **0.086** | 51.9/52.3, **0.058**, 0.056, **0.067** |
| pf2-b@1 ^0.1 | 53.0/55.0, 0.219, 0.100, 0.121 | 51.4/52.7, 0.177, 0.109, 0.126 | 51.9/53.8, 0.206, 0.098, 0.105 |
| pf2-b@0.8 ^0.02 | 53.0/52.8, 0.063, 0.087, 0.101 | 51.4/50.6, 0.105, 0.087, 0.115 | 51.9/51.3, 0.116, 0.070, 0.082 |
| pf2-b@0.8 ^0.05 | 53.0/53.9, 0.095, 0.090, 0.115 | 51.4/52.5, 0.145, 0.103, 0.139 | 51.9/52.8, 0.107, 0.082, 0.099 |
| pf3-b-rating@1 ~1580 | 53.0/50.5, 0.285, 0.086, 0.099 | 51.4/49.1, 0.256, **0.073**, 0.107 | 51.9/49.0, 0.361, 0.065, 0.109 |
| rating mix 1400/1580/1750 ^0.05 | 53.0/53.6, 0.061, 0.076, 0.091 | 51.4/51.2, 0.059, 0.076, 0.099 | 51.9/52.2, 0.058, 0.061, 0.072 |

**Result:** the choice holds on validation. β = 0.05 at T = 1 fits total
points best at every player count and the points measures best, and no
setting is best on every measure. A sharper temperature does not help,
and the rating mix ties. The persistent misses are early wonder stages
(4p wonder_age1 0.27 against real 0.39, W1 0.19) and the age-I military.
From now on, field settings are tuned against the val targets; the test
split's targets are not built.

## 2026-12-18: A style latent per player and game (pf5, queued)

`people fit --latent K` (commit 0ca2602) gives every training player in
every game a vector of K numbers under a unit Gaussian prior, read by the
network next to the rating. A validation player's vector is fitted to
their age-I moves alone (the network frozen), then the log-loss is
scored on their ages II-III ("val-late"). The checkpoint keeps up to 4096
fitted vectors, and the field spec `PATH&N` seats N of them in turn.

Controls on the same val-late rows (local, same shard, no latent):

| model | val log-loss | val-late log-loss |
|---|---|---|
| pf2-b-e120 | 0.9898 | 0.9677 |
| pf3-b-rating (rating input) | 0.9761 | 0.9551 |

Queued on molab: pf5-b-lat8 and pf5-b-lat32 (half B, from y5, rating plus
a latent of 8 or 32, 120 epochs). A latent run must beat 0.9551 on
val-late to show that a player's age-I moves predict their later ones.

## 2026-12-18: Do people deny science more than the people model? (hypothesis 2)

Val positions (base-v2 val, 33,898 decisions with a legal green build),
by the greens of the seat the hand passes to, against the most of the
chooser and the other neighbour. Model P(build a green) against the
share people played:

| age | next holder | n | real | pf2-b-e120 | piKL (^0.05) | y5 |
|---|---|---|---|---|---|---|
| I | level | 6022 | 0.209 | 0.211 | 0.223 | 0.284 |
| I | 1 behind | 1386 | 0.477 | 0.462 | 0.542 | 0.593 |
| II | 2+ ahead | 1704 | 0.120 | 0.132 | 0.107 | 0.070 |
| II | level | 2351 | 0.168 | 0.166 | 0.149 | 0.119 |
| II | 2+ behind | 4011 | 0.437 | 0.444 | 0.516 | 0.509 |
| III | 2+ ahead | 3287 | 0.113 | 0.107 | 0.092 | 0.054 |
| III | level | 1812 | 0.119 | 0.114 | 0.103 | 0.069 |
| III | 2+ behind | 7260 | 0.408 | 0.411 | 0.416 | 0.326 |

- The people model is calibrated on greens in every bucket. People do not
  hate-draft science more than it predicts, decision by decision.
- y5 denies even less than people (5-7% when the next holder leads).
- piKL leans toward its own science when ahead (II, 2+ behind: 0.52
  against 0.44), consistent with its +1.2 science points in fidelity.
- So hypothesis 2's denial is not visible per move. What remains: the
  states the user's agent creates (heavy science) are rare at real
  tables, where the model has little data.

## 2026-12-18: Opponents that plan (full piKL, f7, queued)

The cheap piKL field (people logits plus 0.05 x a strong network's) only
reshapes the policy; it never looks ahead. If real players beat the arena's
people because they plan, a field that plans should bring the arena's
prediction for y5 down toward the user's real 4p results (39% wins, 57.1
points, opponents 50.8).

`pikl@LAMBDA:SPEC` (search_arena, cf53ead): each opponent takes the people
model's top 4 moves, plays each out in 64 worlds with the people network
greedy, and draws a move with probability proportional to
exp(logit / T + value / LAMBDA). f7-pikl-plan-l003 and -l01 are f4 (y5,
4 x 256, z = 1, people-a@0.3 rollouts, 320 tables at 4p) with that field at
LAMBDA 0.03 and 0.1 (rank-score differences between top moves are mostly
0.02-0.1). Compare each with f4 and with the real results.

| field (4p, 320 tables, y5 4 x 256, z = 1, people-a@0.3 rollouts) | win | points | opponents | science |
|---|---|---|---|---|
| **real tables** (31 games) | **39%** (± 17) | **57.1** | **50.8** | **14.4** |
| f4: piKL people, no planning | 69.1% | 59.6 | 49.6 | 19.3 |
| f2: big-ppo-shaping-2 | 46.6% | 57.6 | 52.7 | 17.0 |
| f7-l003: f4's people, planning at λ 0.03 | 35.0% | 56.5 | 52.9 | 15.2 |
| f7-l01: planning at λ 0.1 | 43.4% | 57.6 | 52.4 | 17.2 |

- f7-l003 (88 minutes on molab) and f7-l01 bracket the user's real
  results (l01 minus l003, same deals: +5.2 ± 4.9 strength, +1.2 ± 1.1
  points). They are the first people fields that bring the arena down to
  them. f7-l003 lands inside the real games' noise on wins and points,
  with science 15.2 against 14.4. Its seats are strong: 45.8
  strength, 21.7% wins and 52.9 points each, so the opponents score about
  2 points more than real ones. l01's seats: 44.1 strength, 18.8% wins,
  52.4 points.
- f2 (a strong network, no people model) also lands near the real line,
  so with 31 real games the two can't be told apart on results. f7's
  advantage is that each move is a people move: the prior is fitted to
  BGA players, and planning only reweights its top 4.
- So the arena's optimism comes from opponents that don't look ahead.
  Real players plan; the people model alone imitates their moves but not
  the lookahead behind them.
- Next (f9, queued): decide on this field. The app's proposed piKL
  rollouts against f7-l003's field, and y5 without search, both paired
  with f7-l003.

f9-greedy, y5 without search against f7-l003's field (same deals):
23.4% wins / 54.4 points, opponents 54.3, science 11.4; the planners win
25.5% each. The search adds +15.0 ± 4.9 strength and +2.1 ± 1.1 points
(35.0% against 23.4% wins).

- Against people who plan, the search still pays, about a third of what
  it adds against the non-planning field (f4: +20-25 points of win).
- This revises the 2026-12-18 reading that "y5 without search matches the
  real results, so none of the search's gain shows": that match was
  against a field that never looks ahead. Against the planning field,
  greedy y5 lands well below the real 39%, and the search brings it up to
  the real line. The c1-c3 slopes (search's extra gain transfers at
  0.09-0.17) remain the direct measure on real games.

f9-pikl-rollouts, the app's search with piKL rollouts
(pf2-a-e120@1^0.05:y5, c2's choice) against f7-l003's field, same deals:
44.4% wins / 58.1 points (opponents 52.5, science 14.6), against 35.0% /
56.5 with people-a@0.3 rollouts: **+6.2 ± 4.2 strength, +1.6 ± 1.0
points**.

- The switch to piKL rollouts holds on the field that matches real
  tables, by as much as on the non-planning field (f6 against f4, +6
  points of win). Together with c1-c3 (best transfer and calibration on
  real val games), all three measures now choose piKL rollouts.

f9-bref-r, B-ref (bref1-forks-a) advising in y5's place, people-a@0.3
rollouts as the app, same field and deals: 38.8% wins / 57.6 points
(opponents 53.1, science 14.5). Against f7-l003: **+3.0 ± 4.5 strength,
+1.1 ± 0.9 points**.

- B-ref leans ahead of y5 as the advising network, short of significance,
  and by half of what the rollout switch gives. Not enough alone to swap
  the app's network. f9-bref-pikl (queued) runs B-ref with piKL rollouts
  anchored to itself, the combination the app would ship.

f9-bref-pikl, B-ref advising with piKL rollouts anchored to itself
(pf2-a-e120@1^0.05:bref1-forks-a), same deals: 42.8% wins / 57.5 points
(opponents 52.9). Against y5 with piKL rollouts (f9-pikl-rollouts):
**-0.9 ± 4.4 strength, -0.6 ± 0.9 points**.

- The two gains don't add: with piKL rollouts the advising network makes
  no measurable difference. The app keeps y5 and changes only its
  rollouts (pending the user's OK). B-ref replaces y5 only if a B2 model
  beats it.

## 2026-12-18: Initialise from people (Phase 1b, p2, queued)

Is human play a better PPO start than the tuned-bot clone? p2-init-people
starts from pf4-a-scratch128 (people only, half A, never saw y5's weights),
p2-init-tuned from bref1-imitate. Both run B-ref's PPO settings for 25
minutes. Judged by quick strength and against the half-B people field.

Result (greedy, half-B field pf2-b-e120@1^0.05:big-ppo-shaping-2, 4p,
random sides, 320 tables, local):

| model | quick (best) | standard | half-B field | vs p2-init-people (paired) |
|---|---|---|---|---|
| p2-init-people | 45.7 | 43.5 | 63.8 / 39.1% / 55.5 | |
| p2-init-tuned | 41.6 | 38.0 | 57.0 / 28.4% / 53.3 | -6.8 ± 4.6, pts -2.2 ± 1.1 |
| y5 | | 56.5 | 70.5 / 46.2% / 57.5 | +6.7 ± 4.5, pts +2.1 ± 1.1 |
| B-ref | | 53.9 | 73.6 / 49.4% / 58.1 | +9.8 ± 4.5, pts +2.6 ± 1.0 |

- The people clone is the better start: +5.5 ± 2.2 on the standard suite
  (`compare`: A stronger) and +6.8 ± 4.6 against held-out people after
  the same 25 minutes (~2,000 iterations). p2-init-tuned matches
  bref1-ppo-a at 2,000 iterations (41.6 against 42.6), so the screen
  reproduces B-ref's first stage.
- 25 minutes is far from the plateau (bref1-ppo-a: 52.9 by 8,000).
  p3-ppo-people runs bref1-ppo-a's settings and eval cadence for 8,000
  iterations from the people clone; bref1-ppo-a's log is its control. If it
  ends above ~53, a B-ref built on the people clone (B2) is next.

p3-ppo-people (8,000 iterations, 86 minutes) against bref1-ppo-a:

| iterations | 2,000 | 4,000 | 6,000 | 8,000 |
|---|---|---|---|---|
| p3 (people clone) quick | 47.1 | 47.8 | 50.2 | 52.1 |
| bref1-ppo-a (tuned clone) quick | 42.6 | 44.7 | 45.7 | 52.9 |

| model | standard | half-B field (greedy, 4p) |
|---|---|---|
| p3 best (8,000) | 47.4 | 69.5 / 45.9% / 56.1 |
| bref1-ppo-a best (of 22,000) | 49.8 | 67.4 / 41.6% / 56.1 |

Paired: standard -2.4 ± 2.5, field +2.1 ± 4.4, both not significant.

- The people start leads for the first 6,000 iterations, then the tuned
  start catches up: both reach the same plateau. Human play is a faster
  start, not a higher ceiling.
- Not worth a B2 rebuild on its own. It stays an option if a later recipe
  needs a quicker first stage.

## 2026-12-18: Does sabotage pay the saboteur? (h1-h3)

k1/k7/k8 showed one hostile searching seat sinks the AI (77% -> 10-25%
wins at 3p), but the arena reported only the AI's side, so whether the
saboteur loses too was unknown. The arena now prints each opponent's own
strength, wins and points (ce30280).

h1-h3 are f4 at 4p (the app's search, the half-B piKL people field) with
the seat after the AI replaced by the strong net searching 4 x 64: for
itself (h1, spoil@0, the control), half for itself and half against the AI
(h2, spoil@0.5), or to finish above the AI (h3, rival). Same deals, so the
hostile seat's strength against h1's is spite's cost to itself, and the
AI's results against the real 4p ones (39% wins, 57.1 points, opponents
50.8) say whether a spiteful seat makes the field more realistic. The f7
planning runs were moved to ce30280 so they report the planners' own
results too.

| run | AI win / points | hostile seat strength / win / points | people seats' points |
|---|---|---|---|
| real tables (31 games) | 39% / 57.1 | | 50.8 (all opponents) |
| f4 (no hostile seat) | 69.1% / 59.6 | | 49.6 |
| h1: strong net searches for itself | 49.4% / 58.0 | 70.5 / 36.9% / 56.7 | 47.8 |
| h2: half for itself, half against the AI | 37.5% / 54.8 | 63.1 / 33.4% / 54.3 | 49.6 |
| h3: plays to finish above the AI | 39.7% / 55.9 | 66.8 / 37.8% / 55.7 | 48.9 |

Paired, h2 minus h1 on the same deals: the AI loses 3.2 ± 0.9 points
(-12.8 ± 4.3 strength), and the saboteur loses 2.4 ± 1.0 points and
0.074 ± 0.041 rank score. People seats gain 1.8 points.

- Spite is nearly as costly to the saboteur as to its target. A real
  player who spends half their effort against the AI gives up about the
  points they take from it, so sabotage is not a cheap habit that would
  explain the real gap.
- One strong seat that only plays for itself already takes the AI from
  69% to 49% wins, mostly by winning itself (36.9%).
- h3 minus h1, same deals: the AI loses 2.1 ± 1.0 points, the rival
  only 1.1 ± 1.0 (not significant), and the rival finishes above the AI
  46% of the time against 40%. Playing for place against the AI is
  cheap, unlike spite.
- So two fields fit the 31 real games on results: f7's planning people
  (35-43% wins, 56.5-57.6 points) and h3's one rival among non-planning
  people (39.7%, 55.9). Results alone can't separate them. f7 is the
  simpler story (every real player looks ahead; no one needs to target
  the AI), and its seats score like real opponents, so it stays the
  field to decide on. Whether real players target the AI could be read
  from the user's own games (who finishes just above them, and how), but
  31 games is thin.

h4-allsearch4 (2026-12-19), every opponent the strong net searching 4 x 64
for itself (spoil@0, no people seats), the AI as f4: 26.2% wins / 53.9
points, opponents 53.8 (50.3 strength, 24.6% wins each). Three strong
searchers are tougher than real tables (39% / 57.1 / 50.8) by about as
much as f4's people are easier; the real field sits between them, where
f7's planning people already land.

## 2026-12-18: Does a people model with search predict real moves better?

`real_regret_people` on the val decisions c1-c3 had judged by about 23:40
CET (28,952 decisions in the 379 games all three reached; 25,769 with the
person's move in y5's top 4, so the searched set S does not depend on it).
Within S: weights fitted on odd games, NLL of the real move on even games
(12,835 decisions). People model pf2-b-e120; Q a move's mean rank score
over 64 worlds; c2's playouts (piKL people), c1 and c3 alike within 0.002.

| model | NLL | top-1 |
|---|---|---|
| uniform over S | 1.368 | 26% |
| people (T = 1) | 0.941 | 61.5% |
| piKL prior, people + 0.05 x strong | 1.059 | 60.8% |
| people + Q/0.1 | 1.022 | 60.5% |
| people + Q/0.03 (f7's sharpest) | 1.582 | 56.8% |
| fit: people at T = 1.26 | 0.926 | 61.5% |
| fit: 0.75 people + Q/0.49 | 0.922 | 61.9% |
| fit: 0.72 people + 0.006 strong + Q/0.59 | 0.920 | 62.2% |
| search alone, softmax(Q/0.12) | 1.242 | 46.2% |

- Search helps predict people, but only a little: 0.004 nats beyond a
  people model at the right temperature. Most of the gain (0.015) is the
  temperature: within its top moves the people model is too sure.
- The fitted tilt is gentle, lambda about 0.5 (0.8 with strong playouts;
  noise flattens it a little: 0.56 with 32 worlds against 0.49 with 64).
  f7's lambdas (0.03, 0.1) model players much sharper than real ones, so
  f7 is a strength test, not a people model.
- Stronger players follow the playouts more: lambda 1.0 at 1300-1494,
  0.46 at 1494-1585, 0.34 at 1585-1845 (c2). A rating-conditioned
  planner is the natural people-with-search model.
- The 0.05 anchor that matched real points and move mixes best costs
  0.12 nats per move; the move-level fit wants 0.006. The anchor fixes
  aggregate outcomes by distorting single moves; a planner might fix both.
- Queued: f8-pplsearch (pikl@0.45 on pf2-b-e120@1.3, people playouts) and
  f8-pplsearch-strong (pikl@0.8, strong playouts), the fitted people with
  search, to see whether they also match real 4p results. Also f8-plan-strong
  and f8-plan-k8 (lambda 0.03 with strong playouts or 8 candidates) and
  h4-allsearch4 (every opponent searches with the strong net).

## 2026-12-19: Do the search's gains show up at real tables? (c1-c3, val)

`real_regret judge` on base-v2 val, 6 hours each on molab: y5's top 4 moves
and the person's move played out in 64 worlds per decision, every seat
(the judged one too, after its move: `--continuation people`) played by the
rollout model named below. Advice is
the app's choice (z = 1) picked on the first 32 worlds and scored on the
other 32. A seat's regret sums its decisions; the slope is the seat's real
points relative to its table against its regret relative to the table
(-1: the search's numbers turn up in full). New in `real_regret_analysis`:
the regret is split into the network's top move and the search's extra
over it, fitted together, the second being what the z gate controls.

| rollouts | games | advice slope | network top | search's extra | search calibration r |
|---|---|---|---|---|---|
| c1: pf2-a-e120@0.3 (as the app, people-a@0.3) | 995 | -0.25 [-0.28, -0.22] | -0.32 | -0.09 [-0.13, -0.05] | 0.61 |
| c2: piKL, pf2-a-e120@1^0.05:y5 | 956 | -0.36 [-0.39, -0.32] | -0.41 | -0.17 [-0.22, -0.12] | 0.63 |
| c3: big-ppo-shaping-2 (strong) | 976 | -0.26 [-0.28, -0.23] | -0.31 | -0.13 [-0.17, -0.10] | 0.58 |

- All slopes sit in the 0.3-0.6 band or under it. Of the gain the search
  claims over the network's top move, 9-17% turns up at real tables; the
  network's top move itself transfers at 0.3-0.4.
- The extra is still positive in expectation (cross-fitted, the slope is
  negative), so deviating at z = 1 does not cost points; it is worth far
  less than the app shows. A higher gate trades few points either way.
- piKL rollouts (c2) transfer best on every measure; the app's setting
  (c1) is the worst on the search's extra. Switching the app's rollouts to
  c2's is the indicated change.
- Displayed win chances are too extreme for all three: a move the search
  rates 8-12% really scores 18-21%, one rated 87-90% scores 82-85%
  (rank score). The network's value is better centred (0.82 -> 0.77). An
  isotonic map fitted on val would fix the display.
- Caveat: observational. People who already play like the search may
  differ in ways the table-relative score does not remove.

**People with search, refit on all of c1-c3** (03:59 CET: 72,444 decisions
judged by all three, 64,241 with the person's move in y5's top 4; fitted on
31,915 odd-game decisions, scored on 32,326 even-game ones). The first fit
holds:

| model (c2 playouts) | NLL | top-1 |
|---|---|---|
| people (T = 1) | 0.949 | 60.9% |
| piKL prior, people + 0.05 x strong | 1.079 | 60.1% |
| fit: people at T = 1.24 | 0.934 | 60.9% |
| fit: 0.77 people + Q/0.51 | 0.930 | 61.1% |
| fit: 0.74 people + 0.006 strong + 1.6 Q | 0.928 | 61.3% |
| search alone, softmax(Q/0.12) | 1.244 | 45.9% |

- Lambda 0.51 with piKL playouts, 0.63 with c1's, 0.81 with the strong
  net's; f8-pplsearch (pikl@0.45 on pf2-b-e120@1.3) is the fitted model.
- By rating (c2): lambda 1.11 at 1300-1488, 0.49 at 1488-1582, 0.35 at
  1582-1871; the same order with c1 and c3 playouts.

## 2026-12-19: Train against people, 25-minute screens (p1, molab)

PPO from y5 for 25 minutes with B-ref's settings (random sides, shaping
0.5, a quarter self-play), a share of the opponents piKL people seats from
half B (pf2-b-e120@1^0.05:y5): p1-ctrl none, p1-ppl25 and p1-ppl50.
Judged greedy against the held-out half-A field
(pf2-a-e120@1^0.05:big-ppo-shaping-2, 4p, random sides, 320 tables,
local) and on the standard suite:

| model | half-A field | vs p1-ctrl (paired) | standard |
|---|---|---|---|
| y5 (the init) | 76.1 / 53.1% / 58.0 | +6.0 ± 4.2 | 56.5 |
| p1-ctrl | 70.2 / 47.2% / 57.3 | | 52.8 |
| p1-ppl25 | 72.9 / 48.4% / 56.9 | +2.8 ± 3.9 | 50.8 |
| p1-ppl50 | 72.8 / 48.4% / 57.2 | +2.7 ± 3.9 | 53.2 |

- 25 minutes of PPO from y5 costs strength on both measures, as pp0/pp1
  found: fine-tuning y5 with fresh optimiser state drifts before it gains.
- People opponents lean ahead of the control on the people field (+2.7 to
  +2.8, both short of significance) and not on the standard suite. Not a
  Phase 1 winner; the idea stays a B2 candidate (B-ref plus people seats,
  full length), where a long run can get past the drift.

**pf5 failed by design**: a training player's latent learned from the same
later moves it was scored on, so it memorised them (train log-loss 0.45
and 0.13 at 8 and 32 numbers; best val-late 1.04 and 1.06 at epoch 5,
against pf3-b-rating's 0.955). c3097de fits training vectors on age-I rows
only, as validation does; pf6-b-lat8 and pf6-b-lat32 rerun it.

pf6 (c3097de, otherwise as pf5): the leak is gone (train log-loss 0.64 and
0.62; the -late loss falls steadily instead of rising), but the latent
still loses to the rating input alone: best heldout-late 0.975 (8 numbers)
and 0.981 (32), against pf3-b-rating's 0.955. A player's age-I moves, held
as a vector, do not predict their later moves beyond their rating; the
vector costs about 0.02 nats. The latent line stops here; `&DRAWS` fields
keep working for any later latent model.

## 2026-12-19: Calibrated win chances (val, c1-c3)

Does the win chance the search shows for a move mean what it says at real
tables? For every val decision in c1-c3 (64 worlds), the share of worlds
where the human's actual move finished first, against whether that seat
won. A two-number map, win = sigmoid(a logit(shown) + b), fitted on odd
games and scored on even games (`real_regret_analysis`, last section):

| rollouts | mean shown / real | a | b | log-loss raw | mapped | isotonic |
|---|---|---|---|---|---|---|
| c1 pf2-a@0.3 | 0.235 / 0.257 | 0.667 | -0.158 | 0.503 | 0.433 | 0.441 |
| c2 piKL pf2-a@1^0.05:y5 | 0.233 / 0.256 | 0.786 | -0.030 | 0.451 | 0.418 | 0.420 |
| c3 big-ppo-shaping-2 | 0.225 / 0.256 | 0.488 | -0.291 | 0.691 | 0.456 | 0.459 |

- Every setting is too sure of itself (a < 1): people's games are less
  decided than the rollouts think. Shown 0-3% wins 2-4% of the time, shown
  5% wins 11%, shown 86% wins 78% (c2).
- piKL rollouts are the best calibrated before and after the map, which
  agrees with c1-c3's choice of them. The strong net is the worst raw.
- The two-number map does as well as isotonic regression, so the app
  needs only (a, b) per rollout setting.
- Part of the overconfidence is sampling noise. Fitted on the first 16,
  32 and all 64 worlds, a rises 0.63, 0.70, 0.74 (c2, all games) and 0.55,
  0.61, 0.63 (c1), each doubling adding half the last step. At the app's
  256 worlds a is about 0.77 for piKL and 0.67 for c1's setting.
- By age (c2): a is 0.66 in age I and about 0.8 in II and III. One map is
  enough for now.
- For the app, with piKL rollouts: shown p -> sigmoid(0.77 logit(p) - 0.04),
  e.g. 5% -> 9%, 20% -> 25%, 50% -> 49%, 80% -> 74%, 95% -> 90%. It ships
  with the piKL switch, which needs the user's OK. Check once on test at
  the phase's end.

## 2026-12-19: B2, B-ref trained against people (bref2, molab, queued)

The first B2 candidate is p1-ppl25 at full length. p1's 25-minute screen
leaned +2.8 ± 3.9 on the people field, short of significance, with drift
from y5's fresh optimiser in the way. bref2-ppl-ppo reruns B-ref's PPO
stage (from bref1-imitate, 22,000 iterations, the same flags) and changes
one thing: a third of the non-self-play tables seat the held-out half-B
people field (pf2-b-e120@1^0.05:y5) in place of tuned bots. Its control is
bref1-ppo-a. If it leads at stage 2, a forks stage like bref1-forks-a
follows. The result is judged on the half-A planning field and the
standard suite against B-ref.

Result (finished 16:08 CET, 22,000 iterations): best quick-random strength
55.0 against bref1-ppo-a's 54.0. Judged greedy, as p1 was, against the
held-out half-A field (pf2-a-e120@1^0.05:big-ppo-shaping-2, 4p, random
sides, 320 tables, local) and on the standard suite:

| model | half-A field | standard |
|---|---|---|
| bref1-ppo-a (tuned bots) | 68.9 / 46.6% / 56.3 | 49.8 ± 1.8 |
| bref2-ppl-ppo (a third people seats) | 67.6 / 41.9% / 55.9 | 50.7 ± 1.7 |

Paired: field -1.2 ± 4.7 (points -0.3 ± 1.1), standard +0.9 ± 2.3, neither
significant. p1's lean (+2.8 ± 3.9 at 25 minutes) was drift, not a gain:
at full length, people opponents in PPO neither help against people nor
cost against the champion. No forks stage. With p3 (a people start reaches
the same plateau), training against the greedy people networks is
settled as no gain; the planning field, which plays like real tables, is
the remaining lead (planner-b-label, a distilled field for PPO).

## 2026-12-19: The fitted people with search as a field (f8, molab)

f4's setup (y5, 4 x 256, z = 1, people-a@0.3 rollouts, 4p, 320 tables)
against the move-level fit of people with search instead of f7's sharp
planners. Real tables: 39% wins, 57.1 points, opponents 50.8.

| field | AI wins | AI points | opponents | AI science |
|---|---|---|---|---|
| f8-pplsearch-strong: pikl@0.8 on pf2-b-e120@1.3, strong playouts | 80.3% | 60.7 | 46.2 | 18.6 |
| f8-pplsearch: pikl@0.45 on pf2-b-e120@1.3, people playouts | 73.8% | 60.7 | 46.9 | 18.7 |

- The move-level fit is a weak field: its seats win 6.6% and score 46.2,
  well under real opponents' 50.8. A gentle tilt on a people net flattened
  to T 1.3 predicts single moves best but plays far below real players,
  which matches the earlier finding that the aggregate-matching anchor and
  the move-level fit disagree.
- f8-pplsearch (lambda 0.45, people playouts) lands in the same place: its
  seats win 8.8% and score 46.9. Both fits share T 1.3, which flattens the
  people net; that, not the playouts, is what weakens the field. f7-l003's
  sharp planners (lambda 0.03, T 1) stay the judging field.

f8-plan-strong-l003, f7-l003's planners playing out their candidates
with the strong net (`--pikl-rollout big-ppo-shaping-2`) in place of the
people net, same deals: the AI 34.1% wins / 56.3 points, opponents 53.3
(planners win 21.8% each). Against f7-l003: -2.9 ± 5.0 strength, -0.2 ±
1.1 points. Stronger playouts barely sharpen the planners; at lambda 0.03
the field is already as strong as the playouts can make it. f7-l003 stays
the judging field (cheaper, same answer).

f8-plan-k8-l003, the planners choosing among 8 candidates instead of 4,
same deals: the AI 37.5% wins / 56.7 points, opponents 52.7. Against
f7-l003: -1.8 ± 5.1 strength, +0.2 ± 1.1 points. Wider planning doesn't
sharpen the field either. Neither knob moves it, so f7-l003 is settled as
the judging field.

## 2026-12-19: B2, B-ref trained on every player count (bref2-counts, molab, queued)

B-ref trains at 3 and 7 players only; the user's real tables are mostly
4p. Wave 3's 25-minute all-counts screen lost 7.1, but a short screen
mostly measures drift, so the roadmap asked for a full-length rerun.
bref2-counts is bref1-ppo-a with `--players 3,4,5,6,7` (the same 1,024
finished tables per iteration, split over the counts). Control:
bref1-ppo-a. Judged on the 4p half-A planning field and the standard
suite; a forks stage follows if it leads.

Result (finished 15:08 CET, 22,000 iterations): best quick-random strength
30.2 against bref1-ppo-a's 54.0, behind from the first eval (18.9 against
42.6 at 2,000). The counts suite (network alone, Day sides) shows it loses
at every count, including the 4-6p it was meant to gain:

| vs champion, rank score | 3p | 4p | 5p | 6p | 7p | counts strength |
|---|---|---|---|---|---|---|
| bref1-ppo-a (3p and 7p) | 48.3 | 50.5 | 52.4 | 49.3 | 51.1 | 50.3 ± 1.3 |
| bref2-counts (3-7p) | 22.3 | 33.2 | 33.0 | 32.8 | 31.8 | 30.6 ± 1.3 |

Points at 4p against the champion: 49.7 against 53.8 (wins 10.5% against
26.0%). Rejected without the planning-field arena; no forks stage. Training
on 3p and 7p already carries over to the counts in between, and spreading
the same tables over five counts only slows learning.

## 2026-12-19: The z gate on the planning field (f10, molab, queued)

The app's planned search (y5, piKL rollouts) at z = 2 (f10-pikl-z2) and
z = 0.5 (f10-pikl-z05) against f7-l003's field, paired with
f9-pikl-rollouts (z = 1). c1-c3 found that the search's gain over the
network's top move transfers to real tables at only 0.09-0.17; this asks
whether the arena itself prefers a different gate on the field that
matches real results.

| gate (y5, piKL rollouts, f7-l003's field) | AI wins | points | vs z = 1 (paired) |
|---|---|---|---|
| z = 0.5 (f10-pikl-z05) | 45.6% | 58.0 | +0.8 ± 4.0, pts -0.1 ± 0.9 |
| z = 1 (f9-pikl-rollouts, the app) | 44.4% | 58.1 | |
| z = 2 (f10-pikl-z2) | 40.0% | 57.4 | -4.0 ± 4.2, pts -0.7 ± 0.9 |

- The gate barely matters between 0.5 and 1; a stricter z = 2 leans
  worse, just short of significance, giving back most of what the search
  adds over the network's top move. z = 1 stays. With c1-c3's low
  transfer at real tables, nothing argues for moving it either way.

## 2026-12-19: Distilling the planning field into one network (planner-b, molab + local)

The planning field (piKL people that play out their top 4 moves in 64
worlds, f7-l003) matches real 4p tables but costs 256 rollouts per
opponent decision, too slow for PPO opponents. planner-b-label
(0a65260) seats the half-B planner (pikl@0.03:pf2-b-e120@1^0.05:
big-ppo-shaping-2) at every seat of 256 tables per count, 3-7p, random
sides, and stores each decision's candidates, means and prior; `fit`
trains toward softmax(prior + mean / λ) over the candidates. A game cycle
takes 89 minutes on the shared GPU (rows settle when their game ends):
shard 0 is 107,597 rows (3p 13,400 ... 7p 29,397).

Fit on shard 0 alone (local, CPU, 20 epochs in a minute, init pf2-b-e120):
held-out policy loss 0.965 → 0.796, agreement with the planner's draw
0.674 → 0.746, still falling at epoch 20 with train and held-out close.

y5 greedy against each field (4p, random sides, 320 tables, same deals):

| field | y5 wins | y5 points | opponents | y5 science |
|---|---|---|---|---|
| people, no planning (pf2-b@1^0.05) | 46.2% | 57.5 | 51.0 | 15.8 |
| the same at T = 0.2 | 32.8% | 55.6 | 53.4 | 15.7 |
| distilled, 1 shard, T = 1 | 42.5% | 57.7 | 51.9 | 12.9 |
| distilled, 1 shard, T = 0.5 | 29.7% | 56.8 | 54.2 | 12.5 |
| **distilled, 1 shard, T = 0.2** | **24.1%** | 56.0 | **55.0** | **11.1** |
| **planning field (f9-greedy)** | **23.4%** | 54.4 | **54.3** | **11.4** |

- At T = 0.2 the distilled network plays like the planning field against
  greedy y5: wins, opponents' points and the science it lets y5 reach all
  match. Sharpening the undistilled people net does not get there (32.8%,
  science 15.7): denying science is what the planners learned to do, and
  the distillation carries it.
- The fit's distribution is flatter than its targets (it underfits one
  shard), which T = 0.2 compensates. More shards should need less.
- Next: fit on more shards, then B-ref PPO against the distilled field
  (half B) at opponent shares 0.33 and 0.67, judged on half A. A half-A
  distilled field (planner-a-label) gives held-out judging in seconds and
  held-out rollout personas for the app's search; the searched y5 against
  the distilled field, compared with f9-pikl-rollouts (44.4%, 58.1), checks
  that the match holds with search too.

Fits on every shard (molab, 30 epochs, about 3 minutes each):
planner-b-fit2 on 26 shards (382,892 rows) and planner-a-fit1 on the
half-A planner's 24 shards. Both level off by epoch 25: held-out policy
loss 0.769 and 0.766, agreement 76.4% and 76.5% (fit1: 0.796, 74.6%).
y5 greedy against them, as above:

| field | y5 wins | y5 points | opponents |
|---|---|---|---|
| planner-b-fit2, T = 1 | 39.7% | 57.3 | 52.4 |
| planner-b-fit2, T = 0.5 | 29.7% | 55.7 | 54.3 |
| planner-b-fit2, T = 0.2 | 25.3% | 55.9 | 55.0 |
| planner-a-fit1, T = 0.2 | 28.1% | 56.4 | 54.9 |
| planning field (f9-greedy) | 23.4% | 54.4 | 54.3 |

- Four times the rows barely moves the match: the planners' play is
  mostly learnt from one shard. At T = 0.2 both halves score like the
  planning field (opponents within 0.6 points, y5 wins 2-5 points high).
  planner-a-fit1@0.2 is the held-out field for B-half training (bref3),
  planner-b-fit2@0.2 the training field.

## 2026-12-19: Search more when unsure, and personas per count (f11, molab)

The app's search (y5, top 4 moves, z = 1) against f7-l003's planning
field, 320 tables, random sides, paired with f9-pikl-rollouts (256 fixed
worlds, 44.4% / 58.1). f11-adapt-2k keeps adding worlds, up to 2048, while
the top two moves are within the gate; this is the "search more when it
isn't confident" idea from real games. f11-3p/5p/7p ask, per count,
whether pf2-a planning-free people (with a pinch of y5) or people-a at
T = 0.3 make the better rollout personas.

| run | AI wins | points | vs 256 fixed (paired) |
|---|---|---|---|
| 256 fixed worlds (f9-pikl-rollouts) | 44.4% | 58.1 | |
| adaptive to 2048 (f11-adapt-2k) | 45.9% | 58.2 | +0.8 ± 4.4 |

- Searching on until confident does not measurably help: +0.8 ± 4.4 is
  noise and the points match. The app keeps 256 fixed worlds.
  f11-fixed-1k-r (1024 fixed worlds, rerun after the molab session died)
  checks whether more worlds help at all.
- 3p, at 3 players against the planning field:

  | rollout personas | AI wins | points | opponents | strength |
  |---|---|---|---|---|
  | people-a at T = 0.3 (f11-3p-ppl) | 45.9% | 56.1 | 52.9 | 61.2 ± 4.4 |
  | pf2-a with a pinch of y5 (f11-3p-pikl) | 56.2% | 58.3 | 52.4 | 72.5 ± 3.8 |

  Paired, pf2-a personas win by +11.3 ± 4.9 strength and +2.1 ± 1.0
  points, as at 4p (f9). The app now uses them at 3p too. 5p and 7p
  (lost with an earlier session) are queued again.
- f13-bref-3p-r repeats f11-3p-pikl with B-ref (bref1-forks-a) searching
  and anchoring the personas in place of y5: 61.6% / 59.0, opponents
  52.4, strength 75.7 ± 3.7. Paired with f11-3p-pikl: +3.2 ± 4.6
  strength, +0.7 ± 1.0 points. B-ref ties y5 at 3p as at 4p (f9), so the
  app's move off y5 costs nothing here.
- f11-7p-pikl-g (GPU rollouts) against f11-7p-ppl at 7p: pikl rollouts
  20.9% / 58.6 (strength 60.4), people-a@0.3 22.2% / 58.5 (59.7); paired
  +0.8 ± 3.5 strength, +0.1 ± 0.8 points. A tie on its own.
- 5p and 6p, people-a arms rerun on GPU rollouts (f11-5p-ppl-g3, y5
  searching; f11-6p-ppl-g3, B-ref) against the pikl arms: 5p 32.5% / 57.8
  against 34.4% / 59.1, paired +3.9 ± 4.5 strength, +1.2 ± 1.1 points; 6p
  24.1% / 58.6 against 28.4% / 59.6, +3.6 ± 4.1, +1.0 ± 0.9. Pooled over
  5-7p, pikl rollouts gain +2.8 ± 2.3 strength and +0.8 ± 0.5 points, and
  they won at 3p and 4p already. The app now rolls out pikl at every
  count, and people-a leaves it.
- f11-fixed-1k-g3 searches 1024 worlds per move in place of 256 (4p,
  B-ref, pf2-a pikl rollouts): 45.0% / 58.7, paired with f14-pf2-4p
  (256 worlds, otherwise the same): -0.2 ± 4.0 strength, +0.3 ± 0.9
  points, at 2.5 times the time. More worlds buy nothing; 256 stays.

### f14: a people fit from B-ref as the rollout persona

pf5-a-bref fits half A of BGA base-v2 from B-ref in place of y5 (120
epochs, as pf2-a-e120). At each run's best held-out epoch: held-out
log-loss 1.0044 against 1.0090, val 0.9878 / 59.4% against 0.9914 /
58.9%. f14 runs the app's search (B-ref, 4 x 256, z = 1) on GPU
rollouts against the planning field, with pf2-a or pf5-a-bref (each
@1^0.05:B-ref) in the rollouts, paired on the same deals:

| players | pf2-a | pf5-a-bref | pf5 - pf2 |
|---|---|---|---|
| 3 | 65.3% / 59.1 | 62.8% / 59.0 | -2.2 ± 4.7, pts -0.2 ± 0.9 |
| 4 | 43.8% / 58.4 | 45.9% / 58.4 | +3.1 ± 4.2, pts -0.1 ± 0.9 |

- A tie, so the app rolls out pf5-a-bref and holds no y5 weights. The
  opponent field still does (pf2-b, anchored to big-ppo-shaping-2);
  brefb-ppo, a second B-ref at seed 1, starts the clean field.
- f12-pikl-distilled-g3 runs f9-bref-pikl's search against the distilled
  planning field (planner-b-fit2@0.2) in place of the planning field
  itself: 53.8% / 59.6, opponents 53.6, strength 75.4 ± 3.4. Paired with
  f9-bref-pikl (42.8% / 57.5): +7.6 ± 4.3 strength, +2.1 ± 1.0 points.
  Greedy y5 found the two fields alike (within 2-5 win points), but a
  search beats the distilled field by far more. The distilled planners
  keep the planners' habits without the search that adapts them, and
  search exploits that. They stay a training field; search is judged
  against the real planning field.

## 2026-12-20: PPO against the distilled planning field (bref3, molab + local)

bref3-plan33-r and bref3-plan67-r rerun bref1-ppo-a's recipe (from
bref1-imitate, 22,000 iterations, shaping 0.5, self-play share 0.25) with
a third or two thirds of the opponent seats played by planner-b-fit1 at
T = 0.2, the distilled half-B planning field. Quick strength against the
champion: 55.2 and 53.9 (bref1-ppo-a: 54.0).

Greedy at 4p, 320 tables, random sides, paired with bref1-ppo-a on the
same deals, on two held-out half-A fields:

| field | bref1-ppo-a | plan33 | plan67 | plan33 - ctl | plan67 - ctl |
|---|---|---|---|---|---|
| distilled planners (planner-a-fit1@0.2) | 23.8% / 55.3 | 24.1% / 55.2 | 31.2% / 56.0 | -0.3 ± 4.1, pts -0.1 ± 0.9 | +3.5 ± 4.2, pts +0.7 ± 0.9 |
| people, no planning (pf2-a@1^0.05:big-ppo-shaping-2) | 46.6% / 56.3 | 44.4% / 55.7 | 42.2% / 56.8 | -0.1 ± 4.5, pts -0.6 ± 1.0 | +0.5 ± 4.6, pts +0.6 ± 1.1 |

- A third of the seats changes nothing. Two thirds leans ahead against
  the planners it never met (7 more wins in 100) and costs nothing
  against plain people, but +3.5 ± 4.2 is short of significance.
- j1 plays plan67 and the control at every count, 640 tables each,
  greedy, random sides, on the distilled half-A field
  (planner-a-fit1@0.2), paired on the same deals:

| players | bref1-ppo-a | plan67 | plan67 - ctl |
|---|---|---|---|
| 3 | 36.1% / 56.9 | 39.5% / 57.4 | +2.1 ± 3.4, pts +0.5 ± 0.6 |
| 4 | 24.8% / 54.7 | 27.7% / 55.4 | +1.8 ± 3.2, pts +0.7 ± 0.7 |
| 5 | 21.6% / 55.6 | 20.9% / 56.1 | +1.6 ± 2.8, pts +0.5 ± 0.6 |
| 6 | 17.3% / 56.1 | 16.1% / 55.8 | -0.6 ± 2.4, pts -0.3 ± 0.6 |
| 7 | 13.0% / 55.6 | 15.3% / 55.7 | +0.8 ± 2.6, pts +0.0 ± 0.6 |
| mean | | | +1.1 ± 1.3, pts +0.3 ± 0.3 |

- Two thirds planner opponents is worth about one strength point, if
  anything, and costs nothing at any count. Too small to replace B-ref
  in the app, but it is a free change to the recipe: the clean-lineage
  rebuild trains with two thirds of the opponent seats on the distilled
  planner field.

## 2026-12-20: Expected BGA rating (local, from saved arenas)

BGA rates a table as one two-player Elo game per pair of seats, so a
seat's strength (its mean score over the pairs it plays) maps to the
rating at which it would settle: R_field + 400 log10(s / (1 - s)).
`search_arena --field-rating R` (and `compare --field-rating R`) now
prints it.

**The anchor.** At the user's own base-game tables (a snapshot of the 45
followed tables; 43 replay), the app's real pairwise score and its
opponents' mean rating:

| players | games | pairwise score | opponents' rating | performance |
|---|---|---|---|---|
| 3 | 11 | 0.659 ± 0.212 | 1622 | 1747 |
| 4 | 26 | 0.679 ± 0.127 | 1559 | 1698 |
| 5-7 | 6 | | | too few |
| all | 43 | | | 1692 |

The user's own BGA rating, which started at the new-player value, ended
in the same range. f7-l003, the planning field, reproduces the app's real
4p results, so it stands for 1,560-rated people
(`PLANNING_FIELD_RATING`). Check: the app as it was then (y5, people-a
rollouts) scores 0.626 against the field, which reads as 1,648 against
the real 1,698 [about 1,450, 2,000]. The real games are the weak link:
the arena intervals below cover only the arena's own noise.

**Expected rating of the app as it is** (B-ref searching its top 4 moves
x 256 worlds at z = 1, pf5-a-bref pikl rollouts; planning field, 320
tables each, random sides):

| players | run | win | points | opponents | rating |
|---|---|---|---|---|---|
| 3 | f14-pf5-3p | 62.8% | 59.0 | 52.7 | 1747 [1712, 1785] |
| 4 | f14-pf5-4p | 45.9% | 58.4 | 52.7 | 1719 [1691, 1750] |
| 5 | elo-app-5to7 | 32.8% | 58.9 | 54.7 | 1664 [1637, 1692] |
| 6 | elo-app-5to7 | 25.3% | 59.7 | 55.9 | 1656 [1631, 1682] |
| 7 | elo-app-5to7 | 22.2% | 59.3 | 55.8 | 1642 [1617, 1668] |

At 5-7p the pf5 rollouts tie the
older pf2 ones (paired +0.4 ± 4.2, +0.9 ± 3.8, +1.2 ± 3.5 strength).

- The app plays like a 1,720-1,750 player at 3-4p and 1,640-1,660 at
  5-7p, where the field is unvalidated (6 real games) and each pair is a
  smaller share of the table.
- **The network alone** (elo-bref-greedy-plan, B-ref without search, 4p):
  23.1% / 55.3 points, rating 1562 [1534, 1589], level with the people it
  plays. The search is worth about 160 rating points (f14-pf5-4p minus
  it: +21.2 ± 4.5 strength, +3.1 ± 0.9 points).
- **The distilled field as a cheap yardstick.** B-ref without search
  against planner-a-fit1@0.2 (elo-bref-greedy-dist, same deals, 2 s) scores
  0.533, which puts that field at about 1,540 for a network without
  search. It undervalues search: B-ref searching against planner-b-fit2@0.2
  (f12) reads 1,755, 65 above the planning field's 1,690. Use it to track
  a network's rating during training; judge searchers on the planning
  field.

**Ref B's PPO stage** (brefb-ppo: B-ref's recipe at seed 1 with
`--sync-tables`, best quick strength 57.9 against bref1-ppo-a's 54.0).
Without search on the planning field, 4p, same deals as
elo-bref-greedy-plan:

| network | win | points | rating |
|---|---|---|---|
| bref1-ppo-a (B-ref's PPO stage) | 18.4% | 53.8 | 1518 [1490, 1545] |
| brefb-ppo (Ref B's PPO stage) | 18.1% | 53.9 | 1519 [1491, 1547] |
| bref1-forks-a (B-ref) | 23.1% | 55.3 | 1562 [1534, 1589] |

- Ref B ties B-ref's PPO stage (+0.2 ± 4.8 strength, +0.0 ± 1.0
  points): the recipe reproduces across seeds and on the fast pipeline,
  and the quick arena's 57.9 was noise. The forks stage is worth about
  45 rating points (+6.3 ± 4.4 strength, +1.5 ± 1.0 points).
  brefb-forks (seed 1) follows.

**A clean planning field.** pf5-b-brefb is the half-B people fit from
brefb-ppo, run the way pf5-a-bref was: 120 epochs, 4 minutes on the GPU,
best held-out log-loss 0.9943, val 0.9923 / 59.1%. The field
`pikl@0.03:pf5-b-brefb@1^0.05:brefb-ppo` (f15) plans like f7-l003 but
holds no y5 or soup weights, and none of the app's (bref1, pf5-a). On
the same 4p deals as the old field:

| player | old field | clean field | change | clean field's rating |
|---|---|---|---|---|
| the app (f14-pf5-4p → f15-app-4p) | 45.9% / 58.4 | 45.0% / 57.9 | −3.3 ± 4.4 | 1586 (app at 1719) |
| B-ref greedy (→ f15-bref-greedy) | 23.1% / 55.3 | 19.1% / 54.7 | −4.7 ± 4.8 | 1593 (B-ref at 1562) |

- The clean field is about as strong as the old one, maybe a little
  stronger; both anchors put it at **1590**. Pass `--field-rating 1590`
  when judging on it. planner-b5-label distils it (GPU rollouts).
- The app as it is on the clean field at every count (f15-app-4p and
  f15-app-3567, 320 tables each, field at 1590), next to its rating on
  the old field:

| players | win | points | opponents | clean field | old field |
|---|---|---|---|---|---|
| 3 | 63.7% | 58.4 | 52.0 | 1785 [1750, 1824] | 1747 |
| 4 | 45.0% | 57.9 | 52.4 | 1723 [1694, 1752] | 1719 |
| 5 | 33.1% | 58.7 | 53.9 | 1693 [1666, 1722] | 1664 |
| 6 | 22.8% | 58.7 | 55.6 | 1659 [1634, 1685] | 1656 |
| 7 | 20.9% | 58.8 | 55.7 | 1654 [1629, 1680] | 1642 |

- The two fields agree within their intervals at every count; the clean
  one reads the app 10 to 40 points higher away from 4p, where it was
  anchored. The clean field can replace the old one for judging.

**Ref B's forks stage** (brefb-forks: bref1-forks-a's command at seed 1,
2,300 iterations, 2.4 h). Its quick arena kept the first evaluation
(iteration 500, 56.1) as best.pt. Without search on the old planning
field, 4p, same deals as elo-bref-greedy-plan:

| network | win | points | rating | vs B-ref |
|---|---|---|---|---|
| brefb-ppo | 18.1% | 53.9 | 1519 [1491, 1547] | -6.1 ± 4.8 |
| brefb-forks best.pt (iteration 500) | 20.6% | 54.1 | 1524 [1496, 1553] | -5.4 ± 4.6 |
| brefb-forks latest.pt (iteration 2300) | 20.6% | 54.8 | 1539 [1512, 1567] | -3.2 ± 4.2 |
| bref1-forks-a (B-ref) | 23.1% | 55.3 | 1562 [1534, 1589] | |

- The quick arena picked the wrong checkpoint: its spread between
  evaluations (52.1 to 56.1) is as wide as the gain it is meant to find.
  The last checkpoint ties B-ref, so Ref B is brefb-forks/latest.pt.
- Across the two seeds the forks stage is worth 20 to 45 rating points
  (+2.9 ± 4.9 and +6.3 ± 4.4 strength). For a stage this short, keep the
  last checkpoint, or judge the candidates on the planning field.

**The clean fields, distilled and anchored.** planner-b5-label ran the
clean field's planner in every seat with GPU rollouts: 16 shards in
240 minutes, about 6.6 times the CPU labels' rate. planner-b5-fit (30
epochs on them, from pf5-b-brefb): held-out policy loss 0.781, agreement
77.1% (planner-b-fit2: 0.769, 76.4%). B-ref without search against it,
same deals as f15-bref-greedy (45.5, 19.1%, opponents 54.1 on the live
field):

| T | strength | win | points | opponents |
|---|---|---|---|---|
| 0.2 | 52.3 ± 3.9 | 24.7% | 56.0 | 55.0 |
| 0.5 | 55.7 ± 4.0 | 29.1% | 55.9 | 54.2 |
| 1 | 65.3 ± 3.6 | 37.2% | 56.7 | 51.9 |

- T = 0.2 matches, as it did for planner-b-fit2: the opponents score
  like the live field, and the network wins about 6 points more often.
- The clean half-A field (`pikl@0.03:pf5-a-bref@1^0.05:bref1-forks-a`,
  held out from Ref B) rates about 1575: brefb-forks/latest.pt scores
  44.2 there (1580 from its 1539), brefb-ppo 43.2 (1567 from 1519).

## 2026-12-20: Prediction for the app's next real games (written before them)

The field's rating (1560) was anchored on the same 43 real games that
chose the field (f1-f7), so "the app plays at about 1720" is in-sample.
The games played from 2026-12-21 on are the out-of-sample check. The app
as of 67ca039: B-ref advising, pf5-a-bref piKL rollouts, top 4 moves x
256 worlds, z = 1, calibrated win chances.

**Prediction** (base game, the user following the advice):

| players | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|
| expected performance | 1750-1785 | 1720 | 1665-1695 | 1655 | 1640-1655 |

**The rival reading.** c1-c3 found that only 9-17% of the search's gain
over the network's top move shows up at real tables. If that is right
and the arena's +160 for search is not, the app plays near the network
alone: about 1580 at 4p.

**Check** (`python -m py7wonders_ml.own_rating COPY --since 2026-12-21`,
on a copy of the watcher's tables):
- At about 0.33 pairwise score per game (the 26 games at 4p), 50 games
  at 3-4p give a 95% interval of about ±75 rating points.
- 4p performance (3p alongside) with the interval above 1640: the arena's
  search gain transfers, and search stays the lever.
- Below 1640: the arena overstates search at real tables, and the
  network and the people model come first.
- Caveats: the user may not follow every piece of advice, and the
  opponents met may drift in rating.

## 2026-12-20: The app's rating from the val tables (local, from c1-c3)

The rating above rests on the user's 43 games, which also chose the field.
`val_rating` estimates it from base-v2 val instead: 1000 real base-game
tables with each seat's BGA rating, none of them the user's. Two parts.

**Does BGA's Elo hold there?** Over every pair of rated seats, real results
are flatter than the 400 scale (best fit 490), and the top bands play
below their rating: the rating is a noisy reading of strength, and high
readings are partly luck.

| rating band | mean rating | performance [95%] | pairs |
|---|---|---|---|
| 1500-1600 | 1549 | 1552 [1541, 1563] | 4993 |
| 1600-1700 | 1641 | 1627 [1613, 1641] | 3106 |
| 1700-1800 | 1726 | 1678 [1637, 1715] | 561 |
| 1800+ | 1822 | 1750 [1580, 1998] | 31 |

So the best player's peak of 1882 probably means a playing strength in
the high 1700s. "Better than the best player" is a claim about rating, so
the bar stays 1882, but a model rated about 1850 would already beat them
more often than not.

**What would a seat that followed the advice have scored?** c1-c3 played
out every decision of these games with y5's search. A seat's real points
are raised by its regret against the advice, at the transfer fitted on the
same seats (network top move and the search's extra separately, refitted
in every bootstrap draw). The raised seat then meets its table's real
points and ratings. The "people" row checks the method: real seats
perform at their mean rating, 1534.

| judge (rollouts) | transfer (top, extra) | people | network top | advice | advice at full credit |
|---|---|---|---|---|---|
| c1: pf2-a@0.3 | 0.31, 0.08 | 1532 | 1604 [1597, 1611] | 1621 [1606, 1631] | 1887 |
| c2: piKL | 0.40, 0.16 | 1531 | 1625 [1617, 1634] | **1643 [1632, 1654]** | 1839 |
| c3: strong | 0.31, 0.13 | 1532 | 1606 [1599, 1616] | 1634 [1623, 1649] | 1949 |

The advice by player count, c2: 3p 1641, 4p 1642, 5p 1652, 6p 1651,
7p 1621.

- **The val tables put the app (y5 era) at about 1620-1645**, the network
  alone at about 1605-1625. The search adds 20-30 here and +160 in the
  arena. This is the rival reading's side of the prediction above, and
  well under the arena's 1720 at 4p. The user's own 43 games (1692,
  about ±105) cannot tell the two apart.
- "Full credit" (the search's numbers taken at face value) gives
  1840-1950. The gap between the two rows is what fails to transfer, and
  it is the whole gap to the goal.
- The intervals cover game-to-game luck and the transfer fit, not the
  method: the transfer is a regression across seats, other seats' points
  stay as they were, and the moves judged are the person's, from the
  person's positions. Unlike the arena, though, the anchor is real
  ratings on real tables, out of sample.
- c4 (B-ref with the app's current rollouts) reruns this for today's app.

    cd python && uv run python -m py7wonders_ml.val_rating base-v2-val-games.json.gz c2-regret-pikl/regret.json

**Look schedule for the real-game check** (added before any of those
games). `own_rating` now prints each performance rating with a
bootstrap-by-game interval, at 95% for one look and at 95% shared over
three looks. The claim is read only at 50, 100 and 200 own base games
since 2026-12-21, all counts pooled as BGA pools them, using the
three-look interval. On the 43 games so far: 1692, 95% [1616, 1774],
three looks [1598, 1792]. The two estimates to tell apart are the
arena's (about 1720 at 4p) and the val tables' (about 1640).

## 2026-12-20: Rollout seats that plan (pr, molab)

Outside review #2's top lever: the app's rollout seats play a distilled
planner (planner-a-fit1, half A, pf2-a-e120 planning with
big-ppo-shaping-2 anchoring), the way real players and the judging field
plan. Otherwise the app as it is (B-ref, 4 x 256, z = 1) on the clean
half-B planning field (rated 1590), paired with f15 on the same deals.

| rollout seats | players | win | points | rating | vs f15 (paired) |
|---|---|---|---|---|---|
| pf5-a-bref piKL (f15, the app) | 3 | 63.7% | 58.4 | 1785 | |
| planner-a-fit1 @ 0.2 | 3 | 53.4% | 57.3 | 1724 | -7.0 ± 4.9, points -1.1 ± 0.9 |
| pf5-a-bref piKL (f15, the app) | 4 | 45.0% | 57.9 | 1723 | |
| planner-a-fit1 @ 0.2 | 4 | 40.0% | 57.4 | 1700 | -2.9 ± 4.5, points -0.5 ± 1.0 |
| planner-a-fit1 @ 0.5 | 4 | 38.4% | 57.5 | 1717 | -0.7 ± 4.2, points -0.5 ± 0.9 |

- Planning rollout seats do not help, and hurt at 3p. The piKL rollouts
  stay. planner-a5-label (a clean half-A planner for this use) is
  stopped.

## 2026-12-20: Rollout seats that know the rating, and a "strong" field (rs, rd, molab)

Outside review #2, item 3. pf6-b-rating (half B, a people fit that reads the
player's BGA rating) plans as the field, `pikl@0.03`, anchored as usual;
pf6-a-rating (half A) plays the app's rollout seats at a given rating
(GPU rollouts fold the rating into the first layer's bias, `d3df818`).
4p, 320 tables, same deals in every run, paired.

| app | field | win | points | strength | paired |
|---|---|---|---|---|---|
| B-ref 4 x 256, pf5-a-bref rollouts (the app) | pf6-b @ 1750 | 45.9% | 58.5 | 70.2 | |
| same, pf6-a rollouts @ 1750 (matched) | pf6-b @ 1750 | 46.2% | 58.5 | 70.1 | vs app -0.1 ± 4.0, points -0.0 ± 0.9 |
| same, pf6-a rollouts @ 1550 | pf6-b @ 1750 | 42.5% | 58.0 | 67.7 | vs app -2.5 ± 4.1, points -0.5 ± 0.9 |
| B-ref greedy | pf6-b @ 1750 | 20.9% | 54.5 | 47.6 | app vs greedy +22.6 ± 4.2, points +4.0 ± 1.0 |
| B-ref greedy | pf6-b @ 1350 | 23.4% | 54.0 | 48.6 | 1750 vs 1350 -1.0 ± 4.7 |
| B-ref greedy | pf6-b @ 1950 | 20.6% | 55.8 | 48.6 | 1950 vs 1350 +0.1 ± 4.7, points +1.8 ± 1.0 |
| the app (f15) | clean half B (1590) | 45.0% | 57.9 | 68.2 | the app at 1750 field: +2.0 ± 4.6 |
| pf6-a rollouts @ 1550 | clean half B (1590) | 44.4% | 58.5 | 68.8 | vs f15 +0.6 ± 4.3, points +0.6 ± 0.8 |

- Rollout seats that know the rating gain nothing, matched or not. The
  tracker keeps the pf5-a-bref rollouts and gets no per-seat ratings.
- The rating dial does not make a planning field stronger: greedy B-ref
  scores the same against it at 1350, 1750 and 1950. Higher ratings only
  raise everyone's points (+1.8 at 1950), a change of style. At lambda
  0.03 the field's strength is its planning, so a "strong-player field"
  has to come from planning (lambda) or a stronger prior, not the rating
  input.
- Search does not lose its edge against planners: greedy B-ref is below
  par in this field (47.6), the app is +22.6 above it.

## 2026-12-20: Taking deal luck off the own-game rating (local)

Outside review #2, item 1: an AIVAT-style control variate, so that fewer real
games pin down the app's rating. At each age's deal the network's value
of the user's real position minus its mean over 256 other deals of the
same cards (`VecEnv.branch(deal=True)`, briefly allowed at any age's
first turn). The differences have mean zero whatever the network gets
wrong, so the score minus their sum keeps its expectation. Value: B-ref's
head (predicted rank score, the seat's mean pairwise score).

On the user's 48 finished base games (copy of the watcher's tables):

| | performance [95%] | per-game score sd |
|---|---|---|
| raw | 1696 [1620, 1778] | 0.322 |
| less deal luck | 1698 [1623, 1783] | 0.324 (variance x1.02) |

The head does track the result (correlation 0.31, 0.59 and 0.60 with the
real value at the start of Ages I, II and III), but the user's own hand
moves it little: luck sd 0.025 per age, uncorrelated with the result.

**Upper bound.** How much of a seat's rank-score variance can a deal
explain at all? The same 200 deals (boards and all three ages) played
16 times each by pf5-a-bref at T = 1 in every seat:

| players | deal share | play share |
|---|---|---|
| 3 | 4% | 96% |
| 4 | 5% | 95% |
| 7 | 8% | 92% |

- **Deal luck is not where the variance is.** Even a correction that saw
  every hand (an oracle value) could narrow the interval by at most
  about 4%. The rest is play, the people's and ours. AIVAT removes
  that part only where the opponents' policy is known. A people model
  standing in for them would leak their real strength, which is the
  thing being measured, into the correction.
- Item 1 is closed. The code was not kept. The real-game check stays as
  pre-registered (50, 100 and 200 games), and the val-table estimate
  (`val_rating`) stays the fast one.

## 2026-12-20: Searching the top 8 moves at 5-7p (tk8, molab)

Outside review #2, item 4. The app as it is (B-ref, 256 worlds, z = 1,
pf5-a-bref rollouts) on the clean planning field (1590), searching the
network's top 8 moves in place of 4. Paired with f15-app-3567 on the same
deals, 320 tables per count.

| players | top 4 (f15) | top 8 (tk8) | top 8 minus top 4 |
|---|---|---|---|
| 5 | 64.5 (33.1% / 58.7) | 66.5 (34.7% / 59.6), 1709 | +2.1 ± 3.9, points +0.9 ± 1.0 |
| 6 | 59.8 (22.8% / 58.7) | 62.5 (26.2% / 58.8), 1679 | +2.6 ± 3.9, points +0.1 ± 0.9 |
| 7 | 59.1 (20.9% / 58.8) | 61.9 (22.2% / 59.4), 1675 | +2.8 ± 3.7, points +0.7 ± 0.9 |

- Each count alone is within noise, but all three point the same way:
  about +2.5 ± 2.2 pooled. On this laptop a 7p first-turn search takes
  2.4 s in place of 1.2 s.
- tk8-34 at 3-4p, paired with f15: 3p 78.2 (66.9% / 58.7, 1812),
  +2.7 ± 4.3, points +0.3 ± 0.9; 4p 68.8 (46.2% / 57.9, 1727), +0.6 ± 4.6,
  points -0.1 ± 1.0.
- All five counts are positive, about +2.2 ± 1.8 pooled: the app now
  searches the top 8 at every count.

## 2026-12-20: Regret noise in the val-table transfer (local)

`val_rating`'s transfer is a regression of real points on each seat's
summed regret, and each regret is a search mean over 32 worlds. Their
sampling noise is 22% of the regrets' spread across seats for the
network's top move and 27% for the search's extra, which biases the
transfer towards zero (errors-in-variables). `val_rating` now also fits
it with each regret's sampling covariance subtracted (32b166a). On c4's
first 281 games (B-ref, the app's current rollouts):

| row | rating [95%] |
|---|---|
| people as played | 1534 |
| network top | 1642 [1627, 1660] |
| advice, transfer 0.43 / 0.28 | 1668 [1650, 1685] |
| advice, noise-corrected 0.54 / 0.35 | 1699 [1678, 1725] |
| advice at full credit | 1841 |

The corrected reading lands on the user's own games (1696) and near the
arena's 1720. The full c4 rerun follows.

## 2026-12-20: How strong are the top players really? (local)

The goal's bar was the best peak rating seen, about 1880. A peak follows a
lucky run, so `top_players` measures the top players' performance rating
(own_rating's pairwise Elo against the ratings they met) over the
2026-12-18 snapshot's ranked base-game tables: 11,799 tables, train and
val only (2,493 sealed test tables and 47 of the user's own skipped). It
ranks the 755 people with at least 15 tables by their median rating there
and reads the top 25 (15 to 152 tables each):

- Their performance averages 13 points under their median rating, so the
  ratings at the top are about right on average.
- Pooled, the 25 perform at 1721. The true spread between them is only
  about 22 points (Q = 29 on 24 df): most of the spread in their measured
  performances is noise.
- The top-rated player by median rating performs 1759 [1656, 1885] over
  40 tables. The strongest by performance gets 1842 [1783, 1913] over 89
  tables, 1759 ± 36 shrunk towards the pool.

So the best real player is about 1760 to 1840, not 1880. The app reads
about 1700 (own games 1696, val tables 1699, arena 1675-1812 by count).
That is the pool of the top 25, and about 60 to 140 points under the best
one. The goal then needs the app's own lower bound above the best
player: above 1760 against the shrunk estimate, 1840 against the raw one. The ceiling diagnostics (dx-*) test whether any
searcher can get there in this game.

## 2026-12-20: Is the field as random as people? (local)

The ceiling diagnostics (dx-*) ask what knowing the opponents is worth,
which depends on how predictable they are. Each model's temperature that
best predicts the real moves of the base-v2 val shard (75,752 decisions,
held out from every people fit):

| model | top-1 | best T, all | best T, 1700+ (3,427 rows) |
|---|---|---|---|
| pf5-b-brefb (the field's people net) | 59.0% | 1.08 | 0.92 |
| pf5-a-bref (the app's rollouts) | 59.4% | 1.08 | 0.92 |
| planner-b5-fit (the field, distilled) | 56.9% | 1.62 | 1.38 |

- The people nets are calibrated: T = 1 is within 0.003 of their best
  log-loss. Top players are a little more predictable (T = 0.92) and
  weak ones less (T = 1.38 under 1400).
- The planning field is too sure. Its distillation must be flattened to
  T = 1.4-1.6 to predict people, and the live field is sharper still
  (the fit at T = 1 is flatter than its targets; T = 0.2 matches its
  play). It matches real results, not real moves: people are less
  predictable than the field, so a ceiling measured on it overstates
  what modelling the opponents can be worth.
- Second set of ceilings on a field as random as real 1700+ players,
  `pf5-b-brefb@0.92` (no planning, so the rollouts can model it
  exactly): dx-plain-honest rates that field from the app's rating, then
  dx-plain-game and dx-plain-model. dx-game-b5 and dx-model-b5 model the
  planning field with its distillation in place of dx-game-47.

## 2026-12-20: Top 16 moves (tk16-47, molab)

The app's search over its top 16 moves in place of 8 (cb3b46a, otherwise
as tk8), 320 tables per count on the clean field (1590), paired with tk8:

| players | strength | win / points | rating | paired vs top 8 |
|---|---|---|---|---|
| 4 | 70.5 | 45.9% / 58.5 | 1742 [1713, 1772] | +1.8 ± 4.4, points +0.6 ± 1.0 |
| 7 | 61.7 | 19.1% / 59.2 | 1673 [1649, 1698] | -0.2 ± 3.5, points -0.3 ± 0.8 |

- About +0.7 ± 2.8 pooled, at twice the search time (about 4.8 s on a 7p
  first turn here). The app stays at the top 8: the moves past the eighth
  are rarely good enough to clear z = 1.

## 2026-12-20: Ceilings I: hidden hands and the field's people nets (dx, molab)

Diagnostics, not strength (search_arena `--see`, `--allow-leak`,
c6b511b). The app's search (B-ref, top 8 x 256, z = 1) on the clean
field (1590), 320 tables per count, paired with tk8 (the same search,
honest):

| run | what the search knows | 4p | 7p |
|---|---|---|---|
| tk8 (honest) | its own view; held-out people rollouts | 68.8, 1727 | 61.9, 1675 |
| dx-model-47 | the field's own people nets in its rollouts | +0.2 ± 4.5 (1728) | -0.7 ± 3.8 (1669) |
| dx-hands-47 | every hidden hand | -1.9 ± 4.5 (1712) | +2.3 ± 3.7 (1692) |

- Neither is worth anything measurable. Seeing every hand matches the
  old oracle result (+0-2). Rolling out with the field's own people nets
  in place of the held-out ones gains nothing either: the held-out
  people nets already model the field's base play as well as its own.
- What dx-model-47 leaves out is the field's planning step (pikl@0.03);
  dx-model-b5-r models it with the distilled field, and dx-game-b5-r
  adds the real game. If those also gain little, the limit is the
  search itself (one ply over the top 8, the network playing out its
  own later moves), not what it knows.

## 2026-12-20: Ceilings II: a sharp model of the field hurts (dx-b5-r, molab)

The same diagnostics with planner-b5-fit@0.2 (the clean field distilled,
at the temperature that matches its results when seated) as every rollout
seat, paired with tk8:

| run | 4p | 7p |
|---|---|---|
| dx-model-b5-r: distilled field in the rollouts | -8.7 ± 4.3 (1661) | -1.3 ± 3.8 (1665) |
| dx-game-b5-r: and the real game, later deals included | -14.5 ± 4.8 (1620) | -7.4 ± 3.9 (1622) |

- Not a ceiling: the opponent model is the problem. T = 0.2 matches the
  field's results, not its moves; as a prediction it is sharp and often
  wrong, and the search trusts it. Knowing the real game makes it worse,
  as nearly deterministic opponents leave the 256 worlds as one
  confidently wrong future with nothing to average over.
- Lesson for the app: an overconfident model of the opponents costs far
  more than an imperfect but calibrated one (the held-out people nets at
  T = 1). Never sharpen rollout personas to match results.
- dx-*-b5t1 rerun both at T = 1, where the fit is calibrated to the
  field's draws by construction (it trains on the planner's
  distribution). The dx-plain runs model their field exactly.

## 2026-12-21: The app on all 1000 val tables (c4 + c4b, molab + local)

c4b judged val games 282-1000 (c4 had 1-281): B-ref advising, 4 x 64
worlds, the app's rollouts (pf5-a-bref piKL with B-ref). 75,752 decisions
at 1000 tables. `val_rating` on the merged regrets:

| row | all | 3p | 4p | 5p | 6p | 7p |
|---|---|---|---|---|---|---|
| people as played | 1532 | 1522 | 1529 | 1552 | 1510 | 1519 |
| network top | 1636 | 1627 | 1635 | 1650 | 1625 | 1611 |
| advice | 1657 | 1643 | 1660 | 1670 | 1641 | 1620 |
| **advice, noise-corrected** | **1689 [1675, 1703]** | 1676 | 1696 | 1698 | 1672 | 1646 |
| advice at full credit | 1853 | 1857 | 1861 | 1856 | 1845 | 1800 |

- Transfer 0.41 / 0.22, noise-corrected 0.52 / 0.26 (281 games: 0.54 /
  0.35). The full set settles about 10 points under the first 281
  games' 1699, and agrees with the user's own games (1696) and the
  arena (1675-1812 by count, about 1720 at 4p).
- The people rated 1700-1800 here perform 1678 [1637, 1715]: the app's
  advice plays like a strong 1700s player, short of the best (1760-1840,
  "How strong are the top players really?").
- Win chances: refitted on odd games, sigmoid(0.79 logit(shown) - 0.02)
  against the app's (0.77, -0.04), at 64 worlds where the app uses 256.
  No change.

## 2026-12-21: Ceilings III: the real game with a calibrated field model (dx-game-b5t1, molab)

dx-game-b5-r again with planner-b5-fit at T = 1: the search plays out the
real game (every hand, later deals) with a calibrated model of the
field's moves; only the opponents' own draws are unknown. Paired with tk8:

| players | strength | win / points | rating | paired |
|---|---|---|---|---|
| 4 | 75.6 | 51.9% / 59.7 | 1786 [1757, 1819] | +6.8 ± 4.3, points +1.8 ± 1.1 |
| 7 | 72.6 | 34.1% / 61.6 | 1759 [1733, 1787] | +10.7 ± 3.4, points +2.1 ± 0.8 |

- The same run at T = 0.2 lost 14.5 and 7.4: the temperature of the
  opponent model swings a search by 20 points of strength.
- Nearly everything a player could know is worth about +60 rating at
  4p and +85 at 7p, to about 1760-1790. That reaches the best player
  shrunk (1759) but not raw (1842), and only with knowledge no one has.
  The search's own play (one ply over its top 8, the network playing
  out its own later moves) caps it, not what it knows.

## 2026-12-21: Ceilings IV: what caps the search (nw, cs, gr, dx, molab)

The app (tk8: B-ref, top 8 x 256 worlds, z = 1, pf5-a-bref personas) on
the clean planning field (1590), 320 tables per count, each run paired
with tk8 on the same deals unless noted.

**The field model.** planner-b5-fit at T = 1 as the rollout personas,
honest information (dx-model-b5t1): 4p 69.0, 45.9% / 58.2 points, 1729,
+0.2 ± 4.2; 7p 61.1, 23.4% / 59.3, 1668, -0.8 ± 3.8. A calibrated model
of how the field moves is worth nothing, the third test to say so.

**The field's planning.** Against the same people network without its
planning (dx-plain-honest-r: pf5-b-brefb sampled at T = 0.92) the app
scores 4p 92.6, 83.8% / 61.7 (+23.9 ± 4.2 over tk8's field) and 7p
90.1, 63.1% / 61.4 (+28.2 ± 3.6). The plain field rates about 1290:
planning is what makes the field strong.

**The network that plays on.** Each network alone (candidates 1, gr-*)
and as the searcher's continuation (`--rollout-self`, cs-*):

| network | alone 4p / 7p | search on it (nw) | plays on for B-ref (cs) |
|---|---|---|---|
| B-ref | 45.5, 19.1% / 54.7, 1559; 49.4, 12.8% / 56.4, 1586 | tk8 | tk8 |
| bref1-ppo-a | -3.1 ± 4.5; -2.1 ± 3.8 | +0.2 ± 4.6; -2.1 ± 3.5 | +0.7 ± 4.2; -0.3 ± 3.6 |
| pf5-a-bref (people) | -20.3 ± 4.7 (1401); -24.1 ± 4.0 (1402) | | -4.0 ± 4.3 (1696); -2.2 ± 3.3 (1659) |

- On this field bref1-ppo-a is only ~20 Elo below B-ref, so nw and cs
  span little. The people model is ~170 Elo below; as the continuation
  it costs ~20 Elo. The slope is ~0.1-0.15: a continuation 700 Elo
  better would be needed for the missing ~100. A better network to play
  on is not the lever.

**The gate and the breadth, with the real game seen** (diagnostic:
`--see game`, b5t1 personas, `--allow-leak`; paired with dx-game-b5t1,
75.6, 51.9% / 59.7, 1786 at 4p):

| run | change | 4p | paired |
|---|---|---|---|
| dxz0-game-4p | z = 0 | 73.8, 50.9% / 59.0, 1769 | -1.8 ± 3.7 |
| dxc16-game-4p | top 16 | 75.2, 49.7% / 59.8, 1783 | -0.4 ± 3.6 |

- Neither the z gate nor breadth holds the ceiling down. Of the one-ply
  search's parts only its depth is untested: two-ply follows.

**Two ply** (`--inner-candidates 4 --inner-worlds 16`: in each world the
searcher's next move is itself searched from its view of that world;
3p, top 8 x 64, paired with the same search at one ply):

| run | 3p | paired |
|---|---|---|
| nest-ctl-3p (one ply) | 74.2, 60.6% / 57.5, 1774 | |
| nest-3p (two ply) | 75.0, 60.6% / 58.1, 1781 | +0.8 ± 4.8, points +0.5 ± 0.9 |

- Killed: the bar was +15. It cost 18x the time (4727 s against 264 s).
  The inner search is small (16 worlds, gated at z = 1), so it may often
  keep the network's move; but the continuation slope above says even a
  much better next move is worth little.

**The plain field, diagnostics** (paired with dx-plain-honest-r):
the real game seen (dx-plain-game-r) 4p 96.2, 90.9% / 62.0, +3.6 ± 2.3;
7p 94.1, 77.5% / 63.7, +4.0 ± 2.1. The exact field model
(dx-plain-model-r) 4p 93.8, 86.6% / 61.5, +1.2 ± 2.6; 7p 90.5, 66.2% /
61.5, +0.4 ± 2.3.

**Summary.** Information, an opponent model, the z gate, breadth, the
network that plays on and a second ply are each worth 0-20 Elo on the
planning field. Nothing about the search's shape moves the app's
~1730 (4p) / ~1675 (7p).

## 2026-12-21: The rollout field's temperature, judged on real tables (tr-roll, molab + local)

Outside review #2 asked whether the field the search plays out against is
the one that matches real tables. The val-table judge (`real-regret`,
B-ref, 4 x 64, people continuation) ran on train-b games with four
rollout fields, everything else equal. molab reclaimed the sandbox at
645-671 games; `val_rating` on each, then a paired bootstrap over the 645
shared games (300 draws, the same game weights for both):

| rollouts | transfer (corr) | network top | advice, noise-corrected | paired against base |
|---|---|---|---|---|
| pf5-a-bref T 1, 5% B-ref (base, the app) | 0.39 (0.49) | 1632 | 1682 [1668, 1702] | |
| T 0.7 | 0.37 (0.45) | 1629 | 1671 [1653, 1690] | -10 [-28, +6]; transfer -0.04 [-0.08, -0.01] |
| T 1.3 | 0.43 (0.58) | 1641 | **1700 [1685, 1719]** | **+18 [+3, +34]; transfer +0.08 [+0.05, +0.12]** |
| T 1, no B-ref (pure) | 0.39 (0.54) | 1624 | 1678 [1660, 1696] | -7 [-25, +14] |
| T 1.6 | 0.40 (0.56) | 1629 | 1682 [1665, 1700] | -0 [-16, +18]; transfer +0.06 [+0.02, +0.11] |
| T 2.0 | 0.41 (0.60) | 1628 | 1686 [1668, 1704] | +4 [-14, +23]; transfer +0.11 [+0.05, +0.17] |

- A warmer field transfers better: from T 1.3 up, regret measured
  against the warmer rollouts predicts the seats' real points more
  closely (+0.06 to +0.11). The advice does not follow: T 1.3's +18 is
  the best of five variants and barely clears zero, and T 1.6 and 2.0
  are flat. Most of it is likely luck.
- The arena's planning field said T ~0.9 matched real moves; real
  results do not prefer a colder field, and at most mildly a warmer one.
- B-ref's 5% in the field is neutral to slightly helpful.

**Val confirmation (tv13-a/b/c).** T 1.3 on all 1000 val tables at c4's
commit, paired with c4 + c4b (the app at T 1) over the same games:
noise-corrected advice -8 [-21, +5], plain advice -10 [-20, -1], network
top -1 [-9, +6], transfer +0.02 [-0.02, +0.05].

- It does not replicate: train-b's +18 was luck, the best of five. The
  app stays at T 1. Between T 0.7 and 2 the rollout field's temperature
  is worth nothing measurable on real tables, closing outside review #2's
  item 3.

## 2026-12-21: Offline ExIt on real BGA positions (rx, molab + local)

Outside review #2's item 2: the app's search labels real positions instead
of self-play. `trainer label --games` (0423c20) searched every turn of the
4981 half-B BGA train games (B-ref top 8, pf5-a-bref piKL-pinch rollouts,
64-256 adaptive worlds, mean 184): 375,511 rows in 6 h (rx-label). The
search changes the top move on 10.5% of rows, mean |z| 2.93.

rx-fit: B-ref fitted on all of them, 20 epochs, best by held-out gain.
Held-out gain 0.0011 of a 0.0091 ceiling (12%), agreement with the
search's pick 0.895 -> 0.895, quick 53-56.

| check | result |
|---|---|
| val, all 1000 tables, paired with c4 + c4b (B-ref) | network top +0.2 [-6.7, +6.5]; advice, noise-corrected -6 [-20, +6] |
| arena alone, paired with gr-bref-47 | 4p 48.5, 23.8% / 55.3, +3.0 ± 4.2; 7p 49.5, 11.2% / 56.2, +0.1 ± 3.3 |

- Killed: the bar was +10 on val. The fit takes the same 12% of the
  search's gain as z22 did from self-play labels, and that 12% is worth
  nothing measurable. Real positions do not change what the policy can
  absorb from offline search labels; offline ExIt is closed whatever the
  labels' source.

## 2026-12-21: Outside review #3, the measurement checks (local)

A fresh reviewer read everything and found no strength idea with evidence
for +15. It flagged three problems in the val judge; checked here.

**One transfer, not two.** `val_rating` fitted the network's top-move
regret and the search's extra over it at their own rates. The extra is
Q(advice) - Q(top) whatever the person played, so its rate measured which
positions the search disagrees in, not what following it is worth. One
rate on the regret against the advice, c4 + c4b, all 1000 tables:

| row | two rates | one rate |
|---|---|---|
| transfer (noise-corrected) | 0.41 / 0.22 (0.52 / 0.26) | 0.37 (0.47) |
| network top | 1636 | 1626 [1619, 1634] |
| advice | 1657 | 1660 |
| **advice, noise-corrected** | 1689 [1677, 1703] | **1694 [1684, 1707]** |

- Real but immaterial: +5 overall, the network's share 10 lower.
  `val_rating` now fits one rate.
- The judge's advice could be the person's own move outside the top 4,
  which the app never searches. Keeping the advice in the top 4: 1695.

**The judge as the ceiling.** The judge picks its advice on 32 worlds
from the top 4 with the person playing on, while the app picks on 256 from
the top 8 with B-ref playing on; val cannot credit an advisor stronger
than its own search, and tr-roll moved both rulers at once. `real_regret
judge --pick-candidates 8 --pick-worlds 256 --rollout-device gpu` now
separates them: the app's own search picks (variants top 4 / top 8 after
32-256 worlds), then a fixed ruler (the c4 ruler: pf5-a-bref piKL-pinch,
the person playing on, 64 fresh worlds) scores the top move, the person's
and every variant's advice. `val_rating --advisor top8@256` reads it.

**Table size (review idea 1).** The top 25 players (by median rating, as
"How strong are the top players really?") pooled by player count:

| count | tables | performance |
|---|---|---|
| 3p | 528 | 1732 [1708, 1755] |
| 4p | 288 | 1707 [1680, 1740] |
| 5p | 110 | 1698 [1647, 1748] |
| 6p | 14 | 1818 [1700, 1965] |
| 7p | 15 | 1748 [1602, 1927] |

- They gain about 25 at 3p over 4p; the arena gives the app 55-80 there,
  val none (3p 1688 against 4p 1700). Not killed, but it moves the
  rating, not the strength: the next test is the user's own 3p games.

**The wide judge (wj-0..3, 3594048, molab).** All 1000 val tables, 75,752
decisions, about 72 min on four slots (GPU rollouts). Every variant is the
app's own search (B-ref, pf5-a-bref piKL-pinch rollouts, B-ref playing
on, z = 1), read by one ruler; one transfer rate (0.44 noise-corrected):

| advisor | network top | advice, noise-corrected | full credit | paired vs top8@256 |
|---|---|---|---|---|
| **top8@256 (the app)** | 1631 | **1705 [1691, 1718]** | 1894 | |
| top8@128 | 1634 | 1706 | 1884 | +1 [-4, +5] |
| top8@64 | 1632 | 1691 | 1863 | -14 [-20, -9] |
| top8@32 | 1631 | 1675 | 1832 | -29 [-37, -22] |
| top4@256 | 1636 | 1711 [1697, 1724] | 1889 | **+7 [+2, +12]** |
| top4@32 | 1635 | 1685 | 1840 | -20 [-27, -11] |

By count, the app: 3p 1688, 4p 1706, 5p 1719, 6p 1696, 7p 1672.

- The old judge under-credited the app by about 11 (1694 -> 1705): past
  the review's +-10 kill line, so the wide judge is the val measure from
  here on.
- Worlds pay up to 128 and stop there.
- Top 4 beats top 8 on real tables at every count (+3 to +10), against
  the arena's +2.2 +- 1.8 for top 8 (tk8). With seven alternatives, noise
  clears z = 1 more often; wg reruns the same worlds with the pick also
  gated at z 1.5 and 2 to tell breadth from the gate.
- Still under every bar: the shrunk best player is 1759.

## 2026-12-21: Outside review #4, and the val protocol fixed before wv (local)

Two fresh reviewers, one on Opus 5.5 and one on GPT-6.3 Astra, read the
project with a neutral brief. Each finding below was checked against this
file and git log.

**Found and fixed.**
- **The val pick differed from the app's** (Astra). The val pick took the
  largest z; the app, CLI and arena take the largest mean, then gate it.
  Fixed in e2ea22a: c4 + c4b moves 1694 -> 1695. wj and wg used the old rule.
- **Phantom cards** (Astra, new). Spectator logs hide face-down cards
  (wonder stages, discards, each hand's last card). The replay fills them
  lowest id first, so the judge can advise a card the person never held.
  Astra's synthetic control (40 games, B-ref in every seat, hands hidden
  and rebuilt) found 3.2 points of regret per seat that does not exist,
  and val_rating read 1526 for a 1500 policy. On all 1000 val games the
  log proves 56% of a hand's cards (a card counts as proven when someone
  later builds it face up from that hand). In a two-game smoke run the
  network's top move used a proven card only 67% of the time, the person's
  move 84%.
- **The ruler shares the advisor's persona** (Opus, new). The rulers'
  fresh worlds remove noise bias, not model bias. A model error the
  advisor exploits gets graded by the same model.

**The judge now** (aca5eec):
- It rules all of the pick's top 8 and the person's move.
- It keeps the pick's means and covariance after 64, 128 and 256 worlds,
  so any rule `K@W[zG]` can be scored offline. These match the judge's own
  picks exactly.
- It marks each move's card as proven or not.
- `--ruler-rollouts` adds a held-out ruler: half B, pf5-b-brefb with a
  pinch of brefb-forks, which shares no weights with the advisor's pf5-a-bref
  and B-ref.
- val_rating gains `--ruler held` and `--proven`. With `--proven`, the
  advisor builds only proven cards (any wonder stage or discard counts as
  open), and the network's top move is its first open move.

wv-0..7 run it on all 1000 val tables: 8 parts of 125 games, queued 19:30 CET.

**Protocol, written before any wv result:**
- **The goal's val number** is the shipped advisor (top8@256) read with
  the held ruler and `--proven`, using one noise-corrected transfer rate.
  `--proven` under-credits a little: the real face-down cards were ones
  nobody built. The same advisor without `--proven` is the upper bound.
  Both are reported, with the main ruler beside them.
- **The ruler kill.** If the held ruler reads the app more than 15 below
  the main ruler (both proven), the earlier val choices between rollout
  settings (c1-c3, tr-roll) are suspect and get redone with the held ruler.
- **The phantom kill.** If `--proven` reads more than 15 below the
  unrestricted reading (both held), the replay's guesses inflated every
  earlier val number. Then the next fix is sampling the hidden cards
  (Astra's #3), before any new val claim.
- **The pick rule.** Rules K in {2, 3, 4, 6, 8}, W in {64, 128, 256} and
  z in {0.5, 1, 1.5, 2, 3} are chosen on odd-numbered games and reported
  on even-numbered games. Each uses the held ruler and `--proven`, with
  the transfer rate frozen at top8@256's fit on the odd games. Change
  SEARCH_SETTINGS only if the even-half paired gain over top8@256 is at
  least 5 and its 95% interval excludes 0. Otherwise keep top 8 and stop
  tuning the pick (Opus's kill).

**Not done yet, ranked:**
1. Search the equal-cost payment splits (Astra, new).
   `canonical_payments` pays the neighbour with more points, while
   docs/strategy.md says to pay the trailing one. About 1.7 tied payments
   per seat-game.
2. A 512x3 network trained from scratch at full length (Opus, a variant).
   x3/y4 were 512-wide PPO from a distilled start over short runs, so
   this was never tested.
3. Opponents' rollout draws shared across candidates (Astra, new). Low
   prior after the world-count plateau.
4. A residual model of the search's error over whole searched games
   (Astra, a variant of z26-z30 and rx: the target differs).

## 2026-12-21: The phantom kill fires on half the val tables (wv-0..3, local)

wv-0..3 judged val games 0-499 under the protocol above. A preliminary
read, before wv-4..7, is enough to apply the two kills. Advisor top8@256,
one noise-corrected transfer rate:

| ruler | cards | rating [95%] |
|---|---|---|
| main | all | 1701 [1686, 1722] |
| held | all | 1698 [1686, 1723] |
| main | proven | 1658 [1643, 1673] |
| held | proven | 1657 [1642, 1676] |

The network's top move reads 1631-1635 with all cards and about 1600
proven. People as they played read 1534.

- **Ruler kill: not triggered.** The held ruler reads 1 below the main
  one. The earlier val choices between rollout settings stand.
- **Phantom kill: triggered.** `--proven` reads 41 below the unrestricted
  number. The replay's lowest-id guesses of face-down cards inflate every
  earlier val number, so no new val claim until the hidden cards are
  sampled. `--proven` itself under-credits, so the truth lies between.

**Sampling the hidden cards** (8429818). `track(..., fill_seed=S)`
fills each face-down bin with a seeded uniform draw of the cards it may
hold, one stream per age, in place of lowest ids first. `real_regret
--fill-seed S` passes it per game. In one game the seeded fill changed
the move list in 77 of 92 decisions.

**A synthetic control to test it** (7ecaecc, `trainer synthetic-val`).
People nets (pf5-b-brefb) play games at the val mix of player counts.
Each seat sees its own hand; the log hides what BGA hides. The judge
then reads the same games three ways: with the true states, with the
lowest-id replay, and with the seeded replay. If seeded matches true and
lowest does not, wf reruns all 1000 val games with `--fill-seed`. If
seeded is still off, the next step weights the sampled fills by the
people model's likelihood.

**Result (sv-*-0 and sv-*-1, 219 games judged by all three, local
val_rating).** The phantom cards inflate the advice's regret but not the
rating. Advice regret per seat-game (the app's pick, 8@256, main ruler),
paired with the true table:

| reading | all cards | proven only |
|---|---|---|
| true table | 16.2 (games 1-108), 17.2 (126-236) | 11.7, 12.5 |
| lowest-id fill | +1.84 ± 0.70, +2.30 ± 0.67 | +0.21 ± 0.55, +0.32 ± 0.53 |
| seeded fill | +2.42 ± 0.68, +1.89 ± 0.69 | +0.22 ± 0.51, -0.14 ± 0.52 |

val_rating on the same games (`--advisor top8@256`, noise-corrected
transfer, every seat rated 1500; the games were rebuilt on the CPU from
their seeds, every judged human move matching, because hub_sync did not
mirror `*.json.gz`):

| reading | main ruler | held ruler | proven, main |
|---|---|---|---|
| true table | 1710 [1684, 1742] | 1690 [1666, 1725] | 1663 [1639, 1692] |
| lowest-id fill | 1707 [1673, 1745] | 1706 [1669, 1739] | 1648 [1618, 1674] |
| seeded fill | 1707 [1667, 1734] | 1726 [1686, 1757] | 1648 [1619, 1672] |

- The fitted transfer absorbs the over-credit: it falls from 0.52 to 0.46
  per point of regret, so the rating moves -3 (main) to +16 (held), inside
  the noise. `--proven` under-reads by 47-62, as it did on val (-41).
- **The phantom kill was a false alarm.** The rule was written on regret;
  the quantity that matters is the rating, and there the lowest-id fill
  is unbiased within noise. The val number stands: 1698-1701 with all
  cards (wv-0..3). No seeded rerun (wf) and no likelihood-weighted fills.
  wv-4..7 finish the 1000 games with the lowest-id fill.
- Seeded fills are no better than lowest-id ones on either measure.

## 2026-12-21: Does plan67's edge survive the app's search? (sp67, molab)

Codex review: train against the opponents we want to beat? bref3-plan67
led its control by +1.1 ± 1.3 greedy; nothing checked it under search.
Both networks search as the app does (top 8 x 256, z = 1, 320 tables,
random sides, same deals), rollouts mix:pf5-b-brefb@1^0.05:brefb-forks
(half B), against the held-out half-A planning field
(pikl@0.03:pf2-a-e120@1^0.05:big-ppo-shaping-2):

| players | bref1-ppo-a (control) | plan67 | plan67 - control |
|---|---|---|---|
| 3 | 76.1, 62.5% / 58.9, 1791 | 77.2, 64.4% / 59.3, 1802 | +1.1 ± 4.4, pts +0.4 ± 0.9 |
| 4 | 69.0, 45.6% / 58.1, 1729 | 66.9, 43.8% / 58.6, 1712 | -2.1 ± 4.3, pts +0.5 ± 1.0 |

- Nothing survives: -0.5 ± 3.1 strength over both counts. With p1, bref2,
  p2/p3 and bref3, training against people or planners is closed. The
  clean rebuild keeps tuned opponents.

## 2026-12-22: The app on all 1000 val tables (wv-0..7, local)

wv-0..7 plus top-ups wv-4b..6b (the 55-minute cap stopped three parts
early) judged every val game under the protocol above: 1000 tables,
4169 seats. The shipped advisor, top8@256, one noise-corrected transfer:

| ruler | cards | rating [95%] | 3p | 4p | 5p | 6p | 7p |
|---|---|---|---|---|---|---|---|
| main | all | 1702 [1690, 1717] | 1686 | 1703 | 1716 | 1702 | 1666 |
| held | all | 1696 [1685, 1710] | 1681 | 1698 | 1711 | 1684 | 1661 |
| main | proven | 1659 [1646, 1671] | 1649 | 1662 | 1676 | 1647 | 1609 |
| held | proven | 1654 [1645, 1667] | 1643 | 1657 | 1673 | 1634 | 1613 |

People as they played read 1532; the network's top move 1630 with all
cards, 1598 proven. Transfer 0.42-0.43 per point of regret (all cards).

- **The goal's val number is 1696 [1685, 1710]** (held ruler, all cards).
  The protocol named `--proven` the goal's number, written before the
  synthetic control showed that it under-reads by about 50 while all
  cards is unbiased; proven stays as a floor. Against the bar, the shrunk
  best player at 1759, the whole interval sits about 50-75 below.
- **Ruler kill: not triggered.** Held reads 5 below main (proven).
- **7 players is the weak count** (1661-1666), 5 the strongest.

**The pick rule** (pre-registered: chosen on odd games, reported on even
ones, held ruler, proven, transfer frozen at top8@256's odd fit; the 75
rules K x W x z rescored offline from the judge's pick statistics):

| reading | chosen on odd | even-game gain over top8@256 [95%] |
|---|---|---|
| held, proven (the protocol) | top8@256 z 1.5 | +1.5 [-1.1, +3.4] |
| held, all cards | top6@256 z 1 | -0.5 [-2.3, +1.3] |
| main, all cards | top8@256 z 1 itself | - |

Every 64- and 128-world rule ranks below its 256-world twin. top4@256
z 1 reads -2.1 to -2.6 on the even games (the wide judge's +7 on its own
picks does not hold), z 0.5 -0.5 to -4.2, z 2 -3.0 to -3.3.

- **Kill applied: SEARCH_SETTINGS stay top 8 x 256, z = 1.** No rule
  clears +5, and the chosen ones sit inside +-3. Tuning the pick is done.

## 2026-12-22: Outside review #5, and what the search predicts (bz, sm, molab)

Codex (gpt-6.3-astra) read the record after the val result: stop buying
standalone policy strength (its slope into the search is 0.1-0.15) and
change what the search predicts. Its three bets, none run before:

1. **Which card people bury.** People nets see only that someone staged
   or discarded, never the card (BGA hides it), so the rollouts bury
   whatever the people net guesses. `--rollout-bury NET` keeps each
   persona's odds of discarding, staging and building and draws the
   buried card from NET's softmax within that kind (b11ca81).
2. **Soft margins inside each world.** The search is overconfident (slope
   0.66 in age I, about 0.8 later). A map after averaging cannot change
   the move; scoring each world by pairwise wins smoothed with normal
   margin noise can. `--soft-margin S` uses SD S x sqrt(turns left).
   S = 2.3 is read off the calibration, not tuned: a slope a means extra
   noise of about sqrt(1/a^2 - 1) x the rollouts' margin SD, about 10
   points with 18 turns left in age I and 4 with 3 left in age III, both
   about 2.3 x sqrt(turns).
3. Action-dependent search errors, a regression of real points on regret
   by age and move class. Not yet: observational, lowest confidence.

**Screens, written before any result:** the sp67 control (bref1-ppo-a,
top 8 x 256, z = 1, half-B rollouts pf5-b-brefb@1^0.05:brefb-forks,
against the held-out half-A planning field, 320 tables at 3p and at 4p,
same deals) against bz (`--rollout-bury brefb-forks`, held out from the
field) and sm (`--soft-margin 2.3`). Kill a treatment below +2 strength
pooled over 3p and 4p. A survivor is confirmed at 640+ tables per count
and then on the val tables (held ruler) before the app changes.

**Results** (paired with sp67-ctl on the same 320 deals per count):

| run | 3p | paired | 4p | paired | pooled strength |
|---|---|---|---|---|---|
| sp67-ctl | 76.1, 62.5% / 58.9 | | 69.0, 45.6% / 58.1, 1729 | | |
| bz | 76.6, 63.7% / 58.5 | +0.5 ± 4.3, points -0.4 ± 0.9 | 67.3, 44.1% / 57.8, 1716 | -1.7 ± 4.1, points -0.3 ± 0.9 | -0.6 |
| sm | 76.7, 65.0% / 59.5 | +0.6 ± 4.1, points +0.6 ± 0.8 | 68.5, 45.9% / 58.9, 1725 | -0.5 ± 4.1, points +0.8 ± 0.9 | 0.0 |

- Both are killed: the bar was +2 pooled. The pooled interval is about
  ±3, so a gain of 2 is not excluded, only not seen.
- sm's average points rose at both counts, but points were not the test
  and its strength did not follow.

## 2026-12-22: Does the search mis-value some kinds of move? (train-B, local)

Outside review #5's third idea, read off tr-roll-base (B-ref, 4 x 64,
the app's rollout field, 645 train-B tables, 2661 seats). Per decision the
search's best move is picked on half the worlds and the regret of the
person's move is measured on the other half; per seat the regret is summed
by the class of the search's best move (kind x age) and centred on the
table. OLS of the seat's real points relative to the table on those sums
and relative Elo; bootstrap over tables. Real points lost per point of
regret:

| search's best | age I | age II | age III |
|---|---|---|---|
| build | 0.12 ± 0.03 | 0.38 ± 0.04 | 0.62 ± 0.04 |
| wonder stage | -0.03 ± 0.09 | 0.39 ± 0.06 | 0.43 ± 0.08 |
| discard | 0.15 ± 0.12 | 0.44 ± 0.16 | 1.24 ± 0.29 |

- Age, not kind, sets the transfer: 0.1 in age I to 0.6 in age III
  (pooled 0.30). In age I the search's preference for a wonder stage over
  the person's move is worth nothing on real tables; in age III a little
  less than a build's.

**Replication, written before it:** the same analysis on the val tables
(wv-0..7 and top-ups, the held-out split). Idea 3 goes on only if
wonder-best transfers less than build-best, pooled over the three ages
(weighted by inverse variance), by more than 0.1 with a 95% interval
excluding zero. Then the search would shrink a wonder stage's edge by the
ratio, screened in the arena like bz and sm. Otherwise idea 3 is closed.

**Val (1000 tables, 4151 seats, the wide judge's main ruler):**

| search's best | age I | age II | age III |
|---|---|---|---|
| build | 0.11 ± 0.02 | 0.39 ± 0.03 | 0.55 ± 0.03 |
| wonder stage | 0.10 ± 0.06 | 0.33 ± 0.04 | 0.35 ± 0.05 |
| discard | 0.04 ± 0.07 | 0.29 ± 0.12 | 0.96 ± 0.24 |

- Build minus wonder, pooled: +0.08 [+0.02, +0.15], under the 0.1 bar.
  Idea 3 is closed. Age I's zero for wonder stages did not replicate
  (0.10 here); only age III's gap held on both splits (0.20, 0.20), and
  age III's wonder regret is about 1 point per seat-game, so a
  correction there is worth little.
- The age gradient replicates (0.1, 0.4, 0.55): the search's age-I
  preferences barely move real points. That is the overconfidence sm
  targets.

## 2026-12-22: Outside review #6: is the val rating's estimator right? (direct, sv-true, molab)

Codex (gpt-6.3-astra), fresh and neutral, read the whole record. Its main
point is about measurement: `val_rating` has never been checked where the
true answer is known. The phantom control compared three readings of the
same estimator, not the estimator against the truth. Checked against the
record, and it holds:

- On the synthetic tables (every seat pf5-b-brefb at T = 1, rated 1500)
  the estimator puts the app at 1690-1710 with the true hands seen, i.e.
  about 75% of opponents beaten.
- Played directly against the same network at T = 0.92
  (dx-plain-honest-r) the app beats 92.6% at 4p and 90.1% at 7p, over
  400 Elo. At 7p it scores 61.4 points to the field's 47.3.

**Direct test, written before it runs.** direct-34 and direct-567: the
app exactly as sv-* judged it (B-ref, top 8 x 256, z = 1, the same
rollouts) against pf5-b-brefb at T = 1, 320 tables at each of 3-7p. The
counts are pooled at the val mix, weighted by pairs as `val_rating` does,
opponents rated 1500. sv-true-2 and sv-true-3 add up to 250 synthetic
games to tighten the estimator's side (main and held rulers, all cards).

- If the two differ by more than 30 Elo with a 95% interval of the
  difference excluding zero, the estimator is biased and **no absolute
  rating is claimed from it** (1696 included) until a corrected one
  reproduces the direct number.
- Any correction is fixed on synthetic games first, and only then read
  on val, once.
- This says nothing yet about real people. The people networks play worse
  than people do, so the direct number is not the app's BGA rating.

Its three experiments: (1) a learned trust in each candidate, a variant
of the closed pick tuning, and it is judged with this estimator, so it
waits; (2) sampling the hidden cards per world, bounded by Ceilings I
(about +4 strength even with the real hands seen), so low; (3) searching
whole plans for an age in place of single moves, new, 400-700 lines,
next if the estimator settles. It sees no convincing path to 1759 by tuning.

**Why it may read low (local, written before the direct result).** A
seat's regret is G - A. A is what the seat did (the value of its move
minus its policy's average move), G what the position allowed (the
advice's value minus that average). Only A can move the seat's points;
G only says how much there was to win. The transfer regresses points on
the sum, so G's spread, as large as A's, pulls it down. sv-true-0/1, 220
games, 918 seats, noise-corrected, the seats' own move odds recovered by
replaying each game from its seed (all 16625 decisions match):

| | main ruler | held ruler |
|---|---|---|
| slope of real points on regret (`val_rating` today) | 0.52 [0.46, 0.59] | 0.48 [0.42, 0.55] |
| slope on A | 0.84 [0.74, 0.94] | 0.81 [0.70, 0.91] |
| advice, today's transfer | 1710 [1684, 1737] | 1691 [1666, 1719] |
| advice at the slope on A | 1837 [1801, 1870] | 1821 [1786, 1858] |
| advice at full credit | 1898 [1869, 1925] | 1888 [1861, 1911] |

- A first try with B-ref's odds as the baseline showed nothing (slope on
  A 0.56). The baseline has to be the policy the seats actually play.
- **Prediction:** the direct test reads near the A-slope row or above it,
  and well above today's row.
- On val the policy is a person's, known only through a people network,
  and strong people both play better moves and differ in other ways, so
  this correction does not carry over by itself. Val is not read with it
  until the direct test has been, and its rule is written.

**Direct test, 3-5p in (6-7p still playing).** The app against
pf5-b-brefb at T = 1, 320 tables per count, that field rated 1500:

| players | strength | win / points | field's points | rating |
|---|---|---|---|---|
| 3 | 96.4 | 93.4% / 62.6 | 46.3 | 2071 [2006, 2160] |
| 4 | 93.0 | 83.1% / 61.6 | 46.1 | 1949 [1905, 2004] |
| 5 | 93.3 | 80.0% / 62.5 | 46.8 | 1957 [1916, 2006] |
| pooled at the val mix | 93.4 | | | 1959 [1928, 1996] |

`val_rating` reads 1691-1710 on that field and the slope on A 1821-1837:
both low, and even full credit (1888-1898) is.

**The same check on a field as strong as people (sp-true, molab, written
before it runs).** That field is weak (about 1290 on the arena's scale),
and the bias may depend on how strong the seats are. The planning field
(`pikl@0.03`, about 1590) is the one that matches real tables, and its
direct answer is already known: tk8-34 and tk8-567 played the shipped app
against it. With that field rated 1500 and the counts at the val mix:
3p 1722, 4p 1637, 5p 1619, 6p 1589, 7p 1585, pooled **1629 [1613, 1646]**.

`synthetic-val --people pikl@...` now seats that planner in every seat
(the arena's own code and defaults, 4 x 64), and keeps each move's odds.
sp-true-0..2: up to 300 games with the true hands, judged as sv-true.

- **If `val_rating` (held ruler, all cards) reads within 30 Elo of 1629,
  or the difference's 95% interval covers zero,** it holds where the
  seats play like people, and 1696 stands with a note about weak fields.
- **If it reads low or high by more,** 1696 is withdrawn, and a corrected
  estimator has to reproduce both fields' direct numbers before it is
  read once on val. The slope-on-A row is reported here for both fields.

**Direct test, result.** 6p 92.7, 75.9% / 63.0 to 47.1, 1940 [1901, 1987];
7p 91.2, 69.7% / 62.1 to 46.7, 1906 [1869, 1947]. Pooled over 3-7p at the
val mix: 93.1, **1952 [1926, 1982]**. Against it, the estimators on
sv-true-0..2 (298 games, 1249 seats), minus direct play:

| credit per point of regret | held ruler | main ruler |
|---|---|---|
| today's transfer (0.46, 0.50) | 1687, **-265 [-302, -229]** | 1709, -244 [-284, -207] |
| slope on A (0.81, 0.83) | 1828, -125 [-168, -84] | 1843, -110 [-153, -69] |
| full credit | 1894, -59 [-95, -18] | 1907, -46 [-82, -4] |

- **The rule fires: the estimator is biased on this field, and no absolute
  rating is claimed from it for now, 1696 included.** sp-true decides
  whether it also fails where the seats play like people.
- The slope on A halves the miss but does not close it. Even full credit
  is short, as it must be: the other seats' points are held as they were,
  while in direct play the app also takes points from them.

(sp-true runs at about 75 games in its 55 minutes, not 100. sp-true-3,
games 301-375, fills the planned 300; added before any sp-true result was
read. The rule is applied once, to all four.)

**Planning field, result (sp-true-0..3, 391 games, 1621 seats).** Direct
play 1629 [1612, 1647]; the estimators, minus direct play:

| credit per point of regret | held ruler | main ruler |
|---|---|---|
| today's transfer (0.45, 0.43) | 1535, **-94 [-118, -76]** | 1537, -92 [-118, -72] |
| slope on A (0.84, 0.84) | 1561, -69 [-94, -40] | 1575, -54 [-85, -28] |
| full credit | 1574, -56 [-75, -36] | 1586, -43 [-64, -23] |

- **The rule fires: the val rating is withdrawn (1696, and every earlier
  `val_rating` number).** It reads low on both fields with known answers:
  the app's true lead is 129 where it says 35, and 452 where it says 187.
- What this does not say: how much too low 1696 is. The two fields miss by
  different amounts, and real people are neither. Independent of the
  method stand the user's own 48 games, 1696 [1620, 1778], and the
  planning arena (1729 at 4p, 1668 at 7p), whose 1590 anchor is rough.
- Comparisons made with it (pick rules, rollout settings) ranked variants
  by the same regret at one transfer. A variant's sign survives a wrong
  transfer; the size of its gain does not. The +5 bar for the pick rule
  was read at a credit about half of the right one.
- Full credit misses by the same amount on both fields (-56 and -59 held,
  -43 and -46 main), and the slope on A is the same (0.81-0.84). That is a
  lead for a corrected estimator, found after the fact: it needs the part
  the app takes from the other seats' points.
- Two of 29409 decisions had no scored move with planner odds; they count
  as A = 0. The run overshot the planned 300 games because sp-true-3 ran
  its full 100. Nothing was read before all four were in.

**x512 at 22k iterations** (512 x 3, brefb-ppo's recipe): quick arena
50.5, 50.6, 53.5, 52.0 at 16-22k, mean 51.7 against 50.2 at 8-14k, +1.5.
The bar set at 14k for going on was about +2, so it stops here.

**Does x512 help the app? (x5, written before it runs)** Its best.pt
(53.5) greedy (gr-x512-47) and under the app's search (nw-x512-47), 4p and
7p, 320 tables on the planning field, the same deals as gr-ppo-47 and
nw-ppo-47 (bref1-ppo-a, the same stage of the same recipe at 145k
parameters) and tk8. It is worth a forks stage only if the search on it
beats nw-ppo-47 by +2 strength pooled over the two counts.

## 2026-12-22: Correcting the val rating's estimator (d01, s01, molab + local)

The user's own games are no longer used as evidence for the rating (their
wish), so the look schedule for them is dropped, and the val tables need
an estimator that is right.

**A third field, chosen before any corrected estimator exists:** the
planning field at lambda 0.1 (`pikl@0.1`, otherwise as at 0.03), weaker
than the one at 0.03 and stronger than the plain people network. d01-34 and
d01-567 play the app against it (320 tables per count); s01-0..3 judge
its own games with the **lowest-id** rebuild, exactly as val was judged.

- The corrected estimator is built on the two fields already read
  (sv-true, sv-lowest, sp-true). It is then frozen, committed, and run
  once on this one.
- It passes if it reads within 30 Elo of direct play and the difference's
  95% interval covers zero. Only then is it run on val, once, and that
  number reported whatever it is. If it fails, val has no rating.

**Where the old estimator lost it.** The field's own points in its own
games, against what direct play gives the app and the other seats:

| field | app's gain, 3 / 4 / 5p | regret (what the search promises) | each opponent loses, 3 / 4 / 5p |
|---|---|---|---|
| people network | 13.6 / 13.9 / 14.5 | 17.6 / 16.9 / 17.1 | 2.7 / 1.6 / 1.2 |
| planning field | 3.8 / 3.5 / 4.6 | 3.3 / 3.7 / 3.7 | 3.1 / 1.8 / 0.8 |

- Nearly all of the promised gain is real; the old transfer credited 0.45.
- The app also costs its table about 5 points in all (4.5 and 4.7), the
  same on both fields, so it is the app's doing and not the field's. The
  two neighbours lose only 0.4-0.6 more than the seats further away.

**The corrected estimator, frozen here** (`corrected_rating.py`): credit =
the slope of real points on a seat's act (its move minus a people
network's average move) times the mean regret; the seat keeps its luck but
not its own choices; the table loses 5 points. Minus direct play:

| known field | old | corrected |
|---|---|---|
| people network, true hands, its own odds | -265 | -57 [-109, -10] |
| people network, hidden cards, the other people net's odds (as on val) | | -59 [-122, +14] |
| planning field, true hands, its own odds | -94 | -28 [-57, +1] |

- Mean margins are within 0.5 points of direct play on both (15.3 for
  15.7, 4.6 for 5.1), their spread within 0.5 (11.4 for 10.9, 12.5 for
  12.1). Both errors read low, so it is if anything conservative.
- These are the fields it was built on. d01 against s01 is the test, by
  the rule above, with pf5-a-bref's odds as val would use. sp-lowest
  checks the planning field the same way: a policy that does not plan as
  the baseline for seats that do.

**The held-out field: passed** (`pikl@0.1`, estimator e764430 unchanged,
one run). Direct play, 320 tables per count, that field rated 1500:

| players | strength | win / points | field's points |
|---|---|---|---|
| 3 | 80.2 | 69.1% / 59.5 | 51.8 |
| 4 | 76.0 | 53.4% / 59.4 | 51.7 |
| 5 | 75.0 | 44.4% / 60.6 | 53.3 |
| 6 | 70.2 | 34.1% / 60.2 | 54.2 |
| 7 | 67.7 | 29.4% / 59.3 | 53.8 |

- Direct 1690 [1673, 1707]; `corrected_rating` on s01-0..3 (380 games,
  1575 seats, hidden cards, pf5-a-bref's odds) **1691 [1674, 1709];
  difference +2 [-23, +29]**. The bar was 30 with zero inside.
- So the estimator is read once on val, next, and that number stands
  whatever it is.

**Val, read once: the app 1867 [1849, 1886]** (1000 tables, 4151 seats;
3p 1915, 4p 1883, 5p 1871, 6p 1817, 7p 1791; people as they played 1532).
Regret 14.5 points per seat-game, slope 0.71 [0.67, 0.75], gain 10.2.

**Attacks on it, after the fact** (60 bootstrap draws):

| variant | val | pikl@0.1 (direct 1690) | people net (direct 1952) |
|---|---|---|---|
| as frozen | 1867 [1851, 1881] | 1691 | 1893 |
| relative Elo held fixed when fitting the slope | 1843 [1828, 1856] | - | - |
| a slope per age | 1867 (0.62, 0.73, 0.77) | 1688 | 1895 |
| no table loss | 1823 [1808, 1837] | 1652 | 1850 |
| relative Elo held fixed and no table loss | 1796 [1781, 1809] | - | - |

- Holding Elo fixed matters: 100 points of rating are worth 1.4 real
  points beyond the act, so strong people do win in ways the act misses,
  and the frozen slope takes some of that as credit.
- The three known fields could not show this: each had one kind of player
  and one rating. Real tables mix them. **Until a mixed field is passed,
  1867 is a reading, not a claim.**
- It disagrees with the planning arena, which put the app near 1729 (4p)
  by rating that field 1590. On this reading that field would be about
  1738, well above the average BGA player: its seats lose 3.6 points per
  game to the search where people lose 14.5, and score 54.4 at 4p where
  real tables score about 51. The 1590 was anchored on the app and on the
  user's own games, so it never was independent.

**A mixed field (dm, mx, molab), written before it runs.** Each seat is
one of the three known players, a third each: the planner at 0.03, at 0.1,
or the plain people network. Their ratings are set from the app's direct
lead over each (452, 190, 129): 1500, 1762 and 1823, an app at 1952. dm-34
and dm-567 play the app against that mix (320 tables per count); mx-0..3
judge the mix's own games with hidden cards. Both readings are run once,
as they stand in this commit: `rate` and `rate --hold-elo` (the slope with
relative rating held fixed; val 1867 [1849, 1886] and 1843 [1823, 1860]).

- A reading passes within 30 Elo of direct play on the mix with zero in
  the difference's 95% interval, as before.
- The claimed val number is the plain reading's if it passes; if only
  `--hold-elo` passes, that one's; if both pass, the lower one. If neither
  passes, val has no claimed rating, whatever it reads.

(mx-1 stopped at its second game: the tracker could not place a card that
Halikarnassos built from the discard pile, on its second such build. The
simulator now leaves such games out and counts them. mx-1b
reruns that part; nothing of the mixed field has been read. The hidden-card
check on the planning field, sp-lowest-0..2, 300 games: 1641 [1624, 1666]
against 1627 direct on the same tie rule, +15 [-12, +46], a pass.)

**The mixed field: the plain reading passes, `--hold-elo` fails** (one run
each, estimator e82fd46). Direct play, the app against seats drawn a third
each from 1823, 1762 and 1500, 320 tables per count:

| players | strength | win / points | the others' points |
|---|---|---|---|
| 3 | 85.3 | 74.4% / 60.0 | 50.0 |
| 4 | 81.4 | 58.4% / 59.9 | 49.7 |
| 5 | 78.4 | 52.8% / 60.7 | 51.0 |
| 6 | 76.6 | 41.2% / 61.6 | 52.4 |
| 7 | 76.2 | 33.8% / 61.0 | 51.9 |

| reading (360 tables, 1496 seats, one game left out) | ruler | direct | difference |
|---|---|---|---|
| plain | 1967 [1945, 1988] | 1968 [1950, 1988] | **-1 [-30, +28], pass** |
| relative Elo held fixed | 1920 [1893, 1945] | 1968 | -48 [-86, -18], fail |

- Holding Elo fixed over-corrects: rating stands in for part of the act
  that the hidden cards blur. Its slope fell from 0.82 to 0.66 here and
  only from 0.71 to 0.65 on val, so val has less of the problem than a
  field the plain reading passes.
- By the rule, **the app's val rating is the plain reading: 1867 [1849,
  1886]**; 3p 1915 [1876, 1955], 4p 1883, 5p 1871, 6p 1817, 7p 1791
  [1754, 1830].

**Every check of the frozen estimator against direct play:** built on
the people network (-59, hidden cards) and the planner at 0.03; then,
unseen, +2 [-23, +29] at 0.1 and -1 [-30, +28] on the mix; and +15 [-12,
+46] on the planner with hidden cards.

**Against the bars** ("How strong are the top players really?"):

- The best player, shrunk, 1759 ± 36: cleared by the whole interval, by
  about 108. The top 25 pooled, 1721: cleared.
- The best player's raw performance, 1842 [1783, 1913]: the app's lower
  end is just above the point and inside its interval. The best peak
  rating seen, 1882: inside the app's interval, not cleared.
- The interval holds the sampling of the 1000 tables, not the estimator's
  own error, which the checks above only bound to about 30.
- Still open: every check had networks in the seats. Real people could
  differ from all of them in a way none shows.

## 2026-12-22: Outside review #7: the claim is worded too strongly (st, sg, molab + local)

Codex (gpt-6.3-astra), fresh, tried to break the 1867. It signs the number
as a model-based estimate, not "stronger than the best player": every
check had seats from one family of networks and rollouts, and 1759 is not
the strongest player's strength with its uncertainty. Both are fair, and
**"above the best player" is withdrawn as a claim** until the test below.
It found the code right apart from the unused `--hold-elo`'s noise term.

**Its cheap checks:**

- *The baseline includes the played move.* Taken from the network's own
  top 8 only (3.6% of played moves lie outside): 1863 for 1867 on val,
  1964 for 1967 on the mix. Not it.
- *The replaced seat should not follow the person's rating.* It still
  does: +1.85 ± 0.26 points per 100 rating, of the person's own +3.05
  ± 0.34. On the mix, where the reading is right on average, +1.68 of
  +3.53. So the app is over-credited in strong seats and under-credited in
  weak ones, about as much where the truth is known as on val.
- *The strongest player.* Flat priors on the top 25's mean and true
  spread, then the largest of the 25: **1777 [1721, 1844]**. The app
  minus that: +90 [+20, +149] with the tables' error only, +89 [-15,
  +190] if the estimator has an error of sd 40. Players with under 15
  tables are not in it.

**Seats with plans of their own (st, sg), written before they run.** Its
main threat: people follow strategies the rollouts do not understand, so
one commitment is charged as many regrets. Four players from the old
lineage (pf2-b-e120 with big-ppo-shaping-2, not related to the app's
networks or rollouts), planning at lambda 0.1, each with a lasting taste
of +5 logits for green, red, blue or yellow cards (`+green=5`, new).
Locally they score about 53 and build 3.2 green cards for 2.3. The judge,
its rollouts and the odds know nothing of the tastes. All rated 1500.
st-34, st-5, st-67: the app against the four, 640 tables per count.
sg-0..7: up to 800 of their own games, hidden cards. The estimator is as
it was.

- **Pass:** within 30 Elo of direct play and zero in the difference's 95%
  interval. **Strong pass,** the reviewer's bar: the whole interval within
  30.
- Fail high: the val number is withdrawn as biased for people with plans.
- What it cannot show: seats that turn on the leader (adaptive denial).

(x512 under the app's search, nw-x512-47 and -47b, stopped twice at our
own 14 GB cap per run, not for lack of GPU memory. The cap is now 22% of
the card, about 21 GB; nw-x512-47c reruns it after the sg runs. Greedy,
gr-x512-47 against gr-ppo-47: 4p 43.4, 17.5% / 53.5, +1.0 ± 4.7; 7p 46.1,
9.7% / 54.8, -1.2 ± 3.9: level.)

**Seats with plans of their own, result: fail, low** (one run, estimator
unchanged since e82fd46; 697 games, 2895 seats, none left out):

| players | strength | win / points | the others' points |
|---|---|---|---|
| 3 | 88.6 | 81.4% / 60.2 | 50.6 |
| 4 | 81.9 | 65.3% / 59.9 | 50.1 |
| 5 | 84.5 | 61.3% / 62.5 | 51.5 |
| 6 | 78.8 | 50.6% / 62.1 | 52.6 |
| 7 | 79.3 | 42.2% / 61.3 | 52.4 |

Direct 1766 [1753, 1781], ruler 1734 [1716, 1753], **difference -33
[-55, -10]**: outside 30, zero excluded.

- The threat was that the ruler charges people for plans it does not
  understand and so reads high. With these players it reads low. The rule
  withdraws the val number for a high miss only, so 1867 stays, but **the
  estimator is not accurate to 30 Elo**, and the claim now carries its error.
- Six checks against direct play: -59 and -28 (built on), +2, +15, -1,
  -33: rms 31, never clearly high. With that error the app is **1867
  [1804, 1930]**, in place of [1849, 1886], which held the tables' luck only.

| the app over | gap [95%] | chance it is ahead |
|---|---|---|
| the top 25's average (1720) | +147 [+81, +214] | 100% |
| the best player, shrunk (1759 ± 36) | +108 [+35, +180] | 99.8% |
| the strongest of the top 25, all uncertainty (1777 [1721, 1844]) | +89 [-2, +175] | 97% |
| the best raw performance (1842 [1783, 1913]) | +25 [-65, +115] | 71% |

- **The claim, as worded from here:** "We estimate the app at 1867 BGA
  Elo [1804, 1930], probably stronger than the best BGA player (about
  97%). The estimate comes from finished tables and is checked against
  simulated players only, not against people."
- Unchecked: seats that turn on the leader, and people as such.

**x512 under the app's search (nw-x512-47c), closed.** 320 tables on the
planning field, paired with nw-ppo-47 (the same recipe at 145k parameters):

| players | x512 | bref1-ppo-a | paired | paired with tk8 (the app) |
|---|---|---|---|---|
| 4 | 67.0, 42.5% / 57.5 | 68.9, 45.3% / 57.8 | -1.9 ± 4.1, points -0.3 ± 0.9 | -1.7 ± 4.4 |
| 7 | 62.0, 22.2% / 59.2 | 59.8, 22.2% / 58.7 | +2.2 ± 3.8, points +0.5 ± 0.9 | +0.1 ± 3.7 |

About +0.2 pooled, under the +2 bar: 15 times the parameters and 2.5
times the time per iteration buy nothing. No forks stage.

## 2026-12-22: Would searching whole plans help? (local diagnostic)

Outside review #6's large idea: search action and plan together, the plan
steering the root's own play in the rollouts. Before building it (400-700
lines), its ceiling: at a B-ref seat's decisions (4p, every third turn,
people-network opponents, 64 worlds) play the network's top move, then go
on greedy, or with a taste for green, red, blue or yellow cards added to
its logits. The best of the five is picked on half the worlds and scored on
the other half, in strength per decision:

| taste, until | moves it changes | best plan | only if z > 1 | each plan alone (green, red, blue, yellow) |
|---|---|---|---|---|
| +5, age ends (180 decisions) | 3% | +0.02 ± 0.80 | +0.01 ± 0.57 | |
| +10, age ends (179) | 6% | -0.11 ± 0.80 | -0.17 ± 0.61 | +0.1, -0.4, -0.1, -0.1 |
| +20, age ends (172) | 13% | -0.53 ± 0.74 | -0.01 ± 0.50 | -1.2, -1.5, -1.6, -1.2 |
| +20, game ends (174) | 12% | -1.09 ± 0.70 | -0.31 ± 0.46 | -2.5, -5.3, -3.2, -5.4 |

- **Not built.** A weak taste leaves play as it was, a strong one costs,
  and choosing among plans never pays. The network already commits as far
  as its own rollouts can tell. The limit: colours stand in for plans, and
  the rollouts judge them.

## 2026-12-22: Two reviews: can the app get better? Day/Night first (local)

Two fresh reviewers with one neutral brief (gpt-6.3-astra, Opus 5.6)
answer alike: yes, a little. Astra +10-25 Elo (0-45), Opus +15 (0-40);
neither sees more in larger networks, more worlds or more training.
Their ideas, checked against this file: several fills of the hidden cards
live (Astra; new for live prefixes, but seeing every hand is worth about
nothing), equal-cost payments (Astra; on review #4's open list), Day/Night
advice (both; never tested against results), the search's errors fitted to
real outcomes on the *act* scale (Opus; a variant of idea 3 of review #5,
which used the withdrawn regret slope), soft margins with more tables
(Opus; a retest).

**Day/Night against real results, rule written before it runs.** On the
4,981 train-B games, per board: points relative to the table on Night,
with relative rating and player count held fixed, bootstrap over tables.
Beside it the app's own Night-minus-Day (`/api/sides`' simulation, viewer
greedy), pooled at the same counts. **Kill:** no board where the real gap
contradicts the app's pick with a 95% interval excluding zero. Otherwise
the simulated gap is shrunk to the real one and read once on val.

**Day/Night, result: the app's advice is right.** Night minus Day per
board, points (strength), real games against the app's simulation:

| board | people pick Night | real | the app's simulation |
|---|---|---|---|
| Alexandria | 62% | +0.48 [-0.17, +1.13] (+1.1) | -0.27 (+0.8) |
| Babylon | 72% | +3.39 [+2.68, +4.13] (+11.8) | +1.93 (+3.5) |
| Ephesos | 73% | +1.44 [+0.56, +2.30] (+4.1) | +1.75 (+5.0) |
| Gizah | 70% | +2.32 [+1.63, +3.06] (+8.5) | +1.00 (+2.8) |
| Halikarnassos | 68% | +3.68 [+2.89, +4.37] (+12.3) | +4.78 (+9.1) |
| Olympia | 61% | -0.57 [-1.21, +0.09] (-2.0) | -0.69 (-4.1) |
| Rhodos | 70% | +4.47 [+3.75, +5.18] (+15.9) | +3.64 (+9.7) |

- No board contradicts the pick: killed, nothing to correct. Night on all
  boards but Olympia, where Day leads.
- The val rating keeps the person's side, so good side picks are not in
  it. Always taking the app's side is worth +0.73 [+0.63, +0.82] points
  here and +0.58 [+0.36, +0.80] on val over people's mix. But only 51% of
  base tables let players choose; with random sides at 50% Night, people
  choose Night about 84% of the time there. So about +0.4 points at those
  tables and +0.2 over all: some 5 Elo that no rating counts.

**The search's errors by kind of move, rule written before it runs**
(Opus's B, first test). A correction Q'(a) = Q(a) + beta[kind of a], the
kinds being a build of each colour, a wonder stage and a discard. Fit on
the 645 train-B tables of tr-roll-base: a seat's points relative to its
table on its summed act, its summed surprises per kind (the move's kind
minus the people network's odds of it), and relative rating; ridge on the
betas. Frozen, then read once on val. **Kill unless both hold on val:**
the frozen correction predicts real points beyond the act with a 95%
interval above zero, and the picks it changes are worth at least +0.5
points per seat-game, valued with val's own slope and betas on the
held-out ruler.

**The search's errors by kind of move, result: passes both bars on val**,
the first lead in days. What a move of a kind is worth beyond what the
search says (own points; 95%):

| | brown | grey | blue | yellow | red | green | purple | stage | discard |
|---|---|---|---|---|---|---|---|---|---|
| train-B, 645 tables | +0.43 ± 0.22 | -0.15 | +0.13 | +0.03 | +0.47 ± 0.21 | -0.20 | -0.17 | +0.14 | -0.68 ± 0.37 |
| val, 1000 tables | +0.46 ± 0.18 | -0.40 ± 0.24 | -0.12 | +0.06 | +0.57 ± 0.18 | -0.31 ± 0.21 | -0.11 | +0.07 | -0.21 |

- The frozen train-B correction predicts val with coefficient **+0.98
  [+0.73, +1.24]** (1 = as fitted). It changes 10.1% of picks, worth
  **+0.72 [+0.47, +0.96] points per seat-game** by val's own numbers.
- **Attack 1, after the fact: own points miss what red cards do to
  others,** which the app's rank score already counts. Refit on rank
  score, strength for points: coefficient +1.05 [+0.74, +1.42], brown
  +1.81 ± 0.95, red +1.59 ± 0.92, discard -2.16 ± 1.51 on val (train-B
  +1.95, +1.28, -2.51); +4.5 [+3.2, +5.9] strength per seat-game. Holds.
- **Attack 2: the method makes the pattern.** On bots' games red is
  negative (committed -1.98 ± 0.89, mixed -1.08 ± 1.32), grey positive,
  discard near zero. Not the method. Brown is positive on all four sets
  (+1.23 ± 1.12, +1.62 ± 1.46): the one part that direct play can test.
- **Not in the app.** The gain is a regression's, on moves people chose;
  it values picks nobody played at the average of their kind, and it has
  the old failing of never having been checked by direct play. Red and
  discard may stand for something about the people who play them that
  rating does not hold.

**Next:** (1) the correction as a flag of the search; brown alone against
the committed and mixed fields, paired with st and dm; (2) judge about
1,000 of the 4,300 train-B tables not used here, and read the frozen
correction on them once. Ship only if direct play shows no harm and the
fresh tables agree.

## 2026-12-22: Who gets the coins, and face-down cards live (local)

The two of Astra's ideas the user picked. A B-ref seat (the network's top
move) among people-network seats, random sides; nothing changed in the app.

**Equal-cost payments: the rule is worth replacing.** `canonical_payments`
pays the neighbour with more points. A free choice of neighbour comes up
2.2-2.3 times a game at 4p (1.5 at 3p, 2.5 at 5p), with 2.3 coins at
stake. Each is played out twice in the same worlds with the same luck, the
coins to one neighbour or the other. Strength per game over today's rule:

| players | pay the one behind | let the rollouts choose | the same, scored by the other people network |
|---|---|---|---|
| 3 | +0.94 (+0.62 ± 0.47 per tie) | +1.55 (+1.02 ± 0.33) | +1.27 (+0.82 ± 0.35) |
| 4 | +0.88 (+0.39 ± 0.26) | +1.61 (+0.71 ± 0.21) | +0.91 (+0.42 ± 0.22) |
| 5 | +0.87 (+0.35 ± 0.25) | +1.28 (+0.51 ± 0.21) | +0.83 (+0.34 ± 0.14) |
| 7 | +0.10 (+0.05 ± 0.24) | +0.23 (+0.10 ± 0.21) | not run |

- 680, 457, 505 and 220 ties; the last column is fresh games, 568, 340
  and 315 ties. There the plain rule "pay the one behind" gives +0.12 at
  4p, +0.82 at 3p, +0.78 at 5p: less sure than choosing by rollouts.
- Own points do not move: the gain is all in what the rival does not get.
- About +0.9 strength a game at 3-5p, some 10 Elo. The arena would need
  thousands of tables to see it; shared luck makes it visible here.
- The interface has to follow: the choice belongs after the search, on
  its chosen move, and the app has to say whom to pay.

**Face-down cards live: nothing to gain.** The app rebuilds its table from
the log with one guess of the face-down cards (lowest id first) and
searches that. At 187 decisions (3p and 4p, top 6 x 96 worlds) of games
seen as the app sees them, against the same search on eight random guesses
and on the true cards, each pick scored on the real table:

| | picks that differ from one guess | typical change in a move's value | strength per decision |
|---|---|---|---|
| the same guess, other luck | 27% | 5.0 | -0.61 ± 0.42 |
| eight guesses | 21% | 4.8 | -0.09 ± 0.28 |
| the true cards | 20% | 5.2 | -0.07 ± 0.36 |

- The guess matters no more than the luck of the rollouts does, and
  taking that luck away (1,024 worlds for 256) gained nothing before.
  Closed. The strength column alone is too wide to exclude a few points a
  game; its first row should be zero and is not quite.
- A first run showed +9 to +15 a decision: the test's own bug. A rebuilt
  hand lists its cards in another order, so moves must be matched by what
  they are. The app does (it lists moves from its own rebuilt table).

**Built: the search says whom to pay.** After its last world, if the pick
could pay either neighbour the same, the server plays both splits out in
256 shared worlds (`choose_payment`) and sends a `payment` line; the web app
and the CLI show the move with that split. `VecEnv.step` takes exact splits
for it. The shipped function, its choice scored by a second run of its own:
4p +0.51 ± 0.29 strength per tie, +1.3 a game (118 ties); 3p +0.54 ± 0.30,
+0.7 a game (61); 7p -0.01 ± 0.09 (24). It switches from the leader in
39-56% of ties and takes 0.06-0.24 s. The val rating does not count it:
its judge keeps the listed split.

## 2026-12-22: Leaders, groundwork 1 and 2: the Expert deck and BGA's games (local)

The first of the roadmap's Leaders steps, base models being done.

- **The 15 Expert leaders** are in the engine (`expert_leaders`), from the
  official effects sheet, names and costs from the play.7wonders-online
  database.
- **`bga_leaders` reads BGA's Leaders tables.** Of the 1,788 complete train
  and val tables of the leaders and leaders-expert variants (2026-12-18
  snapshot; test not opened), **1,662 (93%) replay to BGA's exact final
  scores**, all 49 leaders and all four new boards among them. Of tables
  whose boards BGA names, 1,320 of 1,330 train tables did; the 8 whose
  scores differ are off by one point of coins. Unread: 44 tables with
  several unknown boards, 27 without a ring of wars, 26 whose board several
  fits explain.
- **Rules the real tables settled,** where the printed ones are silent or
  BGA departs from them (the engine follows BGA):
  - a card Solomon builds during recruitment is not Olympia (Night)'s first
    card of the Age;
  - Hatshepsut also pays back for a resource bought from the bank;
  - Berenice pays once per turn, and the recruitment after an Age's last
    turn still belongs to that turn.
- **A bug in the app:** the tracker started Leaders games with 3 coins in
  place of 6. Fixed.
- More Leaders tables wait in the variants with additional boards (about
  2,150 complete), once those boards are in.

## 2026-12-22: Leaders, groundwork 3 and 4: the network's inputs and the GPU engine (local)

- **The network sees leaders.** `VecEnv(leaders=...)` makes the four draft
  rounds, each recruitment and a board's leader power ordinary steps, and
  appends 528 observation and 6 action columns (`engine::schema_leaders`):
  who has which leader face up, the seat's own two hands, a leader's price
  and the points it is worth now. `fit_to_tables` grows a base-game
  checkpoint with zero weights, so it plays cards exactly as before
  (`test_leaders_model.py`).
- **Imagined worlds** redraw the leaders in other hands and the box. The ones
  the seat saw pass by in the draft stay in other hands: at three seats that
  is 9 of the 12 dealt. A leader another seat sold or buried is not redrawn,
  a small leak.
- **The GPU engine plays Leaders** (`gpu_leaders.py`): 12,459 random games at
  3 to 7 players, both decks, match Rust in every input, score and random
  number, and search rollouts give the same values on both.
- **People's Leaders moves.** Dataset leaders-v1: 1,400 / 180 / 160 tables,
  both decks together (94.6% of val and 92.0% of test tables replay). 125,194
  train decisions, none unmatched. The draft is hidden, so no model learns
  people's picks there.

## 2026-12-22: Leaders, wave 1: how to start (molab, 25 minutes each)

All on Leaders tables, half with the Expert leaders, both sides of the
boards, the base game's recipe (PPO, shaping 0.5, 8 epochs, 1,024 games an
iteration). Compared locally, greedy, one seat against a table of the other,
2,048 tables per player count.

| run | start, field | against ld1-self (3p / 4p / 7p strength) |
|---|---|---|
| **ld1-self** | B-ref, self-play only | |
| ld1-tune | B-ref, 3/4 tuned bots | 41.9 / 43.0 / 44.3 |
| ld1-fast | the same, lr 3e-4 | not played; ld1-self scores 58.4 / 60.6 / 59.5 against it |
| ld1-scratch | 5 min imitation, then as ld1-tune | 35.5 / 36.9 / 37.0 |
| B-ref itself | base game only, blind to leaders | 29.7 / 32.9 / 33.4 |

- **Self-play alone wins every pairing** (± 1.4 to 1.8). B-ref already beats
  the tuned bots by so much that tables against them teach little.
- Against a table of B-ref, ld1-self wins 52.1% / 41.7% / 28.2% with 67.8 /
  66.0 / 67.4 points to their 61.8 / 60.4 / 61.2.
- **People fits** (one minute each on the GPU): lpf1-a from pf5-a-bref, val
  log-loss 1.296 to 1.020, top move 53.5% to 59.6%; lpf1-b from pf5-b-brefb,
  1.147 to 1.020, 59.0%. As close to people as the base game's fits. Both
  overfit after 20 to 35 epochs; best.pt is the held-out best. Against a
  table of lpf1-a, ld1-self wins 75.9% / 59.3% / 46.5% (71.4 / 68.2 / 68.4
  points to 57.5 / 56.4 / 56.4), B-ref 56.6% / 41.5% / 30.6%.
- `gpu-bench --leaders` checks the compiled engine on molab's GPU.

## 2026-12-22: Leaders, wave 2: what helps from ld1-self (molab)

25-minute screens from ld1-self, seed 3, played as in wave 1 (strength at 3p /
4p / 7p, ± 1.4 to 1.8):

| run | change | its seat at ld2-ctrl's table | ld2-ctrl's seat at its table |
|---|---|---|---|
| ld2-ctrl | none | | |
| ld2-forks | `--fork-groups 128 --fork-size 16` | 48.1 / 49.1 / 50.4 | 48.1 / 51.0 / 49.7 |
| ld2-lambda1 | `--gae-lambda 1.0` | 47.9 / 47.8 / 49.8 | not played |

- **No screen moves anything**, and 25 more minutes of the plain recipe do not
  either (ld2-ctrl at ld1-self's table 49.7 / 51.0 / 50.4).
- **The long run gains slowly.** ld2-self after 8,900 of its iterations scores
  50.6 / 51.3 / 51.8 at ld1-self's table, and ld1-self 44.3 / 48.1 / 46.6 at
  its. ld2-b, the held-out lineage from B-ref b, stands about level with it.
- **The draft is learned.** One seat drafting at random, all else ld2-self,
  falls from 50 to 40.0 / 42.0 / 42.8 (65.4 / 63.7 / 65.2 points against a
  table mean of 67.4 / 65.7 / 67.3). With every seat drafting at random at 4p
  (16,384 tables), the worth of holding each leader ranks them much as the
  network picks them (rank correlation 0.82): Agrippina (+8.7), Caesar (+8.3)
  and Midas (+6.1) lead both lists. No leader is badly misjudged, so the draft
  gets no training of its own.
- **People fit from ld1-self** (lpf2-a): val log-loss 1.025, top move 59%,
  no better than lpf1-a's 1.020. The start does not matter; the data does.
- **The compiled GPU engine plays Leaders exactly as Rust does**: 51,403
  random and 4,432 network games identical. The arena's search runs 3.7x
  faster on it at 4p and 7p, with values that agree with the CPU's.
- **Search**, 4p, the same 320 deals against `pikl@0.03` people of the other
  lineage (top 8 x 256 worlds, z = 1, people rollouts; ± is 95%):

  | run | plays | strength | wins | points | others |
  |---|---|---|---|---|---|
  | ls1-self-4 | ld1-self, searching | 72.2 ± 3.7 | 51.6% | 69.5 | 61.6 |
  | ls2-bref-4 | B-ref, searching | 71.0 ± 3.5 | 44.7% | 67.2 | 61.7 |
  | ls3-greedy-4 | ld1-self, no search | 51.7 ± 4.3 | 29.7% | 64.6 | 63.0 |

  Search is worth 20.5 ± 4.7 strength and 5.0 ± 1.2 points. Learning the
  leaders adds 2.3 ± 1.1 points on top of B-ref's search, but the ranks do not
  separate the two (1.2 ± 4.2): the search hides most of the 17 strength B-ref
  gives up without it. B-ref also stood in for its share of the rollouts'
  people, so this compares the whole setups. The first ls2-bref-4 crashed (the
  arena did not widen a rollout's base-game network to the Leaders inputs,
  fixed), and ls2-greedy-4 lost its result to a failed last upload (`hub_sync`
  now retries it).
- **The long runs at their end** (strength at 3p / 4p / 7p, one seat at the
  other's table, 2,048 greedy tables each, ± 1.5):

  | seat | table | strength | points | the table's points |
  |---|---|---|---|---|
  | ld2-self | ld1-self | 51.3 / 51.1 / 51.8 | 67.4 / 65.6 / 67.2 | 66.9 / 65.2 / 66.4 |
  | ld1-self | ld2-self | 44.8 / 48.2 / 45.2 | | |
  | ld2-b | ld1-self | 51.9 / 52.0 / 51.7 | 67.5 / 65.8 / 66.9 | 67.0 / 65.1 / 66.4 |
  | ld2-b | ld2-self | 48.6 / 51.6 / 48.5 | 67.3 / 66.3 / 67.2 | 67.8 / 65.9 / 67.7 |
  | ld2-self | ld2-b | 49.3 / 48.8 / 49.9 | | |

  Both lineages beat ld1-self and tie each other, so both go on to the fork
  recipe (wave 3).

## 2026-12-22: BGA's additional wonders, groundwork (local)

BGA's option adds one board to a base game, Carthage: Ur needs Edifice, and
Roma and Abu Simbel come with Leaders. Three of its stages offer a choice of two effects,
so each is two moves.

- **The rules match BGA's.** Of the 1,349 train and val tables of the option
  alone, 1,294 replay to the end, and no score mismatch comes from Carthage.
- **The live tracker follows them.** Of 595 recorded tables, 1 needed the game
  page.
- **The GPU engine equals Rust** on 9,000 base and 6,000 Leaders games dealt
  with Carthage, and ordinary tables cost what they did before (79 ms against
  79 ms, one CPU thread). Compiled on molab (gpu-bench-a1, -la1) it matches on
  another 55,869 base and 55,069 Leaders games, and the arena's search runs
  6.2x (4p) and 7.0x (7p) faster than on the CPU, 8.0x and 8.5x with Leaders,
  with the same values.
- **B-ref plays Carthage without training on it**: the network reads what a
  stage gives, never which board it is. What training adds is what `aw1-forks`
  measures, against B-ref itself.
- **Carthage is an ordinary board in its hands**, so no rule or input looks
  broken. B-ref against itself, 4,096 greedy tables with Carthage dealt
  (4p / 7p, 95% ± 2.3 / ± 1.6):

  | board | strength | points |
  |---|---|---|
  | Halikarnassos night (best) | 69.2 / 73.9 | 61.8 / 63.9 |
  | Carthage day | 53.9 / 55.1 | 56.5 / 57.6 |
  | Carthage night | 43.6 / 48.4 | 54.1 / 55.8 |
  | Olympia night (4p's worst) | 40.2 / 41.2 | 53.0 / 54.2 |

- **The base people model already predicts these tables**: pf5-a-bref scores
  1.0005 and 58.8% top moves on `additional-v1` val, against 0.988 and 59.4%
  on base val. `apf1-a` and `apf1-b` measure what a fit on these tables adds.
- **The Leaders people models predict `leaders-all-v1` val** (all kinds of
  Leaders tables) nearly as well as their own: lpf1-a 1.029 and lpf1-b 1.026,
  against 1.020 on `leaders-v1` val. `lpf3-a` and `lpf3-b` refit on its 2.5
  times as many games.

## 2026-12-23: Leaders wave 3 and the first Carthage agent (molab, overnight)

Five hours each. Leaders runs go on from wave 2's long runs; `aw1-forks` goes
on from B-ref with Carthage dealt (`--additional-wonders`), fork recipe. Greedy,
4,096 tables per count and direction, strength at 3p / 4p / 7p, 95% ± 1.0 to
1.3. A run is stronger when its seat at the other's table scores more than the
other's seat at its own.

**Leaders has levelled off.**

| A | B | A's seat at B's table | B's seat at A's table |
|---|---|---|---|
| ld3-forks-a | ld2-self (its start) | 50.6 / 50.7 / 50.7 | 48.4 / 48.4 / 48.7 |
| ld3-plain-a | ld2-self (its start) | 49.7 / 50.5 / 50.4 | 48.5 / 48.5 / 49.1 |
| ld3-forks-b | ld2-b (its start) | 51.3 / 50.2 / 52.4 | 47.2 / 47.9 / 47.8 |
| ld3-forks-a | ld3-plain-a | 49.9 / 50.8 / 50.1 | 48.3 / 49.4 / 49.2 |
| ld3-forks-a | ld3-forks-b | 48.6 / 48.4 / 49.0 | 50.2 / 50.4 / 49.5 |
| ld3-forks-a | ld1-self | 54.3 / 53.3 / 54.1 | 44.0 / 46.2 / 44.4 |
| ld3-forks-a | B-ref (never saw a leader) | 72.8 / 67.4 / 69.5 | 24.3 / 30.0 / 29.5 |

- Five more hours are worth about 1 strength, and forks do no more than plain
  self-play (as in wave 2). The two lineages stand level. Longer runs of this
  recipe are not the lever.
- Points at B-ref's table: ld3-forks-a 69.3 / 66.9 / 68.5, B-ref's seats 62.0 /
  60.6 / 61.2. The Leaders agent beats the base agent without search, one of
  Phase 3's conditions.

**Carthage: training pays on its Night side.** One seat at B-ref's table with
Carthage dealt, 16,384 tables per count: aw1-forks 53.2 / 51.6 / 52.2 ± 0.6
(57.0 / 56.0 / 56.9 points, B-ref's seats 56.6 / 55.6 / 56.3). By the seat's
board, on the same deals (± 2.0 to 2.5):

| board | aw1-forks | B-ref |
|---|---|---|
| Carthage day | 54.9 / 55.7 / 59.2 | 49.4 / 55.2 / 55.6 |
| Carthage night | 49.6 / 49.7 / 54.2 | 37.6 / 42.9 / 47.3 |

- Night gives +12.0 / +6.8 / +6.9, day +5.5 / +0.5 / +3.6; the other boards
  move by about +2.4 / +1.3 / +1.8.
- At ordinary base tables aw1-forks gives nothing up: 52.2 / 49.9 / 51.7 at
  B-ref's table, B-ref 48.0 / 49.5 / 49.0 at its. One network can serve both
  kinds of table; whether it is better under the app's search is open.

**People fits** (val log-loss, top move):

| fit | val | before | after |
|---|---|---|---|
| lpf3-a, on leaders-all-v1 | leaders-all-v1 | lpf1-a 1.029, 58.9% | 0.987, 60.1% |
| lpf3-b, on leaders-all-v1 | leaders-all-v1 | lpf1-b 1.026, 58.7% | 0.980, 59.9% |
| apf1-a, on additional-v1 | additional-v1 | pf5-a-bref 1.000, 58.8% | 0.993, 58.8% |
| apf1-b, on additional-v1 | additional-v1 | pf5-b-brefb 1.001, 59.1% | 0.998, 58.7% |

- More Leaders games help, so lpf3 replaces lpf1. The fit on Carthage's tables
  gains next to nothing, so pf5 plays them.

## 2026-12-23: the new networks under the app's search (molab)

The app's search (top 8 moves, 256 worlds, z 1) against a held-out planning
field; the searcher takes every seat in turn. Strength 50 is the average seat.
Both sides of a comparison play the same deals, and the ± of a difference is
its paired 95% interval.

**Leaders: wave 3's networks beat the ones the app had.** New is ld3-forks-a
with lpf3-a in the rollouts, old is ld1-self with lpf1-a; 320 tables per count.

| players | new: strength, wins, points (field) | old | new − old | points |
|---|---|---|---|---|
| 3 | 77.6, 64.1%, 70.2 (61.2) | 73.8, 56.6%, 68.7 (61.6) | +3.8 ± 4.5 | +1.6 ± 1.2 |
| 4 | 74.3, 52.8%, 70.5 (62.5) | 69.2, 46.2%, 69.3 (62.5) | +5.2 ± 4.4 | +1.2 ± 1.2 |
| 7 | 68.9, 31.2%, 71.7 (64.9) | 65.7, 26.2%, 70.6 (65.2) | +3.2 ± 3.6 | +1.1 ± 1.2 |

- Pooled: **+4.1 ± 2.4** over 960 tables.
- B-ref, which never saw a leader, searches its way to 62.6 at 4p (37.5%, 67.6
  points against 63.2): 11.7 ± 4.6 below the new network.

**Carthage in the base game: aw1-forks for the seat that has it, B-ref for the
rest.** With the searcher in any seat, 320 tables each:

| tables | players | aw1-forks | B-ref | difference |
|---|---|---|---|---|
| Carthage dealt | 4 | 69.2, 44.1%, 58.2 | 69.5, 47.2%, 58.6 | −0.3 ± 4.1 |
| Carthage dealt | 7 | 61.0, 21.9%, 59.3 | 63.9, 22.5%, 59.6 | −2.9 ± 3.8 |
| ordinary | 4 | 69.5, 44.1%, 58.2 | 70.4, 47.8%, 58.2 | −0.9 ± 4.4 |
| ordinary | 7 | 61.1, 22.5%, 59.0 | 60.3, 18.8%, 58.6 | +0.8 ± 3.9 |

- Pooled −0.8 ± 2.0: a tie. Few of those seats are Carthage itself, so
  `search_arena --seat-additional` puts the searcher there (4p 319 tables, 7p
  565):

| players | aw1-forks | B-ref | difference |
|---|---|---|---|
| 4 | 69.4, 42.6%, 57.7 | 66.4, 38.2%, 57.6 | +3.0 ± 4.6 |
| 7 | 64.0, 24.4%, 59.6 | 60.6, 19.8%, 59.2 | +3.4 ± 2.8 |

- Pooled **+3.2 ± 2.5**, more on Night (+3.9 / +4.8) than on Day (+2.0 / +2.0).
  Search closes most of the greedy gap, not all of it.

**ld4-all-a** (four more hours from ld3-forks-a, Leaders and Carthage dealt
together). Greedy, 4,096 tables per count at 3p / 4p / 7p, its seat at
ld3-forks-a's table and the reverse:

| tables | ld4-all-a's seat | ld3-forks-a's seat |
|---|---|---|
| Leaders | 50.1 / 48.5 / 49.8 | 50.6 / 50.5 / 49.1 |
| Leaders and Carthage | 49.8 / 49.8 / 50.2 | 48.3 / 49.6 / 49.8 |

- Level over all boards, and better at Carthage itself: +5.6 ± 1.2 /
  +3.8 ± 0.9 / +4.9 ± 0.6 (68.4 / 66.3 / 69.3 points against 66.6 / 65.0 /
  67.7); Night +8.8 / +5.9 / +8.2, Day +2.3 / +1.7 / +1.7.

Under search, ld4-all-a against ld3-forks-a, both with lpf3-a in the rollouts:

| tables | players | ld4-all-a | ld3-forks-a | difference |
|---|---|---|---|---|
| Leaders, 320 each | 3 | 77.7, 66.2%, 70.5 | 77.6, 64.1%, 70.2 | +0.1 ± 4.4 |
| | 4 | 71.8, 46.2%, 70.0 | 74.3, 52.8%, 70.5 | −2.6 ± 4.3 |
| | 7 | 65.4, 24.1%, 70.8 | 68.9, 31.2%, 71.7 | −3.5 ± 3.8 |
| Leaders, in Carthage's seat | 4 (262) | 74.3, 52.3%, 69.6 | 72.6, 48.1%, 69.0 | +1.7 ± 4.7 |
| | 7 (448) | 68.7, 32.6%, 71.7 | 67.7, 31.5%, 71.4 | +1.0 ± 3.2 |

- Pooled −2.0 ± 2.4 at Leaders tables and +1.2 ± 2.7 in Carthage's seat.
  Neither is past noise, so what decides at Carthage is the clear greedy gain.
- **The app** now advises a Leaders game with ld3-forks-a, and with ld4-all-a
  when the user plays Carthage; a base game with B-ref, and with aw1-forks when
  the user plays Carthage. lpf3-a and pf5-a-bref play the other seats.

**Against plain imitation** (`ld1-scratch/first-best.pt`: 5 minutes of copying
the tuned bot at Leaders tables, agreement 0.84), greedy, 4,096 tables per count
at 3p / 4p / 7p: ld3-forks-a scores 97.9 / 94.1 / 93.9 at its table (96.1% /
86.0% / 78.2% wins, 78.3 / 73.9 / 75.8 points to 52.7 / 53.1 / 53.9); it scores
2.2 / 6.6 / 5.7 at ld3-forks-a's. That was Phase 3's last comparison.

## 2026-12-23: BGA ratings for the Leaders and Carthage networks (lv, av, ly, molab)

The base app's 1867 comes from finished validation tables ("Correcting the
val rating's estimator"). The same chain now replays Leaders tables,
recruitments and leader powers judged like card turns, and gives a seat at
Carthage its own advisor, as the app does. **The test split stays sealed.**
Written before anything runs:

- **lv** (Leaders): all 420 val tables of leaders-all-v1. ld3-forks-a
  advises, ld4-all-a in Carthage's seat; rollouts lpf3-a with a pinch of the
  advisor; top 8 x 256, z = 1; held-out ruler lpf3-b with ld3-forks-b.
- **av** (Carthage, base game): all 130 val tables of additional-v1. B-ref
  advises, aw1-forks in Carthage's seat; rollouts pf5-a-bref; ruler
  pf5-b-brefb with brefb-forks. 82 of them seat Carthage.
- **ly** (known answer): up to 400 simulated Leaders games, every seat the
  planning field the arenas used (`pikl@0.03`, lpf3-b), judged as lv is.
  Direct play has ld3-forks-a at 77.6, 74.3 and 68.9 strength against it at
  3, 4 and 7p; ls6-new-56 adds 5 and 6p.
- `corrected_rating rate` stays as frozen, the 5 points the app costs its
  table included. Odds from lpf3-a (lv, ly) and pf5-a-bref (av).
- ly is read first. Within 60 Elo of direct play (twice the estimator's rms
  error so far, 31), lv is read once and stands, with that rms, ly's miss
  included, added to its interval. Outside 60, Leaders gets no rating.
- The draft is not judged: BGA's log hides it, so whatever the app gains
  there is missing from the number.
- Carthage's seat alone has few tables (82 and about 110), so its own
  numbers will be wide.

### Result: 1833 for Leaders, 1897 with Carthage dealt

**The check passed.** ls6-new-56 gives 70.2 ± 3.3 strength at 5p (38.8% wins,
70.7 points against 64.0) and 69.4 ± 3.3 at 6p (33.1%, 71.6 against 65.2). At
ly's mix of tables, direct play is worth 1661 and the chain reads 1635
[1619, 1650]: 26 low, inside 60. The rms over seven checks is 30, and twice
that is added to each interval below. lv was then read once.

| | tables | the app | people as played |
|---|---|---|---|
| Leaders (lv) | 419 | **1833 [1768, 1897]** | 1564 |
| Leaders, Carthage's seat | | 1864 [1783, 1956] | 1603 |
| base game with Carthage dealt (av) | 130 | **1897 [1823, 1973]** | 1541 |
| its Carthage seat | | 1807 [1714, 1907] | 1518 |
| base game, for comparison | 1,000 | 1867 [1804, 1930] | 1532 |

| the app at | 3p | 4p | 5p | 6p | 7p |
|---|---|---|---|---|---|
| Leaders | 1904 | 1863 | 1832 | 1822 | 1770 |
| base game with Carthage dealt | 1994 | 1887 | 1919 | 1801 | 1884 |

- The app gains 10.5 points a game at Leaders tables (0.65 [0.59, 0.70] real
  points per point the search claims) and 11.4 with Carthage (0.81).
- The three app ratings lie within each other's intervals: no difference
  between the variants is shown. 7p is the weakest count at Leaders, as in
  the base game.
- Not in the Leaders number: whatever the app gains in the draft. The checks
  used simulated players, never real ones, so "probably" stays.

## 2026-12-23: Edifice, the first agent (ed1, epf1, es1, molab)

Groundwork is in: the engine, the network's inputs, the GPU engine and the
app play Edifice, always with Carthage and Ur among the boards. The dataset
edifice-v1 has 3,600 train and 420 val tables; its test tables are unread.
Written before anything runs, with what the earlier waves taught: start from
the base game's network, self-play alone, no tuned bots.

- **ed1-a** (5 hours): self-play at Edifice tables from aw1-forks, which knows
  Carthage. **ed1-b** (5 hours): the same from brefb-forks, with another
  seed. It shares no weights with ed1-a and only sits in the fields.
- **epf1-a / epf1-b** (15 minutes each): people models, fitted on one half of
  the train tables each, from pf5-a-bref and pf5-b-brefb. -a plays the other
  seats in the app's search, -b in the fields. Each must predict val moves
  better than the model it starts from.
- **gpu-bench-e1**: the compiled GPU engine against Rust over 50,000 random
  games and 3,000 of ed1-a's. The arenas only count if it finds no difference.
- **es1** (arenas): top 8 x 256, z = 1, rollouts epf1-a with a pinch of the
  searcher, against `pikl@0.03` planners (epf1-b with a pinch of ed1-b).
  `es1-new-47` has ed1-a and `es1-aw1-47` aw1-forks, the start, at the same
  320 tables each at 4 and 7p. `es1-new-356` gives ed1-a's other counts.
- **The rule:** ed1-a advises Edifice games if it beats aw1-forks by more than
  two standard errors, pooled over 4 and 7p. Otherwise greedy games between
  the two at 4,096 tables per count decide. A longer run follows only if
  ed1-a's last hour was still gaining.

### 21:48: ed1 stopped after 47 minutes; the wave restarts as ed2

es1-aw1-47 crashed in its search. Where an Edifice asks for a pawn's Age or
for tokens, every move had card id 0, which a network masks as padding, so
none could be scored: training sampled those picks evenly and learned nothing
from them, and a greedy seat always took the first. In sampled games that is
0.6% of all decisions. The people models had the same blind spot. These picks
now share an id of their own, and `observe_rows` refuses an id of 0.

- Nothing of ed1 or epf1 is kept: their networks lack the new id. No arena
  result was read. The base game, Leaders and Carthage have no such picks.
- The dataset is frozen again as edifice-v2: same snapshot, tables and counts,
  and the test tables stay unread. Only the labels' ids change.
- The plan and the rule above stand, with ed2, epf2, gpu-bench-e2 and es2 in
  place of ed1, epf1, gpu-bench-e1 and es1.
- The queue also let es1-aw1-47 start while ed1-b was training, because it only
  saw the first network a mix names. It now waits for all of them.

### The people models, and the plan for Edifice's BGA rating (ey, ev)

epf2-a and epf2-b predict people's val moves at log-loss 0.977 and 0.980 (top
move 61%). epf1, from the same starts on the same tables, began at 1.149
(53%), so both pass their rule.

Written while ed2 trains, before any arena or rating exists. The chain is the
one that rated Leaders; two games of each kind ran through it locally, pawn
and token picks included.

- **ey** (known answer): up to 400 simulated Edifice games at val's player
  counts, every seat the arenas' field (`pikl@0.03`, epf2-b with ed2-b),
  judged as ev is. Direct play is es2's result for the same advisor.
- **ev**: all 420 val tables of edifice-v2. The network that wins es2 advises
  every seat, rollouts epf2-a with a pinch of it, top 8 x 256, z = 1;
  held-out ruler epf2-b with ed2-b. Odds from epf2-a.
- **The rule:** ey is read first. Within 60 Elo of direct play, ev is read
  once and stands, with twice the rms error over all checks, ey's included,
  added to its interval. Outside 60, Edifice gets no rating.
- 403 of the 420 val tables have 4 players, so this is a 4-player rating.

### Result: ed2-a advises Edifice games

gpu-bench-e2 passes: 51,204 random games and 3,924 of ed2-a's are identical to
Rust. The arenas count. Top 8 x 256, against the planning field, 320 tables:

| players | ed2-a: strength | wins | points (field) | aw1-forks: strength | wins | points (field) |
|---|---|---|---|---|---|---|
| 3 | **75.5** ± 3.8 | 62.5% | 55.4 (48.1) | | | |
| 4 | **70.9** ± 3.7 | 48.4% | 56.7 (50.3) | 65.6 ± 3.8 | 39.7% | 53.7 (49.5) |
| 5 | **65.0** ± 3.7 | 33.1% | 59.0 (53.8) | | | |
| 6 | **63.8** ± 3.5 | 30.9% | 58.1 (53.7) | | | |
| 7 | **64.7** ± 3.4 | 26.9% | 56.9 (52.1) | 55.6 ± 3.7 | 19.7% | 54.2 (52.2) |

- At the same tables ed2-a is ahead by +5.4 ± 4.7 at 4p and +9.1 ± 3.9 at 7p,
  +7.2 ± 3.0 pooled: 4.7 standard errors, where the rule asked for two. It
  scores 3.0 and 2.6 points more a game.
- No longer run: ed2-a's quick strength read 64.5, 65.4, 65.4 and 65.6 over its
  five hours, so the last hour gained nothing worth buying.
- The app uses ed2-a with epf2-a's rollouts from now on. A full search takes at
  most 2 s here; `tracker_check --edifice` has 1 table of 1,503 in trouble, and
  none with damaged logs.

### Result: the rating method passes its check on Edifice (ey)

Read before any of ev. 277 of the 400 simulated games were done when the server
stopped (3p 13, 4p 261, 5p 1, 6p 2); they are all there is.

- The method gives the advisor **1635 [1613, 1657]** (slope 0.53
  [0.43, 0.64], gain 3.9 points a game). Direct play, es2 weighted by the same
  player counts, gives 1654. It misses by **−19**, inside the 60 allowed.
- So ev is read once, when all its 420 tables are judged, and stands. The eight
  checks so far miss by −59, −28, +2, +15, −1, −33, −26 and −19: 29 rms, so 58
  is added to ev's interval (in quadrature, on each side).

### Result: 1847 for Edifice (ev)

All 420 val tables of edifice-v2, 1,672 judged seats, read once.

| | rating | with the method's error |
|---|---|---|
| ed2-a in the app, all | **1847** [1820, 1869] | **[1783, 1909]** |
| 4 players (403 tables) | 1850 [1824, 1872] | [1787, 1912] |
| Carthage's seat alone | 1869 [1814, 1929] | [1789, 1952] |
| the people, as they played | 1586 [1580, 1591] | |

- The slope is 0.60 [0.54, 0.66], and the app gains 7.7 points a game on the
  people. Leaders read 0.65 and 10.5.
- The 17 tables at 3, 5 and 6 players read 1850, 1750 and 1672, too few to say
  anything; there is none at 7. This is a 4-player rating.
- Like the others it is an estimate, checked on simulated players only. Do not
  read ev again for another network or setting without a new rule.

### Leaders with the additional wonders is already done: 1818 there

Roadmap Phase 5 lists this combination first, but Phase 3 and 4 covered it:
ld4-all-a trained on it, lpf3 was fitted on tables that include it, the app
plays it, and 111 of lv's 419 tables seat Carthage. No new games were judged.
This only splits lv's by table, with the slope fitted on all of them. The split
was chosen after lv was read, so it describes and decides nothing.

| Leaders tables | tables | the app | people as played |
|---|---|---|---|
| with Carthage seated | 111 | **1818 [1751, 1885]** | 1565 |
| its other seats, advised by ld3-forks-a | | 1808 [1739, 1877] | 1555 |
| without | 308 | 1840 [1775, 1904] | 1564 |

- With less without is −22 [−50, +7]: no difference shown.
- ld4-all-a stays in Carthage's seat only. Elsewhere it tied ld3-forks-a over
  whole tables, with search (−2.0 ± 2.4) and without.
