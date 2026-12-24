# Roadmap: from the BGA dataset to reproducible models, variant by variant

Status: draft plan, 2026-12-18. The lab notebook stays `EXPERIMENTS.md`. This
file says what we do next and in which order, and what counts as done.

## Goal

1. Use the BGA games to improve two things: the human simulation (people
   models) and the agent that plays to win (today y5 plus play-time search).
2. Then start over and rebuild every model from a written, versioned recipe.
   Anyone should be able to read how each model was made, from which data,
   with which commit and command, and how it was judged.
3. Repeat the recipe for each variant in this order:
   1. base game;
   2. Leaders;
   3. BGA's base game with the additional wonder boards;
   4. Edifice, then the other expansions and their combinations.

## The problem to solve first: the agent wins less on BGA than the arena says

The user's own base games on BGA, played with the app's advice (`bga_own`,
48 games that replay, 2026-12-18; `python -m py7wonders_ml.bga_own_results
../data/bga-live/tables`), against what the arena predicts for the same
search against the people-b4@0.3 field:

| | games | real win | real points | real vs table | arena win | arena points | arena vs table |
|---|---|---|---|---|---|---|---|
| 3p | 11 | 45% | 57.0 | +5.3 | 85.5% | 62.5 | +12.1 |
| 4p | 31 | 39% | 56.8 | +5.9 | 72.1% | 61.3 | +11.5 |
| 5–7p | 6 | 17% | 57.3 | +5.0 | | | |

- The other seats score what the field scores: about 49 at 4p, against
  the field's 49.8. The shortfall is the user's own points, about 4.5 a
  game below the arena. This holds even though the opponents are rated
  higher than the median BGA player: about 1,580 on average, while the
  field is fitted to all ratings.
- 31 games put the 4p win rate at 39% ± 17, so the gap is real, but its
  size is rough.
- The arena is the instrument every decision below rests on. If it
  overstates real results by half, it can also rank models wrongly. Fixing
  it comes before training anything new.

Hypotheses, with the check that decides each one:

1. **Advice not followed, or advised differently.**
   - The user follows the advice almost always.
   - On close calls, they sometimes change the search settings and play
     the new advice. That is not the arena's agent.
   - *Check:* in `data/tracker-games`:
     - the share of moves that match the advice under the default settings;
     - how often the settings changed, and the result in those games;
     - moves played before the search finished.
   - *Result (2026-12-18): ruled out.* 99.5% of moves follow the gated
     advice; 3 were played early. Half the decisions ran heavier search
     than the default; those games did no better (33% against 42%,
     24 games each), and both are far below the arena.
2. **The search overrates plans that real people contest.**
   - Green and wonder-stage advice transfers only 0.2 of its search value
     to real tables (the mistake catalogue).
   - People-like rollouts push science harder (25.6 points against 21.4),
     because the people model rarely fights over science.
   - *Check:* the user's real points by category against the arena's, and
     whether real neighbours take or deny green more often after the user
     leads in science than the people model does.
   - *Result on denial (2026-12-18, val positions):* the people model
     takes greens as often as people do whoever leads in science, within
     0.01-0.05. When the next holder leads by 2+, people take a green
     12% (age II) and 11% (age III); the model says 13% and 11%. People
     do not deny science more than the model, move by move. The piKL
     anchor over-takes its own greens when ahead (age II, +2: 52% against
     44%). Still open: whether the user's heavy-science positions, rare at
     real tables, get contested in ways one move does not show.
3. **The field is too uniform and too soft.**
   - Every field seat is the same model at T = 0.3, fitted to all ratings.
   - Real tables mix strong and weak players, and some deny the leader.
     The k-runs showed any hostility costs the searcher a lot.
   - *Check:* fidelity against real tables of the user's rating band, and
     the arena against a rating-conditioned field.
4. **Information or configuration in the app.**
   - The tracker's view of the table may be wrong (face-down discards, the
     pile).
   - The app's search settings may differ from the arena's.
   - *Check:* replay the user's games through `Advisor` and compare with
     the arena's agent on the same positions.
   - *Result (2026-12-18): ruled out.* 47 of 48 tracker games end on
     BGA's exact final scores, and the app's search is the arena's
     procedure with the same defaults (4 moves x 256 worlds, z = 1).

5. **The search is overconfident.** It often shows 100% or 0% for a
   move, which real games don't bear out. The search's rank estimate is
   optimistic by 0.07 on real tables, and 0.94 predicted means 0.83 real at
   the top. Likely cause: the rollout opponents play at T = 0.3, nearly
   greedy, so the 256 worlds differ only in the hidden cards and rarely in
   what people choose. A search that is too sure about what people will do
   picks plans that only work if they do exactly that.
   - *Check:* a calibration curve of the search's win chance, per move and
     decision, against real outcomes on validation tables. Then the same
     with rollout opponents sampled from the full people distribution.
   - *First result (2026-12-18), on the user's 48 tracker games:* the
     advised move's predicted win is 0.13 ± 0.04 above the real result,
     from age 1 on; 0.3-0.6 predicted wins 22% real. Still to do on
     validation tables.
   - *Second result (2026-12-18, f1-f6 and greedy controls):* the search
     adds 20-25 points of win in every arena field, strong or human-like,
     and none of it shows on real tables. y5 without search against the
     piKL field matches the user's real points (57.5 / 57.1), opponents'
     points (51.0 / 50.8), science (15.8 / 14.4) and wins (46% / 39%).
     A field that plays like people among themselves (fidelity) does not
     stop the search: it wins 69% against piKL. What is left to measure
     is whether the search's choices gain anything on real tables: c1/c2
     (real-regret on val).
   - *Third result (2026-12-19, f7):* opponents that plan close the gap.
     The same people field, each seat searching its top 4 people moves
     over 64 worlds and picking by prior x exp(value / λ), brings the
     app's agent to 35% wins / 56.5 points (λ 0.03) and 43% / 57.6
     (λ 0.1), bracketing the real 39% / 57.1. The arena was optimistic
     because its people never looked ahead. Against it the search still
     adds +2.1 ± 1.1 points (35% against 23% wins without search, f9),
     so the second result's "none of the search's gain shows" held only
     for a field that never plans.

**Success measure.** *Met within noise on 2026-12-19 by f7's planning
field (31 real 4p games, so ± 17 points of win); confirm as real games
come in.* Build an arena field whose predicted win rate and
points for the app's agent match the user's real results, within noise.
From then on, that field is the one models are chosen on. The user's own
games keep coming in: they are the field's check, never training data.

## What we start from

**Data.** On 2026-12-18 the watcher holds these complete tables, out of
26,143 watched. About 96% of complete base tables replay in the engine
since the converter reads the seating from the note order, so the
12,000-game target needs about 12.5k complete base tables.

| variant (BGA options) | complete tables |
|---|---|
| base | 13,153 |
| edifice | 4,508 |
| leaders-expert + additional-wonders | 1,791 |
| additional-wonders | 1,221 |
| leaders | 1,060 |
| leaders-expert | 866 |
| edifice + leaders-expert | 441 |
| leaders + additional-wonders | 356 |
| other combinations, each under 250 | about 1,400 |

A replayed base game gives about 75 human decisions. The 10,000 train
games are about 750k decisions, 15 times the v4 shards people-a4/b4 were fitted on.

**Models.**
- **y5** is the strongest network. It never saw BGA data. Its lineage:
  1. imitate the heuristic bot, then PPO in rounds against bots;
  2. four short PPO variants;
  3. their weight average (soup-w2);
  4. bps2;
  5. x8a, which is self-play only with sibling-baseline forks;
  6. y5, which uses more forks.
- **The app** plays y5 with search: the top 4 moves at every player count
  (the arena saturates at 8 for 4p+, so 4p+ tables could use 8), 256 worlds each, the z = 1 gate, and people-a@0.3 playing the rollouts.
- **People models** are y5 fine-tuned on BGA moves: people-a/b, versions v1
  to v4. Two halves split by table, so one can play the arena field while the
  other plays the rollouts.

**What the experiments settled** (see `EXPERIMENTS.md` for the numbers).
- *The network.* At this compute, none of these beat plain PPO:
  - extra inputs: hand memory, an oracle critic, belief heads, pass gain;
  - training tricks: Go-Exploit, exploiters, short leagues;
  - distillation into a bigger net;
  - ExIt, online or offline: fits on search labels memorise the corrections
    without generalising them.
- *The search.* Search at play time is where the strength is: +10 to +20
  arena points against every field. It saturates at 4 x 256 (3p) and
  8 x 256 (4p+).
- *Rollouts.* Varied rollouts help, and so do people-like rollouts against
  a people field. A people model that predicts 0.03 nats better did not
  change the search's choices (a3 vs a4).
- *People models.* More data helped them only a little so far: 268 to 650
  games bought 0.015 to 0.03 nats. Boosted trees mixed with the network
  predict best (1.091 against b3's 1.152). The networks are about 19% too
  sure (best T 1.19). Sampling at T ≈ 0.3 matches real players' mean scores.
- *Real tables.*
  - 71% of seats play Night; training and the arena default to Day.
  - The search ranks real human moves in the right direction but overstates
    gaps (slope −0.37; −1 would be exact).
  - Changing how the judged seat continues fixed the level, not the slope.
    So the people model, as the opponents and as the way people recover,
    is the open lever.

## Rules that hold for every phase

### The test set is sealed

- **Every table belongs to one split, forever.**
  - Its bucket is `sha256("7w-split-v1:" + table_id) mod 100`: buckets 0–79
    are train, 80–89 validation, 90–99 test.
  - The bucket depends only on the table id, so fixing the converter or
    collecting more games never moves a table between splits.
  - One rule covers every variant, so the Leaders and Edifice test sets are
    sealed from today too.
- **Each dataset has a round size after filtering.**
  - A table is eligible when it is complete, is not the user's own, is not
    hotseat, and replays in the engine with BGA's final scores.
  - Within each split, the dataset takes the first eligible tables in hash
    order, up to an exact count. The base game is 12,000 games:
    10,000 / 1,000 / 1,000. Validation and test are sized by what they must
    measure, and everything else goes to train.
  - Every other variant is sized in steps of 250, so 5,250 Leaders games
    would be 4,200 / 525 / 525. A variant with fewer than 250 eligible
    games is not a dataset of its own.
- **Surplus tables.** Eligible tables beyond the count stay in their split
  as a reserve. Train and validation reserves can enlarge a later dataset
  version. The test reserve stays sealed.
- **Versions.** A dataset version (`base-v1`) freezes its table list and
  converter commit. A converter fix makes a new version, never a silent
  change.
- Nothing reads test tables except the final evaluation of a phase. This
  covers training, tuning, temperatures, constants (`night_share`, the T = 0.3
  field), converter debugging, EDA and plots.
- The guard is in code. The shared loader takes `split=` and refuses `test`
  unless it is called with `--final-test`. Test shards are never built ahead
  of time and never uploaded to Hugging Face: they are built locally at the
  final evaluation and deleted afterwards.
- Every test evaluation adds a line to `docs/test-ledger.md`: date, phase,
  models, commit, and the numbers. Plan for one final evaluation per phase,
  with the old reference models scored in the same run.
- **Already contaminated.** Every BGA-fitted artefact made before the freeze
  saw tables that now fall in test:
  - people-a/b v1–v4, the boosted trees and the old `NIGHT_SHARE`
    constants (replaced by `night_share`, fitted on train);
  - the BGA style weights and the persona archive's BGA matching.
  These can still be used, but not scored on test. y5 is clean.
- **Players recur across tables.** A regular can have games in both train
  and test. That matches the use, since the app meets regulars too.
- Tables finished after the freeze form a **forward set**, kept like test.
  It checks drift (the meta, BGA's rating pool) and is scored together with
  test.

### Data handling

- **Freeze.** Copy `data/bga-live/tables` to
  `data/bga-snapshots/<date>/`; never touch the live folder or the watcher.
  Write `manifest.json` with counts per variant and split, the converter
  commit, and per-file sha256. It stays local and gitignored, because table
  ids are private.
- **Exclusions.** The user's own tables are excluded (`bga_own`), as now.
- **Privacy.** Shards hold no names, player ids or table ids. Only shards
  from train and validation go to Hugging Face. A shard's split is stored
  in it.
- **Replay rate.** Report how many tables replay, per split and per variant.
  If validation replays at a different rate than train, investigate before
  trusting the split.

### How models are judged

- **Arena.** Paired arena on the same deals, with `compare` and a 95%
  interval. Report strength, wins and average points.
- **Held-out opponents.** Arena opponents never share weights with the model
  under test or its rollout personas (the 2026-12-09 rule). People fields
  come from the other half of train.
- **Real tables.** Deal what real tables deal: random sides in BGA's Night
  share (fitted on train), and player counts in BGA's mix.
- **Acceptance.** A rebuilt model must tie the model it replaces in the
  paired `compare`, on both the standard suite and the calibrated field.
  - Slightly worse is acceptable, about one interval width.
  - Clearly worse means the recipe is missing something. Find it before
    moving on: the rebuild must be able to reach the old model's level.

### Where work runs

- **The laptop** (2 cores, 4 GB, one heavy process at a time; see
  `AGENTS.md`): the snapshot, conversion, labelling, `split.py` and the
  manifest, EDA, `real_regret` and anything else that reads raw table
  records. Raw records hold names and table ids, so they never leave the
  laptop. Propose any local run longer than a few minutes before starting
  it. Counting eligible tables over 13k records takes about a minute;
  `real_regret` takes about a second per game per 4 worlds.
- **Hugging Face** (`Hourglass4566/7-wonders-checkpoints`, private): every
  run's checkpoints and logs, and the anonymised train and validation
  shards. Never test shards, never names or table ids.
- **molab**: all training, search arenas and other heavy jobs. The runbook
  is `docs/molab.md`.
  - Push first: the notebook clones the repo at the commit a queue line
    names. Everything a molab job imports must be committed.
  - Screens run 25 minutes with one evaluation at the end, against a
    control of the same length (or the init when fine-tuning). Runs that
    confirm a screen's winner, and the rebuild's stages, run as long as
    their recipe says.
  - Each wave of screens includes at least two bold runs, not only tuning.
  - A run alone uses `--threads 4`. Runs that share the server split the 4
    cores between them.
  - A run that lasts hours needs a molab tab that the user keeps open; the
    server stops 90 minutes after the last client leaves. A sync gap of
    more than about 15 minutes means the server died.
  - The queue worker won't rerun a name whose hub folder exists, so a
    continuation needs a new name.
  - Use only the notebook named in `docs/molab.md`. Never Restart it or
    Take over a session.
- **Reporting.** Every win rate comes with average points. Times are in
  CET.
- **Privacy.** `data/tracker-games` holds the user's friends' names: report
  results from it, never names. Print seats, never BGA names or ids. The
  repository is public.

### Reproducibility

- **The recipe is code plus one document per variant.**
  - Each stage is a queue line pinned to a full commit sha.
  - Each stage writes to `release/<variant>-v1/<stage>/` on the hub, with
    `command.txt`, `train.log` and the data manifest's hash.
- **A model card per released model,** in `docs/models/<variant>.md`. It
  records:
  - the data: snapshot, split and rows;
  - the init;
  - the commit and the command;
  - the compute;
  - validation numbers;
  - the arena against the reference;
  - the test-ledger line;
  - known limits.
- **Seeds are fixed and recorded.** Re-running a stage should land within
  arena noise. Check this once by re-running the cheapest stage, not every
  stage.

## Phase 0: freeze and split (local, about a day)

1. Freeze a snapshot once each split holds enough eligible base games:
   10,000 train, 1,000 validation and 1,000 test, after filtering. Train
   is the binding split, since the buckets are 80/10/10.
   - Reached on 2026-12-18 at 10,246 / 1,280 / 1,308 eligible, 96% of
     13,376 complete base tables. The converter now orients the ring by
     the order of each packet's per-player notes, and fits the board of a
     seat that built no stage (`fitted_board`).
   - What still fails on train, about 400 tables: war pairs that form no
     ring (about 100), builds from the discard pile (about 100), boards
     that stay unknown or ambiguous (about 160), and short logs.
2. Grow `split.py` into the dataset builder. It already has the bucket
   rule (`split_of`), which `real_regret --split` uses. Add the eligibility
   filter, the round counts, the loader guard and the manifest.
   - Test the boundary: buckets 79/80 and 89/90.
   - Test that each count comes out exact.
   - Test that `test` is refused without `--final-test`.
   - Test that a table keeps its split when the converter changes.
3. Convert and label the base train and validation sets.
   - Use `people_label` with a `--split` flag. It writes schema-v3 shards
     with rating, player count, sides, turn and the outcome.
   - Report the replay rate per split.
4. Run EDA on train only:
   - score distributions per player count and rating;
   - points by category;
   - cards by colour and age;
   - discard and wonder-stage timing;
   - Day/Night choice.
   These become the targets for the fidelity checks below.

Done when the snapshot, the manifest, the guard with its tests, and the
base train/val shards exist. Log the counts in `EXPERIMENTS.md`.

## Phase 1: learn from the data (base game, train and validation only)

Screens on molab, judged on validation (see "Where work runs"). Agent
screens fine-tune y5 against an equal-length y5 control; a winner is
confirmed later against the rebuilt reference (Phase 2). Each question
names the metric that decides it.

**Start with the gap in "The problem to solve first".** Its checks are
cheap and come first. Whatever they find sets which of the questions below
matter most.

### 1a. Human simulation

Log-loss alone did not predict what helps the search (a3 vs a4). So every
people model is judged on three levels:

1. **Prediction.** Log-loss and top-1 on validation moves, per rating band
   and player count, plus the fitted temperature (`people_score`).
2. **Fidelity.** Simulated games, with people seats at a chosen temperature
   on validation deals and sides, compared with real validation games. Use
   W1/sd per measure, as the persona archive did, over:
   - points by category;
   - colours by age;
   - discards and stage timing;
   - the score spread.
3. **Use.**
   - The real-regret slope on validation games: how well the app's search,
     with this model in its rollouts, ranks real human moves. Run
     `real_regret --split val` (`--rollouts` picks the people model), then
     `real_regret_analysis`; `real_regret_mistakes` and
     `real_regret_transfer` break the regret down by kind of move.
   - The search-arena result against the other half's field.

Questions, in order:

- **Scaling.** Learning curve at 6, 12, 25, 50 and 100% of train. Does 15x
  the data finally move the fit, or has it flattened?
- **Capacity.** At 750k rows, do a wider or deeper network, or a network
  trained from scratch rather than from y5, beat a y5 fine-tune? This
  decides whether people models need the agent at all. If they don't, the
  rebuild loses its circular dependency (agent ↔ people).
- **Conditioning.** Feed the rating, so one model plays a 1400 or a 1700
  field. Feed the player count and the score position.
- **Calibration and sampling.** One temperature can't do two jobs today.
  - T ≈ 1.2 gives the right spread of single moves: the network is about
    19% too sure.
  - But sampling at T = 1 plays far weaker than people (45.9 points at
    4p), because the model's random slips are not people's mistakes. So
    the field uses T = 0.3, which matches mean scores but makes every
    opponent too predictable.
  - The goal is a people model that is right at both levels at the same
    temperature: the distribution of each move, and the scores and spread
    of whole games.
  - Rating conditioning should help, since a mixed field of strong and weak
    players is what real tables are.
  - Judge it on fidelity and on whether the search's win chances become
    calibrated (problem 5), not on log-loss alone.
- **Side choice.** Done for the app: board + player count, fitted on
  train, in place of the 81% constants (val log-loss 0.610 against 0.683;
  rating would reach 0.599 but the app lacks it). See "Side choice on BGA"
  in `EXPERIMENTS.md`. Base-game Night share is 67%.
- **Trees.** Retune on train with grouped CV. Keep the trees + network mix
  only if it moves fidelity or use, not just log-loss.

Output: the people-model recipe (init, architecture, inputs, epochs,
temperature) and the field recipe (temperature, rating mix), each with the
numbers that chose it.

### 1b. The agent

**Human data in the agent's training.** Self-play stays the core: it is
what made y5 strong, and it doesn't overfit any one model of people. But
the target is beating people, not beating itself, and a self-play
equilibrium is not the best answer to how people actually play. So the
human data enters in three places:

1. As opponents, for a share of the tables.
2. In the deals: sides and player counts as on BGA.
3. In choosing models: the calibrated field.

It is not used as an imitation target for the agent's moves: humans play
worse than y5. The one exception is a screen of people as the starting
point (below).

What the data can change for the agent:

- **Train against people.** PPO where a share of the opponents are
  people-field seats (from half B, sampled, rating-conditioned if 1a
  supports it), the rest self-play. Screens at
  0, 25 and 50% people seats. Judge against the half-A field and the
  standard suite.
  - Not tried before: the leagues used past selves and personas, not
    people models.
  - Risk: the agent overfits one people model. Holding out half A guards
    against that.
- **Deal what real tables deal.** Use BGA's Night share and player-count
  mix in training. An all-counts run lost in a 25-minute screen (wave 3);
  rerun it as a full-length run, since a rebuild has the time.
- **Initialise from people.** Behaviour-clone people (all ratings, or
  1600+), then PPO, against the tuned-imitation init at equal compute.
  Human play may be a richer start than the tuned bot.
- **Play-time search, tuned on validation.** The app's search settings are
  the most valuable thing to tune on validation, more than the people
  models: they decide every move the user is advised.
  - What to tune: the rollout model (people model, people mix, piKL field,
    y5@T=5, the strong net), its temperature, the z gate, and the number of
    candidate moves and worlds.
  - How: `real_regret` on validation games, which scores the search's
    choices against what happened at real tables. Fit the transfer slope
    (predicted gain against realised gain) per setting. c1-c3 are the first
    round: T=0.3 people, piKL people, and the strong net as rollouts.
  - Acting on the slopes: all near 0, the search's gains don't transfer, so
    make the app conservative and put the effort into the network; one near
    1, switch the rollouts to that model and re-tune z; between 0.3 and 0.6,
    set the gate to about 1/slope and calibrate the displayed win chances.
  - Each setting is chosen on validation and confirmed once on test, at
    the phase's end.
  - Round 1 (c1-c3, 2026-12-19; EXPERIMENTS.md "Do the search's gains
    show up at real tables?"): slopes 0.25-0.36, and the part the z gate
    controls, the search's gain over the network's top move, transfers at
    only 0.09-0.17. Still positive, so z = 1 stays. Chosen: piKL rollouts
    (pf2-a-e120@1^0.05:y5, c2), best on every measure and +6 points of win
    in the arena (f6 against f4). tracker_api accepts `^WEIGHT:ANCHOR`
    rollouts (`--rollouts` and requests); the Settings picker and the
    default switch wait for the user's OK. f9 (2026-12-19) confirms the
    choice on the planning field that matches real tables: +1.6 ± 1.0
    points, 44% against 35% wins. B-ref in y5's place adds nothing once
    the rollouts are piKL (-0.9 ± 4.4), so the app keeps y5.
    z at 0.5 ties z = 1 and z = 2 leans worse (f10), so z = 1 stays.
  - Calibration (2026-12-19, EXPERIMENTS.md "Calibrated win chances"):
    every setting is overconfident. A two-number map, sigmoid(a logit(p)
    + b), matches isotonic regression; for piKL rollouts at 256 worlds
    a = 0.77, b = -0.04 (val log-loss 0.451 -> 0.418). It ships with the
    piKL switch.
- **Calibrated win chances.** The search's win chance for each move
  should mean what it says on real tables: 30% should win about 30% of the
  time.
  - Two parts:
    1. rollouts against a people model with the right spread (1a);
    2. a final calibration map (isotonic) fitted on validation outcomes,
       checked on test.
  - The network's value head (r 0.45 today) gets the same check.
  - This also gives the training signal the user asked for: train the
    agent to push the opponents' real win chance toward 0, against people
    who choose as people do. That is "Train against people" above, with
    the win as the reward, against a field that predicts people well.
  - Better win chances and better prediction of what people will pick go
    together, so the app's advice improves on both fronts.

Don't retry what the experiments closed (see "What we start from") unless
something changed that explains why it would work now.

Done when every question has a validation answer in `EXPERIMENTS.md`, and
the recipe below is filled in with the winners.

## Phase 2: rebuild the base game from scratch

**First rebuild y5 with a simplified, updated recipe, then test new ideas
against that rebuild** (decided 2026-12-18; simplified and updated the same
day). The rebuild is the reference: it shows y5's strength comes from a
recipe short enough to write down and rerun, and it gives every new idea a
control trained the same way, at today's commit.

### B-ref: y5's recipe, simplified and updated

y5's real lineage has ten runs (traced below). Most of them are PPO
against tuned bots with small changes in flags, so B-ref folds them into
one long PPO stage. It keeps the compute: the iteration caps add up to the
iterations behind y5's own checkpoints (big-ppo-shaping's best at 10,000,
then bps2's at 34,000; x8a's at 1,000, then y5's at 1,297). Caps are in
iterations, not minutes, so runs sharing molab's GPU get the same compute;
`--minutes` only guards the 12-hour session. The PPO stages share
`selfplay --canonical-payments --lr 1e-4 --ppo-epochs 8 --kl-max 0.02
--num-envs 512 --games 1024 --minibatch-slots 262144 --shaping 0.5`.

Every stage, imitation included, passes `--wonder-sides random`: 71% of
real BGA seats play Night, and y5 only ever trained on Day. Training on
random sides cost nothing measurable in the 25-minute screen w4 (see
"Night wonder sides" in `EXPERIMENTS.md`). Player counts stay at the
default 3 and 7: training on all counts 3–7 lost 7.1 in wave 3.

| stage | run | init | flags beyond the shared ones | iterations |
|---|---|---|---|---|
| 1 | `bref1-imitate`: imitate the tuned bot (DAgger) | — | `imitate` defaults | 100 |
| 2 | `bref1-ppo-a`: PPO, 75% of tables one learner among tuned bots | stage 1 | `--self-play-share 0.25 --eval-every 2000` | 22,000 |
| 3 | `bref1-forks-a`: self-play with sibling-baseline forks | stage 2 best | `--self-play-share 1.0 --fork-groups 128 --fork-size 16 --threads 1 --eval-every 500` | 2,300 |

Each stage continues from the previous stage's `best.pt`, as y5's stages
did. A second 22,000-iteration PPO stage (bref1-ppo-b) was planned to match
y5's compute and dropped on 2026-12-19: bref1-ppo-a's quick strength rose
from 42.6 to 52.9 by iteration 8,000 and then stayed within 48.5-54.0, so
the forks, the stage that gave y5 its significant gain, start from it.
If B-ref falls short of y5, the missing PPO compute is the first suspect.

What the simplification drops, each recorded in B-ref's model card
(the one addition is random sides):
- the heuristic teacher of the first imitation, and the two short PPO
  rounds at `--lr 3e-4` with smaller batches (ppo-v1, r1-a);
- r2-b and r2-d, and the four wave-2 runs (league opponents, auxiliary
  loss, both, neither) with their weight average, soup-w2;
- x8a's smaller forks (64 × 8) before y5's (128 × 16).

y5's traced lineage, for reference: imitate-v1 (heuristic teacher) →
ppo-v1 (vs heuristic) → r1-a (vs tuned) → r2-d (slow PPO) → wave 2:
s1b-league-aux, s2-ppo-control, s2-league-only, s2-aux-only → soup-w2
(uniform mean) → big-ppo-shaping (e1c1f4d) → bps2 (32bb2a9) → x8a →
y5 (256871d). Commands are in each run's `command.txt` on the hub.

- **Accept B-ref** when, in `compare` against y5, it ties or beats y5 on
  the people field with random sides, with and without the app's search,
  and does not lose on the Day-only standard suite by more than noise
  (see "How models are judged"). If it falls short, the dropped
  steps are the first suspects: rerun the faithful chain from the point
  where B-ref falls behind y5's lineage, not the whole of it.
- **Accepted 2026-12-19** (`bref1-forks-a/best.pt`; EXPERIMENTS.md,
  "B-ref and the people learning curve"): level with y5 on the people
  field greedy (73.6 against 70.5) and with search (83.4 against 85.9),
  and on random and Night boards (+0.9 ± 2.1). One exception: -2.6 ± 2.2
  on Day-only boards, just past noise, taken as the price of random sides
  (5 of 313 real tables are all Day).

### New ideas against B-ref

Each Phase 1 winner gets one full-length run, against B-ref at equal
compute: either from the same init as the stage it changes, or as a
continuation of B-ref against a continuation of B-ref of the same length.
An idea joins the recipe only if it beats B-ref in `compare`, on the
calibrated field as well as the standard suite.

| stage | what | input | output | accept when |
|---|---|---|---|---|
| B0 | snapshot + split | watcher | manifest, train/val shards | counts logged |
| B1 | B-ref, y5's recipe simplified, random sides | tuned bot | `release/base-v1/ref` | ties y5 (above) |
| B2 | agent: B-ref + Phase 1 winners, one at a time | B-ref | `release/base-v1/agent` | beats B-ref on the calibrated field |
| B3 | people models A and B | train halves, init per 1a | `release/base-v1/people-{a,b}` | val log-loss ≤ b4's; fidelity targets met |
| B4 | agent v2 (only if 1b says people opponents help) | B2 + B3-B field | `release/base-v1/agent` | `compare` vs B2 and B-ref |
| B5 | play-time search config | B2/B4 + B3-A rollouts | config in the model card | arena vs B3-B field per player count; real-regret slope and win-chance calibration on val |
| B6 | final test, once | all of the above | test-ledger line | numbers recorded, whatever they are |
| B7 | release | — | model cards, app switched | user approves the switch |

On the test set (B6):
- People models: log-loss, top-1 and fidelity.
- The agent's search: the real-regret slope and win-chance calibration on test tables.
- The forward set, alongside.
- y5, B-ref, people-b4 and the new models, all in the same run.
- Arena results don't use BGA tables, so they are re-reported, not re-run.

## Phase 3: Leaders

**Status 2026-12-23.** Done but for the final test. The Leaders network beats
the base agent (67 to 73 strength at its tables) and plain imitation (94 to 98),
the people models predict Leaders moves as well as the base game's do theirs,
and the app plays with both (`docs/models/leaders.md`). Longer self-play no
longer pays. The test set is still sealed.

**Before any training:**
- **The expert deck.** It is not modelled (`content/src/leaders.rs`), and
  most BGA Leaders tables use it: about 3,700 of the about 5,500 complete
  Leaders tables. Add the 15 expert leaders from the official 2nd-edition
  rules, after adding those rules to `docs/rules/official/`.
- **Rules check.** The converter replays BGA Leaders tables against BGA's
  final scores. That is the conformance test, as it was for the base game.
  Debug on train tables only.
- **The model's inputs.** Check that schema v3 and the action features
  cover:
  - the leader draft;
  - recruiting;
  - leader costs and discounts;
  - Roma.
  New inputs start at zero.
- **Converter coverage.** `bga_games` must handle the leader draft, the
  recruit actions and the Roma board.

**Recipe.** Phase 2's recipe, with Leaders deals. Decide by a screen:
fine-tune from the base agent with Leaders inputs, or train from scratch.
Expect the fine-tune to win. People models are fitted on Leaders train
tables, also starting from the base people models. With about 4,400
Leaders train tables, the fit is data-limited, which is exactly why it
starts from the base models.

**Done when** the Leaders agent beats the base agent playing Leaders (zero
leader skill) and plain imitation in `compare`, the people models meet
validation targets, and the Leaders model cards and test-ledger line exist.

## Phase 4: base game with BGA's additional wonders

This comes after Leaders (decided 2026-12-18).

**Status 2026-12-23.** Done but for the final test. The boards are Carthage
alone: Ur needs Edifice, Rome and Abu Simbel came with Leaders. The engine, the
trainer (`--additional-wonders`), the converter, the datasets (`additional-v1`,
`leaders-all-v1`), the live tracker and the GPU engine play it; 96% of the
recorded tables replay to BGA's scores. The fine-tuned agent gains in
Carthage's seat and ties B-ref elsewhere, so the app uses it there only
(`docs/models/additional-wonders.md`). A people fit gained nothing; the base
game's serves. The test set is still sealed.

- **Inventory the boards.** List BGA's additional boards from the snapshot
  and check each against `content`.
  - Rome's powers act on leaders, so it is only playable with Leaders.
    It appeared at additional-wonders tables only when Leaders was on (0 of
    600 tables without Leaders), so it belongs to Phase 3.
  - Carthage appears without Edifice. Its engine definition sits in the
    Edifice content, so check that it needs nothing from Edifice.
  - The other candidates in `content` are Petra and Byzantium (Cities),
    Siracusa (Armada) and Abu Simbel (`base.rs`).
  - Board by board, confirm that the base engine supports it alone.
- **`force-new-wonders`** deals only the new boards. It is a training-deal
  option, not a separate model.
- **Recipe.** Fine-tune the base agent and people models with new boards in
  the deal mix. Report the arena per board, since a board that never wins
  usually means a rules or encoding bug.
- **Data.** About 1,500 tables alone, about 2,500 with Leaders. The people
  models rely on transfer from base.

## Phase 5: Edifice, the other expansions and combinations

**Status 2026-12-24.** Edifice alone is done but for the final test. The
engine, the trainer, the dataset (`edifice-v2`), the GPU engine and the live
tracker play it, with Carthage and Ur dealt. Its network beats the one it
started from by 7 strength and the app plays with it, at an estimated BGA rating
of 1847 [1783, 1909], nearly all of it at 4 players (`docs/models/edifice.md`).
Leaders with the additional wonders was covered by Phases 3 and 4 (1818
[1751, 1885]), so Edifice with Leaders is the next combination. The test set is
still sealed.

- **Edifice comes first.** It has the second-largest BGA dataset (4,508
  complete alone), so it gets the full recipe, people models included.
- **Combinations.** Order them by BGA frequency:
  1. leaders-expert + additional wonders (1,791): done;
  2. edifice + leaders-expert (441);
  3. then the rest.
- **Cities, Armada, Babel.** BGA has none of them, so there is no human data
  and there are no people models. The recipe is self-play only, judged
  against bots and earlier agents.
  - Babel's engine is simplified (tile effects are lumped into categories).
    Audit it against the official rules before spending GPU on it.
- **One model per variant, or one for all.** Decide at the end of Phase 5
  with one screen: a joint model with expansion flags, trained on the deal
  mix, against each variant's own model in that variant. Keep separate
  models unless the joint one ties everywhere.

## Decisions (2026-12-18)

1. **Split.** By table: each table's split follows from its id. A player's
   games can fall in several splits.
2. **Dataset sizes.** Round counts after filtering: the base game has
   12,000 games (10,000 / 1,000 / 1,000), and other variants are sized in
   steps of 250.
3. **Order.** Leaders before the additional wonders.
4. **Acceptance.** For the base game, the rebuilt agent must tie y5.
   Slightly worse is acceptable, but the recipe must be able to reach y5's
   level.
5. **Reference first.** The base rebuild reproduces y5's recipe exactly
   (B-ref) before anything new; every new idea is tested against B-ref.
6. **Run lengths.** Screens are 25 minutes; confirmation runs and the
   rebuild's stages run as long as their recipe needs.

## Not in scope

- New search algorithms. Play-time search is tuned, not reinvented.
- New watcher features. Changes to the app beyond switching models after
  each phase's release.
