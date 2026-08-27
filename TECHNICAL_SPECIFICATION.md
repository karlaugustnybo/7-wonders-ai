# 7 Wonders AI — Technical Specification and Roadmap

## 1. Project summary

The goal is to build a complete, high-performance implementation of **7 Wonders** designed primarily for machine-learning research rather than for reproducing the commercial game's UI.

The project should eventually support:

* Base 7 Wonders
* Leaders
* Cities
* Armada
* Edifice
* Legacy/first-edition modules where practical:

  * Babel
  * Great Projects
* Alternative wonders
* Promotional/anniversary content where rules are available and implementation is legally appropriate
* Arbitrary compatible expansion configurations

The main research objective is not merely to create an agent that plays well. The system should allow us to investigate:

* optimal and near-optimal strategy;
* tactical card valuation;
* strategic commitments and pivots;
* denial and drafting behavior;
* neighbor interaction;
* resource economics;
* science valuation;
* military incentives;
* wonder timing;
* differences between wonders;
* interactions between expansions;
* emergent strategic archetypes;
* human-readable strategy extraction from trained agents.

The recommended technology stack is:

```text
Rust
├── complete game/rules engine
├── high-performance simulation
├── legal action generation
├── batched environments
├── search / MCTS
├── self-play coordination
└── deterministic replay

Python
├── PyTorch
├── model training
├── experiment management
├── evaluation
├── statistics
├── interpretability
└── marimo notebooks

PyO3 / maturin
└── Rust ↔ Python interface
```

The initial development environment can be **Molab** using the RTX Pro 6000 96 GB machine, with the local RX 7800 XT machine available for sustained CPU-heavy self-play and experimentation.

---

# 2. Primary design principles

The project should optimize for five properties from the beginning.

## 2.1 Correctness

The simulator is the foundation of everything else.

A subtle rules bug can cause an RL system to learn strategies that are excellent in the simulator but illegal or incorrect in the actual game.

Correctness therefore has higher priority than early optimization.

Every meaningful mechanic should eventually have:

* unit tests;
* property tests;
* deterministic replay tests;
* integration tests;
* regression tests.

---

## 2.2 Determinism

Every game should be reproducible from:

```text
ruleset
configuration
seed
player policies
```

For example:

```rust
Game::new(
    GameConfig::standard(),
    Seed(123456789),
)
```

A failed training game should be replayable exactly.

Ideally a bug report should contain something like:

```text
ruleset = second_edition
expansions = leaders,cities,armada
players = 5
seed = 91823761923
decision = age_2_turn_4
```

and completely reconstruct the problem.

---

## 2.3 Speed

The eventual workload may involve:

```text
millions
tens of millions
possibly hundreds of millions
```

of simulated games.

The simulation layer therefore belongs in Rust rather than ordinary Python.

But optimization should happen based on profiling rather than speculation.

---

## 2.4 Batchability

The architecture should make it easy to run thousands of environments concurrently.

The desired Python interface should eventually resemble:

```python
env = SevenWondersBatch(
    num_envs=4096,
    players=7,
    expansions=[
        "leaders",
        "cities",
        "armada",
    ],
)

obs = env.reset()

obs, reward, terminated, info = env.step(actions)
```

rather than:

```python
for env in environments:
    env.step(action)
```

Reducing Python/Rust crossings will be important.

---

## 2.5 Interpretability

Training a strong player is only part of the objective.

The system should store enough information to answer questions such as:

> How much is Laboratory worth in this position?

> When does the agent commit to science?

> How many military defeats will the agent tolerate before changing strategy?

> How much does an opponent producing Glass increase the expected value of science?

> When is burying a card under a wonder better than playing it?

> How does Armada change the value of yellow cards?

Interpretability therefore needs to influence telemetry design from the beginning.

---

# 3. Language choice

## Recommendation

Use:

> **Rust for the simulator and search engine. Python/PyTorch for ML.**

Do not implement the entire project in Python.

Do not implement the neural-network stack in Rust initially.

---

# 4. Why Rust

Rust is a good match for the problem because 7 Wonders consists largely of discrete state machines and strongly typed entities.

For example:

```rust
enum Age {
    I,
    II,
    III,
}

enum CardColor {
    Brown,
    Grey,
    Blue,
    Yellow,
    Red,
    Green,
    Purple,
    Black,
}

enum Resource {
    Wood,
    Stone,
    Clay,
    Ore,
    Glass,
    Papyrus,
    Loom,
}
```

Rust gives several useful properties:

* exhaustive enums;
* memory safety;
* predictable performance;
* strong static checking;
* excellent refactoring support;
* relatively easy multithreading;
* no garbage collector;
* good FFI support;
* good Python bindings through PyO3.

Raw C++ performance is not likely to provide a meaningful advantage for a board-game simulator.

Rust should comfortably be fast enough.

---

# 5. Why not pure Python

Python would make the initial prototype faster to write.

However, the workload eventually becomes something like:

```text
game simulation
× players
× search branches
× MCTS simulations
× self-play games
× generations
```

Python overhead can become substantial.

Python is still ideal for:

* PyTorch;
* analysis;
* visualization;
* notebooks;
* statistics;
* experiment control;
* strategy extraction.

It simply should not own the inner simulation loop.

---

# 6. Why not C++

C++ is viable and the existing C++ implementation is useful.

However, a direct C++ implementation offers relatively little benefit over Rust for this project.

Rust provides:

* safer ownership;
* better enums;
* easier invariant enforcement;
* fewer memory-related bugs;
* more pleasant large-scale refactoring.

The performance difference should be irrelevant compared with:

* search algorithm choice;
* neural inference batching;
* state representation;
* branching factor;
* CPU utilization.

---

# 7. Existing implementations

One important conclusion from the initial investigation was:

> Do not port an existing implementation wholesale.

Instead, existing implementations should serve as:

* references;
* executable documentation;
* behavioral comparators;
* sources of test cases.

The most interesting existing ML-oriented implementation we discussed was the C++ simulator designed for rapid simulation.

It could be extremely valuable as a **test oracle** for base-game mechanics.

Rather than:

```text
C++
↓
translate line-by-line
↓
Rust
```

use:

```text
                 ┌── C++ implementation
test scenario ───┤
                 └── Rust implementation

compare resulting states
```

This technique is called differential testing.

---

# 8. Differential testing

For mechanics supported by both implementations, generate random legal games and compare:

* player coins;
* cards;
* resources;
* military state;
* wonder stages;
* science;
* scores;
* game termination;
* card availability.

For example:

```text
seed 1923817
players 5
base game

        C++              Rust
         │                 │
         ▼                 ▼
    final state       final state
         │                 │
         └──── compare ────┘
```

Running thousands or millions of such games could reveal subtle implementation errors.

This does not eliminate the need for rule-specific tests because the reference implementation itself may contain bugs.

But it provides an independent implementation against which to compare behavior.

---

# 9. Edition and expansion handling

"All expansions" should not be modeled as one giant undifferentiated ruleset.

There are important differences between editions.

The architecture should distinguish at minimum:

```rust
enum Edition {
    First,
    Second,
}
```

A configuration might look like:

```rust
GameConfig {
    edition: Edition::Second,

    expansions: ExpansionSet {
        leaders: true,
        cities: true,
        armada: true,
        edifice: false,
        babel: false,
        great_projects: false,
    },

    players: 5,
}
```

Legacy first-edition content such as Babel and Great Projects should remain separate from current second-edition configurations unless explicit compatibility rules are implemented.

---

# 10. Proposed repository structure

A clean workspace might be:

```text
seven-wonders-ai/
│
├── Cargo.toml
├── pyproject.toml
│
├── crates/
│   │
│   ├── engine/
│   │   ├── src/
│   │   │   ├── state/
│   │   │   ├── cards/
│   │   │   ├── effects/
│   │   │   ├── actions/
│   │   │   ├── payment/
│   │   │   ├── resources/
│   │   │   ├── drafting/
│   │   │   ├── scoring/
│   │   │   ├── military/
│   │   │   ├── science/
│   │   │   ├── wonders/
│   │   │   ├── rules/
│   │   │   └── lib.rs
│   │   │
│   │   ├── tests/
│   │   └── benches/
│   │
│   ├── content/
│   │   ├── base/
│   │   ├── leaders/
│   │   ├── cities/
│   │   ├── armada/
│   │   ├── edifice/
│   │   ├── babel/
│   │   └── wonders/
│   │
│   ├── simulator/
│   │   ├── batch/
│   │   ├── rollout/
│   │   └── replay/
│   │
│   ├── search/
│   │   ├── mcts/
│   │   ├── ismcts/
│   │   └── opponent_model/
│   │
│   ├── agents/
│   │   ├── random/
│   │   ├── heuristic/
│   │   ├── greedy/
│   │   └── search/
│   │
│   └── pybindings/
│
├── python/
│   ├── seven_wonders_ai/
│   │   ├── models/
│   │   ├── training/
│   │   ├── selfplay/
│   │   ├── evaluation/
│   │   ├── analysis/
│   │   └── interpretability/
│   │
│   └── tests/
│
├── notebooks/
│   ├── engine_analysis.py
│   ├── training.py
│   ├── strategy_analysis.py
│   └── benchmarks.py
│
├── checkpoints/
│
├── experiments/
│
└── docs/
```

---

# 11. Rules engine architecture

The game engine should not know anything about:

* PyTorch;
* CUDA;
* marimo;
* networking;
* graphical interfaces;
* reinforcement learning.

The engine API should be conceptually simple.

For example:

```rust
fn legal_actions(
    state: &GameState,
    player: PlayerId
) -> ActionSet;

fn resolve_actions(
    state: &mut GameState,
    actions: &[PlayerAction],
) -> Result<(), GameError>;

fn observation(
    state: &GameState,
    player: PlayerId,
) -> Observation;

fn final_rewards(
    state: &GameState,
) -> Option<Vec<f32>>;
```

---

# 12. Game state

A `GameState` might conceptually contain:

```rust
struct GameState {
    config: GameConfig,

    age: Age,
    turn: u8,

    players: Vec<PlayerState>,

    hands: Vec<Hand>,

    discarded: Vec<CardId>,

    military_state: MilitaryState,

    expansion_state: ExpansionState,

    phase: GamePhase,

    rng_state: RngState,
}
```

The internal representation can later become highly compact.

Correctness should come before compactness.

---

# 13. Player state

Conceptually:

```rust
struct PlayerState {
    wonder: WonderId,

    wonder_stages: StageState,

    built_cards: CardSet,

    coins: u16,

    military_strength: i16,

    military_tokens: MilitaryTokens,

    science: ScienceState,

    resources: ProductionState,

    leaders: LeaderState,

    diplomacy: DiplomacyState,

    fleets: FleetState,

    debts: DebtState,

    special_effects: SpecialEffects,
}
```

Expansion-specific data can be optional or separated into dedicated structures.

---

# 14. Declarative content model

One of the most important architectural decisions is:

> Avoid implementing every card through hard-coded card IDs.

Bad:

```rust
match card {
    CardId::LumberYard => ...
    CardId::StonePit => ...
    CardId::Academy => ...
    CardId::ScientistsGuild => ...
}
```

This becomes increasingly unmaintainable with expansions.

Instead, represent ordinary cards declaratively.

---

# 15. Effect model

For example:

```rust
enum Effect {
    Coins(i16),

    VictoryPoints(i16),

    Produce(Resource),

    ProduceChoice(ResourceSet),

    Military(i8),

    Science(ScienceSymbol),

    Discount {
        direction: Direction,
        category: ResourceCategory,
    },

    PointsPer {
        target: Target,
        category: CardCategory,
        multiplier: i8,
    },

    CoinsPer {
        target: Target,
        category: CardCategory,
        multiplier: i8,
    },

    PlayLastCard,

    FreeBuild,

    CopyGuild,

    Diplomacy,

    Debt(i8),

    FleetMove {
        fleet: Fleet,
        amount: i8,
    },
}
```

Then:

```rust
struct CardDefinition {
    id: CardId,
    age: Age,
    color: CardColor,
    cost: Cost,
    effects: Vec<Effect>,
}
```

Cards primarily become data.

---

# 16. Do not over-generalize

A perfectly universal rules DSL is unnecessary.

Trying to make every bizarre interaction declarative may eventually produce something more complicated than the game itself.

A good target is roughly:

```text
common mechanics       declarative
unusual mechanics      dedicated implementation
```

Conceptually:

```text
~90% generic effect system
~10% explicitly coded special rules
```

The exact ratio does not matter.

Maintainability does.

---

# 17. Actions

Core actions include:

```rust
enum Action {
    BuildCard {
        card: CardId,
        payment: PaymentPlan,
    },

    BuildWonder {
        card: CardId,
        stage: WonderStage,
        payment: PaymentPlan,
    },

    Discard {
        card: CardId,
    },

    // expansion-specific actions
}
```

Payment is part of the action because purchasing resources from neighbors may produce multiple legally distinct ways to play the same card.

---

# 18. Payment engine

Resource payment is one of the deceptively complicated areas of 7 Wonders.

The engine needs to determine:

* own production;
* choice resources;
* neighbor production;
* discounts;
* east/west purchasing;
* manufactured resources;
* raw resources;
* special effects;
* coins;
* multiple equivalent payment plans.

A useful API:

```rust
fn payment_options(
    state: &GameState,
    player: PlayerId,
    cost: Cost,
) -> Vec<PaymentPlan>;
```

For ML purposes, we must eventually decide whether different payment choices are distinct actions.

They probably should be when strategically relevant because:

```text
buy east
```

and

```text
buy west
```

affect different opponents economically.

---

# 19. Simultaneous decisions

This is crucial.

7 Wonders is not naturally sequential.

Players choose simultaneously.

Do not model a round as:

```text
P1 chooses
P2 sees P1 choice
P2 chooses
P3 sees both
...
```

That leaks information.

Instead:

```text
GameState
    │
    ├── Player 0 selects action
    ├── Player 1 selects action
    ├── Player 2 selects action
    ├── Player 3 selects action
    └── ...
            │
            ▼
      JointAction
            │
            ▼
     simultaneous resolution
            │
            ▼
        GameState'
```

This model should exist from the earliest engine implementation.

---

# 20. Hidden information

Players should never receive information that they could not legally know.

Therefore distinguish between:

```rust
GameState
```

and:

```rust
Observation
```

The neural network should receive `Observation`, not raw `GameState`.

For example, depending on the phase and rules, the observation may contain:

* player's hand;
* own tableau;
* neighbors' public tableaus;
* visible military;
* visible coins if applicable;
* wonder information;
* public expansion state;
* historically known cards where appropriate;
* unknown-card masks.

Hidden hands should not appear.

---

# 21. Observation representation

Initially, prioritize clarity.

A neural observation could contain:

```text
global features
player features
left-neighbor features
right-neighbor features
hand cards
tableau cards
wonder features
age
turn
expansion state
```

Avoid flattening everything into one arbitrary giant vector before understanding the structure.

The state is naturally object-based.

That suggests a structured neural architecture later.

---

# 22. ML model recommendation

A small transformer-like model is attractive because the game contains sets of heterogeneous objects:

* cards in hand;
* built cards;
* leaders;
* wonder stages;
* neighbors;
* fleets;
* expansion entities.

Possible architecture:

```text
Card tokens
Player tokens
Wonder token
Global token
Expansion tokens
       │
       ▼
embeddings
       │
       ▼
small transformer
       │
       ▼
shared representation
     /        \
policy       value
head         head
```

There is probably no reason initially to build a huge model.

Something from approximately:

```text
1M – 20M parameters
```

may already be substantial for this domain.

The correct size should ultimately be determined experimentally.

---

# 23. Why not giant networks

7 Wonders has complex strategy but a comparatively small state space relative to language or vision.

A 96 GB GPU does not imply that 96 GB should be used.

A smaller network provides:

* faster inference;
* more MCTS simulations;
* larger inference batches;
* cheaper self-play;
* faster experimentation;
* easier interpretability.

Search throughput is likely more important than network capacity.

---

# 24. AlphaZero-like training

An AlphaZero-inspired architecture is feasible.

However:

> Standard AlphaZero cannot simply be copied.

Vanilla AlphaZero assumes approximately:

* deterministic transitions;
* sequential moves;
* perfect information;
* two players;
* zero-sum outcomes.

7 Wonders has:

* hidden information;
* simultaneous moves;
* 3–7 players;
* non-zero-sum scoring;
* randomized setup;
* player interaction;
* opponent incentives.

So the desired architecture is:

> **AlphaZero-inspired multi-agent imperfect-information self-play.**

---

# 25. General learning architecture

Conceptually:

```text
                   current network
                         │
                         ▼
                    self-play
                         │
                         ▼
                 search / planning
                         │
                         ▼
                  training examples
                         │
                         ▼
                    replay buffer
                         │
                         ▼
                  PyTorch training
                         │
                         ▼
                    new network
                         │
                         ▼
                    evaluation
                         │
                         └──── repeat
```

---

# 26. Policy-value network

For state \(s\), the network estimates:

$$
f_\theta(s) = (p, v)
$$

where:

* \(p\) = probability distribution over actions;
* \(v\) = expected outcome.

But because this is multiplayer, `v` needs careful definition.

Possibilities include:

```text
expected final score
expected normalized score
expected rank
probability of winning
expected score difference
vector of predicted player scores
```

A particularly useful approach may be predicting several quantities simultaneously.

For example:

```text
value head
├── expected own score
├── expected score percentile
├── probability first
└── expected relative score
```

Multi-task prediction may stabilize training and improve interpretability.

---

# 27. Reward design

Simple reward:

```text
final normalized score
```

Possible alternatives:

```text
win/loss
rank
score difference from table average
score difference from winner
normalized placement
```

Using only win probability may throw away useful information.

For example:

```text
63 points, second place
```

and

```text
12 points, second place
```

are very different outcomes.

An initial target could combine:

```text
relative final score
+
rank information
```

without introducing extensive hand-designed intermediate rewards.

Avoid reward shaping initially unless learning proves difficult.

---

# 28. Search architecture

The general search loop:

```text
state
  │
  ▼
tree selection
  │
  ▼
candidate leaf
  │
  ▼
neural policy/value evaluation
  │
  ▼
backup
  │
  ▼
repeat
```

However, hidden information and simultaneous actions require modifications.

---

# 29. Information-set search

A player cannot search using the true hidden game state.

Instead:

```text
player observation
       │
       ▼
sample plausible hidden state
       │
       ├── determinization 1
       ├── determinization 2
       ├── determinization 3
       └── ...
                 │
                 ▼
              search
                 │
                 ▼
       aggregate action values
```

This moves toward:

* ISMCTS;
* determinized MCTS;
* belief-state search.

Later versions could learn explicit belief models.

---

# 30. Opponent modeling

Because decisions happen simultaneously, we cannot simply search our action and then assume known opponent actions.

Possible approach:

```text
candidate own action
        │
        ▼
opponent policy predicts
        │
        ▼
sample opponent joint action
        │
        ▼
resolve turn
        │
        ▼
continue search
```

The policy network itself can initially provide opponent action distributions.

Later research could investigate:

* opponent-specific models;
* population-based opponents;
* exploitability;
* adaptive opponent beliefs.

---

# 31. Batched MCTS inference

This is essential for your Molab hardware.

Do not evaluate one search node at a time on the GPU.

Instead:

```text
Search worker ──┐
Search worker ──┤
Search worker ──┤
Search worker ──┤
...             ├── inference queue
Search worker ──┤
Search worker ──┘
                       │
                       ▼
               batch of observations
                       │
                       ▼
                  RTX Pro 6000
                       │
                       ▼
                policy + values
                       │
                       ▼
               waiting searches
```

Potential batch sizes should be benchmarked rather than fixed prematurely.

Examples might range from:

```text
256
512
1024
4096
8192+
```

depending on model size and latency requirements.

---

# 32. Self-play architecture

The Rust side should ideally handle most of self-play:

```text
Rust
├── game states
├── MCTS trees
├── action masks
├── opponent simulations
├── game resolution
├── replay metadata
└── inference requests

Python
├── PyTorch inference
├── training
├── checkpointing
└── experiment orchestration
```

Avoid calling Python for every tiny engine event.

---

# 33. Training example format

Each decision should store enough information for training and later analysis.

Conceptually:

```rust
struct DecisionRecord {
    game_id: GameId,
    player: PlayerId,

    observation: Observation,

    legal_actions: ActionMask,

    search_policy: Vec<f32>,

    raw_network_policy: Vec<f32>,

    action_values: Vec<f32>,

    selected_action: Action,

    age: Age,
    turn: u8,

    wonder: WonderId,
    expansions: ExpansionSet,

    final_score: f32,
    final_rank: u8,

    seed: u64,
}
```

Potentially also:

```text
MCTS visit counts
predicted value
actual value
neighbor features
hidden-state sample ID
policy entropy
search depth
```

Storage volume must eventually be controlled.

---

# 34. Replay buffer

A replay buffer might initially store:

```text
most recent N games
```

or:

```text
most recent N decisions
```

Later experiments can investigate:

* recency weighting;
* prioritized replay;
* stratification by wonder;
* stratification by expansion set;
* hard-position replay;
* rare-mechanic oversampling.

---

# 35. Start without MCTS

One major recommendation from the discussion is:

> Do not begin by implementing the entire AlphaZero stack.

First determine how strong policy-only RL becomes.

A progression such as:

```text
random
↓
heuristic
↓
supervised policy
↓
self-play policy/value network
↓
light search
↓
MCTS
↓
information-set MCTS
```

will make debugging dramatically easier.

MCTS may turn out to require relatively few simulations if the learned policy is strong.

---

# 36. Baseline agents

Before ML, build several agents.

## Random

Chooses uniformly among legal actions.

Purpose:

* engine testing;
* benchmark baseline;
* fuzzing.

---

## Greedy score agent

Chooses actions based on immediate or easily estimated point gain.

Purpose:

* stronger baseline;
* detect obviously weak trained policies.

---

## Heuristic agent

Uses human-inspired rules.

For example:

```text
value resources early
avoid excessive military spending
collect science synergies
consider wonder stages
account for neighbor economy
```

It does not need to be exceptionally strong.

Its purpose is evaluation.

---

## Search agent

A shallow perfect-information or sampled-state search bot.

Useful before neural search exists.

---

# 37. Evaluation system

Do not judge agents from a handful of games.

Run thousands of games using:

* randomized seating;
* randomized wonders;
* randomized seeds;
* multiple expansion configurations.

Metrics should include:

```text
mean score
median score
win rate
average rank
score variance
performance by seat
performance by wonder
performance by player count
performance by expansion set
```

---

# 38. Multiplayer rating

Traditional Elo may be used approximately, but multiplayer rating deserves more careful treatment.

Possible systems:

* pairwise outcomes derived from ranking;
* Plackett-Luce models;
* TrueSkill-like systems;
* score-based strength models.

Keep raw game results so rating systems can be changed later.

---

# 39. Strategy extraction

This is one of the project's most interesting research components.

A strong neural agent does not automatically produce understandable strategy.

Therefore strategy extraction should combine several techniques.

---

# 40. Conditional card value

For action \(a\) in state \(s\):

$$
A(s,a) = Q(s,a)-V(s)
$$

or compare with the best alternative:

$$
V(a|s)
=
\mathbb{E}[R | s,a]
-
\max_{a' \neq a}
\mathbb{E}[R | s,a']
$$

Aggregate this over millions of decisions.

This can produce empirical tables such as:

| Context                        | Laboratory value |
| ------------------------------ | ---------------: |
| Generic Age II                 |             +2.8 |
| Already has 2 science symbols  |             +6.1 |
| Glass unavailable              |             -0.7 |
| Babylon wonder                 |             +4.9 |
| Neighbor competing for science |             +3.7 |

These numbers are illustrative; the actual values would come from experiments.

---

# 41. Counterfactual analysis

Take a real state and alter one variable.

Example:

```text
Original state
Laboratory choice probability = 61%

+1 neighbor military
Laboratory = 54%

+2 opponent military
Laboratory = 42%

add one own science symbol
Laboratory = 79%

remove access to glass
Laboratory = 27%
```

This reveals causal sensitivity much more clearly than asking the model to generate an explanation.

---

# 42. Tactical explanations

A tactical explanation system can compare:

```text
chosen action
vs
next-best alternatives
```

and show:

* neural value;
* MCTS value;
* visit count;
* expected score;
* counterfactual outcome.

Example:

```text
Build Laboratory      61% search policy
Build Barracks        18%
Discard card          12%
Build wonder           9%
```

Then evaluate why the ordering changes under perturbations.

---

# 43. Surrogate models

Generate a huge dataset:

```text
state → trained agent action
```

Then train interpretable models:

* decision trees;
* boosted shallow trees;
* sparse linear models;
* rule lists;
* GAMs.

For example, a decision tree might discover:

```text
science_symbols >= 2
    AND age == II
    AND affordable_science_card
        → continue science

otherwise ...
```

The surrogate will not perfectly reproduce the neural policy.

But it may expose understandable approximations to learned strategy.

---

# 44. Strategic archetypes

Analyze complete game trajectories rather than individual decisions.

Potential emergent styles:

```text
science commitment
military pressure
economic engine
wonder rush
blue-card efficiency
denial strategy
flexible opportunism
commercial exploitation
```

Cluster games using behavioral features.

For example:

```text
cards by color
resource purchases
military investment
wonder timing
science commitment timing
coins accumulated
denial actions
fleet behavior
```

Then determine:

* frequency;
* average score;
* best wonders;
* best player counts;
* weaknesses;
* expansion dependencies.

---

# 45. Strategic transitions

A more advanced analysis could identify patterns like:

```text
flexible opening
      ↓
early science pair
      ↓
science commitment
      ↓
manufactured-resource acquisition
      ↓
military abandonment
      ↓
Age III science denial
```

Rather than simply labeling a player "science," this reveals when and why commitments occur.

---

# 46. Representation probing

The neural network's latent representations can be tested for concepts such as:

```text
science commitment
military danger
resource scarcity
economic strength
wonder urgency
neighbor dependence
denial opportunity
```

Train simple probes on internal activations.

If these concepts are linearly decodable, the network may be learning meaningful strategic representations.

---

# 47. Search-tree explanations

An AlphaZero-like agent gives another source of interpretation.

For a decision:

```text
Action             Visits      Value
--------------------------------------
Laboratory          892        0.64
Barracks            211        0.51
Wonder              104        0.47
Discard              31        0.32
```

You can inspect representative future trajectories explaining why Laboratory wins.

That is often more informative than inspecting network weights.

---

# 48. Human strategy guide as an end product

One compelling long-term output would be an empirical strategy guide generated from self-play.

For example:

> With Wonder X under Leaders + Cities, science commitment becomes favorable when two different science symbols are obtained before the middle of Age II and manufactured-resource acquisition cost remains below a certain threshold.

Or:

> Under Armada, early commercial cards gain substantial value when naval advancement produces access to specific rewards.

The important distinction is:

> These should be conclusions derived from simulation statistics, not explanations invented by an LLM.

---

# 49. Hardware strategy

Two environments are available.

## Molab

```text
GPU: RTX Pro 6000
VRAM: 96 GB
CPU: 4 cores
RAM: 32 GB
```

Advantages:

* extremely strong GPU;
* CUDA;
* excellent PyTorch ecosystem;
* large inference batches;
* huge model/replay flexibility.

Primary limitation:

> only four CPU cores for game-tree generation and self-play.

The GPU is probably excessive for the neural model itself.

Feeding it enough search states may be harder than fitting the model.

---

# 50. Local machine

```text
GPU: AMD RX 7800 XT
VRAM: 16 GB
CPU: 6 cores
RAM: 32 GB
```

Advantages:

* unlimited runtime;
* somewhat more CPU capacity;
* local control;
* suitable for engine development;
* useful for continuous self-play.

Disadvantages:

* weaker GPU;
* ROCm rather than CUDA;
* 16 GB VRAM.

But 16 GB is still likely sufficient for this project's neural model.

---

# 51. Recommended initial compute strategy

Initially use Molab for almost everything:

```text
Molab
├── Rust compile
├── simulator
├── PyO3
├── PyTorch
├── training
├── inference
├── evaluation
└── marimo dashboard
```

This keeps the system simple.

Do not introduce distributed infrastructure immediately.

---

# 52. Potential later hybrid setup

If CPU self-play becomes the limiting factor:

```text
LOCAL MACHINE

Rust simulation
MCTS
self-play
       │
       ▼
training samples / replay data
       │
       ▼

MOLAB

RTX Pro 6000
PyTorch training
       │
       ▼
new checkpoint
       │
       └──────────────→ local self-play
```

But only do this when benchmarks justify the additional complexity.

---

# 53. Marimo / Molab workflow

A marimo notebook can serve as the experiment interface while actual logic remains in reusable modules.

The notebook should not contain the entire engine.

Instead:

```text
marimo notebook
│
├── choose checkpoint
├── choose expansions
├── set self-play parameters
├── launch experiment
├── inspect metrics
├── plot training curves
├── compare agents
├── inspect decisions
└── strategy analysis
```

The Rust and Python libraries remain normal source files.

---

# 54. Restartability

Because remote sessions are not permanent, training must be restartable.

Checkpoint:

```python
{
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "generation": generation,
    "training_step": step,
    "replay_metadata": ...,
    "rng_state": ...,
    "config": ...,
}
```

Also preserve:

```text
model architecture version
engine version
ruleset version
content version
Git commit
training configuration
random seeds
```

This makes experiments scientifically reproducible.

---

# 55. Versioning the rules engine

This is important.

Suppose:

```text
engine v0.13
```

contains a scoring bug.

A model trained on 30 million games using that version should not silently be compared with models trained using:

```text
engine v0.14
```

Therefore every replay/training dataset should contain:

```text
engine_version
ruleset_version
content_hash
```

---

# 56. Benchmarking plan

Before doing serious ML, establish engine benchmarks.

Suggested executable:

```bash
cargo run --release --bin benchmark -- \
    --games 1000000 \
    --players 7
```

Measure:

```text
games / second
decisions / second
states / second
memory / game
allocations / game
CPU utilization
```

Later:

```text
MCTS nodes / second
neural states / second
GPU utilization
inference batch size
inference latency
self-play games / hour
training examples / hour
```

---

# 57. Optimization priorities

Optimize in this order:

1. Correctness.
2. Remove obvious allocations.
3. Batch Python crossings.
4. Profile.
5. Optimize hot loops.
6. Improve state layout.
7. Parallelize.
8. SIMD/bit tricks only if justified.

Avoid premature complexity such as:

```text
custom allocators
manual SIMD
unsafe Rust
GPU simulation
```

unless profiling eventually proves them necessary.

---

# 58. Potential compact representations

Later optimizations may include:

```text
bitsets for built cards
small integer IDs
fixed-size arrays
packed resources
precomputed card metadata
precomputed payment possibilities
arena-allocated MCTS nodes
structure-of-arrays batch layouts
```

These should come after a correct implementation exists.

---

# 59. Testing strategy

Testing should have multiple layers.

## Unit tests

Examples:

```text
resource production
discount computation
science scoring
military scoring
coin transfer
wonder stage effects
```

---

## Card tests

For every unusual card:

```text
given state X
when card Y is played
expected effect Z
```

---

## Expansion tests

Test interactions such as:

```text
Cities + Leaders
Armada + Cities
wonder ability + Armada
diplomacy + military
```

---

## Property tests

Examples:

```text
coins never become negative
card cannot appear twice unless rules allow
a player cannot build the same structure twice
every selected card leaves the hand
game always terminates
legal action generator never emits impossible actions
```

---

## Replay tests

Store regression cases:

```text
seed
config
actions
expected result
```

Any discovered bug becomes a permanent regression test.

---

## Differential tests

Compare overlapping functionality with existing independently implemented engines.

---

# 60. Legal/content boundary

The project should distinguish:

```text
game rules / algorithms
```

from:

```text
copyrighted artwork / commercial assets
```

The ML engine does not need original card art.

Prefer machine-readable definitions containing only the information required for simulation.

For example:

```text
card ID
cost
color
effect
player-count availability
age
chain information
```

rather than reproducing commercial visual assets.

---

# 61. Development roadmap

The most important roadmap principle is:

> Build a complete, trusted simulator before building sophisticated AI.

---

# Phase 0 — Project definition

## Objectives

Formalize exactly what is being implemented.

Deliverables:

* repository;
* Cargo workspace;
* Python package skeleton;
* coding conventions;
* ruleset/version format;
* reproducibility conventions.

Define initial target:

```text
Second Edition
Base Game
3–7 players
```

Do not begin with every expansion.

---

# Phase 1 — Core types

Implement:

```text
PlayerId
CardId
WonderId
Age
Turn
Resource
CardColor
ScienceSymbol
Cost
Effect
Direction
```

Also:

```text
GameConfig
GameState
PlayerState
```

Deliverable:

> Types compile and basic state construction is possible.

---

# Phase 2 — Base card/content database

Encode:

* base cards;
* costs;
* colors;
* effects;
* player-count requirements;
* chaining where applicable.

Make definitions data-driven.

Deliverable:

> Game setup produces valid card sets for every supported player count.

---

# Phase 3 — Economy engine

Implement:

```text
resource production
resource choices
neighbor purchasing
discounts
payment enumeration
coin transfer
```

This deserves substantial testing.

Deliverable:

```rust
payment_options(...)
```

returns all legal purchasing schemes.

---

# Phase 4 — Core action engine

Implement:

```text
build card
build wonder
discard
```

including simultaneous action resolution.

Deliverable:

> One complete drafting turn can be simulated correctly.

---

# Phase 5 — Complete base-game lifecycle

Implement:

```text
initial setup
Age I
military resolution
Age II
military resolution
Age III
military resolution
final scoring
```

Deliverable:

> Complete random games terminate correctly.

---

# Phase 6 — Base-game verification

Build:

* unit tests;
* integration tests;
* property tests;
* randomized simulation tests;
* differential tests.

Run:

```text
100 games
1,000 games
100,000 games
1,000,000 games
```

looking for invariants and crashes.

Deliverable:

> Trusted base simulator.

---

# Phase 7 — Performance benchmark

Run optimized release builds.

Measure:

```text
games/sec/core
decisions/sec
memory use
allocation rate
```

Profile.

Only optimize demonstrated bottlenecks.

Deliverable:

> Stable benchmark report.

---

# Phase 8 — Baseline agents

Implement:

```text
RandomAgent
GreedyAgent
HeuristicAgent
```

Build tournament framework.

Deliverable:

```text
agent vs agent evaluation
```

with reproducible statistics.

---

# Phase 9 — Python bindings

Expose through PyO3/maturin:

```python
env.reset()
env.legal_actions()
env.step()
env.observation()
env.result()
```

Then expose batched environments.

Deliverable:

```python
SevenWondersBatch
```

usable directly from PyTorch code.

---

# Phase 10 — ML observation/action specification

Freeze version 1 of:

```text
observation tensor schema
action encoding
legal-action mask
reward representation
```

These should be versioned.

For example:

```text
observation_schema_v1
action_schema_v1
```

Changing these later is acceptable, but checkpoints must specify which schema they use.

---

# Phase 11 — Supervised bootstrap

Before RL, generate games using:

* heuristic agents;
* search agents;
* mixtures.

Train a simple policy to imitate them.

Purpose:

* validate Rust → Python pipeline;
* validate action masks;
* validate model architecture;
* validate training infrastructure.

Strength is secondary.

---

# Phase 12 — Policy/value self-play

Train without MCTS initially.

For example:

```text
policy network
↓
self-play
↓
final outcomes
↓
policy/value updates
```

This establishes how much strategic competence is possible without expensive search.

Deliverable:

> Neural agent clearly outperforms random baseline.

---

# Phase 13 — Neural evaluation suite

Evaluate against:

```text
random
greedy
heuristic
previous checkpoints
```

Track:

```text
score
rank
win rate
wonder-specific performance
seat effects
```

Add persistent experiment logs.

---

# Phase 14 — Search prototype

Implement basic MCTS/search for simplified information assumptions.

Initially it may be acceptable to experiment using perfect information strictly as a research baseline.

This is not the final legitimate-playing agent.

Purpose:

> Determine whether search materially improves playing strength.

---

# Phase 15 — Batched neural MCTS

Implement inference queue:

```text
Rust searches
↓
pending states
↓
batch
↓
GPU
↓
return policy/value
```

Benchmark:

```text
batch size
latency
GPU utilization
nodes/sec
games/hour
```

Deliverable:

> Search can efficiently utilize the RTX Pro 6000.

---

# Phase 16 — Imperfect-information search

Replace omniscient search with legal-information search.

Implement:

```text
hidden-state sampling
belief-consistent determinizations
opponent action sampling
joint action resolution
```

Potentially develop toward ISMCTS.

This is one of the largest research milestones.

---

# Phase 17 — Leaders

Only after base-game engine quality is high.

Add:

```text
leader drafting
leader recruitment
leader effects
leader scoring
```

Architecture should reuse generic effects where possible.

Retrain agents or use curriculum learning.

---

# Phase 18 — Cities

Add:

```text
black cards
debt
diplomacy
new card effects
expanded drafting interactions
```

Cities creates important strategic/interaction complexity and is particularly relevant for multi-agent learning.

---

# Phase 19 — Armada

Add:

```text
fleets
naval advancement
naval interactions
islands/rewards
new costs
new scoring
```

Armada may substantially increase the observation and action spaces.

Do not simply bolt it onto the existing representation without reconsidering the state schema.

---

# Phase 20 — Edifice

Implement as a separate expansion module.

Again verify:

```text
base + Edifice
base + Leaders + Edifice
base + Cities + Edifice
...
```

rather than only testing "everything enabled."

---

# Phase 21 — Legacy expansion support

If desired:

```text
First Edition
├── Babel
└── Great Projects
```

Keep edition compatibility explicit.

Avoid presenting unsupported cross-edition combinations as canonical gameplay.

---

# Phase 22 — Expansion curriculum

Instead of training immediately on arbitrary combinations:

```text
base
↓
base + leaders
↓
base + cities
↓
base + leaders + cities
↓
+ armada
↓
mixed configurations
```

Potential research question:

> Does curriculum training produce a stronger universal policy than training on all expansion combinations from scratch?

---

# Phase 23 — Universal policy

Eventually train a network conditioned on:

```text
edition
enabled expansions
wonder
player count
```

Then a single model could play:

```text
base only
leaders
cities
armada
all supported combinations
```

This is more interesting than maintaining one unrelated model per expansion.

---

# Phase 24 — Interpretability infrastructure

Build a dedicated analytics dataset.

Store sampled decision records from strong agents.

Implement:

```text
card value analysis
counterfactual analysis
policy sensitivity
strategy clustering
trajectory analysis
surrogate models
representation probes
```

This should become its own package rather than miscellaneous notebook code.

---

# Phase 25 — Automated strategy discovery

Build pipelines that search for relationships.

Example:

```text
Feature:
two science symbols by Age II turn 3

Outcome:
+X expected score when continuing science
```

Search for statistically meaningful interactions involving:

```text
wonder
seat
neighbor economy
military position
resource availability
player count
expansion configuration
```

---

# Phase 26 — Strategy report generator

Eventually automatically generate structured empirical reports such as:

```text
Science strategy
├── commitment thresholds
├── resource requirements
├── neighbor conditions
├── wonder synergies
├── denial value
├── expansion effects
└── failure cases
```

This can become one of the project's main outputs.

---

# 62. Suggested first neural model

Start deliberately small.

Example:

```text
Embedding dimension: 128
Transformer layers: 4
Attention heads: 4–8
MLP width: 512
Policy head
Value head
```

This might be only a few million parameters.

Benchmark inference speed before increasing capacity.

---

# 63. Action representation

One challenge is that legal actions vary.

Potentially encode actions as combinations:

```text
action type
card
payment
wonder stage
expansion-specific target
```

Rather than create an enormous flat action space, a structured policy may eventually be useful.

Initially, however, a fixed maximum action space plus mask may be simpler.

For each observation:

```python
logits = model(obs)
logits[~legal_mask] = -inf
policy = softmax(logits)
```

---

# 64. Payment-action explosion

A card may sometimes be playable with multiple purchase combinations.

If every payment is a separate action, branching can grow.

Possible solution:

### Version 1

Treat each strategically distinct payment as a separate action.

This guarantees correctness.

### Later

Factor the policy:

```text
choose card/action
       ↓
choose payment plan
```

if profiling shows action-space size becoming problematic.

---

# 65. Neural input symmetry

Player rotation provides a useful symmetry.

The acting player can always be encoded as:

```text
self = position 0
left neighbor = -1
right neighbor = +1
...
```

rather than absolute seat IDs.

This may improve generalization.

The game has directional effects, so left and right cannot simply be merged.

---

# 66. Variable player counts

The network needs to handle 3–7 players.

Potential approaches:

* fixed slots with masks;
* set/transformer representation of players;
* neighbor-focused representation plus global table features.

A transformer naturally accommodates variable numbers of entities.

---

# 67. Self-play populations

Do not always have seven identical copies of the newest checkpoint play each other.

Eventually maintain a population:

```text
current model
recent checkpoints
older checkpoints
heuristic bots
specialized agents
```

This can reduce strategic collapse and exploit cycles.

For example:

```text
Agent A beats B
B beats C
C beats A
```

A diverse training population may produce more robust strategies.

---

# 68. Exploration

Early self-play needs exploration.

Possibilities:

* policy temperature;
* Dirichlet noise for search priors;
* stochastic opponent sampling;
* random wonder allocation;
* randomized expansion configurations.

Exploration should generally decrease as positions become more mature.

---

# 69. What success looks like

Several success levels can be defined.

## Level 1 — Valid simulator

```text
complete base game
no known rules bugs
millions of random games stable
```

---

## Level 2 — Fast simulator

```text
large-scale simulation feasible
batch API working
```

---

## Level 3 — Competent agent

```text
beats heuristic baseline
```

---

## Level 4 — Strong self-play agent

```text
consistently improves against previous checkpoints
```

---

## Level 5 — Search-enhanced agent

```text
MCTS/search produces measurable improvement
```

---

## Level 6 — Expansion-general agent

```text
strong across multiple expansion configurations
```

---

## Level 7 — Strategic research platform

Produces reliable conclusions about:

```text
card values
strategic commitments
counterfactual choices
wonder-specific strategies
expansion effects
```

At this point the project has become considerably more interesting than simply a game-playing bot.

---

# 70. Main technical risks

## Risk 1: Rules bugs

Most dangerous risk.

Mitigation:

```text
testing
differential testing
deterministic replay
versioned engine
```

---

## Risk 2: Prematurely building all expansions

This multiplies complexity before the core is trusted.

Mitigation:

> Architect for expansions, but implement sequentially.

---

## Risk 3: Search complexity

Seven-player simultaneous imperfect-information MCTS can explode.

Mitigation:

```text
strong policy priors
small search budgets
opponent policy sampling
batched inference
progressive search sophistication
```

---

## Risk 4: CPU bottleneck

The Molab machine only has a few CPU cores.

Mitigation:

```text
Rust simulation
batching
efficient trees
profiling
local self-play if necessary
```

---

## Risk 5: GPU under-utilization

A small network may leave the RTX Pro 6000 mostly idle.

This is not inherently bad.

Do not make the network larger just to increase GPU utilization.

Instead improve:

```text
inference batching
number of simultaneous search trees
```

---

## Risk 6: RL instability

Multi-agent self-play is often unstable.

Potential mitigations:

```text
checkpoint populations
league training
careful evaluation
replay mixing
curriculum
```

---

## Risk 7: False strategic explanations

A language model can easily invent plausible-sounding explanations.

Mitigation:

> Strategy claims should be generated from quantitative experiments first.

An LLM may summarize findings after the statistics exist.

---

# 71. Things not to build initially

Avoid spending time initially on:

```text
graphical game client
multiplayer server
mobile application
website
huge neural network
distributed cluster
custom CUDA kernels
GPU-based game simulation
perfect generic rules DSL
all expansions simultaneously
LLM-generated explanations
```

None are required to answer the core research questions.

---

# 72. Immediate implementation sequence

If beginning development now, the next work should be approximately:

## Step 1

Create Rust workspace.

## Step 2

Define core IDs/enums.

## Step 3

Define `GameConfig`.

## Step 4

Define base card data.

## Step 5

Implement resource production.

## Step 6

Implement payment enumeration.

## Step 7

Implement action generation.

## Step 8

Implement simultaneous resolution.

## Step 9

Implement full Ages I–III.

## Step 10

Implement final scoring.

## Step 11

Build random agent.

## Step 12

Simulate one million games.

## Step 13

Fix every invariant violation.

## Step 14

Benchmark release build.

## Step 15

Build heuristic agent.

## Step 16

Add Python bindings.

## Step 17

Create first marimo evaluation notebook.

## Step 18

Train small supervised policy.

## Step 19

Train policy/value self-play agent.

## Step 20

Only then begin MCTS.

---

# 73. Suggested first repository milestone

A good first serious milestone would be:

> **`v0.1 — Verified Base Simulator`**

Requirements:

```text
[ ] Second-edition base game implemented
[ ] 3–7 players
[ ] complete deck generation
[ ] resources
[ ] commerce
[ ] card chaining
[ ] wonders
[ ] military
[ ] science
[ ] all scoring
[ ] simultaneous actions
[ ] deterministic RNG
[ ] random agent
[ ] heuristic agent
[ ] unit tests
[ ] property tests
[ ] regression tests
[ ] 1M random games without failure
[ ] benchmark executable
```

No neural network required.

That would already be a substantial project milestone.

---

# 74. Second milestone

> **`v0.2 — ML Environment`**

```text
[ ] PyO3 bindings
[ ] maturin package
[ ] observation schema v1
[ ] action schema v1
[ ] legal action masks
[ ] batch simulator
[ ] PyTorch Dataset integration
[ ] marimo benchmark notebook
[ ] experiment logging
```

---

# 75. Third milestone

> **`v0.3 — Self-Play Agent`**

```text
[ ] policy/value model
[ ] replay buffer
[ ] self-play generation
[ ] checkpointing
[ ] evaluation tournament
[ ] model-vs-heuristic benchmarks
[ ] reproducible training runs
```

---

# 76. Fourth milestone

> **`v0.4 — Neural Search`**

```text
[ ] MCTS
[ ] batched inference server
[ ] policy priors
[ ] value backup
[ ] search telemetry
[ ] policy-only vs search comparison
```

---

# 77. Fifth milestone

> **`v0.5 — Imperfect Information`**

```text
[ ] hidden-state sampling
[ ] information-safe search
[ ] simultaneous opponent policy model
[ ] ISMCTS-like search
[ ] information-leakage tests
```

---

# 78. Later milestones

```text
v0.6 Leaders
v0.7 Cities
v0.8 Armada
v0.9 Edifice
v0.10 mixed-expansion curriculum
v0.11 universal agent
v0.12 interpretability suite
v1.0 strategic research platform
```

Version numbering obviously does not need to follow this literally; it is a useful conceptual sequence.

---

# 79. Benchmark questions to answer early

Before making architectural optimizations, measure:

1. How many random games per second can one Rust core simulate?
2. How many with seven players?
3. How much slower are Leaders/Cities/Armada?
4. How much time is payment enumeration consuming?
5. What percentage of simulation time is allocating memory?
6. How many search nodes/sec can four cores produce?
7. What neural batch size maximizes throughput?
8. At what point does GPU inference become the bottleneck?
9. At what point does CPU tree search become the bottleneck?
10. Does MCTS meaningfully outperform policy-only play?

The answers should drive architecture.

---

# 80. Key research questions

The project could eventually investigate several genuinely interesting questions.

### Strategy

How early should an agent commit to science?

How context-dependent is card value?

When should military be abandoned?

How much is denial worth?

When should resources be bought versus produced?

---

### Multi-agent behavior

Does an optimal agent intentionally strengthen one neighbor to harm another?

How much does seating position matter?

Can agents learn implicit cooperation or kingmaking-like behavior?

How should rational agents behave when first place is unlikely?

---

### Search

How useful is MCTS in 7 Wonders?

How much search is required?

Does belief-state search outperform policy-only reasoning?

---

### Interpretability

Do human-recognizable strategies emerge naturally?

Can a small decision tree reproduce much of the policy?

Can latent representations predict concepts like "science commitment"?

---

### Generalization

Can one model play every wonder?

Can one model play 3–7 players?

Can one model generalize between expansion combinations?

Does expansion curriculum improve generalization?

---

# 81. Final architectural recommendation

The overall system should converge toward:

```text
                       ┌────────────────────┐
                       │      MARIMO        │
                       │ experiments / UI   │
                       └─────────┬──────────┘
                                 │
                       ┌─────────▼──────────┐
                       │      PYTHON        │
                       │                    │
                       │ PyTorch            │
                       │ training           │
                       │ analytics          │
                       │ interpretability   │
                       └─────────┬──────────┘
                                 │
                           PyO3 / maturin
                                 │
               ┌─────────────────▼─────────────────┐
               │                RUST                │
               │                                    │
               │ game engine                        │
               │ legal actions                      │
               │ observations                       │
               │ batched simulation                 │
               │ deterministic replay               │
               │ MCTS / ISMCTS                      │
               │ self-play                          │
               └─────────────────┬─────────────────┘
                                 │
                           inference batches
                                 │
                  ┌──────────────▼──────────────┐
                  │       RTX PRO 6000          │
                  │                             │
                  │ policy/value inference      │
                  │ training                    │
                  └─────────────────────────────┘
```

The central architectural boundary should remain:

> **Rust owns game semantics. Python owns learning and analysis.**

---

# 82. Core conclusions from the entire discussion

The decisions I would currently treat as settled are:

1. **Build the game engine from scratch in Rust.**
2. **Use existing C++ implementations as references and differential-testing oracles rather than ports.**
3. **Architect for every expansion from day one, but implement expansions incrementally.**
4. **Keep edition-specific content explicit rather than blindly combining all expansion material.**
5. **Make ordinary card behavior data-driven.**
6. **Allow explicit implementations for genuinely unusual effects.**
7. **Make simultaneous decisions a fundamental engine primitive.**
8. **Separate complete game state from player-visible observations.**
9. **Make every simulation deterministic and replayable.**
10. **Keep the simulator independent from ML frameworks.**
11. **Use PyO3/maturin to connect Rust to Python.**
12. **Use Python + PyTorch for the neural network.**
13. **Use a relatively small structured network initially, likely transformer-like.**
14. **Do not assume a huge neural model is beneficial just because 96 GB VRAM is available.**
15. **Start with random and heuristic agents.**
16. **Then build policy/value self-play without MCTS.**
17. **Measure whether search actually helps before investing heavily in it.**
18. **If adding search, batch neural inference aggressively.**
19. **Do not implement vanilla AlphaZero literally.**
20. **Adapt the search to multiplayer, hidden information, and simultaneous actions.**
21. **Eventually investigate ISMCTS/belief-state approaches.**
22. **Use Molab initially because CUDA + RTX Pro 6000 makes ML development straightforward.**
23. **Expect the four Molab CPU cores, rather than 96 GB VRAM, to become the main compute constraint.**
24. **Use the local machine later for continuous self-play if runtime or CPU availability becomes limiting.**
25. **Make checkpointing and resumability fundamental.**
26. **Version engine rules alongside model checkpoints and replay data.**
27. **Store rich decision telemetry during self-play.**
28. **Treat strategy extraction as a primary research objective, not an afterthought.**
29. **Use counterfactuals, action values, trajectory clustering, surrogate models, search statistics, and representation probing to discover strategy.**
30. **Ultimately aim not merely for a strong bot, but for an empirical machine-generated theory of 7 Wonders strategy.**

The last point is what makes the project substantially more interesting than a conventional board-game implementation. The simulator and AlphaZero-like system are infrastructure; the potentially novel output is being able to ask the trained population questions about **why particular strategies work, when they stop working, how expansions alter strategic incentives, and which human heuristics are actually supported by large-scale self-play.**
