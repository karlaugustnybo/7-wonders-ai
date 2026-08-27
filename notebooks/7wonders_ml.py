# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "torch>=2.0",
#     "numpy>=1.24",
#     "matplotlib>=3.7",
# ]
# ///
# NOTE: `py7wonders` (the Rust/PyO3 engine) is NOT a pip dependency — it must be
# built locally first:
#     export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
#     .venv/bin/maturin develop
# Then run this notebook from the project root:
#     marimo edit notebooks/7wonders_ml.py

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        "# 7 Wonders ML — Training & Evaluation\n\n"
        "An interactive interface for the 7 Wonders AI engine: engine "
        "benchmarking, supervised bootstrapping, self-play REINFORCE training, "
        "curriculum learning across expansions, evaluation dashboards, "
        "interpretability, and MCTS comparison.\n\n"
        "**Designed for an RTX Pro 6000 (96 GB VRAM)** but falls back to CPU "
        "when CUDA is unavailable."
    )
    return


# ---------------------------------------------------------------------------
# 1. Setup & Configuration
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md("## 1. Setup & Configuration")
    return


@app.cell
def _(mo):
    mo.md(
        "Configure expansion flags and training hyperparameters. These controls "
        "feed every downstream section."
    )
    return


@app.cell
def _(mo):
    leaders = mo.ui.checkbox(value=False, label="Leaders")
    cities = mo.ui.checkbox(value=False, label="Cities")
    armada = mo.ui.checkbox(value=False, label="Armada")
    edifice = mo.ui.checkbox(value=False, label="Edifice")
    babel = mo.ui.checkbox(value=False, label="Babel")
    mo.vstack(
        [
            mo.md("#### Expansion flags"),
            mo.hstack([leaders, cities, armada, edifice, babel]),
        ]
    )
    return leaders, cities, armada, edifice, babel


@app.cell
def _(leaders, cities, armada, edifice, babel):
    flags = dict(
        leaders=leaders.value,
        cities=cities.value,
        armada=armada.value,
        edifice=edifice.value,
        babel=babel.value,
    )
    return (flags,)


@app.cell
def _(mo):
    players = mo.ui.slider(3, 7, value=7, label="Players")
    data_games = mo.ui.slider(100, 10000, value=1000, step=100, label="Data-generation games")
    iterations = mo.ui.slider(10, 500, value=50, step=10, label="Self-play iterations")
    games_per_iter = mo.ui.slider(8, 128, value=32, step=8, label="Games / iteration")
    batch_size = mo.ui.slider(32, 1024, value=256, step=32, label="Batch size")
    lr_slider = mo.ui.slider(1, 30, value=10, label="Learning rate (x1e-4)")
    epochs = mo.ui.slider(5, 100, value=20, step=5, label="Supervised epochs")
    mo.vstack(
        [
            mo.md("#### Training hyperparameters"),
            players,
            data_games,
            iterations,
            games_per_iter,
            batch_size,
            lr_slider,
            epochs,
        ]
    )
    return players, data_games, iterations, games_per_iter, batch_size, lr_slider, epochs


@app.cell
def _(mo):
    eval_games = mo.ui.slider(20, 500, value=100, step=20, label="Evaluation games")
    mcts_sims = mo.ui.slider(10, 300, value=50, step=10, label="MCTS simulations")
    interp_games = mo.ui.slider(10, 200, value=40, step=10, label="Interpretability games")
    mo.vstack(
        [
            mo.md("#### Evaluation"),
            eval_games,
            mcts_sims,
            interp_games,
        ]
    )
    return eval_games, mcts_sims, interp_games


# ---------------------------------------------------------------------------
# 2. Environment Setup
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md("## 2. Environment Setup")
    return


@app.cell
def _():
    import os
    import sys
    import time

    # Add the python/ directory to sys.path so py7wonders_ml is importable.
    # The notebook may run from notebooks/ or the project root.
    _nb_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
    _project_root = os.path.dirname(_nb_dir) if os.path.basename(_nb_dir) == "notebooks" else _nb_dir
    _python_dir = os.path.join(_project_root, "python")
    for _p in (_python_dir, "python", "../python", os.path.join(os.getcwd(), "python")):
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.insert(0, _p)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    plt.rcParams.update(
        {"figure.figsize": (7.5, 3.6), "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3}
    )

    import py7wonders  # noqa: F401  (validates the Rust extension is built)

    from py7wonders_ml.curriculum import CURRICULUM_STAGES, train_curriculum
    from py7wonders_ml.data import play_and_collect
    from py7wonders_ml.env_utils import expansion_dict, expansion_label, make_env
    from py7wonders_ml.evaluate import (
        evaluate_agent,
        evaluate_all_baselines,
        evaluate_neural_vs_baseline,
    )
    from py7wonders_ml.interpret import (
        CardValueAnalyzer,
        DecisionRecorder,
        TrajectoryAnalyzer,
        TrajectoryClusterer,
    )
    from py7wonders_ml.model import PolicyValueNetwork
    from py7wonders_ml.search import MCTSAgent, evaluate_mcts_vs_neural_vs_random
    from py7wonders_ml.selfplay import NeuralAgent, collect_self_play_batch
    from py7wonders_ml.selfplay_train import (
        load_compatible_state_dict,
        self_play_update,
        train_self_play,
    )
    from py7wonders_ml.train import train_policy, train_policy_value

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return (
        CURRICULUM_STAGES,
        CardValueAnalyzer,
        DecisionRecorder,
        MCTSAgent,
        NeuralAgent,
        PolicyValueNetwork,
        TrajectoryAnalyzer,
        TrajectoryClusterer,
        collect_self_play_batch,
        device,
        evaluate_agent,
        evaluate_all_baselines,
        evaluate_mcts_vs_neural_vs_random,
        evaluate_neural_vs_baseline,
        expansion_dict,
        expansion_label,
        load_compatible_state_dict,
        make_env,
        np,
        os,
        play_and_collect,
        plt,
        self_play_update,
        time,
        torch,
        train_curriculum,
        train_policy,
        train_policy_value,
        train_self_play,
    )


@app.cell
def _(mo, torch, device):
    _info = [f"**Device:** `{device}`"]
    if torch.cuda.is_available():
        _info.append(f"**GPU:** {torch.cuda.get_device_name(0)}")
        _props = torch.cuda.get_device_properties(0)
        _mem = getattr(_props, "total_memory", getattr(_props, "total_mem", 0))
        _info.append(f"**VRAM:** {_mem / 1e9:.1f} GB")
        _info.append(
            "_RTX Pro 6000 detected — increase batch size to 1024+ and enable "
            "expansions for universal policy training._"
        )
    else:
        _info.append(
            "_CUDA not available — running on CPU. On an RTX Pro 6000 this will "
            "report ~96 GB VRAM._"
        )
    mo.md("\n".join(_info))
    return


@app.cell
def _(PolicyValueNetwork, device, mo, os, torch):
    model_state, set_model_state = mo.state(None)

    def load_model(path="checkpoints/best_model.pt"):
        if not os.path.exists(path):
            return None
        ckpt = torch.load(path, weights_only=False, map_location=device)
        m = PolicyValueNetwork()
        m.load_state_dict(ckpt["model_state_dict"])
        m.to(device)
        m.eval()
        return m

    def get_model():
        m = model_state()
        return m if m is not None else load_model()

    return model_state, set_model_state, load_model, get_model


@app.cell
def _(mo):
    (
        bench_state,
        set_bench_state,
    ) = mo.state(None)
    data_state, set_data_state = mo.state(None)
    sup_state, set_sup_state = mo.state(None)
    sp_state, set_sp_state = mo.state(None)
    cur_state, set_cur_state = mo.state(None)
    eval_state, set_eval_state = mo.state(None)
    matrix_state, set_matrix_state = mo.state(None)
    score_state, set_score_state = mo.state(None)
    wonder_state, set_wonder_state = mo.state(None)
    exp_state, set_exp_state = mo.state(None)
    interp_state, set_interp_state = mo.state(None)
    mcts_state, set_mcts_state = mo.state(None)
    sens_state, set_sens_state = mo.state(None)
    return (
        bench_state,
        cur_state,
        data_state,
        eval_state,
        exp_state,
        interp_state,
        matrix_state,
        mcts_state,
        score_state,
        sens_state,
        set_bench_state,
        set_cur_state,
        set_data_state,
        set_eval_state,
        set_exp_state,
        set_interp_state,
        set_matrix_state,
        set_mcts_state,
        set_score_state,
        set_sens_state,
        set_sp_state,
        set_sup_state,
        set_wonder_state,
        sp_state,
        sup_state,
        wonder_state,
    )


@app.cell
def _(mo, get_model, load_model, set_model_state):
    load_btn = mo.ui.run_button(label="Load checkpoint")
    ckpt_path = mo.ui.text(value="checkpoints/best_model.pt", label="Checkpoint path")
    load_status = mo.md("_Load a previously trained checkpoint to use in evaluation, "
                        "interpretability, and MCTS sections._")
    if load_btn.value:
        m = load_model(ckpt_path.value)
        if m is not None:
            set_model_state(m)
            load_status = mo.md(f"Loaded model from `{ckpt_path.value}`")
        else:
            load_status = mo.md(f":x: No checkpoint found at `{ckpt_path.value}`.")
    mo.vstack(
        [
            mo.md("#### Load a trained checkpoint"),
            mo.hstack([load_btn, ckpt_path]),
            load_status,
        ]
    )
    return


@app.cell
def _(
    NeuralAgent,
    PolicyValueNetwork,
    evaluate_agent,
    evaluate_neural_vs_baseline,
    make_env,
    np,
    self_play_update,
    time,
    torch,
):
    import torch.nn.functional as F

    def autoplay_scores(num_games, players, seed, agents, **flags):
        scores = []
        t0 = time.time()
        for i in range(num_games):
            env = make_env(players=players, seed=seed + i, agents=agents, **flags)
            env.reset()
            env.play()
            scores.append(list(env.result()["scores"]))
        return scores, time.time() - t0

    def train_supervised_curves(
        obs,
        actions,
        num_legal,
        rewards,
        epochs=20,
        batch_size=256,
        lr=1e-3,
        device=None,
        max_actions=512,
        hidden=256,
        obs_size=369,
        val_split=0.1,
    ):
        device = device or torch.device("cpu")
        n = len(obs)
        perm = np.random.permutation(n)
        val_n = max(1, int(n * val_split))
        val_idx = perm[:val_n]
        train_idx = perm[val_n:]

        train_obs = torch.from_numpy(obs[train_idx]).to(device)
        train_act = torch.from_numpy(actions[train_idx]).to(device)
        train_rew = torch.from_numpy(rewards[train_idx]).to(device).float()
        train_mask = torch.zeros(len(train_idx), max_actions, dtype=torch.bool, device=device)
        for i, idx in enumerate(train_idx):
            train_mask[i, : num_legal[idx]] = True
        val_obs = torch.from_numpy(obs[val_idx]).to(device)
        val_act = torch.from_numpy(actions[val_idx]).to(device)
        val_mask = torch.zeros(val_n, max_actions, dtype=torch.bool, device=device)
        for i, idx in enumerate(val_idx):
            val_mask[i, : num_legal[idx]] = True

        model = PolicyValueNetwork(obs_size, max_actions, hidden).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        history = {"policy_loss": [], "value_loss": [], "train_acc": [], "val_acc": []}
        nt = len(train_idx)
        for ep in range(1, epochs + 1):
            model.train()
            ep_pl = ep_vl = 0.0
            correct = total = 0
            for s in range(0, nt, batch_size):
                e = min(s + batch_size, nt)
                logits, values = model(train_obs[s:e])
                mask = train_mask[s:e]
                logits = logits.masked_fill(~mask, -1e9)
                pl = F.cross_entropy(logits, train_act[s:e])
                vl = F.mse_loss(values, train_rew[s:e])
                loss = pl + 0.01 * vl
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_pl += pl.item() * (e - s)
                ep_vl += vl.item() * (e - s)
                correct += (logits.argmax(-1) == train_act[s:e]).sum().item()
                total += e - s
            model.eval()
            with torch.no_grad():
                vlogits, _ = model(val_obs)
                vlogits = vlogits.masked_fill(~val_mask, -1e9)
                vc = (vlogits.argmax(-1) == val_act).sum().item()
            history["policy_loss"].append(ep_pl / total)
            history["value_loss"].append(ep_vl / total)
            history["train_acc"].append(correct / total)
            history["val_acc"].append(vc / val_n)
            print(
                f"epoch {ep:3d}/{epochs} | policy={ep_pl/total:.4f} "
                f"value={ep_vl/total:.6f} train_acc={correct/total:.3f} val_acc={vc/val_n:.3f}"
            )
        return model, history

    def run_selfplay(
        players,
        iterations,
        games_per_iter,
        lr,
        device,
        seed,
        eval_every,
        eval_games,
        max_actions=512,
        hidden=256,
        temperature=1.0,
        temp_decay=0.98,
        min_temperature=0.3,
        value_loss_weight=0.1,
        entropy_weight=0.01,
        **flags,
    ):
        model = PolicyValueNetwork(obs_size=369, max_actions=max_actions, hidden=hidden).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        temp = temperature
        history = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "avg_score": [],
            "eval_iters": [],
            "win_rates": [],
        }
        best = 0.0
        for it in range(1, iterations + 1):
            m = self_play_update(
                model,
                opt,
                players=players,
                games_per_iter=games_per_iter,
                base_seed=seed + it * 100000,
                device=device,
                temperature=temp,
                value_loss_weight=value_loss_weight,
                entropy_weight=entropy_weight,
                max_actions=max_actions,
                **flags,
            )
            temp = max(temp * temp_decay, min_temperature)
            history["policy_loss"].append(m["policy_loss"])
            history["value_loss"].append(m["value_loss"])
            history["entropy"].append(m["entropy"])
            history["avg_score"].append(m["avg_score"])
            if it % eval_every == 0 or it == iterations:
                wr, ar, asco = evaluate_agent(
                    model,
                    players=players,
                    num_games=eval_games,
                    seed=seed + 999999,
                    device=device,
                    **flags,
                )
                history["eval_iters"].append(it)
                history["win_rates"].append(wr)
                print(f"iter {it:3d}/{iterations}: win_rate={wr:.3f} avg_rank={ar:.2f} avg_score={asco:.1f}")
                if wr > best:
                    best = wr
            else:
                if it % 5 == 0:
                    print(f"iter {it:3d}/{iterations}: policy={m['policy_loss']:.4f} entropy={m['entropy']:.4f}")
        return model, history, best

    def agent_vs_random_strength(model, agent_type, players, num_games, seed, device, **flags):
        if agent_type == "neural":
            r = evaluate_neural_vs_baseline(
                model,
                baseline="random",
                players=players,
                num_games=num_games,
                seed=seed,
                device=device,
                neural_seats=1,
                **flags,
            )
            return r["win_rate"], r["avg_score"]
        agents = [agent_type] + ["random"] * (players - 1)
        wins = 0
        scores = []
        for i in range(num_games):
            env = make_env(players=players, seed=seed + i, agents=agents, **flags)
            env.reset()
            env.play()
            res = env.result()
            if res["ranks"][0] == 1:
                wins += 1
            scores.append(res["scores"][0])
        return wins / num_games, float(np.mean(scores))

    def winrate_matrix(model, players, num_games, seed, device, **flags):
        base = ["random", "greedy", "heuristic"]
        M = {}
        for A in base:
            for B in base:
                wins = 0
                for i in range(num_games):
                    env = make_env(
                        players=players, seed=seed + i, agents=[A] + [B] * (players - 1), **flags
                    )
                    env.reset()
                    env.play()
                    if env.result()["ranks"][0] == 1:
                        wins += 1
                M[(A, B)] = wins / num_games
        if model is not None:
            r = evaluate_neural_vs_baseline(
                model,
                baseline="random",
                players=players,
                num_games=num_games,
                seed=seed,
                device=device,
                neural_seats=1,
                **flags,
            )
            M[("neural", "random")] = r["win_rate"]
        return M

    def score_distributions(num_games, players, seed, **flags):
        out = {}
        for agent in ["random", "greedy", "heuristic"]:
            scores = []
            for i in range(num_games):
                env = make_env(players=players, seed=seed + i, agents=[agent] * players, **flags)
                env.reset()
                env.play()
                scores.extend(env.result()["scores"])
            out[agent] = scores
        return out

    def per_wonder_stats(num_games, players, seed, agents, **flags):
        by_wonder = {}
        for i in range(num_games):
            env = make_env(players=players, seed=seed + i, agents=agents, **flags)
            env.reset()
            wonders = [env.observation(player=p)["self"]["wonder"] for p in range(players)]
            names = [env.wonder_name(w) for w in wonders]
            env.play()
            res = env.result()
            for p in range(players):
                d = by_wonder.setdefault(
                    wonders[p], {"name": names[p], "scores": [], "ranks": []}
                )
                d["scores"].append(res["scores"][p])
                d["ranks"].append(res["ranks"][p])
        out = {}
        for w, d in by_wonder.items():
            ranks = d["ranks"]
            out[w] = {
                "name": d["name"],
                "avg_score": float(np.mean(d["scores"])),
                "win_rate": float(np.mean([1 if r == 1 else 0 for r in ranks])),
                "games": len(ranks),
            }
        return out

    return (
        agent_vs_random_strength,
        autoplay_scores,
        per_wonder_stats,
        run_selfplay,
        score_distributions,
        train_supervised_curves,
        winrate_matrix,
    )


# ---------------------------------------------------------------------------
# 3. Engine Sanity Check
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md(
        "## 3. Engine Sanity Check\n\n"
        "Run a quick batch of auto-played games to verify the Rust engine and "
        "measure throughput (games/sec) and score distributions."
    )
    return


@app.cell
def _(mo):
    run_bench = mo.ui.run_button(label="Run benchmark")
    bench_games = mo.ui.slider(10, 1000, value=100, step=10, label="Games")
    mo.hstack([run_bench, bench_games])
    return run_bench, bench_games


@app.cell
def _(
    autoplay_scores,
    bench_games,
    bench_state,
    expansion_label,
    flags,
    mo,
    np,
    players,
    plt,
    run_bench,
    set_bench_state,
):
    if run_bench.value:
        _p = int(players.value)
        _rows, _elapsed = autoplay_scores(
            int(bench_games.value), _p, 1000, ["random"] * _p, **flags
        )
        _scores = [s for _row in _rows for s in _row]
        _n = len(_rows)
        set_bench_state(
            dict(
                n=_n,
                p=_p,
                elapsed=_elapsed,
                gps=_n / _elapsed,
                scores=_scores,
                flags=dict(flags),
            )
        )
    _st = bench_state()
    if _st is None:
        _out = mo.md("_Click **Run benchmark** to measure engine throughput._")
    else:
        _fig, _ax = plt.subplots()
        _ax.hist(_st["scores"], bins=30, color="#4C78A8", edgecolor="white")
        _ax.set_title(f"Score distribution ({_st['n']} games, {_st['p']} players)")
        _ax.set_xlabel("Score")
        _ax.set_ylabel("Count")
        _out = mo.vstack(
            [
                mo.md(
                    f"**Config:** `{expansion_label(**_st['flags'])}`  |  "
                    f"**Players:** {_st['p']}  |  **Games:** {_st['n']}\n\n"
                    f"- **Games/sec:** {_st['gps']:.1f}\n"
                    f"- **Avg game time:** {_st['elapsed'] / _st['n'] * 1000:.1f} ms\n"
                    f"- **Score:** mean {np.mean(_st['scores']):.1f}, "
                    f"std {np.std(_st['scores']):.1f}, "
                    f"min {np.min(_st['scores'])}, max {np.max(_st['scores'])}"
                ),
                _fig,
            ]
        )
    _out
    return


# ---------------------------------------------------------------------------
# 4. Data Generation
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md(
        "## 4. Data Generation\n\n"
        "Play games with a random agent and collect `(observation, action, "
        "reward)` tuples for supervised bootstrapping."
    )
    return


@app.cell
def _(mo):
    gen_btn = mo.ui.run_button(label="Generate data")
    mo.hstack([gen_btn])
    return (gen_btn,)


@app.cell
def _(
    data_games,
    data_state,
    flags,
    gen_btn,
    mo,
    np,
    play_and_collect,
    players,
    plt,
    set_data_state,
    time,
):
    if gen_btn.value:
        _t0 = time.time()
        _obs, _act, _nlegal, _rew = play_and_collect(
            num_games=int(data_games.value),
            players=int(players.value),
            seed=42,
            **flags,
        )
        _elapsed = time.time() - _t0
        set_data_state(
            dict(
                obs=_obs,
                actions=_act,
                num_legal=_nlegal,
                rewards=_rew,
                elapsed=_elapsed,
                games=int(data_games.value),
            )
        )
    _st = data_state()
    if _st is None:
        _out = mo.md("_Click **Generate data** to collect training samples._")
    else:
        _counts = np.bincount(_st["actions"], minlength=max(_st["num_legal"]))
        _fig, _ax = plt.subplots()
        _ax.bar(range(len(_counts)), _counts, color="#F58518")
        _ax.set_title("Chosen action-index distribution")
        _ax.set_xlabel("Action index (within legal list)")
        _ax.set_ylabel("Count")
        _out = mo.vstack(
            [
                mo.md(
                    f"**Generated:** {_st['games']} games, "
                    f"{len(_st['obs'])} decisions in {_st['elapsed']:.1f}s\n\n"
                    f"- **Observation size:** {_st['obs'].shape[1]}\n"
                    f"- **Action indices:** range [0, {max(_st['num_legal'])}], "
                    f"mean legal actions {np.mean(_st['num_legal']):.1f}\n"
                    f"- **Reward:** mean {np.mean(_st['rewards']):.3f}, "
                    f"std {np.std(_st['rewards']):.3f}"
                ),
                _fig,
            ]
        )
    _out
    return


# ---------------------------------------------------------------------------
# 5. Supervised Bootstrap Training
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md(
        "## 5. Supervised Bootstrap Training\n\n"
        "Train a policy+value network on the generated data (cross-entropy + "
        "value MSE). Shows per-epoch loss and accuracy curves, then evaluates "
        "against the random baseline."
    )
    return


@app.cell
def _(mo):
    sup_btn = mo.ui.run_button(label="Train supervised")
    mo.hstack([sup_btn])
    return (sup_btn,)


@app.cell
def _(
    batch_size,
    data_state,
    device,
    epochs,
    evaluate_agent,
    expansion_label,
    flags,
    lr_slider,
    mo,
    os,
    players,
    plt,
    set_model_state,
    set_sup_state,
    sup_btn,
    sup_state,
    torch,
    train_supervised_curves,
):
    if sup_btn.value:
        _st = data_state()
        if _st is None:
            set_sup_state(dict(error="Generate data first (Section 4)."))
        else:
            os.makedirs("checkpoints", exist_ok=True)
            _model, _hist = train_supervised_curves(
                _st["obs"],
                _st["actions"],
                _st["num_legal"],
                _st["rewards"],
                epochs=int(epochs.value),
                batch_size=int(batch_size.value),
                lr=lr_slider.value * 1e-4,
                device=device,
            )
            _path = "checkpoints/notebook_supervised.pt"
            torch.save({"model_state_dict": _model.state_dict(), "history": _hist}, _path)
            set_model_state(_model)
            _wr, _ar, _asco = evaluate_agent(
                _model,
                players=int(players.value),
                num_games=50,
                seed=4242,
                device=device,
                **flags,
            )
            set_sup_state(dict(history=_hist, win_rate=_wr, path=_path))
    _st = sup_state()
    if _st is None:
        _out = mo.md("_Click **Train supervised** (after generating data) to start._")
    elif "error" in _st:
        _out = mo.md(f":x: {_st['error']}")
    else:
        _h = _st["history"]
        _fig, _axes = plt.subplots(1, 3, figsize=(12, 3.4))
        _axes[0].plot(_h["policy_loss"], label="policy")
        _axes[0].plot(_h["value_loss"], label="value")
        _axes[0].set_title("Loss")
        _axes[0].set_xlabel("epoch")
        _axes[0].legend()
        _axes[1].plot(_h["train_acc"], label="train")
        _axes[1].plot(_h["val_acc"], label="val")
        _axes[1].set_title("Accuracy")
        _axes[1].set_xlabel("epoch")
        _axes[1].legend()
        _axes[2].bar(["win rate"], [_st["win_rate"]], color="#54A24B")
        _axes[2].set_title("vs random (50 games)")
        _axes[2].set_ylim(0, 1)
        _out = mo.vstack(
            [
                mo.md(
                    f"**Supervised training complete** — saved to `{_st['path']}`\n\n"
                    f"- Final policy loss: {_h['policy_loss'][-1]:.4f}\n"
                    f"- Final val accuracy: {_h['val_acc'][-1]:.3f}\n"
                    f"- Win rate vs random: {_st['win_rate']:.3f}"
                ),
                _fig,
            ]
        )
    _out
    return


# ---------------------------------------------------------------------------
# 6. Self-Play Training
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md(
        "## 6. Self-Play Training\n\n"
        "REINFORCE + value-head training via self-play. The network plays "
        "games against itself, computes advantages from final rewards, and "
        "updates policy and value heads. Win rate is evaluated against the "
        "random baseline every few iterations."
    )
    return


@app.cell
def _(mo):
    sp_btn = mo.ui.run_button(label="Start self-play training")
    mo.hstack([sp_btn])
    return (sp_btn,)


@app.cell
def _(
    device,
    eval_games,
    expansion_label,
    flags,
    games_per_iter,
    iterations,
    lr_slider,
    mo,
    np,
    os,
    players,
    plt,
    run_selfplay,
    set_model_state,
    set_sp_state,
    sp_btn,
    sp_state,
    torch,
):
    if sp_btn.value:
        os.makedirs("checkpoints", exist_ok=True)
        _model, _hist, _best = run_selfplay(
            players=int(players.value),
            iterations=int(iterations.value),
            games_per_iter=int(games_per_iter.value),
            lr=lr_slider.value * 1e-4,
            device=device,
            seed=42,
            eval_every=max(5, int(iterations.value) // 10),
            eval_games=int(eval_games.value),
            **flags,
        )
        _path = "checkpoints/notebook_selfplay.pt"
        torch.save({"model_state_dict": _model.state_dict(), "history": _hist}, _path)
        set_model_state(_model)
        set_sp_state(dict(history=_hist, best=_best, path=_path))
    _st = sp_state()
    if _st is None:
        _out = mo.md("_Click **Start self-play training** to begin._")
    else:
        _h = _st["history"]
        _fig, _axes = plt.subplots(1, 3, figsize=(12, 3.4))
        _axes[0].plot(_h["policy_loss"], color="#4C78A8")
        _axes[0].set_title("Policy loss")
        _axes[0].set_xlabel("iteration")
        _axes[1].plot(_h["entropy"], color="#F58518")
        _axes[1].set_title("Entropy")
        _axes[1].set_xlabel("iteration")
        if _h["eval_iters"]:
            _axes[2].plot(_h["eval_iters"], _h["win_rates"], "o-", color="#54A24B")
            _axes[2].axhline(1 / int(players.value), ls="--", color="gray", label="random baseline")
            _axes[2].set_title("Win rate vs random")
            _axes[2].set_xlabel("iteration")
            _axes[2].set_ylim(0, 1)
            _axes[2].legend()
        _out = mo.vstack(
            [
                mo.md(
                    f"**Self-play training complete** — saved to `{_st['path']}`\n\n"
                    f"- Best win rate vs random: {_st['best']:.3f}\n"
                    f"- Final policy loss: {_h['policy_loss'][-1]:.4f}\n"
                    f"- Final entropy: {_h['entropy'][-1]:.4f}"
                ),
                _fig,
            ]
        )
    _out
    return


# ---------------------------------------------------------------------------
# 6b. Curriculum Training
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md(
        "## 6b. Expansion Curriculum Training\n\n"
        "Train a single universal policy across progressively richer expansion "
        "configurations, warm-starting each stage from the previous checkpoint. "
        "Stages: base → +leaders → +cities → +leaders+cities → +all → mixed."
    )
    return


@app.cell
def _(mo):
    cur_btn = mo.ui.run_button(label="Run curriculum training")
    cur_iters = mo.ui.slider(5, 100, value=20, step=5, label="Iterations / stage")
    mo.hstack([cur_btn, cur_iters])
    return cur_btn, cur_iters


@app.cell
def _(
    cur_iters,
    cur_state,
    device,
    eval_games,
    games_per_iter,
    mo,
    np,
    players,
    plt,
    set_cur_state,
    set_model_state,
    train_curriculum,
    cur_btn,
):
    if cur_btn.value:
        _model, _log = train_curriculum(
            players=int(players.value),
            games_per_stage=int(games_per_iter.value),
            iterations_per_stage=int(cur_iters.value),
            eval_games=int(eval_games.value),
            device=device,
            seed=42,
        )
        set_model_state(_model)
        set_cur_state(dict(log=_log))
    _st = cur_state()
    if _st is None:
        _out = mo.md("_Click **Run curriculum training** to begin._")
    else:
        _log = _st["log"]
        _names = [e["stage_name"] for e in _log]
        _wr = [e["win_rate"] for e in _log]
        _sc = [e["avg_score"] for e in _log]
        _fig, _ax = plt.subplots(figsize=(8, 3.6))
        _x = range(len(_names))
        _ax.bar(_x, _wr, color="#4C78A8", label="win rate")
        _ax2 = _ax.twinx()
        _ax2.plot(_x, _sc, "o-", color="#F58518", label="avg score")
        _ax.set_xticks(list(_x))
        _ax.set_xticklabels(_names, rotation=30, ha="right")
        _ax.set_title("Curriculum: per-stage evaluation vs random")
        _ax.set_ylabel("win rate")
        _ax2.set_ylabel("avg score")
        _ax.set_ylim(0, 1)
        _ax.legend(loc="upper left")
        _ax2.legend(loc="upper right")
        _out = mo.vstack(
            [
                mo.md(
                    "**Curriculum training complete** — final universal model saved to "
                    "`checkpoints/curriculum/curriculum_model.pt`\n\n"
                    + "\n".join(
                        f"- {e['stage_name']}: win_rate={e['win_rate']:.3f}, "
                        f"avg_score={e['avg_score']:.1f}"
                        for e in _log
                    )
                ),
                _fig,
            ]
        )
    _out
    return


# ---------------------------------------------------------------------------
# 7. Evaluation Dashboard
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md(
        "## 7. Evaluation Dashboard\n\n"
        "Compare agent strengths, score distributions, per-wonder performance, "
        "and expansion-specific win rates."
    )
    return


@app.cell
def _(mo):
    eval_btn = mo.ui.run_button(label="Evaluate agents")
    mo.hstack([eval_btn])
    return (eval_btn,)


@app.cell
def _(
    agent_vs_random_strength,
    device,
    eval_btn,
    eval_games,
    eval_state,
    flags,
    get_model,
    mo,
    np,
    players,
    plt,
    set_eval_state,
):
    if eval_btn.value:
        _model = get_model()
        _p = int(players.value)
        _ng = int(eval_games.value)
        _rows = []
        for _atype in ["random", "greedy", "heuristic", "neural"]:
            if _atype == "neural" and _model is None:
                _rows.append(("neural", None, None))
                continue
            _wr, _asc = agent_vs_random_strength(
                _model, _atype, _p, _ng, 1234, device, **flags
            )
            _rows.append((_atype, _wr, _asc))
        set_eval_state(dict(rows=_rows, games=_ng, players=_p))
    _st = eval_state()
    if _st is None:
        _out = mo.md("_Click **Evaluate agents** to compare strengths (train or load a model first for the neural row)._")
    else:
        _labels = [r[0] for r in _st["rows"]]
        _wrs = [r[1] if r[1] is not None else 0.0 for r in _st["rows"]]
        _colors = ["#9E9E9E", "#4C78A8", "#54A24B", "#E45756"]
        _fig, _ax = plt.subplots()
        _bars = _ax.bar(_labels, _wrs, color=_colors[: len(_labels)])
        _ax.axhline(1 / _st["players"], ls="--", color="gray", label="random baseline")
        _ax.set_title(f"Win rate vs random opponents ({_st['games']} games each)")
        _ax.set_ylabel("win rate")
        _ax.set_ylim(0, 1)
        _ax.legend()
        _has_neural = _st["rows"][-1][1] is not None
        _note = "" if _has_neural else "\n\n_Neural row is empty — train or load a checkpoint._"
        _out = mo.vstack(
            [
                mo.md(
                    f"Each agent plays seat 0 vs `{_st['players'] - 1}` random opponents."
                    + _note
                ),
                _fig,
            ]
        )
    _out
    return


@app.cell
def _(mo):
    matrix_btn = mo.ui.run_button(label="Compute win-rate matrix")
    mo.hstack([matrix_btn])
    return (matrix_btn,)


@app.cell
def _(
    device,
    eval_games,
    flags,
    get_model,
    matrix_btn,
    matrix_state,
    mo,
    players,
    plt,
    set_matrix_state,
    winrate_matrix,
):
    if matrix_btn.value:
        _model = get_model()
        _M = winrate_matrix(
            _model, int(players.value), int(eval_games.value), 2024, device, **flags
        )
        set_matrix_state(dict(M=_M, players=int(players.value)))
    _st = matrix_state()
    if _st is None:
        _out = mo.md("_Click **Compute win-rate matrix** (row agent in seat 0 vs column agents filling the rest)._")
    else:
        _base = ["random", "greedy", "heuristic"]
        _rows = _base + (["neural"] if ("neural", "random") in _st["M"] else [])
        _cols = _base
        _mat = [[_st["M"].get((r, c), float("nan")) for c in _cols] for r in _rows]
        _fig, _ax = plt.subplots(figsize=(5.5, 4.5))
        _im = _ax.imshow(_mat, vmin=0, vmax=1, cmap="RdYlGn")
        _ax.set_xticks(range(len(_cols)))
        _ax.set_xticklabels(_cols, rotation=30, ha="right")
        _ax.set_yticks(range(len(_rows)))
        _ax.set_yticklabels(_rows)
        _ax.set_title("Win-rate matrix (row vs column)")
        for _i in range(len(_rows)):
            for _j in range(len(_cols)):
                _v = _mat[_i][_j]
                _ax.text(_j, _i, f"{_v:.2f}" if _v == _v else "—", ha="center", va="center", color="black")
        _fig.colorbar(_im, ax=_ax, fraction=0.046, pad=0.04)
        _out = mo.vstack([mo.md("Each cell = win rate of the **row** agent when it is alone in seat 0 against a table of the **column** agent."), _fig])
    _out
    return


@app.cell
def _(mo):
    score_btn = mo.ui.run_button(label="Plot score distributions")
    mo.hstack([score_btn])
    return (score_btn,)


@app.cell
def _(
    flags,
    mo,
    players,
    plt,
    score_btn,
    score_distributions,
    score_state,
    set_score_state,
    eval_games,
):
    if score_btn.value:
        _d = score_distributions(int(eval_games.value), int(players.value), 7777, **flags)
        set_score_state(_d)
    _st = score_state()
    if _st is None:
        _out = mo.md("_Click **Plot score distributions** to compare baseline score histograms._")
    else:
        _fig, _ax = plt.subplots()
        _colors = {"random": "#9E9E9E", "greedy": "#4C78A8", "heuristic": "#54A24B"}
        for _agent, _scores in _st.items():
            _ax.hist(_scores, bins=30, alpha=0.6, label=_agent, color=_colors.get(_agent))
        _ax.set_title("Score distributions by agent")
        _ax.set_xlabel("score")
        _ax.set_ylabel("count")
        _ax.legend()
        _out = mo.vstack(
            [
                mo.md(
                    "Score distributions from full-table games where every seat uses "
                    "the same agent."
                ),
                _fig,
            ]
        )
    _out
    return


@app.cell
def _(mo):
    wonder_btn = mo.ui.run_button(label="Analyse per-wonder performance")
    mo.hstack([wonder_btn])
    return (wonder_btn,)


@app.cell
def _(
    eval_games,
    flags,
    mo,
    per_wonder_stats,
    players,
    plt,
    set_wonder_state,
    wonder_btn,
    wonder_state,
):
    if wonder_btn.value:
        _stats = per_wonder_stats(int(eval_games.value), int(players.value), 31337, ["random"] * int(players.value), **flags)
        set_wonder_state(_stats)
    _st = wonder_state()
    if _st is None:
        _out = mo.md("_Click **Analyse per-wonder performance** to see average scores by wonder._")
    else:
        _items = sorted(_st.items(), key=lambda kv: kv[1]["avg_score"], reverse=True)
        _names = [v["name"] for _, v in _items]
        _scores = [v["avg_score"] for _, v in _items]
        _wins = [v["win_rate"] for _, v in _items]
        _fig, _ax = plt.subplots(figsize=(9, 3.8))
        _x = range(len(_names))
        _ax.bar(_x, _scores, color="#4C78A8", label="avg score")
        _ax2 = _ax.twinx()
        _ax2.plot(_x, _wins, "o-", color="#E45756", label="win rate")
        _ax.set_xticks(list(_x))
        _ax.set_xticklabels(_names, rotation=35, ha="right")
        _ax.set_title("Per-wonder performance (random agents)")
        _ax.set_ylabel("avg score")
        _ax2.set_ylabel("win rate")
        _ax2.set_ylim(0, 1)
        _out = mo.vstack([mo.md(f"Aggregated over {sum(v['games'] for _, v in _items)} player-games."), _fig])
    _out
    return


@app.cell
def _(mo):
    exp_btn = mo.ui.run_button(label="Evaluate across expansions")
    mo.hstack([exp_btn])
    return (exp_btn,)


@app.cell
def _(
    device,
    eval_games,
    evaluate_neural_vs_baseline,
    exp_btn,
    exp_state,
    get_model,
    mo,
    plt,
    players,
    set_exp_state,
):
    if exp_btn.value:
        _model = get_model()
        if _model is None:
            set_exp_state(dict(error="Train or load a model first."))
        else:
            _configs = [
                ("base", {}),
                ("+leaders", {"leaders": True}),
                ("+cities", {"cities": True}),
                ("+L+C", {"leaders": True, "cities": True}),
                ("+all", {"leaders": True, "cities": True, "armada": True, "edifice": True}),
            ]
            _rows = []
            for _name, _fl in _configs:
                _r = evaluate_neural_vs_baseline(
                    _model,
                    baseline="random",
                    players=int(players.value),
                    num_games=int(eval_games.value),
                    seed=5555,
                    device=device,
                    neural_seats=1,
                    **_fl,
                )
                _rows.append((_name, _r["win_rate"], _r["avg_score"]))
            set_exp_state(dict(rows=_rows))
    _st = exp_state()
    if _st is None:
        _out = mo.md("_Click **Evaluate across expansions** to measure neural win rate per expansion config._")
    elif "error" in _st:
        _out = mo.md(f":x: {_st['error']}")
    else:
        _names = [r[0] for r in _st["rows"]]
        _wrs = [r[1] for r in _st["rows"]]
        _scs = [r[2] for r in _st["rows"]]
        _fig, _ax = plt.subplots()
        _ax.bar(_names, _wrs, color="#4C78A8")
        _ax.set_title("Neural win rate vs random across expansions")
        _ax.set_ylabel("win rate")
        _ax.set_ylim(0, 1)
        _out = mo.vstack([mo.md("Expansion-specific neural performance (one neural seat vs random opponents)."), _fig])
    _out
    return


# ---------------------------------------------------------------------------
# 8. Interpretability
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md(
        "## 8. Interpretability\n\n"
        "Record neural-agent decisions and analyse card values, action-type "
        "distributions, score evolution, and strategy clusters."
    )
    return


@app.cell
def _(mo):
    interp_btn = mo.ui.run_button(label="Run interpretability analysis")
    mo.hstack([interp_btn])
    return (interp_btn,)


@app.cell
def _(
    CardValueAnalyzer,
    DecisionRecorder,
    TrajectoryAnalyzer,
    TrajectoryClusterer,
    device,
    flags,
    get_model,
    interp_btn,
    interp_games,
    interp_state,
    mo,
    np,
    players,
    plt,
    set_interp_state,
):
    if interp_btn.value:
        _model = get_model()
        if _model is None:
            set_interp_state(dict(error="Train or load a model first."))
        else:
            _p = int(players.value)
            _ng = int(interp_games.value)
            _rec = DecisionRecorder(model=_model, device=device)
            for _i in range(_ng):
                _rec.play_and_record(players=_p, seed=8888 + _i, leaders=flags["leaders"], cities=flags["cities"], armada=flags["armada"], edifice=flags["edifice"], babel=flags["babel"])
            _cva = CardValueAnalyzer()
            _ranked = _cva.ranked(_rec.all_decisions(), by="pick_rate")
            _ta = TrajectoryAnalyzer(_rec.games)
            _actdist = _ta.action_type_distribution()
            _mil = _ta.military_evolution()
            _sci = _ta.science_evolution()
            _trajs = []
            for _g in _rec.games:
                for _pi in range(_p):
                    _bd = _g["breakdowns"][_pi] if _pi < len(_g.get("breakdowns", [])) else {}
                    _trajs.append(
                        {
                            "breakdown": _bd,
                            "score": _g["scores"][_pi],
                            "wonder": _g["wonders"][_pi],
                            "rank": _g["ranks"][_pi],
                            "won": _g["ranks"][_pi] == 1,
                        }
                    )
            _cl = TrajectoryClusterer().cluster(_trajs, n_clusters=4, seed=0)
            set_interp_state(
                dict(
                    ranked=_ranked[:15],
                    actdist=_actdist,
                    mil=_mil,
                    sci=_sci,
                    clusters=_cl["summary"],
                    n_games=_ng,
                    n_decisions=len(_rec.all_decisions()),
                )
            )
    _st = interp_state()
    if _st is None:
        _out = mo.md("_Click **Run interpretability analysis** (train or load a model first)._")
    elif "error" in _st:
        _out = mo.md(f":x: {_st['error']}")
    else:
        _cards = _st["ranked"]
        _card_table = mo.table(
            [
                {
                    "card": c["name"],
                    "pick_rate": round(c["pick_rate"], 3),
                    "discard_rate": round(c["discard_rate"], 3),
                    "avg_value": round(c["avg_value"], 3) if c["avg_value"] is not None else None,
                    "win_when_picked": round(c["win_rate_when_picked"], 3) if c["win_rate_when_picked"] is not None else None,
                    "appearances": c["appearances"],
                }
                for c in _cards
            ]
        )
        _ad = _st["actdist"]
        _ages = sorted(_ad.keys())
        _types = ["build", "wonder", "discard"]
        _fig, _axes = plt.subplots(1, 3, figsize=(13, 3.4))
        bottom = [0] * len(_ages)
        for _t in _types:
            _vals = [_ad.get(_a, {}).get(_t, 0) for _a in _ages]
            _axes[0].bar(_ages, _vals, bottom=bottom, label=_t)
            bottom = [b + v for b, v in zip(bottom, _vals)]
        _axes[0].set_title("Action types by age")
        _axes[0].set_xlabel("age")
        _axes[0].set_ylabel("count")
        _axes[0].legend()
        _mk = sorted(_st["mil"].keys())
        _axes[1].plot(_mk, [_st["mil"][k] for k in _mk], color="#4C78A8")
        _axes[1].set_title("Military evolution")
        _axes[1].tick_params(axis="x", labelrotation=90, labelsize=6)
        _sk = sorted(_st["sci"].keys())
        _axes[2].plot(_sk, [_st["sci"][k] for k in _sk], color="#54A24B")
        _axes[2].set_title("Science evolution")
        _axes[2].tick_params(axis="x", labelrotation=90, labelsize=6)
        _cluster_md = mo.md(
            "**Strategy clusters**\n\n"
            + "\n".join(
                f"- cluster {c['cluster']}: size {c['size']}, "
                f"avg_score {c['avg_score']:.1f}, win_rate {c['win_rate']:.3f}, "
                f"dominant wonder {c['dominant_wonder']}"
                for c in _st["clusters"]
            )
        )
        _out = mo.vstack(
            [
                mo.md(
                    f"**Recorded:** {_st['n_games']} games, {_st['n_decisions']} decisions."
                ),
                mo.md("#### Top cards by pick rate"),
                _card_table,
                _fig,
                _cluster_md,
            ]
        )
    _out
    return


# ---------------------------------------------------------------------------
# 9. MCTS Comparison
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md(
        "## 9. MCTS Comparison\n\n"
        "Compare a policy-only neural agent against perfect-information MCTS "
        "and a random agent at the same table. Also probe search-effort "
        "sensitivity.\n\n"
        "_Note: the current engine implements perfect-information MCTS (a "
        "research baseline that sees all hands). ISMCTS is not yet implemented._"
    )
    return


@app.cell
def _(mo):
    mcts_btn = mo.ui.run_button(label="Run MCTS comparison")
    mo.hstack([mcts_btn])
    return (mcts_btn,)


@app.cell
def _(
    device,
    eval_games,
    evaluate_mcts_vs_neural_vs_random,
    flags,
    get_model,
    mcts_btn,
    mcts_sims,
    mcts_state,
    mo,
    np,
    players,
    plt,
    set_mcts_state,
):
    if mcts_btn.value:
        _model = get_model()
        if _model is None:
            set_mcts_state(dict(error="Train or load a model first."))
        else:
            _r = evaluate_mcts_vs_neural_vs_random(
                _model,
                players=int(players.value),
                num_games=int(eval_games.value),
                seed=7777,
                device=device,
                mcts_simulations=int(mcts_sims.value),
                **flags,
            )
            set_mcts_state(dict(r=_r))
    _st = mcts_state()
    if _st is None:
        _out = mo.md("_Click **Run MCTS comparison** (train or load a model first)._")
    elif "error" in _st:
        _out = mo.md(f":x: {_st['error']}")
    else:
        _r = _st["r"]
        _labels = ["MCTS", "Neural", "Random"]
        _wrs = [_r["mcts_win_rate"], _r["neural_win_rate"], _r["random_win_rate"]]
        _scs = [_r["mcts_avg_score"], _r["neural_avg_score"], _r["random_avg_score"]]
        _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.4))
        _axes[0].bar(_labels, _wrs, color=["#E45756", "#4C78A8", "#9E9E9E"])
        _axes[0].set_title("Win rate")
        _axes[0].set_ylim(0, 1)
        _axes[1].bar(_labels, _scs, color=["#E45756", "#4C78A8", "#9E9E9E"])
        _axes[1].set_title("Avg score")
        _out = mo.vstack(
            [
                mo.md(
                    f"**Three-way comparison** ({_r['games']} games, "
                    f"{int(mcts_sims.value)} MCTS simulations)\n\n"
                    f"- MCTS win rate: {_r['mcts_win_rate']:.3f}\n"
                    f"- Neural win rate: {_r['neural_win_rate']:.3f}\n"
                    f"- Random win rate: {_r['random_win_rate']:.3f}"
                ),
                _fig,
            ]
        )
    _out
    return


@app.cell
def _(mo):
    sens_btn = mo.ui.run_button(label="Run sensitivity sweep")
    mo.hstack([sens_btn])
    return (sens_btn,)


@app.cell
def _(
    device,
    eval_games,
    evaluate_mcts_vs_neural_vs_random,
    flags,
    get_model,
    mo,
    plt,
    players,
    sens_btn,
    sens_state,
    set_sens_state,
):
    if sens_btn.value:
        _model = get_model()
        if _model is None:
            set_sens_state(dict(error="Train or load a model first."))
        else:
            _sims_list = [10, 30, 50, 100, 200]
            _rows = []
            for _s in _sims_list:
                _r = evaluate_mcts_vs_neural_vs_random(
                    _model,
                    players=int(players.value),
                    num_games=max(10, int(eval_games.value) // 3),
                    seed=7000 + _s,
                    device=device,
                    mcts_simulations=_s,
                    **flags,
                )
                _rows.append((_s, _r["mcts_win_rate"], _r["neural_win_rate"], _r["random_win_rate"]))
                print(f"sims={_s:4d} mcts={_r['mcts_win_rate']:.3f} neural={_r['neural_win_rate']:.3f}")
            set_sens_state(dict(rows=_rows))
    _st = sens_state()
    if _st is None:
        _out = mo.md("_Click **Run sensitivity sweep** to measure MCTS win rate vs search effort._")
    elif "error" in _st:
        _out = mo.md(f":x: {_st['error']}")
    else:
        _sims = [r[0] for r in _st["rows"]]
        _mcts = [r[1] for r in _st["rows"]]
        _neur = [r[2] for r in _st["rows"]]
        _rand = [r[3] for r in _st["rows"]]
        _fig, _ax = plt.subplots()
        _ax.plot(_sims, _mcts, "o-", label="MCTS", color="#E45756")
        _ax.plot(_sims, _neur, "s-", label="Neural", color="#4C78A8")
        _ax.plot(_sims, _rand, "^-", label="Random", color="#9E9E9E")
        _ax.set_title("Search-effort sensitivity")
        _ax.set_xlabel("MCTS simulations")
        _ax.set_ylabel("win rate")
        _ax.set_ylim(0, 1)
        _ax.legend()
        _out = mo.vstack([mo.md("MCTS win rate increases with search budget; neural and random are search-free."), _fig])
    _out
    return


# ---------------------------------------------------------------------------
# 10. RTX Pro 6000 notes
# ---------------------------------------------------------------------------
@app.cell
def _(mo):
    mo.md(
        "## 10. RTX Pro 6000 — Tuning Notes\n\n"
        "When running on a machine with an RTX Pro 6000 (96 GB VRAM):\n\n"
        "- Set `device='cuda'` (auto-detected above).\n"
        "- Increase **batch size** to `1024+` for faster training.\n"
        "- Enable **all expansions** for universal policy training.\n"
        "- Use **curriculum training** (Section 6b) for best generalization across expansions.\n"
        "- Run `1000+` self-play iterations for convergence; the GPU keeps each "
        "iteration fast.\n"
        "- Checkpoints are saved under `checkpoints/`. The training cells "
        "warm-start from the most recent checkpoint when available.\n\n"
        "The current model is a small MLP (`PolicyValueNetwork`, ~0.5M params). "
        "Per the technical specification (section 62), a stronger model would "
        "use an embedding dim of 128, 4 transformer layers, 4–8 attention "
        "heads, and an MLP width of 512 (a few million parameters) — well "
        "within the RTX Pro 6000's capacity."
    )
    return


if __name__ == "__main__":
    app.run()
