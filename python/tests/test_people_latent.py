"""``people fit --latent``: a style vector per player and game.

    cd python && uv run python -m pytest tests/test_people_latent.py
"""

from pathlib import Path

import numpy as np
import py7wonders
import torch

from py7wonders_ml import action_net, people
from py7wonders_ml.trainer import observe_rows

CHAMPION = str(Path(__file__).resolve().parents[2] / "bench" / "champion.pt")


def test_player_key_is_game_rating_score_and_side():
    labels = {
        "game_index": np.array([0, 0, 0, 1, 1]),
        "elo": np.array([1500, 1500, 1600, 1500, 1500]),
        "score": np.array([50, 50, 50, 50, 50]),
        "night": np.array([0, 0, 0, 0, 1]),
    }
    player, rows_per_player = people.player_games(labels)
    assert player[0] == player[1], "one player's rows share a key"
    assert len(set(player.tolist())) == 4
    assert rows_per_player.sum() == 5 and rows_per_player[player[0]] == 2


def write_shard(path: Path, split: str, seed: int) -> None:
    """24 decisions dressed as 6 games of 2 players, each with one age-I
    and one later move; game 0 is the held-out game."""
    model = action_net.load(CHAMPION)
    venv = py7wonders.VecEnv(num_envs=8, players=3, seed=seed, canonical_payments=action_net.plays_canonical(model))
    rows = observe_rows(venv, None, half=False)[0]
    n = len(rows)
    played = torch.zeros(len(rows.action_ids), dtype=torch.bool)
    played[rows.offsets] = True
    r = np.arange(n)
    shard = {
        "version": torch.tensor(people.SHARD_VERSION),
        "obs": rows.obs,
        "action_features": rows.action_features,
        "action_ids": rows.action_ids.int(),
        "counts": rows.counts.int(),
        "hands": rows.hands,
        "played": played,
        "game": torch.from_numpy(r // 4).int(),
        "half": torch.zeros(n, dtype=torch.int8),
        "players": torch.full((n,), 3, dtype=torch.int8),
        "elo": torch.from_numpy(1500 + 100 * ((r // 2) % 2)).to(torch.int16),
        "turn": torch.from_numpy(np.where(r % 2 == 0, 3, 10)).to(torch.int8),
        "night": torch.zeros(n, dtype=torch.bool),
        "score": torch.full((n,), 50, dtype=torch.int16),
        "rank": torch.ones(n, dtype=torch.int8),
        "canonical": torch.tensor(int(action_net.plays_canonical(model))),
        "pass_gain": torch.tensor(0),
        "split": split,
        "dataset": "synthetic",
    }
    assert n == 24
    torch.save(shard, path)


def test_fit_with_a_latent_scores_late_moves_and_keeps_a_bank(tmp_path, capsys):
    write_shard(tmp_path / "train.pt", "train", 1)
    write_shard(tmp_path / "val.pt", "val", 2)
    out = tmp_path / "run"
    people.main(
        ["fit", "--init", CHAMPION, "--data", str(tmp_path / "train.pt"), "--val", str(tmp_path / "val.pt"), "--out", str(out),
         "--latent", "2", "--epochs", "2", "--latent-every", "1", "--latent-steps", "3", "--device", "cpu"]
    )
    log = capsys.readouterr().out
    assert "fit: 10 training players-in-games, a latent of 2" in log
    assert "heldout-late" in log and "val-late" in log
    model = action_net.load(out / "best.pt")
    assert model.config["latent"] == 2
    assert model.latent_bank.shape == (10, 2)
    assert model.latent_bank.abs().sum() > 0


def test_fitted_vectors_lower_the_age_one_loss():
    model = action_net.load(CHAMPION)
    action_net.add_latent_input(model, 2)
    with torch.no_grad():
        model.state_encoder[0][0].weight[:, -2:] = torch.randn(model.state_encoder[0][0].out_features, 2, generator=torch.Generator().manual_seed(0))
    venv = py7wonders.VecEnv(num_envs=4, players=3, seed=3, canonical_payments=action_net.plays_canonical(model))
    rows = observe_rows(venv, None, half=False)[0]
    rows.policy_target = torch.zeros(len(rows.action_ids))
    rows.policy_target[rows.offsets + rows.counts - 1] = 1.0  # the last move, whatever the network likes
    n = len(rows)
    labels = {"game_index": np.arange(n) // 2, "elo": np.full(n, 1500), "score": np.arange(n), "night": np.zeros(n, np.int64), "turn": np.where(np.arange(n) < n - 1, 0, 9)}
    split = people.late_split(rows, labels)
    vectors = people.fit_latents(model, split, 20)
    assert vectors.shape == (n, 2)
    assert vectors[split.late_player[0]].abs().sum() == 0, "a player with no age-I move keeps the prior's zero"
    zero = people.evaluate(model, split.early, 16_384, torch.zeros(len(split.early), 2))
    fitted = people.evaluate(model, split.early, 16_384, vectors[split.early_player])
    assert fitted["log_loss"] < zero["log_loss"]
    assert all(p.requires_grad for p in model.parameters()), "the network thaws afterwards"


def test_training_vectors_learn_from_age_one_rows_only():
    # Player 0 has an age-I row (0) and a later row (1); player 1 only a later row (2).
    labels = {
        "game_index": np.array([0, 0, 0]),
        "elo": np.array([1500, 1500, 1600]),
        "score": np.array([50, 50, 50]),
        "night": np.array([0, 0, 0]),
        "turn": np.array([2, 9, 9]),
    }
    latent = people.TrainLatent(2, labels, 0.1, "cpu")
    before = latent.table.weight.detach().clone()

    z, prior = latent.rows(torch.tensor([1, 2]))
    assert not z.requires_grad and not prior.requires_grad, "later rows give their vectors no gradient"
    latent.optimizer.zero_grad()
    z, prior = latent.rows(torch.tensor([0, 1, 2]))
    (z.sum() + prior.sum()).backward()
    latent.optimizer.step()
    moved = (latent.table.weight.detach() - before).abs().sum(1)
    player = latent.player
    assert moved[player[0]] > 0, "an age-I row fits its player's vector"
    assert moved[player[2]] == 0, "the other player's vector stays"
    _, prior = latent.rows(torch.tensor([0, 1, 2]))
    assert prior[0] > 0 and prior[1] == 0 and prior[2] == 0, "the prior sits on age-I rows"
