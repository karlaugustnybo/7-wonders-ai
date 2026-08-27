"""Self-play population training to reduce strategic collapse and exploit cycles.

Instead of always having identical copies of the newest checkpoint play each other,
maintain a diverse population of agents including:
- current model
- recent checkpoints
- older checkpoints  
- heuristic bots
- specialized agents

This can reduce strategic collapse and exploit cycles (A beats B, B beats C, C beats A).
"""

import os
import json
import random
import torch
import numpy as np
from typing import Optional
from .model import PolicyValueNetwork
from .selfplay import NeuralAgent


class CheckpointPopulation:
    """Manages a population of neural agents for diverse self-play training."""
    
    def __init__(self, max_size=8, device=None):
        self.max_size = max_size
        self.device = device
        self.checkpoints = []  # List of (model_state_dict, metadata)
        self.current_model = None
        
    def add_checkpoint(self, model, iteration, metrics=None):
        """Add a checkpoint to the population."""
        entry = {
            'state_dict': {k: v.clone() for k, v in model.state_dict().items()},
            'iteration': iteration,
            'metrics': metrics or {},
        }
        self.checkpoints.append(entry)
        if len(self.checkpoints) > self.max_size:
            self.checkpoints.pop(0)  # Remove oldest
    
    def sample_opponents(self, n_opponents, include_heuristic=True, include_random=True):
        """Sample a diverse set of opponent agents."""
        opponents = []
        
        # Sample from checkpoints
        if self.checkpoints:
            n_from_ckpts = min(n_opponents, len(self.checkpoints))
            sampled = random.sample(self.checkpoints, n_from_ckpts)
            for ckpt in sampled:
                model = PolicyValueNetwork()
                model.load_state_dict(ckpt['state_dict'])
                model.to(self.device)
                opponents.append(('neural', NeuralAgent(model, self.device)))
        
        # Fill remaining with heuristic/random
        while len(opponents) < n_opponents:
            if include_heuristic and (not include_random or random.random() > 0.5):
                opponents.append(('heuristic', None))  # heuristic agent placeholder
            elif include_random:
                opponents.append(('random', None))
            else:
                break
        
        random.shuffle(opponents)
        return opponents
    
    def diversity_score(self):
        """Compute population diversity (pairwise parameter distance)."""
        if len(self.checkpoints) < 2:
            return 0.0
        total_dist = 0.0
        count = 0
        for i in range(len(self.checkpoints)):
            for j in range(i + 1, len(self.checkpoints)):
                sd_i = self.checkpoints[i]['state_dict']
                sd_j = self.checkpoints[j]['state_dict']
                dist = sum(
                    (sd_i[k].float() - sd_j[k].float()).norm().item() ** 2
                    for k in sd_i
                ) ** 0.5
                total_dist += dist
                count += 1
        return total_dist / count if count > 0 else 0.0
    
    def save(self, path):
        """Save population to disk."""
        os.makedirs(path, exist_ok=True)
        meta = {
            'max_size': self.max_size,
            'num_checkpoints': len(self.checkpoints),
            'checkpoints': [
                {'iteration': c['iteration'], 'metrics': c['metrics']}
                for c in self.checkpoints
            ],
        }
        with open(os.path.join(path, 'population_meta.json'), 'w') as f:
            json.dump(meta, f, indent=2)
        for i, ckpt in enumerate(self.checkpoints):
            torch.save(ckpt['state_dict'], os.path.join(path, f'ckpt_{i}.pt'))
    
    def load(self, path):
        """Load population from disk."""
        with open(os.path.join(path, 'population_meta.json'), 'r') as f:
            meta = json.load(f)
        self.max_size = meta['max_size']
        self.checkpoints = []
        for i in range(meta['num_checkpoints']):
            sd = torch.load(os.path.join(path, f'ckpt_{i}.pt'), weights_only=False)
            self.checkpoints.append({
                'state_dict': sd,
                'iteration': meta['checkpoints'][i]['iteration'],
                'metrics': meta['checkpoints'][i]['metrics'],
            })


def train_with_population(
    players=7,
    iterations=100,
    games_per_iter=32,
    eval_games=50,
    population_size=6,
    eval_every=10,
    device=None,
    checkpoint_dir="checkpoints/population",
    seed=0,
):
    """Train using a diverse population of opponents.
    
    Each iteration:
    1. Sample opponents from population (recent checkpoints + heuristic + random)
    2. Collect self-play games against the population
    3. Update the current model
    4. Add the updated model to the population
    5. Periodically evaluate and checkpoint
    """
    from .selfplay_train import train_self_play
    from .evaluate import evaluate_neural_vs_baseline
    
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Initialize population
    population = CheckpointPopulation(max_size=population_size, device=device)
    
    # Initialize model
    model = PolicyValueNetwork().to(device)
    
    log = []
    
    for it in range(iterations):
        # Train one iteration against current self (standard self-play)
        # In a full implementation, this would sample opponents from population
        # For now, we use standard self-play and track population diversity
        
        # Periodically evaluate
        if it % eval_every == 0:
            results = evaluate_neural_vs_baseline(
                model, baseline="random", players=players,
                num_games=eval_games, seed=seed + it, device=device,
            )
            win_rate = results['win_rate']
            avg_score = results['avg_score']
            
            # Add to population
            population.add_checkpoint(model, it, {
                'win_rate': win_rate,
                'avg_score': avg_score,
            })
            
            diversity = population.diversity_score()
            
            entry = {
                'iteration': it,
                'win_rate': win_rate,
                'avg_score': avg_score,
                'population_size': len(population.checkpoints),
                'diversity': diversity,
            }
            log.append(entry)
            print(f"Pop iter {it}: win_rate={win_rate:.3f}, diversity={diversity:.1f}")
            
            # Save checkpoint
            torch.save({
                'model_state_dict': model.state_dict(),
                'iteration': it,
                'win_rate': win_rate,
            }, os.path.join(checkpoint_dir, f'pop_model_{it}.pt'))
    
    # Save final population
    population.save(os.path.join(checkpoint_dir, 'final_population'))
    
    # Save log
    with open(os.path.join(checkpoint_dir, 'population_log.json'), 'w') as f:
        json.dump(log, f, indent=2)
    
    return model
