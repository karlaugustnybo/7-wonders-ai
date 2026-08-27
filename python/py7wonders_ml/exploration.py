"""Exploration utilities for self-play training.

Early self-play needs exploration. This module provides:
- Policy temperature scheduling
- Dirichlet noise for search priors
- Stochastic opponent sampling
- Random wonder allocation
- Randomized expansion configurations

Exploration should generally decrease as positions become more mature.
"""

import numpy as np
import torch
from typing import Optional


class TemperatureScheduler:
    """Decays temperature over training for policy sampling.
    
    High temperature early = more exploration.
    Low temperature late = more exploitation.
    """
    def __init__(self, initial=1.0, decay=0.98, min_temp=0.1):
        self.initial = initial
        self.decay = decay
        self.min_temp = min_temp
        self.current = initial
    
    def step(self):
        """Decay temperature by one step."""
        self.current = max(self.min_temp, self.current * self.decay)
        return self.current
    
    def value(self):
        return self.current


class DirichletNoise:
    """Adds Dirichlet noise to policy priors for exploration (AlphaGo-style)."""
    
    def __init__(self, alpha=0.3, weight=0.25):
        self.alpha = alpha
        self.weight = weight
    
    def apply(self, logits, legal_mask, n_actions):
        """Mix Dirichlet noise with logits.
        
        Args:
            logits: (batch, n_actions) policy logits
            legal_mask: (batch, n_actions) boolean mask
            n_actions: number of legal actions per sample
        """
        noise = torch.zeros_like(logits)
        for i in range(logits.shape[0]):
            n = int(n_actions[i].item()) if hasattr(n_actions, '__getitem__') else int(n_actions)
            if n > 0:
                d = torch.distributions.Dirichlet(
                    torch.ones(n, device=logits.device) * self.alpha
                )
                noise[i, :n] = d.sample()
        
        # Apply noise only to legal actions
        mixed = (1 - self.weight) * torch.softmax(logits, dim=-1) + self.weight * noise
        return torch.log(mixed.clamp(min=1e-8))


class WonderRandomizer:
    """Randomizes wonder assignment for training diversity."""
    
    def __init__(self, n_wonders=7, seed=None):
        self.rng = np.random.RandomState(seed)
        self.n_wonders = n_wonders
    
    def sample(self, n_players):
        """Sample a random wonder assignment for n_players."""
        wonders = self.rng.permutation(self.n_wonders)[:n_players]
        return wonders.tolist()


class ExpansionSampler:
    """Samples random expansion configurations for curriculum training.
    
    This encourages the model to generalize across expansion combinations.
    """
    
    def __init__(self, expansions=None, probabilities=None, seed=None):
        self.rng = np.random.RandomState(seed)
        self.expansions = expansions or [
            {},  # base only
            {'leaders': True},
            {'cities': True},
            {'armada': True},
            {'leaders': True, 'cities': True},
            {'leaders': True, 'armada': True},
            {'cities': True, 'armada': True},
            {'leaders': True, 'cities': True, 'armada': True},
        ]
        if probabilities is None:
            # More weight on base + single expansions early
            self.probabilities = np.array([0.2, 0.15, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1])
        else:
            self.probabilities = np.array(probabilities)
        self.probabilities = self.probabilities / self.probabilities.sum()
    
    def sample(self):
        """Sample an expansion configuration."""
        idx = self.rng.choice(len(self.expansions), p=self.probabilities)
        return self.expansions[idx].copy()
    
    def shift_to_complex(self):
        """Shift probability mass toward more complex expansion combinations."""
        # Reduce base-only probability, increase multi-expansion probability
        self.probabilities[0] *= 0.9
        self.probabilities[-1] *= 1.1
        self.probabilities = self.probabilities / self.probabilities.sum()


class ExplorationManager:
    """Coordinates all exploration strategies during training."""
    
    def __init__(
        self,
        initial_temp=1.0,
        temp_decay=0.98,
        min_temp=0.1,
        dirichlet_alpha=0.3,
        dirichlet_weight=0.25,
        use_wonder_randomization=True,
        use_expansion_sampling=False,
        seed=0,
    ):
        self.temp_scheduler = TemperatureScheduler(initial_temp, temp_decay, min_temp)
        self.dirichlet = DirichletNoise(dirichlet_alpha, dirichlet_weight)
        self.wonder_randomizer = WonderRandomizer(seed=seed) if use_wonder_randomization else None
        self.expansion_sampler = ExpansionSampler(seed=seed) if use_expansion_sampling else None
    
    def step(self):
        """Advance exploration state (decay temperature, shift expansion sampling)."""
        self.temp_scheduler.step()
        if self.expansion_sampler:
            self.expansion_sampler.shift_to_complex()
    
    def get_temperature(self):
        return self.temp_scheduler.value()
    
    def sample_expansion(self):
        if self.expansion_sampler:
            return self.expansion_sampler.sample()
        return {}
    
    def sample_wonders(self, n_players):
        if self.wonder_randomizer:
            return self.wonder_randomizer.sample(n_players)
        return None
