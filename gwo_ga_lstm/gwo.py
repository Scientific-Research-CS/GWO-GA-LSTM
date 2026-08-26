"""Binary Grey Wolf Optimizer (BGWO) for feature subset selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass(frozen=True)
class GWOConfig:
    population_size: int = 10
    iterations: int = 10
    accuracy_weight: float = 0.95
    seed: int = 42


@dataclass
class GWOResult:
    mask: np.ndarray
    fitness: float
    history: list[float]
    evaluations: int


class BinaryGreyWolfOptimizer:
    """Minimize a feature-selection objective with alpha/beta/delta guidance.

    The objective receives a boolean mask and should return a value to minimize.
    The paper's objective is ``0.95 * (1 - validation_accuracy) + 0.05 *
    selected_fraction``; keeping the objective injectable also makes this class
    useful for reproducible experiments and unit tests.
    """

    def __init__(self, n_features: int, config: GWOConfig = GWOConfig()) -> None:
        if n_features < 1:
            raise ValueError("n_features must be positive")
        if config.population_size < 3:
            raise ValueError("population_size must be at least 3 for alpha/beta/delta")
        if config.iterations < 1:
            raise ValueError("iterations must be positive")
        if not 0 <= config.accuracy_weight <= 1:
            raise ValueError("accuracy_weight must be in [0, 1]")
        self.n_features = n_features
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    @staticmethod
    def sigmoid_transfer(positions: np.ndarray) -> np.ndarray:
        """Equation (4): sigmoid centered at 0.5 with slope 10."""

        clipped = np.clip(-10.0 * (positions - 0.5), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(clipped))

    def _mask(self, position: np.ndarray) -> np.ndarray:
        probabilities = self.sigmoid_transfer(position)
        mask = probabilities >= self.rng.random(self.n_features)
        if not mask.any():
            mask[int(np.argmax(probabilities))] = True
        return mask

    def optimize(self, objective: Callable[[np.ndarray], float]) -> GWOResult:
        positions = self.rng.uniform(0.0, 1.0, size=(self.config.population_size, self.n_features))
        best_mask: Optional[np.ndarray] = None
        best_fitness = float("inf")
        history: list[float] = []
        evaluations = 0

        for iteration in range(self.config.iterations):
            scored: list[tuple[float, int, np.ndarray]] = []
            for index, position in enumerate(positions):
                mask = self._mask(position)
                value = float(objective(mask))
                if not np.isfinite(value):
                    value = float("inf")
                scored.append((value, index, mask))
                evaluations += 1
                if value < best_fitness:
                    best_fitness = value
                    best_mask = mask.copy()
            scored.sort(key=lambda item: item[0])
            history.append(best_fitness)

            alpha = positions[scored[0][1]].copy()
            beta = positions[scored[1][1]].copy()
            delta = positions[scored[2][1]].copy()
            if self.config.iterations == 1:
                a = 0.0
            else:
                a = 2.0 - 2.0 * iteration / (self.config.iterations - 1)
            updated = np.empty_like(positions)
            for wolf in range(self.config.population_size):
                r1 = self.rng.random(self.n_features)
                r2 = self.rng.random(self.n_features)
                a1 = 2.0 * a * r1 - a
                c1 = 2.0 * r2
                d_alpha = np.abs(c1 * alpha - positions[wolf])
                x1 = alpha - a1 * d_alpha

                r1 = self.rng.random(self.n_features)
                r2 = self.rng.random(self.n_features)
                a2 = 2.0 * a * r1 - a
                c2 = 2.0 * r2
                d_beta = np.abs(c2 * beta - positions[wolf])
                x2 = beta - a2 * d_beta

                r1 = self.rng.random(self.n_features)
                r2 = self.rng.random(self.n_features)
                a3 = 2.0 * a * r1 - a
                c3 = 2.0 * r2
                d_delta = np.abs(c3 * delta - positions[wolf])
                x3 = delta - a3 * d_delta
                updated[wolf] = (x1 + x2 + x3) / 3.0
            positions = np.clip(updated, 0.0, 1.0)

        assert best_mask is not None
        return GWOResult(best_mask, best_fitness, history, evaluations)


def paper_fitness(accuracy: float, mask: np.ndarray, accuracy_weight: float = 0.95) -> float:
    """Equation (5) from the paper."""

    if not 0 <= accuracy <= 1:
        raise ValueError("accuracy must be in [0, 1]")
    if not 0 <= accuracy_weight <= 1:
        raise ValueError("accuracy_weight must be in [0, 1]")
    selected_fraction = float(np.asarray(mask, dtype=bool).mean())
    return accuracy_weight * (1.0 - accuracy) + (1.0 - accuracy_weight) * selected_fraction
