"""Genetic Algorithm for LSTM hyperparameter optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Hyperparameters:
    hidden_units: int
    dropout: float
    learning_rate: float


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 10
    generations: int = 10
    crossover_rate: float = 0.90
    mutation_rate: float = 0.10
    crossover_eta: float = 15.0
    mutation_eta: float = 20.0
    tournament_size: int = 3
    seed: int = 42


@dataclass
class GAResult:
    hyperparameters: Hyperparameters
    fitness: float
    history: list[float]
    evaluations: int


class GeneticAlgorithm:
    """Maximize validation F1 over the chromosome [units, dropout, lr].

    Chromosomes are stored in [0, 1]^3.  Learning rate is decoded logarithmically
    over [1e-4, 1e-1], matching the search range in the paper.
    """

    LOWER = np.array([16.0, 0.10, -4.0])
    UPPER = np.array([256.0, 0.50, -1.0])

    def __init__(self, config: GAConfig = GAConfig()) -> None:
        if config.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if config.generations < 1:
            raise ValueError("generations must be positive")
        if not 0 <= config.crossover_rate <= 1 or not 0 <= config.mutation_rate <= 1:
            raise ValueError("crossover_rate and mutation_rate must be in [0, 1]")
        if config.tournament_size < 1:
            raise ValueError("tournament_size must be positive")
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    @classmethod
    def decode(cls, chromosome: np.ndarray) -> Hyperparameters:
        values = cls.LOWER + np.clip(np.asarray(chromosome, dtype=float), 0, 1) * (cls.UPPER - cls.LOWER)
        return Hyperparameters(int(round(values[0])), float(values[1]), float(10.0 ** values[2]))

    def _tournament(self, population: np.ndarray, scores: np.ndarray) -> np.ndarray:
        choices = self.rng.integers(0, len(population), size=self.config.tournament_size)
        winner = choices[np.argmax(scores[choices])]
        return population[winner].copy()

    def _sbx(self, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        child_a, child_b = first.copy(), second.copy()
        if self.rng.random() > self.config.crossover_rate:
            return child_a, child_b
        for gene in range(len(first)):
            if self.rng.random() > 0.5 or abs(first[gene] - second[gene]) < 1e-14:
                continue
            x1, x2 = min(first[gene], second[gene]), max(first[gene], second[gene])
            u = self.rng.random()
            eta = self.config.crossover_eta
            # Deb's bounded SBX: lower/upper bounds are 0 and 1.
            beta = 1.0 + 2.0 * x1 / (x2 - x1)
            alpha = 2.0 - beta ** -(eta + 1.0)
            if u <= 1.0 / alpha:
                betaq_a = (u * alpha) ** (1.0 / (eta + 1.0))
            else:
                betaq_a = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1.0))
            beta = 1.0 + 2.0 * (1.0 - x2) / (x2 - x1)
            alpha = 2.0 - beta ** -(eta + 1.0)
            if u <= 1.0 / alpha:
                betaq_b = (u * alpha) ** (1.0 / (eta + 1.0))
            else:
                betaq_b = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1.0))
            child_a[gene] = 0.5 * ((x1 + x2) - betaq_a * (x2 - x1))
            child_b[gene] = 0.5 * ((x1 + x2) + betaq_b * (x2 - x1))
        return np.clip(child_a, 0, 1), np.clip(child_b, 0, 1)

    def _polynomial_mutation(self, chromosome: np.ndarray) -> np.ndarray:
        result = chromosome.copy()
        eta = self.config.mutation_eta
        for gene in range(len(result)):
            if self.rng.random() >= self.config.mutation_rate:
                continue
            value = result[gene]
            random_value = self.rng.random()
            if random_value <= 0.5:
                delta = (2.0 * random_value) ** (1.0 / (eta + 1.0)) - 1.0
            else:
                delta = 1.0 - (2.0 * (1.0 - random_value)) ** (1.0 / (eta + 1.0))
            result[gene] = np.clip(value + delta, 0.0, 1.0)
        return result

    def optimize(self, objective: Callable[[Hyperparameters], float]) -> GAResult:
        population = self.rng.random((self.config.population_size, 3))
        best_params = self.decode(population[0])
        best_fitness = float("-inf")
        history: list[float] = []
        evaluations = 0

        for _ in range(self.config.generations):
            scores = np.empty(self.config.population_size, dtype=float)
            for index, chromosome in enumerate(population):
                score = float(objective(self.decode(chromosome)))
                scores[index] = score if np.isfinite(score) else float("-inf")
                evaluations += 1
                if scores[index] > best_fitness:
                    best_fitness = scores[index]
                    best_params = self.decode(chromosome)
            history.append(best_fitness)

            elite = population[int(np.argmax(scores))].copy()
            next_population = [elite]
            while len(next_population) < self.config.population_size:
                parent_a = self._tournament(population, scores)
                parent_b = self._tournament(population, scores)
                child_a, child_b = self._sbx(parent_a, parent_b)
                next_population.append(self._polynomial_mutation(child_a))
                if len(next_population) < self.config.population_size:
                    next_population.append(self._polynomial_mutation(child_b))
            population = np.asarray(next_population)

        return GAResult(best_params, best_fitness, history, evaluations)
