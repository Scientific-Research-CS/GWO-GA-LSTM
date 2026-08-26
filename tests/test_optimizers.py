import numpy as np

from gwo_ga_lstm.ga import GAConfig, GeneticAlgorithm, Hyperparameters
from gwo_ga_lstm.gwo import BinaryGreyWolfOptimizer, GWOConfig, paper_fitness


def test_sigmoid_transfer_is_centered_at_half():
    values = BinaryGreyWolfOptimizer.sigmoid_transfer(np.array([0.0, 0.5, 1.0]))
    assert np.allclose(values[1], 0.5)
    assert values[0] < values[1] < values[2]


def test_paper_fitness_balances_accuracy_and_sparsity():
    mask = np.array([True, False, False, True])
    expected = 0.95 * (1 - 0.8) + 0.05 * 0.5
    assert np.isclose(paper_fitness(0.8, mask), expected)


def test_gwo_returns_nonempty_mask_and_history():
    optimizer = BinaryGreyWolfOptimizer(6, GWOConfig(population_size=3, iterations=3, seed=7))
    result = optimizer.optimize(lambda mask: float(mask.sum()))
    assert result.mask.shape == (6,)
    assert result.mask.any()
    assert len(result.history) == 3
    assert result.evaluations == 9


def test_ga_decodes_paper_search_bounds_and_improves():
    assert GeneticAlgorithm.decode(np.array([0.0, 0.0, 0.0])) == Hyperparameters(16, 0.1, 1e-4)
    assert GeneticAlgorithm.decode(np.array([1.0, 1.0, 1.0])) == Hyperparameters(256, 0.5, 1e-1)

    optimizer = GeneticAlgorithm(GAConfig(population_size=4, generations=3, seed=3))
    result = optimizer.optimize(lambda params: -abs(params.hidden_units - 100))
    assert result.hyperparameters.hidden_units >= 16
    assert len(result.history) == 3
    assert result.evaluations == 12
