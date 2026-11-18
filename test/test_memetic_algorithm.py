import random
from problem.knapsack import KnapsackProblem
from algorithms.memetic_algorithm import run_memetic_algorithm


def test_memetic_algorithm_01():
    items = [
        {"weight": 2, "value": 10},
        {"weight": 3, "value": 15},
        {"weight": 4, "value": 20},
        {"weight": 5, "value": 25}
    ]

    problem = KnapsackProblem(items, capacity=7, mode="0-1")

    result = run_memetic_algorithm(
        problem,
        population_size=20,
        generations=10,
        local_search_rate=0.5,
        rng=random.Random(42)
    )

    assert result["mode"] == "0-1"
    assert result["best_weight"] <= problem.capacity
    assert result["best_value"] >= 0
    assert len(result["best_chromosome"]) == len(items)


def test_memetic_algorithm_unbounded():
    items = [
        {"weight": 2, "value": 10},
        {"weight": 3, "value": 15},
        {"weight": 4, "value": 20}
    ]

    problem = KnapsackProblem(items, capacity=10, mode="unbounded")

    result = run_memetic_algorithm(
        problem,
        population_size=20,
        generations=10,
        local_search_rate=0.5,
        rng=random.Random(42)
    )

    assert result["mode"] == "unbounded"
    assert result["best_weight"] <= problem.capacity
    assert result["best_value"] >= 0
    assert len(result["best_chromosome"]) == len(items)