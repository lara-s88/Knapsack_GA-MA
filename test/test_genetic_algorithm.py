import random
import pytest
import algorithms.genetic_algorithm as ga
from problem.fitness import (
    calculate_chromosome_fitness,
    calculate_chromosome_value,
    calculate_chromosome_weight,
)
from problem.generator import generate_problem

MODES = ("0-1", "unbounded")

def make_problem(mode, n=15, seed=1):
    return generate_problem(n, mode, rng=random.Random(seed))

def run(problem, seed=7, **overrides):
    settings = dict(population_size=20, generations=15, elite_count=2)
    settings.update(overrides)
    return ga.run_genetic_algorithm(problem, rng=random.Random(seed), **settings)

@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("elite_count", [0, 1, 5])
def test_history_never_decreases(mode, elite_count):
    result = run(make_problem(mode), elite_count=elite_count)
    history = result["history"]

    assert len(history) == 15 + 1                     
    assert all(later >= earlier for earlier, later in zip(history, history[1:]))
    assert history[-1] == result["best_value"]


@pytest.mark.parametrize("mode", MODES)
def test_best_chromosome_value_weight_and_fitness_agree(mode):
    problem = make_problem(mode)
    result = run(problem)
    chromosome = result["best_chromosome"]

    assert problem.is_valid_chromosome(chromosome)
    assert calculate_chromosome_value(chromosome, problem.items) == result["best_value"]
    assert calculate_chromosome_weight(chromosome, problem.items) == result["best_weight"]
    assert result["best_weight"] <= problem.capacity
    assert calculate_chromosome_fitness(chromosome, problem.capacity, problem.items) == result["fitness_score"]


@pytest.mark.parametrize("mode", MODES)
def test_evaluation_counter_matches_the_real_number_of_evaluations(mode, monkeypatch):
    real = {"count": 0}
    original = ga.evaluate_population_fitness

    def counting(population, capacity, items , **kwargs):
        real["count"] += len(population)
        return original(population, capacity, items , **kwargs)

    monkeypatch.setattr(ga, "evaluate_population_fitness", counting)
    result = run(make_problem(mode), population_size=21, generations=12)      

    assert result["fitness_evaluations"] == real["count"] == 21 * (12 + 1)

@pytest.mark.parametrize("mode", MODES)
def test_same_seed_gives_the_same_result(mode):
    problem = make_problem(mode)
    first, second = run(problem, seed=3), run(problem, seed=3)
    first.pop("execution_time"), second.pop("execution_time")
    assert first == second

@pytest.mark.parametrize("mode", MODES)
def test_next_generation_keeps_the_population_size_and_the_elites(mode):
    problem = make_problem(mode)
    rng = random.Random(5)
    for size in (10, 11):
        evaluated = ga.evaluate_population(ga.initialize_population(problem, size, rng), problem)
        best_chromosomes = ga.select_elites(evaluated, 3)

        next_generation = ga.create_next_generation(evaluated, problem, elite_count=3, population_size=size, rng=rng)

        assert len(next_generation) == size
        assert next_generation[:3] == best_chromosomes
        assert all(problem.is_feasible_chromosome(chromosome) for chromosome in next_generation)


def test_select_elites_returns_the_best_first_and_copies_them():
    evaluated = [{"chromosome": [0], "fitness_score": 1},
                 {"chromosome": [1], "fitness_score": 9},
                 {"chromosome": [2], "fitness_score": 5}]
    elites = ga.select_elites(evaluated, 2)

    assert elites == [[1], [2]]
    elites[0][0] = 99
    assert evaluated[1]["chromosome"] == [1]      

def test_a_worse_generation_never_replaces_the_best_so_far():
    best = {"chromosome": [1], "fitness_score": 10, "value": 10, "weight": 1}
    worse = {"chromosome": [0], "fitness_score": 4, "value": 4, "weight": 1}
    better = {"chromosome": [1], "fitness_score": 12, "value": 12, "weight": 1}

    assert ga.update_best(best, worse) is best
    assert ga.update_best(best, better) is better

@pytest.mark.parametrize("bad_settings", [
    {"population_size": 0}, {"generations": -1}, {"elite_count": 20}, {"crossover_rate": 1.5},
    {"mutation_rate": -0.1}, {"selection_method": "unknown"}, {"crossover_method": "unknown"},
    {"tournament_size": 0}, {"mutation_method": "swap"},          # swap is a 0-1 method, the problem is unbounded
])
def test_invalid_settings_are_rejected(bad_settings):
    with pytest.raises(ValueError):
        run(make_problem("unbounded"), **bad_settings)

@pytest.mark.parametrize("mode,method", [("0-1", "swap"), ("unbounded", "random_reset")])
def test_every_mutation_method_runs(mode, method):
    result = run(make_problem(mode), mutation_method=method, mutation_rate=0.5)
    assert result["mutation_method"] == method