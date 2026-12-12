import random
import time
from problem.generator import random_population

from problem.fitness import (
    evaluate_population_fitness,
    calculate_chromosome_value,
    calculate_chromosome_weight,
)
from algorithms.operators.selection import tournament_selection, roulette_wheel_selection
from algorithms.operators.crossover import single_point_crossover, two_point_crossover
from algorithms.operators.mutation import (
bit_flip_mutation, swap_mutation, integer_mutation, random_reset_mutation,
)

SELECTION_METHODS = ("tournament", "roulette")

CROSSOVER_METHODS = {
    "single_point": (single_point_crossover, 2),
    "two_point": (two_point_crossover, 3),
}

MUTATION_METHODS = {
    "0-1": ("bit_flip", "swap"),
    "unbounded": ("integer", "random_reset"),
}

def _rng(rng):
 
    return rng if rng is not None else random.Random()

def default_mutation_method(problem):
    return MUTATION_METHODS[problem.mode][0]

def initialize_population(problem, population_size, rng=None):
  
    return random_population(problem, population_size, _rng(rng))

def evaluate_population(population, problem):
    return evaluate_population_fitness(
        population,
        problem.capacity,
        problem.items,
        mode=problem.mode
    )

def find_best_individual(evaluated, problem):
   
    if not evaluated:
        raise ValueError("Population cannot be empty")

    best = max(evaluated, key=lambda individual: individual["fitness_score"])
    chromosome = best["chromosome"].copy()
    return {
        "chromosome": chromosome,
        "fitness_score": best["fitness_score"],
        "value": calculate_chromosome_value(chromosome, problem.items),
        "weight": calculate_chromosome_weight(chromosome, problem.items),
    }

def update_best(best_so_far, candidate):
    if candidate["fitness_score"] > best_so_far["fitness_score"]:
        return candidate
    return best_so_far

def select_parent(evaluated_population, selection_method="tournament", tournament_size=3, rng=None):
    rng = _rng(rng)
    if selection_method == "tournament":
        return tournament_selection(evaluated_population, tournament_size, rng)
    if selection_method == "roulette":
        return roulette_wheel_selection(evaluated_population, rng)
    raise ValueError("Invalid selection method. Choose 'tournament' or 'roulette'.")

def apply_crossover(parent1, parent2, crossover_method="single_point", crossover_rate=0.8, rng=None):
  
    if not 0 <= crossover_rate <= 1:
        raise ValueError("Crossover rate must be between 0 and 1")
    if crossover_method not in CROSSOVER_METHODS:
        raise ValueError("Unknown crossover method")

    rng = _rng(rng)
    operator, min_genes = CROSSOVER_METHODS[crossover_method]
    if rng.random() >= crossover_rate or len(parent1) < min_genes:
        return parent1.copy(), parent2.copy()
    return operator(parent1, parent2, rng=rng)

def apply_mutation(chromosome, problem, mutation_method=None, mutation_rate=0.01, rng=None):
    if not 0 <= mutation_rate <= 1:
        raise ValueError("Mutation rate must be between 0 and 1")
    rng = _rng(rng)
    if mutation_method is None:
        mutation_method = default_mutation_method(problem)
    if mutation_method not in MUTATION_METHODS[problem.mode]:
        raise ValueError(f"Mutation method {mutation_method!r} is incompatible with mode {problem.mode!r}")

    if mutation_method == "bit_flip":
        return bit_flip_mutation(chromosome, mutation_rate, rng)

    limits = [problem.max_copies(i) for i in range(problem.n)]
    if mutation_method == "integer":
        return integer_mutation(chromosome, mutation_rate, rng, limits)

    if rng.random() >= mutation_rate: 
        return chromosome.copy()
    if mutation_method == "swap":
        return swap_mutation(chromosome, rng)
    return random_reset_mutation(chromosome, limits, rng)

def select_elites(evaluated_population, elite_count):

    ranked = sorted(evaluated_population, key=lambda individual: individual["fitness_score"], reverse=True)
    return [individual["chromosome"].copy() for individual in ranked[:elite_count]]

def create_next_generation(evaluated_population, problem, elite_count=2, population_size=100,
                           selection_method="tournament", tournament_size=3,
                           crossover_method="single_point", crossover_rate=0.8,
                           mutation_rate=0.01, mutation_method=None, rng=None):
    if not evaluated_population:
        raise ValueError("Population cannot be empty")
    if not 0 <= elite_count < population_size:
        raise ValueError("Invalid elite count")

    rng = _rng(rng)
    next_generation = select_elites(evaluated_population, elite_count)

    while len(next_generation) < population_size:
        parent1 = select_parent(evaluated_population, selection_method, tournament_size, rng)
        parent2 = select_parent(evaluated_population, selection_method, tournament_size, rng)

        children = apply_crossover(parent1, parent2, crossover_method, crossover_rate, rng)
        for child in children:
            child = apply_mutation(child, problem, mutation_method, mutation_rate, rng)
            next_generation.append(type(problem).repair_chromosome(child, problem))

    return next_generation[:population_size]       

def check_parameters(problem, population_size, generations, elite_count, selection_method,
                     tournament_size, crossover_method, crossover_rate, mutation_rate, mutation_method):
    if type(population_size) is not int or population_size <= 0:
        raise ValueError("Population size must be a positive integer")
    if type(generations) is not int or generations < 0:
        raise ValueError("Generations must be a non-negative integer")
    if type(elite_count) is not int or not 0 <= elite_count < population_size:
        raise ValueError("Elite count must be an integer smaller than population size")
    if not 0 <= crossover_rate <= 1:
        raise ValueError("Invalid crossover rate")
    if not 0 <= mutation_rate <= 1:
        raise ValueError("Invalid mutation rate")
    if selection_method not in SELECTION_METHODS:
        raise ValueError("Unknown selection method")
    if crossover_method not in CROSSOVER_METHODS:
        raise ValueError("Unknown crossover method")
    if mutation_method not in MUTATION_METHODS[problem.mode]:
        raise ValueError(
            f"Mutation method for {problem.mode} must be one of {MUTATION_METHODS[problem.mode]}"
        )
    if selection_method == "tournament":
        if type(tournament_size) is not int or not 1 <= tournament_size <= population_size:
            raise ValueError("Invalid tournament size")

def run_genetic_algorithm(problem, elite_count=2, population_size=100, generations=100,
                          selection_method="tournament", tournament_size=3,
                          crossover_method="single_point", crossover_rate=0.8,
                          mutation_rate=0.01, mutation_method=None, rng=None):
    if mutation_method is None:
        mutation_method = default_mutation_method(problem)
    check_parameters(problem, population_size, generations, elite_count, selection_method,
                     tournament_size, crossover_method, crossover_rate, mutation_rate, mutation_method)
    rng = _rng(rng)

    start_time = time.perf_counter()

    evaluated_population = evaluate_population(initialize_population(problem, population_size, rng), problem)
    evaluations = len(evaluated_population)              
    best = find_best_individual(evaluated_population, problem)
    history = [best["value"]]                            
    for _ in range(generations):
        population = create_next_generation(
            evaluated_population, problem, elite_count, population_size, selection_method,
            tournament_size, crossover_method, crossover_rate, mutation_rate, mutation_method, rng)

        evaluated_population = evaluate_population(population, problem)
        evaluations += len(evaluated_population)

        best = update_best(best, find_best_individual(evaluated_population, problem))
        history.append(best["value"])

    return {
        "mode": problem.mode,
        "best_chromosome": best["chromosome"],
        "best_value": best["value"],
        "best_weight": best["weight"],
        "fitness_score": best["fitness_score"],
        "history": history,
        "generations_completed": len(history) - 1,
        "fitness_evaluations": evaluations,
        "execution_time": time.perf_counter() - start_time,
        "local_search_evaluations": 0,
        "neighbor_candidates": 0,
        "accepted_moves": 0,
        "mutation_method": mutation_method,
    }