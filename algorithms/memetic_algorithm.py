import random
import time

from problem.generator import random_population
from problem.fitness import  evaluate_population_fitness,calculate_chromosome_value, calculate_chromosome_weight
from algorithms.operators.selection import tournament_selection,roulette_wheel_selection
from algorithms.operators.crossover import single_point_crossover,two_point_crossover
from algorithms.operators.mutation import integer_mutation, bit_flip_mutation, swap_mutation, random_reset_mutation
from algorithms.local_search import  hill_climbing
from algorithms.genetic_algorithm import (initialize_population,evaluate_population,find_best_individual,select_parent,apply_crossover,apply_mutation)




def improve_individual(
    chromosome,
    problem,
    local_search_rate,
    max_local_search_steps,
    rng,
    counters=None
):
    if local_search_rate>0 and rng.random() < local_search_rate :
        result = hill_climbing(
            chromosome,
            problem,
            max_steps=max_local_search_steps,
            counters=counters
        )
        if counters is not None:
            counters["local_search_calls"] += 1
            counters["local_search_evaluations"] += result["evaluations"]
            counters["accepted_moves"] += result["steps"]

        return result["chromosome"]

    return chromosome.copy()


def create_next_generation(
    evaluated_population,
    problem,
    elite_count=2,
    population_size=100,
    selection_method="tournament",
    tournament_size=3,
    crossover_method="single_point",
    crossover_rate=0.8,
    mutation_rate=0.01,
    mutation_method=None,
    local_search_rate=0.2,
    max_local_search_steps=100,
    rng=None,
    counters=None
):
    if rng is None:
        rng = random.Random()

    if not evaluated_population:
        raise ValueError("Population cannot be empty")

    if not 0 <= elite_count < population_size:
        raise ValueError("Invalid elite count")

    sorted_population = sorted(
        evaluated_population,
        key=lambda individual: individual["fitness_score"],
        reverse=True
    )

    next_generation = [
        individual["chromosome"].copy()
        for individual in sorted_population[:elite_count]
    ]

    while len(next_generation) < population_size:

        parent1 = select_parent(
            evaluated_population,
            selection_method,
            tournament_size,
            rng
        )

        parent2 = select_parent(
            evaluated_population,
            selection_method,
            tournament_size,
            rng
        )

        child1, child2 = apply_crossover(
            parent1,
            parent2,
            crossover_method,
            crossover_rate,
            rng
        )


        child1 = apply_mutation(child1, problem, mutation_method, mutation_rate, rng)

        child2 = apply_mutation(child2,problem,mutation_method,mutation_rate,rng)

        child1 = type(problem).repair_chromosome(child1, problem)
        child2 = type(problem).repair_chromosome(child2, problem)

        child1 = improve_individual(
            child1,
            problem,
            local_search_rate,
            max_local_search_steps,
            rng,
            counters
        )

        next_generation.append(child1)

        if len(next_generation) < population_size:

            child2 = improve_individual(
                child2,
                problem,
                local_search_rate,
                max_local_search_steps,
                rng,
                counters
            )

            next_generation.append(child2)

    return next_generation


def run_memetic_algorithm(
    problem,
    elite_count=2,
    population_size=100,
    generations=100,
    selection_method="tournament",
    tournament_size=3,
    crossover_method="single_point",
    crossover_rate=0.8,
    mutation_rate=0.01,
    mutation_method=None,
    local_search_rate=0.2,
    max_local_search_steps=100,
    rng=None
):
    if not isinstance(population_size, int) or population_size <= 0:
        raise ValueError("Population size must be a positive integer")

    if not isinstance(generations, int) or generations < 0:
        raise ValueError("Generations must be a non negative integer")

    if not isinstance(elite_count, int) or not 0 <= elite_count < population_size:
        raise ValueError("Elite count must be smaller than population size")

    if not 0 <= crossover_rate <= 1:
        raise ValueError("Invalid crossover rate")

    if not 0 <= mutation_rate <= 1:
        raise ValueError("Invalid mutation rate")

    if not 0 <= local_search_rate <= 1:
        raise ValueError("Invalid local search rate")

    if not isinstance(max_local_search_steps, int) or max_local_search_steps < 0:
        raise ValueError("Invalid maximum local search steps")

    if selection_method not in ("tournament", "roulette"):
        raise ValueError("Unknown selection method")

    if crossover_method not in ("single_point", "two_point"):
        raise ValueError("Unknown crossover method")

    if selection_method == "tournament":
        if not isinstance(tournament_size, int) or not 1 <= tournament_size <= population_size:
            raise ValueError("Invalid tournament size")

    if rng is None:
        rng = random.Random()

    start_time = time.perf_counter()

    population = initialize_population(
        problem,
        population_size,
        rng
    )

    evaluated_population = evaluate_population(
        population,
        problem
    )

    best_individual = find_best_individual(
        evaluated_population,
        problem
    )

    history = [best_individual["value"]]
    counters = {"local_search_calls": 0, "local_search_evaluations": 0,
                "neighbor_candidates": 0, "accepted_moves": 0}

    for _ in range(generations):

        population = create_next_generation(
            evaluated_population=evaluated_population,
            problem=problem,
            elite_count=elite_count,
            population_size=population_size,
            selection_method=selection_method,
            tournament_size=tournament_size,
            crossover_method=crossover_method,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            mutation_method=mutation_method,
            local_search_rate=local_search_rate,
            max_local_search_steps=max_local_search_steps,
            rng=rng,
            counters=counters
        )

        evaluated_population = evaluate_population(
            population,
            problem
        )

        current_best = find_best_individual(
            evaluated_population,
            problem
        )

        if current_best["fitness_score"] > best_individual["fitness_score"]:
            best_individual = current_best

        history.append(best_individual["value"])

    elapsed_time = time.perf_counter() - start_time

    return {
        "mode": problem.mode,
        "best_chromosome": best_individual["chromosome"],
        "best_value": best_individual["value"],
        "best_weight": best_individual["weight"],
        "fitness_score": best_individual["fitness_score"],
        "history": history,
        "generations_completed": generations,
        "fitness_evaluations": population_size * (generations + 1),
        **counters,
        "total_evaluations": population_size * (generations + 1) + counters["local_search_evaluations"],
        "execution_time": elapsed_time
    }
