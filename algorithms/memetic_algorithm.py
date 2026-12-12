import random
import time

from algorithms.local_search import  hill_climbing
from algorithms.genetic_algorithm import (
    initialize_population,
    evaluate_population,
    find_best_individual,
    select_parent,
    apply_crossover,
    apply_mutation,
    default_mutation_method,
    check_parameters,
)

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
            counters["local_search_calls"] = counters.get("local_search_calls", 0) + 1
            counters["local_search_evaluations"] =( 
                counters.get("local_search_evaluations", 0)+ result["evaluations"])
            counters["accepted_moves"] = counters.get("accepted_moves", 0) + result["steps"]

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
    max_local_search_steps=20,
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
    max_local_search_steps=20,
    rng=None
):
    if mutation_method is None:
        mutation_method = default_mutation_method(problem)

    check_parameters(
        problem, population_size, generations, elite_count, selection_method,
        tournament_size, crossover_method, crossover_rate, mutation_rate, mutation_method
    )

    if not 0 <= local_search_rate <= 1:
        raise ValueError("Invalid local search rate")
    if type(max_local_search_steps) is not int or max_local_search_steps < 0:
        raise ValueError("Invalid maximum local search steps")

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
                "neighbor_candidates": 0, "feasible_neighbors": 0,
                "accepted_moves": 0}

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
        "execution_time": elapsed_time,
        "mutation_method": mutation_method
    }
