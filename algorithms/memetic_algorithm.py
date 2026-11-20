import random
import time

from problem.generator import random_population

from problem.fitness import (
    evaluate_population_fitness,
    calculate_chromosome_value,
    calculate_chromosome_weight
)

from algorithms.operators.selection import (
    tournament_selection,
    roulette_wheel_selection
)

from algorithms.operators.crossover import (
    single_point_crossover,
    two_point_crossover
)

from algorithms.operators.mutation import (
    integer_mutation,
    bit_flip_mutation
)

from algorithms.local_search import repair_chromosome, hill_climbing


def initialize_population(problem, population_size, rng=None):
    if rng is None:
        rng = random.Random()

    return random_population(problem, population_size, rng)


def evaluate_population(population, problem):
    return evaluate_population_fitness(
        population,
        problem.capacity,
        problem.items
    )


def find_best_individual(evaluated_population, problem):
    if not evaluated_population:
        raise ValueError("Population cannot be empty")

    best_individual = max(
        evaluated_population,
        key=lambda individual: individual["fitness_score"]
    )

    chromosome = best_individual["chromosome"].copy()

    return {
        "chromosome": chromosome,
        "fitness_score": best_individual["fitness_score"],
        "value": calculate_chromosome_value(
            chromosome,
            problem.items
        ),
        "weight": calculate_chromosome_weight(
            chromosome,
            problem.items
        )
    }


def select_parent(
    evaluated_population,
    selection_method="tournament",
    tournament_size=3,
    rng=None
):
    if rng is None:
        rng = random.Random()

    if selection_method == "tournament":
        return tournament_selection(
            evaluated_population,
            tournament_size,
            rng
        )

    elif selection_method == "roulette":
        return roulette_wheel_selection(
            evaluated_population,
            rng
        )

    else:
        raise ValueError(
            "Invalid selection method. Choose 'tournament' or 'roulette'."
        )


def apply_crossover(
    parent1,
    parent2,
    crossover_method="single_point",
    crossover_rate=0.8,
    rng=None
):
    if not 0 <= crossover_rate <= 1:
        raise ValueError("Invalid crossover rate")

    if rng is None:
        rng = random.Random()

    if rng.random() >= crossover_rate:
        return parent1.copy(), parent2.copy()

    if crossover_method == "single_point":
        if len(parent1) < 2:
            return parent1.copy(), parent2.copy()

        return single_point_crossover(
            parent1,
            parent2,
            rng=rng
        )

    elif crossover_method == "two_point":
        if len(parent1) < 3:
            return parent1.copy(), parent2.copy()

        return two_point_crossover(
            parent1,
            parent2,
            rng=rng
        )

    else:
        raise ValueError("Unknown crossover method")


def apply_mutation(
    chromosome,
    problem,
    mutation_rate=0.01,
    rng=None
):
    if problem.mode == "0-1":
        return bit_flip_mutation(
            chromosome,
            mutation_rate=mutation_rate,
            rng=rng
        )

    elif problem.mode == "unbounded":
        return integer_mutation(
            chromosome,
            mutation_rate=mutation_rate,
            rng=rng
        )

    else:
        raise ValueError("Unknown Knapsack mode")


def improve_individual(
    chromosome,
    problem,
    local_search_rate,
    max_local_search_steps,
    rng
):
    if rng.random() < local_search_rate:
        result = hill_climbing(
            chromosome,
            problem,
            max_steps=max_local_search_steps
        )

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
    local_search_rate=0.2,
    max_local_search_steps=100,
    rng=None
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

        child1 = repair_chromosome(
            child1,
            problem,
            rng
        )

        child2 = repair_chromosome(
            child2,
            problem,
            rng
        )

        child1 = apply_mutation(
            child1,
            problem,
            mutation_rate,
            rng
        )

        child2 = apply_mutation(
            child2,
            problem,
            mutation_rate,
            rng
        )

        child1 = repair_chromosome(
            child1,
            problem,
            rng
        )

        child2 = repair_chromosome(
            child2,
            problem,
            rng
        )

        child1 = improve_individual(
            child1,
            problem,
            local_search_rate,
            max_local_search_steps,
            rng
        )

        next_generation.append(child1)

        if len(next_generation) < population_size:

            child2 = improve_individual(
                child2,
                problem,
                local_search_rate,
                max_local_search_steps,
                rng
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
            local_search_rate=local_search_rate,
            max_local_search_steps=max_local_search_steps,
            rng=rng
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
        "execution_time": elapsed_time
    }