import random
import time
from problem.generator import random_population
from problem.fitness import evaluate_population_fitness  ,calculate_chromosome_value,calculate_chromosome_weight 
from algorithms.operators.selection import tournament_selection,roulette_wheel_selection
from algorithms.operators.crossover import single_point_crossover, two_point_crossover
from algorithms.operators.mutation import integer_mutation, bit_flip_mutation,swap_mutation, random_reset_mutation


def initialize_population(problem , population_size , rng = None):
    if rng is None:
        rng = random.Random()

    population = random_population(problem, population_size, rng)
    return population

def evaluate_population(population,problem):
    evaluated = evaluate_population_fitness(population, problem.capacity , problem.items )
    return evaluated

def find_best_individual(evaluated, problem):
    if not evaluated:
        raise ValueError ("Population cannot be empty")
    
    best_individual= max(evaluated,key = lambda individual : individual["fitness_score"])
    chromosome=best_individual["chromosome"].copy()
  
    return {
            "chromosome": chromosome,
            "fitness_score": best_individual["fitness_score"],
            "value": calculate_chromosome_value( chromosome , problem.items ),
            "weight": calculate_chromosome_weight(chromosome , problem.items )
        }


def select_parent(evaluated_population , selection_method = "tournament", tournament_size = 3, rng = None):
    if rng is None:
        rng = random.Random()

    if selection_method == "tournament":
        return tournament_selection(evaluated_population, tournament_size, rng)
    elif selection_method == "roulette":
        return roulette_wheel_selection(evaluated_population, rng)
    else:
        raise ValueError("Invalid selection method. Choose 'tournament' or 'roulette'.")
        


def apply_crossover(parent1,parent2,crossover_method = "single_point", crossover_rate = 0.8,rng = None):
    if not 0 <= crossover_rate <= 1:
        raise ValueError("Crossover rate must be between 0 and 1")
    
    if rng is None:
        rng = random.Random()

    if rng.random() >= crossover_rate:
        return parent1.copy(), parent2.copy()

    if crossover_method == "single_point":
        if len(parent1) < 2:
            return parent1.copy(), parent2.copy()

        return single_point_crossover(parent1, parent2, rng=rng)

    if crossover_method == "two_point":
        if len(parent1) < 3:
            return parent1.copy(), parent2.copy()

        return two_point_crossover(parent1, parent2, rng=rng)

    else:
        raise ValueError("Unknown crossover method")


def apply_mutation(chromosome, problem, mutation_method=None, mutation_rate=0.01, rng=None):
    if rng is None:
        rng = random.Random()
    if mutation_method is None:
        mutation_method = "bit_flip" if problem.mode == "0-1" else "integer"

    if mutation_method == "bit_flip" and problem.mode == "0-1":
        return bit_flip_mutation(chromosome, mutation_rate, rng)
    
    if mutation_method == "swap" and problem.mode == "0-1":
        return swap_mutation(chromosome, rng) if rng.random() < mutation_rate else chromosome.copy()
    
    limits = [problem.max_copies(i) for i in range(problem.n)]

    if mutation_method == "integer" and problem.mode == "unbounded":
        return integer_mutation(chromosome, mutation_rate, rng, limits)
    
    if mutation_method == "random_reset" and problem.mode == "unbounded":
        return random_reset_mutation(chromosome, limits, rng) if rng.random() < mutation_rate else chromosome.copy()
    
    raise ValueError(f"Mutation method {mutation_method!r} is incompatible with mode {problem.mode!r}")


def create_next_generation(evaluated_population, problem, elite_count=2, population_size=100,selection_method = "tournament", tournament_size=3, crossover_method="single_point", crossover_rate=0.8,mutation_rate=0.01, mutation_method=None, rng=None):
    if rng is None:
        rng = random.Random()

    if not evaluated_population:
        raise ValueError ("Population cannot be empty")

    if not 0 <= elite_count < population_size:
        raise ValueError("Invalid elite count")

    sorted_population = sorted(evaluated_population, key = lambda individual : individual["fitness_score"], reverse=True)

    next_generation = [individual["chromosome"].copy()
    for individual in sorted_population[:elite_count]]

    while len(next_generation) < population_size:
        parent1 = select_parent(evaluated_population, selection_method,tournament_size,rng)
    
        parent2 = select_parent(evaluated_population, selection_method,tournament_size,rng)

        child1,child2 = apply_crossover(parent1, parent2,crossover_method,crossover_rate,rng)

        child1 = apply_mutation(child1, problem, mutation_method, mutation_rate, rng)
        child2 = apply_mutation(child2, problem, mutation_method, mutation_rate, rng)

        child1 = type(problem).repair_chromosome(child1, problem)
        child2 = type(problem).repair_chromosome(child2, problem)
        

        next_generation.append(child1)

        if len(next_generation) < population_size:
            next_generation.append(child2)

    return next_generation



def run_genetic_algorithm(problem,elite_count=2,population_size=100,generations=100,selection_method = "tournament",
                           tournament_size=3, crossover_method="single_point", crossover_rate=0.8,
                           mutation_rate=0.01, mutation_method=None, rng=None):
    if not isinstance(population_size, int) or population_size <= 0:
        raise ValueError("Population size must be a positive integer")
    
    if not isinstance(generations, int) or generations < 0:
        raise ValueError("Generations must be a non negative integer")

    if not 0 <= elite_count < population_size:
        raise ValueError("Elite count must be smaller than population size")

    if not 0 <= crossover_rate <= 1:
        raise ValueError("Invalid crossover rate")
    
    if not 0 <= mutation_rate <= 1:
        raise ValueError("Invalid mutation rate")

    if selection_method not in ("tournament", "roulette"):
        raise ValueError("Unknown selection method")
    
    if crossover_method not in ("single_point", "two_point"):
        raise ValueError("Unknown crossover method")

    if mutation_method is None:
        mutation_method = "bit_flip" if problem.mode == "0-1" else "integer"
    allowed_mutations = ("bit_flip", "swap") if problem.mode == "0-1" else ("integer", "random_reset")
    if mutation_method not in allowed_mutations:
        raise ValueError(f"Mutation method for {problem.mode} must be one of {allowed_mutations}")

    if selection_method == "tournament":
        if not 1 <= tournament_size <= population_size:
            raise ValueError("Invalid tournament size")

    if rng is None:
        rng = random.Random()

    start_time = time.perf_counter()

    population = initialize_population(problem, population_size, rng)

    evaluated_population = evaluate_population(population, problem)

    best_individual = find_best_individual(evaluated_population, problem)

    history = [best_individual["value"]]

    for generation in range(generations):
        population = create_next_generation(evaluated_population=evaluated_population, problem=problem, population_size=population_size, elite_count=elite_count, 
                                            selection_method= selection_method,  tournament_size=tournament_size,crossover_method=crossover_method, 
                                            crossover_rate=crossover_rate, mutation_rate=mutation_rate, mutation_method=mutation_method, rng=rng)

        evaluated_population = evaluate_population(population,problem)

        current_best = find_best_individual(evaluated_population, problem)

        if current_best["fitness_score"] > best_individual["fitness_score"]:
            best_individual = current_best

        history.append(best_individual["value"])

    elapsed_time = time.perf_counter() - start_time

    return {
        "mode" : problem.mode,
        "best_chromosome" : best_individual["chromosome"],
        "best_value" : best_individual["value"],
        "best_weight" : best_individual["weight"],
        "fitness_score" : best_individual["fitness_score"],
        "history" : history,
        "generations_completed" : generations,
        "fitness_evaluations" : population_size * (generations + 1),
        "execution_time": elapsed_time,
        "local_search_evaluations": 0,
        "neighbor_candidates": 0,
        "accepted_moves": 0,
        "mutation_method": mutation_method
    }
