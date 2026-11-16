import random
from problem.generator import random_population
from problem.fitness import calculate_chromosome_fitness, evaluate_population_fitness  ,calculate_chromosome_value,calculate_chromosome_weight 
from operators.selection import tournament_selection,roulette_wheel_selection
from operators.crossover import single_point_crossover, two_point_crossover
from operators.mutation import integer_mutation, bit_flip_mutation

def initialize_population(problem , population_size , rng = None):
    if rng is None:
        rng = random.Random()

    population = random_population(problem, population_size, rng)
    return population

def evaluate_population(problem, population):
    evaluated = evaluate_population_fitness(population, problem.capacity , problem.items )
    return evaluated

def find_best_individual(evaluated, problem ):
    if not evaluated:
        raise ValueError ("Invalid empty population ")
    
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
        



