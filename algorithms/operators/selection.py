import random
import math

def tournament_selection(
    population,     #list of chromosomes
    fitness_scores,
    tournament_size = 3,
    rng = None
):
    if not population:
        raise ValueError("Population cannot be empty")
    
    if len(population) != len(fitness_scores):
        raise ValueError("Population and fitness scores must have equal lengths")

    if tournament_size <= 0:
        raise ValueError("Tournament size must be positive")

    if tournament_size > len(population):
        raise ValueError("Tournament size cannot exceed population size")

    for score in fitness_scores:
            if not isinstance(score, (int,float)) or not math.isfinite(score):
                raise ValueError("Fitness scores must be finite numbers")

    if rng is None:
        rng = random.Random()

    selected_indices = rng.sample(
        range(len(population)), tournament_size
    )

    winner_index = max(
        selected_indices, 
        key = lambda i : fitness_scores[i]
    )

    return list(population[winner_index])



def roulette_wheel_selection(
    population,
    fitness_scores,
    rng = None
):
    if not population:
            raise ValueError("Population cannot be empty")
        
    if len(population) != len(fitness_scores):
        raise ValueError("Population and fitness scores must have equal lengths")

    for score in fitness_scores:
        if not isinstance(score, (int,float)) or not math.isfinite(score):
            raise ValueError("Fitness scores must be finite numbers")

        if score < 0:
            raise ValueError("Roulette Wheel Selection requires nonnegative fitness")

    if rng is None:
        rng = random.Random()

    total_fitness = sum(fitness_scores)

    if total_fitness == 0:
        selected_parent = rng.choice(population)
    else:
        selected_parent = rng.choices(
            population, 
            weights = fitness_scores, 
            k = 1
        )[0]

    return list(selected_parent)
