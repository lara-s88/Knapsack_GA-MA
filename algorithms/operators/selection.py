import random

def tournament_selection(
    population,     #list of chromosomes
    tournament_size = 3,
    rng = None
):
    if not population:
        raise ValueError("Population cannot be empty")

    if tournament_size <= 0:
        raise ValueError("Tournament size must be positive")

    if tournament_size > len(population):
        raise ValueError("Tournament size cannot exceed population size")

    if rng is None:
        rng = random.Random()

    selected_indices = rng.sample(
        range(len(population)), tournament_size
    )

    winner_index = max(
        selected_indices, 
        key = lambda i : population[i]["fitness_score"]
    )

    return population[winner_index]["chromosome"].copy()



def roulette_wheel_selection(
    population,
    rng = None
):
    if not population:
        raise ValueError("Population cannot be empty")

    for individual in population:
        if "fitness_score" not in individual or "chromosome" not in individual:
            raise ValueError(
                "Each individual must have a chromosome and fitness score."
            )
    
    if rng is None:
        rng = random.Random()

    fitness_scores = [
        individual["fitness_score"] for individual in population
    ]

    total_fitness = sum(fitness_scores)
    
    if total_fitness == 0:
        selected_parent = rng.choice(population)
    else:
        selected_parent = rng.choices(
            population, 
            weights = fitness_scores, 
            k = 1
        )[0]

    return selected_parent["chromosome"].copy()
