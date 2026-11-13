import math

def calculate_chromosome_weight(chromosome , items ):
    if len(chromosome) != len(items):
        raise ValueError("Chromosome and items must have equal length")
    return sum (chromosome[n] * items[n]['weight'] 
                for n in range(len(chromosome)))


def calculate_chromosome_value(chromosome , items ):
    if len(chromosome) != len(items):
        raise ValueError("Chromosome and items must have equal length")
    return sum(chromosome[n]*items[n]['value']
               for n in range(len(chromosome)))



def calculate_chromosome_fitness(chromosome ,capacity ,items ):
    weight= calculate_chromosome_weight(chromosome , items )
    value= calculate_chromosome_value(chromosome , items )
    
    if weight <= capacity :
        fitness_score=value 
    else:
        excess_weight = weight - capacity 
        fitness_score = 0.01/(excess_weight + 1)

    if not isinstance(fitness_score, (int, float)) or not math.isfinite(fitness_score):
        raise ValueError("Fitness score must be a finite number")
    if fitness_score < 0:
        raise ValueError("Fitness score must be nonnegative")
        
    return fitness_score


def evaluate_population_fitness( population , capacity ,items ):
    evaluated_population = []
    for chromosome in population :
        fitness_score = calculate_chromosome_fitness(chromosome , capacity , items )
        evaluated_population.append(
            {
            'chromosome':chromosome , 
            'fitness_score':fitness_score
            }
            )

    return evaluated_population

