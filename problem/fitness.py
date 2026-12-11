
import math


def _check_genes(chromosome, items, mode=None):
    
    if len(chromosome) != len(items):
        raise ValueError("Chromosome and items must have equal length")
    for gene in chromosome:
        if isinstance(gene, bool) or not isinstance(gene, int):
            raise ValueError("Genes must be integers")
        if gene < 0:
            raise ValueError("Genes must be nonnegative")
        if mode == "0-1" and gene > 1:
            raise ValueError("0-1 chromosomes may only contain 0 and 1")


def calculate_chromosome_weight(chromosome, items):
    if len(chromosome) != len(items):
        raise ValueError("Chromosome and items must have equal length")
    return sum(g * it["weight"] for g, it in zip(chromosome, items))


def calculate_chromosome_value(chromosome, items):
    if len(chromosome) != len(items):
        raise ValueError("Chromosome and items must have equal length")
    return sum(g * it["value"] for g, it in zip(chromosome, items))


def calculate_chromosome_fitness(chromosome, capacity, items, mode=None):
  
    _check_genes(chromosome, items, mode)

    weight = calculate_chromosome_weight(chromosome, items)
    value = calculate_chromosome_value(chromosome, items)

    fitness_score = value if weight <= capacity else 0

    if not isinstance(fitness_score, (int, float)) or not math.isfinite(fitness_score):
        raise ValueError("Fitness score must be a finite number")
    if fitness_score < 0:
        raise ValueError("Fitness score must be nonnegative")

    return fitness_score


def evaluate_population_fitness(population, capacity, items, mode=None):
    return [
        {
            "chromosome": chromosome,
            "fitness_score": calculate_chromosome_fitness(chromosome, capacity, items, mode),
        }
        for chromosome in population
    ]
