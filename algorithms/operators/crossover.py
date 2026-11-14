import random


def single_point_crossover(parent1, parent2, rng=None):
    """
    Perform single-point crossover between two chromosomes.

    Works for both 0-1 and unbounded knapsack chromosomes.
    """

    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same length")

    if len(parent1) < 2:
        raise ValueError("Chromosomes must contain at least 2 genes")

    if rng is None:
        rng = random.Random()

    crossover_point = rng.randint(1, len(parent1) - 1)

    child1 = parent1[:crossover_point] + parent2[crossover_point:]
    child2 = parent2[:crossover_point] + parent1[crossover_point:]

    return child1, child2


def two_point_crossover(parent1, parent2, rng=None):
    """
    Perform two-point crossover between two chromosomes.

    Works for both 0-1 and unbounded knapsack chromosomes.
    """

    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same length")

    if len(parent1) < 3:
        raise ValueError("Chromosomes must contain at least 3 genes")

    if rng is None:
        rng = random.Random()

    point1, point2 = sorted(
        rng.sample(range(1, len(parent1)), 2)
    )

    child1 = (
        parent1[:point1]
        + parent2[point1:point2]
        + parent1[point2:]
    )

    child2 = (
        parent2[:point1]
        + parent1[point1:point2]
        + parent2[point2:]
    )

    return child1, child2