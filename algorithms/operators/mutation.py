import random


def bit_flip_mutation(chromosome, mutation_rate=0.01, rng=None):
    """
    Perform bit-flip mutation on a 0-1 chromosome.
    """

    if not 0 <= mutation_rate <= 1:
        raise ValueError("Mutation rate must be between 0 and 1")

    if any(gene not in (0, 1) for gene in chromosome):
        raise ValueError("Bounded chromosomes must contain only 0 and 1")

    if rng is None:
        rng = random.Random()

    mutated_chromosome = chromosome.copy()

    for i in range(len(mutated_chromosome)):

        if rng.random() < mutation_rate:

            mutated_chromosome[i] = 1 - mutated_chromosome[i]

    return mutated_chromosome


def integer_mutation(chromosome, mutation_rate=0.01, rng=None):
    """
    Perform integer mutation on an unbounded chromosome.
    """

    if not 0 <= mutation_rate <= 1:
        raise ValueError("Mutation rate must be between 0 and 1")

    if any(
        not isinstance(gene, int) or gene < 0
        for gene in chromosome
    ):
        raise ValueError(
            "Unbounded chromosomes must contain non-negative integers"
        )

    if rng is None:
        rng = random.Random()

    mutated_chromosome = chromosome.copy()

    for i in range(len(mutated_chromosome)):

        if rng.random() < mutation_rate:

            if mutated_chromosome[i] == 0:

                mutated_chromosome[i] += 1

            else:

                mutation_direction = rng.choice([-1, 1])

                mutated_chromosome[i] += mutation_direction

    return mutated_chromosome