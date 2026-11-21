import random


def bit_flip_mutation(chromosome, mutation_rate=0.01, rng=None):
    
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


def integer_mutation(chromosome, mutation_rate=0.01, rng=None, max_copies=None):
    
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
            step = rng.choice((-1, 1))
            upper = max_copies[i] if max_copies is not None else None
            mutated_chromosome[i] = max(0, mutated_chromosome[i] + step)
            if upper is not None:
                mutated_chromosome[i] = min(upper, mutated_chromosome[i])

    return mutated_chromosome


def swap_mutation(chromosome, rng=None):
    if rng is None:
        rng = random.Random()

    mutated_chromosome = chromosome.copy()

    selected = [i for i, x in enumerate(mutated_chromosome) if x == 1]
    unselected = [i for i, x in enumerate(mutated_chromosome) if x == 0]

    if selected and unselected:
        i = rng.choice(selected)
        j = rng.choice(unselected)
        mutated_chromosome[i], mutated_chromosome[j] = 0, 1

    return  mutated_chromosome


def random_reset_mutation(chromosome, max_copies, rng=None):
    if rng is None:
        rng = random.Random()

    mutated_chromosome = chromosome.copy()

    i = rng.randrange(len( mutated_chromosome))
    mutated_chromosome[i] = rng.randint(0, max_copies[i])

    return  mutated_chromosome
