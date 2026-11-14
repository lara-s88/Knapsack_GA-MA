import unittest
import random

from algorithms.operators.crossover import (
    single_point_crossover,
    two_point_crossover
)

from algorithms.operators.mutation import (
    bit_flip_mutation,
    integer_mutation
)


class TestCrossover(unittest.TestCase):

    def test_single_point_crossover_length(self):

        parent1 = [1, 0, 1, 1]
        parent2 = [0, 1, 0, 0]

        child1, child2 = single_point_crossover(
            parent1,
            parent2,
            random.Random(42)
        )

        self.assertEqual(len(child1), len(parent1))
        self.assertEqual(len(child2), len(parent2))

    def test_two_point_crossover_length(self):

        parent1 = [1, 0, 1, 1]
        parent2 = [0, 1, 0, 0]

        child1, child2 = two_point_crossover(
            parent1,
            parent2,
            random.Random(42)
        )

        self.assertEqual(len(child1), len(parent1))
        self.assertEqual(len(child2), len(parent2))


class TestMutation(unittest.TestCase):

    def test_bit_flip_mutation_rate_one(self):

        chromosome = [1, 0, 1, 0]

        mutated = bit_flip_mutation(
            chromosome,
            mutation_rate=1,
            rng=random.Random(42)
        )

        self.assertEqual(mutated, [0, 1, 0, 1])

    def test_integer_mutation_non_negative(self):

        chromosome = [0, 2, 3, 1]

        mutated = integer_mutation(
            chromosome,
            mutation_rate=1,
            rng=random.Random(42)
        )

        self.assertTrue(all(gene >= 0 for gene in mutated))

    def test_mutation_rate_zero(self):

        chromosome = [1, 0, 1]

        mutated = bit_flip_mutation(
            chromosome,
            mutation_rate=0,
            rng=random.Random(42)
        )

        self.assertEqual(mutated, chromosome)

    def test_original_chromosome_unchanged(self):

        chromosome = [1, 0, 1]

        bit_flip_mutation(
            chromosome,
            mutation_rate=1,
            rng=random.Random(42)
        )

        self.assertEqual(chromosome, [1, 0, 1])


if __name__ == "__main__":
    unittest.main()