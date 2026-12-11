import random
import unittest

from problem.knapsack import KnapsackProblem
from problem.fitness import (
    calculate_chromosome_weight,
    calculate_chromosome_value,
    calculate_chromosome_fitness,
    evaluate_population_fitness,
)
from problem.generator import generate_problem, random_individual, random_population

ITEMS = [
    {"weight": 3, "value": 4},
    {"weight": 4, "value": 5},
    {"weight": 2, "value": 3},
]


class TestValidity(unittest.TestCase):
    def setUp(self):
        self.p01 = KnapsackProblem(ITEMS, 7, "0-1")
        self.pub = KnapsackProblem(ITEMS, 7, "unbounded")

    def test_01_accepts_only_zero_one(self):
        self.assertTrue(self.p01.is_valid_chromosome([1, 0, 1]))
        self.assertFalse(self.p01.is_valid_chromosome([2, 0, 1]))
        self.assertFalse(self.p01.is_valid_chromosome([-1, 0, 1]))
        self.assertFalse(self.p01.is_valid_chromosome([True, 0, 1]))
        self.assertFalse(self.p01.is_valid_chromosome([1.0, 0, 1]))
        self.assertFalse(self.p01.is_valid_chromosome([1, 0]))

    def test_unbounded_accepts_nonnegative_ints_within_bound(self):

        self.assertTrue(self.pub.is_valid_chromosome([2, 1, 3]))
        self.assertFalse(self.pub.is_valid_chromosome([3, 0, 0]))
        self.assertFalse(self.pub.is_valid_chromosome([0, 0, -1]))

    def test_valid_is_not_feasible(self):
        c = [1, 1, 1]  
        self.assertTrue(self.p01.is_valid_chromosome(c))
        self.assertFalse(self.p01.is_feasible_chromosome(c))
        self.assertTrue(self.p01.is_feasible_chromosome([1, 1, 0]))  

    def test_weight_value(self):
        self.assertEqual(self.pub.chromosome_weight([1, 1, 0]), 7)
        self.assertEqual(self.pub.chromosome_value([1, 1, 0]), 9)
        self.assertEqual(calculate_chromosome_weight([2, 0, 1], ITEMS), 8)
        self.assertEqual(calculate_chromosome_value([2, 0, 1], ITEMS), 11)

    def test_bad_constructor_inputs(self):
        for bad in (
            lambda: KnapsackProblem([], 5),
            lambda: KnapsackProblem([{"weight": 0, "value": 1}], 5),
            lambda: KnapsackProblem([{"weight": 1, "value": -1}], 5),
            lambda: KnapsackProblem([{"weight": True, "value": 1}], 5),
            lambda: KnapsackProblem(ITEMS, 0),
            lambda: KnapsackProblem(ITEMS, 5, "fractional"),
        ):
            with self.assertRaises(ValueError):
                bad()

    def test_items_are_copied(self):
        items = [{"weight": 2, "value": 3}]
        p = KnapsackProblem(items, 5)
        items[0]["weight"] = 999
        self.assertEqual(p.items[0]["weight"], 2)


class TestFitness(unittest.TestCase):
    def test_feasible_gets_value(self):
        self.assertEqual(calculate_chromosome_fitness([1, 1, 0], 7, ITEMS), 9)

    def test_overweight_never_beats_feasible_zero(self):
        over = calculate_chromosome_fitness([1, 1, 1], 7, ITEMS)
        empty = calculate_chromosome_fitness([0, 0, 0], 7, ITEMS)
        self.assertLessEqual(over, empty)
        self.assertGreaterEqual(empty, 0)

    def test_negative_gene_rejected(self):

        with self.assertRaises(ValueError):
            calculate_chromosome_fitness([-1, 5, 0], 7, ITEMS)

    def test_mode_01_rejects_counts(self):
        with self.assertRaises(ValueError):
            calculate_chromosome_fitness([2, 0, 0], 7, ITEMS, mode="0-1")
        self.assertEqual(calculate_chromosome_fitness([2, 0, 0], 7, ITEMS, mode="unbounded"), 8)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            calculate_chromosome_fitness([1, 0], 7, ITEMS)

    def test_population_evaluation(self):
        out = evaluate_population_fitness([[1, 0, 0], [1, 1, 1]], 7, ITEMS)
        self.assertEqual([e["fitness_score"] for e in out], [4, 0])


class TestRepair(unittest.TestCase):
    def test_repair_always_feasible_random(self):
        rng = random.Random(0)
        for mode in ("0-1", "unbounded"):
            p = generate_problem(15, mode, seed=3)
            for _ in range(500):
                junk = [rng.randint(-5, 3 * p.max_copies(i) + 5) for i in range(p.n)]
                fixed = KnapsackProblem.repair_chromosome(junk, p)
                self.assertTrue(p.is_feasible_chromosome(fixed), (mode, junk, fixed))

    def test_repair_keeps_feasible_chromosome(self):
        p = KnapsackProblem(ITEMS, 7, "0-1")
        self.assertEqual(KnapsackProblem.repair_chromosome([1, 1, 0], p), [1, 1, 0])

    def test_repair_does_not_mutate_input(self):
        p = KnapsackProblem(ITEMS, 7, "0-1")
        c = [1, 1, 1]
        KnapsackProblem.repair_chromosome(c, p)
        self.assertEqual(c, [1, 1, 1])

    def test_repair_clips_bounds_in_01(self):
        p = KnapsackProblem(ITEMS, 100, "0-1")
        self.assertEqual(KnapsackProblem.repair_chromosome([5, -2, 1], p), [1, 0, 1])

    def test_repair_called_via_type(self):
        p = KnapsackProblem(ITEMS, 7, "unbounded")
        fixed = type(p).repair_chromosome([2, 1, 3], p)
        self.assertTrue(p.is_feasible_chromosome(fixed))

    def test_repair_rejects_bad_input(self):
        p = KnapsackProblem(ITEMS, 7, "0-1")
        with self.assertRaises(ValueError):
            KnapsackProblem.repair_chromosome([1, 1], p)
        with self.assertRaises(ValueError):
            KnapsackProblem.repair_chromosome([1, 1.5, 0], p)


class TestGenerator(unittest.TestCase):
    def test_same_seed_same_instance(self):
        a = generate_problem(20, seed=11)
        b = generate_problem(20, seed=11)
        c = generate_problem(20, seed=12)
        self.assertEqual((a.items, a.capacity), (b.items, b.capacity))
        self.assertNotEqual(a.items, c.items)

    def test_rng_and_seed_equivalent(self):
        a = generate_problem(20, rng=random.Random(5))
        b = generate_problem(20, seed=5)
        self.assertEqual((a.items, a.capacity), (b.items, b.capacity))

    def test_modes_share_same_instance(self):
        a = generate_problem(20, "0-1", seed=9)
        b = generate_problem(20, "unbounded", seed=9)
        self.assertEqual((a.items, a.capacity), (b.items, b.capacity))
        self.assertEqual((a.mode, b.mode), ("0-1", "unbounded"))

    def test_capacity_at_least_heaviest_item(self):
        p = generate_problem(5, capacity_ratio=0.01, seed=1)
        self.assertGreaterEqual(p.capacity, max(i["weight"] for i in p.items))

    def test_random_individuals_feasible_and_reproducible(self):
        for mode in ("0-1", "unbounded"):
            p = generate_problem(25, mode, seed=2)
            pop = random_population(p, 100, seed=4)
            self.assertTrue(all(p.is_feasible_chromosome(c) for c in pop))
            self.assertEqual(pop, random_population(p, 100, seed=4))
            if mode == "0-1":
                self.assertTrue(all(g in (0, 1) for c in pop for g in c))

    def test_invalid_arguments(self):
        for kwargs in (
            dict(n_items=0),
            dict(n_items=5, capacity_ratio=0),
            dict(n_items=5, capacity_ratio=1.5),
            dict(n_items=5, weight_range=(0, 5)),
            dict(n_items=5, weight_range=(9, 3)),
            dict(n_items=5, value_range=(-1, 3)),
        ):
            with self.assertRaises(ValueError):
                generate_problem(**kwargs)


if __name__ == "__main__":
    unittest.main()
