
import random
from problem.knapsack import KnapsackProblem


def generate_problem(
    n_items,
    mode="0-1",
    weight_range=(1, 50),
    value_range=(10, 100),
    capacity_ratio=0.4,
    rng=None,
    seed=None
):

    if not isinstance(n_items, int) or isinstance(n_items, bool) or n_items <= 0:
        raise ValueError("Number of items must be a positive integer")

    if not 0 < capacity_ratio <= 1:
        raise ValueError("Capacity ratio must be in (0, 1]")

    w_lo, w_hi = weight_range
    v_lo, v_hi = value_range
    if w_lo < 1 or w_lo > w_hi:
        raise ValueError("Weight range must satisfy 1 <= low <= high")
    if v_lo < 0 or v_lo > v_hi:
        raise ValueError("Value range must satisfy 0 <= low <= high")

    if rng is None:
        rng = random.Random(seed)


    items = []
    for _ in range(n_items):
        items.append({
            "weight": rng.randint(*weight_range),
            "value": rng.randint(*value_range)
        })

    total_weight = sum(item["weight"] for item in items)
    heaviest = max(item["weight"] for item in items)

   
    capacity = max(int(total_weight * capacity_ratio), heaviest)

    return KnapsackProblem(items, capacity, mode)


def random_individual(problem, rng=None, seed=None):
    
    if rng is None:
        rng = random.Random(seed)

    chromosome = [0] * problem.n
    remaining = problem.capacity


    order = list(range(problem.n))
    rng.shuffle(order)

    for i in order:
        weight = problem.items[i]["weight"]
       
        limit = min(problem.max_copies(i), remaining // weight)
        chromosome[i] = rng.randint(0, limit)
        remaining -= chromosome[i] * weight

    return chromosome


def random_population(problem, size, rng=None, seed=None):
    if size <= 0:
        raise ValueError("Population size must be positive")

    if rng is None:
        rng = random.Random(seed)

    return [random_individual(problem, rng) for _ in range(size)]
