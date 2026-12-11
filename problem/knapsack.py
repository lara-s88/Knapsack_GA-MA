
def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


class KnapsackProblem:
    def __init__(self, items, capacity, mode="0-1"):
        if not items:
            raise ValueError("Items cannot be empty")

        for item in items:
            if "weight" not in item or "value" not in item:
                raise ValueError("Each item needs a 'weight' and a 'value'")
            if not _is_int(item["weight"]) or item["weight"] <= 0:
                raise ValueError("Weights must be positive integers")
            if not _is_int(item["value"]) or item["value"] < 0:
                raise ValueError("Values must be nonnegative integers")

        if not _is_int(capacity) or capacity <= 0:
            raise ValueError("Capacity must be a positive integer")

        if mode not in ("0-1", "unbounded"):
            raise ValueError("Mode must be '0-1' or 'unbounded'")

        self.items = [{"weight": it["weight"], "value": it["value"]} for it in items]
        self.capacity = capacity
        self.mode = mode
        self.n = len(self.items)  

    def max_copies(self, i):
        """Upper bound of gene i (1 for 0-1, capacity // weight for unbounded)."""
        if not 0 <= i < self.n:
            raise IndexError("Item index out of range")

        if self.mode == "0-1":
            return 1

        return self.capacity // self.items[i]["weight"]

    def is_valid_chromosome(self, chromosome):
        """Well-formed chromosome (length, int type, gene bounds). Ignores capacity."""
        if not isinstance(chromosome, (list, tuple)):
            return False

        if len(chromosome) != self.n:
            return False

        for i, gene in enumerate(chromosome):
            if not _is_int(gene):
                return False
            if gene < 0 or gene > self.max_copies(i):
                return False

        return True

    def chromosome_weight(self, chromosome):
        if not self.is_valid_chromosome(chromosome):
            raise ValueError("Invalid chromosome")
        return sum(g * it["weight"] for g, it in zip(chromosome, self.items))

    def chromosome_value(self, chromosome):
        if not self.is_valid_chromosome(chromosome):
            raise ValueError("Invalid chromosome")
        return sum(g * it["value"] for g, it in zip(chromosome, self.items))

    def is_feasible_chromosome(self, chromosome):
        """Valid AND total weight <= capacity."""
        if not self.is_valid_chromosome(chromosome):
            return False
        weight = sum(g * it["weight"] for g, it in zip(chromosome, self.items))
        return weight <= self.capacity

    @staticmethod
    def repair_chromosome(chromosome, problem):
        """Return a valid AND capacity-feasible copy of `chromosome`.

        Step 1 - clip every gene into [0, max_copies(i)].
        Step 2 - if overweight, remove copies starting from the item with the
                 lowest value/weight ratio (ties: lower value, then lower
                 index, so the result is deterministic) until weight <= capacity.
        Called as  KnapsackProblem.repair_chromosome(c, problem)  or
        type(problem).repair_chromosome(c, problem).
        """
        if not isinstance(chromosome, (list, tuple)):
            raise ValueError("Chromosome must be a list or tuple")

        if len(chromosome) != problem.n:
            raise ValueError("Chromosome length does not match problem")

        repaired = []
        for i, gene in enumerate(chromosome):
            if not _is_int(gene):
                raise ValueError("Genes must be integers")
            repaired.append(min(max(0, gene), problem.max_copies(i)))

        total_weight = sum(g * it["weight"] for g, it in zip(repaired, problem.items))

        if total_weight <= problem.capacity:
            return repaired

        removal_order = sorted(
            range(problem.n),
            key=lambda i: (
                problem.items[i]["value"] / problem.items[i]["weight"],
                problem.items[i]["value"],
                i,
            ),
        )

        for i in removal_order:
            excess = total_weight - problem.capacity
            if excess <= 0:
                break

            w = problem.items[i]["weight"]
            remove = min(repaired[i], -(-excess // w))  # ceil(excess / w)
            repaired[i] -= remove
            total_weight -= remove * w

        assert total_weight <= problem.capacity
        return repaired
