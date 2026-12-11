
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

        self.items = [ {"weight": item["weight"], "value": item["value"]}for item in items]

        self.capacity = capacity
        self.mode = mode
        self.n = len(self.items)


    def max_copies(self, i):
        if not 0 <= i < self.n:
            raise IndexError("Item index out of range")
        if self.mode == "0-1":
            return 1

        return self.capacity // self.items[i]["weight"]

    def is_valid_chromosome(self, chromosome):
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

        total_weight = sum(
            chromosome[i] * self.items[i]["weight"]
            for i in range(self.n)
        )

        return total_weight


    def chromosome_value(self, chromosome):
        if not self.is_valid_chromosome(chromosome):
            raise ValueError("Invalid chromosome")

        total_value = sum(
            chromosome[i] * self.items[i]["value"]
            for i in range(self.n)
        )
        return total_value


    def is_feasible_chromosome(self, chromosome):
        if not self.is_valid_chromosome(chromosome):
            return False
        return self.chromosome_weight(chromosome) <= self.capacity


    @staticmethod
    def repair_chromosome(chromosome, problem):
        if not isinstance(chromosome, (list, tuple)):
            raise ValueError("Chromosome must be a list or tuple")

        if len(chromosome) != problem.n:
            raise ValueError("Chromosome length does not match problem")

        repaired = []

        for i, gene in enumerate(chromosome):
            if not _is_int(gene):
                raise ValueError("Genes must be integers")

            gene = max(0, gene)
            gene = min(gene, problem.max_copies(i))

            repaired.append(gene)

        total_weight = problem.chromosome_weight(repaired)

        if total_weight <= problem.capacity:
            return repaired

        removal_order = sorted(
            range(problem.n),
            key=lambda i: (
                problem.items[i]["value"] / problem.items[i]["weight"],
                problem.items[i]["value"],
                i
            )
        )

        for i in removal_order:

            excess_weight = total_weight - problem.capacity

            if excess_weight <= 0:
                break

            item_weight = problem.items[i]["weight"]

            copies_to_remove = min(repaired[i],(excess_weight + item_weight - 1) // item_weight)

            repaired[i] -= copies_to_remove

            total_weight -= copies_to_remove * item_weight

        return repaired
