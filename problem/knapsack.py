class KnapsackProblem:
    def __init__(self, items, capacity, mode="0-1"):
        if not items:
            raise ValueError("Items cannot be empty")

        for item in items:
            if "weight" not in item or "value" not in item:
                raise ValueError("Each item needs a 'weight' and a 'value'")
            if not isinstance(item["weight"], int) or item["weight"] <= 0:
                raise ValueError("Weights must be positive integers")
            if not isinstance(item["value"], int) or item["value"] < 0:
                raise ValueError("Values must be nonnegative integers")
            

        if not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("Capacity must be a positive integer")

        if mode not in ("0-1", "unbounded"):
            raise ValueError("Mode must be '0-1' or 'unbounded'")
        

        self.items = list(items)
        self.capacity = capacity
        self.mode = mode
        self.n = len(items)    # number of item types = chromosome length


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
            if isinstance(gene, bool) or not isinstance(gene, int):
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


    def is_feasible_chromosome(self, chromosome):

        if not self.is_valid_chromosome(chromosome):
            return False

        return self.chromosome_weight(chromosome) <= self.capacity


    def repair_chromosome(chromosome, problem):

        if not isinstance(chromosome, (list, tuple)):
            raise ValueError("Chromosome must be a list or tuple")

        if len(chromosome) != problem.n:
            raise ValueError("Chromosome length does not match problem")

        repaired = []

        for i, gene in enumerate(chromosome):

            if isinstance(gene, bool) or not isinstance(gene, int):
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
                problem.items[i]["value"]
            )
        )

        for i in removal_order:

            excess_weight = total_weight - problem.capacity

            if excess_weight <= 0:
                break

            item_weight = problem.items[i]["weight"]

            copies_to_remove = (
                excess_weight + item_weight - 1
            ) // item_weight

            copies_to_remove = min(
                repaired[i],
                copies_to_remove
            )

            repaired[i] -= copies_to_remove

            total_weight -= copies_to_remove * item_weight

        return repaired