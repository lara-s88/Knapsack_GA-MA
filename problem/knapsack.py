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

    def max_copies(self, i):     # largest value allowed for gene i
       
        if self.mode == "0-1":
            return 1
        return self.capacity // self.items[i]["weight"]

    def is_valid_chromosome(self, chromosome):
        
        if len(chromosome) != self.n:
            return False

        for i, gene in enumerate(chromosome):
            if not isinstance(gene, int):
                return False
            if gene < 0 or gene > self.max_copies(i):
                return False

        return True