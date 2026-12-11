from problem.fitness import (calculate_chromosome_value,calculate_chromosome_weight)


def has_valid_genes(chromosome, problem):

    if len(chromosome) != problem.n:
        return False

    for i in range(problem.n):
        gene = chromosome[i]
        if type(gene) is not int:
            return False
        if gene < 0 or gene > problem.max_copies(i):
            return False

    return True


def is_feasible(chromosome, problem):
    if not has_valid_genes(chromosome, problem):
        return False
    
    total_weight = calculate_chromosome_weight(
        chromosome, problem.items
    )

    return total_weight <= problem.capacity



def generate_moves(chromosome, problem, current_weight, counters=None):
    
    items = problem.items
    capacity = problem.capacity
    moves = []
    candidates = 0

    if problem.mode == "0-1":

        # Flip
        for i in range(problem.n):
            candidates += 1
            if chromosome[i] == 0:
                weight_change = items[i]["weight"]
                value_change = items[i]["value"]
                new_gene = 1
            else:
                weight_change = -items[i]["weight"]
                value_change = -items[i]["value"]
                new_gene = 0

            new_weight = current_weight + weight_change
            if new_weight <= capacity:
                moves.append((value_change, new_weight, ((i, new_gene),)))

        # Swap
        selected = [i for i in range(problem.n) if chromosome[i] == 1]
        unselected = [i for i in range(problem.n) if chromosome[i] == 0]

        for i in selected:
            for j in unselected:
                candidates += 1
                new_weight = current_weight - items[i]["weight"] + items[j]["weight"]
                if new_weight <= capacity:
                    value_change = items[j]["value"] - items[i]["value"]
                    moves.append((value_change, new_weight, ((i, 0), (j, 1))))

    elif problem.mode == "unbounded":

        for i in range(problem.n):

            # Increment
            if chromosome[i] < problem.max_copies(i):
                candidates += 1
                new_weight = current_weight + items[i]["weight"]
                if new_weight <= capacity:
                    moves.append((items[i]["value"], new_weight,
                                  ((i, chromosome[i] + 1),)))

            # Decrement
            if chromosome[i] > 0:
                candidates += 1
                new_weight = current_weight - items[i]["weight"]
                if new_weight <= capacity:
                    moves.append((-items[i]["value"], new_weight,
                                  ((i, chromosome[i] - 1),)))
    else:
        raise ValueError("Unknown Knapsack mode")

    if counters is not None:
        counters["neighbor_candidates"] = counters.get("neighbor_candidates", 0) + candidates
        counters["feasible_neighbors"] = counters.get("feasible_neighbors", 0) + len(moves)

    return moves


def generate_neighbors(chromosome, problem, counters=None):

    if not is_feasible(chromosome, problem):
        raise ValueError("Input chromosome must be feasible")

    weight = calculate_chromosome_weight(chromosome, problem.items)
    neighbors = []

    
    for _, _, changes in generate_moves(chromosome, problem, weight, counters):
        neighbor = chromosome.copy()
        for index, new_value in changes:
            neighbor[index] = new_value
        neighbors.append(neighbor)
    
    return neighbors


def hill_climbing(chromosome, problem, max_steps=100, counters=None):

    if type(max_steps) is not int or  max_steps < 0:
        raise ValueError("max_steps must be a non-negative integer")
    current = list(type(problem).repair_chromosome(chromosome, problem))


    current_weight = calculate_chromosome_weight(current, problem.items)
    current_value = calculate_chromosome_value(current, problem.items)

    if not has_valid_genes(current, problem) or current_weight > problem.capacity:
        raise ValueError("Repaired solution is not feasible")
    
    evaluations = 1
    steps = 0
    

    while steps < max_steps:
         moves = generate_moves(current, problem, current_weight, counters)

         if not moves:
            break
         evaluations += len(moves)
       
         best_move = moves[0]

         for move in moves:
            if move[0] > best_move[0]:
                best_move = move

         value_change, new_weight, changes = best_move

         if value_change <= 0:
            break

         for index, gene in changes:
            current[index] = gene
            
         current_value += value_change
         current_weight = new_weight
         steps += 1

    return {
        "chromosome": current,
        "value": current_value,
        "weight": current_weight,
        "steps": steps,
        "evaluations": evaluations
    }
