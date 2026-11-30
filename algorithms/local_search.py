import random

from problem.fitness import (calculate_chromosome_value,calculate_chromosome_weight)


def is_feasible(chromosome, problem):

    if len(chromosome) != problem.n:
        return False

    for i in range(problem.n):
        if not isinstance(chromosome[i], int):
            return False

        if chromosome[i] < 0:
            return False

        if chromosome[i] > problem.max_copies(i):
            return False

    total_weight = calculate_chromosome_weight(
        chromosome, problem.items
    )

    return total_weight <= problem.capacity


def generate_neighbors(chromosome, problem, counters=None):

    neighbors = []

    if problem.mode == "0-1":

        for i in range(problem.n):

            neighbor = chromosome.copy()
            neighbor[i] = 1 - neighbor[i]
            if counters is not None:
                counters["neighbor_candidates"] += 1

            if is_feasible(neighbor, problem):
                neighbors.append(neighbor)

        selected = [
            i for i in range(problem.n)
            if chromosome[i] == 1
        ]

        unselected = [
            i for i in range(problem.n)
            if chromosome[i] == 0
        ]

        for i in selected:
            for j in unselected:

                neighbor = chromosome.copy()
                if counters is not None:
                    counters["neighbor_candidates"] += 1

                neighbor[i] = 0
                neighbor[j] = 1

                if is_feasible(neighbor, problem):
                    neighbors.append(neighbor)

    elif problem.mode == "unbounded":

        for i in range(problem.n):

            if chromosome[i] < problem.max_copies(i):

                neighbor = chromosome.copy()
                neighbor[i] += 1
                if counters is not None:
                    counters["neighbor_candidates"] += 1

                if is_feasible(neighbor, problem):
                    neighbors.append(neighbor)

            if chromosome[i] > 0:

                neighbor = chromosome.copy()
                neighbor[i] -= 1
                if counters is not None:
                    counters["neighbor_candidates"] += 1

                if is_feasible(neighbor, problem):
                    neighbors.append(neighbor)

    else:
        raise ValueError("Unknown Knapsack mode")

    return neighbors


def hill_climbing(chromosome, problem, max_steps=100, counters=None):

    if max_steps < 0:
        raise ValueError("max_steps cannot be negative")
    current = type(problem).repair_chromosome(chromosome, problem)        
    evaluations = 0
    current_value = calculate_chromosome_value(
        current, problem.items
    )
    evaluations += 1
    steps = 0
    if counters is None:
        counters = {"neighbor_candidates": 0}

    while steps < max_steps:
        neighbors = generate_neighbors(current, problem, counters)
        evaluations += len(neighbors)

        if not neighbors:
            break

        best_neighbor = max(
            neighbors,
            key=lambda neighbor:
                calculate_chromosome_value(
                    neighbor, problem.items
                )
        )

        best_neighbor_value = calculate_chromosome_value(
            best_neighbor, problem.items
        )
        evaluations += 1

        if best_neighbor_value <= current_value:
            break

        current = best_neighbor
        current_value = best_neighbor_value

        steps += 1

    return {
        "chromosome": current,
        "value": current_value,
        "weight": calculate_chromosome_weight(
            current, problem.items
        ),
        "steps": steps
        , "evaluations": evaluations
    }
