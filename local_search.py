 
import random

from problem.fitness import (
    calculate_chromosome_value,
    calculate_chromosome_weight
)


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


def repair_chromosome(chromosome, problem, rng=None):

    repaired = chromosome.copy()

    if len(repaired) != problem.n:
        raise ValueError("Invalid chromosome length")

    for i in range(problem.n):
        repaired[i] = max(0, int(repaired[i]))
        repaired[i] = min(
            repaired[i],
            problem.max_copies(i)
        )

    total_weight = calculate_chromosome_weight(
        repaired, problem.items
    )

    while total_weight > problem.capacity:

        removable = [
            i for i in range(problem.n)
            if repaired[i] > 0
        ]

        if not removable:
            break

        selected_index = min(
            removable,
            key=lambda i: (
                problem.items[i]["value"] /
                problem.items[i]["weight"]
            )
        )

        repaired[selected_index] -= 1

        total_weight = calculate_chromosome_weight(
            repaired, problem.items
        )

    return repaired


def generate_neighbors(chromosome, problem):

    neighbors = []

    if problem.mode == "0-1":

        for i in range(problem.n):

            neighbor = chromosome.copy()
            neighbor[i] = 1 - neighbor[i]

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

                neighbor[i] = 0
                neighbor[j] = 1

                if is_feasible(neighbor, problem):
                    neighbors.append(neighbor)

    elif problem.mode == "unbounded":

        for i in range(problem.n):

            if chromosome[i] < problem.max_copies(i):

                neighbor = chromosome.copy()
                neighbor[i] += 1

                if is_feasible(neighbor, problem):
                    neighbors.append(neighbor)

            if chromosome[i] > 0:

                neighbor = chromosome.copy()
                neighbor[i] -= 1

                if is_feasible(neighbor, problem):
                    neighbors.append(neighbor)

    else:
        raise ValueError("Unknown Knapsack mode")

    return neighbors


def hill_climbing(chromosome, problem, max_steps=100):

    if max_steps < 0:
        raise ValueError("max_steps cannot be negative")

    current = repair_chromosome(chromosome, problem)

    current_value = calculate_chromosome_value(
        current, problem.items
    )

    steps = 0

    while steps < max_steps:

        neighbors = generate_neighbors(current, problem)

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
    }