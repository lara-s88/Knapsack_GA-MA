from dataclasses import dataclass


@dataclass(frozen=True)
class ComplexityModel:
    operation: str
    complexity: str
    explanation: str


def operation_models(mode):
    if mode not in ("0-1", "unbounded"):
        raise ValueError("mode must be '0-1' or 'unbounded'")

    models = [
        ComplexityModel(
            "Fitness Evaluation",
            "O(N)",
            "Calculates chromosome weight and value by scanning its N genes.",
        ),
        ComplexityModel(
            "Population Evaluation",
            "O(P * N)",
            "Evaluates every chromosome in a population of size P.",
        ),
        ComplexityModel(
            "Tournament Selection",
            "O(K)",
            "Samples K individuals and finds the individual with the highest fitness.",
        ),
        ComplexityModel(
            "Roulette Selection",
            "O(P)",
            "Builds the fitness-weight list and selects one parent from P individuals.",
        ),
        ComplexityModel(
            "Single Point Crossover",
            "O(N)",
            "Creates offspring by copying chromosome slices.",
        ),
        ComplexityModel(
            "Two Point Crossover",
            "O(N)",
            "Creates offspring by copying chromosome slices.",
        ),
        ComplexityModel(
            "Mutation",
            "O(N)",
            "Mutation implementations scan or copy the chromosome; the unbounded wrapper also builds an N-item limits list.",
        ),
        ComplexityModel(
            "Repair",
            "O(N log N)",
            "The worst case sorts N item indices after linear chromosome validation and weight calculation.",
        ),
    ]

    if mode == "0-1":
     models.append(
        ComplexityModel(
            "Bounded Local Search",
            "O(N^3) per step",
            "Generates up to O(N^2) flip and swap candidates. "
            "Each candidate requires O(N) feasibility checking."
        )
    )
    else:
     models.append(
        ComplexityModel(
            "Unbounded Local Search",
            "O(N^2) per step",
            "Generates up to O(N) increment/decrement candidates. "
            "Each candidate requires O(N) feasibility checking."
        )
    )

    return models


def algorithm_complexity(mode, selection_method="tournament"):
    if mode not in ("0-1", "unbounded"):
        raise ValueError("mode must be '0-1' or 'unbounded'")
    if selection_method not in ("tournament", "roulette"):
        raise ValueError("selection_method must be 'tournament' or 'roulette'")

    selection_cost = "P * K" if selection_method == "tournament" else "P^2"
    ga = f"O(G * (P * N log N + {selection_cost}))"

    local_search_cost = (
        "q * P * S * N^3" if mode == "0-1" else "q * P * S * N^2"
    )
    ma = f"O(G * (P * N log N + {selection_cost} + {local_search_cost}))"

    return {"GA": ga, "MA": ma}
