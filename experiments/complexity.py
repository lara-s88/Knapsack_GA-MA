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
            "Initial Population Generation",
            "O(P * N)",
            "Creates P chromosomes; generating each chromosome scans and fills N genes.",
        ),
        ComplexityModel(
            "Fitness Evaluation",
            "O(N) per chromosome",
            "Calculates total weight and total value by scanning the N genes.",
        ),
        ComplexityModel(
            "Population Evaluation",
            "O(P * N)",
            "Evaluates each of the P chromosomes, with O(N) work per chromosome.",
        ),
        ComplexityModel(
            "Tournament Selection",
            "O(K) per parent; O(P * K) per generation",
            "Samples K population members and finds the highest-fitness member. "
            "The GA performs O(P) parent selections to fill a generation.",
        ),
        ComplexityModel(
            "Roulette Wheel Selection",
            "O(P) per parent; O(P^2) per generation",
            "Builds/scans weights for P individuals for each parent selection; "
            "the GA performs O(P) parent selections per generation.",
        ),
        ComplexityModel(
            "Single-Point Crossover",
            "O(N) per mating pair",
            "Builds two offspring by copying chromosome slices.",
        ),
        ComplexityModel(
            "Two-Point Crossover",
            "O(N) per mating pair",
            "Builds two offspring by copying chromosome slices; choosing two cut "
            "positions does not change the linear copying bound.",
        ),
        ComplexityModel(
            "Mutation",
            "O(N) per child",
            "Mutation scans or copies the chromosome. The Unbounded GA also builds "
            "an N-element maximum-copy list, which is O(N).",
        ),
        ComplexityModel(
            "Repair",
            "O(N) if already feasible; O(N log N) worst case",
            "Clamps and weighs the chromosome in O(N). If it is overweight, "
            "repair sorts N item indices by value-to-weight ratio and removes "
            "copies in O(N log N) worst-case time.",
        ),
        ComplexityModel(
            "Elitism",
            "O(P log P + E * N) per generation",
            "Sorts the P evaluated individuals to identify the best members, "
            "then copies E elite chromosomes of length N.",
        ),
    ]

    if mode == "0-1":
        models.append(
            ComplexityModel(
                "Bounded Local Search",
                "O(N log N + S * N^2) per call",
                "Repairs the starting chromosome in O(N log N) worst case. "
                "Each step generates up to O(N^2) flip/swap moves using "
                "weight/value differences, then scans those moves to choose "
                "the best one. The hill-climbing implementation does not "
                "copy and rescan a full chromosome for every candidate.",
            )
        )
    else:
        models.append(
            ComplexityModel(
                "Unbounded Local Search",
                "O(N log N + S * N) per call",
                "Repairs the starting chromosome in O(N log N) worst case. "
                "Each step generates at most O(N) increment/decrement moves "
                "using constant-time weight/value differences, then scans "
                "those moves to choose the best one.",
            )
        )

    return models

def algorithm_complexity(mode, selection_method="tournament"):
    if mode not in ("0-1", "unbounded"):
        raise ValueError("mode must be '0-1' or 'unbounded'")
    if selection_method not in ("tournament", "roulette"):
        raise ValueError("selection_method must be 'tournament' or 'roulette'")

    selection_work = "P * K" if selection_method == "tournament" else "P^2"

    per_generation_ga = (
        f"P * N + P * log(P) + E * N + P * N * log(N) + {selection_work}"
    )
    ga = f"O(P * N + G * ({per_generation_ga}))"

    local_search_per_call = (
        "N * log(N) + S * N^2"
        if mode == "0-1"
        else "N * log(N) + S * N"
    )
    local_search_per_generation = (
        f"q * (P - E) * ({local_search_per_call})"
    )
    ma = (
        f"O(P * N + G * ({per_generation_ga} + "
        f"{local_search_per_generation}))"
    )

    return {"GA": ga, "MA": ma}

