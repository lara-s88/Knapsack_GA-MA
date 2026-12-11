from collections import defaultdict
import math
import statistics

from problem.fitness import calculate_chromosome_value, calculate_chromosome_weight

PAIRING_FIELDS = (
    "mode",
    "n_items",
    "capacity",
    "seed",
    "population_size",
    "generations_configured",
    "elite_count",
    "selection_method",
    "tournament_size",
    "crossover_method",
    "crossover_rate",
    "mutation_rate",
    "mutation_method",
)

SUMMARY_PARAM_COLUMNS = (
    "population_size",
    "generations_configured",
    "elite_count",
    "selection_method",
    "tournament_size",
    "crossover_method",
    "crossover_rate",
    "mutation_rate",
    "mutation_method",
    "local_search_rate",
    "max_local_search_steps",
)

SUMMARY_METRIC_DEFINITIONS = (
    {"key": "mean_best_value", "label": "Average best solution value", "unit": "value", "goal": "maximize"},
    {"key": "std_best_value", "label": "Solution-value standard deviation", "unit": "value", "goal": "minimize", "description": "Lower values indicate more consistent runs."},
    {"key": "mean_optimality_gap_percent", "label": "Average optimality gap", "unit": "percent", "goal": "minimize"},
    {"key": "optimal_solution_rate_percent", "label": "Optimal solution rate", "unit": "percent", "goal": "maximize"},
    {"key": "mean_execution_time_seconds", "label": "Average execution time", "unit": "seconds", "goal": "minimize"},
    {"key": "mean_first_reached_final_best_generation", "label": "Average generation first reaching final best", "unit": "generation", "goal": "minimize"},
    {"key": "mean_total_evaluations", "label": "Average total evaluations", "unit": "evaluations", "goal": "minimize"},
    {"key": "mean_capacity_utilization_percent", "label": "Average capacity utilization", "unit": "percent", "goal": "informational"},
    {"key": "valid_solution_rate_percent", "label": "Valid-solution rate", "unit": "percent", "goal": "maximize"},
)


COMPARISON_METRICS = (
    {
        "key": "best_value",
        "label": "Best solution value",
        "unit": "value",
        "goal": "maximize",
    },
    {
        "key": "execution_time_seconds",
        "label": "Execution time",
        "unit": "seconds",
        "goal": "minimize",
    },
    {
        "key": "optimality_gap_percent",
        "label": "Optimality gap",
        "unit": "percent",
        "goal": "minimize",
    },
    {
        "key": "optimal_solution_rate_percent",
        "label": "Optimal solution rate",
        "unit": "percent",
        "goal": "maximize",
    },
    {
        "key": "first_reached_final_best_generation",
        "label": "Generation first reaching final best",
        "unit": "generation",
        "goal": "minimize",
    },
    {
        "key": "total_evaluations",
        "label": "Total evaluations",
        "unit": "evaluations",
        "goal": "minimize",
    },
    {
        "key": "local_search_evaluations",
        "label": "Local-search evaluations",
        "unit": "evaluations",
        "goal": "informational",
    },
)


def _pick(raw, *names):
    for name in names:
        if name in raw:
            return raw[name]
    raise KeyError(f"algorithm result has none of the fields {names}")


def _mean(values):
    clean = [value for value in values if value is not None]
    return statistics.mean(clean) if clean else None


def _std(values):
    clean = [value for value in values if value is not None]
    return statistics.stdev(clean) if len(clean) >= 2 else None


def _round(value, digits=4):
    return None if value is None else round(value, digits)


def _percent(numerator, denominator):
    return None if denominator == 0 else 100.0 * numerator / denominator


def _problem_type_label(mode):
    return "0-1 Knapsack" if mode == "0-1" else "Unbounded Knapsack"


def normalise_result(raw, algorithm):
    history = list(raw.get("history", []))
    fitness_evaluations = _pick(raw, "fitness_evaluations", "evaluations")
    local_search_evaluations = raw.get("local_search_evaluations", 0 if algorithm == "GA" else None,)
    execution_time = _pick(raw, "execution_time", "elapsed_time")

    return {
        "algorithm": algorithm,
        "mode": raw["mode"],
        "best_chromosome": list(raw["best_chromosome"]),
        "best_value": raw["best_value"],
        "best_weight": raw["best_weight"],
        "fitness_score": raw["fitness_score"],
        "history": history,
        "generations": _pick(raw, "generations_completed", "generations"),
        "fitness_evaluations": fitness_evaluations,
        "local_search_evaluations": local_search_evaluations,
        "total_evaluations": raw.get("total_evaluations",(fitness_evaluations + local_search_evaluations
            if local_search_evaluations is not None 
            else None),),
        "neighbor_candidates": raw.get("neighbor_candidates",0 if algorithm == "GA" else None,),
        "feasible_neighbors": raw.get("feasible_neighbors", 0 if algorithm == "GA" else None),
        "accepted_moves": raw.get( "accepted_moves",0 if algorithm == "GA" else None,),
        "local_search_calls": raw.get("local_search_calls",0 if algorithm == "GA" else None,),
        "mutation_method": raw.get("mutation_method"),
        "execution_time_seconds": execution_time,
        "elapsed_time": execution_time,
    }


def optimal_value(problem):
    capacity, items = problem.capacity, problem.items
    dp = [0] * (capacity + 1)

    if problem.mode == "0-1":
        for item in items:
            weight, value = item["weight"], item["value"]
            for current_capacity in range(capacity, weight - 1, -1):
                dp[current_capacity] = max(
                    dp[current_capacity],
                    dp[current_capacity - weight] + value,
                )
    else:
        for current_capacity in range(1, capacity + 1):
            for item in items:
                weight, value = item["weight"], item["value"]
                if weight <= current_capacity:
                    dp[current_capacity] = max(
                        dp[current_capacity],
                        dp[current_capacity - weight] + value,
                    )

    return dp[capacity]


def convergence_generation(history):
    if not history:
        return None
    final_best = history[-1]
    for generation_index, value in enumerate(history):
        if math.isclose(value, final_best, rel_tol=1e-12, abs_tol=1e-12):
            return generation_index
    return len(history) - 1


def verify_solution(problem, result):
    chromosome = result["best_chromosome"]
    weight = calculate_chromosome_weight(chromosome, problem.items)
    value = calculate_chromosome_value(chromosome, problem.items)
    valid = problem.is_feasible_chromosome(chromosome)
    consistent = (
        weight == result["best_weight"] and value == result["best_value"]
    )
    return valid, consistent


def compute_run_metrics(problem, config, result, seed, optimum=None):
    valid, consistent = verify_solution(problem, result)
    history = result.get("history", [])
    best_value = result["best_value"]
    best_weight = result["best_weight"]

    if optimum is None:
        gap_percent = None
        is_optimal = None
    else:
        if optimum > 0:
            gap_percent = 100.0 * (optimum - best_value) / optimum
        else:
            gap_percent = 0.0 if best_value == 0 else None
        is_optimal = math.isclose(best_value, optimum, rel_tol=1e-12, abs_tol=1e-12)

    capacity_utilization = (
        100.0 * best_weight / problem.capacity if problem.capacity > 0 else None
    )
    initial_best = history[0] if history else None
    first_reached = convergence_generation(history)
    improvement = best_value - initial_best if initial_best is not None else None

    record = {
        "config_name": config.name,
        "algorithm": config.algorithm,
        "mode": config.mode,
        "problem_type": _problem_type_label(config.mode),
        "n_items": problem.n,
        "capacity": problem.capacity,
        "seed": seed,

        "population_size": config.population_size,
        "generations_configured": config.generations,
        "elite_count": config.elite_count,
        "selection_method": config.selection_method,
        "tournament_size": config.tournament_size,
        "crossover_method": config.crossover_method,
        "crossover_rate": config.crossover_rate,
        "mutation_rate": config.mutation_rate,
        "mutation_method": config.mutation_method,
        "local_search_rate": config.local_search_rate if config.algorithm == "MA" else None,
        "max_local_search_steps": (
            config.max_local_search_steps if config.algorithm == "MA" else None
        ),
        "survivor_selection": "elitism" if config.elite_count > 0 else "no_elitism",

        "best_value": best_value,
        "best_weight": best_weight,
        "best_fitness_score": result["fitness_score"],
        "initial_best_value": initial_best,
        "improvement_from_initial_value": improvement,
        "mean_best_so_far_value": _mean(history),
        "capacity_utilization_percent": capacity_utilization,
        "optimal_value": optimum,
        "optimality_gap_percent": gap_percent,
        "is_optimal": is_optimal,

        "execution_time_seconds": result["execution_time_seconds"],
        "fitness_evaluations": result["fitness_evaluations"],
        "local_search_evaluations": result["local_search_evaluations"],
        "total_evaluations": result["total_evaluations"],
        "neighbor_candidates": result["neighbor_candidates"],
        "feasible_neighbors": result.get(
            "feasible_neighbors", 0 if config.algorithm == "GA" else None
     ),
        "accepted_moves": result["accepted_moves"],
        "local_search_calls": result["local_search_calls"],
        "generations_completed": result["generations"],

        "first_reached_final_best_generation": first_reached,
        "valid_solution": valid,
        "result_consistent": consistent,
        "valid": valid,
        "consistent": consistent,
    }
    return record


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        key = (
            record["config_name"],
            record["algorithm"],
            record["mode"],
            record["n_items"],
        )
        groups[key].append(record)

    rows = []
    for (config_name, algorithm, mode, n_items), runs in sorted(
        groups.items(), key=lambda item: (item[0][2], item[0][3], item[0][1], item[0][0])
    ):
        best_values = [run["best_value"] for run in runs]
        optimal_runs = [run for run in runs if run["is_optimal"] is not None]
        row = {
            "config_name": config_name,
            "algorithm": algorithm,
            "mode": mode,
            "problem_type": _problem_type_label(mode),
            "n_items": n_items,
            "capacity": runs[0].get("capacity"),
            "run_count": len(runs),
        }
        for parameter in SUMMARY_PARAM_COLUMNS:
            row[parameter] = runs[0].get(parameter)
        row["survivor_selection"] = (
            "elitism" if runs[0].get("elite_count", 0) > 0 else "no_elitism"
        )

        row.update({
            "mean_best_value": _round(_mean(best_values), 3),
            "std_best_value": _round(_std(best_values), 3),
            "min_best_value": min(best_values) if best_values else None,
            "max_best_value": max(best_values) if best_values else None,
            "mean_best_weight": _round(_mean(run["best_weight"] for run in runs), 3),
            "mean_best_fitness_score": _round(
                _mean(run["best_fitness_score"] for run in runs), 3
            ),
            "mean_best_so_far_value": _round(
                _mean(run["mean_best_so_far_value"] for run in runs), 3
            ),
            "mean_capacity_utilization_percent": _round(
                _mean(run["capacity_utilization_percent"] for run in runs), 3
            ),
            "mean_optimality_gap_percent": _round(
                _mean(run["optimality_gap_percent"] for run in runs), 3
            ),
            "optimal_solution_rate_percent": _round(
                _percent(sum(bool(run["is_optimal"]) for run in optimal_runs), len(optimal_runs)),
                2,
            ),
            "runs_with_known_optimum": len(optimal_runs),
            "mean_execution_time_seconds": _round(
                _mean(run["execution_time_seconds"] for run in runs), 6
            ),
            "std_execution_time_seconds": _round(
                _std(run["execution_time_seconds"] for run in runs), 6
            ),
            "mean_fitness_evaluations": _round(
                _mean(run["fitness_evaluations"] for run in runs), 2
            ),
            "mean_local_search_evaluations": _round(
                _mean(run["local_search_evaluations"] for run in runs), 2
            ),
            "mean_total_evaluations": _round(
                _mean(run["total_evaluations"] for run in runs), 2
            ),
            "mean_neighbor_candidates": _round(
                _mean(run["neighbor_candidates"] for run in runs), 2
            ),
            "mean_feasible_neighbors": _round(
                _mean(run.get("feasible_neighbors") for run in runs), 2
            ),
            "mean_accepted_moves": _round(
                _mean(run["accepted_moves"] for run in runs), 2
            ),
            "mean_local_search_calls": _round(
                _mean(run["local_search_calls"] for run in runs), 2
            ),
            "mean_generations_completed": _round(
                _mean(run["generations_completed"] for run in runs), 2
            ),
            "mean_first_reached_final_best_generation": _round(
                _mean(run["first_reached_final_best_generation"] for run in runs), 2
            ),
            "valid_solution_rate_percent": _round(
                _percent(sum(bool(run["valid_solution"]) for run in runs), len(runs)), 2
            ),
            "result_consistency_rate_percent": _round(
                _percent(sum(bool(run["result_consistent"]) for run in runs), len(runs)), 2
            ),
        })
        rows.append(row)

    return rows


def _freeze(value):
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze(item)) for key, item in value.items()))
    return value


def _better_algorithm(ga_value, ma_value, goal):
    if ga_value is None or ma_value is None or goal == "informational":
        return None
    if math.isclose(ga_value, ma_value, rel_tol=1e-12, abs_tol=1e-12):
        return "Tie"
    if goal == "maximize":
        return "MA" if ma_value > ga_value else "GA"
    return "MA" if ma_value < ga_value else "GA"


def compare_algorithms(records):
    by_run_conditions = defaultdict(lambda: {"GA": [], "MA": []})
    for index, record in enumerate(records):
        algorithm = record.get("algorithm")
        if algorithm not in ("GA", "MA"):
            continue
        key = tuple((field, _freeze(record.get(field))) for field in PAIRING_FIELDS)
        by_run_conditions[key][algorithm].append((index, record))

    paired_scenarios = defaultdict(list)
    matched_ga_indices = set()
    matched_ma_indices = set()

    scenario_fields = tuple(field for field in PAIRING_FIELDS if field not in ("seed", "capacity"))

    for condition_key, algorithms in by_run_conditions.items():
        ga_runs = algorithms["GA"]
        ma_runs = algorithms["MA"]
        if not ga_runs or not ma_runs:
            continue

        ga_by_name = defaultdict(list)
        ma_by_name = defaultdict(list)
        for index, record in ga_runs:
            ga_by_name[record["config_name"]].append((index, record))
        for index, record in ma_runs:
            ma_by_name[record["config_name"]].append((index, record))

        for ga_name, named_ga_runs in ga_by_name.items():
            for ma_name, named_ma_runs in ma_by_name.items():
                for ga_index, ga_record in named_ga_runs:
                    for ma_index, ma_record in named_ma_runs:
                        matched_ga_indices.add(ga_index)
                        matched_ma_indices.add(ma_index)
                        scenario_key = (
                            ga_name,
                            ma_name,
                            tuple((field, _freeze(ga_record.get(field))) for field in scenario_fields),
                            _freeze(ma_record.get("local_search_rate")),
                            _freeze(ma_record.get("max_local_search_steps")),
                        )
                        paired_scenarios[scenario_key].append((ga_record, ma_record))

    comparisons = []
    metric_rows = []
    sorted_scenarios = sorted(paired_scenarios.items(), key=lambda item: repr(item[0]))

    for comparison_number, (scenario_key, pairs) in enumerate(sorted_scenarios, start=1):
        ga_name, ma_name, condition_items, ma_ls_rate, ma_ls_steps = scenario_key
        ga_runs = [pair[0] for pair in pairs]
        ma_runs = [pair[1] for pair in pairs]
        comparison_id = f"comparison_{comparison_number:03d}"

        metadata = {key: value for key, value in condition_items}
        mode = metadata["mode"]
        comparison = {
            "comparison_id": comparison_id,
            "config_name_ga": ga_name,
            "config_name_ma": ma_name,
            "algorithm_ga": "GA",
            "algorithm_ma": "MA",
            "mode": mode,
            "problem_type": _problem_type_label(mode),
            "n_items": metadata["n_items"],
            "matched_run_count": len(pairs),
            "mean_capacity": _round(_mean([run["capacity"] for run in ga_runs]), 3),
            "ma_local_search_rate": ma_ls_rate,
            "ma_max_local_search_steps": ma_ls_steps,
        }
        for field in SUMMARY_PARAM_COLUMNS:
            if field in metadata:
                comparison[field] = metadata[field]

        for spec in COMPARISON_METRICS:
            metric = spec["key"]
            if metric == "optimal_solution_rate_percent":
                ga_values = [100.0 if ga["is_optimal"] else 0.0 for ga, _ in pairs if ga["is_optimal"] is not None]
                ma_values = [100.0 if ma["is_optimal"] else 0.0 for _, ma in pairs if ma["is_optimal"] is not None]
                deltas = [ma_value - ga_value for (ga, ma) in pairs
                          if ga["is_optimal"] is not None and ma["is_optimal"] is not None
                          for ga_value, ma_value in [(100.0 if ga["is_optimal"] else 0.0,
                                                      100.0 if ma["is_optimal"] else 0.0)]]
            else:
                ga_values = [ga.get(metric) for ga, _ in pairs if ga.get(metric) is not None]
                ma_values = [ma.get(metric) for _, ma in pairs if ma.get(metric) is not None]
                deltas = [ma.get(metric) - ga.get(metric) for ga, ma in pairs
                          if ga.get(metric) is not None and ma.get(metric) is not None]

            ga_mean = _mean(ga_values)
            ma_mean = _mean(ma_values)
            mean_delta = _mean(deltas)
            winner = _better_algorithm(ga_mean, ma_mean, spec["goal"])

            comparison[f"ga_mean_{metric}"] = _round(ga_mean, 4)
            comparison[f"ma_mean_{metric}"] = _round(ma_mean, 4)
            comparison[f"ma_minus_ga_{metric}"] = _round(mean_delta, 4)
            comparison[f"{metric}_better_algorithm"] = winner
            comparison[f"ga_std_{metric}"] = _round(_std(ga_values), 4)
            comparison[f"ma_std_{metric}"] = _round(_std(ma_values), 4)

            metric_rows.append({
                "comparison_id": comparison_id,
                "config_name_ga": ga_name,
                "config_name_ma": ma_name,
                "mode": mode,
                "problem_type": _problem_type_label(mode),
                "n_items": metadata["n_items"],
                "matched_run_count": len(deltas),
                "metric_key": metric,
                "metric_label": spec["label"],
                "unit": spec["unit"],
                "goal": spec["goal"],
                "ga_mean": _round(ga_mean, 4),
                "ma_mean": _round(ma_mean, 4),
                "ma_minus_ga_mean": _round(mean_delta, 4),
                "relative_change_percent": (
                    _round(100.0 * mean_delta / abs(ga_mean), 4)
                    if ga_mean not in (None, 0) and mean_delta is not None
                    else None
                ),
                "better_algorithm": winner,
            })

        comparisons.append(comparison)

    ga_total = sum(record.get("algorithm") == "GA" for record in records)
    ma_total = sum(record.get("algorithm") == "MA" for record in records)
    pairing = {
        "ga_run_count": ga_total,
        "ma_run_count": ma_total,
        "matched_ga_run_count": len(matched_ga_indices),
        "matched_ma_run_count": len(matched_ma_indices),
        "unmatched_ga_run_count": ga_total - len(matched_ga_indices),
        "unmatched_ma_run_count": ma_total - len(matched_ma_indices),
    }

    return {
        "comparisons": comparisons,
        "metric_rows": metric_rows,
        "pairing": pairing,
    }


def build_convergence_data(records, details=None):
    """Aggregate per-generation best-so-far histories for convergence charts."""
    if not details:
        return []

    histories_by_group = defaultdict(list)
    for index, record in enumerate(records):
        if index >= len(details):
            continue
        history = details[index].get("history")
        if not history:
            continue
        key = (
            record["config_name"],
            record["algorithm"],
            record["mode"],
            record["n_items"],
        )
        histories_by_group[key].append(list(history))

    rows = []
    for (config_name, algorithm, mode, n_items), histories in sorted(
        histories_by_group.items(), key=lambda item: (item[0][2], item[0][3], item[0][1], item[0][0])
    ):
        max_length = max(len(history) for history in histories)
        for generation in range(max_length):
            values = [history[generation] for history in histories if generation < len(history)]
            rows.append({
                "config_name": config_name,
                "algorithm": algorithm,
                "mode": mode,
                "problem_type": _problem_type_label(mode),
                "n_items": n_items,
                "generation": generation,
                "mean_best_value": _round(_mean(values), 4),
                "std_best_value": _round(_std(values), 4),
                "run_count": len(values),
            })
    return rows
