import json

from experiments.config import AlgorithmConfig, ExperimentSetup, ProblemSettings
from experiments.metrics import (
    build_convergence_data,
    compare_algorithms,
    compute_run_metrics,
    summarize,
)
from experiments.results import load_dashboard, save_results
from problem.knapsack import KnapsackProblem


def _record(algorithm, seed, best_value, *, mode="0-1", config_name=None,
            local_search_rate=0.2, local_search_steps=10, elapsed=0.1,
            gap=10.0, optimal=False, first_best=2):
    return {
        "config_name": config_name or f"{algorithm}_{mode}",
        "algorithm": algorithm,
        "mode": mode,
        "problem_type": "0-1 Knapsack" if mode == "0-1" else "Unbounded Knapsack",
        "n_items": 2,
        "capacity": 5,
        "seed": seed,
        "population_size": 10,
        "generations_configured": 5,
        "elite_count": 1,
        "selection_method": "tournament",
        "tournament_size": 3,
        "crossover_method": "single_point",
        "crossover_rate": 0.8,
        "mutation_rate": 0.01,
        "mutation_method": "bit_flip" if mode == "0-1" else "integer",
        "local_search_rate": local_search_rate if algorithm == "MA" else None,
        "max_local_search_steps": local_search_steps if algorithm == "MA" else None,
        "best_value": best_value,
        "best_weight": 4,
        "best_fitness_score": best_value,
        "mean_best_so_far_value": best_value - 1,
        "capacity_utilization_percent": 80.0,
        "optimality_gap_percent": gap,
        "is_optimal": optimal,
        "execution_time_seconds": elapsed,
        "fitness_evaluations": 60,
        "local_search_evaluations": 20 if algorithm == "MA" else 0,
        "total_evaluations": 80 if algorithm == "MA" else 60,
        "neighbor_candidates": 20 if algorithm == "MA" else 0,
        "accepted_moves": 2 if algorithm == "MA" else 0,
        "local_search_calls": 3 if algorithm == "MA" else 0,
        "generations_completed": 5,
        "first_reached_final_best_generation": first_best,
        "valid_solution": True,
        "result_consistent": True,
        "valid": True,
        "consistent": True,
    }


def test_compute_run_metrics_uses_explicit_names_and_percent_units():
    problem = KnapsackProblem(
        [{"weight": 2, "value": 5}, {"weight": 3, "value": 7}],
        capacity=5,
        mode="0-1",
    )
    config = AlgorithmConfig(
        algorithm="GA", mode="0-1", population_size=10, generations=5, elite_count=1
    )
    result = {
        "best_chromosome": [1, 1],
        "best_value": 12,
        "best_weight": 5,
        "fitness_score": 12,
        "history": [5, 8, 12, 12],
        "generations": 3,
        "fitness_evaluations": 40,
        "local_search_evaluations": 0,
        "total_evaluations": 40,
        "neighbor_candidates": 0,
        "accepted_moves": 0,
        "local_search_calls": 0,
        "execution_time_seconds": 0.25,
    }

    metrics = compute_run_metrics(problem, config, result, seed=7, optimum=12)

    assert metrics["problem_type"] == "0-1 Knapsack"
    assert metrics["capacity_utilization_percent"] == 100.0
    assert metrics["optimality_gap_percent"] == 0.0
    assert metrics["is_optimal"] is True
    assert metrics["first_reached_final_best_generation"] == 2
    assert metrics["execution_time_seconds"] == 0.25
    assert metrics["valid_solution"] is True
    assert "gap_percent" not in metrics


def test_summary_uses_none_for_std_when_only_one_run():
    summary = summarize([_record("GA", 1, 10)])
    assert len(summary) == 1
    assert summary[0]["mean_best_value"] == 10
    assert summary[0]["std_best_value"] is None
    assert summary[0]["mean_execution_time_seconds"] == 0.1
    assert summary[0]["problem_type"] == "0-1 Knapsack"
    assert summary[0]["survivor_selection"] == "elitism"


def test_compare_algorithms_pairs_same_seed_and_shared_settings():
    records = [
        _record("GA", 1, 10, elapsed=0.10, gap=20, optimal=False, first_best=3),
        _record("MA", 1, 12, elapsed=0.15, gap=10, optimal=True, first_best=2),
        _record("GA", 2, 11, elapsed=0.12, gap=10, optimal=True, first_best=4),
        _record("MA", 2, 11, elapsed=0.14, gap=10, optimal=True, first_best=2),
        # Different seed: it must not be paired with either run above.
        _record("MA", 3, 99, elapsed=0.01, config_name="MA_wrong_seed"),
    ]

    result = compare_algorithms(records)
    assert result["pairing"]["matched_ga_run_count"] == 2
    assert result["pairing"]["matched_ma_run_count"] == 2
    assert result["pairing"]["unmatched_ma_run_count"] == 1
    assert len(result["comparisons"]) == 1

    row = result["comparisons"][0]
    assert row["matched_run_count"] == 2
    assert row["ga_mean_best_value"] == 10.5
    assert row["ma_mean_best_value"] == 11.5
    assert row["best_value_better_algorithm"] == "MA"
    assert row["execution_time_seconds_better_algorithm"] == "GA"
    assert row["ma_mean_optimal_solution_rate_percent"] == 100.0
    assert row["local_search_evaluations_better_algorithm"] is None
    assert len(result["metric_rows"]) == 7


def test_one_ga_run_can_match_multiple_ma_local_search_variants():
    records = [
        _record("GA", 1, 10, config_name="GA_baseline"),
        _record("MA", 1, 11, config_name="MA_ls_10", local_search_rate=0.1, local_search_steps=10),
        _record("MA", 1, 12, config_name="MA_ls_20", local_search_rate=0.5, local_search_steps=20),
    ]

    result = compare_algorithms(records)
    assert len(result["comparisons"]) == 2
    assert result["pairing"]["matched_ga_run_count"] == 1
    assert result["pairing"]["matched_ma_run_count"] == 2
    assert {row["config_name_ma"] for row in result["comparisons"]} == {"MA_ls_10", "MA_ls_20"}


def test_convergence_data_is_aggregated_by_generation():
    records = [
        {"config_name": "GA", "algorithm": "GA", "mode": "0-1", "n_items": 2},
        {"config_name": "GA", "algorithm": "GA", "mode": "0-1", "n_items": 2},
    ]
    details = [{"history": [2, 4, 5]}, {"history": [4, 5, 5]}]
    rows = build_convergence_data(records, details)

    assert [row["generation"] for row in rows] == [0, 1, 2]
    assert [row["mean_best_value"] for row in rows] == [3, 4.5, 5]
    assert rows[0]["run_count"] == 2


def test_save_results_creates_dashboard_json(tmp_path):
    records = [
        _record("GA", 1, 10),
        _record("MA", 1, 11),
    ]
    summary = summarize(records)
    setup = ExperimentSetup(
        name="test",
        configs=[],
        problem=ProblemSettings(sizes=[2]),
        runs=1,
    )

    folder = save_results(
        setup,
        records,
        summary,
        out_root=str(tmp_path),
        details=[{"history": [5, 10]}, {"history": [6, 11]}],
    )

    dashboard = load_dashboard(folder)
    assert dashboard["schema_version"] == 1
    assert "summary_metric_definitions" in dashboard
    assert "comparison_metric_definitions" in dashboard
    assert "crossover_methods" in dashboard["filters"]
    assert len(dashboard["summary"]) == 2
    assert len(dashboard["comparisons"]) == 1
    assert len(dashboard["comparison_metrics"]) == 7
    assert len(dashboard["convergence"]) == 4
    with open(f"{folder}/comparison.json", encoding="utf-8") as file:
        json.load(file)
