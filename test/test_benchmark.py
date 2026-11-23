import csv
import os

import pytest

from experiments.config import EXPERIMENTS, OPERATOR_EXPERIMENTS, AlgorithmConfig, build_experiment
from experiments.benchmark import (
    run_benchmark, run_operator_experiments, check_same_conditions, find_best_configs,
    GAP_COLUMN, TIME_COLUMN,
)
from experiments.metrics import summarize

EXPECTED_CONFIGS = {"selection": 8, "crossover": 8, "mutation": 16, "crossover_rate": 16,
                    "mutation_method": 4, "mutation_method_unbounded": 4}

CONFIG_FIELDS = ("population_size", "generations", "elite_count", "tournament_size",
                 "selection_method", "crossover_method", "crossover_rate", "mutation_rate",
                 "mutation_method", "local_search_rate", "max_local_search_steps")


def _record(config_name, capacity=100, optimum=500, initial=300, seed=1000):
    return {"config_name": config_name, "n_items": 10, "mode": "0-1", "seed": seed,
            "population_size": 100, "capacity": capacity, "optimal_value": optimum,
            "initial_best_value": initial}


def _row(name, gap, time, mode="0-1", algorithm="GA", n=10):
    return {"config_name": name, "mode": mode, "algorithm": algorithm, "n_items": n,
            GAP_COLUMN: gap, TIME_COLUMN: time}


@pytest.fixture(scope="module")
def tiny_records():
    records, _, failures = run_benchmark(build_experiment("selection", runs=2, sizes=[6]),
                                         progress=None)
    assert failures == []
    return records


def test_experiments_have_the_expected_number_of_configs():
    for name, count in EXPECTED_CONFIGS.items():
        assert name in EXPERIMENTS
        configs = build_experiment(name, runs=2, sizes=[10]).configs
        assert len(configs) == count, name
        assert len({c.name for c in configs}) == len(configs)       
    assert set(OPERATOR_EXPERIMENTS) <= set(EXPECTED_CONFIGS)


def test_each_experiment_changes_only_its_own_parameter():
    for name in EXPECTED_CONFIGS:
        swept = list(EXPERIMENTS[name])                              
        for config in build_experiment(name, runs=2, sizes=[10]).configs:
            default = AlgorithmConfig(algorithm=config.algorithm, mode=config.mode)
            for field in CONFIG_FIELDS:
                if field not in swept:
                    assert getattr(config, field) == getattr(default, field), (name, field)



def test_check_same_conditions_accepts_a_fair_comparison():
    assert check_same_conditions([_record("A"), _record("B"), _record("C")]) == []


def test_check_same_conditions_catches_another_problem():
    records = [_record("A"), _record("B"), _record("C", capacity=99)]
    assert len(check_same_conditions(records)) == 1


def test_check_same_conditions_catches_another_first_population():
    records = [_record("A"), _record("B"), _record("C", initial=250)]
    assert len(check_same_conditions(records)) == 1


def test_real_benchmark_is_fair(tiny_records):
    assert len(tiny_records) == 8 * 2                               
    assert check_same_conditions(tiny_records) == []


def test_same_seeds_give_the_same_results(tiny_records):
    again, _, _ = run_benchmark(build_experiment("selection", runs=2, sizes=[6]), progress=None)
    without_time = lambda rs: [{k: v for k, v in r.items() if k != "execution_time_seconds"}
                               for r in rs]
    assert without_time(tiny_records) == without_time(again)         



def test_find_best_configs_picks_the_best_and_the_fastest():
    rows = [_row("single", 4.0, 0.5), _row("two", 2.0, 0.8),
            _row("other-mode", 9.0, 0.1, mode="unbounded")]
    best = find_best_configs(rows, "crossover")

    assert len(best) == 2                                          
    result = [r for r in best if r["mode"] == "0-1"][0]
    assert result["experiment"] == "crossover"
    assert result["best_quality"] == "two" and result["best_gap_percent"] == 2.0
    assert result["worst_gap_percent"] == 4.0
    assert result["fastest"] == "single" and result["fastest_time"] == 0.5


def test_find_best_configs_lists_all_the_configs_that_tie():
    result = find_best_configs([_row("a", 0.0, 0.5), _row("b", 0.0, 0.3)], "x")[0]
    assert result["best_quality"] == "a / b"
    assert result["fastest"] == "b"


def test_summary_has_the_columns_used_by_find_best_configs(tiny_records):
    summary = summarize(tiny_records)
    assert GAP_COLUMN in summary[0], f"metrics.py has no column {GAP_COLUMN!r} any more"
    assert TIME_COLUMN in summary[0], f"metrics.py has no column {TIME_COLUMN!r} any more"


def test_run_operator_experiments_saves_the_results(tmp_path):
    best_rows = run_operator_experiments(sizes=[6], runs=2, out_root=str(tmp_path), progress=None)

    assert {r["experiment"] for r in best_rows} == set(OPERATOR_EXPERIMENTS)
    with open(tmp_path / "best_configs.csv", newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == len(best_rows)
    folders = [d for d in os.listdir(tmp_path) if os.path.isdir(tmp_path / d)]
    assert len(folders) == len(OPERATOR_EXPERIMENTS)                 


def test_mutation_method_experiments_run_only_in_their_own_mode(tmp_path):
    rows = run_operator_experiments(("mutation_method", "mutation_method_unbounded"),
                                    sizes=[6], runs=2, out_root=str(tmp_path), progress=None)
    assert {(r["experiment"], r["mode"]) for r in rows} == {
        ("mutation_method", "0-1"), ("mutation_method_unbounded", "unbounded")}
