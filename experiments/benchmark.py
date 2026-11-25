import random
import time
import argparse
import csv
import os

from problem.generator import generate_problem
from experiments.config import ExperimentSetup
from experiments.metrics import compute_run_metrics, normalise_result, optimal_value

from experiments.config import (
    ALGORITHMS, EXPERIMENTS, build_experiment,
    OPERATOR_EXPERIMENTS, OPERATOR_SIZES, OPERATOR_RUNS, OPERATOR_BASE_SEED,
)
from experiments.metrics import summarize
from experiments.results import save_results


def get_runner(algorithm):
  
    try:
        if algorithm == "GA":
            from algorithms.genetic_algorithm import run_genetic_algorithm
            return run_genetic_algorithm
        if algorithm == "MA":
            from algorithms.memetic_algorithm import run_memetic_algorithm
            return run_memetic_algorithm
    except ImportError as e:
        raise ImportError(f"Could not import the {algorithm} implementation: {e}") from e
    raise ValueError(f"Unknown algorithm {algorithm!r}")


def make_problem(size, mode, seed, settings):
   
    return generate_problem(
        size, mode,
        weight_range=settings.weight_range,
        value_range=settings.value_range,
        capacity_ratio=settings.capacity_ratio,
        rng=random.Random(seed),
    )


def run_single(problem, config, seed):
   
    runner = get_runner(config.algorithm)
    rng = random.Random(f"algorithm-{seed}")     
    raw = runner(problem, rng=rng, **config.algorithm_kwargs())
    return normalise_result(raw, config.algorithm)


def run_benchmark(setup: ExperimentSetup, progress=print):
  
    records, details, failures = [], [], []
    modes = sorted({c.mode for c in setup.configs})
    total = len(setup.problem.sizes) * len(setup.seeds) * len(setup.configs)
    done = 0
    started = time.perf_counter()

    for size in setup.problem.sizes:
        for seed in setup.seeds:
            for mode in modes:
              
                fixed = getattr(setup.problem, "fixed_items", None)
                if fixed is not None:
                    from problem.knapsack import KnapsackProblem
                    fixed_capacity = getattr(setup.problem, "capacity", None)
                    problem = KnapsackProblem(fixed, fixed_capacity, mode)
                else:
                    problem = make_problem(size, mode, seed, setup.problem)
                optimum = optimal_value(problem) if setup.compute_optimum else None

                for config in (c for c in setup.configs if c.mode == mode):
                    done += 1
                    try:
                        result = run_single(problem, config, seed)
                        records.append(compute_run_metrics(problem, config, result, seed, optimum))
                        details.append({"best_chromosome": result["best_chromosome"],
                                        "history": result["history"]})
                        status = f"value={result['best_value']} time={result['elapsed_time']:.2f}s"
                    except Exception as e:                     
                        failures.append({"config_name": config.name, "n_items": size,
                                         "seed": seed, "error": f"{type(e).__name__}: {e}"})
                        status = f"FAILED ({type(e).__name__}: {e})"
                    if progress:
                        progress(f"[{done}/{total}] n={size} seed={seed} {config.name}: {status}")

    if progress:
        progress(f"Finished {len(records)} runs ({len(failures)} failed) "
                 f"in {time.perf_counter() - started:.1f}s")
    return records, details, failures


GAP_COLUMN = "mean_optimality_gap_percent"    
TIME_COLUMN = "mean_execution_time_seconds"


def check_same_conditions(records):
    groups = {}
    for r in records:
            key = (r["n_items"], r["mode"], r["seed"], r["population_size"])
            groups.setdefault(key, []).append(r)
    
    problems = []
    for key, runs in groups.items():
            problem_ids = {(r["capacity"], r["optimal_value"]) for r in runs}
            start_values = {r["initial_best_value"] for r in runs}
    
            if len(problem_ids) > 1:
                problems.append(f"{key}: the runs did not solve the same problem")
            if len(start_values) > 1:
                problems.append(f"{key}: the runs did not start from the same population")
    return problems


def find_best_configs(summary, experiment):
    
    groups = {}
    for row in summary:
        key = (row["mode"], row["algorithm"], row["n_items"])
        groups.setdefault(key, []).append(row)

    results = []
    for (mode, algorithm, n_items), rows in sorted(groups.items()):
        best_gap = min(r[GAP_COLUMN] for r in rows)
        worst_gap = max(r[GAP_COLUMN] for r in rows)
        fastest_time = min(r[TIME_COLUMN] for r in rows)

        best_quality = [r["config_name"] for r in rows if r[GAP_COLUMN] == best_gap]
        fastest = [r["config_name"] for r in rows if r[TIME_COLUMN] == fastest_time]

        results.append({
            "experiment": experiment,
            "mode": mode,
            "algorithm": algorithm,
            "n_items": n_items,
            "best_quality": " / ".join(best_quality),
            "best_gap_percent": best_gap,
            "worst_gap_percent": worst_gap,     
            "fastest": " / ".join(fastest),
            "fastest_time": fastest_time,
        })
    return results


def save_best_configs(rows, path):
    if not rows:
        return
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def print_best_configs(rows):
    for r in rows:
        print(f"{r['experiment']} | {r['mode']} | {r['algorithm']} | n={r['n_items']}")
        print(f"    best solutions: {r['best_quality']} "
              f"(gap {r['best_gap_percent']:.2f}%, worst config {r['worst_gap_percent']:.2f}%)")
        print(f"    fastest:        {r['fastest']} ({r['fastest_time']:.3f}s)")


def run_operator_experiments(experiments=OPERATOR_EXPERIMENTS, algorithms=ALGORITHMS,
                             sizes=None, runs=OPERATOR_RUNS, base_seed=OPERATOR_BASE_SEED,
                             out_root="results/operators", progress=print):
   
    best_rows = []

    for experiment in experiments:
        setup = build_experiment(experiment, algorithms=algorithms, runs=runs,
                                 base_seed=base_seed, sizes=sizes or OPERATOR_SIZES)
        if progress:
            progress(f"\n===== Experiment '{experiment}': {len(setup.configs)} configs =====")

        records, details, failures = run_benchmark(setup, progress)
        if not records:
            print(f"[WARNING] no run succeeded for '{experiment}', skipping it")
            continue

        for problem in check_same_conditions(records):
            print(f"[WARNING] unfair comparison: {problem}")

        summary = summarize(records)
        folder = save_results(setup, records, summary, failures, out_root, details)
        if progress:
            progress(f"Saved in {folder}")

        best_rows.extend(find_best_configs(summary, experiment))

    save_best_configs(best_rows, os.path.join(out_root, "best_configs.csv"))
    return best_rows


def main():
    parser = argparse.ArgumentParser(description="Operator comparison experiments (GA and MA)")
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS),
                        default=list(OPERATOR_EXPERIMENTS), help="which experiments to run")
    parser.add_argument("--algorithm", choices=["GA", "MA", "both"], default="both")
    parser.add_argument("--sizes", type=int, nargs="+",
                        help=f"numbers of items (default: {OPERATOR_SIZES})")
    parser.add_argument("--runs", type=int, default=OPERATOR_RUNS, help="seeds per (size, mode)")
    parser.add_argument("--output-dir", default="results/operators")
    args = parser.parse_args()

    algorithms = ALGORITHMS if args.algorithm == "both" else (args.algorithm,)
    best_rows = run_operator_experiments(args.experiments, algorithms, args.sizes, args.runs,
                                         out_root=args.output_dir)

    print("\n===== Best configs =====")
    print_best_configs(best_rows)
    print(f"\nSaved in {args.output_dir}")

if __name__ == "__main__":
    main()