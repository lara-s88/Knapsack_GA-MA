import random
import time

from problem.generator import generate_problem
from experiments.config import ExperimentSetup
from experiments.metrics import compute_run_metrics, normalise_result, optimal_value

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