import argparse
import sys
from experiments.benchmark import run_benchmark
from experiments.config import (
    ALGORITHMS, CROSSOVER_METHODS, EXPERIMENTS, MODES, SELECTION_METHODS, MUTATION_METHODS,
    build_experiment, load_setup_from_file,
)
from experiments.metrics import compare_algorithms, summarize
from experiments.results import print_comparison, print_summary, save_results

MODE_ALIASES = {"0-1": "0-1", "bounded": "0-1", "unbounded": "unbounded"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Knapsack GA / Memetic Algorithm experiments",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--interactive", action="store_true", help="choose options by answering questions")
    p.add_argument("--mode", choices=["0-1", "bounded", "unbounded", "both"], default="both",
                   help="problem mode (default: both)")
    p.add_argument("--algorithm", choices=["GA", "MA", "both"], default="both",
                   help="algorithm (default: both)")
    p.add_argument("--experiment", choices=list(EXPERIMENTS), default="baseline",
                   help="named experiment configuration (default: baseline)")
    p.add_argument("--config-file", help="JSON file describing the whole experiment")
    p.add_argument("--sweep", nargs="+", action="append", metavar=("PARAM", "VALUE"),
                   help="try several values of a parameter, e.g. --sweep mutation_rate 0.01 0.05")

    g = p.add_argument_group("problem and repetitions")
    g.add_argument("--sizes", type=int, nargs="+", help="number of items (default: 20 50; n=100 makes the bounded MA slow)")
    g.add_argument("--runs", type=int, default=5, help="seeds per problem size (default: 5)")
    g.add_argument("--base-seed", type=int, default=1000, help="first seed (default: 1000)")
    g.add_argument("--no-optimum", action="store_true", help="skip the exact DP optimum (gap metric)")

    g = p.add_argument_group("algorithm parameters (applied to every configuration)")
    g.add_argument("--population-size", type=int)
    g.add_argument("--generations", type=int)
    g.add_argument("--elite-count", type=int)
    g.add_argument("--selection", choices=SELECTION_METHODS, dest="selection_method")
    g.add_argument("--tournament-size", type=int)
    g.add_argument("--crossover", choices=CROSSOVER_METHODS, dest="crossover_method")
    g.add_argument("--crossover-rate", type=float)
    g.add_argument("--mutation-rate", type=float, help="probability per gene")
    g.add_argument("--mutation-method", choices=MUTATION_METHODS)
    g.add_argument("--local-search-rate", type=float, help="MA: fraction of children improved")
    g.add_argument("--max-local-search-steps", type=int, help="MA: hill-climbing step limit")

    g = p.add_argument_group("output")
    g.add_argument("--output-dir", default="results", help="where to save results (default: results)")
    g.add_argument("--no-save", action="store_true", help="do not write result files")
    g.add_argument("--quick", action="store_true", help="small run: sizes 10 20, 2 seeds, 20x20")
    return p.parse_args(argv)



def ask(prompt, options, default):
    print(f"\n{prompt}")
    for i, o in enumerate(options, 1):
        print(f"  {i}) {o}" + ("   [default]" if o == default else ""))
    while True:
        answer = input("> ").strip()
        if not answer:
            return default
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        if answer in options:
            return answer
        print("Please type one of the numbers above.")


def ask_int(prompt, default):
    while True:
        answer = input(f"{prompt} [{default}]: ").strip()
        if not answer:
            return default
        if answer.isdigit() and int(answer) > 0:
            return int(answer)
        print("Please type a positive whole number.")


def interactive_choices(args):
    args.mode = ask("Problem mode?", ["0-1", "unbounded", "both"], "both")
    args.algorithm = ask("Algorithm?", ["GA", "MA", "both"], "both")
    args.experiment = ask("Experiment configuration?", list(EXPERIMENTS), "baseline")
    args.runs = ask_int("Number of seeds per problem size", args.runs)
    sizes = input("Problem sizes, separated by spaces [20 50]: ").split()
    args.sizes = [int(s) for s in sizes] if sizes else None
    return args


def parse_sweeps(raw):
   
    ints = {"population_size", "generations", "elite_count", "tournament_size", "max_local_search_steps"}
    floats = {"crossover_rate", "mutation_rate", "local_search_rate"}
    strings = {"selection_method", "crossover_method", "mutation_method"}
    sweeps = {}
    for item in raw or []:
        param, values = item[0], item[1:]
        if not values:
            raise SystemExit(f"--sweep {param}: give at least one value")
        if param in ints:
            sweeps[param] = [int(v) for v in values]
        elif param in floats:
            sweeps[param] = [float(v) for v in values]
        elif param in strings:
            sweeps[param] = list(values)
        else:
            raise SystemExit(f"--sweep: unknown parameter {param!r}. "
                             f"Choose from {sorted(ints | floats | strings)}")
    return sweeps


def build_setup(args):
    if args.config_file:
        setup = load_setup_from_file(args.config_file)
        if args.sizes:
            setup.problem.sizes = args.sizes
        return setup

    modes = list(MODES) if args.mode == "both" else [MODE_ALIASES[args.mode]]
    algorithms = list(ALGORITHMS) if args.algorithm == "both" else [args.algorithm]

    param_names = ("population_size", "generations", "elite_count", "selection_method", "tournament_size",
                   "crossover_method", "crossover_rate", "mutation_rate", "mutation_method", "local_search_rate",
                   "max_local_search_steps")
    overrides = {k: getattr(args, k) for k in param_names if getattr(args, k) is not None}

    runs, sizes = args.runs, args.sizes
    if args.quick:
        sizes = sizes or [10, 20]
        runs = min(runs, 2)
        overrides.setdefault("population_size", 20)
        overrides.setdefault("generations", 20)

    return build_experiment(
        args.experiment, algorithms, modes, overrides=overrides,
        extra_sweeps=parse_sweeps(args.sweep), runs=runs, base_seed=args.base_seed,
        sizes=sizes, compute_optimum=not args.no_optimum,
    )


def main(argv=None):
    args = parse_args(argv)
    if args.interactive:
        args = interactive_choices(args)

    try:
        setup = build_setup(args)
    except (ValueError, OSError, TypeError) as e:       
        print(f"Invalid experiment settings: {e}", file=sys.stderr)
        return 2
    print(f"Experiment '{setup.name}': {len(setup.configs)} configurations x "
          f"{len(setup.problem.sizes)} sizes x {setup.runs} seeds "
          f"= {len(setup.configs) * len(setup.problem.sizes) * setup.runs} runs\n")

    records, details, failures = run_benchmark(setup)
    if not records:
        print("No run succeeded.", file=sys.stderr)
        for f in failures[:5]:
            print(f"  {f['config_name']} n={f['n_items']}: {f['error']}", file=sys.stderr)
        return 1

    summary = summarize(records)
    comparisons = compare_algorithms(records)
    print()
    print_summary(summary)
    print_comparison(comparisons)

    bad = [r for r in records if not r["valid"] or not r["consistent"]]
    if bad:
        print(f"\n[WARNING] {len(bad)} run(s) returned an invalid or inconsistent solution "
              f"(first: {bad[0]['config_name']}, n={bad[0]['n_items']}, seed={bad[0]['seed']})")
    if failures:
        print(f"[WARNING] {len(failures)} run(s) failed; see experiment.json")

    if not args.no_save:
        folder = save_results(setup, records, summary, failures, args.output_dir, details)
        print(f"\nResults saved to: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
