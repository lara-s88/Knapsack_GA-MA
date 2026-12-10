import csv
import json
import os
import platform
from datetime import datetime

from experiments.metrics import (
    COMPARISON_METRICS,
    SUMMARY_METRIC_DEFINITIONS,
    build_convergence_data,
    compare_algorithms,
)


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)


def save_results(setup, records, summary, failures=(), out_root="results", details=None):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = os.path.join(out_root, f"{setup.name}_{stamp}")
    os.makedirs(folder, exist_ok=True)

    comparisons = compare_algorithms(records)
    convergence = build_convergence_data(records, details)

    _write_csv(os.path.join(folder, "runs.csv"), records)
    _write_json(os.path.join(folder, "runs.json"), [
        {**record, **(details[index] if details and index < len(details) else {})}
        for index, record in enumerate(records)
    ])

    _write_csv(os.path.join(folder, "summary.csv"), summary)
    _write_json(os.path.join(folder, "summary.json"), summary)

    _write_csv(os.path.join(folder, "comparison.csv"), comparisons["comparisons"])
    _write_json(os.path.join(folder, "comparison.json"), comparisons)
    _write_csv(os.path.join(folder, "comparison_metrics.csv"), comparisons["metric_rows"])

    _write_csv(os.path.join(folder, "convergence.csv"), convergence)
    _write_json(os.path.join(folder, "convergence.json"), convergence)

    created = datetime.now().isoformat(timespec="seconds")
    setup_data = setup.to_dict()
    _write_json(os.path.join(folder, "experiment.json"), {
        "created": created,
        "python": platform.python_version(),
        "setup": setup_data,
        "failures": list(failures),
        "pairing": comparisons["pairing"],
    })

    _write_json(os.path.join(folder, "dashboard.json"), {
        "schema_version": 1,
        "generated_at": created,
        "experiment_name": setup.name,
        "filters": {
            "algorithms": sorted({row.get("algorithm") for row in summary}),
            "problem_modes": sorted({row.get("mode") for row in summary}),
            "problem_types": sorted({row.get("problem_type") for row in summary}),
            "item_counts": sorted({row.get("n_items") for row in summary}),
            "configurations": sorted({row.get("config_name") for row in summary}),
            "selection_methods": sorted({row.get("selection_method") for row in summary if row.get("selection_method") is not None}),
            "crossover_methods": sorted({row.get("crossover_method") for row in summary if row.get("crossover_method") is not None}),
            "mutation_methods": sorted({row.get("mutation_method") for row in summary if row.get("mutation_method") is not None}),
            "mutation_rates": sorted({row.get("mutation_rate") for row in summary if row.get("mutation_rate") is not None}),
            "crossover_rates": sorted({row.get("crossover_rate") for row in summary if row.get("crossover_rate") is not None}),
            "population_sizes": sorted({row.get("population_size") for row in summary if row.get("population_size") is not None}),
            "generation_counts": sorted({row.get("generations_configured") for row in summary if row.get("generations_configured") is not None}),
            "elite_counts": sorted({row.get("elite_count") for row in summary if row.get("elite_count") is not None}),
            "survivor_selections": sorted({row.get("survivor_selection") for row in summary if row.get("survivor_selection") is not None}),
            "local_search_rates": sorted({row.get("local_search_rate") for row in summary if row.get("local_search_rate") is not None}),
            "max_local_search_steps": sorted({row.get("max_local_search_steps") for row in summary if row.get("max_local_search_steps") is not None}),
        },
        "summary_metric_definitions": list(SUMMARY_METRIC_DEFINITIONS),
        "comparison_metric_definitions": list(COMPARISON_METRICS),
        "summary": summary,
        "comparisons": comparisons["comparisons"],
        "comparison_metrics": comparisons["metric_rows"],
        "pairing": comparisons["pairing"],
        "convergence": convergence,
    })

    return folder


def load_runs(folder):
    with open(os.path.join(folder, "runs.json"), encoding="utf-8") as file:
        return json.load(file)


def load_dashboard(folder):
    """Load the UI-ready aggregate dataset created by :func:`save_results`."""
    with open(os.path.join(folder, "dashboard.json"), encoding="utf-8") as file:
        return json.load(file)


def latest_results_folder(out_root="results"):
    if not os.path.isdir(out_root):
        return None
    folders = [
        os.path.join(out_root, name)
        for name in os.listdir(out_root)
        if os.path.isdir(os.path.join(out_root, name))
    ]
    return max(folders, key=os.path.getmtime) if folders else None


def print_summary(summary):
    """Print a concise per-configuration summary with explicit units."""
    if not summary:
        print("No results to show.")
        return

    headers = (
        ("config_name", "configuration"),
        ("algorithm", "algorithm"),
        ("mode", "problem"),
        ("n_items", "items"),
        ("run_count", "runs"),
        ("mean_best_value", "mean value"),
        ("std_best_value", "value std"),
        ("mean_optimality_gap_percent", "gap %"),
        ("optimal_solution_rate_percent", "optimum %"),
        ("mean_execution_time_seconds", "time (s)"),
    )
    widths = {key: max(len(label), *(len(str(row.get(key, ""))) for row in summary)) for key, label in headers}
    widths = {key: min(width, 18) for key, width in widths.items()}

    print("  ".join(label.ljust(widths[key]) for key, label in headers))
    print("  ".join("-" * widths[key] for key, _ in headers))
    for row in summary:
        cells = []
        for key, _ in headers:
            value = row.get(key)
            if value is None:
                rendered = "n/a"
            elif isinstance(value, float):
                rendered = f"{value:.3f}"
            else:
                rendered = str(value)
            cells.append(rendered[:widths[key]].ljust(widths[key]))
        print("  ".join(cells))


def print_comparison(comparisons):
    rows = comparisons.get("comparisons", [])
    if not rows:
        print("No matched GA-versus-MA configurations were found.")
        return

    print("\nPaired GA-versus-MA comparison (same problem instance and settings)")
    for row in rows:
        print(
            f"{row['problem_type']} | n={row['n_items']} | "
            f"GA={row['config_name_ga']} vs MA={row['config_name_ma']} | "
            f"matched runs={row['matched_run_count']}"
        )
        print(
            f"  Best value: GA {row.get('ga_mean_best_value')} | "
            f"MA {row.get('ma_mean_best_value')} | "
            f"better: {row.get('best_value_better_algorithm')}"
        )
        print(
            f"  Time (s):   GA {row.get('ga_mean_execution_time_seconds')} | "
            f"MA {row.get('ma_mean_execution_time_seconds')} | "
            f"faster: {row.get('execution_time_seconds_better_algorithm')}"
        )
        print(
            f"  Gap (%):    GA {row.get('ga_mean_optimality_gap_percent')} | "
            f"MA {row.get('ma_mean_optimality_gap_percent')} | "
            f"better: {row.get('optimality_gap_percent_better_algorithm')}"
        )
