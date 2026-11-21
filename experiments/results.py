import csv
import json
import os
import platform
from datetime import datetime


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_results(setup, records, summary, failures=(), out_root="results", details=None):
    
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = os.path.join(out_root, f"{setup.name}_{stamp}")
    os.makedirs(folder, exist_ok=True)

    _write_csv(os.path.join(folder, "runs.csv"), records)
    _write_csv(os.path.join(folder, "summary.csv"), summary)

    full = [{**r, **(details[i] if details else {})} for i, r in enumerate(records)]
    _write_json(os.path.join(folder, "runs.json"), full)

    _write_json(os.path.join(folder, "experiment.json"), {
        "created": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "setup": setup.to_dict(),
        "failures": list(failures),
    })
    return folder


def load_runs(folder):
   
    with open(os.path.join(folder, "runs.json"), encoding="utf-8") as f:
        return json.load(f)


def latest_results_folder(out_root="results"):
    if not os.path.isdir(out_root):
        return None
    folders = [os.path.join(out_root, d) for d in os.listdir(out_root)
               if os.path.isdir(os.path.join(out_root, d))]
    return max(folders, key=os.path.getmtime) if folders else None


def print_summary(summary):
    
    if not summary:
        print("No results to show.")
        return
    name_width = min(max(len(r["config_name"]) for r in summary), 70)
    cols = [("config_name", "config", max(name_width, 6), "<"), ("mode", "mode", 9, "<"), ("n_items", "n", 5, ">"),
            ("best_value_mean", "mean", 10, ">"), ("best_value_std", "std", 8, ">"),
            ("gap_percent_mean", "gap%", 7, ">"), ("optimal_found_percent", "opt%", 6, ">"),
            ("total_evaluations_mean", "evals", 9, ">"), ("elapsed_time_mean", "time(s)", 9, ">")]
    print("  ".join(f"{h:{a}{w}}" for _, h, w, a in cols))
    print("-" * (sum(w for *_, w, _ in cols) + 2 * (len(cols) - 1)))
    for row in summary:
        cells = []
        for key, _, w, a in cols:
            v = row[key]
            if v is None:
                v = "-"
            elif isinstance(v, float):
                v = f"{v:.2f}" if key != "elapsed_time_mean" else f"{v:.3f}"
            cells.append(f"{str(v)[:w]:{a}{w}}")
        print("  ".join(cells))
