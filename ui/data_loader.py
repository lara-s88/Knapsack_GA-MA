import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"

class ResultLoadError(Exception):
    pass

def read_json(path):
    path = Path(path)
    if not path.exists():
        raise ResultLoadError(f"File not found: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ResultLoadError(f"Invalid JSON in {path.name}: {error}") from error
    except OSError as error:
        raise ResultLoadError(f"Could not read {path.name}: {error}") from error


def load_experiment(folder):
    folder = Path(folder)
    dashboard = read_json(folder / "dashboard.json")
    if not isinstance(dashboard, dict) or dashboard.get("schema_version") != 1:
        raise ResultLoadError("Invalid or unsupported dashboard file.")
    if not all(isinstance(dashboard.get(key), list) for key in ("summary", "comparisons", "convergence")):
        raise ResultLoadError("Dashboard tables must be lists.")
    if not isinstance(dashboard.get("filters"), dict):
        raise ResultLoadError("Dashboard filters must be a dictionary.")

    metadata_path = folder / "experiment.json"
    runs_path = folder / "runs.json"
    runs = read_json(runs_path) if runs_path.exists() else []
    if not isinstance(runs, list):
        raise ResultLoadError("Runs table must be a list.")

    return {
        "folder": str(folder),
        "name": dashboard.get("experiment_name", folder.name),
        "generated_at": dashboard.get("generated_at"),
        "dashboard": dashboard,
        "metadata": read_json(metadata_path) if metadata_path.exists() else {},
        "runs": runs,
        **{key: dashboard[key] for key in ("filters", "summary", "comparisons", "convergence")},
    }


def discover_experiments(results_root=None):
    root = Path(results_root or RESULTS_ROOT)
    experiments = []
    for path in root.rglob("dashboard.json") if root.exists() else []:
        folder = path.parent
        try:
            data = load_experiment(folder)
            filters = data["filters"]
            experiments.append({
                "folder": data["folder"], "name": data["name"],
                "generated_at": data["generated_at"],
                "algorithms": filters.get("algorithms", []),
                "problem_modes": filters.get("problem_modes", []),
                "item_counts": filters.get("item_counts", []),
                "summary_count": len(data["summary"]),
                "is_valid": True, "error": None,
            })
        except ResultLoadError as error:
            experiments.append({
                "folder": str(folder), "name": folder.name, "generated_at": None,
                "algorithms": [], "problem_modes": [], "item_counts": [],
                "summary_count": 0, "is_valid": False, "error": str(error),
            })
    return sorted(experiments, key=lambda item: Path(item["folder"]).stat().st_mtime, reverse=True)
