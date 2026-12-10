import csv
import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"

SETTING_COLUMNS = {
    "n_items", "generation", "seed", "population_size", "generations_configured",
    "elite_count", "tournament_size", "crossover_rate", "mutation_rate",
    "local_search_rate", "max_local_search_steps",
}

TABLE_FILES = {
    "runs": ("runs.csv", "runs.json", None),
    "summary": ("summary.csv", "summary.json", None),
    "comparisons": ("comparison.csv", "comparison.json", "comparisons"),
    "comparison_metrics": ("comparison_metrics.csv", "dashboard.json", "comparison_metrics"),
    "convergence": ("convergence.csv", "convergence.json", None),
}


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


def load_latest_experiment(results_root=None):
    for item in discover_experiments(results_root):
        if item["is_valid"]:
            return load_experiment(item["folder"])
    return None


def load_data_file(file_path, json_key=None):
    path = Path(file_path)
    if not path.exists():
        raise ResultLoadError(f"File not found: {path.name}")
    try:
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8", newline="") as file:
                return list(csv.DictReader(file))
        if path.suffix.lower() != ".json":
            raise ResultLoadError(f"Unsupported file format: {path.suffix}")
        data = read_json(path)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and json_key and isinstance(data.get(json_key), list):
            return data[json_key]
        raise ResultLoadError(f"Unexpected data structure in {path.name}.")
    except OSError as error:
        raise ResultLoadError(f"Could not read {path.name}: {error}") from error


def load_result_table(folder, table_name, file_format="json"):
    if table_name not in TABLE_FILES:
        raise ResultLoadError(f"Unknown table name: {table_name}")
    csv_name, json_name, json_key = TABLE_FILES[table_name]
    if file_format == "csv":
        if not csv_name:
            raise ResultLoadError(f"{table_name} does not have a separate CSV file.")
        return load_data_file(Path(folder) / csv_name)
    if file_format == "json":
        return load_data_file(Path(folder) / json_name, json_key)
    raise ResultLoadError("File format must be 'csv' or 'json'.")


def normalize_value(value):
    if not isinstance(value, str): return value
    value = value.strip()
    if not value:return None
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    try:
        number = float(value)
        if math.isfinite(number):
            return int(number) if number.is_integer() and "." not in value and "e" not in value.lower() else number
    except ValueError:
        pass
    return value


def normalize_records(records):
    return [{key: normalize_value(value) for key, value in row.items()} for row in records]


def load_chart_data(folder, table_name, file_format="json"):
    records = normalize_records(load_result_table(folder, table_name, file_format))
    columns = list(dict.fromkeys(key for row in records for key in row))
    metrics = [key for key in columns if key not in SETTING_COLUMNS and
               (values := [row.get(key) for row in records if row.get(key) is not None]) and
               all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values)]
    return {
        "dataset": table_name,
        "records": records,
        "dimensions": [key for key in columns if key not in metrics],
        "metrics": metrics,
    }
