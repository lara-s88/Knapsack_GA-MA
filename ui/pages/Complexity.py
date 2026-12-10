import sys
import pandas as pd
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = ROOT / "ui"

for path in (str(ROOT), str(UI_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from data_loader import discover_experiments, load_experiment
from experiments.complexity import algorithm_complexity, operation_models


st.title("Complexity Analysis")
st.write("Compare measured computational cost with theoretical time complexity.")

experiments = [item for item in discover_experiments() if item["is_valid"]]

if not experiments:
    st.info("No saved experiment results were found. Run an experiment from the Performance Analysis page first.")
    st.stop()

experiment_lookup = {item["folder"]: item for item in experiments}
selected_folder = st.selectbox(
    "Experiment",
    list(experiment_lookup),
    format_func=lambda folder: (
        f"{experiment_lookup[folder]['name']} | "
        f"{experiment_lookup[folder]['generated_at']}"
    ),
)

try:
    experiment = load_experiment(selected_folder)
except Exception as error:
    st.error(f"Could not load the selected experiment: {error}")
    st.stop()

summary = pd.DataFrame(experiment.get("summary", []))
if summary.empty:
    st.info("The selected experiment does not contain summary data.")
    st.stop()

filtered_rows = summary.to_dict("records")

metric_columns = [
    "mean_execution_time_seconds",
    "mean_fitness_evaluations",
    "mean_local_search_evaluations",
    "mean_total_evaluations",
    "mean_neighbor_candidates",
    "mean_accepted_moves",
]
chart_rows = [
    {
        "algorithm": row.get("algorithm"),
        "generation": row.get("generations_configured"),
        **{metric: row.get(metric) for metric in metric_columns},
    }
    for row in filtered_rows
]
chart_rows.sort(key=lambda row: (row["generation"], row["algorithm"]))

st.subheader("Measured Computational Cost")
st.caption(
    "Numeric values are averages across the saved results. Generation counts are listed without averaging."
)

st.subheader("GA vs MA Computational Cost")
cost_definitions = [
    ("Generation", "generations_configured", False),
    ("Execution time", "mean_execution_time_seconds", True),
    ("Fitness evaluations", "mean_fitness_evaluations", True),
    ("Local-search evaluations", "mean_local_search_evaluations", True),
    ("Total evaluations", "mean_total_evaluations", True),
    ("Neighbor candidates", "mean_neighbor_candidates", True),
    ("Accepted moves", "mean_accepted_moves", True),
]

cost_rows = []
for label, column, average in cost_definitions:
    values = {"Metric": label}
    for algorithm in ("GA", "MA"):
        algorithm_rows = summary[summary["algorithm"] == algorithm]
        series = pd.to_numeric(
            algorithm_rows[column], errors="coerce"
        ).dropna() if column in algorithm_rows.columns else pd.Series(dtype=float)
        if average:
            values[algorithm] = round(series.mean(), 4) if not series.empty else "N/A"
        else:
            generations = sorted(series.unique())
            values[algorithm] = ", ".join(str(int(value)) for value in generations) or "N/A"
    cost_rows.append(values)

st.dataframe(
    pd.DataFrame(cost_rows, columns=["Metric", "GA", "MA"]),
    hide_index=True,
    use_container_width=True,
)

st.subheader("Theoretical Time Complexity")
available_modes = sorted({row.get("mode") for row in filtered_rows if row.get("mode")})
mode_labels = {"0-1": "Bounded (0-1)", "unbounded": "Unbounded"}
for selected_mode in available_modes:
    st.markdown(f"**Problem type: {mode_labels.get(selected_mode, selected_mode)}**")
    for selection_method in ("tournament", "roulette"):
        formulas = algorithm_complexity(selected_mode, selection_method)
        st.markdown(f"Selection method: {selection_method.title()}")
        formula_columns = st.columns(2)
        formula_columns[0].markdown("**Genetic Algorithm (GA)**")
        formula_columns[0].code(formulas["GA"])
        formula_columns[1].markdown("**Memetic Algorithm (MA)**")
        formula_columns[1].code(formulas["MA"])

st.subheader("Complexity of Individual Operations")
operation_rows = []
for selected_mode in available_modes:
    operation_rows.extend({
        "Problem type": mode_labels.get(selected_mode, selected_mode),
        "Operation": model.operation,
        "Theoretical Complexity": model.complexity,
        "Explanation": model.explanation,
    } for model in operation_models(selected_mode))
st.dataframe(operation_rows, hide_index=True, use_container_width=True)

st.subheader("Available Operation Measurements")
measurement_rows = [
    {
        "Algorithm": row.get("algorithm"),
        "Configuration": row.get("config_name"),
        "Generations": row.get("generations_configured"),
        "Fitness Evaluations": row.get("mean_fitness_evaluations"),
        "Local Search Evaluations": row.get("mean_local_search_evaluations"),
        "Neighbor Candidates": row.get("mean_neighbor_candidates"),
        "Accepted Moves": row.get("mean_accepted_moves"),
    }
    for row in filtered_rows
]
if measurement_rows:
    st.dataframe(measurement_rows, hide_index=True, use_container_width=True)
st.caption(
    "Individual selection, crossover, mutation, and repair execution times "
    "are not recorded separately. Their theoretical complexities are shown "
    "above; available local-search measurements are shown in the table."
)

st.subheader("Complexity Variables")
st.markdown(
    "- **N**: number of item types / chromosome length\n"
    "- **P**: population size\n"
    "- **G**: number of generations\n"
    "- **K**: tournament size\n"
    "- **q**: local search rate\n"
    "- **S**: maximum local search steps\n"
    "- **E**: elite count"
)
st.info(
    "The formulas describe theoretical worst-case growth. The charts show "
    "measured averages from the selected saved experiment; they are related "
    "but are not expected to match numerically."
)
