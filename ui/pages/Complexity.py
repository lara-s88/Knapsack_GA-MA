import sys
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

summary = experiment.get("summary", [])
if not summary:
    st.info("The selected experiment does not contain summary data.")
    st.stop()

available_modes = sorted({
    row.get("mode") for row in summary
    if row.get("mode") in ("0-1", "unbounded")
})
if not available_modes:
    st.warning("No valid problem types were found in this experiment.")
    st.stop()

mode_labels = {"0-1": "Bounded (0-1)", "unbounded": "Unbounded"}
selected_mode = st.selectbox(
    "Problem type", available_modes,
    format_func=lambda mode: mode_labels.get(mode, mode),
)
mode_rows = [row for row in summary if row.get("mode") == selected_mode]

available_algorithms = sorted({
    row.get("algorithm") for row in mode_rows
    if row.get("algorithm") in ("GA", "MA")
})
selected_algorithms = st.multiselect(
    "Algorithms", available_algorithms, default=available_algorithms
)
filtered_rows = [
    row for row in mode_rows
    if row.get("algorithm") in selected_algorithms
]
if not filtered_rows:
    st.info("Select at least one algorithm to display the analysis.")
    st.stop()

# These parameters are shared by GA and MA. MA-only local-search settings
# are intentionally excluded so a GA row can be paired with its MA counterpart.
profile_fields = [
    "population_size",
    "generations_configured",
    "elite_count",
    "selection_method",
    "tournament_size",
    "crossover_method",
    "crossover_rate",
    "mutation_rate",
    "mutation_method",
]

def get_profile(row):
    return tuple(row.get(field) for field in profile_fields)

profiles = sorted(
    {get_profile(row) for row in filtered_rows},
    key=lambda profile: tuple(str(value) for value in profile),
)

if not profiles:
    st.info("No comparable configuration settings were found.")
    st.stop()

def format_profile(profile):
    return " | ".join(
        f"{field.replace('_', ' ').title()}: {value}"
        for field, value in zip(profile_fields, profile)
    )

selected_profile = st.selectbox(
    "Configuration Settings", profiles, format_func=format_profile
)
filtered_rows = [
    row for row in filtered_rows
    if get_profile(row) == selected_profile
]

# Show which algorithms are actually present for the selected shared settings.
present_algorithms = sorted({row.get("algorithm") for row in filtered_rows})
missing_algorithms = sorted(set(selected_algorithms) - set(present_algorithms))
if missing_algorithms:
    st.warning(
        "No matching rows for: " + ", ".join(missing_algorithms)
        + ". Check whether this configuration exists for both algorithms."
    )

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
        "n_items": row.get("n_items"),
        **{metric: row.get(metric) for metric in metric_columns},
    }
    for row in filtered_rows
]
chart_rows.sort(key=lambda row: (row["n_items"], row["algorithm"]))

st.subheader("Measured Computational Cost")
st.caption(
    "Results use the same shared algorithm settings for a fair GA vs MA "
    "comparison across item counts. Values are averages across runs."
)

chart_definitions = [
    ("mean_execution_time_seconds", "Execution Time", "Seconds"),
    ("mean_fitness_evaluations", "Fitness Evaluations", "Evaluations"),
    ("mean_local_search_evaluations", "Local Search Evaluations", "Evaluations"),
    ("mean_total_evaluations", "Total Evaluations", "Evaluations"),
    ("mean_neighbor_candidates", "Neighbor Candidates", "Candidates"),
]

for metric, title, y_label in chart_definitions:
    data = [row for row in chart_rows if row.get(metric) is not None]
    if data:
        figure = px.line(
            data, x="n_items", y=metric, color="algorithm", markers=True,
            title=title,
            labels={
                "n_items": "Number of Items (N)",
                metric: y_label,
                "algorithm": "Algorithm",
            },
        )
        st.plotly_chart(figure, use_container_width=True)
    else:
        st.info(f"No saved {title.lower()} data is available for this selection.")

st.caption(
    "GA uses fitness evaluations only. MA also performs local search, "
    "which adds local-search evaluations and neighbor candidates."
)

st.subheader("GA vs MA Computational Cost")
comparison_rows = []
for row in chart_rows:
    comparison_rows.append({
        "Algorithm": row["algorithm"],
        "Number of Items": row["n_items"],
        "Execution Time (s)": row.get("mean_execution_time_seconds"),
        "Fitness Evaluations": row.get("mean_fitness_evaluations"),
        "Local Search Evaluations": row.get("mean_local_search_evaluations"),
        "Total Evaluations": row.get("mean_total_evaluations"),
        "Neighbor Candidates": row.get("mean_neighbor_candidates"),
        "Accepted Moves": row.get("mean_accepted_moves"),
    })
if comparison_rows:
    st.dataframe(comparison_rows, hide_index=True, use_container_width=True)

st.subheader("Theoretical Time Complexity")
selection_methods = sorted({
    row.get("selection_method") for row in filtered_rows
    if row.get("selection_method") in ("tournament", "roulette")
}) or [selected_profile[profile_fields.index("selection_method")]]

for selection_method in selection_methods:
    formulas = algorithm_complexity(selected_mode, selection_method)
    st.markdown(f"**Selection method: {selection_method.replace('_', ' ').title()}**")
    formula_columns = st.columns(2)
    if "GA" in selected_algorithms:
        formula_columns[0].markdown("**Genetic Algorithm (GA)**")
        formula_columns[0].code(formulas["GA"])
    if "MA" in selected_algorithms:
        formula_columns[1].markdown("**Memetic Algorithm (MA)**")
        formula_columns[1].code(formulas["MA"])

st.subheader("Complexity of Individual Operations")
operation_rows = [
    {
        "Operation": model.operation,
        "Theoretical Complexity": model.complexity,
        "Explanation": model.explanation,
    }
    for model in operation_models(selected_mode)
]
st.dataframe(operation_rows, hide_index=True, use_container_width=True)

st.subheader("Available Operation Measurements")
measurement_rows = [
    {
        "Algorithm": row.get("algorithm"),
        "Configuration": row.get("config_name"),
        "Items": row.get("n_items"),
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
    "- **S**: maximum local search steps"
)
st.info(
    "The formulas describe theoretical worst-case growth. The charts show "
    "measured averages from the selected saved experiment; they are related "
    "but are not expected to match numerically."
)
