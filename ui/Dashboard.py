
import json
import random
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UI_ROOT = PROJECT_ROOT / "ui"

for path in (str(PROJECT_ROOT), str(UI_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from data_loader import RESULTS_ROOT, discover_experiments, load_experiment

st.set_page_config(page_title="Knapsack GA-MA", layout="wide")

PROBLEM_TYPES = {"Bounded (0-1)": "0-1", "Unbounded": "unbounded"}
PROBLEMS_FILE = RESULTS_ROOT / "problems.json"

def load_problems():
    if not PROBLEMS_FILE.exists(): return []
    try:
        return json.loads(PROBLEMS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError): return []


st.title(" Knapsack GA-MA Dashboard")
st.header("Create a Knapsack Problem")


with st.form("experiment_form"):
    problem_type = st.radio("Problem type", list(PROBLEM_TYPES), horizontal=True)
    col1, col2 = st.columns(2)
    with col1:
        n_items = st.number_input("Number of items", 1, 200, 10)
        capacity = st.number_input("Knapsack capacity", 1, 1000, 100)
    with col2:
        seed = st.number_input("Problem generation seed", 0, 1000, 100)

    run_button = st.form_submit_button("Generate and Save Problem",type="primary")


if run_button:
    try:
        from problem.generator import generate_problem
        generated = generate_problem(int(n_items), PROBLEM_TYPES[problem_type], rng=random.Random(int(seed)))

        from problem.knapsack import KnapsackProblem
        problem = KnapsackProblem(generated.items, int(capacity), PROBLEM_TYPES[problem_type])

        saved_problems = load_problems()
        entry = {"id": f"problem_{len(saved_problems) + 1}", "mode": problem.mode,
                 "capacity": problem.capacity, "items": problem.items,
                 "seed": int(seed), "n_items": int(n_items)}
        saved_problems.append(entry)
        RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
        PROBLEMS_FILE.write_text(json.dumps(saved_problems, indent=2), encoding="utf-8")

        st.success(f"Saved {entry['id']} ({problem.mode}, {problem.n} item types, capacity {problem.capacity}).")
        st.dataframe(problem.items, hide_index=True, width="stretch")

    except Exception as error:
        st.error("The experiment could not be completed.")
        st.exception(error)


st.divider()
st.header("Saved Problems")

problems = load_problems()
if not problems:
    st.info("No saved problems yet. Generate one above.")
else:
    st.dataframe([{"ID": p["id"], "Problem": p["mode"], "Items": p["n_items"],
                   "Capacity": p["capacity"], "Generation seed": p["seed"]}
                  for p in reversed(problems)], hide_index=True, width="stretch")

st.divider()
st.header("Saved Experiment Results")

experiments = [ item for item in discover_experiments()if item["is_valid"]]

if not experiments:
    st.info("No saved experiments found. Run an experiment first.")
else:
    folders = [item["folder"] for item in experiments]
    experiment_info = {
        item["folder"]: item for item in experiments
    }
    selected_folder = st.selectbox(
        "Select an experiment",
        folders,
        format_func=lambda folder: (
            f"{experiment_info[folder]['name']} | "
            f"{experiment_info[folder]['generated_at']}"
        )
    )

    saved = load_experiment(selected_folder)

    st.subheader("Experiment Summary")
    summary_rows = []

    for row in saved["summary"]:
        summary_rows.append({
            "Algorithm": row["algorithm"],
            "Problem": row["problem_type"],
            "Items": row["n_items"],
            "Runs": row["run_count"],
            "Avg value": row["mean_best_value"],
            "Gap %": row["mean_optimality_gap_percent"],
            "Optimal %": row["optimal_solution_rate_percent"],
            "Time (s)": row["mean_execution_time_seconds"]
        })

    st.dataframe(summary_rows,hide_index=True,width="stretch",column_config={
            "Avg value": st.column_config.NumberColumn(format="%.2f"),
            "Gap %": st.column_config.NumberColumn(format="%.2f"),
            "Optimal %": st.column_config.NumberColumn(format="%.1f"),
            "Time (s)": st.column_config.NumberColumn(format="%.4f")
        }
    )
    st.caption(f"Experiment: {saved['name']} | "f"Saved: {saved['generated_at']}")