import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loader import RESULTS_ROOT
from experiments.benchmark import run_benchmark
from experiments.config import AlgorithmConfig, ExperimentSetup, ProblemSettings, ELITE_COUNTS
from experiments.metrics import summarize, build_convergence_data
from experiments.results import save_results
from problem.knapsack import KnapsackProblem

PROBLEMS_FILE = RESULTS_ROOT / "problems.json"


def load_problems():
    if not PROBLEMS_FILE.exists():
        return []
    try:
        return json.loads(PROBLEMS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


st.title("Algorithm Comparison")
st.write("Compare GA and MA selection, crossover, and mutation combinations on one saved problem.")

problems = load_problems()
if not problems:
    st.info("Create a problem on the Dashboard page first.")
    st.stop()

labels = {p["id"]: p for p in problems}
selected_id = st.selectbox("Saved problem", list(labels), format_func=lambda key:
                             f"{key} | {labels[key]['mode']} | {labels[key]['n_items']} items | capacity {labels[key]['capacity']}")
problem_data = labels[selected_id]
problem = KnapsackProblem(problem_data["items"], problem_data["capacity"], problem_data["mode"])

with st.form("comparison_settings"):
    col1, col2 = st.columns(2)
    with col1:
        population = st.number_input("Population size", 10, 500, 50)
        generations = st.number_input("Generations", 1, 1000, 100)
        runs = st.number_input("Runs", 1, 50, 5)
    with col2:
        base_seed = st.number_input("First run seed", 0, 1000, 100)
    submit = st.form_submit_button(
        "Run all comparisons ",
        type="primary",
    )

if submit:
    mutations = ("bit_flip", "swap") if problem.mode == "0-1" else ("integer", "random_reset")
    elite_counts = ELITE_COUNTS
    configs = []
    for algorithm in ("GA", "MA"):
        for selection in ("tournament", "roulette"):
            for elite_count in elite_counts:
                for crossover in ("single_point", "two_point"):
                    for mutation in mutations:
                        name = f"{algorithm}_{selection}_elite_{elite_count}_{crossover}_{mutation}"
                        configs.append(AlgorithmConfig(
                            algorithm=algorithm, mode=problem.mode, population_size=int(population),
                            generations=int(generations), elite_count=elite_count,
                            crossover_method=crossover, selection_method=selection,
                            crossover_rate=0.8, mutation_method=mutation, mutation_rate=0.01,
                            name=name,
                        ))

    setup = ExperimentSetup(
        name=f"comparison_{selected_id}", configs=configs,
        problem=ProblemSettings(sizes=[problem.n]), runs=int(runs),
        base_seed=int(base_seed), compute_optimum=True,
    )
   
    setup.problem.fixed_items = problem.items
    setup.problem.capacity = problem.capacity

    bar = st.progress(0.0)
    status = st.empty()
    done = {"n": 0}
    total = len(configs) * int(runs)

    def progress(message):
        if message.startswith("["):
            done["n"] += 1
            bar.progress(min(done["n"] / total, 1.0))
        status.text(message)

    records, details, failures = run_benchmark(setup, progress=progress)
    if not records:
        st.error("No comparison runs completed.")
    else:
        summary = summarize(records)
        convergence = build_convergence_data(records, details)
        folder = save_results(setup, records, summary, failures, str(RESULTS_ROOT), details)
        st.session_state["comparison_summary"] = summary
        st.session_state["comparison_convergence"] = convergence
        st.session_state["comparison_problem"] = selected_id
        st.success(f"Saved comparison results: {Path(folder).name}")
        if failures:
            st.warning(f"{len(failures)} run(s) failed.")

if st.session_state.get("comparison_problem") == selected_id:
    summary = st.session_state.get("comparison_summary", [])
    convergence = st.session_state.get("comparison_convergence", [])
    first_best = {}
    grouped = {}
    for row in convergence:
        key = (row["algorithm"], row["config_name"])
        grouped.setdefault(key, []).append(row)
    for key, points in grouped.items():
        final_value = points[-1]["mean_best_value"]
        first_best[key] = next(
            point["generation"] for point in points
            if point["mean_best_value"] >= final_value
        )

    def scenario_rows(algorithm):
        rows = []
        for row in summary:
            if row["algorithm"] == algorithm:
                rows.append({
                    "Scenario": (
                        f"{row['selection_method']} / {row['crossover_method']} / "
                        f"{row['mutation_method']} / elitism {row['elite_count']}"
                    ),
                    "Average value": row["mean_best_value"],
                    "Gap %": row["mean_optimality_gap_percent"],
                    "Optimal %": row["optimal_solution_rate_percent"],
                    "Time (s)": row["mean_execution_time_seconds"],
                    "Best Convergence reached at generation": first_best.get((algorithm, row["config_name"])),
                })
        return rows

    st.subheader("GA scenarios")
    st.dataframe(scenario_rows("GA"), hide_index=True, width="stretch")
    st.subheader("MA scenarios")
    st.dataframe(scenario_rows("MA"), hide_index=True, width="stretch")
    st.subheader("Best overall configuration")
    if summary:
        best = min(summary, key=lambda row: (row["mean_optimality_gap_percent"] if row["mean_optimality_gap_percent"] is not None else float("inf"), row["mean_execution_time_seconds"]))
        st.success(f"{best['algorithm']} with {best['crossover_method']} crossover and {best['mutation_method']} mutation — average value {best['mean_best_value']}, gap {best['mean_optimality_gap_percent']}%, time {best['mean_execution_time_seconds']} seconds.")
        st.caption("Best is ranked by lowest average optimality gap, then by average runtime.")
