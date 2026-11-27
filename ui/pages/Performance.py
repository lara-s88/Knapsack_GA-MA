import streamlit as st
import pandas as pd
import plotly.express as px
import random
import sys
from pathlib import Path
COLORS = {
    "GA": "#F07EBB",  
    "MA": "#2A9FC9" }

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.benchmark import run_benchmark
from experiments.config import ( AlgorithmConfig,ExperimentSetup,ProblemSettings)
from experiments.metrics import (summarize,build_convergence_data)
from experiments.results import save_results
from problem.generator import generate_problem

st.set_page_config( page_title="Performance Analysis",layout="wide")

st.title("Knapsack GA-MA Performance Analysis")

st.write( "Visual comparison of Genetic Algorithm " "and Memetic Algorithm performance.")

st.sidebar.header("Experiment Settings")

n_items = st.sidebar.number_input("Number of items",
    min_value=5,
    max_value=100,
    value=20
)

capacity = st.sidebar.number_input("Knapsack Capacity",
    min_value=10,
    max_value=1000,
    value=100
)

population = st.sidebar.number_input(
    "Population Size",
    min_value=10,
    max_value=500,
    value=50
)

generations = st.sidebar.number_input(
    "Number of Generations",
    min_value=10,
    max_value=1000,
    value=100
)

runs = st.sidebar.number_input(
    "Number of Runs",
    min_value=2,
    max_value=50,
    value=5
)

seed = st.sidebar.number_input(
    "Random Seed",
    min_value=0,
    max_value=10000,
    value=100
)

#function to show bar chart using plotly express

def show_bar(data, x, y, title, color="algorithm"):
    fig = px.bar(
        data,
        x=x,
        y=y,
        color=color,
        color_discrete_map=COLORS,
        title=title,
        barmode="group"
    )

    st.plotly_chart(fig, use_container_width=True)
#--run performance experiments when button is clicked
if st.button("Run Performance Experiments", type="primary"):

    all_summaries = []
    all_convergence = []
    all_records = []
    all_details = []
    all_failures = []

    progress = st.progress(0)
    status = st.empty()

    modes = ["0-1", "unbounded"]

    total = len(modes)

    for mode_index, mode in enumerate(modes):

        status.write(f"Running {mode} experiments...")

        # Generate problem
        generated = generate_problem(
            int(n_items),
            mode,
            rng=random.Random(int(seed))
        )

        problem = ProblemSettings(
            sizes=[int(n_items)],
            fixed_items=generated.items,
            capacity=int(capacity)
        )

        configs = []

# cross over and mutation method comparison experiments

        mutation_methods = (
            ["bit_flip", "swap"]
            if mode == "0-1"
            else ["integer", "random_reset"]
        )

        for algorithm in ["GA", "MA"]:

            for crossover in [
                "single_point",
                "two_point"
            ]:

                for mutation in mutation_methods:

                    configs.append(
                        AlgorithmConfig(
                            algorithm=algorithm,
                            mode=mode,
                            population_size=int(population),
                            generations=int(generations),
                            crossover_method=crossover,
                            selection_method="tournament",
                            crossover_rate=0.8,
                            mutation_method=mutation,
                            mutation_rate=0.01,
                            name=(
                                f"{algorithm}_{mode}_"
                                f"{crossover}_{mutation}"
                            )
                        )
                    )

# mutation rate comparison experiments
        mutation_rates = [
            0.005,
            0.01,
            0.05,
            0.1
        ]

        for algorithm in ["GA", "MA"]:

            for rate in mutation_rates:

                configs.append(
                    AlgorithmConfig(
                        algorithm=algorithm,
                        mode=mode,
                        population_size=int(population),
                        generations=int(generations),
                        crossover_method="single_point",
                        selection_method="tournament",
                        crossover_rate=0.8,
                        mutation_method=mutation_methods[0],
                        mutation_rate=rate,
                        name=(
                            f"{algorithm}_{mode}_"
                            f"mutation_rate_{rate}"
                        )
                    )
                )

# create experiment setup
        setup = ExperimentSetup(
            name=f"performance_{mode}",
            configs=configs,
            problem=problem,
            runs=int(runs),
            base_seed=int(seed),
            compute_optimum=True
        )
# run benchmark 
        records, details, failures = run_benchmark(setup)

        if not records:
            st.warning(f"No results for {mode}")
            continue
# calculate summary
        summary = summarize(records)

        for row in summary:
            row["problem_type"] = mode

        all_summaries.extend(summary)
        all_records.extend(records)
        all_failures.extend(failures)
# build convergence data for plotting fitness improvement over generations.
        convergence = build_convergence_data(
            records,
            details
        )

        for row in convergence:
            row["problem_type"] = mode

        all_convergence.extend(convergence)
        all_details.append(details)

# save results to file for later analysis

        save_results(
            setup,
            records,
            summary,
            failures,
            "results",
            details
        )

        progress.progress(
            (mode_index + 1) / total
        )

    if all_summaries:

        st.session_state["performance_summary"] = all_summaries
        st.session_state["performance_convergence"] = all_convergence

        st.success("Experiments completed successfully!")

    else:
        st.error("No experiment results were generated.")

# load  results from session state if available

summary = st.session_state.get(
    "performance_summary",
    []
)

convergence = st.session_state.get(
    "performance_convergence",
    []
)

if summary:

    df = pd.DataFrame(summary)

    st.divider()

#1 GA VS MA performance graph.
    st.header("1. GA vs MA Performance")

    ga_ma = (
        df.groupby("algorithm")["mean_best_value"]
        .mean()
        .reset_index()
    )
    show_bar(ga_ma, "algorithm", "mean_best_value",
         "GA vs MA Performance")

#2  a solution quality comparison graph.
    st.header("2. Solution Quality Comparison")

    quality = (
        df.groupby("algorithm")[
            "mean_best_value"
        ]
        .mean()
        .reset_index()
    )

    show_bar(quality, "algorithm", "mean_best_value",
         "Solution Quality")


#3 execution time comparison graph.

    st.header("3. Execution Time Comparison")

    timing = (
        df.groupby("algorithm")[
            "mean_execution_time_seconds"
        ]
        .mean()
        .reset_index()
    )
    show_bar(timing, "algorithm", "mean_execution_time_seconds",
         "Execution Time")

#4 convergence graph showing fitness improvement over generations.

    st.header("4. Convergence Graph")

    if convergence:

        conv_df = pd.DataFrame(convergence)
    
        show_bar(conv_df,"generation","mean_best_value","Convergence")
      
    else:
      st.warning("Convergence data is not available.")

#5 graph comparing bounded and unbounded problems.

    st.header("5. Bounded vs Unbounded Comparison")

    bounded = (
        df.groupby(
            ["problem_type", "algorithm"]
        )["mean_best_value"]
        .mean()
        .reset_index()
    )
    show_bar( bounded,"problem_type","mean_best_value",  "Bounded vs Unbounded") 

#6 graph comparing different crossover methods.

    st.header("6. Crossover Methods Comparison")

    crossover_df = (
        df.groupby(
            ["algorithm", "crossover_method"]
        )["mean_best_value"]
        .mean()
        .reset_index()
    )

    show_bar(crossover_df,"crossover_method","mean_best_value","Crossover Methods Comparison")

#7 graph comparing different mutation rates.
    st.header("7. Mutation Rates Comparison")

    if "mutation_rate" in df.columns:

        mutation_df = df[
            df["mutation_rate"].isin(
                [0.005, 0.01, 0.05, 0.1]
            )
        ]

        mutation_df = (
            mutation_df.groupby(
                ["algorithm", "mutation_rate"]
            )["mean_best_value"]
            .mean()
            .reset_index()
        )

        show_bar(mutation_df,"mutation_rate","mean_best_value","Mutation Rates Comparison")
    else:
        st.warning(
            "Mutation rate is not included in the summary data."
        )

#8 average results across multiple runs, preferably with error bars.
    st.header("8. Average Results Across Runs")
    average_df = (
        df.groupby("algorithm")[
            "mean_best_value"
        ]
        .mean()
        .reset_index()
    )

    show_bar(average_df,"algorithm","mean_best_value","Average Results Across Runs")
    
    st.divider()

#----table for results---

    st.header("Experiment Results Table")

    st.dataframe(df,use_container_width=True,hide_index=True)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button( label="Download Results CSV",data=csv,file_name="performance_results.csv", mime="text/csv")

else:
    st.info( "Click Run Performance Experiments " "to generate graphs.")
