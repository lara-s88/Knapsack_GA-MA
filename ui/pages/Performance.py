import streamlit as st
import pandas as pd
import plotly.express as px
import re
from pathlib import Path
import sys

COLORS = {"GA": "#e51670ab", "MA": "#23399280"}
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)) if str(ROOT) not in sys.path else None

from ui.data_loader import discover_experiments, load_experiment

st.set_page_config(page_title="Performance Analysis", layout="wide")
st.title("Knapsack GA-MA Performance Analysis")
st.write("Visual comparison of saved GA and MA experiments.")

def dataframe(rows):
    df = pd.DataFrame(rows)
    if not df.empty:
        for col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                df[col] = values
    return df


def add_short_labels(df):
    df = df.sort_values(["algorithm", "config_name"]).reset_index(drop=True).copy()
    df["short_label"] = ""
    for alg in ["GA", "MA"]:
        indexes = df.index[df["algorithm"] == alg]
        for i, index in enumerate(indexes, 1):
            df.loc[index, "short_label"] = f"{alg}{i}"
    return df


def show_bar(df, x, y, title):
    if df.empty:
        st.info("No results are available for this comparison.")
        return
    fig = px.bar(
        df, x=x, y=y, color="algorithm", barmode="group",
        title=title, color_discrete_map=COLORS,
        hover_data=["config_name"] if "config_name" in df else None)
    st.plotly_chart(fig, use_container_width=True)


def method_chart(df, method, title, split_by=None):
    if df.empty or method not in df:
        st.info("No results are available for this comparison.")
        return
    groups = ["algorithm", method]
    if split_by and split_by in df and df[split_by].nunique() > 1:
        groups.append(split_by)
    chart = df.groupby(groups, as_index=False)["mean_best_value"].mean()
    fig = px.bar(
        chart, x=method, y="mean_best_value", color="algorithm",
        barmode="group", facet_col=split_by if split_by in groups else None,
        title=title, color_discrete_map=COLORS)
    st.plotly_chart(fig, use_container_width=True)


def category_rows(df, marker, field):
    if "config_name" in df:selected = df[df["config_name"].astype(str).str.contains(
            marker, case=False, regex=False )]
    if not selected.empty:return selected.copy()
    return df.copy() if field in df and df[field].nunique() > 1 else pd.DataFrame()


def config_suffix(name):
    return re.sub(r"^(GA|MA)[_-]", "", str(name), count=1)


experiments = [e for e in discover_experiments() if e["is_valid"]]
if not experiments:
    st.warning("No valid saved experiments were found.")
    st.stop()

labels = [f'{e["name"]} | {e["generated_at"] or "Unknown date"}'for e in experiments]
selected = experiments[labels.index(st.sidebar.selectbox("Choose saved experiment", labels))]

try:
    data = load_experiment(selected["folder"])
except Exception as error:
    st.error(f"Could not load experiment: {error}")
    st.stop()

summary = dataframe(data.get("summary", []))
convergence = dataframe(data.get("convergence", []))
comparisons = dataframe(data.get("comparisons", []))

if summary.empty:
    st.warning("This experiment has no summary results.")
    st.stop()

required = ["algorithm", "config_name", "mean_best_value", "mode", "n_items", "run_count"]
if not all(col in summary for col in required):
    st.error("The saved summary is missing required columns.")
    st.stop()

summary = add_short_labels(summary)

st.divider()

st.header("Experiment Information")
metadata = data.get("metadata", {})
problem = metadata.get("setup", {}).get("problem", {})
problem_types = summary.get("problem_type", summary["mode"]).dropna().unique()
item_counts = sorted(summary["n_items"].dropna().unique())
populations = sorted(summary["population_size"].dropna().unique()) if "population_size" in summary else []
generations = sorted(summary["generations_configured"].dropna().unique()) if "generations_configured" in summary else []
elite_counts = sorted(summary["elite_count"].dropna().unique()) if "elite_count" in summary else []
runs = sorted(summary["run_count"].dropna().unique())

local_search_used = (
    "mean_local_search_evaluations" in summary
    and (pd.to_numeric(summary["mean_local_search_evaluations"], errors="coerce").fillna(0) > 0).any())

info = [
    ("Problem", ", ".join(map(str, problem_types))),
    ("Number of items", ", ".join(map(str, item_counts))),
    ("Capacity", problem.get("capacity", "Not recorded")),
    ("Population size", ", ".join(map(str, populations)) or "Not recorded"),
    ("Generations", ", ".join(map(str, generations)) or "Not recorded"),
    ("Elite counts", ", ".join(map(str, elite_counts)) or "Not recorded"),
    ("Runs", ", ".join(map(str, runs))),
    ("Configurations", str(len(summary))),
    ("Local search", "Used" if local_search_used else "Not recorded")]

cols = st.columns(4)
for i, (label, value) in enumerate(info):
    cols[i % 4].metric(label, value)

st.divider()

st.header("Overall Algorithm Performance")
st.subheader("Average Best Solution Value")
fig = px.line(
    summary, x="short_label", y="mean_best_value",
    color="algorithm", line_group="algorithm", markers=True,
    hover_data=["config_name"], title="Average Best Value Across Configurations",
    color_discrete_map=COLORS
    )
fig.update_layout(xaxis_title="Configuration", yaxis_title="Average Best Value")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Execution Time")
time_df = summary.dropna(subset=["mean_execution_time_seconds"])
if not time_df.empty:
    show_bar(time_df, "short_label", "mean_execution_time_seconds",
             "Average Execution Time (seconds)")
else:
    st.info("Execution-time data is unavailable.")

st.subheader("Optimality Gap")
if "mean_optimality_gap_percent" not in summary:
    st.info("Optimality-gap data was not saved for this experiment.")
else:
    gap_df = summary.dropna(subset=["mean_optimality_gap_percent"])
    if gap_df.empty:
        st.info("No optimality-gap values were recorded.")
    else:
        fig = px.line(
            gap_df, x="short_label", y="mean_optimality_gap_percent",
            color="algorithm", line_group="algorithm", markers=True,
            text="mean_optimality_gap_percent", hover_data=["config_name"],
            title="Average Optimality Gap", color_discrete_map=COLORS
        )
        fig.update_traces(
            marker=dict(size=12), texttemplate="%{text:.2f}%",
            textposition="top center"
        )
        fig.update_layout(xaxis_title="Configuration", yaxis_title="Optimality Gap (%)")
        st.plotly_chart(fig, use_container_width=True)
        if (gap_df["mean_optimality_gap_percent"] == 0).all():
            st.caption("All recorded configurations reached the known optimum: their average optimality gap is 0%.")

st.divider()

st.header("GA vs MA Convergence")
needed = {"config_name", "algorithm", "generation", "mean_best_value"}
if not convergence.empty and needed.issubset(convergence.columns):
    ga = convergence.loc[convergence["algorithm"] == "GA", "config_name"].dropna().unique()
    ma = convergence.loc[convergence["algorithm"] == "MA", "config_name"].dropna().unique()
    ga_pairs = {config_suffix(n): n for n in ga}
    ma_pairs = {config_suffix(n): n for n in ma}
    common = sorted(set(ga_pairs) & set(ma_pairs))

    if common:
        chosen = next((n for n in common if "baseline" in n.lower()), common[0])
        names = [ga_pairs[chosen], ma_pairs[chosen]]
        conv_df = convergence[convergence["config_name"].isin(names)]

        fig = px.line(
            conv_df, x="generation", y="mean_best_value",
            color="algorithm", markers=True,
            title="GA vs MA: Best Value Across Generations",
            color_discrete_map=COLORS
        )
        fig.update_layout(xaxis_title="Generation", yaxis_title="Average Best Value")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Matched configuration: {chosen}")
    else:
        st.info("No matching GA and MA convergence configurations were found.")
else:
    st.info("Convergence data is unavailable.")

st.divider()

st.header("Operator Comparisons")
st.subheader("Parent Selection")
selection_df = category_rows(summary, "_selection_", "selection_method")
if not selection_df.empty:
    method_chart(selection_df, "selection_method", "Tournament vs Roulette Selection")
else:
    st.info("No separate parent-selection comparison was saved.")

st.subheader("Crossover Methods")
crossover_df = category_rows(summary, "_crossover_", "crossover_method")
if not crossover_df.empty:
    method_chart(crossover_df, "crossover_method",
                 "Single-Point vs Two-Point Crossover", "mutation_method")
else:
    st.info("No separate crossover comparison was saved.")

st.subheader("Elitism")
elite_df = category_rows(summary, "_elite_", "elite_count")
if not elite_df.empty and "elite_count" in elite_df:
    elite = elite_df.dropna(subset=[
        "algorithm", "elite_count", "population_size",
        "mean_best_value", "run_count"
    ]).copy()
    elite["elite_rate_percent"] = 100 * elite["elite_count"] / elite["population_size"]

    def combine_elite_runs(group):
        counts = group["run_count"].astype(float)
        means = group["mean_best_value"].astype(float)
        total = counts.sum()
        mean = (counts * means).sum() / total
        stds = group.get("std_best_value", pd.Series(0.0, index=group.index)).fillna(0).astype(float)
        variance = (((counts - 1) * stds.pow(2)).sum()+ (counts * (means - mean).pow(2)).sum())
        std = (variance / (total - 1)) ** 0.5 if total > 1 else None
        return pd.Series({"mean_best_value": mean, "std_best_value": std, "run_count": total})

    elite = (
        elite.groupby(["algorithm", "elite_rate_percent"], as_index=False)
        .apply(combine_elite_runs, include_groups=False)
        .reset_index(drop=True)
    )
    fig = px.line(
        elite, x="elite_rate_percent", y="mean_best_value",
        color="algorithm", markers=True,
        title="GA vs MA: Average Best Fitness by Elite Count",
        labels={
            "elite_rate_percent": "Elitism Rate (%)",
            "mean_best_value": "Average Best Fitness",
            "algorithm": "Algorithm"
        },
        color_discrete_map=COLORS
    )
    fig.update_traces(marker={"size": 12})
    fig.update_layout(xaxis_title="Elitism Rate (%)")
    st.plotly_chart(fig, use_container_width=True)
else:
    saved = sorted(summary["elite_count"].dropna().unique()) if "elite_count" in summary else []
    if len(saved) <= 1:
        st.info(f"This saved experiment contains only one elite count ({saved or 'none'}). "
            "Rerun Algorithm Comparison to save the configured elitism levels: 0, 2, and 5.")
    else:
        st.info("No separate elitism comparison was saved.")

st.divider()

st.header("Matched GA vs MA Comparison")
if not comparisons.empty:
    metrics = [
        ("Best Solution Value", "ga_mean_best_value", "ma_mean_best_value",
         "ga_std_best_value", "ma_std_best_value"),
        ("Execution Time (seconds)", "ga_mean_execution_time_seconds",
         "ma_mean_execution_time_seconds", "ga_std_execution_time_seconds",
         "ma_std_execution_time_seconds"),
        ("Optimality Gap (%)", "ga_mean_optimality_gap_percent",
         "ma_mean_optimality_gap_percent", "ga_std_optimality_gap_percent",
         "ma_std_optimality_gap_percent"),
        ("Total Evaluations", "ga_mean_total_evaluations",
         "ma_mean_total_evaluations", "ga_std_total_evaluations",
         "ma_std_total_evaluations")
    ]
    pairs = comparisons.sort_values("config_name_ga").reset_index(drop=True).copy()
    pairs["Pair"] = [f"Pair {i}" for i in range(1, len(pairs) + 1)]
    chart_cols = st.columns(2)

    for i, (title, ga, ma, ga_std, ma_std) in enumerate(metrics):
        if ga not in pairs or ma not in pairs:
            continue
        rows = []
        for _, pair in pairs.iterrows():
            for alg, mean, std, config in [
                ("GA", pair[ga], pair.get(ga_std), pair["config_name_ga"]),
                ("MA", pair[ma], pair.get(ma_std), pair["config_name_ma"])
            ]:
                rows.append({
                    "Pair": pair["Pair"], "Algorithm": alg,
                    "Mean": mean, "Std": std, "Configuration": config
                })

        plot = pd.DataFrame(rows)
        plot["Mean"] = pd.to_numeric(plot["Mean"], errors="coerce")
        plot = plot.dropna(subset=["Mean"])
        if not plot.empty:
            fig = px.bar(
                plot, x="Pair", y="Mean", color="Algorithm",
                hover_data=["Configuration"], barmode="group",
                title=title, color_discrete_map=COLORS
            )
            chart_cols[i % 2].plotly_chart(fig, use_container_width=True)

    st.caption(f"Matched configuration pairs: {len(pairs)}")
else:
    st.info("No matched GA-MA comparison data was saved.")

st.divider()

st.header("Experiment Results Table")
display_columns = [
    "config_name", "elite_count", "selection_method",
    "local_search_rate", "max_local_search_steps",
    "survivor_selection", "mean_best_value", "std_best_value",
    "mean_best_wieghted_value", "mean_fitness_evaluations",
    "mean accepted_moves"
]
available = [col for col in display_columns if col in summary]
st.dataframe(summary[available], use_container_width=True, hide_index=True)
st.download_button("Download Results CSV", summary.to_csv(index=False).encode("utf-8"),
    "performance_results.csv", "text/csv")
