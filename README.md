# Knapsack Problem Solver Using Genetic and Memetic Algorithms

## 1. Project Overview

This project implements two metaheuristic optimization algorithms: the Genetic Algorithm (GA) and the Memetic Algorithm (MA) to solve two variations of the Knapsack Problem:

- **Bounded (0-1) Knapsack Problem:** Each item can be selected at most once.
- **Unbounded Knapsack Problem:** Each item type can be selected multiple times.

The project provides an interactive dashboard that allows users to create and save Knapsack problem instances, configure experiments, run algorithm comparisons, and analyze the obtained results.

The main goal is to investigate how different algorithm configurations affect solution quality, execution time, and computational effort.

## 2. Main Objectives

- Implement GA and MA for both Knapsack variations.
- Compare different selection, crossover, mutation, and elitism configurations.
- Evaluate solution quality and execution time.
- Investigate the effect of Local Search in the Memetic Algorithm.
- Provide experimental results through an interactive dashboard.
- Support reproducible experiments using controlled random seeds and saved problem instances.

## 3. Project Structure

The project is organized into the following main directories and files:

- **algorithms/**: Contains the Genetic Algorithm, Memetic Algorithm, Local Search, and genetic operators.
- **problem/**: Contains the Knapsack problem definition, fitness calculations, and problem generation.
- **experiments/**: Contains experiment configurations, benchmarking, evaluation metrics, complexity analysis, and result handling.
- **ui/**: Contains the Streamlit dashboard, data loader, and dashboard pages.
- **test/**: Contains automated tests for the problem logic, algorithms, operators, metrics, and benchmarking.
- **results/**: Stores saved problem instances and experiment-related results.
- **main.py**: Provides the command-line interface for running experiments.

## 4. Installation and Requirements

### 4.1 Development Environment

- **Programming Language:** Python 3.12.
- **Development Environment:** Visual Studio Code.
- **Dashboard Framework:** Streamlit.
- **Operating System:** Windows.

### 4.2 Requirements

The project uses the following Python libraries:

- Streamlit.
- Pandas.
- Plotly.
- Pytest (for running automated tests).

### 4.3 Installing Dependencies

Open a terminal in the project root directory and run:

```bash
python -m pip install streamlit pandas plotly pytest
```

## 5. Running the Application

To launch the interactive dashboard, run:

```bash
streamlit run ui/Dashboard.py
```

The dashboard will open in your default web browser.

## 6. Supported Knapsack Problems

The application supports two types of the Knapsack Problem.

### 6.1 Bounded (0-1) Knapsack

In the 0-1 Knapsack Problem, each item can either be selected once or not selected at all.

The objective is to maximize the total value without exceeding the given knapsack capacity.

### 6.2 Unbounded Knapsack

In the Unbounded Knapsack Problem, each item type can be selected multiple times.

The objective is to maximize the total value while keeping the total weight within the knapsack capacity.

## 7. Implemented Algorithms

### 7.1 Genetic Algorithm (GA)

The Genetic Algorithm is a population-based optimization technique inspired by natural selection.

It uses the following main operations:

- **Selection:** Selects individuals to produce offspring.
- **Crossover:** Combines selected parents to create new solutions.
- **Mutation:** Introduces random changes to maintain population diversity.
- **Elitism:** Preserves the best individuals across generations.

### 7.2 Memetic Algorithm (MA)

The Memetic Algorithm combines Genetic Algorithm operations with Local Search.

After generating and mutating offspring, Local Search attempts to improve selected solutions before they become part of the next generation.

This combination aims to balance exploration of the search space with local improvement.

Local Search introduces additional computational work, which is considered when evaluating the performance of MA.

## 8. Algorithm Comparison Experiments

The comparison dashboard evaluates GA and MA using multiple configurations.

The configurations vary the following parameters:

- **Algorithms:** Genetic Algorithm (GA) and Memetic Algorithm (MA).
- **Selection Methods:** Tournament and Roulette.
- **Crossover Methods:** Single-point and Two-point.
- **Mutation Methods:**
  - For Bounded (0-1) Knapsack: Bit-flip and Swap.
  - For Unbounded Knapsack: Integer and Random-reset.
- **Elitism:** 0, 2, or 5 elite individuals.

This produces:

2 algorithms × 2 selection methods × 2 crossover methods × 2 mutation methods × 3 elitism settings = **48 configurations per problem mode**.

The comparison dashboard allows users to specify:

- Population size.
- Number of generations.
- Number of repeated runs.
- First run seed.

The remaining comparison parameters are generated automatically by the dashboard.

## 9. Experimental Results and Evaluation

The algorithm comparison experiments were conducted using the following settings:

- **Population Size:** 50.
- **Generations:** 100.
- **Runs per Configuration:** 5.
- **First Run Seed:** 100.
- **Number of Configurations:** 48 per problem mode.
- **Total Runs:** 240 per problem mode.

Each saved problem instance contained 50 item types and had a knapsack capacity of 100.

### 9.1 Bounded (0-1) Knapsack Results

The comparison completed 240 runs successfully, with no failed runs.

The best average solution value reported was 640, with an optimality gap of 0.0%.

Both GA and MA configurations achieved the optimal value in some configurations.

The dashboard identified a GA configuration using single-point crossover and bit-flip mutation as the best overall configuration according to its ranking.

**Saved Experiment ID:**

`comparison_problem_9_20261213_120249_233011`

### 9.2 Unbounded Knapsack Results

The comparison also completed 240 runs successfully, with no failed runs.

The best-performing configuration identified by the dashboard was an MA configuration using:

- **Selection:** Roulette.
- **Crossover:** Single-point.
- **Mutation:** Random-reset.
- **Elitism:** 2.

Its results were:

- **Average Value:** 7591.2.
- **Average Optimality Gap:** 12.745%.
- **Average Runtime:** 0.805055 seconds.

The best GA configuration achieved:

- **Average Value:** 7236.6.
- **Optimality Gap:** 16.821%.
- **Average Runtime:** 0.640205 seconds.

These results show a trade-off between solution quality and execution time. The best MA configuration achieved a better average solution value and a lower optimality gap, while the best GA configuration ran faster.

**Saved Experiment ID:**

`comparison_problem_10_20261213_120942_438563`

### 9.3 Evaluation Metrics

The experiments use the following metrics to evaluate algorithm performance:

- **Average Value:** Measures the average objective value obtained across repeated runs.
- **Optimality Gap:** Measures the difference between the obtained solution and the reference optimal value.
- **Average Runtime:** Measures the average execution time.
- **Optimal Runs:** Counts how many runs reached the reference optimal value.
- **Fitness Evaluations:** Counts objective-function evaluations performed by the algorithm.
- **Local Search Evaluations:** Measures the additional evaluations performed by the Local Search component of MA.

The exact dynamic programming solution is used as a reference for evaluating optimality gaps, not as one of the main optimization algorithms being compared.

## 10. Reproducibility and Experimental Fairness

To support reproducible and fair experiments, the comparison uses controlled experimental conditions.

The algorithm comparison experiments use:

- The same saved problem instance and capacity for all configurations within each problem mode.
- A common population size and number of generations.
- The same run settings and seed schedule across configurations.
- Five repeated runs for each configuration.
- The same comparison framework for GA and MA, while MA additionally performs Local Search.

The use of repeated seeded runs helps evaluate the consistency of stochastic algorithm results.

Since MA performs additional Local Search operations, its computational effort is evaluated separately through Local Search evaluation counts. This additional work should be considered when interpreting runtime and performance differences between GA and MA.

The saved experiment results can be identified using their experiment IDs.

### Saved Comparison Experiments

| Problem Type | Experiment ID | Successful Runs |
|---|---|---:|
| Bounded (0-1) | `comparison_problem_9_20261213_120249_233011` | 240 |
| Unbounded | `comparison_problem_10_20261213_120942_438563` | 240 |

## 11. Limitations

- Experimental results depend on the selected problem instances and algorithm parameters.
- GA and MA are stochastic algorithms, so results may vary with different random seeds.
- Runtime measurements may vary depending on the computer and system environment.
- The comparison evaluates selected combinations of operators and elitism settings; it does not cover every possible configuration.
- The Memetic Algorithm performs additional Local Search operations, which introduce extra computational cost.
- The reported results are based on the tested problem instances and should not be considered a guarantee of performance on every possible Knapsack instance.

## 12. Conclusion

This project provides an interactive environment for solving and comparing Bounded (0-1) and Unbounded Knapsack Problems using Genetic and Memetic Algorithms.

The experiments demonstrate how selection, crossover, mutation, and elitism choices can affect solution quality and execution time.

They also show the potential benefit of Local Search in improving solution quality, while highlighting its additional computational cost.

The dashboard makes it possible to examine these differences through repeated experiments, saved results, and performance metrics.