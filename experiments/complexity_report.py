
import csv
import os
from collections import defaultdict
from statistics import mean


def generate_complexity_report(records, output_folder):

    os.makedirs(output_folder, exist_ok=True)

    grouped_results = defaultdict(list)

    for record in records:

        key = (
            record.get("algorithm"),
            record.get("mode"),
            record.get("n_items")
        )

        grouped_results[key].append(record)

    report = []

    for (algorithm, mode, n_items), runs in grouped_results.items():

        execution_times = [
            r.get("execution_time_seconds", 0)
            for r in runs
        ]

        fitness_evaluations = [
            r.get("fitness_evaluations", 0)
            for r in runs
        ]

        local_search_evaluations = [
            r.get("local_search_evaluations", 0)
            for r in runs
        ]

        report.append({

            "algorithm": algorithm,

            "mode": mode,

            "n_items": n_items,

            "number_of_runs": len(runs),

            "average_execution_time": mean(execution_times),

            "average_fitness_evaluations": mean(
                fitness_evaluations
            ),

            "average_local_search_evaluations": mean(
                local_search_evaluations
            )
        })

    output_file = os.path.join(
        output_folder,
        "complexity_results.csv"
    )

    if report:

        with open(
            output_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=report[0].keys()
            )

            writer.writeheader()

            writer.writerows(report)

    print("Complexity report generated successfully!")

    return report


if __name__ == "__main__":

    print(
        "This module is imported by main.py "
        "to generate experimental complexity reports."
    )
