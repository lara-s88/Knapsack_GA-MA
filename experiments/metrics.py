import statistics

from problem.fitness import calculate_chromosome_value, calculate_chromosome_weight


def _pick(raw, *names):
    for n in names:
        if n in raw:
            return raw[n]
    raise KeyError(f"algorithm result has none of the fields {names}")


def normalise_result(raw, algorithm):
   
    return {
        "algorithm": algorithm,
        "mode": raw["mode"],
        "best_chromosome": list(raw["best_chromosome"]),
        "best_value": raw["best_value"],
        "best_weight": raw["best_weight"],
        "fitness_score": raw["fitness_score"],
        "history": list(raw["history"]),
        "generations": _pick(raw, "generations_completed", "generations"),
        "fitness_evaluations": _pick(raw, "fitness_evaluations", "evaluations"),
        "local_search_evaluations": raw.get("local_search_evaluations", 0),
        "total_evaluations": raw.get("total_evaluations", raw.get("fitness_evaluations", raw.get("evaluations", 0)) + raw.get("local_search_evaluations", 0)),
        "neighbor_candidates": raw.get("neighbor_candidates", 0),
        "accepted_moves": raw.get("accepted_moves", 0),
        "local_search_calls": raw.get("local_search_calls", 0),
        "mutation_method": raw.get("mutation_method"),
        "elapsed_time": _pick(raw, "execution_time", "elapsed_time"),
    }


def optimal_value(problem):
 
    cap, items = problem.capacity, problem.items
    dp = [0] * (cap + 1)
    if problem.mode == "0-1":
        for it in items:
            w, v = it["weight"], it["value"]
            for c in range(cap, w - 1, -1):
                if dp[c - w] + v > dp[c]:
                    dp[c] = dp[c - w] + v
    else:
        for c in range(1, cap + 1):
            for it in items:
                w, v = it["weight"], it["value"]
                if w <= c and dp[c - w] + v > dp[c]:
                    dp[c] = dp[c - w] + v
    return dp[cap]


def convergence_generation(history):
    
    final = history[-1]
    for gen, value in enumerate(history):
        if value >= final:
            return gen
    return len(history) - 1


def verify_solution(problem, result):
  
    chrom = result["best_chromosome"]
    weight = calculate_chromosome_weight(chrom, problem.items)
    value = calculate_chromosome_value(chrom, problem.items)
    valid = problem.is_valid_chromosome(chrom) and weight <= problem.capacity
    consistent = weight == result["best_weight"] and value == result["best_value"]
    return valid, consistent


def compute_run_metrics(problem, config, result, seed, optimum=None):
  
    valid, consistent = verify_solution(problem, result)
    history = result["history"]
    best = result["best_value"]

    if optimum is None:
        gap = is_opt = None
    else:
        gap = 100.0 * (optimum - best) / optimum if optimum > 0 else 0.0
        is_opt = best == optimum

    return {
      
        "config_name": config.name,
        "algorithm": config.algorithm,
        "mode": config.mode,
        "n_items": problem.n,
        "capacity": problem.capacity,
        "seed": seed,
       
        "population_size": config.population_size,
        "generations_configured": config.generations,
        "elite_count": config.elite_count,
        "selection_method": config.selection_method,
        "tournament_size": config.tournament_size,
        "crossover_method": config.crossover_method,
        "crossover_rate": config.crossover_rate,
        "mutation_rate": config.mutation_rate,
        "mutation_method": config.mutation_method,
        "local_search_rate": config.local_search_rate if config.algorithm == "MA" else None,
        "max_local_search_steps": config.max_local_search_steps if config.algorithm == "MA" else None,
        
        "best_value": best,
        "best_weight": result["best_weight"],
        "elapsed_time": result["elapsed_time"],
        "fitness_evaluations": result["fitness_evaluations"],
        "local_search_evaluations": result["local_search_evaluations"],
        "total_evaluations": result["total_evaluations"],
        "neighbor_candidates": result["neighbor_candidates"],
        "accepted_moves": result["accepted_moves"],
        "local_search_calls": result["local_search_calls"],
        "generations": result["generations"],
        "fitness_score": result["fitness_score"],
        "avg_history_value": statistics.mean(history), 
        
        "capacity_utilization": result["best_weight"] / problem.capacity,
        "optimal_value": optimum,
        "gap_percent": gap,
        "is_optimal": is_opt,
        "initial_best_value": history[0],
        "converged_at": convergence_generation(history),
        "valid": valid,
        "consistent": consistent,
    }


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def _std(values):
    values = [v for v in values if v is not None]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _round(x, digits=4):
    return None if x is None else round(x, digits)


SUMMARY_PARAM_COLUMNS = (
    "population_size", "generations_configured", "selection_method", "crossover_method",
    "crossover_rate", "mutation_rate", "mutation_method", "local_search_rate", "max_local_search_steps",
)


def summarize(records):
  
    groups = {}
    for r in records:
        groups.setdefault((r["config_name"], r["algorithm"], r["mode"], r["n_items"]), []).append(r)

    rows = []
    for (name, algo, mode, n), rs in sorted(groups.items(), key=lambda kv: (kv[0][2], kv[0][3], kv[0][1], kv[0][0])):
        values = [r["best_value"] for r in rs]
        row = {"config_name": name, "algorithm": algo, "mode": mode, "n_items": n, "runs": len(rs)}
        row.update({p: rs[0][p] for p in SUMMARY_PARAM_COLUMNS})
        row.update({
            "best_value_max": max(values),
            "best_value_min": min(values),
            "best_value_mean": _round(statistics.mean(values), 3),
            "best_value_std": _round(_std(values), 3),
            "best_weight_mean": _round(_mean(r["best_weight"] for r in rs), 3),
            "avg_fitness_mean": _round(_mean(r["fitness_score"] for r in rs), 3),
            "avg_history_value_mean": _round(_mean(r["avg_history_value"] for r in rs), 3),
            "capacity_utilization_mean": _round(_mean(r["capacity_utilization"] for r in rs)),
            "gap_percent_mean": _round(_mean(r["gap_percent"] for r in rs)),
            "optimal_found_percent": _round(
                None if rs[0]["is_optimal"] is None
                else 100.0 * sum(r["is_optimal"] for r in rs) / len(rs), 1),
            "fitness_evaluations_mean": _round(_mean(r["fitness_evaluations"] for r in rs), 1),
            "local_search_evaluations_mean": _round(_mean(r["local_search_evaluations"] for r in rs), 1),
            "total_evaluations_mean": _round(_mean(r["total_evaluations"] for r in rs), 1),
            "neighbor_candidates_mean": _round(_mean(r["neighbor_candidates"] for r in rs), 1),
            "accepted_moves_mean": _round(_mean(r["accepted_moves"] for r in rs), 1),
            "generations_mean": _round(_mean(r["generations"] for r in rs), 1),
            "elapsed_time_mean": _round(_mean(r["elapsed_time"] for r in rs)),
            "elapsed_time_std": _round(_std([r["elapsed_time"] for r in rs])),
            "converged_at_mean": _round(_mean(r["converged_at"] for r in rs), 2),
            "valid_percent": _round(100.0 * sum(r["valid"] for r in rs) / len(rs), 1),
            "consistent_percent": _round(100.0 * sum(r["consistent"] for r in rs) / len(rs), 1),
        })
        rows.append(row)
    return rows
