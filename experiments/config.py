
import json
from dataclasses import asdict, dataclass, field, replace

MODES = ("0-1", "unbounded")
ALGORITHMS = ("GA", "MA")
SELECTION_METHODS = ("tournament", "roulette")
CROSSOVER_METHODS = ("single_point", "two_point")
MUTATION_METHODS = ("bit_flip", "swap", "integer", "random_reset")
MA_ONLY_PARAMS = ("local_search_rate", "max_local_search_steps")

ELITE_COUNTS = (0, 2, 5)

@dataclass(frozen=True)
class AlgorithmConfig:
    
    algorithm: str = "GA"                    
    mode: str = "0-1"                        
    population_size: int = 100
    generations: int = 100
    elite_count: int = 2
    selection_method: str = "tournament"     
    tournament_size: int = 3
    crossover_method: str = "single_point"   
    crossover_rate: float = 0.8              
    mutation_rate: float = 0.01
    mutation_method: str | None = None
    local_search_rate: float = 0.2           
    max_local_search_steps: int = 20        
    name: str = ""                           

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {self.algorithm!r}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.selection_method not in SELECTION_METHODS:
            raise ValueError(f"selection_method must be one of {SELECTION_METHODS}")
        if self.crossover_method not in CROSSOVER_METHODS:
            raise ValueError(f"crossover_method must be one of {CROSSOVER_METHODS}")
        allowed_mutations = ("bit_flip", "swap") if self.mode == "0-1" else ("integer", "random_reset")
        if self.mutation_method is None:
            object.__setattr__(self, "mutation_method", allowed_mutations[0])
        if self.mutation_method not in allowed_mutations:
            raise ValueError(f"mutation_method for {self.mode} must be one of {allowed_mutations}")
        if self.population_size <= 0 or self.generations < 0:
            raise ValueError("population_size must be > 0 and generations >= 0")
        if not 0 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be in [0, population_size)")
        if self.selection_method == "tournament" and not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be in [1, population_size]")
        for p in ("crossover_rate", "mutation_rate", "local_search_rate"):
            if not 0 <= getattr(self, p) <= 1:
                raise ValueError(f"{p} must be between 0 and 1")
        if self.max_local_search_steps < 0:
            raise ValueError("max_local_search_steps must be >= 0")
        if not self.name:
            object.__setattr__(self, "name", f"{self.algorithm}_{self.mode}")

    def algorithm_kwargs(self):
       
        kwargs = {
            "elite_count": self.elite_count,
            "population_size": self.population_size,
            "generations": self.generations,
            "selection_method": self.selection_method,
            "tournament_size": self.tournament_size,
            "crossover_method": self.crossover_method,
            "crossover_rate": self.crossover_rate,
            "mutation_rate": self.mutation_rate,
            "mutation_method": self.mutation_method,
        }
        if self.algorithm == "MA":
            kwargs["local_search_rate"] = self.local_search_rate
            kwargs["max_local_search_steps"] = self.max_local_search_steps
        return kwargs

    def with_overrides(self, **changes):
        return replace(self, **changes)

    def to_dict(self):
        return asdict(self)


@dataclass
class ProblemSettings:
   
    sizes: list = field(default_factory=lambda: [20, 50])
    weight_range: tuple = (1, 50)
    value_range: tuple = (10, 100)
    capacity_ratio: float = 0.4
    fixed_items: list | None = None
    capacity: int | None = None


@dataclass
class ExperimentSetup:
   
    name: str = "experiment"
    configs: list = field(default_factory=list)
    problem: ProblemSettings = field(default_factory=ProblemSettings)
    runs: int = 5                  
    base_seed: int = 1000         
    compute_optimum: bool = True   # exact DP optimum, used for the gap metric

    @property
    def seeds(self):
        return [self.base_seed + i for i in range(self.runs)]

    def to_dict(self):
        return {
            "name": self.name, "runs": self.runs, "base_seed": self.base_seed,
            "compute_optimum": self.compute_optimum,
            "problem": asdict(self.problem),
            "configs": [c.to_dict() for c in self.configs],
        }


def baseline_configs(algorithms=ALGORITHMS, modes=MODES, **overrides):
    return [AlgorithmConfig(algorithm=a, mode=m, **overrides)
            for a in algorithms for m in modes]


def sweep(configs, param, values):
    values = list(values)
    if not values:raise ValueError( f"No values supplied for parameter {param!r}")
    if param == "mutation_method":
        invalid = [ value for value in values if value not in MUTATION_METHODS ]
        if invalid: raise ValueError(f"Invalid mutation methods: {invalid}")
    output = []

    for config in configs:
        if (param in MA_ONLY_PARAMS and config.algorithm != "MA"):
            if config not in output:
                output.append(config)
            continue
        for value in values:
            if param == "mutation_method":
                valid_for_mode = (("bit_flip", "swap")
                    if config.mode == "0-1"
                    else ("integer", "random_reset"))
                if value not in valid_for_mode:
                    continue

            new_config = config.with_overrides( **{param: value}, name=f"{config.name}|{param}={value}")
            output.append(new_config)

    if not output:
        raise ValueError(f"No configurations support {param} values {values}")
    return output


def sweep_many(configs, sweeps):
    
    for param, values in sweeps.items():
        configs = sweep(configs, param, values)
    return configs



EXPERIMENTS = {
    "baseline":       {},
    "selection":      {"selection_method": ["tournament", "roulette"]},
    "elitism":        {"elite_count": list(ELITE_COUNTS)},
    "crossover":      {"crossover_method": ["single_point", "two_point"]},
    "crossover_rate": {"crossover_rate": [0.6, 0.8, 0.9, 1.0]},
    "mutation":       {"mutation_rate": [0.005, 0.01, 0.05, 0.1]},
    "mutation_method": {"mutation_method": ["bit_flip", "swap"]},
    "mutation_method_unbounded": {"mutation_method": ["integer", "random_reset"]},
    "population":     {"population_size": [25, 50, 100, 200]},
    "generations":    {"generations": [50, 100, 200, 400]},
    "local_search":   {"local_search_rate": [0.1, 0.2, 0.5, 1.0],
                       "max_local_search_steps": [5, 20, 100]},
}


def build_experiment(experiment="baseline", algorithms=ALGORITHMS, modes=MODES,
                     overrides=None, extra_sweeps=None, runs=5, base_seed=1000,
                     sizes=None, compute_optimum=True):
   
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment!r}. Choose from {list(EXPERIMENTS)}")
    configs = baseline_configs(algorithms, modes, **(overrides or {}))
    configs = sweep_many(configs, {**EXPERIMENTS[experiment], **(extra_sweeps or {})})
    problem = ProblemSettings(sizes=list(sizes)) if sizes else ProblemSettings()
    return ExperimentSetup(name=experiment, configs=configs, problem=problem, runs=runs,
                           base_seed=base_seed, compute_optimum=compute_optimum)


def load_setup_from_file(path):
   
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not data.get("configs"):
        raise ValueError("The config file must contain a non-empty 'configs' list")

    configs = []
    for i, c in enumerate(data["configs"]):
        c = dict(c)
        c.setdefault("name", f"{c.get('algorithm', 'GA')}_{c.get('mode', '0-1')}_{i + 1}")
        configs.append(AlgorithmConfig(**c))

    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ValueError( "Config names must be unique")
    
    problem_data = data.get("problem", {})
    defaults = ProblemSettings()
    problem = ProblemSettings(
        sizes=problem_data.get( "sizes",defaults.sizes),
        weight_range=tuple(problem_data.get("weight_range",defaults.weight_range)),
        value_range=tuple(problem_data.get("value_range",defaults.value_range)),
        capacity_ratio=problem_data.get("capacity_ratio",defaults.capacity_ratio),
        fixed_items=problem_data.get("fixed_items"),
        capacity=problem_data.get("capacity"))
    
    return ExperimentSetup(
        name=data.get("name", "custom"), configs=configs, problem=problem,
        runs=data.get("runs", 5), base_seed=data.get("base_seed", 1000),
        compute_optimum=data.get("compute_optimum", True),
    )


OPERATOR_EXPERIMENTS = ( 
    "selection","crossover"  ,  "mutation","crossover_rate","mutation_method","mutation_method_unbounded"
)
OPERATOR_SIZES = [20, 50]
OPERATOR_RUNS = 10
OPERATOR_BASE_SEED = 1000
