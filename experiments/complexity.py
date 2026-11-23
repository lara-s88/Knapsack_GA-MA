
COMPLEXITY_TABLE = {

    "Fitness Evaluation": {
        "Bounded": "O(N)",
        "Unbounded": "O(N)"
    },

    "Population Evaluation": {
        "Bounded": "O(P * N)",
        "Unbounded": "O(P * N)"
    },

    "Tournament Selection": {
        "Bounded": "O(K)",
        "Unbounded": "O(K)"
    },

    "Roulette Selection": {
        "Bounded": "O(P)",
        "Unbounded": "O(P)"
    },

    "Single Point Crossover": {
        "Bounded": "O(N)",
        "Unbounded": "O(N)"
    },

    "Two Point Crossover": {
        "Bounded": "O(N)",
        "Unbounded": "O(N)"
    },

    "Mutation": {
        "Bounded": "O(N)",
        "Unbounded": "O(N)"
    },

    "Repair": {
        "Bounded": "O(N log N)",
        "Unbounded": "O(N log N)"
    },

    "Genetic Algorithm - Tournament": {
        "Bounded": "O(G * (P*N log N + P*K))",
        "Unbounded": "O(G * (P*N log N + P*K))"
    },

    "Genetic Algorithm - Roulette": {
        "Bounded": "O(G * (P*N log N + P^2))",
        "Unbounded": "O(G * (P*N log N + P^2))"
    },

    "Bounded Local Search - One Step": {
        "Bounded": "O(N^3)",
        "Unbounded": "Not Applicable"
    },

    "Unbounded Local Search - One Step": {
        "Bounded": "Not Applicable",
        "Unbounded": "O(N^2)"
    },

    "Memetic Local Search Overhead": {
        "Bounded": "O(G * q * P * S * N^3)",
        "Unbounded": "O(G * q * P * S * N^2)"
    }
}


def display_complexity():

    print("\n========== COMPLEXITY ANALYSIS ==========\n")

    for operation, complexity in COMPLEXITY_TABLE.items():

        print(operation)

        print("Bounded:", complexity["Bounded"])

        print("Unbounded:", complexity["Unbounded"])

        print("----------------------------------------")


def get_complexity_table():

    return COMPLEXITY_TABLE


if __name__ == "__main__":

    display_complexity()
