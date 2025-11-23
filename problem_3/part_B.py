import random

def generate_k_sat(k, m, n):
    formula = []

    print(f"\nGenerated {k}-SAT formula with {m} clauses and {n} variables:\n")

    for i in range(1, m + 1):
        # Choose k distinct variables from 1..n
        variables = random.sample(range(1, n + 1), k)

        # Add random negations
        clause = []
        for v in variables:
            literal = v if random.random() > 0.5 else -v
            clause.append(literal)

        formula.append(clause)

        # Human-readable printed clause
        readable = " ∨ ".join([f"{x}" if x > 0 else f"¬{abs(x)}" for x in clause])
        print(f"Clause {i}:  ( {readable} )")

    return formula

generate_k_sat(5,10,8)