"""Discrete-time fictitious play: report experiments and figures.
Action indices in Python start at zero; report indices start at one.
Run with Python, NumPy, pandas and Matplotlib installed.
The full experiment suite includes several million rounds.
"""


import os
import sys
from fractions import Fraction
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt


def best_response(payoffs, rule="smallest",
                  previous=None, rng=None, atol=0.0):

    # Find the maximum payoff
    maximum = np.max(payoffs)

    # Identify all maximising actions
    if atol == 0:
        candidates = np.flatnonzero(payoffs == maximum)
    else:
        candidates = np.flatnonzero(
            np.isclose(payoffs, maximum,
                       atol=atol, rtol=0)
        )

    # Apply the tie-breaking rule
    if rule == "smallest":
        return candidates[0]

    elif rule == "largest":
        return candidates[-1]

    elif rule == "random":
        return rng.choice(candidates)

    elif rule == "persistent":
        if previous in candidates:
            return previous
        return candidates[0]

    else:
        raise ValueError("Unknown tie-breaking rule")


def fictitious_play(A, B, T, i0=0, j0=0,
                   rule="smallest", seed=42, atol=0.0,
                   prior_A=None, prior_B=None):

    A = np.asarray(A)
    B = np.asarray(B)

    m, n = A.shape

    if B.shape != A.shape:
        raise ValueError("A and B must have the same shape")

    if T < 1:
        raise ValueError("T must be positive")

    rng = np.random.default_rng(seed)

    # Observed action counts
    counts_A = np.zeros(m, dtype=np.int64)
    counts_B = np.zeros(n, dtype=np.int64)

    # Store empirical strategies
    p_history = np.zeros((T, m))
    q_history = np.zeros((T, n))

    # Store observed actions
    actions_A = np.zeros(T, dtype=int)
    actions_B = np.zeros(T, dtype=int)

    # Initialise the process
    if prior_A is None and prior_B is None:

        prior_A = np.zeros(m, dtype=np.int64)
        prior_B = np.zeros(n, dtype=np.int64)

        # Explicit first action pair
        counts_A[i0] = 1
        counts_B[j0] = 1

        actions_A[0] = i0
        actions_B[0] = j0

        p_history[0] = counts_A
        q_history[0] = counts_B

        start = 1

    else:

        if prior_A is None or prior_B is None:
            raise ValueError("Specify both prior vectors")

        prior_A = np.asarray(prior_A)
        prior_B = np.asarray(prior_B)

        if prior_A.shape != (m,) or prior_B.shape != (n,):
            raise ValueError("Incorrect prior dimensions")

        if (not np.all(np.isfinite(prior_A))
                or not np.all(np.isfinite(prior_B))
                or np.any(prior_A < 0)
                or np.any(prior_B < 0)
                or prior_A.sum() <= 0
                or prior_B.sum() <= 0):

            raise ValueError("Invalid prior counts")

        # The first observed actions respond to the priors
        start = 0

    for t in range(start, T):

        # Cumulative payoffs including prior beliefs
        payoffs_A = A @ (counts_B + prior_B)
        payoffs_B = B.T @ (counts_A + prior_A)

        previous_A = actions_A[t-1] if t > 0 else None
        previous_B = actions_B[t-1] if t > 0 else None

        # Simultaneous best responses
        i = best_response(
            payoffs_A, rule,
            previous=previous_A,
            rng=rng, atol=atol
        )

        j = best_response(
            payoffs_B, rule,
            previous=previous_B,
            rng=rng, atol=atol
        )

        # Update observed counts only
        counts_A[i] += 1
        counts_B[j] += 1

        # Record actual actions
        actions_A[t] = i
        actions_B[t] = j

        # Record observed empirical frequencies
        p_history[t] = counts_A / (t + 1)
        q_history[t] = counts_B / (t + 1)

    return p_history, q_history, actions_A, actions_B


def analyse_play(A, B, p, q, actions_A, actions_B):

    A = np.asarray(A)
    B = np.asarray(B)

    T = len(actions_A)
    m, n = A.shape

    rounds = np.arange(1, T + 1)

    # Joint action counts and distributions
    joint_counts = np.zeros((m, n), dtype=np.int64)
    J_history = np.zeros((T, m, n))

    for t in range(T):

        i = actions_A[t]
        j = actions_B[t]

        joint_counts[i, j] += 1
        J_history[t] = joint_counts / (t + 1)

    # Actual payoffs in each round
    realised_A = A[actions_A, actions_B]
    realised_B = B[actions_A, actions_B]

    # Cumulative average payoffs
    average_A = np.cumsum(realised_A) / rounds
    average_B = np.cumsum(realised_B) / rounds

    # Expected payoffs under independent play
    independent_A = np.einsum("ti,ij,tj->t", p, A, q)
    independent_B = np.einsum("ti,ij,tj->t", p, B, q)

    return {
        "J": J_history,
        "realised_A": realised_A,
        "realised_B": realised_B,
        "average_A": average_A,
        "average_B": average_B,
        "independent_A": independent_A,
        "independent_B": independent_B
    }


def equilibrium_error(A, B, p, q):

    A = np.asarray(A)
    B = np.asarray(B)

    # Pure-action expected payoffs
    payoffs_A = q @ A.T
    payoffs_B = p @ B

    # Expected payoffs under independent play
    expected_A = np.einsum("ti,ij,tj->t", p, A, q)
    expected_B = np.einsum("ti,ij,tj->t", p, B, q)

    # Maximum gains from unilateral deviations
    regret_A = np.max(payoffs_A, axis=1) - expected_A
    regret_B = np.max(payoffs_B, axis=1) - expected_B

    # Remove tiny negative floating-point errors
    regret_A = np.maximum(regret_A, 0)
    regret_B = np.maximum(regret_B, 0)

    # Total equilibrium approximation error
    gap = regret_A + regret_B

    return gap, regret_A, regret_B


def upper_envelope(gap):

    return np.maximum.accumulate(gap[::-1])[::-1]


def estimate_rate(gap, t_min=100, t_max=None,
                  n_samples=200):

    T = len(gap)
    envelope = upper_envelope(gap)

    if t_max is None:
        t_max = T // 2

    # Logarithmically spaced observations
    indices = np.unique(
        np.geomspace(t_min, t_max, n_samples)
        .astype(int)
    )

    values = envelope[indices - 1]

    # Exclude zero values
    mask = values > 0

    x = np.log(indices[mask])
    y = np.log(values[mask])

    # Linear regression
    slope, intercept = np.polyfit(x, y, 1)

    gamma = -slope
    C = np.exp(intercept)

    # Coefficient of determination
    predicted = slope * x + intercept

    R_squared = 1 - (
        np.sum((y - predicted)**2)
        / np.sum((y - np.mean(y))**2)
    )

    return gamma, C, R_squared


def reference_fp(A, B, T, i0=0, j0=0):

    m, n = A.shape

    actions_A = [i0]
    actions_B = [j0]

    for t in range(1, T):

        p = [
            Fraction(actions_A.count(i), t)
            for i in range(m)
        ]

        q = [
            Fraction(actions_B.count(j), t)
            for j in range(n)
        ]

        values_A = [
            sum(int(A[i, j]) * q[j] for j in range(n))
            for i in range(m)
        ]

        values_B = [
            sum(int(B[i, j]) * p[i] for i in range(m))
            for j in range(n)
        ]

        i = values_A.index(max(values_A))
        j = values_B.index(max(values_B))

        actions_A.append(i)
        actions_B.append(j)

    return np.array(actions_A), np.array(actions_B)


def simplex_coordinates(probabilities):

    probabilities = np.asarray(probabilities)

    x = probabilities[..., 1] + 0.5 * probabilities[..., 2]

    y = (np.sqrt(3) / 2) * probabilities[..., 2]

    return x, y


def draw_simplex(ax):

    vertices = np.array([
        [0, 0],
        [1, 0],
        [0.5, np.sqrt(3) / 2],
        [0, 0]
    ])

    ax.plot(
        vertices[:, 0], vertices[:, 1],
        color="black", linewidth=1
    )

    ax.text(-0.04, -0.04, r"$e_1$", ha="center")
    ax.text(1.04, -0.04, r"$e_2$", ha="center")
    ax.text(0.5, np.sqrt(3)/2 + 0.04,
            r"$e_3$", ha="center")

    ax.scatter(
        0.5, np.sqrt(3)/6,
        color="black", marker="x",
        s=50, label="Nash equilibrium",
        zorder=5
    )

    ax.set_aspect("equal")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, 0.96)
    ax.axis("off")


phi = (np.sqrt(5) - 1) / 2

def shapley_matrices(beta):

    A = np.array([
        [1,    0,    beta],
        [beta, 1,    0   ],
        [0,    beta, 1   ]
    ])

    B = np.array([
        [-beta, 1,     0    ],
        [0,     -beta, 1    ],
        [1,     0,     -beta]
    ])

    return A, B


def validate():
    rules = ["smallest", "largest", "random", "persistent"]

    A = np.array([
        [1, -1],
        [-1, 1]
    ])

    B = -A

    p, q, actions_A, actions_B = fictitious_play(
        A, B, T=4
    )

    print("Player A actions:", actions_A + 1)
    print("Player B actions:", actions_B + 1)

    print("\nPlayer A frequencies:")
    print(p)

    print("\nPlayer B frequencies:")
    print(q)

    payoffs = np.array([5, 5, 2])

    rng = np.random.default_rng(42)

    print("Smallest:",
          best_response(payoffs, "smallest") + 1)

    print("Largest:",
          best_response(payoffs, "largest") + 1)

    print("Random:",
          best_response(payoffs, "random", rng=rng) + 1)

    print("Persistent (previous action 2):",
          best_response(payoffs, "persistent", previous=1) + 1)

    print("Persistent (previous action 3):",
          best_response(payoffs, "persistent", previous=2) + 1)

    rules = ["smallest", "largest", "random", "persistent"]

    for rule in rules:

        p, q, actions_A, actions_B = fictitious_play(
            A, B, T=10, rule=rule
        )

        print(rule)
        print("A:", actions_A + 1)
        print("B:", actions_B + 1)
        print()

    p, q, actions_A, actions_B = fictitious_play(
        A, B, T=4, rule="smallest"
    )

    results = analyse_play(
        A, B, p, q, actions_A, actions_B
    )

    print("Joint empirical distribution:")
    print(results["J"][-1])

    print("\nActual average payoff:")
    print(results["average_A"][-1])

    print("\nIndependent expected payoff:")
    print(results["independent_A"][-1])

    p, q, actions_A, actions_B = fictitious_play(
        A, B, T=4
    )

    gap, regret_A, regret_B = equilibrium_error(
        A, B, p, q
    )

    print("Player A deviation gain:", regret_A[-1])
    print("Player B deviation gain:", regret_B[-1])
    print("Total gap:", gap[-1])

    p, q, actions_A, actions_B = fictitious_play(
        A, B, T=4,
        prior_A=[7, 3],
        prior_B=[2, 8]
    )

    print("Player A:", actions_A + 1)
    print("Player B:", actions_B + 1)

    print("\nObserved frequencies of A:")
    print(p)

    print("\nObserved frequencies of B:")
    print(q)

    A_mp = np.array([[1, -1], [-1, 1]])
    B_mp = -A_mp

    T = 1000

    p, q, a, b = fictitious_play(A_mp, B_mp, T)

    results = analyse_play(A_mp, B_mp, p, q, a, b)
    gap, r_A, r_B = equilibrium_error(A_mp, B_mp, p, q)

    J = results["J"]
    rounds = np.arange(1, T + 1)

    # Check that the empirical strategies are probabilities
    assert np.allclose(p.sum(axis=1), 1)
    assert np.allclose(q.sum(axis=1), 1)

    # Check the joint distribution and its marginals
    assert np.allclose(J.sum(axis=(1, 2)), 1)
    assert np.allclose(J.sum(axis=2), p)
    assert np.allclose(J.sum(axis=1), q)

    # Check realised average payoffs using J
    assert np.allclose(
        np.sum(J * A_mp, axis=(1, 2)),
        results["average_A"]
    )

    assert np.allclose(
        np.sum(J * B_mp, axis=(1, 2)),
        results["average_B"]
    )

    # Check the cumulative form of the duality gap
    R = np.cumsum(A_mp[:, b].T, axis=0)
    C = np.cumsum(A_mp[a, :], axis=0)

    gap_cumulative = (
        R.max(axis=1) - C.min(axis=1)
    ) / rounds

    assert np.allclose(gap, gap_cumulative)

    # Check the zero-sum property
    assert np.allclose(
        results["average_A"] + results["average_B"], 0
    )

    print("All mathematical consistency checks passed.")

    T_test = 100

    for i0 in range(2):
        for j0 in range(2):

            _, _, a, b = fictitious_play(
                A_mp, B_mp, T_test,
                i0=i0, j0=j0
            )

            a_ref, b_ref = reference_fp(
                A_mp, B_mp, T_test,
                i0=i0, j0=j0
            )

            assert np.array_equal(a, a_ref)
            assert np.array_equal(b, b_ref)

    print("Exact arithmetic cross-check passed.")

    print("Python:", sys.version.split()[0])
    print("NumPy:", np.__version__)
    print("Matplotlib:", matplotlib.__version__)


def matching_pennies():
    A_mp = np.array([[1, -1], [-1, 1]])
    B_mp = -A_mp

    T = 100000

    rules = ["smallest", "largest", "random", "persistent"]

    rate_records = []

    for rule in rules:

        seeds = range(10) if rule == "random" else [42]

        for i0 in range(2):
            for j0 in range(2):
                for seed in seeds:

                    p, q, _, _ = fictitious_play(
                        A_mp, B_mp, T,
                        i0=i0,
                        j0=j0,
                        rule=rule,
                        seed=seed,
                        atol=0
                    )

                    gap, _, _ = equilibrium_error(
                        A_mp, B_mp, p, q
                    )

                    gamma, C, R_squared = estimate_rate(
                        gap,
                        t_min=100,
                        t_max=T // 2,
                        n_samples=200
                    )

                    rate_records.append({
                        "Rule": rule,
                        "Initial A": i0 + 1,
                        "Initial B": j0 + 1,
                        "Seed": seed,
                        "Gamma": gamma,
                        "C": C,
                        "R_squared": R_squared,
                        "Final gap": gap[-1]
                    })

    rate_df = pd.DataFrame(rate_records)

    rate_summary = rate_df.groupby("Rule").agg(
        Runs=("Gamma", "count"),
        Mean_gamma=("Gamma", "mean"),
        Min_gamma=("Gamma", "min"),
        Max_gamma=("Gamma", "max"),
        Std_gamma=("Gamma", "std"),
        Mean_C=("C", "mean"),
        Mean_R_squared=("R_squared", "mean")
    )

    print(rate_summary.round(4))

    T = 1000000

    long_records = []

    for rule in rules:

        p, q, _, _ = fictitious_play(
            A_mp, B_mp, T,
            rule=rule,
            seed=42
        )

        gap, _, _ = equilibrium_error(A_mp, B_mp, p, q)

        for t_min in [100, 1000, 10000]:

            gamma, C, R_squared = estimate_rate(
                gap,
                t_min=t_min,
                t_max=T // 2,
                n_samples=200
            )

            long_records.append({
                "Rule": rule,
                "Fit start": t_min,
                "Gamma": gamma,
                "C": C,
                "R_squared": R_squared
            })

    long_df = pd.DataFrame(long_records)

    print(
        long_df.pivot(
            index="Rule",
            columns="Fit start",
            values="Gamma"
        ).round(4)
    )

    T = 10000

    p, q, a, b = fictitious_play(
        A_mp, B_mp, T,
        rule="smallest"
    )

    results = analyse_play(A_mp, B_mp, p, q, a, b)

    J = results["J"]
    rounds = np.arange(1, T + 1)

    print("Final joint distribution:")
    print(J[-1])
    print("Final realised average payoff:", results["average_A"][-1])

    os.makedirs("figures", exist_ok=True)

    T = 1000
    rounds = np.arange(1, T + 1)

    p, q, a, b = fictitious_play(
        A_mp, B_mp, T, rule="smallest"
    )

    results = analyse_play(A_mp, B_mp, p, q, a, b)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))

    # (a) Empirical frequencies
    axes[0].plot(rounds, p[:, 0], label="Player A")
    axes[0].plot(rounds, q[:, 0], label="Player B")
    axes[0].axhline(0.5, color="black", linestyle="--",
                    label="Nash equilibrium")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Frequency of action 1")
    axes[0].set_title("(a) Empirical frequencies")
    axes[0].legend(fontsize=9)

    # (b) Payoff convergence
    axes[1].plot(rounds, results["average_A"],
                 label="Realised average")
    axes[1].plot(rounds, results["independent_A"],
                 label="Independent expected")
    axes[1].axhline(0, color="black", linestyle="--",
                    label="Nash equilibrium")
    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("Player A's payoff")
    axes[1].set_title("(b) Payoff convergence")
    axes[1].legend(fontsize=9)

    fig.tight_layout()

    fig.savefig(
        "figures/mp_frequencies_payoffs.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    T = 100000
    rounds = np.arange(1, T + 1)

    fig, ax = plt.subplots(figsize=(7, 3.8))

    for rule in rules:

        p, q, _, _ = fictitious_play(
            A_mp, B_mp, T,
            rule=rule,
            seed=42
        )

        gap, _, _ = equilibrium_error(A_mp, B_mp, p, q)

        envelope = upper_envelope(gap)
        mask = envelope > 0

        ax.loglog(
            rounds[mask],
            envelope[mask],
            label=rule.capitalize(),
            linewidth=1.2
        )

    ax.loglog(
        rounds, 2 * rounds**(-0.5),
        color="black", linestyle="--",
        label=r"Reference rate $2t^{-1/2}$"
    )

    ax.set_xlabel("Round")
    ax.set_ylabel("Duality gap envelope")
    ax.legend(fontsize=9)

    fig.tight_layout()

    fig.savefig(
        "figures/mp_convergence_rates.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    T = 10000
    rounds = np.arange(1, T + 1)

    fig, ax = plt.subplots(figsize=(7, 3.5))

    for w in [10, 100, 1000]:

        p, q, _, _ = fictitious_play(
            A_mp, B_mp, T,
            prior_A=[7*w//10, 3*w//10],
            prior_B=[2*w//10, 8*w//10]
        )

        gap, _, _ = equilibrium_error(A_mp, B_mp, p, q)

        ax.plot(
            rounds, gap,
            label=rf"$w={w}$",
            linewidth=1.2
        )

    ax.set_xscale("log")
    ax.set_xlabel("Round")
    ax.set_ylabel("Duality gap")
    ax.legend(title="Prior weight", fontsize=9)

    fig.tight_layout()

    fig.savefig(
        "figures/mp_prior_weights.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    T = 100000
    rounds = np.arange(1, T + 1)

    scaled_records = []
    persistent_gaps = []

    for rule in rules:

        for i0 in range(2):
            for j0 in range(2):

                p, q, a, b = fictitious_play(
                    A_mp, B_mp, T,
                    i0=i0,
                    j0=j0,
                    rule=rule,
                    seed=42
                )

                gap, _, _ = equilibrium_error(
                    A_mp, B_mp, p, q
                )

                scaled_gap = np.sqrt(rounds) * gap

                scaled_records.append({
                    "Rule": rule,
                    "Initial A": i0 + 1,
                    "Initial B": j0 + 1,
                    "K": np.max(scaled_gap[99:])
                })

                if rule == "persistent":
                    persistent_gaps.append(gap)

    # Check persistent-rule symmetry
    for gap in persistent_gaps[1:]:
        assert np.allclose(gap, persistent_gaps[0])

    print("Persistent symmetry check passed.")

    # Summarise scaled gaps
    scaled_df = pd.DataFrame(scaled_records)

    print(
        scaled_df.groupby("Rule")["K"]
        .agg(["mean", "min", "max"])
        .round(4)
    )


def classical_shapley():
    rules = ["smallest", "largest", "random", "persistent"]

    A_sh = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
    ])

    B_sh = np.array([
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0]
    ])

    T = 100000

    p_sh, q_sh, a_sh, b_sh = fictitious_play(
        A_sh, B_sh, T,
        rule="smallest"
    )

    results_sh = analyse_play(
        A_sh, B_sh,
        p_sh, q_sh, a_sh, b_sh
    )

    gap_sh, r_A_sh, r_B_sh = equilibrium_error(
        A_sh, B_sh, p_sh, q_sh
    )

    print("Final empirical strategy of A:")
    print(p_sh[-1])

    print("\nFinal empirical strategy of B:")
    print(q_sh[-1])

    print("\nFinal equilibrium error:")
    print(gap_sh[-1])

    print("\nFinal realised average payoffs:")
    print("Player A:", results_sh["average_A"][-1])
    print("Player B:", results_sh["average_B"][-1])

    J_sh = results_sh["J"]

    print("Final joint empirical distribution:")
    print(np.round(J_sh[-1], 5))

    print("\nNash product distribution:")
    print(np.ones((3, 3)) / 9)

    # Total frequency of zero-payoff outcomes
    zero_mask = (A_sh + B_sh == 0)

    zero_frequency = J_sh[:, zero_mask].sum(axis=1)

    print("\nFinal frequency of zero-payoff outcomes:")
    print(zero_frequency[-1])

    print("\nCombined realised payoff:")
    print(
        results_sh["average_A"][-1]
        + results_sh["average_B"][-1]
    )

    start = 10000

    quantities = {
        "Equilibrium error": gap_sh,
        "Realised payoff A": results_sh["average_A"],
        "Realised payoff B": results_sh["average_B"],
        "Independent payoff A": results_sh["independent_A"],
        "Independent payoff B": results_sh["independent_B"],
        "Combined realised payoff": (
            results_sh["average_A"]
            + results_sh["average_B"]
        )
    }

    print(f"{'Quantity':<28} {'Min':>10} {'Max':>10}")

    for name, values in quantities.items():

        late = values[start:]

        print(
            f"{name:<28} "
            f"{late.min():>10.5f} "
            f"{late.max():>10.5f}"
        )

    shapley_records = []

    T_test = 10000

    for rule in rules:

        for i0 in range(3):
            for j0 in range(3):

                p, q, a, b = fictitious_play(
                    A_sh, B_sh, T_test,
                    i0=i0, j0=j0,
                    rule=rule,
                    seed=42
                )

                gap, _, _ = equilibrium_error(
                    A_sh, B_sh, p, q
                )

                rounds_test = np.arange(1, T_test + 1)

                payoff_A = np.cumsum(
                    A_sh[a, b]
                ) / rounds_test

                payoff_B = np.cumsum(
                    B_sh[a, b]
                ) / rounds_test

                late = slice(T_test // 2, None)

                shapley_records.append({
                    "Rule": rule,
                    "Initial A": i0 + 1,
                    "Initial B": j0 + 1,
                    "Min gap": gap[late].min(),
                    "Max gap": gap[late].max(),
                    "Min payoff A": payoff_A[late].min(),
                    "Min payoff B": payoff_B[late].min(),
                    "Both outperform Nash": np.all(
                        (payoff_A[late] > 1/3)
                        & (payoff_B[late] > 1/3)
                    )
                })

    shapley_df = pd.DataFrame(shapley_records)

    print(
        shapley_df.groupby("Rule").agg(
            Runs=("Rule", "count"),
            Min_gap=("Min gap", "min"),
            Max_gap=("Max gap", "max"),
            Min_payoff_A=("Min payoff A", "min"),
            Min_payoff_B=("Min payoff B", "min"),
            Successful_runs=("Both outperform Nash", "sum")
        ).round(4)
    )

    print(
        shapley_df.loc[
            shapley_df["Rule"] == "persistent"
        ].round(5).to_string(index=False)
    )

    T_exceptional = 100000

    p_exc, q_exc, a_exc, b_exc = fictitious_play(
        A_sh, B_sh, T_exceptional,
        i0=0, j0=2,
        rule="persistent"
    )

    results_exc = analyse_play(
        A_sh, B_sh,
        p_exc, q_exc, a_exc, b_exc
    )

    gap_exc, _, _ = equilibrium_error(
        A_sh, B_sh, p_exc, q_exc
    )

    print("Invariant relationship preserved:")
    print(np.all(b_exc == (a_exc - 1) % 3))

    print("\nFirst 30 action pairs:")
    print(np.column_stack((a_exc[:30] + 1,
                           b_exc[:30] + 1)))

    print("\nFinal empirical strategies:")
    print("A:", p_exc[-1])
    print("B:", q_exc[-1])

    print("\nFinal equilibrium error:")
    print(gap_exc[-1])

    print("\nFinal joint distribution:")
    print(results_exc["J"][-1])

    print("\nFinal realised average payoffs:")
    print(results_exc["average_A"][-1])
    print(results_exc["average_B"][-1])

    os.makedirs("figures", exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

    for ax, history, player in zip(
        axes, [p_sh, q_sh], ["A", "B"]
    ):

        draw_simplex(ax)
        x, y = simplex_coordinates(history)

        ax.plot(
            x[:1000], y[:1000],
            color="grey", alpha=0.6,
            linewidth=0.8,
            label="First 1,000 rounds"
        )

        ax.plot(
            x[10000:], y[10000:],
            color="tab:blue",
            linewidth=1.2,
            label="Rounds 10,001 onwards"
        )

        ax.set_title(f"Player {player}")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=3,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01)
    )

    fig.tight_layout(rect=[0, 0.09, 1, 1])

    fig.savefig(
        "figures/shapley_simplex.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    rounds_sh = np.arange(1, len(p_sh) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    # (a) Equilibrium approximation
    axes[0].plot(
        rounds_sh, gap_sh,
        color="tab:blue", linewidth=1.2
    )

    axes[0].axhline(
        0, color="black", linestyle="--",
        label="Nash equilibrium"
    )

    axes[0].set_xscale("log")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Total deviation gain")
    axes[0].set_title("(a) Equilibrium approximation")
    axes[0].legend(fontsize=8)

    # (b) Payoff performance
    axes[1].plot(
        rounds_sh, results_sh["average_A"],
        color="tab:blue",
        label="Realised A"
    )

    axes[1].plot(
        rounds_sh, results_sh["average_B"],
        color="tab:orange",
        label="Realised B"
    )

    axes[1].plot(
        rounds_sh, results_sh["independent_A"],
        color="tab:blue", linestyle=":",
        linewidth=1, label="Independent A"
    )

    axes[1].plot(
        rounds_sh, results_sh["independent_B"],
        color="tab:orange", linestyle=":",
        linewidth=1, label="Independent B"
    )

    axes[1].axhline(
        1/3, color="black", linestyle="--",
        label="Nash payoff"
    )

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("Payoff")
    axes[1].set_title("(b) Payoff performance")
    axes[1].legend(fontsize=8, ncol=2)

    fig.tight_layout()

    fig.savefig(
        "figures/shapley_payoffs_gap.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    rounds_exc = np.arange(1, len(p_exc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

    # (a) Exceptional simplex trajectory
    draw_simplex(axes[0])

    x, y = simplex_coordinates(p_exc)

    axes[0].plot(
        x, y, color="tab:blue",
        linewidth=0.9
    )

    axes[0].set_title("(a) Player A's trajectory")
    axes[0].legend(fontsize=8, loc="upper right")

    # (b) Convergence of equilibrium error
    envelope_exc = upper_envelope(gap_exc)
    mask = envelope_exc > 0

    axes[1].loglog(
        rounds_exc[mask],
        envelope_exc[mask],
        color="tab:blue",
        linewidth=1.2,
        label="Deviation gain envelope"
    )

    axes[1].loglog(
        rounds_exc,
        2.0 / rounds_exc,
        color="black", linestyle="--",
        label=r"Reference rate $2t^{-1}$"
    )

    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("Total deviation gain")
    axes[1].set_title("(b) Equilibrium convergence")
    axes[1].legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        "figures/shapley_exceptional.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


def generalised_shapley():
    T_gen = 100000

    parameters = {
        "Golden mean": phi,
        "Beta = 0.9": 0.9
    }

    generalised_results = {}

    for name, beta in parameters.items():

        A_beta, B_beta = shapley_matrices(beta)

        # Integer arithmetic for beta = 0.9
        if beta == 0.9:

            A_sim = np.rint(10 * A_beta).astype(np.int64)
            B_sim = np.rint(10 * B_beta).astype(np.int64)

        else:

            A_sim = A_beta
            B_sim = B_beta

        p, q, a, b = fictitious_play(
            A_sim, B_sim, T_gen,
            rule="smallest",
            atol=0
        )

        # Evaluate payoffs in their original units
        results = analyse_play(
            A_beta, B_beta, p, q, a, b
        )

        gap, _, _ = equilibrium_error(
            A_beta, B_beta, p, q
        )

        generalised_results[name] = {
            "beta": beta,
            "A": A_beta,
            "B": B_beta,
            "p": p,
            "q": q,
            "a": a,
            "b": b,
            "gap": gap,
            "results": results
        }

        print(f"\n{name}")
        print("-" * 35)

        print("Final strategy A:", p[-1])
        print("Final strategy B:", q[-1])

        print("Final equilibrium error:", gap[-1])

        print("Realised payoff A:",
              results["average_A"][-1])

        print("Realised payoff B:",
              results["average_B"][-1])

        print("Nash payoff A:", (1 + beta) / 3)
        print("Nash payoff B:", (1 - beta) / 3)

    for name, data in generalised_results.items():

        beta = data["beta"]
        results = data["results"]

        late = slice(10000, None)

        improvement_A = (
            results["average_A"] - (1 + beta) / 3
        )

        improvement_B = (
            results["average_B"] - (1 - beta) / 3
        )

        print(f"\n{name}")
        print("-" * 40)

        quantities = {
            "Equilibrium error": data["gap"],
            "Payoff improvement A": improvement_A,
            "Payoff improvement B": improvement_B
        }

        for label, values in quantities.items():

            print(
                f"{label:<24}"
                f"{values[late].min():>10.5f}"
                f"{values[late].max():>10.5f}"
            )

        both_better = (
            (improvement_A[late] > 0)
            & (improvement_B[late] > 0)
        )

        print(
            "Proportion of late rounds with "
            "both outperforming Nash:",
            both_better.mean()
        )

        print("\nFinal joint distribution:")
        print(np.round(results["J"][-1], 5))

    A_phi, B_phi = shapley_matrices(phi)

    precision_records = []

    for tol in [0.0, 1e-10, 1e-6]:

        p, q, a, b = fictitious_play(
            A_phi, B_phi, T_gen,
            rule="smallest",
            atol=tol
        )

        gap, _, _ = equilibrium_error(
            A_phi, B_phi, p, q
        )

        reference = generalised_results["Golden mean"]

        precision_records.append({
            "Tolerance": tol,
            "Final gap": gap[-1],
            "Mean late gap": gap[10000:].mean(),
            "Max late gap": gap[10000:].max(),
            "Identical actions": (
                np.array_equal(a, reference["a"])
                and np.array_equal(b, reference["b"])
            )
        })

    precision_df = pd.DataFrame(precision_records)

    print(precision_df.to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6))

    for row, (name, data) in enumerate(
        generalised_results.items()
    ):

        for col, (history, player) in enumerate(
            zip([data["p"], data["q"]], ["A", "B"])
        ):

            ax = axes[row, col]
            draw_simplex(ax)

            x, y = simplex_coordinates(history)

            ax.plot(
                x[:1000], y[:1000],
                color="grey", alpha=0.6,
                linewidth=0.8,
                label="First 1,000 rounds"
            )

            ax.plot(
                x[10000:], y[10000:],
                color="tab:blue",
                linewidth=0.9,
                label="Rounds 10,001 onwards"
            )

            parameter = (
                r"$\beta=\phi$" if row == 0
                else r"$\beta=0.9$"
            )

            ax.set_title(f"{parameter}: Player {player}")

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=3, fontsize=9,
        frameon=False
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    fig.savefig(
        "figures/generalised_shapley_simplex.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    rounds_gen = np.arange(1, T_gen + 1)

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5))

    for row, (name, data) in enumerate(
        generalised_results.items()
    ):

        beta = data["beta"]
        results = data["results"]

        parameter = (
            r"$\beta=\phi$" if row == 0
            else r"$\beta=0.9$"
        )

        # Equilibrium error
        axes[row, 0].plot(
            rounds_gen, data["gap"],
            color="tab:blue", linewidth=1.1
        )

        axes[row, 0].set_xscale("log")
        axes[row, 0].set_ylabel("Deviation gain")
        axes[row, 0].set_title(
            f"{parameter}: Equilibrium error"
        )

        # Payoff improvement
        improvement_A = (
            results["average_A"] - (1 + beta) / 3
        )

        improvement_B = (
            results["average_B"] - (1 - beta) / 3
        )

        axes[row, 1].plot(
            rounds_gen, improvement_A,
            linewidth=1.1, label="Player A"
        )

        axes[row, 1].plot(
            rounds_gen, improvement_B,
            linewidth=1.1, label="Player B"
        )

        axes[row, 1].axhline(
            0, color="black", linestyle="--",
            label="Nash payoff"
        )

        axes[row, 1].set_xscale("log")
        axes[row, 1].set_ylabel("Payoff improvement")
        axes[row, 1].set_title(
            f"{parameter}: Payoff performance"
        )

        axes[row, 1].legend(fontsize=8)

    for ax in axes[-1]:
        ax.set_xlabel("Round")

    fig.tight_layout()

    fig.savefig(
        "figures/generalised_shapley_payoffs.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    validate()
    matching_pennies()
    classical_shapley()
    generalised_shapley()
