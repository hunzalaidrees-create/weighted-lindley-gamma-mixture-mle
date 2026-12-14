"""
Monte Carlo Simulation & Maximum Likelihood Estimation (MLE)
for the Weighted Lindley Distribution via Two-Component Gamma Mixture
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
import matplotlib.pyplot as plt

def sample_weighted_lindley(n: int, theta: float, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """
    Generate exact random samples from Weighted Lindley(theta, alpha)
    using its two-component Gamma mixture representation:
        p = theta / (theta + alpha)
        Component 1: Gamma(shape=alpha, scale=1/theta)
        Component 2: Gamma(shape=alpha + 1, scale=1/theta)
    """
    p = theta / (theta + alpha)
    component = rng.uniform(0, 1, size=n) < p
    shapes = np.where(component, alpha, alpha + 1.0)
    return rng.gamma(shape=shapes, scale=1.0 / theta)

def neg_log_likelihood(params: np.ndarray, data: np.ndarray) -> float:
    """Negative log-likelihood function for Weighted Lindley(theta, alpha)."""
    theta, alpha = params
    if theta <= 1e-6 or alpha <= 1e-6:
        return np.inf

    n = len(data)
    log_norm = (alpha + 1.0) * np.log(theta) - np.log(theta + alpha) - gammaln(alpha)
    ll = (
        n * log_norm
        + (alpha - 1.0) * np.sum(np.log(data))
        + np.sum(np.log(1.0 + data))
        - theta * np.sum(data)
    )
    return -ll

def fit_mle(data: np.ndarray) -> tuple[float, float]:
    """Estimate (theta, alpha) via constrained Maximum Likelihood Estimation."""
    init_theta = 1.0 / np.mean(data)
    init_alpha = 1.0
    res = minimize(
        neg_log_likelihood,
        x0=np.array([init_theta, init_alpha]),
        args=(data,),
        method="L-BFGS-B",
        bounds=[(1e-5, None), (1e-5, None)],
    )
    return float(res.x[0]), float(res.x[1])

def run_monte_carlo(
    true_theta: float = 1.5,
    true_alpha: float = 2.0,
    sample_sizes: tuple[int, ...] = (30, 50, 100, 300),
    n_reps: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Run Monte Carlo simulation to evaluate Bias and MSE of MLEs."""
    rng = np.random.default_rng(seed)
    records = []

    for n in sample_sizes:
        theta_hats = np.empty(n_reps)
        alpha_hats = np.empty(n_reps)

        for i in range(n_reps):
            sample = sample_weighted_lindley(n, true_theta, true_alpha, rng)
            theta_hats[i], alpha_hats[i] = fit_mle(sample)

        records.append(
            {
                "Sample Size (n)": n,
                "Mean(theta_hat)": np.mean(theta_hats),
                "Bias(theta)": np.mean(theta_hats) - true_theta,
                "MSE(theta)": np.mean((theta_hats - true_theta) ** 2),
                "Mean(alpha_hat)": np.mean(alpha_hats),
                "Bias(alpha)": np.mean(alpha_hats) - true_alpha,
                "MSE(alpha)": np.mean((alpha_hats - true_alpha) ** 2),
            }
        )

    return pd.DataFrame(records)

if __name__ == "__main__":
    results_df = run_monte_carlo(true_theta=1.5, true_alpha=2.0, n_reps=1000)
    print("\n=== Monte Carlo MLE Simulation Results (True theta=1.5, True alpha=2.0) ===")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plt.figure(figsize=(8, 4.5))
    plt.plot(results_df["Sample Size (n)"], results_df["MSE(theta)"], marker="o", label="MSE(theta_hat)")
    plt.plot(results_df["Sample Size (n)"], results_df["MSE(alpha)"], marker="s", label="MSE(alpha_hat)")
    plt.title("MLE Mean Squared Error Convergence (Weighted Lindley Gamma Mixture)")
    plt.xlabel("Sample Size (n)")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("mle_convergence.png", dpi=150)
    print("\nSaved plot to mle_convergence.png")
