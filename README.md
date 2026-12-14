# Estimation of Weighted Lindley Distribution as a Gamma Mixture Model (MLE)

## Overview
The **Weighted Lindley (WL)** distribution is a flexible two-parameter lifetime distribution widely used in reliability engineering, survival analysis, and risk modeling for skewed time-to-event data. 

Because its probability density function (PDF) contains a complex normalizing constant, direct parameter estimation can be numerically sensitive. By formulating the Weighted Lindley distribution as a **two-component Gamma mixture model**, this project implements **Maximum Likelihood Estimation (MLE)** and evaluates finite-sample estimator performance via **Monte Carlo simulations**.

## Mathematical Formulation
A random variable $X \sim \text{WL}(\theta, \alpha)$ with scale parameter $\theta > 0$ and shape parameter $\alpha > 0$ can be expressed as a two-component Gamma mixture:

$$f(x; \theta, \alpha) = p \cdot g_1(x; \alpha, \theta) + (1 - p) \cdot g_2(x; \alpha + 1, \theta)$$

where the mixing proportion is:

$$p = \frac{\theta}{\theta + \alpha}$$

and $g_k(x; \text{shape}, \text{rate})$ denotes the Gamma density. This mixture representation allows straightforward exact random variate generation and clean log-likelihood optimization.

## Project Structure
* `simulation_mle.py`: Python script for exact Gamma-mixture random sampling, numerical Maximum Likelihood Estimation (L-BFGS-B), and Monte Carlo bias/MSE evaluation across sample sizes ($n = 30, 50, 100, 300$).

## Key Findings
* **Consistency:** Both bias and Mean Squared Error (MSE) of $\hat{\theta}_{\text{MLE}}$ and $\hat{\alpha}_{\text{MLE}}$ decrease monotonically as sample size $n$ increases.
* **Stability:** Leveraging the Gamma mixture structure enables reliable random sampling and stable log-likelihood maximization without numerical overflow.

## Requirements
* Python 3.8+
* `numpy`, `scipy`, `pandas`, `matplotlib`

## How to Run
```bash
pip install numpy scipy pandas matplotlib
python simulation_mle.py
```
