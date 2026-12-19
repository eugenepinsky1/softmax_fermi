# Softmax as a Multi-Species Fermi Gas — code

Reproduces every number, table and figure of the paper.

- `csthermo.py` — solvers: smoothed Crammer–Singer and Weston–Watkins SVMs (damped Newton, T > 0),
  exact T = 0 solutions (Clarabel interior point + active-set refinement), and points of the
  optimal dual face (maximum entropy, analytic center, vertices).
- `experiments.py` — all experiments (Iris petal plane, Iris four features, handwritten digits); writes `results.json`.
- `figures.py` — Figures 1–4 from `results.json`, written to `figures/`.
- `counting.py` — counting statistics of Section 8 (species covariance, conditions of Theorem 3, Curie-law limit); writes `counting.json`.
- `bpp_pricing.py` — Sections 8.3 and 8.4: Bernoulli–Poisson–Pascal species rates (Table 1, exact weighted count distribution vs. the self-consistent fugacities; the T = 0 Bernoulli cap and its ν-SVM primal), the pricing identity and class-wise derivatives of the expected cost on the digits (Table 2), and shadow prices of training points (leave-one-out bracket, envelope identity); writes `bpp_pricing.json`.
- `explanations.py` — Section 9.4: representer-value explanations from many optimal dual solutions (maximum entropy, analytic center, interior point, random vertices, dual coordinate ascent with random data orders) on Iris and on low-resolution digits, with the residual-entropy slope for the digits (Table 4); writes `explanations.json`.
- `checks.py` — supplementary checks: convergence of the first-order field (W(T) − W*)/T, sites with two or more competing classes at the margin, the flat range of the setosa multiplier, step-size robustness of the retrained derivatives, and which points have zero shadow price; writes `checks.json`.

Requirements: Python 3.10+, numpy, scipy, scikit-learn, matplotlib, cvxpy (with Clarabel and HiGHS).

    python experiments.py   # about one minute
    python figures.py
    python counting.py      # about half a minute
    python bpp_pricing.py   # under a minute
    python explanations.py  # about 25 minutes
    python checks.py        # about seven minutes
