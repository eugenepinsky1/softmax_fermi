# Softmax as a Multi-Species Fermi Gas — code

Reproduces every number, table and figure of the paper.

- `csthermo.py` — solvers: smoothed Crammer–Singer and Weston–Watkins SVMs (damped Newton, T > 0),
  exact T = 0 solutions (Clarabel interior point + active-set refinement), and points of the
  optimal dual face (maximum entropy, analytic center, vertices).
- `experiments.py` — all experiments (Iris petal plane, Iris four features, handwritten digits); writes `results.json`.
- `figures.py` — Figures 1–4 from `results.json`, written to `figures/`.
- `counting.py` — counting statistics of Section 8 (species covariance, conditions of Theorem 3, Curie-law limit); writes `counting.json`.

Requirements: Python 3.10+, numpy, scipy, scikit-learn, matplotlib, cvxpy (with Clarabel and HiGHS).

    python experiments.py   # about one minute
    python figures.py
    python counting.py      # about half a minute
