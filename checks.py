"""Supplementary checks requested in review. Writes checks.json next to this file.

1. Convergence of the first-order field W1(T) = (W(T) - W*)/T as T -> 0 (Proposition 2).
2. Sites with two or more competing classes with eps_ik <= mu at the CS optimum (Section 7 / 9.3).
3. Largest active set on the digits (multi-critical sites).
4. Flatness of the T = 0 capped objective in the setosa multiplier nu_1 (Section 8.3).
5. Retrained class-bias derivatives on the digits for finite-difference steps 1e-5, 1e-4, 1e-3 (Table 2).
6. Iris petal plane at T = 0: which points have zero shadow price (Section 8.4).
"""
import json, os
import numpy as np
import csthermo as ct
from experiments import datasets
import bpp_pricing as bp

HERE = os.path.dirname(os.path.abspath(__file__))


def ties(X, y, K, C, W, tol=1e-7):
    D = ct.margins_matrix(y, K)
    S = X @ W.T
    U = D + S - S[np.arange(len(y)), y][:, None]       # u_ik = mu - eps_ik (0 for k = y)
    U[np.arange(len(y)), y] = -np.inf
    n_ge = (U >= -tol).sum(1)                           # competing classes with eps_ik <= mu
    return int(np.sum(n_ge >= 2)), int(n_ge.max())


def main():
    out = {}
    data = datasets()
    # 1-3
    for name in ("iris_petal", "iris_all", "digits"):
        X, y, K, C = data[name]
        r = ct.cs_solve_0(X, y, K, C)
        W1s, W = {}, None
        for T in (1e-3, 1e-4, 3e-5, 1e-5):
            W, _ = ct.cs_solve_T(X, y, K, C, T, W0=W)
            W1s[T] = (W - r["W"]) / T
        ref = W1s[1e-5]
        conv = {str(T): float(np.linalg.norm(W1s[T] - ref) / np.linalg.norm(ref)) for T in (1e-3, 1e-4, 3e-5)}
        n2, nmax = ties(X, y, K, C, r["W"])
        out[name] = dict(W1_rel_diff_to_T_1e5=conv, sites_two_or_more_competing_at_margin=n2,
                         max_competing_at_margin=nmax, max_active_set=int(max(len(a) for a in r["act"])))
        print(name, out[name])
    # 4
    import cvxpy as cp
    X, y, K, C = data["iris_petal"]
    n, d = X.shape
    M = np.array([3.0, 25.0, 22.0]); Y = np.eye(K)[y]; Dm = ct.margins_matrix(y, K); mask = 1 - Y

    def val(nu0):
        Wv = cp.Variable((K, d)); nv = cp.Variable(K, nonneg=True); xi = cp.Variable(n)
        S = X @ Wv.T; Sy = cp.sum(cp.multiply(S, Y), axis=1)
        pp = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(Wv) + C * M @ nv + C * cp.sum(xi)),
                        [xi[:, None] >= Dm - mask @ cp.diag(nv) + S - Sy[:, None], nv[0] == nu0])
        pp.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
        return float(pp.value)
    grid = [0.70, 0.75, 0.78, 0.785, 0.79, 0.7936, 0.7943, 0.795, 0.80, 0.805, 0.81, 0.85, 0.90]
    vals = [val(v) for v in grid]
    vmin = min(vals)
    flat = [g for g, v in zip(grid, vals) if v - vmin < 1e-9]
    out["nu_setosa_profile"] = dict(grid=grid, values=vals, flat_range=[min(flat), max(flat)])
    print("nu", out["nu_setosa_profile"]["flat_range"])
    # 5
    Xd, yd, Kd, Cd = data["digits"]
    T = 0.1
    Wd, _ = ct.cs_solve_T(Xd, yd, Kd, Cd, T)
    c = np.abs(yd[:, None] - np.arange(Kd)[None, :]).astype(float)
    R = lambda Q: float(np.sum(c * Q))
    maskd = 1 - np.eye(Kd)[yd]
    steps = {}
    for eps in (1e-5, 1e-4, 1e-3):
        der = []
        for k in range(Kd):
            Hk = np.zeros((len(yd), Kd)); Hk[:, k] = maskd[:, k]
            Wp, _ = bp.train(Xd, yd, Kd, Cd, T, eps * Hk, W0=Wd)
            Wm, _ = bp.train(Xd, yd, Kd, Cd, T, -eps * Hk, W0=Wd)
            der.append((R(bp.occ(Wp, Xd, yd, T, eps * Hk)) - R(bp.occ(Wm, Xd, yd, T, -eps * Hk))) / (2 * eps))
        steps[str(eps)] = der
    a = np.array(list(steps.values()))
    out["retrained_steps"] = dict(derivatives=steps, max_abs_spread=float(np.max(a.max(0) - a.min(0))))
    print("steps spread", out["retrained_steps"]["max_abs_spread"])
    # 6
    r = ct.cs_solve_0(X, y, K, C)
    act = r["act"]
    fermi = np.array([len(a) > 1 for a in act])
    filled = np.array([len(a) == 1 and a[0] != y[i] for i, a in enumerate(act)])
    zero = []
    for i in range(n):
        keep = np.arange(n) != i
        ri = ct.cs_solve_0(X[keep], y[keep], K, C)
        zero.append(abs(r["V0"] - ri["V0"]) < 1e-7)
    zero = np.array(zero)
    out["shadow_zero"] = dict(zero=int(zero.sum()), empty=int(np.sum(zero & ~fermi & ~filled)),
                              fermi=int(np.sum(zero & fermi)), filled=int(np.sum(zero & filled)),
                              n_fermi=int(fermi.sum()), n_filled=int(filled.sum()))
    print("shadow", out["shadow_zero"])
    with open(os.path.join(HERE, "checks.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
