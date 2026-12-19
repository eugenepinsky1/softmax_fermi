"""Practical consequence of maximum-entropy selection (Section 9.4): explanations built from
dual variables (representer values) on a degenerate problem.

All optimal dual solutions give the same weights W*, hence the same classifier, but the
representer decomposition f_a(x) - f_b(x) = sum_j c_j(x),
    c_j(x) = C [ (delta(a, y_j) - p_ja) - (delta(b, y_j) - p_jb) ] x_j . x,
depends on which dual solution is used. We compare the maximum-entropy solution with the
analytic center, the interior-point (Clarabel) dual, random vertices (HiGHS) and dual coordinate
ascent (exact per-point updates) run with random data orders. Writes explanations.json.
"""
import json, os
import numpy as np
import csthermo as ct
from experiments import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = 5
N_ORDERS_DIGITS = 6


def proj_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    k = np.nonzero(u - css / np.arange(1, len(v) + 1) > 0)[0][-1]
    return np.maximum(v - css[k] / (k + 1), 0)


def dca(X, y, K, C, order_seed, tol=1e-11, max_epochs=200000):
    """Dual coordinate ascent for the Crammer-Singer SVM: exact maximization over one site's
    simplex at a time, sites visited in a fixed random order, started from the empty state."""
    n, d = X.shape
    Y = np.eye(K)[y]
    D = ct.margins_matrix(y, K)
    P = Y.copy()
    W = C * (Y - P).T @ X
    xx = (X * X).sum(1)
    order = np.random.default_rng(order_seed).permutation(n)
    for ep in range(max_epochs):
        for i in order:
            A = W + C * np.outer(P[i], X[i])
            p = proj_simplex((D[i] + A @ X[i]) / (C * xx[i]))
            W = A - C * np.outer(p, X[i])
            P[i] = p
        if ep % 20 == 0:
            V = ct.cs_primal_0(W, X, y, C)
            gap = V - (C * np.sum(P * D) - 0.5 * np.sum(W * W))
            if gap < tol * max(1.0, abs(V)):
                break
    return P


def contributions(P, X, y, C, W):
    """c[q, j]: contribution of training point j to the margin of query q (the training points)
    between its predicted class a and the runner-up b, computed from the dual P."""
    n, K = P.shape
    S = X @ W.T
    order = np.argsort(-S, axis=1)
    a, b = order[:, 0], order[:, 1]
    Y = np.eye(K)[y]
    G = C * (Y - P)                      # n x K, w_k = sum_j G_jk x_j
    Kx = X @ X.T                         # Kx[q, j] = x_q . x_j
    coef = G[:, a].T - G[:, b].T         # q x j
    c = coef * Kx
    margin = S[np.arange(n), a] - S[np.arange(n), b]
    return c, margin


def groups_of(X, y):
    keys = {}
    for i, (xi, yi) in enumerate(zip(map(tuple, np.round(X, 10)), y)):
        keys.setdefault((xi, int(yi)), []).append(i)
    return [g for g in keys.values() if len(g) > 1], keys


def summarize(name, P, X, y, K, C, Wstar, ref=None):
    n = len(y)
    Y = np.eye(K)[y]
    W = C * (Y - P).T @ X
    D = ct.margins_matrix(y, K)
    dual = C * np.sum(P * D) - 0.5 * np.sum(W * W)
    nsv = int(np.sum(P[np.arange(n), y] < 1 - 1e-7))
    S = float(C * ct.entropy_rows(P).sum())
    dup, keys = groups_of(X, y)
    split = int(sum(np.max(np.abs(P[g] - P[g].mean(0))) > 1e-6 for g in dup))
    c, margin = contributions(P, X, y, C, Wstar)
    out = dict(name=name, dual=float(dual), max_W_dev=float(np.abs(W - Wstar).max()), n_sv=nsv,
               S=S, dup_groups=len(dup), dup_split=split,
               max_margin_recon_err=float(np.abs(c.sum(1) - margin).max()))
    if ref is not None:
        cr = ref["c"]
        rel = np.abs(c - cr).sum(1) / np.abs(cr).sum(1)
        # top-TOP distinct (x, y) groups by absolute contribution, duplicates merged
        glist = list(keys.values())
        Gc = np.stack([c[:, g].sum(1) for g in glist], 1)
        Gr = np.stack([cr[:, g].sum(1) for g in glist], 1)
        jac, diff = [], 0
        for q in range(n):
            A = set(np.argsort(-np.abs(Gc[q]))[:TOP]); B = set(np.argsort(-np.abs(Gr[q]))[:TOP])
            jac.append(len(A & B) / len(A | B)); diff += A != B
        out.update(rel_L1_contrib_mean=float(rel.mean()), rel_L1_contrib_max=float(rel.max()),
                   top5_jaccard_mean=float(np.mean(jac)), top5_diff_frac=diff / n)
    return out, c


def coarse_digits():
    """Handwritten digits at low resolution: 4x4 average pooling of the 8x8 images and intensity
    quantized to three levels (0, 1, 2), as for ordinal or categorical features; many training
    points coincide. Standardized, with a constant feature appended; C = 0.1."""
    from sklearn.datasets import load_digits
    dg = load_digits()
    img = dg.data.reshape(-1, 8, 8)
    q = np.digitize(img.reshape(-1, 4, 2, 4, 2).mean((2, 4)), [16 / 3, 32 / 3]).reshape(len(img), -1).astype(float)
    q = q[:, q.std(0) > 0]
    X = np.hstack([(q - q.mean(0)) / q.std(0), np.ones((len(q), 1))])
    return X, dg.target, 10, 0.1


def residual_slope(X, y, K, C, V0, Ts=(1e-3, 1e-4, 1e-5)):
    W, out = None, []
    for T in Ts:
        W, V = ct.cs_solve_T(X, y, K, C, T, W0=W)
        out.append((T, float((V - V0) / T)))
    return out


def run(dname, n_orders, n_vertices, slope=False, dca_tol=1e-11):
    X, y, K, C = coarse_digits() if dname == "digits_coarse" else datasets()[dname]
    r = ct.cs_solve_0(X, y, K, C)
    Wstar = r["W"]
    face = ct.optimal_face(X, y, K, C, Wstar, r["act"])
    Pme, _ = ct.face_point(face, "maxent")
    me, cme = summarize("maxent", Pme, X, y, K, C, Wstar)
    ref = dict(c=cme)
    rows = [me]
    sols = [("center", lambda: ct.face_point(face, "center")[0]),
            ("interior-point", lambda: r["P_ip"] / r["P_ip"].sum(1, keepdims=True))]
    sols += [("vertex %d" % s, (lambda s=s: ct.face_point(face, "vertex", seed=s)[0])) for s in range(n_vertices)]
    sols += [("dca order %d" % s, (lambda s=s: dca(X, y, K, C, s, tol=dca_tol))) for s in range(n_orders)]
    for name, f in sols:
        try:
            P = f()
        except Exception as e:
            print(name, "failed", e); continue
        row, _ = summarize(name, P, X, y, K, C, Wstar, ref)
        rows.append(row)
        print(dname, json.dumps(row))
    out = dict(V0=float(r["V0"]), n=len(y), fermi=int(sum(len(a) > 1 for a in r["act"])), rows=rows)
    if slope:
        out["slope"] = residual_slope(X, y, K, C, r["V0"])
    return out


def main():
    out = {"iris_petal": run("iris_petal", n_orders=20, n_vertices=10),
           "iris_all": run("iris_all", n_orders=5, n_vertices=5),
           "digits_coarse": run("digits_coarse", n_orders=N_ORDERS_DIGITS, n_vertices=5, slope=True,
                                dca_tol=1e-10)}
    with open(os.path.join(HERE, "explanations.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
