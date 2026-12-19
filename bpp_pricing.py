"""State-dependent (Bernoulli-Poisson-Pascal) species rates and revenue/shadow prices,
Sections 8.3 and 8.4. Writes bpp_pricing.json next to this file.

1. Exact distribution of the species counts X (dynamic programming over the sites) weighted by
   BPP factors w_k(m) = prod_{j<m} (1 + j/g_k)  (Pascal)  or  prod_{j<m} (1 - j/M_k)  (Bernoulli),
   compared with the self-consistent fugacity s_k = lambda_k(X_k)/lambda_k(0) and the covariance
   (B^{-1} - D)^{-1}.
2. Zero-temperature Bernoulli cap: Crammer-Singer dual with sum_i p_ik <= M_k, its primal with
   class-wise margin reductions nu_k, and the nu-property.
3. Pricing identity for a cost-matrix revenue at fixed W, and the derivative with retraining.
4. Shadow prices of training points: leave-one-out bracket and the envelope identity.
"""
import json, os
import numpy as np
from scipy.special import logsumexp
import csthermo as ct
from experiments import datasets

HERE = os.path.dirname(os.path.abspath(__file__))


def occ(W, X, y, T, H=None):
    """Occupations (n x K) with an optional per-site margin shift H (n x K)."""
    K = W.shape[0]
    D = ct.margins_matrix(y, K) + (0 if H is None else H)
    S = X @ W.T
    Z = (D + S) / T
    return np.exp(Z - logsumexp(Z, axis=1, keepdims=True))


def species_cov(Q, y):
    K = Q.shape[1]
    B = np.zeros((K, K))
    for i in range(len(y)):
        q = Q[i].copy(); q[y[i]] = 0.0
        B += np.diag(q) - np.outer(q, q)
    return B


def train(X, y, K, C, T, H=None, W0=None):
    """Smoothed CS SVM with margins D + H (H shifts the energy of each species at each site)."""
    if H is None:
        return ct.cs_solve_T(X, y, K, C, T, W0=W0)
    orig = ct.margins_matrix
    Hloc = H
    ct.margins_matrix = lambda yy, KK: orig(yy, KK) + Hloc
    try:
        return ct.cs_solve_T(X, y, K, C, T, W0=W0)
    finally:
        ct.margins_matrix = orig

# ------------------------------------------------------------------ 1. BPP species rates

def exact_counts(P, y, K):
    n = len(y)
    Nk = [int(np.sum(y != k)) for k in range(K)]
    dist = np.zeros([m + 1 for m in Nk]); dist[(0,) * K] = 1.0
    for i in range(n):
        new = P[i, y[i]] * dist
        for k in range(K):
            if k == y[i]:
                continue
            to = [slice(None)] * K; fr = [slice(None)] * K
            to[k] = slice(1, None); fr[k] = slice(0, -1)
            new[tuple(to)] += P[i, k] * dist[tuple(fr)]
        dist = new
    grids = np.meshgrid(*[np.arange(m + 1) for m in Nk], indexing="ij")
    return dist, grids, Nk


def moments(d, grids):
    d = d / d.sum()
    m = np.array([np.sum(d * g) for g in grids])
    Cm = np.array([[np.sum(d * (gi - m[a]) * (gj - m[b])) for b, gj in enumerate(grids)]
                   for a, gi in enumerate(grids)])
    return m, Cm


def bpp_case(P, y, K, kind, par, dist, grids, Nk):
    if kind == "pascal":
        logw = sum(np.concatenate([[0.0], np.cumsum(np.log1p(np.arange(Nk[k]) / par[k]))])[grids[k]]
                   for k in range(K))
        upd = lambda m: 1 + m / par
        curv = lambda m: 1 / (par + m)
    else:
        lw = 0
        for k in range(K):
            j = np.arange(Nk[k]); f = 1 - j / par[k]
            c = np.full(Nk[k] + 1, -np.inf); c[0] = 0.0
            for t in range(1, Nk[k] + 1):
                c[t] = c[t - 1] + (np.log(f[t - 1]) if f[t - 1] > 0 else -np.inf)
            lw = lw + c[grids[k]]
        logw = lw
        upd = lambda m: np.clip(1 - m / par, 1e-12, None)
        curv = lambda m: -1 / (par - m)
    with np.errstate(divide="ignore"):
        lp = np.log(dist) + logw
    d = np.exp(lp - lp[np.isfinite(lp)].max()); d[~np.isfinite(lp)] = 0.0
    m_ex, C_ex = moments(d, grids)

    def at(s):
        Zs = np.where(np.arange(K)[None, :] == y[:, None], 1.0, s[None, :]) * P
        Q = Zs / Zs.sum(1, keepdims=True)
        return np.array([Q[y != k, k].sum() for k in range(K)]), species_cov(Q, y)
    s = np.ones(K)
    for _ in range(5000):
        mean, _ = at(s)
        s_new = 0.5 * s + 0.5 * upd(mean)
        if np.max(np.abs(s_new - s)) < 1e-14:
            s = s_new; break
        s = s_new
    mean, B = at(s)
    C_pred = np.linalg.inv(np.linalg.inv(B) - np.diag(curv(mean)))
    return dict(exact_mean=m_ex.tolist(), fp_mean=mean.tolist(), s=s.tolist(),
                exact_var=np.diag(C_ex).tolist(), pred_var=np.diag(C_pred).tolist())


def part_bpp(X, y, K, C):
    out = {}
    W = None
    for T in (1.0, 0.3):
        W, _ = ct.cs_solve_T(X, y, K, C, T, W0=W)
        P = ct.cs_occupations(W, X, y, T)
        dist, grids, Nk = exact_counts(P, y, K)
        m0, C0 = moments(dist, grids)
        g = m0.copy()                       # Pascal shape = Poisson-weighted mean count
        M = np.floor(0.8 * m0)              # Bernoulli cap below the unweighted mean
        out[str(T)] = dict(poisson_mean=m0.tolist(), poisson_var=np.diag(C0).tolist(),
                           g=g.tolist(), M=M.tolist(),
                           pascal=bpp_case(P, y, K, "pascal", g, dist, grids, Nk),
                           bernoulli=bpp_case(P, y, K, "bernoulli", M, dist, grids, Nk))
        print("BPP T=%g" % T, json.dumps(out[str(T)]))
    return out

# ------------------------------------------------------------------ 2. Bernoulli cap at T = 0

def part_nu(X, y, K, C):
    import cvxpy as cp
    n, d = X.shape
    r = ct.cs_solve_0(X, y, K, C)
    face = ct.optimal_face(X, y, K, C, r["W"], r["act"])
    P0, _ = ct.face_point(face, "maxent")
    X0 = np.array([P0[y != k, k].sum() for k in range(K)])
    M = np.floor(0.8 * X0)
    Y = np.eye(K)[y]; Dm = ct.margins_matrix(y, K)
    mask = 1.0 - Y
    Pv = cp.Variable((n, K), nonneg=True)
    Wexpr = C * (Y - Pv).T @ X
    cap = cp.sum(cp.multiply(Pv, mask), axis=0) <= M
    prob = cp.Problem(cp.Maximize(C * cp.sum(cp.multiply(Pv, Dm)) - 0.5 * cp.sum_squares(Wexpr)),
                      [cp.sum(Pv, axis=1) == 1, cap])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    Pc = Pv.value
    nu = np.asarray(cap.dual_value) / C
    # primal with class-wise margin reductions
    Wv = cp.Variable((K, d)); nv = cp.Variable(K, nonneg=True)
    S = X @ Wv.T
    Sy = cp.sum(cp.multiply(S, Y), axis=1)
    Dsh = Dm - mask @ cp.diag(nv)
    xi = cp.Variable(n)
    pp = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(Wv) + C * M @ nv + C * cp.sum(xi)),
                    [xi[:, None] >= Dsh + S - Sy[:, None]])
    pp.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    Xc = np.array([Pc[y != k, k].sum() for k in range(K)])
    filled = [int(np.sum(Pc[y != k, k] > 1 - 1e-6)) for k in range(K)]
    support = [int(np.sum(Pc[y != k, k] > 1e-6)) for k in range(K)]
    out = dict(V0=float(r["V0"]), X0_maxent=X0.tolist(), M=M.tolist(), dual_value=float(prob.value),
               primal_value=float(pp.value), nu_from_dual=nu.tolist(), nu_from_primal=nv.value.tolist(),
               X_capped=Xc.tolist(), filled=filled, support=support)
    print("nu", json.dumps(out))
    return out

# ------------------------------------------------------------------ 3. Pricing identity

def part_pricing(X, y, K, C, cost, T):
    """cost[y, k]: cost of assigning a point of class y to class k (cost[y, y] = 0)."""
    n = len(y)
    W, _ = ct.cs_solve_T(X, y, K, C, T)
    c = cost[y]                                  # c[i, k] = cost of assigning point i to class k
    Q = occ(W, X, y, T)
    R = lambda Q: float(np.sum(c * Q))
    Ri = np.sum(c * Q, axis=1)
    mask = 1.0 - np.eye(K)[y]
    contrib = Q * mask * (c - Ri[:, None]) / T          # per-pair terms n_ik (c_ik - R_i) / T
    formula = contrib.sum(axis=0)
    neg = contrib < -1e-9
    eps = 1e-5
    fd_fixed, fd_trained = [], []
    for k in range(K):
        Hk = np.zeros((n, K)); Hk[:, k] = mask[:, k]
        fd_fixed.append((R(occ(W, X, y, T, eps * Hk)) - R(occ(W, X, y, T, -eps * Hk))) / (2 * eps))
        Wp, _ = train(X, y, K, C, T, eps * Hk, W0=W)
        Wm, _ = train(X, y, K, C, T, -eps * Hk, W0=W)
        fd_trained.append((R(occ(Wp, X, y, T, eps * Hk)) - R(occ(Wm, X, y, T, -eps * Hk))) / (2 * eps))
    # per-site identity, in logarithmic form: dR_i/d ln z_ik = n_ik (c_ik - R_i) = z_ik * n_i0 (c_ik - R_i)
    errs = []
    Dm = ct.margins_matrix(y, K)
    for i in range(n):
        u = (Dm[i] + X[i] @ W.T - X[i] @ W[y[i]]) / T
        for k in range(K):
            if k == y[i]:
                continue
            def Rz(dl):
                uu = u.copy(); uu[k] += dl
                q = np.exp(uu - logsumexp(uu))
                return np.sum(c[i] * q)
            h = 1e-5
            fd = (Rz(h) - Rz(-h)) / (2 * h)
            errs.append(abs(fd - Q[i, k] * (c[i, k] - Ri[i])))
    out = dict(T=T, R=R(Q), dRdh_formula=formula.tolist(),
               neg_pairs=int(neg.sum()), neg_sites=int(neg.any(axis=1).sum()),
               neg_sum=float(contrib[neg].sum()), pos_sum=float(contrib[~neg].sum()),
               dRdh_fd_fixedW=fd_fixed, dRdh_fd_trained=fd_trained,
               site_identity_max_abs_err=float(np.max(errs)))
    print("pricing", json.dumps(out))
    return out

# ------------------------------------------------------------------ 4. Shadow prices of points

def part_shadow(X, y, K, C):
    n = len(y)
    out = {}
    # T > 0
    T = 0.1
    W, V = ct.cs_solve_T(X, y, K, C, T)
    loss = lambda W, i: T * logsumexp((ct.margins_matrix(y, K)[i] + X[i] @ W.T) / T) - X[i] @ W[y[i]]
    viol, width, sp = 0.0, [], []
    for i in range(n):
        keep = np.arange(n) != i
        Wi, Vi = ct.cs_solve_T(X[keep], y[keep], K, C, T, W0=W)
        lo, hi, mid = C * loss(W, i), C * loss(Wi, i), V - Vi
        viol = max(viol, lo - mid, mid - hi)
        width.append(hi - lo); sp.append(mid)
    # envelope: dV/dD_ik = C n_ik
    Q = occ(W, X, y, T)
    env = []
    for (i, k) in [(70, 2), (77, 2), (133, 1), (106, 1)]:
        if k == y[i]:
            continue
        H = np.zeros((n, K)); e = 1e-5; H[i, k] = e
        _, Vp = train(X, y, K, C, T, H, W0=W)
        _, Vm = train(X, y, K, C, T, -H, W0=W)
        env.append(dict(i=i, k=k, fd=(Vp - Vm) / (2 * e), C_n=C * Q[i, k]))
    out["T0.1"] = dict(max_bracket_violation=float(viol), median_width=float(np.median(width)),
                       sum_shadow=float(np.sum(sp)), envelope=env)
    # T = 0
    r = ct.cs_solve_0(X, y, K, C)
    W0, V0 = r["W"], r["V0"]
    hinge = lambda W, i: np.max(ct.margins_matrix(y, K)[i] + X[i] @ W.T - X[i] @ W[y[i]])
    viol0, zero, sp0 = 0.0, 0, []
    for i in range(n):
        keep = np.arange(n) != i
        ri = ct.cs_solve_0(X[keep], y[keep], K, C)
        lo, hi, mid = C * hinge(W0, i), C * hinge(ri["W"], i), V0 - ri["V0"]
        viol0 = max(viol0, (lo - mid) / max(1, abs(lo)), (mid - hi) / max(1, abs(hi)))
        zero += abs(mid) < 1e-7
        sp0.append(mid)
    out["T0"] = dict(max_rel_bracket_violation=float(viol0), zero_shadow=int(zero),
                     n_support=int(np.sum([np.any(np.array(a) != y[j]) for j, a in enumerate(r["act"])])),
                     sum_shadow=float(np.sum(sp0)))
    print("shadow", json.dumps(out))
    return out


def main():
    X, y, K, C = datasets()["iris_petal"]
    res = dict(bpp=part_bpp(X, y, K, C), nu=part_nu(X, y, K, C),
               shadow=part_shadow(X, y, K, C))
    Xd, yd, Kd, Cd = datasets()["digits"]
    ordinal = np.abs(np.arange(Kd)[:, None] - np.arange(Kd)[None, :]).astype(float)
    res["pricing_digits"] = part_pricing(Xd, yd, Kd, Cd, ordinal, T=0.1)
    with open(os.path.join(HERE, "bpp_pricing.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
