"""Thermodynamics of the Crammer-Singer multiclass SVM.

Smoothed primal (temperature T > 0):
    P_T(W) = 1/2 ||W||_F^2 + C sum_i [ T log sum_k exp((D_ik + s_ik)/T) - s_{i,y_i} ],
with scores s_ik = w_k . x_i and margin targets D_ik = 1 - delta(k, y_i).
At T = 0 the bracket is the Crammer-Singer hinge max_k (D_ik + s_ik - s_{i,y_i}).

Dual: occupations p_i on the simplex over classes,
    D_T(p) = C sum_ik p_ik D_ik + C T sum_i H(p_i) - 1/2 ||W(p)||^2,
    w_k(p) = C sum_i (delta(k, y_i) - p_ik) x_i.

Weston-Watkins variant: the bracket is sum_{k != y_i} T log(1 + exp((1 + s_ik - s_iy)/T)),
i.e. K-1 independent fermionic levels per point.
"""
import numpy as np
from scipy.special import logsumexp, softmax, expit

# ---------------------------------------------------------------- helpers

def margins_matrix(y, K):
    D = np.ones((len(y), K))
    D[np.arange(len(y)), y] = 0.0
    return D


def entropy_rows(P):
    P = np.clip(P, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(P > 0, -P * np.log(P), 0.0)
    return t.sum(axis=1)


def binary_entropy(n):
    n = np.clip(n, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(n > 0, -n * np.log(n), 0.0)
        b = np.where(n < 1, -(1 - n) * np.log1p(-n), 0.0)
    return a + b

# ------------------------------------------------------- Crammer-Singer, T>0

def cs_primal(W, X, y, C, T):
    K = W.shape[0]
    S = X @ W.T
    D = margins_matrix(y, K)
    Z = (D + S) / T
    loss = T * logsumexp(Z, axis=1) - S[np.arange(len(y)), y]
    return 0.5 * np.sum(W * W) + C * loss.sum()


def cs_occupations(W, X, y, T):
    K = W.shape[0]
    S = X @ W.T
    D = margins_matrix(y, K)
    return softmax((D + S) / T, axis=1)


def cs_solve_T(X, y, K, C, T, W0=None, tol=1e-13, maxit=300):
    """Damped Newton on the smoothed CS primal. Returns W, value."""
    n, d = X.shape
    W = np.zeros((K, d)) if W0 is None else W0.copy()
    Y = np.zeros((n, K)); Y[np.arange(n), y] = 1.0
    f = cs_primal(W, X, y, C, T)
    for it in range(maxit):
        P = cs_occupations(W, X, y, T)
        G = W + C * (P - Y).T @ X                      # K x d
        g = G.ravel()
        # Hessian: I + (C/T) sum_i (diag p_i - p_i p_i^T) kron x_i x_i^T
        H = np.eye(K * d)
        A = (C / T)
        # assemble blockwise
        for k in range(K):
            for l in range(k, K):
                if k == l:
                    wkl = P[:, k] - P[:, k] * P[:, k]
                else:
                    wkl = -P[:, k] * P[:, l]
                B = A * (X * wkl[:, None]).T @ X
                H[k*d:(k+1)*d, l*d:(l+1)*d] += B
                if l != k:
                    H[l*d:(l+1)*d, k*d:(k+1)*d] += B
        step = np.linalg.solve(H, g)
        dec = g @ step
        t = 1.0
        while True:
            Wn = W - t * step.reshape(K, d)
            fn = cs_primal(Wn, X, y, C, T)
            if fn <= f - 0.25 * t * dec or t < 1e-12:
                break
            t *= 0.5
        W, f_old, f = Wn, f, fn
        if dec < tol * max(1.0, abs(f)) or abs(f_old - f) < 1e-15 * max(1.0, abs(f)) and dec < 1e-9:
            break
    return W, f


def cs_dual_value(P, X, y, C, T):
    n, K = P.shape
    Y = np.zeros((n, K)); Y[np.arange(n), y] = 1.0
    D = margins_matrix(y, K)
    W = C * (Y - P).T @ X
    return C * np.sum(P * D) + C * T * entropy_rows(P).sum() - 0.5 * np.sum(W * W), W

# ------------------------------------------------------- Crammer-Singer, T=0

def cs_solve_0(X, y, K, C, tol_active=1e-7):
    """Exact CS SVM: interior-point QP (Clarabel) + active-set refinement.

    Returns dict with W (refined), V0, active sets, interior-point dual P_ip.
    """
    import cvxpy as cp
    n, d = X.shape
    D = margins_matrix(y, K)
    Wv = cp.Variable((K, d))
    xi = cp.Variable(n)
    S = X @ Wv.T
    Sy = cp.sum(cp.multiply(S, np.eye(K)[y]), axis=1)
    cons = [xi[:, None] >= D + S - Sy[:, None]]
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(Wv) + C * cp.sum(xi)), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12,
               tol_feas=1e-12, max_iter=500)
    Wip = Wv.value
    P_ip = np.asarray(cons[0].dual_value) / C        # occupations from the solver
    # active sets
    Sc = X @ Wip.T
    Z = D + Sc - Sc[np.arange(n), y][:, None]
    zmax = Z.max(axis=1)
    act = [np.where(Z[i] >= zmax[i] - tol_active)[0] for i in range(n)]
    W = refine_cs(X, y, K, C, act)
    V0 = cs_primal_0(W, X, y, C)
    return dict(W=W, V0=V0, act=act, P_ip=P_ip, W_ip=Wip, V_ip=prob.value)


def cs_primal_0(W, X, y, C):
    K = W.shape[0]
    S = X @ W.T
    D = margins_matrix(y, K)
    Z = D + S - S[np.arange(len(y)), y][:, None]
    return 0.5 * np.sum(W * W) + C * Z.max(axis=1).sum()


def refine_cs(X, y, K, C, act):
    """Solve the equality-constrained QP defined by the active sets exactly.

    min 1/2||W||^2 + C sum_i (D_{i a_i} + s_{i a_i} - s_{i y_i})
    s.t. s_ik - s_{i a_i} + D_ik - D_{i a_i} = 0 for k in A_i \\ {a_i}.
    """
    n, d = X.shape
    D = margins_matrix(y, K)
    nv = K * d
    g = np.zeros(nv)
    rows, rhs = [], []
    for i in range(n):
        A = act[i]
        a = A[0]
        # linear term C (x_i on w_a) - C (x_i on w_y)
        g[a*d:(a+1)*d] += C * X[i]
        g[y[i]*d:(y[i]+1)*d] -= C * X[i]
        for k in A[1:]:
            r = np.zeros(nv)
            r[k*d:(k+1)*d] += X[i]
            r[a*d:(a+1)*d] -= X[i]
            rows.append(r); rhs.append(-(D[i, k] - D[i, a]))
    if rows:
        Aeq = np.array(rows); beq = np.array(rhs)
        m = len(rows)
        KKT = np.block([[np.eye(nv), Aeq.T], [Aeq, np.zeros((m, m))]])
        sol = np.linalg.lstsq(KKT, np.concatenate([-g, beq]), rcond=1e-13)[0]
        w = sol[:nv]
    else:
        w = -g
    return w.reshape(K, d)


def optimal_face(X, y, K, C, W, act):
    """Linear description of the optimal dual face: p_i supported on A_i,
    sum_k p_ik = 1, C sum_i (Y - P)^T X = W."""
    return dict(X=X, y=y, K=K, C=C, W=W, act=act)


def face_point(face, objective="maxent", seed=0):
    """A point of the optimal dual face: max entropy, a vertex (random LP),
    or the analytic center (max sum log)."""
    import cvxpy as cp
    X, y, K, C, W, act = (face[k] for k in ("X", "y", "K", "C", "W", "act"))
    n, d = X.shape
    mask = np.zeros((n, K), bool)
    for i in range(n):
        mask[i, act[i]] = True
    idx = np.argwhere(mask)
    m = len(idx)
    p = cp.Variable(m)
    Y = np.zeros((n, K)); Y[np.arange(n), y] = 1.0
    # build P as sparse map
    import scipy.sparse as sp
    M = sp.csr_matrix((np.ones(m), (idx[:, 0] * K + idx[:, 1], np.arange(m))), shape=(n * K, m))
    Pflat = M @ p
    cons = [p >= 0]
    # row sums
    R = sp.csr_matrix((np.ones(m), (idx[:, 0], np.arange(m))), shape=(n, m))
    cons.append(R @ p == 1)
    # C (Y - P)^T X = W  -> for each k: C sum_i (Y_ik - P_ik) x_i = w_k
    # P^T X as linear map of p: for entry (k, j): sum_i P_ik X_ij
    Lk = []
    for k in range(K):
        sel = idx[:, 1] == k
        Mk = np.zeros((d, m))
        Mk[:, sel] = X[idx[sel, 0]].T
        Lk.append(Mk)
    L = np.vstack(Lk)                                 # (K d) x m
    target = (Y.T @ X).ravel() - W.ravel() / C
    cons.append(L @ p == target)
    free = np.array([len(a) > 1 for a in act])
    fidx = np.where(free[idx[:, 0]])[0]
    if objective == "maxent":
        obj = cp.Maximize(cp.sum(cp.entr(p)))
    elif objective == "center":
        obj = cp.Maximize(cp.sum(cp.log(p[fidx]))) if len(fidx) else cp.Maximize(0)
    else:
        rng = np.random.default_rng(seed)
        obj = cp.Minimize(rng.standard_normal(m) @ p)
    prob = cp.Problem(obj, cons)
    if objective == "vertex":
        prob.solve(solver=cp.HIGHS)
    else:
        try:
            prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12, max_iter=500)
        except cp.error.SolverError:
            prob.solve(solver=cp.CLARABEL, max_iter=1000)
    P = np.zeros((n, K))
    P[idx[:, 0], idx[:, 1]] = np.clip(p.value, 0, 1)
    P = P / P.sum(axis=1, keepdims=True)
    resid = np.abs(L @ P[idx[:, 0], idx[:, 1]] - target).max()
    return P, resid

# ------------------------------------------------------- Weston-Watkins

def ww_primal(W, X, y, C, T):
    K = W.shape[0]
    S = X @ W.T
    A = 1.0 + S - S[np.arange(len(y)), y][:, None]
    mask = np.ones_like(A, bool); mask[np.arange(len(y)), y] = False
    if T == 0:
        L = np.maximum(0.0, A)
    else:
        L = T * np.logaddexp(0.0, A / T)
    return 0.5 * np.sum(W * W) + C * np.sum(L[mask])


def ww_occupations(W, X, y, T):
    S = X @ W.T
    A = 1.0 + S - S[np.arange(len(y)), y][:, None]
    N = expit(A / T)
    N[np.arange(len(y)), y] = 0.0
    return N


def ww_solve_T(X, y, K, C, T, W0=None, tol=1e-13, maxit=300):
    n, d = X.shape
    W = np.zeros((K, d)) if W0 is None else W0.copy()
    f = ww_primal(W, X, y, C, T)
    for it in range(maxit):
        N = ww_occupations(W, X, y, T)
        Q = N.copy(); Q[np.arange(n), y] = -N.sum(axis=1)      # dL/ds
        G = W + C * Q.T @ X
        g = G.ravel()
        V = N * (1 - N) / T                                    # curvature per pair
        H = np.eye(K * d)
        for k in range(K):
            for l in range(k, K):
                # d2/ds_k ds_l of sum_j softplus(1+s_j-s_y)
                # coefficient c_ikl
                if k == l:
                    c = V[:, k].copy()
                    isy = (y == k)
                    c[isy] = V[isy].sum(axis=1)
                else:
                    c = np.zeros(n)
                    isy_k = (y == k); isy_l = (y == l)
                    c[isy_k] = -V[isy_k, l]
                    c[isy_l] = -V[isy_l, k]
                B = C * (X * c[:, None]).T @ X
                H[k*d:(k+1)*d, l*d:(l+1)*d] += B
                if l != k:
                    H[l*d:(l+1)*d, k*d:(k+1)*d] += B
        step = np.linalg.solve(H, g)
        dec = g @ step
        t = 1.0
        while True:
            Wn = W - t * step.reshape(K, d)
            fn = ww_primal(Wn, X, y, C, T)
            if fn <= f - 0.25 * t * dec or t < 1e-12:
                break
            t *= 0.5
        W, f_old, f = Wn, f, fn
        if dec < tol * max(1.0, abs(f)):
            break
    return W, f


def ww_solve_0(X, y, K, C, tol_active=1e-7):
    import cvxpy as cp
    n, d = X.shape
    Wv = cp.Variable((K, d))
    mask = np.ones((n, K), bool); mask[np.arange(n), y] = False
    S = X @ Wv.T
    Sy = cp.sum(cp.multiply(S, np.eye(K)[y]), axis=1)
    A = 1.0 + S - Sy[:, None]
    xi = cp.Variable((n, K))
    cons = [xi >= A, xi >= 0]
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(Wv) + C * cp.sum(cp.multiply(mask, xi))), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12, max_iter=500)
    W = Wv.value
    N = np.asarray(cons[0].dual_value) / C
    N[~mask] = 0
    # refinement: pairs with margin exactly 0 are free (0<n<1); others fixed
    Sc = X @ W.T
    Am = 1.0 + Sc - Sc[np.arange(n), y][:, None]
    free = mask & (np.abs(Am) < tol_active)
    bound = mask & (Am > tol_active)
    Wr = refine_ww(X, y, K, C, free, bound)
    return dict(W=Wr, V0=ww_primal(Wr, X, y, C, 0.0), free=free, bound=bound, N_ip=N, V_ip=prob.value)


def refine_ww(X, y, K, C, free, bound):
    n, d = X.shape
    nv = K * d
    g = np.zeros(nv)
    rows, rhs = [], []
    for i, k in zip(*np.where(bound)):
        g[k*d:(k+1)*d] += C * X[i]; g[y[i]*d:(y[i]+1)*d] -= C * X[i]
    for i, k in zip(*np.where(free)):
        r = np.zeros(nv); r[k*d:(k+1)*d] += X[i]; r[y[i]*d:(y[i]+1)*d] -= X[i]
        rows.append(r); rhs.append(-1.0)
    if rows:
        Aeq = np.array(rows); beq = np.array(rhs); m = len(rows)
        KKT = np.block([[np.eye(nv), Aeq.T], [Aeq, np.zeros((m, m))]])
        sol = np.linalg.lstsq(KKT, np.concatenate([-g, beq]), rcond=1e-13)[0]
        w = sol[:nv]
    else:
        w = -g
    return w.reshape(K, d)


def ww_face_maxent(X, y, K, C, W, free, bound):
    """Maximum binary entropy over the optimal WW dual face.
    Free pairs n_ik in [0,1]; bound pairs n_ik = 1; others 0;
    constraint: w_k = C sum_i [delta(k,y_i) sum_j n_ij - n_ik] x_i."""
    import cvxpy as cp
    n, d = X.shape
    fidx = np.argwhere(free)
    m = len(fidx)
    Nb = bound.astype(float)
    def Wmap(N):
        Q = -N.copy(); Q[np.arange(n), y] = N.sum(axis=1)
        return C * Q.T @ X
    target = (W - Wmap(Nb)).ravel()
    L = np.zeros((K * d, m))
    for j, (i, k) in enumerate(fidx):
        E = np.zeros((n, K)); E[i, k] = 1.0
        L[:, j] = Wmap(E).ravel()
    v = cp.Variable(m)
    prob = cp.Problem(cp.Maximize(cp.sum(cp.entr(v) + cp.entr(1 - v))),
                      [v >= 0, v <= 1, L @ v == target])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12, max_iter=500)
    N = Nb.copy()
    N[fidx[:, 0], fidx[:, 1]] = np.clip(v.value, 0, 1)
    return N, np.abs(L @ v.value - target).max()
