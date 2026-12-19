"""All numerical results of the paper. Writes results.json next to this file."""
import json, os, time
import numpy as np
from sklearn.datasets import load_iris, load_digits
import csthermo as ct

HERE = os.path.dirname(os.path.abspath(__file__))
TS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]


def datasets():
    iris = load_iris()
    y = iris.target
    Xp = np.hstack([iris.data[:, [2, 3]], np.ones((150, 1))])            # raw cm
    Xa = iris.data.astype(float)
    Xa = np.hstack([(Xa - Xa.mean(0)) / Xa.std(0), np.ones((150, 1))])
    dg = load_digits()
    Xd = dg.data.astype(float); sd = Xd.std(0); keep = sd > 0
    Xd = np.hstack([(Xd[:, keep] - Xd[:, keep].mean(0)) / sd[keep], np.ones((len(Xd), 1))])
    return {
        "iris_petal": (Xp, y, 3, 1.0),
        "iris_all": (Xa, y, 3, 1.0),
        "digits": (Xd, dg.target, 10, 0.01),
    }


def run_cs(X, y, K, C):
    out = {}
    r = ct.cs_solve_0(X, y, K, C)
    act = r["act"]
    n = len(y)
    free = np.array([len(a) > 1 for a in act])
    bound = np.array([len(a) == 1 and a[0] != y[i] for i, a in enumerate(act)])
    face = ct.optimal_face(X, y, K, C, r["W"], act)
    Pme, res_me = ct.face_point(face, "maxent")
    try:
        Pc, _ = ct.face_point(face, "center")
    except Exception as e:
        print("center failed:", e); Pc = Pme * np.nan
    Pv = []
    for s in range(5):
        try:
            Pv.append(ct.face_point(face, "vertex", seed=s)[0])
        except Exception as e:
            print("vertex failed:", str(e)[:80]); Pv.append(Pme * np.nan)
    H = ct.entropy_rows
    ent = lambda P: float(C * H(P).sum()) if np.all(np.isfinite(P)) else None
    # points whose free set excludes the correct class: two species share a site
    shared = np.array([len(a) > 1 and y[i] not in a for i, a in enumerate(act)])
    out.update(V0=r["V0"], V_ip=r["V_ip"], n_free=int(free.sum()), n_bound=int(bound.sum()),
               n_nonsv=int(n - free.sum() - bound.sum()),
               n_ties3=int(sum(len(a) > 2 for a in act)), n_shared=int(shared.sum()),
               S_maxent=C * H(Pme).sum(), S_center=ent(Pc),
               S_vertex=[ent(P) for P in Pv],   # None where the solver failed
               S_ipdual=C * H(np.clip(r["P_ip"], 0, 1)).sum(),
               bound_activeset=C * float(sum(np.log(len(a)) for a in act)),
               bound_lnK=C * free.sum() * np.log(K), face_residual=res_me)
    # temperature sweep
    W = None; rows = []; Wl = {}
    for T in sorted(TS, reverse=True):
        W, V = ct.cs_solve_T(X, y, K, C, T, W0=W)
        P = ct.cs_occupations(W, X, y, T)
        Dv, _ = ct.cs_dual_value(P, X, y, C, T)
        Stot = C * H(P).sum()
        h = 1e-3 * T
        _, Vp = ct.cs_solve_T(X, y, K, C, T + h, W0=W)
        _, Vm = ct.cs_solve_T(X, y, K, C, T - h, W0=W)
        rows.append(dict(T=T, V=V, slope=(V - r["V0"]) / T, Stot=Stot, dVdT=(Vp - Vm) / (2 * h),
                         gap=V - Dv, maxdev=float(np.abs(P - Pme).max())))
        Wl[T] = W
    out["sweep"] = rows
    # Gibbs form of the Fermi surface: softmax of first-order field
    T = 1e-5
    W1 = (Wl[T] - r["W"]) / T
    S1 = X @ W1.T
    Pg = np.zeros_like(Pme)
    for i in range(n):
        A = act[i]; z = S1[i, A]; e = np.exp(z - z.max()); Pg[i, A] = e / e.sum()
    out["gibbs_field_dev"] = float(np.abs(Pg - Pme).max())
    return out, dict(r=r, Pme=Pme, Pc=Pc, Pv=Pv[0], free=free, bound=bound)


def run_ww(X, y, K, C):
    r = ct.ww_solve_0(X, y, K, C)
    N, res = ct.ww_face_maxent(X, y, K, C, r["W"], r["free"], r["bound"])
    mask = np.arange(K)[None, :] != y[:, None]
    S = C * ct.binary_entropy(N[mask]).sum()
    occ = (N > 1e-9) & mask
    rows = []; W = None
    for T in sorted(TS, reverse=True):
        W, V = ct.ww_solve_T(X, y, K, C, T, W0=W)
        rows.append(dict(T=T, slope=(V - r["V0"]) / T))
    return dict(V0=r["V0"], V_ip=r["V_ip"], n_free_pairs=int(r["free"].sum()),
                n_bound_pairs=int(r["bound"].sum()),
                n_points_free=int(r["free"].any(1).sum()),
                n_double=int((occ.sum(1) >= 2).sum()),
                S_maxent=S, bound_ln2=C * r["free"].sum() * np.log(2), face_residual=res,
                sweep=rows)


def main():
    res = {}
    extra = {}
    for name, (X, y, K, C) in datasets().items():
        t0 = time.time()
        cs, ex = run_cs(X, y, K, C)
        ww = run_ww(X, y, K, C)
        res[name] = dict(n=int(X.shape[0]), d=int(X.shape[1] - 1), K=K, C=C, cs=cs, ww=ww,
                         seconds=time.time() - t0)
        extra[name] = ex
        print(name, "done", round(time.time() - t0, 1), "s",
              "CS S_res", cs["S_maxent"], "slope(1e-5)", cs["sweep"][-1]["slope"],
              "WW S_res", ww["S_maxent"], "slope(1e-5)", ww["sweep"][-1]["slope"])
    # Iris petal occupations for the ternary figure
    X, y, K, C = datasets()["iris_petal"]
    occ = {}
    W = None
    for T in [1.0, 0.3, 0.1, 0.03]:
        W, _ = ct.cs_solve_T(X, y, K, C, T, W0=W)
        occ[str(T)] = ct.cs_occupations(W, X, y, T).tolist()
    ex = extra["iris_petal"]
    occ["0"] = ex["Pme"].tolist()
    res["iris_petal"]["occupations"] = occ
    res["iris_petal"]["W0"] = ex["r"]["W"].tolist()
    res["iris_petal"]["active"] = [list(map(int, a)) for a in ex["r"]["act"]]
    res["iris_petal"]["P_center"] = ex["Pc"].tolist()
    res["iris_petal"]["P_vertex"] = ex["Pv"].tolist()
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
