"""Counting statistics of Section 8: species covariance, the conditions of the local limit
theorem (Theorem 3), and the Curie-law limit of the covariance. Writes counting.json."""
import json, os
import numpy as np
import csthermo as ct
from experiments import datasets

HERE = os.path.dirname(os.path.abspath(__file__))


def species_occupations(P, y):
    n = len(y)
    N = P.copy(); p0 = P[np.arange(n), y].copy(); N[np.arange(n), y] = 0.0
    return N, p0


def species_cov(P, y):
    N, _ = species_occupations(P, y)
    K = P.shape[1]
    B = np.zeros((K, K))
    for v in N:
        B += np.diag(v) - np.outer(v, v)
    return B


def main():
    out = {}
    for name, (X, y, K, C) in datasets().items():
        rec = {"conditions": [], "curie": {}}
        W = None
        for T in [1.0, 0.3, 0.1, 0.03, 0.01]:
            W, _ = ct.cs_solve_T(X, y, K, C, T, W0=W)
            P = ct.cs_occupations(W, X, y, T)
            N, p0 = species_occupations(P, y)
            B = species_cov(P, y)
            ev = np.linalg.eigvalsh(B)
            c = (p0[:, None] * N).sum(0)
            rec["conditions"].append(dict(T=T, lam_min=float(ev[0]), lam_max=float(ev[-1]),
                                          c_min=float(c.min()), ratio=float(c.min() / ev[-1])))
        r = ct.cs_solve_0(X, y, K, C)
        face = ct.optimal_face(X, y, K, C, r["W"], r["act"])
        Sres = species_cov(ct.face_point(face, "maxent")[0], y)
        try:
            Sv = species_cov(ct.face_point(face, "vertex", seed=0)[0], y)
            trv = float(np.trace(Sv))
        except Exception:
            trv = None
        rel = []
        W = None
        for T in [1e-2, 1e-3, 1e-4, 1e-5]:
            W, _ = ct.cs_solve_T(X, y, K, C, T, W0=W)
            B = species_cov(ct.cs_occupations(W, X, y, T), y)
            rel.append((T, float(np.linalg.norm(B - Sres) / np.linalg.norm(Sres))))
        rec["curie"] = dict(trace_maxent=float(np.trace(Sres)), trace_vertex=trv, rel_dev=rel)
        out[name] = rec
        print(name, rec["curie"])
    with open(os.path.join(HERE, "counting.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
