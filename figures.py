"""Figures of the paper. Reads results.json (from experiments.py) and writes ../figures/*.pdf"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon
from sklearn.datasets import load_iris
import csthermo as ct

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#1a9e77"
INK, INK2, GRID = "#222222", "#6b6b6b", "#dddddd"
CLS = [GREEN, BLUE, ORANGE]                 # setosa, versicolor, virginica
CLS_L = ["#dff3ec", "#e3effc", "#fde6da"]
MARK = ["^", "o", "s"]
W_FULL = 6.5


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
        "font.family": "serif", "mathtext.fontset": "dejavuserif", "legend.frameon": False,
        "axes.titlelocation": "left", "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def letter(ax, s, dx=-0.13, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")

# --------------------------------------------------------------------- Figure 1

def fig_sites(path):
    fig = plt.figure(figsize=(W_FULL, 3.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.25], hspace=0.55, wspace=0.28)
    ax = fig.add_subplot(gs[0, :]); ax.set_axis_off()
    ax.set_xlim(0, 20); ax.set_ylim(-1.0, 2.6)
    cols = [BLUE, ORANGE, GREEN]

    def site(x0, title, states, sub):
        ax.text(x0, 2.35, title, ha="left", va="center", fontsize=8.5, color=INK)
        for j, (occ, lab) in enumerate(states):
            xx = x0 + 2.25 * j
            ax.add_patch(Rectangle((xx, 0.75), 1.8, 0.95, fc="white", ec=INK2, lw=0.8))
            for m, c in enumerate(occ):
                if c is not None:
                    ax.plot(xx + 0.45 + 0.45 * m, 1.225, "o", ms=5.5, color=cols[c])
            ax.text(xx + 0.9, 0.55, lab, ha="center", va="top", fontsize=7, color=INK2)
        ax.text(x0, -0.6, sub, ha="left", va="center", fontsize=7.5, color=INK)

    site(0.2, "Crammer–Singer: one particle per site", [((None,), "empty"), ((0,), "species 1"),
                                  ((1,), "species 2"), ((2,), "species 3")],
         r"$\mathcal{Z}_i=1+z_{i1}+z_{i2}+z_{i3}$")
    site(10.6, "Weston–Watkins: independent levels", [((None,), "empty"), ((0,), "one"), ((0, 1), "two"),
                                  ((0, 1, 2), "three")],
         r"$\mathcal{Z}_i=(1+z_{i1})(1+z_{i2})(1+z_{i3})$")
    ax.text(-0.5, 2.55, "a", fontweight="bold", fontsize=10)

    # occupations: species 1 swept through the Fermi level, species 2 fixed at it
    T = 0.15
    eps1 = np.linspace(0.3, 1.7, 300)
    z1 = np.exp((1 - eps1) / T); z2 = np.exp((1 - 1.0) / T)
    for k, (axn, title, n1, n2) in enumerate([
            (fig.add_subplot(gs[1, 0]), "Crammer–Singer",
             z1 / (1 + z1 + z2), z2 / (1 + z1 + z2)),
            (fig.add_subplot(gs[1, 1]), "Weston–Watkins",
             z1 / (1 + z1), np.full_like(eps1, z2 / (1 + z2)))]):
        axn.plot(eps1, n1, color=BLUE, label=r"species 1, $\varepsilon_1$ varied")
        axn.plot(eps1, n2, color=ORANGE, ls="--", label=r"species 2, $\varepsilon_2=\mu$")
        axn.axvline(1.0, color=INK2, lw=0.7, ls=":")
        axn.set_ylim(-0.03, 1.03); axn.set_xlim(0.3, 1.7)
        axn.set_xlabel(r"energy of species 1, $\varepsilon_1$")
        axn.set_title(title, fontsize=8.5)
        letter(axn, "bc"[k], dx=-0.17)
        axn.text(1.03, 0.04, r"$\mu$", color=INK2, fontsize=8)
        if k == 0:
            axn.set_ylabel("occupation")
            axn.legend(loc="upper right", fontsize=7, handlelength=1.6, bbox_to_anchor=(1.03, 1.03))
    fig.savefig(path)
    return fig

# --------------------------------------------------------------------- Figure 2

def ternary_xy(P):
    # vertices: setosa (bottom left), versicolor (bottom right), virginica (top)
    V = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    return P @ V


def fig_iris(path, res):
    iris = load_iris(); y = iris.target; Xr = iris.data[:, [2, 3]]
    R = res["iris_petal"]; W0 = np.array(R["W0"]); act = R["active"]
    fig = plt.figure(figsize=(W_FULL, 2.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.45, 1, 1, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    gx, gy = np.meshgrid(np.linspace(0.8, 7.2, 400), np.linspace(-0.1, 2.7, 300))
    G = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)] @ W0.T
    lab = G.argmax(1).reshape(gx.shape)
    from matplotlib.colors import ListedColormap
    ax.contourf(gx, gy, lab, levels=[-0.5, 0.5, 1.5, 2.5], cmap=ListedColormap(CLS_L))
    # margin lines: s_k - s_j = +-1 between neighbouring classes
    for a, b in [(0, 1), (1, 2)]:
        dlt = (G[:, a] - G[:, b]).reshape(gx.shape)
        ax.contour(gx, gy, dlt, levels=[0], colors=INK, linewidths=0.9)
        ax.contour(gx, gy, dlt, levels=[-1, 1], colors=INK2, linewidths=0.6, linestyles="--")
    rng = np.random.default_rng(1)
    jit = rng.uniform(-0.03, 0.03, size=Xr.shape)
    for k in range(3):
        for typ in ("non", "bound", "free"):
            sel = []
            for i in range(150):
                if y[i] != k: continue
                A = act[i]
                t = "free" if len(A) > 1 else ("bound" if A[0] != y[i] else "non")
                if t == typ: sel.append(i)
            sel = np.array(sel, int)
            if len(sel) == 0: continue
            P = Xr[sel] + jit[sel]
            if typ == "non":
                ax.scatter(P[:, 0], P[:, 1], s=9, marker=MARK[k], facecolor="none", edgecolor=CLS[k], lw=0.6)
            elif typ == "bound":
                ax.scatter(P[:, 0], P[:, 1], s=12, marker=MARK[k], color=CLS[k], lw=0)
            else:
                ax.scatter(P[:, 0], P[:, 1], s=13, marker=MARK[k], color=CLS[k], edgecolor=INK, lw=0.8)
    ax.set_xlabel("petal length (cm)"); ax.set_ylabel("petal width (cm)")
    ax.set_xlim(0.8, 7.2); ax.set_ylim(-0.1, 2.7)
    for k, nm in enumerate(["setosa", "versicolor", "virginica"]):
        ax.text([1.0, 5.2, 2.15][k], [0.95, 0.78, 2.45][k], nm, color=CLS[k], fontsize=7.5, style="italic")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker="o", mfc="none", mec=INK2, ms=3.5, mew=0.6),
          Line2D([], [], ls="", marker="o", color=INK2, ms=3.5),
          Line2D([], [], ls="", marker="o", color=INK2, mec=INK, mew=0.9, ms=4)]
    ax.legend(hs, ["not a support vector", "filled (bound)", "Fermi surface (free)"], loc="lower right",
              fontsize=6.8, handletextpad=0.2, borderaxespad=0.1, bbox_to_anchor=(1.0, 0.05))
    letter(ax, "a", dx=-0.2)
    occ = R["occupations"]
    for j, (Tk, ttl) in enumerate([("0.3", r"$T=0.3$"), ("0.03", r"$T=0.03$"), ("0", r"$T\to0$ (max. entropy)")]):
        axt = fig.add_subplot(gs[j + 1]); axt.set_axis_off(); axt.set_aspect("equal")
        tri = ternary_xy(np.eye(3))
        axt.add_patch(Polygon(tri, closed=True, fc="white", ec=INK2, lw=0.7))
        P = np.array(occ[Tk])
        xy = ternary_xy(P)
        for k in range(3):
            s = y == k
            axt.scatter(xy[s, 0], xy[s, 1], s=8, marker=MARK[k], color=CLS[k], alpha=0.75, lw=0)
        axt.set_title(ttl, fontsize=8, loc="center")
        for v, nm, off in zip(tri, ["set.", "vers.", "virg."], [(-0.02, -0.1), (0.02, -0.1), (0, 0.05)]):
            axt.text(v[0] + off[0], v[1] + off[1], nm, ha="center", fontsize=7, color=INK2)
        axt.set_xlim(-0.12, 1.12); axt.set_ylim(-0.16, 0.95)
        if j == 0: letter(axt, "b", dx=-0.05, dy=1.0)
    fig.savefig(path)
    return fig

# --------------------------------------------------------------------- Figure 3

def fig_resid(path, res):
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.55), gridspec_kw=dict(wspace=0.32))
    ax = axs[0]
    series = [("iris_petal", "cs", "Iris, petal plane", BLUE, "o", "-"),
              ("iris_all", "cs", "Iris, four features", GREEN, "^", "-"),
              ("digits", "cs", "digits, Crammer–Singer", ORANGE, "s", "-"),
              ("digits", "ww", "digits, Weston–Watkins", INK2, "D", "--")]
    for name, kind, lab, c, m, ls in series:
        R = res[name][kind]
        T = np.array([r["T"] for r in R["sweep"]]); s = np.array([r["slope"] for r in R["sweep"]])
        ax.semilogx(T, s / R["S_maxent"], color=c, marker=m, ms=3.5, ls=ls, label=lab, lw=1.1)
    ax.axhline(1.0, color=INK, lw=0.7, ls=":")
    ax.set_xlabel(r"temperature $T$")
    ax.set_ylabel(r"$[V(T)-V(0)]/(T\,S_{\mathrm{res}})$")
    ax.set_title("slope tends to the residual entropy", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=7)
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    letter(ax, "a", dx=-0.2)
    ax = axs[1]
    R = res["iris_petal"]["cs"]
    T = np.array([r["T"] for r in R["sweep"]]); s = np.array([r["slope"] for r in R["sweep"]])
    keep = T <= 3e-3
    ax.semilogx(T[keep], s[keep], color=BLUE, marker="o", ms=4, lw=1.2, label=r"measured $[V(T)-V(0)]/T$")
    refs = [(R["S_maxent"], "maximum-entropy solution", INK, "-"),
            (R["S_ipdual"], "interior-point solver (Clarabel)", ORANGE, "--"),
            (R["S_center"], "analytic center of optimal face", GREEN, "-.")]
    for v, lab, c, ls in refs:
        ax.axhline(v, color=c, lw=0.9, ls=ls, label=f"{lab}: {v:.3f}")
    ax.set_ylim(13.62, 13.775)
    ax.set_xlabel(r"temperature $T$"); ax.set_ylabel("entropy (nats)")
    ax.set_title("Iris petal plane: only the maximum-entropy solution fits", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.8)
    ax.set_xticks([1e-5, 1e-4, 1e-3])
    letter(ax, "b", dx=-0.22)
    fig.savefig(path)
    return fig

# --------------------------------------------------------------------- Figure 4

def fig_gibbs(path, res):
    iris = load_iris(); y = iris.target; Xr = iris.data[:, [2, 3]]
    X = np.hstack([Xr, np.ones((150, 1))])
    R = res["iris_petal"]; W0 = np.array(R["W0"]); act = R["active"]
    Pme = np.array(R["occupations"]["0"]); Pc = np.array(R["P_center"]); Pv = np.array(R["P_vertex"])
    T = 1e-5
    Wt, _ = ct.cs_solve_T(X, y, 3, 1.0, T, W0=W0)
    W1 = (Wt - W0) / T
    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.45), sharey=True, gridspec_kw=dict(wspace=0.08))
    for j, (width, cls, other, ttl) in enumerate([(1.3, 1, 2, "versicolor flowers with petal width 1.3 cm"),
                                                  (2.0, 2, 1, "virginica flowers with petal width 2.0 cm")]):
        ax = axs[j]
        sel = [i for i in range(150) if y[i] == cls and abs(Xr[i, 1] - width) < 1e-9 and len(act[i]) > 1]
        sel = np.array(sel)
        L = Xr[sel, 0]
        # occupation of the competing species (the wrong class) at T -> 0
        ax.scatter(L, Pv[sel, other], marker="x", s=22, color=INK2, lw=0.9, label="a vertex of the optimal set", zorder=3)
        ax.scatter(L, Pc[sel, other], marker="s", s=18, facecolor="none", edgecolor=GREEN, lw=0.9, label="analytic center", zorder=3)
        ax.scatter(L, Pme[sel, other], marker="o", s=20, color=BLUE, label="maximum entropy", zorder=4)
        xs = np.linspace(L.min() - 0.15, L.max() + 0.15, 200)
        Xs = np.c_[xs, np.full_like(xs, width), np.ones_like(xs)]
        S1 = Xs @ W1.T
        g = 1 / (1 + np.exp(-(S1[:, other] - S1[:, cls])))
        ax.plot(xs, g, color=BLUE, lw=1.0, ls="-", label=r"softmax of first-order field $W_1$")
        ax.set_xlabel("petal length (cm)")
        ax.set_title(ttl, fontsize=8)
        ax.set_ylim(-0.06, 1.06)
        letter(ax, "ab"[j], dx=-0.2 if j == 0 else -0.06)
    axs[0].set_ylabel("occupation of competing class")
    h, l = axs[0].get_legend_handles_labels()
    axs[1].legend(h, l, loc="upper right", fontsize=6.8, bbox_to_anchor=(1.0, 0.98))
    fig.savefig(path)
    return fig, W1


def main():
    style()
    res = json.load(open(os.path.join(HERE, "results.json")))
    fig_sites(os.path.join(FIG, "fig_sites.pdf"))
    fig_iris(os.path.join(FIG, "fig_iris.pdf"), res)
    fig_resid(os.path.join(FIG, "fig_resid.pdf"), res)
    fig_gibbs(os.path.join(FIG, "fig_gibbs.pdf"), res)


if __name__ == "__main__":
    main()
