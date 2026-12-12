"""Recreate the paper figures and print its tables from the saved runs in code/results.

Run from the repository root with: python paper/plot_results.py
No raw flight video or rerun of the estimators is needed.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "code" / "results"
OUT = HERE / "figures"
BLUE, ORANGE, GRAY, GREEN = "#1f77b4", "#d62728", "#555555", "#2ca02c"
plt.rcParams.update({
    # same typeface and size as the paper body; figures are placed at their natural width
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "font.size": 9,
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.labelsize": 9,
    "legend.fontsize": 8.5, "axes.linewidth": .7, "axes.edgecolor": "#888888",
    "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": .6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
})


def ru(x):
    return f"{x:g}".replace(".", ",")


def axes():
    from matplotlib.ticker import FuncFormatter
    fig, ax = plt.subplots(figsize=(4.5, 2.3), layout="constrained")
    fmt = FuncFormatter(lambda v, _: ru(v))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    return fig, ax


def finish(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(OUT / (name + ".png"), dpi=220)
    plt.close(fig)


def gyro_bias():
    """Stationary gyro: four 30 s records on one time axis, to show that the bias exists and drifts."""
    data = pd.read_csv(DATA / "stationary_gyro_rolling.csv")
    meta = json.loads((DATA / "real_gyro.json").read_text())
    fig, ax = axes()
    colors = {"x": BLUE, "y": ORANGE, "z": GREEN}
    ax.axhline(0, color="#222222", lw=.9)
    means = {k: [] for k in colors}
    starts = []
    for entry in meta["stationary"]:
        g = data[data.session == int(entry["session"])]
        t0 = entry["start_rel_s"] / 60
        starts.append(t0 + .25)
        for k, c in colors.items():
            ax.plot(t0 + g.t / 60, g[k], color=c, lw=1.2)
            means[k].append(g[k].mean())
    for k, c in colors.items():
        ax.plot(starts, means[k], "--", color=c, lw=.8, alpha=.8)
        ax.plot(starts, means[k], "o", color=c, ms=3.5)
        ax.text(25.3, means[k][-1], f"ось {k.upper()}", va="center", fontsize=8.5, color=c)
    ax.annotate(ru(round(means["x"][0], 2)) + " °/с", (starts[0], means["x"][0]), (1.2, .2),
                fontsize=8, arrowprops=dict(arrowstyle="-", lw=.6, color="#666666"))
    ax.annotate(ru(round(means["x"][-1], 2)) + " °/с", (starts[-1], means["x"][-1]), (21, .12),
                fontsize=8, arrowprops=dict(arrowstyle="-", lw=.6, color="#666666"))
    ax.set(xlabel="Время, мин", ylabel="Показания гироскопа в покое, °/с",
           xlim=(-.5, 29.5), ylim=(-.42, .5), xticks=np.arange(0, 25, 5))
    finish(fig, "gyro_bias")


def problem():
    """Problem statement on a real Mid-Air frame pair (prepared by code/experiments/example_frame.py)."""
    ex = np.load(DATA / "example_pair.npz")
    img = plt.imread(DATA / "example_frame.jpg")
    K, po, pn = ex["K"], ex["po"], ex["pn"]
    rays = np.c_[po, np.ones(len(po))] @ np.linalg.inv(K).T

    def proj(v):
        q = v @ K.T
        return q[:, :2] / q[:, 2:]

    # spread the arrows over the frame: at most two points per cell of a 10 x 10 grid
    cell = (po // 102.4).astype(int)
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.permutation(np.flatnonzero((cell == c).all(1)))[:2]
                           for c in np.unique(cell, axis=0)])
    scale = 3                                   # arrows are drawn three times longer than the shift
    box = (0, 1024, 760, 110)                   # crop: sky and near grass carry no points
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.62), layout="constrained")
    for ax in axs:
        ax.imshow(img, extent=(0, 1024, 1024, 0))
        ax.set(xlim=box[:2], ylim=box[2:])
        ax.axis("off")

    def arrows(ax, start, color):
        v = (pn - start)[pick]
        ax.quiver(start[pick, 0], start[pick, 1], v[:, 0], v[:, 1], angles="xy", scale_units="xy",
                  scale=1 / scale, color=color, width=.006, headwidth=3.5, headlength=4)

    def mark(ax, v, col, lab, dx):
        import matplotlib.patheffects as pe
        q = proj(v[None])[0]
        halo = [pe.withStroke(linewidth=3, foreground="white")]
        ax.plot(*q, "o", ms=5.5, mfc="none", mec="white", mew=2.6)
        ax.plot(*q, "o", ms=5.5, mfc="none", mec=col, mew=1.4)
        ax.text(q[0] + dx, q[1] + 8, lab, color=col, fontsize=10, va="center", path_effects=halo)

    arrows(axs[0], po, "#ffd400")
    axs[0].set_title("(а) измеренные сдвиги $x\\to x'$", fontsize=8.5)
    arrows(axs[1], proj(rays @ ex["R"].T), "#4fc3ff")
    mark(axs[1], ex["d"], "#1f77b4", "$d$", 30)
    axs[1].set_title("(б) минус точный поворот $R$", fontsize=8.5)
    arrows(axs[2], proj(rays @ ex["Rg"].T), "#ff5a4f")
    mark(axs[2], ex["d"], "#1f77b4", "$d$", -75)
    mark(axs[2], ex["d_hat"], "#d62728", r"$\hat d$", 30)
    axs[2].set_title("(в) минус поворот гироскопа $R_g$", fontsize=8.5)
    finish(fig, "problem")


def intervals(w):
    # The start frames match, but point tracks and the simulated error axes can change.
    pairs = (w[w.bias == .5].set_index(["traj", "k0", "T"])[["lsq", "tau"]]
             .unstack().dropna())
    med = pairs.lsq.median().sort_index()
    print("Matched starts:", len(pairs), "\n", pairs.median())
    fig, ax = axes()
    t = med.index.to_numpy()
    rel_dir = 100 * med.values / med.values[-1]
    rel_rot = 100 * t / t[-1]
    ax.plot(t, rel_dir, "o-", color=ORANGE, label="Ошибка направления (медиана)")
    ax.plot(t, rel_rot, "s--", color=BLUE, label="Ошибка поворота")
    ax.annotate(f"{ru(round(rel_dir[0]))}%", (t[0], rel_dir[0]), xytext=(-8, 6),
                textcoords="offset points", ha="right", color=ORANGE)
    ax.annotate(f"{ru(round(rel_rot[0]))}%", (t[0], rel_rot[0]), xytext=(-8, -4),
                textcoords="offset points", ha="right", va="top", color=BLUE)
    ax.set(xlabel="Интервал между кадрами, с", ylabel="Ошибка, % от значения при 0,8 с",
           xlim=(0, .85), ylim=(0, 110), xticks=np.arange(0, .81, .2),
           yticks=np.arange(0, 101, 25))
    ax.legend(loc="lower right")
    finish(fig, "frame_interval")


def forecasts(w):
    """Fit the scale and the conditional median without any rows of the held-out flight."""
    z = w[w.bias > 0].dropna(subset=["lsq", "lin", "tau"]).copy()
    assert (z.lsq > 0).all() and (z.tau > 0).all()
    z["scale"] = z.lsq / (z.tau * z.bias)
    for traj in z.traj.unique():
        test = z.traj == traj
        train = z[~test]
        z.loc[test, "k"] = train.loc[train.bias >= .5, "scale"].median()
        baseline = train.groupby(["T", "bias"]).lsq.median().rename("baseline")
        z.loc[test, "baseline"] = z.loc[test, ["T", "bias"]].join(baseline, on=["T", "bias"]).baseline
    z["rule"] = z.k * z.tau * z.bias
    pred = z[["baseline", "rule", "lin"]]
    assert pred.notna().all().all()
    error = (pred.div(z.lsq, axis=0) - 1).abs() * 100
    print("Scale range", z.k.min(), z.k.max())
    print("Median absolute relative error (%)", len(z), error.median())
    print(error.groupby(z.bias).median())
    print("Bias >= 0.5:", (z.bias >= .5).sum(), error[z.bias >= .5].median())
    print("By trajectory:", error.groupby(z.traj).median())
    return z


def scene(z):
    data = z[(z["T"] == .4) & (z.bias == .5)]
    groups = data.groupby(pd.qcut(data.tau, 5), observed=True)
    s = groups[["tau", "lsq", "lin", "rule"]].median()
    q1, q3 = groups.lsq.quantile(.25), groups.lsq.quantile(.75)
    print("Scene quintiles:", s.assign(n=groups.size(), q1=q1.values, q3=q3.values).to_string())
    fig, ax = axes()
    x = s.tau.to_numpy()
    ax.plot(x, s.lin, "-", color=BLUE, lw=1.4)
    ax.plot(x, s.lsq, "o", color=ORANGE, ms=5, zorder=3)
    ax.text(x[-1] + .1, s.lin.iloc[-1] - .08, "прогноз\nпо точкам\nсцены (2),\nбез подгонки", color=BLUE, fontsize=8, va="top")
    ax.text(x[0] - .15, s.lsq.iloc[0] + .02, "измерено", color=ORANGE, fontsize=8.5, ha="right", va="center")
    ax.set(xlabel=r"Расстояние до сцены / скорость $\tau$, с",
           ylabel="Ошибка направления, °",
           xlim=(0, 6.9), ylim=(0, 2.5), xticks=np.arange(0, 7), yticks=np.arange(0, 2.6, .5))
    ax.text(.99, .04, "сцена далеко, движение медленное →", transform=ax.transAxes,
            fontsize=8, color="#666666", ha="right")
    ax.text(.17, .04, "← сцена близко,\n    движение быстрое", transform=ax.transAxes,
            fontsize=8, color="#666666")
    finish(fig, "scene_distance")


def comparison(w):
    data = w[(w["T"] == .4) & (w.bias <= .5)]
    wide = data.pivot(index=["traj", "k0"], columns="bias", values=["lsq", "A_err", "ransac"]).dropna()
    med = wide.median().unstack()
    print("Matched estimates:", len(wide), "\n", med)
    fig, ax = axes()
    x = med.columns.to_numpy(dtype=float)
    ax.plot(x, med.loc["lsq"], "o-", color=ORANGE, label="Камера + гироскоп")
    ax.plot(x, med.loc["A_err"], "s--", color=BLUE, label="Только камера")
    real = json.loads((DATA / "real_gyro.json").read_text())["stationary_mean_norm_deg_s"]
    ax.axvline(real, color="#222222", lw=.9, ls=":")
    ax.text(real - .01, .05, f"реальный гироскоп\nв покое: {ru(round(real, 2))} °/с",
            ha="right", va="bottom", fontsize=8)
    ax.annotate("с гироскопом уже хуже", (x[1], med.loc["lsq"].iloc[1]), xytext=(.27, .36),
                textcoords="data", fontsize=8,
                arrowprops=dict(arrowstyle="-", color="#555555", lw=.7))
    ax.set(xlabel="Смещение гироскопа, °/с", ylabel="Ошибка направления, °",
           xlim=(-.015, .62), ylim=(0, 1.1), xticks=x,
           yticks=np.arange(0, 1.01, .2))
    ax.legend(loc="upper left")
    finish(fig, "camera_comparison")


def compensation(q=.02, seed=0, window=150):
    """Direction error over the 20-min drifting sequence, before and after the bias correction."""
    d = pd.read_csv(DATA / "midair_drift.csv.gz")
    meta = json.loads((DATA / "midair_drift_meta.json").read_text())
    tau = meta["sigma_m_deg_s"] * np.sqrt(meta["dt"]) / q
    grid = np.array([float(c[1:]) for c in d if c.startswith("C") and not c.startswith("bias")])
    col = f"C{grid[np.argmin(abs(grid - tau))]:g}"
    g = d[(d.q == q) & (d.seed == seed)].sort_values("t")
    t = g.t.to_numpy() / 60
    roll = lambda v: v.rolling(window, center=True, min_periods=window // 3).median()
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: ru(v))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.5, 3.0), sharex=True, layout="constrained",
                                 gridspec_kw=dict(height_ratios=[1, 1.4]))
    err = "bias_err_" + col
    a1.plot(t, roll(g.bias_true), color=ORANGE)
    a1.plot(t, roll(g[err]), color=BLUE)
    a1.set(ylabel="Смещение\nгироскопа, °/с", ylim=(0, 1.75), yticks=[0, .5, 1, 1.5])
    a1.text(.3, 1.25, "без компенсации", color=ORANGE, fontsize=8.5)
    a1.text(3, .28, "с компенсацией: остаток $\\|b-\\hat b\\|$", color=BLUE, fontsize=8.5)
    a2.plot(t, roll(g.B), color=ORANGE)
    a2.plot(t, roll(g[col]), color=BLUE)
    a2.set(xlabel="Время, мин", ylabel="Ошибка\nнаправления, °", xlim=(0, 20),
           ylim=(0, None), xticks=np.arange(0, 21, 5))
    mb, mc = g.B.median(), g[col].median()
    a2.set_ylim(0, 7.2)
    a2.text(.3, 6.3, f"без компенсации: медиана {ru(round(mb, 1))}°", color=ORANGE, fontsize=8.5)
    a2.text(.3, 5.3, f"с компенсацией: медиана {ru(round(mc, 1))}°", color=BLUE, fontsize=8.5)
    for a in (a1, a2):
        a.xaxis.set_major_formatter(fmt); a.yaxis.set_major_formatter(fmt)
    print("Compensation figure:", col, g.B.median(), g[col].median())
    finish(fig, "compensation")


def checks():
    d = pd.read_csv(DATA / "midair_drift.csv.gz")
    meta = json.loads((DATA / "midair_drift_meta.json").read_text())
    for q, g in d[d.t >= 60].groupby("q"):
        grid = np.array([float(c[1:]) for c in g if c.startswith("C")])
        tau = meta["sigma_m_deg_s"] * np.sqrt(meta["dt"]) / q if q else np.inf
        chosen = grid[np.argmin(abs(grid - tau))] if q else 50
        valid = g[["B", f"C{chosen:g}"]].dropna()
        print("Medians per seed:", valid.groupby(g.seed).median())
        print("Drift:", q, "tau:", tau, chosen, "pairs:", len(valid), valid.quantile([.5, .9]))
    f = pd.read_csv(DATA / "real_flight_pairs.csv")
    print("Real flight:", len(f), f[["tau", "B_vs_A", "lin"]].median(),
          f[["B_vs_A", "lin"]].corr(method="spearman").iloc[0, 1])
    print("Stationary bias:", json.loads((DATA / "real_gyro.json").read_text())["stationary_mean_norm_deg_s"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    windows = pd.concat([pd.read_csv(p) for p in sorted((DATA / "midair_windows").glob("*.csv.gz"))],
                        ignore_index=True)
    print("Pairs:", (windows.bias == 0).sum(), "trajectories:", windows.traj.nunique())
    gyro_bias()
    problem()
    intervals(windows)
    scene(forecasts(windows))
    comparison(windows)
    compensation()
    checks()

