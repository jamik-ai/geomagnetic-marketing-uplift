"""Kion viewing time: shape of the storm-effect distributions (KDE) and what the +6.9 % rests on.

Exploratory, run after the main results were seen. Densities: within-month permutation null,
simulated AR(1) null, moving-block bootstrap of the estimate, and detrended days (storm vs quiet).
Sensitivity: trend flexibility, storm episodes left out one at a time.

Outcome check: every Kion outcome gets the permutation p, the AR(1)-calibrated p, Holm across the
outcomes, and a shift placebo (storm series shifted circularly by 7-60 days either way, which keeps
storm clustering but breaks the dates).

Results: reports/results/kion_density.csv, kion_sensitivity.csv, kion_outcomes.csv,
reports/figures/summary_kion.png
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, skew
from statsmodels.stats.multitest import multipletests

from geomag import plotting as P
from geomag.config import load_config
from geomag.datasets import load_short_series
from geomag.inference import block_permutation_distribution, daily_design, residualizer
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.power import estimate_noise, monte_carlo_null, monte_carlo_p

BLOCK, N_BOOT = 14, 5000


def main() -> None:
    cfg = load_config()
    inf = cfg["inference"]
    weather = inf["weather_controls"]
    df = load_short_series(cfg)["Kion"].dropna(subset=["storm", *weather])
    y = np.log(df.hours.to_numpy(float))
    storm = df.storm.to_numpy(float)
    _, ctrl = daily_design(df, inf["spline_df"]["kion"], weather)
    months = df.index.to_period("M")
    obs, perm = block_permutation_distribution(
        y, storm, ctrl, months, 0, inf["n_permutations"], inf["seed"]
    )
    p_perm = (1 + np.sum(np.abs(perm) >= abs(obs))) / (len(perm) + 1)
    noise = estimate_noise(y, storm, ctrl, inf["hac_maxlags"]["kion"])
    null = monte_carlo_null(storm, ctrl, noise, n_rep=20000, seed=inf["seed"])

    # moving-block bootstrap of residuals, design fixed (keeps serial correlation)
    q = residualizer(ctrl)
    ts, ty = storm - q @ (q.T @ storm), y - q @ (q.T @ y)
    resid = ty - obs * ts
    rng = np.random.default_rng(inf["seed"])
    n = len(y)
    starts = rng.integers(0, n - BLOCK + 1, (N_BOOT, n // BLOCK + 1))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :n]
    e = resid[idx] - resid[idx].mean(axis=1, keepdims=True)
    boot = obs + ((e - (e @ q) @ q.T) @ ts) / (ts @ ts)
    rows = [
        (name, d.mean(), d.std(), *np.percentile(d, [2.5, 50, 97.5]), skew(d), p)
        for name, d, p in (
            ("permutation null", perm, p_perm),
            ("AR(1) simulated null", null, monte_carlo_p(obs, null)),
            ("block bootstrap", boot, np.nan),
        )
    ]
    dens = pd.DataFrame(rows, columns=["dist", "mean", "sd", "p025", "p50", "p975", "skew", "p"])
    for c in ("mean", "sd", "p025", "p50", "p975"):
        dens[c] *= 100
    save_table(dens, "kion_density", decimals=4)

    def estimate(keep, spline_df, s=storm):
        _, c = daily_design(df, spline_df, weather)
        est, dist = block_permutation_distribution(
            y[keep], s[keep], c[keep], months[keep], 0, 4999, inf["seed"]
        )
        return 100 * est, (1 + np.sum(np.abs(dist) >= abs(est))) / (len(dist) + 1)

    everything = np.ones(n, dtype=bool)
    sens = [
        (f"trend df={k}", *estimate(everything, k), int(storm.sum()))
        for k in (4, 6, 8, 10, 12, 14, 16, 18, 20, 24)
    ]
    episode = np.cumsum(np.diff(np.r_[0, storm]) == 1) * storm
    for j in range(1, int(episode.max()) + 1):
        keep = episode != j
        est, p = estimate(keep, inf["spline_df"]["kion"])
        sens.append(
            (
                f"without episode {df.index[episode == j][0]:%Y-%m-%d}",
                est,
                p,
                int(storm[keep].sum()),
            )
        )
    sens = pd.DataFrame(sens, columns=["spec", "beta_pct", "p_perm", "storm_days"])
    save_table(sens, "kion_sensitivity", decimals=4)
    print(dens.round(3).to_string())
    print(sens.round(3).to_string())

    outcomes_check(df, ctrl, storm, months, inf)

    P.apply_style()
    P.plt.rcParams.update({"font.size": 12, "savefig.dpi": 200})
    fig, axes = P.plt.subplots(2, 2, figsize=(11, 7.6))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.1, hspace=0.5, wspace=0.2)

    ax = axes[0, 0]
    ax.plot(df.index, df.hours / 1000, color=P.MUTED, lw=1.4)
    ax.plot(df.index[storm == 1], df.hours[storm == 1] / 1000, "o", color=P.BLUE, ms=6)
    ax.set_title("Часы просмотра, тыс. в сутки (точки — активные дни)", loc="left")
    ax.xaxis.set_major_formatter(P.mpl.dates.DateFormatter("%m.%Y"))
    ax.xaxis.set_major_locator(P.mpl.dates.MonthLocator(interval=2))

    ax = axes[0, 1]
    adj = 100 * (resid + obs * storm)
    grid = np.linspace(adj.min() - 15, adj.max() + 15, 400)
    for mask, color in ((storm == 0, P.MUTED), (storm == 1, P.BLUE)):
        ax.plot(grid, gaussian_kde(adj[mask])(grid), color=color, lw=2.4)
        ax.axvline(np.median(adj[mask]), color=color, lw=1, ls="--")
        ax.plot(
            adj[mask],
            np.full(mask.sum(), -0.001 if color == P.BLUE else -0.002),
            "|",
            color=color,
            ms=7,
        )
    ax.set_title("Отклонение дня от тренда, %: активные (синий) и спокойные", loc="left")
    ax.set_yticks([])

    ax = axes[1, 0]
    grid = np.linspace(-18, 24, 500)
    for d, color in ((perm, P.MUTED), (null, P.ORANGE), (boot, P.BLUE)):
        ax.plot(grid, gaussian_kde(100 * d)(grid), color=color, lw=2.4)
    ax.axvline(100 * obs, color=P.INK, lw=1.2, ls="--")
    ax.text(100 * obs + 0.4, ax.get_ylim()[1] * 0.95, f"{P.ru_number(100 * obs)} %", va="top")
    handles = [
        P.Line2D([], [], color=P.MUTED, lw=2.4, label="нет эффекта: перестановки"),
        P.Line2D([], [], color=P.ORANGE, lw=2.4, label="нет эффекта: AR(1)"),
        P.Line2D([], [], color=P.BLUE, lw=2.4, label="оценка: бутстреп"),
    ]
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(handles=handles, loc="upper left", fontsize=9.5, frameon=False)
    ax.set_title("Плотность оценки эффекта, % (KDE)", loc="left")
    ax.set_yticks([])

    ax = axes[1, 1]
    trend = sens[sens.spec.str.startswith("trend")]
    k = trend.spec.str.extract(r"(\d+)")[0].astype(int)
    ax.plot(k, trend.beta_pct, color=P.BLUE, lw=2, zorder=2)
    P._point(ax, k, trend.beta_pct, color=P.BLUE, size=8)
    ax.axhline(0, color=P.INK_2, lw=1)
    ax.axvline(inf["spline_df"]["kion"], color=P.AXIS, lw=1)
    ax.set_title("Оценка, %, в зависимости от гибкости тренда (df)", loc="left")
    fig.text(
        0.02,
        0.97,
        "Kion: что стоит за +6,9 % времени просмотра",
        fontsize=18,
        weight="bold",
        va="top",
    )
    P._save(fig, get_paths().figures / "summary_kion.png")


OUTCOMES = {
    "hours": "время просмотра",
    "views": "просмотры",
    "users": "пользователи",
    "med_dur": "медианная длительность просмотра",
    "mean_pct": "средняя доля досмотра",
}
SHIFTS = [k for k in range(-60, 61) if abs(k) >= 7]


def outcomes_check(df, ctrl, storm, months, inf) -> None:
    rows = []
    for col, label in OUTCOMES.items():
        v = df[col].to_numpy(float)
        y = np.log(v) if col != "mean_pct" else v / v.mean()
        for drop_spike in (False, True):
            keep = np.ones(len(y), dtype=bool)
            if drop_spike:
                keep &= df.index.strftime("%m-%d") != "06-16"
            yk, sk, ck, mk = y[keep], storm[keep], ctrl[keep], months[keep]
            obs, dist = block_permutation_distribution(yk, sk, ck, mk, 0, 9999, inf["seed"])
            noise = estimate_noise(yk, sk, ck, inf["hac_maxlags"]["kion"])
            null = monte_carlo_null(sk, ck, noise, n_rep=20000, seed=inf["seed"])
            q = residualizer(ck)
            ty = yk - q @ (q.T @ yk)
            placebo = []
            for k in SHIFTS:
                s = np.roll(sk, k)
                ts = s - q @ (q.T @ s)
                placebo.append(ts @ ty / (ts @ ts))
            placebo = np.abs(np.array(placebo))
            rows.append(
                {
                    "outcome": label,
                    "sample": "без 16.06.2021" if drop_spike else "все дни",
                    "beta_pct": 100 * obs,
                    "p_perm": (1 + np.sum(np.abs(dist) >= abs(obs))) / (len(dist) + 1),
                    "p_mc": monte_carlo_p(obs, null),
                    "p_shift": (1 + np.sum(placebo >= abs(obs))) / (len(placebo) + 1),
                    "n_shifts": len(placebo),
                }
            )
    out = pd.DataFrame(rows)
    for sample in out["sample"].unique():
        m = out["sample"] == sample
        out.loc[m, "p_holm_mc"] = multipletests(out.loc[m, "p_mc"], method="holm")[1]
    save_table(out, "kion_outcomes", decimals=4)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
