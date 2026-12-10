"""H5 in depth: who responds to the mailing, whom it harms, and when targeting pays.

Uses the out-of-fold uplift scores cached by scripts 14/15 (run them, or their ``--fold`` mode,
first). Everything is evaluated honestly: over ``N_SPLITS`` random splits the best learner (by Qini)
and the coverage are chosen on one half of the customers and evaluated on the other half.

* held-out gain curve IG(phi)/ATE: median over the splits and a 95 % customer-bootstrap interval;
* deciles of predicted uplift on the evaluation half: observed uplift with its standard error,
  which shows the customers for whom the mailing lowers conversion;
* cost: gain of targeting over the better of mass mailing and no mailing, as a function of
  contact cost c / ATE (profit in units of the average effect);
* profile (X5): who is in the top 30 % and in the bottom 20 % by predicted uplift. Lenta has no
  profile: without the features that leak the assignment its models do not beat random targeting.

``p05``/``p95`` describe the spread over splits of the same customers; ``ci_lo``/``ci_hi`` come
from ``N_BOOT`` customer bootstrap replicates of the whole selection-evaluation procedure and are
the ones to use for inference.

Results: reports/results/uplift_{heldout_curves,deciles,cost,profile}.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklift.metrics import qini_auc_score

from geomag.config import load_config
from geomag.datasets import lenta_data, megafon_data, x5_uplift_data
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.uplift import (
    LEARNERS,
    gain_curve,
    half_split,
    lgbm_params,
    model_features,
    out_of_fold_scores,
)

N_SPLITS, N_BOOT = 100, 200
GRID = np.linspace(0.01, 1.0, 100)
COSTS = np.round(np.linspace(0.0, 1.5, 31), 3)  # c / ATE
LOADERS = {"x5": x5_uplift_data, "lenta": lenta_data, "megafon": megafon_data}
PROFILE = {
    "x5": {
        "age": "возраст",
        "tenure": "дней с выдачи карты",
        "never_redeemed": "ни разу не списывал баллы",
        "n_rec": "чеков за окно",
        "mean_check": "средний чек",
        "recency": "дней с последней покупки",
        "n_store": "число магазинов",
    },
}


def uplift_by_group(t, y, mask):
    tt, yy = t[mask], y[mask]
    a, b = yy[tt == 1], yy[tt == 0]
    return a.mean() - b.mean(), np.sqrt(a.var() / len(a) + b.var() / len(b))


def analyse(name: str, cfg: dict) -> dict[str, pd.DataFrame]:
    up = cfg["uplift"]
    x, t, y = LOADERS[name]()
    x = model_features(x, up[name])
    scores = out_of_fold_scores(
        x,
        t,
        y,
        lgbm_params(up[name]["learning"], up["seed"]),
        up["folds"],
        up["seed"],
        cache_dir=get_paths().interim / "uplift_cache" / name,
    )
    n = len(y)
    rng = np.random.default_rng(up["seed"] + 7)

    def evaluate(sel, ev):
        """Choose the learner and the coverage on ``sel``; gain curve and profit gain on ``ev``."""
        best = max(LEARNERS, key=lambda m: qini_auc_score(y[sel], scores[m][sel], t[sel]))
        ig_sel = gain_curve(scores[best][sel], t[sel], y[sel], GRID)
        ig_ev = gain_curve(scores[best][ev], t[ev], y[ev], GRID)
        ig_sel, ig_ev = ig_sel / ig_sel[-1], ig_ev / ig_ev[-1]
        # coverage chosen on the selection half for each cost, profit evaluated on the other half
        k = np.nanargmax(ig_sel[None, :] - COSTS[:, None] * GRID[None, :], axis=1)
        # baseline: the better of mailing everyone and mailing no one
        gain = (ig_ev[k] - COSTS * GRID[k]) - np.maximum(1 - COSTS, 0)
        return best, ig_ev, gain, GRID[k]

    runs = [evaluate(*half_split(n, rng)) for _ in range(N_SPLITS)]
    chosen = [r[0] for r in runs]
    curves, gains, phis = (np.array([r[i] for r in runs]) for i in (1, 2, 3))
    boot = []
    for _ in range(N_BOOT):
        sel, ev = half_split(n, rng)
        boot.append(evaluate(rng.choice(sel, len(sel)), rng.choice(ev, len(ev)))[1:3])
    curves_ci = np.nanpercentile([b[0] for b in boot], [2.5, 97.5], axis=0)
    gains_ci = np.percentile([b[1] for b in boot], [2.5, 97.5], axis=0)
    held = pd.DataFrame(
        {
            "dataset": name,
            "phi": GRID,
            "ig_over_ate_median": np.nanmedian(curves, 0),
            "p05": np.nanpercentile(curves, 5, 0),
            "p95": np.nanpercentile(curves, 95, 0),
            "ci_lo": curves_ci[0],
            "ci_hi": curves_ci[1],
        }
    )
    cost = pd.DataFrame(
        {
            "dataset": name,
            "c_over_ate": COSTS,
            "gain_median": np.median(gains, 0),
            "gain_p05": np.percentile(gains, 5, 0),
            "gain_p95": np.percentile(gains, 95, 0),
            "gain_ci_lo": gains_ci[0],
            "gain_ci_hi": gains_ci[1],
            "share_positive": (gains > 0).mean(0),
            "phi_median": np.median(phis, 0),
        }
    )
    model = pd.Series(chosen).value_counts()
    best = model.index[0]
    print(f"{name}: model chosen on the selection half: {model.to_dict()}")

    # deciles and profile on one evaluation half, model fixed as the most often chosen one
    sel, ev = half_split(n, np.random.default_rng(up["seed"] + 11))
    s = scores[best][ev]
    dec = pd.qcut(pd.Series(s).rank(method="first"), 10, labels=False).to_numpy()
    rows = []
    for d in range(10):
        u, se = uplift_by_group(t[ev], y[ev], dec == d)
        rows.append(
            {
                "dataset": name,
                "model": best,
                "decile": 10 - d,  # 1 = highest predicted uplift
                "n": int((dec == d).sum()),
                "uplift": u,
                "se": se,
                "ate": y[ev][t[ev] == 1].mean() - y[ev][t[ev] == 0].mean(),
            }
        )
    deciles = pd.DataFrame(rows).sort_values("decile")
    profile = pd.DataFrame()
    if name in PROFILE:
        xe = x.iloc[ev]
        top, bottom = dec >= 7, dec <= 1
        prof = []
        for col, label in PROFILE[name].items():
            v = pd.to_numeric(xe[col], errors="coerce").to_numpy(float)
            sd = np.nanstd(v)
            prof.append(
                {
                    "dataset": name,
                    "feature": label,
                    "top30_mean": np.nanmean(v[top]),
                    "middle_mean": np.nanmean(v[~top & ~bottom]),
                    "bottom20_mean": np.nanmean(v[bottom]),
                    "std_diff_top_vs_bottom": (np.nanmean(v[top]) - np.nanmean(v[bottom])) / sd,
                }
            )
        profile = pd.DataFrame(prof)
    held["model_most_chosen"] = best
    held["model_share"] = model.iloc[0] / N_SPLITS
    return {"heldout_curves": held, "deciles": deciles, "cost": cost, "profile": profile}


def main() -> None:
    cfg = load_config()
    out: dict[str, list[pd.DataFrame]] = {}
    for name in LOADERS:
        for key, table in analyse(name, cfg).items():
            out.setdefault(key, []).append(table)
    for key, tables in out.items():
        table = pd.concat(tables, ignore_index=True)
        save_table(table, f"uplift_{key}", decimals=5)
        with pd.option_context("display.width", 200):
            print(table.round(4).head(40).to_string())


if __name__ == "__main__":
    main()
