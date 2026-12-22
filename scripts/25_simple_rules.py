"""H5: do uplift models beat the simple targeting rules used in practice?

Rules, each contacting the first ``PHI`` share of customers:

* ``likely_buyers``: highest predicted purchase probability without the mailing (response model);
* ``unlikely_buyers``: the same score, lowest first;
* ``rare_buyers`` (X5): fewest receipts in the history, no model at all.

The purchase model is trained on control customers out of fold. The uplift learner is chosen on one
half of the customers and compared with the rules on the other; intervals come from a customer
bootstrap that repeats the split and the choice.

Result: reports/results/h5_simple_rules.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from geomag.config import load_config
from geomag.datasets import lenta_data, x5_uplift_data
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.protocol import RankedArms
from geomag.uplift import half_split, lgbm_params, model_features, out_of_fold_scores

PHI, N_BOOT = 0.3, 300
LOADERS = {"x5": x5_uplift_data, "lenta": lenta_data}


def purchase_probability(x, t, y, params, folds, seed) -> np.ndarray:
    """Out-of-fold P(purchase | X) without the mailing."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold

    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, t * 2 + y):
        control = tr[t[tr] == 0]
        model = lgb.LGBMClassifier(**params).fit(x.iloc[control], y[control])
        out[te] = model.predict_proba(x.iloc[te])[:, 1]
    return out


def compare(name: str, cfg: dict) -> pd.DataFrame:
    up = cfg["uplift"]
    x, t, y = LOADERS[name]()
    x = model_features(x, up[name])
    params = lgbm_params(up[name]["learning"], up["seed"])
    cache = get_paths().interim / "uplift_cache" / name
    scores = out_of_fold_scores(x, t, y, params, up["folds"], up["seed"], cache_dir=cache)
    probability = purchase_probability(x, t, y, params, up["folds"], up["seed"])
    rules = {"likely_buyers": probability, "unlikely_buyers": -probability}
    if name == "x5":
        noise = np.random.default_rng(up["seed"]).random(len(y))  # breaks ties at random
        rules["rare_buyers"] = -(x.n_rec.to_numpy() + noise)
    del x
    n, ate = len(y), y[t == 1].mean() - y[t == 0].mean()
    learners = [RankedArms(s, t, y) for s in scores.values()]
    rule_arms = {k: RankedArms(s, t, y) for k, s in rules.items()}
    rng = np.random.default_rng(up["seed"] + 25)

    def run(resample: bool) -> dict[str, float]:
        sel, ev = half_split(n, rng)
        if resample:
            sel, ev = rng.choice(sel, len(sel)), rng.choice(ev, len(ev))
        w_sel, w_ev = np.bincount(sel, minlength=n), np.bincount(ev, minlength=n)
        best = max(learners, key=lambda a: a.evaluate(w_sel, PHI)[0])
        out = {"uplift_model": best.evaluate(w_ev, PHI)[1]}
        out |= {k: a.evaluate(w_ev, PHI)[1] for k, a in rule_arms.items()}
        # share of the mass-mailing effect: IG(phi) / ATE = D / ATE + phi
        ate_ev = np.average(y[t == 1], weights=w_ev[t == 1]) - np.average(
            y[t == 0], weights=w_ev[t == 0]
        )
        return {k: v / ate_ev + PHI for k, v in out.items()}

    point = pd.DataFrame([run(False) for _ in range(100)]).median()
    boot = pd.DataFrame([run(True) for _ in range(N_BOOT)])
    rows = []
    for rule in boot.columns:
        difference = boot.uplift_model - boot[rule]
        rows.append(
            {
                "dataset": name,
                "rule": rule,
                "ate": ate,
                "share_of_effect_at_30": point[rule],
                "ci_lo": boot[rule].quantile(0.025),
                "ci_hi": boot[rule].quantile(0.975),
                "model_minus_rule": point.uplift_model - point[rule],
                "diff_ci_lo": difference.quantile(0.025),
                "diff_ci_hi": difference.quantile(0.975),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cfg = load_config()
    table = pd.concat([compare(name, cfg) for name in LOADERS], ignore_index=True)
    save_table(table, "h5_simple_rules", decimals=4)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
