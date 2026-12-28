"""The audited protocol and its ablation on the real mailings (X5, Lenta).

Feature sets:

* ``all``: every column of the published data (X5: including redemptions after the mailing);
* ``excluded``: without the features known to leak the assignment (the set used in the report);
* ``audited``: without every feature flagged by ``geomag.protocol.audit_features``.

``--fold k`` with ``--dataset`` and ``--features`` trains one fold in its own process (memory);
a run without arguments writes the table from the cached scores.

Result: reports/results/protocol_real.csv
"""

from __future__ import annotations

import argparse

import pandas as pd

from geomag.config import load_config
from geomag.datasets import lenta_data, x5_uplift_data
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.protocol import audit_features, claims
from geomag.uplift import balance_table, lgbm_params, model_features, out_of_fold_scores

FEATURES = ("all", "excluded", "audited")


def load(name: str, features: str, cfg: dict):
    if name == "x5":
        x, t, y = x5_uplift_data(late_redemptions=features == "all")
    else:
        x, t, y = lenta_data()
    if features != "all":
        x = model_features(x, cfg["uplift"][name])
    if features == "audited":
        x = x.drop(columns=audit_features(x, t, missing=False))
    return x, t, y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("x5", "lenta"))
    parser.add_argument("--features", choices=FEATURES)
    parser.add_argument("--fold", type=int)
    args = parser.parse_args()
    cfg = load_config()
    up = cfg["uplift"]
    rows = []
    for name in [args.dataset] if args.dataset else ["x5", "lenta"]:
        for features in [args.features] if args.features else FEATURES:
            x, t, y = load(name, features, cfg)
            scores = out_of_fold_scores(
                x,
                t,
                y,
                lgbm_params(up[name]["learning"], up["seed"]),
                up["folds"],
                up["seed"],
                cache_dir=get_paths().interim / "uplift_cache" / name,
                only_fold=args.fold,
            )
            if args.fold is not None:
                continue
            z = balance_table(x, t).z.abs()
            table = claims(scores, t, y, seed=up["seed"])
            ate = y[t == 1].mean() - y[t == 0].mean()
            rows.append(
                table.assign(
                    dataset=name,
                    features=features,
                    n_features=x.shape[1],
                    max_abs_z=z.max(),
                    share_of_effect_at_30=table.gain / ate + 0.3,
                )
            )
            del x, scores
    if rows and not (args.dataset or args.features):
        out = pd.concat(rows, ignore_index=True)
        save_table(out, "protocol_real", decimals=5)
        print(out.round(4).to_string())


if __name__ == "__main__":
    main()
