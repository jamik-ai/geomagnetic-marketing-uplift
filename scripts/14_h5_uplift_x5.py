"""H1–H2, прежний протокол: uplift-таргетинг на рандомизированном эксперименте X5 RetailHero.

Результаты: reports/results/h5_x5_{summary,balance,ranking,paired,profit_splits,curves}.csv
"""

from __future__ import annotations

import argparse

from geomag.config import load_config
from geomag.datasets import x5_uplift_data
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.uplift import lgbm_params, out_of_fold_scores, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, help="compute and cache only this CV fold")
    args = parser.parse_args()
    cfg = load_config()
    up = cfg["uplift"]
    cache = get_paths().interim / "uplift_cache" / "x5"
    x, t, y = x5_uplift_data()
    if args.fold is not None:
        out_of_fold_scores(
            x,
            t,
            y,
            lgbm_params(up["x5"]["learning"], up["seed"]),
            up["folds"],
            up["seed"],
            on_fold=lambda k: print(f"фолд {k} сохранён", flush=True),
            cache_dir=cache,
            only_fold=args.fold,
        )
        return
    out = run_experiment(
        x,
        t,
        y,
        cfg["uplift"]["x5"],
        cfg["uplift"]["folds"],
        cfg["uplift"]["seed"],
        on_fold=lambda k: print(f"фолд {k} готов", flush=True),
        cache_dir=cache,
    )
    for name, table in out.items():
        save_table(
            table,
            f"h5_x5_{name}",
            decimals={"paired": 5, "profit_splits": 5, "summary": 6}.get(name, 4),
        )
    print(out["summary"].round(4).to_string())
    print(out["ranking"].round(4).to_string())
    print(out["paired"].round(5).to_string())
    print(out["profit_splits"].round(5).to_string())


if __name__ == "__main__":
    main()
