"""H1–H2, прежний протокол: репликация на экспериментах «Ленты» и МегаФона.

Запуск: ``python scripts/15_h5_replication.py [lenta|megafon]`` (по умолчанию оба).

Chunked mode for a machine with little memory: ``--fold k`` computes only fold k and saves its
scores to data/interim/uplift_cache/<name>/; a later run without ``--fold`` reuses the saved folds
(and computes any missing ones) and writes the tables. An interrupted run resumes from the cache.

Результаты: reports/results/h5_<имя>_{summary,balance,ranking,paired,profit_splits,curves}.csv
"""

from __future__ import annotations

import argparse

from geomag.config import load_config
from geomag.datasets import lenta_data, megafon_data
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.uplift import lgbm_params, model_features, out_of_fold_scores, run_experiment

LOADERS = {"lenta": lenta_data, "megafon": megafon_data}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", choices=list(LOADERS), help="по умолчанию — все")
    parser.add_argument("--fold", type=int, help="compute and cache only this CV fold")
    args = parser.parse_args()
    cfg = load_config()
    up = cfg["uplift"]
    for name in args.names or list(LOADERS):
        x, t, y = LOADERS[name]()
        cache = get_paths().interim / "uplift_cache" / name
        if args.fold is not None:
            out_of_fold_scores(
                model_features(x, up[name]),
                t,
                y,
                lgbm_params(up[name]["learning"], up["seed"]),
                up["folds"],
                up["seed"],
                on_fold=lambda k, name=name: print(f"{name}: фолд {k} сохранён", flush=True),
                cache_dir=cache,
                only_fold=args.fold,
            )
            continue
        out = run_experiment(
            x,
            t,
            y,
            cfg["uplift"][name],
            cfg["uplift"]["folds"],
            cfg["uplift"]["seed"],
            on_fold=lambda k, name=name: print(f"{name}: фолд {k} готов", flush=True),
            cache_dir=cache,
        )
        for table_name, table in out.items():
            save_table(
                table,
                f"h5_{name}_{table_name}",
                decimals={"paired": 5, "profit_splits": 5, "summary": 6}.get(table_name, 4),
            )
        print(out["summary"].round(4).to_string())
        print(out["ranking"].round(4).to_string())
        print(out["paired"].round(5).to_string())
        print(out["profit_splits"].round(5).to_string())


if __name__ == "__main__":
    main()
