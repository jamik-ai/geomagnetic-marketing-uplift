"""H5, репликация на экспериментах «Ленты» и МегаФона.

Запуск: ``python scripts/15_h5_replication.py [lenta|megafon]`` (по умолчанию оба).

Результаты: reports/results/h5_<имя>_{summary,balance,ranking,profit,profit_splits,curves}.csv
"""

from __future__ import annotations

import argparse

from geomag.config import load_config
from geomag.datasets import lenta_data, megafon_data
from geomag.io import save_table
from geomag.uplift import run_experiment

LOADERS = {"lenta": lenta_data, "megafon": megafon_data}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", choices=list(LOADERS), help="по умолчанию — все")
    args = parser.parse_args()
    cfg = load_config()
    for name in args.names or list(LOADERS):
        x, t, y = LOADERS[name]()
        out = run_experiment(
            x,
            t,
            y,
            cfg["uplift"][name],
            cfg["uplift"]["folds"],
            cfg["uplift"]["seed"],
            on_fold=lambda k, name=name: print(f"{name}: фолд {k} готов", flush=True),
        )
        for table_name, table in out.items():
            save_table(
                table,
                f"h5_{name}_{table_name}",
                decimals={"profit": 5, "profit_splits": 5, "summary": 6}.get(table_name, 4),
            )
        print(out["summary"].round(4).to_string())
        print(out["ranking"].round(4).to_string())
        print(out["profit"].round(5).to_string())
        print(out["profit_splits"].round(5).to_string())


if __name__ == "__main__":
    main()
