"""H5: uplift-таргетинг на рандомизированном эксперименте X5 RetailHero (200 039 клиентов).

Результаты: reports/results/h5_x5_{summary,balance,ranking,profit,profit_splits,curves}.csv
"""

from __future__ import annotations

from geomag.config import load_config
from geomag.datasets import x5_uplift_data
from geomag.io import save_table
from geomag.uplift import run_experiment


def main() -> None:
    cfg = load_config()
    x, t, y = x5_uplift_data()
    out = run_experiment(
        x,
        t,
        y,
        cfg["uplift"]["x5"],
        cfg["uplift"]["folds"],
        cfg["uplift"]["seed"],
        on_fold=lambda k: print(f"фолд {k} готов", flush=True),
    )
    for name, table in out.items():
        save_table(
            table,
            f"h5_x5_{name}",
            decimals={"profit": 5, "profit_splits": 5, "summary": 6}.get(name, 4),
        )
    print(out["summary"].round(4).to_string())
    print(out["ranking"].round(4).to_string())
    print(out["profit"].round(5).to_string())
    print(out["profit_splits"].round(5).to_string())


if __name__ == "__main__":
    main()
