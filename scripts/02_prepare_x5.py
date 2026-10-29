"""X5 RetailHero: строки покупок -> чеки (parquet) и суточные показатели сети.

Результат: data/interim/x5_receipts.parquet, data/processed/x5_daily.csv
"""

from __future__ import annotations

from geomag.paths import get_paths
from geomag.prepare import x5_daily, x5_receipts


def main() -> None:
    paths = get_paths()
    paths.ensure()
    receipts = x5_receipts(paths.raw / "x5" / "purchases.csv.gz")
    receipts.to_parquet(paths.interim / "x5_receipts.parquet")
    daily = x5_daily(receipts)
    daily.to_csv(paths.processed / "x5_daily.csv")
    print(
        f"чеков: {len(receipts):,}, клиентов: {receipts.client_id.nunique():,}, "
        f"период: {receipts.date.min().date()} – {receipts.date.max().date()}"
    )


if __name__ == "__main__":
    main()
