"""Банк: транзакции -> число операций и сумма по (дата, MCC).

Исходный файл закрытый (см. data/README.md): data/raw/bank/transact_18_22.csv
с полями client, card, date, amt, mcc, group, value.
Результат: data/interim/bank_daily_mcc.parquet
"""

from __future__ import annotations

from geomag.paths import get_paths
from geomag.prepare import bank_daily_mcc


def main() -> None:
    paths = get_paths()
    paths.ensure()
    src = paths.raw / "bank" / "transact_18_22.csv"
    if not src.exists():
        raise SystemExit(f"нет файла {src}: банковские данные закрытые, положите их вручную")
    daily = bank_daily_mcc(src)
    daily.to_parquet(paths.interim / "bank_daily_mcc.parquet")
    print(
        f"операций: {int(daily.n.sum()):,}, MCC: {daily.mcc.nunique()}, "
        f"период: {daily.date.min().date()} – {daily.date.max().date()}"
    )


if __name__ == "__main__":
    main()
