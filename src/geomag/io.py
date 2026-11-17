"""Чтение и запись таблиц результатов (reports/results/*.csv)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from .paths import get_paths


def save_table(df: pd.DataFrame, name: str, decimals: int | None = 3, index: bool = False) -> Path:
    """Записать таблицу в каталог результатов, округлив числа до ``decimals`` знаков."""
    out_dir = get_paths().results
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    (df.round(decimals) if decimals is not None else df).to_csv(path, index=index)
    return path


def read_table(name: str, **kwargs) -> pd.DataFrame:
    """Прочитать таблицу результатов по имени без расширения."""
    return pd.read_csv(get_paths().results / f"{name}.csv", **kwargs)


def keep_previous_rows(
    df: pd.DataFrame, name: str, keep: Callable[[pd.DataFrame], pd.Series]
) -> pd.DataFrame:
    """Добавить в начало ``df`` строки прежней таблицы ``name``, отобранные ``keep``.

    Нужно, когда часть расчёта недоступна (нет закрытых банковских данных): прежние банковские
    строки сохраняются, а строки по открытым данным пересчитываются.
    """
    path = get_paths().results / f"{name}.csv"
    if not path.exists():
        return df
    old = pd.read_csv(path)
    return pd.concat([old[keep(old)], df], ignore_index=True)
