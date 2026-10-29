"""Чтение и запись таблиц результатов (reports/results/*.csv)."""

from __future__ import annotations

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
