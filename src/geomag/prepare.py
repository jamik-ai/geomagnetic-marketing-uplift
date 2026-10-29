"""Подготовка данных: построчные исходные файлы -> компактные суточные ряды.

Функции читают тяжёлые исходные файлы чанками и возвращают агрегаты; сами данные в репозитории
не хранятся (см. ``data/README.md``).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- X5 RetailHero

X5_COLUMNS = [
    "client_id",
    "transaction_id",
    "transaction_datetime",
    "purchase_sum",
    "store_id",
    "product_id",
    "product_quantity",
    "trn_sum_from_iss",
]


def x5_receipts(purchases_csv_gz: str | Path, chunksize: int = 4_000_000) -> pd.DataFrame:
    """Строки чеков (по товарам) -> одна строка на чек: клиент, время, сумма, магазин, позиции."""
    parts = []
    for chunk in pd.read_csv(purchases_csv_gz, usecols=X5_COLUMNS, chunksize=chunksize):
        grouped = chunk.groupby("transaction_id", sort=False).agg(
            client_id=("client_id", "first"),
            dt=("transaction_datetime", "first"),
            total=("purchase_sum", "first"),
            store=("store_id", "first"),
            n_lines=("product_id", "size"),
            n_items=("product_quantity", "sum"),
        )
        parts.append(grouped.reset_index())
    receipts = (
        pd.concat(parts)
        .groupby("transaction_id", as_index=False)  # чек мог попасть на границу чанков
        .agg(
            client_id=("client_id", "first"),
            dt=("dt", "first"),
            total=("total", "first"),
            store=("store", "first"),
            n_lines=("n_lines", "sum"),
            n_items=("n_items", "sum"),
        )
    )
    receipts["dt"] = pd.to_datetime(receipts.dt)
    receipts["date"] = receipts.dt.dt.normalize()
    return receipts


def x5_daily(receipts: pd.DataFrame) -> pd.DataFrame:
    """Суточные показатели сети: число чеков, клиентов, выручка, средний и медианный чек."""
    return receipts.groupby("date").agg(
        receipts=("transaction_id", "size"),
        clients=("client_id", "nunique"),
        revenue=("total", "sum"),
        mean_check=("total", "mean"),
        median_check=("total", "median"),
        mean_items=("n_items", "mean"),
        stores=("store", "nunique"),
    )


# ----------------------------------------------------------------------------- MTS Kion


def kion_daily(interactions_csv: str | Path, winsor_quantile: float = 0.99) -> pd.DataFrame:
    """Суточные показатели Kion: просмотры, пользователи, часы просмотра и их варианты.

    ``hours_w`` — часы при длительностях, обрезанных сверху на квантиле ``winsor_quantile``;
    ``med_dur`` — медианная длительность просмотра (секунды); ``mean_pct`` — средний
    процент досмотра.
    """
    k = pd.read_csv(interactions_csv, parse_dates=["last_watch_dt"])
    cap = k.total_dur.quantile(winsor_quantile)
    k["dur_w"] = k.total_dur.clip(upper=cap)
    daily = k.groupby("last_watch_dt").agg(
        views=("item_id", "size"),
        users=("user_id", "nunique"),
        hours=("total_dur", lambda s: s.sum() / 3600),
        hours_w=("dur_w", lambda s: s.sum() / 3600),
        med_dur=("total_dur", "median"),
        mean_pct=("watched_pct", "mean"),
    )
    daily.index.name = "date"
    return daily


# ----------------------------------------------------------------------------- банк


def bank_daily_mcc(transactions_csv: str | Path, chunksize: int = 3_000_000) -> pd.DataFrame:
    """Транзакции -> число операций и сумма по парам (дата, MCC).

    Ожидаются столбцы ``date`` (ГГГГ-ММ-ДД), ``amt`` и ``mcc``; прочие не читаются.
    """
    parts = []
    for chunk in pd.read_csv(transactions_csv, usecols=["date", "amt", "mcc"], chunksize=chunksize):
        parts.append(
            chunk.groupby(["date", "mcc"]).agg(n=("amt", "size"), amt=("amt", "sum")).reset_index()
        )
    out = pd.concat(parts).groupby(["date", "mcc"], as_index=False).sum()
    out["date"] = pd.to_datetime(out["date"])
    return out


def channel_series(
    daily_mcc: pd.DataFrame, codes: Iterable[int], dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Суточный ряд канала: число операций ``n``, сумма ``amt`` и средний чек ``ticket``."""
    s = (
        daily_mcc[daily_mcc.mcc.isin(list(codes))]
        .groupby("date")
        .agg(n=("n", "sum"), amt=("amt", "sum"))
        .reindex(dates)
        .fillna(0)
    )
    s["ticket"] = s.amt / s.n.replace(0, np.nan)
    return s
