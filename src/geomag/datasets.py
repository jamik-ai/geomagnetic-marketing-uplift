"""Загрузчики подготовленных данных: суточный контекст, ряды X5/Kion/банка, признаки uplift."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .channels import get_channels
from .config import load_config, window
from .context import daily_kp, read_kp_3hourly
from .paths import get_paths
from .prepare import channel_series

# --------------------------------------------------------------------------- суточные ряды


def load_context() -> pd.DataFrame:
    """Суточный контекст (Kp, погода, календарь) из ``data/processed/context_daily.csv``."""
    path = get_paths().processed / "context_daily.csv"
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_storm_history(cfg: dict | None = None) -> pd.Series:
    """Индикатор бури с 1932 г. (сутки по местному времени): календари для плацебо-тестов."""
    storm = (cfg or load_config())["storm"]
    kp3 = read_kp_3hourly(get_paths().raw / "kp" / "Kp_ap_since_1932.txt")
    end = str(kp3.date.max().date())
    return daily_kp(
        kp3, "1932-01-02", end, storm["kp_threshold"], utc_offset_hours=storm["utc_offset_hours"]
    ).storm


def load_forecasts() -> pd.DataFrame:
    """Длинная таблица прогнозов NOAA из ``data/processed/noaa_forecast_long.csv``."""
    path = get_paths().processed / "noaa_forecast_long.csv"
    return pd.read_csv(path, parse_dates=["issue", "target"])


def load_wikipedia() -> pd.DataFrame:
    """Суточные просмотры статей русской Википедии."""
    path = get_paths().raw / "wikipedia" / "pageviews_ru.csv"
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_short_series(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    """Суточные ряды X5 и Kion в окнах исследования, объединённые с контекстом."""
    cfg = cfg or load_config()
    paths = get_paths()
    ctx = load_context()
    x5 = pd.read_csv(paths.processed / "x5_daily.csv", index_col=0, parse_dates=True)
    kion = pd.read_csv(paths.processed / "kion_daily.csv", index_col=0, parse_dates=True)
    x5_start, x5_end = window(cfg, "x5")
    kion_start, kion_end = window(cfg, "kion")
    return {
        "X5": x5.loc[x5_start:x5_end].join(ctx),
        "Kion": kion.loc[kion_start:kion_end].join(ctx),
    }


def bank_dates(cfg: dict | None = None) -> pd.DatetimeIndex:
    """Календарь банковского окна без дней, за которые выгрузка неполная."""
    cfg = cfg or load_config()
    dates = pd.date_range(*window(cfg, "bank"))
    return dates.difference(pd.DatetimeIndex(cfg["windows"].get("bank_exclude_days", [])))


def load_bank_daily_mcc() -> pd.DataFrame:
    """Сутки × MCC: число операций и сумма (``data/interim/bank_daily_mcc.parquet``)."""
    out = pd.read_parquet(get_paths().interim / "bank_daily_mcc.parquet")
    out["date"] = pd.to_datetime(out["date"])
    return out


def bank_available() -> bool:
    """Есть ли подготовленные банковские ряды (закрытые данные, ``scripts/03_prepare_bank.py``)."""
    return (get_paths().interim / "bank_daily_mcc.parquet").exists()


def bank_panel(
    cfg: dict | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    """Банковские ряды в окне исследования.

    Возвращает таблицу (дата, MCC), суточные ряды каналов (offline, online, delivery_5814, all)
    и суточный контекст на календаре банковского окна.
    """
    cfg = cfg or load_config()
    channels = get_channels(cfg)
    dates = bank_dates(cfg)
    daily_mcc = load_bank_daily_mcc()
    series = {
        "offline": channel_series(daily_mcc, channels.offline, dates),
        "online": channel_series(daily_mcc, channels.online, dates),
        "delivery_5814": channel_series(daily_mcc, channels.mixed, dates),
        "all": channel_series(daily_mcc, daily_mcc.mcc.unique(), dates),
    }
    return daily_mcc, series, load_context().reindex(dates)


def log_count(n: pd.Series) -> pd.Series:
    """Логарифм счётчика; нулевые дни считаются пропусками."""
    return np.log(n.replace(0, np.nan))


def m5_daily_units() -> pd.DataFrame:
    """Суточные продажи (шт.): all, штаты (CA, TX, WI) и категории (FOODS, HOBBIES, HOUSEHOLD)."""
    raw = get_paths().raw / "m5" / "m5.parquet"
    df = pd.read_parquet(raw, columns=["timestamp", "target", "cat_id", "state_id"])
    dates = pd.DatetimeIndex(sorted({t for ts in df.timestamp for t in (ts[0], ts[-1])}))
    dates = pd.date_range(dates.min(), dates.max(), freq="D")
    units = np.zeros((len(df), len(dates)))
    for i, (ts, tg) in enumerate(zip(df.timestamp, df.target, strict=True)):
        start = dates.get_loc(pd.Timestamp(ts[0]))  # ряды выровнены по датам, пропуски — нули
        units[i, start : start + len(tg)] = tg
    out = {"all": units.sum(axis=0)}
    for col in ("state_id", "cat_id"):
        for key in sorted(df[col].unique()):
            out[key] = units[(df[col] == key).to_numpy()].sum(axis=0)
    return pd.DataFrame(out, index=dates)


# --------------------------------------------------------------------------- uplift


def x5_uplift_data(
    path_dir: Path | None = None, late_redemptions: bool = False
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Признаки, воздействие и исход эксперимента X5 RetailHero (200 039 клиентов).

    Признаки строятся по истории чеков (``data/interim/x5_receipts.parquet``) и карточке клиента.
    ``late_redemptions`` keeps first redemptions dated after the mailing; it exists only to show
    what such a leak does (scripts/27_protocol_real.py).
    """
    paths = get_paths()
    raw = path_dir or paths.raw / "x5"
    uplift = pd.read_csv(raw / "uplift_train.csv.gz")
    clients = pd.read_csv(
        raw / "clients.csv.gz", parse_dates=["first_issue_date", "first_redeem_date"]
    )
    receipts = pd.read_parquet(
        paths.interim / "x5_receipts.parquet",
        columns=["client_id", "date", "total", "store", "n_items"],
    )
    end = pd.Timestamp(window(load_config(), "x5")[1])
    g = receipts.groupby("client_id").agg(
        n_rec=("date", "size"),
        n_days=("date", "nunique"),
        spend=("total", "sum"),
        mean_check=("total", "mean"),
        last=("date", "max"),
        first=("date", "min"),
        n_store=("store", "nunique"),
        items=("n_items", "mean"),
    )
    g["recency"] = (end - g["last"]).dt.days
    g["span"] = (g["last"] - g["first"]).dt.days
    weekend = receipts.assign(w=(receipts.date.dt.dayofweek >= 5)).groupby("client_id").w.mean()
    g["wk_share"] = weekend
    d = uplift.merge(clients, on="client_id", how="left").merge(
        g.drop(columns=["last", "first"]), on="client_id", how="left"
    )
    d["gender"] = d.gender.map({"F": 0, "M": 1, "U": 2})
    d["age"] = d.age.where(d.age.between(14, 100))
    d["tenure"] = (end - d.first_issue_date).dt.days
    # clients.csv records first redemptions up to Nov 2019, i.e. after the mailing, and the mailing
    # itself changes them: only redemptions seen by the end of the purchase history are features
    redeemed = d.first_redeem_date
    if not late_redemptions:
        redeemed = redeemed.where(redeemed < end + pd.Timedelta(days=1))
    d["redeem_lag"] = (redeemed - d.first_issue_date).dt.days
    d["never_redeemed"] = redeemed.isna().astype(int)
    features = [
        "age",
        "gender",
        "tenure",
        "redeem_lag",
        "never_redeemed",
        "n_rec",
        "n_days",
        "spend",
        "mean_check",
        "n_store",
        "items",
        "recency",
        "span",
        "wk_share",
    ]
    return d[features], d.treatment_flg.to_numpy(), d.target.to_numpy()


def read_csv_compact(path: Path, chunksize: int = 100_000) -> pd.DataFrame:
    """Read a large CSV in chunks, downcasting float64 to float32 (halves peak memory)."""
    parts = []
    for chunk in pd.read_csv(path, chunksize=chunksize):
        floats = chunk.select_dtypes("float64").columns
        parts.append(chunk.astype(dict.fromkeys(floats, "float32")))
    return pd.concat(parts, ignore_index=True)


def lenta_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Эксперимент «Ленты»: признаки, воздействие (группа test), отклик response_att."""
    d = read_csv_compact(get_paths().raw / "uplift" / "lenta_dataset.csv.gz")
    t = (d.group == "test").astype(int).to_numpy()
    y = d.response_att.to_numpy()
    x = d.drop(columns=["group", "response_att"])
    del d
    for col in x.select_dtypes("object").columns:
        x[col] = x[col].astype("category")
    return x, t, y


def megafon_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Эксперимент МегаФона: 50 анонимных признаков, воздействие, конверсия."""
    d = read_csv_compact(get_paths().raw / "uplift" / "megafon_dataset.csv.gz")
    t = (d.treatment_group == "treatment").astype(int).to_numpy()
    return d.drop(columns=["treatment_group", "conversion"]), t, d.conversion.to_numpy()
