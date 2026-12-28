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


def read_csv_cached(path: Path) -> pd.DataFrame:
    """``read_csv_compact`` with a parquet copy in ``data/interim`` (tens of times faster)."""
    copy = get_paths().interim / f"{path.name.split('.')[0]}.parquet"
    if copy.exists() and copy.stat().st_mtime > path.stat().st_mtime:
        return pd.read_parquet(copy)
    d = read_csv_compact(path)
    d.to_parquet(copy)
    return d


def lenta_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Эксперимент «Ленты»: признаки, воздействие (группа test), отклик response_att.

    ``response_att`` is a visit to the store after the mailing, not a purchase or its amount.
    """
    d = read_csv_cached(get_paths().raw / "uplift" / "lenta_dataset.csv.gz")
    t = (d.group == "test").astype(int).to_numpy()
    y = d.response_att.to_numpy()
    x = d.drop(columns=["group", "response_att"])
    del d
    for col in x.select_dtypes("object").columns:
        x[col] = x[col].astype("category")
    return x, t, y


def lenta_compact() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Lenta with float32 features from a saved copy.

    Any other type (also the category of ``gender``, here a numeric code) makes LightGBM copy the
    whole table as float64, and training on 687 thousand customers no longer fits in 4 GB.
    """
    path = get_paths().interim / "lenta_float32.parquet"
    if not path.exists():
        x, t, y = lenta_data()
        for col in x.select_dtypes("category").columns:
            x[col] = x[col].cat.codes.replace(-1, np.nan)
        x = x.astype("float32")
        path.parent.mkdir(parents=True, exist_ok=True)
        x.assign(_t=t, _y=y).to_parquet(path, index=False)
    x = pd.read_parquet(path)
    return x, x.pop("_t").to_numpy(), x.pop("_y").to_numpy()


LEAK_BASE = 0.3  # share of customers with the artificial flag "responded to campaigns"
LEAK_STRENGTH = {"weak": 0.02, "strong": 0.2}  # share of mailed customers whose flag is updated
LATE_COLUMNS = {
    "x5": ["redeem_lag", "never_redeemed"],
    "lenta": ["response_sms", "response_viber"],
}
FEATURE_SETS = {
    "x5": ("all", "clean", "weak", "strong", "shuffled", "audited"),
    "lenta": (
        "all",
        "no_sms",
        "no_viber",
        "clean",
        "weak",
        "strong",
        "shuffled",
        "audited",
    ),
}


def leak_experiment(
    name: str, features: str, seed: int = 0
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Mailing data with a controlled leak of the assignment into the features.

    ``all``: published features (X5: first redemptions up to Nov 2019); ``no_sms``, ``no_viber``,
    ``clean``: without one or all suspicious features (X5: redemptions after the purchase history
    are unknown); ``weak``, ``strong``: ``clean`` plus a flag updated for a share of the mailed
    customers; ``shuffled``: suspicious features permuted over all customers. ``audited`` is
    ``all``; the audit itself runs on training customers.
    """
    late = LATE_COLUMNS[name]
    clean = features in ("clean", "weak", "strong")
    if name == "x5":
        x, t, y = x5_uplift_data(late_redemptions=not clean)
    else:
        x, t, y = lenta_compact()
    rng = np.random.default_rng([seed, 41])
    if name == "lenta" and features != "all":
        drop = {"no_sms": late[:1], "no_viber": late[1:]}.get(features, late if clean else [])
        x = x.drop(columns=drop)
    if features in LEAK_STRENGTH:
        flag = rng.random(len(t)) < LEAK_BASE
        updated = (t == 1) & (rng.random(len(t)) < LEAK_STRENGTH[features])
        x["campaign_flag"] = (flag | updated).astype("float32")
    if features == "shuffled":
        order = rng.permutation(len(t))
        for col in late:
            x[col] = x[col].to_numpy()[order]
    return x, t, y


def rfm_columns(name: str, x: pd.DataFrame) -> pd.DataFrame:
    """Recent activity, frequency and money for RFM rules, "more is better".

    Lenta publishes no date of the last visit, so its first column is the number of receipts over
    the last three months; receipts and sales are summed over the published product groups.
    """
    if name == "x5":
        return pd.DataFrame({"r": -x.recency, "f": x.n_rec, "m": x.spend})
    if name == "megafon":
        raise ValueError("MegaFon features are anonymous: RFM is not defined")

    def total(prefix: str) -> pd.Series:
        return x.filter(regex=f"^{prefix}").sum(axis=1)

    return pd.DataFrame(
        {
            "r": total("cheque_count_3m_"),
            "f": total("cheque_count_12m_"),
            "m": total("sale_sum_12m_"),
        }
    )


def megafon_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Эксперимент МегаФона: 50 анонимных признаков, воздействие, конверсия."""
    d = read_csv_cached(get_paths().raw / "uplift" / "megafon_dataset.csv.gz")
    t = (d.treatment_group == "treatment").astype(int).to_numpy()
    return d.drop(columns=["treatment_group", "conversion"]), t, d.conversion.to_numpy()
