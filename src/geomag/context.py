"""Экзогенный суточный контекст: геомагнитный Kp, погода и производственный календарь РФ."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from pathlib import Path

import holidays
import pandas as pd

KP_COLUMNS = ["y", "m", "d", "hh", "hhm", "days", "daysm", "Kp", "ap", "D"]


def read_kp_3hourly(path: str | Path) -> pd.DataFrame:
    """Прочитать трёхчасовой ряд Kp/ap GFZ Potsdam (``Kp_ap_since_1932.txt``)."""
    kp = pd.read_csv(path, comment="#", sep=r"\s+", header=None, names=KP_COLUMNS)
    kp["date"] = pd.to_datetime({"year": kp.y, "month": kp.m, "day": kp.d})
    return kp


def daily_kp(
    kp3: pd.DataFrame,
    start: str,
    end: str,
    threshold: float = 4.0,
    threshold_g1: float = 5.0,
    utc_offset_hours: int = 0,
) -> pd.DataFrame:
    """Суточные показатели геомагнитной активности и индикаторы бури.

    ``storm`` = суточный максимум Kp >= ``threshold``; ``storm_g1`` — то же для порога G1.
    Сутки считаются по местному времени ``UTC + utc_offset_hours``: трёхчасовой интервал
    относится к тем местным суткам, в которые он начинается (для Москвы, UTC+3, интервал
    21–24 UTC попадает в следующие сутки). Смещение должно быть кратно трём часам.
    """
    if utc_offset_hours % 3:
        raise ValueError("смещение часового пояса должно быть кратно трём часам")
    local = (kp3.date + pd.to_timedelta(kp3.hh + utc_offset_hours, unit="h")).dt.floor("D")
    kp = kp3.assign(date=local)
    kp = kp[(kp.date >= start) & (kp.date <= end)]
    grp = kp.groupby("date")
    out = pd.DataFrame({"kp_max": grp.Kp.max(), "kp_avg": grp.Kp.mean(), "ap_daily": grp.ap.mean()})
    out["storm"] = (out.kp_max >= threshold).astype(int)
    out["storm_g1"] = (out.kp_max >= threshold_g1).astype(int)
    return out


def read_weather(
    weather_dir: str | Path,
    cities: Iterable[str],
    variables: Mapping[str, str],
) -> pd.DataFrame:
    """Среднее по городам суточных значений Open-Meteo.

    ``variables`` отображает короткое имя в поле Open-Meteo, например
    ``{"temp": "temperature_2m_mean"}``. Файлы ожидаются как ``<weather_dir>/<city>.json``.
    """
    frames = []
    for city in cities:
        path = Path(weather_dir) / f"{city}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"нет файла погоды {path}; запустите scripts/00_download_data.py"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "daily" not in payload:
            raise ValueError(f"{path}: ответ Open-Meteo без поля 'daily' ({payload})")
        frames.append(pd.DataFrame(payload["daily"]))
    mean = pd.concat(frames).groupby("time").mean(numeric_only=True)
    mean.index = pd.to_datetime(mean.index)
    mean = mean[list(variables.values())]
    mean.columns = list(variables.keys())
    return mean


def read_production_calendar(calendar_dir: str | Path, years: Iterable[int]) -> pd.DataFrame:
    """Производственный календарь РФ (xmlcalendar.ru, файлы ``<calendar_dir>/<год>.xml``).

    В файле перечислены только отклонения от обычной недели: ``t=1`` — нерабочий день
    (праздник, перенесённый выходной, нерабочие дни по указу, в том числе весной 2020 и
    30.10–07.11.2021), ``t=2`` — сокращённый предпраздничный рабочий день (бывает и в
    субботу), ``t=3`` — рабочий выходной.
    """
    rows = []
    for year in years:
        path = Path(calendar_dir) / f"{year}.xml"
        if not path.exists():
            raise FileNotFoundError(
                f"нет производственного календаря {path}; запустите scripts/00_download_data.py"
            )
        for day in ET.parse(path).getroot().iter("day"):
            month, dom = (int(v) for v in day.attrib["d"].split("."))
            rows.append({"date": pd.Timestamp(year, month, dom), "t": int(day.attrib["t"])})
    return pd.DataFrame(rows).set_index("date")


def calendar_features(
    index: pd.DatetimeIndex, calendar_dir: str | Path | None = None
) -> pd.DataFrame:
    """Календарь: нерабочие праздничные дни, рабочие выходные, день недели и выходной.

    С ``calendar_dir`` используется производственный календарь РФ (с переносами и
    нерабочими днями по указам); без него — праздники пакета ``holidays`` (переносов нет).
    """
    years = range(int(index.year.min()), int(index.year.max()) + 1)
    out = pd.DataFrame(index=index)
    if calendar_dir is not None:
        cal = read_production_calendar(calendar_dir, years).t.reindex(index)
        out["holiday"] = (cal == 1).astype(int)
        # рабочая суббота/воскресенье: в файле t=3 или t=2 (предпраздничная рабочая суббота)
        out["workday_weekend"] = (cal.isin([2, 3]) & (index.dayofweek >= 5)).astype(int)
    else:
        ru = holidays.Russia(years=years)
        out["holiday"] = [int(d in ru) for d in index]
        out["workday_weekend"] = 0
    out["dow"] = index.dayofweek
    out["weekend"] = (out.dow >= 5).astype(int)
    return out


def build_context(
    kp3: pd.DataFrame,
    weather: pd.DataFrame,
    start: str,
    end: str,
    threshold: float = 4.0,
    threshold_g1: float = 5.0,
    utc_offset_hours: int = 0,
    calendar_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Собрать суточный контекст: Kp (сутки по местному времени), погода, календарь."""
    ctx = daily_kp(kp3, start, end, threshold, threshold_g1, utc_offset_hours).join(weather)
    # бури по суткам UTC: для оценки качества прогноза NOAA, который выпускается на сутки UTC
    ctx["storm_utc"] = daily_kp(kp3, start, end, threshold, threshold_g1).storm
    ctx["precip_pos"] = (ctx.precip > 1).astype(int)
    ctx = ctx.join(calendar_features(ctx.index, calendar_dir))
    ctx.index.name = "date"
    return ctx
