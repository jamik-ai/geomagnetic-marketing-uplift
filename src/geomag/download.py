"""Загрузка публичных данных в ``data/raw`` с проверкой целостности и повторами.

Все функции идемпотентны: корректно скачанный файл повторно не загружается (``force=True``
перекачивает). Закрытые данные (банк) скачать нельзя; для них выводится инструкция.
"""

from __future__ import annotations

import gzip
import json
import shutil
import time
import zipfile
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

from .config import load_config, window
from .paths import get_paths
from .sources import (
    GFZ_KP_URL,
    KION_ARCHIVE_URL,
    KION_INTERACTIONS_LINES,
    M5_SERIES,
    M5_URL,
    NOAA_RSGA_URL,
    OPEN_METEO_URL,
    PRODUCTION_CALENDAR_URL,
    SKLIFT_S3,
    SOURCES,
    USER_AGENT,
    WIKIMEDIA_URL,
)

TIMEOUT = (15, 300)  # соединение, чтение


class DownloadError(RuntimeError):
    """Файл не удалось скачать или он не прошёл проверку."""


@dataclass
class Report:
    """Итог загрузки одного источника."""

    key: str
    downloaded: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.failed and not self.error

    def line(self) -> str:
        if self.error:
            return f"[{self.key}] ОШИБКА: {self.error}"
        parts = [f"скачано {len(self.downloaded)}", f"уже есть {len(self.skipped)}"]
        if self.missing:
            parts.append(f"нет на сервере {len(self.missing)}")
        if self.failed:
            parts.append(f"ошибок {len(self.failed)}")
        return f"[{self.key}] " + ", ".join(parts)


# ----------------------------------------------------------------------------- проверки


def gzip_ok(path: Path) -> bool:
    """Файл существует и целиком читается как gzip."""
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(1 << 24):
                pass
    except (OSError, EOFError):
        return False
    return True


def count_lines(path: Path) -> int:
    """Число строк (символов перевода строки) в файле."""
    total = 0
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 24):
            total += chunk.count(b"\n")
    return total


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def fetch(
    session: requests.Session,
    url: str,
    dest: Path,
    verify: Callable[[Path], bool] | None = None,
    retries: int = 4,
    params: dict | None = None,
) -> None:
    """Скачать ``url`` в ``dest`` потоково (через ``.part``), проверить и переименовать.

    При ошибке сети, плохом статусе или непрошедшей проверке повторяет с растущей паузой.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last = "нет попыток"
    for attempt in range(1, retries + 1):
        try:
            with session.get(url, params=params, stream=True, timeout=TIMEOUT) as resp:
                if resp.status_code == 404:
                    raise FileNotFoundError(url)
                resp.raise_for_status()
                with open(part, "wb") as fh:
                    for chunk in resp.iter_content(1 << 20):
                        fh.write(chunk)
            if verify is not None and not verify(part):
                raise DownloadError(f"{dest.name}: файл не прошёл проверку целостности")
            part.replace(dest)
            return
        except FileNotFoundError:
            part.unlink(missing_ok=True)
            raise
        except (requests.RequestException, DownloadError, OSError) as exc:
            last = f"{type(exc).__name__}: {exc}"
            part.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2 * attempt**2)
    raise DownloadError(f"{url}: {last}")


# ----------------------------------------------------------------------------- источники


def fetch_kp(raw: Path, force: bool = False) -> Report:
    rep = Report("kp")
    dest = raw / "kp" / "Kp_ap_since_1932.txt"
    if dest.exists() and not force:
        rep.skipped.append(dest.name)
        return rep
    fetch(_session(), GFZ_KP_URL, dest, verify=lambda p: p.stat().st_size > 1_000_000)
    rep.downloaded.append(dest.name)
    return rep


def fetch_noaa(raw: Path, start: str, end: str, force: bool = False, workers: int = 6) -> Report:
    """Ежедневные отчёты RSGA за период ``start``…``end`` (включительно)."""
    rep = Report("noaa")
    out_dir = raw / "noaa_rsga"
    session = _session()

    def one(day: pd.Timestamp) -> tuple[str, str]:
        name = f"{day:%Y%m%d}RSGA.txt"
        dest = out_dir / name
        if dest.exists() and not force and "VI.  Geomagnetic" in dest.read_text(errors="ignore"):
            return name, "skipped"
        url = NOAA_RSGA_URL.format(year=day.year, month=day.month, day=day.day)
        try:
            fetch(
                session,
                url,
                dest,
                verify=lambda p: "VI.  Geomagnetic" in p.read_text(errors="ignore"),
            )
        except FileNotFoundError:
            return name, "missing"
        except DownloadError:
            return name, "failed"
        return name, "downloaded"

    days = pd.date_range(start, end)
    with ThreadPoolExecutor(workers) as pool:
        for name, status in pool.map(one, days):
            getattr(rep, status).append(name)
    return rep


def fetch_weather(
    raw: Path,
    cities: dict[str, list[float]],
    variables: dict[str, str],
    start: str,
    end: str,
    force: bool = False,
) -> Report:
    """Суточная погода Open-Meteo для городов ``cities`` (широта, долгота)."""
    rep = Report("weather")
    session = _session()
    for city, (lat, lon) in cities.items():
        dest = raw / "weather" / f"{city}.json"
        if dest.exists() and not force:
            rep.skipped.append(dest.name)
            continue
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "daily": ",".join(variables.values()),
            "timezone": "Europe/Moscow",
        }
        for attempt in range(1, 6):
            resp = session.get(OPEN_METEO_URL, params=params, timeout=TIMEOUT)
            payload = (
                resp.json()
                if resp.headers.get("content-type", "").startswith("application/json")
                else {}
            )
            if resp.status_code == 200 and "daily" in payload:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(payload), encoding="utf-8")
                rep.downloaded.append(dest.name)
                break
            reason = payload.get("reason", resp.text[:200])
            if "Daily API request limit" in str(reason):
                raise DownloadError(
                    f"Open-Meteo: исчерпан суточный лимит запросов ({reason}); повторите завтра"
                )
            time.sleep(30 * attempt)  # минутный лимит: ждём и повторяем
        else:
            rep.failed.append(dest.name)
    return rep


def fetch_calendar(raw: Path, start: str, end: str, force: bool = False) -> Report:
    """Производственный календарь РФ: по XML-файлу на каждый год окна."""
    rep = Report("calendar")
    session = _session()
    for year in range(int(start[:4]), int(end[:4]) + 1):
        dest = raw / "calendar" / f"{year}.xml"
        if dest.exists() and not force:
            rep.skipped.append(dest.name)
            continue
        fetch(
            session,
            PRODUCTION_CALENDAR_URL.format(year=year),
            dest,
            verify=lambda p: b"<calendar" in p.read_bytes()[:500],
        )
        rep.downloaded.append(dest.name)
    return rep


def wikipedia_articles(cfg: dict) -> list[str]:
    """Main article, placebo articles and the control group."""
    wiki = cfg["wikipedia"]
    return [*wiki["articles"], *wiki["topic_placebos"], *wiki["controls"]]


def fetch_wikipedia(
    raw: Path, project: str, articles: Iterable[str], start: str, end: str, force: bool = False
) -> Report:
    """Суточные просмотры статей (пользователи) -> ``wikipedia/pageviews_ru.csv``."""
    rep = Report("wikipedia")
    dest = raw / "wikipedia" / "pageviews_ru.csv"
    series: dict[str, pd.Series] = {}
    if dest.exists() and not force:
        old = pd.read_csv(dest, index_col=0, parse_dates=True)
        series = {a: old[a] for a in old.columns}
    missing = [a for a in articles if a not in series]
    if not missing:
        rep.skipped.append(dest.name)
        return rep
    session = _session()
    for article in missing:
        url = WIKIMEDIA_URL.format(
            project=project,
            article=requests.utils.quote(article, safe=""),
            start=start.replace("-", ""),
            end=end.replace("-", ""),
        )
        for attempt in range(1, 7):
            resp = session.get(url, timeout=TIMEOUT)
            if resp.status_code == 200:
                items = resp.json()["items"]
                series[article] = pd.Series(
                    {pd.to_datetime(i["timestamp"][:8]): i["views"] for i in items}
                )
                break
            time.sleep(20 * attempt)  # 429: лимит запросов
        else:
            rep.failed.append(article)
    if series and not rep.failed:
        dest.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(series).to_csv(dest)
        rep.downloaded.append(dest.name)
    return rep


def fetch_sklift_files(raw: Path, subdir: str, names: Iterable[str], force: bool = False) -> Report:
    """Файлы ``<name>.csv.gz`` с зеркала scikit-uplift в ``raw/<subdir>``."""
    rep = Report(subdir)
    session = _session()
    for name in names:
        dest = raw / subdir / f"{name}.csv.gz"
        if dest.exists() and not force and gzip_ok(dest):
            rep.skipped.append(dest.name)
            continue
        # S3 иногда отдаёт XML-ошибку вместо файла: проверка gzip это ловит и запрашивает снова
        fetch(session, f"{SKLIFT_S3}/{name}.csv.gz", dest, verify=gzip_ok, retries=5)
        rep.downloaded.append(dest.name)
    return rep


def fetch_x5(raw: Path, force: bool = False) -> Report:
    rep = fetch_sklift_files(raw, "x5", ["uplift_train", "clients", "purchases"], force)
    rep.key = "x5"
    return rep


def fetch_uplift(raw: Path, force: bool = False) -> Report:
    rep = fetch_sklift_files(raw, "uplift", ["lenta_dataset", "megafon_dataset"], force)
    rep.key = "uplift"
    return rep


def fetch_kion(raw: Path, force: bool = False) -> Report:
    """MTS Kion из архива ``data_original.zip`` (полный файл, 5 476 251 просмотр)."""
    rep = Report("kion")
    out = raw / "kion"
    wanted = ["interactions.csv", "items.csv", "users.csv"]
    inter = out / "interactions.csv"
    if inter.exists() and not force and count_lines(inter) == KION_INTERACTIONS_LINES:
        rep.skipped.extend(wanted)
        return rep
    archive = out / "data_original.zip"
    fetch(_session(), KION_ARCHIVE_URL, archive, verify=zipfile.is_zipfile)
    with zipfile.ZipFile(archive) as zf:
        for name in wanted:
            with zf.open(f"data_original/{name}") as src, open(out / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
            rep.downloaded.append(name)
    archive.unlink()
    got = count_lines(inter)
    if got != KION_INTERACTIONS_LINES:
        raise DownloadError(f"Kion: {got} строк вместо {KION_INTERACTIONS_LINES}; файл неполный")
    return rep


def _is_m5_parquet(path: Path) -> bool:
    """Файл — parquet с ожидаемым числом рядов (а не, например, страница с ошибкой)."""
    try:
        import pyarrow.parquet as pq

        return pq.ParquetFile(path).metadata.num_rows == M5_SERIES
    except Exception:
        return False


def fetch_m5(raw: Path, force: bool = False) -> Report:
    """M5 (Walmart) — зеркало на Hugging Face, один parquet-файл."""
    rep = Report("m5")
    dest = raw / "m5" / "m5.parquet"
    if dest.exists() and not force and _is_m5_parquet(dest):
        rep.skipped.append(dest.name)
        return rep
    fetch(_session(), M5_URL, dest, verify=_is_m5_parquet)
    rep.downloaded.append(dest.name)
    return rep


def bank_instructions() -> str:
    """Что делать с закрытыми банковскими данными."""
    path = get_paths().raw / "bank" / "transact_18_22.csv"
    state = "найден" if path.exists() else "НЕ найден"
    return (
        f"[bank] закрытые данные, автоматически не скачиваются; файл {path} {state}.\n"
        "       Нужен CSV с полями client, card, date (ГГГГ-ММ-ДД), amt, mcc, group, value "
        "(см. data/README.md)."
    )


# ----------------------------------------------------------------------------- оркестратор

PUBLIC_KEYS = [s.key for s in SOURCES if s.access == "public"]


def _run_source(key: str, cfg: dict, raw: Path, force: bool) -> Report:
    ctx_start, ctx_end = window(cfg, "context")
    if key == "kp":
        return fetch_kp(raw, force)
    if key == "noaa":
        return fetch_noaa(raw, ctx_start, ctx_end, force)
    if key == "weather":
        return fetch_weather(
            raw, cfg["weather"]["cities"], cfg["weather"]["variables"], ctx_start, ctx_end, force
        )
    if key == "calendar":
        return fetch_calendar(raw, ctx_start, ctx_end, force)
    if key == "wikipedia":
        return fetch_wikipedia(
            raw,
            cfg["wikipedia"]["project"],
            wikipedia_articles(cfg),
            ctx_start,
            ctx_end,
            force,
        )
    if key == "x5":
        return fetch_x5(raw, force)
    if key == "uplift":
        return fetch_uplift(raw, force)
    if key == "kion":
        return fetch_kion(raw, force)
    if key == "m5":
        return fetch_m5(raw, force)
    raise ValueError(f"неизвестный источник {key!r}; доступны {PUBLIC_KEYS}")


def download(only: Iterable[str] | None = None, force: bool = False) -> list[Report]:
    """Скачать выбранные публичные источники (по умолчанию все).

    Ошибка одного источника не прерывает остальные: она записывается в ``Report.error``.
    """
    cfg, raw = load_config(), get_paths().raw
    reports = []
    for key in list(only) if only else PUBLIC_KEYS:
        if key not in PUBLIC_KEYS:
            raise ValueError(f"неизвестный источник {key!r}; доступны {PUBLIC_KEYS}")
        try:
            reports.append(_run_source(key, cfg, raw, force))
        except DownloadError as exc:
            reports.append(Report(key, error=str(exc)))
    return reports
