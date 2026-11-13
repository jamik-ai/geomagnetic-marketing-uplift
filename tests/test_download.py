"""Загрузчик данных: проверка логики на подставном HTTP-клиенте (без обращения к сети)."""

from __future__ import annotations

import gzip
import io
import json
import zipfile

import pandas as pd
import pytest

from geomag import download as dl


class FakeResponse:
    def __init__(self, status=200, content=b"", headers=None, payload=None):
        self.status_code = status
        self._content = content
        self.headers = headers or {}
        self._payload = payload
        self.text = content.decode("utf-8", "ignore")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, chunk_size):
        yield self._content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise dl.requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class FakeSession:
    """Отдаёт ответы по очереди (последний повторяется) и запоминает вызовы."""

    def __init__(self, *responses, by_url=None):
        self.responses = list(responses)
        self.by_url = by_url or {}
        self.calls = []

    def get(self, url, params=None, stream=False, timeout=None):
        self.calls.append((url, params))
        for fragment, response in self.by_url.items():
            if fragment in url:
                return response
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)


def _gz(data: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as fh:
        fh.write(data)
    return buf.getvalue()


def test_fetch_writes_file_atomically(tmp_path):
    dest = tmp_path / "a" / "file.txt"
    dl.fetch(FakeSession(FakeResponse(content=b"hello")), "http://x", dest)
    assert dest.read_bytes() == b"hello"
    assert not list(dest.parent.glob("*.part"))


def test_fetch_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        dl.fetch(FakeSession(FakeResponse(status=404)), "http://x", tmp_path / "f")


def test_fetch_retries_until_verification_passes(tmp_path):
    session = FakeSession(FakeResponse(content=b"<?xml error"), FakeResponse(content=_gz(b"ok")))
    dest = tmp_path / "f.gz"
    dl.fetch(session, "http://x", dest, verify=dl.gzip_ok)
    assert len(session.calls) == 2 and dl.gzip_ok(dest)


def test_fetch_gives_up_after_retries(tmp_path):
    session = FakeSession(FakeResponse(content=b"not gzip"))
    with pytest.raises(dl.DownloadError):
        dl.fetch(session, "http://x", tmp_path / "f.gz", verify=dl.gzip_ok, retries=3)
    assert len(session.calls) == 3 and not (tmp_path / "f.gz").exists()


def test_gzip_ok_and_count_lines(tmp_path):
    good, bad, text = tmp_path / "g.gz", tmp_path / "b.gz", tmp_path / "t.csv"
    good.write_bytes(_gz(b"a\nb\n"))
    bad.write_bytes(good.read_bytes()[:-6])
    text.write_text("h\n1\n2\n")
    assert dl.gzip_ok(good) and not dl.gzip_ok(bad) and not dl.gzip_ok(tmp_path / "missing.gz")
    assert dl.count_lines(text) == 3


def test_fetch_weather_reports_daily_limit(tmp_path, monkeypatch):
    limit = FakeResponse(
        status=429,
        headers={"content-type": "application/json"},
        payload={
            "error": True,
            "reason": "Daily API request limit exceeded. Please try again tomorrow.",
        },
    )
    monkeypatch.setattr(dl, "_session", lambda: FakeSession(limit))
    with pytest.raises(dl.DownloadError, match="суточный лимит"):
        dl.fetch_weather(
            tmp_path,
            {"moscow": [55.75, 37.62]},
            {"temp": "temperature_2m_mean"},
            "2018-01-01",
            "2018-01-02",
        )


def test_fetch_weather_saves_json_and_is_idempotent(tmp_path, monkeypatch):
    payload = {"daily": {"time": ["2018-01-01"], "temperature_2m_mean": [-5.0]}}
    ok = FakeResponse(headers={"content-type": "application/json; charset=utf-8"}, payload=payload)
    session = FakeSession(ok)
    monkeypatch.setattr(dl, "_session", lambda: session)
    args = (
        tmp_path,
        {"moscow": [55.75, 37.62]},
        {"temp": "temperature_2m_mean"},
        "2018-01-01",
        "2018-01-01",
    )
    first = dl.fetch_weather(*args)
    again = dl.fetch_weather(*args)
    assert first.downloaded == ["moscow.json"] and again.skipped == ["moscow.json"]
    assert json.loads((tmp_path / "weather" / "moscow.json").read_text()) == payload
    assert len(session.calls) == 1
    assert session.calls[0][1]["daily"] == "temperature_2m_mean"


def test_fetch_noaa_downloads_missing_and_skips_existing(tmp_path, monkeypatch, rsga_sample):
    session = FakeSession(
        by_url={
            "20190315RSGA": FakeResponse(content=rsga_sample.encode()),
            "20190316RSGA": FakeResponse(status=404),
        }
    )
    monkeypatch.setattr(dl, "_session", lambda: session)
    rep = dl.fetch_noaa(tmp_path, "2019-03-15", "2019-03-16", workers=2)
    assert rep.downloaded == ["20190315RSGA.txt"] and rep.missing == ["20190316RSGA.txt"]
    again = dl.fetch_noaa(tmp_path, "2019-03-15", "2019-03-16", workers=2)
    assert again.skipped == ["20190315RSGA.txt"] and again.missing == ["20190316RSGA.txt"]


def test_fetch_wikipedia_builds_wide_csv(tmp_path, monkeypatch):
    def reply(views):
        items = [
            {"timestamp": f"201801{d:02d}00", "views": v} for d, v in enumerate(views, start=1)
        ]
        return FakeResponse(payload={"items": items})

    session = FakeSession(by_url={"A": reply([5, 7]), "B": reply([1, 2])})
    monkeypatch.setattr(dl, "_session", lambda: session)
    rep = dl.fetch_wikipedia(tmp_path, "ru.wikipedia", ["A", "B"], "2018-01-01", "2018-01-02")
    assert rep.downloaded == ["pageviews_ru.csv"]
    table = pd.read_csv(tmp_path / "wikipedia" / "pageviews_ru.csv", index_col=0, parse_dates=True)
    assert table.A.tolist() == [5, 7] and table.B.tolist() == [1, 2]


def _kion_zip(lines: int) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        rows = "user_id,item_id,last_watch_dt,total_dur,watched_pct\n" + "1,2,2021-03-13,10,5\n" * (
            lines - 1
        )
        zf.writestr("data_original/interactions.csv", rows)
        zf.writestr("data_original/items.csv", "item_id\n1\n")
        zf.writestr("data_original/users.csv", "user_id\n1\n")
    return buf.getvalue()


def test_fetch_kion_validates_row_count(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "KION_INTERACTIONS_LINES", 4)
    monkeypatch.setattr(dl, "_session", lambda: FakeSession(FakeResponse(content=_kion_zip(4))))
    rep = dl.fetch_kion(tmp_path)
    assert rep.downloaded == ["interactions.csv", "items.csv", "users.csv"]
    assert not (tmp_path / "kion" / "data_original.zip").exists()
    assert dl.fetch_kion(tmp_path).skipped  # повторный запуск ничего не качает
    monkeypatch.setattr(dl, "_session", lambda: FakeSession(FakeResponse(content=_kion_zip(2))))
    with pytest.raises(dl.DownloadError, match="неполный"):
        dl.fetch_kion(tmp_path, force=True)


def test_download_rejects_unknown_source():
    with pytest.raises(ValueError, match="неизвестный"):
        dl.download(["nope"])


def test_download_continues_after_a_failing_source(monkeypatch):
    def fake(key, cfg, raw, force):
        if key == "weather":
            raise dl.DownloadError("лимит")
        return dl.Report(key, downloaded=["f"])

    monkeypatch.setattr(dl, "_run_source", fake)
    reports = dl.download(["kp", "weather", "wikipedia"])
    assert [r.key for r in reports] == ["kp", "weather", "wikipedia"]
    assert [r.ok for r in reports] == [True, False, True]
    assert "ОШИБКА" in reports[1].line()


def test_fetch_m5_rejects_non_parquet_and_accepts_expected_rows(tmp_path, monkeypatch):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setattr(dl, "M5_SERIES", 2)
    monkeypatch.setattr(dl.time, "sleep", lambda *_: None)
    monkeypatch.setattr(
        dl, "_session", lambda: FakeSession(FakeResponse(content=b"<Error>NoSuchBucket</Error>"))
    )
    with pytest.raises(dl.DownloadError):
        dl.fetch_m5(tmp_path)
    buf = io.BytesIO()
    pq.write_table(pa.table({"id": ["a", "b"]}), buf)
    monkeypatch.setattr(dl, "_session", lambda: FakeSession(FakeResponse(content=buf.getvalue())))
    assert dl.fetch_m5(tmp_path).downloaded == ["m5.parquet"]
    assert dl.fetch_m5(tmp_path).skipped  # повторный запуск ничего не качает
