from __future__ import annotations

import json

import pandas as pd
import pytest

from geomag.context import (
    build_context,
    calendar_features,
    daily_kp,
    read_kp_3hourly,
    read_weather,
)


def test_daily_kp_flags_storm_days(kp_file):
    kp3 = read_kp_3hourly(kp_file)
    assert len(kp3) == 24
    daily = daily_kp(kp3, "2018-01-01", "2018-01-03", threshold=4.0, threshold_g1=5.0)
    assert daily.kp_max.tolist() == [1.0, 5.0, 4.0]
    assert daily.storm.tolist() == [0, 1, 1]  # порог включительный: Kp = 4 считается бурей
    assert daily.storm_g1.tolist() == [0, 1, 0]


def test_daily_kp_respects_window(kp_file):
    daily = daily_kp(read_kp_3hourly(kp_file), "2018-01-02", "2018-01-02")
    assert list(daily.index) == [pd.Timestamp("2018-01-02")]


def test_calendar_features_marks_russian_holidays():
    cal = calendar_features(pd.date_range("2018-01-01", "2018-01-08"))
    assert cal.holiday.sum() >= 7  # новогодние каникулы
    weekend = calendar_features(pd.date_range("2018-06-02", "2018-06-04"))
    assert weekend.weekend.tolist() == [1, 1, 0]


def _weather_json(path, values):
    days = pd.date_range("2018-01-01", periods=len(values)).strftime("%Y-%m-%d").tolist()
    payload = {
        "daily": {
            "time": days,
            "temperature_2m_mean": values,
            "precipitation_sum": [0.0] * len(values),
        }
    }
    path.write_text(json.dumps(payload))


def test_read_weather_averages_cities(tmp_path):
    _weather_json(tmp_path / "a.json", [0.0, 10.0])
    _weather_json(tmp_path / "b.json", [10.0, 20.0])
    w = read_weather(
        tmp_path, ["a", "b"], {"temp": "temperature_2m_mean", "precip": "precipitation_sum"}
    )
    assert w.temp.tolist() == [5.0, 15.0]
    assert list(w.columns) == ["temp", "precip"]


def test_read_weather_reports_missing_file_and_api_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="00_download_data"):
        read_weather(tmp_path, ["nowhere"], {"temp": "temperature_2m_mean"})
    (tmp_path / "bad.json").write_text(json.dumps({"error": True, "reason": "limit"}))
    with pytest.raises(ValueError, match="daily"):
        read_weather(tmp_path, ["bad"], {"temp": "temperature_2m_mean"})


def test_build_context_joins_everything(kp_file, tmp_path):
    _weather_json(tmp_path / "x.json", [1.0, 2.0, 3.0])
    weather = read_weather(
        tmp_path, ["x"], {"temp": "temperature_2m_mean", "precip": "precipitation_sum"}
    )
    ctx = build_context(read_kp_3hourly(kp_file), weather, "2018-01-01", "2018-01-03")
    assert list(ctx.columns) == [
        "kp_max",
        "kp_avg",
        "ap_daily",
        "storm",
        "storm_g1",
        "temp",
        "precip",
        "precip_pos",
        "holiday",
        "dow",
        "weekend",
    ]
    assert ctx.index.name == "date" and len(ctx) == 3
