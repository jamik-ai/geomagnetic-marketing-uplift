"""Архив прогнозов NOAA SWPC (отчёты RSGA): разбор и оценка качества прогноза бурь.

Результаты: data/processed/noaa_forecast_long.csv, reports/results/noaa_forecast_skill.csv,
noaa_forecast_roc.csv
"""

from __future__ import annotations

from geomag.config import load_config
from geomag.datasets import load_context
from geomag.forecast import forecast_skill, load_forecasts, roc_points
from geomag.io import save_table
from geomag.paths import get_paths


def main() -> None:
    paths, cfg = get_paths(), load_config()
    paths.ensure()
    fc = load_forecasts(paths.raw / "noaa_rsga")
    fc.to_csv(paths.processed / "noaa_forecast_long.csv", index=False)
    print(f"отчётов: {fc.issue.nunique()}, {fc.issue.min().date()} – {fc.issue.max().date()}")
    ctx = load_context()
    skill = forecast_skill(fc, ctx, cfg["forecast"]["skill_thresholds"])
    save_table(skill, "noaa_forecast_skill")
    save_table(roc_points(fc, ctx), "noaa_forecast_roc", decimals=4)
    print(skill.round(3).to_string())


if __name__ == "__main__":
    main()
