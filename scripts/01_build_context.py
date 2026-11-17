"""Суточный контекст: Kp (GFZ, 3-часовой -> суточный), погода (Open-Meteo), календарь РФ.

Результат: data/processed/context_daily.csv
"""

from __future__ import annotations

from geomag.config import load_config, window
from geomag.context import build_context, read_kp_3hourly, read_weather
from geomag.paths import get_paths


def main() -> None:
    paths, cfg = get_paths(), load_config()
    paths.ensure()
    kp3 = read_kp_3hourly(paths.raw / "kp" / "Kp_ap_since_1932.txt")
    weather = read_weather(
        paths.raw / "weather", cfg["weather"]["cities"], cfg["weather"]["variables"]
    )
    start, end = window(cfg, "context")
    storm = cfg["storm"]
    ctx = build_context(
        kp3,
        weather,
        start,
        end,
        storm["kp_threshold"],
        storm["kp_threshold_g1"],
        storm["utc_offset_hours"],
        paths.raw / "calendar",
    )
    out = paths.processed / "context_daily.csv"
    ctx.to_csv(out)
    print(
        f"{out}: {ctx.shape[0]} суток, бурь (Kp>={storm['kp_threshold']}): {ctx.storm.sum()} "
        f"({ctx.storm.mean():.1%}), G1: {ctx.storm_g1.sum()}"
    )


if __name__ == "__main__":
    main()
