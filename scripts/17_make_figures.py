"""Рисунки проекта из таблиц reports/results (и, где нужно, из суточных рядов в data/processed).

Результат: reports/figures/*.png
"""

from __future__ import annotations

import pandas as pd

from geomag import plotting as P
from geomag.config import load_config
from geomag.datasets import load_context, load_forecasts, load_wikipedia
from geomag.forecast import forecast_series
from geomag.io import read_table
from geomag.paths import get_paths


def forest_rows() -> pd.DataFrame:
    """Оценки для активных дней (спецификация с погодой) с design-based 95 % интервалами."""
    bank = read_table("bank_h1_h2")
    series = read_table("h1_series")
    perm = read_table("h1_perm_beta0").set_index("source")
    power = read_table("power_summary").set_index(["source", "outcome"])

    def bank_row(label, outcome, power_key):
        r = bank[(bank.outcome == outcome) & (bank.lags == 0)].iloc[0]
        return ("Банк", label, r.beta_pct, r.p_perm, power.loc[("Банк", power_key)])

    def short_row(group, label, source, column, perm_key, power_key):
        r = series[
            (series.source == source)
            & (series.outcome == column)
            & (series.spec == "(2) +weather")
            & (series.lags == 0)
        ].iloc[0]
        return (
            group,
            label,
            r.b0_pct,
            perm.loc[perm_key, "p_perm"],
            power.loc[(source, power_key)],
        )

    spec = [
        bank_row("Все операции", "ln_tx[all]", "ln операций, все"),
        bank_row("Офлайн-канал (20 MCC)", "ln_tx[offline]", "ln операций, офлайн"),
        bank_row("Онлайн-канал (12 MCC)", "ln_tx[online]", "ln операций, онлайн"),
        bank_row(
            "Онлайн − офлайн (H4.3)", "H2 diff: ln_tx[online]-ln_tx[offline]", "онлайн − офлайн"
        ),
        short_row("X5", "Число чеков", "X5", "ln_receipts", "X5", "ln чеков"),
        short_row("X5", "Средний чек", "X5", "ln_mean_check", "X5 mean check", "ln среднего чека"),
        short_row("Kion", "Просмотры", "Kion", "ln_views", "Kion views", "ln просмотров"),
        short_row(
            "Kion", "Время просмотра", "Kion", "ln_hours", "Kion hours", "ln часов просмотра"
        ),
    ]
    rows = []
    for group, label, est, p, pw in spec:
        half = 1.96 * pw.perm_sd_pct
        rows.append(
            {
                "group": group,
                "label": label,
                "est": est,
                "lo": est - half,
                "hi": est + half,
                "p_text": P.ru_number(p, 3),
                "mde_text": f"{P.ru_number(pw.mde80_perm_pct)} %",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    out = get_paths().figures
    out.mkdir(parents=True, exist_ok=True)
    made = []

    P.plot_forest(
        forest_rows(),
        out / "fig_forest_h1_h2.png",
        "отличие активного дня (Kp ≥ 4) от спокойного, % (оценка и 95 % интервал по перестановкам)",
    )
    made.append("fig_forest_h1_h2.png")
    P.plot_event_study(
        read_table("h1_event_study"),
        out / "fig_event_study.png",
        {"X5": "X5: число чеков", "X5 mean check": "X5: средний чек",
         "Kion views": "Kion: просмотры", "Kion hours": "Kion: время просмотра"},
    )  # fmt: skip
    made.append("fig_event_study.png")
    P.plot_ablation(read_table("ablation_controls"), out / "fig_ablation.png")
    made.append("fig_ablation.png")
    P.plot_power(read_table("power_curves"), read_table("power_summary"), out / "fig_power.png")
    made.append("fig_power.png")
    P.plot_forecast_roc(
        read_table("noaa_forecast_roc"),
        read_table("noaa_forecast_skill"),
        out / "fig_forecast_roc.png",
    )
    made.append("fig_forecast_roc.png")

    curves = pd.concat(
        [read_table(f"h5_{name}_curves") for name in ("x5", "lenta", "megafon") if _exists(name)]
    )
    profits = pd.concat(
        [
            read_table(f"h5_{name}_profit_splits")
            for name in ("x5", "lenta", "megafon")
            if _exists(name)
        ]
    )
    P.plot_uplift_curves(curves, out / "fig_uplift_curves.png")
    P.plot_profit_gain(profits, out / "fig_uplift_profit.png")
    made += ["fig_uplift_curves.png", "fig_uplift_profit.png"]

    ctx = load_context()
    P.plot_banner(ctx, out / "banner.png", cfg["storm"]["kp_threshold"])
    made.append("banner.png")
    fc1 = forecast_series(load_forecasts(), ctx.index, cfg["forecast"]["horizon_days"])
    wiki = load_wikipedia()[cfg["wikipedia"]["articles"]]
    P.plot_attention_timeline(
        ctx, fc1, wiki, out / "fig_attention_timeline.png", "2021-10-25", "2021-11-12",
        cfg["storm"]["kp_threshold"],
    )  # fmt: skip
    made.append("fig_attention_timeline.png")
    print("рисунки:", ", ".join(made), "->", out)


def _exists(name: str) -> bool:
    return (get_paths().results / f"h5_{name}_curves.csv").exists()


if __name__ == "__main__":
    main()
