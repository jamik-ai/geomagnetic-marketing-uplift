"""Summary figures for slides and messages: one takeaway per chart, large type, direct labels.

Unlike the article figures (dense, many outcomes), each chart here states its conclusion in the
title and shows only the numbers needed to see it. Sized for a phone screen and a 16:9 slide.

Result: reports/figures/summary_*.png; the uplift charts are also saved as paper_*.png without the
title and footnote (the caption carries them) for the preprint.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from geomag import plotting as P
from geomag.config import load_config
from geomag.datasets import load_context, load_forecasts, load_wikipedia
from geomag.forecast import forecast_series
from geomag.io import read_table
from geomag.paths import get_paths

plt = P.plt
GRAY, BLUE = "#9a988f", P.BLUE
SIZE = (8.0, 5.6)
BARE = False  # paper variant: no headline or footnote


def style() -> None:
    P.apply_style()
    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 13,
            "legend.fontsize": 12,
            "savefig.dpi": 200,
        }
    )


def headline(fig, title: str, subtitle: str) -> None:
    if BARE:
        return
    fig.text(0.02, 0.985, title, fontsize=18, weight="bold", color=P.INK, va="top")
    fig.text(0.02, 0.915, subtitle, fontsize=12.5, color=P.INK_2, va="top")


def footnote(fig, text: str) -> None:
    if BARE:
        return
    fig.text(0.02, 0.01, text, fontsize=10, color=P.MUTED, va="bottom")


def pct(v: float, digits: int = 1, sign: bool = True) -> str:
    s = P.ru_number(abs(v), digits)
    return (("+" if v >= 0 else "−") if sign else "") + s + " %"


# --------------------------------------------------------------------------- 1. ablation


def ablation(path) -> None:
    t = read_table("ablation_controls")
    rows = [
        ("M5", "ln_units[all]", "Walmart, продажи"),
        ("Kion", "ln_hours", "Kion, время просмотра"),
        ("Bank", "ln_tx[all]", "Банк, все операции"),
        ("X5", "ln_receipts", "X5, число чеков"),
    ]
    style()
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.76, bottom=0.2)
    for i, (ds, out, _label) in enumerate(rows):
        d = t[(t.dataset == ds) & (t.outcome == out)]
        naive, full = d.iloc[0], d.iloc[-1]
        ax.annotate(
            "",
            xy=(full.beta_pct, i),
            xytext=(naive.beta_pct, i),
            arrowprops={
                "arrowstyle": "-|>",
                "color": P.AXIS,
                "lw": 1.6,
                "shrinkA": 7,
                "shrinkB": 7,
            },
            zorder=2,
        )
        P._point(ax, naive.beta_pct, i, color=GRAY, size=11)
        P._point(ax, full.beta_pct, i, color=BLUE, size=11)
        left_first = naive.beta_pct < full.beta_pct
        for row, color, below in ((naive, P.INK_2, False), (full, P.INK, True)):
            is_left = (row is naive) == left_first
            ax.annotate(
                pct(row.beta_pct),
                (row.beta_pct, i),
                xytext=(-12 if is_left else 12, 0),
                textcoords="offset points",
                ha="right" if is_left else "left",
                va="center",
                fontsize=12.5,
                color=color,
                weight="bold" if below else "normal",
                linespacing=1.1,
            )
    ax.axvline(0, color=P.INK_2, lw=1.0, zorder=1)
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(-62, 32)
    ax.set_xlabel("эффект дня бури, %")
    ax.grid(axis="y", visible=False)
    P.ru_ticks(ax, "x")
    headline(
        fig,
        "Наивный «эффект» бурь — в основном сезонность",
        "Эффект дня бури до и после учёта календаря, тренда и погоды",
    )
    handles = [
        P.Line2D(
            [], [], ls="", marker="o", ms=10, color=GRAY, label="наивно: дни бурь против спокойных"
        ),
        P.Line2D(
            [], [], ls="", marker="o", ms=10, color=BLUE, label="с учётом календаря, тренда, погоды"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.875),
        ncol=2,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.2,
        fontsize=11.5,
    )
    footnote(
        fig,
        "Наивные оценки Walmart, Kion и банка «значимы» (p < 0,05). После учёта сезонности\n"
        "Walmart и X5 ≈ 0, банк незначим (p = 0,12), Kion незначим после поправки Холма.",
    )
    P._save(fig, path)


# --------------------------------------------------------------------------- 2. effects


def effects(path) -> None:
    m5 = read_table("m5_replication").set_index("outcome").loc["all"]
    bank = read_table("bank_h1_h2")
    series = read_table("h1_series")
    power = read_table("power_summary")

    def b(outcome):
        r = bank[(bank.outcome == outcome) & (bank.lags == 0)].iloc[0]
        return r.beta_pct

    def s(source, outcome):
        r = series[
            (series.source == source)
            & (series.outcome == outcome)
            & (series.spec == "(2) +weather")
            & (series.lags == 0)
        ].iloc[0]
        return r.b0_pct

    pw = power.set_index(["source", "outcome"])
    # article intervals (permutation SD): HAC understates uncertainty in short windows
    sd, mde = pw.perm_sd_pct, pw.mde80_perm_pct
    rows = [
        ("Walmart (США), продажи", m5.beta_pct, m5.se_pct, m5.mde80_perm_pct),
        (
            "Банк, все операции",
            b("ln_tx[all]"),
            sd[("Банк", "ln операций, все")],
            mde[("Банк", "ln операций, все")],
        ),
        (
            "Банк, онлайн − офлайн",
            b("H2 diff: ln_tx[online]-ln_tx[offline]"),
            sd[("Банк", "онлайн − офлайн")],
            mde[("Банк", "онлайн − офлайн")],
        ),
        (
            "X5, число чеков",
            s("X5", "ln_receipts"),
            sd[("X5", "ln чеков")],
            mde[("X5", "ln чеков")],
        ),
        (
            "Kion, время просмотра",
            s("Kion", "ln_hours"),
            sd[("Kion", "ln часов просмотра")],
            mde[("Kion", "ln часов просмотра")],
        ),
    ]
    style()
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.3, right=0.8, top=0.78, bottom=0.17)
    for i, (_label, est, se, m) in enumerate(rows):
        lo, hi = est - 1.96 * se, est + 1.96 * se
        ax.plot([lo, hi], [i, i], color=BLUE, lw=3, solid_capstyle="round", zorder=3)
        P._point(ax, est, i, color=BLUE, size=11)
        ax.text(
            1.03,
            i,
            pct(est),
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=12.5,
            weight="bold",
        )
        ax.text(
            1.03,
            i + 0.3,
            f"чувств. {P.ru_number(m)} %",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=10,
            color=P.MUTED,
        )
    ax.axvline(0, color=P.INK_2, lw=1.0, zorder=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(-12, 17)
    ax.set_xlabel("эффект дня бури, % (оценка и 95 % интервал)")
    ax.grid(axis="y", visible=False)
    P.ru_ticks(ax, "x")
    headline(
        fig,
        "Устойчивого эффекта бурь на потребление не видно",
        "Банк: p = 0,12; Kion: p = 0,036, с поправкой Холма на четыре исхода — 0,14",
    )
    footnote(
        fig,
        "Интервалы по перестановкам (Walmart — HAC). «Чувствительность» — минимальный эффект,\n"
        "который тест обнаружил бы с вероятностью 80 % (по симуляции).",
    )
    P._save(fig, path)


# --------------------------------------------------------------------------- 3. attention


def attention(path) -> None:
    cfg = load_config()
    ctx = load_context()
    fc = forecast_series(load_forecasts(), ctx.index, cfg["forecast"]["horizon_days"])
    wiki = load_wikipedia()[cfg["wikipedia"]["articles"]]
    sl = slice("2021-10-24", "2021-11-12")
    k, f, v = ctx.loc[sl], fc.loc[sl], wiki.loc[sl]
    storm = k.kp_max >= cfg["storm"]["kp_threshold"]
    main, placebo = v.columns[:2]
    response = read_table("attention_response")
    response = response[response.article == "Геомагнитная буря"]
    att, calm = response.iloc[0], response.iloc[-1]

    style()
    fig, (a1, a2) = plt.subplots(
        2,
        1,
        figsize=(8.0, 6.4),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.5], "hspace": 0.35},
    )
    fig.subplots_adjust(left=0.1, right=0.97, top=0.8, bottom=0.15)
    for ax in (a1, a2):
        for day in k.index[storm]:
            ax.axvspan(
                day - pd.Timedelta(hours=12),
                day + pd.Timedelta(hours=12),
                color=BLUE,
                alpha=0.08,
                lw=0,
                zorder=0,
            )
        ax.grid(axis="x", visible=False)
    a1.plot(f.index, f.values, color=BLUE, lw=2.4)
    P._point(a1, f.index, f.values, color=BLUE, size=7)
    a1.set_ylim(0, 100)
    a1.set_title(
        "Прогноз NOAA: вероятность бури на завтра, %", loc="left", fontsize=12.5, color=P.INK_2
    )
    a2.plot(v.index, v[main], color=BLUE, lw=2.6)
    a2.plot(v.index, v[placebo], color=GRAY, lw=2.0)
    a2.set_ylim(0, v[main].max() * 1.15)
    a2.set_title("Просмотры статьи в Википедии в сутки", loc="left", fontsize=12.5, color=P.INK_2)
    a2.legend(
        handles=[
            P.Line2D([], [], color=BLUE, lw=2.6, label="«Геомагнитная буря»"),
            P.Line2D([], [], color=GRAY, lw=2.0, label="«Солнечная вспышка» (контроль)"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=11.5,
    )
    peak = v[main].idxmax()
    a2.annotate(
        f"{P.ru_number(v[main].max(), 0)}",
        (peak, v[main].max()),
        xytext=(8, 2),
        textcoords="offset points",
        fontsize=11,
        weight="bold",
    )
    a2.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    a2.set_xlim(v.index[0] - pd.Timedelta(hours=14), v.index[-1] + pd.Timedelta(hours=14))
    P.ru_ticks(a2, "y")
    headline(
        fig,
        "Прогноз бури разгоняет интерес к ней",
        "Октябрь–ноябрь 2021: просмотры растут вслед за прогнозом; голубым — дни бурь",
    )
    footnote(
        fig,
        f"По {P.ru_number(att.n, 0)} дням: +10 п.п. вероятности в прогнозе → "
        f"{pct(att.forecast_pct)} просмотров,\nв дни без бури — {pct(calm.forecast_pct)}.",
    )
    P._save(fig, path)


# --------------------------------------------------------------------------- 4. uplift


NAMES = {"x5": "X5", "lenta": "«Лента»", "megafon": "МегаФон (синтетика)"}
COLORS = {"x5": P.SERIES[0], "lenta": P.SERIES[1], "megafon": P.SERIES[2]}


def uplift(path) -> None:
    """Held-out gain curves: model chosen on one half of customers, curve on the other half."""
    held = read_table("uplift_heldout_curves")
    style()
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.78, bottom=0.17)
    ax.plot([0, 1], [0, 100], color=GRAY, lw=1.6, ls=(0, (4, 3)))
    handles = []
    for name, title in NAMES.items():
        c = held[held.dataset == name]
        if c.empty:
            continue
        color = COLORS[name]
        ax.fill_between(c.phi, 100 * c.ci_lo, 100 * c.ci_hi, color=color, alpha=0.15, lw=0)
        y = 100 * c.ig_over_ate_median.to_numpy()
        ax.plot(c.phi, y, color=color, lw=2.6)
        y30 = float(np.interp(0.3, c.phi, y))
        P._point(ax, 0.3, y30, color=color, size=10)
        ax.annotate(
            f"{P.ru_number(y30, 0)} %",
            (0.3, y30),
            xytext=(10, -8) if name == "lenta" else (-10, 6),
            textcoords="offset points",
            ha="left" if name == "lenta" else "right",
            va="top" if name == "lenta" else "bottom",
            fontsize=12.5,
            weight="bold",
            bbox={"boxstyle": "round,pad=0.15", "fc": P.SURFACE, "ec": "none", "alpha": 0.9},
            zorder=5,
        )
        handles.append(P.Line2D([], [], color=color, lw=2.6, label=title))
    handles.append(P.Line2D([], [], color=GRAY, lw=1.6, ls=(0, (4, 3)), label="случайный выбор"))
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=12)
    ax.axvline(0.3, color=P.AXIS, lw=1.0, zorder=0)
    ax.text(0.31, 4, "30 % клиентов", color=P.INK_2, fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.set_xlabel("доля клиентов, получивших рассылку (лучшие по модели)")
    ax.set_ylabel("% эффекта массовой рассылки")
    ax.xaxis.set_major_formatter(P.mpl.ticker.FuncFormatter(lambda x, _: f"{x * 100:.0f} %"))
    ax.grid(axis="x", visible=False)
    at30 = {
        name: P.ru_number(100 * np.interp(0.3, g.phi, g.ig_over_ate_median), 0)
        for name, g in held.groupby("dataset")
    }
    headline(
        fig,
        "X5: модель находит отзывчивых, «Лента»: нет",
        f"30 % лучших дают {at30['x5']} % эффекта в X5 и {at30['lenta']} % в «Ленте» "
        "(случайно — 30 %)",
    )
    footnote(
        fig,
        "Модель выбрана на одной половине клиентов, кривая — на другой; линия — медиана\n"
        "100 делений, полоса — 95 % интервал (бутстреп по клиентам). МегаФон — синтетика.",
    )
    P._save(fig, path)


def deciles(path) -> None:
    """Observed uplift by decile of predicted uplift (evaluation half)."""
    d = read_table("uplift_deciles")
    style()
    if BARE:  # paper: panels stacked to fit one text column
        fig, axes = plt.subplots(3, 1, figsize=(7, 7.6))
        fig.subplots_adjust(left=0.13, right=0.98, top=0.96, bottom=0.08, hspace=0.5)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(11, 5.2))
        fig.subplots_adjust(left=0.07, right=0.98, top=0.74, bottom=0.2, wspace=0.28)
    for ax, (name, title) in zip(axes, NAMES.items(), strict=True):
        g = d[d.dataset == name].sort_values("decile")
        ate = g.ate.iloc[0]
        v, e = 100 * g.uplift.to_numpy(), 196 * g.se.to_numpy()
        colors = [BLUE if x > 0 else P.ORANGE for x in v]
        ax.bar(g.decile, v, color=colors, width=0.72, zorder=3)
        ax.errorbar(g.decile, v, yerr=e, fmt="none", ecolor=P.INK_2, lw=1, capsize=0, zorder=4)
        ax.axhline(100 * ate, color=P.INK_2, lw=1, ls=(0, (4, 3)))
        ax.axhline(0, color=P.INK, lw=0.8)
        ax.set_title(f"{title}: в среднем +{P.ru_number(100 * ate, 2)} п.п.", loc="left")
        ax.set_xticks(range(1, 11))
        ax.grid(axis="x", visible=False)
        P.ru_ticks(ax, "y")
    if BARE:
        fig.supylabel("эффект рассылки, п.п. конверсии", x=0.01, fontsize=12)
        fig.supxlabel("дециль прогноза (1 — самые отзывчивые по модели)", y=0.0, fontsize=12)
    else:
        axes[0].set_ylabel("эффект рассылки, п.п. конверсии")
        fig.supxlabel("дециль прогноза (1 — самые отзывчивые по модели)", y=0.1, fontsize=12)
    headline(
        fig,
        "На реальных данных групп, которым рассылка вредит, не видно",
        "Фактический прирост конверсии по децилям прогноза модели (на отложенной половине)",
    )
    footnote(
        fig,
        "Оранжевым — децили, где рассылка снижает покупки; планки — 95 % интервал; пунктир — "
        "средний эффект. Модель выбрана на другой половине клиентов.",
    )
    P._save(fig, path)


def cost(path) -> None:
    """Gain of targeting over the better of mass mailing and no mailing vs contact cost."""
    c = read_table("uplift_cost")
    style()
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.78, bottom=0.17)
    handles = []
    for name, title in NAMES.items():
        g = c[c.dataset == name]
        color = COLORS[name]
        ax.fill_between(
            g.c_over_ate, 100 * g.gain_ci_lo, 100 * g.gain_ci_hi, color=color, alpha=0.15, lw=0
        )
        ax.plot(g.c_over_ate, 100 * g.gain_median, color=color, lw=2.6)
        handles.append(P.Line2D([], [], color=color, lw=2.6, label=title))
    ax.axhline(0, color=P.INK, lw=0.9)
    ax.axvline(1, color=P.AXIS, lw=1)
    ax.text(
        1.03,
        70,
        "дороже среднего\nэффекта: массовая\nв убыток",
        color=P.INK_2,
        fontsize=10.5,
        va="top",
    )
    ax.set_xlim(0, 1.5)
    ax.set_xlabel("стоимость контакта / средний эффект рассылки")
    ax.set_ylabel("выигрыш, % эффекта массовой рассылки")
    ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0, 0.66), frameon=False, fontsize=12
    )
    ax.grid(axis="x", visible=False)
    P.ru_ticks(ax, "x")
    headline(
        fig,
        "X5: адресность окупается при дорогом контакте",
        "Прирост прибыли от рассылки по модели против лучшего из «всем» и «никому»",
    )
    footnote(
        fig,
        "Модель и охват выбраны на одной половине клиентов, прибыль — на другой; полоса — 95 %\n"
        "интервал (бутстреп по клиентам). МегаФон — синтетика. Маржа и цена контакта не измерены.",
    )
    P._save(fig, path)


def protocol(path) -> None:
    """How often each protocol reports a gain: no gain, no gain with a leak, a real gain."""
    d = read_table("protocol_simulation").query("n == 20000")
    methods = {
        "same_data": "Выбор и оценка на\nодних данных",
        "repeated_splits": "Повторные\nделения",
        "median_interval": "Медианный интервал\n(Generic ML)",
        "separate_bootstrap": "Раздельный\nбутстреп",
    }
    panels = [
        ("placebo", 0.0, "Выгоды нет"),
        ("leak", 0.1, "Выгоды нет, есть утечка"),
        ("effect", 0.06, "Выгода есть"),
    ]
    style()
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4 if BARE else 5.6), sharey=True)
    fig.subplots_adjust(
        left=0.19, right=0.98, top=0.84 if BARE else 0.7, bottom=0.2 if BARE else 0.24, wspace=0.1
    )
    ys = np.arange(len(methods))[::-1]
    for ax, (scenario, strength, title) in zip(axes, panels, strict=True):
        g = d[(d.scenario == scenario) & (d.strength == strength)].set_index(["audit", "inference"])
        for y, method in zip(ys, methods, strict=True):
            audited = 100 * g.loc[(True, method), "claim_rate"]
            raw = 100 * g.loc[(False, method), "claim_rate"]
            if scenario == "leak":
                ax.plot([audited, raw], [y, y], color=P.AXIS, lw=2, zorder=2)
                P._point(ax, raw, y, color=P.ORANGE, size=11)
                ax.annotate(f"{P.ru_number(raw, 0)} %", (raw, y), xytext=(9, 0),
                            textcoords="offset points", va="center", fontsize=12)  # fmt: skip
            P._point(ax, audited, y, color=BLUE, size=11)
            above = scenario == "leak"
            ax.annotate(f"{P.ru_number(audited, 0)} %", (audited, y),
                        xytext=(0, 9) if above else (9, 0), textcoords="offset points",
                        ha="center" if above else "left", va="bottom" if above else "center",
                        fontsize=12)  # fmt: skip
        ax.set_title(title, loc="left")
        ax.set_xlim(-6, 108)
        ax.set_ylim(-0.6, len(methods) - 0.4)
        ax.set_xticks([0, 50, 100], ["0 %", "50 %", "100 %"])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, methods.values())
    axes[0].tick_params(axis="y", labelsize=12)
    fig.supxlabel(
        "как часто протокол объявляет, что адресная рассылка выгодна",
        x=0.585, y=0.03 if BARE else 0.1, fontsize=12,
    )  # fmt: skip
    dots = [("с проверкой", BLUE), ("без проверки", P.ORANGE)]
    axes[1].legend(
        handles=[P.Line2D([], [], marker="o", ls="", ms=9, color=c, label=k) for k, c in dots],
        loc="lower right", bbox_to_anchor=(1.02, 0.03), fontsize=11, handletextpad=0.2,
    )  # fmt: skip
    headline(
        fig,
        "Проверка признаков убирает ложную выгоду от утечки",
        "Симуляция на клиентах X5: первые две панели — ложные находки, третья — верные",
    )
    reps = int(d.replications.min())
    footnote(
        fig,
        f"{reps} повторов по 20 000 клиентов. Утечка: у 10 % купивших в группе рассылки признак "
        "обновлён после неё. Выгода: средний эффект 6 п.п.",
    )
    P._save(fig, path)


def simple_rules(path) -> None:
    """Uplift model against the targeting rules that need no uplift model."""
    d = read_table("h5_simple_rules")
    rules = {
        "uplift_model": "Uplift-модель",
        "rare_buyers": "Редкие покупатели",
        "unlikely_buyers": "Маловероятные\nпокупатели",
        "likely_buyers": "Вероятные\nпокупатели",
    }
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.4) if BARE else (10, 5.6), sharey=True)
    fig.subplots_adjust(
        left=0.24 if BARE else 0.19,
        right=0.98,
        top=0.88 if BARE else 0.74,
        bottom=0.2 if BARE else 0.24,
        wspace=0.08,
    )
    ys = np.arange(len(rules))[::-1]
    for ax, name in zip(axes, ("x5", "lenta"), strict=True):
        g = d[d.dataset == name].set_index("rule")
        ax.axvline(30, color=GRAY, lw=1.6, ls=(0, (4, 3)), zorder=1)
        for y, rule in zip(ys, rules, strict=True):
            if rule not in g.index:
                ax.text(31.5, y, "не считалось", color=P.MUTED, fontsize=11, va="center")
                continue
            r = 100 * g.loc[rule, ["share_of_effect_at_30", "ci_lo", "ci_hi"]].astype(float)
            color = BLUE if rule == "uplift_model" else GRAY
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=color, lw=2.6, zorder=2)
            P._point(ax, r.share_of_effect_at_30, y, color=color, size=11)
            ax.annotate(f"{P.ru_number(r.share_of_effect_at_30, 0)} %",
                        (r.share_of_effect_at_30, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=12)  # fmt: skip
        ax.set_title(P.DATASET_TITLES[name], loc="left")
        ax.set_xlim(0, 75)
        ax.set_ylim(-0.6, len(rules) - 0.4)
        ax.set_xticks([0, 30, 60], ["0 %", "30 %", "60 %"])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, rules.values())
    axes[0].tick_params(axis="y", labelsize=12)
    fig.supxlabel(
        "доля эффекта массовой рассылки, если писать 30 % клиентов",
        x=0.585, y=0.03 if BARE else 0.1, fontsize=12,
    )  # fmt: skip
    headline(
        fig,
        "X5: писать вероятным покупателям хуже, чем наугад",
        "Uplift-модель против простых правил отбора; пунктир — случайный выбор",
    )
    footnote(
        fig,
        "Модель выбрана на одной половине клиентов, эффект измерен на другой; линия — "
        "95 % интервал (бутстреп по клиентам).",
    )
    P._save(fig, path)


def main() -> None:
    out = get_paths().figures
    ablation(out / "summary_ablation.png")
    effects(out / "summary_effects.png")
    attention(out / "summary_attention.png")
    if (get_paths().results / "uplift_heldout_curves.csv").exists():
        uplift(out / "summary_uplift.png")
        deciles(out / "summary_deciles.png")
        cost(out / "summary_cost.png")
        protocol(out / "summary_protocol.png")
        simple_rules(out / "summary_rules.png")
        global BARE
        BARE = True
        uplift(out / "paper_uplift.png")
        deciles(out / "paper_deciles.png")
        cost(out / "paper_cost.png")
        protocol(out / "paper_protocol.png")
        simple_rules(out / "paper_rules.png")
        BARE = False
    print("summary figures ->", out)


if __name__ == "__main__":
    main()
