"""Рисунки проекта в едином стиле.

Принципы (метод dataviz): тонкие линии и маркеры, один гладкий фон, гридлайны-волоски, подписи
нейтральным цветом текста (цвет серии несут только метки), фиксированный порядок категориальных
цветов, одна ось (никаких двойных осей), легенда обязательна при двух и более сериях.
Палитра — документированная категориальная палитра (первые четыре слота проходят проверку
CVD-различимости на смежных парах; слоты 3–4 светлее 3:1 к фону, поэтому серии подписаны).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.dates
import matplotlib.ticker
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .uplift import LEARNERS

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUE, ORANGE, AQUA, YELLOW = SERIES[:4]
LEARNER_COLORS = {
    "S-learner": BLUE,
    "T-learner": ORANGE,
    "Class-transform": AQUA,
    "X-learner": YELLOW,
    "DR-learner": SERIES[4],
    "R-learner": SERIES[6],
    "Random": MUTED,
}
LEARNER_LABELS = {
    "S-learner": "S-learner",
    "T-learner": "T-learner",
    "Class-transform": "Трансформация класса",
    "X-learner": "X-learner",
    "DR-learner": "DR-learner",
    "R-learner": "R-learner",
    "Random": "Случайный отбор",
}
DATASET_TITLES = {"x5": "X5 RetailHero", "lenta": "«Лента»", "megafon": "МегаФон (синтетика)"}


def apply_style() -> None:
    """Единый стиль matplotlib."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.titlesize": 10,
            "axes.titleweight": "normal",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 1.6,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "savefig.dpi": 200,
            "figure.dpi": 100,
        }
    )


def ru_number(value: float, digits: int = 1) -> str:
    """Число с десятичной запятой и обычным минусом-тире (типографика русского текста)."""
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def ru_ticks(ax, axis: str = "y") -> None:
    """Десятичная запятая на подписях делений оси."""

    def fmt(v, _):
        return f"{v:g}".replace(".", ",").replace("-", "−")

    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(mpl.ticker.FuncFormatter(fmt))


def _save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def _point(ax, x, y, color=BLUE, size=6.0):
    """Маркер >= 8 px с кольцом цвета фона."""
    ax.plot(x, y, "o", ms=size, color=color, mec=SURFACE, mew=1.4, zorder=4)


# ------------------------------------------------------- баннер


def plot_banner(ctx: pd.DataFrame, path: str | Path, threshold: float = 4.0) -> Path:
    """Суточный максимум Kp за 2018–2022 гг.; дни с Kp >= порога выделены."""
    apply_style()
    fig, ax = plt.subplots(figsize=(12, 2.7))
    storm = ctx.kp_max >= threshold
    ax.bar(ctx.index[~storm], ctx.kp_max[~storm], width=1.0, color=AXIS, lw=0)
    ax.bar(ctx.index[storm], ctx.kp_max[storm], width=1.0, color=BLUE, lw=0)
    ax.axhline(threshold, color=MUTED, lw=0.7, zorder=1)
    ax.text(
        ctx.index[0],
        threshold + 0.2,
        f" Kp = {threshold:g} ",
        color=INK_2,
        fontsize=8.5,
        va="bottom",
        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0},
        zorder=5,
    )
    ax.set_ylim(0, 9.4)
    ax.set_xlim(ctx.index[0], ctx.index[-1])
    ax.set_yticks([0, 3, 6, 9])
    ax.grid(axis="x", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_title(
        f"Геомагнитная активность: суточный максимум Kp, 2018–2022  ·  "
        f"{int(storm.sum())} дней с Kp ≥ {threshold:g} ({ru_number(100 * storm.mean())} %)",
        color=INK,
    )
    return _save(fig, path)


# ------------------------------------------------------- лес эффектов


def plot_forest(rows: pd.DataFrame, path: str | Path, xlabel: str) -> Path:
    """Лес-график оценок для активных дней с 95 % интервалами.

    Столбцы ``rows``: group, label, est, lo, hi, p_text, mde_text. Все точки одного цвета
    (категории номинальные); названия групп — над своими строками.
    """
    apply_style()
    ys, headers, y, prev = [], [], 0.0, None
    for g in rows.group:
        if g != prev:
            y += 0.45 if prev is not None else 0.0
            headers.append((y, g))
            y += 0.95
            prev = g
        ys.append(y)
        y += 1.0
    fig, ax = plt.subplots(figsize=(8.8, 0.4 * (len(rows) + len(headers)) + 1.2))
    ax.axvline(0, color=INK_2, lw=0.9, zorder=2)
    for yy, (_, r) in zip(ys, rows.iterrows(), strict=True):
        ax.plot([r.lo, r.hi], [yy, yy], color=BLUE, lw=2.0, solid_capstyle="round", zorder=3)
        _point(ax, r.est, yy)
    ax.set_yticks(ys)
    ax.set_yticklabels(rows.label, color=INK, fontsize=9)
    ax.tick_params(axis="y", pad=6)
    ax.set_ylim(max(ys) + 0.7, -0.7)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    xmax = max(abs(rows.lo).max(), abs(rows.hi).max()) * 1.08
    ax.set_xlim(-xmax, xmax)
    ru_ticks(ax, "x")
    for yy, g in headers:
        ax.annotate(
            g,
            xy=(0, yy),
            xycoords=ax.get_yaxis_transform(),
            xytext=(-6, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            color=MUTED,
            fontsize=8.5,
            fontweight="bold",
        )
    col2 = 1.19
    top = headers[0][0]
    for x, head in ((1.02, "p (перест.)"), (col2, "MDE₈₀")):
        ax.text(
            x, top, head, transform=ax.get_yaxis_transform(), color=MUTED, fontsize=8, va="center"
        )
    for yy, (_, r) in zip(ys, rows.iterrows(), strict=True):
        ax.text(1.02, yy, r.p_text, transform=ax.get_yaxis_transform(), color=INK_2, va="center")
        ax.text(col2, yy, r.mde_text, transform=ax.get_yaxis_transform(), color=INK_2, va="center")
    return _save(fig, path)


# ------------------------------------------------------- событийное исследование


def plot_event_study(events: pd.DataFrame, path: str | Path, titles: dict[str, str]) -> Path:
    """Эффект в днях −3…+5 относительно активного дня: небольшие кратные панели."""
    apply_style()
    sources = list(titles)
    fig, axes = plt.subplots(1, len(sources), figsize=(2.85 * len(sources), 2.9), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, sources, strict=True):
        d = events[events.source == key]
        ax.axvspan(d.k.min() - 0.5, -0.5, color=GRID, alpha=0.55, lw=0)
        ax.axhline(0, color=INK_2, lw=0.8, zorder=2)
        ax.errorbar(
            d.k,
            d.beta_pct,
            yerr=1.96 * d.se_pct,
            fmt="none",
            ecolor=BLUE,
            elinewidth=1.4,
            capsize=0,
            zorder=3,
        )
        _point(ax, d.k, d.beta_pct)
        ax.set_title(titles[key], loc="left", fontsize=9.5, color=INK, pad=15)
        ax.text(
            0.0,
            1.02,
            f"предтренды: p = {ru_number(d.joint_lead_p.iloc[0], 2)}",
            transform=ax.transAxes,
            fontsize=7.5,
            color=INK_2,
            va="bottom",
        )
        ax.set_xlabel("дни относительно активного дня")
        ax.set_xticks(range(int(d.k.min()), int(d.k.max()) + 1, 2))
        ru_ticks(ax, "y")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("эффект, % (95 % ДИ)")
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------- ablation


def plot_ablation(table: pd.DataFrame, path: str | Path) -> Path:
    """Naive storm-vs-calm estimate vs full spec (1): 95 % HAC intervals for each dataset."""
    apply_style()
    labels = {
        ("M5", "ln_units[all]"): "Walmart: продажи",
        ("Kion", "ln_hours"): "Kion: время просмотра",
        ("X5", "ln_receipts"): "X5: число чеков",
        ("Bank", "ln_tx[all]"): "Банк: все операции",
    }
    keys = [k for k in labels if ((table.dataset == k[0]) & (table.outcome == k[1])).any()]
    fig, ax = plt.subplots(figsize=(7.2, 0.75 * len(keys) + 1.1))
    for i, key in enumerate(keys):
        d = table[(table.dataset == key[0]) & (table.outcome == key[1])]
        for row, color, dy in ((d.iloc[0], MUTED, -0.17), (d.iloc[-1], BLUE, 0.17)):
            lo, hi = row.beta_pct - 1.96 * row.se_hac_pct, row.beta_pct + 1.96 * row.se_hac_pct
            ax.plot([lo, hi], [i + dy] * 2, color=color, lw=2.2, zorder=3)
            _point(ax, row.beta_pct, i + dy, color=color)
    ax.axvline(0, color=INK_2, lw=1.0, zorder=2)
    ax.set_yticks(range(len(keys)), [labels[k] for k in keys])
    ax.invert_yaxis()
    ax.set_xlabel("отличие активного дня, % (оценка и 95 % интервал HAC)")
    ax.grid(axis="y", visible=False)
    ru_ticks(ax, "x")
    handles = [
        Line2D([], [], color=MUTED, lw=2.2, label="наивно: активные дни против спокойных"),
        Line2D([], [], color=BLUE, lw=2.2, label="календарь, тренд, погода (спецификация 1)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------- uplift


def plot_uplift_curves(curves: pd.DataFrame, path: str | Path) -> Path:
    """IG(φ)/ATE: доля эффекта массовой рассылки, достигаемая при охвате φ лучших клиентов."""
    apply_style()
    names = [d for d in DATASET_TITLES if d in set(curves.dataset)]
    fig, axes = plt.subplots(1, len(names), figsize=(3.9 * len(names), 3.3))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names, strict=True):
        d = curves[curves.dataset == name]
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1.0, zorder=1)  # случайный отбор в среднем
        ax.axhline(1, color=MUTED, lw=0.7, zorder=1)
        for model in LEARNERS:
            m = d[d.model == model]
            ax.plot(m.phi, m.ig_over_ate, color=LEARNER_COLORS[model], lw=1.7, zorder=3)
        ax.set_title(DATASET_TITLES[name], fontsize=10)
        ax.set_xlabel("доля охвата φ")
        ax.set_xlim(0, 1)
        ax.text(0.99, 1.0, "массовая рассылка", color=INK_2, fontsize=7.5, ha="right", va="bottom")
        ru_ticks(ax, "y")
        ru_ticks(ax, "x")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("эффект / эффект массовой рассылки")
    handles = [
        Line2D([], [], color=LEARNER_COLORS[m], lw=2, label=LEARNER_LABELS[m]) for m in LEARNERS
    ]
    handles.append(Line2D([], [], color=AXIS, lw=1.5, label="случайный отбор"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    return _save(fig, path)


def plot_profit_gain(profits: pd.DataFrame, path: str | Path) -> Path:
    """Прирост прибыли адресной рассылки (медиана по делениям) в зависимости от стоимости."""
    apply_style()
    names = [d for d in DATASET_TITLES if d in set(profits.dataset)]
    fig, axes = plt.subplots(1, len(names), figsize=(3.9 * len(names), 3.0))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names, strict=True):
        d = profits[profits.dataset == name].sort_values("c_over_ate")
        x = np.arange(len(d))
        ax.axhline(0, color=INK_2, lw=0.8, zorder=2)
        ax.vlines(x, d.gain_ci_lo, d.gain_ci_hi, color=BLUE, lw=2.0, zorder=3)
        _point(ax, x, d.gain_median)
        ax.set_xticks(x)
        ax.set_xlim(-0.5, len(d) - 0.5)
        ax.set_title(DATASET_TITLES[name], fontsize=10)
        ax.set_xlabel("стоимость рассылки / средний эффект, c/τ̄")
        ru_ticks(ax, "y")
        ax.set_xticklabels([ru_number(v, 2) for v in d.c_over_ate])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("прирост прибыли, доля маржи m на клиента")
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------- внимание и прогноз


def plot_attention_timeline(
    ctx: pd.DataFrame,
    forecast: pd.Series,
    views: pd.DataFrame,
    path: str | Path,
    start: str,
    end: str,
    threshold: float = 4.0,
) -> Path:
    """Kp, прогноз NOAA и просмотры Википедии вокруг сильной бури (три панели с общей осью)."""
    apply_style()
    sl = slice(start, end)
    k, f, v = ctx.loc[sl], forecast.loc[sl], views.loc[sl]
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 6.2), sharex=True, gridspec_kw={"hspace": 0.42})
    storm = k.kp_max >= threshold
    axes[0].bar(k.index[~storm], k.kp_max[~storm], width=0.8, color=AXIS)
    axes[0].bar(k.index[storm], k.kp_max[storm], width=0.8, color=BLUE)
    axes[0].axhline(threshold, color=MUTED, lw=0.7)
    axes[0].set_ylim(0, 9)
    axes[0].set_yticks([0, 3, 6, 9])
    axes[0].set_title(
        "Фактический Kp (суточный максимум); синие столбцы — дни с Kp ≥ 4", fontsize=9
    )
    axes[1].plot(f.index, f.values, color=BLUE, lw=1.8)
    _point(axes[1], f.index, f.values, size=4.5)
    axes[1].set_ylim(0, 100)
    axes[1].set_title(
        "Прогноз NOAA: вероятность Kp ≥ 4 на день, выпущенный накануне, %", fontsize=9
    )
    cols = list(views.columns)
    axes[2].plot(v.index, v[cols[0]], color=BLUE, lw=1.8, label="«Геомагнитная буря»")
    axes[2].plot(v.index, v[cols[1]], color=MUTED, lw=1.4, label="«Солнечная вспышка» (плацебо)")
    axes[2].set_title("Просмотры русской Википедии в сутки", fontsize=9)
    axes[2].legend(loc="upper right")
    axes[2].set_ylim(bottom=0)
    peak = k.kp_max.idxmax()
    axes[0].annotate(
        f"{peak:%d.%m}: Kp {ru_number(k.kp_max.max())}",
        (peak, k.kp_max.max()),
        xytext=(24, -4),
        textcoords="offset points",
        color=INK_2,
        fontsize=8,
        va="top",
    )
    for ax in axes:
        ax.grid(axis="x", visible=False)
    axes[2].xaxis.set_major_locator(mpl.dates.DayLocator(interval=3))
    axes[2].xaxis.set_major_formatter(mpl.dates.DateFormatter("%d.%m"))
    axes[2].set_xlim(v.index[0] - pd.Timedelta(hours=14), v.index[-1] + pd.Timedelta(hours=14))
    return _save(fig, path)


def plot_forecast_roc(roc: pd.DataFrame, skill: pd.DataFrame, path: str | Path) -> Path:
    """ROC-кривые прогноза P(Kp >= 4) по горизонтам 1–3 суток."""
    apply_style()
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1.0)
    auc = skill[skill.score == "P(Kp>=4)"].set_index("h").auc_vs_storm
    for h, color in zip((1, 2, 3), (BLUE, ORANGE, AQUA), strict=True):
        d = roc[roc.h == h]
        ax.plot(
            d.fpr, d.tpr, color=color, lw=1.8, label=f"{h} сут. вперёд (AUC {ru_number(auc[h], 3)})"
        )
    ax.set_xlabel("доля ложных тревог")
    ax.set_ylabel("доля найденных активных дней")
    ax.set_aspect("equal")
    ru_ticks(ax, "x")
    ru_ticks(ax, "y")
    ax.legend(loc="lower right")
    ax.set_title("Прогноз NOAA против фактической активности (Kp ≥ 4)", fontsize=9)
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


# ------------------------------------------------------- мощность


def plot_power(curves: pd.DataFrame, summary: pd.DataFrame, path: str | Path) -> Path:
    """Кривые мощности: перестановочный тест и HAC; отмечены мощность 80 % и размер 5 %."""
    apply_style()
    cases = list(dict.fromkeys(zip(curves.source, curves.outcome, strict=True)))
    ncol = 4
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol, 2.45 * nrow), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (source, outcome) in zip(axes, cases, strict=False):
        d = curves[(curves.source == source) & (curves.outcome == outcome)]
        s = summary[(summary.source == source) & (summary.outcome == outcome)].iloc[0]
        ax.axhline(0.8, color=AXIS, lw=0.8, zorder=1)
        ax.axhline(0.05, color=AXIS, lw=0.8, zorder=1)
        ax.plot(d.effect_pct, d.power_perm, color=BLUE, lw=1.8, zorder=3)
        ax.plot(d.effect_pct, d.power_hac, color=ORANGE, lw=1.8, zorder=3)
        if np.isfinite(s.mde80_perm_pct):
            ax.plot(
                [s.mde80_perm_pct], [0.8], "o", ms=6, color=BLUE, mec=SURFACE, mew=1.4, zorder=4
            )
            ax.text(
                s.mde80_perm_pct + 0.6,
                0.72,
                f"{ru_number(s.mde80_perm_pct)} %",
                color=INK_2,
                fontsize=8,
                va="top",
            )
        ax.set_title(f"{source}: {outcome}", fontsize=8.5, color=INK)
        ax.set_ylim(0, 1.02)
        ru_ticks(ax, "y")
        ax.grid(axis="x", visible=False)
    for ax in axes[len(cases) :]:
        ax.set_visible(False)
    for ax in axes[: len(cases)][-ncol:]:
        ax.set_xlabel("истинный эффект, %")
    for ax in axes[::ncol]:
        ax.set_ylabel("доля отвержений")
    handles = [
        Line2D([], [], color=BLUE, lw=2, label="рандомизационный тест"),
        Line2D([], [], color=ORANGE, lw=2, label="HAC (Ньюи–Уэст)"),
        Line2D([], [], color=AXIS, lw=1.5, label="5 % (размер) и 80 % (мощность)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    return _save(fig, path)
