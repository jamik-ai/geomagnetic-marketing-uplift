"""Обозреватель результатов исследования (Streamlit).

Приложение читает только готовые таблицы ``reports/results/*.csv`` и рисунки
``reports/figures`` — данные (транзакции, чеки, просмотры) ему не нужны и в репозитории
не хранятся. Запуск: ``make app`` или ``streamlit run app/streamlit_app.py``.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from geomag.io import read_table
from geomag.paths import get_paths
from geomag.plotting import BLUE, INK_2, LEARNER_COLORS, LEARNER_LABELS, MUTED, ORANGE, ru_number

st.set_page_config(page_title="Геомагнитная активность и потребление", layout="wide")

PAGES = [
    "Обзор",
    "H1–H2: эффект бури",
    "H3: прогноз и внимание",
    "H4: сегменты клиентов",
    "H5: uplift-таргетинг",
    "Мощность и надёжность",
    "Данные и воспроизводимость",
]
VERDICTS = pd.DataFrame(
    [
        (
            "H1",
            "Эффект бури сохраняется после контроля календаря, погоды и COVID",
            "Не подтверждена: банк +0,9 % (p = 0,12), X5 и Walmart ≈ 0; время просмотра Kion p = 0,036, с поправкой Холма 0,14",
        ),
        (
            "H2",
            "Замещение офлайн → онлайн в дни бурь",
            "Не подтверждена: разность каналов в банке −0,4 %, 95 % интервал [−2,7; 1,9]",
        ),
        (
            "H3a",
            "Публичный прогноз бури повышает внимание к ней (разведочная)",
            "Подтверждена: +11,9 % просмотров статьи за 10 п.п. вероятности, у плацебо-статьи +2,4 %",
        ),
        (
            "H3b",
            "Эффект ожидания отличим от физиологии (прогноз × факт)",
            "Не подтверждена: p ≥ 0,16",
        ),
        (
            "H4",
            "Неоднородность отклика по сегментам",
            "Не подтверждена: в банке p = 0,31 и 0,73; на X5 одна разница из двух (p = 0,043) не проходит поправку",
        ),
        (
            "H5",
            "Uplift-таргетинг эффективнее массовой рассылки",
            "Частично: на X5 окупается только при дорогом контакте; на «Ленте» не подтверждена; МегаФон — синтетика",
        ),
    ],
    columns=["Гипотеза", "Формулировка", "Итог"],
)


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return read_table(name)


def figure(name: str) -> None:
    path = get_paths().figures / name
    if path.exists():
        st.image(str(path))
    else:
        st.info(f"Рисунок {name} не найден: выполните `make figures`.")


def forest(df: pd.DataFrame, label: str = "label") -> alt.Chart:
    """Оценка и 95 % интервал по строкам (одна серия — один цвет)."""
    base = alt.Chart(df).encode(y=alt.Y(f"{label}:N", sort=None, title=None))
    rule = base.mark_rule(color=BLUE, strokeWidth=2).encode(
        x=alt.X("lo:Q", title="эффект, %"), x2="hi:Q"
    )
    point = base.mark_point(
        filled=True, color=BLUE, size=80, stroke="#fcfcfb", strokeWidth=1.5
    ).encode(
        x="est:Q",
        tooltip=[
            alt.Tooltip(f"{label}:N", title="Исход"),
            alt.Tooltip("est:Q", format=".2f", title="Оценка, %"),
            alt.Tooltip("lo:Q", format=".2f", title="Нижняя граница"),
            alt.Tooltip("hi:Q", format=".2f", title="Верхняя граница"),
        ],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=INK_2).encode(x="x:Q")
    return (zero + rule + point).properties(height=36 * len(df) + 40)


def overview() -> None:
    st.title("Геомагнитная активность и потребительское поведение")
    st.caption(
        "Причинный анализ офлайн- и онлайн-потребления · банк, X5 RetailHero, MTS Kion · uplift-таргетинг"
    )
    bank, series = table("bank_h1_h2"), table("h1_series")
    perm = table("h1_perm_beta0").set_index("source")
    profit = table("h5_x5_profit_splits")
    all_ops = bank[(bank.outcome == "ln_tx[all]") & (bank.lags == 0)].iloc[0]
    x5 = series[
        (series.source == "X5")
        & (series.outcome == "ln_receipts")
        & (series.spec == "(2) +weather")
        & (series.lags == 0)
    ].iloc[0]
    kion = series[
        (series.source == "Kion")
        & (series.outcome == "ln_hours")
        & (series.spec == "(2) +weather")
        & (series.lags == 0)
    ].iloc[0]
    best = profit.sort_values("c_over_ate").iloc[-1]
    cols = st.columns(4)
    cols[0].metric(
        "Банк: число операций в дни бурь",
        f"{all_ops.beta_pct:+.1f} %".replace(".", ","),
        f"p (перест.) = {ru_number(all_ops.p_perm, 3)}",
        delta_color="off",
        delta_arrow="off",
    )
    cols[1].metric(
        "X5: число чеков",
        f"{x5.b0_pct:+.1f} %".replace(".", ","),
        f"p (перест.) = {ru_number(perm.loc['X5', 'p_perm'], 3)}",
        delta_color="off",
        delta_arrow="off",
    )
    cols[2].metric(
        "Kion: время просмотра",
        f"{kion.b0_pct:+.1f} %".replace(".", ","),
        f"p (перест.) = {ru_number(perm.loc['Kion hours', 'p_perm'], 3)}",
        delta_color="off",
        delta_arrow="off",
    )
    cols[3].metric(
        "Uplift на X5: прирост прибыли",
        f"{best.gain_median:.4f} m".replace(".", ","),
        f"при c/τ̄ = {ru_number(best.c_over_ate, 2)}; 95 % ДИ [{ru_number(best.gain_ci_lo, 4)}; "
        f"{ru_number(best.gain_ci_hi, 4)}]",
        delta_color="off",
        delta_arrow="off",
    )
    st.markdown(
        "Эффект бурь на потребление **не обнаружен**: оценки в банке, X5 и Walmart неотличимы от нуля, замещения офлайн → онлайн нет. Единственная положительная оценка — время "
        "просмотра в Kion, и она не проходит поправку на множественность. **Адресная рассылка** по модели uplift на X5 "
        "выигрывает у массовой, только когда контакт стоит почти столько же, сколько приносит в среднем; на «Ленте» "
        "выигрыша нет, а набор МегаФона синтетический и служит проверкой методов."
    )
    figure("fig_forest_h1_h2.png")
    st.subheader("Гипотезы и итоги")
    st.dataframe(VERDICTS, hide_index=True, width="stretch")


def effects() -> None:
    st.header("H1–H2: эффект геомагнитной бури на потребление")
    st.markdown(
        "Эффект в день бури (Kp ≥ 4) при контроле календаря, погоды, локдауна и тренда; "
        "интервал — оценка ± 1,96 SD перестановочного распределения."
    )
    power = table("power_summary")
    source = st.radio("Источник", ["Банк", "X5", "Kion"], horizontal=True)
    if source == "Банк":
        bank = table("bank_h1_h2")
        d = bank[bank.lags == 0].copy()
        d = d[~d.outcome.str.startswith(("PLACEBO", "ln_ticket", "online share"))]
        keys = {
            "ln_tx[all]": "ln операций, все",
            "ln_tx[offline]": "ln операций, офлайн",
            "ln_tx[online]": "ln операций, онлайн",
            "H2 diff: ln_tx[online]-ln_tx[offline]": "онлайн − офлайн",
        }
        d = d[d.outcome.isin(keys)].assign(label=lambda x: x.outcome.map(keys))
        by_outcome = power[power.source == "Банк"].set_index("outcome")
        d["est"], d["half"] = d.beta_pct, 1.96 * d.label.map(by_outcome.perm_sd_pct)
        d["p_mc"] = d.label.map(by_outcome.p_mc)
        shown = d[["label", "beta_pct", "se_pct", "p_hac", "p_perm", "p_mc", "storm_days"]]
    else:
        series = table("h1_series")
        d = series[
            (series.source == source) & (series.spec == "(2) +weather") & (series.lags == 0)
        ].copy()
        names = {
            "ln_receipts": "ln чеков",
            "ln_mean_check": "ln среднего чека",
            "ln_clients": "ln клиентов",
            "ln_views": "ln просмотров",
            "ln_hours": "ln часов просмотра",
            "ln_users": "ln пользователей",
        }
        d["label"] = d.outcome.map(names)
        by_outcome = power[power.source == source].set_index("outcome")
        d = d[d.label.isin(by_outcome.index)]
        d["est"], d["half"] = d.b0_pct, 1.96 * d.label.map(by_outcome.perm_sd_pct)
        d["p_mc"] = d.label.map(by_outcome.p_mc)
        shown = d[["label", "b0_pct", "b0_se", "p_mc", "storm_days"]]
    d["lo"], d["hi"] = d.est - d.half, d.est + d.half
    st.altair_chart(forest(d[["label", "est", "lo", "hi"]]), width="stretch")
    st.dataframe(shown.round(3), hide_index=True, width="stretch")

    st.subheader("Событийное исследование")
    ev = table("h1_event_study")
    name = st.selectbox("Ряд", list(ev.source.unique()))
    e = ev[ev.source == name].assign(
        lo=lambda x: x.beta_pct - 1.96 * x.se_pct, hi=lambda x: x.beta_pct + 1.96 * x.se_pct
    )
    base = alt.Chart(e).encode(x=alt.X("k:O", title="дни относительно бури"))
    chart = (
        alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=INK_2).encode(y="y:Q")
        + base.mark_rule(color=BLUE, strokeWidth=2).encode(
            y=alt.Y("lo:Q", title="эффект, %"), y2="hi:Q"
        )
        + base.mark_point(
            filled=True, color=BLUE, size=80, stroke="#fcfcfb", strokeWidth=1.5
        ).encode(
            y="beta_pct:Q",
            tooltip=[
                "k",
                alt.Tooltip("beta_pct:Q", format=".2f"),
                alt.Tooltip("se_pct:Q", format=".2f"),
            ],
        )
    ).properties(height=280)
    st.altair_chart(chart, width="stretch")
    st.caption(f"Совместный тест предтрендов (k < 0): p = {ru_number(e.joint_lead_p.iloc[0], 2)}.")
    st.subheader("MCC-категории (банк)")
    mcc = table("bank_mcc_table")
    st.write(
        f"Категорий: {len(mcc)}; значимых после поправки Бенджамини–Хохберга (q < 0,05): {int(mcc.sig_q05.sum())}."
    )
    st.dataframe(mcc.head(15).round(3), hide_index=True, width="stretch")


def forecast_page() -> None:
    st.header("H3: прогноз × факт и внимание к бурям")
    st.markdown(
        "Ячейки: **ожидание** — прогноз без бури, **физиология** — буря без прогноза, "
        "**совместно** — прогноз и буря. Прогноз — вероятность Kp ≥ 4 (сумма «Active», «Minor» и «Major») в отчёте NOAA, выпущенном накануне."
    )
    thr = st.select_slider("Порог прогноза P(Kp ≥ 4), %", options=[30, 40, 50], value=40)
    t = table("h3_noaa_2x2")
    t = t[t.thr == thr]
    wide = t.pivot(index="outcome", columns="cell", values="beta_pct").round(2)
    wide.columns = [
        {"f10": "ожидание, %", "f01": "физиология, %", "f11": "совместно, %"}[c]
        for c in wide.columns
    ]
    wide["p: ожидание = физиология"] = t.groupby("outcome").p_expect_eq_physio.first().round(3)
    wide["p: аддитивность"] = t.groupby("outcome").p_additive.first().round(3)
    st.dataframe(wide, width="stretch")
    st.subheader("Внимание (просмотры Википедии)")
    st.dataframe(table("attention_response"), hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        figure("fig_attention_timeline.png")
    with right:
        figure("fig_forecast_roc.png")


def segments_page() -> None:
    st.header("H4: сегменты клиентов")
    st.markdown(
        "Сегменты строятся по поведению на половине клиентов, реакция на бурю оценивается на другой."
    )
    st.subheader("X5 RetailHero")
    st.dataframe(table("h4_segment_profiles").round(3), hide_index=True, width="stretch")
    st.dataframe(table("h4_segments").round(3), hide_index=True, width="stretch")
    st.subheader("Банк: автоэнкодер + K-means")
    st.dataframe(table("bank_h4_cluster_quality").round(3), hide_index=True, width="stretch")
    st.dataframe(table("bank_h4_profiles").round(3), hide_index=True, width="stretch")
    st.dataframe(table("bank_h4_segments").round(3), hide_index=True, width="stretch")


def uplift_page() -> None:
    st.header("H5: uplift-таргетинг на рандомизированных экспериментах")
    names = {"x5": "X5 RetailHero", "lenta": "«Лента»", "megafon": "МегаФон (синтетика)"}
    available = [k for k in names if (get_paths().results / f"h5_{k}_ranking.csv").exists()]
    key = st.radio("Эксперимент", available, format_func=names.get, horizontal=True)
    summary = table(f"h5_{key}_summary").iloc[0]
    c = st.columns(4)
    c[0].metric("Клиентов", f"{int(summary.n):,}".replace(",", " "))
    c[1].metric("Доля воздействия", f"{100 * summary.treated_share:.0f} %")
    c[2].metric(
        "Конверсия: воздействие / контроль",
        f"{100 * summary.conv_treated:.1f} / {100 * summary.conv_control:.1f} %".replace(".", ","),
    )
    c[3].metric("Средний эффект", f"{100 * summary.ate:+.2f} п.п.".replace(".", ","))
    models = st.multiselect(
        "Модели",
        list(LEARNER_COLORS),
        default=[m for m in LEARNER_COLORS if m != "Random"],
        format_func=LEARNER_LABELS.get,
    )
    curves = table(f"h5_{key}_curves")
    curves = curves[curves.model.isin(models)].assign(
        model_ru=lambda d: d.model.map(LEARNER_LABELS)
    )
    chart = (
        alt.Chart(curves)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("phi:Q", title="доля охвата φ"),
            y=alt.Y("ig_over_ate:Q", title="эффект / эффект массовой рассылки"),
            color=alt.Color(
                "model_ru:N",
                title="Модель",
                scale=alt.Scale(
                    domain=[LEARNER_LABELS[m] for m in LEARNER_COLORS],
                    range=list(LEARNER_COLORS.values()),
                ),
            ),
            tooltip=[
                "model_ru",
                alt.Tooltip("phi:Q", format=".2f"),
                alt.Tooltip("ig_over_ate:Q", format=".3f"),
            ],
        )
        + alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color=MUTED).encode(y="y:Q")
    ).properties(height=340)
    st.altair_chart(chart, width="stretch")
    st.subheader("Качество ранжирования")
    st.dataframe(table(f"h5_{key}_ranking").round(4), hide_index=True, width="stretch")
    st.subheader("Прибыль адресной рассылки против массовой (доли маржи m на клиента)")
    st.dataframe(table(f"h5_{key}_profit_splits").round(5), hide_index=True, width="stretch")
    st.caption(
        "gain_ci_lo, gain_ci_hi — 95 % интервал бутстрепа по клиентам; gain_p05, gain_p95 — разброс по "
        "делениям одних и тех же клиентов, для вывода не годится."
    )
    st.subheader("Насколько можно верить найденной выгоде")
    st.markdown(
        "Если признак обновлён после рассылки, модель угадывает группу эксперимента, и ложную выгоду "
        "находит любой способ вывода. Проверка признаков на связь с назначением её убирает."
    )
    figure("summary_protocol.png")
    figure("summary_rules.png")


def power_page() -> None:
    st.header("Мощность и надёжность тестов")
    st.markdown(
        "Симуляция: реальный календарь бурь и контроли, шум AR(1) с параметрами из реальных остатков. "
        "**MDE₈₀** — наименьший эффект, обнаруживаемый с вероятностью 80 %. Размер при нулевом эффекте "
        "показывает, насколько тест завышает значимость в коротких окнах. **p_mc** — p-значение, "
        "откалиброванное по распределению оценки при нулевом эффекте (20 000 реплик AR(1)-шума); "
        "**mc_sd_pct** — соответствующая стандартная ошибка."
    )
    summary, curves = table("power_summary"), table("power_curves")
    labels = (summary.source + ": " + summary.outcome).tolist()
    pick = st.selectbox("Исход", labels)
    source, outcome = pick.split(": ", 1)
    d = curves[(curves.source == source) & (curves.outcome == outcome)].melt(
        id_vars="effect_pct",
        value_vars=["power_perm", "power_hac"],
        var_name="test",
        value_name="power",
    )
    d["test"] = d.test.map({"power_perm": "рандомизационный", "power_hac": "HAC"})
    chart = (
        alt.Chart(d)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("effect_pct:Q", title="истинный эффект, %"),
            y=alt.Y("power:Q", title="доля отвержений", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "test:N",
                title="Тест",
                scale=alt.Scale(domain=["рандомизационный", "HAC"], range=[BLUE, ORANGE]),
            ),
            tooltip=[
                "test",
                alt.Tooltip("effect_pct:Q", title="эффект, %"),
                alt.Tooltip("power:Q", format=".3f"),
            ],
        )
        + alt.Chart(pd.DataFrame({"y": [0.8]})).mark_rule(color=MUTED).encode(y="y:Q")
    ).properties(height=320)
    st.altair_chart(chart, width="stretch")
    st.dataframe(summary.round(3), hide_index=True, width="stretch")
    figure("fig_power.png")


def data_page() -> None:
    st.header("Данные и воспроизводимость")
    st.markdown(
        """
        Данные в репозитории **не хранятся**: публичные источники скачивает `scripts/00_download_data.py`,
        банковские транзакции закрытые. Подробности — в `data/README.md`.

        ```bash
        pip install -e ".[dev]"
        make data prepare analyze figures   # весь пайплайн
        make reproduce                      # пересчёт и сверка с закоммиченными результатами
        make test                           # тесты без данных
        ```
        """
    )
    st.dataframe(
        pd.DataFrame(
            [
                ("Kp", "GFZ Potsdam", "публичный"),
                ("Прогнозы NOAA", "SWPC RSGA, архив NCEI", "публичный"),
                ("Погода", "Open-Meteo", "публичный"),
                ("Просмотры Википедии", "Wikimedia REST API", "публичный"),
                ("X5 RetailHero", "зеркало scikit-uplift", "публичный"),
                ("«Лента», МегаФон", "зеркало scikit-uplift", "публичный"),
                ("MTS Kion", "GitHub irsafilo/KION_DATASET", "публичный"),
                ("Банковские транзакции", "—", "закрытый"),
            ],
            columns=["Источник", "Откуда", "Доступ"],
        ),
        hide_index=True,
        width="stretch",
    )


requested = st.query_params.get("page", PAGES[0])  # глубокие ссылки: ?page=<название раздела>
page = st.sidebar.radio("Раздел", PAGES, index=PAGES.index(requested) if requested in PAGES else 0)
st.sidebar.caption("Результаты: reports/results · код: scripts/, src/geomag")
{
    PAGES[0]: overview,
    PAGES[1]: effects,
    PAGES[2]: forecast_page,
    PAGES[3]: segments_page,
    PAGES[4]: uplift_page,
    PAGES[5]: power_page,
    PAGES[6]: data_page,
}[page]()
