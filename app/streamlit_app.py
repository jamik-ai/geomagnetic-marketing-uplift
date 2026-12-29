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
from geomag.plotting import BLUE, INK_2, MUTED, ORANGE, ru_number

st.set_page_config(page_title="Персонализация рассылок и геомагнитный контекст", layout="wide")

PAGES = [
    "Обзор",
    "H1–H2: кому писать и когда это окупается",
    "H3: утечка и абляция",
    "H4: активные дни и потребление",
    "H4: прогноз и внимание",
    "H4: сегменты клиентов",
    "Мощность и надёжность",
    "Данные и воспроизводимость",
]
VERDICTS = pd.DataFrame(
    [
        (
            "H1",
            "Uplift-модели позволяют выделить группы клиентов с различным средним эффектом рассылки",
            "Подтверждена на X5; на «Ленте» надёжно не показана",
        ),
        (
            "H2",
            "Экономическое преимущество персонализации зависит от стоимости контакта и распределения индивидуальных эффектов",
            "Подтверждена на X5: персонализация выгодна только при дорогом контакте",
        ),
        (
            "H3",
            "Признаки, связанные с назначением воздействия, могут завышать оценку качества uplift-моделей",
            "Подтверждена: «Лента» и симуляция с нулевой выгодой",
        ),
        (
            "H4",
            "Геомагнитная активность и её публичный прогноз содержат дополнительную информацию о потребительском поведении (разведочная)",
            "Только о внимании; связи с объёмом покупок, каналом и различий между клиентами не обнаружено",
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


def percent(value: float, digits: int = 0, sign: str = "") -> str:
    return f"{100 * value:{sign}.{digits}f} %".replace(".", ",")


def overview() -> None:
    st.title("Влияние геомагнитной активности и её прогноза на потребительское поведение")
    st.caption(
        "Причинный анализ офлайн- и онлайн-потребления · методика оценки персонализированных рассылок"
    )
    st.markdown(
        "**RQ1.** В каких условиях персонализация аудитории обеспечивает экономическое преимущество "
        "перед массовой рассылкой?  \n"
        "**RQ2 (разведочный).** Содержит ли геомагнитная активность и её публичный прогноз "
        "дополнительную информацию о потребительском поведении, которая позволяет рассматривать их "
        "как перспективные контекстные признаки?"
    )
    model = table("nested_summary").set_index(["dataset", "strategy"]).loc[("x5", "uplift_model")]
    limit = table("nested_threshold").set_index(["dataset", "strategy"]).loc[("x5", "uplift_model")]
    leak = table("leak_experiment").set_index(["dataset", "experiment", "protocol"])
    leaked = leak.loc[("lenta", "E1", "independent")]
    checked = table("nested_ablation").set_index(["dataset", "variant"]).loc[("lenta", "B6")]
    attention = table("attention_placebo").set_index("article").loc["Геомагнитная буря"]
    notes = [
        (
            "X5: эффект на 30 % клиентов",
            percent(model.share_at_30),
            f"95 % ДИ [{percent(model.share_lo)}; {percent(model.share_hi)}]",
        ),
        (
            "X5: порог стоимости контакта",
            f"{ru_number(limit.break_even, 2)} τ̄",
            f"95 % ДИ [{ru_number(limit.break_even_lo, 2)}; {ru_number(limit.break_even_hi, 2)}]",
        ),
        (
            "«Лента»: до и после проверки",
            f"{percent(leaked.share_at_30)} → {percent(checked.share_at_30)}",
            "доля эффекта на 30 % клиентов",
        ),
        (
            "Просмотры на 10 п.п. прогноза",
            percent(attention.forecast_pct / 100, 1, "+"),
            "статья «Геомагнитная буря»",
        ),
    ]
    for col, (label, value, note) in zip(st.columns(4), notes, strict=True):
        col.metric(label, value, note, delta_color="off", delta_arrow="off")
    st.subheader("Гипотезы и итоги")
    st.table(VERDICTS.set_index(VERDICTS.columns[0]))  # wraps long text
    st.info(
        "Меняет ли геомагнитная активность сам эффект рассылки, по этим данным проверить нельзя: "
        "даты отправки в экспериментах неизвестны."
    )
    figure("summary_stages.png")


def effects() -> None:
    st.header("H4: активные дни и потребление")
    st.markdown(
        "Отличие активного дня (Kp ≥ 4) от спокойного при контроле календаря, погоды, локдауна и тренда; "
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
    base = alt.Chart(e).encode(x=alt.X("k:O", title="дни относительно активного дня"))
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
    st.subheader("Порог Kp: 4 — активная обстановка, 5 и 6 — бури G1 и G2")
    st.dataframe(table("kp_thresholds").round(3), hide_index=True, width="stretch")
    st.subheader("MCC-категории (банк)")
    mcc = table("bank_mcc_table")
    st.write(
        f"Категорий: {len(mcc)}; значимых после поправки Бенджамини–Хохберга (q < 0,05): {int(mcc.sig_q05.sum())}."
    )
    st.dataframe(mcc.head(15).round(3), hide_index=True, width="stretch")


def forecast_page() -> None:
    st.header("H4: прогноз × факт и внимание")
    st.markdown(
        "Ячейки: **ожидание** — прогноз без активности, **физиология** — активность без прогноза, "
        "**совместно** — прогноз и активность. Прогноз — вероятность Kp ≥ 4 (сумма «Active», «Minor» и «Major») в отчёте NOAA, выпущенном накануне."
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
    st.markdown(
        "Коэффициент описывает связь, а не влияние: рост вероятности в прогнозе на 10 п.п. "
        "ассоциирован с ростом просмотров на указанное число процентов."
    )
    st.dataframe(table("attention_response"), hide_index=True, width="stretch")
    st.markdown("Статьи-плацебо и контрольная группа:")
    st.dataframe(table("attention_placebo"), hide_index=True, width="stretch")
    st.markdown("Привязка суток:")
    st.dataframe(table("attention_timezones"), hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        figure("fig_attention_timeline.png")
    with right:
        figure("fig_forecast_roc.png")


def segments_page() -> None:
    st.header("H4: различия между клиентами")
    st.markdown(
        "Сегменты строятся по поведению на половине клиентов, связь с активностью оценивается на другой."
    )
    st.subheader("X5 RetailHero")
    st.dataframe(table("h4_segment_profiles").round(3), hide_index=True, width="stretch")
    st.dataframe(table("h4_segments").round(3), hide_index=True, width="stretch")
    st.subheader("Банк: автоэнкодер + K-means")
    st.dataframe(table("bank_h4_cluster_quality").round(3), hide_index=True, width="stretch")
    st.dataframe(table("bank_h4_profiles").round(3), hide_index=True, width="stretch")
    st.dataframe(table("bank_h4_segments").round(3), hide_index=True, width="stretch")


DATASETS = {"x5": "X5 RetailHero", "lenta": "«Лента»"}


def uplift_page() -> None:
    st.header("H1–H2: кому писать и когда это окупается")
    key = st.radio("Эксперимент", list(DATASETS), format_func=DATASETS.get, horizontal=True)
    summary = table(f"h5_{key}_summary").iloc[0]
    c = st.columns(4)
    c[0].metric("Клиентов", f"{int(summary.n):,}".replace(",", " "))
    c[1].metric("Доля рассылки", percent(summary.treated_share))
    c[2].metric(
        "Исход: рассылка / контроль",
        f"{percent(summary.conv_treated, 1)} / {percent(summary.conv_control, 1)}",
    )
    c[3].metric("Средний эффект", f"{100 * summary.ate:+.2f} п.п.".replace(".", ","))
    st.caption(
        "Независимый тест: модели обучены на 60 % клиентов, модель и охват выбраны на 20 %, результат "
        "измерен на последних 20 %; пять внешних фолдов."
    )
    left, right = st.columns(2)
    curves = table("nested_curves")
    curves = curves[(curves.dataset == key) & (curves.phi >= 0.05)]
    with left:
        st.subheader("Доля эффекта массовой рассылки")
        base = alt.Chart(curves).encode(x=alt.X("phi:Q", title="доля охвата φ"))
        chart = (
            base.mark_area(color=BLUE, opacity=0.15).encode(
                y=alt.Y("ci_lo:Q", title="доля эффекта массовой рассылки"), y2="ci_hi:Q"
            )
            + base.mark_line(color=BLUE, strokeWidth=2).encode(
                y="ig_over_ate:Q",
                tooltip=[
                    alt.Tooltip("phi:Q", format=".2f", title="Охват"),
                    alt.Tooltip("ig_over_ate:Q", format=".2f", title="Доля эффекта"),
                ],
            )
            + base.mark_line(color=MUTED, strokeDash=[4, 4]).encode(y="phi:Q")
        ).properties(height=320)
        st.altair_chart(chart, width="stretch")
        st.caption("Пунктир — случайный выбор клиентов.")
    cost = table("nested_cost")
    cost = cost[cost.dataset == key]
    with right:
        st.subheader("Выигрыш над «всем» и «никому»")
        base = alt.Chart(cost).encode(
            x=alt.X("c_over_ate:Q", title="стоимость контакта, доля среднего эффекта")
        )
        chart = (
            base.mark_area(color=BLUE, opacity=0.1).encode(
                y=alt.Y("band_lo:Q", title="выигрыш, доля эффекта массовой рассылки"),
                y2="band_hi:Q",
            )
            + base.mark_area(color=BLUE, opacity=0.2).encode(y="ci_lo:Q", y2="ci_hi:Q")
            + base.mark_line(color=BLUE, strokeWidth=2).encode(
                y="gain:Q",
                tooltip=[
                    alt.Tooltip("c_over_ate:Q", format=".2f", title="Стоимость"),
                    alt.Tooltip("gain:Q", format=".3f", title="Выигрыш"),
                    alt.Tooltip("phi:Q", format=".2f", title="Охват"),
                ],
            )
            + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=INK_2).encode(y="y:Q")
        ).properties(height=320)
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Тёмная полоса — 95 % интервал в точке, светлая — одновременная для всей кривой."
        )
    for title, name in (
        ("Модель и простые правила", "nested_summary"),
        ("Пороги стоимости контакта", "nested_threshold"),
    ):
        st.subheader(title)
        shown = table(name)
        st.dataframe(shown[shown.dataset == key].round(4), hide_index=True, width="stretch")
    st.subheader("Парные разности Qini (поправка Холма)")
    st.dataframe(table(f"h5_{key}_paired").round(4), hide_index=True, width="stretch")


def leak_page() -> None:
    st.header("H3: утечка назначения и абляция методики")
    st.markdown(
        "Если признак связан с назначением рассылки, модель угадывает группу эксперимента, и ложная "
        "выгода воспроизводится даже на независимых клиентах. Проверка признаков до обучения её убирает."
    )
    figure("summary_leak.png")
    key = st.radio("Эксперимент", list(DATASETS), format_func=DATASETS.get, horizontal=True)
    for title, name in (
        ("Управляемая утечка", "leak_experiment"),
        ("Абляция B0–B6", "nested_ablation"),
    ):
        st.subheader(title)
        shown = table(name)
        st.dataframe(shown[shown.dataset == key].round(4), hide_index=True, width="stretch")
    st.subheader("Связаны ли признаки с назначением")
    st.dataframe(table("lenta_balance_tests").round(4), hide_index=True, width="stretch")
    st.dataframe(table("lenta_ate_sensitivity").round(3), hide_index=True, width="stretch")
    st.subheader("Симуляция с нулевой выгодой")
    figure("summary_protocol.png")


def power_page() -> None:
    st.header("Мощность и надёжность тестов")
    st.markdown(
        "Симуляция: реальный календарь активных дней и контроли, шум AR(1) с параметрами из реальных остатков. "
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
    PAGES[1]: uplift_page,
    PAGES[2]: leak_page,
    PAGES[3]: effects,
    PAGES[4]: forecast_page,
    PAGES[5]: segments_page,
    PAGES[6]: power_page,
    PAGES[7]: data_page,
}[page]()
