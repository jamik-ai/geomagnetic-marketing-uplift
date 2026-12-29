"""Defense slides on the ITMO "scientific project" template (5-minute talk).

Keeps the template's title and final slides, rebuilds the mandatory content slides with the
project's results (numbers are read from reports/results, figures from reports/figures) and adds
backup slides. Requires the ``slides`` extra (python-pptx); LibreOffice, if present, renders a PDF.

Usage: python scripts/22_build_presentation.py --student "..." --group "..." --supervisor "..."
Result: reports/presentation/presentation.pptx (+ presentation.pdf)
"""

# ruff: noqa: E501  (slide text)
from __future__ import annotations

import argparse
import copy
import shutil
import subprocess

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Emu, Inches, Pt

from geomag.io import read_table
from geomag.paths import get_paths

ROOT = get_paths().results.parents[1]
DIR = ROOT / "reports" / "presentation"
FIG = ROOT / "reports" / "figures"
REPO = "github.com/jamik-ai/geomagnetic-marketing-uplift"
INK, MUTED, ACCENT = (
    RGBColor(0x11, 0x11, 0x11),
    RGBColor(0x6B, 0x6A, 0x66),
    RGBColor(0x2A, 0x78, 0xD6),
)
LEFT, TOP, WIDTH = Inches(0.46), Inches(1.2), Inches(12.4)
TITLE = (
    "Влияние геомагнитной активности и её прогноза на потребительское поведение: "
    "причинный анализ офлайн- и онлайн-потребления"
)
RESULTS = "Экспериментальные результаты и сравнение"
BACKUP = 5  # slides after the final one
BLANK = "____"


def ru(v: float, digits: int = 1, sign: bool = False) -> str:
    s = f"{abs(v):.{digits}f}".replace(".", ",")
    return (("+" if v >= 0 else "−") if sign else ("−" if v < 0 else "")) + s


# --------------------------------------------------------------------------- pptx helpers


def drop_slide(prs, index: int) -> None:
    ids = prs.slides._sldIdLst
    sld = ids[index]
    prs.part.drop_rel(sld.rId)
    ids.remove(sld)


def move_slide(prs, old: int, new: int) -> None:
    ids = prs.slides._sldIdLst
    sld = ids[old]
    ids.remove(sld)
    ids.insert(new, sld)


def content_slide(prs, title: str, subtitle: str | None = None):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    for ph in list(slide.placeholders):
        idx = ph.placeholder_format.idx
        if idx == 0:
            ph.text_frame.text = title
            ph.text_frame.paragraphs[0].runs[0].font.size = Pt(26)
        elif idx == 1:
            ph._element.getparent().remove(ph._element)  # body is drawn explicitly
    if subtitle:
        text(
            slide,
            LEFT,
            Inches(0.95),
            WIDTH,
            Inches(0.4),
            [(subtitle, {"bold": True, "color": ACCENT})],
            17,
        )
    return slide


def text(slide, x, y, w, h, paragraphs, size=16, color=INK):
    """``paragraphs``: list of str or (str, dict(bold=, size=, color=, bullet=))."""
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(paragraphs):
        content, opts = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(opts.get("after", 6))
        run = p.add_run()
        run.text = ("• " if opts.get("bullet") else "") + content
        run.font.size = Pt(opts.get("size", size))
        run.font.bold = opts.get("bold", False)
        run.font.color.rgb = opts.get("color", color)
    return box


def table(slide, x, y, w, rows, col_widths, size=13, highlight_last=False, row_height=0.4):
    height = Inches(row_height)
    shape = slide.shapes.add_table(len(rows), len(rows[0]), x, y, w, height * len(rows))
    tbl = shape.table
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Emu(int(w * cw))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(value)
            cell.fill.solid()
            last = highlight_last and i == len(rows) - 1
            cell.fill.fore_color.rgb = (
                RGBColor(0xEE, 0xEE, 0xEC)
                if i == 0
                else RGBColor(0xE6, 0xF0, 0xFB)
                if last
                else RGBColor(0xFF, 0xFF, 0xFF)
            )
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.bold = i == 0 or last
                    r.font.color.rgb = INK
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04 if row_height >= 0.4 else 0.02)
    return shape


def picture(slide, name, x, y, w=None, h=None):
    return slide.shapes.add_picture(str(FIG / name), x, y, width=w, height=h)


def flow(slide, y, steps, height=1.25):
    """Protocol steps as a row of boxes joined by arrows; the last text line is the contribution."""
    n, gap = len(steps), 0.28
    width = (12.4 - gap * (n - 1)) / n
    for i, (title, body, own) in enumerate(steps):
        x = Inches(0.46 + i * (width + gap))
        box = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, x, y, Inches(width), Inches(height)
        )
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(0xE6, 0xF0, 0xFB) if own else RGBColor(0xF4, 0xF4, 0xF2)
        box.line.color.rgb = ACCENT if own else RGBColor(0xC9, 0xC8, 0xC2)
        box.shadow.inherit = False
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.08)
        tf.margin_top = tf.margin_bottom = Inches(0.05)
        for j, (line, size, bold) in enumerate(((title, 14, True), (body, 12, False))):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            run = p.add_run()
            run.text, run.font.size, run.font.bold = line, Pt(size), bold
            run.font.color.rgb = INK
        if i < n - 1:
            arrow = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW,
                x + Inches(width + 0.04), y + Inches(height / 2 - 0.09), Inches(0.2), Inches(0.18),
            )  # fmt: skip
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = MUTED
            arrow.line.fill.background()


# --------------------------------------------------------------------------- numbers


def share(row, digits: int = 0) -> str:
    """Share of the mass-mailing effect with its interval, %."""
    lo, hi = ru(100 * row.share_lo, digits), ru(100 * row.share_hi, digits)
    return f"{ru(100 * row.share_at_30, digits)} % [{lo}; {hi}]"


def gain(row) -> str:
    """Gain at a contact cost equal to the average effect."""
    point, lo, hi = (100 * row[f"gain_1.0{end}"] for end in ("", "_lo", "_hi"))
    return f"{ru(point, 0, True)} % [{ru(lo, 0)}; {ru(hi, 0)}]"


def numbers() -> dict:
    summary = read_table("nested_summary")
    ablation = read_table("nested_ablation")
    leak = read_table("leak_experiment")
    threshold = read_table("nested_threshold")
    cost = read_table("nested_cost")
    placebo = read_table("attention_placebo").set_index("article")
    kp = read_table("kp_thresholds").set_index(["outcome", "kp_threshold"])
    sim = read_table("protocol_simulation")
    return {
        "x5": summary[summary.dataset == "x5"].set_index("strategy"),
        "lenta": summary[summary.dataset == "lenta"].set_index("strategy"),
        "ablation": ablation.set_index(["dataset", "variant"]),
        "leak": leak[leak.protocol == "independent"].set_index(["dataset", "experiment"]),
        "threshold": threshold.set_index(["dataset", "strategy"]),
        "cost": cost.set_index(["dataset", "c_over_ate"]),
        "placebo": placebo,
        "kp": kp,
        "sim": sim[(sim.scenario == "leak") & (sim.strength == 0.1)].set_index(
            ["inference", "audit"]
        ),
        "paired": read_table("h5_x5_paired"),
        "timezones": read_table("attention_timezones"),
        "bank_sd": read_table("power_summary").set_index("outcome").perm_sd_pct["ln операций, все"],
    }


# --------------------------------------------------------------------------- slides


def build(args) -> None:
    n = numbers()
    prs = Presentation(str(DIR / "itmo_template_science.pptx"))
    # template: 0 instructions, 1 title, 2-7 example content, 8 final, 9 backup example
    title_slide = prs.slides[1]
    for shape in title_slide.shapes:
        if shape.has_text_frame and shape.text_frame.text.startswith("Направление"):
            shape.text_frame.paragraphs[0].runs[0].text = args.programme
        elif shape.is_placeholder and shape.placeholder_format.idx == 1:
            tf = shape.text_frame
            lines = [
                f"Студент: {args.student}, гр. {args.group}",
                "",
                "Научный руководитель:",
                args.supervisor,
            ]
            for p in list(tf.paragraphs)[1:]:
                p._p.getparent().remove(p._p)
            tf.paragraphs[0].runs[0].text = lines[0]
            for r in tf.paragraphs[0].runs[1:]:
                r._r.getparent().remove(r._r)
            for line in lines[1:]:
                p = copy.deepcopy(tf.paragraphs[0]._p)
                tf._txBody.append(p)
                tf.paragraphs[-1].runs[0].text = line
        elif shape.is_placeholder and shape.placeholder_format.idx == 0:
            shape.text_frame.text = TITLE
            for p in shape.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(24)
                    r.font.bold = True
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    x5 = n["x5"]
    head = {"bold": True, "size": 18, "color": ACCENT}

    # 2. problem, hypotheses, aim
    s = content_slide(prs, "Научная проблема, гипотеза и цель")
    text(
        s, LEFT, TOP, WIDTH, Inches(5.6),
        [
            ("Проблема", head),
            ("Внешний фактор важен компании, если меняет решение о рассылке: кому писать и когда. "
             "Геомагнитная активность — такой кандидат: её прогноз публичен.", {}),
            ("Массовая рассылка тратит бюджет на тех, кто купит и так. Uplift-модели выбирают адресатов, но "
             "обычный протокол не замечает признаков, связанных с назначением рассылки, и обещает ложную выгоду.",
             {"after": 10}),
            ("Гипотезы", head),
            ("H1. Uplift-модели выделяют группы клиентов с разным эффектом рассылки.", {"bullet": True}),
            ("H2. Выгода персонализации зависит от стоимости контакта и распределения эффектов.", {"bullet": True}),
            ("H3. Признаки, связанные с назначением рассылки, завышают оценку качества моделей.", {"bullet": True}),
            ("H4 (разведочная). Геомагнитная активность и её прогноз несут сведения о поведении потребителей.",
             {"bullet": True, "after": 10}),
            ("Цель и новизна", head),
            ("Методика оценки экономической эффективности uplift-таргетинга, отличающаяся проверкой признаков до "
             "обучения и независимым выбором модели и охвата, что позволяет отличить выгоду от утечки данных "
             "и указать стоимость контакта, при которой персонализация окупается.", {}),
        ],
        size=16,
    )  # fmt: skip

    # 3. existing approaches
    s = content_slide(prs, "Существующие подходы и предлагаемый вклад")
    table(
        s, LEFT, TOP, WIDTH,
        [
            ["Подход", "Что даёт", "Чего не хватает"],
            ["Profit uplift: Gubela и др. (2020), Baier, Stöcker (2021)", "выбор адресатов по прибыли",
             "признаки считаются корректными, интервал прибыли и порога не строится"],
            ["Generic ML: Chernozhukov и др. (2025); Imai, Li (2023)", "честный вывод о неоднородности",
             "утечку назначения не обнаруживает"],
            ["Тесты баланса: Hansen, Bowers (2008); Gagnon-Bartsch, Shem-Tov (2019)", "проверка рандомизации",
             "не связаны с отбором признаков и прибылью"],
            ["Предлагаемая методика", "проверка признаков → независимый выбор → прибыль с интервалом",
             "измерено, сколько ложной выгоды убирает каждый шаг"],
        ],
        [0.36, 0.28, 0.36], size=15, highlight_last=True,
    )  # fmt: skip
    text(
        s, LEFT, Inches(5.0), WIDTH, Inches(1.6),
        [
            ("Отдельные шаги известны. Вклад — их объединение и измерение: симуляция с нулевым эффектом, "
             "управляемая утечка на реальных рассылках, вклад каждого шага.", {"bold": True}),
        ],
        size=16,
    )  # fmt: skip

    # 4. method
    s = content_slide(prs, "Метод и организация эксперимента")
    flow(
        s, Inches(1.25),
        [
            ("1. Проверка признаков", "сдвиг между группами выше порога Бонферрони — исключить", True),
            ("2. Обучение, 60 %", "S-, T-, X-, DR-, R-learner, трансформация класса", False),
            ("3. Выбор, 20 %", "модель и охват для каждой цены контакта", True),
            ("4. Тест, 20 %", "одна оценка готовой стратегии", True),
            ("5. Прибыль", "против лучшего из «всем» и «никому», интервал и порог", True),
        ],
        height=1.6,
    )  # fmt: skip
    text(
        s, LEFT, Inches(3.15), Inches(6.0), Inches(3.4),
        [
            ("Данные", head),
            ("X5: 200 тыс. клиентов, эффект рассылки +3,3 п.п. (покупка)", {"bullet": True}),
            ("«Лента»: 687 тыс. клиентов, +0,75 п.п. (посещение магазина)", {"bullet": True}),
            ("МегаФон: синтетика, только проверка методов", {"bullet": True}),
            ("Для H4: Kp, прогнозы NOAA, Википедия, банк, чеки, Walmart", {"bullet": True}),
        ],
        size=15,
    )  # fmt: skip
    text(
        s, Inches(6.9), Inches(3.15), Inches(6.0), Inches(3.4),
        [
            ("Проверка гипотез", head),
            ("Пять внешних фолдов: каждый клиент один раз в тесте", {"bullet": True}),
            ("Бейзлайны: случайный выбор, RFM, модель отклика, редкие покупатели", {"bullet": True}),
            ("Метрики: Qini, AUUC, доля эффекта на 30 % клиентов, прибыль", {"bullet": True}),
            ("Интервалы: 2000–5000 реплик по клиентам теста, парные разности", {"bullet": True}),
        ],
        size=15,
    )  # fmt: skip

    # 5. models and simple rules
    s = content_slide(prs, RESULTS, "H1: на X5 модель находит отзывчивых клиентов")
    picture(s, "paper_rules.png", LEFT, TOP + Inches(0.35), w=Inches(7.6))
    m = x5.loc["uplift_model"]
    rare = x5.loc["rare_buyers"]
    text(
        s, Inches(8.4), TOP + Inches(0.4), Inches(4.5), Inches(5),
        [
            (f"X5: {share(m)}", {"bold": True, "size": 19}),
            ("эффекта массовой рассылки, если писать 30 % клиентов", {"after": 12}),
            (f"Модель отклика: {ru(100 * x5.loc['response'].share_at_30, 0)} % — хуже случайного выбора",
             {"bullet": True}),
            (f"Правило «редкие покупатели»: {share(rare)}", {"bullet": True}),
            (f"«Лента» после проверки признаков: {share(n['ablation'].loc[('lenta', 'B6')])}, преимущество не доказано",
             {"bullet": True, "after": 12}),
            ("H1 подтверждена на X5, на «Ленте» надёжно не показана", {"bold": True, "size": 17, "color": ACCENT}),
        ],
        size=15,
    )  # fmt: skip

    # 6. leak
    s = content_slide(prs, RESULTS, "H3: ложный выигрыш появляется вместе с утечкой")
    picture(s, "paper_leak.png", LEFT, TOP + Inches(0.35), w=Inches(7.9))
    e1, e4, e7 = (n["leak"].loc[("lenta", e)] for e in ("E1", "E4", "E7"))
    sim = n["sim"].claim_rate
    text(
        s, Inches(8.6), TOP + Inches(0.4), Inches(4.3), Inches(5),
        [
            ("«Лента», независимый тест: выигрыш при c = τ̄", {"bold": True, "color": ACCENT}),
            (f"Все признаки: {gain(e1)}", {"bullet": True}),
            (f"Без двух признаков: {gain(e4)}", {"bullet": True}),
            (f"После проверки всех признаков: {gain(n['ablation'].loc[('lenta', 'B6')])}", {"bullet": True}),
            (f"Два признака перемешаны: {gain(e7)}", {"bullet": True, "after": 12}),
            ("Симуляция, выгоды нет", {"bold": True, "color": ACCENT}),
            (f"Повторные деления ошибаются в {ru(100 * sim['repeated_splits', False], 0)} % случаев, "
             f"Generic ML — в {ru(100 * sim['median_interval', False], 0)} %", {"bullet": True}),
            (f"После проверки признаков: {ru(100 * sim['repeated_splits', True], 0)} и "
             f"{ru(100 * sim['median_interval', True], 0)} %", {"bullet": True, "after": 12}),
            ("H3 подтверждена", {"bold": True, "size": 17, "color": ACCENT}),
        ],
        size=15,
    )  # fmt: skip

    # 7. economics
    s = content_slide(prs, RESULTS, "H2: персонализация окупается при дорогом контакте")
    picture(s, "paper_cost.png", LEFT, TOP + Inches(0.35), w=Inches(7.9))
    th = n["threshold"].loc[("x5", "uplift_model")]
    at1 = n["cost"].loc[("x5", 1.0)]
    text(
        s, Inches(8.6), TOP + Inches(0.4), Inches(4.3), Inches(5),
        [
            ("X5, стоимость контакта в долях среднего эффекта", {"bold": True, "color": ACCENT}),
            (f"Экономический порог: {ru(th.break_even, 2)} [{ru(th.break_even_lo, 2)}; {ru(th.break_even_hi, 2)}]",
             {"bullet": True, "bold": True}),
            (f"Статистически выигрыш доказан с {ru(th.band_from, 2)} (одновременная полоса)", {"bullet": True}),
            (f"При цене, равной эффекту: {ru(100 * at1.gain, 0, True)} % "
             f"[{ru(100 * at1.ci_lo, 0)}; {ru(100 * at1.ci_hi, 0)}], охват {ru(100 * at1.phi, 0)} %",
             {"bullet": True}),
            ("Дешёвый контакт: выгоднее писать всем", {"bullet": True}),
            ("Порог зависит от данных и модели, на другие компании число не переносится", {"bullet": True, "after": 12}),
            ("H2 подтверждена на X5", {"bold": True, "size": 17, "color": ACCENT}),
        ],
        size=15,
    )  # fmt: skip

    # 8. ablation
    s = content_slide(prs, RESULTS, "Ablation study: что даёт каждый шаг методики")
    names = {
        "B0": "B0  случайный выбор",
        "B1": "B1  лучшие по RFM",
        "B2": "B2  модель отклика",
        "B3": "B3  uplift без проверки признаков",
        "B4": "B4  + проверка признаков",
        "B5": "B5  + выбор охвата",
        "B6": "B6  + независимый выбор",
    }
    rows = [
        [
            "Вариант",
            "X5: доля эффекта, 30 %",
            "X5: выигрыш*",
            "«Лента»: доля, 30 %",
            "«Лента»: выигрыш*",
        ]
    ]
    for code, label in names.items():
        row = [label]
        for name in ("x5", "lenta"):
            r = n["ablation"].loc[(name, code)]
            if code == "B0":
                row += [f"{ru(100 * r.share_at_30, 0)} %", f"{ru(100 * r['gain_1.0'], 0, True)} %"]
            else:
                row += [share(r), f"{ru(100 * r['gain_1.0'], 0, True)} % "
                        f"[{ru(100 * r['gain_1.0_lo'], 0)}; {ru(100 * r['gain_1.0_hi'], 0)}]"]  # fmt: skip
        rows.append(row)
    table(
        s,
        LEFT,
        TOP + Inches(0.35),
        WIDTH,
        rows,
        [0.28, 0.19, 0.17, 0.19, 0.17],
        size=14,
        highlight_last=True,
    )
    text(
        s, LEFT, Inches(5.25), WIDTH, Inches(1.4),
        [
            ("Решающий шаг — проверка признаков: без неё «Лента» обещает выигрыш, которого нет.", {"bold": True}),
            ("* Прибыль сверх лучшего из «всем» и «никому» при стоимости контакта, равной среднему эффекту, "
             "в % эффекта массовой рассылки. Интервалы 95 %.", {"size": 12, "color": MUTED}),
        ],
        size=16,
    )  # fmt: skip

    # 9. geomagnetic context
    s = content_slide(
        prs, RESULTS, "H4: прогноз связан с вниманием, связи с покупками не обнаружено"
    )
    picture(s, "summary_attention.png", LEFT, TOP + Inches(0.35), h=Inches(5.0))
    main = n["placebo"].loc["Геомагнитная буря"]
    control = n["placebo"].loc["Контрольная группа (среднее)"]
    tz = n["timezones"]
    tz = tz[tz.article == "Геомагнитная буря"].forecast_pct
    walmart, bank = (n["kp"].loc[(k, 4.0)] for k in ("Walmart: ln продаж", "Банк: ln операций"))
    half = 1.96 * n["bank_sd"]  # interval by permutations of the active days, as in the report
    text(
        s, Inches(7.9), TOP + Inches(0.4), Inches(5.0), Inches(5),
        [
            ("Внимание", {"bold": True, "color": ACCENT}),
            (f"+10 п.п. вероятности в прогнозе NOAA ассоциированы с {ru(main.forecast_pct, 1, True)} % "
             "просмотров статьи", {"bullet": True}),
            (f"12 контрольных статей: {ru(control.forecast_pct, 2, True)} %; часовые пояса: "
             f"от {ru(tz.min(), 1)} до {ru(tz.max(), 1)} %", {"bullet": True, "after": 10}),
            ("Покупки, дни с Kp ≥ 4", {"bold": True, "color": ACCENT}),
            (f"Walmart {ru(walmart.beta_pct, 1, True)} % [{ru(walmart.ci_lo, 1)}; {ru(walmart.ci_hi, 1)}], "
             f"банк {ru(bank.beta_pct, 1, True)} % [{ru(bank.beta_pct - half, 1)}; {ru(bank.beta_pct + half, 1)}]", {"bullet": True}),
            ("Меняется ли сам эффект рассылки, проверить нельзя: нет дат отправки", {"bullet": True, "after": 10}),
            ("H4 подтверждена только для внимания", {"bold": True, "size": 17, "color": ACCENT}),
        ],
        size=15,
    )  # fmt: skip

    # 10. conclusions
    s = content_slide(prs, "Выводы исследования")
    text(
        s, LEFT, TOP, WIDTH, Inches(5.6),
        [
            ("Научный результат", head),
            ("Утечка назначения создаёт ложную выгоду, которая повторяется и на независимых клиентах; "
             "проверка признаков до обучения её убирает.", {"bullet": True}),
            (f"На X5 выгода настоящая, но персонализация окупается, только когда контакт стоит больше "
             f"≈ {ru(th.break_even, 2)} среднего эффекта рассылки.", {"bullet": True}),
            ("Прогноз геомагнитной активности связан с вниманием, связи с покупками не обнаружено.",
             {"bullet": True, "after": 10}),
            ("Гипотезы", head),
            ("H1 и H2 подтверждены на X5, но не на «Ленте» · H3 подтверждена · H4 — только для внимания",
             {"bullet": True, "after": 10}),
            ("Ограничения и дальнейшая работа", head),
            ("Два реальных эксперимента; слабую утечку проверка не видит; происхождение признаков «Ленты» "
             "по документации не подтверждено.", {"bullet": True}),
            ("Маржа и дата отправки неизвестны. Дальше: эксперимент со случайным днём отправки.", {"bullet": True}),
        ],
        size=16,
    )  # fmt: skip

    # 11. artifacts
    s = content_slide(prs, "Результаты НИР и артефакты")
    text(
        s, LEFT, TOP, WIDTH, Inches(5.6),
        [
            (f"Репозиторий: {REPO}", {"bullet": True, "bold": True}),
            ("README с инструкцией, тесты, make reproduce: пересчёт и сверка каждой таблицы", {"bullet": True}),
            ("Публичные результаты считаются без закрытых банковских данных", {"bullet": True}),
            ("Препринт в журнальном шаблоне elsarticle: reports/preprint.pdf", {"bullet": True}),
            ("Полный отчёт о НИР: reports/article.pdf", {"bullet": True}),
            (f"Статус публикации: {args.journal}", {"bullet": True}),
        ],
        size=18,
    )  # fmt: skip

    # backup slides
    s = content_slide(
        prs, "Дополнительные слайды", "Из чего состоит методика и что известно из литературы"
    )
    table(
        s, LEFT, TOP + Inches(0.35), WIDTH,
        [
            ["Компонент", "Обычный протокол", "Предлагаемый", "Источник идеи"],
            ["Обучение uplift-моделей, Qini, AUUC", "да", "да", "Radcliffe (2007), Künzel и др. (2019)"],
            ["Проверка баланса признаков", "только как отчёт", "фильтр до обучения", "Hansen, Bowers (2008)"],
            ["Предсказание назначения по признакам", "нет", "да", "Gagnon-Bartsch, Shem-Tov (2019)"],
            ["Независимый выбор модели и охвата", "нет", "да", "Cawley, Talbot (2010)"],
            ["Стоимость контакта", "нет", "да, c / средний эффект", "Gubela и др. (2020), Verbeke и др. (2023)"],
            ["Интервал прибыли и порога", "нет", "да, одновременная полоса", "Montiel Olea, Plagborg-Møller (2019)"],
            ["Измеренная устойчивость к утечке", "нет", "да", "эта работа"],
        ],
        [0.31, 0.18, 0.22, 0.29], size=14, highlight_last=True,
    )  # fmt: skip

    s = content_slide(
        prs, "Дополнительные слайды", "Как часто протоколы находят выгоду, которой нет"
    )
    picture(s, "paper_protocol.png", LEFT, TOP + Inches(0.5), w=Inches(12.2))

    s = content_slide(
        prs, "Дополнительные слайды", "X5: парные разности Qini, поправка Холма на 15 сравнений"
    )
    rows = [["Модель A", "Модель B", "ΔQini", "95 % интервал", "p с поправкой"]]
    for r in n["paired"].itertuples():
        rows.append([r.model_a, r.model_b, ru(r.delta_qini, 4, True),
                     f"[{ru(r.ci_lo, 4)}; {ru(r.ci_hi, 4)}]", ru(r.p_holm, 2)])  # fmt: skip
    table(
        s,
        LEFT,
        TOP + Inches(0.3),
        Inches(9.6),
        rows,
        [0.24, 0.24, 0.14, 0.24, 0.14],
        size=11,
        row_height=0.31,
    )
    significant = int((n["paired"].p_holm < 0.05).sum())
    text(
        s, Inches(10.3), TOP + Inches(0.4), Inches(2.6), Inches(4),
        [(f"Значимых различий после поправки: {significant} из 15", {"bold": True, "after": 8}),
         ("Лучшую модель назвать нельзя, но и равенство моделей не доказано", {})],
        size=16,
    )  # fmt: skip

    s = content_slide(prs, "Дополнительные слайды", "Порог Kp: выводы о покупках не меняются")
    rows = [["Ряд", "Kp ≥ 4", "Kp ≥ 5 (буря G1)", "Kp ≥ 6 (буря G2)"]]
    for outcome in ("Банк: ln операций", "Walmart: ln продаж", "Kion: ln часов", "X5: ln чеков"):
        row = [outcome.replace("ln ", "")]
        for level in (4.0, 5.0, 6.0):
            r = n["kp"].loc[(outcome, level)]
            row.append(
                f"{ru(r.beta_pct, 1, True)} % [{ru(r.ci_lo, 1)}; {ru(r.ci_hi, 1)}], {int(r.event_days)} сут."
                if pd.notna(r.beta_pct)
                else f"не оценивается, {int(r.event_days)} сут."
            )
        rows.append(row)
    table(s, LEFT, TOP + Inches(0.35), WIDTH, rows, [0.19, 0.27, 0.27, 0.27], size=15)
    text(
        s, LEFT, Inches(4.4), WIDTH, Inches(2),
        [
            ("Kp ≥ 4 — рабочее определение дня повышенной активности; буря по шкале NOAA начинается с Kp = 5.",
             {"bullet": True}),
            ("Связь активности с эффектом рассылки — коэффициент при произведении «рассылка × активность в день "
             "отправки». Дат отправки в X5 и «Ленте» нет, поэтому он не оценивается.", {"bullet": True}),
        ],
        size=16,
    )  # fmt: skip

    s = content_slide(
        prs, "Дополнительные слайды", "Наивный эффект активных дней — сезонный артефакт"
    )
    picture(s, "summary_ablation.png", LEFT, TOP + Inches(0.35), h=Inches(5.2))

    # drop the template's instruction and example slides (after adding ours: dropping first
    # makes python-pptx reuse the dropped slides' part names), then put the final slide last
    # before the backup slides
    for index in (9, 7, 6, 5, 4, 3, 2, 0):
        drop_slide(prs, index)  # leaves: title, final, new slides...
    move_slide(prs, 1, len(prs.slides) - 1 - BACKUP)
    out = DIR / "presentation.pptx"
    prs.save(str(out))
    print("saved", out)
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if office:
        subprocess.run(
            [office, "--headless", "--convert-to", "pdf", "--outdir", str(DIR), str(out)],
            check=False,
            capture_output=True,
        )
        print("pdf", DIR / "presentation.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", default="Захаров Е.")
    parser.add_argument("--group", default=BLANK)
    parser.add_argument("--supervisor", default=BLANK, help="name, degree, position")
    parser.add_argument("--programme", default="ИИ и поведенческая экономика")
    parser.add_argument("--journal", default="журнал выбирается вместе с руководителем")
    args = parser.parse_args()
    if BLANK in (args.group, args.supervisor):
        print("ВНИМАНИЕ: на титуле не заполнены группа или руководитель (--group, --supervisor)")
    build(args)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
