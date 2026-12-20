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
from pptx.util import Emu, Inches, Pt

from geomag.io import read_table
from geomag.paths import get_paths

ROOT = get_paths().results.parents[1]
DIR = ROOT / "reports" / "presentation"
FIG = ROOT / "reports" / "figures"
REPO = "github.com/jamik-ai/geomagnetic-consumer-behavior"
INK, MUTED, ACCENT = (
    RGBColor(0x11, 0x11, 0x11),
    RGBColor(0x6B, 0x6A, 0x66),
    RGBColor(0x2A, 0x78, 0xD6),
)
LEFT, TOP, WIDTH = Inches(0.46), Inches(1.2), Inches(12.4)
SUB_H1 = "H1: эффект бури на потребление — бейзлайн против нашей схемы"
SUB_H2 = "H2: прогноз бури и внимание"
SUB_H3 = "H3: uplift-таргетинг против массовой рассылки"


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


def table(slide, x, y, w, rows, col_widths, size=13, highlight_last=False):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), x, y, w, Inches(0.4) * len(rows))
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
            cell.margin_top = cell.margin_bottom = Inches(0.04)
    return shape


def picture(slide, name, x, y, w=None, h=None):
    return slide.shapes.add_picture(str(FIG / name), x, y, width=w, height=h)


# --------------------------------------------------------------------------- numbers


def numbers() -> dict:
    m5 = read_table("m5_replication").set_index("outcome").loc["all"]
    abl = read_table("ablation_controls")
    walmart = abl[abl.dataset == "M5"]
    att = read_table("attention_response").iloc[0]
    rank = read_table("h5_x5_ranking").set_index("model")
    out = {
        "m5_beta": m5.beta_pct,
        "m5_mde": m5.mde80_perm_pct,
        "naive_beta": walmart.iloc[0].beta_pct,
        "naive_p": walmart.iloc[0].p_iid,
        "full_p": walmart.iloc[-1].p_perm,
        "attention": att.forecast_pct,
        "m5_ci": (m5.beta_pct - 1.96 * m5.se_pct, m5.beta_pct + 1.96 * m5.se_pct),
        "rank": rank,
    }
    for name in ("x5", "lenta", "megafon"):
        try:
            out[f"splits_{name}"] = read_table(f"h5_{name}_profit_splits")
        except FileNotFoundError:
            out[f"splits_{name}"] = None
    return out


# --------------------------------------------------------------------------- slides


def build(args) -> None:
    n = numbers()
    prs = Presentation(str(DIR / "itmo_template_science.pptx"))
    # template: 0 instructions, 1 title, 2-7 example content, 8 final, 9 backup example
    title_slide = prs.slides[1]
    for shape in title_slide.shapes:
        if shape.has_text_frame and shape.text_frame.text.startswith("Направление"):
            shape.text_frame.paragraphs[0].runs[0].text = "ИИ и поведенческая экономика"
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
            shape.text_frame.text = (
                "Влияние геомагнитной активности и её прогноза на потребительское поведение"
            )
            for p in shape.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(26)
                    r.font.bold = True
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # 2. problem, hypotheses, aim
    s = content_slide(prs, "Научная проблема, гипотеза и цель")
    text(
        s, LEFT, TOP, WIDTH, Inches(5.6),
        [
            ("Проблема", {"bold": True, "size": 18, "color": ACCENT}),
            ("Связь геомагнитных бурь с поведением изучают сравнением «дни бурь против спокойных» "
             "без учёта сезонности и серийной корреляции; эффект на потребление не оценён; эффект "
             "события не отделён от эффекта его публичного прогноза.", {"size": 16, "after": 12}),
            ("Гипотезы", {"bold": True, "size": 18, "color": ACCENT}),
            ("H1. В дни бурь (Kp ≥ 4) меняются объём и структура потребления, включая офлайн→онлайн.",
             {"bullet": True}),
            ("H2. Публичный прогноз бури меняет поведение независимо от самой бури: внимание и расходы.",
             {"bullet": True}),
            ("H3. Эффект коммуникации неоднороден: uplift-таргетинг даёт больше прибыли, чем массовая "
             "рассылка.", {"bullet": True, "after": 12}),
            ("Цель и новизна", {"bold": True, "size": 18, "color": ACCENT}),
            ("Схема причинной оценки эффекта общего дневного шока, отличающаяся рандомизационным "
             "выводом (перестановки бурь внутри месяца, калибровка симуляцией) и разделением "
             "эффекта события и его прогноза, что позволяет отличить эффект от сезонного артефакта "
             "и выразить точность отрицательного результата через минимально обнаружимый эффект.",
             {"size": 16}),
        ],
        size=16,
    )  # fmt: skip

    # 3. existing approaches
    s = content_slide(prs, "Существующие подходы и предлагаемый вклад")
    table(
        s, LEFT, TOP, WIDTH,
        [
            ["Подход", "Данные", "Ограничение"],
            ["Kay (1994): бури и госпитализации", "Великобритания, 1976–1986",
             "сравнение периодов; нет контроля сезонности и серийной корреляции"],
            ["Krivelyova, Robotti (2003): бури и биржа", "фондовые индексы",
             "серийная корреляция бурь не учтена; канал прогноза не выделен"],
            ["Предыдущий этап: MCC-категории", "банк, 2018–2022",
             "наивное сравнение: «значимы» 8 из 390 категорий"],
            ["Предлагаемый подход", "банк, X5, Kion, Walmart, NOAA, Википедия",
             "календарь + тренд + погода, перестановки внутри месяца, MDE, прогноз × факт"],
        ],
        [0.32, 0.25, 0.43], size=15, highlight_last=True,
    )  # fmt: skip
    text(
        s, LEFT, Inches(4.2), WIDTH, Inches(2.2),
        [
            ("Работ об эффекте бурь на потребление домохозяйств не найдено.", {"bullet": True}),
            ("Для H3 — сравнение uplift-метаобучателей: S-, T-, X-learner, трансформация класса "
             "и современные DR- и R-learner.", {"bullet": True}),
        ],
        size=16,
    )  # fmt: skip

    # 4. method
    s = content_slide(prs, "Метод и организация эксперимента")
    col = Inches(6.0)
    text(
        s, LEFT, TOP, col, Inches(5.6),
        [
            ("Данные", {"bold": True, "size": 18, "color": ACCENT}),
            ("Банк: 19,3 млн операций, 2018–2022", {"bullet": True}),
            ("X5 (чеки), МТС Kion (просмотры)", {"bullet": True}),
            ("Walmart M5: 1964 дня, 397 дней бурь", {"bullet": True}),
            ("Прогнозы NOAA (1814 отчётов), Википедия", {"bullet": True}),
            ("Рандомизированные эксперименты: X5 (200 тыс.), «Лента» (687 тыс.); МегаФон — "
             "синтетический набор для проверки методов", {"bullet": True}),
        ],
        size=15,
    )  # fmt: skip
    text(
        s, LEFT + col + Inches(0.4), TOP, col, Inches(5.6),
        [
            ("Схема", {"bold": True, "size": 18, "color": ACCENT}),
            ("H1: ln Y_t = β·S_t + календарь + тренд + погода + локдаун", {"bullet": True}),
            ("Вывод: HAC, перестановки внутри месяца, плацебо-календари, поправка Холма", {"bullet": True}),
            ("Мощность и размер тестов — симуляцией (MDE₈₀)", {"bullet": True}),
            ("H2: матрица «прогноз × факт», внимание по Википедии", {"bullet": True}),
            ("H3: 6 моделей, 5-кратная CV; модель и охват выбираются на одной половине клиентов, "
             "прибыль — на другой; интервалы — бутстреп по клиентам", {"bullet": True}),
            ("Бейзлайны: наивное сравнение дней (H1), массовая и случайная рассылка (H3)",
             {"bullet": True, "bold": True}),
        ],
        size=15,
    )  # fmt: skip

    # 5-7. results
    s = content_slide(prs, "Экспериментальные результаты и сравнение", SUB_H1)
    picture(s, "summary_ablation.png", LEFT, TOP + Inches(0.3), h=Inches(5.0))
    text(
        s, Inches(8.55), TOP + Inches(0.5), Inches(4.4), Inches(5),
        [
            ("Бейзлайн против нашей схемы (Walmart)", {"bold": True, "color": ACCENT}),
            (f"Наивно: {ru(n['naive_beta'], 1, True)} %, p = {ru(n['naive_p'], 3)}", {"bullet": True}),
            (f"С учётом сезонности: {ru(n['m5_beta'], 1, True)} %, p = {ru(n['full_p'], 2)}",
             {"bullet": True}),
            (f"95 % интервал: от {ru(n['m5_ci'][0], 1, True)} до {ru(n['m5_ci'][1], 1, True)} %", {"bullet": True}),
            ("Главный компонент схемы — контроль сезонности (ablation, 4 набора данных)",
             {"bullet": True, "bold": True}),
            ("H1 не подтверждается", {"bold": True, "size": 18}),
        ],
        size=15,
    )  # fmt: skip

    s = content_slide(prs, "Экспериментальные результаты и сравнение", SUB_H2)
    picture(s, "summary_attention.png", LEFT, TOP + Inches(0.3), h=Inches(5.3))
    text(
        s, Inches(7.4), TOP + Inches(0.3), Inches(5.5), Inches(5),
        [
            (f"+10 п.п. вероятности бури в прогнозе → {ru(n['attention'], 1, True)} % просмотров "
             "статьи о бурях", {"bullet": True}),
            ("Рост и в дни без бури; контрольная статья реагирует в 4–5 раз слабее", {"bullet": True}),
            ("Влияния прогноза на расходы не обнаружено", {"bullet": True}),
            ("H2 подтверждается частично: внимание — да, кошелёк — нет", {"bold": True, "size": 18}),
        ],
        size=15,
    )  # fmt: skip

    s = content_slide(prs, "Экспериментальные результаты и сравнение", SUB_H3)
    picture(s, "summary_uplift.png", LEFT, TOP + Inches(0.3), h=Inches(4.6))
    rank = n["rank"]
    models = [m for m in ("S-learner", "T-learner", "X-learner", "Class-transform", "DR-learner",
                          "R-learner", "Random") if m in rank.index]  # fmt: skip
    rows = [["Модель (X5)", "Qini", "IG@30 %"]] + [
        [m.replace("Class-transform", "Трансф. класса").replace("Random", "Случайный выбор"),
         ru(rank.loc[m, "qini_auc"], 4), ru(rank.loc[m, "ig_30"], 4)]
        for m in models
    ]  # fmt: skip
    table(s, Inches(7.3), TOP + Inches(0.3), Inches(5.5), rows, [0.5, 0.25, 0.25], size=13)
    sp = n["splits_x5"]
    if sp is not None:

        def gain_line(c_over_m):
            r = sp.iloc[(sp.c_over_m - c_over_m).abs().argmin()]
            return (
                f"X5, контакт = {ru(100 * r.c_over_ate, 0)} % среднего эффекта: выигрыш "
                f"{ru(r.gain_median, 4, True)} m [{ru(r.gain_ci_lo, 4)}; {ru(r.gain_ci_hi, 4)}]"
            )

        text(
            s, Inches(7.3), Inches(5.0), Inches(5.6), Inches(1.9),
            [
                (gain_line(0.02), {"bullet": True}),
                (gain_line(0.03), {"bullet": True}),
                ("«Лента»: ни одна модель не лучше случайного отбора", {"bullet": True}),
                ("H3 подтверждается частично: окупается только при дорогом контакте", {"bold": True}),
            ],
            13,
        )  # fmt: skip

    # 8. conclusions
    s = content_slide(prs, "Выводы исследования")
    text(
        s, LEFT, TOP, WIDTH, Inches(5.6),
        [
            ("Научный результат", {"bold": True, "size": 18, "color": ACCENT}),
            ("Наивные «эффекты» бурь — сезонный артефакт; при контроле календаря и тренда эффект на "
             f"потребление не обнаружен (Walmart: от {ru(n['m5_ci'][0], 1, True)} до "
             f"{ru(n['m5_ci'][1], 1, True)} %, банк: +0,9 %, p = 0,12).", {"bullet": True}),
            ("Информационный шок (прогноз) доходит до внимания, но не до кошелька.", {"bullet": True}),
            ("Адресная рассылка (uplift) окупается на X5 только при дорогом контакте; на «Ленте» выигрыша нет, "
             "прежний оказался утечкой признаков.",
             {"bullet": True, "after": 12}),
            ("Гипотезы", {"bold": True, "size": 18, "color": ACCENT}),
            ("H1 не подтверждена · H2 подтверждена частично · H3 подтверждена частично (X5 при "
             "дорогом контакте; «Лента» — нет)", {"bullet": True, "after": 12}),
            ("Ограничения", {"bold": True, "size": 18, "color": ACCENT}),
            ("Короткие окна X5/Kion (MDE ≈ 11–12 %); банк — один банк, 10 000 клиентов; маржа и "
             "стоимость рассылки не наблюдаются.", {"bullet": True}),
        ],
        size=16,
    )  # fmt: skip

    # 9. artifacts
    s = content_slide(prs, "Результаты НИР и артефакты")
    text(
        s, LEFT, TOP, WIDTH, Inches(5.6),
        [
            (f"Репозиторий: {REPO}", {"bullet": True, "bold": True}),
            ("README, пайплайн (make all), зафиксированные зависимости, 120+ тестов",
             {"bullet": True}),
            ("Препринт статьи: reports/article.pdf; LaTeX-версия для подачи: reports/article_latex.zip",
             {"bullet": True}),
            (f"Статус: подготовка к подаче, журнал — {args.journal}", {"bullet": True}),
            ("Следующий этап: длинные российские ряды розницы для H1, полевой эксперимент с "
             "рассылкой в дни прогноза бури для H2–H3", {"bullet": True}),
        ],
        size=17,
    )  # fmt: skip

    # backup
    s = content_slide(prs, "Дополнительные слайды", "Мощность и точность оценок H1")
    picture(s, "summary_effects.png", LEFT, TOP + Inches(0.3), h=Inches(5.3))

    # drop the template's instruction and example slides (after adding ours: dropping first
    # makes python-pptx reuse the dropped slides' part names), then put the final slide last
    # but one, before the backup slide
    for index in (9, 7, 6, 5, 4, 3, 2, 0):
        drop_slide(prs, index)  # leaves: title, final, new slides...
    move_slide(prs, 1, len(prs.slides) - 2)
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
    parser.add_argument("--group", default="____")
    parser.add_argument("--supervisor", default="____")
    parser.add_argument(
        "--journal", default="«Прикладная эконометрика» (по согласованию с руководителем)"
    )
    build(parser.parse_args())


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
