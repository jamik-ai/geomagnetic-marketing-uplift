<div align="center">

![Суточный максимум Kp, 2018–2022](reports/figures/banner.png)

# Геомагнитная активность и потребительское поведение

**Причинный анализ офлайн- и онлайн-потребления и uplift-таргетинг**

[![CI](https://github.com/jamik-ai/geomagnetic-consumer-behavior/actions/workflows/ci.yml/badge.svg)](https://github.com/jamik-ai/geomagnetic-consumer-behavior/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab)
![License](https://img.shields.io/badge/license-MIT-2ea44f)
![Данные](https://img.shields.io/badge/данные-не%20включены-lightgrey)
![Статус](https://img.shields.io/badge/статус-готовая%20работа-2a78d6)

[**Препринт (2 колонки)**](reports/preprint_2col.pdf) · [Отчёт о НИР (PDF)](reports/article.pdf) · [компактная версия](reports/article_2col.pdf) · [Презентация](reports/presentation/presentation.pdf) · [Результаты](reports/results) · [Данные](data/README.md) ·
[Методология](docs/methodology.md) · [Воспроизводимость](docs/reproducibility.md) · [English summary](#english-summary)

</div>

---

Влияют ли геомагнитные бури и их прогноз на то, **сколько и где** люди тратят? Проект проверяет пять гипотез (H3 уточнена в H3a/H3b)
на источниках реального потребления — банковских транзакциях (19,3 млн операций), X5 RetailHero
(45,8 млн строк чеков), МТС Kion (5,5 млн просмотров) и продажах Walmart M5 — и на трёх рандомизированных
экспериментах по рассылкам (1,5 млн клиентов). Вывод строится на рандомизационных тестах, симуляции мощности и контроле календаря, погоды
и сезонности, а не на наивном сравнении «дней бурь со спокойными».

**Препринт** «Персонализация маркетинговых рассылок по индивидуальному эффекту воздействия: три
рандомизированных эксперимента и геомагнитная активность как контекстный фактор» —
[`reports/preprint_2col.pdf`](reports/preprint_2col.pdf) (4 стр., две колонки; одноколоночная версия —
[`preprint.pdf`](reports/preprint.pdf)). Короткая журнальная версия работы: в центре — адресная рассылка
(кому она помогает, кому вредит и с какой стоимости контакта окупается), геомагнитная активность — как проверенный
контекстный фактор. Полный отчёт со всеми гипотезами и проверками — [`reports/article.pdf`](reports/article.pdf).

## Главное

- **Эффект бурь на потребление не обнаружен.** Банк: число операций в день бури выше на **2,1 %**
  (p по перестановкам 0,045), но ряды бурь, сдвинутые на год (плацебо), дают столько же (+2,4…2,6 % в офлайне),
  а эффект не растёт с силой бури. Разность онлайн − офлайн **−1,6 % ± 1,4**, то есть замещения свыше ≈ 4 % нет.
  X5: число чеков −0,7 %, интервал ±7,9 п.п. (обнаруживаемый эффект ≈ 12 %).
- **Репликация на Walmart (M5, США, 2011–2016, 397 суток бурь).** Общий объём продаж в день бури +0,5 % (p = 0,32), обнаруживаемый эффект ≈ 1,6 %: эффект на объём исключён с точностью около 2 %.
- **Абляция: что даёт каждый элемент схемы.** Контроли добавляются по одному, начиная с наивного сравнения
  «дни бурь против спокойных». Наивно Walmart даёт «значимые» +3,3 % (p = 0,006), Kion −35 % (p = 0,02); после
  контроля сезонности (тренд или «месяц × год») — +0,5 % и +6,9 % соответственно. День недели, праздники, погода и
  локдаун меняют оценку мало; без учёта серийной корреляции p занижены (`20_ablation_controls.py`).
- **Наивные находки не переживают контроль календаря.** Простое сравнение дней даёт «значимые» сдвиги в 8 MCC-категориях;
  с эффектами «месяц × год», погодой, локдауном и поправкой Бенджамини–Хохберга из 64 категорий не значима
  **ни одна**. Сдвиг ряда бурь на год («плацебо») даёт оценки того же порядка, что и настоящие бури.
- **Стриминг: эффект не подтвердился.** В Kion время просмотра в дни бурь выше на 6,9 % (p по перестановкам 0,036),
  но после калибровки симуляцией p = 0,09, с поправкой Холма 0,14. Оценка почти целиком держится на одном дне:
  16.06.2021 просмотры выросли втрое (такой же всплеск 30.06 был без бури), без него эффект +2,2 % (p = 0,34).
  Аудитория сервиса за полгода выросла впятеро, а 18 из 24 суток бурь пришлись на март–май, поэтому оценка
  сильно зависит от гибкости тренда (от 10,8 % до 1,7 %). Медианная длительность просмотра +7,7 % — намёк,
  но поправку Холма не проходит (p = 0,067; без 16.06 — 0,27). `23_kion_density.py` строит ядерные плотности
  нулевых распределений и бутстрепа.
- **Прогноз NOAA** различает бури умеренно (ROC AUC 0,775); на потребление прогноз без бури не влияет, и его эффект
  неотличим от эффекта самой бури. Внимание при этом реагирует на прогноз: +12,7 % просмотров статьи Википедии на каждые
  10 п.п. вероятности бури — и в спокойные дни, когда бури нет ни сегодня, ни вчера (+11,2 %).
- **Неоднородности нет.** Causal forest (CausalForestDML) на панели «клиент × день» X5 не находит групп клиентов
  с разной реакцией на бурю (тест равенства эффектов терцилей p = 0,44).
- **Адресная рассылка работает.** На трёх рандомизированных экспериментах uplift-модели значимо выигрывают у массовой
  рассылки по инкрементальной прибыли; выигрыш растёт со стоимостью коммуникации. Модель и охват выбираются на одной
  половине клиентов, прибыль оценивается на другой. 30 % лучших по модели клиентов дают 62 % (X5), 118 % («Лента»)
  и 131 % (МегаФон) эффекта рассылки всем. В МегаФоне нижним трём децилям рассылка вредит (до −23 п.п. конверсии),
  в X5 откликаются старшие и редкие покупатели. В X5 адресность окупается, когда контакт стоит больше ≈ 40–50 %
  среднего эффекта; в «Ленте» и МегаФоне — при любой стоимости (`24_uplift_targeting.py`).
- **Методологическая находка.** Симуляция показала, что в коротких окнах X5 HAC-ошибка занижает реальную
  неопределённость (1,9 против 4,0 п.п. по перестановкам), а размер HAC-теста завышен до 13 % при номинальных 5 %;
  перестановочный тест тоже завышает размер (до 10 %), когда остатки автокоррелированы. Поэтому p ∈ [0,05; 0,10] не считается
  значимостью, p дополнительно калибруется симуляцией, а минимально обнаруживаемый эффект берётся из неё же.

<p align="center">
  <img src="reports/figures/summary_ablation.png" width="49%" alt="Наивная оценка против полной спецификации">
  <img src="reports/figures/summary_effects.png" width="49%" alt="Эффект бурь по наборам данных">
</p>

## Гипотезы и итоги

| | Гипотеза | Итог |
|---|---|---|
| **H1** | Эффект бурь сохраняется после контроля сезонности, дня недели, погоды и COVID | ❌ банк, X5, Walmart; Kion +6,9 % не значимо после калибровки |
| **H2** | В дни бурь потребление смещается из офлайна в онлайн | ❌ разность каналов −1,6 % ± 1,4 |
| **H3** | Часть эффекта вызвана прогнозом бури, а не самой бурей | ❌ прогноз без бури не влияет на потребление |
| **H3a** | Публичный прогноз повышает внимание к буре (поведенческая, разведочная) | ✅ +12,7 % просмотров статьи за 10 п.п. вероятности, в том числе в спокойные дни; у плацебо-статьи в 7–10 раз слабее |
| **H3b** | Эффект ожидания (прогноз) отличим от физиологии (буря) | ❌ не различимы |
| **H4** | Отклик неоднороден по сегментам клиентов | ❌ causal forest на X5: p = 0,44; в банке p = 0,83 |
| **H5** | Адресное «подталкивание»: uplift-таргетинг эффективнее массовой рассылки | ✅ на X5, «Ленте» и МегаФоне |

Подтверждены две поведенческие гипотезы (H3a, H5), остальные отвергнуты. H3a выделена после первых оценок, поэтому она разведочная.

### Uplift-таргетинг: три эксперимента

| Эксперимент | Клиентов | Эффект рассылки | Qini лучшей модели (случайный отбор) | Прирост прибыли над массовой* |
|---|---|---|---|---|
| X5 RetailHero | 200 039 | +3,32 п.п. | 0,017 (0,0005) | медиана +0,0030 m при c/m = 0,02 (выигрыш в 92 % из 100 делений), +0,0077 m при c/m = 0,03 |
| «Лента» | 687 029 | +0,75 п.п. | 0,033 (−0,0002) | медиана +0,0025…0,0070 m при c = 0,25…1,0 · τ̄ (выигрыш во всех 100 делениях) |
| МегаФон | 600 000 | +4,95 п.п. | 0,235 (0,0008) | +0,042…0,056 m при c = 0,25…1,0 · τ̄ |

\* В долях маржи *m* на клиента; τ̄ — средний эффект рассылки; маржа и стоимость рассылки в данных не наблюдаются.
Сравниваются шесть методов (S-, T-, X-, DR-, R-learner, трансформация класса); лучший выбирается
на одной половине клиентов, прибыль оценивается на другой, деление повторяется 100 раз. Трансформация класса взвешена
под долю воздействия (в «Ленте» 75 %).

<p align="center">
  <img src="reports/figures/summary_uplift.png" width="49%" alt="Доля эффекта массовой рассылки при охвате лучших клиентов">
  <img src="reports/figures/summary_deciles.png" width="49%" alt="Эффект рассылки по децилям прогноза">
</p>
<p align="center">
  <img src="reports/figures/summary_cost.png" width="49%" alt="Выигрыш адресной рассылки в зависимости от стоимости контакта">
  <img src="reports/figures/summary_kion.png" width="49%" alt="Kion: плотности нулевых распределений и бутстрепа">
</p>

<details>
<summary><b>Ещё рисунки</b>: оценки по всем исходам, событийное исследование, прогноз и внимание, мощность тестов</summary>

![Эффект бури на потребление: оценки и 95 % интервалы](reports/figures/fig_forest_h1_h2.png)

![IG(φ) / эффект массовой рассылки, оценки вне обучающей выборки](reports/figures/fig_uplift_curves.png)

![Событийное исследование](reports/figures/fig_event_study.png)

![Kp, прогноз NOAA и внимание к бурям вокруг сильнейшей бури 04.11.2021](reports/figures/fig_attention_timeline.png)

![Мощность и размер тестов по симуляции](reports/figures/fig_power.png)

</details>

## Данные

**В репозитории нет данных** — только код, конфигурация, таблицы результатов и рисунки. Публичные источники
скачиваются одной командой; банковские транзакции закрытые, их нужно положить вручную
(схема — в [`data/README.md`](data/README.md)).

| Источник | Что | Период | Доступ |
|---|---|---|---|
| Kp, GFZ Potsdam | геомагнитный индекс (3-часовой) | 2018–2022 | публичный |
| NOAA SWPC (RSGA) | 1814 ежедневных отчётов с прогнозом бурь на 1–3 суток | 2018–2022 | публичный |
| Open-Meteo, Wikimedia | погода (4 города), просмотры статей Википедии | 2018–2022 | публичный |
| xmlcalendar.ru | производственный календарь РФ (переносы, нерабочие дни по указам) | 2018–2022 | публичный |
| X5 RetailHero | 8,0 млн чеков, 400 тыс. клиентов, эксперимент (200 тыс.) | 11.2018–03.2019 | публичный |
| «Лента», МегаФон | эксперименты по рассылкам (687 и 600 тыс. клиентов) | — | публичный |
| MTS Kion | 5,48 млн просмотров, 962 тыс. пользователей | 03–08.2021 | публичный |
| M5 (Walmart, США) | 30 490 рядов «товар × магазин», суточные продажи | 2011–2016 | публичный (зеркало на Hugging Face) |
| Банковские транзакции | 19,26 млн операций, 10 000 клиентов, 390 MCC | 01.2018–08.2022 | **закрытый** |

## Быстрый старт

```bash
git clone https://github.com/jamik-ai/geomagnetic-consumer-behavior && cd geomagnetic-consumer-behavior
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make test                    # тесты: данные не нужны
make app                     # обозреватель результатов (Streamlit), данные не нужны

make data                    # скачать публичные данные в data/raw (≈ 1,5 ГБ)
make prepare analyze figures # пересчитать всё (банковские шаги — если есть transact_18_22.csv)
make reproduce               # пересчёт и сверка с закоммиченными таблицами
make help                    # все цели
```

**Мало памяти (≈ 4 ГБ)?** Крупные uplift-эксперименты можно считать по одному фолду кросс-валидации на процесс:
оценки фолда сохраняются в `data/interim/uplift_cache/`, прерванный расчёт продолжается с места остановки.

```bash
for k in 1 2 3 4 5; do python scripts/15_h5_replication.py lenta --fold $k; done
python scripts/15_h5_replication.py lenta    # собрать таблицы из сохранённых фолдов
```

**Отчёт, препринт и презентация.** `bash scripts/build_article.sh` собирает отчёт `reports/article.{pdf,docx}`,
`bash scripts/build_article.sh preprint` — препринт `reports/preprint{,_2col}.pdf` и `preprint.docx`
(`make article` собирает оба); заодно создаются `*_latex.zip` — LaTeX-исходники для Overleaf (компилятор XeLaTeX).
Рисунки препринта `figures/paper_*.png` строит `scripts/21_summary_figures.py`.
`python scripts/22_build_presentation.py --student "…" --group "…" --supervisor "…"` собирает слайды защиты
по шаблону ИТМО (`reports/presentation/`); итоговые графики для слайдов — `scripts/21_summary_figures.py`.

Параметры исследования (окна данных, пороги, каналы MCC, число перестановок, зёрна) собраны в
[`configs/study.toml`](configs/study.toml). Подробности запуска, время шагов и проверки воспроизводимости —
в [`docs/reproducibility.md`](docs/reproducibility.md).

## Как устроен пайплайн

```mermaid
flowchart LR
    subgraph src["Источники"]
        KP["Kp · GFZ"]
        NOAA["Прогнозы NOAA"]
        WX["Погода"]
        WK["Википедия"]
        X5["X5 RetailHero"]
        KION["MTS Kion"]
        UPL["Лента · МегаФон"]
        BANK[("Банк (закрытый)")]
    end
    KP --> CTX["Контекст: Kp, погода, календарь"]
    WX --> CTX
    NOAA --> FC["Прогноз P(Active)"]
    X5 --> SERIES["Суточные ряды"]
    KION --> SERIES
    BANK --> SERIES
    CTX --> H1["H1–H2: эффект бури<br/>HAC, перестановки, плацебо"]
    SERIES --> H1
    FC --> H3["H3: прогноз × факт"]
    WK --> H3
    SERIES --> H3
    BANK --> H4["H4: сегменты клиентов"]
    X5 --> H4
    X5 --> H5["H5: uplift-таргетинг"]
    UPL --> H5
    H1 --> POW["Симуляция мощности"]
    H1 --> RES[("reports/results")]
    H3 --> RES
    H4 --> RES
    H5 --> RES
    POW --> RES
    RES --> FIG["Рисунки, статья, обозреватель"]
```

## Структура репозитория

```text
.
├── configs/study.toml        # все параметры исследования
├── src/geomag/               # библиотека
│   ├── context.py forecast.py prepare.py datasets.py    # данные: Kp, прогнозы NOAA, ряды, загрузчики
│   ├── inference.py power.py                             # HAC, перестановки, событийное исследование, мощность
│   ├── uplift.py segments.py                             # uplift-метрики, сегментация
│   └── plotting.py download.py sources.py io.py ...      # рисунки, загрузка, реестр источников
├── scripts/                  # шаги пайплайна 00–24, compare_results.py, build_article.sh
├── app/streamlit_app.py      # обозреватель результатов
├── tests/                    # pytest на синтетических данных (данные не нужны)
├── data/README.md            # описание данных (самих данных нет)
├── docs/                     # методология, воспроизводимость
├── reports/
│   ├── preprint_2col.pdf     # препринт статьи (+ preprint.pdf, preprint.docx, preprint.md)
│   ├── article.pdf           # отчёт о НИР (+ article_2col.pdf — компактная версия, article.docx, article.md)
│   ├── presentation/         # слайды защиты (шаблон ИТМО) и их PDF
│   ├── results/              # таблицы результатов (CSV) — эталон для make reproduce
│   └── figures/              # рисунки статьи и итоговые графики summary_*.png
└── .github/workflows/ci.yml  # линтер и тесты на Python 3.11–3.13
```

## Качество и воспроизводимость

- **Тесты без данных** (`make test`): разбор отчётов NOAA, HAC (сверка с `statsmodels`), перестановочный тест
  (сверка с полным перебором), симуляция мощности, uplift-метрики, загрузчик на подставном HTTP-клиенте, схема таблиц,
  обозреватель результатов.
- **Защита от публикации данных:** `tests/test_repo_hygiene.py` падает, если в Git попали файлы из `data/`,
  датасеты (`.parquet`, `.csv.gz`, `.zip`) или файлы крупнее 5 МБ.
- **Воспроизводимость:** фиксированные зёрна, `requirements-lock.txt` с точными версиями, `make reproduce`
  сверяет пересчёт с закоммиченными таблицами.
- **Проверка данных при загрузке:** целостность gzip/zip, число строк Kion (в репозитории KION_DATASET
  `interactions.csv.zip` обрезан — загрузчик берёт полный файл из `data_original.zip`).

## Ограничения

- Воздействие (буря) общее для всех клиентов в день, поэтому уровневый эффект идентифицируется условно на календаре и
  тренде; в банке он неотличим от плацебо-сдвигов.
- Мало бурь в коротких окнах: 10 суток в X5 и 24 в Kion (сутки бури — московские); фактический период Kion — пять месяцев 2021 года
  (описание набора ошибочно говорит о 2022 годе).
- X5 (2018–19), Kion (2021) и банк (2018–2022) — разные популяции и периоды; общую панель построить нельзя.
- Прогноз — текстовые вероятности NOAA, а не числовой Kp; внимание потребителей к прогнозу измерено косвенно.
- В банковских данных нет региона клиента; даты рассылок в экспериментах неизвестны, поэтому контекстный
  таргетинг по космической погоде не идентифицируется.

## Как цитировать и лицензия

См. [`CITATION.cff`](CITATION.cff). Код распространяется по лицензии [MIT](LICENSE). Данные третьих лиц в
репозиторий не входят и распространяются на условиях их правообладателей.

<a id="english-summary"></a>

<details>
<summary><b>English summary</b></summary>

**Do geomagnetic storms (Kp ≥ 4) and their forecasts change consumer behaviour?** We test five hypotheses (H1–H5, with H3 refined into H3a/H3b) on bank
transactions (19.3 M operations, 2018–2022), X5 RetailHero (45.8 M receipt lines), MTS Kion (5.5 M views) and three
randomised marketing experiments (X5, Lenta, MegaFon; 1.5 M customers). Identification conditions on the calendar
(month×year effects, weekday, holidays, weather, lockdown); inference uses HAC errors and **randomisation tests**
(storm indicator permuted within calendar months), validated by a **power simulation**.

**Findings.** (1) No storm-day effect on consumption: +2.1 % operations in the bank data (p = 0.045), but storm series shifted
by a year (placebo) give the same estimate and there is no dose response; the online−offline difference is −1.6 % ± 1.4,
so substitution above ≈ 4 % is ruled out. X5 receipts: −0.7 % (minimum detectable effect ≈ 12 %); Walmart M5 (397 storm days): +0.5 %, effects above ≈ 1.6 % ruled out. (2) "Significant" shifts in 8 MCC
categories from a naive storm-vs-quiet comparison vanish with controls and multiple-testing correction (0 of 64).
An ablation adding controls one at a time shows that seasonality control drives this: naively Walmart sales are +3.3 % on storm days (p = 0.006), with month×year effects +0.5 %.
(3) Kion streaming time is +6.9 % on storm days, not significant after simulation calibration (p = 0.09) and Holm correction (0.14); almost all of it comes from one service-side spike on 16 June 2021 (+2.2 % without it).
(4) The NOAA forecast discriminates storms moderately (AUC 0.775); the forecast has no effect on consumption, although public attention (Wikipedia views) responds to it (+12.7 % per 10 pp,
also on quiet days). A causal forest finds no heterogeneity across customers. (5) Uplift targeting beats mass mailing in incremental profit on all three randomised experiments; six learners are compared (S-, T-, X-, DR-, R-learner, class transformation), and the gain is evaluated over 100 random selection/evaluation splits. Targeting the top 30 % yields 62–131 % of the mass-mailing effect; in MegaFon the bottom three deciles are harmed, and in X5 targeting pays off once the contact cost exceeds ≈ 40–50 % of the average effect.
(6) In short windows HAC standard errors understate uncertainty (X5: 1.9 vs 4.0 pp by permutation) and HAC size
reaches 13 % at the nominal 5 %; permutation tests also over-reject (up to 10 %) when residuals are autocorrelated, so
p-values are additionally calibrated by simulation and minimum detectable effects come from the simulation.

**Reproduce.** `pip install -e ".[dev]" && make test` (no data needed); `make data prepare analyze figures` for the
full pipeline (bank transactions are private). The repository contains **no datasets**; see
[`data/README.md`](data/README.md). Preprint (two columns): [`reports/preprint_2col.pdf`](reports/preprint_2col.pdf); full report: [`reports/article.pdf`](reports/article.pdf), compact version [`reports/article_2col.pdf`](reports/article_2col.pdf), slides [`reports/presentation/presentation.pdf`](reports/presentation/presentation.pdf) (in Russian).

</details>
