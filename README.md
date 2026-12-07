<div align="center">

![Суточный максимум Kp, 2018–2022](reports/figures/banner.png)

# Геомагнитная активность и потребительское поведение

**Персонализация маркетинговых рассылок и геомагнитная активность как контекстный фактор**

[![CI](https://github.com/jamik-ai/geomagnetic-consumer-behavior/actions/workflows/ci.yml/badge.svg)](https://github.com/jamik-ai/geomagnetic-consumer-behavior/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab)
![License](https://img.shields.io/badge/license-MIT-2ea44f)
![Данные](https://img.shields.io/badge/данные-не%20включены-lightgrey)
![Статус](https://img.shields.io/badge/статус-готовая%20работа-2a78d6)

[**Препринт (2 колонки)**](reports/preprint_2col.pdf) · [Отчёт о НИР (PDF)](reports/article.pdf) · [компактная версия](reports/article_2col.pdf) · [Презентация](reports/presentation/presentation.pdf) · [Результаты](reports/results) · [Данные](data/README.md) ·
[Методология](docs/methodology.md) · [Воспроизводимость](docs/reproducibility.md) · [English summary](#english-summary)

</div>

---

Кому из клиентов стоит отправлять маркетинговое сообщение, а кому нет, и можно ли выбирать момент рассылки
по внешнему сигналу — геомагнитной активности и её публичному прогнозу? Работа отвечает на это на трёх рандомизированных
экспериментах по рассылкам (X5, «Лента», МегаФон; 1,5 млн клиентов), архиве прогнозов NOAA, просмотрах Википедии и
источниках реального потребления (банковские транзакции, чеки X5, просмотры МТС Kion, продажи Walmart M5).
Вывод строится на отложенных выборках, рандомизационных тестах и симуляции мощности.

**Препринт** «Персонализация маркетинговых рассылок по индивидуальному эффекту воздействия: три
рандомизированных эксперимента и геомагнитная активность как контекстный фактор» —
[`reports/preprint_2col.pdf`](reports/preprint_2col.pdf) (4 стр., две колонки; одноколоночная версия —
[`preprint.pdf`](reports/preprint.pdf)). Полный отчёт о НИР — [`reports/article.pdf`](reports/article.pdf).

## Главное

- **Адресная рассылка выгоднее массовой.** 30 % клиентов, отобранных uplift-моделью, дают 62 % (X5), 118 % («Лента»)
  и 131 % (МегаФон) эффекта рассылки всем. Модель выбирается на одной половине клиентов, эффект оценивается на другой,
  деление повторяется 100 раз; сравниваются шесть методов (S-, T-, X-, DR-, R-learner, трансформация класса).
- **Части клиентов рассылка вредит.** В МегаФоне три нижних дециля прогноза теряют 5,8, 7,7 и 23,1 п.п. конверсии,
  верхний дециль получает +43 п.п. В X5 вредных групп нет, а сильнее всего откликаются старшие и редко покупающие клиенты:
  для них рассылка работает как напоминание.
- **Порог окупаемости в относительных единицах.** В X5 адресная рассылка выигрывает у лучшего из правил «всем» и
  «никому», когда контакт стоит больше ≈ 40–50 % среднего эффекта рассылки; в «Ленте» и МегаФоне — при любой стоимости
  (`24_uplift_targeting.py`).
- **Прогноз бури меняет внимание.** +12,7 % просмотров статьи «Геомагнитная буря» в Википедии на каждые 10 п.п.
  вероятности бури в прогнозе NOAA, в том числе в спокойные дни (+11,2 %); у статьи-плацебо реакция в 7–10 раз слабее.
  На объём покупок рост внимания не переходит, поэтому выбирать момент рассылки по космической погоде на этих данных
  нет оснований.
## Гипотезы и итоги

| | Гипотеза | Итог |
|---|---|---|
| **H1** | Эффект маркетингового сообщения неоднороден, и адресная рассылка по оценке индивидуального эффекта выгоднее массовой | ✅ на X5, «Ленте» и МегаФоне, устойчиво по 100 делениям выборки |
| **H2** | Публичный прогноз геомагнитной бури повышает внимание к ней независимо от самой бури | ✅ +12,7 % просмотров за 10 п.п. вероятности, в том числе в спокойные дни |

В отчёте о НИР это гипотезы H5 и H3a; остальные проверки отчёта собраны ниже в свёрнутом блоке.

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
  <img src="reports/figures/summary_attention.png" width="49%" alt="Внимание к бурям и прогноз NOAA">
</p>

<details>
<summary><b>Ещё рисунки</b>: оценки по всем исходам, событийное исследование, прогноз и внимание, мощность тестов</summary>

![Эффект бури на потребление: оценки и 95 % интервалы](reports/figures/fig_forest_h1_h2.png)

![IG(φ) / эффект массовой рассылки, оценки вне обучающей выборки](reports/figures/fig_uplift_curves.png)

![Событийное исследование](reports/figures/fig_event_study.png)

![Kp, прогноз NOAA и внимание к бурям вокруг сильнейшей бури 04.11.2021](reports/figures/fig_attention_timeline.png)

![Мощность и размер тестов по симуляции](reports/figures/fig_power.png)

</details>

<details>
<summary><b>Что ещё проверялось</b>: эффект бурь на объём и каналы потребления, Kion, неоднородность — не подтвердилось</summary>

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
- **Неоднородности нет.** Causal forest (CausalForestDML) на панели «клиент × день» X5 не находит групп клиентов
  с разной реакцией на бурю (тест равенства эффектов терцилей p = 0,44).

- **Методологическая находка.** Симуляция показала, что в коротких окнах X5 HAC-ошибка занижает реальную
  неопределённость (1,9 против 4,0 п.п. по перестановкам), а размер HAC-теста завышен до 13 % при номинальных 5 %;
  перестановочный тест тоже завышает размер (до 10 %), когда остатки автокоррелированы. Поэтому p ∈ [0,05; 0,10] не считается
  значимостью, p дополнительно калибруется симуляцией, а минимально обнаруживаемый эффект берётся из неё же.

<p align="center">
  <img src="reports/figures/summary_ablation.png" width="49%" alt="Наивная оценка против полной спецификации">
  <img src="reports/figures/summary_effects.png" width="49%" alt="Эффект бурь по наборам данных">
</p>
<p align="center">
  <img src="reports/figures/summary_kion.png" width="49%" alt="Kion: плотности нулевых распределений и бутстрепа">
</p>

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
    CTX --> H1["Эффект бури на потребление<br/>HAC, перестановки, плацебо"]
    SERIES --> H1
    FC --> H3["Прогноз × факт, внимание"]
    WK --> H3
    SERIES --> H3
    BANK --> H4["Сегменты клиентов"]
    X5 --> H4
    X5 --> H5["Uplift: кому писать"]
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

**Whom should a marketing message go to, and can its timing follow space weather?** We test two hypotheses on three
randomised marketing experiments (X5, Lenta, MegaFon; 1.5 M customers), the NOAA forecast archive, Wikipedia page views
and real consumption data (bank transactions, X5 receipts, MTS Kion views, Walmart M5 sales).

**Confirmed.** (1) Personalised mailing beats mass mailing: six learners (S, T, X, DR, R, class transformation) are
selected on one half of the customers and evaluated on the other, over 100 random splits. Targeting the top 30 % yields
62 % (X5), 118 % (Lenta) and 131 % (MegaFon) of the mass-mailing effect; in MegaFon the bottom three deciles are harmed
(−5.8, −7.7, −23.1 pp), in X5 older and infrequent shoppers respond most. In X5 targeting beats the better of "everyone"
and "no one" once the contact cost exceeds ≈ 40–50 % of the average effect; in Lenta and MegaFon at any cost.
(2) Storm forecasts raise public attention: +12.7 % Wikipedia views per 10 pp of forecast probability, also on quiet days.

**Not confirmed** (details in the full report). Storms do not change consumption volume or channel once the calendar
is controlled for (Walmart: effects above ≈ 1.6 % ruled out; bank: +2.1 %, same as year-shifted placebo storms); the Kion
+6.9 % rests on one service-side spike; no heterogeneity across customers. Hence the timing of a mailing should not be
chosen by space weather on these data, while the choice of recipient pays off.

**Reproduce.** `pip install -e ".[dev]" && make test` (no data needed); `make data prepare analyze figures` for the
full pipeline (bank transactions are private). The repository contains **no datasets**; see
[`data/README.md`](data/README.md). Preprint (two columns): [`reports/preprint_2col.pdf`](reports/preprint_2col.pdf); full report: [`reports/article.pdf`](reports/article.pdf), compact version [`reports/article_2col.pdf`](reports/article_2col.pdf), slides [`reports/presentation/presentation.pdf`](reports/presentation/presentation.pdf) (in Russian).

</details>
