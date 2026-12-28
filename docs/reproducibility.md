# Воспроизводимость

## Окружение

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # актуальные версии зависимостей
# либо точные версии, на которых получены результаты:
pip install -r requirements-lock.txt && pip install -e . --no-deps
```

Нужен Python ≥ 3.11 (тесты проходят на 3.11, 3.12 и 3.13). Файл [`requirements-lock.txt`](../requirements-lock.txt)
фиксирует версии пакетов, на которых посчитаны результаты в [`reports/results`](../reports/results).
Праздники и переносы выходных берутся из производственного календаря РФ (xmlcalendar.ru, источник `calendar`);
пакет `holidays` нужен только для праздников США в репликации M5.

## Порядок запуска

| Шаг | Скрипт | Вход | Выход | Время* |
|---|---|---|---|---|
| 0 | `00_download_data.py` | интернет | `data/raw/*` | 5–15 мин |
| 1 | `01_build_context.py` | Kp, погода, производственный календарь | `processed/context_daily.csv` | секунды |
| 2 | `02_prepare_x5.py` | покупки X5 | `interim/x5_receipts.parquet`, `processed/x5_daily.csv` | ≈ 5 мин |
| 3 | `03_prepare_bank.py` | банк (закрытый) | `interim/bank_daily_mcc.parquet` | ≈ 3 мин |
| 4 | `04_prepare_kion.py` | Kion | `processed/kion_daily.csv` | секунды |
| 5 | `05_h1_daily_series.py` | ряды X5, Kion | `h1_series.csv` | секунды |
| 6 | `06_h1_event_study.py` | ряды X5, Kion | `h1_event_study.csv`, `h1_perm_beta0.csv` | секунды |
| 7 | `07_kion_robustness.py` | ряд Kion | `kion_robust.csv` | секунды |
| 8 | `08_bank_panel.py` | банк | `bank_h1_h2.csv`, `bank_placebo.csv`, `bank_mcc_table.csv` | ≈ 1 мин |
| 9 | `09_h4_segments_x5.py` | чеки X5 | `h4_*.csv` | ≈ 3 мин |
| 10 | `10_h4_segments_bank.py` | банк (CSV) | `bank_h4_*.csv` | ≈ 6 мин |
| 11 | `11_noaa_forecast.py` | отчёты RSGA | `processed/noaa_forecast_long.csv`, `noaa_forecast_*.csv` | секунды |
| 12 | `12_h3_forecast_vs_fact.py` | ряды + прогноз | `h3_noaa_*.csv` | секунды |
| 13 | `13_h3_attention.py` | Википедия, прогноз (+ банк для модерации) | `attention_response.csv`, `h3_attention_moderation.csv` | секунды |
| 14 | `14_h5_uplift_x5.py` | эксперимент X5 | `h5_x5_*.csv` | ≈ 10 мин |
| 15 | `15_h5_replication.py` | «Лента», МегаФон | `h5_lenta_*.csv`, `h5_megafon_*.csv` | ≈ 30 мин |
| 16 | `16_power_simulation.py` | ряды | `power_*.csv` | секунды |
| 18 | `18_m5_replication.py` | M5 (Walmart) | `m5_replication.csv` | ≈ 1 мин |
| 19 | `19_h4_causal_forest_x5.py` | чеки X5 | `h4_x5_cate_*.csv` | ≈ 10 мин |
| 20 | `20_ablation_controls.py` | ряды X5, Kion, M5, банк | `ablation_controls.csv` | ≈ 2 мин |
| 23 | `23_kion_density.py` | ряд Kion | `kion_density.csv`, `kion_sensitivity.csv`, `kion_outcomes.csv`, `summary_kion.png` | ≈ 3 мин |
| 24 | `24_uplift_targeting.py` | кэш out-of-fold прогнозов из шагов 14–15 | `uplift_heldout_curves.csv`, `uplift_deciles.csv`, `uplift_cost.csv`, `uplift_profile.csv` | ≈ 10 мин |
| 26 | `26_protocol_simulation.py` | контрольная группа X5 | `protocol_simulation.csv` (ложные и верные находки протоколов) | ≈ 2,5 ч |
| 27 | `27_protocol_real.py` | X5, «Лента» | `protocol_real.csv` (протокол и его части на реальных данных) | ≈ 1,5 ч |
| 28 | `28_generic_ml_retrained.py` | контрольная группа X5 (файл шага 26) | `generic_ml_retrained.csv` (Generic ML с обучением моделей на каждом делении) | ≈ 1 ч |
| 29 | `29_nested_scores.py` | X5, «Лента» | прогнозы независимого теста (60/20/20) в `data/interim/nested/` | X5 ≈ 15 мин, «Лента» ≈ 3 ч** на одно деление клиентов (делений 10 и 3) |
| 30 | `30_nested_tables.py` | прогнозы шага 29 | `nested_{summary,curves,cost,threshold,repeats}.csv` | ≈ 20 мин |
| 31 | `31_leak_and_ablation.py` | прогнозы шага 29 | `leak_experiment.csv`, `nested_ablation.csv` | ≈ 40 мин |
| 32 | `32_lenta_balance.py` | X5, «Лента» | `lenta_balance_tests.csv`, `lenta_ate_sensitivity.csv` | ≈ 30 мин |
| 33 | `33_kp_thresholds.py` | ряды (+ банк) | `kp_thresholds.csv` | секунды |
| 34 | `34_retrain_bootstrap.py` | X5 | `nested_retrained.csv` | ≈ 40 мин |
| 17 | `17_make_figures.py` | результаты | `reports/figures/*.png` | секунды |
| 21 | `21_summary_figures.py` | таблицы результатов | `figures/summary_*.png` (итоговые графики для слайдов) | секунды |
| 22 | `22_build_presentation.py` | шаблон ИТМО, результаты, рисунки | `presentation/presentation.pptx` (+ PDF) | секунды |

\* 4 ядра CPU. \*\* шаги 29–34 — на 2 ядрах и 4 ГБ памяти; «Ленту» можно считать по одному фолду: `--dataset lenta --features clean --fold 0`. Всё сразу: `make data prepare analyze figures` (банковские шаги пропускаются, если нет данных; в таблицах, где есть и банковские, и открытые
ряды — `h3_noaa_*`, `power_*` — банковские строки прежнего расчёта сохраняются).

## Проверка, что результаты воспроизводятся

```bash
make prepare                  # суточные ряды
make reproduce                # пересчёт в reports/results_repro и сравнение с закоммиченными таблицами
```

`scripts/compare_results.py` требует, чтобы были созданы все обязательные таблицы: отсутствующая или пустая таблица, другой набор
столбцов, пропавшая строка или новый пропуск — ошибка. Числа сверяются с допусками: детерминированные столбцы — $10^{-6}$ относительно,
p-значения рандомизационных тестов — 0,02, метрики LightGBM — $2\cdot10^{-3}$. В конце печатается доля воспроизведённых величин. Банковские
таблицы проверяются отдельно (`--bank`), потому что закрытых данных у проверяющего нет; все публичные таблицы, включая прогноз ×
факт (12), внимание (13) и мощность (16), считаются без них.

Все случайные процессы имеют фиксированное зерно (`seed = 0` в `configs/study.toml`), порядок обращений к
генератору в uplift-модуле фиксирован.

## Тесты и контроль качества

```bash
make test       # pytest на синтетических данных, реальные данные не нужны
make lint       # ruff check + ruff format --check
```

Тесты покрывают разбор отчётов NOAA, построение контекста, HAC (сверка с statsmodels), перестановочный тест
(сверка с полным перебором), симуляцию мощности, uplift-метрики, загрузчик (на подставном HTTP-клиенте), схему
таблиц результатов, обозреватель результатов и **гигиену репозитория**: тест `test_repo_hygiene.py` падает, если в Git
попали файлы из `data/`, датасеты (`.parquet`, `.csv.gz`, `.zip`) или файлы крупнее 5 МБ. GitHub Actions
(`.github/workflows/ci.yml`) запускает линтер и тесты на Python 3.11–3.13.

## Сверка рефакторинга

Код проекта был переработан из набора скриптов в пакет `geomag` с конфигурацией. Для проверки все шаги пересчитаны
и сопоставлены с таблицами, полученными прежним кодом: детерминированные столбцы совпали с точностью округления
таблиц (расхождения не больше $10^{-3}$), p-значения перестановок отличаются лишь погрешностью Монте-Карло (прежний
код использовал 1000–1500 перестановок, новый — 9999). Таблицы uplift (LightGBM) совпали полностью.
