# Воспроизведение исследования. `make help` — список целей.
PY ?= python
BANK := $(wildcard data/raw/bank/transact_18_22.csv)

.DEFAULT_GOAL := help
.PHONY: help install data prepare analyze figures all reproduce test lint format article app clean

help:  ## Показать цели
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "} {printf "  \033[1m%-10s\033[0m %s\n", $$1, $$2}'

install:  ## Установить пакет и зависимости разработки
	$(PY) -m pip install -e ".[dev]"

data:  ## Скачать публичные данные в data/raw (банковские нужно положить вручную)
	$(PY) scripts/00_download_data.py

prepare:  ## Построить суточные ряды и контекст (Kp, погода, прогнозы NOAA, X5, Kion, банк)
	$(PY) scripts/01_build_context.py
	$(PY) scripts/02_prepare_x5.py
	$(PY) scripts/04_prepare_kion.py
	$(PY) scripts/11_noaa_forecast.py
ifneq ($(BANK),)
	$(PY) scripts/03_prepare_bank.py
endif

analyze:  ## Оценки -> reports/results (закрытые банковские шаги — только если есть данные)
	$(PY) scripts/05_h1_daily_series.py
	$(PY) scripts/06_h1_event_study.py
	$(PY) scripts/07_kion_robustness.py
	$(PY) scripts/09_h4_segments_x5.py
	$(PY) scripts/19_h4_causal_forest_x5.py
	$(PY) scripts/20_ablation_controls.py
	$(PY) scripts/12_h3_forecast_vs_fact.py
	$(PY) scripts/13_h3_attention.py
	$(PY) scripts/16_power_simulation.py
	$(PY) scripts/33_kp_thresholds.py
	$(PY) scripts/18_m5_replication.py
	$(PY) scripts/23_kion_density.py
	$(PY) scripts/14_h5_uplift_x5.py
	$(PY) scripts/15_h5_replication.py
	$(PY) scripts/24_uplift_targeting.py
	$(PY) scripts/25_simple_rules.py
	$(PY) scripts/26_protocol_simulation.py
	$(PY) scripts/27_protocol_real.py
	$(PY) scripts/28_generic_ml_retrained.py
	$(PY) scripts/29_nested_scores.py
	$(PY) scripts/30_nested_tables.py
	$(PY) scripts/31_leak_and_ablation.py
	$(PY) scripts/32_lenta_balance.py
	$(PY) scripts/34_retrain_bootstrap.py
ifneq ($(BANK),)
	$(PY) scripts/08_bank_panel.py
	$(PY) scripts/10_h4_segments_bank.py
endif

figures:  ## Рисунки -> reports/figures
	$(PY) scripts/17_make_figures.py
	$(PY) scripts/21_summary_figures.py

all: data prepare analyze figures  ## Всё по порядку

reproduce:  ## Пересчитать в reports/results_repro и сравнить с закоммиченными результатами
	GEOMAG_RESULTS_DIR=reports/results_repro $(MAKE) analyze
	$(PY) scripts/compare_results.py --candidate reports/results_repro $(if $(BANK),--bank)

test:  ## Тесты (данные не нужны)
	$(PY) -m pytest

lint:  ## Проверка стиля
	ruff check .
	ruff format --check .

format:  ## Автоформатирование
	ruff check --fix .
	ruff format .

article:  ## Собрать PDF/DOCX статьи (нужны pandoc, Chrome и tectonic)
	./scripts/build_article.sh
	./scripts/build_article.sh preprint

app:  ## Запустить обозреватель результатов (Streamlit)
	$(PY) -m pip install -q -e ".[app]" && streamlit run app/streamlit_app.py

clean:  ## Удалить кэши
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info reports/results_repro
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
