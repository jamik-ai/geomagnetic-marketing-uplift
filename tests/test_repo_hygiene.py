"""Защита от случайной публикации данных: в Git не должно быть датасетов и больших файлов."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_SUFFIXES = (".parquet", ".csv.gz", ".zip", ".json.gz", ".feather", ".pkl", ".npz", ".h5")
MAX_BYTES = 5 * 1024 * 1024  # крупнейший допустимый файл (PDF статьи ≈ 1–2 МБ)


def _tracked() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("не git-репозиторий")
    return [line for line in out.splitlines() if line and (ROOT / line).exists()]


def test_no_data_directory_content_is_tracked():
    offenders = [f for f in _tracked() if f.startswith("data/") and f != "data/README.md"]
    assert not offenders, f"в Git попали файлы из data/: {offenders}"


def test_no_dataset_like_files_are_tracked():
    offenders = [f for f in _tracked() if f.endswith(DATA_SUFFIXES)]
    assert not offenders, f"похоже на датасеты: {offenders}"


def test_csv_files_live_only_in_results():
    offenders = [
        f for f in _tracked() if f.endswith(".csv") and not f.startswith("reports/results/")
    ]
    assert not offenders, f"CSV вне reports/results: {offenders}"


def test_results_tables_are_small():
    big = [
        f
        for f in _tracked()
        if f.startswith("reports/results/") and (ROOT / f).stat().st_size > 400_000
    ]
    assert not big, f"слишком большие таблицы результатов (это уже данные?): {big}"


def test_no_large_files_are_tracked():
    big = [f for f in _tracked() if (ROOT / f).stat().st_size > MAX_BYTES]
    assert not big, f"файлы крупнее {MAX_BYTES // 2**20} МБ: {big}"


def test_gitignore_protects_data():
    text = (ROOT / ".gitignore").read_text()
    assert "data/*" in text and "!data/README.md" in text
