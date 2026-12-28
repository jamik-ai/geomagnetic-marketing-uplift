"""The reproducibility check must fail when results are missing, empty or incomplete."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "compare_results", Path(__file__).resolve().parents[1] / "scripts" / "compare_results.py"
)
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


@pytest.fixture
def directories(tmp_path):
    ref, cand = tmp_path / "ref", tmp_path / "cand"
    ref.mkdir()
    cand.mkdir()
    pd.DataFrame({"name": ["a", "b"], "beta": [1.0, None]}).to_csv(ref / "m5.csv", index=False)
    pd.DataFrame({"beta": [2.0]}).to_csv(ref / "bank_h1_h2.csv", index=False)
    pd.DataFrame({"source": ["X5", "Банк"], "sigma": [1.0, 2.0]}).to_csv(
        ref / "power_summary.csv", index=False
    )
    return ref, cand


def copy(ref, cand, *names):
    for name in names:
        (cand / f"{name}.csv").write_bytes((ref / f"{name}.csv").read_bytes())


def test_empty_directory_is_a_failure(directories):
    matched, required, problems = compare.compare_directories(*directories, bank=False)
    assert (matched, required) == (0, 2) and len(problems) == 2


def test_public_run_does_not_need_bank_tables_or_rows(directories):
    ref, cand = directories
    copy(ref, cand, "m5")
    pd.DataFrame({"source": ["X5"], "sigma": [1.0]}).to_csv(cand / "power_summary.csv", index=False)
    assert compare.compare_directories(ref, cand, bank=False) == (2, 2, [])
    _, required, problems = compare.compare_directories(ref, cand, bank=True)
    assert required == 3 and len(problems) == 2


@pytest.mark.parametrize(
    "table",
    [
        {"name": ["a", "b"], "beta": [1.0, 3.0]},  # a missing value became a number
        {"name": ["a", "b"], "beta": [None, None]},
        {"name": ["a", "b"], "beta": [1.1, None]},
        {"name": ["a"], "beta": [1.0]},
        {"name": [], "beta": []},
        {"name": ["a", "b"], "gamma": [1.0, None]},
    ],
)
def test_differences_are_reported(directories, table):
    ref, cand = directories
    pd.DataFrame(table).to_csv(cand / "m5.csv", index=False)
    assert not compare.compare_file(ref / "m5.csv", cand / "m5.csv")[0]


def test_empty_file_is_reported(directories):
    ref, cand = directories
    (cand / "m5.csv").write_text("")
    assert compare.compare_file(ref / "m5.csv", cand / "m5.csv") == (False, "пустой файл")
