"""Сравнить таблицы результатов двух запусков (воспроизводимость).

Пример:
    GEOMAG_RESULTS_DIR=reports/results_repro make analyze
    python scripts/compare_results.py --candidate reports/results_repro

Детерминированные столбцы сравниваются с относительной точностью 1e-6; p-значения
рандомизационных тестов (p_perm*, p_holm) — с допуском 0.02 (метод Монте-Карло); метрики
LightGBM (файлы h5_*) — с допуском 2e-3: результаты бустинга могут слегка зависеть от
платформы и числа потоков.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from geomag.paths import get_paths

STOCHASTIC_PREFIXES = ("p_perm", "p_holm", "power_", "size_")
LOOSE_FILES = ("h5_",)
TOL_STOCHASTIC, TOL_LOOSE, RTOL = 0.02, 2e-3, 1e-6


def compare_file(ref: Path, cand: Path) -> tuple[bool, str]:
    a, b = pd.read_csv(ref), pd.read_csv(cand)
    if list(a.columns) != list(b.columns):
        return False, f"разные столбцы: {sorted(set(a.columns) ^ set(b.columns))}"
    if len(a) != len(b):
        return False, f"число строк {len(a)} != {len(b)}"
    worst, bad = 0.0, []
    for col in a.columns:
        if not (pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col])):
            if not (a[col].astype(str) == b[col].astype(str)).all():
                bad.append(f"{col}: текст различается")
            continue
        x, y = a[col].to_numpy(float), b[col].to_numpy(float)
        diff = np.nanmax(np.abs(x - y)) if len(x) else 0.0
        worst = max(worst, float(diff))
        if col.startswith(STOCHASTIC_PREFIXES):
            ok = diff <= TOL_STOCHASTIC
        elif ref.name.startswith(LOOSE_FILES):
            ok = diff <= TOL_LOOSE
        else:
            ok = np.allclose(x, y, rtol=RTOL, atol=1e-9, equal_nan=True)
        if not ok:
            bad.append(f"{col}: max |Δ| = {diff:.3g}")
    return not bad, "; ".join(bad) if bad else f"max |Δ| = {worst:.2g}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--reference", type=Path, default=Path("reports/results"))
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    ref_dir = args.reference if args.reference.is_absolute() else get_paths().root / args.reference
    cand_dir = args.candidate if args.candidate.is_absolute() else get_paths().root / args.candidate
    failures = 0
    for cand in sorted(cand_dir.glob("*.csv")):
        ref = ref_dir / cand.name
        if not ref.exists():
            print(f"[нет эталона] {cand.name}")
            continue
        ok, message = compare_file(ref, cand)
        failures += not ok
        print(f"[{' ok ' if ok else 'FAIL'}] {cand.name:34s} {message}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
