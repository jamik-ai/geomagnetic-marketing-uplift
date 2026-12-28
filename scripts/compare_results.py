"""Сравнить таблицы результатов двух запусков (воспроизводимость).

Пример:
    GEOMAG_RESULTS_DIR=reports/results_repro make analyze
    python scripts/compare_results.py --candidate reports/results_repro

Проверка идёт по эталону: каждая публичная таблица обязана быть пересчитана, иначе сравнение
завершается с ошибкой. Таблицы, для которых нужны закрытые банковские данные, обязательны только с
флагом --bank (без него они сравниваются, если есть, и отмечаются как пропущенные, если нет).

Детерминированные столбцы сравниваются с относительной точностью 1e-6; p-значения
рандомизационных тестов (p_perm*, p_holm) — с допуском 0.02 (метод Монте-Карло); метрики
LightGBM (таблицы uplift) — с допуском 2e-3: результаты бустинга могут слегка зависеть от
платформы и числа потоков. Время обучения (seconds*) не сравнивается.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from geomag.paths import get_paths

BANK_TABLES = frozenset(
    {
        "bank_h1_h2",
        "bank_h4_cluster_quality",
        "bank_h4_profiles",
        "bank_h4_segments",
        "bank_mcc_table",
        "bank_placebo",
        "h3_attention_moderation",
    }
)
# публичные таблицы с банковскими строками: без закрытых данных сравниваются остальные строки
MIXED_TABLES = {
    "ablation_controls": "dataset",
    "h3_noaa_2x2": "outcome",
    "h3_noaa_continuous": "outcome",
    "kp_thresholds": "outcome",
    "power_curves": "source",
    "power_summary": "source",
}
STOCHASTIC_PREFIXES = ("p_perm", "p_holm", "power_", "size_")
LOOSE_FILES = ("h5_", "uplift_", "nested_", "leak_", "protocol_", "generic_ml", "lenta_")
IGNORED_PREFIXES = ("seconds",)
TOL_STOCHASTIC, TOL_LOOSE, RTOL = 0.02, 2e-3, 1e-6


def without_bank(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rows of a mixed table that can be recomputed from public data."""
    column = MIXED_TABLES.get(name)
    if column is None or column not in table:
        return table
    return table[~table[column].astype(str).str.match("Банк|Bank")].reset_index(drop=True)


def compare_file(ref: Path, cand: Path, bank: bool = True) -> tuple[bool, str]:
    if cand.stat().st_size == 0:
        return False, "пустой файл"
    a, b = pd.read_csv(ref), pd.read_csv(cand)
    if list(a.columns) != list(b.columns):
        return False, f"разные столбцы: {sorted(set(a.columns) ^ set(b.columns))}"
    if not bank:
        a, b = without_bank(a, ref.stem), without_bank(b, ref.stem)
    if len(b) == 0 and len(a) > 0:
        return False, "нет строк"
    if len(a) != len(b):
        return False, f"число строк {len(a)} != {len(b)}"
    worst, bad = 0.0, []
    for col in a.columns:
        if col.startswith(IGNORED_PREFIXES):
            continue
        missing = a[col].isna().to_numpy() != b[col].isna().to_numpy()
        if missing.any():
            bad.append(f"{col}: пропуски в других строках ({missing.sum()})")
            continue
        if not (pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col])):
            if not (a[col].astype(str) == b[col].astype(str)).all():
                bad.append(f"{col}: текст различается")
            continue
        x, y = (d[col].dropna().to_numpy(float) for d in (a, b))
        if not np.array_equal(np.isinf(x), np.isinf(y)):
            bad.append(f"{col}: бесконечности в других строках")
            continue
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        diff = float(np.max(np.abs(x - y))) if len(x) else 0.0
        worst = max(worst, diff)
        if col.startswith(STOCHASTIC_PREFIXES):
            ok = diff <= TOL_STOCHASTIC
        elif ref.name.startswith(LOOSE_FILES):
            ok = diff <= TOL_LOOSE
        else:
            ok = np.allclose(x, y, rtol=RTOL, atol=1e-9)
        if not ok:
            bad.append(f"{col}: max |Δ| = {diff:.3g}")
    return not bad, "; ".join(bad) if bad else f"max |Δ| = {worst:.2g}"


def compare_directories(ref_dir: Path, cand_dir: Path, bank: bool) -> tuple[int, int, list[str]]:
    """Число совпавших и обязательных таблиц и список проблем."""
    reference = {p.stem: p for p in sorted(ref_dir.glob("*.csv"))}
    candidate = {p.stem: p for p in sorted(cand_dir.glob("*.csv"))}
    required = [n for n in reference if bank or n not in BANK_TABLES]
    matched, problems = 0, []
    for name, ref in reference.items():
        if name not in candidate:
            if name in required:
                problems.append(f"{name}: таблица не пересчитана")
                print(f"[НЕТ ] {name:34s} обязательная таблица не создана")
            else:
                print(f"[банк] {name:34s} пропущена: нужны закрытые данные")
            continue
        ok, message = compare_file(ref, candidate[name], bank)
        matched += ok and name in required
        if not ok:
            problems.append(f"{name}: {message}")
        print(f"[{' ok ' if ok else 'FAIL'}] {name:34s} {message}")
    for name in sorted(candidate.keys() - reference.keys()):
        problems.append(f"{name}: нет эталона")
        print(f"[ ?  ] {name:34s} нет эталона")
    if not required:
        problems.append(f"в {ref_dir} нет эталонных таблиц")
    return matched, len(required), problems


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--reference", type=Path, default=Path("reports/results"))
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--bank", action="store_true", help="требовать и банковские таблицы")
    args = parser.parse_args()
    root = get_paths().root
    ref_dir = args.reference if args.reference.is_absolute() else root / args.reference
    cand_dir = args.candidate if args.candidate.is_absolute() else root / args.candidate
    if not cand_dir.is_dir():
        sys.exit(f"нет каталога с пересчитанными таблицами: {cand_dir}")
    matched, required, problems = compare_directories(ref_dir, cand_dir, args.bank)
    share = 100 * matched / max(required, 1)
    print(f"воспроизведено {matched} из {required} обязательных таблиц ({share:.0f} %)")
    if problems:
        sys.exit("расхождения:\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    main()
