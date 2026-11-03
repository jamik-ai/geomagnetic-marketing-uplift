"""Общие фикстуры: образцы входных файлов в миниатюре и изоляция путей."""

from __future__ import annotations

import pytest

# Фрагмент реального отчёта NOAA SWPC RSGA от 15.03.2019 (разделы V и VI)
RSGA_SAMPLE = """\
:Product: 0315RSGA.txt
:Issued: 2019 Mar 15 2200 UTC
Joint USAF/NOAA Solar Geophysical Activity Report and Forecast
SDF Number 74 Issued at 2200Z on 15 Mar 2019

V.  Geomagnetic A Indices
Observed Afr/Ap 14 Mar  006/006
Estimated Afr/Ap 15 Mar  007/008
Predicted Afr/Ap 16 Mar-18 Mar  007/008-008/008-006/005

VI.  Geomagnetic Activity Probabilities 16 Mar-18 Mar
A.  Middle Latitudes
Active                10/15/10
Minor Storm           05/05/01
Major-severe storm    01/01/01
B.  High Latitudes
Active                15/15/15
Minor Storm           25/25/20
Major-severe storm    20/25/15
"""


@pytest.fixture
def rsga_sample() -> str:
    return RSGA_SAMPLE


def kp_lines(year: int, month: int, day: int, kps: list[float]) -> list[str]:
    """Восемь 3-часовых записей в формате файла GFZ (YYYY MM DD hh.h hh._m days days_m Kp ap D)."""
    return [
        f"{year} {month:02d} {day:02d} {3 * i:04.1f} {3 * i + 1.5:04.1f} "
        f"0.00000 0.12500 {kp:5.3f} 10 1"
        for i, kp in enumerate(kps)
    ]


@pytest.fixture
def kp_file(tmp_path):
    """Файл Kp на три суток: спокойные, буря (Kp max = 5.0), на границе (Kp max = 4.0)."""
    lines = ["# GFZ Kp (учебный образец)", "# YYYY MM DD hh.h hh._m days days_m Kp ap D"]
    lines += kp_lines(2018, 1, 1, [1.0] * 8)
    lines += kp_lines(2018, 1, 2, [2.0, 3.0, 5.0, 4.0, 3.0, 2.0, 1.0, 1.0])
    lines += kp_lines(2018, 1, 3, [4.0, 3.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    path = tmp_path / "kp.txt"
    path.write_text("\n".join(lines) + "\n")
    return path
