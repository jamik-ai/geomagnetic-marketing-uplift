from __future__ import annotations

import numpy as np
import pandas as pd

from geomag.forecast import forecast_skill, load_forecasts, parse_rsga


def test_parse_rsga_extracts_middle_latitude_probabilities(rsga_sample):
    fc = parse_rsga(rsga_sample)
    assert fc is not None
    assert fc.p_active == (10, 15, 10)  # средние широты, а не высокие (15/15/15)
    assert fc.p_minor == (5, 5, 1)
    assert fc.p_major == (1, 1, 1)
    assert fc.ap_pred == (8, 8, 5)


def test_parse_rsga_returns_none_without_probability_section():
    assert parse_rsga("Not a forecast report") is None


def test_parse_rsga_without_ap_line(rsga_sample):
    text = "\n".join(line for line in rsga_sample.splitlines() if "Predicted Afr/Ap" not in line)
    fc = parse_rsga(text)
    assert fc is not None and fc.ap_pred is None


def test_load_forecasts_builds_long_table(tmp_path, rsga_sample):
    (tmp_path / "20190315RSGA.txt").write_text(rsga_sample)
    (tmp_path / "20190316RSGA.txt").write_text(rsga_sample)
    (tmp_path / "notes.txt").write_text("не отчёт")
    (tmp_path / "20190317RSGA.txt").write_text("битый отчёт")
    fc = load_forecasts(tmp_path)
    assert len(fc) == 6 and set(fc.h) == {1, 2, 3}
    first = fc[(fc.issue == "2019-03-15") & (fc.h == 1)].iloc[0]
    assert first.target == pd.Timestamp("2019-03-16") and first.p_active == 10
    assert first.p_storm == 16  # 10 + 5 + 1: состояния взаимоисключающие
    third = fc[(fc.issue == "2019-03-15") & (fc.h == 3)].iloc[0]
    assert third.target == pd.Timestamp("2019-03-18") and third.ap_pred == 5


def test_forecast_skill_perfect_forecast_has_unit_auc():
    days = pd.date_range("2019-01-01", periods=60)
    storm = (np.arange(60) % 4 == 0).astype(int)
    ctx = pd.DataFrame(
        {"kp_max": 2.0 + 3 * storm, "storm": storm, "ap_daily": 5.0 + 20 * storm}, index=days
    )
    rows = []
    for h in (1, 2, 3):
        rows.append(
            pd.DataFrame(
                {
                    "issue": days - pd.Timedelta(days=h),
                    "target": days,
                    "h": h,
                    "p_active": 5 + 60 * storm,
                    "p_minor": 1 + 10 * storm,
                    "p_major": 0,
                    "p_storm": 6 + 70 * storm,
                    "ap_pred": 5 + 20 * storm,
                }
            )
        )
    skill = forecast_skill(pd.concat(rows), ctx, thresholds=(30,))
    auc = skill.dropna(subset=["auc_vs_storm"])
    assert (auc.auc_vs_storm == 1.0).all()
    thr = skill[skill.score == "P(Kp>=4)>=30%"]
    assert (thr.precision == 1.0).all() and (thr.recall == 1.0).all()
