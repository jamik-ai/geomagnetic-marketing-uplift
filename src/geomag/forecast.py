"""Архив прогнозов NOAA SWPC: ежедневные отчёты RSGA (Solar Geophysical Activity Report).

Отчёт выпускается в 22:00 UTC дня ``d`` и содержит вероятности состояний «Active»,
«Minor Storm» и «Major-severe storm» для средних широт на дни ``d+1``, ``d+2``, ``d+3``.
Состояния взаимоисключающие: «Active» — это K = 4, «Minor Storm» — K = 5, «Major-severe» — K >= 6.
Поэтому вероятность бури в определении работы (Kp >= 4) — сумма трёх вероятностей ``p_storm``.
Одна P(Active) занижает прогноз именно перед сильными бурями: на 04.11.2021 было 35/45/10.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

_PROB_RE = re.compile(
    r"VI\.\s+Geomagnetic Activity Probabilities.*?A\.\s+Middle Latitudes\s+"
    r"Active\s+(\d+)/(\d+)/(\d+)\s+"
    r"Minor Storm\s+(\d+)/(\d+)/(\d+)\s+"
    r"Major-severe storm\s+(\d+)/(\d+)/(\d+)",
    re.S,
)
_AP_RE = re.compile(r"Predicted Afr/Ap.*?\s(\d+)/(\d+)-(\d+)/(\d+)-(\d+)/(\d+)")
_FILE_RE = re.compile(r"^(\d{8})RSGA\.txt$")


@dataclass(frozen=True)
class RsgaForecast:
    """Прогноз одного отчёта на горизонты 1, 2, 3 дня (проценты)."""

    p_active: tuple[int, int, int]
    p_minor: tuple[int, int, int]
    p_major: tuple[int, int, int]
    ap_pred: tuple[int, int, int] | None


def parse_rsga(text: str) -> RsgaForecast | None:
    """Разобрать текст отчёта RSGA; ``None``, если раздел VI не найден."""
    m = _PROB_RE.search(text)
    if not m:
        return None
    v = [int(x) for x in m.groups()]
    ap = _AP_RE.search(text)
    ap_pred = (int(ap.group(2)), int(ap.group(4)), int(ap.group(6))) if ap else None
    return RsgaForecast(tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:9]), ap_pred)


def load_forecasts(directory: str | Path) -> pd.DataFrame:
    """Все отчёты каталога -> длинная таблица.

    Столбцы: issue, target, h, p_active, p_minor, p_major, p_storm, ap_pred.
    """
    rows = []
    for path in sorted(Path(directory).glob("*RSGA.txt")):
        match = _FILE_RE.match(path.name)
        if not match:
            continue
        issue = pd.to_datetime(match.group(1))
        fc = parse_rsga(path.read_text(errors="ignore"))
        if fc is None:
            continue
        for h in (1, 2, 3):
            rows.append(
                {
                    "issue": issue,
                    "target": issue + pd.Timedelta(days=h),
                    "h": h,
                    "p_active": fc.p_active[h - 1],
                    "p_minor": fc.p_minor[h - 1],
                    "p_major": fc.p_major[h - 1],
                    "p_storm": min(100, fc.p_active[h - 1] + fc.p_minor[h - 1] + fc.p_major[h - 1]),
                    "ap_pred": fc.ap_pred[h - 1] if fc.ap_pred else np.nan,
                }
            )
    return pd.DataFrame(rows)


def forecast_series(fc: pd.DataFrame, index: pd.DatetimeIndex, horizon: int = 1) -> pd.Series:
    """P(Kp >= 4), выпущенная за ``horizon`` дней до даты, на индексе ``index``."""
    return fc[fc.h == horizon].set_index("target").p_storm.reindex(index)


def forecast_skill(
    fc: pd.DataFrame, ctx: pd.DataFrame, thresholds: Iterable[int] = (30, 40, 50, 70)
) -> pd.DataFrame:
    """Качество прогноза относительно фактической бури: AUC и точность/полнота по порогам."""
    # прогноз выпускается на сутки UTC, поэтому сравнивается с бурями по суткам UTC
    ctx = ctx.assign(storm=ctx.get("storm_utc", ctx.storm))
    x = fc.merge(ctx[["kp_max", "storm", "ap_daily"]], left_on="target", right_index=True)
    out = []
    for h in (1, 2, 3):
        s = x[x.h == h]
        scores = [
            ("P(Kp>=4)", s.p_storm),
            ("P(Active) only", s.p_active),
            ("Predicted Ap", s.ap_pred),
        ]
        for name, sc in scores:
            ok = sc.notna()
            out.append(
                {
                    "h": h,
                    "score": name,
                    "auc_vs_storm": roc_auc_score(s.storm[ok], sc[ok]),
                    "n": int(ok.sum()),
                    "storm_rate": s.storm.mean(),
                }
            )
        for thr in thresholds:
            pred = (s.p_storm >= thr).astype(int)
            tp = int(((pred == 1) & (s.storm == 1)).sum())
            out.append(
                {
                    "h": h,
                    "score": f"P(Kp>=4)>={thr}%",
                    "auc_vs_storm": np.nan,
                    "n": len(s),
                    "storm_rate": s.storm.mean(),
                    "flagged_days": int(pred.sum()),
                    "precision": tp / max(int(pred.sum()), 1),
                    "recall": tp / s.storm.sum(),
                }
            )
    return pd.DataFrame(out)


def roc_points(fc: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    """Точки ROC-кривой прогноза P(Kp >= 4) по горизонтам (для рисунка)."""
    ctx = ctx.assign(storm=ctx.get("storm_utc", ctx.storm))
    x = fc.merge(ctx[["storm"]], left_on="target", right_index=True)
    rows = []
    for h in (1, 2, 3):
        s = x[x.h == h]
        fpr, tpr, _ = roc_curve(s.storm, s.p_storm)
        rows.append(pd.DataFrame({"h": h, "fpr": fpr, "tpr": tpr}))
    return pd.concat(rows, ignore_index=True)
