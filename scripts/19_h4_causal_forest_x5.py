"""H4 на клиентах X5 методом causal forest: неоднородность эффекта бури без заданных сегментов.

Клиенты половины B (та же, что в 09_h4_segments_x5.py) случайно делятся на B1 и B2. На панели
«клиент × день» клиентов B1 обучается CausalForestDML: эффект бури на покупки клиента как функция
его признаков, календарь и погода снимаются ML-моделями первого шага. Модель предсказывает эффект
tau(x) для клиентов B2; они делятся на терцили по предсказанию, и эффект бури в каждой группе
оценивается той же регрессией с кластеризацией по датам, что и в 09 (GATES). Если неоднородность
реальна, эффекты групп должны расти от нижней терцили к верхней; H0 — эффекты равны.

Результаты: reports/results/h4_x5_cate_groups.csv, h4_x5_cate_importance.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomag.config import load_config, window
from geomag.datasets import load_context
from geomag.inference import daily_design
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.segments import (
    client_day_panel,
    stacked_segment_effects,
    storm_cate_forest,
    x5_client_features,
    x5_segments,
)

FEATURES = {
    "n_rec": "число чеков",
    "n_days": "число дней с покупками",
    "spend": "расходы",
    "mean_check": "средний чек",
    "n_store": "число магазинов",
    "items": "товаров в чеке",
    "wk": "доля покупок в выходные",
    "cv_check": "вариация чека",
}
GROUPS = ["T1 (малый прогноз эффекта)", "T2", "T3 (большой прогноз эффекта)"]


def main() -> None:
    cfg = load_config()
    inf, cf = cfg["inference"], cfg["segments"]["x5_forest"]
    weather = inf["weather_controls"]
    start, end = window(cfg, "x5")
    receipts = pd.read_parquet(
        get_paths().interim / "x5_receipts.parquet",
        columns=["client_id", "date", "total", "store", "n_items"],
    )
    receipts = receipts[(receipts.date >= start) & (receipts.date <= end)]
    half_b = x5_segments(receipts, start=start, seed=inf["seed"])["half_b"]
    features = np.log1p(x5_client_features(half_b)[list(FEATURES)].clip(lower=0))

    rng = np.random.default_rng(inf["seed"])
    clients = features.index.to_numpy()
    in_b1 = rng.random(len(clients)) < 0.5
    b1 = rng.choice(clients[in_b1], cf["n_train_clients"], replace=False)
    b2 = clients[~in_b1]

    ctx = load_context().loc[start:end].dropna(subset=[*weather, "storm"])
    dates = ctx.index
    storm, day_ctrl = daily_design(ctx, inf["spline_df"]["x5"], weather)
    storm = storm[:, 0]
    print(f"обучение: {len(b1)} клиентов × {len(dates)} дней; оценка: {len(b2)} клиентов")

    est = storm_cate_forest(
        client_day_panel(half_b, b1, dates),
        features,
        storm,
        day_ctrl,
        seed=inf["seed"],
        n_estimators=cf["n_estimators"],
        min_samples_leaf=cf["min_samples_leaf"],
    )
    tau = pd.Series(est.effect(features.loc[b2].to_numpy(float)), index=b2)
    group = pd.qcut(tau.rank(method="first"), 3, labels=False)

    # GATES: эффект бури по группам клиентов B2 на суточных рядах с контролями
    b2_receipts = half_b[half_b.client_id.isin(set(b2))]
    b2_receipts = b2_receipts.assign(g=b2_receipts.client_id.map(group))
    daily = b2_receipts.groupby(["g", "date"]).size().rename("rec").reset_index()
    parts = []
    for g in range(3):
        d = daily[daily.g == g].set_index("date").reindex(dates)
        parts.append(
            {
                "storm": storm,
                "ctrl": day_ctrl,
                "y": np.log(d.rec.to_numpy(float)),
                "cluster": dates.to_numpy(),
            }
        )
    beta, se, p_equal = stacked_segment_effects(parts)
    groups = pd.DataFrame(
        {
            "group": GROUPS,
            "clients": [int((group == g).sum()) for g in range(3)],
            "tau_hat_mean_pct": [100 * tau[group == g].mean() for g in range(3)],
            "beta_pct": 100 * beta,
            "se_pct": 100 * se,
            "wald_p_equal": p_equal,
            "storm_days": int(storm.sum()),
            "train_clients": len(b1),
        }
    )
    importance = pd.DataFrame(
        {"feature": list(FEATURES.values()), "importance": est.feature_importances_}
    ).sort_values("importance", ascending=False)
    save_table(groups, "h4_x5_cate_groups")
    save_table(importance, "h4_x5_cate_importance")
    print(groups.round(3).to_string())
    print(importance.round(3).to_string())


if __name__ == "__main__":
    main()
