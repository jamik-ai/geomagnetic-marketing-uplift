"""H4 на клиентах X5: сегменты по поведению (половина A), реакция на бурю (половина B).

Результаты: reports/results/h4_segments.csv, h4_segment_profiles.csv, h4_x5_silhouette.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomag.config import load_config, window
from geomag.datasets import load_context
from geomag.inference import daily_design
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.segments import stacked_segment_effects, x5_segments

NAMES = ["S1 (малый чек)", "S2 (средний чек)", "S3 (крупный чек)"]  # по возрастанию среднего чека


def main() -> None:
    cfg = load_config()
    seg_cfg, inf = cfg["segments"]["x5"], cfg["inference"]
    weather = inf["weather_controls"]
    receipts = pd.read_parquet(
        get_paths().interim / "x5_receipts.parquet",
        columns=["client_id", "date", "total", "store", "n_items"],
    )
    out = x5_segments(
        receipts,
        start=window(cfg, "x5")[0],
        n_clusters=seg_cfg["n_clusters"],
        n_components=seg_cfg["pca_components"],
        seed=inf["seed"],
    )
    profile = out["profile"]
    order = profile.sort_values("mean_check").index.tolist()
    names = dict(zip(order, NAMES, strict=True))
    half_b = out["half_b"]
    daily = (
        half_b.groupby(["seg", "date"])
        .agg(rec=("total", "size"), chk=("total", "mean"))
        .reset_index()
    )
    ctx = load_context()
    rows = []
    for outcome, label in [("rec", "ln_receipts"), ("chk", "ln_mean_check")]:
        parts = []
        for seg in order:
            d = (
                daily[daily.seg == seg]
                .set_index("date")
                .join(ctx)
                .dropna(subset=[*weather, "storm"])
            )
            s, ctrl = daily_design(d, inf["spline_df"]["x5"], weather)
            parts.append(
                {
                    "storm": s[:, 0],
                    "ctrl": ctrl,
                    "y": np.log(d[outcome]).to_numpy(),
                    "cluster": d.index.to_numpy(),
                }
            )
        beta, se, p_equal = stacked_segment_effects(parts)
        for g, seg in enumerate(order):
            rows.append(
                {
                    "outcome": label,
                    "segment": names[seg],
                    "beta_pct": 100 * beta[g],
                    "se_pct": 100 * se[g],
                    "wald_p_equal": p_equal,
                }
            )
    effects = pd.DataFrame(rows)
    save_table(effects, "h4_segments")
    save_table(profile.rename(index=names), "h4_segment_profiles", index=True)
    save_table(out["silhouette"], "h4_x5_silhouette")
    print(out["silhouette"].round(3).to_string())
    print(profile.rename(index=names).round(3))
    print(effects.round(3).to_string())


if __name__ == "__main__":
    main()
