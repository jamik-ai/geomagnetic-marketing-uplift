"""H4 на банковских клиентах: автоэнкодер + K-means (половина A), реакция на бурю (половина B).

Результаты: reports/results/bank_h4_cluster_quality.csv, bank_h4_profiles.csv, bank_h4_segments.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomag.channels import get_channels
from geomag.config import load_config, window
from geomag.datasets import bank_dates, load_context
from geomag.inference import calendar_controls, monthly_fe_controls
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.segments import (
    bank_client_features,
    bank_segment_day,
    bank_segments,
    stacked_segment_effects,
)


def main() -> None:
    cfg = load_config()
    seg_cfg, inf = cfg["segments"]["bank"], cfg["inference"]
    weather = inf["weather_controls"]
    channels = get_channels(cfg)
    csv = get_paths().raw / "bank" / "transact_18_22.csv"
    features = bank_client_features(
        csv, channels.online, seg_cfg["food"], seg_cfg["travel"], seg_cfg["cash"]
    )
    print(f"клиентов: {len(features):,}")
    out = bank_segments(features, seg_cfg["n_clusters"], inf["seed"])
    save_table(out["quality"], "bank_h4_cluster_quality")
    save_table(out["profile"], "bank_h4_profiles", index=True)
    print(out["quality"].round(3).to_string())
    print(out["profile"].round(3))

    seg_day = bank_segment_day(
        csv, out["segments"], out["half_a"], channels.online, channels.offline
    )
    dates = bank_dates(cfg)
    frame = load_context().reindex(dates)
    ctrl_full = monthly_fe_controls(
        dates,
        calendar_controls(frame),
        tuple(window(cfg, "lockdown")),
        frame[weather].to_numpy(),
        day_of_month=inf["bank_day_of_month_fe"],
    )
    storm = frame.storm.to_numpy(dtype=float)
    rows = []
    for channel in ("off", "on"):
        parts = []
        for g in range(seg_cfg["n_clusters"]):
            s = (
                seg_day[(seg_day.seg == g) & (seg_day.ch == channel)]
                .set_index("date")
                .n.reindex(dates)
            )
            y = np.log(s.replace(0, np.nan)).to_numpy()
            ok = ~np.isnan(y)
            parts.append(
                {"storm": storm[ok], "ctrl": ctrl_full[ok], "y": y[ok], "cluster": np.where(ok)[0]}
            )
        beta, se, p_equal = stacked_segment_effects(parts)
        for g in range(seg_cfg["n_clusters"]):
            rows.append(
                {
                    "channel": channel,
                    "seg": g,
                    "beta_pct": 100 * beta[g],
                    "se_pct": 100 * se[g],
                    "wald_p_equal": p_equal,
                }
            )
    effects = pd.DataFrame(rows)
    save_table(effects, "bank_h4_segments")
    print(effects.round(3).to_string())


if __name__ == "__main__":
    main()
