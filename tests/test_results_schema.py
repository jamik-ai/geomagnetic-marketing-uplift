"""Таблицы результатов и рисунки: наличие и схема (от них зависят README и обозреватель)."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"

SCHEMA = {
    "h1_series": [
        "source",
        "outcome",
        "spec",
        "lags",
        "n",
        "storm_days",
        "b0_pct",
        "b0_se",
        "cum_pct",
        "cum_se",
        "p_perm",
    ],
    "h1_event_study": ["source", "k", "beta_pct", "se_pct", "joint_lead_p"],
    "h1_perm_beta0": ["source", "beta0_pct", "p_perm", "p_holm"],
    "kion_robust": ["spec", "beta_pct", "se_pct", "p_perm", "n", "storm_days"],
    "bank_h1_h2": ["outcome", "lags", "beta_pct", "se_pct", "p_hac", "p_perm", "n", "storm_days"],
    "bank_placebo": ["outcome", "sample", "n_calendars", "beta_pct", "placebo_sd_pct", "p_placebo"],
    "bank_mcc_table": ["mcc", "n_total", "beta_pct", "se_pct", "p", "channel", "q_bh", "sig_q05"],
    "bank_h4_segments": ["channel", "seg", "beta_pct", "se_pct", "wald_p_equal"],
    "bank_h4_profiles": ["seg", "share", "n_tx", "sh_on"],
    "bank_h4_cluster_quality": ["method", "silhouette", "davies_bouldin"],
    "h4_segments": ["outcome", "segment", "beta_pct", "se_pct", "wald_p_equal"],
    "h4_segment_profiles": ["seg", "share", "n_rec", "mean_check"],
    "h4_x5_silhouette": ["k", "silhouette"],
    "h4_x5_cate_groups": [
        "group",
        "clients",
        "tau_hat_mean_pct",
        "beta_pct",
        "se_pct",
        "wald_p_equal",
    ],
    "h4_x5_cate_importance": ["feature", "importance"],
    "kion_density": ["dist", "mean", "sd", "p025", "p975", "skew", "p"],
    "kion_sensitivity": ["spec", "beta_pct", "p_perm", "storm_days"],
    "uplift_heldout_curves": ["dataset", "phi", "ig_over_ate_median", "ci_lo", "ci_hi"],
    "uplift_deciles": ["dataset", "model", "decile", "n", "uplift", "se", "ate"],
    "uplift_cost": ["dataset", "c_over_ate", "gain_median", "gain_ci_lo", "gain_ci_hi"],
    "uplift_profile": ["dataset", "feature", "top30_mean", "bottom20_mean"],
    "nested_summary": ["dataset", "strategy", "qini", "share_at_30", "share_lo", "share_hi"],
    "nested_curves": ["dataset", "phi", "ig_over_ate", "ci_lo", "ci_hi", "band_lo", "band_hi"],
    "nested_cost": ["dataset", "c_over_ate", "phi", "gain", "ci_lo", "ci_hi", "band_lo", "band_hi"],
    "nested_threshold": ["dataset", "strategy", "break_even", "pointwise_from", "band_from"],
    "nested_repeats": ["dataset", "seed", "qini", "share_at_30", "break_even"],
    "nested_retrained": ["statistic", "version", "replicates", "point", "sd", "sd_ratio"],
    "nested_ablation": ["dataset", "variant", "qini", "auuc", "share_at_30", "gain_1.0", "seconds"],
    "leak_experiment": ["dataset", "experiment", "protocol", "assignment_auc", "qini", "gain_1.0"],
    "lenta_balance_tests": ["dataset", "features", "assignment_auc", "auc_p_perm", "joint_p_perm"],
    "lenta_ate_sensitivity": ["dataset", "features", "quantity", "estimator", "estimate", "ci_lo"],
    "attention_timezones": ["spec", "article", "forecast_pct", "pct_lo", "pct_hi"],
    "attention_placebo": ["kind", "article", "forecast_pct", "diff_from_main", "diff_z"],
    "kp_thresholds": ["outcome", "kp_threshold", "event_days", "beta_pct", "ci_lo", "ci_hi"],
    "generic_ml_retrained": ["scenario", "strength", "version", "replications", "claim_rate"],
    "protocol_simulation": ["scenario", "strength", "n", "audit", "inference", "claim_rate"],
    "protocol_real": ["dataset", "features", "inference", "gain", "lo", "hi", "claimed"],
    "kion_outcomes": ["outcome", "sample", "beta_pct", "p_perm", "p_mc", "p_shift", "p_holm_mc"],
    "ablation_controls": [
        "dataset",
        "outcome",
        "step",
        "controls",
        "beta_pct",
        "se_iid_pct",
        "se_hac_pct",
        "p_iid",
        "p_hac",
        "p_perm",
    ],
    "noaa_forecast_skill": ["h", "score", "auc_vs_storm", "n", "storm_rate"],
    "noaa_forecast_roc": ["h", "fpr", "tpr"],
    "h3_noaa_2x2": [
        "outcome",
        "thr",
        "cell",
        "beta_pct",
        "se_pct",
        "days",
        "p_additive",
        "p_expect_eq_physio",
    ],
    "h3_noaa_continuous": ["outcome", "b_storm_pct", "b_pforecast_per10pp_pct", "p_pf"],
    "attention_response": [
        "spec",
        "article",
        "n",
        "b_storm",
        "se_storm",
        "b_forecast_per10",
        "se_forecast",
    ],
    "h3_attention_moderation": [
        "outcome",
        "expect_highattn",
        "expect_lowattn",
        "p_hi_eq_lo",
        "days_hi",
        "days_lo",
    ],
    "power_summary": [
        "source",
        "outcome",
        "hac_se_pct",
        "perm_sd_pct",
        "mc_sd_pct",
        "p_mc",
        "mde80_hac_pct",
        "mde80_perm_pct",
        "size_hac",
        "size_perm",
    ],
    "m5_replication": [
        "outcome",
        "n",
        "storm_days",
        "beta_pct",
        "se_pct",
        "p_hac",
        "p_perm",
        "p_mc",
        "rho",
        "mde80_perm_pct",
        "size_hac",
        "size_perm",
    ],
    "power_curves": ["source", "outcome", "effect_pct", "power_hac", "power_perm"],
}
for experiment in ("x5", "lenta", "megafon"):
    SCHEMA[f"h5_{experiment}_summary"] = [
        "dataset",
        "n",
        "treated_share",
        "conv_treated",
        "conv_control",
        "ate",
        "ate_se",
    ]
    SCHEMA[f"h5_{experiment}_ranking"] = [
        "dataset",
        "model",
        "qini_auc",
        "qini_ci_lo",
        "qini_ci_hi",
        "uplift_at_30",
        "ig_30",
        "ig_100",
    ]
    SCHEMA[f"h5_{experiment}_paired"] = ["model_a", "model_b", "delta_qini", "ci_lo", "p_holm"]
    SCHEMA[f"h5_{experiment}_curves"] = ["dataset", "model", "phi", "ig_over_ate"]
    SCHEMA[f"h5_{experiment}_balance"] = ["feature", "std_diff", "z", "used"]
    SCHEMA[f"h5_{experiment}_profit_splits"] = [
        "dataset",
        "c_over_m",
        "c_over_ate",
        "n_splits",
        "gain_median",
        "gain_p05",
        "gain_p95",
        "share_positive",
        "most_chosen_model",
    ]

FIGURE_FILES = [
    "banner.png",
    "fig_forest_h1_h2.png",
    "fig_event_study.png",
    "fig_power.png",
    "fig_forecast_roc.png",
    "fig_attention_timeline.png",
    "fig_uplift_curves.png",
    "fig_uplift_profit.png",
]


@pytest.mark.skipif(not RESULTS.exists(), reason="нет каталога результатов")
@pytest.mark.parametrize("name", sorted(SCHEMA))
def test_results_table_has_expected_columns(name):
    path = RESULTS / f"{name}.csv"
    assert path.exists(), f"нет таблицы {path.name}"
    table = pd.read_csv(path)
    missing = [c for c in SCHEMA[name] if c not in table.columns]
    assert not missing, f"{name}: нет столбцов {missing}"
    assert len(table) > 0


@pytest.mark.skipif(not RESULTS.exists(), reason="нет каталога результатов")
def test_no_unexpected_result_files():
    unexpected = sorted(p.name for p in RESULTS.glob("*.csv") if p.stem not in SCHEMA)
    assert not unexpected, f"таблицы без описания схемы в тесте: {unexpected}"


@pytest.mark.skipif(not FIGURES.exists(), reason="нет каталога рисунков")
@pytest.mark.parametrize("name", FIGURE_FILES)
def test_figures_exist(name):
    assert (FIGURES / name).stat().st_size > 5_000


def test_markdown_image_links_resolve():
    """Картинки в README и статье не должны ссылаться в пустоту."""
    broken = []
    for md in (ROOT / "README.md", ROOT / "reports" / "article.md"):
        if not md.exists():
            continue
        for target in re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", md.read_text(encoding="utf-8")):
            if target.startswith("http"):
                continue
            if not (md.parent / target).exists():
                broken.append(f"{md.name}: {target}")
    assert not broken, broken
