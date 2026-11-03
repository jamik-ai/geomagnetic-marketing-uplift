from __future__ import annotations

import pandas as pd

from geomag.channels import Channels, get_channels
from geomag.config import load_config, window
from geomag.paths import Paths


def test_config_has_expected_sections_and_ordered_windows():
    cfg = load_config()
    for key in (
        "storm",
        "windows",
        "inference",
        "weather",
        "forecast",
        "channels",
        "uplift",
        "power",
    ):
        assert key in cfg
    for name in ("context", "bank", "x5", "kion", "lockdown"):
        start, end = window(cfg, name)
        assert pd.Timestamp(start) < pd.Timestamp(end)
    ctx_start, ctx_end = window(cfg, "context")
    for name in ("bank", "x5", "kion"):
        start, end = window(cfg, name)
        assert ctx_start <= start and end <= ctx_end  # окна лежат внутри периода контекста
    assert cfg["storm"]["kp_threshold"] < cfg["storm"]["kp_threshold_g1"]


def test_channels_are_disjoint_and_labelled():
    ch = get_channels()
    assert isinstance(ch, Channels)
    assert len(ch.offline) == 20 and len(ch.online) == 12 and ch.mixed == (5814,)
    assert 4814 in ch.online and 4814 not in ch.online_robust
    assert ch.label(5411) == "offline" and ch.label(5964) == "online"
    assert ch.label(5814) == "mixed" and ch.label(6011) == "other"


def test_channels_validate_rejects_overlap():
    import pytest

    bad = Channels(offline=(1, 2), online=(2, 3), mixed=(), online_excluded_in_robustness=())
    with pytest.raises(ValueError, match="2"):
        bad.validate()


def test_paths_follow_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("GEOMAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("GEOMAG_RESULTS_DIR", str(tmp_path / "r"))
    p = Paths.from_env()
    assert p.raw == tmp_path / "d" / "raw" and p.processed == tmp_path / "d" / "processed"
    assert p.results == tmp_path / "r"
    p.ensure()
    assert p.interim.is_dir() and p.results.is_dir()
