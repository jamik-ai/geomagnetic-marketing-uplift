"""Загрузка конфигурации исследования (configs/study.toml)."""

from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

from .paths import get_paths


@lru_cache(maxsize=8)
def _load(path: str) -> dict[str, Any]:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Прочитать конфигурацию; по умолчанию ``configs/study.toml``."""
    return _load(str(path if path is not None else get_paths().config))


def window(cfg: dict[str, Any], name: str) -> tuple[str, str]:
    """Границы окна данных (включительно) как пара строк ГГГГ-ММ-ДД."""
    start, end = cfg["windows"][name]
    return start, end
