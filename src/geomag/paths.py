"""Расположение данных и результатов.

Данные в репозитории не хранятся: все каталоги под ``data/`` игнорируются Git.
Расположение можно переопределить переменными окружения (удобно для тестов и CI):

``GEOMAG_ROOT``         корень проекта (по умолчанию определяется по расположению пакета);
``GEOMAG_DATA_DIR``     каталог данных (по умолчанию ``<root>/data``);
``GEOMAG_RESULTS_DIR``  куда писать таблицы результатов (по умолчанию ``reports/results``);
``GEOMAG_FIGURES_DIR``  куда писать рисунки (по умолчанию ``reports/figures``);
``GEOMAG_CONFIG``       файл конфигурации (по умолчанию ``configs/study.toml``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path
    data: Path
    raw: Path
    interim: Path
    processed: Path
    results: Path
    figures: Path
    config: Path

    @classmethod
    def from_env(cls) -> Paths:
        env = os.environ
        root = Path(env["GEOMAG_ROOT"]).resolve() if "GEOMAG_ROOT" in env else _package_root()
        data = Path(env.get("GEOMAG_DATA_DIR", root / "data"))
        reports = root / "reports"
        return cls(
            root=root,
            data=data,
            raw=data / "raw",
            interim=data / "interim",
            processed=data / "processed",
            results=Path(env.get("GEOMAG_RESULTS_DIR", reports / "results")),
            figures=Path(env.get("GEOMAG_FIGURES_DIR", reports / "figures")),
            config=Path(env.get("GEOMAG_CONFIG", root / "configs" / "study.toml")),
        )

    def ensure(self) -> None:
        """Создать каталоги для производных данных и результатов."""
        for d in (self.raw, self.interim, self.processed, self.results, self.figures):
            d.mkdir(parents=True, exist_ok=True)


def _package_root() -> Path:
    # src/geomag/paths.py -> корень репозитория на два уровня выше src/
    return Path(__file__).resolve().parents[2]


def get_paths() -> Paths:
    """Пути с учётом переменных окружения на момент вызова."""
    return Paths.from_env()
