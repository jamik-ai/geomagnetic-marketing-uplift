"""MTS Kion: взаимодействия -> суточные показатели просмотров.

Берётся полный файл из архива data_original.zip репозитория KION_DATASET (отдельный
interactions.csv.zip в репозитории обрезан). Результат: data/processed/kion_daily.csv
"""

from __future__ import annotations

from geomag.paths import get_paths
from geomag.prepare import kion_daily


def main() -> None:
    paths = get_paths()
    paths.ensure()
    daily = kion_daily(paths.raw / "kion" / "interactions.csv")
    daily.to_csv(paths.processed / "kion_daily.csv")
    print(
        f"суток: {len(daily)}, просмотров: {int(daily.views.sum()):,}, "
        f"период: {daily.index.min().date()} – {daily.index.max().date()}"
    )


if __name__ == "__main__":
    main()
