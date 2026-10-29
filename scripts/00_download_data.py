"""Загрузка публичных данных в data/raw (данные в репозитории не хранятся).

Примеры:
    python scripts/00_download_data.py --list                  # источники и их статус
    python scripts/00_download_data.py                         # скачать всё публичное
    python scripts/00_download_data.py --only kp noaa weather  # только малые источники
    python scripts/00_download_data.py --dry-run               # что будет сделано
"""

from __future__ import annotations

import argparse

from geomag.download import PUBLIC_KEYS, bank_instructions, download
from geomag.paths import get_paths
from geomag.sources import SOURCES


def print_status() -> None:
    raw = get_paths().raw
    print(f"Каталог данных: {raw}\n")
    for src in SOURCES:
        folder = raw / src.where
        present = folder.exists() and any(folder.iterdir())
        mark = "есть " if present else "нет  "
        print(f"  [{mark}] {src.key:10s} {src.access:8s} {src.title}")
        print(f"           {src.note}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--only", nargs="+", choices=PUBLIC_KEYS, help="скачать только эти источники"
    )
    parser.add_argument("--list", action="store_true", help="показать источники и статус")
    parser.add_argument("--dry-run", action="store_true", help="ничего не скачивать")
    parser.add_argument("--force", action="store_true", help="перекачать уже имеющиеся файлы")
    args = parser.parse_args()

    get_paths().ensure()
    if args.list or args.dry_run:
        print_status()
        print("\n" + bank_instructions())
        return
    reports = download(args.only, args.force)
    for report in reports:
        print(report.line())
        if report.missing:
            more = " …" if len(report.missing) > 5 else ""
            print(f"           нет на сервере: {', '.join(report.missing[:5])}{more}")
        if report.failed:
            print(f"           ошибки: {', '.join(report.failed[:5])}")
    print("\n" + bank_instructions())
    if not all(r.ok for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
