"""Реестр источников данных: что используется, откуда берётся и можно ли это скачать.

Сами данные в репозитории не хранятся. Публичные источники скачивает
``scripts/00_download_data.py``; закрытые (банковские транзакции) нужно положить вручную.
"""

from __future__ import annotations

from dataclasses import dataclass

USER_AGENT = (
    "geomagnetic-marketing-uplift/0.1 (research; "
    "https://github.com/jamik-ai/geomagnetic-marketing-uplift)"
)

GFZ_KP_URL = "https://kp.gfz-potsdam.de/app/files/Kp_ap_since_1932.txt"
NOAA_RSGA_URL = (
    "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/"
    "reports_solar_geophysical_activity/{year}/{month:02d}/{year}{month:02d}{day:02d}RSGA.txt"
)
PRODUCTION_CALENDAR_URL = "https://xmlcalendar.ru/data/ru/{year}/calendar.xml"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
WIKIMEDIA_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "{project}/all-access/user/{article}/daily/{start}/{end}"
)
SKLIFT_S3 = "https://sklift.s3.eu-west-2.amazonaws.com"
KION_ARCHIVE_URL = "https://raw.githubusercontent.com/irsafilo/KION_DATASET/main/data_original.zip"

M5_URL = (
    "https://huggingface.co/datasets/autogluon/chronos_datasets/resolve/main/m5/"
    "train-00000-of-00001.parquet"
)
M5_SERIES = 30_490  # рядов «товар × магазин» в M5

# Контроль целостности: число строк (с заголовком) в распакованном файле Kion.
KION_INTERACTIONS_LINES = 5_476_252


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    access: str  # "public" или "private"
    where: str  # каталог под data/raw
    url: str
    note: str


SOURCES: tuple[Source, ...] = (
    Source(
        "kp",
        "Индекс Kp (3-часовой, с 1932 г.), GFZ Potsdam",
        "public",
        "kp/",
        "https://kp.gfz-potsdam.de/",
        "Matzka et al. (2021), Space Weather 19, e2020SW002641.",
    ),
    Source(
        "noaa",
        "Архив прогнозов NOAA SWPC (ежедневные отчёты RSGA)",
        "public",
        "noaa_rsga/",
        "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/",
        "1814 отчётов из 1826 за 2018–2022; 12 дат в архиве отсутствуют.",
    ),
    Source(
        "weather",
        "Погода: Open-Meteo Archive API (4 города)",
        "public",
        "weather/",
        "https://open-meteo.com/en/docs/historical-weather-api",
        "Бесплатный API с суточным лимитом запросов; данные CC BY 4.0.",
    ),
    Source(
        "calendar",
        "Производственный календарь РФ (xmlcalendar.ru)",
        "public",
        "calendar/",
        "https://xmlcalendar.ru/",
        "Праздники, переносы выходных и нерабочие дни по указам (2020, 2021); по файлу на год.",
    ),
    Source(
        "wikipedia",
        "Просмотры русской Википедии (Wikimedia REST API)",
        "public",
        "wikipedia/",
        "https://wikimedia.org/api/rest_v1/",
        "Суточные просмотры (user agent): основная статья, 4 плацебо и 12 контрольных.",
    ),
    Source(
        "x5",
        "X5 RetailHero: покупки, клиенты, эксперимент с рассылками",
        "public",
        "x5/",
        "https://ods.ai/competitions/x5-retailhero-uplift-modeling/data",
        "Файлы с зеркала библиотеки scikit-uplift; покупки ≈ 670 МБ.",
    ),
    Source(
        "uplift",
        "Эксперименты «Ленты» и МегаФона (uplift)",
        "public",
        "uplift/",
        "https://www.uplift-modeling.com/en/latest/api/datasets/index.html",
        "Файлы с зеркала библиотеки scikit-uplift; ≈ 145 и 276 МБ.",
    ),
    Source(
        "kion",
        "MTS Kion: 5,48 млн просмотров (13.03.2021–22.08.2021)",
        "public",
        "kion/",
        "https://github.com/irsafilo/KION_DATASET",
        "Брать архив data_original.zip: отдельный interactions.csv.zip в репозитории обрезан.",
    ),
    Source(
        "m5",
        "M5 (Walmart, США): дневные продажи 30 490 рядов, 29.01.2011–19.06.2016",
        "public",
        "m5/",
        "https://huggingface.co/datasets/autogluon/chronos_datasets",
        "Зеркало M5 на Hugging Face (≈ 78 МБ); исходник — Kaggle m5-forecasting-accuracy.",
    ),
    Source(
        "bank",
        "Банковские транзакции 2018–08.2022 (19,26 млн операций, 10 000 клиентов)",
        "private",
        "bank/",
        "—",
        "Закрытые данные: файл transact_18_22.csv нужно положить вручную (см. data/README.md).",
    ),
)

SOURCES_BY_KEY = {s.key: s for s in SOURCES}
