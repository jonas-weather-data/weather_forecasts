#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MOSMIX-L-Meteogramme für alle Stationen aus stations.csv (SVG-Produktion).

Ausgabegröße:
    1046 x 714 Pixel

Darstellung:
1. Temperatur mit Klimamittel sowie separater Tagesübersicht TX / TN / TT
2. Niederschlag: Tagessummen und kumulierter Verlauf
3. Sonnenschein: Tagessummen und kumulierter Verlauf
4. Wind, Böen und Windrichtung

Klimavergleich:
    Je Station und Parameter 1991–2020 oder Stationsmittel 2001–2020

Eingabedateien:
    stationsdaten.csv
    mittelwerte_stationen.csv

Ausgabe:
    models/mosmix/output/meteogramme/mosmix_meteogramm_<stationsname>_<mosmix_code>.svg

Installation:
    pip install requests pandas numpy matplotlib
"""

from __future__ import annotations

import math
import re
import time
import zipfile

import base64
import copy
import io
from matplotlib.text import Annotation
from matplotlib.legend import Legend

from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import requests
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea


# ============================================================
# KONFIGURATION
# ============================================================

MOSMIX_DIRECTORY_URL = (
    "https://opendata.dwd.de/weather/local_forecasts/"
    "mos/MOSMIX_L/all_stations/kml/"
)

MOSMIX_RUN_PATTERN = re.compile(
    r"MOSMIX_L_(\d{10})\.kmz",
    re.IGNORECASE,
)

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[2]
STATION_FILE = REPO_ROOT / "data" / "reference" / "germany" / "stations.csv"
CLIMATE_FILE = REPO_ROOT / "data" / "reference" / "climate" / "mittelwerte_stationen.csv"
OUTPUT_DIR = BASE_DIR.parent / "output" / "meteogramme"

LOCAL_TZ = "Europe/Berlin"
REQUEST_TIMEOUT = 300

FIGURE_SIZE = (10.46, 7.14)
DPI = 100

# Wird zur Laufzeit aus stationsdaten.csv aufgebaut.
STATIONS: dict[str, dict] = {}

WEEKDAYS_DE = [
    "Mo",
    "Di",
    "Mi",
    "Do",
    "Fr",
    "Sa",
    "So",
]


# ============================================================
# MOSMIX-PARAMETER
# ============================================================

PARAMETERS = {
    "TTT",
    "Td",
    "TX",
    "TN",
    "DD",
    "FF",
    "FX1",
    "RR1c",
    "SunD",
}


# ============================================================
# FARBEN
# ============================================================

COLORS = {
    "temperature": "#d64b45",
    "dewpoint": "#2795a5",
    "normal": "#263f5b",
    "tx": "#c43d35",
    "tn": "#267eaa",
    "tt": "#374b60",
    "wind": "#397b70",
    "gust": "#b45d75",
    "direction": "#697887",
    "rain": "#328ac3",
    "rain_sum": "#125d91",
    "rain_normal": "#7f9db5",
    "sun": "#e9ae32",
    "sun_sum": "#d17b00",
    "sun_normal": "#aa985d",
    "grid": "#dce2e8",
    "day_boundary": "#8999aa",
    "day_background": "#f0f3f7",
    "text": "#344054",
    "muted": "#788493",
}


# ============================================================
# XML-NAMESPACES
# ============================================================

NS = {
    "kml": "http://www.opengis.net/kml/2.2",
    "dwd": (
        "https://opendata.dwd.de/weather/lib/"
        "pointforecast_dwd_extension_V1_0.xsd"
    ),
}

KML_NS = "{http://www.opengis.net/kml/2.2}"
DWD_NS = (
    "{https://opendata.dwd.de/weather/lib/"
    "pointforecast_dwd_extension_V1_0.xsd}"
)

PLACEMARK_TAG = KML_NS + "Placemark"
TIMESTEP_TAG = DWD_NS + "TimeStep"
ISSUETIME_TAG = DWD_NS + "IssueTime"


# ============================================================
# HTTP UND LOGGING
# ============================================================

HTTP = requests.Session()
HTTP.headers.update({
    "User-Agent": "MOSMIX-Meteogramm/14.0"
})


def log(message: str) -> None:
    print(message, flush=True)


def get(url: str) -> requests.Response:
    response = HTTP.get(
        url,
        headers={
            "Cache-Control": "no-cache, no-store",
            "Pragma": "no-cache",
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response


# ============================================================
# ZAHLENWERTE PARSEN
# ============================================================

def parse_forecast_values(value_text: str | None) -> list:
    if not value_text:
        return []

    values = []

    for token in value_text.split():
        try:
            value = float(token.replace(",", "."))
        except ValueError:
            values.append(None)
            continue

        if not math.isfinite(value) or value <= -900:
            values.append(None)
            continue

        values.append(value)

    return values


# ============================================================
# MOSMIX-KMZ LADEN
# ============================================================

def find_latest_mosmix_files() -> list[str]:
    """Liefert die verfügbaren MOSMIX-L-Läufe absteigend sortiert."""
    log("Prüfe das DWD-Verzeichnis auf den neuesten MOSMIX-L-Lauf ...")

    response = get(MOSMIX_DIRECTORY_URL)
    run_stamps = sorted(
        set(MOSMIX_RUN_PATTERN.findall(response.text)),
        reverse=True,
    )

    if not run_stamps:
        raise RuntimeError(
            "Im DWD-Verzeichnis wurden keine datierten MOSMIX-L-Dateien gefunden. "
            "Der LATEST-Alias wird bewusst nicht als Ersatz verwendet, "
            "damit kein möglicherweise veralteter Lauf unbemerkt geladen wird."
        )

    return [
        f"MOSMIX_L_{stamp}.kmz"
        for stamp in run_stamps
    ]


def download_mosmix() -> tuple[bytes, str]:
    """Lädt den neuesten vollständig verfügbaren, datierten MOSMIX-L-Lauf."""
    filenames = find_latest_mosmix_files()

    for filename in filenames:
        url = MOSMIX_DIRECTORY_URL + filename
        log(f"Lade DWD-Lauf {filename} ...")

        try:
            content = get(url).content
        except requests.HTTPError as exc:
            status_code = (
                exc.response.status_code
                if exc.response is not None
                else None
            )

            if status_code in (404, 416):
                log(
                    f"  Hinweis: {filename} ist laut Verzeichnis gelistet, "
                    f"aber noch nicht abrufbar (HTTP {status_code}). "
                    "Prüfe den vorherigen Lauf."
                )
                continue

            raise

        # Beim gerade veröffentlichten Lauf kann der Download kurzzeitig
        # noch unvollständig sein. In diesem Fall wird der nächstältere
        # vollständig lesbare Lauf verwendet und eindeutig protokolliert.
        if not zipfile.is_zipfile(BytesIO(content)):
            log(
                f"  Hinweis: {filename} ist noch kein vollständiges KMZ. "
                "Prüfe den vorherigen Lauf."
            )
            continue

        log(
            f"Download abgeschlossen: {len(content) / 1024 / 1024:.1f} MB"
        )
        log(f"Verwendete DWD-Datei: {filename}")

        return content, filename

    raise RuntimeError(
        "Keine vollständige MOSMIX-S-KMZ-Datei im DWD-Verzeichnis verfügbar."
    )


def get_kml_filename(archive: zipfile.ZipFile) -> str:
    kml_files = [
        name
        for name in archive.namelist()
        if name.lower().endswith(".kml")
    ]

    if not kml_files:
        raise RuntimeError(
            "Keine KML-Datei in der MOSMIX-KMZ gefunden."
        )

    return kml_files[0]


# ============================================================
# ZEITSTEMPEL UND ISSUE TIME
# ============================================================

def parse_mosmix_metadata(
    kmz_bytes: bytes,
) -> tuple[pd.Timestamp, pd.DatetimeIndex, str]:
    log("Lese Prognosezeitpunkte ...")

    time_steps = []
    issue_time = None

    with zipfile.ZipFile(BytesIO(kmz_bytes)) as archive:
        kml_filename = get_kml_filename(archive)

        with archive.open(kml_filename) as stream:
            for _, element in ET.iterparse(
                stream,
                events=("end",),
            ):
                if element.tag == TIMESTEP_TAG:
                    if element.text:
                        time_steps.append(
                            pd.to_datetime(
                                element.text.strip(),
                                utc=True,
                            )
                        )

                    element.clear()

                elif element.tag == ISSUETIME_TAG:
                    if element.text:
                        issue_time = pd.to_datetime(
                            element.text.strip(),
                            utc=True,
                        )

                    element.clear()

                elif element.tag == PLACEMARK_TAG:
                    element.clear()

    if not time_steps:
        raise RuntimeError(
            "Keine Prognosezeitpunkte gefunden."
        )

    if issue_time is None:
        raise RuntimeError(
            "Prognoselaufzeit nicht gefunden."
        )

    time_steps = pd.DatetimeIndex(time_steps)

    if not time_steps.is_monotonic_increasing:
        raise RuntimeError(
            "Prognosezeitpunkte sind nicht chronologisch sortiert."
        )

    if time_steps.has_duplicates:
        raise RuntimeError(
            "Doppelte Prognosezeitpunkte gefunden."
        )

    log(
        f"Prognoselauf: "
        f"{issue_time.tz_convert(LOCAL_TZ):%d.%m.%Y %H:%M} Uhr"
    )
    log(f"Prognosezeitpunkte: {len(time_steps)}")
    log(
        f"Prognoseende: "
        f"{time_steps[-1].tz_convert(LOCAL_TZ):%d.%m.%Y %H:%M} Uhr"
    )

    return issue_time, time_steps, kml_filename


# ============================================================
# STATIONS-PLACEMARK PARSEN
# ============================================================

def parse_placemark(
    placemark: ET.Element,
    time_steps: pd.DatetimeIndex,
) -> tuple[str | None, dict | None]:
    name_node = placemark.find("kml:name", NS)

    if name_node is None or not name_node.text:
        return None, None

    mosmix_code = name_node.text.strip()

    if mosmix_code not in STATIONS:
        return mosmix_code, None

    forecasts = {}

    for forecast in placemark.findall(".//dwd:Forecast", NS):
        parameter = forecast.get(DWD_NS + "elementName")

        if parameter not in PARAMETERS:
            continue

        value_node = forecast.find("dwd:value", NS)

        if value_node is None:
            continue

        values = parse_forecast_values(value_node.text)

        if len(values) != len(time_steps):
            log(
                f"  Hinweis: {mosmix_code} / {parameter}: "
                f"Anzahl der Werte passt nicht zu den Zeitstempeln."
            )
            continue

        forecasts[parameter] = values

    return mosmix_code, forecasts


def extract_station_forecasts(
    kmz_bytes: bytes,
    kml_filename: str,
    time_steps: pd.DatetimeIndex,
) -> dict:
    log(f"Suche {len(STATIONS)} Stationen in der MOSMIX-Datei ...")

    results = {}

    with zipfile.ZipFile(BytesIO(kmz_bytes)) as archive:
        with archive.open(kml_filename) as stream:
            for _, element in ET.iterparse(
                stream,
                events=("end",),
            ):
                if element.tag != PLACEMARK_TAG:
                    continue

                mosmix_code, forecasts = parse_placemark(
                    element,
                    time_steps,
                )

                if (
                    mosmix_code in STATIONS
                    and forecasts
                    and "TTT" in forecasts
                ):
                    results[mosmix_code] = forecasts
                    if len(results) % 50 == 0 or len(results) == len(STATIONS):
                        log(
                            f"  {len(results)}/{len(STATIONS)} Stationen ausgelesen."
                        )

                element.clear()

                if len(results) == len(STATIONS):
                    break

    missing = set(STATIONS) - set(results)

    if missing:
        names = [
            f"{STATIONS[code]['name']} ({code})"
            for code in sorted(missing)
        ]
        log(
            f"WARNUNG: {len(missing)} Stationen aus stationsdaten.csv "
            "wurden in der MOSMIX-S-Datei nicht gefunden: "
            + ", ".join(names[:30])
            + (" ..." if len(names) > 30 else "")
        )

    log(
        f"Stations-Placemarks ausgelesen: {len(results)}/{len(STATIONS)}."
    )
    return results


# ============================================================
# STATIONSLISTE LADEN
# ============================================================

def load_station_data() -> dict:
    """Lädt alle MOSMIX-Stationen aus stationsdaten.csv."""
    log("Lade Stationsliste ...")

    if not STATION_FILE.exists():
        raise FileNotFoundError(
            f"Stationsliste nicht gefunden: {STATION_FILE}"
        )

    df = pd.read_csv(
        STATION_FILE,
        sep=",",
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False,
    )

    df.columns = [
        str(column).strip().lower()
        for column in df.columns
    ]

    required = {
        "mosmix_code",
        "mosmix_name",
        "station_id",
        "name",
        "bundesland",
        "latitude",
        "longitude",
        "stationshoehe",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "Fehlende Spalten in stationsdaten.csv: "
            + ", ".join(sorted(missing))
        )

    text_columns = [
        "mosmix_code",
        "mosmix_name",
        "station_id",
        "name",
        "bundesland",
    ]
    for column in text_columns:
        df[column] = df[column].astype(str).str.strip()

    for column in ("latitude", "longitude", "stationshoehe"):
        df[column] = pd.to_numeric(
            df[column].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )

    original_count = len(df)
    # Für ein Meteogramm werden keine Koordinaten und keine DWD-ID
    # benötigt. Deshalb bleiben auch Stationen ohne DWD-Klimazuordnung
    # in der Ausgabe; sie erhalten dann keinen Klimavergleich.
    df = df[
        (df["mosmix_code"] != "")
        & (df["name"] != "")
        & (df["bundesland"] != "")
    ].copy()

    if df.empty:
        raise RuntimeError("Die Stationsliste enthält keine gültigen Stationen.")

    if df["mosmix_code"].duplicated().any():
        duplicates = sorted(
            df.loc[df["mosmix_code"].duplicated(keep=False), "mosmix_code"]
            .astype(str)
            .unique()
        )
        raise ValueError(
            "Doppelte MOSMIX-Codes in stationsdaten.csv: "
            + ", ".join(duplicates[:20])
        )

    result = {}
    for row in df.itertuples(index=False):
        code = str(row.mosmix_code).strip()
        station_id = str(row.station_id).strip()
        station_name = str(row.name).strip()

        safe_name = re.sub(
            r"[^a-z0-9]+",
            "_",
            station_name.casefold().encode("ascii", "ignore").decode("ascii"),
        ).strip("_")
        if not safe_name:
            safe_name = "station"

        safe_code = re.sub(r"[^A-Za-z0-9_-]+", "_", code)

        result[code] = {
            "name": station_name,
            "mosmix_name": str(row.mosmix_name).strip(),
            "station_id": station_id,
            "bundesland": str(row.bundesland).strip(),
            "latitude": float(row.latitude),
            "longitude": float(row.longitude),
            "stationshoehe": (
                float(row.stationshoehe)
                if pd.notna(row.stationshoehe)
                else np.nan
            ),
            "filename": (
                f"mosmix_meteogramm_{safe_name}_{safe_code}.png"
            ),
        }

    excluded = original_count - len(df)
    log(
        f"Stationsliste geladen: {len(result)} Stationen"
        + (f"; {excluded} ungültige Zeilen ignoriert." if excluded else ".")
    )

    return result


# ============================================================
# KLIMAMITTEL LADEN
# ============================================================

CLIMATE_PARAMETERS = (
    "TTT",
    "TX",
    "TN",
    "SunD1",
    "RR1c",
    "FX1",
)


def climate_period(row: pd.Series, parameter: str) -> str | None:
    """Liefert den für Station und Parameter ausgewählten Zeitraum."""
    if row is None or row.empty:
        return None

    value = str(row.get(f"{parameter}_period", "")).strip()
    if value.lower() in ("", "nan", "none", "null"):
        return None

    if value in ("1991-2020", "2001-2020"):
        return value

    return None


def climate_period_label(period: str | None) -> str | None:
    if period == "1991-2020":
        return "Mittel 1991–2020"
    if period == "2001-2020":
        return "Stationsmittel 2001–2020"
    return None


def load_climate_data() -> dict:
    log("Lade stationsbezogene Klimamittel ...")

    if not CLIMATE_FILE.exists():
        raise FileNotFoundError(
            f"Stations-Klimadatei nicht gefunden: {CLIMATE_FILE}. "
            "Bitte den neuen SQL-Export als mittelwerte_stationen.csv speichern."
        )

    df = pd.read_csv(
        CLIMATE_FILE,
        sep=";",
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False,
    )
    df.columns = [str(column).strip() for column in df.columns]

    required = {
        "record_type",
        "station_id",
        *(f"{parameter}_period" for parameter in CLIMATE_PARAMETERS),
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "Fehlende Spalten in mittelwerte_stationen.csv: "
            + ", ".join(sorted(missing))
            + ". Bitte den neuen SQL-Export verwenden."
        )

    df["record_type"] = df["record_type"].str.strip().str.lower()
    df["station_id"] = df["station_id"].str.strip()

    if "mosmix_code" in df.columns:
        df["mosmix_code"] = df["mosmix_code"].str.strip()

    # Klimamittel gehören zur DWD-Messstation.
    # Deshalb ist ausschließlich die DWD-station_id der Verknüpfungsschlüssel.
    station_rows = df[
        (df["record_type"] == "station")
        & (df["station_id"] != "")
    ].copy()

    if station_rows["station_id"].duplicated().any():
        duplicates = sorted(
            station_rows.loc[
                station_rows["station_id"].duplicated(keep=False),
                "station_id",
            ].unique()
        )
        raise RuntimeError(
            "Doppelte DWD-Station-IDs in mittelwerte_stationen.csv: "
            + ", ".join(duplicates[:30])
        )

    climate_by_station_id = {
        row["station_id"]: row
        for _, row in station_rows.iterrows()
    }

    result = {}
    missing_rows = []
    code_mismatches = []
    stations_with_comparison = 0
    parameter_counts = {
        parameter: 0
        for parameter in CLIMATE_PARAMETERS
    }

    for code, station in STATIONS.items():
        station_id = str(station.get("station_id", "")).strip()
        row = climate_by_station_id.get(station_id)

        if row is None:
            result[code] = pd.Series(dtype=str)
            missing_rows.append(
                f"{station['name']} (DWD-ID {station_id or 'fehlt'})"
            )
            continue

        # Ein abweichender MOSMIX-Code in der Klimadatei ist kein
        # Zuordnungsfehler, sofern die DWD-station_id übereinstimmt.
        # Die MOSMIX-Codes können aus einer älteren Stationszuordnung stammen.
        climate_code = (
            str(row.get("mosmix_code", "")).strip()
            if "mosmix_code" in row.index
            else ""
        )

        if climate_code and climate_code != code:
            code_mismatches.append(
                (
                    station["name"],
                    station_id,
                    climate_code,
                    code,
                )
            )

        result[code] = row

        has_comparison = False

        for parameter in CLIMATE_PARAMETERS:
            if climate_period(row, parameter):
                parameter_counts[parameter] += 1
                has_comparison = True

        if has_comparison:
            stations_with_comparison += 1

    if missing_rows:
        log(
            f"WARNUNG: Für {len(missing_rows)} Stationen fehlt eine "
            "Klimazeile mit passender DWD-station_id. "
            "Diese Diagramme werden ohne Klimavergleich erzeugt."
        )
        for name in missing_rows[:30]:
            log(f"  - {name}")

        if len(missing_rows) > 30:
            log(f"  ... und {len(missing_rows) - 30} weitere Stationen.")

    if code_mismatches:
        log(
            f"Hinweis: Bei {len(code_mismatches)} Klimazeilen weicht "
            "der gespeicherte MOSMIX-Code von der aktuellen Stationsliste ab. "
            "Die Zuordnung erfolgt korrekt über die DWD-station_id."
        )
        for name, station_id, old_code, new_code in code_mismatches[:30]:
            log(
                f"  - {name} ({station_id}): "
                f"Klimadatei={old_code}, Stationsliste={new_code}"
            )

        if len(code_mismatches) > 30:
            log(
                f"  ... und {len(code_mismatches) - 30} weitere Abweichungen."
            )

    log(
        f"Stations-Klimavergleiche vorhanden: "
        f"{stations_with_comparison}/{len(STATIONS)} Stationen."
    )
    log(
        "Zeiträume je Parameter: "
        + ", ".join(
            f"{parameter} {count}/{len(STATIONS)}"
            for parameter, count in parameter_counts.items()
        )
    )

    return result


def climate_value(
    row: pd.Series,
    parameter: str,
    date,
) -> float:
    # Ohne explizit ausgewiesenen Referenzzeitraum dürfen auch
    # eventuell vorhandene Zahlenwerte nicht als Klimavergleich erscheinen.
    if not climate_period(row, parameter):
        return np.nan

    column = f"{parameter}_{date.strftime('%d%m')}"
    if column not in row.index:
        return np.nan

    value = str(row[column]).strip()
    if not value:
        return np.nan

    try:
        return float(value.replace(",", "."))
    except ValueError:
        return np.nan


# ============================================================
# DATAFRAME UND EINHEITEN
# ============================================================

def build_dataframe(
    forecasts: dict,
    time_steps: pd.DatetimeIndex,
) -> pd.DataFrame:
    data = {}

    for parameter, values in forecasts.items():
        data[parameter] = np.array(
            [
                np.nan if value is None else value
                for value in values
            ],
            dtype=float,
        )

    df = pd.DataFrame(
        data,
        index=time_steps,
    )
    df.index.name = "time_utc"
    df = df.sort_index()

    # Temperatur und Taupunkt: Kelvin -> °C
    for parameter in ("TTT", "Td", "TX", "TN"):
        if parameter in df:
            df[parameter] = df[parameter] - 273.15

    # Wind und Böen: m/s -> km/h
    for parameter in ("FF", "FX1"):
        if parameter in df:
            df[parameter] = df[parameter] * 3.6

    return df


# ============================================================
# KLIMAMITTEL-TEMPERATURLINIE
# ============================================================

def build_climate_temperature_curve(
    index: pd.DatetimeIndex,
    climate_row: pd.Series,
) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray]:
    days = pd.date_range(
        start=index.min().normalize(),
        end=index.max().normalize(),
        freq="D",
    )
    anchors = days + pd.Timedelta(hours=12)

    values = np.array([
        climate_value(climate_row, "TTT", day.date())
        for day in days
    ], dtype=float)

    # Nur zwischen zwei unmittelbar aufeinanderfolgenden Tagen mit
    # gültigem Klimawert interpolieren. Fehlende Tage erzeugen echte
    # Linienunterbrechungen statt künstlicher Verbindungen über Lücken.
    curve = np.full(len(index), np.nan, dtype=float)
    time_ns = index.asi8
    anchor_ns = anchors.asi8

    if len(anchors) == 1:
        if np.isfinite(values[0]):
            curve[:] = values[0]
        return curve, anchors, values

    for position in range(len(anchors) - 1):
        if not (
            np.isfinite(values[position])
            and np.isfinite(values[position + 1])
        ):
            continue

        mask = (
            (time_ns >= anchor_ns[position])
            & (time_ns <= anchor_ns[position + 1])
        )
        if mask.any():
            curve[mask] = np.interp(
                time_ns[mask].astype(float),
                anchor_ns[position:position + 2].astype(float),
                values[position:position + 2],
            )

    # Den ersten und letzten halben Tag nur mit dem jeweils
    # vorhandenen Tagesmittel fortführen, nicht über fehlende Tage hinweg.
    if np.isfinite(values[0]):
        curve[time_ns < anchor_ns[0]] = values[0]
    if np.isfinite(values[-1]):
        curve[time_ns > anchor_ns[-1]] = values[-1]

    # Einzelne gültige Tageswerte bleiben als Marker sichtbar,
    # auch wenn kein benachbarter Tag für eine Verbindung existiert.
    for position, anchor in enumerate(anchor_ns):
        if not np.isfinite(values[position]):
            continue
        exact = time_ns == anchor
        curve[exact] = values[position]

    return curve, anchors, values


# ============================================================
# TAGESWERTE TX / TN / TT
# ============================================================

def build_daily_temperature(
    df: pd.DataFrame,
    climate_row: pd.Series,
) -> pd.DataFrame:
    columns = [
        "day_start",
        "center",
        "tx",
        "tn",
        "tt",
        "tx_time",
        "tn_time",
        "tx_normal",
        "tn_normal",
        "tt_normal",
        "tx_normal_period",
        "tn_normal_period",
        "tt_normal_period",
    ]

    if df.empty or "TTT" not in df:
        return pd.DataFrame(columns=columns)

    days = pd.date_range(
        start=df.index.min().floor("D"),
        end=df.index.max().floor("D"),
        freq="D",
    )

    records = []

    for day_start in days:
        day_end = day_start + pd.Timedelta(days=1)

        # Wie im MOSMIX-Hauptskript: alle verfügbaren,
        # nicht fehlenden TTT-Werte des UTC-Kalendertages.
        ttt_selected = df.loc[
            (df.index >= day_start)
            & (df.index < day_end),
            "TTT",
        ].dropna()

        if ttt_selected.empty:
            continue

        # TX und TN werden unabhängig berechnet. Der MOSMIX-12h-
        # Extremwert wird exakt um 18 UTC mit den TTT-Werten des
        # gesamten UTC-Tages kombiniert.
        extreme_time = day_start + pd.Timedelta(hours=18)

        tx = np.nan
        tn = np.nan
        tx_time = pd.NaT
        tn_time = pd.NaT

        if "TX" in df.columns and extreme_time in df.index:
            tx_18 = df.at[extreme_time, "TX"]

            if pd.notna(tx_18) and np.isfinite(float(tx_18)):
                tx_18 = float(tx_18)
                ttt_max = float(ttt_selected.max())
                tx = max(tx_18, ttt_max)
                tx_time = (
                    extreme_time
                    if tx_18 > ttt_max
                    else ttt_selected.idxmax()
                )

        if "TN" in df.columns and extreme_time in df.index:
            tn_18 = df.at[extreme_time, "TN"]

            if pd.notna(tn_18) and np.isfinite(float(tn_18)):
                tn_18 = float(tn_18)
                ttt_min = float(ttt_selected.min())
                tn = min(tn_18, ttt_min)
                tn_time = (
                    extreme_time
                    if tn_18 < ttt_min
                    else ttt_selected.idxmin()
                )

        # Tagesmittel aus allen verfügbaren stündlichen TTT-Werten des UTC-Tages.
        tt = float(ttt_selected.mean())

        # Stationsklimatologie je Parameter. TX und TN stehen in Kelvin;
        # TTT ist bereits in °C und wird unverändert übernommen.
        tx_normal_raw = climate_value(
            climate_row, "TX", day_start.date()
        )
        tn_normal_raw = climate_value(
            climate_row, "TN", day_start.date()
        )
        tt_normal = climate_value(
            climate_row, "TTT", day_start.date()
        )

        tx_normal = (
            tx_normal_raw - 273.15
            if np.isfinite(tx_normal_raw)
            else np.nan
        )
        tn_normal = (
            tn_normal_raw - 273.15
            if np.isfinite(tn_normal_raw)
            else np.nan
        )

        has_forecast_value = any(
            np.isfinite(value) for value in (tx, tn, tt)
        )
        has_climate_value = any(
            np.isfinite(value)
            for value in (tx_normal, tn_normal, tt_normal)
        )
        if not (has_forecast_value or has_climate_value):
            continue

        records.append({
            "day_start": day_start,
            "center": day_start + pd.Timedelta(hours=12),
            "tx": tx,
            "tn": tn,
            "tt": tt,
            "tx_time": tx_time,
            "tn_time": tn_time,
            "tx_normal": tx_normal,
            "tn_normal": tn_normal,
            "tt_normal": tt_normal,
            "tx_normal_period": climate_period(climate_row, "TX") or "",
            "tn_normal_period": climate_period(climate_row, "TN") or "",
            "tt_normal_period": climate_period(climate_row, "TTT") or "",
        })

    return pd.DataFrame(records, columns=columns)


# ============================================================
# TAGESBILANZEN NIEDERSCHLAG UND SONNENSCHEIN
# ============================================================

def build_daily_totals(
    df: pd.DataFrame,
    climate_row: pd.Series,
    parameter: str,
) -> pd.DataFrame:
    columns = [
        "day_start",
        "day_end",
        "center",
        "forecast",
        "normal",
        "normal_period",
    ]

    if parameter not in df:
        return pd.DataFrame(columns=columns)

    days = pd.date_range(
        start=df.index.min().floor("D"),
        end=df.index.max().floor("D"),
        freq="D",
    )

    series = df[parameter]
    records = []

    for day_start in days:
        # Stundenintervalle beziehen sich auf die jeweils
        # vorhergehende Stunde: 01 UTC bis einschließlich 24 UTC.
        expected_times = pd.date_range(
            start=day_start + pd.Timedelta(hours=1),
            periods=24,
            freq="h",
        )

        values = series.reindex(expected_times)

        if len(values) != 24 or values.isna().any():
            continue

        total = float(values.sum())

        normal = climate_value(
            climate_row,
            parameter,
            day_start.date(),
        )

        records.append({
            "day_start": day_start,
            "day_end": day_start + pd.Timedelta(days=1),
            "center": day_start + pd.Timedelta(hours=12),
            "forecast": total,
            "normal": normal,
            "normal_period": climate_period(climate_row, parameter) or "",
        })

    return pd.DataFrame(records, columns=columns)


def build_daily_sunshine(
    df: pd.DataFrame,
    climate_row: pd.Series,
) -> pd.DataFrame:
    """Liefert Tageswerte aus SunD (Sekunden des Vortages, ausgegeben um 06 UTC)."""
    columns = [
        "day_start",
        "day_end",
        "center",
        "forecast",
        "normal",
        "normal_period",
    ]

    if "SunD" not in df:
        return pd.DataFrame(columns=columns)

    days = pd.date_range(
        start=df.index.min().floor("D"),
        end=df.index.max().floor("D"),
        freq="D",
    )

    series = df["SunD"]
    records = []

    for day_start in days:
        # SunD ist die gesamte Sonnenscheindauer des Vortages.
        # Der Tageswert für D wird deshalb am Folgetag um 06 UTC ausgegeben.
        valid_time = day_start + pd.Timedelta(days=1, hours=6)

        if valid_time not in series.index:
            continue

        value = series.at[valid_time]
        if pd.isna(value) or not np.isfinite(float(value)):
            continue

        # MOSMIX SunD liefert Sekunden; die Klimamittel stammen weiterhin
        # aus den täglichen SunD1-Summen und liegen bereits in Stunden vor.
        total = max(0.0, float(value)) / 3600.0
        normal = climate_value(
            climate_row,
            "SunD1",
            day_start.date(),
        )

        records.append({
            "day_start": day_start,
            "day_end": day_start + pd.Timedelta(days=1),
            "center": day_start + pd.Timedelta(hours=12),
            "forecast": total,
            "normal": normal,
            "normal_period": climate_period(climate_row, "SunD1") or "",
        })

    return pd.DataFrame(records, columns=columns)


# ============================================================
# BASISSTYLING
# ============================================================

def style_axis(
    ax,
    ylabel: str,
    title: str,
) -> None:
    ax.set_ylabel(
        ylabel,
        fontsize=8.2,
        color=COLORS["text"],
        labelpad=5,
    )

    ax.set_title(
        title,
        loc="left",
        fontsize=9.5,
        fontweight="bold",
        color=COLORS["text"],
        pad=4,
    )

    ax.grid(
        axis="y",
        color=COLORS["grid"],
        linewidth=0.65,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c8d0d9")
    ax.spines["bottom"].set_color("#c8d0d9")

    ax.tick_params(
        axis="both",
        labelsize=8.0,
        colors=COLORS["text"],
        length=2.5,
        pad=3,
    )

    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_axisbelow(True)

    # Die Datumsbeschriftung befindet sich in einer eigenen Kopfzeile.
    ax.tick_params(
        axis="x",
        labelbottom=False,
        labeltop=False,
    )


def compact_legend(
    ax,
    handles,
    location="upper right",
    columns=3,
) -> None:
    ax.legend(
        handles=handles,
        loc=location,
        ncol=columns,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.9,
        fontsize=7.1,
        handlelength=1.7,
        handletextpad=0.5,
        columnspacing=1.0,
        labelspacing=0.3,
        borderaxespad=0.35,
    )



def add_inline_summary(
    ax,
    primary_text: str,
    secondary_text: str | None = None,
    primary_color: str = COLORS["text"],
    secondary_color: str = COLORS["muted"],
    primary_size: float = 8.2,
    secondary_size: float = 6.9,
    y: float = 0.985,
) -> None:
    """Kompakte Kennzahl mit deutlich zurückhaltender Vergleichsangabe."""
    children = [
        TextArea(
            primary_text,
            textprops={
                "fontsize": primary_size,
                "fontweight": "bold",
                "color": primary_color,
            },
        )
    ]

    if secondary_text:
        children.append(
            TextArea(
                secondary_text,
                textprops={
                    "fontsize": secondary_size,
                    "fontweight": "semibold",
                    "color": secondary_color,
                },
            )
        )

    packed = HPacker(
        children=children,
        align="baseline",
        pad=0,
        sep=3,
    )

    summary = AnchoredOffsetbox(
        loc="upper right",
        child=packed,
        pad=0.25,
        borderpad=0.35,
        frameon=True,
        bbox_to_anchor=(0.995, y),
        bbox_transform=ax.transAxes,
    )
    summary.patch.set_facecolor("white")
    summary.patch.set_edgecolor("#e5eaf0")
    summary.patch.set_linewidth(0.5)
    summary.patch.set_alpha(0.94)
    ax.add_artist(summary)


def calculate_temperature_means(
    forecast_values: np.ndarray,
    normal_values: np.ndarray,
) -> tuple[float, float]:
    """Einfache Mittelwerte aller verfügbaren stündlichen Temperaturwerte."""
    forecast = np.asarray(forecast_values, dtype=float)
    normal = np.asarray(normal_values, dtype=float)

    forecast_valid = forecast[np.isfinite(forecast)]
    normal_valid = normal[np.isfinite(normal)]

    forecast_mean = (
        float(forecast_valid.mean())
        if len(forecast_valid)
        else np.nan
    )
    normal_mean = (
        float(normal_valid.mean())
        if len(normal_valid)
        else np.nan
    )

    return forecast_mean, normal_mean


# ============================================================
# TAGESGRENZEN UND TAGESHINTERGRÜNDE
# ============================================================

def add_day_guides(
    axes: list,
    start_local: pd.Timestamp,
    end_local: pd.Timestamp,
) -> None:
    first_day = start_local.normalize()
    last_day = end_local.normalize() + pd.DateOffset(days=1)

    days = pd.date_range(
        start=first_day,
        end=last_day,
        freq="D",
    )

    for ax in axes:
        for i in range(len(days) - 1):
            day_start = days[i]
            day_end = days[i + 1]

            if i % 2 == 0:
                ax.axvspan(
                    day_start,
                    day_end,
                    facecolor=COLORS["day_background"],
                    alpha=0.52,
                    linewidth=0,
                    zorder=0,
                )

        for boundary in days[1:-1]:
            if boundary <= start_local or boundary >= end_local:
                continue

            ax.axvline(
                boundary,
                color=COLORS["day_boundary"],
                linewidth=1.0,
                alpha=0.88,
                zorder=1.5,
            )


# ============================================================
# DATUMSZEILE ÜBER DEN DIAGRAMMEN
# ============================================================

def add_date_header(
    fig,
    reference_ax,
    axis_start: pd.Timestamp,
    axis_end: pd.Timestamp,
) -> None:
    date_ax = fig.add_axes(
        [0.064, 0.895, 0.873, 0.035],
        sharex=reference_ax,
    )

    date_ax.set_xlim(axis_start, axis_end)
    date_ax.set_ylim(0, 1)
    date_ax.set_axis_off()

    days = pd.date_range(
        start=axis_start,
        end=axis_end - pd.DateOffset(days=1),
        freq="D",
    )

    for day in days:
        next_day = day + pd.DateOffset(days=1)
        center = day + (next_day - day) / 2

        label = f"{WEEKDAYS_DE[day.dayofweek]}  {day:%d.%m.}"

        date_ax.text(
            center,
            0.53,
            label,
            transform=date_ax.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=COLORS["text"],
            clip_on=False,
        )

    boundaries = pd.date_range(
        start=axis_start + pd.DateOffset(days=1),
        end=axis_end,
        freq="D",
    )

    for boundary in boundaries:
        date_ax.axvline(
            boundary,
            color=COLORS["day_boundary"],
            linewidth=1.0,
            alpha=0.85,
        )


# ============================================================
# TEMPERATUR UND SEPARATE TX-/TN-/TT-TAGESÜBERSICHT
# ============================================================

def format_temperature(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


def add_temperature_cell(
    ax,
    center: pd.Timestamp,
    y_position: float,
    forecast_text: str | None,
    forecast_color: str,
) -> None:
    # In der TX-/TN-/TT-Tagesübersicht stehen ausschließlich die
    # prognostizierten Tageswerte. Klimazahlen gehören nicht in diesen Bereich.
    if not forecast_text:
        return

    children = [
        TextArea(
            forecast_text,
            textprops={
                "fontsize": 6.8,
                "fontweight": "bold",
                "color": forecast_color,
            },
        )
    ]

    packed = HPacker(
        children=children,
        align="baseline",
        pad=0,
        sep=2,
    )

    anchor = AnchoredOffsetbox(
        loc="center",
        child=packed,
        pad=0,
        borderpad=0,
        frameon=False,
        bbox_to_anchor=(
            mdates.date2num(center.to_pydatetime()),
            y_position,
        ),
        bbox_transform=ax.transData,
    )
    ax.add_artist(anchor)


def plot_temperature(
    ax,
    values_ax,
    df: pd.DataFrame,
    climate_row: pd.Series,
    daily: pd.DataFrame,
) -> None:
    if "TTT" not in df:
        return

    x = df.index.tz_convert(LOCAL_TZ)
    temperature = df["TTT"].to_numpy(dtype=float)

    normal, normal_anchors, normal_values = (
        build_climate_temperature_curve(df.index, climate_row)
    )
    has_normal = np.isfinite(normal_values).any()
    normal_label = climate_period_label(
        climate_period(climate_row, "TTT")
    )

    dewpoint_values = None
    if "Td" in df:
        dewpoint_values = df["Td"].to_numpy(dtype=float)

    values_for_limits = [temperature[np.isfinite(temperature)]]
    if has_normal:
        values_for_limits.append(normal_values[np.isfinite(normal_values)])
    if dewpoint_values is not None:
        values_for_limits.append(
            dewpoint_values[np.isfinite(dewpoint_values)]
        )
    if not daily.empty:
        for column in ("tx", "tn"):
            daily_values = daily[column].to_numpy(dtype=float)
            values_for_limits.append(daily_values[np.isfinite(daily_values)])

    values_for_limits = [values for values in values_for_limits if len(values)]
    if values_for_limits:
        data_min = min(float(values.min()) for values in values_for_limits)
        data_max = max(float(values.max()) for values in values_for_limits)
    else:
        data_min, data_max = -5.0, 5.0

    data_span = max(4.0, data_max - data_min)
    ax.set_ylim(
        data_min - max(1.5, data_span * 0.10),
        data_max + max(2.0, data_span * 0.13),
    )

    ax.plot(
        x,
        temperature,
        color=COLORS["temperature"],
        linewidth=1.9,
        label="Temperatur",
        zorder=4,
    )

    if has_normal:
        ax.plot(
            x,
            normal,
            color=COLORS["normal"],
            linewidth=1.8,
            linestyle=(0, (5, 2)),
            label=normal_label,
            zorder=3,
        )

        valid_normal = np.isfinite(normal_values)
        ax.scatter(
            normal_anchors[valid_normal].tz_convert(LOCAL_TZ),
            normal_values[valid_normal],
            s=13,
            facecolor="white",
            edgecolor=COLORS["normal"],
            linewidth=0.85,
            zorder=5,
        )

    if (
        dewpoint_values is not None
        and np.isfinite(dewpoint_values).any()
    ):
        ax.plot(
            x,
            dewpoint_values,
            color=COLORS["dewpoint"],
            linewidth=1.25,
            linestyle=(0, (1.2, 1.8)),
            label="Taupunkt",
            zorder=2,
        )

    ax.axhline(
        0,
        color="#89939e",
        linewidth=0.7,
        alpha=0.7,
        zorder=1,
    )

    style_axis(ax, "°C", "Temperatur")

    handles = [
        Line2D(
            [0], [0],
            color=COLORS["temperature"],
            linewidth=1.9,
            label="Temperatur",
        )
    ]
    if has_normal:
        handles.append(
            Line2D(
                [0], [0],
                color=COLORS["normal"],
                linewidth=1.8,
                linestyle=(0, (5, 2)),
                label=normal_label,
            )
        )

    if (
        dewpoint_values is not None
        and np.isfinite(dewpoint_values).any()
    ):
        handles.append(
            Line2D(
                [0], [0],
                color=COLORS["dewpoint"],
                linewidth=1.25,
                linestyle=(0, (1.2, 1.8)),
                label="Taupunkt",
            )
        )

    compact_legend(
        ax,
        handles,
        location="upper left",
        columns=len(handles),
    )

    # Einfache Mittelwerte aller verfügbaren stündlichen Temperaturwerte.
    if has_normal and normal_label:
        forecast_mean, normal_mean = calculate_temperature_means(
            temperature,
            normal,
        )

        if np.isfinite(forecast_mean) and np.isfinite(normal_mean):
            anomaly = forecast_mean - normal_mean
            anomaly_label = f"{anomaly:+.1f}".replace(".", ",")
            add_inline_summary(
                ax,
                f"Ø Lauf {format_temperature(forecast_mean)} °C",
                f"({anomaly_label} °C ggü. {normal_label})",
                primary_color=COLORS["temperature"],
                secondary_color="#46566b",
                primary_size=8.3,
                secondary_size=8.0,
                y=0.985,
            )

    # Separate Tagesübersicht TX / TN / TT.
    values_ax.set_ylim(0, 1)
    values_ax.set_yticks([])
    values_ax.tick_params(
        axis="x",
        labelbottom=False,
        labeltop=False,
        length=0,
    )

    for side in ("top", "right", "left", "bottom"):
        values_ax.spines[side].set_visible(False)

    values_ax.axhline(0.665, color="#e4e9ef", linewidth=0.65, zorder=1)
    values_ax.axhline(0.335, color="#e4e9ef", linewidth=0.65, zorder=1)

    if daily.empty:
        values_ax.text(
            0.5,
            0.5,
            "Keine TX-/TN-/TT-Tageswerte verfügbar",
            transform=values_ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.5,
            color=COLORS["muted"],
        )
        return

    for row in daily.itertuples(index=False):
        center = row.center.tz_convert(LOCAL_TZ)

        add_temperature_cell(
            values_ax,
            center,
            0.83,
            f"TX {format_temperature(row.tx)}°" if np.isfinite(row.tx) else None,
            COLORS["tx"],
        )
        add_temperature_cell(
            values_ax,
            center,
            0.50,
            f"TN {format_temperature(row.tn)}°" if np.isfinite(row.tn) else None,
            COLORS["tn"],
        )
        add_temperature_cell(
            values_ax,
            center,
            0.17,
            f"TT {format_temperature(row.tt)}°" if np.isfinite(row.tt) else None,
            COLORS["tt"],
        )


# ============================================================
# TAGESBILANZEN UND KUMULIERTE SUMMEN
# ============================================================

def plot_daily_totals(
    ax,
    daily: pd.DataFrame,
    title: str,
    ylabel: str,
    cumulative_unit: str,
    bar_color: str,
    cumulative_color: str,
    normal_color: str,
) -> None:
    style_axis(ax, ylabel, title)

    if daily.empty:
        ax.text(
            0.5,
            0.5,
            "Keine vollständigen Tageswerte verfügbar",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=8.0,
            color=COLORS["muted"],
        )
        return

    centers = pd.DatetimeIndex(daily["center"]).tz_convert(LOCAL_TZ)
    positions = mdates.date2num(centers.to_pydatetime())

    forecast_values = daily["forecast"].to_numpy(dtype=float)
    normal_values = daily["normal"].to_numpy(dtype=float)

    period_values = daily["normal_period"].astype(str).str.strip()
    normal_period = next(
        (value for value in period_values if value in ("1991-2020", "2001-2020")),
        None,
    )
    normal_label = climate_period_label(normal_period)
    normal_available = (
        np.isfinite(normal_values)
        if normal_label
        else np.zeros(len(normal_values), dtype=bool)
    )
    has_normal = bool(normal_available.any())

    forecast_positions = positions - 0.13
    ax.bar(
        forecast_positions,
        forecast_values,
        width=0.24,
        color=bar_color,
        alpha=0.90,
        edgecolor="none",
        zorder=3,
    )

    for x_value, value in zip(forecast_positions, forecast_values):
        if value <= 0.05:
            continue

        ax.annotate(
            f"{value:.1f}".replace(".", ","),
            (x_value, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color=bar_color,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.9,
                "pad": 0.8,
            },
            annotation_clip=False,
            zorder=8,
        )

    daily_maximum = max(0.5, float(np.nanmax(forecast_values)))
    if has_normal:
        daily_maximum = max(
            daily_maximum,
            float(np.nanmax(normal_values[normal_available])),
        )

    ax.set_ylim(
        -0.035 * daily_maximum,
        daily_maximum * 1.65,
    )

    # Kumulierte Prognose bleibt vollständig und unverändert erhalten.
    ax2 = ax.twinx()
    ax2.patch.set_visible(False)

    days_start = pd.DatetimeIndex(daily["day_start"])
    days_end = pd.DatetimeIndex(daily["day_end"])
    cumulative_x = pd.DatetimeIndex(
        [days_start[0]] + list(days_end)
    ).tz_convert(LOCAL_TZ)

    forecast_cumulative = np.concatenate([
        [0.0],
        np.cumsum(forecast_values),
    ])

    ax2.plot(
        cumulative_x,
        forecast_cumulative,
        color=cumulative_color,
        linewidth=2.1,
        marker="o",
        markersize=3.0,
        markeredgewidth=0,
        zorder=6,
    )

    cumulative_maximum = float(forecast_cumulative.max())

    # Klimakurve nur an Tagen mit einem gültigen Vergleichswert.
    # Fehlende Tage erzeugen eine sichtbare Unterbrechung statt einer
    # scheinbar vollständigen kumulierten Klimakurve.
    normal_total = np.nan
    comparison_forecast_total = np.nan

    if has_normal:
        normal_cumulative = np.full(len(normal_values) + 1, np.nan, dtype=float)
        running_normal = 0.0
        if normal_available[0]:
            normal_cumulative[0] = 0.0

        for day_index, value in enumerate(normal_values):
            if normal_available[day_index]:
                running_normal += float(value)
                normal_cumulative[day_index + 1] = running_normal
            else:
                normal_cumulative[day_index + 1] = np.nan

        ax2.plot(
            cumulative_x,
            normal_cumulative,
            color=normal_color,
            linewidth=1.9,
            linestyle=(0, (4, 2)),
            marker="o",
            markersize=2.7,
            markeredgewidth=0,
            zorder=5,
        )

        finite_cumulative = normal_cumulative[np.isfinite(normal_cumulative)]
        if len(finite_cumulative):
            cumulative_maximum = max(
                cumulative_maximum,
                float(finite_cumulative.max()),
            )

        normal_total = float(normal_values[normal_available].sum())
        comparison_forecast_total = float(forecast_values[normal_available].sum())

    ax2.set_ylim(0, max(1.0, cumulative_maximum * 1.18))
    ax2.set_ylabel(
        f"Kumuliert ({cumulative_unit})",
        fontsize=8.2,
        color=cumulative_color,
        labelpad=5,
    )
    ax2.tick_params(
        axis="y",
        labelsize=7.6,
        colors=cumulative_color,
        length=2.5,
        pad=3,
    )
    ax2.yaxis.set_major_locator(MaxNLocator(4))
    ax2.spines["top"].set_visible(False)

    handles = [
        Patch(facecolor=bar_color, label="Tagesprognose"),
        Line2D(
            [0], [0],
            color=cumulative_color,
            linewidth=2.1,
            marker="o",
            markersize=3.0,
            label="Prognose kumuliert",
        ),
    ]

    if has_normal and normal_label:
        normal_legend_label = f"{normal_label} kumuliert"
        handles.append(
            Line2D(
                [0], [0],
                color=normal_color,
                linewidth=1.9,
                linestyle=(0, (4, 2)),
                marker="o",
                markersize=2.7,
                label=normal_legend_label,
            )
        )

    compact_legend(
        ax,
        handles,
        location="upper left",
        columns=len(handles),
    )

    percentage_text = None
    if (
        has_normal
        and np.isfinite(normal_total)
        and normal_total > 0
        and np.isfinite(comparison_forecast_total)
    ):
        percentage = comparison_forecast_total / normal_total * 100.0
        percentage_text = f"({percentage:.0f} %)".replace(".", ",")

    add_inline_summary(
        ax2,
        f"Σ {forecast_values.sum():.1f} {cumulative_unit}".replace(".", ","),
        percentage_text,
        primary_color=cumulative_color,
        secondary_color="#46566b",
        primary_size=8.0,
        secondary_size=7.9,
        y=0.985,
    )


# ============================================================
# NIEDERSCHLAG
# ============================================================

def plot_precipitation(ax, daily: pd.DataFrame) -> None:
    plot_daily_totals(
        ax,
        daily,
        title="Niederschlag",
        ylabel="mm/Tag",
        cumulative_unit="mm",
        bar_color=COLORS["rain"],
        cumulative_color=COLORS["rain_sum"],
        normal_color=COLORS["rain_normal"],
    )


# ============================================================
# SONNENSCHEIN
# ============================================================

def plot_sunshine(ax, daily: pd.DataFrame) -> None:
    plot_daily_totals(
        ax,
        daily,
        title="Sonnenschein",
        ylabel="h/Tag",
        cumulative_unit="h",
        bar_color=COLORS["sun"],
        cumulative_color=COLORS["sun_sum"],
        normal_color=COLORS["sun_normal"],
    )


# ============================================================
# WIND UND WINDRICHTUNG
# ============================================================

def plot_wind(
    ax,
    df: pd.DataFrame,
    climate_row: pd.Series,
) -> None:
    x = df.index.tz_convert(LOCAL_TZ)

    plotted = False
    values_for_limit = []

    if "FF" in df:
        wind = df["FF"]

        if wind.notna().any():
            ax.plot(
                x,
                wind,
                color=COLORS["wind"],
                linewidth=1.75,
                label="Mittelwind",
                zorder=3,
            )
            values_for_limit.extend(wind.dropna().to_list())
            plotted = True

    if "FX1" in df:
        gust = df["FX1"]

        if gust.notna().any():
            ax.plot(
                x,
                gust,
                color=COLORS["gust"],
                linewidth=1.55,
                linestyle="--",
                label="Windböen",
                zorder=4,
            )
            values_for_limit.extend(gust.dropna().to_list())
            plotted = True

    # Stationsmittel der täglichen Spitzenböe (DWD fx in m/s -> km/h).
    gust_normal_values = np.array([], dtype=float)
    gust_normal_anchors = pd.DatetimeIndex([])
    gust_normal_label = None
    gust_period = climate_period(climate_row, "FX1")

    if gust_period:
        local_days = pd.date_range(
            start=x.min().normalize(),
            end=x.max().normalize(),
            freq="D",
        )
        gust_normal_anchors = local_days + pd.Timedelta(hours=12)
        gust_normal_values = np.array([
            climate_value(climate_row, "FX1", day.date()) * 3.6
            if np.isfinite(climate_value(climate_row, "FX1", day.date()))
            else np.nan
            for day in local_days
        ], dtype=float)

        if np.isfinite(gust_normal_values).any():
            gust_normal_label = climate_period_label(gust_period)
            values_for_limit.extend(
                gust_normal_values[np.isfinite(gust_normal_values)].tolist()
            )

    maximum = max(
        15.0,
        float(np.nanmax(values_for_limit)) if values_for_limit else 15.0,
    )

    # Mehr Freiraum oberhalb der Kurven: dort liegen die Richtungspfeile.
    # Die Legende bleibt ganz oben, ohne die Pfeilreihe zu überdecken.
    ax.set_ylim(0, maximum * 1.65)

    # Windrichtung als Pfeile in einem eigenen oberen Band.
    if "DD" in df:
        direction = df["DD"].dropna()
        selected = direction.iloc[::12]

        if not selected.empty:
            degrees = (selected.to_numpy() + 180.0) % 360.0
            angle = np.deg2rad(degrees)
            u = np.sin(angle)
            v = np.cos(angle)

            x_numeric = mdates.date2num(
                selected.index.tz_convert(LOCAL_TZ).to_pydatetime()
            )
            y_position = np.full(len(selected), maximum * 1.35)

            ax.quiver(
                x_numeric,
                y_position,
                u,
                v,
                angles="uv",
                scale_units="width",
                scale=58,
                width=0.0020,
                headwidth=3.8,
                headlength=4.5,
                color=COLORS["direction"],
                alpha=0.9,
                zorder=5,
            )

    # Klimamittel der täglichen Spitzenböe. NaN-Werte bleiben als
    # echte Lücken erhalten und werden nicht überbrückt.
    if gust_normal_label and np.isfinite(gust_normal_values).any():
        ax.plot(
            gust_normal_anchors,
            gust_normal_values,
            color=COLORS["normal"],
            linewidth=1.55,
            linestyle=(0, (4, 2)),
            marker="o",
            markersize=3.0,
            markeredgewidth=0,
            label=f"{gust_normal_label} Spitzenböe",
            zorder=3,
        )

    # Tagesmaximum der Böen nach lokalem Kalendertag markieren.
    gust_peaks_available = False
    if "FX1" in df:
        gust = df["FX1"].dropna()

        if not gust.empty:
            gust_local = pd.Series(
                gust.to_numpy(dtype=float),
                index=gust.index.tz_convert(LOCAL_TZ),
            )

            for day_number, (_, day_values) in enumerate(
                gust_local.groupby(gust_local.index.normalize())
            ):
                peak_time = day_values.idxmax()
                peak_value = float(day_values.loc[peak_time])
                offset_y = 7 if day_number % 2 == 0 else -9
                vertical_alignment = "bottom" if offset_y > 0 else "top"

                ax.scatter(
                    [peak_time],
                    [peak_value],
                    marker="D",
                    s=22,
                    color=COLORS["gust"],
                    edgecolor="white",
                    linewidth=0.65,
                    zorder=7,
                )

                ax.annotate(
                    f"{peak_value:.0f}",
                    xy=(peak_time, peak_value),
                    xytext=(0, offset_y),
                    textcoords="offset points",
                    ha="center",
                    va=vertical_alignment,
                    fontsize=6.5,
                    fontweight="bold",
                    color=COLORS["gust"],
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.88,
                        "pad": 0.6,
                    },
                    clip_on=True,
                    zorder=8,
                )
                gust_peaks_available = True

    style_axis(ax, "km/h", "")
    ax.text(
        0.0,
        1.045,
        "Wind und Böen",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color=COLORS["text"],
        clip_on=False,
    )

    handles = []
    if "FF" in df and df["FF"].notna().any():
        handles.append(
            Line2D(
                [0], [0],
                color=COLORS["wind"],
                linewidth=1.75,
                label="Mittelwind",
            )
        )

    if "FX1" in df and df["FX1"].notna().any():
        handles.append(
            Line2D(
                [0], [0],
                color=COLORS["gust"],
                linewidth=1.55,
                linestyle="--",
                label="Windböen",
            )
        )

    if gust_peaks_available:
        handles.append(
            Line2D(
                [0], [0],
                color="none",
                marker="D",
                markerfacecolor=COLORS["gust"],
                markeredgecolor="white",
                markersize=5,
                label="Spitzenböe/Tag",
            )
        )

    if gust_normal_label and np.isfinite(gust_normal_values).any():
        handles.append(
            Line2D(
                [0], [0],
                color=COLORS["normal"],
                linewidth=1.55,
                linestyle=(0, (4, 2)),
                marker="o",
                markersize=3.0,
                label=f"{gust_normal_label} Spitzenböe",
            )
        )

    if "DD" in df and df["DD"].notna().any():
        handles.append(
            Line2D(
                [0], [0],
                color="none",
                marker=">",
                markerfacecolor=COLORS["direction"],
                markeredgecolor=COLORS["direction"],
                markersize=5,
                label="Windrichtung",
            )
        )

    if handles:
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.205, 1.045),
            ncol=len(handles),
            frameon=False,
            fontsize=6.7,
            handlelength=1.45,
            handletextpad=0.4,
            columnspacing=0.9,
            borderaxespad=0.0,
        )


# ============================================================
# GEMEINSAME ZEITACHSE
# ============================================================

def configure_time_axis(
    axes: list,
    df: pd.DataFrame,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    local_index = df.index.tz_convert(LOCAL_TZ)

    start = local_index.min()
    end = local_index.max()

    # Ganze Tageszellen statt exakter Rand-Zeitstempel anzeigen.
    axis_start = start.normalize()
    axis_end = end.normalize() + pd.DateOffset(days=1)

    for ax in axes:
        ax.set_xlim(axis_start, axis_end)
        ax.xaxis.set_minor_locator(
            mdates.HourLocator(
                byhour=[6, 12, 18],
                tz=LOCAL_TZ,
            )
        )
        ax.grid(
            axis="x",
            which="minor",
            color="#e5eaf0",
            linewidth=0.5,
        )
        ax.tick_params(axis="x", labelbottom=False)

    return start, end, axis_start, axis_end


# ============================================================
# METEOGRAMM ERSTELLEN
# ============================================================

def create_meteogram(
    mosmix_code: str,
    forecasts: dict,
    time_steps: pd.DatetimeIndex,
    issue_time: pd.Timestamp,
    climate_row: pd.Series,
) -> Path:
    station = STATIONS[mosmix_code]
    station_name = station["name"]
    station_details = [station.get("bundesland", "").strip()]

    station_height = station.get("stationshoehe", np.nan)
    if pd.notna(station_height) and np.isfinite(float(station_height)):
        station_details.append(f"{float(station_height):.0f} m")

    station_details = [part for part in station_details if part]
    station_title = (
        f"{station_name} ({', '.join(station_details)})"
        if station_details
        else station_name
    )

    log(f"Erstelle Meteogramm für {station_name} ...")

    df = build_dataframe(forecasts, time_steps)

    daily_temperature = build_daily_temperature(df, climate_row)
    daily_rain = build_daily_totals(df, climate_row, "RR1c")
    daily_sun = build_daily_sunshine(df, climate_row)

    start_local = df.index.min().tz_convert(LOCAL_TZ)
    end_local = df.index.max().tz_convert(LOCAL_TZ)
    issue_local = issue_time.tz_convert(LOCAL_TZ)

    rain_total = (
        float(daily_rain["forecast"].sum())
        if not daily_rain.empty
        else np.nan
    )
    sun_total = (
        float(daily_sun["forecast"].sum())
        if not daily_sun.empty
        else np.nan
    )

    rain_text = (
        f"{rain_total:.1f} mm"
        if np.isfinite(rain_total)
        else "n. v."
    )
    sun_text = (
        f"{sun_total:.1f} h"
        if np.isfinite(sun_total)
        else "n. v."
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.1,
        "savefig.dpi": DPI,
    })

    # Vier Hauptbereiche. Der Temperaturbereich erhält den größten
    # Anteil und wird intern in Kurven und Tageswerte aufgeteilt.
    fig = plt.figure(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    outer_grid = fig.add_gridspec(
        4,
        1,
        height_ratios=[2.85, 1.55, 1.55, 1.35],
        hspace=0.30,
        left=0.064,
        right=0.937,
        top=0.862,
        bottom=0.068,
    )

    temperature_grid = outer_grid[0].subgridspec(
        2,
        1,
        height_ratios=[4.5, 1.0],
        hspace=0.035,
    )

    temperature_ax = fig.add_subplot(temperature_grid[0])
    temperature_values_ax = fig.add_subplot(
        temperature_grid[1],
        sharex=temperature_ax,
    )

    precipitation_ax = fig.add_subplot(
        outer_grid[1],
        sharex=temperature_ax,
    )
    sunshine_ax = fig.add_subplot(
        outer_grid[2],
        sharex=temperature_ax,
    )
    wind_ax = fig.add_subplot(
        outer_grid[3],
        sharex=temperature_ax,
    )

    axes = [
        temperature_ax,
        temperature_values_ax,
        precipitation_ax,
        sunshine_ax,
        wind_ax,
    ]

    fig.patch.set_facecolor("#f6f8fa")
    for ax in axes:
        ax.set_facecolor("#ffffff")

    (
        start_local,
        end_local,
        axis_start,
        axis_end,
    ) = configure_time_axis(axes, df)

    add_day_guides(
        axes,
        start_local,
        end_local,
    )

    plot_temperature(
        temperature_ax,
        temperature_values_ax,
        df,
        climate_row,
        daily_temperature,
    )
    plot_precipitation(precipitation_ax, daily_rain)
    plot_sunshine(sunshine_ax, daily_sun)
    plot_wind(wind_ax, df, climate_row)

    # Kopfzeile
    fig.suptitle(
        f"MOSMIX | {station_title}",
        x=0.064,
        y=0.988,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
        color="#172b4d",
    )

    subtitle = (
        f"Lauf {issue_local:%d.%m.%Y %H:%M} Uhr  ·  "
        f"Prognose {start_local:%d.%m. %H:%M} bis "
        f"{end_local:%d.%m.%Y %H:%M} Uhr  ·  "
        f"Niederschlag {rain_text}  ·  "
        f"Sonnenschein {sun_text}"
    )

    fig.text(
        0.065,
        0.944,
        subtitle,
        fontsize=8.8,
        fontweight="semibold",
        color="#344054",
    )

    add_date_header(
        fig,
        temperature_ax,
        axis_start,
        axis_end,
    )

    period_codes = set()
    if not daily_temperature.empty:
        for value_column, period_column in (
            ("tx_normal", "tx_normal_period"),
            ("tn_normal", "tn_normal_period"),
            ("tt_normal", "tt_normal_period"),
        ):
            available = np.isfinite(
                daily_temperature[value_column].to_numpy(dtype=float)
            )
            if not available.any():
                continue

            values = (
                daily_temperature.loc[available, period_column]
                .astype(str)
                .str.strip()
            )
            if "1991-2020" in set(values):
                period_codes.add("M = Mittel 1991–2020")
            if "2001-2020" in set(values):
                period_codes.add("S = Stationsmittel 2001–2020")

    footer_parts = ["DWD MOSMIX"]
    if period_codes:
        footer_parts.extend(sorted(period_codes))
    footer_parts.append("Tagessummen auf UTC-Basis")

    fig.text(
        0.937,
        0.012,
        "  ·  ".join(footer_parts),
        ha="right",
        fontsize=7.4,
        color="#5b6878",
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = OUTPUT_DIR / station["filename"]

    fig.savefig(
        output_file,
        dpi=DPI,
        facecolor=fig.get_facecolor(),
        transparent=False,
    )
    plt.close(fig)

    if not output_file.exists() or output_file.stat().st_size == 0:
        raise RuntimeError(
            f"Grafik wurde nicht korrekt gespeichert: {output_file}"
        )

    log(f"Gespeichert: {output_file}")
    log(f"Temperatur-Tageswerte: {len(daily_temperature)}")
    log(f"Niederschlag-Tagessummen: {len(daily_rain)}")
    log(f"Sonnenschein-Tagessummen: {len(daily_sun)}")
    log(
        f"Gesamtsummen: {rain_text} Niederschlag, "
        f"{sun_text} Sonnenschein"
    )

    return output_file


# -----------------------------------------------------------------------------
# SVG-PRODUKTIONSKONFIGURATION
# -----------------------------------------------------------------------------

SVG_WIDTH_PX = 1046
SVG_HEIGHT_PX = 714

# Eigenständige, lokal eingebettete SVG-Symbole aus dem freigegebenen
# MOSMIX-Symbolkonzept v5. Das Skript benötigt keine zusätzliche Symbolmappe.
# Freigegebene, selbst erstellte V6-Symbole sind vollständig eingebettet.
# Es werden weder externe Bilddateien noch zusätzliche Icon-Bibliotheken benötigt.
SYMBOLS_ZIP_B64 = r"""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"""
SVG_NS = "http://www.w3.org/2000/svg"
SVG_SYMBOLS = {}
with zipfile.ZipFile(io.BytesIO(base64.b64decode(SYMBOLS_ZIP_B64))) as _symbol_archive:
    for _symbol_name in _symbol_archive.namelist():
        SVG_SYMBOLS[_symbol_name] = _symbol_archive.read(_symbol_name).decode("utf-8")

del _symbol_archive, _symbol_name

_REQUIRED_SYMBOL_ASSETS = set(['tiles/frost_1.svg', 'tiles/frost_2.svg', 'tiles/frost_3.svg', 'tiles/heat_1.svg', 'tiles/heat_2.svg', 'tiles/heat_3.svg', 'tiles/heavy_rain_1.svg', 'tiles/heavy_rain_2.svg', 'tiles/heavy_rain_3.svg', 'tiles/heavy_snow_1.svg', 'tiles/heavy_snow_2.svg', 'tiles/heavy_snow_3.svg', 'tiles/ice_1.svg', 'tiles/ice_2.svg', 'tiles/ice_3.svg', 'tiles/thunder.svg', 'tiles/wind_1.svg', 'tiles/wind_2.svg', 'tiles/wind_3.svg', 'warnings/frost.svg', 'warnings/heat.svg', 'warnings/heavy_rain.svg', 'warnings/heavy_snow.svg', 'warnings/ice.svg', 'warnings/thunder.svg', 'warnings/wind.svg', 'weather/day_cloudy.svg', 'weather/day_fair.svg', 'weather/day_mostly.svg', 'weather/day_overcast.svg', 'weather/day_sunny.svg', 'weather/night_cloudy.svg', 'weather/night_fair.svg', 'weather/night_mostly.svg', 'weather/night_overcast.svg', 'weather/night_sunny.svg', 'weather/phenomenon_drizzle.svg', 'weather/phenomenon_fog.svg', 'weather/phenomenon_freezing_rain.svg', 'weather/phenomenon_heavy_rain.svg', 'weather/phenomenon_rain.svg', 'weather/phenomenon_sleet.svg', 'weather/phenomenon_snow.svg', 'weather/phenomenon_thunder.svg'])
_missing_symbols = _REQUIRED_SYMBOL_ASSETS - set(SVG_SYMBOLS)
if _missing_symbols:
    raise RuntimeError(
        "Eingebettetes Wettersymbolset V6 ist unvollständig: "
        + ", ".join(sorted(_missing_symbols))
    )
for _symbol_name, _symbol_xml in SVG_SYMBOLS.items():
    _parsed_symbol = ET.fromstring(_symbol_xml)
    if _parsed_symbol.tag.rsplit("}", 1)[-1] != "svg":
        raise RuntimeError(f"Ungültiges SVG-Symbol: {_symbol_name}")
del _missing_symbols, _symbol_xml, _symbol_name, _parsed_symbol, _REQUIRED_SYMBOL_ASSETS

# Der stark bewölkte Tageszustand muss sich sichtbar von der Nachtvariante
# unterscheiden: tagsüber sind Sonnenkörper und -strahlen oberhalb der
# dichten Wolkenschicht erkennbar, nachts ausschließlich die Mondsichel.
if SVG_SYMBOLS["weather/day_mostly.svg"] == SVG_SYMBOLS["weather/night_mostly.svg"]:
    raise RuntimeError("Tages- und Nachtsymbol für stark bewölkt sind identisch.")

SVG_ICON_OVERLAYS = []

# Die Produktionsgrafik hat 10,46 x 7,14 inch bei 100 dpi = 1046 x 714 px.
# Für SVG bleiben genau diese Figure-Maße erhalten. Nur die intrinsischen
# SVG-Abmessungen werden unten explizit in CSS-Pixel geschrieben.
FIGURE_SIZE = (10.46, 7.14)
DPI = 100


# -----------------------------------------------------------------------------
# VISUELLES SYSTEM
# -----------------------------------------------------------------------------

# Kontrastreiche, aber zurückhaltende Farben. Die Wetterdaten bleiben optisch
# vorn; Hilfselemente werden deutlich heller gehalten.
COLORS.update({
    "temperature": "#C8443D",
    "dewpoint": "#258E9D",
    "normal": "#344F6B",
    "tx": "#C8443D",
    "tn": "#267AA2",
    "tt": "#3D5067",
    "wind": "#27786C",
    "gust": "#B34D70",
    "direction": "#64748B",
    "rain": "#1457B8",
    "rain_sum": "#164F78",
    "rain_normal": "#849BAF",
    "sun": "#E2A326",
    "sun_sum": "#B9750A",
    "sun_normal": "#A9945D",
    "grid": "#E5E9EF",
    "day_boundary": "#BAC4D0",
    "day_background": "#F3F6F9",
    "text": "#263548",
    "muted": "#687789",
})

PHASE_COLORS = {
    "rain": "#1457B8",       # Regen: kräftiges, klares Blau
    "snow": "#67D3E5",       # Schnee: helles Türkis
    "mixed": "#C02673",      # Schneeregen/gemischt: kräftiges Himbeer-Magenta
    "freezing": "#D97706",   # Gefrierend: deutliches Orange
    "unknown": "#9AA3AD",    # Phase nicht sicher zuordenbar
}

PHASE_LABELS = {
    "rain": "Regen",
    "snow": "Schnee",
    "mixed": "Schneeregen / gemischt",
    "freezing": "Gefrierend",
    "unknown": "Nicht eindeutig",
}

RAIN_CODES = {51, 53, 55, 61, 63, 65, 80, 81, 82}
SNOW_CODES = {71, 73, 75, 85, 86}
MIXED_CODES = {68, 69, 83, 84}
FREEZING_CODES = {56, 57, 66, 67}

# Benötigt werden nur die Wetterphase und echte 24h-Tageswerte.
# Rd00/wwPd: Niederschlagswahrscheinlichkeit für das vorhergehende 24h-Fenster.
# RSunD: relative Sonnenscheindauer für das vorhergehende 24h-Fenster.
# Eigener Wetterverlauf, Gefahrenmarker und eingebettete, selbst erstellte SVG-Symbole aus Symbolset v6.
ADDITIONAL_PARAMETERS = {
    "ww", "wwTime", "ww3", "Neff", "N", "VV", "T5cm", "SunEl",
    "Rd00", "wwPd", "RSunD",
    "wwT", "wwT6", "wwTh", "wwTd",
    "wwF", "wwF6", "wwFh",
    "wwM", "wwM6", "wwMh", "wwMd", "VV10",
    "RRL1c", "RR3c", "RR6c", "RRS1c", "RRS3c",
    "WPc11", "WPc31", "WPc61", "WPch1", "WPcd1",
}
PRECIPITATION_PROBABILITY_PARAMETERS = ("Rd00", "wwPd")
SUNSHINE_RELATIVE_PARAMETER = "RSunD"


# -----------------------------------------------------------------------------
# MOSMIX-PARSER: NUR DIE AUSGEWÄHLTE STATION UND BENÖTIGTE ELEMENTE
# -----------------------------------------------------------------------------


def parse_placemark_extended(placemark, time_steps):
    name_node = placemark.find("kml:name", NS)
    if name_node is None or not name_node.text:
        return None, None

    mosmix_code = name_node.text.strip()
    if mosmix_code not in STATIONS:
        return mosmix_code, None

    forecasts = {}
    for forecast_node in placemark.findall(".//dwd:Forecast", NS):
        parameter = forecast_node.get(DWD_NS + "elementName")
        if parameter not in PARAMETERS:
            continue

        value_node = forecast_node.find("dwd:value", NS)
        if value_node is None:
            continue

        values = parse_forecast_values(value_node.text)
        if len(values) != len(time_steps):
            log(
                f"Hinweis: {mosmix_code} / {parameter}: "
                "Wertanzahl passt nicht zu den MOSMIX-Zeitstempeln."
            )
            continue
        forecasts[parameter] = values

    return mosmix_code, forecasts


def as_finite_float(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def weather_code(value) -> int | None:
    number = as_finite_float(value)
    if not math.isfinite(number):
        return None
    rounded = int(round(number))
    return rounded if abs(number - rounded) <= 0.01 else None


def phase_for_weather_code(code: int | None) -> str:
    if code in FREEZING_CODES:
        return "freezing"
    if code in MIXED_CODES:
        return "mixed"
    if code in SNOW_CODES:
        return "snow"
    if code in RAIN_CODES:
        return "rain"
    return "unknown"


def daily_precipitation_detail(
    df: pd.DataFrame,
    day_start: pd.Timestamp,
    daily_total: float,
) -> dict:
    """Ordnet RR1c-Mengen nur bei passender Zeitauflösung einem ww-Code zu."""
    result = {
        "phase_rain": 0.0,
        "phase_snow": 0.0,
        "phase_mixed": 0.0,
        "phase_freezing": 0.0,
        "phase_unknown": 0.0,
    }

    expected_times = pd.date_range(
        start=day_start + pd.Timedelta(hours=1),
        periods=24,
        freq="h",
    )

    if "RR1c" not in df:
        result["phase_unknown"] = max(0.0, daily_total)
        return result

    amounts = df["RR1c"].reindex(expected_times)
    weather = (
        df["ww"].reindex(expected_times)
        if "ww" in df
        else pd.Series(index=expected_times, dtype=float)
    )
    weather_time = (
        df["wwTime"].reindex(expected_times)
        if "wwTime" in df
        else pd.Series(index=expected_times, dtype=float)
    )

    for timestamp in expected_times:
        amount = as_finite_float(amounts.get(timestamp, np.nan))
        if not math.isfinite(amount) or amount <= 0.005:
            continue

        code = weather_code(weather.get(timestamp, np.nan))
        period_hours = as_finite_float(weather_time.get(timestamp, np.nan))

        # Bei einer mehrstündigen ww-Zuordnung bleibt die Phase neutral:
        # keine künstliche Zuordnung zu einer einzelnen Niederschlagsstunde.
        reliable_hour = not (
            math.isfinite(period_hours) and period_hours > 1.01
        )
        phase = phase_for_weather_code(code) if reliable_hour else "unknown"
        result[f"phase_{phase}"] += amount

    phase_sum = sum(
        result[key]
        for key in (
            "phase_rain", "phase_snow", "phase_mixed",
            "phase_freezing", "phase_unknown",
        )
    )
    result["phase_unknown"] += max(0.0, float(daily_total) - phase_sum)
    return result


def daily_24h_percentages(
    df: pd.DataFrame,
    parameter: str | None,
) -> dict[pd.Timestamp, float]:
    """Ordnet 24h-Parameter vom 06-UTC-Endzeitpunkt dem Vortag zu.

    MOSMIX führt RSunD und die 24h-Niederschlagswahrscheinlichkeiten an
    06-UTC-Terminen. Der Wert gehört damit zum 24h-Zeitraum davor und wird
    in der Tageszelle des vorhergehenden UTC-Kalendertages dargestellt.
    """
    if not parameter or parameter not in df:
        return {}

    series = df[parameter].dropna()
    if series.empty:
        return {}

    # Diese Parameter werden als 24h-Werte an den 06-UTC-Terminen geliefert.
    series = series[(series.index.hour == 6) & (series.index.minute == 0)]
    values_by_day: dict[pd.Timestamp, float] = {}

    for timestamp, raw_value in series.items():
        value = as_finite_float(raw_value)
        if not math.isfinite(value) or not 0.0 <= value <= 100.0:
            continue
        forecast_day = timestamp.floor("D") - pd.Timedelta(days=1)
        values_by_day[forecast_day] = value

    return values_by_day


def choose_precipitation_probability_parameter(df: pd.DataFrame) -> str | None:
    """Bevorzugt die direkte 24h-Wahrscheinlichkeit für RR > 0,0 mm."""
    for parameter in PRECIPITATION_PROBABILITY_PARAMETERS:
        if parameter in df and df[parameter].notna().any():
            if daily_24h_percentages(df, parameter):
                return parameter
    return None


# -----------------------------------------------------------------------------
# WETTERZUSTAND UND GEFAHRENHINWEISE
# -----------------------------------------------------------------------------


def register_svg_overlay(ax, x_number: float, y_axes: float, asset_key: str,
                         width_px: float, height_px: float) -> None:
    """Merkt ein eingebettetes Vektor-Symbol an einer Achsenposition vor."""
    if asset_key not in SVG_SYMBOLS:
        raise KeyError(f"SVG-Symbol fehlt im eingebetteten Set: {asset_key}")
    SVG_ICON_OVERLAYS.append({
        "ax": ax,
        "x": float(x_number),
        "y": float(y_axes),
        "asset": asset_key,
        "width_px": float(width_px),
        "height_px": float(height_px),
    })


def weather_symbol_asset(kind: str, sun_elevation, timestamp) -> str:
    """Wählt V6-Wettersymbol und Tag-/Nachtvariante anhand SunEl."""
    state_names = {
        "clear": "sunny",
        "fair": "fair",
        "cloudy": "cloudy",
        "mostly": "mostly",
        "overcast": "overcast",
    }
    if kind in state_names:
        elevation = as_finite_float(sun_elevation)
        if math.isfinite(elevation):
            is_night = elevation < -3.0
        else:
            local_hour = pd.Timestamp(timestamp).tz_convert(LOCAL_TZ).hour
            is_night = local_hour < 6 or local_hour >= 20
        period = "night" if is_night else "day"
        return f"weather/{period}_{state_names[kind]}.svg"

    phenomenon = {
        "drizzle": "drizzle",
        "rain": "rain",
        "heavy_rain": "heavy_rain",
        "snow": "snow",
        "sleet": "sleet",
        "freezing": "freezing_rain",
        "fog": "fog",
        "thunder": "thunder",
    }.get(kind)
    if phenomenon is None:
        return "weather/day_overcast.svg"
    return f"weather/phenomenon_{phenomenon}.svg"


WARNING_TILE_NEUTRAL = {"fill": "#EEF4F8", "border": "#8FA9BD"}


def warning_symbol_asset(event: dict) -> str:
    """Liefert das vorgefertigte, farblich abgestufte Warnfeld aus Symbolset v6."""
    kind_map = {
        "heat": "heat",
        "frost": "frost",
        "wind": "wind",
        "rain": "heavy_rain",
        "snow": "heavy_snow",
        "ice": "ice",
        "thunder_symbol": "thunder",
    }
    kind = kind_map.get(event.get("kind"))
    if kind is None:
        raise ValueError(f"Unbekannte Warnsymbol-Kombination: {event}")
    if kind == "thunder":
        return "tiles/thunder.svg"
    level = event.get("level")
    if level not in (1, 2, 3):
        raise ValueError(f"Warnstufe fehlt für {event}")
    return f"tiles/{kind}_{level}.svg"


def append_svg_icon_overlays(fig, output_file: Path) -> int:
    """Fügt die Symbole als echte, scharfe SVG-Untergrafiken in die Datei ein."""
    if not SVG_ICON_OVERLAYS:
        return 0

    fig.canvas.draw()
    ET.register_namespace("", SVG_NS)
    tree = ET.parse(output_file)
    root = tree.getroot()
    view_box = root.get("viewBox")
    if not view_box:
        raise RuntimeError("Matplotlib-SVG besitzt kein viewBox-Attribut.")
    view_values = [float(value) for value in view_box.replace(",", " ").split()]
    if len(view_values) != 4:
        raise RuntimeError(f"Ungültiges SVG-viewBox: {view_box}")
    vb_x, vb_y, vb_width, vb_height = view_values
    scale_x = vb_width / SVG_WIDTH_PX
    scale_y = vb_height / SVG_HEIGHT_PX
    canvas_width, canvas_height = fig.canvas.get_width_height()
    if canvas_width != SVG_WIDTH_PX or canvas_height != SVG_HEIGHT_PX:
        raise RuntimeError(
            f"Canvas-Größe unerwartet: {canvas_width} x {canvas_height} px"
        )

    for number, item in enumerate(SVG_ICON_OVERLAYS, start=1):
        display_x, display_y = item["ax"].get_xaxis_transform().transform(
            (item["x"], item["y"])
        )
        width = item["width_px"] * scale_x
        height = item["height_px"] * scale_y
        x = vb_x + display_x * scale_x - width / 2.0
        y = vb_y + (canvas_height - display_y) * scale_y - height / 2.0

        source_root = ET.fromstring(SVG_SYMBOLS[item["asset"]])
        source_view_box = source_root.get("viewBox", "0 0 64 64")
        outer = ET.SubElement(
            root,
            f"{{{SVG_NS}}}svg",
            {
                "x": f"{x:.3f}",
                "y": f"{y:.3f}",
                "width": f"{width:.3f}",
                "height": f"{height:.3f}",
                "viewBox": source_view_box,
                "preserveAspectRatio": "xMidYMid meet",
                "overflow": "hidden",
            },
        )
        id_prefix = f"mosmix_icon_{number}_"
        id_map = {}
        for node in source_root.iter():
            old_id = node.attrib.get("id")
            if old_id:
                id_map[old_id] = id_prefix + old_id
                node.set("id", id_prefix + old_id)
        for node in source_root.iter():
            for attribute, value in list(node.attrib.items()):
                for old_id, new_id in id_map.items():
                    value = value.replace(f"url(#{old_id})", f"url(#{new_id})")
                node.set(attribute, value)
        for child in list(source_root):
            outer.append(copy.deepcopy(child))

    tree.write(output_file, encoding="utf-8", xml_declaration=True)
    return len(SVG_ICON_OVERLAYS)

WARNING_COLORS = {
    1: "#D5A11C",  # Markant
    2: "#E9782B",  # Heftig
    3: "#C93443",  # Extrem
}
WARNING_PALE_COLORS = {
    1: "#FFF7DF",
    2: "#FFF0E7",
    3: "#FCEBED",
}
WARNING_LABELS = {1: "Markant", 2: "Heftig", 3: "Extrem"}

# Vom Nutzer festgelegte Grenzwerte. Die 6-, 48- und 72-h-Niederschlagswerte
# sind die zuvor vorgeschlagenen Ergänzungen und bleiben bewusst zentral
# konfigurierbar.
HEAT_LIMITS_C = (32.0, 35.0, 38.0)
FROST_LIMITS_C = (-10.0, -15.0, -20.0)
WIND_LIMITS_KMH = (80.0, 100.0, 120.0)
RAIN_LIMITS_MM = {
    1: (15.0, 30.0, 40.0),
    6: (20.0, 35.0, 60.0),
    24: (30.0, 50.0, 75.0),
    48: (40.0, 60.0, 90.0),
    72: (60.0, 90.0, 120.0),
}
SNOW_LIMITS_MM_WATER_EQUIVALENT = (10.0, 20.0, 30.0)
THUNDER_PROBABILITY_DISPLAY_MIN = 20.0
FREEZING_PROBABILITY_LEVELS = (30.0, 50.0, 70.0)

FREEZING_CODES = {56, 57, 66, 67}
FOG_CODES = {45, 49}
SNOW_CODES = {71, 73, 75, 85, 86}
MIXED_CODES = {68, 69, 83, 84}
RAIN_CODES = {51, 53, 55, 61, 63, 65, 80, 81, 82}
STRONG_FREEZING_CODES = {57, 67}


def threshold_level(value, limits) -> int:
    value = as_finite_float(value)
    if not math.isfinite(value):
        return 0
    if value > limits[2]:
        return 3
    if value > limits[1]:
        return 2
    if value > limits[0]:
        return 1
    return 0


def threshold_level_below(value, limits) -> int:
    """Dreistufige Untergrenzen, z. B. Frost unter -10/-15/-20 °C."""
    value = as_finite_float(value)
    if not math.isfinite(value):
        return 0
    if value < limits[2]:
        return 3
    if value < limits[1]:
        return 2
    if value < limits[0]:
        return 1
    return 0


def weather_kind_for_row(row) -> str:
    """Ordnet den stündlichen MOSMIX-Hauptzustand einem Symboltyp zu.

    ww 00-03 beschreibt Wolkenentwicklung, nicht die aktuelle Wolkenmenge.
    Wolkenfreie bis bedeckte Zustände werden deshalb aus Neff (ersatzweise N)
    abgeleitet. Nebel wird vorrangig über die expliziten ww-Codes erkannt.
    """
    code = weather_code(row.get("ww", np.nan))

    if code in FOG_CODES:
        return "fog"
    if code == 95:
        return "thunder"
    if code in FREEZING_CODES:
        return "freezing"
    if code in SNOW_CODES:
        return "snow"
    if code in MIXED_CODES:
        return "sleet"
    if code in RAIN_CODES:
        if code in {51, 53, 55}:
            return "drizzle"
        if code in {65, 82}:
            return "heavy_rain"
        return "rain"

    # VV ist in MOSMIX in Metern angegeben. Nur als Rückfall, wenn ww keinen
    # eindeutigen Niederschlags- oder Nebelzustand liefert.
    visibility = as_finite_float(row.get("VV", np.nan))
    if (code is None or code in {0, 1, 2, 3}) and \
            math.isfinite(visibility) and 0 < visibility <= 1000:
        return "fog"

    cloud = as_finite_float(row.get("Neff", np.nan))
    if not math.isfinite(cloud):
        cloud = as_finite_float(row.get("N", np.nan))
    if not math.isfinite(cloud):
        return "unknown"
    # Fünf klar getrennte Bewölkungsstufen anhand der effektiven Bewölkung.
    # Die Grenzen teilen den 0–100-%-Bereich in sinnvolle Achtelbereiche.
    if cloud < 12.5:
        return "clear"       # sonnig: 0–1/8
    if cloud < 37.5:
        return "fair"        # heiter: 2–3/8
    if cloud < 62.5:
        return "cloudy"      # wolkig: 4–5/8
    if cloud < 87.5:
        return "mostly"      # stark bewölkt: 6–7/8
    return "overcast"        # bedeckt: 8/8


def _group_contiguous_candidates(candidates, max_gap_hours=2.0):
    """Fasst aufeinanderfolgende Stunden eines Ereignisses zu einem Hinweis zusammen."""
    if not candidates:
        return []
    candidates = sorted(candidates, key=lambda item: item["time"])
    groups = [[candidates[0]]]
    for candidate in candidates[1:]:
        gap = (candidate["time"] - groups[-1][-1]["time"]).total_seconds() / 3600.0
        if gap <= max_gap_hours + 0.01:
            groups[-1].append(candidate)
        else:
            groups.append([candidate])
    events = []
    for group in groups:
        peak = max(group, key=lambda item: (item.get("level", 0),
                                            item.get("value", 0.0)))
        event = dict(peak)
        event["time"] = peak["time"]
        events.append(event)
    return events


def _merge_rain_candidates(candidates, max_gap_hours=12.0):
    """Verhindert mehrere fast deckungsgleiche Regenmarker durch Zeitfenster."""
    if not candidates:
        return []
    candidates = sorted(candidates, key=lambda item: item["time"])
    groups = [[candidates[0]]]
    for candidate in candidates[1:]:
        gap = (candidate["time"] - groups[-1][-1]["time"]).total_seconds() / 3600.0
        if gap <= max_gap_hours:
            groups[-1].append(candidate)
        else:
            groups.append([candidate])
    result = []
    for group in groups:
        # Höchste Warnstufe; bei gleicher Stufe die kürzere und damit
        # aussagekräftigere Bezugszeit bevorzugen.
        best = sorted(group, key=lambda item: (-item["level"], item["window_hours"]))[0]
        result.append(dict(best))
    return result


def build_rain_warning_events(df, daily_rain):
    candidates = []
    if "RR1c" not in df:
        return []

    hourly = df["RR1c"].astype(float)
    valid = hourly.dropna()
    if valid.empty:
        return []

    # 1h: MOSMIX RR1c liegt am Ende des jeweils vorhergehenden Stundenintervalls.
    for timestamp, value in valid.items():
        level = threshold_level(value, RAIN_LIMITS_MM[1])
        if level:
            candidates.append({
                "kind": "rain", "time": timestamp - pd.Timedelta(minutes=30),
                "level": level, "value": float(value), "window_hours": 1,
            })

    # 6h-, 48h- und 72h-Summen werden nur aus vollständigen Stundenfenstern
    # gebildet. Unvollständige Fenster erzeugen ausdrücklich keinen Hinweis.
    for window in (6, 48, 72):
        rolling = hourly.rolling(window=window, min_periods=window).sum()
        for timestamp, value in rolling.dropna().items():
            level = threshold_level(value, RAIN_LIMITS_MM[window])
            if level:
                candidates.append({
                    "kind": "rain",
                    "time": timestamp - pd.Timedelta(hours=window / 2.0),
                    "level": level, "value": float(value),
                    "window_hours": window,
                })

    # 24h: wie die dargestellten Tagesbalken auf UTC-Tagesgrenzen.
    if not daily_rain.empty:
        for row in daily_rain.itertuples(index=False):
            value = as_finite_float(row.forecast)
            level = threshold_level(value, RAIN_LIMITS_MM[24])
            if level:
                candidates.append({
                    "kind": "rain",
                    "time": pd.Timestamp(row.day_start) + pd.Timedelta(hours=12),
                    "level": level, "value": value, "window_hours": 24,
                })
    return _merge_rain_candidates(candidates)


def build_warning_events(df, daily_temperature, daily_rain):
    events = []

    # Hitze: Tagesmaximum TX; bewusst keine pauschalen 30-Grad-Hinweise.
    if not daily_temperature.empty and "tx" in daily_temperature:
        for row in daily_temperature.itertuples(index=False):
            level = threshold_level(row.tx, HEAT_LIMITS_C)
            if level:
                event_time = row.tx_time
                if pd.isna(event_time):
                    event_time = pd.Timestamp(row.center)
                events.append({"kind": "heat", "time": event_time,
                               "level": level, "value": float(row.tx)})

    # Frost: tägliches Minimum TN. Die Schwellen gelten für alle Stationen,
    # ausdrücklich auch für Hochgebirgsstationen wie die Zugspitze.
    if not daily_temperature.empty and "tn" in daily_temperature:
        for row in daily_temperature.itertuples(index=False):
            value = as_finite_float(row.tn)
            level = threshold_level_below(value, FROST_LIMITS_C)
            if level:
                event_time = row.tn_time
                if pd.isna(event_time):
                    event_time = pd.Timestamp(row.center)
                events.append({
                    "kind": "frost",
                    "time": pd.Timestamp(event_time),
                    "level": level,
                    "value": value,
                })

    # Wind: maximale 1h-Böe in km/h; mehrere aufeinanderfolgende Stunden
    # werden zu einem Ereignis zusammengefasst.
    if "FX1" in df:
        wind_candidates = []
        for timestamp, value in df["FX1"].dropna().items():
            level = threshold_level(value, WIND_LIMITS_KMH)
            if level:
                wind_candidates.append({"kind": "wind", "time": timestamp,
                                        "level": level, "value": float(value)})
        events.extend(_group_contiguous_candidates(wind_candidates, 2.0))

    # Stark-/Dauerregen: nur vollständige Zeitfenster und je Regenepisode
    # ein Marker, damit 1h-, 6h- und 24h-Summen nicht mehrfach warnen.
    events.extend(build_rain_warning_events(df, daily_rain))

    # Schnee: Summe der im Niederschlagsbalken als Schnee klassifizierten
    # Stundenwerte. Einheit bleibt mm Wasseräquivalent, nicht cm Neuschnee.
    if not daily_rain.empty and "phase_snow" in daily_rain:
        snow_candidates = []
        for row in daily_rain.itertuples(index=False):
            value = as_finite_float(row.phase_snow)
            level = threshold_level(value, SNOW_LIMITS_MM_WATER_EQUIVALENT)
            if level:
                snow_candidates.append({
                    "kind": "snow", "time": pd.Timestamp(row.day_start) + pd.Timedelta(hours=12),
                    "level": level, "value": value,
                })
        events.extend(snow_candidates)

    # Glatteis: gefrierender Niederschlag plus negative/nahe-null Temperatur.
    # wwF ergänzt den expliziten ww-Code, sofern die Wahrscheinlichkeit im
    # konkreten MOSMIX-L-Lauf vorhanden ist. 3. Stufe braucht zusätzlich eine
    # relevante Flüssigmenge; bloße Kälte löst keine hohe Stufe aus.
    if "ww" in df:
        code_series = df["ww"].map(weather_code)
        temp_candidates = []
        for temp_name in ("T5cm", "TTT"):
            if temp_name in df:
                temp_candidates.append(df[temp_name])
        # T5cm ist der geeignetere MOSMIX-Näherungswert für die bodennahe
        # Temperatur. TTT wird nur verwendet, wenn T5cm für den Zeitpunkt fehlt.
        if "T5cm" in df:
            near_surface_temp = df["T5cm"].combine_first(
                df["TTT"] if "TTT" in df else pd.Series(np.nan, index=df.index)
            )
        elif "TTT" in df:
            near_surface_temp = df["TTT"]
        else:
            near_surface_temp = pd.Series(np.nan, index=df.index)

        freeze_probability = df["wwF"] if "wwF" in df else pd.Series(np.nan, index=df.index)
        liquid = df["RRL1c"] if "RRL1c" in df else df.get("RR1c", pd.Series(np.nan, index=df.index))
        freezing_mask = code_series.isin(FREEZING_CODES)
        prob_mask = freeze_probability >= FREEZING_PROBABILITY_LEVELS[0]
        possible = (freezing_mask | prob_mask) & (near_surface_temp <= 0.5)

        # 6h-Flüssigmenge nur aus Intervallen, in denen gefrierender
        # Niederschlag signalisiert wird.
        freeze_liquid = liquid.where(possible, 0.0).rolling(window=6, min_periods=6).sum()
        freeze_candidates = []
        for timestamp in df.index[possible.fillna(False)]:
            code = code_series.get(timestamp)
            probability = as_finite_float(freeze_probability.get(timestamp, np.nan))
            liquid_6h = as_finite_float(freeze_liquid.get(timestamp, np.nan))
            strong_code = code in STRONG_FREEZING_CODES
            level = 1
            if strong_code or (math.isfinite(probability) and probability >= 50.0):
                level = 2
            if (
                (strong_code and math.isfinite(liquid_6h) and liquid_6h >= 2.5)
                or (math.isfinite(probability) and probability >= 70.0
                    and math.isfinite(liquid_6h) and liquid_6h >= 1.0)
            ):
                level = 3
            freeze_candidates.append({
                "kind": "ice", "time": timestamp,
                "level": level,
                "value": liquid_6h if math.isfinite(liquid_6h) else 0.0,
            })
        events.extend(_group_contiguous_candidates(freeze_candidates, 2.0))

    # Gewitter: stündliche Wahrscheinlichkeit wwT. Wenn sie fehlt, bleibt
    # der explizite Hauptzustand ww=95 als Blitzhinweis erhalten.
    thunder_probability = df["wwT"] if "wwT" in df else pd.Series(np.nan, index=df.index)
    thunder_codes = df["ww"].map(weather_code).eq(95) if "ww" in df else pd.Series(False, index=df.index)
    thunder_active = (thunder_probability >= THUNDER_PROBABILITY_DISPLAY_MIN) | thunder_codes
    thunder_candidates = []
    for timestamp in df.index[thunder_active.fillna(False)]:
        probability = as_finite_float(thunder_probability.get(timestamp, np.nan))
        thunder_candidates.append({
            "kind": "thunder_symbol", "time": timestamp,
            "level": None,
            "probability": probability if math.isfinite(probability) else None,
            "value": probability if math.isfinite(probability) else 0.0,
        })
    # Ereignisweise nur ein Blitzsymbol mit der höchsten Wahrscheinlichkeit.
    if thunder_candidates:
        grouped = _group_contiguous_candidates(thunder_candidates, 3.0)
        for event in grouped:
            group = [item for item in thunder_candidates
                     if abs((item["time"] - event["time"]).total_seconds()) <= 3 * 3600]
            probs = [item["probability"] for item in group
                     if item.get("probability") is not None]
            event["probability"] = max(probs) if probs else None
        events.extend(grouped)

    return sorted(events, key=lambda item: item["time"])


def draw_weather_header(ax, show_warning_legend: bool = True):
    style_band_axis(ax)
    ax.text(
        0.0, 0.50, "Wetterverlauf & Hinweise",
        transform=ax.transAxes, ha="left", va="center",
        fontsize=8.8, fontweight="semibold", color=COLORS["text"],
    )
    if show_warning_legend:
        # Die Legende verwendet dieselben Farbflächen wie die Tages-Warnfelder.
        positions = (0.695, 0.805, 0.915)
        for level, x in enumerate(positions, start=1):
            ax.scatter(
                [x], [0.50], transform=ax.transAxes,
                marker="s", s=29,
                facecolor=WARNING_PALE_COLORS[level],
                edgecolor=WARNING_COLORS[level], linewidth=1.1,
                zorder=5, clip_on=False,
            )
            ax.text(
                x + 0.016, 0.50, WARNING_LABELS[level],
                transform=ax.transAxes, ha="left", va="center",
                fontsize=5.8, color=COLORS["text"],
            )


def draw_weather_timeline(ax, df):
    """Zeigt drei gleichmäßig verteilte Wettersymbole pro lokalem Kalendertag.

    Die drei festen Zeitfenster 00–08, 08–16 und 16–24 Uhr verhindern die
    zuvor unruhige Symbolfolge. Der dominante Wetterzustand des jeweiligen
    Zeitfensters wird am Fenster-Mittelpunkt dargestellt. Die größere
    Symbolfläche nutzt die nun größere horizontale Distanz zwischen den
    Symbolen; Regen und Schnee bleiben auch in der 1046-px-Grafik klar
    unterscheidbar.
    """
    style_band_axis(ax)
    ax.set_ylim(0, 1)
    if df.empty:
        return

    local_index = df.index.tz_convert(LOCAL_TZ)
    first_day = local_index.min().normalize()
    last_day = local_index.max().normalize()
    local_days = pd.date_range(first_day, last_day, freq="D")
    local_tz = local_index.tz

    for day in local_days:
        boundaries = [
            pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=0, tz=local_tz),
            pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=8, tz=local_tz),
            pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=16, tz=local_tz),
            day + pd.DateOffset(days=1),
        ]

        for interval_start, interval_end in zip(boundaries[:-1], boundaries[1:]):
            # Die Positionen liegen immer um 04, 12 und 20 Uhr Ortszeit.
            # Der Tag-/Nacht-Symboltyp wird später anhand SunEl dieses
            # repräsentativen Zeitpunkts gewählt.
            center_hour = interval_start.hour + 4
            center_time = pd.Timestamp(
                year=day.year, month=day.month, day=day.day,
                hour=center_hour, tz=local_tz,
            )
            if center_time < local_index.min() or center_time > local_index.max():
                continue

            in_window = (local_index >= interval_start) & (local_index < interval_end)
            positions = np.flatnonzero(in_window)
            if not len(positions):
                continue

            segment = df.iloc[positions]
            segment_kinds = [weather_kind_for_row(row) for _, row in segment.iterrows()]
            valid_positions = [
                position for position, kind in enumerate(segment_kinds)
                if kind != "unknown"
            ]
            if not valid_positions:
                continue

            counts = {}
            for position in valid_positions:
                kind = segment_kinds[position]
                counts[kind] = counts.get(kind, 0) + 1
            max_count = max(counts.values())
            winning_kinds = {
                kind for kind, count in counts.items() if count == max_count
            }
            center_utc = center_time.tz_convert("UTC")
            matching_positions = [
                position for position in valid_positions
                if segment_kinds[position] in winning_kinds
            ]
            representative_position = min(
                matching_positions,
                key=lambda position: abs(
                    (pd.Timestamp(segment.index[position]).tz_convert("UTC")
                     - center_utc).total_seconds()
                ),
            )
            kind = segment_kinds[representative_position]
            sun_elevation = segment.iloc[representative_position].get("SunEl", np.nan)
            x_number = mdates.date2num(center_time.to_pydatetime())
            symbol_asset = weather_symbol_asset(kind, sun_elevation, center_time)
            register_svg_overlay(
                ax, x_number, 0.50, symbol_asset,
                width_px=30.0, height_px=30.0,
            )


ALERT_KIND_ORDER = (
    "heat", "frost", "wind", "rain", "snow", "ice", "thunder_symbol"
)
ALERT_KIND_LABELS = {
    "heat": "Hitze",
    "frost": "Frost",
    "wind": "Wind",
    "rain": "Niederschlag",
    "snow": "Schnee",
    "ice": "Glatteis",
    "thunder_symbol": "Gewitter",
}


def _daily_warning_events(events):
    """Fasst je lokaler Tag jede Gefahrenart zu genau einem höchsten Hinweis zusammen."""
    grouped = {}
    for event in events:
        timestamp = pd.Timestamp(event["time"])
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        day = timestamp.tz_convert(LOCAL_TZ).normalize()
        kind = event.get("kind")
        if kind not in ALERT_KIND_ORDER:
            continue
        bucket = grouped.setdefault(day, {})
        old = bucket.get(kind)
        if old is None:
            bucket[kind] = dict(event)
            continue
        if kind == "thunder_symbol":
            old_probability = as_finite_float(old.get("probability", np.nan))
            new_probability = as_finite_float(event.get("probability", np.nan))
            if (math.isfinite(new_probability) and not math.isfinite(old_probability)) or (
                math.isfinite(new_probability) and math.isfinite(old_probability)
                and new_probability > old_probability
            ):
                bucket[kind] = dict(event)
        else:
            old_key = (int(old.get("level") or 0), as_finite_float(old.get("value", 0.0)))
            new_key = (int(event.get("level") or 0), as_finite_float(event.get("value", 0.0)))
            if new_key > old_key:
                bucket[kind] = dict(event)
    return grouped


def required_warning_rows(events) -> int:
    """Benötigte Hinweiszeilen aus dem größten Tagesumfang (max. 3)."""
    daily = _daily_warning_events(events)
    if not daily:
        return 0
    return max(
        min(3, (len(day_events) + 2) // 3)
        for day_events in daily.values()
    )


def draw_alert_timeline(ax, events):
    """Zeigt je lokalem Tag ein kompaktes Raster mit höchstens sieben Warnfeldern."""
    style_band_axis(ax)
    ax.set_ylim(0, 1)
    if not events:
        ax.text(
            0.5, 0.50,
            "Kein markantes Wetter im Prognosezeitraum berechnet",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#29445F",
            bbox={
                "boxstyle": "round,pad=0.38",
                "facecolor": "#EEF4FA",
                "edgecolor": "#C7D6E6",
                "linewidth": 0.75,
            },
        )
        return

    ax.figure.canvas.draw()
    daily = _daily_warning_events(events)
    row_positions = {
        1: (0.50,),
        2: (0.75, 0.25),
        3: (0.83, 0.50, 0.17),
    }
    gap_px = 1.5

    for day in sorted(daily):
        day_events = daily[day]
        ordered = [day_events[kind] for kind in ALERT_KIND_ORDER if kind in day_events]
        if not ordered:
            continue

        # Die Tagesbreite bestimmt die Symbolgröße. So bleibt das Raster auch
        # bei längeren Prognosezeiträumen innerhalb der Tagesgrenzen.
        day_start = pd.Timestamp(day)
        day_end = day_start + pd.DateOffset(days=1)
        x0 = mdates.date2num(day_start.to_pydatetime())
        x1 = mdates.date2num(day_end.to_pydatetime())
        px0 = ax.transData.transform((x0, 0.5))[0]
        px1 = ax.transData.transform((x1, 0.5))[0]
        day_width_px = abs(px1 - px0)
        tile_size = min(25.5, max(24.0, day_width_px * 0.285))

        rows = [ordered[i:i + 3] for i in range(0, len(ordered), 3)]
        y_positions = row_positions[len(rows)]
        day_center = day_start + pd.Timedelta(hours=12)
        day_center_x = mdates.date2num(day_center.to_pydatetime())
        day_center_px = ax.transData.transform((day_center_x, 0.5))[0]

        for row_events, y_position in zip(rows, y_positions):
            item_widths = [
                tile_size + (13.0 if event.get("kind") == "thunder_symbol"
                            and event.get("probability") is not None else 0.0)
                for event in row_events
            ]
            total_width = sum(item_widths) + gap_px * (len(row_events) - 1)
            cursor = day_center_px - total_width / 2.0

            for event, item_width in zip(row_events, item_widths):
                tile_center_px = cursor + tile_size / 2.0
                tile_center_x = ax.transData.inverted().transform(
                    (tile_center_px, ax.transData.transform((day_center_x, y_position))[1])
                )[0]
                asset_key = warning_symbol_asset(event)

                register_svg_overlay(
                    ax, tile_center_x, y_position, asset_key,
                    width_px=tile_size, height_px=tile_size,
                )

                if event.get("kind") == "thunder_symbol":
                    probability = as_finite_float(event.get("probability", np.nan))
                    if math.isfinite(probability):
                        ax.annotate(
                            f"{probability:.0f}%",
                            xy=(tile_center_x, y_position),
                            xycoords=ax.get_xaxis_transform(),
                            xytext=(tile_size * 0.38, 0),
                            textcoords="offset points",
                            ha="left", va="center",
                            fontsize=5.1, fontweight="semibold",
                            color="#42566D", clip_on=True, zorder=8,
                        )
                cursor += item_width + gap_px


def warning_symbol_kind(event: dict) -> str:
    return {
        "heat": "heat",
        "frost": "frost",
        "wind": "wind",
        "rain": "heavy_rain",
        "snow": "heavy_snow",
        "ice": "ice",
        "thunder_symbol": "thunder",
    }[event["kind"]]

def style_compact_axis(ax, ylabel: str | None = None) -> None:
    """Einheitliches, zurückhaltendes Styling für die kleinen Datenachsen."""
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", color="#E5E9EF", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BFC8D2")
    ax.spines["bottom"].set_color("#BFC8D2")
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(
        axis="y", labelsize=7.0, colors=COLORS["text"],
        length=2.5, width=0.6, pad=2,
    )
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.yaxis.set_major_locator(MaxNLocator(3))
    if ylabel:
        ax.set_ylabel(
            ylabel, fontsize=7.2, color=COLORS["text"], labelpad=4
        )


def style_band_axis(ax) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)


def draw_group_header(ax, title: str, explanation: str) -> None:
    """Überschrift und Bedeutung der Prozentwerte in eigener Kopfzeile."""
    ax.set_axis_off()
    ax.text(
        0.0, 0.50, title,
        transform=ax.transAxes,
        ha="left", va="center",
        fontsize=9.6, fontweight="semibold",
        color=COLORS["text"],
    )
    ax.text(
        1.0, 0.50, explanation,
        transform=ax.transAxes,
        ha="right", va="center",
        fontsize=7.3, fontweight="medium",
        color="#3D526B",
    )


def draw_legend_band(ax, handles: list) -> None:
    """Legende außerhalb der Datenflächen; kann keine Werte überdecken."""
    ax.set_axis_off()
    if not handles:
        return
    legend = ax.legend(
        handles=handles,
        loc="center left",
        ncol=len(handles),
        mode="expand",
        bbox_to_anchor=(0.01, 0.0, 0.98, 1.0),
        frameon=False,
        fontsize=6.8,
        handlelength=1.25,
        handletextpad=0.34,
        columnspacing=0.72,
        borderaxespad=0,
        labelspacing=0.2,
    )
    if legend:
        for item in legend.get_texts():
            item.set_color(COLORS["text"])


def draw_percent_row(
    ax,
    daily: pd.DataFrame,
    values_by_day: dict[pd.Timestamp, float],
    color: str,
) -> None:
    """Prozentangaben stehen in einem eigenen, durchgehenden Tagesband."""
    style_band_axis(ax)
    if daily.empty or not values_by_day:
        return

    centers = pd.DatetimeIndex(daily["center"]).tz_convert(LOCAL_TZ)
    for center, day_start in zip(centers, daily["day_start"]):
        day_key = pd.Timestamp(day_start).floor("D")
        value = values_by_day.get(day_key)
        if value is None:
            continue
        ax.text(
            center, 0.50, f"{value:.0f}%",
            transform=ax.get_xaxis_transform(),
            ha="center", va="center",
            fontsize=7.6, fontweight="semibold",
            color=color, clip_on=False,
        )


def draw_daily_bars(
    ax,
    daily: pd.DataFrame,
    *,
    ylabel: str,
    bar_color: str | None = None,
    phase_columns: list[tuple[str, str]] | None = None,
) -> None:
    """Tagesbalken und Tageswerte – ohne kumulierte Linien oder Legenden."""
    style_compact_axis(ax, ylabel)
    if daily.empty:
        ax.text(
            0.5, 0.5, "Keine vollständigen Tageswerte verfügbar",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=7.5, color=COLORS["muted"],
        )
        return

    centers = pd.DatetimeIndex(daily["center"]).tz_convert(LOCAL_TZ)
    positions = mdates.date2num(centers.to_pydatetime())
    forecast = np.nan_to_num(
        daily["forecast"].to_numpy(dtype=float),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    bar_positions = positions
    bar_width = 0.285

    if phase_columns:
        bottom = np.zeros(len(daily), dtype=float)
        for column, phase in phase_columns:
            values = np.nan_to_num(
                daily[column].to_numpy(dtype=float),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            if not np.any(values > 0.005):
                continue
            ax.bar(
                bar_positions, values, width=bar_width, bottom=bottom,
                color=PHASE_COLORS[phase], alpha=1.0,
                edgecolor="#FFFFFF", linewidth=0.32,
                zorder=3, align="center",
            )
            bottom += values
    else:
        ax.bar(
            bar_positions, forecast, width=bar_width,
            color=bar_color, alpha=0.92,
            edgecolor="#FFFFFF", linewidth=0.35,
            zorder=3, align="center",
        )

    maximum = max(0.5, float(np.max(forecast)) if len(forecast) else 0.5)
    upper = maximum * 1.38
    ax.set_ylim(0, upper)

    # Tageswerte sitzen oberhalb der jeweiligen Balken. Die kumulierten
    # Kurven sind in einem separaten, darunterliegenden Diagramm.
    for x_value, amount in zip(bar_positions, forecast):
        if amount <= 0.05:
            continue
        ax.annotate(
            f"{amount:.1f}".replace(".", ","),
            (x_value, float(amount)),
            xytext=(0, 2.5), textcoords="offset points",
            ha="center", va="bottom",
            fontsize=6.9, fontweight="semibold",
            color="#25364A", annotation_clip=True,
            zorder=5,
        )


def cumulative_normal_values(daily: pd.DataFrame) -> tuple[np.ndarray, bool]:
    normal = daily["normal"].to_numpy(dtype=float)
    available = np.isfinite(normal)
    if not available.any():
        return np.full(len(normal) + 1, np.nan, dtype=float), False

    cumulative = np.full(len(normal) + 1, np.nan, dtype=float)
    running = 0.0
    cumulative[0] = 0.0 if available[0] else np.nan
    for index, value in enumerate(normal):
        if available[index]:
            running += float(value)
            cumulative[index + 1] = running
        else:
            cumulative[index + 1] = np.nan
    return cumulative, True


def draw_cumulative_lines(
    ax,
    daily: pd.DataFrame,
    *,
    unit: str,
    forecast_color: str,
    normal_color: str,
) -> list:
    """Kumulierte Prognose und Mittelwertlinie in einer eigenen Achse."""
    style_compact_axis(ax, f"Σ {unit}")
    if daily.empty:
        return []

    day_starts = pd.DatetimeIndex(daily["day_start"])
    day_ends = pd.DatetimeIndex(daily["day_end"])
    x_values = pd.DatetimeIndex([day_starts[0]] + list(day_ends))
    if x_values.tz is None:
        x_values = x_values.tz_localize("UTC")
    x_values = x_values.tz_convert(LOCAL_TZ)

    forecast = np.nan_to_num(
        daily["forecast"].to_numpy(dtype=float),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    forecast_cumulative = np.concatenate(([0.0], np.cumsum(forecast)))
    ax.plot(
        x_values, forecast_cumulative,
        color=forecast_color, linewidth=1.9,
        marker="o", markersize=2.6, markeredgewidth=0,
        zorder=3,
    )

    normal_cumulative, has_normal = cumulative_normal_values(daily)
    handles = [Line2D(
        [0], [0], color=forecast_color, linewidth=1.9,
        marker="o", markersize=2.6, label="Kumulierte Menge",
    )]
    if has_normal:
        ax.plot(
            x_values, normal_cumulative,
            color=normal_color, linewidth=1.55,
            linestyle=(0, (4, 2)),
            marker="o", markersize=2.2, markeredgewidth=0,
            zorder=2,
        )
        handles.append(Line2D(
            [0], [0], color=normal_color, linewidth=1.55,
            linestyle=(0, (4, 2)), marker="o", markersize=2.2,
            label="Langjähriges Mittel",
        ))

    max_forecast = float(np.nanmax(forecast_cumulative)) if len(forecast_cumulative) else 0.0
    finite_normal = normal_cumulative[np.isfinite(normal_cumulative)]
    max_normal = float(np.nanmax(finite_normal)) if len(finite_normal) else 0.0
    ymax = max(max_forecast, max_normal, 1.0)
    ax.set_ylim(0, ymax * 1.16)
    ax.yaxis.set_major_locator(MaxNLocator(3))
    return handles


def format_decimal(value: float) -> str:
    """Deutsche Dezimaldarstellung für kompakte Summenangaben."""
    return f"{value:.1f}".replace(".", ",")


def cumulative_summary_text(daily: pd.DataFrame, unit: str) -> str:
    """Gesamtsumme und Vergleich zum Mittel auf identischer Tagesbasis.

    Die Prozentzahl vergleicht nur Tage, für die sowohl Prognose als auch
    langjähriges Mittel vorliegen. Bei unvollständiger Klimareferenz wird
    die Zahl der Vergleichstage ausdrücklich ergänzt.
    """
    if daily.empty or "forecast" not in daily.columns:
        return "Kumulierte Summe: keine vollständigen Tageswerte"

    forecast = daily["forecast"].to_numpy(dtype=float)
    forecast_valid = np.isfinite(forecast)
    if not forecast_valid.any():
        return "Kumulierte Summe: keine vollständigen Tageswerte"

    forecast_total = float(np.sum(forecast[forecast_valid]))
    total_days = int(forecast_valid.sum())

    if "normal" not in daily.columns:
        return f"Kumuliert: {format_decimal(forecast_total)} {unit}  ·  Mittelvergleich nicht verfügbar"

    normal = daily["normal"].to_numpy(dtype=float)
    paired = forecast_valid & np.isfinite(normal)
    compared_days = int(paired.sum())
    if compared_days == 0:
        return f"Kumuliert: {format_decimal(forecast_total)} {unit}  ·  Mittelvergleich nicht verfügbar"

    comparable_forecast = float(np.sum(forecast[paired]))
    normal_total = float(np.sum(normal[paired]))
    if normal_total <= 0.0:
        return f"Kumuliert: {format_decimal(forecast_total)} {unit}  ·  Mittelvergleich nicht verfügbar"

    percentage = comparable_forecast / normal_total * 100.0
    text = (
        f"Kumuliert: {format_decimal(forecast_total)} {unit}"
        f"   ·   {percentage:.0f} % des langjährigen Mittels"
        f" (Mittel: {format_decimal(normal_total)} {unit})"
    )
    if compared_days < total_days:
        text += f"   ·   Vergleich: {compared_days}/{total_days} Tage"
    return text


def draw_cumulative_summary(ax, daily: pd.DataFrame, unit: str) -> None:
    """Zahlen zum Endstand in einer eigenen, kollisionsfreien Zeile."""
    style_band_axis(ax)
    ax.text(
        0.985,
        0.50,
        cumulative_summary_text(daily, unit),
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.0,
        fontweight="semibold",
        color="#34465B",
        clip_on=True,
    )


def present_precipitation_phases(daily: pd.DataFrame) -> list[str]:
    if daily.empty:
        return []
    phase_columns = [
        ("phase_rain", "rain"),
        ("phase_snow", "snow"),
        ("phase_mixed", "mixed"),
        ("phase_freezing", "freezing"),
        ("phase_unknown", "unknown"),
    ]
    present = []
    totals = np.nan_to_num(
        daily["forecast"].to_numpy(dtype=float),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    for column, phase in phase_columns:
        values = np.nan_to_num(
            daily[column].to_numpy(dtype=float),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        # Mindestmenge und Tagesanteil verhindern Legenden für kaum sichtbare
        # Restsegmente; die tatsächlich gezeichnete Menge bleibt unverändert.
        if np.any((values >= 0.25) & (values >= totals * 0.025)):
            present.append(phase)
    return present


def plot_precipitation_group(
    header_ax,
    legend_ax,
    probability_ax,
    bars_ax,
    cumulative_ax,
    summary_ax,
    daily: pd.DataFrame,
    probability_by_day: dict[pd.Timestamp, float],
) -> None:
    draw_group_header(
        header_ax,
        "Niederschlag",
        "% = Wahrscheinlichkeit für Niederschlag",
    )
    style_band_axis(legend_ax)
    style_band_axis(probability_ax)

    phase_columns = [
        ("phase_rain", "rain"),
        ("phase_snow", "snow"),
        ("phase_mixed", "mixed"),
        ("phase_freezing", "freezing"),
        ("phase_unknown", "unknown"),
    ]

    handles = []
    for phase in present_precipitation_phases(daily):
        handles.append(Patch(
            facecolor=PHASE_COLORS[phase], edgecolor="none",
            label=PHASE_LABELS[phase],
        ))

    cumulative_handles = draw_cumulative_lines(
        cumulative_ax, daily, unit="mm",
        forecast_color="#164F78", normal_color="#788A9A",
    )
    handles.extend(cumulative_handles)
    draw_legend_band(legend_ax, handles)
    draw_cumulative_summary(summary_ax, daily, "mm")

    draw_percent_row(
        probability_ax, daily, probability_by_day, color="#174F93"
    )
    draw_daily_bars(
        bars_ax, daily, ylabel="mm/Tag", phase_columns=phase_columns
    )


def plot_sunshine_group(
    header_ax,
    legend_ax,
    relative_ax,
    bars_ax,
    cumulative_ax,
    summary_ax,
    daily: pd.DataFrame,
    relative_by_day: dict[pd.Timestamp, float],
) -> None:
    draw_group_header(
        header_ax,
        "Sonnenschein",
        "% = Anteil am möglichen Sonnenschein (Ausbeute)",
    )
    style_band_axis(legend_ax)
    style_band_axis(relative_ax)
    cumulative_handles = draw_cumulative_lines(
        cumulative_ax, daily, unit="h",
        forecast_color="#B9750A", normal_color="#A9945D",
    )
    draw_legend_band(legend_ax, cumulative_handles)
    draw_cumulative_summary(summary_ax, daily, "h")
    draw_percent_row(relative_ax, daily, relative_by_day, color="#94620C")
    draw_daily_bars(
        bars_ax, daily, ylabel="h/Tag", bar_color="#E2A326"
    )


_original_build_daily_totals = build_daily_totals


def build_daily_totals_with_phases(df, climate_row, parameter):
    daily = _original_build_daily_totals(df, climate_row, parameter)
    if parameter != "RR1c" or daily.empty:
        return daily

    detail_rows = [
        daily_precipitation_detail(df, row.day_start, float(row.forecast))
        for row in daily.itertuples(index=False)
    ]
    return pd.concat(
        [daily, pd.DataFrame(detail_rows, index=daily.index)],
        axis=1,
    )


# -----------------------------------------------------------------------------
# TYPOGRAFIE, ACHSEN UND TAGESFÜHRUNG
# -----------------------------------------------------------------------------


def style_axis(ax, ylabel: str, title: str) -> None:
    ax.set_ylabel(
        ylabel,
        fontsize=8.8,
        color=COLORS["text"],
        labelpad=6,
    )
    ax.set_title(
        title,
        loc="left",
        fontsize=10.2,
        fontweight="semibold",
        color=COLORS["text"],
        pad=5,
    )
    ax.grid(
        axis="y",
        color=COLORS["grid"],
        linewidth=0.55,
        alpha=1.0,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BFC8D2")
    ax.spines["bottom"].set_color("#BFC8D2")
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(
        axis="both",
        labelsize=8.2,
        colors=COLORS["text"],
        length=3.0,
        width=0.7,
        pad=3.5,
    )
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelbottom=False, labeltop=False)


def compact_legend(ax, handles, location="upper right", columns=3) -> None:
    legend = ax.legend(
        handles=handles,
        loc=location,
        ncol=columns,
        frameon=False,
        fontsize=7.6,
        handlelength=1.65,
        handletextpad=0.5,
        columnspacing=1.05,
        labelspacing=0.35,
        borderaxespad=0.35,
    )
    if legend:
        for item in legend.get_texts():
            item.set_color(COLORS["text"])


def add_day_guides(axes, start_local, end_local) -> None:
    first_day = start_local.normalize()
    last_day = end_local.normalize() + pd.DateOffset(days=1)
    days = pd.date_range(start=first_day, end=last_day, freq="D")

    for ax in axes:
        for index in range(len(days) - 1):
            if index % 2 == 0:
                ax.axvspan(
                    days[index],
                    days[index + 1],
                    facecolor=COLORS["day_background"],
                    alpha=0.48,
                    linewidth=0,
                    zorder=0,
                )

        for boundary in days[1:-1]:
            if start_local < boundary < end_local:
                ax.axvline(
                    boundary,
                    color=COLORS["day_boundary"],
                    linewidth=0.65,
                    alpha=0.82,
                    zorder=1.4,
                )


def configure_time_axis(axes, df):
    local_index = df.index.tz_convert(LOCAL_TZ)
    start = local_index.min()
    end = local_index.max()
    axis_start = start.normalize()
    axis_end = end.normalize() + pd.DateOffset(days=1)

    for ax in axes:
        ax.set_xlim(axis_start, axis_end)
        # Die Tagesgrenzen werden separat und exakt auf den Tageswechseln
        # eingezeichnet. Zusätzliche 6-Stunden-Ticks und -Gitterlinien würden
        # die kleinen Prozent- und Legendenzeilen unnötig unruhig machen.
        ax.minorticks_off()
        ax.tick_params(
            axis="x", which="both",
            bottom=False, top=False,
            labelbottom=False, labeltop=False,
            length=0,
        )

    return start, end, axis_start, axis_end


def add_date_header(fig, reference_ax, axis_start, axis_end) -> None:
    # Gleiche Zeitachse und gleiche Tagesbreiten wie in allen vier Panels.
    date_ax = fig.add_axes(
        [0.060, 0.888, 0.865, 0.034],
        sharex=reference_ax,
    )
    date_ax.set_xlim(axis_start, axis_end)
    date_ax.set_ylim(0, 1)
    date_ax.set_axis_off()

    days = pd.date_range(
        start=axis_start,
        end=axis_end - pd.DateOffset(days=1),
        freq="D",
    )
    for day in days:
        next_day = day + pd.DateOffset(days=1)
        center = day + (next_day - day) / 2
        date_ax.text(
            center,
            0.52,
            f"{WEEKDAYS_DE[day.dayofweek]}  {day:%d.%m.}",
            transform=date_ax.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="semibold",
            color=COLORS["text"],
            clip_on=False,
        )

    for boundary in pd.date_range(
        start=axis_start + pd.DateOffset(days=1),
        end=axis_end,
        freq="D",
    ):
        date_ax.axvline(
            boundary,
            color=COLORS["day_boundary"],
            linewidth=0.65,
            alpha=0.82,
        )


def add_temperature_cell(ax, center, y_position, forecast_text, forecast_color):
    if not forecast_text:
        return
    packed = HPacker(
        children=[TextArea(
            forecast_text,
            textprops={
                "fontsize": 7.5,
                "fontweight": "semibold",
                "color": forecast_color,
            },
        )],
        align="baseline",
        pad=0,
        sep=2,
    )
    anchor = AnchoredOffsetbox(
        loc="center",
        child=packed,
        pad=0,
        borderpad=0,
        frameon=False,
        bbox_to_anchor=(
            mdates.date2num(center.to_pydatetime()),
            y_position,
        ),
        bbox_transform=ax.transData,
    )
    ax.add_artist(anchor)


def draw_wind_header(ax, has_normal: bool = False):
    """Kompakte Legende; das Klimamittel erscheint nur bei vorhandener Linie."""
    style_band_axis(ax)
    ax.text(0.0, 0.5, "Wind und Böen", transform=ax.transAxes,
            ha="left", va="center", fontsize=8.2, fontweight="bold",
            color=COLORS["text"])

    # Die Positionen sind fest reserviert und so bemessen, dass auch der
    # längere Klimamitteltext nicht mit Richtung oder Spitzenböen-Einheit kollidiert.
    items = [
        (0.190, "line", COLORS["wind"], "Mittelwind"),
        (0.335, "dash", COLORS["gust"], "Böen"),
        (0.455, "diamond", COLORS["gust"], "Spitzenböe"),
    ]
    if has_normal:
        items.append((0.600, "dash_normal", COLORS["normal"], "Langjähriges Mittel"))
        direction_x = 0.790
    else:
        direction_x = 0.665
    items.append((direction_x, "arrow", COLORS["direction"], "Richtung"))

    for x, marker, color, label in items:
        if marker == "line":
            ax.plot([x, x + 0.022], [0.5, 0.5], transform=ax.transAxes,
                    color=color, linewidth=1.25, clip_on=False)
        elif marker in ("dash", "dash_normal"):
            ax.plot([x, x + 0.022], [0.5, 0.5], transform=ax.transAxes,
                    color=color, linewidth=1.15, linestyle="--", clip_on=False)
        elif marker == "diamond":
            ax.plot([x + 0.008], [0.5], transform=ax.transAxes,
                    marker="D", markersize=3.0, markerfacecolor=color,
                    markeredgecolor="white", markeredgewidth=0.45,
                    linestyle="none", clip_on=False)
        elif marker == "arrow":
            ax.annotate("", xy=(x + 0.022, 0.5), xytext=(x, 0.5),
                        xycoords=ax.transAxes,
                        arrowprops={"arrowstyle": "-|>", "color": color,
                                    "lw": 1.0, "mutation_scale": 6.0})
        ax.text(x + 0.027, 0.5, label, transform=ax.transAxes,
                ha="left", va="center", fontsize=5.7 if marker == "dash_normal" else 6.0,
                color=COLORS["muted"])

    ax.text(0.995, 0.5, "Spitzenböe (km/h)", transform=ax.transAxes,
            ha="right", va="center", fontsize=5.8,
            color=COLORS["muted"])


def draw_daily_gust_values(ax, df):
    """Zeigt Tägliche Spitzenböen in einem eigenen, auf Tagesmitten zentrierten Streifen."""
    style_band_axis(ax)
    if df.empty or "FX1" not in df:
        return

    local_index = df.index.tz_convert(LOCAL_TZ)
    gust = pd.Series(df["FX1"].to_numpy(dtype=float), index=local_index).dropna()
    if gust.empty:
        return

    daily_maxima = gust.groupby(gust.index.normalize()).max()
    for day, value in daily_maxima.items():
        day = pd.Timestamp(day)
        center = day + pd.Timedelta(hours=12)
        ax.text(
            center, 0.5, f"{float(value):.0f}",
            transform=ax.get_xaxis_transform(),
            ha="center", va="center",
            fontsize=6.7, fontweight="bold",
            color=COLORS["gust"],
            clip_on=True,
        )


def clean_wind_plot_artists(ax):
    """Entfernt nur die Tageszahlen/Titel/Legende aus dem Basisplot.

    Die täglichen Höchstwerte stehen jetzt im getrennten Streifen darüber;
    die Böen-Diamanten, Mittelwind-/Böenlinien und Richtungspfeile bleiben
    unverändert an ihren meteorologisch korrekten Positionen.
    """
    for artist in list(ax.texts):
        if isinstance(artist, Annotation) and artist.get_text().strip().isdigit():
            artist.remove()
        elif artist.get_text().strip() == "Wind und Böen":
            artist.remove()
    for child in list(ax.get_children()):
        if isinstance(child, Legend):
            child.remove()


# -----------------------------------------------------------------------------
# SVG-METEOGRAMM MIT FESTER 1046 x 714-ANZEIGEFLÄCHE
# -----------------------------------------------------------------------------


def create_meteogram_svg(
    mosmix_code: str,
    forecasts: dict,
    time_steps: pd.DatetimeIndex,
    issue_time: pd.Timestamp,
    climate_row: pd.Series,
) -> Path:
    render_started = time.perf_counter()
    SVG_ICON_OVERLAYS.clear()
    station = STATIONS[mosmix_code]
    station_name = station["name"]
    # Die Produktions-Stationsliste enthält bereits eindeutige, sichere
    # Der bestehende stationsbezogene Dateiname bleibt erhalten; nur die
    # Endung wird für die scharfe SVG-Ausgabe auf .svg gesetzt.
    source_filename = Path(station["filename"])
    output_file = OUTPUT_DIR / source_filename.with_suffix(".svg").name

    station_details = [station.get("bundesland", "").strip()]
    station_height = station.get("stationshoehe", np.nan)
    if pd.notna(station_height) and np.isfinite(float(station_height)):
        station_details.append(f"{float(station_height):.0f} m")
    station_details = [part for part in station_details if part]
    station_title = (
        f"{station_name} ({', '.join(station_details)})"
        if station_details else station_name
    )

    log(f"Erstelle SVG-Meteogramm für {station_name} ...")
    df = build_dataframe(forecasts, time_steps)
    if df.empty:
        raise RuntimeError(f"Keine Zeitreihendaten für {station_name} vorhanden.")

    daily_temperature = build_daily_temperature(df, climate_row)
    original_daily_temperature_columns = set(daily_temperature.columns)
    # Ältere Produktionsstände liefern nicht zwingend alle drei optionalen
    # Klimavergleichsspalten. Die Temperaturprognose selbst (TX/TN/TG) bleibt
    # davon unabhängig. Fehlende Klimaspalten werden deshalb ausdrücklich
    # als nicht verfügbar ergänzt, statt später einen KeyError auszulösen.
    daily_temperature = daily_temperature.copy()
    for optional_column in ("tx_normal", "tn_normal", "tg_normal"):
        if optional_column not in daily_temperature.columns:
            daily_temperature[optional_column] = np.nan
    for optional_column in (
        "tx_normal_period", "tn_normal_period", "tg_normal_period"
    ):
        if optional_column not in daily_temperature.columns:
            daily_temperature[optional_column] = ""

    missing_climate_columns = [
        name for name in (
            "tx_normal", "tn_normal", "tg_normal",
            "tx_normal_period", "tn_normal_period", "tg_normal_period",
        )
        if name not in original_daily_temperature_columns
    ]
    if missing_climate_columns:
        log(
            "Hinweis: Nicht alle Temperatur-Klimavergleichsspalten sind im "
            "Produktionsmodul vorhanden; fehlende Vergleiche werden "
            "ausgelassen: " + ", ".join(missing_climate_columns)
        )

    daily_rain = build_daily_totals(df, climate_row, "RR1c")
    daily_sun = build_daily_sunshine(df, climate_row)

    # Zusätzliche Temperaturen in Kelvin werden nur im lokalen DataFrame
    # umgerechnet; die produktive Parser-/Produktionsdatei bleibt unverändert.
    if "T5cm" in df:
        df["T5cm"] = df["T5cm"] - 273.15

    warning_events = build_warning_events(df, daily_temperature, daily_rain)
    precipitation_probability_parameter = choose_precipitation_probability_parameter(df)
    precipitation_probability_by_day = daily_24h_percentages(
        df,
        precipitation_probability_parameter,
    )
    sunshine_relative_by_day = daily_24h_percentages(
        df,
        SUNSHINE_RELATIVE_PARAMETER,
    )

    log(
        "24h-Niederschlagswahrscheinlichkeit: "
        f"{len(precipitation_probability_by_day)} Tageswerte"
        + (
            f" ({precipitation_probability_parameter})"
            if precipitation_probability_parameter
            else " (nicht im Lauf vorhanden)"
        )
    )
    log(
        "Relative 24h-Sonnenscheindauer: "
        f"{len(sunshine_relative_by_day)} Tageswerte"
        + (
            f" ({SUNSHINE_RELATIVE_PARAMETER})"
            if sunshine_relative_by_day
            else " (nicht im Lauf vorhanden)"
        )
    )
    log(f"Gefahrenhinweise: {len(warning_events)} gruppierte Ereignisse")
    log(
        f"Wetterbereich: 3 Symbole pro lokalem Tag; "
        f"Hinweiszeilen maximal {required_warning_rows(warning_events)}"
    )
    weather_available = sum(
        value is not None and math.isfinite(float(value))
        for value in forecasts.get("ww", [])
    )
    cloud_parameter = "Neff" if "Neff" in forecasts else ("N" if "N" in forecasts else None)
    cloud_available = sum(
        value is not None and math.isfinite(float(value))
        for value in forecasts.get(cloud_parameter, [])
    ) if cloud_parameter else 0
    log(
        f"Wetterverlauf: ww {weather_available}/{len(time_steps)}; "
        f"Bewölkung {cloud_parameter or 'nicht vorhanden'} "
        f"{cloud_available}/{len(time_steps)}"
    )

    start_local = df.index.min().tz_convert(LOCAL_TZ)
    end_local = df.index.max().tz_convert(LOCAL_TZ)
    issue_local = issue_time.tz_convert(LOCAL_TZ)

    rain_total = float(daily_rain["forecast"].sum()) if not daily_rain.empty else np.nan
    sun_total = float(daily_sun["forecast"].sum()) if not daily_sun.empty else np.nan
    rain_text = f"{rain_total:.1f} mm" if np.isfinite(rain_total) else "n. v."
    sun_text = f"{sun_total:.1f} h" if np.isfinite(sun_total) else "n. v."

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.labelsize": 8.8,
        "axes.titlesize": 10.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "svg.fonttype": "none",       # Text bleibt im SVG Text, keine Glyph-Pfade.
        "svg.hashsalt": f"mosmix-svg-production-{mosmix_code}",
        "path.simplify": True,
        "path.simplify_threshold": 0.25,
        "savefig.dpi": DPI,
    })

    # Die Warnhinweisfläche wird nicht pauschal für sieben Symbole reserviert.
    # Sie wächst nur mit der tatsächlich benötigten Zeilenzahl des am stärksten
    # belegten Tages. Ohne Warnungen bleibt lediglich eine schmale Hinweiszeile.
    warning_rows = required_warning_rows(warning_events)
    weather_header_height = 0.22
    weather_status_height = 0.72
    weather_alert_height = (
        0.42 if warning_rows == 0
        else warning_rows * 0.56 + max(0, warning_rows - 1) * 0.06
    )
    weather_section_height = (
        weather_header_height + weather_status_height + weather_alert_height
    )

    fig = plt.figure(figsize=FIGURE_SIZE, dpi=DPI)
    outer_grid = fig.add_gridspec(
        5,
        1,
        # Mehr Raum für Temperaturkurve und TX/TT/TN-Tageswerte. Der
        # Wetterbereich ist dynamisch kompakt statt für drei Hinweisreihen
        # dauerhaft in voller Höhe reserviert.
        height_ratios=[3.55, weather_section_height, 2.68, 2.36, 1.85],
        hspace=0.135,
        left=0.060,
        right=0.940,
        top=0.858,
        bottom=0.073,
    )

    temperature_grid = outer_grid[0].subgridspec(
        2, 1, height_ratios=[4.10, 1.50], hspace=0.035
    )
    temperature_ax = fig.add_subplot(temperature_grid[0])
    temperature_values_ax = fig.add_subplot(
        temperature_grid[1], sharex=temperature_ax
    )

    # Eigener, in seiner Höhe bedarfsgerecht bemessener Wetterbereich:
    # Wetterverlauf plus kompakte Tageshinweise.
    weather_grid = outer_grid[1].subgridspec(
        3, 1,
        height_ratios=[weather_header_height, weather_status_height, weather_alert_height],
        hspace=0.018,
    )
    weather_header_ax = fig.add_subplot(weather_grid[0], sharex=temperature_ax)
    weather_status_ax = fig.add_subplot(weather_grid[1], sharex=temperature_ax)
    weather_alert_ax = fig.add_subplot(weather_grid[2], sharex=temperature_ax)

    # Niederschlag: Legende, Wahrscheinlichkeit, Tagesbalken und kumulierte
    # Linien erhalten jeweils eigene, voneinander getrennte Zeilen.
    precipitation_grid = outer_grid[2].subgridspec(
        6, 1,
        height_ratios=[0.18, 0.17, 0.26, 0.98, 0.78, 0.24],
        hspace=0.075,
    )
    precipitation_header_ax = fig.add_subplot(precipitation_grid[0], sharex=temperature_ax)
    precipitation_legend_ax = fig.add_subplot(precipitation_grid[1], sharex=temperature_ax)
    precipitation_probability_ax = fig.add_subplot(precipitation_grid[2], sharex=temperature_ax)
    precipitation_bars_ax = fig.add_subplot(precipitation_grid[3], sharex=temperature_ax)
    precipitation_cumulative_ax = fig.add_subplot(precipitation_grid[4], sharex=temperature_ax)
    precipitation_summary_ax = fig.add_subplot(precipitation_grid[5], sharex=temperature_ax)

    # Sonnenschein folgt demselben Raster. Der Prozentwert steht in einer
    # separaten Tageszeile, nicht zwischen Stunden- oder Balkenbeschriftungen.
    sunshine_grid = outer_grid[3].subgridspec(
        6, 1,
        height_ratios=[0.18, 0.17, 0.26, 0.98, 0.78, 0.24],
        hspace=0.075,
    )
    sunshine_header_ax = fig.add_subplot(sunshine_grid[0], sharex=temperature_ax)
    sunshine_legend_ax = fig.add_subplot(sunshine_grid[1], sharex=temperature_ax)
    sunshine_relative_ax = fig.add_subplot(sunshine_grid[2], sharex=temperature_ax)
    sunshine_bars_ax = fig.add_subplot(sunshine_grid[3], sharex=temperature_ax)
    sunshine_cumulative_ax = fig.add_subplot(sunshine_grid[4], sharex=temperature_ax)
    sunshine_summary_ax = fig.add_subplot(sunshine_grid[5], sharex=temperature_ax)

    wind_grid = outer_grid[4].subgridspec(
        3, 1, height_ratios=[0.22, 0.23, 1.49], hspace=0.015
    )
    wind_header_ax = fig.add_subplot(wind_grid[0], sharex=temperature_ax)
    wind_daily_gust_ax = fig.add_subplot(wind_grid[1], sharex=temperature_ax)
    wind_ax = fig.add_subplot(wind_grid[2], sharex=temperature_ax)

    data_axes = [
        temperature_ax, temperature_values_ax,
        weather_status_ax, weather_alert_ax,
        precipitation_probability_ax, precipitation_bars_ax,
        precipitation_cumulative_ax,
        sunshine_relative_ax, sunshine_bars_ax, sunshine_cumulative_ax,
        wind_daily_gust_ax, wind_ax,
    ]
    all_axes = data_axes + [
        weather_header_ax, wind_header_ax,
        precipitation_header_ax, precipitation_legend_ax, precipitation_summary_ax,
        sunshine_header_ax, sunshine_legend_ax, sunshine_summary_ax,
    ]

    fig.patch.set_facecolor("#FFFFFF")
    for ax in all_axes:
        ax.set_facecolor("#FFFFFF")

    start_local, end_local, axis_start, axis_end = configure_time_axis(data_axes, df)
    add_day_guides(data_axes, start_local, end_local)

    has_levelled_warning = any(
        event.get("level") in WARNING_COLORS for event in warning_events
    )
    draw_weather_header(
        weather_header_ax,
        show_warning_legend=has_levelled_warning,
    )
    draw_weather_timeline(weather_status_ax, df)
    draw_alert_timeline(weather_alert_ax, warning_events)

    plot_temperature(
        temperature_ax,
        temperature_values_ax,
        df,
        climate_row,
        daily_temperature,
    )
    plot_precipitation_group(
        precipitation_header_ax,
        precipitation_legend_ax,
        precipitation_probability_ax,
        precipitation_bars_ax,
        precipitation_cumulative_ax,
        precipitation_summary_ax,
        daily_rain,
        precipitation_probability_by_day,
    )
    plot_sunshine_group(
        sunshine_header_ax,
        sunshine_legend_ax,
        sunshine_relative_ax,
        sunshine_bars_ax,
        sunshine_cumulative_ax,
        sunshine_summary_ax,
        daily_sun,
        sunshine_relative_by_day,
    )
    plot_wind(wind_ax, df, climate_row)
    # Das langjährige Mittel wird in der Legende nur genannt, wenn der
    # Basisplot tatsächlich eine gültige Klimamittellinie erzeugt hat.
    has_wind_normal = any(
        "Spitzenböe" in (line.get_label() or "")
        and not (line.get_label() or "").startswith("_")
        for line in wind_ax.lines
    )
    clean_wind_plot_artists(wind_ax)
    draw_wind_header(wind_header_ax, has_normal=has_wind_normal)
    draw_daily_gust_values(wind_daily_gust_ax, df)

    # Die Datenlinien bleiben vektorbasiert. Leichte Verstärkung nur für
    # zentrale Prognoselinien; Hilfslinien und Klimamittel bleiben zurückhaltend.
    for line in temperature_ax.lines:
        label = (line.get_label() or "").casefold()
        if label == "temperatur":
            line.set_linewidth(2.15)
    for line in wind_ax.lines:
        label = (line.get_label() or "").casefold()
        if label == "mittelwind":
            line.set_linewidth(1.95)
        elif label == "windböen":
            line.set_linewidth(1.75)

    # Die Legende im Windpanel verwendet im Produktionsplot einen eigenen
    # Aufruf. Ihre Schrift wird auf die gemeinsame, besser lesbare Größe gesetzt.
    for legend in wind_ax.get_children():
        if isinstance(legend, Legend):
            for label in legend.get_texts():
                label.set_fontsize(7.6)
                label.set_color(COLORS["text"])

    fig.suptitle(
        f"MOSMIX  |  {station_title}",
        x=0.060,
        y=0.986,
        ha="left",
        fontsize=14.2,
        fontweight="bold",
        color="#1F3045",
    )

    subtitle = (
        f"Lauf {issue_local:%d.%m.%Y %H:%M} Uhr  ·  "
        f"Prognose {start_local:%d.%m. %H:%M} bis {end_local:%d.%m.%Y %H:%M} Uhr  ·  "
        f"Niederschlag {rain_text}  ·  Sonnenschein {sun_text}"
    )
    fig.text(
        0.061,
        0.943,
        subtitle,
        fontsize=9.2,
        fontweight="medium",
        color="#46566B",
    )

    add_date_header(fig, temperature_ax, axis_start, axis_end)

    period_codes = set()
    if not daily_temperature.empty:
        for value_column, period_column in (
            ("tx_normal", "tx_normal_period"),
            ("tn_normal", "tn_normal_period"),
            ("tg_normal", "tg_normal_period"),
        ):
            available = np.isfinite(
                daily_temperature[value_column].to_numpy(dtype=float)
            )
            if not available.any():
                continue
            values = (
                daily_temperature.loc[available, period_column]
                .astype(str)
                .str.strip()
            )
            if "1991-2020" in set(values):
                period_codes.add("M = Mittel 1991–2020")
            if "2001-2020" in set(values):
                period_codes.add("S = Stationsmittel 2001–2020")

    footer_parts = ["DWD MOSMIX"]
    if period_codes:
        footer_parts.extend(sorted(period_codes))
    footer_parts.append("Tagessummen auf UTC-Basis")
    fig.text(
        0.965,
        0.018,
        "  ·  ".join(footer_parts),
        ha="right",
        fontsize=7.8,
        color="#657487",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_file,
        format="svg",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
        transparent=False,
        metadata={
            "Title": f"MOSMIX-Meteogramm {station_name}",
            "Creator": "MOSMIX Meteogram",
            "Description": "Stationsbezogen; 1046 x 714 px; drei regelmäßige Wetterzustands-Symbole pro lokalem Tag; bedarfsgerecht kompakter Hinweisbereich; Warnstufen Markant, Heftig und Extrem; Frosthinweise nach TN; separate Spitzenböen-Zeile; eingebettete SVG-Wettersymbole; DWD MOSMIX",
        },
    )

    # Eigenständige Wettersymbole und Warnpiktogramme als scharfe, eingebettete
    # Vektor-SVGs einfügen. Die Texte und Diagrammlinien bleiben Matplotlib-SVG.
    overlay_count = append_svg_icon_overlays(fig, output_file)
    plt.close(fig)

    # Matplotlib schreibt SVG-Längen standardmäßig in pt. Die Darstellung wird
    # hier auf dieselben intrinsischen CSS-Pixelmaße wie ProfiWetter festgelegt.
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    tree = ET.parse(output_file)
    root = tree.getroot()
    view_box = root.get("viewBox")
    if not view_box:
        raise RuntimeError("Matplotlib-SVG besitzt kein viewBox-Attribut.")
    root.set("width", f"{SVG_WIDTH_PX}px")
    root.set("height", f"{SVG_HEIGHT_PX}px")
    root.set("preserveAspectRatio", "xMidYMid meet")
    tree.write(output_file, encoding="utf-8", xml_declaration=True)

    # SVG-Qualitätskontrolle: richtige Maße, Textobjekte statt gerasterter
    # Schrift und eine nichtleere Grafik.
    check_tree = ET.parse(output_file)
    check_root = check_tree.getroot()
    if check_root.get("width") != f"{SVG_WIDTH_PX}px":
        raise RuntimeError("SVG-Breite entspricht nicht 1046 px.")
    if check_root.get("height") != f"{SVG_HEIGHT_PX}px":
        raise RuntimeError("SVG-Höhe entspricht nicht 714 px.")
    text_elements = [
        node for node in check_root.iter()
        if node.tag.rsplit("}", 1)[-1] == "text"
    ]
    if not text_elements:
        raise RuntimeError(
            "SVG enthält keine Textobjekte. Prüfe svg.fonttype='none'."
        )
    if output_file.stat().st_size < 10_000:
        raise RuntimeError("SVG-Datei ist unerwartet klein oder unvollständig.")

    log(f"SVG gespeichert: {output_file}")
    log(f"SVG-Größe: {SVG_WIDTH_PX} x {SVG_HEIGHT_PX} px")
    log(f"SVG-Textobjekte: {len(text_elements)}")
    log(f"Eingebettete Vektorsymbole: {overlay_count}")
    log(f"Niederschlagstage: {len(daily_rain)}")
    log(f"Sonnenscheintage: {len(daily_sun)}")
    log(f"Gefahrenhinweise: {len(warning_events)}")
    log(f"Reine Zeichen-/SVG-Zeit: {time.perf_counter() - render_started:.2f} Sekunden")
    return output_file




# -----------------------------------------------------------------------------
# V14-DARSTELLUNG ALS PRODUKTIONSIMPLEMENTIERUNG
# -----------------------------------------------------------------------------
# Die erweiterten MOSMIX-Parameter und Renderer werden direkt in diesem Modul
# verwendet. Es gibt keine Import-Abhängigkeit auf das Produktionsskript.
PARAMETERS.update(ADDITIONAL_PARAMETERS)
parse_placemark = parse_placemark_extended
build_daily_totals = build_daily_totals_with_phases
create_meteogram = create_meteogram_svg


# ============================================================
# HAUPTPROGRAMM
# ============================================================

def main() -> None:
    started = time.perf_counter()
    phase_started = started

    log("\n" + "=" * 76)
    log("MOSMIX-METEOGRAMME – SVG-PRODUKTION MIT WETTERVERLAUF UND HINWEISEN")
    log("=" * 76)

    stations = load_station_data()
    STATIONS.clear()
    STATIONS.update(stations)
    station_load_seconds = time.perf_counter() - phase_started

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Stationsliste: {len(stations)} Stationen")
    log(f"Ausgabeordner: {OUTPUT_DIR}")
    log(f"Zeit Stationsliste: {station_load_seconds:.2f} Sekunden")

    phase_started = time.perf_counter()
    climate_rows = load_climate_data()
    climate_seconds = time.perf_counter() - phase_started

    phase_started = time.perf_counter()
    kmz_bytes, source_filename = download_mosmix()
    download_seconds = time.perf_counter() - phase_started

    phase_started = time.perf_counter()
    issue_time, time_steps, kml_filename = parse_mosmix_metadata(kmz_bytes)

    filename_stamp = MOSMIX_RUN_PATTERN.search(source_filename)
    if filename_stamp:
        file_run_time = pd.to_datetime(
            filename_stamp.group(1),
            format="%Y%m%d%H",
            utc=True,
        )
        if (
            issue_time < file_run_time
            or issue_time >= file_run_time + pd.Timedelta(hours=1)
        ):
            log(
                "Hinweis: Der IssueTime-Zeitstempel liegt außerhalb der "
                "in der DWD-Datei bezeichneten Laufstunde. "
                "Maßgeblich für die Auswahl war die neueste datierte DWD-Datei."
            )

    station_forecasts = extract_station_forecasts(
        kmz_bytes,
        kml_filename,
        time_steps,
    )
    extraction_seconds = time.perf_counter() - phase_started
    del kmz_bytes

    available_stations = [
        (code, station)
        for code, station in STATIONS.items()
        if code in station_forecasts
    ]
    if not available_stations:
        raise RuntimeError(
            "Keine Stationsprognosen konnten aus der MOSMIX-Datei gelesen werden."
        )

    log("-" * 76)
    log(f"DWD-Datei: {source_filename}")
    log(f"MOSMIX-Lauf: {issue_time:%d.%m.%Y %H:%M} UTC")
    log(f"Prognosezeitpunkte: {len(time_steps)}")
    log(
        f"Stationsauslesung: {len(available_stations)} von "
        f"{len(stations)} Stationen"
    )
    log(f"Zeit Klimadaten: {climate_seconds:.2f} Sekunden")
    log(f"Zeit MOSMIX-Download: {download_seconds:.2f} Sekunden")
    log(f"Zeit Metadaten/Stationsauslesung: {extraction_seconds:.2f} Sekunden")
    log("-" * 76)

    render_started = time.perf_counter()
    station_times: list[float] = []
    failures: list[tuple[str, str, str]] = []

    for number, (mosmix_code, station) in enumerate(available_stations, start=1):
        station_started = time.perf_counter()
        log(
            f"[{number}/{len(available_stations)}] "
            f"{station['name']} ({mosmix_code}) ..."
        )
        try:
            climate_row = climate_rows.get(mosmix_code, pd.Series(dtype=str))
            output_file = create_meteogram_svg(
                mosmix_code,
                station_forecasts[mosmix_code],
                time_steps,
                issue_time,
                climate_row,
            )
            elapsed = time.perf_counter() - station_started
            station_times.append(elapsed)
            average = float(np.mean(station_times)) if station_times else elapsed
            log(
                f"    Fertig: {output_file.name} | {elapsed:.2f} s "
                f"(Durchschnitt {average:.2f} s/Station)"
            )
        except Exception as exc:
            elapsed = time.perf_counter() - station_started
            failures.append((mosmix_code, station.get("name", ""), repr(exc)))
            log(
                f"    FEHLER nach {elapsed:.2f} s: "
                f"{type(exc).__name__}: {exc}"
            )
            continue

    render_seconds = time.perf_counter() - render_started
    total_seconds = time.perf_counter() - started

    log("\n" + "=" * 76)
    log("MOSMIX-METEOGRAMM-PRODUKTION ABGESCHLOSSEN")
    log(f"Erfolgreich erstellt: {len(station_times)}/{len(available_stations)}")
    log(f"Fehlgeschlagen: {len(failures)}")
    if station_times:
        log(f"Diagrammerstellung: {render_seconds / 60:.1f} Minuten")
        log(f"Durchschnitt je Diagramm: {np.mean(station_times):.2f} Sekunden")
        log(f"Median je Diagramm: {np.median(station_times):.2f} Sekunden")
        log(f"Langsamstes Diagramm: {max(station_times):.2f} Sekunden")
    log(
        f"DWD-Download + Einlesen: "
        f"{download_seconds + extraction_seconds:.1f} Sekunden"
    )
    log(
        f"Gesamtlaufzeit: {total_seconds / 60:.1f} Minuten "
        f"({total_seconds:.1f} Sekunden)"
    )
    log(f"SVG-Ausgabeordner: {OUTPUT_DIR}")
    if failures:
        log("\nFehlerhafte Stationen:")
        for code, name, error in failures:
            log(f"  {name} ({code}): {error}")
    log("=" * 76)

    if failures:
        raise RuntimeError(
            f"{len(failures)} von {len(available_stations)} "
            "Stationsdiagrammen fehlgeschlagen. Siehe Fehlerliste oberhalb."
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log("")
        log(f"FEHLER: {exc}")
        raise
