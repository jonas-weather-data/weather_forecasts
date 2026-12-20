#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MOSMIX-L-Meteogramme für alle Stationen aus stationsdaten.csv.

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
    models/mosmix/output/meteogramme/mosmix_meteogramm_<stationsname>_<mosmix_code>.png

Installation:
    pip install requests pandas numpy matplotlib
"""

from __future__ import annotations

import math
import re
import time
import zipfile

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


# ============================================================
# HAUPTPROGRAMM
# ============================================================

def main() -> None:
    run_started = time.perf_counter()
    phase_started = run_started

    log("")
    log("=" * 72)
    log("MOSMIX METEOGRAMME – STATIONSBEZOGENE KLIMAMITTEL")
    log("=" * 72)

    STATIONS.update(load_station_data())
    log(f"Zeit Stationsliste: {time.perf_counter() - phase_started:.1f} s")

    phase_started = time.perf_counter()
    climate_rows = load_climate_data()
    log(f"Zeit Klimadaten: {time.perf_counter() - phase_started:.1f} s")

    phase_started = time.perf_counter()
    kmz_bytes, source_filename = download_mosmix()
    log(f"Zeit MOSMIX-Download: {time.perf_counter() - phase_started:.1f} s")

    phase_started = time.perf_counter()
    issue_time, time_steps, kml_filename = parse_mosmix_metadata(kmz_bytes)

    filename_stamp = MOSMIX_RUN_PATTERN.search(source_filename)
    if filename_stamp:
        file_run_time = pd.to_datetime(
            filename_stamp.group(1),
            format="%Y%m%d%H",
            utc=True,
        )
        if issue_time < file_run_time or issue_time >= file_run_time + pd.Timedelta(hours=1):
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
    log(f"Zeit Metadaten und Stationsauslesung: {extraction_seconds:.1f} s")

    # Die KMZ-Daten werden nach dem Parsen nicht mehr benötigt.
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

    log("")
    log(
        f"Erstelle {len(available_stations)} von {len(STATIONS)} "
        "möglichen Stationsdiagrammen ..."
    )

    render_started = time.perf_counter()
    station_times = []

    for number, (mosmix_code, station) in enumerate(available_stations, start=1):
        station_started = time.perf_counter()

        log(
            f"[{number}/{len(available_stations)}] {station['name']} "
            f"({station.get('bundesland', '')}) ..."
        )

        create_meteogram(
            mosmix_code,
            station_forecasts[mosmix_code],
            time_steps,
            issue_time,
            climate_rows[mosmix_code],
        )

        elapsed = time.perf_counter() - station_started
        station_times.append(elapsed)

        log(
            f"    Fertig in {elapsed:.2f} s "
            f"(Durchschnitt bisher: {np.mean(station_times):.2f} s/Station)."
        )

    render_seconds = time.perf_counter() - render_started
    total_seconds = time.perf_counter() - run_started

    log("")
    log("=" * 72)
    if len(available_stations) == len(STATIONS):
        log("ALLE METEOGRAMME ERFOLGREICH ERSTELLT")
    else:
        log("WARNUNG: NICHT ALLE STATIONEN KONNTEN ERZEUGT WERDEN")

    log(
        f"Diagramme erstellt: {len(available_stations)}/{len(STATIONS)}"
    )
    log(f"DWD-Datei: {source_filename}")
    log(f"Diagrammerstellung: {render_seconds / 60:.1f} min")
    log(f"Durchschnitt je Diagramm: {np.mean(station_times):.2f} s")
    log(f"Gesamtlaufzeit: {total_seconds / 60:.1f} min")
    log("=" * 72)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log("")
        log(f"FEHLER: {exc}")
        raise
