#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""JONAS – erste eigenständige Multi-Modell-Prognose.

Ablauf
-----
1. Liest die bestehenden Stationsprognosen der elf Modelle aus deren Archiven.
2. Wählt je Modell und Prognosetag den neuesten verfügbaren Modelllauf.
3. Lernt aus dem bestehenden DWD-Modellvergleich einfache, regularisierte
   stations-/bundeslandbezogene Bias-Korrekturen und Modellgewichte.
4. Berechnet je DWD-Station, Parameter und Prognosetag einen JONAS-Wert sowie
   einen vorläufigen Unsicherheitsbereich.
5. Berechnet Bundesland- und Deutschlandmittel aus den Stationswerten.
6. Erzeugt Deutschlandkarten im identischen Farbschema und Kartenlayout wie
   die vorhandenen Modellkarten sowie Stationsmeteogramme mit allen Modellen,
   JONAS und Unsicherheitsband.

Erwarteter Ablageort im Repository
----------------------------------
    analysis/jonas/code/jonas_model.py

Die bestehenden Modellskripte und Modellarchive werden nicht verändert.

Wichtige Einschränkungen der ersten Version
--------------------------------------------
Die zusätzliche, separate Wetterlagen-Datenbasis (Windrichtung, Luftdruck,
Feuchte, Taupunkt, Bewölkung, 850-hPa-Temperatur usw.) ist noch nicht angebunden.
Version 1 arbeitet daher mit den sieben bereits archivierten Parametern und
historischen Verifikationsfehlern. Die Unsicherheitsbereiche sind ausdrücklich
vorläufig und werden nicht als bereits kalibrierte JONAS-Wahrscheinlichkeiten
ausgegeben. Ein echter Walk-forward-Leistungstest ist ebenfalls noch nicht
Bestandteil dieses Produktionsskripts.

Installation
------------
    pip install pandas numpy matplotlib geopandas scipy pyproj shapely tzdata

Aufruf
------
    python jonas_model.py
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import multiprocessing
import os
import re
import sys
import time as time_module
import warnings
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict, OrderedDict
from itertools import groupby as itertools_groupby
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

import geopandas as gpd
from scipy.spatial import cKDTree
from pyproj import Transformer
from shapely.ops import unary_union
try:
    from shapely import contains_xy as shapely_contains_xy
except ImportError:
    from shapely import vectorized
    shapely_contains_xy = vectorized.contains


# ============================================================================
# KONFIGURATION
# ============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
JONAS_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPT_DIR.parents[2]
LOCAL_TZ = ZoneInfo("Europe/Berlin")

FORECAST_HORIZON_DAYS = 16
MAX_RUN_AGE_DAYS = 10
MAX_HISTORY_MONTHS = 24

# Bias-Korrektur: Station und Bundesland werden zum jeweils übergeordneten
# Mittel geschrumpft. Bei wenigen unabhängigen Prognosetagen bleibt die
# lokale Korrektur dadurch klein.
BIAS_SHRINK_DAYS_STATE = 12.0
BIAS_SHRINK_DAYS_STATION = 12.0

# Modellgewichte: Die Datenmenge wird anhand eindeutiger Verifikationstage,
# nicht anhand tausender räumlich korrelierter Stationszeilen bewertet.
SKILL_SHRINK_DAYS = 30.0
SKILL_ERROR_FLOOR = 0.25

# Ein Unsicherheitsintervall aus historischen Modellfehlern wird erst bei
# ausreichender Datenbasis verwendet. Bis dahin dient die Modellstreuung als
# ausdrücklich unkalibrierter Ersatz.
MIN_RESIDUAL_ROWS = 30
MIN_RESIDUAL_DAYS = 8

REQUESTED_PARAMETERS = ("TTT", "TX", "TN", "TGK", "SunD1", "RR1c", "FX1")

PARAMETERS = {
    "TTT": {"name": "Tagesmitteltemperatur", "unit": "°C"},
    "TX": {"name": "Tageshöchsttemperatur", "unit": "°C"},
    "TN": {"name": "Tagestiefsttemperatur", "unit": "°C"},
    "TGK": {"name": "Tägliche Temperaturspanne", "unit": "K"},
    "SunD1": {"name": "Sonnenscheindauer", "unit": "h"},
    "RR1c": {"name": "Niederschlag", "unit": "mm"},
    "FX1": {"name": "Maximale Windgeschwindigkeit / Böe", "unit": "m/s"},
}

MODEL_ORDER = [
    "aifs", "aladin", "dmi-harmonie", "gem", "gfs", "icon",
    "icon-d2", "icon-eu", "ifs", "mosmix", "ukmo",
]

MODEL_LABELS = {
    "aifs": "AIFS",
    "aladin": "ALADIN",
    "dmi-harmonie": "DMI-HARMONIE",
    "gem": "GEM",
    "gfs": "GFS",
    "icon": "ICON",
    "icon-d2": "ICON-D2",
    "icon-eu": "ICON-EU",
    "ifs": "IFS",
    "mosmix": "MOSMIX",
    "ukmo": "UKMO",
}

MODEL_CLASSES = {
    "aifs": "global",
    "aladin": "regional",
    "dmi-harmonie": "regional",
    "gem": "global",
    "gfs": "global",
    "icon": "global",
    "icon-d2": "regional",
    "icon-eu": "regional",
    "ifs": "global",
    "ukmo": "global",
    "mosmix": "mosmix",
}

MODEL_ARCHIVES = {
    "aifs": {
        "directory": Path("models/aifs/code/aifs_archive"),
        "prefixes": ("aifs_",),
    },
    "aladin": {
        "directory": Path("models/aladin/code/aladin_archive"),
        "prefixes": ("aladin_",),
    },
    "dmi-harmonie": {
        "directory": Path("models/dmi-harmonie/code/dmi_harmonie_archive"),
        "prefixes": ("dmi_harmonie_", "dmi-harmonie_"),
    },
    "gem": {
        "directory": Path("models/gem/code/gem_archive"),
        "prefixes": ("gem_",),
    },
    "gfs": {
        "directory": Path("models/gfs/code/gfs_archive"),
        "prefixes": ("gfs_",),
    },
    "icon": {
        "directory": Path("models/icon/code/icon_archive"),
        "prefixes": ("icon_",),
    },
    "icon-d2": {
        "directory": Path("models/icon-d2/code/icon_d2_archive"),
        "prefixes": ("icon_d2_",),
    },
    "icon-eu": {
        "directory": Path("models/icon-eu/code/icon_eu_archive"),
        "prefixes": ("icon_eu_",),
    },
    "ifs": {
        "directory": Path("models/ifs/code/ifs_archive"),
        "prefixes": ("ifs_",),
    },
    "ukmo": {
        "directory": Path("models/ukmo/code/ukmo_archive"),
        "prefixes": ("ukmo_",),
    },
    "mosmix": {
        "directory": Path("models/mosmix/output/germany/forecast_values"),
        "prefixes": ("mosmix_forecast_archive_",),
    },
}

# Einheitliche Vorlaufgruppen in Stunden bis zur Tagesmitte (12 UTC).
LEAD_BINS = [0, 48, 120, 192, 10000]
LEAD_LABELS = ["0-2d", "2-5d", "5-8d", "8d+"]

# Eingabe- und Ausgabepfade werden nachfolgend anhand des Repository-Aufbaus
# aufgelöst. Die Modelle selbst bleiben unverändert.
COMPARISON_DIR = REPO_ROOT / "analysis" / "dwd" / "model_comparison" / "output"
JONAS_OUTPUT_DIR = JONAS_DIR / "output"
ARCHIVE_OUTPUT_DIR = JONAS_OUTPUT_DIR / "forecast_archive"
MAP_OUTPUT_DIR = JONAS_OUTPUT_DIR / "deutschlandkarten"
METEOGRAM_OUTPUT_DIR = JONAS_OUTPUT_DIR / "meteogramme"
STATION_FILE_PATH: Path | None = None


# ============================================================================
# KARTENSTIL – aus den bestehenden Deutschlandkarten übernommen
# ============================================================================

MAP_PARAMETERS = {
    "TX": ("Tageshöchsttemperatur (°C)", ""),
    "TN": ("Tagestiefsttemperatur (°C)", ""),
    "TGK": ("Temperaturspanne (K)", ""),
    "TTT": ("Tagesmitteltemperatur (°C)", ""),
    "SunD1": ("Sonnenscheindauer (h)", "h"),
    "RR1c": ("Niederschlagsmenge (mm)", "mm"),
    "FX1": ("Stärkste Windböe (km/h)", "km/h"),
}

PLOT_STYLES = {
    "TX": {"vmin": -20, "vmax": 50, "colors": [
        (0.00, "#08306b"), (0.20, "#6baed6"), (0.35, "#31a354"),
        (0.50, "#ffff66"), (0.64, "#fdae61"), (0.71, "#e31a1c"),
        (0.79, "#99000d"), (0.86, "#6a3d9a"), (0.93, "#c51b8a"),
        (1.00, "#f768a1")
    ]},
    "TN": {"vmin": -30, "vmax": 30, "colors": [
        (0.00, "#6a00a8"), (0.17, "#084594"), (0.33, "#2171b5"),
        (0.50, "#9ecae1"), (0.58, "#238b45"), (0.67, "#ffff66"),
        (0.75, "#fd8d3c"), (0.83, "#e31a1c"), (0.92, "#99000d"),
        (1.00, "#67000d")
    ]},
    "TGK": {"vmin": 0, "vmax": 35, "colors": [
        (0.0000, "#e8f1f8"), (0.1429, "#9ecae1"), (0.2857, "#41b6c4"),
        (0.4286, "#78c679"), (0.5714, "#ffff66"), (0.7143, "#fdae61"),
        (0.8571, "#d7191c"), (1.0000, "#7a0177")
    ]},
    "TTT": {"vmin": -20, "vmax": 35, "colors": [
        (0.000, "#08306b"), (0.255, "#6baed6"), (0.405, "#31a354"),
        (0.520, "#ffff66"), (0.655, "#fdae61"), (0.735, "#e31a1c"),
        (0.815, "#99000d"), (0.880, "#6a3d9a"), (0.945, "#c51b8a"),
        (1.000, "#f768a1")
    ]},
    "SunD1": {"vmin": 0, "vmax": 16, "colors": [
        (0.00, "#303030"), (0.10, "#555555"), (0.20, "#858585"),
        (0.28, "#aaaaaa"), (0.35, "#d6c94c"), (0.43, "#ffe600"),
        (0.55, "#ffc400"), (0.65, "#ff9f00"), (0.75, "#ff7300"),
        (0.84, "#ed3b18"), (0.92, "#b80000"), (1.00, "#650000")
    ]},
    "RR1c": {"vmin": 0, "vmax": 50, "colors": [
        (0.00, "#a6d8f0"), (0.08, "#65b9e5"), (0.18, "#258bd0"),
        (0.30, "#0868b2"), (0.42, "#084b91"), (0.55, "#08306b"),
        (0.68, "#302080"), (0.80, "#653399"), (0.90, "#a83fa5"),
        (0.96, "#d45eae"), (1.00, "#f080c5")
    ]},
    "FX1": {"vmin": 0, "vmax": 140, "colors": [
        (0.0000, "#e2e2e2"), (0.0071, "#d9d9d9"), (0.0357, "#b8d8e8"),
        (0.0429, "#8fc5df"), (0.0786, "#70b5d8"), (0.0857, "#4299c8"),
        (0.1357, "#55b96b"), (0.1429, "#238b45"), (0.2000, "#c6df42"),
        (0.2071, "#e4df35"), (0.2714, "#ffff66"), (0.2786, "#ffca45"),
        (0.3500, "#ffad32"), (0.3571, "#ff8225"), (0.4357, "#ff641e"),
        (0.4429, "#ed351c"), (0.5286, "#e51d25"), (0.5357, "#bd0026"),
        (0.6286, "#a50026"), (0.6357, "#800026"), (0.7286, "#702080"),
        (0.7357, "#54278f"), (0.8357, "#a32ca5"), (0.8429, "#c51b8a"),
        (0.8500, "#e45ca8"), (1.0000, "#f768a1")
    ]},
}

MAP_NAMES = {
    "TX": "tx", "TN": "tn", "TGK": "tg",
    "TTT": "tt", "SunD1": "sonne", "RR1c": "niederschlag",
    "FX1": "wind",
}


# ============================================================================
# ALLGEMEINE HILFSFUNKTIONEN
# ============================================================================

def log(message: str) -> None:
    print(message, flush=True)


def safe_text(value: object) -> str:
    """Wandelt skalare CSV-Werte sicher in Text um; fehlende Werte werden leer."""
    if value is None:
        return ""

    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False

    if isinstance(missing, (bool, np.bool_)) and missing:
        return ""

    return str(value).strip()


def parse_number(value: object) -> float | None:
    text = safe_text(value)
    if not text or text.casefold() in {"nan", "none", "null", "na", "n/a"}:
        return None
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    try:
        number = float(text)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number <= -999:
        return None
    return number


def parse_date(value: object) -> date | None:
    text = safe_text(value)
    if not text:
        return None
    match = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
    if match:
        try:
            return date.fromisoformat(match.group(1))
        except ValueError:
            return None
    for fmt in ("%Y%m%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    return None


def normalize_station_id(value: object) -> str:
    text = safe_text(value)
    if not text:
        return ""
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    if not re.fullmatch(r"\d{1,5}", text):
        return ""
    return text.zfill(5)


STATE_CODES = {
    "BW": "Baden-Württemberg", "BY": "Bayern", "BE": "Berlin",
    "BB": "Brandenburg", "HB": "Bremen", "HH": "Hamburg",
    "HE": "Hessen", "MV": "Mecklenburg-Vorpommern", "NI": "Niedersachsen",
    "NW": "Nordrhein-Westfalen", "RP": "Rheinland-Pfalz", "SL": "Saarland",
    "SN": "Sachsen", "ST": "Sachsen-Anhalt", "SH": "Schleswig-Holstein",
    "TH": "Thüringen",
}

STATE_ALIASES = {
    "baden-wuerttemberg": "Baden-Württemberg",
    "thueringen": "Thüringen",
    "deutschland": "Deutschland",
    "germany": "Deutschland",
}


def normalize_state(value: object) -> str:
    text = safe_text(value)
    if not text:
        return ""
    if text.upper() in STATE_CODES:
        return STATE_CODES[text.upper()]
    return STATE_ALIASES.get(text.casefold(), text)


def normalize_record_type(value: object) -> str:
    key = safe_text(value).casefold()
    if key in {"station", "stations", "stationen"}:
        return "station"
    if key in {"bundesland", "state", "region", "states"}:
        return "bundesland"
    if key in {"deutschland", "germany", "national", "country"}:
        return "deutschland"
    return ""


def normalize_parameter(value: object) -> str:
    text = safe_text(value).casefold()
    for parameter in PARAMETERS:
        if parameter.casefold() == text:
            return parameter
    return ""


def normalize_model_unit(parameter: str, value: float, unit: object) -> float:
    unit_text = safe_text(unit).casefold().replace(" ", "")
    if parameter == "FX1":
        if unit_text in {"km/h", "kmh", "kmh-1", "km·h-1", "kmh⁻¹"}:
            return value / 3.6
        if unit_text in {"kt", "knot", "knots"}:
            return value * 0.5144444444
    elif parameter == "SunD1":
        if unit_text in {"s", "sec", "seconds"}:
            return value / 3600.0
        if unit_text in {"min", "minutes"}:
            return value / 60.0
    elif parameter == "RR1c":
        if unit_text in {"m", "meter", "metre"}:
            return value * 1000.0
    elif parameter in {"TTT", "TX", "TN"}:
        if unit_text in {"k", "kelvin"}:
            return value - 273.15
    return value


def parse_issue_datetime_utc(run_date: date, issue_time: object) -> datetime | None:
    """Liest den Modellinitialisierungszeitpunkt wie im DWD-Vergleichsarchiv.

    run_timestamp bezeichnet den Archivierungszeitpunkt und darf nicht als
    Ersatz für den Modelllauf verwendet werden. Ohne issue_time wird der
    Datensatz deshalb nicht für die aktuelle Laufwahl herangezogen.
    """
    text = safe_text(issue_time)
    if not text:
        return None

    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        else:
            parsed = parsed.astimezone(timezone.utc)
        return parsed
    except ValueError:
        pass

    match = re.search(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)", text)
    if not match:
        return None

    hour = int(match.group(1))
    minute = int(match.group(2))
    second = int(match.group(3) or 0)
    if hour > 23 or minute > 59 or second > 59:
        return None

    return datetime(
        run_date.year, run_date.month, run_date.day,
        hour, minute, second, tzinfo=timezone.utc
    )


def lead_hours_to_target_midpoint(initialization: datetime, target_date: date) -> float:
    midpoint = datetime.combine(target_date, time(hour=12), tzinfo=timezone.utc)
    return (midpoint - initialization).total_seconds() / 3600.0


def lead_bucket(hours: float) -> str:
    for index, (lower, upper) in enumerate(zip(LEAD_BINS[:-1], LEAD_BINS[1:])):
        if lower <= hours < upper:
            return LEAD_LABELS[index]
    return LEAD_LABELS[-1]


def read_csv_rows(path: Path, compressed: bool = False) -> tuple[list[str], list[dict[str, str]]]:
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        sample = handle.readline()
        if not sample:
            return [], []
        delimiter = max((",", ";", "\t", "|"), key=sample.count)
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        fieldnames = [str(name).strip() for name in (reader.fieldnames or [])]
        rows = []
        for raw in reader:
            rows.append({
                str(key).strip(): value.strip() if isinstance(value, str) else value
                for key, value in raw.items()
                if key is not None
            })
    return fieldnames, rows


def find_first_existing(paths: list[Path], description: str) -> Path:
    for path in paths:
        if path.is_file():
            return path
    searched = "\n".join(f"  - {path}" for path in paths)
    raise FileNotFoundError(
        f"{description} nicht gefunden. Geprüfte Pfade:\n{searched}"
    )


# ============================================================================
# STATIONEN UND GEOMETRIE LADEN
# ============================================================================

def load_stations() -> pd.DataFrame:
    global STATION_FILE_PATH
    station_file = REPO_ROOT / "data" / "reference" / "germany" / "stations.csv"
    if not station_file.is_file():
        raise FileNotFoundError(f"Zentrale Stationsliste fehlt: {station_file}")

    STATION_FILE_PATH = station_file
    log(f"Stationsliste: {station_file}")
    stations = pd.read_csv(
        station_file,
        dtype={"station_id": "string", "mosmix_code": "string"},
        encoding="utf-8-sig",
        keep_default_na=False,
    )
    stations.columns = stations.columns.str.strip().str.lower()

    required = {
        "station_id", "name", "bundesland", "latitude", "longitude",
        "stationshoehe",
    }
    missing = required - set(stations.columns)
    if missing:
        raise ValueError(
            f"In {station_file.name} fehlen Spalten: {sorted(missing)}"
        )

    for column in ("station_id", "name", "bundesland"):
        stations[column] = stations[column].astype(str).str.strip()
    stations["station_id"] = stations["station_id"].map(normalize_station_id)
    stations["bundesland"] = stations["bundesland"].map(normalize_state)

    for column in ("latitude", "longitude", "stationshoehe"):
        stations[column] = pd.to_numeric(
            stations[column].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )

    stations = stations[
        (stations["station_id"] != "")
        & (stations["name"] != "")
        & (stations["bundesland"] != "")
        & stations["latitude"].notna()
        & stations["longitude"].notna()
    ].copy()

    if stations.empty:
        raise RuntimeError("Die Stationsliste enthält keine gültigen DWD-Stationen.")

    if stations["station_id"].duplicated().any():
        duplicates = sorted(
            stations.loc[stations["station_id"].duplicated(keep=False), "station_id"]
            .astype(str).unique()
        )
        raise ValueError(
            "Doppelte station_id in stationsdaten.csv: " + ", ".join(duplicates[:30])
        )

    coordinates = stations[["latitude", "longitude"]].to_numpy(dtype=float)
    if not np.isfinite(coordinates).all():
        raise ValueError("Stationsliste enthält ungültige Koordinaten.")

    log(f"Gültige DWD-Stationen: {len(stations)}")
    return stations.reset_index(drop=True)


def find_germany_shape(station_file_hint: Path | None = None) -> Path:
    shape_file = REPO_ROOT / "data" / "reference" / "germany" / "gadm41_DEU_1.json"
    if not shape_file.is_file():
        raise FileNotFoundError(f"Zentrale Geodatei fehlt: {shape_file}")
    return shape_file

def load_germany() -> gpd.GeoDataFrame:
    shape_file = find_germany_shape(STATION_FILE_PATH)
    log(f"Deutschland-Geometrie: {shape_file}")
    germany = gpd.read_file(shape_file)
    if germany.crs is None:
        raise ValueError("Deutschland-Geometrie besitzt kein CRS.")
    return germany


# ============================================================================
# HISTORISCHE MODELLVERIFIKATION
# ============================================================================

def load_historical_comparisons(today: date) -> pd.DataFrame:
    if not COMPARISON_DIR.is_dir():
        log(f"HINWEIS: Vergleichsarchivverzeichnis fehlt: {COMPARISON_DIR}")
        return pd.DataFrame()

    files = sorted(COMPARISON_DIR.glob("dwd_modellvergleich_*.csv.gz"))
    if not files:
        log("HINWEIS: Noch keine historischen DWD-Modellvergleiche vorhanden.")
        return pd.DataFrame()

    earliest_month = date(today.year, today.month, 1)
    for _ in range(MAX_HISTORY_MONTHS - 1):
        if earliest_month.month == 1:
            earliest_month = date(earliest_month.year - 1, 12, 1)
        else:
            earliest_month = date(earliest_month.year, earliest_month.month - 1, 1)
    earliest_key = earliest_month.strftime("%Y-%m")

    frames = []
    for path in files:
        match = re.search(r"(\d{4}-\d{2})", path.name)
        if match and match.group(1) < earliest_key:
            continue
        try:
            rows = pd.read_csv(
                path,
                compression="gzip",
                sep=None,
                engine="python",
                encoding="utf-8-sig",
                dtype={"station_id": "string"},
            )
        except Exception as error:
            log(f"WARNUNG: Vergleichsarchiv {path.name} nicht lesbar: {error}")
            continue
        rows.columns = rows.columns.astype(str).str.strip()
        required = {
            "datum", "modell", "record_type", "station_id", "bundesland",
            "parameter", "messwert_dwd", "prognose_modell",
        }
        if not required.issubset(rows.columns):
            log(
                f"WARNUNG: {path.name} übersprungen; fehlende Spalten: "
                f"{sorted(required - set(rows.columns))}"
            )
            continue
        frames.append(rows)
        log(f"Historie geladen: {path.name} ({len(rows):,} Zeilen)")

    if not frames:
        return pd.DataFrame()

    history = pd.concat(frames, ignore_index=True)
    history["datum"] = pd.to_datetime(history["datum"], errors="coerce").dt.date
    history = history[history["datum"].notna() & (history["datum"] < today)].copy()
    history["modell"] = history["modell"].astype(str).str.strip().str.lower()
    history["record_type"] = history["record_type"].map(normalize_record_type)
    history["station_id"] = history["station_id"].map(normalize_station_id)
    history["bundesland"] = history["bundesland"].map(normalize_state)
    history["parameter"] = history["parameter"].map(normalize_parameter)
    history["messwert_dwd"] = pd.to_numeric(history["messwert_dwd"], errors="coerce")
    history["prognose_modell"] = pd.to_numeric(history["prognose_modell"], errors="coerce")

    if "vorlauf_stunden_bis_tagesmitte" in history.columns:
        lead_hours = pd.to_numeric(
            history["vorlauf_stunden_bis_tagesmitte"], errors="coerce"
        )
    else:
        lead_hours = pd.Series(np.nan, index=history.index)

    if "vorlauf_tage_bis_tagesmitte" in history.columns:
        lead_days = pd.to_numeric(
            history["vorlauf_tage_bis_tagesmitte"], errors="coerce"
        )
        lead_hours = lead_hours.fillna(lead_days * 24.0)

    if "vorlauf_kalendertage" in history.columns:
        lead_days = pd.to_numeric(history["vorlauf_kalendertage"], errors="coerce")
        lead_hours = lead_hours.fillna(lead_days * 24.0 + 12.0)

    history["lead_hours"] = lead_hours
    history = history[
        (history["record_type"] == "station")
        & history["modell"].isin(MODEL_ARCHIVES)
        & history["station_id"].ne("")
        & history["parameter"].isin(REQUESTED_PARAMETERS)
        & history["messwert_dwd"].notna()
        & history["prognose_modell"].notna()
        & history["lead_hours"].notna()
        & history["lead_hours"].ge(0)
    ].copy()

    if history.empty:
        log("HINWEIS: Keine passenden historischen Stationsvergleiche gefunden.")
        return history

    history["fehler"] = history["prognose_modell"] - history["messwert_dwd"]
    history["lead_bucket"] = history["lead_hours"].map(lead_bucket)
    log(
        f"Historische Trainingsbasis: {len(history):,} Stationsvergleiche, "
        f"{history['datum'].nunique()} Verifikationstage"
    )
    return history


def estimate_model_bias(
    history: pd.DataFrame,
    model: str,
    parameter: str,
    bucket: str,
    state: str,
    station_id: str,
    history_lookup: dict | None = None,
) -> tuple[float, int, int]:
    """Hierarchische Bias-Korrektur: global -> Bundesland -> Station.

    Mit history_lookup werden die voraggregierten Statistiken in konstanter
    Zeit nachgeschlagen. Ohne Lookup bleibt die ursprüngliche Berechnung als
    Kompatibilitäts- und Referenzpfad erhalten.
    """
    if history_lookup is not None:
        key = (model, parameter, bucket)
        global_bias = history_lookup["bias_global"].get(key)
        if global_bias is None:
            return 0.0, 0, 0

        state_info = history_lookup["bias_state"].get(key + (state,))
        if state_info is None:
            state_bias = global_bias
        else:
            state_raw, state_days = state_info
            state_strength = state_days / (state_days + BIAS_SHRINK_DAYS_STATE)
            state_bias = (
                state_strength * state_raw
                + (1.0 - state_strength) * global_bias
            )

        station_info = history_lookup["bias_station"].get(key + (station_id,))
        if station_info is None:
            return float(state_bias), 0, 0

        station_raw, station_rows, station_days = station_info
        station_strength = (
            station_days / (station_days + BIAS_SHRINK_DAYS_STATION)
        )
        final_bias = (
            station_strength * station_raw
            + (1.0 - station_strength) * state_bias
        )
        return float(final_bias), int(station_rows), int(station_days)

    if history.empty:
        return 0.0, 0, 0

    subset = history[
        (history["modell"] == model)
        & (history["parameter"] == parameter)
        & (history["lead_bucket"] == bucket)
    ]
    if subset.empty:
        return 0.0, 0, 0

    global_bias = float(subset["fehler"].median())
    state_rows = subset[subset["bundesland"] == state]
    state_days = int(state_rows["datum"].nunique())
    if not state_rows.empty:
        state_raw = float(state_rows["fehler"].median())
        state_strength = state_days / (state_days + BIAS_SHRINK_DAYS_STATE)
        state_bias = state_strength * state_raw + (1.0 - state_strength) * global_bias
    else:
        state_bias = global_bias

    station_rows = subset[subset["station_id"] == station_id]
    station_days = int(station_rows["datum"].nunique())
    if not station_rows.empty:
        station_raw = float(station_rows["fehler"].median())
        station_strength = station_days / (station_days + BIAS_SHRINK_DAYS_STATION)
        final_bias = station_strength * station_raw + (1.0 - station_strength) * state_bias
    else:
        final_bias = state_bias

    return float(final_bias), int(len(station_rows)), station_days


def model_skill_weights(
    history: pd.DataFrame,
    parameter: str,
    bucket_by_model: dict[str, str],
    available_models: list[str],
    state: str,
    station_id: str,
    history_lookup: dict | None = None,
) -> dict[str, float]:
    """Lernt station-/bundeslandbezogene Gewichte mit hierarchischer Schrumpfung.

    Die Modellgüte wird zunächst global bestimmt. Regionale und lokale
    Fehlerstatistiken dürfen die Gewichte erst mit wachsender Zahl
    unabhängiger Verifikationstage zunehmend beeinflussen. Bei gesetztem
    history_lookup werden die voraggregierten Kennzahlen verwendet.
    """
    if not available_models:
        return {}

    def bias_corrected_mae(rows: pd.DataFrame) -> float | None:
        if rows.empty:
            return None
        errors = pd.to_numeric(rows["fehler"], errors="coerce").dropna()
        if errors.empty:
            return None
        residuals = errors - float(errors.median())
        return float(residuals.abs().mean())

    raw_skill: dict[str, float] = {}
    local_mae_by_model: dict[str, float] = {}
    global_day_counts: dict[str, int] = {}

    for model in available_models:
        model_bucket = bucket_by_model.get(model, "")
        key = (model, parameter, model_bucket)

        if history_lookup is not None:
            global_info = history_lookup["skill_global"].get(key)
            if not model_bucket or global_info is None:
                global_mae = None
                global_days = 0
            else:
                global_mae, global_days = global_info
            state_info = history_lookup["skill_state"].get(key + (state,))
            station_info = history_lookup["skill_station"].get(key + (station_id,))
        else:
            if history.empty or not model_bucket:
                global_mae = None
                global_days = 0
                state_info = None
                station_info = None
            else:
                rows = history[
                    (history["modell"] == model)
                    & (history["parameter"] == parameter)
                    & (history["lead_bucket"] == model_bucket)
                ]
                global_mae = bias_corrected_mae(rows)
                global_days = int(rows["datum"].nunique()) if global_mae is not None else 0
                state_rows = rows[rows["bundesland"] == state]
                state_mae_raw = bias_corrected_mae(state_rows)
                state_info = (
                    (state_mae_raw, int(state_rows["datum"].nunique()))
                    if state_mae_raw is not None else None
                )
                station_rows = rows[rows["station_id"] == station_id]
                station_mae_raw = bias_corrected_mae(station_rows)
                station_info = (
                    (station_mae_raw, int(station_rows["datum"].nunique()))
                    if station_mae_raw is not None else None
                )

        if global_mae is None:
            local_mae_by_model[model] = 1.0
            raw_skill[model] = 1.0
            global_day_counts[model] = 0
            continue

        global_day_counts[model] = int(global_days)

        if state_info is None:
            state_mae = float(global_mae)
        else:
            state_mae_raw, state_days = state_info
            state_strength = state_days / (state_days + SKILL_SHRINK_DAYS)
            state_mae = (
                state_strength * state_mae_raw
                + (1.0 - state_strength) * global_mae
            )

        if station_info is None:
            local_mae = state_mae
        else:
            station_mae_raw, station_days = station_info
            station_strength = station_days / (station_days + SKILL_SHRINK_DAYS)
            local_mae = (
                station_strength * station_mae_raw
                + (1.0 - station_strength) * state_mae
            )

        local_mae_by_model[model] = float(local_mae)
        raw_skill[model] = 1.0 / (max(local_mae, 0.0) + SKILL_ERROR_FLOOR) ** 2

    classes: dict[str, list[str]] = defaultdict(list)
    for model in available_models:
        classes[MODEL_CLASSES.get(model, "unknown")].append(model)

    # Die Klassen werden nicht nach der Anzahl ihrer Modelle gewichtet.
    # Ihre eigene historische Güte darf aber mit wachsender Datenbasis
    # Einfluss gewinnen; bei wenigen Fällen bleibt die Klassenverteilung
    # nahe am gleichen Startgewicht.
    class_mae = {
        model_class: float(np.mean([local_mae_by_model[m] for m in class_models]))
        for model_class, class_models in classes.items()
    }
    class_skill = {
        model_class: 1.0 / (max(mae, 0.0) + SKILL_ERROR_FLOOR) ** 2
        for model_class, mae in class_mae.items()
    }
    class_skill_total = sum(class_skill.values())
    equal_class_weight = 1.0 / len(classes)
    class_day_counts = {
        model_class: max(
            (global_day_counts[m] for m in class_models), default=0
        )
        for model_class, class_models in classes.items()
    }
    class_weights = {}
    for model_class in classes:
        skill_weight = (
            class_skill[model_class] / class_skill_total
            if class_skill_total > 0 else equal_class_weight
        )
        strength = (
            class_day_counts[model_class]
            / (class_day_counts[model_class] + SKILL_SHRINK_DAYS)
        )
        class_weights[model_class] = (
            (1.0 - strength) * equal_class_weight
            + strength * skill_weight
        )

    result: dict[str, float] = {}
    for model_class, class_models in classes.items():
        equal = 1.0 / len(class_models)
        skill_total = sum(raw_skill[m] for m in class_models)
        skill_weights = {
            m: raw_skill[m] / skill_total if skill_total > 0 else equal
            for m in class_models
        }
        class_days = class_day_counts[model_class]
        strength = class_days / (class_days + SKILL_SHRINK_DAYS)
        for model in class_models:
            internal = (1.0 - strength) * equal + strength * skill_weights[model]
            result[model] = class_weights[model_class] * internal

    total = sum(result.values())
    if total > 0:
        result = {model: weight / total for model, weight in result.items()}
    return result


def estimate_uncertainty(
    history: pd.DataFrame,
    parameter: str,
    bucket: str,
    jonas_value: float,
    corrected_values: list[float],
    corrected_weights: list[float],
    history_lookup: dict | None = None,
) -> tuple[float, float, str, int, int]:
    """Vorläufiger Bereich aus historischen Einzelmodellfehlern oder Modellstreuung."""
    if history_lookup is not None:
        # Im Produktionslauf liegen die Quantile bereits vor. Keine leeren
        # DataFrames/Series pro Stationsgruppe mehr erzeugen.
        residual_info = history_lookup["uncertainty"].get((parameter, bucket))
        if residual_info is not None:
            q10, q90, residual_count, residual_days = residual_info
            if residual_count >= MIN_RESIDUAL_ROWS and residual_days >= MIN_RESIDUAL_DAYS:
                lower = jonas_value - float(q90)
                upper = jonas_value - float(q10)
                method = "Fehlerpool Einzelmodelle – vorläufig, nicht JONAS-kalibriert"
                return lower, upper, method, int(residual_count), int(residual_days)
    elif not history.empty:
        residual_rows = history[
            (history["parameter"] == parameter)
            & (history["lead_bucket"] == bucket)
        ].copy()
        if not residual_rows.empty:
            global_bias = residual_rows.groupby("modell")["fehler"].transform("median")
            residuals = residual_rows["fehler"] - global_bias
            residual_days = int(residual_rows["datum"].nunique())
            if len(residuals) >= MIN_RESIDUAL_ROWS and residual_days >= MIN_RESIDUAL_DAYS:
                q10, q90 = np.nanquantile(residuals.to_numpy(dtype=float), [0.10, 0.90])
                lower = jonas_value - float(q90)
                upper = jonas_value - float(q10)
                method = "Fehlerpool Einzelmodelle – vorläufig, nicht JONAS-kalibriert"
                return lower, upper, method, int(len(residuals)), residual_days

    if len(corrected_values) >= 2:
        values = np.asarray(corrected_values, dtype=float)
        weights = np.asarray(corrected_weights, dtype=float)
        order = np.argsort(values)
        values = values[order]
        weights = weights[order]
        cumulative = np.cumsum(weights)
        if cumulative[-1] > 0:
            cumulative = cumulative / cumulative[-1]
            lower = float(np.interp(0.10, cumulative, values))
            upper = float(np.interp(0.90, cumulative, values))
        else:
            lower, upper = np.nanquantile(values, [0.10, 0.90])
        return lower, upper, "Modellstreuung – unkalibriert", int(len(values)), 0

    return np.nan, np.nan, "Keine belastbare Unsicherheitsschätzung", 0, 0


def build_history_lookup(history: pd.DataFrame) -> dict:
    """Aggregiert Bias, Modellgüte und Unsicherheit einmal für den ganzen Lauf."""
    lookup = {
        "bias_global": {},
        "bias_state": {},
        "bias_station": {},
        "skill_global": {},
        "skill_state": {},
        "skill_station": {},
        "uncertainty": {},
    }
    if history.empty:
        return lookup

    base_columns = ["modell", "parameter", "lead_bucket"]
    state_columns = base_columns + ["bundesland"]
    station_columns = base_columns + ["station_id"]

    work = history[
        base_columns + ["bundesland", "station_id", "datum", "fehler"]
    ].copy()
    work["fehler"] = pd.to_numeric(work["fehler"], errors="coerce")

    global_bias = work.groupby(base_columns, sort=False)["fehler"].median()
    lookup["bias_global"] = {
        tuple(key) if isinstance(key, tuple) else (key,): float(value)
        for key, value in global_bias.items()
    }

    state_bias = work.groupby(state_columns, sort=False).agg(
        bias=("fehler", "median"),
        days=("datum", "nunique"),
    )
    lookup["bias_state"] = {
        tuple(key) if isinstance(key, tuple) else (key,): (float(bias), int(days))
        for key, bias, days in zip(
            state_bias.index,
            state_bias["bias"].to_numpy(),
            state_bias["days"].to_numpy(),
        )
    }

    station_bias = work.groupby(station_columns, sort=False).agg(
        bias=("fehler", "median"),
        rows=("fehler", "size"),
        days=("datum", "nunique"),
    )
    lookup["bias_station"] = {
        tuple(key) if isinstance(key, tuple) else (key,): (float(bias), int(rows), int(days))
        for key, bias, rows, days in zip(
            station_bias.index,
            station_bias["bias"].to_numpy(),
            station_bias["rows"].to_numpy(),
            station_bias["days"].to_numpy(),
        )
    }

    global_center = work.groupby(base_columns, sort=False)["fehler"].transform("median")
    work["_global_abs"] = (work["fehler"] - global_center).abs()
    state_center = work.groupby(state_columns, sort=False)["fehler"].transform("median")
    work["_state_abs"] = (work["fehler"] - state_center).abs()
    station_center = work.groupby(station_columns, sort=False)["fehler"].transform("median")
    work["_station_abs"] = (work["fehler"] - station_center).abs()

    global_skill = work.groupby(base_columns, sort=False).agg(
        mae=("_global_abs", "mean"),
        days=("datum", "nunique"),
    )
    lookup["skill_global"] = {
        tuple(key) if isinstance(key, tuple) else (key,): (float(mae), int(days))
        for key, mae, days in zip(
            global_skill.index,
            global_skill["mae"].to_numpy(),
            global_skill["days"].to_numpy(),
        )
        if pd.notna(mae)
    }

    state_skill = work.groupby(state_columns, sort=False).agg(
        mae=("_state_abs", "mean"),
        days=("datum", "nunique"),
    )
    lookup["skill_state"] = {
        tuple(key) if isinstance(key, tuple) else (key,): (float(mae), int(days))
        for key, mae, days in zip(
            state_skill.index,
            state_skill["mae"].to_numpy(),
            state_skill["days"].to_numpy(),
        )
        if pd.notna(mae)
    }

    station_skill = work.groupby(station_columns, sort=False).agg(
        mae=("_station_abs", "mean"),
        days=("datum", "nunique"),
    )
    lookup["skill_station"] = {
        tuple(key) if isinstance(key, tuple) else (key,): (float(mae), int(days))
        for key, mae, days in zip(
            station_skill.index,
            station_skill["mae"].to_numpy(),
            station_skill["days"].to_numpy(),
        )
        if pd.notna(mae)
    }

    for key, rows in work.groupby(["parameter", "lead_bucket"], sort=False):
        global_model_bias = rows.groupby("modell", sort=False)["fehler"].transform("median")
        residuals = rows["fehler"] - global_model_bias
        if residuals.notna().any():
            q10, q90 = np.nanquantile(residuals.to_numpy(dtype=float), [0.10, 0.90])
            lookup["uncertainty"][tuple(key)] = (
                float(q10),
                float(q90),
                int(residuals.notna().sum()),
                int(rows["datum"].nunique()),
            )

    log(
        "Historische Kennzahlen vorbereitet: "
        f"{len(lookup['bias_global']):,} Modell-/Parameter-/Vorlaufgruppen, "
        f"{len(lookup['bias_station']):,} Stations-Biaswerte, "
        f"{len(lookup['skill_station']):,} Stations-Gütewerte."
    )
    return lookup


# ============================================================================
# AKTUELLE MODELLARCHIVE EINLESEN
# ============================================================================

def archive_months(first_date: date, last_date: date) -> list[str]:
    months = []
    current = date(first_date.year, first_date.month, 1)
    final = date(last_date.year, last_date.month, 1)
    while current <= final:
        months.append(current.strftime("%Y-%m"))
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)
    return months


def model_archive_path(model: str, month: str) -> Path | None:
    config = MODEL_ARCHIVES[model]
    folder = REPO_ROOT / config["directory"]
    for prefix in config["prefixes"]:
        candidate = folder / f"{prefix}{month}.csv.gz"
        if candidate.is_file():
            return candidate
    return None


def load_current_model_forecasts(
    stations: pd.DataFrame,
    today: date,
    now_utc: datetime,
) -> pd.DataFrame:
    """Liest nur Stationswerte und wählt je Modell/Prognosetag den neuesten Lauf."""
    first_run_date = today - timedelta(days=MAX_RUN_AGE_DAYS)
    last_forecast_date = today + timedelta(days=FORECAST_HORIZON_DAYS - 1)
    months = archive_months(first_run_date, today)
    station_ids = set(stations["station_id"].astype(str))

    # key = (Modell, Prognosetag). Pro key werden nur die Datensätze des jüngsten
    # Initialisierungszeitpunkts gehalten; dadurch werden keine Modellläufe gemischt.
    selected_runs: dict[tuple[str, date], datetime] = {}
    selected_rows: dict[tuple[str, date], dict[tuple[str, str], dict]] = defaultdict(dict)

    for model in MODEL_ORDER:
        config = MODEL_ARCHIVES[model]
        found_files = 0
        row_count = 0
        for month in months:
            path = model_archive_path(model, month)
            if path is None:
                continue
            found_files += 1
            try:
                with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
                    sample = handle.readline()
                    if not sample:
                        continue
                    delimiter = max((",", ";", "\t", "|"), key=sample.count)
                    handle.seek(0)
                    reader = csv.DictReader(handle, delimiter=delimiter)
                    columns = {str(name).strip() for name in (reader.fieldnames or [])}
                    required = {"run_date", "forecast_date", "record_type", "station_id", "parameter", "value"}
                    if not required.issubset(columns):
                        log(
                            f"WARNUNG {model}: {path.name} übersprungen; "
                            f"fehlende Spalten {sorted(required - columns)}"
                        )
                        continue

                    for raw in reader:
                        row = {str(k).strip(): v.strip() if isinstance(v, str) else v
                               for k, v in raw.items() if k is not None}
                        if normalize_record_type(row.get("record_type")) != "station":
                            continue
                        station_id = normalize_station_id(row.get("station_id"))
                        if station_id not in station_ids:
                            continue
                        parameter = normalize_parameter(row.get("parameter"))
                        if parameter not in REQUESTED_PARAMETERS:
                            continue
                        target_date = parse_date(row.get("forecast_date"))
                        run_date = parse_date(row.get("run_date"))
                        if target_date is None or run_date is None:
                            continue
                        if target_date < today or target_date > last_forecast_date:
                            continue
                        if run_date < first_run_date or run_date > today:
                            continue

                        initialization = parse_issue_datetime_utc(
                            run_date, row.get("issue_time")
                        )
                        if initialization is None or initialization > now_utc:
                            continue
                        lead_hours = lead_hours_to_target_midpoint(initialization, target_date)
                        if lead_hours < 0:
                            continue

                        value = parse_number(row.get("value"))
                        if value is None:
                            continue
                        value = normalize_model_unit(parameter, value, row.get("unit"))

                        run_key = (model, target_date)
                        current_init = selected_runs.get(run_key)
                        if current_init is None or initialization > current_init:
                            selected_runs[run_key] = initialization
                            selected_rows[run_key] = {}
                        elif initialization < current_init:
                            continue

                        selected_rows[run_key][(station_id, parameter)] = {
                            "modell": model,
                            "modellklasse": MODEL_CLASSES[model],
                            "forecast_date": target_date,
                            "station_id": station_id,
                            "parameter": parameter,
                            "value": value,
                            "lead_hours": lead_hours,
                            "lead_bucket": lead_bucket(lead_hours),
                            "modelllauf_utc": initialization,
                            "run_timestamp": safe_text(row.get("run_timestamp")),
                        }
                        row_count += 1
            except (OSError, EOFError, gzip.BadGzipFile, UnicodeError, csv.Error) as error:
                log(f"WARNUNG {model}: Archiv {path.name} nicht lesbar: {error}")

        if found_files:
            log(f"{model}: {found_files} Monatsarchive geprüft; {row_count:,} passende Werte gelesen.")
        else:
            log(f"{model}: keine Monatsarchive im Suchzeitraum gefunden.")

    records = []
    for key, rows in selected_rows.items():
        if not rows:
            continue
        for row in rows.values():
            records.append(row)

    forecasts = pd.DataFrame(records)
    if forecasts.empty:
        raise RuntimeError(
            "Keine aktuellen Stationsprognosen gefunden. Prüfe Modellarchivpfade, "
            "Prognosedaten und Stations-IDs."
        )

    forecasts["modelllauf_utc"] = pd.to_datetime(
        forecasts["modelllauf_utc"], utc=True, errors="coerce"
    )
    forecasts = forecasts.merge(
        stations[["station_id", "name", "bundesland", "latitude", "longitude", "stationshoehe"]],
        on="station_id",
        how="left",
        validate="many_to_one",
    )
    forecasts = forecasts.dropna(subset=["latitude", "longitude"])
    forecasts = forecasts.sort_values(
        ["forecast_date", "station_id", "parameter", "modell"]
    ).reset_index(drop=True)
    # ISO-Text ist für Archiv, Karten und Meteogramme der einheitliche Schlüssel.
    forecasts["forecast_date"] = forecasts["forecast_date"].map(
        lambda value: value.isoformat() if isinstance(value, date) else str(value)
    )

    log(
        f"Aktuelle Modellwerte: {len(forecasts):,} – "
        f"{forecasts['modell'].nunique()} Modelle, "
        f"{forecasts['forecast_date'].nunique()} Prognosetage, "
        f"{forecasts['station_id'].nunique()} Stationen"
    )
    return forecasts


# ============================================================================
# JONAS-PROGNOSE BERECHNEN
# ============================================================================

def weighted_quantile(values: list[float], weights: list[float], quantile: float) -> float:
    values_array = np.asarray(values, dtype=float)
    weights_array = np.asarray(weights, dtype=float)
    valid = np.isfinite(values_array) & np.isfinite(weights_array) & (weights_array > 0)
    if not valid.any():
        return np.nan
    values_array = values_array[valid]
    weights_array = weights_array[valid]
    order = np.argsort(values_array)
    values_array = values_array[order]
    weights_array = weights_array[order]
    cumulative = np.cumsum(weights_array)
    cumulative /= cumulative[-1]
    return float(np.interp(quantile, cumulative, values_array))


def apply_physical_bounds(parameter: str, value: float) -> float:
    if not math.isfinite(value):
        return value
    if parameter in {"TGK", "SunD1", "RR1c", "FX1"}:
        value = max(0.0, value)
    if parameter == "SunD1":
        value = min(24.0, value)
    return value


def calculate_jonas_forecasts(
    model_forecasts: pd.DataFrame,
    history: pd.DataFrame,
    run_timestamp: datetime,
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], dict]]:
    output_rows = []
    detail_lookup: dict[tuple[str, str, str], dict] = {}

    for (forecast_date, station_id, parameter), group in model_forecasts.groupby(
        ["forecast_date", "station_id", "parameter"], sort=True
    ):
        station = group.iloc[0]
        state = str(station["bundesland"])
        # Modelle können wegen unterschiedlicher Initialisierungszeiten
        # unterschiedliche Vorlaufklassen haben. Bias und Skill werden daher
        # pro Modell mit dessen tatsächlichem Vorlauf bewertet.
        bucket_by_model = {
            str(row["modell"]): str(row["lead_bucket"])
            for row in group.to_dict("records")
        }
        dominant_bucket = str(group["lead_bucket"].mode().iloc[0])

        available = []
        corrected_values = []
        model_weights = []
        corrections = {}
        model_value_map = {}
        training_counts = {}

        for row in group.to_dict("records"):
            model = row["modell"]
            bias, local_rows, local_days = estimate_model_bias(
                history, model, parameter, row["lead_bucket"], state, station_id
            )
            corrected = apply_physical_bounds(parameter, float(row["value"]) - bias)
            available.append(model)
            corrected_values.append(corrected)
            corrections[model] = bias
            model_value_map[model] = float(row["value"])
            training_counts[model] = local_days

        # Global-, Regionalmodelle und MOSMIX starten mit gleichen
        # Klassenanteilen. Mit wachsender Verifikationsbasis darf die
        # historische Güte die Klassen- und Modellgewichte verändern.
        weights_by_model = model_skill_weights(
            history, parameter, bucket_by_model, available, state, station_id
        )
        for model in available:
            model_weights.append(weights_by_model.get(model, 0.0))

        if parameter == "RR1c":
            # Niederschlag: Erwartungswert der Menge plus getrennte
            # Eintrittswahrscheinlichkeit. Trockene Läufe zählen als 0 mm.
            jonas_value = float(np.average(corrected_values, weights=model_weights))
            rain_probability = 100.0 * sum(
                weights_by_model.get(model, 0.0)
                for model, raw_value in model_value_map.items()
                if raw_value >= 0.1
            )
        else:
            jonas_value = weighted_quantile(corrected_values, model_weights, 0.50)
            rain_probability = np.nan

        jonas_value = apply_physical_bounds(parameter, float(jonas_value))
        lower, upper, uncertainty_method, uncertainty_rows, uncertainty_days = estimate_uncertainty(
            history,
            parameter,
            dominant_bucket,
            jonas_value,
            corrected_values,
            model_weights,
        )
        lower = apply_physical_bounds(parameter, lower) if np.isfinite(lower) else np.nan
        upper = apply_physical_bounds(parameter, upper) if np.isfinite(upper) else np.nan
        if np.isfinite(lower) and np.isfinite(upper) and lower > upper:
            lower, upper = upper, lower

        lead_hours = float(np.average(group["lead_hours"].to_numpy(dtype=float)))
        run_init = group["modelllauf_utc"].max()
        detail = {
            "prognose_jonas": jonas_value,
            "unsicherheit_unten": lower,
            "unsicherheit_oben": upper,
            "unsicherheit_breite": upper - lower if np.isfinite(lower) and np.isfinite(upper) else np.nan,
            "unsicherheit_methode": uncertainty_method,
            "unsicherheit_trainingsfaelle": uncertainty_rows,
            "unsicherheit_verifikationstage": uncertainty_days,
            "niederschlagswahrscheinlichkeit": rain_probability,
            "modellanzahl": len(available),
            "modelle": ",".join(sorted(available, key=MODEL_ORDER.index)),
            "modellgewichte_json": json.dumps(
                {model: round(float(weights_by_model.get(model, 0.0)), 6)
                 for model in sorted(available, key=MODEL_ORDER.index)},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "bias_korrekturen_json": json.dumps(
                {model: round(float(corrections[model]), 4)
                 for model in sorted(available, key=MODEL_ORDER.index)},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "trainingsfaelle_station": int(sum(training_counts.values())),
            "vorlauf_stunden": lead_hours,
            "vorlauf_tage": lead_hours / 24.0,
            "modelllauf_utc_neuester": run_init.isoformat() if pd.notna(run_init) else "",
        }
        detail_lookup[(station_id, forecast_date, parameter)] = {
            **detail,
            "model_values": model_value_map,
            "model_weights": weights_by_model,
        }

        output_rows.append({
            "run_timestamp_utc": run_timestamp.isoformat(timespec="seconds"),
            "forecast_date": str(forecast_date),
            "forecast_day": (date.fromisoformat(str(forecast_date)) - run_timestamp.astimezone(LOCAL_TZ).date()).days + 1,
            "record_type": "station",
            "region": state,
            "station_id": station_id,
            "name": station["name"],
            "bundesland": state,
            "latitude": float(station["latitude"]),
            "longitude": float(station["longitude"]),
            "stationshoehe": station["stationshoehe"],
            "parameter": parameter,
            "parameter_name": PARAMETERS[parameter]["name"],
            "einheit": PARAMETERS[parameter]["unit"],
            **detail,
        })

    station_df = pd.DataFrame(output_rows)
    if station_df.empty:
        raise RuntimeError("JONAS konnte aus den Modellwerten keine Stationsprognosen berechnen.")

    # Bundesland- und Deutschlandmittel werden ausschließlich aus den
    # zuvor berechneten Stationswerten abgeleitet.
    aggregate_rows = []
    for (forecast_date, parameter), parameter_rows in station_df.groupby(
        ["forecast_date", "parameter"], sort=True
    ):
        for state, state_rows in parameter_rows.groupby("bundesland", sort=True):
            aggregate_rows.append(make_aggregate_row(
                state_rows, forecast_date, parameter, "bundesland", state, run_timestamp
            ))
        aggregate_rows.append(make_aggregate_row(
            parameter_rows, forecast_date, parameter, "deutschland", "Deutschland", run_timestamp
        ))

    aggregate_df = pd.DataFrame(aggregate_rows)
    result_df = pd.concat([station_df, aggregate_df], ignore_index=True)
    return result_df, detail_lookup


def make_aggregate_row(
    rows: pd.DataFrame,
    forecast_date: str,
    parameter: str,
    record_type: str,
    region: str,
    run_timestamp: datetime,
) -> dict:
    values = pd.to_numeric(rows["prognose_jonas"], errors="coerce")
    lower = pd.to_numeric(rows["unsicherheit_unten"], errors="coerce")
    upper = pd.to_numeric(rows["unsicherheit_oben"], errors="coerce")
    probability = pd.to_numeric(rows["niederschlagswahrscheinlichkeit"], errors="coerce")
    valid = values.notna()
    mean_value = float(values[valid].mean()) if valid.any() else np.nan
    return {
        "run_timestamp_utc": run_timestamp.isoformat(timespec="seconds"),
        "forecast_date": forecast_date,
        "forecast_day": int((date.fromisoformat(forecast_date) - run_timestamp.astimezone(LOCAL_TZ).date()).days + 1),
        "record_type": record_type,
        "region": region,
        "station_id": "",
        "name": region,
        "bundesland": region if record_type == "bundesland" else "Deutschland",
        "latitude": np.nan,
        "longitude": np.nan,
        "stationshoehe": np.nan,
        "parameter": parameter,
        "parameter_name": PARAMETERS[parameter]["name"],
        "einheit": PARAMETERS[parameter]["unit"],
        "prognose_jonas": mean_value,
        "unsicherheit_unten": float(lower[valid].mean()) if valid.any() and lower[valid].notna().any() else np.nan,
        "unsicherheit_oben": float(upper[valid].mean()) if valid.any() and upper[valid].notna().any() else np.nan,
        "unsicherheit_breite": (
            float(upper[valid].mean() - lower[valid].mean())
            if valid.any() and lower[valid].notna().any() and upper[valid].notna().any()
            else np.nan
        ),
        "unsicherheit_methode": "Aggregat der Stationsintervalle",
        "unsicherheit_trainingsfaelle": int(pd.to_numeric(rows["unsicherheit_trainingsfaelle"], errors="coerce").fillna(0).max()),
        "unsicherheit_verifikationstage": int(pd.to_numeric(rows["unsicherheit_verifikationstage"], errors="coerce").fillna(0).max()),
        "niederschlagswahrscheinlichkeit": float(probability[probability.notna()].mean()) if probability.notna().any() else np.nan,
        "modellanzahl": int(pd.to_numeric(rows["modellanzahl"], errors="coerce").max()),
        "modelle": "",
        "modellgewichte_json": "",
        "bias_korrekturen_json": "",
        "trainingsfaelle_station": int(pd.to_numeric(rows["trainingsfaelle_station"], errors="coerce").max()),
        "vorlauf_stunden": float(pd.to_numeric(rows["vorlauf_stunden"], errors="coerce").mean()),
        "vorlauf_tage": float(pd.to_numeric(rows["vorlauf_tage"], errors="coerce").mean()),
        "modelllauf_utc_neuester": "",
        "stationen_anzahl": int(valid.sum()),
    }


# ============================================================================
# ARCHIV SPEICHERN
# ============================================================================

def save_forecast_archive(result_df: pd.DataFrame, run_timestamp: datetime) -> Path:
    ARCHIVE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = ARCHIVE_OUTPUT_DIR / f"jonas_forecast_archive_{run_timestamp:%Y-%m}.csv.gz"

    if path.is_file():
        existing = pd.read_csv(
            path,
            compression="gzip",
            sep=None,
            engine="python",
            encoding="utf-8-sig",
        )
        existing.columns = existing.columns.astype(str).str.strip()
        result_df = pd.concat([existing, result_df], ignore_index=True, sort=False)

    identity_columns = [
        "run_timestamp_utc", "forecast_date", "record_type", "station_id",
        "region", "parameter",
    ]
    result_df = result_df.drop_duplicates(subset=identity_columns, keep="last")
    result_df = result_df.sort_values(
        ["run_timestamp_utc", "forecast_date", "parameter", "record_type", "bundesland", "station_id"],
        kind="stable",
    )

    temporary = path.with_name(path.name + ".tmp")
    try:
        result_df.to_csv(
            temporary,
            index=False,
            sep=";",
            encoding="utf-8-sig",
            compression="gzip",
            float_format="%.4f",
            lineterminator="\n",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()

    latest_path = JONAS_OUTPUT_DIR / "jonas_forecasts_latest.csv.gz"
    temporary_latest = latest_path.with_name(latest_path.name + ".tmp")
    try:
        result_df[result_df["run_timestamp_utc"] == run_timestamp.isoformat(timespec="seconds")].to_csv(
            temporary_latest,
            index=False,
            sep=";",
            encoding="utf-8-sig",
            compression="gzip",
            float_format="%.4f",
            lineterminator="\n",
        )
        temporary_latest.replace(latest_path)
    finally:
        if temporary_latest.exists():
            temporary_latest.unlink()

    return path


# ============================================================================
# DEUTSCHLANDKARTEN – Layout und Farbcodierung wie in den Modellkarten
# ============================================================================

_MAP_CMAP_CACHE: dict[str, LinearSegmentedColormap] = {}
_MAP_NORM_CACHE: dict[str, Normalize] = {}
_MAP_GRID_CACHE: dict[tuple, dict] = {}
_MAP_STATION_PROJECTION_CACHE: dict[tuple, np.ndarray] = {}
_MAP_NEIGHBOR_CACHE: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_MAP_LABEL_POSITION_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_MAP_WORKER_GERMANY: gpd.GeoDataFrame | None = None


def get_cmap(parameter: str) -> LinearSegmentedColormap:
    cmap = _MAP_CMAP_CACHE.get(parameter)
    if cmap is None:
        cmap = LinearSegmentedColormap.from_list(
            parameter, PLOT_STYLES[parameter]["colors"]
        )
        _MAP_CMAP_CACHE[parameter] = cmap
    return cmap


def get_norm(parameter: str) -> Normalize:
    norm = _MAP_NORM_CACHE.get(parameter)
    if norm is None:
        style = PLOT_STYLES[parameter]
        norm = Normalize(vmin=style["vmin"], vmax=style["vmax"], clip=True)
        _MAP_NORM_CACHE[parameter] = norm
    return norm


def format_value(value: object) -> str:
    if pd.isna(value):
        return "–"
    return f"{float(value):.1f}".replace(".", ",")


def create_map_geodata(
    station_forecasts: pd.DataFrame,
    forecast_date: str,
    parameter: str,
) -> gpd.GeoDataFrame:
    date_rows = station_forecasts[
        station_forecasts["forecast_date"] == forecast_date
    ].copy()
    base_rows = date_rows if not date_rows.empty else station_forecasts
    required_meta = [
        "station_id", "name", "bundesland", "latitude", "longitude", "stationshoehe"
    ]
    data = base_rows.drop_duplicates(subset="station_id", keep="first")[
        required_meta
    ].copy()

    parameter_rows = date_rows[date_rows["parameter"] == parameter].copy()
    if not parameter_rows.empty:
        parameter_values = pd.to_numeric(
            parameter_rows.drop_duplicates(subset="station_id", keep="first")
            .set_index("station_id")["prognose_jonas"],
            errors="coerce",
        )
        data["value"] = data["station_id"].map(parameter_values)
    else:
        data["value"] = np.nan

    if parameter == "FX1":
        data["value"] = pd.to_numeric(data["value"], errors="coerce") * 3.6
    data["latitude"] = pd.to_numeric(data["latitude"], errors="coerce")
    data["longitude"] = pd.to_numeric(data["longitude"], errors="coerce")
    data = data.dropna(subset=["latitude", "longitude"])
    geometry = gpd.points_from_xy(data["longitude"], data["latitude"])
    return gpd.GeoDataFrame(data, geometry=geometry, crs="EPSG:4326")


def _get_map_grid(
    germany: gpd.GeoDataFrame,
    resolution_x: int,
    resolution_y: int,
) -> dict:
    bounds = tuple(float(value) for value in germany.total_bounds)
    key = (str(germany.crs), bounds, resolution_x, resolution_y)
    cached = _MAP_GRID_CACHE.get(key)
    if cached is not None:
        return cached

    xmin, ymin, xmax, ymax = bounds
    x_values = np.linspace(xmin, xmax, resolution_x)
    y_values = np.linspace(ymin, ymax, resolution_y)
    grid_x, grid_y = np.meshgrid(x_values, y_values)

    transformer = Transformer.from_crs(
        germany.crs,
        "EPSG:3035",
        always_xy=True,
    )
    projected_x, projected_y = transformer.transform(grid_x, grid_y)
    grid_coordinates = np.column_stack(
        (projected_x.ravel(), projected_y.ravel())
    )

    # Die Deutschlandmaske ist für alle Parameter und Prognosetage identisch.
    germany_geometry = unary_union(germany.geometry)
    inside = shapely_contains_xy(germany_geometry, grid_x, grid_y)

    cached = {
        "grid_x": grid_x,
        "grid_y": grid_y,
        "grid_coordinates": grid_coordinates,
        "inside": inside,
        "transformer": transformer,
    }
    _MAP_GRID_CACHE[key] = cached
    return cached


def _get_projected_station_coordinates(
    gdf: gpd.GeoDataFrame,
    transformer: Transformer,
) -> tuple[np.ndarray, tuple]:
    coordinates = np.column_stack((
        gdf.geometry.x.to_numpy(dtype=float),
        gdf.geometry.y.to_numpy(dtype=float),
    ))
    # Die Bytes bilden eine eindeutige, kompakte Kennung der Stationsgeometrien.
    geometry_key = (str(gdf.crs), coordinates.shape, coordinates.tobytes())
    projected = _MAP_STATION_PROJECTION_CACHE.get(geometry_key)
    if projected is None:
        station_x, station_y = transformer.transform(
            coordinates[:, 0], coordinates[:, 1]
        )
        projected = np.column_stack((station_x, station_y))
        _MAP_STATION_PROJECTION_CACHE[geometry_key] = projected
    return projected, geometry_key


def interpolate(
    germany: gpd.GeoDataFrame,
    gdf: gpd.GeoDataFrame,
    parameter: str,
    resolution_x: int = 400,
    resolution_y: int = 500,
    neighbors: int = 8,
    power: float = 2.0,
):
    values_all = pd.to_numeric(gdf[parameter], errors="coerce").to_numpy(dtype=float)
    valid_mask = np.isfinite(values_all)
    valid_positions = np.flatnonzero(valid_mask)
    if len(valid_positions) < 3:
        return None

    grid = _get_map_grid(germany, resolution_x, resolution_y)
    projected_stations, geometry_key = _get_projected_station_coordinates(
        gdf,
        grid["transformer"],
    )

    k = min(neighbors, len(valid_positions))
    neighbor_key = (
        geometry_key,
        valid_positions.tobytes(),
        resolution_x,
        resolution_y,
        k,
        float(power),
    )
    cached_neighbors = _MAP_NEIGHBOR_CACHE.get(neighbor_key)

    if cached_neighbors is None:
        tree = cKDTree(projected_stations[valid_positions])
        distances, indices = tree.query(
            grid["grid_coordinates"],
            k=k,
        )
        if k == 1:
            distances = distances[:, None]
            indices = indices[:, None]

        weights = 1.0 / np.maximum(distances, 0.001) ** power
        exact = distances[:, 0] < 0.001
        cached_neighbors = (indices, weights, exact)
        _MAP_NEIGHBOR_CACHE[neighbor_key] = cached_neighbors
        _MAP_NEIGHBOR_CACHE.move_to_end(neighbor_key)
        # Beschränkt den Speicher auch dann, wenn sich die Gültigkeitsmasken
        # einzelner Parameter oder Tage unterscheiden.
        while len(_MAP_NEIGHBOR_CACHE) > 4:
            _MAP_NEIGHBOR_CACHE.popitem(last=False)
    else:
        _MAP_NEIGHBOR_CACHE.move_to_end(neighbor_key)

    indices, weights, exact = cached_neighbors
    station_values = values_all[valid_positions]
    interpolated = np.sum(
        weights * station_values[indices],
        axis=1,
    ) / np.sum(weights, axis=1)
    interpolated[exact] = station_values[indices[exact, 0]]
    interpolated = interpolated.reshape(grid["grid_x"].shape)
    interpolated = np.ma.masked_where(~grid["inside"], interpolated)

    return grid["grid_x"], grid["grid_y"], interpolated

def calculate_label_positions(ax, gdf: gpd.GeoDataFrame, min_distance: float = 24, iterations: int = 7):
    if gdf.empty:
        return {}

    coordinates = np.column_stack((
        gdf.geometry.x.to_numpy(dtype=float),
        gdf.geometry.y.to_numpy(dtype=float),
    ))
    transform_matrix = ax.transData.get_affine().get_matrix()
    cache_key = (
        coordinates.tobytes(),
        transform_matrix.tobytes(),
        float(min_distance),
        int(iterations),
    )

    cached_positions = _MAP_LABEL_POSITION_CACHE.get(cache_key)
    if cached_positions is None:
        positions = ax.transData.transform(coordinates)
        positions = positions.copy()
        for _ in range(iterations):
            moved = False
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    dx = positions[i][0] - positions[j][0]
                    dy = positions[i][1] - positions[j][1]
                    distance_sq = dx * dx + dy * dy
                    if distance_sq >= min_distance ** 2:
                        continue
                    if distance_sq < 0.01:
                        dx, dy, distance_sq = 1.0, 0.0, 1.0
                    distance = math.sqrt(distance_sq)
                    push = (min_distance - distance) * 0.55
                    positions[i][0] += dx / distance * push
                    positions[i][1] += dy / distance * push
                    positions[j][0] -= dx / distance * push
                    positions[j][1] -= dy / distance * push
                    moved = True
            if not moved:
                break

        cached_positions = ax.transData.inverted().transform(positions)
        _MAP_LABEL_POSITION_CACHE[cache_key] = cached_positions
        _MAP_LABEL_POSITION_CACHE.move_to_end(cache_key)
        while len(_MAP_LABEL_POSITION_CACHE) > 8:
            _MAP_LABEL_POSITION_CACHE.popitem(last=False)
    else:
        _MAP_LABEL_POSITION_CACHE.move_to_end(cache_key)

    return {
        index: position
        for index, position in zip(gdf.index, cached_positions)
    }

def calculate_statistics(gdf: gpd.GeoDataFrame, parameter: str):
    rows = []
    for state in sorted(gdf["bundesland"].dropna().unique()):
        values = gdf.loc[gdf["bundesland"] == state, parameter].dropna()
        rows.append({
            "bundesland": state,
            "max": values.max() if not values.empty else np.nan,
            "mean": values.mean() if not values.empty else np.nan,
            "min": values.min() if not values.empty else np.nan,
        })
    values = gdf[parameter].dropna()
    germany_stats = {
        "max": values.max() if not values.empty else np.nan,
        "mean": values.mean() if not values.empty else np.nan,
        "min": values.min() if not values.empty else np.nan,
    }
    return pd.DataFrame(rows), germany_stats


def draw_summary(ax, state_df: pd.DataFrame, germany_stats: dict, created_at: datetime, run_date: str) -> None:
    ax.axis("off")
    accent = "#a50026"
    ax.text(0, 0.995, "JONAS-Prognose", transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", color="#555555")
    ax.text(0, 0.963, "Lauf", transform=ax.transAxes, fontsize=10.5,
            va="top", color="#777777")
    ax.text(1, 0.963, run_date, transform=ax.transAxes,
            fontsize=10.5, ha="right", va="top", color="#333333")
    ax.text(0, 0.925, "Erstellt am", transform=ax.transAxes, fontsize=10.5,
            va="top", color="#777777")
    ax.text(1, 0.925, created_at.strftime("%d.%m.%Y %H:%M:%S") + " Uhr",
            transform=ax.transAxes, fontsize=10.5, ha="right", va="top",
            color="#333333")
    ax.plot([0, 1], [0.875, 0.875], transform=ax.transAxes,
            color="#bdbdbd", linewidth=0.8, clip_on=False)
    columns = [(0.68, "MAX"), (0.84, "Ø"), (0.98, "MIN")]
    ax.text(0, 0.845, "Bundesland", transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="top", color="#333333")
    for x, label in columns:
        ax.text(x, 0.845, label, transform=ax.transAxes, fontsize=10.5,
                fontweight="bold", ha="center", va="top", color=accent)
    ax.plot([0, 1], [0.805, 0.805], transform=ax.transAxes,
            color="#bdbdbd", linewidth=0.8, clip_on=False)
    y = 0.775
    for _, row in state_df.iterrows():
        ax.text(0, y, row["bundesland"], transform=ax.transAxes,
                fontsize=10.5, va="center", color="#333333")
        for (x, _), value in zip(columns, [row["max"], row["mean"], row["min"]]):
            ax.text(x, y, format_value(value), transform=ax.transAxes,
                    fontsize=10.5, ha="center", va="center", color="#333333")
        y -= 0.0415
    y -= 0.012
    ax.plot([0, 1], [y + 0.021, y + 0.021], transform=ax.transAxes,
            color="#bdbdbd", linewidth=0.8, clip_on=False)
    ax.text(0, y, "Deutschland", transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="center", color="#222222")
    for (x, _), value in zip(
        columns, [germany_stats["max"], germany_stats["mean"], germany_stats["min"]]
    ):
        ax.text(x, y, format_value(value), transform=ax.transAxes,
                fontsize=11, fontweight="bold", ha="center", va="center",
                color=accent)


def draw_legend(ax, parameter: str) -> None:
    cmap = get_cmap(parameter)
    norm = get_norm(parameter)
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    titles = {
        "TX": "Höchsttemperatur in °C", "TN": "Tiefsttemperatur in °C",
        "TGK": "Temperaturspanne in K", "TTT": "Tagesmitteltemperatur in °C",
        "SunD1": "Sonnenscheindauer in Stunden", "RR1c": "Niederschlagsmenge in mm",
        "FX1": "Windböe in km/h",
    }
    ax.text(0.5, 0.91, titles[parameter], transform=ax.transAxes,
            ha="center", va="center", fontsize=11, fontweight="bold",
            color="#333333")
    gradient = [[cmap(i / 255) for i in range(256)]]
    ax.imshow(gradient, extent=[0.08, 0.92, 0.48, 0.72],
              aspect="auto", interpolation="nearest")
    if parameter == "TX":
        ticks = list(range(-20, 51, 5))
    elif parameter == "TN":
        ticks = list(range(-30, 31, 5))
    elif parameter == "TGK":
        ticks = list(range(0, 36, 5))
    elif parameter == "TTT":
        ticks = list(range(-20, 36, 5))
    elif parameter == "SunD1":
        ticks = list(range(0, 17, 2))
    elif parameter == "RR1c":
        ticks = list(range(0, 51, 5))
    else:
        ticks = list(range(0, 141, 10))
    for value in ticks:
        x = 0.08 + (value - norm.vmin) / (norm.vmax - norm.vmin) * 0.84
        if 0.08 <= x <= 0.92:
            ax.plot([x, x], [0.44, 0.48], transform=ax.transAxes,
                    color="#555555", linewidth=0.6)
            ax.text(x, 0.34, str(value), transform=ax.transAxes,
                    ha="center", va="center", fontsize=9.5, color="#333333")


def plot_map(
    germany: gpd.GeoDataFrame,
    gdf: gpd.GeoDataFrame,
    parameter: str,
    forecast_date: str,
    run_timestamp: datetime,
    created_at: datetime,
    output_file: Path,
    forecast_start: datetime,
) -> None:
    log(f"Erstelle Deutschlandkarte: {output_file.name}")
    if gdf.crs != germany.crs:
        gdf = gdf.to_crs(germany.crs)
    gdf = gdf.copy()
    gdf[parameter] = pd.to_numeric(gdf["value"], errors="coerce")
    state_df, germany_stats = calculate_statistics(gdf, parameter)
    cmap = get_cmap(parameter)
    norm = get_norm(parameter)

    fig = plt.figure(figsize=(15, 14), facecolor="white")
    grid = fig.add_gridspec(
        2, 2, height_ratios=[12, 1.25],
        width_ratios=[4.7, 2.25], hspace=0.06, wspace=0.005
    )
    ax = fig.add_subplot(grid[0, 0])
    summary_ax = fig.add_subplot(grid[0, 1])
    legend_ax = fig.add_subplot(grid[1, :])

    germany.plot(ax=ax, color="#e2e2e2", edgecolor="#555555", linewidth=0.55, zorder=1)
    xmin, ymin, xmax, ymax = germany.total_bounds
    padx = (xmax - xmin) * 0.025
    pady = (ymax - ymin) * 0.025
    ax.set_xlim(xmin - padx, xmax + padx)
    ax.set_ylim(ymin - pady, ymax + pady)
    ax.set_xlabel("Längengrad (°)", fontsize=11, color="#555555", labelpad=5)
    ax.set_ylabel("Breitengrad (°)", fontsize=11, color="#555555", labelpad=5)
    ax.tick_params(axis="both", labelsize=10, colors="#555555")

    interpolation = interpolate(germany, gdf, parameter)
    if interpolation is not None:
        grid_x, grid_y, values = interpolation
        # Das IDW-Ergebnis liegt auf einem regelmäßigen Raster. Eine
        # AxesImage rendert dieses Raster deutlich schneller als 200.000
        # einzelne QuadMesh-Zellen und bildet dieselben Zellgrenzen ab.
        cell_width = grid_x[0, 1] - grid_x[0, 0]
        cell_height = grid_y[1, 0] - grid_y[0, 0]
        raster_extent = (
            grid_x[0, 0] - cell_width / 2,
            grid_x[0, -1] + cell_width / 2,
            grid_y[0, 0] - cell_height / 2,
            grid_y[-1, 0] + cell_height / 2,
        )
        ax.imshow(
            values,
            extent=raster_extent,
            origin="lower",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            alpha=0.96,
            aspect=ax.get_aspect(),
            zorder=2,
        )
        germany.boundary.plot(ax=ax, color="#555555", linewidth=0.55, zorder=4)

    valid = gdf[gdf[parameter].notna()].copy()
    label_positions = calculate_label_positions(ax, valid)
    for index, row in valid.iterrows():
        text_x, text_y = label_positions.get(
            index, (row.geometry.x, row.geometry.y)
        )
        rgba = cmap(norm(row[parameter]))
        luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        text_color = ("#000000" if luminance > 0.48 else "#ffffff") if parameter == "SunD1" else "#000000"
        ax.text(
            text_x, text_y, format_value(row[parameter]), fontsize=10,
            fontfamily="DejaVu Sans", fontweight="bold", ha="center",
            va="center", color=text_color, zorder=10
        )

    title = MAP_PARAMETERS[parameter][0]
    valid_start = pd.Timestamp(forecast_start)
    valid_end = valid_start + pd.Timedelta(days=1)
    valid_period = (
        f"{valid_start.strftime('%d.%m.%Y %H:%M')} – "
        f"{valid_end.strftime('%d.%m.%Y %H:%M')} UTC"
    )
    ax.set_title(
        f"{title}\n{valid_period}",
        fontsize=18, fontweight="bold", pad=4,
    )
    draw_summary(
        summary_ax,
        state_df,
        germany_stats,
        created_at,
        run_timestamp.strftime("%d.%m.%Y %H:%M UTC"),
    )
    draw_legend(legend_ax, parameter)
    fig.subplots_adjust(left=0.02, right=0.97, top=0.96, bottom=0.025)
    fig.savefig(output_file, dpi=65, facecolor="white", edgecolor="none", format="png")
    plt.close(fig)
    log(f"Fertig: {output_file}")


def _init_map_worker(germany: gpd.GeoDataFrame) -> None:
    global _MAP_WORKER_GERMANY
    _MAP_WORKER_GERMANY = germany


def _render_map_task(task: tuple) -> int:
    if _MAP_WORKER_GERMANY is None:
        raise RuntimeError("Karten-Worker wurde nicht initialisiert.")
    (
        gdf,
        parameter,
        forecast_date,
        run_timestamp,
        created_at,
        output_file,
        forecast_start,
    ) = task
    plot_map(
        _MAP_WORKER_GERMANY,
        gdf,
        parameter,
        forecast_date,
        run_timestamp,
        created_at,
        output_file,
        forecast_start,
    )
    return 1


def create_all_maps(
    germany: gpd.GeoDataFrame,
    station_forecasts: pd.DataFrame,
    run_timestamp: datetime,
) -> int:
    MAP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(LOCAL_TZ).replace(tzinfo=None)
    forecast_dates = sorted(station_forecasts["forecast_date"].unique())
    station_rows = station_forecasts[
        station_forecasts["record_type"] == "station"
    ].copy()
    tasks = []

    for day_number, forecast_date in enumerate(forecast_dates, start=1):
        log(f"\nJONAS-KARTEN – PROGNOSETAG {day_number}: {forecast_date}")

        # Jeder Prognosetag läuft als vollständiger Kalendertag
        # von 00:00 UTC bis 00:00 UTC des Folgetages.
        forecast_start = datetime.combine(
            date.fromisoformat(str(forecast_date)),
            time.min,
            tzinfo=timezone.utc,
        )

        for parameter in REQUESTED_PARAMETERS:
            gdf = create_map_geodata(station_rows, forecast_date, parameter)
            output_file = MAP_OUTPUT_DIR / (
                f"{MAP_NAMES[parameter]}_tag{day_number}.png"
            )
            tasks.append((
                gdf,
                parameter,
                forecast_date,
                run_timestamp,
                created_at,
                output_file,
                forecast_start,
            ))

    if not tasks:
        return 0

    # Matplotlib ist nicht threadsicher. Die Karten werden deshalb mit genau
    # zwei getrennten Prozessen erstellt. Unter Windows bleibt es beim
    # sequenziellen Pfad, damit kein unnötiges Spawn-/Pickle-Overhead entsteht.
    if os.name == "posix" and len(tasks) > 1:
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=2,
            mp_context=context,
            initializer=_init_map_worker,
            initargs=(germany,),
        ) as executor:
            for _ in executor.map(_render_map_task, tasks, chunksize=1):
                pass
        created = len(tasks)
    else:
        created = 0
        for task in tasks:
            (
                gdf,
                parameter,
                forecast_date,
                timestamp,
                creation_time,
                output_file,
                forecast_start,
            ) = task
            plot_map(
                germany,
                gdf,
                parameter,
                forecast_date,
                timestamp,
                creation_time,
                output_file,
                forecast_start,
            )
            created += 1

    log(f"Deutschlandkarten erstellt: {created}")
    return created


# ============================================================================
# STATIONSMETEOGRAMME – Modellvergleich + JONAS + Unsicherheitsband
# ============================================================================

METEOGRAM_PARAMETERS = ["TTT", "TX", "TN", "TGK", "RR1c", "SunD1", "FX1"]
PARAMETER_LABELS = {
    "TTT": "Tagesmitteltemperatur", "TX": "Tageshöchsttemperatur",
    "TN": "Tagestiefsttemperatur", "TGK": "Temperaturspanne",
    "RR1c": "Niederschlag", "SunD1": "Sonnenschein", "FX1": "Windböen",
}
PARAMETER_COLORS = {
    "TTT": "#b23a48", "TX": "#d16b32", "TN": "#2878a5",
    "TGK": "#7c5aa6", "RR1c": "#2385bd", "SunD1": "#d59b18",
    "FX1": "#397b70",
}
JONAS_COLOR = "#15945b"
MODEL_LINE_COLORS = {
    model: plt.get_cmap("tab20")(index)
    for index, model in enumerate(MODEL_ORDER)
}


def display_values(parameter: str, values: pd.Series | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if parameter == "FX1":
        return array * 3.6
    return array


def plot_station_meteogram(
    station: pd.Series,
    station_model_data: pd.DataFrame,
    station_jonas_data: pd.DataFrame,
    output_file: Path,
    run_timestamp: datetime,
) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(10.46, 7.14), dpi=100)
    axes_flat = axes.ravel()
    dates = sorted(station_jonas_data["forecast_date"].unique())
    x_dates = pd.to_datetime(dates)

    station_id = station.get("station_id", station.name)
    height = pd.to_numeric(station.get("stationshoehe"), errors="coerce")
    height_text = f"{height:.0f} m ü. NHN" if pd.notna(height) else "Höhe unbekannt"

    fig.suptitle(
        f"JONAS – {station['name']}",
        fontsize=15, fontweight="bold", color="#263445", y=0.985,
    )
    fig.text(
        0.5, 0.958,
        f"{station['bundesland']}  |  DWD-Station {station_id}  |  "
        f"{height_text}  |  "
        f"Prognoselauf {run_timestamp.strftime('%d.%m.%Y %H:%M')} UTC",
        ha="center", va="top", fontsize=7.6, color="#687586",
    )

    for axis_index, parameter in enumerate(METEOGRAM_PARAMETERS):
        ax = axes_flat[axis_index]
        model_parameter = station_model_data[
            station_model_data["parameter"] == parameter
        ]
        jonas_parameter = station_jonas_data[
            station_jonas_data["parameter"] == parameter
        ].sort_values("forecast_date")

        for model in MODEL_ORDER:
            model_rows = model_parameter[model_parameter["modell"] == model]
            if model_rows.empty:
                continue
            model_series = model_rows.set_index("forecast_date")["value"].reindex(dates)
            y_values = display_values(parameter, model_series.to_numpy(dtype=float))
            ax.plot(
                x_dates, y_values,
                color=MODEL_LINE_COLORS[model], linewidth=0.85,
                alpha=0.72, marker=".", markersize=2.3,
                label=MODEL_LABELS[model], zorder=2,
            )

        if not jonas_parameter.empty:
            y = display_values(parameter, jonas_parameter["prognose_jonas"].to_numpy(dtype=float))
            lower = display_values(parameter, jonas_parameter["unsicherheit_unten"].to_numpy(dtype=float))
            upper = display_values(parameter, jonas_parameter["unsicherheit_oben"].to_numpy(dtype=float))
            valid_band = np.isfinite(lower) & np.isfinite(upper)
            if valid_band.any():
                ax.fill_between(
                    x_dates, lower, upper, where=valid_band,
                    color=JONAS_COLOR, alpha=0.16, linewidth=0,
                    label="JONAS-Unsicherheitsbereich", zorder=3,
                )
            ax.plot(
                x_dates, y, color=JONAS_COLOR, linewidth=2.5,
                marker="o", markersize=3.0, label="JONAS", zorder=5,
            )

        unit = "km/h" if parameter == "FX1" else PARAMETERS[parameter]["unit"]
        ax.set_title(f"{PARAMETER_LABELS[parameter]} ({unit})", fontsize=8.5, fontweight="bold", color="#344054")
        ax.grid(True, color="#dce2e8", linewidth=0.55, alpha=0.8)
        ax.tick_params(axis="both", labelsize=6.7, colors="#687586")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(dates) // 6)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=0.03)
        if parameter in {"RR1c", "SunD1", "FX1", "TGK"}:
            ax.set_ylim(bottom=0)
        if len(x_dates):
            if x_dates.min() == x_dates.max():
                ax.set_xlim(x_dates.min() - pd.Timedelta(hours=12),
                            x_dates.max() + pd.Timedelta(hours=12))
            else:
                ax.set_xlim(x_dates.min(), x_dates.max())
        if model_parameter.empty and jonas_parameter.empty:
            ax.text(
                0.5, 0.5, "Keine Prognosedaten verfügbar",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=7.2, color="#7b8794",
            )

    # Das achte Feld enthält eine kompakte, aber vollständige Modelllegende.
    legend_ax = axes_flat[7]
    legend_ax.axis("off")
    legend_handles = [
        Line2D([0], [0], color=JONAS_COLOR, linewidth=2.6, marker="o", markersize=3, label="JONAS"),
        Patch(facecolor=JONAS_COLOR, alpha=0.16, label="Unsicherheit"),
    ]
    for model in MODEL_ORDER:
        legend_handles.append(Line2D(
            [0], [0], color=MODEL_LINE_COLORS[model], linewidth=1.5,
            label=MODEL_LABELS[model],
        ))
    legend_ax.legend(
        handles=legend_handles, loc="upper left", ncol=2,
        fontsize=6.3, frameon=False, handlelength=1.8,
        columnspacing=0.9, labelspacing=0.55,
        title="Prognosen der Modelle", title_fontsize=7.2,
    )
    fig.text(
        0.5, 0.015,
        "Der Unsicherheitsbereich ist in Version 1 vorläufig und noch nicht als "
        "JONAS-Wahrscheinlichkeitsprognose kalibriert.",
        ha="center", va="bottom", fontsize=6.1, color="#687586",
    )

    fig.tight_layout(rect=(0.035, 0.06, 0.985, 0.94), h_pad=1.0, w_pad=1.1)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=100, facecolor="white", edgecolor="none", format="png")
    plt.close(fig)


def safe_filename(value: object) -> str:
    text = safe_text(value).casefold()
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "station"


_METEOGRAM_WORKER_STATIONS = None
_METEOGRAM_WORKER_MODEL_BY_STATION = None
_METEOGRAM_WORKER_JONAS_BY_STATION = None
_METEOGRAM_WORKER_RUN_TIMESTAMP = None


def _init_meteogram_worker(
    stations: pd.DataFrame,
    model_forecasts: pd.DataFrame,
    jonas_forecasts: pd.DataFrame,
    run_timestamp: datetime,
) -> None:
    global _METEOGRAM_WORKER_STATIONS
    global _METEOGRAM_WORKER_MODEL_BY_STATION
    global _METEOGRAM_WORKER_JONAS_BY_STATION
    global _METEOGRAM_WORKER_RUN_TIMESTAMP

    _METEOGRAM_WORKER_STATIONS = stations.set_index("station_id")
    _METEOGRAM_WORKER_MODEL_BY_STATION = {
        station_id: station_rows
        for station_id, station_rows in model_forecasts.groupby(
            "station_id",
            sort=False,
        )
    }
    jonas_station_rows = jonas_forecasts[
        jonas_forecasts["record_type"] == "station"
    ]
    _METEOGRAM_WORKER_JONAS_BY_STATION = {
        station_id: station_rows
        for station_id, station_rows in jonas_station_rows.groupby(
            "station_id",
            sort=False,
        )
    }
    _METEOGRAM_WORKER_RUN_TIMESTAMP = run_timestamp


def _render_meteogram_batch(station_ids: list) -> int:
    if (
        _METEOGRAM_WORKER_STATIONS is None
        or _METEOGRAM_WORKER_MODEL_BY_STATION is None
        or _METEOGRAM_WORKER_JONAS_BY_STATION is None
        or _METEOGRAM_WORKER_RUN_TIMESTAMP is None
    ):
        raise RuntimeError("Meteogramm-Worker wurde nicht initialisiert.")

    created = 0
    for station_id in station_ids:
        if station_id not in _METEOGRAM_WORKER_STATIONS.index:
            continue
        station = _METEOGRAM_WORKER_STATIONS.loc[station_id]
        model_data = _METEOGRAM_WORKER_MODEL_BY_STATION.get(station_id)
        jonas_data = _METEOGRAM_WORKER_JONAS_BY_STATION.get(station_id)
        if model_data is None or model_data.empty or jonas_data is None:
            continue

        filename = (
            f"jonas_meteogramm_{station_id}_"
            f"{safe_filename(station['name'])}.png"
        )
        plot_station_meteogram(
            station,
            model_data,
            jonas_data,
            METEOGRAM_OUTPUT_DIR / filename,
            _METEOGRAM_WORKER_RUN_TIMESTAMP,
        )
        created += 1
    return created


def create_all_meteograms(
    stations: pd.DataFrame,
    model_forecasts: pd.DataFrame,
    jonas_forecasts: pd.DataFrame,
    run_timestamp: datetime,
) -> int:
    METEOGRAM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    jonas_station_rows = jonas_forecasts[
        jonas_forecasts["record_type"] == "station"
    ]
    station_ids = sorted(jonas_station_rows["station_id"].dropna().unique())
    if not station_ids:
        log("Stationsmeteogramme erstellt: 0")
        return 0

    # Die Bildausgabe ist jetzt Pillow-basiert und threadsicher. Zwei Prozesse
    # teilen die Stations-/Modelltabellen unter Linux per Copy-on-Write und
    # erzeugen jeweils die Hälfte der Stationsbilder.
    if os.name == "posix" and len(station_ids) > 1:
        midpoint = (len(station_ids) + 1) // 2
        batches = [station_ids[:midpoint], station_ids[midpoint:]]
        batches = [batch for batch in batches if batch]
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=2,
            mp_context=context,
            initializer=_init_meteogram_worker,
            initargs=(stations, model_forecasts, jonas_forecasts, run_timestamp),
        ) as executor:
            counts = list(executor.map(_render_meteogram_batch, batches))
        created = sum(counts)
    else:
        model_by_station = {
            station_id: station_rows
            for station_id, station_rows in model_forecasts.groupby(
                "station_id",
                sort=False,
            )
        }
        station_lookup = stations.set_index("station_id")
        created = 0
        for station_id, jonas_data in jonas_station_rows.groupby(
            "station_id",
            sort=True,
        ):
            if station_id not in station_lookup.index:
                continue
            station = station_lookup.loc[station_id]
            model_data = model_by_station.get(station_id)
            if model_data is None or model_data.empty:
                continue
            filename = (
                f"jonas_meteogramm_{station_id}_"
                f"{safe_filename(station['name'])}.png"
            )
            plot_station_meteogram(
                station,
                model_data,
                jonas_data,
                METEOGRAM_OUTPUT_DIR / filename,
                run_timestamp,
            )
            created += 1
            if created % 50 == 0:
                log(f"  {created} Stationsmeteogramme erstellt.")

    log(f"Stationsmeteogramme erstellt: {created}")
    return created




# ============================================================================
# JONAS EVENT-BASED LEARNING – ERWEITERUNG
# ============================================================================

# Historische Ereignisse:
# Ein Ereignis liegt vor, wenn der DWD-Messwert außerhalb der gesamten
# verfügbaren Modellspanne liegt und gleichzeitig eine sonnige Wetterlage
# prognostiziert wurde.
#
# Die Anzahl unabhängiger Ereignistage bestimmt die Gewichtung:
# 1 Tag  = 66,7 %
# 2 Tage = 80,0 %
# 3 Tage = 85,7 %
# 5 Tage = 90,9 %
# 10 Tage = 95,2 %

EVENT_MIN_MODELS = 3
EVENT_HISTORY_SUNSHINE_FRACTION = 0.55

EVENT_CURRENT_SUNSHINE_START = 0.45
EVENT_CURRENT_SUNSHINE_FULL = 0.75

EVENT_CONFIDENCE_PRIOR_DAYS = 0.5
EVENT_MAX_CORRECTION_C = 12.0


def _jonas_daylight_hours(target_date, latitude):
    """Astronomisch mögliche Tageslänge in Stunden."""
    import math

    latitude = max(-89.8, min(89.8, float(latitude)))
    day_of_year = target_date.timetuple().tm_yday
    angle = 2.0 * math.pi / 365.0 * (day_of_year - 1)

    declination = (
        0.006918
        - 0.399912 * math.cos(angle)
        + 0.070257 * math.sin(angle)
        - 0.006758 * math.cos(2.0 * angle)
        + 0.000907 * math.sin(2.0 * angle)
        - 0.002697 * math.cos(3.0 * angle)
        + 0.001480 * math.sin(3.0 * angle)
    )

    latitude_rad = math.radians(latitude)
    zenith_rad = math.radians(90.833)

    denominator = (
        math.cos(latitude_rad)
        * math.cos(declination)
    )

    if abs(denominator) < 1e-10:
        return (
            24.0
            if latitude * math.sin(declination) > 0
            else 0.0
        )

    cos_hour_angle = (
        math.cos(zenith_rad) / denominator
        - math.tan(latitude_rad) * math.tan(declination)
    )

    if cos_hour_angle <= -1.0:
        return 24.0

    if cos_hour_angle >= 1.0:
        return 0.0

    return (
        24.0
        * math.acos(cos_hour_angle)
        / math.pi
    )


def _jonas_sunshine_fraction(value, target_date, latitude):
    """Sonnenscheindauer relativ zur astronomischen Tageslänge."""
    from datetime import date as date_type

    try:
        sunshine = float(value)
        latitude = float(latitude)
    except (TypeError, ValueError, OverflowError):
        return float("nan")

    if not math.isfinite(sunshine):
        return float("nan")

    if isinstance(target_date, str):
        target_date = parse_date(target_date)

    if not isinstance(target_date, date_type):
        return float("nan")

    possible = _jonas_daylight_hours(
        target_date,
        latitude,
    )

    if not math.isfinite(possible) or possible <= 0:
        return float("nan")

    return float(
        np.clip(sunshine / possible, 0.0, 1.0)
    )


def _jonas_season(target_date):
    """Meteorologische Jahreszeit."""
    month = target_date.month

    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "fruehling"
    if month in (6, 7, 8):
        return "sommer"

    return "herbst"


def build_historical_ensemble_events(
    history: pd.DataFrame,
    stations: pd.DataFrame,
) -> pd.DataFrame:
    """Erkennt historische Tage mit Messwerten außerhalb der Modellspanne.

    Die Berechnung erfolgt pro:
    - Station
    - Verifikationstag
    - Parameter
    - Vorlaufgruppe

    Zunächst werden Modellwerte desselben Tages zusammengeführt.
    Der DWD-Messwert wird mit dem Minimum und Maximum aller verfügbaren
    Modelle verglichen.

    Die historische Abweichung wird zusätzlich anhand der allgemeinen
    Modellbias-Korrektur betrachtet. So lernt JONAS nicht einfach erneut
    den ohnehin schon korrigierten allgemeinen Modellfehler.
    """
    columns = [
        "station_id",
        "bundesland",
        "datum",
        "parameter",
        "lead_bucket",
        "season",
        "messwert_dwd",
        "modell_min",
        "modell_max",
        "ensemble_korrigiert",
        "modellanzahl",
        "sunshine_fraction",
        "outside_range",
        "event_error",
        "event_gap",
    ]

    if history.empty:
        log(
            "HINWEIS: Keine Historie für die Ereigniserkennung vorhanden."
        )
        return pd.DataFrame(columns=columns)

    temperature = history[
        history["parameter"].isin(["TX", "TN"])
    ].copy()

    sunshine = history[
        history["parameter"] == "SunD1"
    ].copy()

    if temperature.empty or sunshine.empty:
        log(
            "HINWEIS: TX/TN oder historische Sonnenscheindaten fehlen. "
            "Die Ereignislernung bleibt zunächst neutral."
        )
        return pd.DataFrame(columns=columns)

    # Jeder historische Modellfehler wird zunächst um den allgemeinen
    # Medianfehler des jeweiligen Modells, Parameters und Vorlaufs bereinigt.
    temperature["modellbias"] = (
        temperature
        .groupby(
            ["modell", "parameter", "lead_bucket"]
        )["fehler"]
        .transform("median")
    )

    temperature["prognose_korrigiert"] = (
        temperature["prognose_modell"]
        - temperature["modellbias"]
    )

    # Zunächst je Modell und historischem Verifikationstag aggregieren.
    model_daily = (
        temperature
        .groupby(
            [
                "modell",
                "station_id",
                "bundesland",
                "datum",
                "parameter",
                "lead_bucket",
            ],
            as_index=False,
        )
        .agg(
            prognose_roh=("prognose_modell", "median"),
            prognose_korrigiert=("prognose_korrigiert", "median"),
            messwert_dwd=("messwert_dwd", "median"),
        )
    )

    # Daraus wird die gesamte Modellspanne für den historischen Tag gebildet.
    ensemble = (
        model_daily
        .groupby(
            [
                "station_id",
                "bundesland",
                "datum",
                "parameter",
                "lead_bucket",
            ],
            as_index=False,
        )
        .agg(
            messwert_dwd=("messwert_dwd", "median"),
            modell_min=("prognose_roh", "min"),
            modell_max=("prognose_roh", "max"),
            ensemble_korrigiert=("prognose_korrigiert", "median"),
            modellanzahl=("modell", "nunique"),
        )
    )

    # Sonnenscheinprognosen der einzelnen Modelle werden auf dieselbe
    # Station, denselben Tag und dieselbe Vorlaufgruppe bezogen.
    sunshine_daily = (
        sunshine
        .groupby(
            [
                "modell",
                "station_id",
                "datum",
                "lead_bucket",
            ],
            as_index=False,
        )
        .agg(
            sunshine_hours=("prognose_modell", "median")
        )
    )

    latitude_lookup = (
        stations
        .set_index("station_id")["latitude"]
        .to_dict()
    )

    sunshine_daily["latitude"] = (
        sunshine_daily["station_id"]
        .map(latitude_lookup)
    )

    sunshine_daily["sunshine_fraction"] = [
        _jonas_sunshine_fraction(
            row.sunshine_hours,
            row.datum,
            row.latitude,
        )
        for row in sunshine_daily.itertuples(index=False)
    ]

    sunshine_ensemble = (
        sunshine_daily
        .groupby(
            [
                "station_id",
                "datum",
                "lead_bucket",
            ],
            as_index=False,
        )
        .agg(
            sunshine_fraction=("sunshine_fraction", "median")
        )
    )

    ensemble = ensemble.merge(
        sunshine_ensemble,
        on=[
            "station_id",
            "datum",
            "lead_bucket",
        ],
        how="left",
        validate="many_to_one",
    )

    ensemble["outside_range"] = False
    ensemble["event_gap"] = 0.0

    tx_mask = ensemble["parameter"] == "TX"
    tn_mask = ensemble["parameter"] == "TN"

    # TX: Messwert liegt oberhalb des höchsten Modells.
    ensemble.loc[
        tx_mask,
        "outside_range",
    ] = (
        ensemble.loc[tx_mask, "messwert_dwd"]
        > ensemble.loc[tx_mask, "modell_max"]
    )

    ensemble.loc[
        tx_mask,
        "event_gap",
    ] = (
        ensemble.loc[tx_mask, "messwert_dwd"]
        - ensemble.loc[tx_mask, "modell_max"]
    )

    # TN: Messwert liegt unterhalb des niedrigsten Modells.
    ensemble.loc[
        tn_mask,
        "outside_range",
    ] = (
        ensemble.loc[tn_mask, "messwert_dwd"]
        < ensemble.loc[tn_mask, "modell_min"]
    )

    ensemble.loc[
        tn_mask,
        "event_gap",
    ] = (
        ensemble.loc[tn_mask, "modell_min"]
        - ensemble.loc[tn_mask, "messwert_dwd"]
    )

    # Vorzeichenbehafteter Fehler des bias-korrigierten Modellensembles:
    # TX-Ausreißer werden positiv, TN-Ausreißer negativ.
    ensemble["event_error"] = (
        ensemble["messwert_dwd"]
        - ensemble["ensemble_korrigiert"]
    )

    ensemble["season"] = (
        ensemble["datum"]
        .map(_jonas_season)
    )

    ensemble = ensemble[
        (ensemble["modellanzahl"] >= EVENT_MIN_MODELS)
        & ensemble["sunshine_fraction"].notna()
        & ensemble["event_error"].notna()
    ].copy()

    if ensemble.empty:
        log(
            "HINWEIS: Keine ausreichend belegten historischen "
            "Ensemble-Tage für die Ereignislernung."
        )
        return pd.DataFrame(columns=columns)

    event_mask = (
        ensemble["outside_range"]
        & (
            ensemble["sunshine_fraction"]
            >= EVENT_HISTORY_SUNSHINE_FRACTION
        )
    )

    event_count = int(event_mask.sum())
    event_days = int(
        ensemble.loc[event_mask, "datum"].nunique()
    )

    tx_events = int(
        (
            event_mask
            & (ensemble["parameter"] == "TX")
        ).sum()
    )

    tn_events = int(
        (
            event_mask
            & (ensemble["parameter"] == "TN")
        ).sum()
    )

    log(
        "Historische Modellspannen-Ereignisse: "
        f"{event_count} Stations-/Vorlaufereignisse an "
        f"{event_days} unterschiedlichen Tagen "
        f"(TX: {tx_events}, TN: {tn_events})"
    )

    return ensemble[columns].reset_index(drop=True)


def _jonas_calculate_event_effect(
    rows: pd.DataFrame,
    parameter: str,
) -> dict | None:
    """Ermittelt den zusätzlichen Fehler an sonnigen Modellspannen-Ereignissen.

    Die Ereignisfehler werden mit den normalen historischen Fehlern
    derselben Saison und Vorlaufgruppe verglichen.

    Jeder Verifikationstag zählt nur einmal, auch wenn mehrere Modelle
    oder benachbarte Stationen am selben Tag ein Ereignis zeigen.
    """
    if rows.empty:
        return None

    event_mask = (
        rows["outside_range"]
        & (
            rows["sunshine_fraction"]
            >= EVENT_HISTORY_SUNSHINE_FRACTION
        )
    )

    event_rows = rows[event_mask].copy()

    if event_rows.empty:
        return None

    # Pro Verifikationstag wird über die betreffenden Stationen ein
    # Tagesmedian gebildet. Damit werden räumlich korrelierte Stationswerte
    # nicht als unabhängige Tage gezählt.
    event_daily = (
        event_rows
        .groupby("datum")["event_error"]
        .median()
    )

    non_event_rows = rows[~event_mask].copy()

    if non_event_rows.empty:
        baseline = 0.0
    else:
        baseline_daily = (
            non_event_rows
            .groupby("datum")["event_error"]
            .median()
        )

        baseline = float(
            baseline_daily.median()
        )

    event_error = float(
        event_daily.median()
    )

    effect = event_error - baseline
    independent_days = int(event_daily.shape[0])

    # Keine Korrektur in der falschen Richtung:
    # TX soll bei diesem Ereignistyp nach oben, TN nach unten korrigieren.
    if parameter == "TX" and effect <= 0:
        return None

    if parameter == "TN" and effect >= 0:
        return None

    # Auch ein einzelner eindeutiger Tag erhält bereits 2/3 Gewicht.
    confidence = (
        independent_days
        / (
            independent_days
            + EVENT_CONFIDENCE_PRIOR_DAYS
        )
    )

    correction = effect * confidence

    return {
        "correction": float(correction),
        "raw_effect": float(effect),
        "baseline_error": float(baseline),
        "event_error": float(event_error),
        "event_days": independent_days,
        "confidence": float(confidence),
    }


def build_event_effect_lookup(event_history: pd.DataFrame) -> dict:
    """Berechnet Stations-, Bundesland- und Deutschlandeffekte einmalig."""
    lookup = {"station": {}, "state": {}, "germany": {}}
    if event_history.empty:
        return lookup

    group_columns = ["parameter", "lead_bucket", "season"]
    for base_key, base_rows in event_history.groupby(group_columns, sort=False):
        base_key = tuple(base_key)
        parameter = str(base_key[0])
        germany_effect = _jonas_calculate_event_effect(base_rows, parameter)
        if germany_effect is not None:
            lookup["germany"][base_key] = germany_effect

        for state, state_rows in base_rows.groupby("bundesland", sort=False):
            effect = _jonas_calculate_event_effect(state_rows, parameter)
            if effect is not None:
                lookup["state"][base_key + (str(state),)] = effect

        for station_id, station_rows in base_rows.groupby("station_id", sort=False):
            effect = _jonas_calculate_event_effect(station_rows, parameter)
            if effect is not None:
                lookup["station"][base_key + (str(station_id),)] = effect

    log(
        "Ereignis-Lookups vorbereitet: "
        f"{len(lookup['station']):,} Stationen, "
        f"{len(lookup['state']):,} Bundeslandgruppen, "
        f"{len(lookup['germany']):,} Deutschlandgruppen."
    )
    return lookup


def estimate_ensemble_event_correction(
    event_history: pd.DataFrame,
    parameter: str,
    bucket: str,
    state: str,
    station_id: str,
    forecast_date: str,
    current_sunshine_fraction: float,
    event_lookup: dict | None = None,
) -> dict:
    """Schätzt eine zusätzliche JONAS-Korrektur aus historischen Ereignissen.

    Räumliche Priorität:
    1. Station
    2. Bundesland
    3. Deutschland

    Sobald auf einer Ebene vergleichbare Ereignisse vorhanden sind, werden
    diese genutzt. Die Zahl der unabhängigen Ereignistage bestimmt direkt
    deren Gewichtung. Es gibt keine Mindestanzahl von acht oder zehn Tagen.
    """
    neutral = {
        "correction": 0.0,
        "event_days": 0,
        "confidence": 0.0,
        "raw_effect": 0.0,
        "scope": "keine historischen Ereignisse",
        "sunshine_fraction": current_sunshine_fraction,
        "activation": 0.0,
    }

    if event_history.empty:
        return neutral

    try:
        fraction = float(current_sunshine_fraction)
    except (TypeError, ValueError, OverflowError):
        return neutral

    if not math.isfinite(fraction):
        return neutral

    # Bei einer aktuellen trüben Prognose wird keine sonnige
    # Strahlungswetterlagen-Korrektur angewendet.
    if fraction < EVENT_CURRENT_SUNSHINE_START:
        return neutral

    span = (
        EVENT_CURRENT_SUNSHINE_FULL
        - EVENT_CURRENT_SUNSHINE_START
    )

    activation = float(
        np.clip(
            (fraction - EVENT_CURRENT_SUNSHINE_START) / span,
            0.0,
            1.0,
        )
    )

    target_date = parse_date(forecast_date)

    if target_date is None:
        return neutral

    season = _jonas_season(target_date)

    selected = None

    if event_lookup is not None:
        base_key = (parameter, bucket, season)
        effect = event_lookup["station"].get(base_key + (station_id,))
        if effect is not None:
            selected = {**effect, "scope": "Station"}
        else:
            effect = event_lookup["state"].get(base_key + (state,))
            if effect is not None:
                selected = {**effect, "scope": "Bundesland"}
            else:
                effect = event_lookup["germany"].get(base_key)
                if effect is not None:
                    selected = {**effect, "scope": "Deutschland"}
    else:
        base = event_history[
            (event_history["parameter"] == parameter)
            & (event_history["lead_bucket"] == bucket)
            & (event_history["season"] == season)
        ].copy()

        if base.empty:
            return neutral

        # Bei lokalen Ereignissen wird die Stationshistorie verwendet.
        # Gibt es dort keine Ereignisse, wird auf Bundesland und Deutschland
        # zurückgegriffen.
        scopes = [
            ("Station", base[base["station_id"] == station_id]),
            ("Bundesland", base[base["bundesland"] == state]),
            ("Deutschland", base),
        ]

        for scope_name, scope_rows in scopes:
            if scope_rows.empty:
                continue
            effect = _jonas_calculate_event_effect(scope_rows, parameter)
            if effect is not None:
                selected = {**effect, "scope": scope_name}
                break

    if selected is None:
        return neutral

    correction = (
        selected["correction"]
        * activation
    )

    correction = float(
        np.clip(
            correction,
            -EVENT_MAX_CORRECTION_C,
            EVENT_MAX_CORRECTION_C,
        )
    )

    return {
        "correction": correction,
        "event_days": selected["event_days"],
        "confidence": selected["confidence"],
        "raw_effect": selected["raw_effect"],
        "scope": selected["scope"],
        "sunshine_fraction": fraction,
        "activation": activation,
    }


def derive_tgk_from_tx_tn(
    forecast_df: pd.DataFrame,
) -> pd.DataFrame:
    """Leitet TGK für Stationen, Bundesländer und Deutschland aus TX - TN ab."""
    result = forecast_df.copy()

    identity_columns = [
        "record_type",
        "station_id",
        "region",
        "forecast_date",
    ]

    # Der bisherige Lookup verwendete bei doppelten Schlüsseln den letzten
    # Datensatz. drop_duplicates(keep="last") erhält genau dieses Verhalten.
    tx_rows = (
        result[result["parameter"] == "TX"]
        .drop_duplicates(identity_columns, keep="last")
        .set_index(identity_columns)
    )
    tn_rows = (
        result[result["parameter"] == "TN"]
        .drop_duplicates(identity_columns, keep="last")
        .set_index(identity_columns)
    )
    tgk_indices = result.index[result["parameter"] == "TGK"]
    if len(tgk_indices) == 0:
        log("TGK aus TX minus TN abgeleitet: 0 Werte")
        return result

    tgk_rows = result.loc[tgk_indices]
    tgk_keys = pd.MultiIndex.from_frame(tgk_rows[identity_columns])
    tx = tx_rows.reindex(tgk_keys)
    tn = tn_rows.reindex(tgk_keys)

    def numeric_values(series: pd.Series) -> pd.Series:
        values = pd.to_numeric(series, errors="coerce")
        return values.where(np.isfinite(values) & values.gt(-999))

    tx_value = numeric_values(tx["prognose_jonas"])
    tn_value = numeric_values(tn["prognose_jonas"])
    valid = tx_value.notna() & tn_value.notna()

    if not valid.any():
        log("TGK aus TX minus TN abgeleitet: 0 Werte")
        return result

    valid_indices = tgk_indices[valid.to_numpy()]
    tgk_value = (tx_value[valid] - tn_value[valid]).clip(lower=0.0)

    result.loc[valid_indices, "prognose_jonas"] = tgk_value.to_numpy(dtype=float)

    tx_lower = numeric_values(tx["unsicherheit_unten"])
    tx_upper = numeric_values(tx["unsicherheit_oben"])
    tn_lower = numeric_values(tn["unsicherheit_unten"])
    tn_upper = numeric_values(tn["unsicherheit_oben"])
    uncertainty_valid = (
        valid
        & tx_lower.notna()
        & tx_upper.notna()
        & tn_lower.notna()
        & tn_upper.notna()
    )

    lower = pd.Series(np.nan, index=tgk_indices, dtype=float)
    upper = pd.Series(np.nan, index=tgk_indices, dtype=float)
    if uncertainty_valid.any():
        lower_values = (tx_lower[uncertainty_valid] - tn_upper[uncertainty_valid]).clip(lower=0.0)
        upper_values = (tx_upper[uncertainty_valid] - tn_lower[uncertainty_valid]).clip(lower=0.0)
        swap = lower_values > upper_values
        lower_values, upper_values = (
            lower_values.where(~swap, upper_values),
            upper_values.where(~swap, lower_values),
        )
        uncertainty_indices = tgk_indices[uncertainty_valid.to_numpy()]
        lower.loc[uncertainty_indices] = lower_values.to_numpy(dtype=float)
        upper.loc[uncertainty_indices] = upper_values.to_numpy(dtype=float)

    result.loc[valid_indices, "unsicherheit_unten"] = lower.loc[valid_indices].to_numpy()
    result.loc[valid_indices, "unsicherheit_oben"] = upper.loc[valid_indices].to_numpy()
    result.loc[valid_indices, "unsicherheit_breite"] = (
        upper.loc[valid_indices] - lower.loc[valid_indices]
    ).to_numpy()
    result.loc[valid_indices, "unsicherheit_methode"] = (
        "Aus JONAS-TX minus JONAS-TN abgeleitet"
    )

    log(f"TGK aus TX minus TN abgeleitet: {len(valid_indices):,} Werte")
    return result


# ============================================================================
# JONAS-PROGNOSE – ereignisbasierte Erweiterung
# ============================================================================

def calculate_jonas_forecasts(
    model_forecasts: pd.DataFrame,
    history: pd.DataFrame,
    run_timestamp: datetime,
    stations: pd.DataFrame,
    event_history: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Berechnet JONAS mit zusätzlicher ereignisbasierter TX-/TN-Korrektur."""
    output_rows = []

    detail_lookup = {}

    if event_history is None:
        event_history = build_historical_ensemble_events(
            history,
            stations,
        )

    # Die historische Vergleichstabelle wird nur einmal aggregiert. Sämtliche
    # späteren Bias-, Güte- und Unsicherheitsabfragen laufen über Lookups.
    history_lookup = build_history_lookup(history)
    event_lookup = build_event_effect_lookup(event_history)

    # Aktuelle Sonnenscheinprognose: Median der astronomisch normierten
    # Sonnenscheinanteile aller verfügbaren Modelle.
    sun_rows = model_forecasts[
        model_forecasts["parameter"] == "SunD1"
    ].copy()

    if not sun_rows.empty:
        sun_rows["sunshine_fraction"] = [
            _jonas_sunshine_fraction(
                row.value,
                parse_date(row.forecast_date),
                row.latitude,
            )
            for row in sun_rows.itertuples(index=False)
        ]

        current_sunshine = (
            sun_rows
            .groupby(
                [
                    "station_id",
                    "forecast_date",
                ]
            )["sunshine_fraction"]
            .median()
            .to_dict()
        )
    else:
        current_sunshine = {}

    event_adjustment_count = 0
    event_adjustment_sum = 0.0
    event_days_used = 0

    group_columns = ["forecast_date", "station_id", "parameter"]
    forecast_rows = model_forecasts.sort_values(
        group_columns,
        kind="stable",
    )
    total_groups = int(forecast_rows[group_columns].drop_duplicates().shape[0])
    calculation_started = time_module.perf_counter()

    column_index = {name: index for index, name in enumerate(forecast_rows.columns)}
    date_index = column_index["forecast_date"]
    station_id_index = column_index["station_id"]
    parameter_index = column_index["parameter"]
    model_index = column_index["modell"]
    bucket_index = column_index["lead_bucket"]
    state_index = column_index["bundesland"]
    value_index = column_index["value"]
    lead_hours_index = column_index["lead_hours"]
    run_init_index = column_index["modelllauf_utc"]
    name_index = column_index["name"]
    latitude_index = column_index["latitude"]
    longitude_index = column_index["longitude"]
    height_index = column_index["stationshoehe"]

    forecast_iterator = itertools_groupby(
        forecast_rows.itertuples(index=False, name=None),
        key=lambda row: (
            row[date_index],
            row[station_id_index],
            row[parameter_index],
        ),
    )

    for group_number, ((forecast_date, station_id, parameter), rows_iterator) in enumerate(
        forecast_iterator,
        start=1,
    ):
        group_records = list(rows_iterator)
        station = group_records[0]
        state = str(station[state_index])

        bucket_counts = Counter(str(row[bucket_index]) for row in group_records)
        dominant_bucket = min(bucket_counts, key=lambda bucket: (-bucket_counts[bucket], bucket))

        bucket_by_model = {
            str(row[model_index]): str(row[bucket_index])
            for row in group_records
        }

        available = []
        corrected_values = []
        model_weights = []

        corrections = {}
        model_value_map = {}
        training_counts = {}

        for row in group_records:
            model = row[model_index]

            bias, local_rows, local_days = estimate_model_bias(
                history,
                model,
                parameter,
                row[bucket_index],
                state,
                station_id,
                history_lookup,
            )

            corrected = apply_physical_bounds(
                parameter,
                float(row[value_index]) - bias,
            )

            available.append(model)
            corrected_values.append(corrected)

            corrections[model] = bias
            model_value_map[model] = float(row[value_index])
            training_counts[model] = local_days

        weights_by_model = model_skill_weights(
            history,
            parameter,
            bucket_by_model,
            available,
            state,
            station_id,
            history_lookup,
        )

        for model in available:
            model_weights.append(
                weights_by_model.get(model, 0.0)
            )

        if parameter == "RR1c":
            base_jonas_value = float(
                np.average(
                    corrected_values,
                    weights=model_weights,
                )
            )

            rain_probability = 100.0 * sum(
                weights_by_model.get(model, 0.0)
                for model, raw_value in model_value_map.items()
                if raw_value >= 0.1
            )

        else:
            base_jonas_value = weighted_quantile(
                corrected_values,
                model_weights,
                0.50,
            )

            rain_probability = np.nan

        # Erst wird der reguläre JONAS-Wert berechnet.
        # Danach wird die aus tatsächlichen Modellspannen-Ereignissen
        # gelernte Abweichung zusätzlich angewendet.
        event_info = {
            "correction": 0.0,
            "event_days": 0,
            "confidence": 0.0,
            "raw_effect": 0.0,
            "scope": "nicht anwendbar",
            "sunshine_fraction": np.nan,
            "activation": 0.0,
        }

        if parameter in {"TX", "TN"}:
            current_fraction = current_sunshine.get(
                (
                    station_id,
                    forecast_date,
                ),
                np.nan,
            )

            event_info = estimate_ensemble_event_correction(
                event_history,
                parameter,
                dominant_bucket,
                state,
                station_id,
                forecast_date,
                current_fraction,
                event_lookup,
            )

        event_correction = float(
            event_info["correction"]
        )

        jonas_value = (
            float(base_jonas_value)
            + event_correction
        )

        jonas_value = apply_physical_bounds(
            parameter,
            jonas_value,
        )

        if abs(event_correction) >= 0.05:
            event_adjustment_count += 1
            event_adjustment_sum += event_correction
            event_days_used = max(
                event_days_used,
                int(event_info["event_days"]),
            )

        # Die Unsicherheit wird zunächst um den normalen JONAS-Wert
        # berechnet und danach um dieselbe Ereigniskorrektur verschoben.
        lower, upper, uncertainty_method, uncertainty_rows, uncertainty_days = (
            estimate_uncertainty(
                history,
                parameter,
                dominant_bucket,
                float(base_jonas_value),
                corrected_values,
                model_weights,
                history_lookup,
            )
        )

        if np.isfinite(lower):
            lower += event_correction

        if np.isfinite(upper):
            upper += event_correction

        lower = (
            apply_physical_bounds(parameter, lower)
            if np.isfinite(lower)
            else np.nan
        )

        upper = (
            apply_physical_bounds(parameter, upper)
            if np.isfinite(upper)
            else np.nan
        )

        if (
            np.isfinite(lower)
            and np.isfinite(upper)
            and lower > upper
        ):
            lower, upper = upper, lower

        lead_hours = float(
            np.average(
                [float(row[lead_hours_index]) for row in group_records]
            )
        )
        run_init_values = [
            row[run_init_index]
            for row in group_records
            if pd.notna(row[run_init_index])
        ]
        run_init = max(run_init_values) if run_init_values else pd.NaT

        detail = {
            "prognose_jonas": jonas_value,
            "unsicherheit_unten": lower,
            "unsicherheit_oben": upper,
            "unsicherheit_breite": (
                upper - lower
                if np.isfinite(lower) and np.isfinite(upper)
                else np.nan
            ),
            "unsicherheit_methode": uncertainty_method,
            "unsicherheit_trainingsfaelle": uncertainty_rows,
            "unsicherheit_verifikationstage": uncertainty_days,
            "niederschlagswahrscheinlichkeit": rain_probability,
            "modellanzahl": len(available),
            "modelle": ",".join(
                sorted(
                    available,
                    key=MODEL_ORDER.index,
                )
            ),
            "modellgewichte_json": json.dumps(
                {
                    model: round(
                        float(weights_by_model.get(model, 0.0)),
                        6,
                    )
                    for model in sorted(
                        available,
                        key=MODEL_ORDER.index,
                    )
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "bias_korrekturen_json": json.dumps(
                {
                    model: round(
                        float(corrections[model]),
                        4,
                    )
                    for model in sorted(
                        available,
                        key=MODEL_ORDER.index,
                    )
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "ereigniskorrektur": event_correction,
            "ereignis_rohe_abweichung": event_info["raw_effect"],
            "ereignis_verifikationstage": event_info["event_days"],
            "ereignis_vertrauen": event_info["confidence"],
            "ereignis_ebene": event_info["scope"],
            "sonnenscheinanteil_aktuell": event_info["sunshine_fraction"],
            "sonnenschein_aktivierung": event_info["activation"],
            "trainingsfaelle_station": int(
                sum(training_counts.values())
            ),
            "vorlauf_stunden": lead_hours,
            "vorlauf_tage": lead_hours / 24.0,
            "modelllauf_utc_neuester": (
                run_init.isoformat()
                if pd.notna(run_init)
                else ""
            ),
        }

        detail_lookup[
            (
                station_id,
                forecast_date,
                parameter,
            )
        ] = {
            **detail,
            "model_values": model_value_map,
            "model_weights": weights_by_model,
        }

        output_rows.append({
            "run_timestamp_utc": run_timestamp.isoformat(
                timespec="seconds"
            ),
            "forecast_date": str(forecast_date),
            "forecast_day": (
                date.fromisoformat(str(forecast_date))
                - run_timestamp.astimezone(LOCAL_TZ).date()
            ).days + 1,
            "record_type": "station",
            "region": state,
            "station_id": station_id,
            "name": station[name_index],
            "bundesland": state,
            "latitude": float(station[latitude_index]),
            "longitude": float(station[longitude_index]),
            "stationshoehe": station[height_index],
            "parameter": parameter,
            "parameter_name": PARAMETERS[parameter]["name"],
            "einheit": PARAMETERS[parameter]["unit"],
            **detail,
        })

        if group_number % 1000 == 0 or group_number == total_groups:
            elapsed = time_module.perf_counter() - calculation_started
            log(
                f"JONAS-Berechnung: {group_number:,}/{total_groups:,} Gruppen "
                f"({group_number / max(total_groups, 1):.0%}), "
                f"{elapsed / 60.0:.1f} min."
            )

    if event_adjustment_count:
        mean_adjustment = (
            event_adjustment_sum
            / event_adjustment_count
        )

        log(
            "Ereignisbasierte TX-/TN-Korrekturen angewendet: "
            f"{event_adjustment_count:,} Werte; "
            f"mittlere Korrektur {mean_adjustment:+.2f} °C; "
            f"maximale verwendete Zahl unabhängiger Ereignistage "
            f"{event_days_used}"
        )
    else:
        log(
            "Keine ereignisbasierte TX-/TN-Korrektur angewendet. "
            "Es lagen keine passenden historischen Ausreißer-Ereignisse "
            "für die aktuelle sonnige Wetterlage vor."
        )

    station_df = pd.DataFrame(output_rows)

    if station_df.empty:
        raise RuntimeError(
            "JONAS konnte aus den Modellwerten keine Stationsprognosen berechnen."
        )

    # TGK wird aus den fertigen JONAS-TX- und TN-Werten gebildet.
    station_df = derive_tgk_from_tx_tn(
        station_df
    )

    aggregate_rows = []

    for (
        forecast_date,
        parameter,
    ), parameter_rows in station_df.groupby(
        [
            "forecast_date",
            "parameter",
        ],
        sort=True,
    ):
        for state, state_rows in parameter_rows.groupby(
            "bundesland",
            sort=True,
        ):
            aggregate_rows.append(
                make_aggregate_row(
                    state_rows,
                    forecast_date,
                    parameter,
                    "bundesland",
                    state,
                    run_timestamp,
                )
            )

        aggregate_rows.append(
            make_aggregate_row(
                parameter_rows,
                forecast_date,
                parameter,
                "deutschland",
                "Deutschland",
                run_timestamp,
            )
        )

    aggregate_df = pd.DataFrame(
        aggregate_rows
    )

    result_df = pd.concat(
        [
            station_df,
            aggregate_df,
        ],
        ignore_index=True,
    )

    # Auch die Bundesland- und Deutschlandwerte für TGK werden exakt
    # aus den entsprechenden JONAS-TX- und TN-Werten abgeleitet.
    result_df = derive_tgk_from_tx_tn(
        result_df
    )

    return result_df, detail_lookup


# ============================================================================
# STATIONSMETEOGRAMME – TABELLENFORM
# ============================================================================

_PIL_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def _get_meteogram_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (int(size), bool(bold))
    cached = _PIL_FONT_CACHE.get(key)
    if cached is not None:
        return cached

    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates = [
        Path(matplotlib.get_data_path()) / "fonts" / "ttf" / filename,
        Path("/usr/share/fonts/truetype/dejavu") / filename,
        Path("/usr/share/fonts/dejavu") / filename,
        Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            font = ImageFont.truetype(str(candidate), size=size)
            _PIL_FONT_CACHE[key] = font
            return font

    # Pillow kann bei fehlender Systemschrift auf die eingebaute Bitmap-Schrift
    # zurückfallen; in der normalen GitHub- und Matplotlib-Umgebung wird oben
    # DejaVu Sans gefunden.
    font = ImageFont.load_default()
    _PIL_FONT_CACHE[key] = font
    return font


def _meteogram_value_text(value: object) -> str:
    number = parse_number(value)
    return "–" if number is None else f"{number:.1f}".replace(".", ",")


def plot_station_meteogram(
    station: pd.Series,
    station_model_data: pd.DataFrame,
    station_jonas_data: pd.DataFrame,
    output_file: Path,
    run_timestamp: datetime,
) -> None:
    """Schnelle tabellarische Darstellung mit Pillow statt Matplotlib-Tabellen."""
    parameters = [
        ("TX", "TX", "Tageshöchsttemperatur", "°C"),
        ("TN", "TN", "Tagestiefsttemperatur", "°C"),
        ("TG", "TGK", "Temperaturspanne", "K"),
        ("TT", "TTT", "Tagesmitteltemperatur", "°C"),
    ]

    dates = sorted(station_jonas_data["forecast_date"].unique())
    if not dates:
        return

    station_id = station.get("station_id", station.name)
    height = pd.to_numeric(station.get("stationshoehe"), errors="coerce")
    height_text = (
        f"{height:.0f} m ü. NHN"
        if pd.notna(height)
        else "Höhe unbekannt"
    )

    # Etwa 57 % der bisherigen Pixelzahl bei identischem Seitenverhältnis.
    # Das vermeidet einen Großteil der PNG-Arbeit und bleibt forumstauglich.
    image = Image.new("RGB", (1600, 916), "white")
    draw = ImageDraw.Draw(image)

    title_font = _get_meteogram_font(21, bold=True)
    subtitle_font = _get_meteogram_font(12)
    panel_title_font = _get_meteogram_font(13, bold=True)
    header_font = _get_meteogram_font(7, bold=True)
    value_font = _get_meteogram_font(9)
    date_font = _get_meteogram_font(9, bold=True)
    footer_font = _get_meteogram_font(10)

    title = f"JONAS – {station['name']}"
    draw.text(
        (800, 13),
        title,
        font=title_font,
        fill="#263445",
        anchor="mt",
    )
    subtitle = (
        f"{station['bundesland']}  |  DWD-Station {station_id}  |  "
        f"{height_text}  |  Prognoselauf "
        f"{run_timestamp.strftime('%d.%m.%Y %H:%M')} UTC"
    )
    draw.text(
        (800, 47),
        subtitle,
        font=subtitle_font,
        fill="#687586",
        anchor="mt",
    )

    column_labels = ["Datum"] + [
        MODEL_LABELS[model] for model in MODEL_ORDER
    ] + ["JONAS"]
    model_column_widths = [64 if model == "dmi-harmonie" else 52 for model in MODEL_ORDER]
    column_widths = [65] + model_column_widths + [73]
    table_width = sum(column_widths)
    panel_width = 744
    panel_x_positions = [40, 816]
    panel_y_positions = [82, 472]
    row_height = 20
    table_top_offset = 29
    last_column = len(column_labels) - 1

    # Nur die vier Tabellen wie bisher; Modelle und JONAS bleiben unverändert.
    for panel_index, (
        display_parameter,
        archive_parameter,
        description,
        unit,
    ) in enumerate(parameters):
        panel_x = panel_x_positions[panel_index % 2]
        panel_y = panel_y_positions[panel_index // 2]
        table_x = panel_x + (panel_width - table_width) // 2
        table_y = panel_y + table_top_offset

        panel_title = f"{display_parameter} – {description} ({unit})"
        draw.text(
            (panel_x + panel_width // 2, panel_y + 1),
            panel_title,
            font=panel_title_font,
            fill="#344054",
            anchor="mt",
        )

        model_parameter = station_model_data[
            station_model_data["parameter"] == archive_parameter
        ]
        jonas_parameter = station_jonas_data[
            station_jonas_data["parameter"] == archive_parameter
        ]

        model_values = {
            (str(row.forecast_date), str(row.modell)): row.value
            for row in model_parameter.itertuples(index=False)
        }
        jonas_values = {
            str(row.forecast_date): row.prognose_jonas
            for row in jonas_parameter.itertuples(index=False)
        }

        table_rows = []
        for forecast_date in dates:
            date_key = str(forecast_date)
            values = [pd.to_datetime(forecast_date).strftime("%d.%m.")]
            for model in MODEL_ORDER:
                values.append(_meteogram_value_text(
                    model_values.get((date_key, model))
                ))
            values.append(_meteogram_value_text(jonas_values.get(date_key)))
            table_rows.append(values)

        for row_index in range(len(table_rows) + 1):
            cell_y0 = table_y + row_index * row_height
            cell_y1 = cell_y0 + row_height
            for column_index, column_width in enumerate(column_widths):
                cell_x0 = table_x + sum(column_widths[:column_index])
                cell_x1 = cell_x0 + column_width

                if row_index == 0:
                    fill = "#d9eee2" if column_index == last_column else "#e9eff4"
                elif column_index == 0:
                    fill = "#f0f3f6"
                elif column_index == last_column:
                    fill = "#edf7f0"
                else:
                    fill = "#f8fafc" if row_index % 2 == 0 else "#ffffff"

                draw.rectangle(
                    (cell_x0, cell_y0, cell_x1, cell_y1),
                    fill=fill,
                    outline="#d7dde4",
                    width=1,
                )
                text = (
                    column_labels[column_index]
                    if row_index == 0
                    else table_rows[row_index - 1][column_index]
                )
                if row_index == 0:
                    font = header_font
                    color = "#11623a" if column_index == last_column else "#263445"
                elif column_index == 0:
                    font = date_font
                    color = "#344054"
                elif column_index == last_column:
                    font = value_font
                    color = "#11623a"
                else:
                    font = value_font
                    color = "#344054"

                draw.text(
                    ((cell_x0 + cell_x1) // 2, (cell_y0 + cell_y1) // 2),
                    text,
                    font=font,
                    fill=color,
                    anchor="mm",
                )

    footer = (
        "TG entspricht TGK, TT entspricht TTT. "
        "Leere Werte bedeuten, dass für das Modell keine Stationsprognose vorliegt."
    )
    draw.text(
        (800, 884),
        footer,
        font=footer_font,
        fill="#687586",
        anchor="mt",
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    image.save(
        output_file,
        format="PNG",
        optimize=False,
        compress_level=1,
    )



# ============================================================================
# HAUPTPROGRAMM
# ============================================================================

def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    now_utc = datetime.now(timezone.utc).replace(microsecond=0)
    today = now_utc.astimezone(LOCAL_TZ).date()

    log("=" * 78)
    log("JONAS – EIGENSTÄNDIGE MULTI-MODELL-PROGNOSE (VERSION 1)")
    log("Gleichgewichtete Modellklassen; lernende Bias-Korrektur und Modellgewichte")
    log("Bestehende Modellpipelines bleiben unverändert.")
    log("=" * 78)
    log(f"JONAS-Lauf: {now_utc.isoformat()}")
    log(f"Prognosezeitraum: {today:%d.%m.%Y} bis {(today + timedelta(days=FORECAST_HORIZON_DAYS - 1)):%d.%m.%Y}")

    stations = load_stations()
    history = load_historical_comparisons(today)
    model_forecasts = load_current_model_forecasts(stations, today, now_utc)

    run_timestamp = datetime.now(timezone.utc).replace(microsecond=0)
    jonas_forecasts, _ = calculate_jonas_forecasts(
        model_forecasts,
        history,
        run_timestamp,
        stations,
    )

    ARCHIVE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    JONAS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = save_forecast_archive(jonas_forecasts, run_timestamp)

    log(f"\nJONAS-Archiv: {archive_path}")
    log(f"JONAS-Datensätze: {len(jonas_forecasts):,}")
    station_count = jonas_forecasts[jonas_forecasts["record_type"] == "station"]["station_id"].nunique()
    day_count = jonas_forecasts["forecast_date"].nunique()
    log(f"Stationen mit JONAS-Wert: {station_count}")
    log(f"Prognosetage mit Daten: {day_count}")

    germany = load_germany()
    maps_created = create_all_maps(
        germany,
        jonas_forecasts,
        run_timestamp,
    )
    meteograms_created = create_all_meteograms(
        stations,
        model_forecasts,
        jonas_forecasts,
        run_timestamp,
    )

    log("\n" + "=" * 78)
    log("JONAS-PROGNOSE ERFOLGREICH ERSTELLT")
    log(f"Archiv: {archive_path}")
    log(f"Deutschlandkarten: {MAP_OUTPUT_DIR} ({maps_created})")
    log(f"Stationsmeteogramme: {METEOGRAM_OUTPUT_DIR} ({meteograms_created})")
    if history.empty:
        log("WARNUNG: Keine historische Verifikation verfügbar; Modellgewichte/Bias starten neutral.")
    log("Hinweis: Unsicherheitsbereiche sind in Version 1 noch nicht JONAS-kalibriert.")
    log("=" * 78)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log(f"FEHLER: {error}")
        raise
