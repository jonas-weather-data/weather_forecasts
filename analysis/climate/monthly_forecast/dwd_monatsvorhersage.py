#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Monatsdiagramme im Stil der bisherigen C#-Diagramme.

Datenquellen:
- DWD-Tagesarchiv: data/observations/dwd/daily/YYYY-MM.csv.gz
- Modellarchive: bestehende Monatsarchive der sieben zugelassenen Modelle
- Monats-Durchschnittswerte: data/reference/climate/monthly_averages_91_20.csv
- Tages-Durchschnittswerte und Korrekturfaktoren: data/reference/climate/daily_averages_91_20.csv

Es werden keine Wetter-APIs aufgerufen. ICON-D2, ALADIN, DMI-HARMONIE
und ICON-EU werden nicht berücksichtigt.

Aufruf:
    python analysis/climate/monthly_forecast/dwd_monatsvorhersage.py
    python analysis/climate/monthly_forecast/dwd_monatsvorhersage.py --date 2026-12-21
"""

# MONTHLY-MODEL-AVAILABILITY-V1

from __future__ import annotations

import argparse
import calendar
import csv
import gzip
import math
import re
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
except ImportError as exc:  # pragma: no cover - depends on local environment
    raise SystemExit(
        "Matplotlib fehlt. Installiere es mit: python -m pip install matplotlib"
    ) from exc


# ============================================================================
# KONFIGURATION
# ============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
MAX_RUN_AGE_DAYS = 10
STATE_EXCLUDE = {"Berlin", "Bremen", "Hamburg"}
EXPECTED_STATE_COUNT = 13

# ICON-D2, ALADIN, DMI-HARMONIE und ICON-EU sind bewusst ausgeschlossen.
# Die Dateipfade und Präfixe entsprechen dem tatsächlichen Repository-Aufbau.
MODEL_ARCHIVES: dict[str, tuple[str, str]] = {
    "mosmix": (
        "models/mosmix/output/germany/forecast_values",
        "mosmix_forecast_archive_",
    ),
    "icon": ("models/icon/code/icon_archive", "icon_"),
    "gfs": ("models/gfs/code/gfs_archive", "gfs_"),
    "ifs": ("models/ifs/code/ifs_archive", "ifs_"),
    "aifs": ("models/aifs/code/aifs_archive", "aifs_"),
    "ukmo": ("models/ukmo/code/ukmo_archive", "ukmo_"),
    "gem": ("models/gem/code/gem_archive", "gem_"),
}

MODEL_LABELS = {
    "mosmix": "MOSMIX",
    "icon": "ICON",
    "gfs": "GFS",
    "ifs": "IFS",
    "aifs": "AIFS",
    "ukmo": "UKMO",
    "gem": "GEM",
}

# Farben der bisherigen C#-Diagramme (ModelColors.cs); für die vier
# zusätzlichen Modelle wurden dazu passende, unterscheidbare Farben ergänzt.
MODEL_COLORS = {
    "mosmix": "#0057B7",
    "icon": "#8B008B",
    "gfs": "#C8A500",
    "ifs": "#C80028",
    "aifs": "#D77620",
    "ukmo": "#00A0A0",
    "gem": "#824B1E",
}

COLOR_OBS = "#009600"
COLOR_CLIMATE = "#464646"

PARAMETERS = {
    "TTT": {
        "label": "Temperatur",
        "unit": "°C",
        "observation_field": "temperatur_mittel_c",
        "chart_file": "temperatur_monat.png",
        "title": "Fortlaufendes Temperaturmittel",
        "axis": "°C",
        "kind": "mean",
        "decimals": 2,
    },
    "RR1c": {
        "label": "Niederschlag",
        "unit": "mm",
        "observation_field": "niederschlag_mm",
        "chart_file": "regen_monat.png",
        "title": "Niederschlag",
        "axis": "mm",
        "kind": "sum",
        "decimals": 1,
    },
    "SunD1": {
        "label": "Sonnenschein",
        "unit": "h",
        "observation_field": "sonnenscheindauer_h",
        "chart_file": "sonne_monat.png",
        "title": "Sonnenschein",
        "axis": "h",
        "kind": "sum",
        "decimals": 1,
    },
}

MONTH_NAMES_DE = (
    "Januar", "Februar", "März", "April", "Mai", "Juni",
    "Juli", "August", "September", "Oktober", "November", "Dezember",
)


# ============================================================================
# ALLGEMEINE HILFSFUNKTIONEN
# ============================================================================

def log(message: str) -> None:
    print(message, flush=True)


def parse_number(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null", "na", "n/a", "-"}:
        return None
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    try:
        number = float(text)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number <= -999 or number >= 9990:
        return None
    return number


def parse_date(value: object) -> date | None:
    text = str(value or "").strip()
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
            continue
    return None


def normalize_station_id(value: object) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    if not re.fullmatch(r"\d{1,5}", text):
        return ""
    return text.zfill(5)


def normalized_row(raw: dict[str, object]) -> dict[str, str]:
    return {
        str(key).strip().lstrip("\ufeff").casefold():
        (str(value).strip() if value is not None else "")
        for key, value in raw.items()
        if key is not None
    }


def detect_delimiter(header: str) -> str:
    return max((",", ";", "\t", "|"), key=header.count)


def read_csv_dicts(path: Path, delimiter: str | None = None) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        first_line = handle.readline()
        if not first_line:
            return []
        separator = delimiter or detect_delimiter(first_line)
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=separator)
        return [normalized_row(row) for row in reader]


def month_sequence(first: date, last: date) -> list[str]:
    current = date(first.year, first.month, 1)
    final = date(last.year, last.month, 1)
    months: list[str] = []
    while current <= final:
        months.append(current.strftime("%Y-%m"))
        current = date(current.year + (current.month == 12), current.month % 12 + 1, 1)
    return months


def last_sunday(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    value = date(year, month, last_day)
    return value - timedelta(days=(value.weekday() + 1) % 7)


def berlin_offset(now_utc: datetime | None = None) -> tuple[int, str]:
    now_utc = now_utc or datetime.now(timezone.utc)
    dst_start = datetime.combine(last_sunday(now_utc.year, 3), time(1), tzinfo=timezone.utc)
    dst_end = datetime.combine(last_sunday(now_utc.year, 10), time(1), tzinfo=timezone.utc)
    if dst_start <= now_utc < dst_end:
        return 2, "MESZ"
    return 1, "MEZ"


def berlin_today() -> date:
    now_utc = datetime.now(timezone.utc)
    offset, _ = berlin_offset(now_utc)
    return (now_utc + timedelta(hours=offset)).date()


def berlin_timestamp() -> str:
    now_utc = datetime.now(timezone.utc)
    offset, zone = berlin_offset(now_utc)
    local = now_utc + timedelta(hours=offset)
    return f"{local:%d.%m.%Y, %H:%M} {zone}"


def parse_issue_datetime(run_date: date, issue_time: object) -> datetime | None:
    text = str(issue_time or "").strip()
    if not text:
        return None
    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        pass

    digits = re.sub(r"\D", "", text)
    if len(digits) in {10, 12, 14}:
        fmt = {10: "%Y%m%d%H", 12: "%Y%m%d%H%M", 14: "%Y%m%d%H%M%S"}[len(digits)]
        try:
            return datetime.strptime(digits, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    match = re.search(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)", text)
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2))
        second = int(match.group(3) or 0)
        if hour < 24 and minute < 60 and second < 60:
            return datetime.combine(
                run_date, time(hour, minute, second), tzinfo=timezone.utc
            )
    return None


def normalize_parameter(value: object) -> str:
    text = str(value or "").strip().casefold()
    # Das MOSMIX-Archiv schreibt den nativen DWD-Parameter als "SunD";
    # alle übrigen Modellarchive verwenden den gemeinsamen Namen "SunD1".
    if text == "sund":
        return "SunD1"
    for parameter in PARAMETERS:
        if text == parameter.casefold():
            return parameter
    return ""


def is_station_record(value: object) -> bool:
    return str(value or "").strip().casefold() in {"station", "stations", "stationen"}


def normalize_unit(parameter: str, value: float, unit: object) -> float:
    unit_text = str(unit or "").strip().casefold().replace(" ", "")
    if parameter == "TTT" and unit_text in {"k", "kelvin"}:
        return value - 273.15
    if parameter == "RR1c" and unit_text in {"m", "meter", "metre"}:
        return value * 1000.0
    if parameter == "SunD1":
        if unit_text in {"s", "sec", "seconds"}:
            return value / 3600.0
        if unit_text in {"min", "minutes"}:
            return value / 60.0
    return value


def slugify(value: str) -> str:
    replacements = {
        "ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss",
        "Ä": "ae", "Ö": "oe", "Ü": "ue",
    }
    result = "".join(replacements.get(char, char) for char in value)
    return re.sub(r"[^a-zA-Z0-9]+", "-", result).strip("-").lower()


# ============================================================================
# REPOSITORY UND REFERENZDATEN
# ============================================================================

def find_repo_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "data/reference/germany/stations.csv").is_file():
            raise FileNotFoundError(f"Zentrale Stationsliste fehlt unter --repo-root: {root}")
        return root

    for candidate in (SCRIPT_DIR, *SCRIPT_DIR.parents):
        if (candidate / "data/reference/germany/stations.csv").is_file():
            return candidate
    raise FileNotFoundError(
        "Repository nicht gefunden. Erwartet wird data/reference/germany/stations.csv."
    )


def load_stations(root: Path) -> dict[str, dict[str, str]]:
    path = root / "data/reference/germany/stations.csv"
    rows = read_csv_dicts(path)
    if not rows:
        raise ValueError(f"Stationsliste ist leer: {path}")
    required = {"station_id", "name", "bundesland", "latitude", "longitude"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Fehlende Spalten in {path}: {', '.join(sorted(missing))}")

    stations: dict[str, dict[str, str]] = {}
    for row in rows:
        station_id = normalize_station_id(row.get("station_id"))
        state = row.get("bundesland", "").strip()
        if not station_id or not state:
            continue
        if station_id in stations:
            raise ValueError(f"Doppelte DWD-Stations-ID: {station_id}")
        try:
            latitude = float(row["latitude"].replace(",", "."))
            longitude = float(row["longitude"].replace(",", "."))
        except (ValueError, KeyError):
            continue
        if not math.isfinite(latitude) or not math.isfinite(longitude):
            continue
        stations[station_id] = {
            "name": row.get("name", ""),
            "bundesland": state,
            "latitude": str(latitude),
            "longitude": str(longitude),
        }

    if not stations:
        raise ValueError(f"Keine gültigen Stationen in {path}")
    return stations


def load_monthly_averages(
    root: Path, month: int
) -> tuple[dict[str, dict[str, float]], list[str]]:
    path = root / "data/reference/climate/monthly_averages_91_20.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Monats-Durchschnittswerte fehlen: {path}")

    rows = read_csv_dicts(path, delimiter=";")
    if not rows:
        raise ValueError(f"Monats-Durchschnittswerte sind leer: {path}")
    required = {"monat", "bundesland", "temp", "regen", "sonne"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Fehlende Spalten in {path}: {', '.join(sorted(missing))}")

    averages: dict[str, dict[str, float]] = {}
    for row in rows:
        try:
            row_month = int(row.get("monat", ""))
        except ValueError:
            continue
        if row_month != month:
            continue
        state = row.get("bundesland", "").strip()
        if not state:
            continue
        values = {
            "TTT": parse_number(row.get("temp")),
            "RR1c": parse_number(row.get("regen")),
            "SunD1": parse_number(row.get("sonne")),
        }
        if any(value is None for value in values.values()):
            raise ValueError(f"Ungültiger Monats-Durchschnittswert für {state}, Monat {month}")
        averages[state] = {key: float(value) for key, value in values.items()}

    if "Deutschland" not in averages:
        raise ValueError(f"Monats-Durchschnittswert für Deutschland fehlt für Monat {month}")
    states = sorted(
        state for state in averages
        if state != "Deutschland" and state not in STATE_EXCLUDE
    )
    if len(states) != EXPECTED_STATE_COUNT:
        raise ValueError(
            f"Erwartet werden {EXPECTED_STATE_COUNT} Bundesländer ohne Berlin, Bremen "
            f"und Hamburg; gefunden: {len(states)} ({', '.join(states)})"
        )
    return averages, states


def load_daily_averages(
    root: Path,
) -> tuple[
    dict[str, dict[tuple[int, int], dict[str, float]]],
    dict[str, dict[int, dict[str, float]]],
]:
    """Lädt korrigierte Tages-Durchschnittswerte und Monatsfaktoren."""
    path = root / "data/reference/climate/daily_averages_91_20.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Tages-Durchschnittswerte fehlen: {path} (Datei daily_averages_91_20.csv dort ablegen)."
        )

    rows = read_csv_dicts(path, delimiter=";")
    if not rows:
        raise ValueError(f"Tagesmittel sind leer: {path}")

    required = {
        "bundesland_id", "bundesland", "monat", "tag",
        "faktor_temperatur", "faktor_niederschlag", "faktor_sonne",
        "temperatur", "niederschlag", "sonne",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Fehlende Spalten in {path}: {', '.join(sorted(missing))}")

    daily: dict[str, dict[tuple[int, int], dict[str, float]]] = defaultdict(dict)
    factors: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)

    for row in rows:
        try:
            state_id = int(row["bundesland_id"])
            month = int(row["monat"])
            day = int(row["tag"])
            date(2000, month, day)
        except (KeyError, TypeError, ValueError):
            continue

        area = "Deutschland" if state_id == 17 else row.get("bundesland", "").strip()
        if not area:
            continue

        values = {
            "TTT": parse_number(row.get("temperatur")),
            "RR1c": parse_number(row.get("niederschlag")),
            "SunD1": parse_number(row.get("sonne")),
        }
        monthly_factors = {
            "TTT": parse_number(row.get("faktor_temperatur")),
            "RR1c": parse_number(row.get("faktor_niederschlag")),
            "SunD1": parse_number(row.get("faktor_sonne")),
        }
        if any(value is None for value in values.values()):
            raise ValueError(
                f"Ungültiges Tagesmittel in {path.name}: {area}, {day:02d}.{month:02d}."
            )
        if any(value is None for value in monthly_factors.values()):
            raise ValueError(
                f"Ungültiger Korrekturfaktor in {path.name}: {area}, Monat {month}."
            )

        daily[area][(month, day)] = {
            key: float(value) for key, value in values.items()
        }
        # Die Faktoren sind je Gebiet und Monat identisch und stehen deshalb
        # in jeder Tageszeile der SQL-Ausgabe.
        factors[area][month] = {
            key: float(value) for key, value in monthly_factors.items()
        }

    if "Deutschland" not in daily:
        raise ValueError(f"Deutschland fehlt in {path.name} (bundesland_id = 17).")

    log(
        f"Tages-Durchschnittswerte und Korrekturfaktoren: {path.name} | "
        f"{sum(len(values) for values in daily.values()):,} Tageszeilen | "
        f"{len(daily)} Gebiete"
    )
    return daily, factors


# ============================================================================
# DWD-ISTWERTE LADEN
# ============================================================================

def load_observations(
    root: Path,
    month_start: date,
    as_of: date,
    stations: dict[str, dict[str, str]],
    factors: dict[str, dict[int, dict[str, float]]],
) -> dict[str, dict[date, dict[str, float]]]:
    path = root / "data/observations/dwd/daily" / f"{month_start:%Y-%m}.csv.gz"
    output: dict[str, dict[date, dict[str, float]]] = defaultdict(dict)
    if not path.is_file():
        raise FileNotFoundError(f"DWD-Tagesarchiv fehlt: {path}")

    required = {
        "datum", "station_id", "temperatur_mittel_c",
        "niederschlag_mm", "sonnenscheindauer_h",
    }
    counts: dict[tuple[str, date, str], list[float]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
        if not header:
            raise ValueError(f"DWD-Tagesarchiv ist leer: {path}")
        delimiter = detect_delimiter(header)
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        columns = {str(name).strip().lstrip("\ufeff").casefold() for name in (reader.fieldnames or [])}
        missing = required - columns
        if missing:
            raise ValueError(
                f"Unerwartetes Schema in {path.name}; fehlend: {', '.join(sorted(missing))}"
            )

        for raw in reader:
            row = normalized_row(raw)
            obs_date = parse_date(row.get("datum"))
            station_id = normalize_station_id(row.get("station_id"))
            if obs_date is None or not (month_start <= obs_date < as_of):
                continue
            station = stations.get(station_id)
            if station is None:
                continue
            state = station["bundesland"]
            for parameter, config in PARAMETERS.items():
                value = parse_number(row.get(config["observation_field"]))
                if value is None:
                    continue
                # Berlin, Bremen und Hamburg besitzen bewusst keine eigenen
                # Monats-/Tages-Durchschnittswerte und keine Korrekturfaktoren.
                # Ihre Stationen fließen aber weiterhin in Deutschland ein.
                if state not in STATE_EXCLUDE:
                    if state not in factors or obs_date.month not in factors[state]:
                        raise ValueError(
                            f"Kein Korrekturfaktor für Bundesland '{state}', "
                            f"Monat {obs_date.month:02d} (DWD-Station {station_id})."
                        )
                    counts[(state, obs_date, parameter)].append(value)
                counts[("Deutschland", obs_date, parameter)].append(value)

    for (area, obs_date, parameter), values in counts.items():
        if values:
            factor = factors[area][obs_date.month][parameter]
            output[area].setdefault(obs_date, {})[parameter] = (
                sum(values) / len(values)
            ) * factor

    observed_days = len({key[1] for key in counts})
    log(
        f"DWD-Istwerte: {path.name} | {sum(len(v) for v in output.values()):,} "
        f"Gebiets-Tageswerte | {observed_days} Beobachtungstage"
    )
    return output


# ============================================================================
# MODELLARCHIVE LADEN
# ============================================================================

def load_model_forecasts(
    root: Path,
    as_of: date,
    stations: dict[str, dict[str, str]],
    factors: dict[str, dict[int, dict[str, float]]],
) -> dict[str, dict[date, dict[str, dict[str, float]]]]:
    first_run_date = as_of - timedelta(days=MAX_RUN_AGE_DAYS)
    archive_months = month_sequence(first_run_date, as_of)
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc if as_of == berlin_today() else datetime.combine(
        as_of, time(23, 59, 59), tzinfo=timezone.utc
    )

    station_ids = set(stations)
    selected_init: dict[tuple[str, date], datetime] = {}
    selected_rows: dict[tuple[str, date], dict[tuple[str, str], float]] = defaultdict(dict)
    files_found = 0

    for model, (directory, prefix) in MODEL_ARCHIVES.items():
        paths = [root / directory / f"{prefix}{month}.csv.gz" for month in archive_months]
        paths = [path for path in paths if path.is_file()]
        if not paths:
            log(f"{MODEL_LABELS[model]}: kein Monatsarchiv im Suchzeitraum")
            continue

        model_rows = 0
        files_found += len(paths)
        for path in paths:
            try:
                with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
                    header = handle.readline()
                    if not header:
                        continue
                    delimiter = detect_delimiter(header)
                    handle.seek(0)
                    reader = csv.DictReader(handle, delimiter=delimiter)
                    columns = {
                        str(name).strip().lstrip("\ufeff").casefold()
                        for name in (reader.fieldnames or [])
                    }
                    required = {
                        "run_date", "forecast_date", "record_type",
                        "station_id", "parameter", "value",
                    }
                    missing = required - columns
                    if missing:
                        log(
                            f"WARNUNG {MODEL_LABELS[model]}: {path.name} übersprungen; "
                            f"fehlend: {', '.join(sorted(missing))}"
                        )
                        continue

                    for raw in reader:
                        row = normalized_row(raw)
                        if not is_station_record(row.get("record_type")):
                            continue
                        station_id = normalize_station_id(row.get("station_id"))
                        if station_id not in station_ids:
                            continue
                        parameter = normalize_parameter(row.get("parameter"))
                        if not parameter:
                            continue
                        forecast_date = parse_date(row.get("forecast_date"))
                        run_date = parse_date(row.get("run_date"))
                        if forecast_date is None or run_date is None:
                            continue
                        if forecast_date < as_of or (forecast_date.year, forecast_date.month) != (as_of.year, as_of.month):
                            continue
                        if run_date < first_run_date or run_date > as_of:
                            continue

                        initialization = parse_issue_datetime(run_date, row.get("issue_time"))
                        if initialization is None or initialization > cutoff_utc:
                            continue
                        value = parse_number(row.get("value"))
                        if value is None:
                            continue
                        value = normalize_unit(parameter, value, row.get("unit"))

                        key = (model, forecast_date)
                        previous_init = selected_init.get(key)
                        if previous_init is None or initialization > previous_init:
                            selected_init[key] = initialization
                            selected_rows[key] = {}
                        elif initialization < previous_init:
                            continue
                        selected_rows[key][(station_id, parameter)] = value
                        model_rows += 1
            except (OSError, EOFError, gzip.BadGzipFile, UnicodeError, csv.Error) as exc:
                log(f"WARNUNG {MODEL_LABELS[model]}: {path.name} nicht lesbar: {exc}")

        log(f"{MODEL_LABELS[model]}: {len(paths)} Monatsarchive geprüft | {model_rows:,} passende Werte")

    if not selected_rows:
        raise RuntimeError(
            "Keine aktuellen Stationsprognosen gefunden. Prüfe Modellarchivpfade, "
            "issue_time, run_date und den 10-Tage-Suchzeitraum."
        )

    # Stationswerte zunächst je Modell/Tag/Gebiet mitteln. Danach wird jedes
    # Modell in der Diagrammlinie gleich behandelt, unabhängig von der Anzahl
    # seiner Stationsdatensätze.
    sums: dict[tuple[str, date, str, str], float] = defaultdict(float)
    counts: dict[tuple[str, date, str, str], int] = defaultdict(int)
    for (model, forecast_date), station_values in selected_rows.items():
        for (station_id, parameter), value in station_values.items():
            state = stations[station_id]["bundesland"]
            # Die drei ausgeschlossenen Stadtstaaten werden nicht separat
            # geplottet, ihre Stationen bleiben aber im Deutschlandmittel.
            areas = ["Deutschland"]
            if state not in STATE_EXCLUDE:
                if state not in factors or forecast_date.month not in factors[state]:
                    raise ValueError(
                        f"Kein Korrekturfaktor für Bundesland '{state}', "
                        f"Monat {forecast_date.month:02d} (DWD-Station {station_id})."
                    )
                areas.append(state)
            for area in areas:
                key = (area, forecast_date, parameter, model)
                sums[key] += value
                counts[key] += 1

    model_daily: dict[str, dict[date, dict[str, dict[str, float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    for (area, forecast_date, parameter, model), total in sums.items():
        count = counts[(area, forecast_date, parameter, model)]
        if count:
            factor = factors[area][forecast_date.month][parameter]
            model_daily[area][forecast_date][parameter][model] = (total / count) * factor

    log(
        f"Modellprognosen: {len(selected_rows):,} Modell-/Prognosetage aus "
        f"{files_found} Monatsarchiven | {len(MODEL_ARCHIVES)} Modelle zugelassen"
    )
    return model_daily


# ============================================================================
# MONATSDIAGRAMME – LAYOUT WIE IN DEN C#-DIAGRAMMSERVICES
# ============================================================================

def build_chart_series(
    area: str,
    parameter: str,
    month_days: list[date],
    observations: dict[str, dict[date, dict[str, float]]],
    model_daily: dict[str, dict[date, dict[str, dict[str, float]]]],
    monthly_average: float,
    as_of: date,
    daily_average_values: list[float],
) -> dict[str, object]:
    kind = PARAMETERS[parameter]["kind"]
    days_in_month = len(month_days)
    obs_by_day = {
        day: values[parameter]
        for day, values in observations.get(area, {}).items()
        if parameter in values and day < as_of
    }

    # Beobachtungslinie: beim Temperaturdiagramm laufendes Monatsmittel,
    # bei Regen/Sonne die laufende Monatssumme.
    observed_points: list[tuple[int, float]] = []
    observed_sum = 0.0
    observed_count = 0
    observed_running = 0.0
    for day in sorted(obs_by_day):
        value = obs_by_day[day]
        if kind == "mean":
            observed_sum += value
            observed_count += 1
            observed_running = observed_sum / observed_count
        else:
            observed_running += value
        observed_points.append((day.day, observed_running))

    last_observed_day = max((day.day for day in obs_by_day), default=0)
    observed_end = observed_points[-1][1] if observed_points else None

    if len(daily_average_values) != days_in_month:
        raise ValueError(
            f"Tages-Durchschnittswerte für {area}/{month_days[0].month:02d} "
            f"unvollständig: {len(daily_average_values)} statt {days_in_month} Tage."
        )

    # Die Referenzkurve nutzt die bereits mit den Monatsfaktoren korrigierten
    # Tages-Durchschnittswerte aus daily_averages_91_20.csv:
    # Temperatur = laufender Monatsmittelwert, Regen/Sonne = laufende Summe.
    average_points: list[tuple[int, float]] = []
    average_total = 0.0
    for index, value in enumerate(daily_average_values, start=1):
        average_total += value
        average_value = average_total / index if kind == "mean" else average_total
        average_points.append((index, average_value))

    forecast_by_model: dict[str, list[tuple[int, float]]] = {}
    model_estimates: dict[str, float] = {}
    model_labels: dict[str, str] = {}
    # Legendenvergleiche müssen dieselbe zeitliche Basis wie die gezeichnete
    # laufende Klimakurve verwenden. Insbesondere im Folgemonat ist der letzte
    # Modellpunkt häufig noch kein vollständiges Monatsmittel.
    average_by_day = dict(average_points)

    area_data = model_daily.get(area, {})
    for model in MODEL_ARCHIVES:
        daily_forecasts: dict[date, float] = {}
        for forecast_day, parameter_values in area_data.items():
            if forecast_day < as_of or parameter not in parameter_values:
                continue
            value = parameter_values[parameter].get(model)
            if value is not None and math.isfinite(value):
                daily_forecasts[forecast_day] = value

        if not daily_forecasts:
            continue

        # Linienpunkte beginnen beim letzten beobachteten Tageswert bzw. bei
        # der letzten beobachteten Monatssumme und laufen mit Modellwerten fort.
        points: list[tuple[int, float]] = []
        if observed_points:
            points.append(observed_points[-1])

        running_sum = observed_sum
        running_count = observed_count
        if kind == "sum":
            running_sum = observed_running

        for forecast_day in sorted(daily_forecasts):
            value = daily_forecasts[forecast_day]
            if kind == "mean":
                running_sum += value
                running_count += 1
                plotted_value = running_sum / running_count
            else:
                running_sum += value
                plotted_value = running_sum
            points.append((forecast_day.day, plotted_value))

        # Der Legendenwert ist exakt der letzte Punkt der Modelllinie.
        # Grundlage sind ausschließlich echte DWD-Beobachtungen vor as_of
        # und echte Prognosewerte dieses Modells ab as_of. Fehlende
        # Prognosetage bleiben unberücksichtigt; weder Klimamittelwerte noch
        # sonstige DWD-Werte dürfen die Modellreihe auffüllen.
        estimate_day = points[-1][0]
        estimate = points[-1][1]

        average_to_date = average_by_day.get(estimate_day)
        if average_to_date is None:
            raise ValueError(
                f"Kein Klimavergleichswert für {area}/{parameter}, "
                f"Tag {estimate_day}."
            )

        if kind == "mean":
            # Die Modelllinie endet mit dem laufenden Mittel bis estimate_day.
            # Deshalb muss auch die Abweichung gegen das Klimamittel bis genau
            # zu diesem Tag berechnet werden – nicht gegen das Monatsmittel.
            comparison = estimate - average_to_date
            label = f"{MODEL_LABELS[model]}={estimate:.2f} ({comparison:+.2f})"
        else:
            percent = (
                estimate / average_to_date * 100.0
                if average_to_date > 0 else 0.0
            )
            label = f"{MODEL_LABELS[model]}={estimate:.1f} ({percent:.1f}%)"

        forecast_by_model[model] = points
        model_estimates[model] = estimate
        model_labels[model] = label

    # OBS-Legende vergleicht den erreichten Stand mit dem Durchschnittswert am
    # letzten Beobachtungstag; damit bleibt die Prozentangabe zeitlich fair.
    observed_label = None
    if observed_end is not None:
        average_to_date = average_by_day.get(last_observed_day, monthly_average)
        if kind == "mean":
            observed_label = f"OBS={observed_end:.2f} ({observed_end - average_to_date:+.2f})"
        else:
            percent = observed_end / average_to_date * 100.0 if average_to_date > 0 else 0.0
            observed_label = f"OBS={observed_end:.1f} ({percent:.1f}%)"

    return {
        "average_points": average_points,
        "observed_points": observed_points,
        "observed_label": observed_label,
        "forecast_points": forecast_by_model,
        "model_labels": model_labels,
        "model_estimates": model_estimates,
        "model_count": len(forecast_by_model),
        "last_observed_day": last_observed_day,
    }


def set_y_axis(ax, parameter: str, monthly_average: float, series: dict[str, object]) -> None:
    all_values: list[float] = [value for _, value in series["average_points"]]
    all_values.extend(value for _, value in series["observed_points"])
    for points in series["forecast_points"].values():
        all_values.extend(value for _, value in points)

    if parameter == "TTT":
        if all_values:
            minimum = math.floor(min(all_values)) - 1
            maximum = math.ceil(max(all_values)) + 1
        else:
            minimum, maximum = math.floor(monthly_average) - 2, math.ceil(monthly_average) + 2
        if maximum <= minimum:
            maximum = minimum + 2
        ax.set_ylim(minimum, maximum)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(1))
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.2))
    else:
        base_max = max(100.0, math.ceil(monthly_average * 1.05)) if parameter == "RR1c" else max(70.0, math.ceil(monthly_average * 1.05))
        if all_values:
            highest = max(all_values)
            if highest > base_max:
                step = 10.0 if parameter == "RR1c" else 10.0
                base_max = math.ceil(highest / step) * step
        ax.set_ylim(0, base_max)
        major_step = 20 if parameter == "RR1c" else 10
        ax.yaxis.set_major_locator(mticker.MultipleLocator(major_step))
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(major_step / 4))


def _segment_length_inside_bbox(
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    bounds: tuple[float, float, float, float],
) -> float:
    """Länge eines Liniensegments innerhalb einer Pixel-Bounding-Box."""
    x0, y0 = point_a
    x1, y1 = point_b
    xmin, ymin, xmax, ymax = bounds
    dx = x1 - x0
    dy = y1 - y0
    start, end = 0.0, 1.0

    # Liang-Barsky-Clipping: berücksichtigt auch Segmente, deren beide
    # Endpunkte außerhalb liegen, die Legende aber trotzdem durchqueren.
    for p_value, q_value in (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ):
        if abs(p_value) < 1e-12:
            if q_value < 0:
                return 0.0
            continue
        ratio = q_value / p_value
        if p_value < 0:
            start = max(start, ratio)
        else:
            end = min(end, ratio)
        if start > end:
            return 0.0

    return math.hypot(dx, dy) * max(0.0, end - start)


def _bbox_intersection_area(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    left = max(first[0], second[0])
    bottom = max(first[1], second[1])
    right = min(first[2], second[2])
    top = min(first[3], second[3])
    return max(0.0, right - left) * max(0.0, top - bottom)


def _legend_overlap_score(ax, legend, footer_artist=None) -> float:
    """Bewertet, wie stark eine Legendenposition vorhandene Inhalte verdeckt."""
    figure = ax.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer).padded(4.0)
    bounds = (legend_box.x0, legend_box.y0, legend_box.x1, legend_box.y1)
    score = 0.0

    for line in ax.lines:
        x_values = line.get_xdata(orig=False)
        y_values = line.get_ydata(orig=False)
        display_points: list[tuple[float, float] | None] = []
        for x_value, y_value in zip(x_values, y_values):
            try:
                x_number = float(x_value)
                y_number = float(y_value)
                if not (math.isfinite(x_number) and math.isfinite(y_number)):
                    display_points.append(None)
                    continue
                px, py = ax.transData.transform((x_number, y_number))
                if not (math.isfinite(float(px)) and math.isfinite(float(py))):
                    display_points.append(None)
                else:
                    display_points.append((float(px), float(py)))
            except (TypeError, ValueError, OverflowError):
                display_points.append(None)

        for first, second in zip(display_points, display_points[1:]):
            if first is None or second is None:
                continue
            overlap_length = _segment_length_inside_bbox(first, second, bounds)
            if overlap_length > 0:
                score += overlap_length * (1.0 + line.get_linewidth() / 2.0)

        marker = line.get_marker()
        if marker not in (None, "None", "none", "", " "):
            marker_radius = max(2.0, line.get_markersize() * figure.dpi / 72.0 / 2.0)
            marker_penalty = 2.0 + marker_radius * 2.0
            for point in display_points:
                if point is None:
                    continue
                if bounds[0] <= point[0] <= bounds[2] and bounds[1] <= point[1] <= bounds[3]:
                    score += marker_penalty

    if footer_artist is not None:
        footer_artists = (
            footer_artist
            if isinstance(footer_artist, (list, tuple))
            else (footer_artist,)
        )
        for artist in footer_artists:
            if artist is None:
                continue
            footer_box = artist.get_window_extent(renderer).padded(2.0)
            footer_bounds = (footer_box.x0, footer_box.y0, footer_box.x1, footer_box.y1)
            score += _bbox_intersection_area(bounds, footer_bounds) * 0.5

    return score


def add_best_legend(ax, parameter: str, footer_artist=None):
    """Platziert die Legende in der am wenigsten belegten der vier Ecken."""
    locations = ("upper left", "upper right", "lower left", "lower right")
    best_location = locations[0]
    best_score = math.inf

    for location in locations:
        candidate = ax.legend(
            loc=location,
            fontsize=8.5,
            frameon=True,
            fancybox=False,
            framealpha=0.90,
            borderpad=0.55,
            labelspacing=0.25,
            handlelength=3.0,
            handletextpad=0.5,
            markerscale=0.9,
        )
        if parameter == "SunD1":
            candidate.set_title(
                "Durchgezogen: MOSMIX direkt · Gestrichelt: strahlungsbasiert berechnet"
            )
            candidate.get_title().set_fontsize(7.5)
        candidate.get_frame().set_facecolor("white")
        candidate.get_frame().set_edgecolor("#777777")
        candidate.get_frame().set_linewidth(1.0)

        score = _legend_overlap_score(ax, candidate, footer_artist)
        if score < best_score:
            best_score = score
            best_location = location
        candidate.remove()

    legend = ax.legend(
        loc=best_location,
        fontsize=8.5,
        frameon=True,
        fancybox=False,
        framealpha=0.90,
        borderpad=0.55,
        labelspacing=0.25,
        handlelength=3.0,
        handletextpad=0.5,
        markerscale=0.9,
    )
    if parameter == "SunD1":
        legend.set_title(
            "Durchgezogen: MOSMIX direkt · Gestrichelt: strahlungsbasiert berechnet"
        )
        legend.get_title().set_fontsize(7.5)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#777777")
    legend.get_frame().set_linewidth(1.0)
    return legend, best_location, best_score


def render_chart(
    output_path: Path,
    area: str,
    parameter: str,
    as_of: date,
    month_days: list[date],
    monthly_average: float,
    series: dict[str, object],
) -> None:
    config = PARAMETERS[parameter]
    days_in_month = len(month_days)
    month_name = MONTH_NAMES_DE[as_of.month - 1]

    # Die Bildgröße entspricht dem bisherigen C#-Export (1150 x 640 px).
    fig, ax = plt.subplots(figsize=(1150 / 96, 640 / 96), dpi=96)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.085, right=0.98, top=0.91, bottom=0.13)

    average_x = [day for day, _ in series["average_points"]]
    average_y = [value for _, value in series["average_points"]]
    ax.plot(
        average_x, average_y,
        color=COLOR_CLIMATE, linewidth=1.5, marker="o", markersize=4.0,
        label="DWD-Mittelwerte 1991–2020", zorder=2,
    )

    obs_points = series["observed_points"]

    def draw_observations() -> None:
        if obs_points:
            ax.plot(
                [day for day, _ in obs_points], [value for _, value in obs_points],
                color=COLOR_OBS, linewidth=1.5, marker="o", markersize=4.0,
                label=series["observed_label"], zorder=4,
            )

    # Temperatur: C# fügt die OBS-Linie nach den Modelllinien hinzu.
    # Regen/Sonne: C# zeichnet OBS vor den Modellreihen.
    if parameter != "TTT":
        draw_observations()

    # Modellreihen und Legende bleiben in derselben Reihenfolge wie die
    # bisherigen C#-Diagramme; weitere Archivmodelle werden anschließend ergänzt.
    for model in MODEL_ARCHIVES:
        points = series["forecast_points"].get(model)
        if not points:
            continue
        # MOSMIX liefert mit SunD einen nativen Sonnenscheindauer-Parameter.
        # Die übrigen Modellwerte beruhen auf strahlungsbasierter Berechnung
        # (Open-Meteo sunshine_duration bzw. lokale ICON-ASWDIR-S-Berechnung).
        linestyle = (
            "--" if parameter == "SunD1" and model != "mosmix" else "-"
        )
        ax.plot(
            [day for day, _ in points], [value for _, value in points],
            color=MODEL_COLORS[model], linewidth=1.5, linestyle=linestyle,
            marker="o", markersize=4.0,
            label=series["model_labels"][model], zorder=3,
        )

    if parameter == "TTT":
        draw_observations()

    ax.set_xlim(0.5, days_in_month + 0.5)
    ax.set_xticks(list(range(1, days_in_month + 1)))
    ax.set_xlabel("Tag", fontsize=26, labelpad=3)
    ax.set_ylabel(config["axis"], fontsize=26, labelpad=8)
    ax.tick_params(axis="x", labelsize=14, length=3, width=0.7, pad=5)
    ax.tick_params(axis="y", labelsize=14, length=3, width=0.7, pad=5)
    ax.grid(which="major", axis="x", color="#888888", linewidth=0.55)
    ax.grid(which="major", axis="y", color="#888888", linewidth=0.6)
    ax.grid(which="minor", axis="y", color="#B7B7B7", linewidth=0.45, linestyle="-")
    ax.set_axisbelow(True)
    ax.minorticks_on()
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    set_y_axis(ax, parameter, monthly_average, series)

    # Plot-Rand und Schriftbild an OxyPlot-Ausgabe angenähert.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)

    title = config["title"]
    if area != "Deutschland":
        title += f" – {area}"
    ax.set_title(f"{title} {month_name} {as_of.year}", fontsize=18, fontweight="bold", pad=12)

    ymin, ymax = ax.get_ylim()
    footer = (
        f"Erstellt am {berlin_timestamp()} · "
        f"Modelle: {series['model_count']} von {len(MODEL_ARCHIVES)}"
    )
    footer_artist = ax.text(
        (days_in_month + 1) / 2.0,
        ymin + (ymax - ymin) * 0.070,
        footer,
        ha="center", va="bottom", fontsize=8.5, color="#222222",
        zorder=8,
    )

    unavailable_models = series.get("unavailable_models", [])
    unavailable_artist = None
    if unavailable_models:
        unavailable_text = (
            "Bereits ausgeführt, aber kein aktueller Modelllauf verfügbar: "
            + ", ".join(unavailable_models)
        )
        unavailable_artist = ax.text(
            (days_in_month + 1) / 2.0,
            ymin + (ymax - ymin) * 0.025,
            unavailable_text,
            ha="center", va="bottom", fontsize=7.8, color="#8A4B00",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.4},
            zorder=8,
        )

    add_best_legend(
        ax=ax,
        parameter=parameter,
        footer_artist=[footer_artist, unavailable_artist],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=96, facecolor="white")
    plt.close(fig)


def make_outputs(
    root: Path,
    as_of: date,
    monthly_averages: dict[str, dict[str, float]],
    daily_averages: dict[str, dict[tuple[int, int], dict[str, float]]],
    states: list[str],
    observations: dict[str, dict[date, dict[str, float]]],
    model_daily: dict[str, dict[date, dict[str, dict[str, float]]]],
) -> int:
    month_start = date(as_of.year, as_of.month, 1)
    days_in_month = calendar.monthrange(as_of.year, as_of.month)[1]
    month_days = [month_start + timedelta(days=offset) for offset in range(days_in_month)]
    output_latest = root / "output/images/latest"
    output_states = root / "output/images/bundeslaender/monatsvorhersage"

    count = 0
    for area in ["Deutschland", *states]:
        if area not in monthly_averages or area not in daily_averages:
            log(f"WARNUNG: Keine Durchschnittswerte für {area}; übersprungen.")
            continue
        for parameter, config in PARAMETERS.items():
            daily_values = [
                daily_averages[area][(as_of.month, day.day)][parameter]
                for day in month_days
            ]
            series = build_chart_series(
                area=area,
                parameter=parameter,
                month_days=month_days,
                observations=observations,
                model_daily=model_daily,
                monthly_average=monthly_averages[area][parameter],
                as_of=as_of,
                daily_average_values=daily_values,
            )
            if area == "Deutschland":
                target = output_latest / config["chart_file"]
            else:
                target = output_states / slugify(area) / config["chart_file"]
            render_chart(
                output_path=target,
                area=area,
                parameter=parameter,
                as_of=as_of,
                month_days=month_days,
                monthly_average=monthly_averages[area][parameter],
                series=series,
            )
            count += 1
            log(
                f"  {area:28s} {parameter:5s} | {series['model_count']:2d}/"
                f"{len(MODEL_ARCHIVES)} Modelle | {target.relative_to(root)}"
            )
    return count


# ============================================================================
# START
# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Erstellt Monatsdiagramme im Stil der bisherigen C#-Ausgabe."
    )
    parser.add_argument(
        "--date",
        help="Stichtag YYYY-MM-DD; Standard ist das aktuelle Datum in Europe/Berlin.",
    )
    parser.add_argument(
        "--repo-root",
        help="Repository-Stammverzeichnis; wird normalerweise automatisch erkannt.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.date:
        try:
            as_of = date.fromisoformat(args.date)
        except ValueError as exc:
            raise ValueError("--date muss das Format YYYY-MM-DD haben.") from exc
    else:
        as_of = berlin_today()

    root = find_repo_root(args.repo_root)
    if as_of > berlin_today():
        raise ValueError("Der Stichtag darf nicht in der Zukunft liegen.")

    log("DWD-MONATSVORHERSAGE – Initialisierung")
    log(f"Repository: {root}")
    log(f"Stichtag:   {as_of:%d.%m.%Y}")
    log(f"Monat:      {MONTH_NAMES_DE[as_of.month - 1]} {as_of.year}")
    log(f"Modelle:    {', '.join(MODEL_LABELS[model] for model in MODEL_ARCHIVES)}")
    log("Ausgeschlossen: ICON-D2, ALADIN, DMI-HARMONIE, ICON-EU")

    stations = load_stations(root)
    log(f"DWD-Stationen: {len(stations)}")
    monthly_averages, states = load_monthly_averages(root, as_of.month)
    log(f"Monats-Durchschnittswerte: Deutschland + {len(states)} Bundesländer")
    daily_averages, factors = load_daily_averages(root)

    month_start = date(as_of.year, as_of.month, 1)
    observations = load_observations(root, month_start, as_of, stations, factors)
    model_daily = load_model_forecasts(root, as_of, stations, factors)

    log("\nErzeuge Diagramme im C#-Layout ...")
    count = make_outputs(
        root=root,
        as_of=as_of,
        monthly_averages=monthly_averages,
        daily_averages=daily_averages,
        states=states,
        observations=observations,
        model_daily=model_daily,
    )
    log(f"\nFertig: {count} Diagramme erstellt.")
    log(f"Deutschland: {root / 'output/images/latest'}")
    log(f"Bundesländer: {root / 'output/images/bundeslaender/monatsvorhersage'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        log(f"FEHLER: {error}")
        if __debug__:
            import traceback
            traceback.print_exc()
        raise SystemExit(1)
