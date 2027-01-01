#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Monatsvorhersage mit IDW-Rasterung für TTT, RR1c und SunD1."""

from __future__ import annotations

import argparse
import calendar
import csv
import gzip
import os
import sys

from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import dwd_monatsvorhersage as forecast

# JONAS ist regulär in MODEL_ARCHIVES registriert; sein abweichendes
# Archivschema wird weiter unten speziell eingelesen.

from monthly_raster import RasterInterpolator


_RASTER = None
_RASTER_ROOT = None

MONTHLY_OUTPUT_DIR = Path("output/images/monthly_forecast")

MONTHLY_FILENAMES = {
    "TTT": "temperatur.png",
    "RR1c": "niederschlag.png",
    "SunD1": "sonnenschein.png",
}

MONTHLY_ARCHIVE_ROWS = []
MONTHLY_ARCHIVE_DIR = MONTHLY_OUTPUT_DIR / "archive"
ARCHIVE_COLUMNS = [
    "prognose_datum",
    "modell",
    "modellname",
    "modelllauf_datum",
    "modelllauf_utc",
    "vorlauf_stunden_bis_tagesmitte",
    "record_type",
    "region",
    "parameter",
    "parameter_name",
    "einheit",
    "prognose_wert",
    "stationsbasis_anzahl",
    "raster_methode",
    "quellarchiv",
    "archiviert_am_utc",
]

# Reihenfolge der Modellstufen, nach denen die Monatsvorhersage ausgeführt wird.
COMPLETED_MODEL_ORDER = ("mosmix", "icon", "gem", "gfs", "aifs", "ukmo", "ifs", "jonas")
COMPLETED_MODELS = []
UNAVAILABLE_MODELS = []


def next_month_bounds(as_of: date) -> tuple[date, date]:

    year = as_of.year + (1 if as_of.month == 12 else 0)
    month = 1 if as_of.month == 12 else as_of.month + 1

    first = date(year, month, 1)
    last = date(
        year,
        month,
        calendar.monthrange(year, month)[1]
    )

    return first, last


def filter_model_daily(
    model_daily: dict,
    first: date,
    last: date
) -> dict:

    return {
        area: {
            forecast_date: parameter_values
            for forecast_date, parameter_values in area_data.items()
            if first <= forecast_date <= last
        }
        for area, area_data in model_daily.items()
    }


# MONTHLY-FORECAST-ARCHIVE-V1


def make_monthly_archive_row(
    model: str,
    forecast_date: date,
    parameter: str,
    area: str,
    value: float,
    run_date: str,
    run_utc: datetime,
    station_count: int,
    source_file: str,
) -> dict:
    valid_midpoint = datetime.combine(
        forecast_date,
        time(12, 0),
        tzinfo=timezone.utc,
    )
    lead_hours = (valid_midpoint - run_utc).total_seconds() / 3600.0
    config = forecast.PARAMETERS[parameter]
    return {
        "prognose_datum": forecast_date.isoformat(),
        "modell": model,
        "modellname": forecast.MODEL_LABELS.get(model, model.upper()),
        "modelllauf_datum": run_date,
        "modelllauf_utc": run_utc.isoformat(timespec="seconds"),
        "vorlauf_stunden_bis_tagesmitte": round(lead_hours, 2),
        "record_type": "deutschland" if area == "Deutschland" else "bundesland",
        "region": area,
        "parameter": parameter,
        "parameter_name": config["label"],
        "einheit": config["unit"],
        "prognose_wert": round(float(value), 4),
        "stationsbasis_anzahl": int(station_count),
        "raster_methode": (
            f"{_RASTER.method_description(parameter)}; flächengewichtet"
            if _RASTER is not None
            else "IDW; flächengewichtet"
        ),
        "quellarchiv": source_file,
        "archiviert_am_utc": "",
    }



def save_monthly_forecast_archive(root: Path) -> None:
    """Schreibt/ergänzt je Prognosemonat ein dauerhaftes CSV-GZIP-Archiv."""
    if not MONTHLY_ARCHIVE_ROWS:
        forecast.log(
            "WARNUNG: Keine täglichen Modellprognosen zum Archivieren gefunden; "
            "bestehende Monatsarchive bleiben unverändert."
        )
        return

    archive_dir = root / MONTHLY_ARCHIVE_DIR
    archive_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in MONTHLY_ARCHIVE_ROWS:
        month = str(row["prognose_datum"])[:7]
        grouped[month].append(row)

    archived_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    identity_columns = (
        "prognose_datum", "modell", "modelllauf_utc", "record_type", "region", "parameter",
    )

    for month, new_rows in sorted(grouped.items()):
        path = archive_dir / f"monthly_forecast_archive_{month}.csv.gz"
        existing_rows = []
        if path.is_file():
            try:
                with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
                    header = handle.readline()
                    if header:
                        delimiter = forecast.detect_delimiter(header)
                        handle.seek(0)
                        existing_rows = list(csv.DictReader(handle, delimiter=delimiter))
            except (OSError, EOFError, gzip.BadGzipFile, UnicodeError, csv.Error) as exc:
                raise RuntimeError(f"Vorhandenes Monatsvorhersage-Archiv nicht lesbar: {path}: {exc}") from exc

        merged = {}
        for row in existing_rows:
            key = tuple(str(row.get(column, "")) for column in identity_columns)
            merged[key] = {column: row.get(column, "") for column in ARCHIVE_COLUMNS}

        added = 0
        updated = 0
        for source_row in new_rows:
            row = {column: source_row.get(column, "") for column in ARCHIVE_COLUMNS}
            row["archiviert_am_utc"] = archived_at
            key = tuple(str(row.get(column, "")) for column in identity_columns)
            if key in merged:
                updated += 1
            else:
                added += 1
            merged[key] = row

        rows = list(merged.values())
        rows.sort(
            key=lambda row: (
                row.get("prognose_datum", ""),
                row.get("modell", ""),
                row.get("modelllauf_utc", ""),
                row.get("record_type", ""),
                row.get("region", ""),
                row.get("parameter", ""),
            )
        )

        temporary = path.with_name(path.name + ".tmp")
        try:
            with gzip.open(temporary, "wt", encoding="utf-8-sig", newline="", compresslevel=9) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=ARCHIVE_COLUMNS,
                    delimiter=";",
                    extrasaction="ignore",
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()

        forecast.log(
            f"Monatsarchiv {month}: {added:,} neu, {updated:,} aktualisiert, "
            f"{len(rows):,} Gesamtzeilen | {path.relative_to(root)}"
        )


def build_raster(
    root: Path,
    stations: dict,
    month: int,
    station_ids_by_parameter: dict[str, set[str]]
) -> RasterInterpolator:

    global _RASTER, _RASTER_ROOT

    _, states = forecast.load_monthly_averages(
        root,
        month
    )

    station_networks = {}

    for parameter in forecast.PARAMETERS:

        available = station_ids_by_parameter.get(
            parameter,
            set()
        )

        available = {
            sid for sid in available
            if sid in stations
        }

        if not available:
            forecast.log(
                f"Hinweis: Für {parameter} liegen im bisherigen Monatsverlauf "
                f"noch keine Istwerte vor; das Raster verwendet alle "
                f"{len(stations)} verfügbaren DWD-Stationen."
            )
            available = set(stations)

        if not available:
            raise ValueError(
                f"Keine DWD-Stationen für {parameter} im Stationsstamm gefunden. "
                "Raster kann nicht aufgebaut werden."
            )

        station_networks[parameter] = {
            sid: stations[sid]
            for sid in sorted(available)
        }

    _RASTER = RasterInterpolator(
        root,
        station_networks,
        states
    )

    _RASTER_ROOT = root.resolve()

    forecast.log(
        f"Gemeinsames 0,1°-Raster: "
        f"{_RASTER.grid_count:,} Gitterpunkte"
    )

    for parameter, config in forecast.PARAMETERS.items():

        forecast.log(
            f"{config['label']}: "
            f"{_RASTER.station_count(parameter)} Stationen | "
            f"{_RASTER.method_description(parameter)} | "
            f"mittlere nächste Distanz "
            f"{_RASTER.mean_nearest_distance_km[parameter]:.2f} km"
        )

    return _RASTER


def get_raster(
    root: Path,
    stations: dict,
    month: int
) -> RasterInterpolator:

    global _RASTER, _RASTER_ROOT

    if _RASTER is None or _RASTER_ROOT != root.resolve():

        raise RuntimeError(
            "Das Raster wurde noch nicht anhand der "
            "DWD-Beobachtungsstationen initialisiert."
        )

    return _RASTER


def load_observations(
    root: Path,
    month_start: date,
    as_of: date,
    stations: dict,
    factors: dict
) -> dict:

    path = (
        root
        / "data/observations/dwd/daily"
        / f"{month_start:%Y-%m}.csv.gz"
    )

    if not path.is_file():
        if as_of != month_start:
            raise FileNotFoundError(
                f"DWD-Tagesarchiv fehlt: {path}"
            )

        forecast.log(
            f"Kein DWD-Tagesarchiv für {month_start:%Y-%m} vorhanden. "
            "Das ist am ersten Monatstag normal; die Monatsprognose wird "
            "zunächst ohne Istwerte erstellt."
        )

        empty_station_networks = {
            parameter: set()
            for parameter in forecast.PARAMETERS
        }
        build_raster(
            root,
            stations,
            month_start.month,
            empty_station_networks
        )
        forecast.log("DWD-Istwerte: 0 Beobachtungstage; Modellprognosen werden regulär ausgewertet.")
        return {}

    required = {
        "datum",
        "station_id",
        "temperatur_mittel_c",
        "niederschlag_mm",
        "sonnenscheindauer_h"
    }

    raw_values = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(list)
        )
    )

    station_ids_by_parameter = {
        parameter: set()
        for parameter in forecast.PARAMETERS
    }

    with gzip.open(
        path,
        "rt",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        header = handle.readline()

        if not header:
            raise ValueError(
                f"DWD-Tagesarchiv ist leer: {path}"
            )

        delimiter = forecast.detect_delimiter(header)

        handle.seek(0)

        reader = csv.DictReader(
            handle,
            delimiter=delimiter
        )

        columns = {
            str(name).strip().lstrip("\ufeff").casefold()
            for name in (reader.fieldnames or [])
        }

        missing = required - columns

        if missing:
            raise ValueError(
                f"Fehlende Spalten in {path.name}: "
                f"{', '.join(sorted(missing))}"
            )

        for raw in reader:

            row = forecast.normalized_row(raw)

            obs_date = forecast.parse_date(
                row.get("datum")
            )

            station_id = forecast.normalize_station_id(
                row.get("station_id")
            )

            if obs_date is None:
                continue

            if not (month_start <= obs_date < as_of):
                continue

            if station_id not in stations:
                continue

            for parameter, config in forecast.PARAMETERS.items():

                value = forecast.parse_number(
                    row.get(config["observation_field"])
                )

                if value is None:
                    continue

                raw_values[obs_date][parameter][
                    station_id
                ].append(value)

                station_ids_by_parameter[
                    parameter
                ].add(station_id)

    # Ein Stationsnetz je Parameter aus allen tatsächlich
    # verfügbaren Messstationen des bisherigen Monats bilden.

    raster = build_raster(
        root,
        stations,
        month_start.month,
        station_ids_by_parameter
    )

    output = defaultdict(dict)

    for obs_date, parameter_values in raw_values.items():

        for parameter in forecast.PARAMETERS:

            station_lists = parameter_values.get(
                parameter,
                {}
            )

            if not station_lists:
                continue

            station_values = {
                station_id: sum(values) / len(values)
                for station_id, values in station_lists.items()
                if values
            }

            area_values = raster.area_means(
                station_values,
                parameter
            )

            for area, value in area_values.items():

                output[area].setdefault(
                    obs_date,
                    {}
                )[parameter] = value

    forecast.log(
        f"DWD-Istwerte gerastert: {path.name} | "
        f"{sum(len(v) for v in output.values()):,} "
        f"Gebiets-Tageswerte | "
        f"{len(raw_values)} Beobachtungstage"
    )

    forecast.log(
        "Klimafaktoren: für alle drei Istwertparameter deaktiviert."
    )

    return output


def load_model_forecasts(
    root: Path,
    as_of: date,
    stations: dict,
    factors: dict
) -> dict:

    global MONTHLY_ARCHIVE_ROWS, UNAVAILABLE_MODELS
    MONTHLY_ARCHIVE_ROWS = []
    UNAVAILABLE_MODELS = []

    # Klimafaktoren werden für die gerasterten Modellwerte nicht verwendet.
    del factors

    raster = get_raster(
        root,
        stations,
        as_of.month
    )

    archive_month = as_of.strftime("%Y-%m")

    _, next_month_end = next_month_bounds(as_of)

    now_utc = datetime.now(timezone.utc)

    cutoff_utc = (
        now_utc
        if as_of == forecast.berlin_today()
        else datetime.combine(
            as_of,
            time(23, 59, 59),
            tzinfo=timezone.utc
        )
    )

    allowed_station_ids = set(stations)

    selected_init = {}
    selected_rows = defaultdict(dict)
    selected_parameter_priority = defaultdict(dict)
    selected_source_metadata = {}

    files_found = 0

    models_with_current_temperature = set()

    for model, (directory, prefix) in forecast.MODEL_ARCHIVES.items():

        # JONAS hat ein separates Archivschema und wird darunter eingelesen.
        if model == "jonas":
            continue

        path = (
            root
            / directory
            / f"{prefix}{archive_month}.csv.gz"
        )

        if not path.is_file():

            forecast.log(
                f"{forecast.MODEL_LABELS[model]}: "
                "kein Monatsarchiv vorhanden."
            )

            continue

        files_found += 1

        model_rows = 0

        parameter_counts = defaultdict(int)

        try:

            with gzip.open(
                path,
                "rt",
                encoding="utf-8-sig",
                newline=""
            ) as handle:

                header = handle.readline()

                if not header:
                    continue

                delimiter = forecast.detect_delimiter(
                    header
                )

                handle.seek(0)

                reader = csv.DictReader(
                    handle,
                    delimiter=delimiter
                )

                columns = {
                    str(name).strip().lstrip("\ufeff").casefold()
                    for name in (reader.fieldnames or [])
                }

                required = {
                    "run_date",
                    "forecast_date",
                    "record_type",
                    "station_id",
                    "parameter",
                    "value"
                }

                missing = required - columns

                if missing:

                    forecast.log(
                        f"WARNUNG {forecast.MODEL_LABELS[model]}: "
                        f"{path.name} übersprungen; "
                        f"fehlend: {', '.join(sorted(missing))}"
                    )

                    continue

                for raw in reader:

                    row = forecast.normalized_row(raw)

                    if not forecast.is_station_record(
                        row.get("record_type")
                    ):
                        continue

                    station_id = forecast.normalize_station_id(
                        row.get("station_id")
                    )

                    if station_id not in allowed_station_ids:
                        continue

                    raw_parameter = str(
                        row.get("parameter") or ""
                    ).strip().casefold()

                    parameter = forecast.normalize_parameter(
                        raw_parameter
                    )

                    if parameter not in forecast.PARAMETERS:
                        continue

                    forecast_date = forecast.parse_date(
                        row.get("forecast_date")
                    )

                    run_date = forecast.parse_date(
                        row.get("run_date")
                    )

                    if forecast_date is None or run_date is None:
                        continue

                    # Aktueller Monat und Folgemonat werden eingelesen.
                    if not (as_of <= forecast_date <= next_month_end):
                        continue

                    # Ausschließlich heutige Modellläufe verwenden.
                    if run_date != as_of:
                        continue

                    initialization = forecast.parse_issue_datetime(
                        run_date,
                        row.get("issue_time")
                    )

                    if (
                        initialization is None
                        or initialization > cutoff_utc
                    ):
                        continue

                    value = forecast.parse_number(
                        row.get("value")
                    )

                    if value is None:
                        continue

                    value = forecast.normalize_unit(
                        parameter,
                        value,
                        row.get("unit")
                    )

                    key = (model, forecast_date)

                    previous_init = selected_init.get(key)

                    if (
                        previous_init is None
                        or initialization > previous_init
                    ):

                        selected_init[key] = initialization

                        selected_rows[key] = {}
                        selected_parameter_priority[key] = {}
                        selected_source_metadata[key] = {
                            "run_date": run_date.isoformat(),
                            "source_file": path.name,
                        }

                    elif initialization < previous_init:
                        continue

                    entry = (station_id, parameter)

                    # SunD1 ist die aus Stundenwerten summierte
                    # Tagesprognose. Der bisherige SunD-Tageswert
                    # bleibt nur Rückfall, wenn SunD1 nicht vorhanden ist.
                    source_priority = 0

                    if parameter == "SunD1":
                        source_priority = (
                            2 if raw_parameter == "sund1" else 1
                        )

                        previous_priority = (
                            selected_parameter_priority[key]
                            .get(entry, 0)
                        )

                        if source_priority < previous_priority:
                            continue

                        selected_parameter_priority[key][
                            entry
                        ] = source_priority

                    selected_rows[key][entry] = value

                    model_rows += 1

                    parameter_counts[parameter] += 1

                    if parameter == "TTT":
                        models_with_current_temperature.add(
                            model
                        )

        except (
            OSError,
            EOFError,
            gzip.BadGzipFile,
            UnicodeError,
            csv.Error
        ) as exc:

            forecast.log(
                f"WARNUNG {forecast.MODEL_LABELS[model]}: "
                f"{path.name} nicht lesbar: {exc}"
            )

            continue

        details = ", ".join(
            f"{parameter}: {count:,}"
            for parameter, count in parameter_counts.items()
        )

        forecast.log(
            f"{forecast.MODEL_LABELS[model]}: "
            f"{model_rows:,} Werte aus heutigem Lauf"
            + (f" ({details})" if details else "")
        )

    # JONAS-Archiv: eigenes Schema (run_timestamp_utc / prognose_jonas).
    # Es wird je Prognosetag ausschließlich der neueste JONAS-Lauf verwendet.
    jonas_directory, jonas_prefix = forecast.MODEL_ARCHIVES["jonas"]
    first_run_date = as_of - timedelta(days=forecast.MAX_RUN_AGE_DAYS)
    first_run_utc = cutoff_utc - timedelta(days=forecast.MAX_RUN_AGE_DAYS)
    jonas_months = forecast.month_sequence(first_run_date, as_of)
    jonas_paths = [
        root / jonas_directory / f"{jonas_prefix}{month}.csv.gz"
        for month in jonas_months
    ]
    jonas_paths = [path for path in jonas_paths if path.is_file()]

    jonas_rows = 0
    jonas_parameter_counts = defaultdict(int)
    if not jonas_paths:
        forecast.log(
            "JONAS: kein Monatsarchiv im letzten "
            f"{forecast.MAX_RUN_AGE_DAYS} Tage-Suchzeitraum gefunden."
        )
    else:
        files_found += len(jonas_paths)

        for path in jonas_paths:
            try:
                with gzip.open(
                    path,
                    "rt",
                    encoding="utf-8-sig",
                    newline="",
                ) as handle:
                    header = handle.readline()
                    if not header:
                        continue

                    delimiter = forecast.detect_delimiter(header)
                    handle.seek(0)
                    reader = csv.DictReader(handle, delimiter=delimiter)
                    columns = {
                        str(name).strip().lstrip("\ufeff").casefold()
                        for name in (reader.fieldnames or [])
                    }
                    required = {
                        "run_timestamp_utc",
                        "forecast_date",
                        "record_type",
                        "station_id",
                        "parameter",
                        "prognose_jonas",
                    }
                    missing = required - columns
                    if missing:
                        forecast.log(
                            f"WARNUNG JONAS: {path.name} übersprungen; "
                            f"fehlend: {', '.join(sorted(missing))}"
                        )
                        continue

                    for raw in reader:
                        row = forecast.normalized_row(raw)
                        if not forecast.is_station_record(row.get("record_type")):
                            continue

                        station_id = forecast.normalize_station_id(row.get("station_id"))
                        if station_id not in allowed_station_ids:
                            continue

                        parameter = forecast.normalize_parameter(row.get("parameter"))
                        if parameter not in forecast.PARAMETERS:
                            continue

                        forecast_date = forecast.parse_date(row.get("forecast_date"))
                        if (
                            forecast_date is None
                            or forecast_date < as_of
                            or forecast_date > next_month_end
                        ):
                            continue

                        timestamp_text = str(row.get("run_timestamp_utc") or "").strip()
                        if not timestamp_text:
                            continue
                        try:
                            initialization = datetime.fromisoformat(
                                timestamp_text.replace("Z", "+00:00")
                            )
                        except ValueError:
                            continue

                        if initialization.tzinfo is None:
                            initialization = initialization.replace(tzinfo=timezone.utc)
                        else:
                            initialization = initialization.astimezone(timezone.utc)

                        if initialization < first_run_utc or initialization > cutoff_utc:
                            continue

                        value = forecast.parse_number(row.get("prognose_jonas"))
                        if value is None:
                            continue

                        key = ("jonas", forecast_date)
                        previous_init = selected_init.get(key)
                        if previous_init is None or initialization > previous_init:
                            selected_init[key] = initialization
                            selected_rows[key] = {}
                            selected_parameter_priority[key] = {}
                            selected_source_metadata[key] = {
                                "run_date": initialization.date().isoformat(),
                                "source_file": path.name,
                            }
                        elif initialization < previous_init:
                            continue

                        entry = (station_id, parameter)
                        selected_rows[key][entry] = value
                        jonas_rows += 1
                        jonas_parameter_counts[parameter] += 1

            except (
                OSError,
                EOFError,
                gzip.BadGzipFile,
                UnicodeError,
                csv.Error,
            ) as exc:
                forecast.log(f"WARNUNG JONAS: {path.name} nicht lesbar: {exc}")

        details = ", ".join(
            f"{parameter}: {count:,}"
            for parameter, count in jonas_parameter_counts.items()
        )
        selected_jonas_days = sum(
            1
            for (model, _), values in selected_rows.items()
            if model == "jonas" and values
        )
        latest_jonas_run = max(
            (
                initialization
                for (model, _), initialization in selected_init.items()
                if model == "jonas"
            ),
            default=None,
        )
        latest_run_text = (
            f" | neuester Lauf: {latest_jonas_run:%d.%m.%Y %H:%M} UTC"
            if latest_jonas_run is not None
            else ""
        )
        forecast.log(
            f"JONAS: {len(jonas_paths)} Monatsarchive geprüft | "
            f"{jonas_rows:,} passende Stationswerte in "
            f"{selected_jonas_days} Prognosetagen"
            + (f" ({details})" if details else "")
            + latest_run_text
        )

        if selected_jonas_days == 0:
            forecast.log(
                "WARNUNG JONAS: Kein aktueller Stationslauf für "
                f"{as_of:%d.%m.%Y} bis {next_month_end:%d.%m.%Y} "
                f"innerhalb der letzten {forecast.MAX_RUN_AGE_DAYS} Tage. "
                "JONAS wird in den Diagrammen als nicht verfügbar ausgewiesen."
            )

    models_with_current_run = {
        model
        for (model, _), station_values in selected_rows.items()
        if station_values
    }
    models_with_current_temperature = {
        model
        for (model, _), station_values in selected_rows.items()
        if any(parameter == "TTT" for _, parameter in station_values)
    }

    UNAVAILABLE_MODELS = sorted(
        (
            model for model in COMPLETED_MODELS
            if model not in models_with_current_run
        ),
        key=lambda model: forecast.MODEL_LABELS[model].casefold(),
    )

    if UNAVAILABLE_MODELS:
        forecast.log(
            "Bereits ausgeführt, aber kein aktueller Modelllauf verfügbar: "
            + ", ".join(forecast.MODEL_LABELS[model] for model in UNAVAILABLE_MODELS)
        )

    available = [
        forecast.MODEL_LABELS[model]
        for model in sorted(
            forecast.MODEL_ARCHIVES,
            key=lambda key: forecast.MODEL_LABELS[key].casefold(),
        )
        if model in models_with_current_temperature
    ]

    forecast.log(
        f"Aktuelle Modelle (Temperatur): "
        f"{len(available)}/{len(forecast.MODEL_ARCHIVES)}"
        + (f" ({', '.join(available)})" if available else "")
    )

    model_daily = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(dict)
        )
    )

    for (model, forecast_date), station_values in selected_rows.items():

        for parameter in forecast.PARAMETERS:

            values_by_station = {
                station_id: value
                for (station_id, row_parameter), value
                in station_values.items()
                if row_parameter == parameter
            }

            if not values_by_station:
                continue

            area_values = raster.area_means(
                values_by_station,
                parameter
            )

            for area, value in area_values.items():

                model_daily[area][forecast_date][
                    parameter
                ][model] = value

                run_init = selected_init[(model, forecast_date)]
                run_metadata = selected_source_metadata[(model, forecast_date)]
                MONTHLY_ARCHIVE_ROWS.append(
                    make_monthly_archive_row(
                        model=model,
                        forecast_date=forecast_date,
                        parameter=parameter,
                        area=area,
                        value=float(value),
                        run_date=run_metadata["run_date"],
                        run_utc=run_init,
                        station_count=len(values_by_station),
                        source_file=run_metadata["source_file"],
                    )
                )

    forecast.log(
        f"Modellprognosen gerastert: "
        f"{len(selected_rows):,} Modell-/Prognosetage aus "
        f"{files_found} Monatsarchiven."
    )

    mosmix_sunshine_dates = [
        forecast_date
        for area_data in model_daily.values()
        for forecast_date, parameter_values in area_data.items()
        if "SunD1" in parameter_values
        and "mosmix" in parameter_values["SunD1"]
    ]

    if mosmix_sunshine_dates:

        forecast.log(
            "MOSMIX-Sonnenschein (SunD1): bis "
            f"{max(mosmix_sunshine_dates):%d.%m.%Y}"
        )

    else:

        forecast.log(
            "WARNUNG: Keine MOSMIX-Sonnenscheinwerte gefunden."
        )

    forecast.log(
        "Klimafaktoren: für alle drei Modellparameter deaktiviert."
    )

    return model_daily


def make_current_month_outputs(
    root: Path,
    as_of: date,
    monthly_averages: dict,
    daily_averages: dict,
    states: list[str],
    observations: dict,
    model_daily: dict
) -> int:

    month_start = date(
        as_of.year,
        as_of.month,
        1
    )

    month_end = date(
        as_of.year,
        as_of.month,
        calendar.monthrange(as_of.year, as_of.month)[1]
    )

    month_days = [
        month_start + timedelta(days=offset)
        for offset in range(
            (month_end - month_start).days + 1
        )
    ]

    current_month_model_daily = filter_model_daily(
        model_daily,
        month_start,
        month_end
    )

    output_base = (
        root
        / MONTHLY_OUTPUT_DIR
        / "current_month"
    )

    count = 0

    for area in ["Deutschland", *states]:

        if area not in monthly_averages or area not in daily_averages:
            forecast.log(
                f"WARNUNG: Keine Monatsmittelwerte für "
                f"{area}; übersprungen."
            )
            continue

        for parameter, config in forecast.PARAMETERS.items():

            filename = MONTHLY_FILENAMES[parameter]

            daily_values = [
                daily_averages[area][
                    (as_of.month, day.day)
                ][parameter]
                for day in month_days
            ]

            series = forecast.build_chart_series(
                area=area,
                parameter=parameter,
                month_days=month_days,
                observations=observations,
                model_daily=current_month_model_daily,
                monthly_average=monthly_averages[area][parameter],
                as_of=as_of,
                daily_average_values=daily_values
            )

            series["unavailable_models"] = [
                forecast.MODEL_LABELS[model]
                for model in UNAVAILABLE_MODELS
            ]

            if area == "Deutschland":

                target = (
                    output_base
                    / "germany"
                    / filename
                )

            else:

                slug = forecast.slugify(area)

                target = (
                    output_base
                    / "bundeslaender"
                    / slug
                    / filename
                )

            forecast.render_chart(
                output_path=target,
                area=area,
                parameter=parameter,
                as_of=as_of,
                month_days=month_days,
                monthly_average=monthly_averages[area][parameter],
                series=series
            )

            count += 1

            forecast.log(
                f"  AKTUELLER MONAT {area:28s} {parameter:5s} | "
                f"{series['model_count']:2d}/"
                f"{len(forecast.MODEL_ARCHIVES)} Modelle | "
                f"{target.relative_to(root)}"
            )

    expected = 3 * (1 + len(states))

    if count != expected:
        raise RuntimeError(
            f"Aktuelle Monatsdiagramme unvollständig: "
            f"{count}/{expected} erstellt."
        )

    return count


def make_next_month_outputs(
    root: Path,
    as_of: date,
    daily_averages: dict,
    model_daily: dict
) -> int:

    next_month_start, next_month_end = next_month_bounds(as_of)

    monthly_averages, states = forecast.load_monthly_averages(
        root,
        next_month_start.month
    )

    month_days = [
        next_month_start + timedelta(days=offset)
        for offset in range(
            (next_month_end - next_month_start).days + 1
        )
    ]

    next_month_model_daily = filter_model_daily(
        model_daily,
        next_month_start,
        next_month_end
    )

    output_base = (
        root
        / MONTHLY_OUTPUT_DIR
        / "next_month"
    )

    count = 0

    for area in ["Deutschland", *states]:

        if area not in monthly_averages or area not in daily_averages:
            forecast.log(
                f"WARNUNG: Keine Folgemonatsmittelwerte für "
                f"{area}; übersprungen."
            )
            continue

        for parameter, config in forecast.PARAMETERS.items():

            filename = MONTHLY_FILENAMES[parameter]

            daily_values = [
                daily_averages[area][
                    (next_month_start.month, day.day)
                ][parameter]
                for day in month_days
            ]

            series = forecast.build_chart_series(
                area=area,
                parameter=parameter,
                month_days=month_days,
                observations={},
                model_daily=next_month_model_daily,
                monthly_average=monthly_averages[area][parameter],
                as_of=next_month_start,
                daily_average_values=daily_values
            )

            series["unavailable_models"] = [
                forecast.MODEL_LABELS[model]
                for model in UNAVAILABLE_MODELS
            ]

            if area == "Deutschland":

                target = (
                    output_base
                    / "germany"
                    / filename
                )

            else:

                slug = forecast.slugify(area)

                target = (
                    output_base
                    / "bundeslaender"
                    / slug
                    / filename
                )

            forecast.render_chart(
                output_path=target,
                area=area,
                parameter=parameter,
                as_of=next_month_start,
                month_days=month_days,
                monthly_average=monthly_averages[area][parameter],
                series=series
            )

            count += 1

            forecast.log(
                f"  FOLGEMONAT {area:28s} {parameter:5s} | "
                f"{series['model_count']:2d}/"
                f"{len(forecast.MODEL_ARCHIVES)} Modelle | "
                f"{target.relative_to(root)}"
            )

    expected = 3 * (1 + len(states))

    if count != expected:
        raise RuntimeError(
            f"Folgemonatsdiagramme unvollständig: "
            f"{count}/{expected} erstellt."
        )

    return count


def make_outputs_with_next_month(
    root: Path,
    as_of: date,
    monthly_averages: dict,
    daily_averages: dict,
    states: list[str],
    observations: dict,
    model_daily: dict
) -> int:

    current_count = make_current_month_outputs(
        root=root,
        as_of=as_of,
        monthly_averages=monthly_averages,
        daily_averages=daily_averages,
        states=states,
        observations=observations,
        model_daily=model_daily
    )

    next_count = make_next_month_outputs(
        root=root,
        as_of=as_of,
        daily_averages=daily_averages,
        model_daily=model_daily
    )

    save_monthly_forecast_archive(root)

    forecast.log(
        f"Aktueller Monat: {current_count} Diagramme in "
        f"{MONTHLY_OUTPUT_DIR}/current_month/"
    )

    forecast.log(
        f"Folgemonat: {next_count} Diagramme in "
        f"{MONTHLY_OUTPUT_DIR}/next_month/"
    )

    return current_count


def main() -> int:

    global COMPLETED_MODELS

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--completed-model",
        choices=COMPLETED_MODEL_ORDER,
        help="Zuletzt erfolgreich durchgelaufenes Modell der Monatsmodellkette.",
    )
    args, base_arguments = parser.parse_known_args()

    completed_model = (
        args.completed_model
        or os.environ.get("MONTHLY_FORECAST_COMPLETED_MODEL", "").strip().casefold()
    )
    if completed_model:
        if completed_model not in COMPLETED_MODEL_ORDER:
            raise ValueError(
                "Unbekanntes abgeschlossenes Monatsmodell: "
                f"{completed_model}"
            )
        COMPLETED_MODELS = list(
            COMPLETED_MODEL_ORDER[:COMPLETED_MODEL_ORDER.index(completed_model) + 1]
        )
    else:
        COMPLETED_MODELS = []

    original_argv = sys.argv[:]
    sys.argv = [sys.argv[0], *base_arguments]

    try:
        forecast.load_observations = load_observations
        forecast.load_model_forecasts = load_model_forecasts
        forecast.make_outputs = make_outputs_with_next_month

        forecast.log(
            "Temperatur, Niederschlag und Sonnenschein: "
            "jeweils eigenes 0,1°-IDW-Raster, flächengewichtet."
        )
        forecast.log("Keine Klimafaktoren auf Beobachtungen oder Modellprognosen.")
        forecast.log(
            "Beobachtungen und Modellprognosen verwenden je Parameter "
            "dieselben Stationsnetze und IDW-Gewichte."
        )
        forecast.log("Modelllinien: ausschließlich Prognoseläufe vom heutigen Datum.")
        forecast.log("Modellprognosen: aktueller Monat und Folgemonat.")
        if COMPLETED_MODELS:
            forecast.log(
                "Abgeschlossene Monatsmodellstufe: "
                f"{forecast.MODEL_LABELS[COMPLETED_MODELS[-1]]}"
            )
        else:
            forecast.log("Keine abgeschlossene Monatsmodellstufe übergeben; Statushinweis deaktiviert.")

        return forecast.main()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":

    try:
        raise SystemExit(main())

    except Exception as error:

        forecast.log(f"FEHLER: {error}")

        if __debug__:
            import traceback
            traceback.print_exc()

        raise SystemExit(1)
