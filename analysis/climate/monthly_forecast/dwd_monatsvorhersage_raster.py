
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Monatsvorhersage mit IDW-Rasterung für TTT, RR1c und SunD1."""

from __future__ import annotations

import calendar
import csv
import gzip
import shutil

from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import dwd_monatsvorhersage as forecast

from monthly_raster import RasterInterpolator


_RASTER = None
_RASTER_ROOT = None

_ORIGINAL_MAKE_OUTPUTS = forecast.make_outputs

MONTHLY_OUTPUT_DIR = Path("output/images/monthly_forecast")

MONTHLY_FILENAMES = {
    "TTT": "temperatur.png",
    "RR1c": "niederschlag.png",
    "SunD1": "sonnenschein.png",
}


def copy_image(source: Path, target: Path) -> None:
    """Kopiert ein erzeugtes Diagramm an einen weiteren Ablageort."""

    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(
            f"Diagramm fehlt oder ist leer: {source}"
        )

    target.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(source, target)


def copy_current_month_outputs(
    root: Path,
    states: list[str]
) -> int:
    """Kopiert die aktuellen Monatsdiagramme in die neue Struktur."""

    legacy_germany = root / "output/images/latest"
    legacy_states = (
        root / "output/images/bundeslaender/monatsvorhersage"
    )

    new_base = root / MONTHLY_OUTPUT_DIR / "current_month"

    count = 0

    for area in ["Deutschland", *states]:

        for parameter, config in forecast.PARAMETERS.items():

            filename = MONTHLY_FILENAMES[parameter]

            if area == "Deutschland":

                source = legacy_germany / config["chart_file"]
                target = new_base / "germany" / filename

            else:

                slug = forecast.slugify(area)

                source = (
                    legacy_states
                    / slug
                    / config["chart_file"]
                )

                target = (
                    new_base
                    / "bundeslaender"
                    / slug
                    / filename
                )

            copy_image(source, target)
            count += 1

    return count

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
            raise ValueError(
                f"Keine DWD-Stationen für {parameter} gefunden. "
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
            f"IDW 8 nächste Stationen | "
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
        raise FileNotFoundError(
            f"DWD-Tagesarchiv fehlt: {path}"
        )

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

    files_found = 0

    models_with_current_temperature = set()

    for model, (directory, prefix) in forecast.MODEL_ARCHIVES.items():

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

    available = [
        forecast.MODEL_LABELS[model]
        for model in forecast.MODEL_ARCHIVES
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

    # Alte Verzeichnisse als Kompatibilitätskopien beibehalten.
    legacy_bases = [
        root / "output/images/next_month",
        root / "output/images/latest/next_month",
    ]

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

            if area == "Deutschland":

                target = (
                    output_base
                    / "germany"
                    / filename
                )

                legacy_targets = [
                    base / config["chart_file"]
                    for base in legacy_bases
                ]

            else:

                slug = forecast.slugify(area)

                target = (
                    output_base
                    / "bundeslaender"
                    / slug
                    / filename
                )

                legacy_targets = [
                    base
                    / "bundeslaender"
                    / slug
                    / config["chart_file"]
                    for base in legacy_bases
                ]

            forecast.render_chart(
                output_path=target,
                area=area,
                parameter=parameter,
                as_of=next_month_start,
                month_days=month_days,
                monthly_average=monthly_averages[area][parameter],
                series=series
            )

            # Bisherige URLs bleiben weiterhin bedienbar.
            for legacy_target in legacy_targets:
                copy_image(target, legacy_target)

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

    current_month_start = date(
        as_of.year,
        as_of.month,
        1
    )

    current_month_end = date(
        as_of.year,
        as_of.month,
        calendar.monthrange(as_of.year, as_of.month)[1]
    )

    current_month_model_daily = filter_model_daily(
        model_daily,
        current_month_start,
        current_month_end
    )

    # Bestehende Ausgabe zunächst unverändert erzeugen.
    # Damit bleiben alle bisherigen Bild-URLs erhalten.

    current_count = _ORIGINAL_MAKE_OUTPUTS(
        root=root,
        as_of=as_of,
        monthly_averages=monthly_averages,
        daily_averages=daily_averages,
        states=states,
        observations=observations,
        model_daily=current_month_model_daily
    )

    expected = 3 * (1 + len(states))

    if current_count != expected:
        raise RuntimeError(
            f"Aktuelle Monatsdiagramme unvollständig: "
            f"{current_count}/{expected} erstellt."
        )

    # Neue zentrale Ablage für den aktuellen Monat.
    copied_count = copy_current_month_outputs(
        root,
        states
    )

    if copied_count != expected:
        raise RuntimeError(
            f"Aktuelle Monatsdiagramme unvollständig kopiert: "
            f"{copied_count}/{expected}."
        )

    forecast.log(
        f"Aktueller Monat: {copied_count} Diagramme in "
        f"{MONTHLY_OUTPUT_DIR}/current_month/"
    )

    # Folgemonat ebenfalls in derselben Struktur erzeugen.
    next_count = make_next_month_outputs(
        root=root,
        as_of=as_of,
        daily_averages=daily_averages,
        model_daily=model_daily
    )

    forecast.log(
        f"Folgemonat: {next_count} Diagramme in "
        f"{MONTHLY_OUTPUT_DIR}/next_month/"
    )

    return current_count


def main() -> int:

    forecast.load_observations = load_observations
    forecast.load_model_forecasts = load_model_forecasts
    forecast.make_outputs = make_outputs_with_next_month

    forecast.log(
        "Temperatur, Niederschlag und Sonnenschein: "
        "jeweils eigenes 0,1°-IDW-Raster, flächengewichtet."
    )

    forecast.log(
        "Keine Klimafaktoren auf Beobachtungen oder Modellprognosen."
    )

    forecast.log(
        "Beobachtungen und Modellprognosen verwenden je Parameter "
        "dieselben Stationsnetze und IDW-Gewichte."
    )

    forecast.log(
        "Modelllinien: ausschließlich Prognoseläufe vom heutigen Datum."
    )

    forecast.log(
        "Modellprognosen: aktueller Monat und Folgemonat."
    )

    return forecast.main()


if __name__ == "__main__":

    try:
        raise SystemExit(main())

    except Exception as error:

        forecast.log(f"FEHLER: {error}")

        if __debug__:
            import traceback
            traceback.print_exc()

        raise SystemExit(1)
