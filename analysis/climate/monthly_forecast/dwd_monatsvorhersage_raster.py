#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Startet die bestehende Monatsvorhersage mit gerasterter Temperatur.

Die bisherige Monatsvorhersage bleibt unverändert. Dieses Einstiegsskript
ersetzt ausschließlich innerhalb dieses Action-Laufs die Temperatur-
Aggregation für DWD-Beobachtungen und Modellprognosen durch das getestete
0,1°-IDW-Raster. Niederschlag, Sonnenschein, Klimareferenz und Diagramme
verwenden weiterhin den bestehenden Code.
"""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from datetime import date, datetime, time, timezone
from pathlib import Path

import dwd_monatsvorhersage as forecast
from monthly_raster import RasterInterpolator


_RASTER: RasterInterpolator | None = None


def _get_raster(
    root: Path,
    stations: dict[str, dict[str, str]],
    month: int,
) -> RasterInterpolator:
    global _RASTER

    if _RASTER is None:
        _, states = forecast.load_monthly_averages(root, month)
        _RASTER = RasterInterpolator(root, stations, states)
        forecast.log(
            f"Temperatur-Raster: 0,1° | IDW 8 nächste Stationen | "
            f"{_RASTER.grid_count:,} Gitterpunkte | "
            f"mittlere Distanz zum nächsten Nachbarn "
            f"{_RASTER.mean_nearest_distance_km:.2f} km"
        )
        forecast.log(
            "Temperaturfaktor: wird nicht angewendet; "
            "TTT wird räumlich interpoliert."
        )

    return _RASTER


def load_observations(
    root: Path,
    month_start: date,
    as_of: date,
    stations: dict[str, dict[str, str]],
    factors: dict[str, dict[int, dict[str, float]]],
) -> dict[str, dict[date, dict[str, float]]]:
    """Lädt DWD-Tageswerte; rastert nur Temperatur, nicht Regen/Sonne."""
    raster = _get_raster(root, stations, month_start.month)
    path = root / "data/observations/dwd/daily" / f"{month_start:%Y-%m}.csv.gz"
    output: dict[str, dict[date, dict[str, float]]] = defaultdict(dict)
    if not path.is_file():
        raise FileNotFoundError(f"DWD-Tagesarchiv fehlt: {path}")

    required = {
        "datum", "station_id", "temperatur_mittel_c",
        "niederschlag_mm", "sonnenscheindauer_h",
    }
    other_counts: dict[tuple[str, date, str], list[float]] = defaultdict(list)
    temperature_by_day: dict[date, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
        if not header:
            raise ValueError(f"DWD-Tagesarchiv ist leer: {path}")
        delimiter = forecast.detect_delimiter(header)
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        columns = {
            str(name).strip().lstrip("\ufeff").casefold()
            for name in (reader.fieldnames or [])
        }
        missing = required - columns
        if missing:
            raise ValueError(
                f"Unerwartetes Schema in {path.name}; "
                f"fehlend: {', '.join(sorted(missing))}"
            )

        for raw in reader:
            row = forecast.normalized_row(raw)
            obs_date = forecast.parse_date(row.get("datum"))
            station_id = forecast.normalize_station_id(row.get("station_id"))
            if obs_date is None or not (month_start <= obs_date < as_of):
                continue
            station = stations.get(station_id)
            if station is None:
                continue
            state = station["bundesland"]

            for parameter, config in forecast.PARAMETERS.items():
                value = forecast.parse_number(row.get(config["observation_field"]))
                if value is None:
                    continue

                if parameter == "TTT":
                    temperature_by_day[obs_date][station_id].append(value)
                    continue

                # RR1c und SunD1 bleiben beim bisherigen Faktorverfahren.
                if state not in forecast.STATE_EXCLUDE:
                    if state not in factors or obs_date.month not in factors[state]:
                        raise ValueError(
                            f"Kein Klimafaktor für Bundesland '{state}', "
                            f"Monat {obs_date.month:02d} "
                            f"(DWD-Station {station_id})."
                        )
                    other_counts[(state, obs_date, parameter)].append(value)
                other_counts[("Deutschland", obs_date, parameter)].append(value)

    for (area, obs_date, parameter), values in other_counts.items():
        if values:
            factor = factors[area][obs_date.month][parameter]
            output[area].setdefault(obs_date, {})[parameter] = (
                sum(values) / len(values)
            ) * factor

    # Pro Station zunächst den Tageswert bilden, anschließend interpolieren.
    for obs_date, station_lists in temperature_by_day.items():
        station_values = {
            station_id: sum(values) / len(values)
            for station_id, values in station_lists.items()
            if values
        }
        for area, value in raster.area_means(station_values).items():
            output[area].setdefault(obs_date, {})["TTT"] = value

    observed_days = len(set(temperature_by_day) | {key[1] for key in other_counts})
    forecast.log(
        f"DWD-Istwerte: {path.name} | "
        f"{sum(len(values) for values in output.values()):,} Gebiets-Tageswerte | "
        f"{observed_days} Beobachtungstage"
    )
    return output


def load_model_forecasts(
    root: Path,
    as_of: date,
    stations: dict[str, dict[str, str]],
    factors: dict[str, dict[int, dict[str, float]]],
) -> dict[str, dict[date, dict[str, dict[str, float]]]]:
    """Lädt Stationsprognosen; rastert je Modell/Tag ausschließlich TTT."""
    raster = _get_raster(root, stations, as_of.month)
    # Monatsdiagramme zeigen ausschließlich Läufe des aktuellen Kalendertags.
    # Sonst würden z. B. alte IFS-Werte vom Vortag als heutige Verfügbarkeit
    # erscheinen, obwohl der heutige IFS-Lauf noch gar nicht gelaufen ist.
    archive_months = [as_of.strftime("%Y-%m")]
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = now_utc if as_of == forecast.berlin_today() else datetime.combine(
        as_of, time(23, 59, 59), tzinfo=timezone.utc
    )

    station_ids = set(stations)
    selected_init: dict[tuple[str, date], datetime] = {}
    selected_rows: dict[
        tuple[str, date], dict[tuple[str, str], float]
    ] = defaultdict(dict)
    files_found = 0
    models_with_current_temperature = set()

    for model, (directory, prefix) in forecast.MODEL_ARCHIVES.items():
        paths = [root / directory / f"{prefix}{month}.csv.gz" for month in archive_months]
        paths = [path for path in paths if path.is_file()]
        if not paths:
            forecast.log(f"{forecast.MODEL_LABELS[model]}: kein Monatsarchiv im Suchzeitraum")
            continue

        model_rows = 0
        model_temperature_rows = 0
        files_found += len(paths)
        for path in paths:
            try:
                with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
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
                        "run_date", "forecast_date", "record_type",
                        "station_id", "parameter", "value",
                    }
                    missing = required - columns
                    if missing:
                        forecast.log(
                            f"WARNUNG {forecast.MODEL_LABELS[model]}: {path.name} "
                            f"übersprungen; fehlend: {', '.join(sorted(missing))}"
                        )
                        continue

                    for raw in reader:
                        row = forecast.normalized_row(raw)
                        if not forecast.is_station_record(row.get("record_type")):
                            continue
                        station_id = forecast.normalize_station_id(row.get("station_id"))
                        if station_id not in station_ids:
                            continue
                        parameter = forecast.normalize_parameter(row.get("parameter"))
                        if not parameter:
                            continue
                        forecast_date = forecast.parse_date(row.get("forecast_date"))
                        run_date = forecast.parse_date(row.get("run_date"))
                        if forecast_date is None or run_date is None:
                            continue
                        if forecast_date < as_of or (
                            forecast_date.year, forecast_date.month
                        ) != (as_of.year, as_of.month):
                            continue
                        if run_date != as_of:
                            continue

                        initialization = forecast.parse_issue_datetime(
                            run_date, row.get("issue_time")
                        )
                        if initialization is None or initialization > cutoff_utc:
                            continue
                        value = forecast.parse_number(row.get("value"))
                        if value is None:
                            continue
                        value = forecast.normalize_unit(parameter, value, row.get("unit"))

                        key = (model, forecast_date)
                        previous_init = selected_init.get(key)
                        if previous_init is None or initialization > previous_init:
                            selected_init[key] = initialization
                            selected_rows[key] = {}
                        elif initialization < previous_init:
                            continue
                        selected_rows[key][(station_id, parameter)] = value
                        model_rows += 1
                        if parameter == "TTT":
                            model_temperature_rows += 1
                            models_with_current_temperature.add(model)
            except (OSError, EOFError, gzip.BadGzipFile, UnicodeError, csv.Error) as exc:
                forecast.log(
                    f"WARNUNG {forecast.MODEL_LABELS[model]}: "
                    f"{path.name} nicht lesbar: {exc}"
                )

        forecast.log(
            f"{forecast.MODEL_LABELS[model]}: {len(paths)} Monatsarchive geprüft | "
            f"{model_rows:,} Werte aus heutigem Lauf | "
            f"{model_temperature_rows:,} Temperaturwerte"
        )

    available_labels = [
        forecast.MODEL_LABELS[model]
        for model in forecast.MODEL_ARCHIVES
        if model in models_with_current_temperature
    ]
    forecast.log(
        f"Aktuelle Temperaturmodelle: {len(available_labels)}/"
        f"{len(forecast.MODEL_ARCHIVES)}"
        + (f" ({', '.join(available_labels)})" if available_labels else " (noch keines verfügbar)")
    )
    forecast.log(
        "Niederschlag und Sonnenschein: unverändert Stationsmittel × Klimafaktor; "
        "keine Rasterung."
    )

    model_daily: dict[str, dict[date, dict[str, dict[str, float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )

    for (model, forecast_date), station_values in selected_rows.items():
        temperature_values = {
            station_id: value
            for (station_id, parameter), value in station_values.items()
            if parameter == "TTT"
        }
        if temperature_values:
            for area, value in raster.area_means(temperature_values).items():
                model_daily[area][forecast_date]["TTT"][model] = value

        # Niederschlag/Sonnenschein behalten die bisherige Stationsmittel-Logik.
        other_sums: dict[tuple[str, str], float] = defaultdict(float)
        other_counts: dict[tuple[str, str], int] = defaultdict(int)
        for (station_id, parameter), value in station_values.items():
            if parameter == "TTT":
                continue
            state = stations[station_id]["bundesland"]
            areas = ["Deutschland"]
            if state not in forecast.STATE_EXCLUDE:
                areas.append(state)
            for area in areas:
                key = (area, parameter)
                other_sums[key] += value
                other_counts[key] += 1

        for (area, parameter), total in other_sums.items():
            count = other_counts[(area, parameter)]
            if count:
                factor = factors[area][forecast_date.month][parameter]
                model_daily[area][forecast_date][parameter][model] = (
                    total / count
                ) * factor

    forecast.log(
        f"Modellprognosen: {len(selected_rows):,} Modell-/Prognosetage aus "
        f"{files_found} Monatsarchiven | nur Laufdatum {as_of:%d.%m.%Y}"
    )
    return model_daily


def main() -> int:
    forecast.load_observations = load_observations
    forecast.load_model_forecasts = load_model_forecasts
    forecast.log("Temperatur: 0,1°-IDW-Raster, flächengewichtet; ohne Klimafaktor.")
    forecast.log("Niederschlag/Sonne: bisherige Stationsmittel mit Klimafaktoren.")
    forecast.log("Modelllinien: ausschließlich Prognoseläufe vom heutigen Datum.")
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
