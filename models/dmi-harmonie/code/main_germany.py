import os
import time
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".."))
STATION_FILE = os.path.join(REPO_ROOT, "data", "reference", "germany", "stations.csv")
STATION_GRID_FILE = os.path.join(REPO_ROOT, "data", "reference", "station_grids", "dmi-harmonie.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "dmi_archive")

API_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
MODEL = "dmi_harmonie_arome_europe"
RUN_HOURS = tuple(range(0, 24, 3))
TIMEOUT = (30, 300)
MAX_RETRIES = 2
MAX_LOCATIONS_PER_REQUEST = 1000

PARAMETERS = {
    "TTT": ("Temperaturmittel", "°C"),
    "TX": ("Tageshöchsttemperatur", "°C"),
    "TN": ("Tagestiefsttemperatur", "°C"),
    "TGK": ("Temperaturspanne", "K"),
    "SunD1": ("Sonnenscheindauer", "h"),
    "RR1c": ("Niederschlag", "mm"),
    "FX1": ("Maximale Windböe", "m/s")
}


def find_latest_available_run(grid_point):
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    candidates = []

    for day_offset in range(10):
        run_date = now.date() - timedelta(days=day_offset)
        for run_hour in RUN_HOURS:
            candidate = datetime(
                run_date.year,
                run_date.month,
                run_date.day,
                run_hour,
                tzinfo=timezone.utc
            )
            if candidate <= now:
                candidates.append(candidate)

    for candidate in sorted(candidates, reverse=True):
        run_string = candidate.strftime("%Y-%m-%dT%H:%M")
        params = {
            "latitude": f"{float(grid_point['grid_latitude']):.8f}",
            "longitude": f"{float(grid_point['grid_longitude']):.8f}",
            "models": MODEL,
            "run": run_string,
            "cell_selection": "nearest",
            "elevation": "nan",
            "timezone": "UTC",
            "forecast_days": 3,
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
            "hourly": "temperature_2m,precipitation",
            "daily": (
                "temperature_2m_max,temperature_2m_min,"
                "wind_gusts_10m_max,sunshine_duration,precipitation_sum"
            )
        }

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = requests.get(API_URL, params=params, timeout=TIMEOUT)

                if response.status_code == 400:
                    try:
                        error_data = response.json()
                    except ValueError:
                        error_data = {}
                    reason = str(error_data.get("reason", response.text[:500]))
                    reason_lower = reason.lower()

                    if "no data is available for this location" in reason_lower:
                        log(
                            f"DMI HARMONIE DINI-Modelllauf {run_string} am Prüfpunkt nicht verfügbar."
                        )
                        break

                    if "run" in reason_lower or "initialisation" in reason_lower:
                        log(f"DMI HARMONIE DINI-Modelllauf {run_string} noch nicht verfügbar.")
                        break

                    raise RuntimeError(
                        f"Open-Meteo HTTP 400 beim Prüfen von {run_string}: {reason}"
                    )

                response.raise_for_status()
                data = response.json()
                if isinstance(data, dict) and data.get("error"):
                    raise RuntimeError(
                        data.get("reason", "Unbekannter Open-Meteo-API-Fehler")
                    )
                if isinstance(data, list):
                    if not data or not isinstance(data[0], dict):
                        raise RuntimeError("Ungültige Prüfantwort der Open-Meteo-API.")
                    data = data[0]

                hourly = data.get("hourly", {}) if isinstance(data, dict) else {}
                daily = data.get("daily", {}) if isinstance(data, dict) else {}
                if not hourly.get("time") or not daily.get("time"):
                    raise RuntimeError(
                        f"DMI HARMONIE DINI-Modelllauf {run_string} enthält am Prüfpunkt "
                        "keine vollständigen Stunden- und Tageswerte."
                    )

                log(
                    f"Verwende letzten verfügbaren vollständigen DMI HARMONIE DINI-Modelllauf: "
                    f"{run_string} UTC."
                )
                return candidate, run_string

            except requests.RequestException as error:
                if attempt < MAX_RETRIES:
                    wait_seconds = attempt * 5
                    log(
                        f"Verbindungsfehler beim Prüfen von {run_string} "
                        f"(Versuch {attempt}/{MAX_RETRIES}): {error}. "
                        f"Neuer Versuch in {wait_seconds} Sekunden."
                    )
                    time.sleep(wait_seconds)
                    continue
                log(f"DMI HARMONIE DINI-Modelllauf {run_string} konnte nicht geprüft werden: {error}")

            except (ValueError, RuntimeError) as error:
                raise RuntimeError(
                    f"Fehler bei der Prüfung des DMI HARMONIE DINI-Modelllaufs {run_string}: {error}"
                ) from error

    raise RuntimeError(
        "Kein verfügbarer vollständiger DMI HARMONIE DINI-Modelllauf (00/03/06/09/12/15/18/21 UTC) "
        "innerhalb der letzten 10 Tage gefunden."
    )


def load_station_data():
    if not os.path.exists(STATION_FILE):
        raise FileNotFoundError(STATION_FILE)
    if not os.path.exists(STATION_GRID_FILE):
        raise FileNotFoundError(
            f"Zentrale Gitterdatei fehlt: {STATION_GRID_FILE}"
        )

    stations = pd.read_csv(
        STATION_FILE,
        dtype={"station_id": str, "mosmix_code": str},
        encoding="utf-8-sig"
    )
    stations.columns = stations.columns.str.strip()

    required_columns = {
        "mosmix_code", "mosmix_name", "station_id", "name",
        "bundesland", "latitude", "longitude", "stationshoehe"
    }
    missing_columns = required_columns - set(stations.columns)
    if missing_columns:
        raise ValueError(
            f"Fehlende Spalten in der zentralen Stationsliste: {sorted(missing_columns)}"
        )

    stations["mosmix_code"] = stations["mosmix_code"].astype(str).str.strip()
    if stations["mosmix_code"].duplicated().any():
        raise ValueError("Doppelte mosmix_code in der zentralen Stationsliste.")

    stations["latitude"] = pd.to_numeric(stations["latitude"], errors="raise")
    stations["longitude"] = pd.to_numeric(stations["longitude"], errors="raise")
    stations["stationshoehe"] = pd.to_numeric(
        stations["stationshoehe"], errors="coerce"
    )

    if stations.empty:
        raise ValueError("Keine Stationsdaten gefunden.")
    if not np.isfinite(
        stations[["latitude", "longitude"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Ungültige Stationskoordinaten.")

    grid = pd.read_csv(
        STATION_GRID_FILE,
        sep=";",
        dtype={"station_id": "string"},
        encoding="utf-8-sig"
    )
    grid.columns = grid.columns.str.strip()
    grid_required = {
        "station_id", "latitude", "longitude", "dmi_grid_index",
        "grid_latitude", "grid_longitude", "distance_km"
    }
    grid_missing = grid_required - set(grid.columns)
    if grid_missing:
        raise ValueError(
            f"Fehlende Spalten in dmi-harmonie.csv: {sorted(grid_missing)}"
        )

    stations["station_id"] = (
        stations["station_id"].astype("string").str.strip().str.zfill(5)
    )
    grid["station_id"] = (
        grid["station_id"].astype("string").str.strip().str.zfill(5)
    )

    if stations["station_id"].duplicated().any():
        raise ValueError("Doppelte station_id in der zentralen Stationsliste.")
    if grid["station_id"].duplicated().any():
        raise ValueError("Doppelte station_id in dmi-harmonie.csv.")

    if set(grid["station_id"]) != set(stations["station_id"]):
        missing = sorted(set(stations["station_id"]) - set(grid["station_id"]))
        extra = sorted(set(grid["station_id"]) - set(stations["station_id"]))
        raise ValueError(
            f"dmi-harmonie.csv passt nicht zur zentralen Stationsliste. "
            f"Fehlend: {missing[:20]}; zusätzlich: {extra[:20]}"
        )

    grid = grid.set_index("station_id")
    station_index = stations.set_index("station_id")
    grid = grid.loc[station_index.index]

    if not np.allclose(
        station_index[["latitude", "longitude"]].to_numpy(dtype=float),
        grid[["latitude", "longitude"]].to_numpy(dtype=float),
        rtol=0,
        atol=1e-7
    ):
        raise ValueError(
            "Die Stationskoordinaten in dmi-harmonie.csv stimmen nicht mit "
            "der zentralen Stationsliste überein."
        )

    stations["dmi_grid_index"] = pd.to_numeric(
        stations["station_id"].map(grid["dmi_grid_index"]), errors="raise"
    ).astype(np.int64)
    stations["grid_latitude"] = stations["station_id"].map(grid["grid_latitude"])
    stations["grid_longitude"] = stations["station_id"].map(grid["grid_longitude"])
    stations["distance_km"] = stations["station_id"].map(grid["distance_km"])

    return stations.reset_index(drop=True)


def fetch_grid_points(grid_points, run_string):
    if len(grid_points) > MAX_LOCATIONS_PER_REQUEST:
        raise ValueError(
            f"{len(grid_points)} Gitterpunkte überschreiten das Open-Meteo-Limit "
            f"von {MAX_LOCATIONS_PER_REQUEST} Standorten pro Anfrage."
        )

    params = {
        "latitude": ",".join(
            f"{value:.8f}" for value in grid_points["grid_latitude"]
        ),
        "longitude": ",".join(
            f"{value:.8f}" for value in grid_points["grid_longitude"]
        ),
        "models": MODEL,
        "run": run_string,
        "cell_selection": "nearest",
        "elevation": ",".join(["nan"] * len(grid_points)),
        "timezone": "UTC",
        "forecast_days": 3,
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "hourly": "temperature_2m,precipitation",
        "daily": (
            "temperature_2m_max,temperature_2m_min,"
            "wind_gusts_10m_max,sunshine_duration,precipitation_sum"
        )
    }

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(API_URL, data=params, timeout=TIMEOUT)

            if response.status_code == 400:
                try:
                    error_data = response.json()
                except ValueError:
                    error_data = {}
                reason = error_data.get("reason", response.text[:1000])
                raise RuntimeError(f"Open-Meteo HTTP 400: {reason}")

            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()

            response.raise_for_status()
            data = response.json()

            if isinstance(data, dict) and data.get("error"):
                raise RuntimeError(
                    data.get("reason", "Unbekannter Open-Meteo-API-Fehler")
                )
            if isinstance(data, dict):
                data = [data]
            if not isinstance(data, list) or len(data) != len(grid_points):
                raise RuntimeError(
                    f"Unerwartete API-Antwort: erwartet {len(grid_points)} "
                    f"Gitterpunkte, erhalten "
                    f"{len(data) if isinstance(data, list) else type(data).__name__}."
                )

            for index, location_data in enumerate(data):
                if not isinstance(location_data, dict):
                    raise RuntimeError(
                        f"Ungültige API-Antwort für DMI HARMONIE DINI-Gitterpunkt "
                        f"{int(grid_points.iloc[index]['dmi_grid_index'])}."
                    )
                hourly = location_data.get("hourly", {})
                daily = location_data.get("daily", {})
                grid_index = int(grid_points.iloc[index]["dmi_grid_index"])
                if not hourly.get("time"):
                    raise RuntimeError(
                        f"DMI HARMONIE DINI liefert keine Stundenwerte für Gitterpunkt {grid_index}."
                    )
                if not daily.get("time"):
                    raise RuntimeError(
                        f"DMI HARMONIE DINI liefert keine Tageswerte für Gitterpunkt {grid_index}."
                    )

                required_values = (
                    (hourly, "temperature_2m"),
                    (hourly, "precipitation"),
                    (daily, "temperature_2m_max"),
                    (daily, "temperature_2m_min"),
                    (daily, "wind_gusts_10m_max"),
                    (daily, "sunshine_duration"),
                    (daily, "precipitation_sum")
                )
                for source, variable in required_values:
                    values = source.get(variable)
                    if not isinstance(values, list) or not any(
                        value is not None for value in values
                    ):
                        raise RuntimeError(
                            f"DMI HARMONIE DINI liefert für Gitterpunkt {grid_index} keine "
                            f"brauchbaren Werte für {variable}."
                        )

            return data

        except requests.RequestException as error:
            last_error = error
            if attempt < MAX_RETRIES:
                wait_seconds = attempt * 5
                log(
                    f"DMI HARMONIE DINI-Gesamtabfrage fehlgeschlagen (Versuch "
                    f"{attempt}/{MAX_RETRIES}): {error}. "
                    f"Neuer Versuch in {wait_seconds} Sekunden."
                )
                time.sleep(wait_seconds)
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(
                f"DMI HARMONIE DINI-Antwort für {len(grid_points)} eindeutige Gitterpunkte "
                f"ist unvollständig oder ungültig: {error}"
            ) from error

    raise RuntimeError(
        f"DMI HARMONIE DINI-Abruf für {len(grid_points)} eindeutige Gitterpunkte "
        f"nach {MAX_RETRIES} Versuchen fehlgeschlagen: {last_error}"
    )


def load_forecasts(stations, run_string):
    grid_points = (
        stations[
            ["dmi_grid_index", "grid_latitude", "grid_longitude"]
        ]
        .drop_duplicates(subset="dmi_grid_index")
        .reset_index(drop=True)
    )

    print(
        f"Lade DMI HARMONIE DINI ({MODEL}) für {len(stations)} Stationen bzw. "
        f"{len(grid_points)} eindeutige native Gitterpunkte in einer POST-Anfrage, "
        f"Modelllauf {run_string} UTC.",
        flush=True
    )

    grid_forecasts = fetch_grid_points(grid_points, run_string)
    forecast_by_grid_index = dict(
        zip(grid_points["dmi_grid_index"].astype(int), grid_forecasts)
    )

    forecasts = [
        forecast_by_grid_index[int(grid_index)]
        for grid_index in stations["dmi_grid_index"]
    ]

    if len(forecasts) != len(stations):
        raise RuntimeError(
            f"Unvollständige Stationszuordnung: {len(forecasts)} von "
            f"{len(stations)} Stationen."
        )

    print(f"[{len(forecasts)}/{len(stations)}] Stationen mit DMI HARMONIE DINI-Daten zugeordnet.")
    return forecasts

def get_daily_value(daily, parameter, date_string):
    if not isinstance(daily, dict):
        return np.nan

    dates = daily.get("time") or []
    try:
        index = dates.index(date_string)
    except (ValueError, AttributeError):
        return np.nan

    values = daily.get(parameter)
    if not isinstance(values, (list, tuple, np.ndarray)) or index >= len(values):
        return np.nan

    try:
        value = float(values[index])
    except (TypeError, ValueError, OverflowError):
        return np.nan

    return value if np.isfinite(value) else np.nan


def get_hourly_daily_sum(hourly, parameter, date_string, station_code, daily=None):
    if not isinstance(hourly, dict):
        hourly = {}

    times = hourly.get("time") or []
    values = hourly.get(parameter) or []
    next_date = (
        datetime.strptime(date_string, "%Y-%m-%d").date()
        + timedelta(days=1)
    ).isoformat()
    start_time = f"{date_string}T00:00"
    end_time = f"{next_date}T00:00"

    selected = [
        value
        for timestamp, value in zip(times, values)
        if isinstance(timestamp, str) and start_time < timestamp <= end_time
    ]

    try:
        hourly_values = np.asarray(selected, dtype=float)
        hourly_values_valid = (
            len(hourly_values) == 24
            and np.isfinite(hourly_values).all()
        )
    except (TypeError, ValueError, OverflowError):
        hourly_values = np.asarray([], dtype=float)
        hourly_values_valid = False

    if hourly_values_valid:
        return float(hourly_values.sum())

    # Bei unvollständigen Stundenwerten den offiziellen Tageswert verwenden.
    daily_total = get_daily_value(daily, "precipitation_sum", date_string)
    if np.isfinite(daily_total):
        return float(daily_total)

    return np.nan


def get_daily_mean_temperature(hourly, date_string):
    if not isinstance(hourly, dict):
        return np.nan

    times = hourly.get("time") or []
    values = hourly.get("temperature_2m") or []
    selected = []

    for timestamp, value in zip(times, values):
        if not isinstance(timestamp, str) or not timestamp.startswith(date_string):
            continue
        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(numeric_value):
            selected.append(numeric_value)

    return float(np.mean(selected)) if selected else np.nan

def get_complete_forecast_dates(forecasts):
    reference_forecast = next(
        (
            forecast
            for forecast in forecasts
            if isinstance(forecast, dict)
            and isinstance(forecast.get("hourly"), dict)
            and isinstance(forecast.get("daily"), dict)
            and forecast["hourly"].get("time")
            and forecast["daily"].get("time")
        ),
        None
    )
    if reference_forecast is None:
        raise RuntimeError("Der Modelllauf enthält keine Stunden- und Tageswerte.")

    hourly_times = set(reference_forecast["hourly"]["time"])
    daily_dates = reference_forecast["daily"]["time"]
    complete_dates = []

    for date_string in daily_dates:
        required_hours = {
            f"{date_string}T{hour:02d}:00"
            for hour in range(24)
        }
        if required_hours.issubset(hourly_times):
            complete_dates.append(date_string)

    if not complete_dates:
        raise RuntimeError(
            "Der DMI HARMONIE DINI-Modelllauf enthält keinen vollständig verfügbaren "
            "UTC-Prognosetag mit 24 Stundenwerten."
        )

    if len(complete_dates) != len(daily_dates):
        log(
            f"Verwende {len(complete_dates)} vollständig verfügbare UTC-Tage; "
            f"unvollständige Anfangs- oder Endtage werden ausgelassen."
        )

    return complete_dates


def calculate_station_values(stations, forecasts, forecast_date, day_offset):
    date_string = forecast_date.isoformat()
    results = []

    for index, station in stations.iterrows():
        data = forecasts[index] if isinstance(forecasts[index], dict) else {}
        daily = data.get("daily", {})
        hourly = data.get("hourly", {})
        if not isinstance(daily, dict):
            daily = {}
        if not isinstance(hourly, dict):
            hourly = {}

        temperature_mean = get_daily_mean_temperature(hourly, date_string)
        temperature_max = get_daily_value(daily, "temperature_2m_max", date_string)
        temperature_min = get_daily_value(daily, "temperature_2m_min", date_string)
        sunshine_duration_seconds = get_daily_value(
            daily, "sunshine_duration", date_string
        )
        sunshine_duration = (
            sunshine_duration_seconds / 3600.0
            if np.isfinite(sunshine_duration_seconds)
            else np.nan
        )
        precipitation = get_hourly_daily_sum(
            hourly, "precipitation", date_string, station["mosmix_code"], daily
        )
        max_gust = get_daily_value(daily, "wind_gusts_10m_max", date_string)

        values_by_parameter = {
            "TTT": temperature_mean,
            "TX": temperature_max,
            "TN": temperature_min,
            "TGK": (
                temperature_max - temperature_min
                if np.isfinite(temperature_max) and np.isfinite(temperature_min)
                else np.nan
            ),
            "SunD1": sunshine_duration,
            "RR1c": round(precipitation, 1) if np.isfinite(precipitation) else np.nan,
            "FX1": max_gust
        }

        for parameter, value in values_by_parameter.items():
            parameter_name, unit = PARAMETERS[parameter]
            results.append({
                "forecast_date": date_string,
                "record_type": "station",
                "statistic": "value",
                "region": station["bundesland"],
                "mosmix_code": station["mosmix_code"],
                "mosmix_name": station["mosmix_name"],
                "station_id": station["station_id"],
                "name": station["name"],
                "bundesland": station["bundesland"],
                "latitude": station["latitude"],
                "longitude": station["longitude"],
                "stationshoehe": station["stationshoehe"],
                "parameter": parameter,
                "parameter_name": parameter_name,
                "unit": unit,
                "value": value
            })

    return results


def calculate_region_averages(station_results):
    results = []
    df = pd.DataFrame(station_results)

    for parameter in df["parameter"].unique():
        parameter_df = df[df["parameter"] == parameter]
        parameter_name = parameter_df.iloc[0]["parameter_name"]
        unit = parameter_df.iloc[0]["unit"]
        forecast_date = parameter_df.iloc[0]["forecast_date"]

        for bundesland in sorted(parameter_df["bundesland"].dropna().unique()):
            region_df = parameter_df[parameter_df["bundesland"] == bundesland]
            results.append({
                "forecast_date": forecast_date,
                "record_type": "bundesland",
                "statistic": "mean",
                "region": bundesland,
                "parameter": parameter,
                "parameter_name": parameter_name,
                "unit": unit,
                "value": (
                    round(region_df["value"].mean(), 1)
                    if parameter == "RR1c"
                    else region_df["value"].mean()
                )
            })

        results.append({
            "forecast_date": forecast_date,
            "record_type": "germany",
            "statistic": "mean",
            "region": "Deutschland",
            "parameter": parameter,
            "parameter_name": parameter_name,
            "unit": unit,
            "value": (
                round(parameter_df["value"].mean(), 1)
                if parameter == "RR1c"
                else parameter_df["value"].mean()
            )
        })

    return results


def save_archive(result_df, run_date):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_file = os.path.join(
        OUTPUT_DIR, f"dmi_{run_date.strftime('%Y-%m')}.csv.gz"
    )

    if os.path.exists(output_file):
        existing_df = pd.read_csv(output_file, compression="gzip")
        existing_df["run_date"] = existing_df["run_date"].astype(str)
        existing_df = existing_df[existing_df["run_date"] != run_date.isoformat()]
        result_df = pd.concat([existing_df, result_df], ignore_index=True)

    temp_output = output_file + ".tmp"
    try:
        result_df.to_csv(temp_output, index=False, compression="gzip")
        os.replace(temp_output, output_file)
    finally:
        if os.path.exists(temp_output):
            os.remove(temp_output)

    return output_file, len(result_df)


import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.spatial import cKDTree
from pyproj import Transformer
from shapely.ops import unary_union
from shapely import vectorized

SHAPEFILE = os.path.join(REPO_ROOT, "data", "reference", "germany", "gadm41_DEU_1.json")
MAP_OUTPUT_DIR = os.path.join(BASE_DIR, "dmi_maps")

MAP_PARAMETERS = {
    "TX": ("Tageshöchsttemperatur (°C)", ""),
    "TN": ("Tagestiefsttemperatur (°C)", ""),
    "TGK": ("Temperaturspanne (K)", ""),
    "TTT": ("Tagesmitteltemperatur (°C)", ""),
    "SunD1": ("Sonnenscheindauer (h)", ""),
    "RR1c": ("Niederschlagsmenge (mm)", "mm"),
    "FX1": ("Stärkste Windböe (km/h)", "km/h")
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
    ]}
}

MAP_NAMES = {
    "TX": "tx", "TN": "tn", "TGK": "tg",
    "TTT": "tt", "SunD1": "sonne",
    "RR1c": "niederschlag", "FX1": "wind"
}


def log(message):
    print(message, flush=True)


def get_cmap(parameter):
    return LinearSegmentedColormap.from_list(
        parameter, PLOT_STYLES[parameter]["colors"]
    )


def get_norm(parameter, number_of_days=None):
    style = PLOT_STYLES[parameter]
    if number_of_days is None:
        vmax = style["vmax"]
    elif parameter == "SunD1":
        vmax = 16.0 * number_of_days
    elif parameter == "RR1c":
        vmax = 50.0 + 50.0 * math.log(number_of_days)
    else:
        vmax = style["vmax"]
    return Normalize(vmin=style["vmin"], vmax=vmax, clip=True)


def format_value(value):
    if pd.isna(value):
        return "–"
    return f"{value:.1f}".replace(".", ",")


def load_germany():
    if not os.path.exists(SHAPEFILE):
        raise FileNotFoundError(SHAPEFILE)
    germany = gpd.read_file(SHAPEFILE)
    if germany.crs is None:
        raise ValueError("Deutschland-Geometrie besitzt kein CRS.")
    return germany


def create_geodata(archive, forecast_date, parameter):
    station_rows = archive[
        (archive["record_type"] == "station")
    ].copy()
    date_rows = station_rows[
        station_rows["forecast_date"].astype(str) == str(forecast_date)
    ].copy()

    # Stations und Koordinaten bleiben auch dann erhalten, wenn für einen
    # Parameter oder einen ganzen Prognosetag keine Werte geliefert wurden.
    base_rows = date_rows if not date_rows.empty else station_rows
    metadata_columns = [
        column for column in [
            "station_id", "mosmix_code", "mosmix_name", "name", "bundesland",
            "latitude", "longitude", "stationshoehe"
        ]
        if column in base_rows.columns
    ]
    data = base_rows.drop_duplicates(subset="station_id", keep="first")[
        metadata_columns
    ].copy() if not base_rows.empty else pd.DataFrame(columns=metadata_columns)

    parameter_rows = date_rows[date_rows["parameter"] == parameter].copy()
    if not parameter_rows.empty:
        parameter_rows["value"] = pd.to_numeric(
            parameter_rows["value"], errors="coerce"
        )
        parameter_values = parameter_rows.drop_duplicates(
            subset="station_id", keep="first"
        ).set_index("station_id")["value"]
        data["value"] = data["station_id"].map(parameter_values)
    else:
        data["value"] = np.nan

    if parameter == "FX1":
        data["value"] = pd.to_numeric(data["value"], errors="coerce") * 3.6

    data["latitude"] = pd.to_numeric(data.get("latitude"), errors="coerce")
    data["longitude"] = pd.to_numeric(data.get("longitude"), errors="coerce")
    data = data.dropna(subset=["latitude", "longitude"])
    data = data.drop_duplicates(subset="station_id", keep="first")

    if data.empty:
        log(
            f"Warnung: Keine Stationskoordinaten für {parameter} am "
            f"{forecast_date}; erstelle eine leere Karte."
        )
        data = pd.DataFrame(columns=metadata_columns + ["value"])
        data["latitude"] = pd.Series(dtype=float)
        data["longitude"] = pd.Series(dtype=float)
        data["station_id"] = pd.Series(dtype=str)
        data["bundesland"] = pd.Series(dtype=str)

    valid_count = int(pd.to_numeric(data["value"], errors="coerce").notna().sum())
    if valid_count == 0:
        log(
            f"Hinweis: Keine gültigen Stationswerte für {parameter} am "
            f"{forecast_date}; Karte wird ohne Werte erstellt."
        )

    geometry = gpd.points_from_xy(data["longitude"], data["latitude"])
    return gpd.GeoDataFrame(data, geometry=geometry, crs="EPSG:4326")

def interpolate(germany, gdf, parameter, resolution_x=400,
                resolution_y=500, neighbors=8, power=2.0):
    valid = gdf[gdf[parameter].notna()].copy()
    if len(valid) < 3:
        return None
    transformer = Transformer.from_crs(gdf.crs, "EPSG:3035", always_xy=True)
    station_x, station_y = transformer.transform(
        valid.geometry.x.to_numpy(), valid.geometry.y.to_numpy()
    )
    station_coordinates = np.column_stack((station_x, station_y))
    station_values = valid[parameter].to_numpy(dtype=float)
    xmin, ymin, xmax, ymax = germany.total_bounds
    x_values = np.linspace(xmin, xmax, resolution_x)
    y_values = np.linspace(ymin, ymax, resolution_y)
    grid_x, grid_y = np.meshgrid(x_values, y_values)
    projected_x, projected_y = transformer.transform(grid_x, grid_y)
    grid_coordinates = np.column_stack((projected_x.ravel(), projected_y.ravel()))
    tree = cKDTree(station_coordinates)
    k = min(neighbors, len(valid))
    distances, indices = tree.query(grid_coordinates, k=k)
    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    weights = 1.0 / np.maximum(distances, 0.001) ** power
    exact = distances[:, 0] < 0.001
    interpolated = np.sum(weights * station_values[indices], axis=1) / np.sum(weights, axis=1)
    interpolated[exact] = station_values[indices[exact, 0]]
    interpolated = interpolated.reshape(grid_x.shape)
    geometry = unary_union(germany.geometry)
    inside = vectorized.contains(geometry, grid_x, grid_y)
    interpolated = np.ma.masked_where(~inside, interpolated)
    return grid_x, grid_y, interpolated


def calculate_label_positions(ax, gdf, min_distance=24, iterations=7):
    if gdf.empty:
        return {}
    xy = ax.transData.transform([(point.x, point.y) for point in gdf.geometry])
    positions = xy.copy()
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
    inverse = ax.transData.inverted()
    return {
        index: inverse.transform(position)
        for index, position in zip(gdf.index, positions)
    }


def calculate_statistics(gdf, parameter):
    rows = []
    for state in sorted(gdf["bundesland"].dropna().unique()):
        values = gdf.loc[gdf["bundesland"] == state, parameter].dropna()
        rows.append({
            "bundesland": state,
            "max": values.max() if not values.empty else np.nan,
            "mean": values.mean() if not values.empty else np.nan,
            "min": values.min() if not values.empty else np.nan
        })
    values = gdf[parameter].dropna()
    germany = {
        "max": values.max() if not values.empty else np.nan,
        "mean": values.mean() if not values.empty else np.nan,
        "min": values.min() if not values.empty else np.nan
    }
    return pd.DataFrame(rows), germany


def draw_summary(ax, state_df, germany_stats, created_at, run_date):
    ax.axis("off")
    accent = "#a50026"
    ax.text(0, 0.995, "DMI HARMONIE DINI-Prognose", transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", color="#555555")
    ax.text(0, 0.963, "Lauf", transform=ax.transAxes, fontsize=10.5,
            va="top", color="#777777")
    ax.text(1, 0.963, f"{run_date} UTC", transform=ax.transAxes,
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


def draw_legend(ax, parameter, number_of_days=None):
    cmap = get_cmap(parameter)
    norm = get_norm(parameter, number_of_days)
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    titles = {
        "TX": "Höchsttemperatur in °C", "TN": "Tiefsttemperatur in °C",
        "TGK": "Temperaturspanne in K", "TTT": "Tagesmitteltemperatur in °C",
        "SunD1": "Sonnenscheindauer in Stunden",
        "RR1c": "Niederschlagsmenge in mm",
        "FX1": "Windböe in km/h"
    }
    title = titles[parameter]
    if parameter == "SunD1" and number_of_days is not None:
        title = f"Sonnenscheindauer in Stunden ({number_of_days} Tage)"
    ax.text(0.5, 0.91, title, transform=ax.transAxes,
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
        if number_of_days is None:
            ticks = list(range(0, 17, 2))
        else:
            ticks = list(range(0, 16 * number_of_days + 1, 2 * number_of_days))
    elif parameter == "RR1c":
        step = 5 if norm.vmax <= 50 else 10
        ticks = list(range(0, int(norm.vmax) + 1, step))
    else:
        ticks = list(range(0, 141, 10))
    for value in ticks:
        x = 0.08 + (value - norm.vmin) / (norm.vmax - norm.vmin) * 0.84
        if 0.08 <= x <= 0.92:
            ax.plot([x, x], [0.44, 0.48], transform=ax.transAxes,
                    color="#555555", linewidth=0.6)
            ax.text(x, 0.34, str(value), transform=ax.transAxes,
                    ha="center", va="center", fontsize=9.5, color="#333333")


def plot_map(germany, gdf, parameter, forecast_date, run_date,
             created_at, output_file, number_of_days=None):
    log(f"Erstelle {os.path.basename(output_file)} ...")
    value_column = "value"
    gdf = gdf.to_crs(germany.crs).copy()
    gdf[parameter] = pd.to_numeric(gdf[value_column], errors="coerce")
    state_df, germany_stats = calculate_statistics(gdf, parameter)
    cmap = get_cmap(parameter)
    norm = get_norm(parameter, number_of_days)
    fig = plt.figure(figsize=(15, 14), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[12, 1.25],
                          width_ratios=[4.7, 2.25], hspace=0.06, wspace=0.005)
    ax = fig.add_subplot(gs[0, 0])
    summary_ax = fig.add_subplot(gs[0, 1])
    legend_ax = fig.add_subplot(gs[1, :])
    germany.plot(ax=ax, color="#e2e2e2", edgecolor="#555555",
                 linewidth=0.55, zorder=1)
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
        ax.pcolormesh(grid_x, grid_y, values, cmap=cmap, norm=norm,
                      shading="auto", alpha=0.96, zorder=2)
        germany.boundary.plot(ax=ax, color="#555555", linewidth=0.55, zorder=4)
    valid = gdf[gdf[parameter].notna()].copy()
    label_positions = calculate_label_positions(ax, valid)
    for index, row in valid.iterrows():
        if index in label_positions:
            text_x, text_y = label_positions[index]
        else:
            text_x, text_y = row.geometry.x, row.geometry.y
        rgba = cmap(norm(row[parameter]))
        luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        if parameter == "SunD1":
            text_color = "#000000" if luminance > 0.48 else "#ffffff"
        else:
            text_color = "#000000"
        ax.text(text_x, text_y, format_value(row[parameter]), fontsize=10,
                fontfamily="DejaVu Sans", fontweight="bold", ha="center",
                va="center", color=text_color, zorder=10)
    title = MAP_PARAMETERS[parameter][0]
    if number_of_days is None:
        map_title = f"{title}\n{pd.Timestamp(forecast_date).strftime('%d.%m.%Y')}"
    else:
        map_title = (
            f"{title}\n bis {pd.Timestamp(forecast_date).strftime('%d.%m.%Y')} "
            f"(Summe über {number_of_days} Tage)"
        )
    ax.set_title(map_title, fontsize=18, fontweight="bold", pad=4)
    draw_summary(summary_ax, state_df, germany_stats, created_at, run_date)
    draw_legend(legend_ax, parameter, number_of_days)
    fig.subplots_adjust(left=0.02, right=0.97, top=0.96, bottom=0.025)
    fig.savefig(output_file, dpi=65, facecolor="white", edgecolor="none", format="png")
    plt.close(fig)
    log(f"Fertig: {output_file}")


def add_cumulative_values(previous, current):
    current = current.copy()
    current["value"] = pd.to_numeric(current["value"], errors="coerce")

    if previous is None:
        return current

    result = previous.copy()
    previous_values = pd.Series(
        pd.to_numeric(previous["value"], errors="coerce").to_numpy(),
        index=previous["station_id"].astype(str)
    )
    current_values = pd.Series(
        pd.to_numeric(current["value"], errors="coerce").to_numpy(),
        index=current["station_id"].astype(str)
    )

    # Fehlende Tageswerte werden ignoriert. Wenn für eine Station an allen
    # Tagen Werte fehlen, bleibt die kumulierte Summe NaN.
    cumulative_values = previous_values.add(current_values, fill_value=0.0)
    result["value"] = result["station_id"].astype(str).map(cumulative_values)
    return result


def main():
    run_timestamp = datetime.now(timezone.utc).isoformat()
    print("Lade Stationsdaten ...")
    stations = load_station_data()
    print(f"{len(stations)} Stationen geladen.")

    grid_point = stations.iloc[0]
    run_datetime, run_string = find_latest_available_run(grid_point)
    run_date = run_datetime.date()
    forecasts = load_forecasts(stations, run_string)

    forecast_dates = get_complete_forecast_dates(forecasts)

    all_results = []
    for day_offset, date_string in enumerate(forecast_dates):
        forecast_date = datetime.strptime(date_string, "%Y-%m-%d").date()
        print(f"Berechne Vorhersage für {date_string} ({day_offset + 1}/{len(forecast_dates)}) ...")
        station_results = calculate_station_values(
            stations, forecasts, forecast_date, day_offset
        )
        region_results = calculate_region_averages(station_results)
        all_results.extend(station_results)
        all_results.extend(region_results)

    result_df = pd.DataFrame(all_results)
    result_df.insert(0, "run_date", run_date.isoformat())
    result_df.insert(1, "run_timestamp", run_timestamp)
    result_df.insert(2, "issue_time", run_datetime.strftime("%H:%M UTC"))
    output_file, record_count = save_archive(result_df, run_date)
    print("\nVorhersage erfolgreich gespeichert:")
    print(output_file)
    print(f"Datensätze: {record_count}")

    print("\nLade Deutschland-Geometrie ...")
    germany = load_germany()
    if not forecast_dates:
        raise RuntimeError("Keine Prognosetage für die Karten gefunden.")
    os.makedirs(MAP_OUTPUT_DIR, exist_ok=True)
    station_rows = result_df[result_df["record_type"] == "station"].copy()
    created_at = datetime.now()
    print(f"\nPrognoselauf: {run_string} UTC")
    print(f"Prognosetage: {len(forecast_dates)}")
    print(f"Kartenausgabe: {MAP_OUTPUT_DIR}")

    daily_data = {}
    cumulative_precipitation = None
    cumulative_sunshine = None
    for day_number, forecast_date in enumerate(forecast_dates, start=1):
        print(f"\nPROGNOSETAG {day_number}: {forecast_date}", flush=True)
        daily_data[forecast_date] = {}
        for parameter in MAP_PARAMETERS:
            gdf = create_geodata(station_rows, forecast_date, parameter)
            daily_data[forecast_date][parameter] = gdf
            output_map = os.path.join(
                MAP_OUTPUT_DIR, f"{MAP_NAMES[parameter]}_tag{day_number}.png"
            )
            plot_map(germany, gdf, parameter, forecast_date,
                     run_string, created_at, output_map)

        sunshine = daily_data[forecast_date]["SunD1"]
        if sunshine["value"].notna().any():
            cumulative_sunshine = add_cumulative_values(
                cumulative_sunshine, sunshine
            )
            cumulative_sunshine_map = os.path.join(
                MAP_OUTPUT_DIR, f"sonne_bis_tag{day_number}.png"
            )
            plot_map(germany, cumulative_sunshine, "SunD1", forecast_date,
                     run_string, created_at, cumulative_sunshine_map,
                     number_of_days=day_number)

        precipitation = daily_data[forecast_date]["RR1c"]
        cumulative_precipitation = add_cumulative_values(
            cumulative_precipitation, precipitation
        )
        cumulative_map = os.path.join(
            MAP_OUTPUT_DIR, f"niederschlag_bis_tag{day_number}.png"
        )
        plot_map(germany, cumulative_precipitation, "RR1c", forecast_date,
                 run_string, created_at, cumulative_map,
                 number_of_days=day_number)

    print("\n" + "=" * 70)
    print("DMI HARMONIE DINI-PROGNOSE UND KARTEN ERFOLGREICH ERSTELLT")
    print(f"Modelllauf: {run_string} UTC")
    print(f"Archiv: {output_file}")
    print(f"Karten: {MAP_OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()