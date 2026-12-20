import os
import time
import math
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from eccodes import (
    codes_new_from_message,
    codes_get,
    codes_get_array,
    codes_release
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".."))
STATION_FILE = os.path.join(REPO_ROOT, "data", "reference", "germany", "stations.csv")
GRID_FILE = os.path.join(REPO_ROOT, "data", "reference", "station_grids", "icon-eu.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "icon_eu_archive")
MAP_OUTPUT_DIR = os.path.join(BASE_DIR, "icon_eu_maps")
SHAPEFILE = os.path.join(REPO_ROOT, "data", "reference", "germany", "gadm41_DEU_1.json")
DWD_BASE_URL = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu"
MODEL_NAME = "DWD ICON-EU"
RUN_INTERVAL_HOURS = 3
EXPECTED_GRID_POINTS = 768608
EXPECTED_GRID_NUMBER = 62
EXPECTED_GRID_TYPE = "unstructured_grid"
TIMEOUT = (30, 180)
MAX_RETRIES = 3
MAX_WORKERS = 6
EARTH_RADIUS_KM = 6371.229

SUNSHINE_THRESHOLD_LOW = 60.0
SUNSHINE_THRESHOLD_HIGH = 180.0

PARAMETERS = {
    "TTT": ("Temperaturmittel", "°C"),
    "TX": ("Tageshöchsttemperatur", "°C"),
    "TN": ("Tagestiefsttemperatur", "°C"),
    "TGK": ("Temperaturspanne", "K"),
    "SunD1": ("Sonnenscheindauer (geschätzt)", "h"),
    "RR1c": ("Niederschlag", "mm"),
    "FX1": ("Maximale Windböe", "m/s")
}

HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "DWD-ICON-Germany-Forecast/1.0"})


def log(message):
    print(message, flush=True)


def normalize_uuid(value):
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex().lower()
    if isinstance(value, (list, tuple, np.ndarray)):
        try:
            return bytes(value).hex().lower()
        except (TypeError, ValueError):
            pass
    if isinstance(value, int):
        return f"{value:032x}"[-32:]
    text = str(value).strip().lower()
    if text in {"", "unbekannt", "unknown", "none", "nan"}:
        return None
    text = text.removeprefix("0x").replace("-", "").replace(" ", "")
    return text or None


def safe_codes_get(gid, key, default=None):
    try:
        return codes_get(gid, key)
    except Exception:
        return default


def load_station_data():
    if not os.path.exists(STATION_FILE):
        raise FileNotFoundError(STATION_FILE)
    if not os.path.exists(GRID_FILE):
        raise FileNotFoundError(GRID_FILE)

    stations = pd.read_csv(
        STATION_FILE,
        dtype={"station_id": str, "mosmix_code": str},
        encoding="utf-8-sig"
    )
    grid = pd.read_csv(
        GRID_FILE,
        sep=";",
        dtype={"station_id": str},
        encoding="utf-8-sig"
    )
    stations.columns = stations.columns.str.strip()
    grid.columns = grid.columns.str.strip()

    required_station_columns = {
        "mosmix_code", "mosmix_name", "station_id", "name",
        "bundesland", "latitude", "longitude", "stationshoehe"
    }
    required_grid_columns = {"station_id", "grid_index"}
    missing_station = required_station_columns - set(stations.columns)
    missing_grid = required_grid_columns - set(grid.columns)
    if missing_station:
        raise ValueError(
            f"Fehlende Spalten in der zentralen Stationsliste: {sorted(missing_station)}"
        )
    if missing_grid:
        raise ValueError(
            f"Fehlende Spalten in icon-eu.csv: {sorted(missing_grid)}"
        )

    stations["mosmix_code"] = stations["mosmix_code"].astype(str).str.strip()
    grid["station_id"] = grid["station_id"].astype(str).str.strip().str.zfill(5)
    if stations["mosmix_code"].duplicated().any():
        raise ValueError("Doppelte mosmix_code in der zentralen Stationsliste.")
    if grid["station_id"].duplicated().any():
        raise ValueError("Doppelte station_id in icon-eu.csv.")

    stations["latitude"] = pd.to_numeric(stations["latitude"], errors="raise")
    stations["longitude"] = pd.to_numeric(stations["longitude"], errors="raise")
    stations["stationshoehe"] = pd.to_numeric(
        stations["stationshoehe"], errors="coerce"
    )
    grid["grid_index"] = pd.to_numeric(grid["grid_index"], errors="raise")

    if stations.empty:
        raise ValueError("Keine Stationsdaten gefunden.")
    if not np.isfinite(
        stations[["latitude", "longitude"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Ungültige Stationskoordinaten.")
    if grid["grid_index"].isna().any():
        raise ValueError("Fehlende grid_index-Werte in icon-eu.csv.")
    if not np.equal(
        grid["grid_index"].to_numpy(dtype=float),
        np.floor(grid["grid_index"].to_numpy(dtype=float))
    ).all():
        raise ValueError("Nicht ganzzahlige grid_index-Werte in icon-eu.csv.")

    metadata_columns = [
        column for column in (
            "grid_latitude", "grid_longitude", "distance_km",
            "grid_type", "grid_number", "grid_uuid", "grid_run"
        )
        if column in grid.columns
    ]
    stations["station_id"] = stations["station_id"].astype(str).str.strip().str.zfill(5)
    grid_subset = grid[["station_id", "grid_index"] + metadata_columns].copy()
    merged = stations.merge(
        grid_subset,
        on="station_id",
        how="left",
        validate="one_to_one",
        indicator=True
    )
    missing = merged[merged["_merge"] != "both"]
    if not missing.empty:
        raise ValueError(
            "Keine Gitterzuordnung für folgende Stationen: "
            + ", ".join(missing["station_id"].astype(str))
        )
    merged = merged.drop(columns="_merge")

    grid_indices = merged["grid_index"].to_numpy(dtype=np.int64)
    if np.any(grid_indices < 0) or np.any(grid_indices >= EXPECTED_GRID_POINTS):
        raise ValueError("grid_index außerhalb des ICON-EU-Gitters.")

    if "grid_type" in merged.columns:
        grid_types = {
            value.strip().upper()
            for value in merged["grid_type"].dropna().astype(str)
            if value.strip()
        }
        expected_grid_type = "ICON-EU-R03B08-N02-0062"
        if grid_types and grid_types != {expected_grid_type}:
            raise ValueError(
                f"Unerwarteter Gittertyp in icon-eu.csv: "
                f"{sorted(grid_types)}"
            )

    if "grid_number" in merged.columns:
        grid_numbers = pd.to_numeric(
            merged["grid_number"], errors="coerce"
        ).dropna().unique()
        if len(grid_numbers) and any(
            int(value) != EXPECTED_GRID_NUMBER for value in grid_numbers
        ):
            raise ValueError(
                f"Unerwartete Gitterkennung in icon-eu.csv: {grid_numbers.tolist()}"
            )

    grid_uuids = []
    if "grid_uuid" in merged.columns:
        grid_uuids = sorted({
            normalize_uuid(value)
            for value in merged["grid_uuid"].dropna().unique()
            if normalize_uuid(value)
        })
        if len(grid_uuids) > 1:
            raise ValueError(
                "icon-eu.csv enthält mehrere Gitter-UUIDs: "
                + ", ".join(grid_uuids)
            )

    grid_info = {
        "point_count": EXPECTED_GRID_POINTS,
        "grid_number": EXPECTED_GRID_NUMBER,
        "grid_type": EXPECTED_GRID_TYPE,
        "uuid": grid_uuids[0] if grid_uuids else None
    }

    if "distance_km" in merged.columns:
        distances = pd.to_numeric(merged["distance_km"], errors="coerce")
        if distances.notna().any():
            log(
                f"Stationszuordnung aus CSV übernommen. Mittlere Distanz: "
                f"{distances.mean():.2f} km, maximal: {distances.max():.2f} km."
            )

    log(
        f"ICON-EU-Gitter: R03B08-N02, {EXPECTED_GRID_POINTS:,} Punkte; "
        f"UUID: {grid_info['uuid'] or 'nicht in CSV hinterlegt'}."
        .replace(",", ".")
    )
    return merged.reset_index(drop=True), grid_indices, grid_info


def get_run_max_hours(run_datetime):
    return 120 if run_datetime.hour in (0, 6, 12, 18) else 51


def get_run_path(run_datetime):
    return run_datetime.strftime("%Y-%m-%dT%H") + "%3A00"


def get_grib_url(parameter, step, run_datetime):
    return (
        f"{DWD_BASE_URL}/p/{parameter}/r/{get_run_path(run_datetime)}/s/"
        f"PT{step:03d}H00M.grib2"
    )


def url_available(url):
    try:
        response = HTTP.head(url, timeout=30, allow_redirects=True)
        if response.status_code == 405:
            response = HTTP.get(url, timeout=30, stream=True)
            response.close()
        return response.status_code == 200
    except requests.RequestException:
        return False


def find_latest_available_run():
    now = datetime.now(timezone.utc).replace(
        minute=0, second=0, microsecond=0
    )
    latest_cycle = now.replace(
        hour=(now.hour // RUN_INTERVAL_HOURS) * RUN_INTERVAL_HOURS
    )

    for offset in range(0, 10 * 24 // RUN_INTERVAL_HOURS + 1):
        candidate = latest_cycle - timedelta(hours=offset * RUN_INTERVAL_HOURS)
        max_hours = get_run_max_hours(candidate)
        maxmin_step = (max_hours // 6) * 6
        required_files = [
            get_grib_url("T_2M", 1, candidate),
            get_grib_url("T_2M", max_hours, candidate),
            get_grib_url("TMAX_2M", maxmin_step, candidate),
            get_grib_url("TMIN_2M", maxmin_step, candidate),
            get_grib_url("TOT_PREC", max_hours, candidate),
            get_grib_url("VMAX_10M", max_hours, candidate),
            get_grib_url("ASWDIR_S", max_hours, candidate)
        ]

        if all(url_available(url) for url in required_files):
            log(
                f"Verwende letzten vollständig verfügbaren DWD-ICON-Lauf: "
                f"{candidate.strftime('%Y-%m-%dT%H:%M')} UTC "
                f"(Vorhersage bis +{max_hours} h)."
            )
            return candidate, max_hours

        log(
            f"DWD-ICON-Lauf {candidate.strftime('%Y-%m-%dT%H:%M')} "
            "noch nicht vollständig verfügbar."
        )

    raise RuntimeError(
        "Kein vollständig verfügbarer DWD-ICON-Lauf innerhalb der letzten "
        "10 Tage gefunden."
    )


def download_grib(url, optional=True):
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = HTTP.get(url, timeout=TIMEOUT)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            if not response.content.startswith(b"GRIB"):
                raise ValueError(f"Antwort enthält keine GRIB-Datei: {url}")
            return response.content
        except (requests.RequestException, ValueError) as error:
            last_error = error
            if attempt < MAX_RETRIES:
                time.sleep(attempt * 2)

    if optional:
        log(f"Warnung: GRIB-Datei wird ignoriert: {url} ({last_error})")
        return None
    raise RuntimeError(
        f"Download nach {MAX_RETRIES} Versuchen fehlgeschlagen: {url}\n{last_error}"
    )


def validate_field_metadata(parameter, step, start_step, end_step, step_type):
    step_type = str(step_type).lower()
    if end_step != step or start_step > end_step:
        return False

    if parameter == "T_2M":
        return step_type == "instant" and start_step == end_step
    if parameter == "TMAX_2M":
        return (
            step_type == "max"
            and step % 6 == 0
            and start_step == step - 6
            and end_step == step
        )
    if parameter == "TMIN_2M":
        return (
            step_type == "min"
            and step % 6 == 0
            and start_step == step - 6
            and end_step == step
        )
    if parameter == "TOT_PREC":
        return step_type == "accum" and start_step == 0
    if parameter == "VMAX_10M":
        return (
            step_type == "max"
            and start_step == step - 1
            and end_step == step
        )
    if parameter == "ASWDIR_S":
        return step_type == "avg" and start_step == 0 and end_step == step
    return False


def read_grib_field(parameter, step, run_datetime, grid_indices, grid_info):
    url = get_grib_url(parameter, step, run_datetime)
    content = download_grib(url, optional=True)
    if content is None:
        return None

    gid = codes_new_from_message(content)
    try:
        number_of_points = int(codes_get(gid, "numberOfDataPoints"))
        if number_of_points != grid_info["point_count"]:
            raise ValueError(
                f"Gittergröße {number_of_points} statt {grid_info['point_count']} "
                f"bei {parameter}, PT{step:03d}."
            )

        grid_type = str(safe_codes_get(gid, "gridType", ""))
        if grid_type and grid_type != grid_info["grid_type"]:
            raise ValueError(
                f"Falscher Gittertyp bei {parameter}, PT{step:03d}: {grid_type}."
            )

        grid_number = safe_codes_get(gid, "numberOfGridUsed")
        if (
            grid_number is not None
            and int(grid_number) != grid_info["grid_number"]
        ):
            raise ValueError(
                f"Falsche Gitterkennung bei {parameter}, PT{step:03d}: {grid_number}."
            )

        field_uuid = normalize_uuid(safe_codes_get(gid, "uuidOfHGrid"))
        if (
            grid_info["uuid"]
            and field_uuid
            and field_uuid != grid_info["uuid"]
        ):
            raise ValueError(
                f"Gitter-UUID stimmt bei {parameter}, PT{step:03d} nicht "
                "mit icon_station_grid.csv überein."
            )

        values = np.asarray(
            codes_get_array(gid, "values"), dtype=np.float64
        )
        if len(values) != grid_info["point_count"]:
            raise ValueError(
                f"Falsche Anzahl dekodierter Werte bei {parameter}, "
                f"PT{step:03d}: {len(values)}"
            )

        missing_value = float(
            safe_codes_get(gid, "missingValue", np.nan)
        )
        start_step = int(codes_get(gid, "startStep"))
        end_step = int(codes_get(gid, "endStep"))
        step_type = str(codes_get(gid, "stepType")).lower()
        units = str(safe_codes_get(gid, "units", ""))

        if not validate_field_metadata(
            parameter, step, start_step, end_step, step_type
        ):
            log(
                f"Warnung: Unerwartete Zeitmetadaten bei {parameter}, "
                f"PT{step:03d} (stepType={step_type}, start={start_step}, "
                f"end={end_step}); Feld wird ignoriert."
            )
            return None

        selected = values[grid_indices].copy()
        invalid = ~np.isfinite(selected)
        if np.isfinite(missing_value):
            invalid |= np.isclose(selected, missing_value)
        selected[invalid] = np.nan

        return {
            "values": selected,
            "start": start_step,
            "end": end_step,
            "step_type": step_type,
            "units": units
        }
    finally:
        codes_release(gid)


def get_complete_day_windows(run_datetime, max_hours):
    run_end = run_datetime + timedelta(hours=max_hours)
    day_start = run_datetime.replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    if day_start < run_datetime:
        day_start += timedelta(days=1)

    windows = []
    while day_start + timedelta(days=1) <= run_end:
        day_end = day_start + timedelta(days=1)
        start_step = int((day_start - run_datetime).total_seconds() // 3600)
        end_step = int((day_end - run_datetime).total_seconds() // 3600)
        windows.append({
            "date": day_start.date(),
            "start_step": start_step,
            "end_step": end_step
        })
        day_start = day_end
    return windows


def get_forecast_steps(max_hours):
    hourly_end = min(78, max_hours)
    steps = list(range(1, hourly_end + 1))
    if max_hours > 78:
        steps.extend(range(81, max_hours + 1, 3))
    return steps


def load_forecast_fields(
    run_datetime,
    max_hours,
    grid_indices,
    grid_info,
    day_windows
):
    forecast_steps = get_forecast_steps(max_hours)
    maxmin_steps = list(range(6, max_hours + 1, 6))
    radiation_steps = list(range(1, max_hours + 1))
    precipitation_steps = sorted({
        step
        for window in day_windows
        for step in (window["start_step"], window["end_step"])
        if step > 0
    })

    requests_to_load = [("T_2M", 0)]
    requests_to_load.extend(("T_2M", step) for step in forecast_steps)
    requests_to_load.extend(("TMAX_2M", step) for step in maxmin_steps)
    requests_to_load.extend(("TMIN_2M", step) for step in maxmin_steps)
    requests_to_load.extend(("TOT_PREC", step) for step in precipitation_steps)
    requests_to_load.extend(("VMAX_10M", step) for step in range(1, max_hours + 1))
    requests_to_load.extend(("ASWDIR_S", step) for step in radiation_steps)

    requests_to_load = list(dict.fromkeys(requests_to_load))
    log(
        f"Lade DWD ICON Global für {len(requests_to_load)} GRIB-Dateien "
        f"(bis +{max_hours} h, {len(forecast_steps)} reguläre Prognoseschritte)."
    )

    fields = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                read_grib_field,
                parameter,
                step,
                run_datetime,
                grid_indices,
                grid_info
            ): (parameter, step)
            for parameter, step in requests_to_load
        }
        completed = 0
        for future in as_completed(futures):
            parameter, step = futures[future]
            try:
                field = future.result()
            except Exception as error:
                log(
                    f"Warnung: {parameter}, PT{step:03d} konnte nicht "
                    f"verarbeitet werden und wird ignoriert: {error}"
                )
                field = None
            if field is not None:
                fields[(parameter, step)] = field
            completed += 1
            if completed % 20 == 0 or completed == len(requests_to_load):
                log(
                    f"[{completed}/{len(requests_to_load)}] "
                    "GRIB-Dateien verarbeitet."
                )

    return fields, forecast_steps, radiation_steps


def solar_parameters(timestamp):
    day_of_year = timestamp.timetuple().tm_yday
    hour = (
        timestamp.hour
        + timestamp.minute / 60.0
        + timestamp.second / 3600.0
    )
    days_in_year = (
        366 if timestamp.year % 4 == 0
        and (timestamp.year % 100 != 0 or timestamp.year % 400 == 0)
        else 365
    )
    gamma = (
        2.0 * np.pi / days_in_year
        * (day_of_year - 1 + (hour - 12.0) / 24.0)
    )
    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    declination = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.001480 * np.sin(3.0 * gamma)
    )
    return np.degrees(declination), equation_of_time / 60.0


def calculate_sunshine_interval(
    direct_radiation,
    interval_end,
    interval_seconds,
    latitude,
    longitude
):
    result = np.full(len(direct_radiation), np.nan, dtype=float)
    valid_radiation = np.isfinite(direct_radiation)
    result[valid_radiation & (direct_radiation <= 0)] = 0.0
    active = valid_radiation & (direct_radiation > 0)
    if not np.any(active) or interval_seconds <= 0:
        return result

    latitude_rad = np.radians(latitude[active])
    longitude_rad = np.radians(longitude[active])
    radiation = direct_radiation[active]
    declination, equation_of_time = solar_parameters(interval_end)
    solar_colatitude = np.radians(90.0 - declination)
    location_colatitude = np.radians(90.0) - latitude_rad

    utc_hour_end = (
        interval_end.hour
        + interval_end.minute / 60.0
        + interval_end.second / 3600.0
    )
    utc_hour_start = utc_hour_end - interval_seconds / 3600.0
    solar_longitude_end = np.radians(
        -15.0 * (utc_hour_end - 12.0 + equation_of_time)
    )
    solar_longitude_start = np.radians(
        -15.0 * (utc_hour_start - 12.0 + equation_of_time)
    )

    location_longitude = longitude_rad.copy()
    location_longitude = np.where(
        location_longitude < solar_longitude_end - np.pi,
        location_longitude + 2.0 * np.pi,
        location_longitude
    )
    location_longitude = np.where(
        location_longitude > solar_longitude_start + np.pi,
        location_longitude - 2.0 * np.pi,
        location_longitude
    )

    alpha = np.radians(0.83333 - 5.0)
    denominator = np.sin(location_colatitude) * np.sin(solar_colatitude)
    argument = np.full(len(radiation), np.inf, dtype=float)
    np.divide(
        -(
            np.sin(alpha)
            + np.cos(location_colatitude) * np.cos(solar_colatitude)
        ),
        denominator,
        out=argument,
        where=np.abs(denominator) > 1e-12
    )
    crossing_angle = np.where(
        (argument > 1.0) | (argument < -1.0),
        np.pi,
        np.arccos(np.clip(argument, -1.0, 1.0))
    )

    sunrise = location_longitude + crossing_angle
    sunset = location_longitude - crossing_angle
    p1 = solar_longitude_end
    p10 = solar_longitude_start
    p1_l = np.minimum(sunrise, p10)
    p10_l = np.maximum(sunset, p1)
    longitude_span = p10 - p1
    bounded_span = p1_l - p10_l

    dt_bound = np.zeros(len(radiation), dtype=float)
    np.divide(
        interval_seconds * np.abs(bounded_span),
        longitude_span,
        out=dt_bound,
        where=np.abs(longitude_span) > 1e-12
    )
    dt_bound = np.clip(dt_bound, 0.0, float(interval_seconds))

    integral_left = (
        np.sin(location_colatitude)
        * np.sin(solar_colatitude)
        * np.sin(p1_l - location_longitude)
        + p1_l
        * np.cos(location_colatitude)
        * np.cos(solar_colatitude)
    )
    integral_right = (
        np.sin(location_colatitude)
        * np.sin(solar_colatitude)
        * np.sin(p10_l - location_longitude)
        + p10_l
        * np.cos(location_colatitude)
        * np.cos(solar_colatitude)
    )

    mean_cos_zenith = np.zeros(len(radiation), dtype=float)
    np.divide(
        integral_left - integral_right,
        bounded_span,
        out=mean_cos_zenith,
        where=np.abs(bounded_span) > 1e-12
    )

    direct_normal_irradiance = np.full(len(radiation), np.nan)
    normal_valid = mean_cos_zenith > 0.0001
    direct_normal_irradiance[normal_valid] = (
        radiation[normal_valid] / mean_cos_zenith[normal_valid]
    )
    direct_normal_irradiance[~normal_valid] = radiation[~normal_valid]

    sunshine_seconds = np.clip(
        (direct_normal_irradiance - SUNSHINE_THRESHOLD_LOW)
        / (SUNSHINE_THRESHOLD_HIGH - SUNSHINE_THRESHOLD_LOW),
        0.0,
        1.0
    ) * dt_bound
    result[active] = sunshine_seconds
    return result


def add_sunshine_segment(
    sunshine_totals,
    sunshine_coverage,
    segment_start,
    segment_end,
    interval_radiation,
    station_indices,
    latitude,
    longitude
):
    current_start = segment_start
    while current_start < segment_end:
        next_midnight = datetime.combine(
            current_start.date() + timedelta(days=1),
            datetime.min.time(),
            tzinfo=timezone.utc
        )
        current_end = min(segment_end, next_midnight)
        date_string = current_start.date().isoformat()
        interval_seconds = (current_end - current_start).total_seconds()

        if date_string in sunshine_totals and interval_seconds > 0:
            values = calculate_sunshine_interval(
                interval_radiation,
                current_end,
                interval_seconds,
                latitude[station_indices],
                longitude[station_indices]
            )
            valid = np.isfinite(values)
            if np.any(valid):
                valid_indices = station_indices[valid]
                sunshine_totals[date_string][valid_indices] += values[valid]
                sunshine_coverage[date_string][valid_indices] += interval_seconds

        current_start = current_end


def calculate_daily_sunshine(
    run_datetime,
    stations,
    fields,
    forecast_steps,
    day_windows
):
    latitude = stations["latitude"].to_numpy(dtype=float)
    longitude = stations["longitude"].to_numpy(dtype=float)
    station_count = len(stations)
    date_strings = [window["date"].isoformat() for window in day_windows]
    sunshine_totals = {
        date_string: np.zeros(station_count, dtype=float)
        for date_string in date_strings
    }
    sunshine_coverage = {
        date_string: np.zeros(station_count, dtype=float)
        for date_string in date_strings
    }

    previous_values = np.zeros(station_count, dtype=float)
    previous_steps = np.zeros(station_count, dtype=np.int32)
    loaded_steps = [
        step for step in forecast_steps
        if fields.get(("ASWDIR_S", step)) is not None
    ]

    log(
        f"Berechne Sonnenscheindauer aus {len(loaded_steps)} "
        "DWD-ASWDIR_S-Feldern."
    )

    for step in loaded_steps:
        field = fields[("ASWDIR_S", step)]
        current_values = field["values"]
        start_step = int(field["start"])
        end_step = int(field["end"])
        valid_current = np.isfinite(current_values)

        if start_step == 0:
            previous_steps_for_valid = np.unique(previous_steps[valid_current])
            for previous_step in previous_steps_for_valid:
                selected_indices = np.flatnonzero(
                    valid_current & (previous_steps == previous_step)
                )
                interval_hours = end_step - int(previous_step)
                if interval_hours <= 0:
                    continue
                if interval_hours > 6:
                    log(
                        f"Warnung: ASWDIR_S-Zeitlücke von {interval_hours} h "
                        f"bis PT{end_step:03d}; Intervall wird ausgelassen."
                    )
                    continue

                cumulative_current = current_values[selected_indices]
                cumulative_previous = previous_values[selected_indices]
                interval_radiation = (
                    end_step * cumulative_current
                    - int(previous_step) * cumulative_previous
                ) / interval_hours
                interval_radiation = np.maximum(interval_radiation, 0.0)

                interval_start = run_datetime + timedelta(hours=int(previous_step))
                interval_end = run_datetime + timedelta(hours=end_step)
                add_sunshine_segment(
                    sunshine_totals,
                    sunshine_coverage,
                    interval_start,
                    interval_end,
                    interval_radiation,
                    selected_indices,
                    latitude,
                    longitude
                )

            previous_values[valid_current] = current_values[valid_current]
            previous_steps[valid_current] = end_step

        else:
            interval_hours = end_step - start_step
            if interval_hours <= 0 or interval_hours > 6:
                log(
                    f"Warnung: Ungültiges ASWDIR_S-Intervall "
                    f"{start_step}-{end_step} h; Feld wird ausgelassen."
                )
                continue
            valid_indices = np.flatnonzero(valid_current)
            if valid_indices.size == 0:
                continue
            interval_start = run_datetime + timedelta(hours=start_step)
            interval_end = run_datetime + timedelta(hours=end_step)
            add_sunshine_segment(
                sunshine_totals,
                sunshine_coverage,
                interval_start,
                interval_end,
                current_values[valid_indices],
                valid_indices,
                latitude,
                longitude
            )

    result = {}
    for date_string in date_strings:
        coverage = sunshine_coverage[date_string]
        values = sunshine_totals[date_string] / 3600.0
        values[coverage < 86400.0 - 1.0] = np.nan
        result[date_string] = np.round(values, 1)
    return result


def safe_nan_stat(values, operation, axis=0):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)

    if operation == "mean":
        total = np.where(finite, values, 0.0).sum(axis=axis)
        result = np.full(np.shape(total), np.nan, dtype=float)
        np.divide(total, count, out=result, where=count > 0)
        return result
    if operation == "max":
        result = np.max(np.where(finite, values, -np.inf), axis=axis)
        return np.where(count > 0, result, np.nan)
    if operation == "min":
        result = np.min(np.where(finite, values, np.inf), axis=axis)
        return np.where(count > 0, result, np.nan)
    raise ValueError(f"Unbekannte Statistik: {operation}")


def get_daily_temperature_values(fields, start_step, end_step, forecast_steps, station_count):
    steps = sorted({
        step for parameter, step in fields
        if parameter == "T_2M" and start_step <= step <= end_step
    })

    if not steps:
        empty = np.full(station_count, np.nan, dtype=float)
        return empty.copy(), empty.copy(), empty.copy()

    matrix = np.vstack([
        fields[("T_2M", step)]["values"] for step in steps
    ]) - 273.15

    sample_max = safe_nan_stat(matrix, "max", axis=0)
    sample_min = safe_nan_stat(matrix, "min", axis=0)

    if len(steps) >= 2:
        deltas = np.diff(np.asarray(steps, dtype=float))
        left = matrix[:-1]
        right = matrix[1:]
        valid = np.isfinite(left) & np.isfinite(right)
        valid &= (deltas[:, None] > 0) & (deltas[:, None] <= 6.0)
        weighted_sum = np.where(
            valid,
            ((left + right) / 2.0) * deltas[:, None],
            0.0
        ).sum(axis=0)
        covered_hours = np.where(
            valid, deltas[:, None], 0.0
        ).sum(axis=0)
        mean_values = np.full(station_count, np.nan, dtype=float)
        np.divide(
            weighted_sum,
            covered_hours,
            out=mean_values,
            where=covered_hours > 0
        )
    else:
        mean_values = matrix[0].copy()

    return mean_values, sample_max, sample_min


def get_daily_extreme(fields, parameter, start_step, end_step, station_count, fallback):
    selected_fields = [
        field["values"]
        for (field_parameter, _), field in fields.items()
        if field_parameter == parameter
        and field["start"] >= start_step
        and field["end"] <= end_step
        and field["end"] > field["start"]
    ]
    if not selected_fields:
        return fallback.copy()

    matrix = np.vstack(selected_fields)
    operation = "max" if parameter == "TMAX_2M" else "min"
    values = safe_nan_stat(matrix - 273.15, operation, axis=0)

    if parameter == "TMAX_2M":
        return np.fmax(values, fallback)
    return np.fmin(values, fallback)


def get_daily_precipitation(fields, start_step, end_step, station_count):
    if start_step == 0:
        start_values = np.zeros(station_count, dtype=float)
    else:
        start_field = fields.get(("TOT_PREC", start_step))
        start_values = (
            start_field["values"]
            if start_field is not None
            else np.full(station_count, np.nan)
        )

    end_field = fields.get(("TOT_PREC", end_step))
    if end_field is None:
        return np.full(station_count, np.nan)

    end_values = end_field["values"]
    precipitation = end_values - start_values
    invalid = (
        ~np.isfinite(start_values)
        | ~np.isfinite(end_values)
        | (precipitation < -0.1)
    )
    precipitation[invalid] = np.nan
    return np.round(np.maximum(precipitation, 0.0), 1)


def get_daily_max_gust(fields, start_step, end_step, station_count):
    selected_fields = [
        field["values"]
        for (parameter, _), field in fields.items()
        if parameter == "VMAX_10M"
        and field["start"] >= start_step
        and field["end"] <= end_step
        and field["end"] > field["start"]
    ]
    if not selected_fields:
        return np.full(station_count, np.nan)
    return safe_nan_stat(np.vstack(selected_fields), "max", axis=0)


def calculate_station_values(
    stations,
    fields,
    daily_sunshine,
    day_window,
    forecast_steps
):
    forecast_date = day_window["date"]
    date_string = forecast_date.isoformat()
    start_step = day_window["start_step"]
    end_step = day_window["end_step"]
    station_count = len(stations)

    temperature_mean, sample_max, sample_min = get_daily_temperature_values(
        fields, start_step, end_step, forecast_steps, station_count
    )
    temperature_max = get_daily_extreme(
        fields, "TMAX_2M", start_step, end_step, station_count, sample_max
    )
    temperature_min = get_daily_extreme(
        fields, "TMIN_2M", start_step, end_step, station_count, sample_min
    )
    temperature_range = np.where(
        np.isfinite(temperature_max) & np.isfinite(temperature_min),
        temperature_max - temperature_min,
        np.nan
    )

    precipitation = get_daily_precipitation(
        fields, start_step, end_step, station_count
    )
    max_gust = get_daily_max_gust(
        fields, start_step, end_step, station_count
    )
    sunshine = daily_sunshine.get(
        date_string, np.full(station_count, np.nan)
    )

    values_by_parameter = {
        "TTT": temperature_mean,
        "TX": temperature_max,
        "TN": temperature_min,
        "TGK": temperature_range,
        "SunD1": sunshine,
        "RR1c": precipitation,
        "FX1": max_gust
    }

    results = []
    for parameter, values in values_by_parameter.items():
        parameter_name, unit = PARAMETERS[parameter]
        for index, station in stations.iterrows():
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
                "value": values[index]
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
            mean_value = region_df["value"].mean()
            results.append({
                "forecast_date": forecast_date,
                "record_type": "bundesland",
                "statistic": "mean",
                "region": bundesland,
                "parameter": parameter,
                "parameter_name": parameter_name,
                "unit": unit,
                "value": (
                    round(mean_value, 1)
                    if parameter in ("RR1c", "SunD1")
                    else mean_value
                )
            })

        mean_value = parameter_df["value"].mean()
        results.append({
            "forecast_date": forecast_date,
            "record_type": "germany",
            "statistic": "mean",
            "region": "Deutschland",
            "parameter": parameter,
            "parameter_name": parameter_name,
            "unit": unit,
            "value": (
                round(mean_value, 1)
                if parameter in ("RR1c", "SunD1")
                else mean_value
            )
        })
    return results


def save_archive(result_df, run_date):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_file = os.path.join(
        OUTPUT_DIR, f"icon_{run_date.strftime('%Y-%m')}.csv.gz"
    )

    if os.path.exists(output_file):
        existing_df = pd.read_csv(output_file, compression="gzip")
        existing_df["run_date"] = existing_df["run_date"].astype(str)
        existing_df = existing_df[
            existing_df["run_date"] != run_date.isoformat()
        ]
        result_df = pd.concat([existing_df, result_df], ignore_index=True)

    temp_output = output_file + ".tmp"
    try:
        result_df.to_csv(
            temp_output,
            index=False,
            compression="gzip"
        )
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
MAP_OUTPUT_DIR = os.path.join(BASE_DIR, "icon_eu_maps")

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
    ax.text(0, 0.995, f"{MODEL_NAME}-Prognose", transform=ax.transAxes,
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
    cumulative_values = previous_values.add(current_values, fill_value=0.0)
    result["value"] = result["station_id"].astype(str).map(cumulative_values)
    return result


def main():
    run_timestamp = datetime.now(timezone.utc).isoformat()

    log("Lade Stationsdaten und ICON-EU-Gitterzuordnung ...")
    stations, grid_indices, grid_info = load_station_data()
    log(f"{len(stations)} Stationen geladen.")

    run_datetime, max_hours = find_latest_available_run()
    run_date = run_datetime.date()
    run_string = run_datetime.strftime("%Y-%m-%dT%H:%M")

    day_windows = get_complete_day_windows(run_datetime, max_hours)
    if not day_windows:
        raise RuntimeError(
            "Der verfügbare ICON-Lauf enthält keinen vollständigen UTC-Prognosetag."
        )

    fields, forecast_steps, radiation_steps = load_forecast_fields(
        run_datetime,
        max_hours,
        grid_indices,
        grid_info,
        day_windows
    )

    log("Berechne tägliche Sonnenscheindauer ...")
    daily_sunshine = calculate_daily_sunshine(
        run_datetime,
        stations,
        fields,
        radiation_steps,
        day_windows
    )

    all_results = []
    for day_number, day_window in enumerate(day_windows, start=1):
        forecast_date = day_window["date"]
        log(
            f"Berechne Vorhersage für {forecast_date.isoformat()} "
            f"({day_number}/{len(day_windows)}) ..."
        )
        station_results = calculate_station_values(
            stations,
            fields,
            daily_sunshine,
            day_window,
            forecast_steps
        )
        region_results = calculate_region_averages(station_results)
        all_results.extend(station_results)
        all_results.extend(region_results)

    result_df = pd.DataFrame(all_results)
    result_df.insert(0, "run_date", run_date.isoformat())
    result_df.insert(1, "run_timestamp", run_timestamp)
    result_df.insert(2, "issue_time", run_datetime.strftime("%H:%M UTC"))

    output_file, record_count = save_archive(result_df, run_date)
    log("\nVorhersage erfolgreich gespeichert:")
    log(output_file)
    log(f"Datensätze: {record_count}")

    log("\nLade Deutschland-Geometrie ...")
    germany = load_germany()
    os.makedirs(MAP_OUTPUT_DIR, exist_ok=True)
    station_rows = result_df[result_df["record_type"] == "station"].copy()
    created_at = datetime.now()
    run_label = run_datetime.strftime("%Y-%m-%d %H:%M")
    forecast_dates = [window["date"].isoformat() for window in day_windows]

    log(f"\nPrognoselauf: {run_string} UTC")
    log(f"Prognosezeitraum: {forecast_dates[0]} bis {forecast_dates[-1]}")
    log(f"Vollständige Prognosetage: {len(forecast_dates)}")
    log(f"Kartenausgabe: {MAP_OUTPUT_DIR}")

    daily_data = {}
    cumulative_sunshine = None
    cumulative_precipitation = None

    for day_number, forecast_date in enumerate(forecast_dates, start=1):
        log(f"\nPROGNOSETAG {day_number}: {forecast_date}")
        daily_data[forecast_date] = {}

        for parameter in MAP_PARAMETERS:
            gdf = create_geodata(station_rows, forecast_date, parameter)
            daily_data[forecast_date][parameter] = gdf
            output_map = os.path.join(
                MAP_OUTPUT_DIR,
                f"{MAP_NAMES[parameter]}_tag{day_number}.png"
            )
            plot_map(
                germany,
                gdf,
                parameter,
                forecast_date,
                run_label,
                created_at,
                output_map
            )

        sunshine = daily_data[forecast_date]["SunD1"]
        cumulative_sunshine = add_cumulative_values(
            cumulative_sunshine, sunshine
        )
        sunshine_map = os.path.join(
            MAP_OUTPUT_DIR,
            f"sonne_bis_tag{day_number}.png"
        )
        plot_map(
            germany,
            cumulative_sunshine,
            "SunD1",
            forecast_date,
            run_label,
            created_at,
            sunshine_map,
            number_of_days=day_number
        )

        precipitation = daily_data[forecast_date]["RR1c"]
        cumulative_precipitation = add_cumulative_values(
            cumulative_precipitation, precipitation
        )
        precipitation_map = os.path.join(
            MAP_OUTPUT_DIR,
            f"niederschlag_bis_tag{day_number}.png"
        )
        plot_map(
            germany,
            cumulative_precipitation,
            "RR1c",
            forecast_date,
            run_label,
            created_at,
            precipitation_map,
            number_of_days=day_number
        )

    log("\n" + "=" * 70)
    log("DWD-ICON-EU-PROGNOSE UND KARTEN ERFOLGREICH ERSTELLT")
    log(f"Modelllauf: {run_string} UTC")
    log(f"Archiv: {output_file}")
    log(f"Karten: {MAP_OUTPUT_DIR}")
    log("=" * 70)


if __name__ == "__main__":
    main()
