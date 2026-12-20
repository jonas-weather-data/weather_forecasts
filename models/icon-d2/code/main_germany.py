
import os
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import unquote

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
GRID_FILE = os.path.join(REPO_ROOT, "data", "reference", "station_grids", "icon-d2.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "icon_d2_archive")

EXPECTED_GRID_POINTS = 542040
TIMEOUT = 120
MAX_RETRIES = 3
RUN_WAIT_TIMEOUT = timedelta(minutes=100)
RUN_CHECK_INTERVAL_SECONDS = 30

DWD_BASE_URL = "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p"
RUN_INDEX_URL = f"{DWD_BASE_URL}/T_2M/r/"
RUN_REQUIRED_FILES = {
    "T_2M": {
        f"PT{step:03d}H00M.grib2"
        for step in range(1, 49)
    },
    "TMAX_2M": {
        f"PT{step:03d}H00M.grib2"
        for step in range(6, 49, 6)
    },
    "TMIN_2M": {
        f"PT{step:03d}H00M.grib2"
        for step in range(6, 49, 6)
    },
    "TOT_PREC": {
        "PT024H00M.grib2",
        "PT048H00M.grib2"
    },
    "VMAX_10M": {
        f"PT{step:03d}H00M.grib2"
        for step in range(1, 49)
    },
    "ASWDIR_S": {
        f"PT{minutes // 60:03d}H{minutes % 60:02d}M.grib2"
        for minutes in range(15, 2881, 15)
    }
}

SUNSHINE_THRESHOLD_LOW = 60.0
SUNSHINE_THRESHOLD_HIGH = 180.0

PARAMETERS = {
    "TTT": ("Temperaturmittel", "°C"),
    "TX": ("Tageshöchsttemperatur", "°C"),
    "TN": ("Tagestiefsttemperatur", "°C"),
    "TGK": ("Temperaturspanne", "K"),
    "RR1c": ("Niederschlag", "mm"),
    "FX1": ("Maximale Windböe", "m/s"),
    "SunD1": ("Sonnenscheindauer (geschätzt)", "h")
}


def format_run_directory(run_datetime):
    return f"{run_datetime.strftime('%Y-%m-%dT%H')}%3A00"


def list_run_files(parameter, run_datetime):
    run_directory = format_run_directory(run_datetime)
    url = (
        f"{DWD_BASE_URL}/{parameter}/r/{run_directory}/s/"
    )

    response = requests.get(url, timeout=TIMEOUT)

    if response.status_code == 404:
        return set()

    response.raise_for_status()

    files = set()

    for href in re.findall(
        r'href=["\']([^"\']+)["\']',
        response.text,
        flags=re.IGNORECASE
    ):
        filename = unquote(href.rstrip("/").rsplit("/", 1)[-1])

        if filename.endswith(".grib2"):
            files.add(filename)

    return files


def is_run_complete(run_datetime):
    missing = []

    for parameter, required_files in RUN_REQUIRED_FILES.items():
        try:
            available_files = list_run_files(parameter, run_datetime)
        except requests.RequestException as error:
            print(
                f"Verfügbarkeit von {parameter} für "
                f"{run_datetime:%Y-%m-%d %H:%M} UTC "
                f"nicht prüfbar: {error}",
                flush=True
            )
            return False

        parameter_missing = required_files - available_files

        if parameter_missing:
            missing.append(
                f"{parameter}: {len(parameter_missing)} Datei(en) fehlen"
            )

    if missing:
        print(
            f"Lauf {run_datetime:%Y-%m-%d %H:%M} UTC noch nicht vollständig: "
            + "; ".join(missing),
            flush=True
        )
        return False

    return True


def get_expected_run_datetime(now=None):
    if now is None:
        now = datetime.now(timezone.utc)

    run_hour = (now.hour // 3) * 3

    return now.replace(
        hour=run_hour,
        minute=0,
        second=0,
        microsecond=0
    )


def run_is_listed(run_datetime):
    response = requests.get(RUN_INDEX_URL, timeout=TIMEOUT)
    response.raise_for_status()

    expected_folder = run_datetime.strftime("%Y-%m-%dT%H:00")

    for href in re.findall(
        r'href=["\']([^"\']+)["\']',
        response.text,
        flags=re.IGNORECASE
    ):
        folder = unquote(href.strip().rstrip("/").rsplit("/", 1)[-1])

        if folder == expected_folder:
            return True

    return False


def get_latest_complete_run():
    run_datetime = get_expected_run_datetime()
    deadline = time.monotonic() + RUN_WAIT_TIMEOUT.total_seconds()
    last_status = "Der erwartete Laufordner ist noch nicht veröffentlicht."

    print(
        f"Warte auf den neuesten ICON-D2-Lauf "
        f"{run_datetime:%Y-%m-%d %H:%M} UTC.",
        flush=True
    )

    while True:
        try:
            if run_is_listed(run_datetime):
                if is_run_complete(run_datetime):
                    print(
                        f"Verwende neuesten vollständigen ICON-D2-Lauf: "
                        f"{run_datetime:%Y-%m-%d %H:%M} UTC",
                        flush=True
                    )
                    return run_datetime

                last_status = (
                    "Der Laufordner ist vorhanden, aber mindestens ein "
                    "benötigtes Prognosefeld fehlt noch."
                )
            else:
                last_status = (
                    "Der erwartete Laufordner ist noch nicht veröffentlicht."
                )

        except requests.RequestException as error:
            last_status = f"DWD-Verzeichnis momentan nicht erreichbar: {error}"

        remaining = deadline - time.monotonic()

        if remaining <= 0:
            raise RuntimeError(
                f"Der erwartete ICON-D2-Lauf "
                f"{run_datetime:%Y-%m-%d %H:%M} UTC war nach "
                f"{RUN_WAIT_TIMEOUT.total_seconds() / 60:.0f} Minuten "
                f"noch nicht vollständig verfügbar. {last_status} "
                "Es wird ausdrücklich kein älterer Modelllauf verwendet."
            )

        print(
            f"{last_status} Erneute Prüfung in "
            f"{min(RUN_CHECK_INTERVAL_SECONDS, int(remaining))} Sekunden.",
            flush=True
        )
        time.sleep(min(RUN_CHECK_INTERVAL_SECONDS, remaining))


def get_grib_url(parameter, step, run_datetime, minute=0):
    run_directory = format_run_directory(run_datetime)

    return (
        f"{DWD_BASE_URL}/{parameter}/r/{run_directory}/s/"
        f"PT{step:03d}H{minute:02d}M.grib2"
    )


def download_grib(url):
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, timeout=TIMEOUT)
            response.raise_for_status()

            if not response.content.startswith(b"GRIB"):
                raise ValueError(
                    f"Antwort enthält keine GRIB-Datei: {url}"
                )

            return response.content

        except (requests.RequestException, ValueError) as error:
            last_error = error

            if attempt < MAX_RETRIES:
                time.sleep(attempt * 3)

    raise RuntimeError(
        f"Download nach {MAX_RETRIES} Versuchen fehlgeschlagen: "
        f"{url}\n{last_error}"
    )


def validate_grib_metadata(parameter, step, start, end, step_type):
    expected = {
        "T_2M": ("instant", step, step),
        "TMAX_2M": ("max", step - 6, step),
        "TMIN_2M": ("min", step - 6, step),
        "TOT_PREC": ("accum", 0, step),
        "VMAX_10M": ("max", step - 1, step)
    }

    expected_type, expected_start, expected_end = expected[parameter]

    if (
        step_type != expected_type
        or start != expected_start
        or end != expected_end
    ):
        raise ValueError(
            f"Unerwartete GRIB-Zeitinformationen für "
            f"{parameter}, PT{step:03d}:\n"
            f"  stepType: {step_type} (erwartet: {expected_type})\n"
            f"  startStep: {start} (erwartet: {expected_start})\n"
            f"  endStep: {end} (erwartet: {expected_end})"
        )



def read_grib_field(parameter, step, run_datetime, grid_indices):
    url = get_grib_url(parameter, step, run_datetime)
    content = download_grib(url)

    gid = codes_new_from_message(content)

    try:
        number_of_points = int(
            codes_get(gid, "numberOfDataPoints")
        )

        if number_of_points != EXPECTED_GRID_POINTS:
            raise ValueError(
                f"Unerwartete Gittergröße bei "
                f"{parameter}, PT{step:03d}: "
                f"{number_of_points}"
            )

        values = np.asarray(
            codes_get_array(gid, "values"),
            dtype=np.float64
        )

        if len(values) != EXPECTED_GRID_POINTS:
            raise ValueError(
                f"Falsche Anzahl dekodierter Werte bei "
                f"{parameter}, PT{step:03d}: {len(values)}"
            )

        missing_value = float(
            codes_get(gid, "missingValue")
        )

        start_step = int(codes_get(gid, "startStep"))
        end_step = int(codes_get(gid, "endStep"))
        step_type = str(codes_get(gid, "stepType"))
        units = str(codes_get(gid, "units"))

        validate_grib_metadata(
            parameter,
            step,
            start_step,
            end_step,
            step_type
        )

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


def load_station_data():
    if not os.path.exists(STATION_FILE):
        raise FileNotFoundError(STATION_FILE)

    if not os.path.exists(GRID_FILE):
        raise FileNotFoundError(GRID_FILE)

    stations = pd.read_csv(
        STATION_FILE,
        dtype={
            "station_id": str,
            "mosmix_code": str
        },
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
        "mosmix_code",
        "mosmix_name",
        "station_id",
        "name",
        "bundesland",
        "latitude",
        "longitude",
        "stationshoehe"
    }

    required_grid_columns = {
        "station_id",
        "grid_index"
    }

    missing_station_columns = (
        required_station_columns - set(stations.columns)
    )

    missing_grid_columns = (
        required_grid_columns - set(grid.columns)
    )

    if missing_station_columns:
        raise ValueError(
            f"Fehlende Spalten in der zentralen Stationsliste: "
            f"{sorted(missing_station_columns)}"
        )

    if missing_grid_columns:
        raise ValueError(
            f"Fehlende Spalten in icon-d2.csv: "
            f"{sorted(missing_grid_columns)}"
        )

    stations["mosmix_code"] = (
        stations["mosmix_code"].str.strip()
    )

    grid["station_id"] = (
        grid["station_id"].astype(str).str.strip().str.zfill(5)
    )

    if stations["mosmix_code"].duplicated().any():
        raise ValueError(
            "Doppelte mosmix_code in der zentralen Stationsliste."
        )

    if grid["station_id"].duplicated().any():
        raise ValueError(
            "Doppelte station_id in icon-d2.csv."
        )

    stations["station_id"] = (
        stations["station_id"].astype(str).str.strip().str.zfill(5)
    )

    grid = grid[["station_id", "grid_index"]].copy()

    grid["grid_index"] = pd.to_numeric(
        grid["grid_index"],
        errors="raise"
    )

    stations["latitude"] = pd.to_numeric(
        stations["latitude"],
        errors="raise"
    )

    stations["longitude"] = pd.to_numeric(
        stations["longitude"],
        errors="raise"
    )

    stations["stationshoehe"] = pd.to_numeric(
        stations["stationshoehe"],
        errors="coerce"
    )

    merged = stations.merge(
        grid,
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

    if merged.empty:
        raise ValueError("Keine Stationszuordnungen gefunden.")

    if merged["grid_index"].isna().any():
        raise ValueError("Fehlende grid_index-Werte.")

    if not np.equal(
        merged["grid_index"],
        np.floor(merged["grid_index"])
    ).all():
        raise ValueError("Nicht ganzzahlige grid_index-Werte.")

    grid_indices = merged["grid_index"].to_numpy(dtype=np.int64)

    if np.any(grid_indices < 0):
        raise ValueError("Negative grid_index-Werte gefunden.")

    if np.any(grid_indices >= EXPECTED_GRID_POINTS):
        raise ValueError("grid_index außerhalb des ICON-D2-Gitters.")

    if not np.isfinite(
        merged[["latitude", "longitude"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Ungültige Stationskoordinaten.")

    return merged.reset_index(drop=True), grid_indices


def load_forecast_fields(run_datetime, grid_indices):
    fields = {}
    requests_to_load = []

    for step in range(1, 49):
        requests_to_load.append(("T_2M", step))

    for step in (6, 12, 18, 24, 30, 36, 42, 48):
        requests_to_load.append(("TMAX_2M", step))
        requests_to_load.append(("TMIN_2M", step))

    for step in (24, 48):
        requests_to_load.append(("TOT_PREC", step))

    for step in range(1, 49):
        requests_to_load.append(("VMAX_10M", step))

    print(f"{len(requests_to_load)} GRIB-Dateien werden geladen.")

    for index, (parameter, step) in enumerate(requests_to_load, start=1):
        try:
            fields[(parameter, step)] = read_grib_field(
                parameter,
                step,
                run_datetime,
                grid_indices
            )

        except Exception as error:
            raise RuntimeError(
                f"Fehler beim Laden von {parameter}, "
                f"PT{step:03d}: {error}"
            ) from error

        print(
            f"[{index}/{len(requests_to_load)}] "
            f"Geladen: {parameter}, PT{step:03d}"
        )

    return fields


def read_sunshine_field(step_minutes, run_datetime, grid_indices):
    hours = step_minutes // 60
    minutes = step_minutes % 60

    url = get_grib_url(
        "ASWDIR_S",
        hours,
        run_datetime,
        minutes
    )

    content = download_grib(url)
    gid = codes_new_from_message(content)

    try:
        number_of_points = int(
            codes_get(gid, "numberOfDataPoints")
        )

        if number_of_points != EXPECTED_GRID_POINTS:
            raise ValueError(
                f"Unerwartete Gittergröße bei ASWDIR_S, "
                f"PT{hours:03d}H{minutes:02d}M: {number_of_points}"
            )

        values = np.asarray(
            codes_get_array(gid, "values"),
            dtype=np.float64
        )

        if len(values) != EXPECTED_GRID_POINTS:
            raise ValueError(
                f"Falsche Anzahl dekodierter Werte bei "
                f"ASWDIR_S, PT{hours:03d}H{minutes:02d}M: "
                f"{len(values)}"
            )

        missing_value = float(codes_get(gid, "missingValue"))
        units = str(codes_get(gid, "units"))
        step_type = str(codes_get(gid, "stepType"))

        normalized_units = (
            units.lower()
            .replace(" ", "")
            .replace("**", "")
        )

        if normalized_units not in ("wm-2", "w/m2"):
            raise ValueError(
                f"Unerwartete Einheit von ASWDIR_S: {units}"
            )

        if step_type != "avg":
            raise ValueError(
                f"Unerwarteter stepType von ASWDIR_S: {step_type}"
            )

        selected = values[grid_indices].copy()

        invalid = ~np.isfinite(selected)

        if np.isfinite(missing_value):
            invalid |= np.isclose(selected, missing_value)

        selected[invalid] = np.nan

        return selected

    finally:
        codes_release(gid)


def solar_parameters(timestamp):
    day_of_year = timestamp.timetuple().tm_yday

    hour = (
        timestamp.hour
        + timestamp.minute / 60
        + timestamp.second / 3600
    )

    days_in_year = (
        366 if timestamp.year % 4 == 0
        and (
            timestamp.year % 100 != 0
            or timestamp.year % 400 == 0
        )
        else 365
    )

    gamma = (
        2 * np.pi / days_in_year
        * (day_of_year - 1 + (hour - 12) / 24)
    )

    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )

    declination = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.001480 * np.sin(3 * gamma)
    )

    return np.degrees(declination), equation_of_time / 60


def calculate_sunshine_interval(
    direct_radiation,
    interval_end,
    latitude,
    longitude
):
    result = np.full(len(direct_radiation), np.nan)

    valid_radiation = np.isfinite(direct_radiation)

    result[valid_radiation & (direct_radiation <= 0)] = 0.0

    active = valid_radiation & (direct_radiation > 0)

    if not np.any(active):
        return result

    latitude_rad = np.radians(latitude[active])
    longitude_rad = np.radians(longitude[active])
    radiation = direct_radiation[active]

    declination, equation_of_time = solar_parameters(interval_end)

    solar_colatitude = np.radians(90 - declination)
    location_colatitude = np.radians(90) - latitude_rad

    utc_hour = (
        interval_end.hour
        + interval_end.minute / 60
        + interval_end.second / 3600
    )

    previous_utc_hour = (
        utc_hour - 900 / 3600
    )

    solar_longitude = np.radians(
        -15 * (utc_hour - 12 + equation_of_time)
    )

    previous_solar_longitude = np.radians(
        -15 * (previous_utc_hour - 12 + equation_of_time)
    )

    location_longitude = longitude_rad.copy()

    location_longitude = np.where(
        location_longitude < solar_longitude - np.pi,
        location_longitude + 2 * np.pi,
        location_longitude
    )

    location_longitude = np.where(
        location_longitude > solar_longitude + np.pi,
        location_longitude - 2 * np.pi,
        location_longitude
    )

    alpha = np.radians(0.83333 - 5)

    denominator = (
        np.sin(location_colatitude)
        * np.sin(solar_colatitude)
    )

    argument = np.full(len(radiation), np.inf)

    np.divide(
        -(
            np.sin(alpha)
            + np.cos(location_colatitude)
            * np.cos(solar_colatitude)
        ),
        denominator,
        out=argument,
        where=np.abs(denominator) > 1e-12
    )

    crossing_angle = np.where(
        (argument > 1) | (argument < -1),
        np.pi,
        np.arccos(np.clip(argument, -1, 1))
    )

    sunrise = location_longitude + crossing_angle
    sunset = location_longitude - crossing_angle

    p1 = solar_longitude
    p10 = previous_solar_longitude

    p1_l = np.minimum(sunrise, p10)
    p10_l = np.maximum(sunset, p1)

    longitude_span = p10 - p1
    bounded_span = p1_l - p10_l

    dt_bound = np.zeros(len(radiation), dtype=float)

    np.divide(
        900 * np.abs(bounded_span),
        longitude_span,
        out=dt_bound,
        where=np.abs(longitude_span) > 1e-12
    )

    dt_bound = np.clip(dt_bound, 0, 900)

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

    dni = np.full(len(radiation), np.nan)

    normal_valid = mean_cos_zenith > 0.0001

    dni[normal_valid] = (
        radiation[normal_valid]
        / mean_cos_zenith[normal_valid]
    )

    dni[~normal_valid] = radiation[~normal_valid]

    sunshine_seconds = np.clip(
        (dni - SUNSHINE_THRESHOLD_LOW)
        / (SUNSHINE_THRESHOLD_HIGH - SUNSHINE_THRESHOLD_LOW),
        0,
        1
    ) * dt_bound

    result[active] = sunshine_seconds / 3600

    return result


def calculate_daily_sunshine(run_datetime, stations, grid_indices):
    latitude = stations["latitude"].to_numpy(dtype=float)
    longitude = stations["longitude"].to_numpy(dtype=float)

    sunshine = np.zeros((2, len(stations)), dtype=np.float64)
    valid_intervals = np.zeros((2, len(stations)), dtype=np.int16)

    previous_step = 0
    previous_values = np.zeros(len(stations), dtype=np.float64)

    run_start = run_datetime

    total_steps = 192

    print(
        f"Lade {total_steps} Viertelstundenwerte für "
        f"die Sonnenscheindauer."
    )

    for index, step_minutes in enumerate(
        range(15, 2881, 15),
        start=1
    ):
        hours = step_minutes // 60
        minutes = step_minutes % 60

        try:
            current_values = read_sunshine_field(
                step_minutes,
                run_datetime,
                grid_indices
            )

        except Exception as error:
            raise RuntimeError(
                f"Fehler beim Laden von ASWDIR_S, "
                f"PT{hours:03d}H{minutes:02d}M: {error}"
            ) from error

        interval_radiation = (
            step_minutes * current_values
            - previous_step * previous_values
        ) / 15

        valid = (
            np.isfinite(current_values)
            & np.isfinite(previous_values)
            & np.isfinite(interval_radiation)
        )

        interval_end = run_start + timedelta(
            minutes=step_minutes
        )

        interval_sunshine = calculate_sunshine_interval(
            interval_radiation,
            interval_end,
            latitude,
            longitude
        )

        day_index = 0 if step_minutes <= 1440 else 1

        sunshine[day_index, valid] += interval_sunshine[valid]
        valid_intervals[day_index, valid] += 1

        previous_values = current_values
        previous_step = step_minutes

        print(
            f"[{index}/{total_steps}] "
            f"ASWDIR_S PT{hours:03d}H{minutes:02d}M"
        )

    sunshine[valid_intervals != 96] = np.nan

    return sunshine


def calculate_station_values(
    stations,
    fields,
    daily_sunshine,
    forecast_date,
    day_offset
):
    start_step = day_offset * 24
    end_step = start_step + 24

    temperature_values = np.array([
        fields[("T_2M", step)]["values"]
        for step in range(start_step + 1, end_step + 1)
    ])

    with np.errstate(invalid="ignore"):
        temperature_mean = (
            np.nanmean(temperature_values, axis=0) - 273.15
        )

    max_steps = [
        start_step + 6,
        start_step + 12,
        start_step + 18,
        start_step + 24
    ]

    max_values = np.array([
        fields[("TMAX_2M", step)]["values"]
        for step in max_steps
    ])

    min_values = np.array([
        fields[("TMIN_2M", step)]["values"]
        for step in max_steps
    ])

    with np.errstate(invalid="ignore"):
        temperature_max = (
            np.nanmax(max_values, axis=0) - 273.15
        )

        temperature_min = (
            np.nanmin(min_values, axis=0) - 273.15
        )

    temperature_range = (
        temperature_max - temperature_min
    )

    precipitation_24 = fields[
        ("TOT_PREC", 24)
    ]["values"]

    precipitation_48 = fields[
        ("TOT_PREC", 48)
    ]["values"]

    if day_offset == 0:
        precipitation = precipitation_24.copy()
    else:
        precipitation = (
            precipitation_48 - precipitation_24
        )

    finite_precipitation = precipitation[
        np.isfinite(precipitation)
    ]

    if (
        finite_precipitation.size
        and np.min(finite_precipitation) < -0.1
    ):
        raise ValueError(
            "Kumulierte Niederschlagswerte nehmen unerwartet ab."
        )

    precipitation = np.round(
        np.maximum(precipitation, 0),
        1
    )

    sunshine = np.round(
        daily_sunshine[day_offset],
        1
    )

    gust_values = np.array([
        fields[("VMAX_10M", step)]["values"]
        for step in range(start_step + 1, end_step + 1)
    ])

    with np.errstate(invalid="ignore"):
        max_gust = np.nanmax(gust_values, axis=0)

    values_by_parameter = {
        "TTT": temperature_mean,
        "TX": temperature_max,
        "TN": temperature_min,
        "TGK": temperature_range,
        "RR1c": precipitation,
        "FX1": max_gust,
        "SunD1": sunshine
    }

    results = []

    for parameter, values in values_by_parameter.items():
        parameter_name, unit = PARAMETERS[parameter]

        for index, station in stations.iterrows():
            results.append({
                "forecast_date": forecast_date.isoformat(),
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
        parameter_df = df[
            df["parameter"] == parameter
        ]

        parameter_name = parameter_df.iloc[0]["parameter_name"]
        unit = parameter_df.iloc[0]["unit"]
        forecast_date = parameter_df.iloc[0]["forecast_date"]

        for bundesland in sorted(
            parameter_df["bundesland"].dropna().unique()
        ):
            region_df = parameter_df[
                parameter_df["bundesland"] == bundesland
            ]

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
                    if parameter in ("RR1c", "SunD1")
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
                if parameter in ("RR1c", "SunD1")
                else parameter_df["value"].mean()
            )
        })

    return results


def save_archive(result_df, run_date):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    output_file = os.path.join(
        OUTPUT_DIR,
        f"icon_d2_{run_date.strftime('%Y-%m')}.csv.gz"
    )

    if os.path.exists(output_file):
        existing_df = pd.read_csv(
            output_file,
            compression="gzip"
        )

        existing_df["run_date"] = (
            existing_df["run_date"].astype(str)
        )

        existing_df = existing_df[
            existing_df["run_date"] != run_date.isoformat()
        ]

        result_df = pd.concat(
            [existing_df, result_df],
            ignore_index=True
        )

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


import math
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
MAP_OUTPUT_DIR = os.path.join(BASE_DIR, "icon_d2_maps")

MAP_PARAMETERS = {
    "TX": ("Tageshöchsttemperatur (°C)", ""),
    "TN": ("Tagestiefsttemperatur (°C)", ""),
    "TGK": ("Temperaturspanne (K)", ""),
    "TTT": ("Tagesmitteltemperatur (°C)", ""),
    "SunD1": ("Sonnenscheindauer (h)", "h"),
    "RR1c": ("Niederschlagsmenge (mm)", "mm"),
    "FX1": ("Stärkste Windböe (km/h)", "km/h")
}

PLOT_STYLES = {
    "TX": {
        "vmin": -20, "vmax": 50,
        "colors": [
            (0.00, "#08306b"), (0.20, "#6baed6"),
            (0.35, "#31a354"), (0.50, "#ffff66"),
            (0.64, "#fdae61"), (0.71, "#e31a1c"),
            (0.79, "#99000d"), (0.86, "#6a3d9a"),
            (0.93, "#c51b8a"), (1.00, "#f768a1")
        ]
    },
    "TN": {
        "vmin": -30, "vmax": 30,
        "colors": [
            (0.00, "#6a00a8"), (0.17, "#084594"),
            (0.33, "#2171b5"), (0.50, "#9ecae1"),
            (0.58, "#238b45"), (0.67, "#ffff66"),
            (0.75, "#fd8d3c"), (0.83, "#e31a1c"),
            (0.92, "#99000d"), (1.00, "#67000d")
        ]
    },
    "TGK": {
        "vmin": 0, "vmax": 35,
        "colors": [
            (0.0000, "#e8f1f8"), (0.1429, "#9ecae1"),
            (0.2857, "#41b6c4"), (0.4286, "#78c679"),
            (0.5714, "#ffff66"), (0.7143, "#fdae61"),
            (0.8571, "#d7191c"), (1.0000, "#7a0177")
        ]
    },
    "TTT": {
        "vmin": -20, "vmax": 35,
        "colors": [
            (0.000, "#08306b"), (0.255, "#6baed6"),
            (0.405, "#31a354"), (0.520, "#ffff66"),
            (0.655, "#fdae61"), (0.735, "#e31a1c"),
            (0.815, "#99000d"), (0.880, "#6a3d9a"),
            (0.945, "#c51b8a"), (1.000, "#f768a1")
        ]
    },
    "SunD1": {
        "vmin": 0, "vmax": 16,
        "colors": [
            (0.00, "#303030"), (0.10, "#555555"),
            (0.20, "#858585"), (0.28, "#aaaaaa"),
            (0.35, "#d6c94c"), (0.43, "#ffe600"),
            (0.55, "#ffc400"), (0.65, "#ff9f00"),
            (0.75, "#ff7300"), (0.84, "#ed3b18"),
            (0.92, "#b80000"), (1.00, "#650000")
        ]
    },
    "RR1c": {
        "vmin": 0, "vmax": 50,
        "colors": [
            (0.00, "#a6d8f0"), (0.08, "#65b9e5"),
            (0.18, "#258bd0"), (0.30, "#0868b2"),
            (0.42, "#084b91"), (0.55, "#08306b"),
            (0.68, "#302080"), (0.80, "#653399"),
            (0.90, "#a83fa5"), (0.96, "#d45eae"),
            (1.00, "#f080c5")
        ]
    },
    "FX1": {
        "vmin": 0, "vmax": 140,
        "colors": [
            (0.0000, "#e2e2e2"), (0.0071, "#d9d9d9"),
            (0.0357, "#b8d8e8"), (0.0429, "#8fc5df"),
            (0.0786, "#70b5d8"), (0.0857, "#4299c8"),
            (0.1357, "#55b96b"), (0.1429, "#238b45"),
            (0.2000, "#c6df42"), (0.2071, "#e4df35"),
            (0.2714, "#ffff66"), (0.2786, "#ffca45"),
            (0.3500, "#ffad32"), (0.3571, "#ff8225"),
            (0.4357, "#ff641e"), (0.4429, "#ed351c"),
            (0.5286, "#e51d25"), (0.5357, "#bd0026"),
            (0.6286, "#a50026"), (0.6357, "#800026"),
            (0.7286, "#702080"), (0.7357, "#54278f"),
            (0.8357, "#a32ca5"), (0.8429, "#c51b8a"),
            (0.8500, "#e45ca8"), (1.0000, "#f768a1")
        ]
    }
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
        vmax = 16 * number_of_days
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
    data = archive[
        (archive["forecast_date"].astype(str) == forecast_date)
        & (archive["record_type"] == "station")
        & (archive["parameter"] == parameter)
    ].copy()

    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    if parameter == "FX1":
        data["value"] = data["value"] * 3.6
    data["latitude"] = pd.to_numeric(data["latitude"], errors="coerce")
    data["longitude"] = pd.to_numeric(data["longitude"], errors="coerce")
    data = data.dropna(
        subset=["value", "latitude", "longitude"]
    )

    if data.empty:
        raise ValueError(
            f"Keine Stationswerte für {parameter} am {forecast_date}."
        )

    data = data.drop_duplicates(subset="station_id", keep="first")
    geometry = gpd.points_from_xy(
        data["longitude"], data["latitude"]
    )
    return gpd.GeoDataFrame(
        data, geometry=geometry, crs="EPSG:4326"
    )



def interpolate(germany, gdf, parameter, resolution_x=400,
                resolution_y=500, neighbors=8, power=2.0):
    valid = gdf[gdf[parameter].notna()].copy()
    if len(valid) < 3:
        return None

    transformer = Transformer.from_crs(
        gdf.crs, "EPSG:3035", always_xy=True
    )
    station_x, station_y = transformer.transform(
        valid.geometry.x.to_numpy(),
        valid.geometry.y.to_numpy()
    )
    station_coordinates = np.column_stack((station_x, station_y))
    station_values = valid[parameter].to_numpy(dtype=float)

    xmin, ymin, xmax, ymax = germany.total_bounds
    x_values = np.linspace(xmin, xmax, resolution_x)
    y_values = np.linspace(ymin, ymax, resolution_y)
    grid_x, grid_y = np.meshgrid(x_values, y_values)

    projected_x, projected_y = transformer.transform(grid_x, grid_y)
    grid_coordinates = np.column_stack((
        projected_x.ravel(), projected_y.ravel()
    ))

    tree = cKDTree(station_coordinates)
    k = min(neighbors, len(valid))
    distances, indices = tree.query(grid_coordinates, k=k)
    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    weights = 1.0 / np.maximum(distances, 0.001) ** power
    exact = distances[:, 0] < 0.001
    interpolated = np.sum(
        weights * station_values[indices], axis=1
    ) / np.sum(weights, axis=1)
    interpolated[exact] = station_values[indices[exact, 0]]
    interpolated = interpolated.reshape(grid_x.shape)

    geometry = unary_union(germany.geometry)
    inside = vectorized.contains(geometry, grid_x, grid_y)
    interpolated = np.ma.masked_where(~inside, interpolated)
    return grid_x, grid_y, interpolated



def calculate_label_positions(ax, gdf, min_distance=24, iterations=7):
    if gdf.empty:
        return {}

    xy = ax.transData.transform(
        [(point.x, point.y) for point in gdf.geometry]
    )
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
        values = gdf.loc[
            gdf["bundesland"] == state, parameter
        ].dropna()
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

    ax.text(
        0, 0.995, "ICON-D2-Prognose",
        transform=ax.transAxes, fontsize=11,
        fontweight="bold", va="top", color="#555555"
    )
    ax.text(
        0, 0.963, "Lauf",
        transform=ax.transAxes, fontsize=10.5,
        va="top", color="#777777"
    )
    ax.text(
        1, 0.963, run_date,
        transform=ax.transAxes, fontsize=10.5,
        ha="right", va="top", color="#333333"
    )
    ax.text(
        0, 0.925, "Erstellt am",
        transform=ax.transAxes, fontsize=10.5,
        va="top", color="#777777"
    )
    ax.text(
        1, 0.925, created_at.strftime("%d.%m.%Y %H:%M:%S") + " Uhr",
        transform=ax.transAxes, fontsize=10.5,
        ha="right", va="top", color="#333333"
    )
    ax.plot(
        [0, 1], [0.875, 0.875], transform=ax.transAxes,
        color="#bdbdbd", linewidth=0.8, clip_on=False
    )

    columns = [(0.68, "MAX"), (0.84, "Ø"), (0.98, "MIN")]
    ax.text(
        0, 0.845, "Bundesland",
        transform=ax.transAxes, fontsize=11,
        fontweight="bold", va="top", color="#333333"
    )
    for x, label in columns:
        ax.text(
            x, 0.845, label, transform=ax.transAxes,
            fontsize=10.5, fontweight="bold",
            ha="center", va="top", color=accent
        )
    ax.plot(
        [0, 1], [0.805, 0.805], transform=ax.transAxes,
        color="#bdbdbd", linewidth=0.8, clip_on=False
    )

    y = 0.775
    for _, row in state_df.iterrows():
        ax.text(
            0, y, row["bundesland"], transform=ax.transAxes,
            fontsize=10.5, va="center", color="#333333"
        )
        for (x, _), value in zip(
            columns, [row["max"], row["mean"], row["min"]]
        ):
            ax.text(
                x, y, format_value(value), transform=ax.transAxes,
                fontsize=10.5, ha="center", va="center",
                color="#333333"
            )
        y -= 0.0415

    y -= 0.012
    ax.plot(
        [0, 1], [y + 0.021, y + 0.021],
        transform=ax.transAxes, color="#bdbdbd",
        linewidth=0.8, clip_on=False
    )
    ax.text(
        0, y, "Deutschland", transform=ax.transAxes,
        fontsize=11, fontweight="bold", va="center",
        color="#222222"
    )
    for (x, _), value in zip(
        columns,
        [germany_stats["max"], germany_stats["mean"], germany_stats["min"]]
    ):
        ax.text(
            x, y, format_value(value), transform=ax.transAxes,
            fontsize=11, fontweight="bold",
            ha="center", va="center", color=accent
        )



def draw_legend(ax, parameter, number_of_days=None):
    cmap = get_cmap(parameter)
    norm = get_norm(parameter, number_of_days)
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    titles = {
        "TX": "Höchsttemperatur in °C",
        "TN": "Tiefsttemperatur in °C",
        "TGK": "Temperaturspanne in K",
        "TTT": "Tagesmitteltemperatur in °C",
        "SunD1": "Sonnenscheindauer in Stunden",
        "RR1c": "Niederschlagsmenge in mm",
        "FX1": "Windböe in km/h"
    }
    ax.text(
        0.5, 0.91, titles[parameter],
        transform=ax.transAxes, ha="center", va="center",
        fontsize=11, fontweight="bold", color="#333333"
    )

    gradient = [[cmap(i / 255) for i in range(256)]]
    ax.imshow(
        gradient, extent=[0.08, 0.92, 0.48, 0.72],
        aspect="auto", interpolation="nearest"
    )

    if parameter == "TX":
        ticks = list(range(-20, 51, 5))
    elif parameter == "TN":
        ticks = list(range(-30, 31, 5))
    elif parameter == "TGK":
        ticks = list(range(0, 36, 5))
    elif parameter == "TTT":
        ticks = list(range(-20, 36, 5))
    elif parameter == "SunD1":
        ticks = list(range(0, int(norm.vmax) + 1, max(1, int(2 * (number_of_days or 1))))
                       if number_of_days else list(range(0, 17, 2)))
    elif parameter == "RR1c":
        step = 5 if norm.vmax <= 50 else 10
        ticks = list(range(0, int(norm.vmax) + 1, step))
    else:
        ticks = list(range(0, 141, 10))

    for value in ticks:
        x = 0.08 + (value - norm.vmin) / (norm.vmax - norm.vmin) * 0.84
        if 0.08 <= x <= 0.92:
            ax.plot(
                [x, x], [0.44, 0.48], transform=ax.transAxes,
                color="#555555", linewidth=0.6
            )
            ax.text(
                x, 0.34, str(value), transform=ax.transAxes,
                ha="center", va="center", fontsize=9.5,
                color="#333333"
            )



def plot_map(germany, gdf, parameter, forecast_date, run_date,
             created_at, output_file, number_of_days=None,
             forecast_start=None):
    log(f"Erstelle {os.path.basename(output_file)} ...")

    value_column = "value"
    gdf = gdf.to_crs(germany.crs).copy()
    gdf[parameter] = pd.to_numeric(gdf[value_column], errors="coerce")

    state_df, germany_stats = calculate_statistics(gdf, parameter)
    cmap = get_cmap(parameter)
    norm = get_norm(parameter, number_of_days)

    fig = plt.figure(figsize=(15, 14), facecolor="white")
    gs = fig.add_gridspec(
        2, 2, height_ratios=[12, 1.25],
        width_ratios=[4.7, 2.25], hspace=0.06, wspace=0.005
    )
    ax = fig.add_subplot(gs[0, 0])
    summary_ax = fig.add_subplot(gs[0, 1])
    legend_ax = fig.add_subplot(gs[1, :])

    germany.plot(
        ax=ax, color="#e2e2e2",
        edgecolor="#555555", linewidth=0.55, zorder=1
    )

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
        ax.pcolormesh(
            grid_x, grid_y, values, cmap=cmap, norm=norm,
            shading="auto", alpha=0.96, zorder=2
        )
        germany.boundary.plot(
            ax=ax, color="#555555", linewidth=0.55, zorder=4
        )

    valid = gdf[gdf[parameter].notna()].copy()
    label_positions = calculate_label_positions(ax, valid)

    for index, row in valid.iterrows():
        if index in label_positions:
            text_x, text_y = label_positions[index]
        else:
            text_x, text_y = row.geometry.x, row.geometry.y

        rgba = cmap(norm(row[parameter]))
        luminance = (
            0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        )
        text_color = (
            "#000000" if parameter == "SunD1" and luminance > 0.48
            else "#ffffff" if parameter == "SunD1"
            else "#000000"
        )
        ax.text(
            text_x, text_y, format_value(row[parameter]),
            fontsize=10, fontfamily="DejaVu Sans",
            fontweight="bold", ha="center", va="center",
            color=text_color, zorder=10
        )

    title = MAP_PARAMETERS[parameter][0]
    if forecast_start is None:
        forecast_start = pd.Timestamp(forecast_date)
    else:
        forecast_start = pd.Timestamp(forecast_start)

    valid_days = number_of_days or 1
    forecast_end = forecast_start + pd.Timedelta(days=valid_days)
    valid_period = (
        f"{forecast_start.strftime('%d.%m.%Y %H:%M')} – "
        f"{forecast_end.strftime('%d.%m.%Y %H:%M')} UTC"
    )

    if number_of_days is None:
        map_title = f"{title}\n{valid_period}"
    else:
        map_title = (
            f"{title}\n{valid_period} "
            f"(Summe über {number_of_days} Tage)"
        )
    ax.set_title(map_title, fontsize=18, fontweight="bold", pad=4)

    draw_summary(
        summary_ax, state_df, germany_stats, created_at, run_date
    )
    draw_legend(legend_ax, parameter, number_of_days)

    fig.subplots_adjust(
        left=0.02, right=0.97, top=0.96, bottom=0.025
    )
    fig.savefig(
        output_file, dpi=65, facecolor="white",
        edgecolor="none", format="png"
    )
    plt.close(fig)
    log(f"Fertig: {output_file}")


def main():
    run_datetime = get_latest_complete_run()
    run_date = run_datetime.date()
    run_label = run_datetime.strftime("%d.%m.%Y %H:%M UTC")
    run_timestamp = datetime.now(timezone.utc).isoformat()

    print("Lade Stationsdaten ...")
    stations, grid_indices = load_station_data()
    print(f"{len(stations)} Stationen geladen.")

    print("Lade ICON-D2-Vorhersagedaten ...")
    fields = load_forecast_fields(run_datetime, grid_indices)

    print("Berechne tägliche Sonnenscheindauer ...")
    daily_sunshine = calculate_daily_sunshine(
        run_datetime, stations, grid_indices
    )

    all_results = []
    for day_offset in range(2):
        forecast_date = run_date + timedelta(days=day_offset)
        print(f"Berechne Vorhersage für {forecast_date.isoformat()} ...")
        station_results = calculate_station_values(
            stations, fields, daily_sunshine, forecast_date, day_offset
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
    forecast_dates = sorted(
        result_df["forecast_date"].dropna().astype(str).unique()
    )
    if not forecast_dates:
        raise RuntimeError("Keine Prognosetage für die Karten gefunden.")

    os.makedirs(MAP_OUTPUT_DIR, exist_ok=True)
    station_rows = result_df[result_df["record_type"] == "station"].copy()
    created_at = datetime.now()

    print(f"\nPrognoselauf: {run_label}")
    print(f"Prognosetage: {', '.join(forecast_dates)}")
    print(f"Kartenausgabe: {MAP_OUTPUT_DIR}")

    daily_data = {}
    for day_number, forecast_date in enumerate(forecast_dates, start=1):
        print(f"\nPROGNOSETAG {day_number}: {forecast_date}", flush=True)
        daily_data[forecast_date] = {}
        for parameter in MAP_PARAMETERS:
            gdf = create_geodata(station_rows, forecast_date, parameter)
            daily_data[forecast_date][parameter] = gdf
            output_map = os.path.join(
                MAP_OUTPUT_DIR,
                f"{MAP_NAMES[parameter]}_tag{day_number}.png"
            )
            forecast_start = run_datetime + timedelta(days=day_number - 1)
            plot_map(
                germany, gdf, parameter, forecast_date,
                run_label, created_at, output_map,
                forecast_start=forecast_start
            )

    if len(forecast_dates) >= 2:
        first_date = forecast_dates[0]
        last_date = forecast_dates[1]
        for parameter in ("SunD1", "RR1c"):
            first = daily_data[first_date][parameter]
            second = daily_data[last_date][parameter]
            combined = first.copy()
            second_values = second.set_index("station_id")["value"]
            combined["value"] = (
                combined["value"]
                + combined["station_id"].map(second_values)
            )
            combined.loc[
                combined["station_id"].map(second_values).isna(),
                "value"
            ] = np.nan

            output_map = os.path.join(
                MAP_OUTPUT_DIR,
                f"{MAP_NAMES[parameter]}_bis_tag2.png"
            )
            plot_map(
                germany, combined, parameter, last_date,
                run_label, created_at, output_map,
                number_of_days=2,
                forecast_start=run_datetime
            )

    print("\n" + "=" * 70)
    print("ICON-D2-PROGNOSE UND KARTEN ERFOLGREICH ERSTELLT")
    print(f"Archiv: {output_file}")
    print(f"Karten: {MAP_OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
