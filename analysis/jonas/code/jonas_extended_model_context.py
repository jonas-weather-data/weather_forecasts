#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""JONAS – zusätzliche Wetterlagenfelder aus einzelnen Open-Meteo-Modellläufen.

Dieses Skript läuft vollständig getrennt von den regulären Tagesimporten.
Es liest die zentrale Stationsliste und – bei Modellen mit nativen Gitterpunkten –
die vorhandenen station_grids-Dateien. Es ruft für jeden Modelllauf exakt dessen
Initialisierungszeit über die Open-Meteo-Single-Runs-API ab und archiviert
Tageskennwerte der zusätzlichen stündlichen Wetterfelder.

Es verändert keine bestehenden Modellarchive und kein bestehendes Importskript.

Ablage im Repository:
    analysis/jonas/code/jonas_extended_model_context.py

Ausgabe:
    data/jonas/model_context/<modell>/<modell>_YYYYMMDD_HH00Z.csv.gz
    data/jonas/model_context/manifest.json

Benötigte Zusatzabhängigkeit: requests
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests


SCRIPT_DIR = Path(__file__).resolve().parent


def discover_repo_root(script_dir: Path) -> Path:
    """Findet die Repository-Wurzel unabhängig vom aktuellen Arbeitsordner."""
    configured = os.environ.get("JONAS_REPO_ROOT", "").strip()
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if (candidate / "data" / "reference" / "germany" / "stations.csv").is_file():
            return candidate
        raise FileNotFoundError(
            f"JONAS_REPO_ROOT zeigt nicht auf ein Repository mit stations.csv: {candidate}"
        )

    for candidate in (script_dir, *script_dir.parents):
        if (candidate / "data" / "reference" / "germany" / "stations.csv").is_file():
            return candidate
    # Ermöglicht den Offline-Selbsttest auch dann, wenn das Skript zunächst
    # außerhalb eines Repositorys liegt. Ein echter Import bricht danach mit
    # einer eindeutigen stations.csv-Fehlermeldung ab.
    return script_dir


REPO_ROOT = discover_repo_root(SCRIPT_DIR)
STATION_FILE = REPO_ROOT / "data" / "reference" / "germany" / "stations.csv"
GRID_DIR = REPO_ROOT / "data" / "reference" / "station_grids"
OUTPUT_DIR = REPO_ROOT / "data" / "jonas" / "model_context"
API_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
TIMEOUT = (30, 240)
MAX_RETRIES = 3
MAX_WORKERS = 4
BATCH_SIZE = 25
MIN_STATION_COVERAGE_FRACTION = 0.85
RUN_LOOKBACK_DAYS = 10
SCRIPT_VERSION = "1.1.0"


# Die Modell-IDs und Abruflogik entsprechen den bereits vorhandenen
# Modellimportern in models/*/code. Es werden nur diese sieben API-Modelle
# angesprochen; ICON, ICON-D2, ICON-EU und MOSMIX bleiben unangetastet.
MODELS: dict[str, dict[str, Any]] = {
    "aifs": {
        "model_id": "ecmwf_aifs025_single",
        "run_hours": tuple(range(0, 24, 6)),
        "forecast_days": 16,
        "location_source": "station",
        "metadata_run": True,
    },
    "aladin": {
        "model_id": "chmi_aladin_central_europe_2km",
        "run_hours": (0, 6, 12, 18),
        "forecast_days": 3,
        "location_source": "grid",
        "grid_file": "aladin.csv",
        "nearest": True,
    },
    "dmi-harmonie": {
        "model_id": "dmi_harmonie_arome_europe",
        "run_hours": tuple(range(0, 24, 3)),
        "forecast_days": 3,
        "location_source": "grid",
        "grid_file": "dmi-harmonie.csv",
        "nearest": True,
    },
    "gem": {
        "model_id": "gem_global",
        "run_hours": (0, 12),
        "forecast_days": 10,
        "location_source": "grid",
        "grid_file": "gem.csv",
        "nearest": True,
    },
    "gfs": {
        "model_id": "gfs_seamless",
        "run_hours": tuple(range(0, 24, 6)),
        "forecast_days": 16,
        "location_source": "station",
    },
    "ifs": {
        "model_id": "ecmwf_ifs",
        "run_hours": tuple(range(0, 24, 6)),
        "forecast_days": 15,
        "location_source": "station",
    },
    "ukmo": {
        "model_id": "ukmo_global_deterministic_10km",
        "run_hours": (0, 12),
        "forecast_days": 7,
        "location_source": "grid",
        "grid_file": "ukmo.csv",
        "nearest": True,
    },
}


# Kandidaten werden zunächst gemeinsam getestet. Die API-Fehlerbehandlung
# isoliert unbekannte/nicht unterstützte Felder anschließend einzeln.
# Die Feldnamen stammen aus der Single-Runs-API und den modellspezifischen
# Open-Meteo-Dokumentationen.
HOURLY_CANDIDATES = (
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "wet_bulb_temperature_2m",
    "apparent_temperature",
    "precipitation_probability",
    "rain_probability",
    "snowfall_probability",
    "freezing_rain_probability",
    "ice_pellets_probability",
    "thunderstorm_probability",
    "precipitation",
    "rain",
    "showers",
    "snowfall",
    "snowfall_water_equivalent",
    "snow_depth",
    "snow_depth_water_equivalent",
    "snow_height",
    "snowfall_height",
    "precipitation_type",
    "weather_code",
    "is_day",
    "pressure_msl",
    "surface_pressure",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "visibility",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "wind_speed_80m",
    "wind_direction_80m",
    "wind_speed_100m",
    "wind_direction_100m",
    "wind_speed_120m",
    "wind_direction_120m",
    "wind_speed_180m",
    "wind_direction_180m",
    "wind_speed_200m",
    "wind_direction_200m",
    "temperature_80m",
    "temperature_120m",
    "temperature_180m",
    "vapour_pressure_deficit",
    "evapotranspiration",
    "et0_fao_evapotranspiration",
    "runoff",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "terrestrial_radiation",
    "shortwave_radiation_instant",
    "direct_radiation_instant",
    "diffuse_radiation_instant",
    "cape",
    "lifted_index",
    "convective_inhibition",
    "boundary_layer_height",
    "freezing_level_height",
    "convective_cloud_base",
    "convective_cloud_top",
    "updraft",
    "total_column_integrated_water_vapour",
    "surface_temperature",
    "soil_temperature_0cm",
    "soil_temperature_6cm",
    "soil_temperature_18cm",
    "soil_temperature_54cm",
    "soil_temperature_0_to_7cm",
    "soil_temperature_0_to_10cm",
    "soil_moisture_0_to_1cm",
    "soil_moisture_1_to_3cm",
    "soil_moisture_3_to_9cm",
    "soil_moisture_9_to_27cm",
    "soil_moisture_27_to_81cm",
    "soil_moisture_0_to_7cm",
    "soil_moisture_0_to_10cm",
    "temperature_1000hPa", "temperature_925hPa", "temperature_850hPa", "temperature_700hPa",
    "dew_point_1000hPa", "dew_point_925hPa", "dew_point_850hPa", "dew_point_700hPa",
    "relative_humidity_1000hPa", "relative_humidity_925hPa", "relative_humidity_850hPa", "relative_humidity_700hPa",
    "cloud_cover_1000hPa", "cloud_cover_925hPa", "cloud_cover_850hPa", "cloud_cover_700hPa",
    "wind_speed_1000hPa", "wind_speed_925hPa", "wind_speed_850hPa", "wind_speed_700hPa",
    "wind_direction_1000hPa", "wind_direction_925hPa", "wind_direction_850hPa", "wind_direction_700hPa",
    "vertical_velocity_1000hPa", "vertical_velocity_925hPa", "vertical_velocity_850hPa", "vertical_velocity_700hPa",
    "geopotential_height_1000hPa", "geopotential_height_925hPa", "geopotential_height_850hPa", "geopotential_height_700hPa",
)

# Die sieben API-Modelle haben unterschiedliche native Vertikalniveaus.
# Deshalb werden keine pauschalen Höhen-/Druckfelder an jedes Modell gesendet.
PRESSURE_LEVEL_MODELS = {"aifs", "aladin", "gem", "gfs", "ukmo"}
PRESSURE_LEVEL_PATTERN = re.compile(r"_(?:1000|925|850|700)hPa$")

HEIGHT_LEVEL_CANDIDATES: dict[str, tuple[str, ...]] = {
    "aifs": (
        "wind_speed_100m", "wind_direction_100m",
    ),
    "dmi-harmonie": (
        "cloud_cover_2m",
        "temperature_50m", "temperature_100m", "temperature_150m", "temperature_250m",
        "wind_speed_50m", "wind_speed_100m", "wind_speed_150m",
        "wind_speed_250m", "wind_speed_350m", "wind_speed_450m",
        "wind_direction_50m", "wind_direction_100m", "wind_direction_150m",
        "wind_direction_250m", "wind_direction_350m", "wind_direction_450m",
    ),
    "gem": (
        "temperature_40m", "temperature_80m", "temperature_120m",
        "wind_speed_40m", "wind_speed_80m", "wind_speed_120m",
        "wind_direction_40m", "wind_direction_80m", "wind_direction_120m",
    ),
    "gfs": (
        "temperature_80m", "temperature_100m",
        "wind_speed_80m", "wind_direction_80m",
        "wind_speed_100m", "wind_direction_100m",
    ),
    "ifs": (
        "wind_speed_100m", "wind_direction_100m",
    ),
}


def hourly_candidates_for_model(model_name: str) -> tuple[str, ...]:
    """Liefert nur für das jeweilige Modell sinnvolle API-Felder."""
    height_fields = {
        field for field in HOURLY_CANDIDATES
        if field.startswith(("temperature_", "wind_speed_", "wind_direction_"))
        and (match := re.search(r"_(\d+)m$", field)) is not None
        and int(match.group(1)) > 10
    }
    height_fields.update(
        field
        for fields in HEIGHT_LEVEL_CANDIDATES.values()
        for field in fields
    )
    pressure_fields = {field for field in HOURLY_CANDIDATES if PRESSURE_LEVEL_PATTERN.search(field)}
    candidates = [
        field for field in HOURLY_CANDIDATES
        if field not in height_fields and field not in pressure_fields
    ]
    if model_name in PRESSURE_LEVEL_MODELS:
        candidates.extend(sorted(pressure_fields, key=HOURLY_CANDIDATES.index))
    candidates.extend(HEIGHT_LEVEL_CANDIDATES.get(model_name, ()))
    return tuple(dict.fromkeys(candidates))

SUM_VARIABLES = {
    "precipitation", "rain", "showers", "snowfall",
    "snowfall_water_equivalent", "evapotranspiration",
    "et0_fao_evapotranspiration", "runoff",
    "shortwave_radiation", "direct_radiation", "diffuse_radiation",
    "direct_normal_irradiance", "terrestrial_radiation",
}
INSTANT_RADIATION_VARIABLES = {
    "shortwave_radiation_instant", "direct_radiation_instant",
    "diffuse_radiation_instant",
}
PROBABILITY_VARIABLES = {
    "precipitation_probability", "rain_probability", "snowfall_probability",
    "freezing_rain_probability", "ice_pellets_probability", "thunderstorm_probability",
}
DIURNAL_SUMMARY_VARIABLES = (
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "wind_speed_10m", "wind_speed_40m", "wind_speed_50m", "wind_speed_80m",
    "wind_speed_100m", "wind_speed_120m", "wind_speed_150m", "wind_speed_180m",
    "wind_speed_200m", "wind_speed_250m", "wind_speed_350m", "wind_speed_450m",
    "wind_speed_1000hPa", "wind_speed_925hPa", "wind_speed_850hPa", "wind_speed_700hPa",
    "temperature_40m", "temperature_50m", "temperature_80m", "temperature_100m",
    "temperature_120m", "temperature_150m", "temperature_180m", "temperature_250m",
    "temperature_1000hPa", "temperature_925hPa", "temperature_850hPa", "temperature_700hPa",
    "dew_point_1000hPa", "dew_point_925hPa", "dew_point_850hPa", "dew_point_700hPa",
    "relative_humidity_1000hPa", "relative_humidity_925hPa", "relative_humidity_850hPa", "relative_humidity_700hPa",
    "cloud_cover_1000hPa", "cloud_cover_925hPa", "cloud_cover_850hPa", "cloud_cover_700hPa",
    "vertical_velocity_1000hPa", "vertical_velocity_925hPa", "vertical_velocity_850hPa", "vertical_velocity_700hPa",
    "cloud_cover_2m", "pressure_msl", "surface_pressure",
)
DIRECTION_VARIABLES = {
    "wind_direction_10m", "wind_direction_40m", "wind_direction_50m",
    "wind_direction_80m", "wind_direction_100m", "wind_direction_120m",
    "wind_direction_150m", "wind_direction_180m", "wind_direction_200m",
    "wind_direction_250m", "wind_direction_350m", "wind_direction_450m",
    "wind_direction_1000hPa", "wind_direction_925hPa", "wind_direction_850hPa", "wind_direction_700hPa",
}
MODE_VARIABLES = {"weather_code", "precipitation_type", "is_day"}
MEAN_ONLY_VARIABLES = {
    "surface_temperature", "total_column_integrated_water_vapour",
    "boundary_layer_height", "freezing_level_height", "convective_cloud_base",
    "convective_cloud_top", "updraft", "lifted_index",
    "soil_temperature_0cm", "soil_temperature_6cm", "soil_temperature_18cm",
    "soil_temperature_54cm", "soil_temperature_0_to_7cm", "soil_temperature_0_to_10cm",
    "soil_moisture_0_to_1cm", "soil_moisture_1_to_3cm", "soil_moisture_3_to_9cm",
    "soil_moisture_9_to_27cm", "soil_moisture_27_to_81cm",
    "soil_moisture_0_to_7cm", "soil_moisture_0_to_10cm",
    "temperature_40m", "temperature_50m", "temperature_80m", "temperature_100m",
    "temperature_120m", "temperature_150m", "temperature_180m", "temperature_250m",
    "cloud_cover_2m",
    "temperature_1000hPa", "temperature_925hPa", "temperature_850hPa", "temperature_700hPa",
    "dew_point_1000hPa", "dew_point_925hPa", "dew_point_850hPa", "dew_point_700hPa",
    "relative_humidity_1000hPa", "relative_humidity_925hPa", "relative_humidity_850hPa", "relative_humidity_700hPa",
    "cloud_cover_1000hPa", "cloud_cover_925hPa", "cloud_cover_850hPa", "cloud_cover_700hPa",
    "wind_speed_1000hPa", "wind_speed_925hPa", "wind_speed_850hPa", "wind_speed_700hPa",
    "vertical_velocity_1000hPa", "vertical_velocity_925hPa", "vertical_velocity_850hPa", "vertical_velocity_700hPa",
    "geopotential_height_1000hPa", "geopotential_height_925hPa", "geopotential_height_850hPa", "geopotential_height_700hPa",
}
PRESSURE_VARIABLES = {"pressure_msl", "surface_pressure"}
SNOW_DEPTH_VARIABLES = {"snow_depth", "snow_depth_water_equivalent"}

BASE_COLUMNS = [
    "model", "model_id", "run_datetime_utc", "forecast_date_utc",
    "station_id", "station_name", "bundesland",
    "station_latitude", "station_longitude", "station_elevation_m",
    "model_point_latitude", "model_point_longitude", "grid_distance_km",
    "forecast_lead_hours_to_12utc", "valid_timestamp_count",
    "night_utc_00_05_timestamp_count", "day_utc_12_17_timestamp_count",
    "interval_sum_timestamp_count", "interval_sum_coverage_hours",
    "time_coverage_hours", "day_coverage_fraction",
    "api_return_latitude", "api_return_longitude", "api_return_elevation_m",
]


def log(message: str) -> None:
    print(message, flush=True)


def parse_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number <= -999:
        return None
    return number


def read_csv(path: Path, delimiter: str | None = None) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.readline()
        if not sample:
            return []
        if delimiter is None:
            delimiter = max((",", ";", "\t", "|"), key=sample.count)
        handle.seek(0)
        return [
            {str(k).strip(): (v.strip() if isinstance(v, str) else "")
             for k, v in row.items() if k is not None}
            for row in csv.DictReader(handle, delimiter=delimiter)
        ]


def normalize_station_id(value: Any) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text.zfill(5) if re.fullmatch(r"\d{1,5}", text) else ""


def load_stations() -> list[dict[str, Any]]:
    if not STATION_FILE.is_file():
        raise FileNotFoundError(f"Zentrale Stationsliste fehlt: {STATION_FILE}")
    rows = read_csv(STATION_FILE, delimiter=",")
    required = {
        "station_id", "name", "bundesland", "latitude", "longitude", "stationshoehe"
    }
    if not rows:
        raise RuntimeError("Zentrale Stationsliste ist leer.")
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"In stations.csv fehlen Spalten: {sorted(missing)}")

    stations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        station_id = normalize_station_id(row.get("station_id"))
        lat = parse_float(row.get("latitude"))
        lon = parse_float(row.get("longitude"))
        if not station_id or lat is None or lon is None:
            continue
        if station_id in seen:
            raise ValueError(f"Doppelte station_id in stations.csv: {station_id}")
        seen.add(station_id)
        stations.append({
            "station_id": station_id,
            "station_name": row.get("name", "").strip(),
            "bundesland": row.get("bundesland", "").strip(),
            "station_latitude": lat,
            "station_longitude": lon,
            "station_elevation_m": parse_float(row.get("stationshoehe")),
        })

    if len(stations) != 448:
        log(f"HINWEIS: stations.csv enthält aktuell {len(stations)} gültige Stationen (erwartet waren zuletzt 448).")
    if not stations:
        raise RuntimeError("Keine gültigen Stationen in stations.csv gefunden.")
    log(f"JONAS-Stationsbasis: {len(stations)} Stationen geladen.")
    return stations


def load_model_locations(model_name: str, config: dict[str, Any], stations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if config["location_source"] == "station":
        return [
            {
                **station,
                "model_point_latitude": station["station_latitude"],
                "model_point_longitude": station["station_longitude"],
                "grid_distance_km": "",
            }
            for station in stations
        ]

    grid_path = GRID_DIR / str(config["grid_file"])
    if not grid_path.is_file():
        raise FileNotFoundError(f"Gitterpunktdatei für {model_name} fehlt: {grid_path}")
    grid_rows = read_csv(grid_path, delimiter=";")
    by_station = {normalize_station_id(row.get("station_id")): row for row in grid_rows}

    locations: list[dict[str, Any]] = []
    missing: list[str] = []
    for station in stations:
        grid = by_station.get(station["station_id"])
        if not grid:
            missing.append(station["station_id"])
            continue
        grid_lat = parse_float(grid.get("grid_latitude"))
        grid_lon = parse_float(grid.get("grid_longitude"))
        if grid_lat is None or grid_lon is None:
            missing.append(station["station_id"])
            continue
        locations.append({
            **station,
            "model_point_latitude": grid_lat,
            "model_point_longitude": grid_lon,
            "grid_distance_km": parse_float(grid.get("distance_km")),
        })

    if missing:
        log(f"WARNUNG {model_name}: {len(missing)} Stationen ohne gültige Gitterzuordnung; Beispiele: {', '.join(missing[:8])}")
    mapping_fraction = len(locations) / len(stations) if stations else 0.0
    if mapping_fraction < 0.95:
        raise RuntimeError(
            f"{model_name}: nur {len(locations)}/{len(stations)} Stationen haben eine Gitterzuordnung "
            f"({mapping_fraction:.1%}); Mindestabdeckung 95 %."
        )
    if not locations:
        raise RuntimeError(f"Für {model_name} wurde kein einziger Gitterpunkt gefunden.")
    log(f"{model_name}: {len(locations)} Stations-/Gitterpunktzuordnungen geladen.")
    return locations


def make_params(
    model_id: str,
    run_string: str,
    locations: list[dict[str, Any]],
    forecast_days: int,
    hourly: list[str],
    config: dict[str, Any],
) -> dict[str, str | int]:
    params: dict[str, str | int] = {
        "latitude": ",".join(f"{float(x['model_point_latitude']):.8f}" for x in locations),
        "longitude": ",".join(f"{float(x['model_point_longitude']):.8f}" for x in locations),
        "models": model_id,
        "run": run_string,
        "timezone": "UTC",
        "timeformat": "iso8601",
        "forecast_days": forecast_days,
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "hourly": ",".join(hourly),
    }
    if config.get("nearest"):
        params["cell_selection"] = "nearest"
        params["elevation"] = "nan"
    return params


def get_response(params: dict[str, Any], context: str) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(API_URL, params=params, timeout=TIMEOUT)
            if response.status_code >= 500 or response.status_code in {408, 429}:
                raise requests.HTTPError(
                    f"HTTP {response.status_code}: {response.text[:500]}", response=response
                )
            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                wait_seconds = min(2 ** attempt, 8)
                log(f"WARNUNG {context}: Versuch {attempt}/{MAX_RETRIES} fehlgeschlagen: {exc}; warte {wait_seconds}s.")
                time.sleep(wait_seconds)
    raise RuntimeError(f"{context}: API-Anfrage nach {MAX_RETRIES} Versuchen fehlgeschlagen: {last_error}") from last_error


def decode_api_json(response: requests.Response, context: str) -> Any:
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(f"{context}: Open-Meteo lieferte kein gültiges JSON: {response.text[:500]}") from exc
    if response.status_code >= 400:
        reason = payload.get("reason", response.text[:1000]) if isinstance(payload, dict) else response.text[:1000]
        raise RuntimeError(f"{context}: HTTP {response.status_code}: {reason}")
    if isinstance(payload, dict) and payload.get("error"):
        raise RuntimeError(f"{context}: {payload.get('reason', 'Unbekannter Open-Meteo-Fehler')}")
    return payload


def payload_locations(payload: Any, expected_count: int, context: str) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        if expected_count != 1:
            raise RuntimeError(f"{context}: API lieferte ein Einzelobjekt für {expected_count} angefragte Orte.")
        return [payload]
    if isinstance(payload, list):
        if len(payload) != expected_count:
            raise RuntimeError(f"{context}: API lieferte {len(payload)} Orte statt {expected_count}.")
        if not all(isinstance(item, dict) for item in payload):
            raise RuntimeError(f"{context}: Ungültige Mehr-Orte-Antwort der API.")
        return payload
    raise RuntimeError(f"{context}: Unerwarteter Antworttyp {type(payload).__name__}.")


def probe_run(model_name: str, config: dict[str, Any], sample: dict[str, Any], candidate: datetime) -> bool:
    run_string = candidate.strftime("%Y-%m-%dT%H:%M")
    params = make_params(
        str(config["model_id"]), run_string, [sample], 1, ["temperature_2m"], config
    )
    response = get_response(params, f"{model_name} Laufprüfung {run_string}")
    if response.status_code >= 400:
        try:
            payload = response.json()
            reason = str(payload.get("reason", response.text[:500])) if isinstance(payload, dict) else response.text[:500]
        except ValueError:
            reason = response.text[:500]
        log(f"{model_name}: Lauf {run_string} nicht verfügbar: {reason}")
        return False
    try:
        payload = response.json()
    except ValueError:
        return False
    items = payload_locations(payload, 1, f"{model_name} Laufprüfung")
    hourly = items[0].get("hourly") or {}
    return bool(hourly.get("time")) and bool(hourly.get("temperature_2m"))


def candidate_runs(model_name: str, config: dict[str, Any], now: datetime) -> list[datetime]:
    candidates: list[datetime] = []
    if config.get("metadata_run"):
        metadata_url = f"https://api.open-meteo.com/data/{config['model_id']}/static/meta.json"
        try:
            meta_response = requests.get(metadata_url, timeout=TIMEOUT)
            meta_response.raise_for_status()
            metadata = meta_response.json()
            latest = datetime.fromtimestamp(
                float(metadata["last_run_initialisation_time"]), tz=timezone.utc
            ).replace(minute=0, second=0, microsecond=0)
            available = datetime.fromtimestamp(
                float(metadata["last_run_availability_time"]), tz=timezone.utc
            )
            first_offset = 0 if now >= available + timedelta(minutes=10) else 1
            for offset in range(first_offset, RUN_LOOKBACK_DAYS * 24 // 6 + 1):
                candidates.append(latest - timedelta(hours=offset * 6))
            log(f"{model_name}: Metadaten melden Lauf {latest:%Y-%m-%dT%H:%M} UTC; Verfügbarkeit {available:%Y-%m-%dT%H:%M:%S} UTC.")
        except (requests.RequestException, ValueError, KeyError, TypeError, OverflowError) as exc:
            log(f"WARNUNG {model_name}: Metadaten nicht verwendbar ({exc}); suche über die regulären 6-Stunden-Zyklen.")

    if not candidates:
        current_hour = now.replace(minute=0, second=0, microsecond=0)
        for day_offset in range(RUN_LOOKBACK_DAYS + 1):
            run_date = (current_hour - timedelta(days=day_offset)).date()
            for run_hour in config["run_hours"]:
                candidate = datetime(run_date.year, run_date.month, run_date.day, int(run_hour), tzinfo=timezone.utc)
                if candidate <= current_hour:
                    candidates.append(candidate)

    return sorted(set(candidates), reverse=True)


def find_latest_available_run(model_name: str, config: dict[str, Any], sample: dict[str, Any]) -> datetime:
    now = datetime.now(timezone.utc)
    for candidate in candidate_runs(model_name, config, now):
        if probe_run(model_name, config, sample, candidate):
            log(f"{model_name}: verwende letzten verfügbaren vollständigen Lauf {candidate:%Y-%m-%dT%H:%M} UTC.")
            return candidate
    raise RuntimeError(f"{model_name}: kein verfügbarer Modelllauf innerhalb der letzten {RUN_LOOKBACK_DAYS} Tage gefunden.")


def is_hourly_parameter_error(response: requests.Response) -> bool:
    try:
        payload = response.json()
        reason = str(payload.get("reason", "")) if isinstance(payload, dict) else ""
    except ValueError:
        reason = response.text
    text = (reason + " " + response.text).casefold()
    return response.status_code == 400 and any(token in text for token in (
        "hourly", "invalid parameter", "not a valid", "valid values", "unsupported variable", "unknown variable"
    ))


def discover_supported_variables(
    model_name: str,
    config: dict[str, Any],
    run: datetime,
    sample: dict[str, Any],
    candidate_fields: tuple[str, ...] | None = None,
) -> tuple[list[str], dict[str, str]]:
    candidate_fields = tuple(candidate_fields or hourly_candidates_for_model(model_name))
    run_string = run.strftime("%Y-%m-%dT%H:%M")
    supported: list[str] = []
    unsupported: list[str] = []
    probe_units: dict[str, str] = {}

    def test_group(group: list[str]) -> None:
        if not group:
            return
        params = make_params(str(config["model_id"]), run_string, [sample], 1, group, config)
        response = get_response(params, f"{model_name} Feldprüfung")
        if response.status_code < 400:
            try:
                payload = response.json()
                items = payload_locations(payload, 1, f"{model_name} Feldprüfung")
                hourly = items[0].get("hourly") or {}
                if hourly.get("time"):
                    accepted = [field for field in group if field in hourly]
                    supported.extend(accepted)
                    units = items[0].get("hourly_units") or {}
                    for field in accepted:
                        if field in units:
                            probe_units[field] = str(units[field])
                    # Wenn ein Feld trotz erfolgreicher HTTP-Antwort nicht in hourly
                    # enthalten ist, wird es ausdrücklich als nicht verfügbar markiert.
                    unsupported.extend(field for field in group if field not in accepted)
                    return
            except (ValueError, RuntimeError, TypeError):
                pass
        if response.status_code == 400 and is_hourly_parameter_error(response):
            if len(group) == 1:
                unsupported.extend(group)
                log(f"{model_name}: API-Feld nicht unterstützt: {group[0]}.")
                return
            middle = len(group) // 2
            test_group(group[:middle])
            test_group(group[middle:])
            return
        reason = response.text[:1000]
        try:
            payload = response.json()
            if isinstance(payload, dict):
                reason = str(payload.get("reason", reason))
        except ValueError:
            pass
        raise RuntimeError(f"{model_name}: Feldprüfung fehlgeschlagen (HTTP {response.status_code}): {reason}")

    test_group(list(candidate_fields))
    # Reihenfolge aus der modellspezifischen Kandidatenliste beibehalten; doppelte Treffer vermeiden.
    supported = [field for field in candidate_fields if field in set(supported)]
    unsupported = [field for field in candidate_fields if field in set(unsupported)]
    if not supported:
        raise RuntimeError(f"{model_name}: die API hat keines der angefragten Zusatzfelder zurückgegeben.")
    return supported, probe_units


def parse_timestamp(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def clean_series(values: Any, expected_length: int) -> list[float | None]:
    if not isinstance(values, list):
        return [None] * expected_length
    return [parse_float(values[i]) if i < len(values) else None for i in range(expected_length)]


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def wind_vector_mean(speed_values: list[float | None], direction_values: list[float | None]) -> tuple[float | None, float | None, float | None, float | None]:
    pairs = [
        (speed, direction)
        for speed, direction in zip(speed_values, direction_values)
        if speed is not None and direction is not None and speed >= 0
    ]
    if not pairs:
        return None, None, None, None
    u_values = [-speed * math.sin(math.radians(direction)) for speed, direction in pairs]
    v_values = [-speed * math.cos(math.radians(direction)) for speed, direction in pairs]
    u_mean = mean(u_values)
    v_mean = mean(v_values)
    if u_mean is None or v_mean is None:
        return None, None, None, None
    vector_speed = math.hypot(u_mean, v_mean)
    direction = (math.degrees(math.atan2(-u_mean, -v_mean)) + 360.0) % 360.0
    return u_mean, v_mean, vector_speed, direction


def add_value(row: dict[str, Any], key: str, value: float | None) -> None:
    if value is not None and math.isfinite(value):
        row[key] = round(value, 4)


def infer_time_step_hours(timestamps: list[datetime]) -> float:
    """Ermittelt den typischen Modell-Zeitschritt, maximal sechs Stunden."""
    unique_times = sorted(set(timestamps))
    if len(unique_times) < 2:
        return 1.0
    deltas = [
        (right - left).total_seconds() / 3600.0
        for left, right in zip(unique_times[:-1], unique_times[1:])
        if (right - left).total_seconds() > 0
    ]
    if not deltas:
        return 1.0
    delta_counts = Counter(round(delta, 3) for delta in deltas)
    most_common_count = max(delta_counts.values())
    step_hours = min(
        delta for delta, count in delta_counts.items()
        if count == most_common_count
    )
    return min(6.0, max(1.0, step_hours))


def estimate_time_coverage(timestamps: list[datetime]) -> float:
    unique_times = sorted(set(timestamps))
    if not unique_times:
        return 0.0
    if len(unique_times) == 1:
        return 1.0

    # Den tatsächlich wechselnden Modell-Zeitschritt berücksichtigen
    # (beispielsweise IFS: stündlich, später 3- und 6-stündlich). Große
    # Einzelabstände werden auf höchstens 6 h begrenzt, damit eine Datenlücke
    # nicht unbegrenzt als abgedeckte Zeit gewertet wird.
    deltas = [
        max(0.0, (right - left).total_seconds() / 3600.0)
        for left, right in zip(unique_times[:-1], unique_times[1:])
    ]
    covered = sum(min(6.0, max(0.0, delta)) for delta in deltas)
    tail_step = deltas[-1] if deltas and deltas[-1] > 0 else 1.0
    return min(24.0, covered + min(6.0, max(1.0, tail_step)))


def aggregate_day(
    model_name: str,
    model_id: str,
    run: datetime,
    location: dict[str, Any],
    api_item: dict[str, Any],
) -> list[dict[str, Any]]:
    hourly = api_item.get("hourly") or {}
    times_raw = hourly.get("time") or []
    times = [parse_timestamp(value) for value in times_raw]
    if not times or not any(times):
        return []
    valid_indices = [(index, timestamp) for index, timestamp in enumerate(times) if timestamp is not None]
    if not valid_indices:
        return []
    fields = [key for key, value in hourly.items() if key != "time" and isinstance(value, list)]
    series = {field: clean_series(hourly.get(field), len(times)) for field in fields}
    grouped: dict[date, list[int]] = defaultdict(list)
    interval_grouped: dict[date, list[int]] = defaultdict(list)
    interval_duration_by_index: dict[int, float] = {}
    previous_timestamp = run
    for index, timestamp in valid_indices:
        grouped[timestamp.date()].append(index)
        # Intervallwerte beziehen sich auf den vorangegangenen Modellschritt.
        # Der Abstand wird je Zeitstempel ermittelt, damit auch Modelle mit
        # wechselnder Auflösung (z. B. 1 h -> 3 h -> 6 h) richtig verarbeitet
        # werden. Sehr große Lücken werden nicht als ein langer Messschritt
        # gewertet.
        duration_hours = (timestamp - previous_timestamp).total_seconds() / 3600.0
        if duration_hours <= 0:
            duration_hours = 1.0
        duration_hours = min(6.0, max(1.0, duration_hours))
        if timestamp > run:
            interval_grouped[(timestamp - timedelta(seconds=1)).date()].append(index)
            interval_duration_by_index[index] = duration_hours
        previous_timestamp = timestamp

    output_rows: list[dict[str, Any]] = []
    api_lat = parse_float(api_item.get("latitude"))
    api_lon = parse_float(api_item.get("longitude"))
    api_elevation = parse_float(api_item.get("elevation"))
    run_string = run.strftime("%Y-%m-%dT%H:%M:%SZ")

    all_forecast_dates = sorted(set(grouped) | set(interval_grouped))
    for forecast_date in all_forecast_dates:
        indices = grouped.get(forecast_date, [])
        interval_indices = interval_grouped.get(forecast_date, [])
        day_times = [times[index] for index in indices if times[index] is not None]
        interval_times = [times[index] for index in interval_indices if times[index] is not None]
        unique_times = sorted(set(day_times))
        unique_interval_times = sorted(set(interval_times))
        coverage_hours = estimate_time_coverage(unique_times)
        interval_coverage_hours = min(
            24.0,
            sum(interval_duration_by_index.get(index, 0.0) for index in interval_indices),
        )

        lead_midpoint = datetime(forecast_date.year, forecast_date.month, forecast_date.day, 12, tzinfo=timezone.utc)
        lead_hours = (lead_midpoint - run).total_seconds() / 3600.0
        row: dict[str, Any] = {
            "model": model_name,
            "model_id": model_id,
            "run_datetime_utc": run_string,
            "forecast_date_utc": forecast_date.isoformat(),
            "station_id": location["station_id"],
            "station_name": location["station_name"],
            "bundesland": location["bundesland"],
            "station_latitude": location["station_latitude"],
            "station_longitude": location["station_longitude"],
            "station_elevation_m": location.get("station_elevation_m", ""),
            "model_point_latitude": location["model_point_latitude"],
            "model_point_longitude": location["model_point_longitude"],
            "grid_distance_km": location.get("grid_distance_km", ""),
            "forecast_lead_hours_to_12utc": round(lead_hours, 2),
            "valid_timestamp_count": len(unique_times),
            "night_utc_00_05_timestamp_count": sum(1 for index in indices if 0 <= times[index].hour < 6),
            "day_utc_12_17_timestamp_count": sum(1 for index in indices if 12 <= times[index].hour < 18),
            "interval_sum_timestamp_count": len(unique_interval_times),
            "interval_sum_coverage_hours": round(interval_coverage_hours, 2),
            "time_coverage_hours": round(coverage_hours, 2),
            "day_coverage_fraction": round(coverage_hours / 24.0, 4),
            "api_return_latitude": api_lat if api_lat is not None else "",
            "api_return_longitude": api_lon if api_lon is not None else "",
            "api_return_elevation_m": api_elevation if api_elevation is not None else "",
        }

        for field in fields:
            value_indices = interval_indices if field in SUM_VARIABLES else indices
            values = [series[field][index] for index in value_indices if index < len(series[field])]
            numeric = [value for value in values if value is not None]
            if not numeric:
                continue
            # Die zeitliche Abdeckung gilt je Feld separat. So kann JONAS später
            # unterscheiden, ob ein Tagesmittel auf fast allen Stunden oder
            # nur auf wenigen verfügbaren Modellwerten beruht.
            if values:
                add_value(row, f"{field}_valid_fraction", len(numeric) / len(values))

            if field in SUM_VARIABLES:
                # Die normalen Strahlungsfelder sind über die vergangene
                # Stunde bzw. Modellintervall gemittelte Leistungen (W/m²).
                # Für die Energie wird mit dem erkannten Zeitintervall
                # multipliziert; Niederschlag, Schnee, Abfluss und ET₀ sind
                # bereits Intervallsummen und werden unverändert addiert.
                total = sum(numeric)
                if field in {
                    "shortwave_radiation", "direct_radiation", "diffuse_radiation",
                    "direct_normal_irradiance",
                    "terrestrial_radiation",
                }:
                    radiation_energy = sum(
                        series[field][index] * interval_duration_by_index.get(index, 1.0)
                        for index in value_indices
                        if index < len(series[field]) and series[field][index] is not None
                    )
                    add_value(row, f"{field}_sum_wh_m2", radiation_energy)
                else:
                    add_value(row, f"{field}_sum", total)
                continue

            if field in INSTANT_RADIATION_VARIABLES:
                # Instant-Strahlung bezieht sich auf den jeweiligen Zeitpunkt
                # und darf nicht wie eine vergangene Stundenmittelung summiert
                # werden.
                suffix = field.removesuffix("_instant")
                add_value(row, f"{suffix}_instant_mean_w_m2", mean(numeric))
                add_value(row, f"{suffix}_instant_max_w_m2", max(numeric))
                continue

            if field in MODE_VARIABLES:
                counts = Counter(int(round(value)) for value in numeric)
                most_common = counts.most_common()
                if most_common:
                    row[f"{field}_mode"] = most_common[0][0]
                continue

            if field in DIRECTION_VARIABLES:
                continue

            if field in PROBABILITY_VARIABLES:
                add_value(row, f"{field}_mean_pct", mean(numeric))
                add_value(row, f"{field}_max_pct", max(numeric))
            elif field == "visibility":
                add_value(row, f"{field}_mean_m", mean(numeric))
                add_value(row, f"{field}_min_m", min(numeric))
            elif field in PRESSURE_VARIABLES:
                add_value(row, f"{field}_mean_hpa", mean(numeric))
                add_value(row, f"{field}_min_hpa", min(numeric))
                add_value(row, f"{field}_max_hpa", max(numeric))
                if len(numeric) >= 2:
                    add_value(row, f"{field}_change_hpa", numeric[-1] - numeric[0])
            elif field in SNOW_DEPTH_VARIABLES:
                suffix = "m" if field == "snow_depth" else "mm_water_equivalent"
                add_value(row, f"{field}_mean_{suffix}", mean(numeric))
                add_value(row, f"{field}_max_{suffix}", max(numeric))
                add_value(row, f"{field}_end_{suffix}", numeric[-1])
            elif field == "cape":
                add_value(row, "cape_mean_j_kg", mean(numeric))
                add_value(row, "cape_max_j_kg", max(numeric))
            elif field == "convective_inhibition":
                add_value(row, "convective_inhibition_mean_j_kg", mean(numeric))
                add_value(row, "convective_inhibition_min_j_kg", min(numeric))
            elif field == "vapour_pressure_deficit":
                add_value(row, "vapour_pressure_deficit_mean_kpa", mean(numeric))
                add_value(row, "vapour_pressure_deficit_max_kpa", max(numeric))
            elif field in MEAN_ONLY_VARIABLES:
                add_value(row, f"{field}_mean", mean(numeric))
            else:
                add_value(row, f"{field}_mean", mean(numeric))
                add_value(row, f"{field}_min", min(numeric))
                add_value(row, f"{field}_max", max(numeric))

        # Zusätzlich getrennte Nacht- und Tageszeitfenster, damit z. B.
        # nächtliche Ausstrahlung, Feuchteanreicherung und bodennahe
        # Inversionen nicht im vollen Tagesmittel verschwinden.
        night_indices = [index for index in indices if 0 <= times[index].hour < 6]
        day_indices = [index for index in indices if 12 <= times[index].hour < 18]
        for field in DIURNAL_SUMMARY_VARIABLES:
            if field not in series:
                continue
            night_values = [series[field][index] for index in night_indices if series[field][index] is not None]
            day_values = [series[field][index] for index in day_indices if series[field][index] is not None]
            add_value(row, f"{field}_night_utc_00_05_mean", mean(night_values))
            add_value(row, f"{field}_day_utc_12_17_mean", mean(day_values))

        if "temperature_2m" in series:
            for temperature_field in sorted(
                field for field in series
                if re.fullmatch(r"temperature_\d+m", field)
            ):
                inversion_differences = [
                    series[temperature_field][index] - series["temperature_2m"][index]
                    for index in night_indices
                    if series[temperature_field][index] is not None
                    and series["temperature_2m"][index] is not None
                ]
                height = temperature_field.removeprefix("temperature_")
                add_value(
                    row,
                    f"temperature_{height}_minus_2m_night_mean_c",
                    mean(inversion_differences),
                )

        if "temperature_2m" in series and "dew_point_2m" in series:
            dewpoint_depressions = [
                series["temperature_2m"][index] - series["dew_point_2m"][index]
                for index in night_indices
                if series["temperature_2m"][index] is not None
                and series["dew_point_2m"][index] is not None
            ]
            add_value(row, "dewpoint_depression_2m_night_mean_c", mean(dewpoint_depressions))

        # Windrichtung wird als vektorielle Mittelrichtung berechnet; eine
        # arithmetische Mittelung von 350° und 10° wäre meteorologisch falsch.
        for direction_field in DIRECTION_VARIABLES:
            if direction_field not in series:
                continue
            height = direction_field.removeprefix("wind_direction_")
            speed_field = f"wind_speed_{height}"
            if speed_field not in series:
                continue
            speed_values = [series[speed_field][index] for index in indices]
            direction_values = [series[direction_field][index] for index in indices]
            u_mean, v_mean, vector_speed, direction_mean = wind_vector_mean(speed_values, direction_values)
            add_value(row, f"wind_{height}_u_mean_ms", u_mean)
            add_value(row, f"wind_{height}_v_mean_ms", v_mean)
            add_value(row, f"wind_{height}_vector_speed_mean_ms", vector_speed)
            add_value(row, f"wind_{height}_direction_mean_deg", direction_mean)

            for period_name, period_indices in (
                ("night_utc_00_05", night_indices),
                ("day_utc_12_17", day_indices),
            ):
                period_speed = [series[speed_field][index] for index in period_indices]
                period_direction = [series[direction_field][index] for index in period_indices]
                _, _, period_vector_speed, period_direction_mean = wind_vector_mean(
                    period_speed, period_direction
                )
                add_value(row, f"wind_{height}_{period_name}_vector_speed_mean_ms", period_vector_speed)
                add_value(row, f"wind_{height}_{period_name}_direction_mean_deg", period_direction_mean)

        # Keine leeren Stations-/Tageszeilen archivieren: Eine Zeitachse ohne
        # irgendeinen numerischen Prognosewert ist keine verwertbare Vorhersage.
        if any(key not in BASE_COLUMNS for key in row):
            output_rows.append(row)

    return output_rows


def batch_locations(locations: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [locations[i:i + batch_size] for i in range(0, len(locations), batch_size)]


def fetch_one_batch(
    model_name: str,
    config: dict[str, Any],
    run: datetime,
    variables: list[str],
    batch: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    run_string = run.strftime("%Y-%m-%dT%H:%M")
    params = make_params(str(config["model_id"]), run_string, batch, int(config["forecast_days"]), variables, config)
    response = get_response(params, f"{model_name} Batch ({len(batch)} Orte)")

    if response.status_code >= 400:
        try:
            payload = response.json()
            reason = str(payload.get("reason", response.text[:800])) if isinstance(payload, dict) else response.text[:800]
        except ValueError:
            reason = response.text[:800]
        reason_lower = reason.casefold()
        if len(batch) > 1 and any(token in reason_lower for token in (
            "no data is available for this location", "location is outside", "no data available for this location"
        )):
            middle = len(batch) // 2
            log(f"{model_name}: Batch mit {len(batch)} Orten enthält nicht abgedeckte Punkte; teile den Batch zur Isolierung.")
            left_rows, left_missing = fetch_one_batch(model_name, config, run, variables, batch[:middle])
            right_rows, right_missing = fetch_one_batch(model_name, config, run, variables, batch[middle:])
            return left_rows + right_rows, left_missing + right_missing
        if len(batch) == 1 and any(token in reason_lower for token in (
            "no data is available for this location", "location is outside", "no data available for this location"
        )):
            station_id = str(batch[0]["station_id"])
            log(f"WARNUNG {model_name}: kein Datenpunkt für Station {station_id} ({batch[0]['station_name']}).")
            return [], [station_id]
        raise RuntimeError(f"{model_name} Batch fehlgeschlagen (HTTP {response.status_code}): {reason}")

    payload = decode_api_json(response, f"{model_name} Batch")
    items = payload_locations(payload, len(batch), f"{model_name} Batch")
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for location, item in zip(batch, items):
        hourly = item.get("hourly") or {}
        if not hourly.get("time"):
            missing.append(str(location["station_id"]))
            continue
        rows.extend(aggregate_day(model_name, str(config["model_id"]), run, location, item))
    return rows, missing


def collect_model(model_name: str, config: dict[str, Any], stations: list[dict[str, Any]]) -> dict[str, Any]:
    log("\n" + "=" * 68)
    log(f"JONAS-Zusatzfelder: {model_name.upper()} ({config['model_id']})")
    locations = load_model_locations(model_name, config, stations)
    run = find_latest_available_run(model_name, config, locations[0])
    candidate_fields = hourly_candidates_for_model(model_name)
    supported, probe_units = discover_supported_variables(
        model_name, config, run, locations[0], candidate_fields
    )

    if "temperature_2m" not in supported:
        raise RuntimeError(f"{model_name}: die API liefert kein erforderliches Kernfeld temperature_2m.")
    unsupported = [field for field in candidate_fields if field not in supported]
    log(
        f"{model_name}: {len(supported)} Zusatzfelder unterstützt, "
        f"{len(unsupported)} nicht verfügbar. Unterstützt: {', '.join(supported)}"
    )
    batches = batch_locations(locations, BATCH_SIZE)
    rows: list[dict[str, Any]] = []
    missing_station_ids: set[str] = set()
    log(f"{model_name}: Lauf {run:%Y-%m-%d %H:%M} UTC; {len(locations)} Orte in {len(batches)} Batches; Vorhersagehorizont {config['forecast_days']} Tage.")

    # Pro Modell maximal vier gleichzeitig laufende HTTP-Anfragen. Eine
    # fehlerhafte Einzelstation kann einen Batch nicht komplett verhindern.
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {
            executor.submit(fetch_one_batch, model_name, config, run, supported, batch): batch
            for batch in batches
        }
        completed = 0
        for future in as_completed(future_map):
            batch = future_map[future]
            batch_rows, missing = future.result()
            rows.extend(batch_rows)
            missing_station_ids.update(missing)
            completed += 1
            log(f"{model_name}: Batch {completed}/{len(batches)} abgeschlossen ({len(batch)} Orte, {len(batch_rows)} Tageszeilen).")

    if not rows:
        raise RuntimeError(f"{model_name}: keine Stations-/Tageswerte empfangen.")

    inventory_station_ids = {str(station["station_id"]) for station in stations}
    mapped_station_ids = {str(location["station_id"]) for location in locations}
    station_ids_with_data = sorted({str(row["station_id"]) for row in rows})
    station_coverage = len(station_ids_with_data) / len(inventory_station_ids) if inventory_station_ids else 0.0
    station_ids_with_temperature = sorted({
        str(row["station_id"])
        for row in rows
        if parse_float(row.get("temperature_2m_mean")) is not None
    })
    temperature_coverage = len(station_ids_with_temperature) / len(inventory_station_ids) if inventory_station_ids else 0.0
    if station_coverage < MIN_STATION_COVERAGE_FRACTION:
        raise RuntimeError(
            f"{model_name}: nur {len(station_ids_with_data)}/{len(inventory_station_ids)} Stationen mit Zusatzwerten "
            f"({station_coverage:.1%}); Mindestabdeckung {MIN_STATION_COVERAGE_FRACTION:.0%}. "
            "Das Teilarchiv wird deshalb nicht als erfolgreich gespeichert."
        )
    if temperature_coverage < MIN_STATION_COVERAGE_FRACTION:
        raise RuntimeError(
            f"{model_name}: nur {len(station_ids_with_temperature)}/{len(inventory_station_ids)} Stationen mit "
            f"temperature_2m ({temperature_coverage:.1%}); Mindestabdeckung "
            f"{MIN_STATION_COVERAGE_FRACTION:.0%}."
        )

    written_files, inserted_rows = write_run_archive(model_name, run, rows)
    missing_station_ids.update(inventory_station_ids - set(station_ids_with_data))
    archive_size_bytes = 0
    for archive_file in written_files:
        archive_path = Path(archive_file)
        if not archive_path.is_absolute():
            archive_path = REPO_ROOT / archive_path
        if not archive_path.is_file():
            raise FileNotFoundError(f"{model_name}: geschriebenes Laufarchiv fehlt: {archive_path}")
        archive_size_bytes += archive_path.stat().st_size
    log(f"{model_name}: komprimierte Laufarchivgröße {archive_size_bytes / (1024 * 1024):.2f} MiB.")

    return {
        "status": "success",
        "model_id": config["model_id"],
        "run_datetime_utc": run.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_days_requested": config["forecast_days"],
        "stations_in_inventory": len(inventory_station_ids),
        "stations_requested": len(locations),
        "grid_mapping_coverage_fraction": round(len(mapped_station_ids) / len(inventory_station_ids), 4) if inventory_station_ids else 0.0,
        "stations_with_data": len(station_ids_with_data),
        "station_coverage_fraction": round(station_coverage, 4),
        "stations_with_temperature_2m": len(station_ids_with_temperature),
        "temperature_2m_station_coverage_fraction": round(temperature_coverage, 4),
        "archive_size_bytes": archive_size_bytes,
        "stations_without_data": sorted(missing_station_ids),
        "supported_hourly_variables": supported,
        "candidate_hourly_variables": list(candidate_fields),
        "unsupported_hourly_variables": [field for field in candidate_fields if field not in supported],
        "hourly_units_from_probe": probe_units,
        "daily_rows_received": len(rows),
        "daily_rows_written_or_updated": inserted_rows,
        "archive_files": written_files,
        "batch_size": BATCH_SIZE,
    }


def read_existing_archive(path: Path) -> tuple[list[str], dict[tuple[str, str, str], dict[str, str]]]:
    if not path.is_file():
        return [], {}
    rows: dict[tuple[str, str, str], dict[str, str]] = {}
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            key = (
                str(row.get("run_datetime_utc", "")),
                str(row.get("station_id", "")),
                str(row.get("forecast_date_utc", "")),
            )
            if all(key):
                rows[key] = row
    return fieldnames, rows


def write_gzip_csv_atomic(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with gzip.open(temp_path, "wt", encoding="utf-8", newline="", compresslevel=9) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, path)
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_run_archive(
    model_name: str,
    run: datetime,
    rows: list[dict[str, Any]],
    output_dir: Path | None = None,
) -> tuple[list[str], int]:
    """Schreibt einen Modelllauf in eine eigene Datei statt eine Monatsdatei täglich umzubauen."""
    if not rows:
        raise ValueError(f"{model_name}: leeres Modelllauf-Archiv wird nicht geschrieben.")

    archive_root = output_dir if output_dir is not None else OUTPUT_DIR
    run_key = run.strftime("%Y%m%d_%H00Z")
    path = archive_root / model_name / f"{model_name}_{run_key}.csv.gz"
    expected_run_string = run.strftime("%Y-%m-%dT%H:%M:%SZ")
    for row in rows:
        if str(row.get("run_datetime_utc", "")) != expected_run_string:
            raise ValueError(
                f"{model_name}: Zeile gehört zu {row.get('run_datetime_utc')}, "
                f"nicht zum Archivlauf {expected_run_string}."
            )
    old_fields, old_rows = read_existing_archive(path)
    if any(key[0] != expected_run_string for key in old_rows):
        raise RuntimeError(f"{model_name}: vorhandene Datei {path.name} enthält einen anderen Modelllauf.")
    merged = dict(old_rows)
    inserted_or_updated = 0
    for row in rows:
        key = (
            str(row["run_datetime_utc"]),
            str(row["station_id"]),
            str(row["forecast_date_utc"]),
        )
        merged[key] = {str(k): ("" if v is None else str(v)) for k, v in row.items()}
        inserted_or_updated += 1

    fieldnames = list(BASE_COLUMNS)
    # Auch Spalten erhalten, die bei einem erneuten Lauf vollständig leer
    # sind, aber im vorhandenen Archiv bereits Werte enthielten.
    extra_field_set = set(old_fields)
    extra_field_set.update(
        field
        for row in merged.values()
        for field in row
    )
    fieldnames.extend(sorted(field for field in extra_field_set if field not in fieldnames))
    ordered_rows = [merged[key] for key in sorted(merged, key=lambda x: (x[0], x[2], x[1]))]
    write_gzip_csv_atomic(path, fieldnames, ordered_rows)

    try:
        relative_path = path.relative_to(REPO_ROOT)
    except ValueError:
        relative_path = path
    archive_path = str(relative_path).replace("\\", "/")
    log(f"{model_name}: {path.name}: {len(ordered_rows)} Zeilen für diesen Modelllauf archiviert ({inserted_or_updated} neu/aktualisiert).")
    return [archive_path], inserted_or_updated


def write_manifest(
    results: dict[str, Any],
    started_utc: datetime,
    finished_utc: datetime,
    selected_models: list[str],
    failures: dict[str, str],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / "manifest.json"
    previous: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
    old_models = previous.get("models", {}) if isinstance(previous.get("models", {}), dict) else {}
    for model_name, result in results.items():
        if result.get("status") == "failed":
            previous_model = old_models.get(model_name, {})
            if not isinstance(previous_model, dict):
                previous_model = {}
            previous_model.update({
                "status": "failed",
                "last_error": result.get("error", "Unbekannter Fehler"),
                "last_attempt_at_utc": finished_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            })
            old_models[model_name] = previous_model
        else:
            previous_model = old_models.get(model_name, {})
            if not isinstance(previous_model, dict):
                previous_model = {}
            previous_history = previous_model.get("archive_history", [])
            history_by_name: dict[str, dict[str, Any]] = {}
            if isinstance(previous_history, list):
                for item in previous_history:
                    if not isinstance(item, dict):
                        continue
                    asset_name = str(item.get("archive_asset_name", "")).strip()
                    if asset_name:
                        history_by_name[asset_name] = dict(item)

            current_archive_files = [str(value) for value in result.get("archive_files", [])]
            for archive_file in current_archive_files:
                asset_name = Path(archive_file).name
                history_item = history_by_name.get(asset_name, {})
                history_item.update({
                    "run_datetime_utc": result.get("run_datetime_utc", ""),
                    "archive_asset_name": asset_name,
                    "archive_local_path": archive_file,
                    "archive_size_bytes": result.get("archive_size_bytes", 0),
                })
                history_by_name[asset_name] = history_item

            successful_result = dict(result)
            successful_result["archive_history"] = sorted(
                history_by_name.values(),
                key=lambda item: (str(item.get("run_datetime_utc", "")), str(item.get("archive_asset_name", ""))),
            )
            successful_result["last_successful_run_datetime_utc"] = result.get("run_datetime_utc", "")
            successful_result["last_attempt_at_utc"] = finished_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            old_models[model_name] = successful_result

    manifest = {
        "script_version": SCRIPT_VERSION,
        "updated_at_utc": finished_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "started_at_utc": started_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at_utc": finished_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Open-Meteo Single Runs API",
        "source_endpoint": API_URL,
        "archive_storage": "GitHub monthly Release assets; the workflow commits only this manifest to main",
        "time_basis": "UTC; daily aggregates are grouped by UTC calendar day",
        "aggregation": "Hourly model fields aggregated per model run, station/grid point and UTC forecast date",
        "minimum_station_coverage_fraction": MIN_STATION_COVERAGE_FRACTION,
        "selected_models_in_this_run": selected_models,
        "run_status": "failed" if failures else "success",
        "failures_in_this_run": failures,
        "models": old_models,
        "notes": [
            "This archive supplements the existing daily model archives; it does not replace them.",
            "Each individual model run is stored in its own compressed file; rerunning the same run updates only that file.",
            "Only variables actually returned by the selected model are stored; unavailable fields remain absent, not zero.",
            "Daily aggregation uses UTC calendar days; interval variables are assigned to the UTC day ending immediately before each timestamp, with the model's detected 1-, 3- or 6-hour step taken into account.",
            "Additional night (00–05 UTC) and daytime (12–17 UTC) means preserve key diurnal signals.",
            "Station elevation from the central station inventory and the elevation reported in the API response are both archived for terrain-representativeness checks.",
            "For daily model-resolution data, day_coverage_fraction describes temporal coverage and must be considered during later training.",
            "Wind-direction means are calculated as speed-weighted vector means, not arithmetic angle means.",
            "ICON, ICON-D2, ICON-EU and MOSMIX are not part of this first Open-Meteo extension step.",
            "The requested vertical fields are model-specific: DMI uses native height levels and 2-m cloud/fog cover; IFS HRES is not probed for pressure-level fields.",
            "The workflow uploads compressed run archives as monthly GitHub Release assets and commits only this manifest to main.",
            "The free Single Runs API tier is for non-commercial use and is limited to fewer than 10,000 daily API calls under Open-Meteo terms.",
        ],
    }
    temp = manifest_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, manifest_path)


def run_self_tests() -> None:
    # Modellabhängige Feldlisten: keine Druckprofile für DMI/IFS-HRES,
    # aber deren dokumentierte Spezialniveaus.
    dmi_fields = set(hourly_candidates_for_model("dmi-harmonie"))
    ifs_fields = set(hourly_candidates_for_model("ifs"))
    gem_fields = set(hourly_candidates_for_model("gem"))
    aladin_fields = set(hourly_candidates_for_model("aladin"))
    assert "cloud_cover_2m" in dmi_fields
    assert "wind_speed_450m" in dmi_fields and "temperature_150m" in dmi_fields
    assert not any(PRESSURE_LEVEL_PATTERN.search(field) for field in dmi_fields)
    assert not any(PRESSURE_LEVEL_PATTERN.search(field) for field in ifs_fields)
    assert "wind_speed_100m" in ifs_fields and "wind_speed_200m" not in ifs_fields
    assert "wind_speed_100m" in set(hourly_candidates_for_model("aifs"))
    gfs_fields = set(hourly_candidates_for_model("gfs"))
    assert "temperature_100m" in gfs_fields and "wind_direction_100m" in gfs_fields
    assert "temperature_40m" in gem_fields and "wind_direction_120m" in gem_fields
    assert "temperature_1000hPa" in aladin_fields and "temperature_850hPa" in aladin_fields
    assert "wind_speed_180m" not in dmi_fields
    assert "temperature_180m" not in aladin_fields
    for model_name in MODELS:
        candidates = hourly_candidates_for_model(model_name)
        assert len(candidates) == len(set(candidates))
        assert "temperature_2m" in candidates

    # Wind directions crossing north must average to ~0°, not 180°.
    u, v, speed, direction = wind_vector_mean([5.0, 5.0], [350.0, 10.0])
    assert u is not None and v is not None and speed is not None and direction is not None
    assert min(direction, 360.0 - direction) < 1e-6, direction

    sample = {
        "hourly": {
            "time": [f"2026-12-01T{hour:02d}:00" for hour in range(24)],
            "relative_humidity_2m": [50 + (hour % 4) for hour in range(24)],
            "temperature_2m": [4.0 + (hour / 10.0) for hour in range(24)],
            "temperature_80m": [5.0 + (hour / 10.0) for hour in range(24)],
            "temperature_150m": [6.0 + (hour / 10.0) for hour in range(24)],
            "dew_point_2m": [3.0 + (hour / 10.0) for hour in range(24)],
            "precipitation": [0.0] * 23 + [1.5],
            "wind_speed_10m": [5.0] * 24,
            "wind_direction_10m": [350.0 if hour < 12 else 10.0 for hour in range(24)],
        },
        "latitude": 47.48,
        "longitude": 11.06,
        "elevation": 750,
    }
    location = {
        "station_id": "01550", "station_name": "Garmisch-Partenkirchen",
        "bundesland": "Bayern", "station_latitude": 47.483,
        "station_longitude": 11.0621, "station_elevation_m": 719,
        "model_point_latitude": 47.483,
        "model_point_longitude": 11.0621, "grid_distance_km": "",
    }
    aggregated = aggregate_day("test", "test_model", datetime(2026, 12, 1, tzinfo=timezone.utc), location, sample)
    assert len(aggregated) == 1
    row = aggregated[0]
    assert row["valid_timestamp_count"] == 24
    assert row["day_coverage_fraction"] == 1.0
    assert row["night_utc_00_05_timestamp_count"] == 6
    assert row["day_utc_12_17_timestamp_count"] == 6
    assert row["station_elevation_m"] == 719
    assert row["api_return_elevation_m"] == 750
    assert row["precipitation_sum"] == 1.5
    assert row["temperature_2m_valid_fraction"] == 1.0
    assert row["precipitation_valid_fraction"] == 1.0
    assert row["temperature_80m_minus_2m_night_mean_c"] == 1.0
    assert row["temperature_150m_minus_2m_night_mean_c"] == 2.0
    assert row["dewpoint_depression_2m_night_mean_c"] == 1.0
    assert min(row["wind_10m_direction_mean_deg"], 360.0 - row["wind_10m_direction_mean_deg"]) < 1.0

    assert estimate_time_coverage([datetime(2026, 12, 1, 0, tzinfo=timezone.utc)]) == 1.0
    mixed_resolution_times = [
        datetime(2026, 12, 1, hour, tzinfo=timezone.utc)
        for hour in (0, 1, 2, 3, 6, 9, 12, 18)
    ]
    assert estimate_time_coverage(mixed_resolution_times) == 24.0

    # Zeitlücken dürfen keine vollständige Tagesabdeckung vortäuschen.
    gappy = {
        "hourly": {
            "time": ["2026-12-01T00:00", "2026-12-01T01:00", "2026-12-01T10:00", "2026-12-01T11:00"],
            "relative_humidity_2m": [70, 71, 72, 73],
        }
    }
    gappy_rows = aggregate_day("test", "test_model", datetime(2026, 12, 1, tzinfo=timezone.utc), location, gappy)
    assert len(gappy_rows) == 1 and gappy_rows[0]["day_coverage_fraction"] <= 0.4
    empty_rows = aggregate_day(
        "test", "test_model", datetime(2026, 12, 1, tzinfo=timezone.utc), location,
        {"hourly": {"time": ["2026-12-01T00:00"], "temperature_2m": [None]}},
    )
    assert empty_rows == []

    # Alte Spalten und Zeilen desselben Modelllaufs müssen beim Lauf-Merge erhalten bleiben.
    with tempfile.TemporaryDirectory(prefix="jonas-context-test-") as temp_dir:
        test_output = Path(temp_dir)
        test_run = datetime(2026, 12, 1, tzinfo=timezone.utc)
        test_file = test_output / "test" / "test_20261201_0000Z.csv.gz"
        test_file.parent.mkdir(parents=True, exist_ok=True)
        existing = {column: "" for column in BASE_COLUMNS}
        existing.update({
            "model": "test", "model_id": "test_model",
            "run_datetime_utc": "2026-12-01T00:00:00Z",
            "forecast_date_utc": "2026-12-01", "station_id": "01551",
            "station_name": "Andere Station", "legacy_special_field": "keep-me",
        })
        write_gzip_csv_atomic(test_file, BASE_COLUMNS + ["legacy_special_field"], [existing])
        new_row = {column: "" for column in BASE_COLUMNS}
        new_row.update({
            "model": "test", "model_id": "test_model",
            "run_datetime_utc": "2026-12-01T00:00:00Z",
            "forecast_date_utc": "2026-12-01", "station_id": "01550",
            "station_name": "Garmisch-Partenkirchen", "new_field": "new-value",
        })
        write_run_archive("test", test_run, [new_row], output_dir=test_output)
        _, merged_rows = read_existing_archive(test_file)
        assert len(merged_rows) == 2
        assert any(row.get("legacy_special_field") == "keep-me" for row in merged_rows.values())
        assert any(row.get("new_field") == "new-value" for row in merged_rows.values())

    # Das Manifest muss frühere Release-Archive behalten und neue Modellläufe ergänzen.
    global OUTPUT_DIR
    original_output_dir = OUTPUT_DIR
    with tempfile.TemporaryDirectory(prefix="jonas-context-manifest-test-") as temp_dir:
        test_output = Path(temp_dir)
        OUTPUT_DIR = test_output
        manifest_path = test_output / "manifest.json"
        old_manifest = {
            "models": {
                "aifs": {
                    "status": "success",
                    "archive_history": [{
                        "run_datetime_utc": "2026-11-30T18:00:00Z",
                        "archive_asset_name": "aifs_20261130_1800Z.csv.gz",
                        "archive_release_tag": "jonas-model-context-2026-11",
                        "archive_url": "https://example.invalid/aifs_20261130_1800Z.csv.gz",
                    }],
                }
            }
        }
        manifest_path.write_text(json.dumps(old_manifest), encoding="utf-8")
        write_manifest(
            {"aifs": {
                "status": "success", "run_datetime_utc": "2026-12-01T00:00:00Z",
                "archive_files": ["data/jonas/model_context/aifs/aifs_20261201_0000Z.csv.gz"],
                "archive_size_bytes": 123,
            }},
            datetime(2026, 12, 1, 1, tzinfo=timezone.utc),
            datetime(2026, 12, 1, 2, tzinfo=timezone.utc),
            ["aifs"], {},
        )
        saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        history = saved_manifest["models"]["aifs"]["archive_history"]
        assert len(history) == 2
        assert history[0]["archive_asset_name"] == "aifs_20261130_1800Z.csv.gz"
        assert history[1]["archive_asset_name"] == "aifs_20261201_0000Z.csv.gz"
    OUTPUT_DIR = original_output_dir

    # Gröbere native Modellintervalle müssen vollständig abgedeckt und bei
    # Strahlungsenergie mit ihrer Intervalllänge multipliziert werden.
    six_hour_sample = {
        "hourly": {
            "time": ["2026-12-01T00:00", "2026-12-01T06:00", "2026-12-01T12:00", "2026-12-01T18:00"],
            "temperature_2m": [1.0, 2.0, 3.0, 4.0],
            "precipitation": [0.0, 1.0, 2.0, 3.0],
            "shortwave_radiation": [0.0, 10.0, None, 30.0],
        }
    }
    six_hour_rows = aggregate_day("test", "test_model", datetime(2026, 12, 1, tzinfo=timezone.utc), location, six_hour_sample)
    assert len(six_hour_rows) == 1
    assert six_hour_rows[0]["time_coverage_hours"] == 24.0
    assert six_hour_rows[0]["interval_sum_coverage_hours"] == 18.0
    assert six_hour_rows[0]["precipitation_sum"] == 6.0
    assert six_hour_rows[0]["shortwave_radiation_sum_wh_m2"] == 240.0
    assert six_hour_rows[0]["shortwave_radiation_valid_fraction"] == round(2 / 3, 4)

    # Daily grouping crosses midnight cleanly.
    sample2 = {
        "hourly": {
            "time": ["2026-12-01T23:00", "2026-12-02T00:00"],
            "relative_humidity_2m": [70, 75],
            "precipitation": [2.0, 3.0],
        }
    }
    location2 = {**location}
    grouped = aggregate_day("test", "test_model", datetime(2026, 12, 1, tzinfo=timezone.utc), location2, sample2)
    assert [r["forecast_date_utc"] for r in grouped] == ["2026-12-01", "2026-12-02"]
    assert grouped[0]["precipitation_sum"] == 5.0
    assert "precipitation_sum" not in grouped[1]
    log("Selbsttests erfolgreich: Windvektor, Niederschlagssumme, Nacht-/Tageswerte, Stationshöhen, Datenabdeckung, Leereinträge, Laufarchiv-Merge und UTC-Tageswechsel und Intervallzuordnung.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Importiert zusätzliche JONAS-Wetterlagenfelder aus Open-Meteo-Single-Runs.")
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), help="Optional nur ausgewählte Modelle importieren.")
    parser.add_argument("--self-test", action="store_true", help="Führt Offline-Tests ohne API-Zugriff aus.")
    args = parser.parse_args()

    if args.self_test:
        run_self_tests()
        return 0

    started = datetime.now(timezone.utc)
    log(f"JONAS-Zusatzprognosefelder: Start {started:%Y-%m-%d %H:%M:%S} UTC.")
    log("Bestehende Tagesimporte und Modellarchive werden nicht verändert.")
    stations = load_stations()
    selected_models = args.models or list(MODELS)
    results: dict[str, Any] = {}
    failures: dict[str, str] = {}

    for model_name in selected_models:
        try:
            results[model_name] = collect_model(model_name, MODELS[model_name], stations)
        except Exception as exc:
            failures[model_name] = str(exc)
            log(f"FEHLER {model_name}: {exc}")

    finished = datetime.now(timezone.utc)
    manifest_results = dict(results)
    for model_name, error in failures.items():
        manifest_results[model_name] = {
            "status": "failed",
            "model_id": MODELS[model_name]["model_id"],
            "error": error,
        }
    if manifest_results:
        write_manifest(manifest_results, started, finished, selected_models, failures)
    if failures:
        log("\nNicht vollständig importierte Modelle:")
        for model_name, error in failures.items():
            log(f"  - {model_name}: {error}")
    log(f"\nErfolgreiche Modelle: {len(results)}/{len(selected_models)}.")
    log(f"Datenarchiv: {OUTPUT_DIR}")

    # Ein unvollständiger Modellumfang darf nicht stillschweigend als
    # erfolgreicher Gesamtlauf gelten. Die Workflow-YAML veröffentlicht
    # vollständige Teilergebnisse als Release-Assets, markiert den Lauf bei
    # mindestens einem Modellfehler aber abschließend als fehlgeschlagen.
    if failures or len(results) != len(selected_models):
        return 1
    if not any(item.get("daily_rows_received", 0) > 0 for item in results.values()):
        return 1
    log("Alle angeforderten Modell-Zusatzarchive wurden erfolgreich aktualisiert.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Abbruch durch Benutzer.")
        raise SystemExit(130)
