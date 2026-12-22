#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Experimentelle DWD-Tagesmittel-Rasterung für Dezember 2026.

Vergleicht je Tag das bisherige arithmetische Stationsmittel mit einem
0,1°-Rastermittel. Die Interpolation verwendet IDW mit den acht nächsten
Stationen und dem Gewicht 1 / Entfernung**2.

Es werden keine Karten oder sonstigen Dateien erzeugt/geändert.
Alle Ergebnisse werden ausschließlich auf stdout ausgegeben.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import shape
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[3]
STATIONS_FILE = ROOT / "data/reference/germany/stations.csv"
GEOMETRY_FILE = ROOT / "data/reference/germany/gadm41_DEU_1.json"
DAILY_AVERAGES_FILE = ROOT / "data/reference/climate/daily_averages_91_20.csv"
OBSERVATION_DIR = ROOT / "data/observations/dwd/daily"
STATE_EXCLUDE = {"Berlin", "Bremen", "Hamburg"}
GRID_STEP = 0.1
NEIGHBOURS = 8
IDW_POWER = 2.0


def log(message: str) -> None:
    print(message, flush=True)


def normalize_station_id(value: object) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    if not text.isdigit() or len(text) > 5:
        return ""
    return text.zfill(5)


def parse_number(value: object) -> float | None:
    text = str(value or "").strip()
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


def parse_observation_date(value: object) -> date | None:
    text = str(value or "").strip()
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


def detect_delimiter(line: str) -> str:
    return max((",", ";", "\t", "|"), key=line.count)


def normalize_headers(row: dict[str, object]) -> dict[str, str]:
    return {
        str(key).strip().lstrip("\ufeff").casefold():
        (str(value).strip() if value is not None else "")
        for key, value in row.items()
        if key is not None
    }


def load_stations() -> tuple[list[str], list[str], np.ndarray]:
    if not STATIONS_FILE.is_file():
        raise FileNotFoundError(f"Stationsliste fehlt: {STATIONS_FILE}")

    stations: dict[str, tuple[str, float, float]] = {}
    with STATIONS_FILE.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"station_id", "bundesland", "latitude", "longitude"}
        columns = {str(name).strip() for name in (reader.fieldnames or [])}
        missing = required - columns
        if missing:
            raise ValueError(f"Fehlende Spalten in stations.csv: {sorted(missing)}")

        for raw in reader:
            row = {str(k).strip(): str(v or "").strip() for k, v in raw.items()}
            station_id = normalize_station_id(row.get("station_id"))
            if not station_id:
                continue
            try:
                latitude = float(row["latitude"].replace(",", "."))
                longitude = float(row["longitude"].replace(",", "."))
            except (KeyError, ValueError):
                continue
            state = row.get("bundesland", "")
            if not state or not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                continue
            if station_id in stations:
                raise ValueError(f"Doppelte DWD-Stations-ID: {station_id}")
            stations[station_id] = (state, latitude, longitude)

    if not stations:
        raise ValueError("Keine gültigen Stationen in stations.csv gefunden.")

    station_ids = sorted(stations)
    station_states = [stations[sid][0] for sid in station_ids]
    coordinates = np.asarray(
        [[stations[sid][2], stations[sid][1]] for sid in station_ids],
        dtype=float,
    )
    return station_ids, station_states, coordinates


def load_area_grid() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    if not GEOMETRY_FILE.is_file():
        raise FileNotFoundError(f"Bundeslandgeometrie fehlt: {GEOMETRY_FILE}")

    with GEOMETRY_FILE.open("r", encoding="utf-8") as handle:
        geojson = json.load(handle)

    state_geometries: dict[str, object] = {}
    for feature in geojson.get("features", []):
        name = str(feature.get("properties", {}).get("NAME_1", "")).strip()
        geometry = feature.get("geometry")
        if name and geometry:
            state_geometries[name] = shape(geometry)

    if not state_geometries:
        raise ValueError("Keine Bundeslandgeometrien in gadm41_DEU_1.json gefunden.")

    country_geometry = unary_union(list(state_geometries.values()))
    min_lon, min_lat, max_lon, max_lat = country_geometry.bounds

    # Zellmittelpunkte auf einem globalen 0,1°-Raster (Offset 0,05°).
    lon_start = math.floor(min_lon * 10.0) / 10.0 + GRID_STEP / 2.0
    lat_start = math.floor(min_lat * 10.0) / 10.0 + GRID_STEP / 2.0
    longitudes = np.arange(lon_start, max_lon, GRID_STEP, dtype=float)
    latitudes = np.arange(lat_start, max_lat, GRID_STEP, dtype=float)
    lon_grid, lat_grid = np.meshgrid(longitudes, latitudes)
    flat_lon = lon_grid.ravel()
    flat_lat = lat_grid.ravel()

    country_mask = contains_xy(country_geometry, flat_lon, flat_lat)
    grid_lon = flat_lon[country_mask]
    grid_lat = flat_lat[country_mask]
    if len(grid_lon) == 0:
        raise ValueError("Das 0,1°-Raster enthält keine Gitterpunkte innerhalb Deutschlands.")

    area_masks: dict[str, np.ndarray] = {
        "Deutschland": np.ones(len(grid_lon), dtype=bool)
    }
    for state, geometry in state_geometries.items():
        if state in STATE_EXCLUDE:
            continue
        area_masks[state] = contains_xy(geometry, grid_lon, grid_lat)

    # Leere/fehlende Bundesländer nicht stillschweigend auswerten.
    empty_states = [
        name for name, mask in area_masks.items()
        if name != "Deutschland" and not np.any(mask)
    ]
    if empty_states:
        raise ValueError(
            "Keine 0,1°-Gitterpunkte für folgende Bundesländer: "
            + ", ".join(empty_states)
        )

    return grid_lon, grid_lat, area_masks


def build_idw_weights(
    station_coordinates: np.ndarray,
    grid_lon: np.ndarray,
    grid_lat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # EPSG:3035 liefert metrische Abstände für Deutschland.
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    station_x, station_y = transformer.transform(
        station_coordinates[:, 0], station_coordinates[:, 1]
    )
    grid_x, grid_y = transformer.transform(grid_lon, grid_lat)

    station_xy = np.column_stack((station_x, station_y))
    grid_xy = np.column_stack((grid_x, grid_y))
    tree = cKDTree(station_xy)
    k = min(NEIGHBOURS, len(station_xy))
    distances, indices = tree.query(grid_xy, k=k, workers=-1)
    if k == 1:
        distances = distances[:, np.newaxis]
        indices = indices[:, np.newaxis]

    distances = np.maximum(distances, 0.001)
    weights = 1.0 / np.power(distances, IDW_POWER)

    # Liegt eine Station praktisch exakt auf einem Gitterpunkt, wird nur sie verwendet.
    exact = distances[:, 0] <= 1.0
    if np.any(exact):
        weights[exact, :] = 0.0
        weights[exact, 0] = 1.0

    weights /= weights.sum(axis=1, keepdims=True)
    return indices.astype(np.int32), weights.astype(np.float64), distances



def load_monthly_factors(month: int) -> dict[str, float]:
    """Lädt die bisherigen Temperatur-Monatsfaktoren zum direkten Vergleich."""
    if not DAILY_AVERAGES_FILE.is_file():
        raise FileNotFoundError(
            f"Tages-Durchschnittswerte mit Faktoren fehlen: {DAILY_AVERAGES_FILE}"
        )

    factors: dict[str, float] = {}
    with DAILY_AVERAGES_FILE.open("r", encoding="utf-8-sig", newline="") as handle:
        first_line = handle.readline()
        if not first_line:
            raise ValueError(f"Datei ist leer: {DAILY_AVERAGES_FILE}")
        delimiter = detect_delimiter(first_line)
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        required = {"bundesland_id", "bundesland", "monat", "faktor_temperatur"}
        columns = {str(name).strip().lstrip("\ufeff").casefold() for name in (reader.fieldnames or [])}
        missing = required - columns
        if missing:
            raise ValueError(
                f"Fehlende Spalten in {DAILY_AVERAGES_FILE.name}: {', '.join(sorted(missing))}"
            )
        for raw in reader:
            row = normalize_headers(raw)
            try:
                if int(row.get("monat", "")) != month:
                    continue
                state_id = int(row.get("bundesland_id", ""))
            except ValueError:
                continue
            area = "Deutschland" if state_id == 17 else row.get("bundesland", "").strip()
            factor = parse_number(row.get("faktor_temperatur"))
            if area and factor is not None:
                previous = factors.get(area)
                if previous is not None and not math.isclose(previous, factor, rel_tol=0, abs_tol=1e-10):
                    raise ValueError(f"Widersprüchliche Temperaturfaktoren für {area}, Monat {month}.")
                factors[area] = float(factor)

    if "Deutschland" not in factors:
        raise ValueError(f"Kein Deutschland-Temperaturfaktor für Monat {month} in {DAILY_AVERAGES_FILE.name}.")
    return factors

def load_observations(month: str, through_date: date, station_ids: list[str]) -> dict[date, dict[str, float]]:
    archive_path = OBSERVATION_DIR / f"{month}.csv.gz"
    if not archive_path.is_file():
        raise FileNotFoundError(f"DWD-Tagesarchiv fehlt: {archive_path}")

    allowed = set(station_ids)
    raw_values: dict[date, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    with gzip.open(archive_path, "rt", encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
        if not header:
            raise ValueError(f"DWD-Tagesarchiv ist leer: {archive_path}")
        delimiter = detect_delimiter(header)
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        required = {"datum", "station_id", "temperatur_mittel_c"}
        columns = {str(name).strip().lstrip("\ufeff").casefold() for name in (reader.fieldnames or [])}
        missing = required - columns
        if missing:
            raise ValueError(
                f"Unerwartetes Schema in {archive_path.name}; fehlend: {', '.join(sorted(missing))}"
            )

        for raw in reader:
            row = normalize_headers(raw)
            obs_date = parse_observation_date(row.get("datum"))
            station_id = normalize_station_id(row.get("station_id"))
            if obs_date is None or obs_date.year != through_date.year or obs_date.month != through_date.month:
                continue
            if obs_date > through_date or station_id not in allowed:
                continue
            value = parse_number(row.get("temperatur_mittel_c"))
            if value is not None:
                raw_values[obs_date][station_id].append(value)

    observations: dict[date, dict[str, float]] = {}
    for obs_date, station_values in raw_values.items():
        observations[obs_date] = {
            station_id: float(np.mean(values))
            for station_id, values in station_values.items() if values
        }
    if not observations:
        raise ValueError(
            f"Keine Temperatur-Tageswerte für {month} bis einschließlich {through_date:%d.%m.%Y} gefunden."
        )
    return dict(sorted(observations.items()))


def area_station_mean(
    values_by_station: dict[str, float],
    station_ids: list[str],
    station_states: list[str],
    area: str,
) -> float | None:
    values = [
        values_by_station[sid]
        for sid, state in zip(station_ids, station_states)
        if sid in values_by_station and (area == "Deutschland" or state == area)
    ]
    return float(np.mean(values)) if values else None


def rasterize_day(
    values_by_station: dict[str, float],
    station_ids: list[str],
    neighbour_indices: np.ndarray,
    base_weights: np.ndarray,
) -> np.ndarray:
    station_values = np.full(len(station_ids), np.nan, dtype=float)
    station_index = {station_id: index for index, station_id in enumerate(station_ids)}
    for station_id, value in values_by_station.items():
        index = station_index.get(station_id)
        if index is not None:
            station_values[index] = value

    neighbour_values = station_values[neighbour_indices]
    valid = np.isfinite(neighbour_values)
    effective_weights = base_weights * valid
    weight_sum = effective_weights.sum(axis=1)
    numerator = np.nansum(neighbour_values * effective_weights, axis=1)
    return np.divide(
        numerator,
        weight_sum,
        out=np.full(len(weight_sum), np.nan, dtype=float),
        where=weight_sum > 0,
    )


def area_grid_mean(
    grid_values: np.ndarray,
    grid_lat: np.ndarray,
    mask: np.ndarray,
    area_weighted: bool,
) -> float | None:
    valid = mask & np.isfinite(grid_values)
    if not np.any(valid):
        return None
    values = grid_values[valid]
    if not area_weighted:
        return float(np.mean(values))
    weights = np.cos(np.radians(grid_lat[valid]))
    return float(np.average(values, weights=weights))


def format_value(value: float | None) -> str:
    return "—" if value is None else f"{value:6.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Vergleich Stationsmittel gegen 0,1°-IDW-Rastermittel.")
    parser.add_argument("--month", default="2026-12", help="Auswertungsmonat YYYY-MM (Standard: 2026-12).")
    parser.add_argument("--through", help="Letzter einzubeziehender Tag YYYY-MM-DD; Standard: gestern in Europe/Berlin.")
    args = parser.parse_args()

    try:
        month_start = datetime.strptime(args.month, "%Y-%m").date().replace(day=1)
    except ValueError:
        parser.error("--month muss im Format YYYY-MM angegeben werden.")

    last_day = date(
        month_start.year,
        month_start.month,
        __import__("calendar").monthrange(month_start.year, month_start.month)[1],
    )
    if args.through:
        try:
            through_date = date.fromisoformat(args.through)
        except ValueError:
            parser.error("--through muss im Format YYYY-MM-DD angegeben werden.")
    else:
        through_date = datetime.now(ZoneInfo("Europe/Berlin")).date() - timedelta(days=1)
    through_date = min(through_date, last_day)
    if through_date < month_start or through_date.year != month_start.year or through_date.month != month_start.month:
        parser.error("--through muss innerhalb des mit --month gewählten Monats liegen.")

    log("DWD-RASTERTEST – Stationsmittel gegen 0,1°-IDW-Raster")
    log(f"Repository: {ROOT}")
    log(f"Monat:      {month_start:%m.%Y}")
    log(f"Bis:        {through_date:%d.%m.%Y}")
    log(f"Methode:    {GRID_STEP:.1f}°-Gitter | IDW {NEIGHBOURS} nächste Stationen | 1/Distanz^{IDW_POWER:g}")

    station_ids, station_states, station_coordinates = load_stations()
    log(f"DWD-Stationen: {len(station_ids)}")

    grid_lon, grid_lat, area_masks = load_area_grid()
    log(f"Gitterpunkte Deutschland: {len(grid_lon):,}")
    log("Gitterpunkte je Gebiet: " + ", ".join(
        f"{name} {int(mask.sum()):,}"
        for name, mask in area_masks.items()
        if name == "Deutschland" or name not in STATE_EXCLUDE
    ))

    log("Berechne Stationsnachbarn und IDW-Gewichte einmalig ...")
    neighbour_indices, base_weights, distances = build_idw_weights(
        station_coordinates, grid_lon, grid_lat
    )
    log(
        f"IDW-Gewichte bereit: {base_weights.shape[0]:,} Gitterpunkte × "
        f"{base_weights.shape[1]} Nachbarn; mittlere Distanz zum nächsten Nachbarn "
        f"{np.mean(distances[:, 0]) / 1000:.2f} km."
    )

    observations = load_observations(args.month, through_date, station_ids)
    factors = load_monthly_factors(month_start.month)
    log(f"Beobachtungstage geladen: {len(observations)}")
    log(f"Bisheriger Deutschland-Temperaturfaktor: {factors['Deutschland']:.6f}")
    log("")
    log("TAGESWERTE DEUTSCHLAND (°C)")
    log("Datum       Stationen   Stationsmittel   Faktor-korr.   Raster gleich   Raster flächengew.")
    log("-" * 94)

    daily_results: dict[str, list[float]] = defaultdict(list)
    for obs_date, values_by_station in observations.items():
        grid_values = rasterize_day(
            values_by_station, station_ids, neighbour_indices, base_weights
        )
        station_mean = area_station_mean(
            values_by_station, station_ids, station_states, "Deutschland"
        )
        raster_equal = area_grid_mean(
            grid_values, grid_lat, area_masks["Deutschland"], False
        )
        raster_area = area_grid_mean(
            grid_values, grid_lat, area_masks["Deutschland"], True
        )
        corrected_station_mean = (
            station_mean * factors["Deutschland"] if station_mean is not None else None
        )
        log(
            f"{obs_date:%d.%m.%Y}   {len(values_by_station):7d}   "
            f"{format_value(station_mean)} °C      {format_value(corrected_station_mean)} °C      "
            f"{format_value(raster_equal)} °C      {format_value(raster_area)} °C"
        )
        for area, mask in area_masks.items():
            if area != "Deutschland" and area in STATE_EXCLUDE:
                continue
            station_value = area_station_mean(
                values_by_station, station_ids, station_states, area
            )
            raster_value_equal = area_grid_mean(grid_values, grid_lat, mask, False)
            raster_value_area = area_grid_mean(grid_values, grid_lat, mask, True)
            if station_value is not None:
                daily_results[f"{area}|station"].append(station_value)
                if area in factors:
                    daily_results[f"{area}|station_corrected"].append(
                        station_value * factors[area]
                    )
            if raster_value_equal is not None:
                daily_results[f"{area}|raster_equal"].append(raster_value_equal)
            if raster_value_area is not None:
                daily_results[f"{area}|raster_area"].append(raster_value_area)

    log("")
    log("MONATSMITTEL AUS DEN TAGESMITTELN (°C)")
    log("Gebiet                         Tage   Stationen   Faktor-korr.   Raster gleich   Raster flächengew.")
    log("-" * 103)
    area_names = ["Deutschland"] + sorted(
        name for name in area_masks if name != "Deutschland" and name not in STATE_EXCLUDE
    )
    for area in area_names:
        station_daily = daily_results.get(f"{area}|station", [])
        corrected_daily = daily_results.get(f"{area}|station_corrected", [])
        raster_equal_daily = daily_results.get(f"{area}|raster_equal", [])
        raster_area_daily = daily_results.get(f"{area}|raster_area", [])
        if not station_daily and not raster_equal_daily:
            continue
        day_count = len(station_daily)
        station_month = float(np.mean(station_daily)) if station_daily else None
        corrected_month = float(np.mean(corrected_daily)) if corrected_daily else None
        raster_equal_month = float(np.mean(raster_equal_daily)) if raster_equal_daily else None
        raster_area_month = float(np.mean(raster_area_daily)) if raster_area_daily else None
        log(
            f"{area:<29} {day_count:4d}   {format_value(station_month)} °C   "
            f"{format_value(corrected_month)} °C   {format_value(raster_equal_month)} °C   "
            f"{format_value(raster_area_month)} °C"
        )

    germany_corrected = daily_results.get("Deutschland|station_corrected", [])
    germany_raster_equal = daily_results.get("Deutschland|raster_equal", [])
    germany_raster_area = daily_results.get("Deutschland|raster_area", [])
    if germany_corrected and germany_raster_equal:
        difference_equal = float(np.mean(germany_raster_equal) - np.mean(germany_corrected))
        difference_area = float(np.mean(germany_raster_area) - np.mean(germany_corrected))
        log("")
        log("DEUTSCHLAND – ABWEICHUNG ZUM BISHERIGEN FAKTORVERFAHREN")
        log(f"Raster gleich gewichtet:  {difference_equal:+.3f} °C")
        log(f"Raster flächengewichtet:  {difference_area:+.3f} °C")

    log("")
    log("Hinweis: Dies ist ein experimentelles IDW-Rasterverfahren, keine behauptete 1:1-Reproduktion der DWD- oder MT-Wetter-Interpolation.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        log(f"FEHLER: {type(exc).__name__}: {exc}")
        raise
