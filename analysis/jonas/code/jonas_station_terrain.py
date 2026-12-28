#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Erzeugt die dauerhafte Copernicus-Geländereferenz für JONAS.

Einmaliger Aufbau der statischen Stations-Geografiedaten:
  data/reference/germany/station_terrain.csv
  data/reference/germany/station_terrain_summary.json

Quelle: Copernicus DEM GLO-30 Public (DSM, ca. 30 m).
Für jeden der 16 Windrichtungssektoren werden fünf über den Sektor verteilte
Geländestrahlen ausgewertet. Je Strahl werden 500-m-Schritte bis 30 km geprüft.
Die Ausgabe enthält pro Sektor und Entfernungsbereich den medianen sowie den
maximalen Horizontwinkel. Sie verändert weder stations.csv noch Produktivcode.

Das Skript wird einmalig bzw. nur nach relevanten Änderungen der Stationsbasis
oder bei gewünschter Aktualisierung ausgeführt. JONAS-Läufe sollen anschließend
die erzeugte CSV als statische Referenzdatei lesen, nicht erneut DEM-Kacheln laden.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.warp import transform as transform_coordinates


SCRIPT_VERSION = "1.0.0"
BASE_URL = "https://copernicus-dem-30m.s3.amazonaws.com"
TILE_LIST_URL = f"{BASE_URL}/tileList.txt"
STATION_FILE_RELATIVE = Path("data/reference/germany/stations.csv")
FINAL_OUTPUT_DIRECTORY_RELATIVE = Path("data/reference/germany")
TEST_OUTPUT_DIRECTORY_RELATIVE = Path("analysis/jonas/output/station_terrain_final_test")
KNOWN_OPEN_OCEAN_TILES = {
    # Diese Kachel wurde anhand der offiziellen tileList.txt und ihrer Lage
    # als offene Nordsee bestätigt. Andere fehlende Kacheln werden nie als Meer behandelt.
    "Copernicus_DSM_COG_10_N55_00_E007_00_DEM",
}
DIRECTIONS = [
    ("n", 0.0), ("nne", 22.5), ("ne", 45.0), ("ene", 67.5),
    ("e", 90.0), ("ese", 112.5), ("se", 135.0), ("sse", 157.5),
    ("s", 180.0), ("ssw", 202.5), ("sw", 225.0), ("wsw", 247.5),
    ("w", 270.0), ("wnw", 292.5), ("nw", 315.0), ("nnw", 337.5),
]
# Fünf Strahlen decken jeden 22,5°-Sektor gleichmäßig ab.
RAY_OFFSETS_DEG = np.array([-11.0, -5.5, 0.0, 5.5, 11.0], dtype=np.float64)
DISTANCES_M = np.arange(500.0, 30000.0 + 1.0, 500.0, dtype=np.float64)
DISTANCE_BANDS = [
    ("all", 500.0, 30000.0),
    ("near_0_5km", 500.0, 5000.0),
    ("mid_5_15km", 5500.0, 15000.0),
    ("far_15_30km", 15500.0, 30000.0),
]
TILE_PATTERN = re.compile(r"Copernicus_DSM_COG_10_[NS]\d{2}_00_[EW]\d{3}_00_DEM", re.I)
MIN_VALID_RAY_FRACTION = 0.80
MIN_VALID_RAYS_PER_SECTOR = 4
PROGRESS_INTERVAL = 25000


def log(message: str) -> None:
    print(message, flush=True)


def repository_root() -> Path:
    # Script liegt unter <repo>/analysis/jonas/code/.
    return Path(__file__).resolve().parents[3]


def tile_code_for_coordinate(latitude: float, longitude: float) -> int:
    lat_degree = int(math.floor(latitude))
    lon_degree = int(math.floor(longitude))
    if not (-90 <= lat_degree <= 89 and -180 <= lon_degree <= 179):
        raise ValueError(f"Koordinate außerhalb des DEM-Kachelrasters: {latitude}, {longitude}")
    return (lat_degree + 90) * 360 + (lon_degree + 180)


def tile_name_from_code(code: int) -> str:
    lat_degree = int(code) // 360 - 90
    lon_degree = int(code) % 360 - 180
    lat_prefix = "N" if lat_degree >= 0 else "S"
    lon_prefix = "E" if lon_degree >= 0 else "W"
    return (
        f"Copernicus_DSM_COG_10_{lat_prefix}{abs(lat_degree):02d}_00_"
        f"{lon_prefix}{abs(lon_degree):03d}_00_DEM"
    )


def download_tile_list() -> tuple[set[str], str, str]:
    request = urllib.request.Request(
        TILE_LIST_URL,
        headers={"User-Agent": "JONAS-Station-Terrain/1.0"},
    )
    payload: bytes | None = None
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < 3:
                log(f"Kachelliste: Abrufversuch {attempt} fehlgeschlagen ({exc}); neuer Versuch ...")
                time.sleep(attempt * 2)
    if payload is None:
        raise RuntimeError(f"Offizielle Copernicus-tileList.txt nicht abrufbar: {last_error}")

    content = payload.decode("utf-8-sig", errors="replace")
    published = {m.group(0) for m in TILE_PATTERN.finditer(content)}
    if len(published) < 1000:
        raise RuntimeError(
            f"tileList.txt enthält unerwartet wenige Kacheln ({len(published)}); Abbruch."
        )
    return published, hashlib.sha256(payload).hexdigest(), datetime.now(timezone.utc).isoformat()


def read_stations(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Zentrale Stationsdatei nicht gefunden: {path}")
    stations: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"station_id", "name", "bundesland", "latitude", "longitude", "stationshoehe"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"In stations.csv fehlen Spalten: {', '.join(sorted(missing))}")
        for row in reader:
            try:
                station_id = str(row["station_id"]).strip().zfill(5)
                latitude = float(row["latitude"])
                longitude = float(row["longitude"])
                elevation = float(row["stationshoehe"])
                if not station_id.isdigit() or not row["name"].strip() or not row["bundesland"].strip():
                    raise ValueError("Stations-ID, Name oder Bundesland fehlt")
                if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                    raise ValueError("Koordinaten außerhalb des gültigen Bereichs")
                if not math.isfinite(elevation):
                    raise ValueError("Stationshöhe ist nicht endlich")
                stations.append({
                    "station_id": station_id,
                    "name": row["name"].strip(),
                    "bundesland": row["bundesland"].strip(),
                    "latitude": latitude,
                    "longitude": longitude,
                    "station_elevation_m": elevation,
                })
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Ungültiger Stationsdatensatz für ID {row.get('station_id', '?')}: {exc}"
                ) from exc
    if not stations:
        raise ValueError("Keine gültigen Stationsdatensätze gefunden.")
    ids = [s["station_id"] for s in stations]
    if len(ids) != len(set(ids)):
        duplicates = sorted({x for x in ids if ids.count(x) > 1})
        raise ValueError(f"Doppelte Stations-IDs: {', '.join(duplicates[:30])}")
    return stations[:limit] if limit is not None else stations


def build_sample_coordinates(
    stations: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    station_lats = np.asarray([s["latitude"] for s in stations], dtype=np.float64)
    station_lons = np.asarray([s["longitude"] for s in stations], dtype=np.float64)
    centers = np.asarray([bearing for _, bearing in DIRECTIONS], dtype=np.float64)
    bearings = centers[:, None] + RAY_OFFSETS_DEG[None, :]

    # Dimensionen: Station x Sektor x Strahl x Entfernung.
    distance_grid = DISTANCES_M[None, None, None, :]
    bearing_grid = np.radians(bearings)[None, :, :, None]
    north_m = distance_grid * np.cos(bearing_grid)
    east_m = distance_grid * np.sin(bearing_grid)
    station_lat_grid = station_lats[:, None, None, None]
    station_lon_grid = station_lons[:, None, None, None]
    target_lat = station_lat_grid + north_m / 111320.0
    mean_lat = (station_lat_grid + target_lat) / 2.0
    cosine = np.maximum(np.abs(np.cos(np.radians(mean_lat))), 1e-6)
    target_lon = station_lon_grid + east_m / (111320.0 * cosine)

    profile_shape = (
        len(stations), len(DIRECTIONS), len(RAY_OFFSETS_DEG), len(DISTANCES_M)
    )
    all_lats = np.concatenate((target_lat.reshape(-1), station_lats))
    all_lons = np.concatenate((target_lon.reshape(-1), station_lons))
    return all_lats, all_lons, profile_shape


def sample_dem_values(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    published_tiles: set[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.monotonic()
    count = int(latitudes.size)
    values = np.full(count, np.nan, dtype=np.float64)
    log("Ordne alle DEM-Punkte den geografischen Kacheln zu ...")
    lat_degrees = np.floor(latitudes).astype(np.int16)
    lon_degrees = np.floor(longitudes).astype(np.int16)
    invalid = (lat_degrees < -90) | (lat_degrees > 89) | (lon_degrees < -180) | (lon_degrees > 179)
    if invalid.any():
        raise ValueError(f"{int(invalid.sum())} DEM-Punkte liegen außerhalb des gültigen Kachelrasters.")
    codes = (lat_degrees.astype(np.int32) + 90) * 360 + (lon_degrees.astype(np.int32) + 180)
    unique_codes, inverse, counts = np.unique(codes, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    boundaries = np.concatenate(([0], np.cumsum(counts)))
    total_tiles = len(unique_codes)
    log(f"Kachelzuordnung abgeschlossen: {total_tiles} Kacheln für {count:,} Punkte.")

    successful_tiles: list[str] = []
    ocean_tiles: list[str] = []
    unknown_tiles: list[dict[str, str]] = []
    failed_tiles: list[dict[str, str]] = []
    ocean_samples = 0

    rasterio_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "GDAL_HTTP_MULTIRANGE": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "1",
        "GDAL_HTTP_TIMEOUT": "60",
        "CPL_VSIL_CURL_CACHE_SIZE": "20000000",
        "GDAL_CACHEMAX": 512,
    }

    with rasterio.Env(**rasterio_env):
        for tile_index, code in enumerate(unique_codes, start=1):
            tile = tile_name_from_code(int(code))
            start, end = int(boundaries[tile_index - 1]), int(boundaries[tile_index])
            indices = order[start:end]
            tile_started = time.monotonic()
            log(f"[{tile_index}/{total_tiles}] {tile}: {indices.size:,} Punkte – starte ...")

            if tile in KNOWN_OPEN_OCEAN_TILES and tile not in published_tiles:
                values[indices] = 0.0
                ocean_tiles.append(tile)
                ocean_samples += int(indices.size)
                log(f"[{tile_index}/{total_tiles}] bekannte offene Meeresfläche: {indices.size:,} Punkte mit 0 m.")
                continue

            if tile not in published_tiles:
                unknown_tiles.append({
                    "tile": tile,
                    "reason": "Nicht in der offiziellen tileList.txt; wird nicht als Meer angenommen.",
                })
                log(f"[{tile_index}/{total_tiles}] NICHT GELISTET – ungeklärt, keine Höhe angenommen.")
                continue

            url = f"/vsicurl/{BASE_URL}/{tile}/{tile}.tif"
            try:
                with rasterio.open(url) as dataset:
                    xs = longitudes[indices]
                    ys = latitudes[indices]
                    if dataset.crs is not None and dataset.crs.to_string() not in {"EPSG:4326", "OGC:CRS84"}:
                        tx, ty = transform_coordinates("EPSG:4326", dataset.crs, xs.tolist(), ys.tolist())
                        coordinates = zip(tx, ty)
                    else:
                        coordinates = zip(xs, ys)
                    tile_values = np.full(indices.size, np.nan, dtype=np.float64)
                    for point_number, sample in enumerate(dataset.sample(coordinates, indexes=1, masked=True), start=1):
                        item = sample[0]
                        if not np.ma.is_masked(item) and item is not None:
                            value = float(item)
                            if math.isfinite(value) and value > -9999:
                                tile_values[point_number - 1] = value
                        if point_number % PROGRESS_INTERVAL == 0 or point_number == indices.size:
                            log(
                                f"[{tile_index}/{total_tiles}] {point_number:,}/{indices.size:,} Punkte "
                                f"({time.monotonic() - tile_started:.1f} s)"
                            )
                    values[indices] = tile_values
                successful_tiles.append(tile)
                missing = int((~np.isfinite(tile_values)).sum())
                log(
                    f"[{tile_index}/{total_tiles}] OK ({time.monotonic() - tile_started:.1f} s); "
                    f"fehlende Rasterwerte: {missing}; Landkacheln erfolgreich: {len(successful_tiles)}; "
                    f"DEM gesamt: {time.monotonic() - started:.1f} s."
                )
            except Exception as exc:  # noqa: BLE001 - Kachelausfälle werden erfasst und danach bewertet
                failed_tiles.append({"tile": tile, "error": f"{type(exc).__name__}: {exc}"})
                log(f"[{tile_index}/{total_tiles}] FEHLER nach {time.monotonic() - tile_started:.1f} s: {exc}")

    details = {
        "distinct_tiles_touched": total_tiles,
        "successful_land_tiles": len(successful_tiles),
        "ocean_tiles_assumed_zero": sorted(set(ocean_tiles)),
        "ocean_assumed_sample_count": ocean_samples,
        "unlisted_unclassified_tiles": unknown_tiles,
        "failed_published_tiles": failed_tiles,
        "successful_tile_names": successful_tiles,
        "missing_dem_sample_values": int((~np.isfinite(values)).sum()),
        "dem_sampling_elapsed_seconds": round(time.monotonic() - started, 1),
    }
    log(
        f"DEM-Auswertung beendet: {len(successful_tiles)} Landkacheln, {len(ocean_tiles)} Meereskacheln, "
        f"{len(unknown_tiles)} ungeklärt, {len(failed_tiles)} Lesefehler; "
        f"{time.monotonic() - started:.1f} s."
    )
    return values, details


def summarize_ray(
    heights: np.ndarray,
    local_height: float,
    minimum_distance: float,
    maximum_distance: float,
) -> dict[str, float] | None:
    mask_distance = (DISTANCES_M >= minimum_distance) & (DISTANCES_M <= maximum_distance)
    valid = mask_distance & np.isfinite(heights)
    valid_count = int(valid.sum())
    expected_count = int(mask_distance.sum())
    minimum_required = int(math.ceil(expected_count * MIN_VALID_RAY_FRACTION))
    if valid_count < minimum_required or not math.isfinite(local_height):
        return None
    indices = np.flatnonzero(valid)
    angles = np.degrees(np.arctan2(heights[indices] - local_height, DISTANCES_M[indices]))
    best_local_index = int(np.argmax(angles))
    best_index = int(indices[best_local_index])
    return {
        "angle": float(angles[best_local_index]),
        "distance_km": float(DISTANCES_M[best_index] / 1000.0),
        "elevation_m": float(heights[best_index]),
        "valid_samples": float(valid_count),
    }


def add_sector_summary(row: dict[str, Any], prefix: str, ray_results: list[dict[str, float]], expected_rays: int) -> None:
    valid_rays = len(ray_results)
    valid_samples = int(sum(x["valid_samples"] for x in ray_results))
    row[f"{prefix}_valid_rays"] = valid_rays
    row[f"{prefix}_valid_samples"] = valid_samples
    row[f"{prefix}_expected_rays"] = expected_rays
    if valid_rays < MIN_VALID_RAYS_PER_SECTOR:
        row[f"{prefix}_horizon_angle_deg"] = ""
        row[f"{prefix}_horizon_distance_km"] = ""
        row[f"{prefix}_max_horizon_angle_deg"] = ""
        row[f"{prefix}_max_horizon_distance_km"] = ""
        return
    ordered = sorted(ray_results, key=lambda x: x["angle"])
    median_result = ordered[len(ordered) // 2]
    maximum_result = ordered[-1]
    row[f"{prefix}_horizon_angle_deg"] = round(float(np.median([x["angle"] for x in ray_results])), 2)
    row[f"{prefix}_horizon_distance_km"] = round(float(median_result["distance_km"]), 2)
    row[f"{prefix}_max_horizon_angle_deg"] = round(float(maximum_result["angle"]), 2)
    row[f"{prefix}_max_horizon_distance_km"] = round(float(maximum_result["distance_km"]), 2)


def calculate_metrics(
    stations: list[dict[str, Any]],
    sampled_values: np.ndarray,
    profile_shape: tuple[int, int, int, int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    station_count, direction_count, ray_count, distance_count = profile_shape
    profile_count = int(np.prod(profile_shape))
    profiles = sampled_values[:profile_count].reshape(profile_shape)
    local_values = sampled_values[profile_count:]
    rows: list[dict[str, Any]] = []
    missing_sector_bands = 0
    missing_ray_band_profiles = 0
    band_profile_counts: Counter[str] = Counter()

    for station_index, station in enumerate(stations):
        local_height = float(local_values[station_index]) if np.isfinite(local_values[station_index]) else math.nan
        row: dict[str, Any] = {
            "station_id": station["station_id"],
            "name": station["name"],
            "bundesland": station["bundesland"],
            "latitude": station["latitude"],
            "longitude": station["longitude"],
            "station_elevation_dwd_m": station["station_elevation_m"],
            "station_elevation_dem_m": round(local_height, 1) if math.isfinite(local_height) else "",
            "dem_minus_dwd_elevation_m": round(local_height - station["station_elevation_m"], 1) if math.isfinite(local_height) else "",
        }
        station_band_angles: dict[str, list[float]] = {name: [] for name, _, _ in DISTANCE_BANDS}
        all_direction_angles: list[float] = []

        for direction_index, (direction_name, _) in enumerate(DIRECTIONS):
            ray_heights = profiles[station_index, direction_index, :, :]
            for band_name, min_distance, max_distance in DISTANCE_BANDS:
                ray_results: list[dict[str, float]] = []
                for ray_index in range(ray_count):
                    result = summarize_ray(
                        ray_heights[ray_index], local_height, min_distance, max_distance
                    )
                    if result is not None:
                        ray_results.append(result)
                prefix = f"{direction_name}_{band_name}"
                add_sector_summary(row, prefix, ray_results, ray_count)
                band_profile_counts[f"{band_name}_sectors_with_data"] += int(
                    len(ray_results) >= MIN_VALID_RAYS_PER_SECTOR
                )
                if len(ray_results) < MIN_VALID_RAYS_PER_SECTOR:
                    missing_sector_bands += 1
                    missing_ray_band_profiles += ray_count - len(ray_results)
                if len(ray_results) >= MIN_VALID_RAYS_PER_SECTOR:
                    angle = float(np.median([x["angle"] for x in ray_results]))
                    station_band_angles[band_name].append(angle)
                    if band_name == "all":
                        all_direction_angles.append(angle)

        row["valid_directions"] = len(all_direction_angles)
        row["mean_horizon_angle_deg"] = round(float(np.mean(all_direction_angles)), 2) if all_direction_angles else ""
        row["max_horizon_angle_deg"] = round(float(np.max(all_direction_angles)), 2) if all_direction_angles else ""
        row["max_horizon_direction"] = (
            DIRECTIONS[int(np.argmax(all_direction_angles))][0].upper() if len(all_direction_angles) == len(DIRECTIONS) else ""
        )
        for band_name, angles in station_band_angles.items():
            row[f"mean_horizon_angle_{band_name}_deg"] = round(float(np.mean(angles)), 2) if angles else ""
            row[f"max_horizon_angle_{band_name}_deg"] = round(float(np.max(angles)), 2) if angles else ""
        rows.append(row)
        if (station_index + 1) % 25 == 0 or station_index + 1 == station_count:
            log(f"Geländekennwerte: {station_index + 1}/{station_count} Stationen berechnet.")

    expected_sector_bands = station_count * direction_count * len(DISTANCE_BANDS)
    metrics = {
        "stations_with_local_dem_value": int(np.isfinite(local_values).sum()),
        "stations_without_local_dem_value": int((~np.isfinite(local_values)).sum()),
        "expected_direction_profiles": station_count * direction_count,
        "valid_direction_profiles": sum(int(row["valid_directions"]) for row in rows),
        "missing_direction_profiles": sum(direction_count - int(row["valid_directions"]) for row in rows),
        "expected_sector_band_profiles": expected_sector_bands,
        "missing_sector_band_profiles": missing_sector_bands,
        "missing_ray_band_profiles": missing_ray_band_profiles,
        "sector_band_profiles_with_data": dict(band_profile_counts),
        "ray_count_per_sector": ray_count,
        "minimum_valid_rays_per_sector": MIN_VALID_RAYS_PER_SECTOR,
    }
    return rows, metrics


def write_outputs(csv_path: Path, summary_path: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
    summary_tmp = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with csv_tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    summary_tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(csv_tmp, csv_path)
    os.replace(summary_tmp, summary_path)


def run_self_test() -> None:
    # Prüft Winkelberechnung, Sektoraggregation und Koordinatenabmessungen ohne Netzwerk.
    station = [{
        "station_id": "00001", "name": "Test", "bundesland": "Testland",
        "latitude": 50.0, "longitude": 8.0, "station_elevation_m": 100.0,
    }]
    lats, lons, shape = build_sample_coordinates(station)
    expected_shape = (1, 16, 5, 60)
    assert shape == expected_shape, (shape, expected_shape)
    assert lats.size == int(np.prod(shape)) + 1
    assert lons.size == lats.size

    synthetic = np.full(shape, 100.0, dtype=np.float64)
    # In jeder Richtung hebt sich die mittlere Strahlspur um 100 m über die Station.
    synthetic[0, :, :, 0] = 200.0
    sampled = np.concatenate((synthetic.reshape(-1), np.array([100.0])))
    rows, metrics = calculate_metrics(station, sampled, shape)
    assert len(rows) == 1
    assert rows[0]["valid_directions"] == 16
    assert rows[0]["n_all_valid_rays"] == 5
    assert metrics["missing_sector_band_profiles"] == 0
    assert abs(float(rows[0]["n_all_horizon_angle_deg"]) - math.degrees(math.atan2(100.0, 500.0))) < 0.02
    log("Offline-Selbsttest erfolgreich.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Erzeugt die dauerhafte JONAS-Stations-Geländereferenz.")
    parser.add_argument("--limit", type=int, default=None, help="Nur die ersten N Stationen testen; schreibt ausschließlich in einen Testordner.")
    parser.add_argument("--overwrite", action="store_true", help="Vorhandene finale Referenzdateien gezielt ersetzen.")
    parser.add_argument("--self-test", action="store_true", help="Offline-Selbsttest ohne Netzwerkzugriff.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit muss mindestens 1 sein.")
    if args.self_test:
        run_self_test()
        return 0

    started = time.monotonic()
    root = repository_root()
    station_path = root / STATION_FILE_RELATIVE
    stations = read_stations(station_path, args.limit)
    is_test = args.limit is not None
    out_dir = root / (TEST_OUTPUT_DIRECTORY_RELATIVE if is_test else FINAL_OUTPUT_DIRECTORY_RELATIVE)
    stem = "station_terrain_test" if is_test else "station_terrain"
    csv_path = out_dir / f"{stem}.csv"
    summary_path = out_dir / f"{stem}_summary.json"
    if not is_test and (csv_path.exists() or summary_path.exists()) and not args.overwrite:
        raise FileExistsError(
            f"Finale Referenzdatei existiert bereits: {csv_path}. "
            "Zum bewussten Neuaufbau --overwrite angeben."
        )

    log(f"JONAS-Stationen: {station_path}")
    log(f"Stationen geladen: {len(stations)}")
    log("Offizielle Copernicus-Kachelliste wird abgerufen ...")
    published_tiles, tile_list_sha, tile_list_time = download_tile_list()
    log(f"Veröffentlichte Landkacheln in tileList.txt: {len(published_tiles):,}")

    log("Fünf Geländestrahlen je 22,5°-Windrichtungssektor und Stationsentfernung werden berechnet ...")
    all_lats, all_lons, profile_shape = build_sample_coordinates(stations)
    log(
        f"DEM-Abfragepunkte: {all_lats.size:,} "
        f"(Stationen × 16 Sektoren × 5 Strahlen × 60 Entfernungen plus Stationspunkte)."
    )

    log("Copernicus-DEM-Kacheln werden geladen und ausgewertet ...")
    sampled_values, tile_details = sample_dem_values(all_lats, all_lons, published_tiles)
    log("DEM-Lesen beendet. Berechne sektor- und entfernungsbezogene Kennwerte ...")
    rows, profile_metrics = calculate_metrics(stations, sampled_values, profile_shape)

    all_land_tiles_ok = not tile_details["failed_published_tiles"] and not tile_details["unlisted_unclassified_tiles"]
    all_local_values_ok = profile_metrics["stations_without_local_dem_value"] == 0
    all_directions_ok = profile_metrics["missing_direction_profiles"] == 0
    all_sector_bands_ok = profile_metrics["missing_sector_band_profiles"] == 0
    missing_sample_fraction = (
        tile_details["missing_dem_sample_values"] / max(1, all_lats.size - len(stations))
    )
    missing_samples_within_tolerance = missing_sample_fraction <= 0.001
    quality_ok = (
        all_land_tiles_ok and all_local_values_ok and all_directions_ok
        and all_sector_bands_ok and missing_samples_within_tolerance
    )

    summary = {
        "script_version": SCRIPT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Copernicus DEM GLO-30 Public (2021 release)",
        "source_attribution": "Copernicus DEM; distributed via AWS Open Data",
        "source_url": BASE_URL,
        "tile_list_url": TILE_LIST_URL,
        "tile_list_retrieved_utc": tile_list_time,
        "tile_list_sha256": tile_list_sha,
        "published_tile_count_in_tile_list": len(published_tiles),
        "source_resolution": "1 arc-second, approximately 30 m",
        "source_data_type": "Digital Surface Model (DSM), includes vegetation/buildings",
        "station_file": str(STATION_FILE_RELATIVE).replace("\\", "/"),
        "station_count": len(stations),
        "direction_sectors": [name.upper() for name, _ in DIRECTIONS],
        "sector_width_degrees": 22.5,
        "rays_per_sector": len(RAY_OFFSETS_DEG),
        "ray_bearing_offsets_degrees": RAY_OFFSETS_DEG.tolist(),
        "profile_step_m": 500,
        "profile_max_distance_m": 30000,
        "distance_bands": [
            {
                "name": name,
                "minimum_distance_m": int(min_d),
                "maximum_distance_m": int(max_d),
                "expected_points_per_ray": int(((DISTANCES_M >= min_d) & (DISTANCES_M <= max_d)).sum()),
            }
            for name, min_d, max_d in DISTANCE_BANDS
        ],
        "minimum_valid_ray_fraction": MIN_VALID_RAY_FRACTION,
        "minimum_valid_rays_per_sector": MIN_VALID_RAYS_PER_SECTOR,
        "dem_sample_count": int(all_lats.size),
        "tile_details": tile_details,
        **profile_metrics,
        "quality_checks": {
            "all_required_land_tiles_read": all_land_tiles_ok,
            "all_stations_have_local_dem_height": all_local_values_ok,
            "all_stations_have_16_direction_profiles": all_directions_ok,
            "all_direction_distance_bands_have_enough_valid_rays": all_sector_bands_ok,
            "missing_dem_sample_fraction": round(missing_sample_fraction, 8),
            "missing_dem_samples_below_0_1_percent": missing_samples_within_tolerance,
            "quality_passed": quality_ok,
        },
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "output_csv": str(csv_path.relative_to(root)).replace("\\", "/"),
        "method": (
            "Je Station und 16 Windrichtungssektoren (22,5 Grad) werden fünf Geländestrahlen "
            "innerhalb des Sektors ausgewertet. Jeder Strahl enthält DEM-Abfragen alle 500 m "
            "bis 30 km. Pro Strahl wird je Entfernungsbereich der größte Höhenwinkel relativ "
            "zur lokalen DEM-Höhe bestimmt. Der Sektorwert ist der Median der gültigen "
            "Strahl-Horizontwinkel; zusätzlich wird der größte Strahlwert ausgewiesen."
        ),
        "limitations": [
            "Copernicus GLO-30 ist ein DSM und kann Vegetation und Gebäude enthalten.",
            "Die 16 Sektorwerte sind statische topografische Merkmale, keine fertigen meteorologischen Korrekturfaktoren.",
            "Die Werte dürfen nicht unmittelbar als Temperatur-, Niederschlags- oder Windkorrektur verwendet werden, ohne historische Validierung.",
            "Nur die ausdrücklich bekannte, nicht veröffentlichte offene Meereskachel N55/E007 wird mit 0 m angesetzt.",
        ],
        "note": (
            "Die Datei ist als statische Stationsreferenz für JONAS gedacht. Sie wird nicht "
            "bei jedem Prognoselauf neu geladen. stations.csv, Modellskripte, Importer und "
            "Workflows werden nicht verändert."
        ),
    }

    if not quality_ok:
        failed_dir = root / "analysis/jonas/output/station_terrain_failed"
        failed_csv = failed_dir / "station_terrain_failed.csv"
        failed_summary = failed_dir / "station_terrain_failed_summary.json"
        summary["output_csv"] = str(failed_csv.relative_to(root)).replace("\\", "/")
        write_outputs(failed_csv, failed_summary, rows, summary)
        log("QUALITÄTSPRÜFUNG NICHT BESTANDEN – finale Referenzdatei wurde NICHT erzeugt/ersetzt.")
        log(f"Diagnose-CSV: {failed_csv}")
        log(f"Diagnose-Zusammenfassung: {failed_summary}")
        return 2

    log("Qualitätsprüfung bestanden. Schreibe finale Stationsreferenz ...")
    write_outputs(csv_path, summary_path, rows, summary)
    log("\nAbgeschlossen.")
    log(f"Stationen: {len(stations)}")
    log(f"Vollständige Richtungsprofile: {profile_metrics['valid_direction_profiles']}/{profile_metrics['expected_direction_profiles']}")
    log(
        f"Sektor-/Entfernungsprofile: "
        f"{profile_metrics['expected_sector_band_profiles'] - profile_metrics['missing_sector_band_profiles']} / "
        f"{profile_metrics['expected_sector_band_profiles']}"
    )
    log(f"Landkacheln erfolgreich: {tile_details['successful_land_tiles']}")
    log(f"Bekannte Meereskacheln mit 0 m: {len(tile_details['ocean_tiles_assumed_zero'])}")
    log(f"Fehlende einzelne DEM-Werte: {tile_details['missing_dem_sample_values']}")
    log(f"Laufzeit: {summary['elapsed_seconds']} Sekunden")
    log(f"Finale CSV: {csv_path}")
    log(f"Zusammenfassung: {summary_path}")
    if is_test:
        log("Hinweis: --limit wurde verwendet; diese Datei ist nur ein Test und nicht die finale 448-Stationen-Referenz.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Abbruch durch Benutzer. Bestehende finale Referenzdateien bleiben unverändert.")
        raise SystemExit(130)
    except Exception as exc:
        log(f"FEHLER: {type(exc).__name__}: {exc}")
        raise SystemExit(1)
