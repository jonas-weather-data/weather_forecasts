#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""0,1°-IDW-Rasterung für die DWD-Monatsvorhersage.

Die Berechnung entspricht dem erfolgreichen dwd_raster_test.py:
- Zellmittelpunkte eines 0,1°-Gitters innerhalb Deutschlands
- acht nächste Stationen in EPSG:3035
- IDW-Gewicht 1 / Distanz²
- flächengewichtetes Gebietsmittel mit cos(Breitengrad)

Stationsnachbarn und Gewichte werden pro Action-Lauf genau einmal aufgebaut.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import shape
from shapely.ops import unary_union


GRID_STEP = 0.1
NEIGHBOURS = 8
IDW_POWER = 2.0
STATE_EXCLUDE = {"Berlin", "Bremen", "Hamburg"}


class RasterInterpolator:
    def __init__(self, root: Path, stations: dict[str, dict[str, str]], expected_areas: list[str]):
        geometry_file = root / "data/reference/germany/gadm41_DEU_1.json"
        if not geometry_file.is_file():
            raise FileNotFoundError(f"Bundeslandgeometrie fehlt: {geometry_file}")

        with geometry_file.open("r", encoding="utf-8") as handle:
            geojson = json.load(handle)

        state_geometries = {}
        for feature in geojson.get("features", []):
            name = str(feature.get("properties", {}).get("NAME_1", "")).strip()
            geometry = feature.get("geometry")
            if name and geometry:
                state_geometries[name] = shape(geometry)
        if not state_geometries:
            raise ValueError("Keine Bundeslandgeometrien in gadm41_DEU_1.json gefunden.")

        country_geometry = unary_union(list(state_geometries.values()))
        min_lon, min_lat, max_lon, max_lat = country_geometry.bounds

        # Zellmittelpunkte auf dem globalen 0,1°-Raster (Offset 0,05°).
        lon_start = math.floor(min_lon * 10.0) / 10.0 + GRID_STEP / 2.0
        lat_start = math.floor(min_lat * 10.0) / 10.0 + GRID_STEP / 2.0
        longitudes = np.arange(lon_start, max_lon, GRID_STEP, dtype=float)
        latitudes = np.arange(lat_start, max_lat, GRID_STEP, dtype=float)
        lon_grid, lat_grid = np.meshgrid(longitudes, latitudes)
        flat_lon = lon_grid.ravel()
        flat_lat = lat_grid.ravel()

        country_mask = contains_xy(country_geometry, flat_lon, flat_lat)
        self.grid_lon = flat_lon[country_mask]
        self.grid_lat = flat_lat[country_mask]
        if len(self.grid_lon) == 0:
            raise ValueError("Das 0,1°-Raster enthält keine Gitterpunkte innerhalb Deutschlands.")

        self.area_masks: dict[str, np.ndarray] = {
            "Deutschland": np.ones(len(self.grid_lon), dtype=bool)
        }
        for state, geometry in state_geometries.items():
            if state in STATE_EXCLUDE:
                continue
            self.area_masks[state] = contains_xy(geometry, self.grid_lon, self.grid_lat)

        missing_areas = [area for area in expected_areas if area not in self.area_masks]
        empty_areas = [
            area for area in expected_areas
            if area in self.area_masks and not np.any(self.area_masks[area])
        ]
        if missing_areas or empty_areas:
            details = []
            if missing_areas:
                details.append("Geometrien fehlen: " + ", ".join(missing_areas))
            if empty_areas:
                details.append("keine Gitterpunkte: " + ", ".join(empty_areas))
            raise ValueError("Ungültige Rastergebiete: " + "; ".join(details))

        self.station_ids = sorted(stations)
        station_coordinates = np.asarray(
            [
                [float(stations[station_id]["longitude"]), float(stations[station_id]["latitude"])]
                for station_id in self.station_ids
            ],
            dtype=float,
        )
        transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
        station_x, station_y = transformer.transform(
            station_coordinates[:, 0], station_coordinates[:, 1]
        )
        grid_x, grid_y = transformer.transform(self.grid_lon, self.grid_lat)
        station_xy = np.column_stack((station_x, station_y))
        grid_xy = np.column_stack((grid_x, grid_y))

        tree = cKDTree(station_xy)
        neighbour_count = min(NEIGHBOURS, len(station_xy))
        distances, indices = tree.query(grid_xy, k=neighbour_count, workers=-1)
        if neighbour_count == 1:
            distances = distances[:, np.newaxis]
            indices = indices[:, np.newaxis]

        distances = np.maximum(distances, 0.001)
        weights = 1.0 / np.power(distances, IDW_POWER)
        exact = distances[:, 0] <= 1.0
        if np.any(exact):
            weights[exact, :] = 0.0
            weights[exact, 0] = 1.0
        weights /= weights.sum(axis=1, keepdims=True)

        self.neighbour_indices = indices.astype(np.int32)
        self.base_weights = weights.astype(np.float64)
        self.station_index = {
            station_id: index for index, station_id in enumerate(self.station_ids)
        }
        self.mean_nearest_distance_km = float(np.mean(distances[:, 0]) / 1000.0)

    @property
    def grid_count(self) -> int:
        return len(self.grid_lon)

    def area_means(self, values_by_station: dict[str, float]) -> dict[str, float]:
        """Rasterisiert einen Tag und liefert flächengewichtete Mittel je Gebiet."""
        station_values = np.full(len(self.station_ids), np.nan, dtype=float)
        for station_id, value in values_by_station.items():
            index = self.station_index.get(station_id)
            if index is not None and value is not None and math.isfinite(float(value)):
                station_values[index] = float(value)

        neighbour_values = station_values[self.neighbour_indices]
        valid_neighbours = np.isfinite(neighbour_values)
        effective_weights = self.base_weights * valid_neighbours
        weight_sum = effective_weights.sum(axis=1)
        numerator = np.nansum(neighbour_values * effective_weights, axis=1)
        grid_values = np.divide(
            numerator,
            weight_sum,
            out=np.full(len(weight_sum), np.nan, dtype=float),
            where=weight_sum > 0,
        )

        results: dict[str, float] = {}
        for area, mask in self.area_masks.items():
            valid_cells = mask & np.isfinite(grid_values)
            if not np.any(valid_cells):
                continue
            area_weights = np.cos(np.radians(self.grid_lat[valid_cells]))
            results[area] = float(
                np.average(grid_values[valid_cells], weights=area_weights)
            )
        return results
