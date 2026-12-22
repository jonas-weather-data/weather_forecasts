#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""0,1°-IDW-Rasterung für die DWD-Monatsvorhersage."""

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
    """Gemeinsames Deutschlandraster mit eigenen Stationsnetzen je Parameter."""

    def __init__(
        self,
        root: Path,
        station_networks: dict[str, dict[str, dict[str, str]]],
        expected_areas: list[str],
    ) -> None:
        geometry_file = root / "data/reference/germany/gadm41_DEU_1.json"

        if not geometry_file.is_file():
            raise FileNotFoundError(
                f"Bundeslandgeometrie fehlt: {geometry_file}"
            )

        with geometry_file.open("r", encoding="utf-8") as handle:
            geojson = json.load(handle)

        geometries = {}

        for feature in geojson.get("features", []):
            name = str(
                feature.get("properties", {}).get("NAME_1", "")
            ).strip()

            geometry = feature.get("geometry")

            if name and geometry:
                geometries[name] = shape(geometry)

        if not geometries:
            raise ValueError(
                "Keine Bundeslandgeometrien gefunden."
            )

        country = unary_union(list(geometries.values()))

        min_lon, min_lat, max_lon, max_lat = country.bounds

        lon_start = (
            math.floor(min_lon * 10.0) / 10.0 + GRID_STEP / 2.0
        )
        lat_start = (
            math.floor(min_lat * 10.0) / 10.0 + GRID_STEP / 2.0
        )

        longitudes = np.arange(
            lon_start, max_lon, GRID_STEP, dtype=float
        )
        latitudes = np.arange(
            lat_start, max_lat, GRID_STEP, dtype=float
        )

        lon_grid, lat_grid = np.meshgrid(
            longitudes, latitudes
        )

        flat_lon = lon_grid.ravel()
        flat_lat = lat_grid.ravel()

        country_mask = contains_xy(
            country, flat_lon, flat_lat
        )

        self.grid_lon = flat_lon[country_mask]
        self.grid_lat = flat_lat[country_mask]

        if not len(self.grid_lon):
            raise ValueError(
                "Das Raster enthält keine Gitterpunkte innerhalb Deutschlands."
            )

        self.area_masks = {
            "Deutschland": np.ones(
                len(self.grid_lon), dtype=bool
            )
        }

        for state, geometry in geometries.items():
            if state not in STATE_EXCLUDE:
                self.area_masks[state] = contains_xy(
                    geometry,
                    self.grid_lon,
                    self.grid_lat,
                )

        missing = [
            area for area in expected_areas
            if area not in self.area_masks
        ]

        empty = [
            area for area in expected_areas
            if area in self.area_masks
            and not np.any(self.area_masks[area])
        ]

        if missing or empty:
            raise ValueError(
                f"Ungültige Rastergebiete. "
                f"Fehlend: {missing}; ohne Gitterpunkte: {empty}"
            )

        transformer = Transformer.from_crs(
            "EPSG:4326",
            "EPSG:3035",
            always_xy=True,
        )

        grid_x, grid_y = transformer.transform(
            self.grid_lon,
            self.grid_lat,
        )

        grid_xy = np.column_stack((grid_x, grid_y))

        self.networks = {}
        self.mean_nearest_distance_km = {}

        for parameter, stations in station_networks.items():

            station_ids = sorted(stations)

            if not station_ids:
                raise ValueError(
                    f"Kein Stationsnetz für {parameter} vorhanden."
                )

            coordinates = np.asarray(
                [
                    [
                        float(stations[sid]["longitude"]),
                        float(stations[sid]["latitude"]),
                    ]
                    for sid in station_ids
                ],
                dtype=float,
            )

            station_x, station_y = transformer.transform(
                coordinates[:, 0],
                coordinates[:, 1],
            )

            station_xy = np.column_stack(
                (station_x, station_y)
            )

            tree = cKDTree(station_xy)

            k = min(NEIGHBOURS, len(station_ids))

            distances, indices = tree.query(
                grid_xy,
                k=k,
                workers=-1,
            )

            if k == 1:
                distances = distances[:, np.newaxis]
                indices = indices[:, np.newaxis]

            distances = np.maximum(distances, 0.001)

            weights = 1.0 / np.power(
                distances,
                IDW_POWER,
            )

            exact = distances[:, 0] <= 1.0

            if np.any(exact):
                weights[exact, :] = 0.0
                weights[exact, 0] = 1.0

            weights /= weights.sum(
                axis=1,
                keepdims=True,
            )

            self.networks[parameter] = {
                "station_ids": station_ids,
                "station_index": {
                    sid: index
                    for index, sid in enumerate(station_ids)
                },
                "neighbour_indices": indices.astype(np.int32),
                "base_weights": weights.astype(np.float64),
            }

            self.mean_nearest_distance_km[parameter] = (
                float(np.mean(distances[:, 0]) / 1000.0)
            )

    @property
    def grid_count(self) -> int:
        return len(self.grid_lon)

    def station_count(self, parameter: str) -> int:
        return len(
            self.networks[parameter]["station_ids"]
        )

    def area_means(
        self,
        values_by_station: dict[str, float],
        parameter: str,
    ) -> dict[str, float]:

        network = self.networks[parameter]

        station_ids = network["station_ids"]
        station_index = network["station_index"]
        neighbour_indices = network["neighbour_indices"]
        base_weights = network["base_weights"]

        station_values = np.full(
            len(station_ids),
            np.nan,
            dtype=float,
        )

        for station_id, value in values_by_station.items():

            index = station_index.get(station_id)

            if index is None or value is None:
                continue

            numeric_value = float(value)

            if math.isfinite(numeric_value):
                station_values[index] = numeric_value

        neighbour_values = station_values[
            neighbour_indices
        ]

        valid = np.isfinite(neighbour_values)

        effective_weights = base_weights * valid

        weight_sum = effective_weights.sum(axis=1)

        numerator = np.nansum(
            neighbour_values * effective_weights,
            axis=1,
        )

        grid_values = np.divide(
            numerator,
            weight_sum,
            out=np.full(
                len(weight_sum),
                np.nan,
                dtype=float,
            ),
            where=weight_sum > 0,
        )

        results = {}

        for area, mask in self.area_masks.items():

            valid_cells = mask & np.isfinite(
                grid_values
            )

            if not np.any(valid_cells):
                continue

            area_weights = np.cos(
                np.radians(
                    self.grid_lat[valid_cells]
                )
            )

            results[area] = float(
                np.average(
                    grid_values[valid_cells],
                    weights=area_weights,
                )
            )

        return results