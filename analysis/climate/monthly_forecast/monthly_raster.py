#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""0,1°-IDW-Rasterung für die DWD-Monatsvorhersage.

Die Interpolationsparameter werden je Parameter festgelegt. Die Temperatur
verwendet das abschließend optimierte Verfahren; Niederschlag und
Sonnenschein behalten ihre bisherige IDW-Einstellung.
"""

from __future__ import annotations

import csv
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
STATE_EXCLUDE = {"Berlin", "Bremen", "Hamburg"}

# Verbindliche Parameter je Messgröße.
# Temperatur: abschließend optimiertes deutschlandweites Verfahren.
# Niederschlag und Sonnenschein: bisheriges Produktionsverfahren.
PARAMETER_INTERPOLATION = {
    "TTT": {
        "neighbours": 12,
        "idw_power": 0.5,
        "height_scale_m": None,
    },
    "RR1c": {
        "neighbours": 8,
        "idw_power": 2.0,
        "height_scale_m": None,
    },
    "SunD1": {
        "neighbours": 8,
        "idw_power": 2.0,
        "height_scale_m": 350.0,
    },
}

# Die geschätzte Geländehöhenfläche bleibt exakt beim bisherigen Verfahren.
# Sie ist nur die Bezugsfläche für die Sonnenschein-Höhengewichtung.
ELEVATION_NEIGHBOURS = 8
ELEVATION_IDW_POWER = 2.0

SUNSHINE_PARAMETER = "SunD1"


def normalize_station_id(value: object) -> str:
    """Normalisiert DWD-Stationsnummern auf fünf Stellen."""

    station_id = str(value or "").strip()

    if station_id.endswith(".0"):
        station_id = station_id[:-2]

    if station_id.isdigit():
        return station_id.zfill(5)

    return station_id


class RasterInterpolator:
    """Gemeinsames Deutschlandraster mit eigenen Stationsnetzen je Parameter."""

    def __init__(
        self,
        root: Path,
        station_networks: dict[str, dict[str, dict[str, str]]],
        expected_areas: list[str],
    ) -> None:

        geometry_file = (
            root / "data/reference/germany/gadm41_DEU_1.json"
        )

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
            lon_start,
            max_lon,
            GRID_STEP,
            dtype=float,
        )

        latitudes = np.arange(
            lat_start,
            max_lat,
            GRID_STEP,
            dtype=float,
        )

        lon_grid, lat_grid = np.meshgrid(
            longitudes,
            latitudes,
        )

        flat_lon = lon_grid.ravel()
        flat_lat = lat_grid.ravel()

        country_mask = contains_xy(
            country,
            flat_lon,
            flat_lat,
        )

        self.grid_lon = flat_lon[country_mask]
        self.grid_lat = flat_lat[country_mask]

        if not len(self.grid_lon):
            raise ValueError(
                "Das Raster enthält keine Gitterpunkte innerhalb Deutschlands."
            )

        self.area_masks = {
            "Deutschland": np.ones(
                len(self.grid_lon),
                dtype=bool,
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

        grid_xy = np.column_stack(
            (grid_x, grid_y)
        )

        # ---------------------------------------------------------
        # Stationshöhen für die Sonnenschein-Höhengewichtung
        # ---------------------------------------------------------

        height_by_id = {}

        # Zunächst Höhenangaben aus den übergebenen Stationsdaten
        # übernehmen, sofern vorhanden.
        all_stations = {}

        for stations in station_networks.values():
            all_stations.update(stations)

        for station_id, station in all_stations.items():

            try:
                height = float(station["stationshoehe"])

                if math.isfinite(height):
                    height_by_id[
                        normalize_station_id(station_id)
                    ] = height

            except (KeyError, TypeError, ValueError):
                continue

        # Fehlende Höhen aus der zentralen Stationsdatei ergänzen.
        height_file = (
            root / "data/reference/germany/stations.csv"
        )

        if height_file.is_file():

            try:
                with height_file.open(
                    "r",
                    encoding="utf-8-sig",
                    newline="",
                ) as handle:

                    sample = handle.read(4096)
                    handle.seek(0)

                    try:
                        dialect = csv.Sniffer().sniff(
                            sample,
                            delimiters=",;\t",
                        )
                    except csv.Error:
                        dialect = csv.excel

                    reader = csv.DictReader(
                        handle,
                        dialect=dialect,
                    )

                    for row in reader:

                        normalized = {
                            str(key).strip().casefold(): value
                            for key, value in row.items()
                            if key is not None
                        }

                        station_id = normalize_station_id(
                            normalized.get("station_id")
                        )

                        raw_height = normalized.get(
                            "stationshoehe"
                        )

                        if not station_id or raw_height in (
                            None,
                            "",
                        ):
                            continue

                        try:
                            height = float(
                                str(raw_height).strip().replace(",", ".")
                            )

                            if math.isfinite(height):
                                height_by_id[station_id] = height

                        except (TypeError, ValueError):
                            continue

            except (OSError, csv.Error, UnicodeError):
                # Die Höhengewichtung ist optional.
                # Ein Fehler beim Lesen darf die Monatsvorhersage
                # nicht verhindern.
                pass

        self.station_height_by_id = height_by_id
        self.grid_elevation = None

        elevation_coordinates = []
        elevations = []

        for station_id, station in all_stations.items():

            height = height_by_id.get(
                normalize_station_id(station_id)
            )

            if height is None:
                continue

            try:
                longitude = float(station["longitude"])
                latitude = float(station["latitude"])

            except (KeyError, TypeError, ValueError):
                continue

            if not all(
                math.isfinite(value)
                for value in (longitude, latitude, height)
            ):
                continue

            elevation_coordinates.append(
                [longitude, latitude]
            )

            elevations.append(height)

        # Die Höhenfläche bleibt mit den bisherigen 8 Nachbarn und
        # der bisherigen Distanzpotenz 2.0 unverändert.
        if elevations:

            elevation_coordinates = np.asarray(
                elevation_coordinates,
                dtype=float,
            )

            elevation_x, elevation_y = transformer.transform(
                elevation_coordinates[:, 0],
                elevation_coordinates[:, 1],
            )

            elevation_xy = np.column_stack(
                (elevation_x, elevation_y)
            )

            elevation_tree = cKDTree(elevation_xy)

            elevation_k = min(
                ELEVATION_NEIGHBOURS,
                len(elevations),
            )

            elevation_distances, elevation_indices = (
                elevation_tree.query(
                    grid_xy,
                    k=elevation_k,
                    workers=-1,
                )
            )

            if elevation_k == 1:

                elevation_distances = (
                    elevation_distances[:, np.newaxis]
                )

                elevation_indices = (
                    elevation_indices[:, np.newaxis]
                )

            elevation_distances = np.maximum(
                elevation_distances,
                0.001,
            )

            elevation_weights = 1.0 / np.power(
                elevation_distances,
                ELEVATION_IDW_POWER,
            )

            elevation_weights /= elevation_weights.sum(
                axis=1,
                keepdims=True,
            )

            elevation_values = np.asarray(
                elevations,
                dtype=float,
            )

            self.grid_elevation = np.sum(
                elevation_values[elevation_indices]
                * elevation_weights,
                axis=1,
            )

        # ---------------------------------------------------------
        # Stationsnetze und IDW-Gewichte je Parameter
        # ---------------------------------------------------------

        self.networks = {}
        self.mean_nearest_distance_km = {}
        self.parameter_config = {}

        for parameter, stations in station_networks.items():

            if parameter not in PARAMETER_INTERPOLATION:
                raise ValueError(
                    f"Keine Interpolationskonfiguration für {parameter}."
                )

            config = PARAMETER_INTERPOLATION[parameter]
            neighbours = int(config["neighbours"])
            idw_power = float(config["idw_power"])
            height_scale_m = config["height_scale_m"]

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

            k = min(
                neighbours,
                len(station_ids),
            )

            distances, indices = tree.query(
                grid_xy,
                k=k,
                workers=-1,
            )

            if k == 1:

                distances = distances[:, np.newaxis]
                indices = indices[:, np.newaxis]

            distances = np.maximum(
                distances,
                0.001,
            )

            weights = 1.0 / np.power(
                distances,
                idw_power,
            )

            exact = distances[:, 0] <= 1.0

            if np.any(exact):

                weights[exact, :] = 0.0
                weights[exact, 0] = 1.0

            # -----------------------------------------------------
            # Zusätzliche Höhengewichtung ausschließlich für SunD1
            # -----------------------------------------------------

            if (
                parameter == SUNSHINE_PARAMETER
                and height_scale_m is not None
                and self.grid_elevation is not None
            ):

                station_elevations = np.asarray(
                    [
                        height_by_id.get(
                            normalize_station_id(sid),
                            np.nan,
                        )
                        for sid in station_ids
                    ],
                    dtype=float,
                )

                neighbour_elevations = station_elevations[
                    indices
                ]

                valid_elevations = np.isfinite(
                    neighbour_elevations
                )

                height_difference = np.where(
                    valid_elevations,
                    neighbour_elevations
                    - self.grid_elevation[:, np.newaxis],
                    0.0,
                )

                height_weights = np.exp(
                    -0.5
                    * np.square(
                        height_difference
                        / float(height_scale_m)
                    )
                )

                # Stationen ohne Höhenangabe behalten
                # ihr bisheriges Distanzgewicht.
                height_weights = np.where(
                    valid_elevations,
                    height_weights,
                    1.0,
                )

                weights *= height_weights

                # Exakte Stationspositionen bleiben unverändert.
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

            self.parameter_config[parameter] = {
                "neighbours": neighbours,
                "idw_power": idw_power,
                "height_scale_m": height_scale_m,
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

    def method_description(self, parameter: str) -> str:
        """Liefert die tatsächlich verwendete Interpolationsmethode."""

        config = self.parameter_config[parameter]

        description = (
            f"IDW {config['neighbours']} nächste Stationen | "
            f"1/Distanz^{config['idw_power']:g}"
        )

        height_scale_m = config["height_scale_m"]
        if height_scale_m is not None:
            description += (
                f" | dynamische Höhenähnlichkeit {float(height_scale_m):g} m"
            )

        return description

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

        valid = np.isfinite(
            neighbour_values
        )

        effective_weights = base_weights * valid

        weight_sum = effective_weights.sum(
            axis=1
        )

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
