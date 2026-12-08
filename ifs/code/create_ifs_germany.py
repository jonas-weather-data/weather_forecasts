
import os
import time
import math
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.spatial import cKDTree
from pyproj import Transformer
from shapely.ops import unary_union
from shapely import vectorized


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATION_FILE = os.path.join(BASE_DIR, "stationsdaten.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "ifs_archive")

API_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
MODEL = "ecmwf_ifs"
RUN_HOUR_UTC = 0
FORECAST_DAYS = 15
TIMEOUT = 120
MAX_RETRIES = 3
MAX_WORKERS = 5
BATCH_SIZE = 25

PARAMETERS = {
    "TTT": ("Temperaturmittel", "°C"),
    "TX": ("Tageshöchsttemperatur", "°C"),
    "TN": ("Tagestiefsttemperatur", "°C"),
    "TGK": ("Temperaturspanne", "K"),
    "RR1c": ("Niederschlag", "mm"),
    "FX1": ("Maximale Windböe", "m/s"),
    "SunD1": ("Sonnenscheindauer", "h")
}


SHAPEFILE = os.path.join(BASE_DIR, "gadm41_DEU_1.json")
MAP_OUTPUT_DIR = os.path.join(BASE_DIR, "ifs_maps")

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
    "TX": "tx",
    "TN": "tn",
    "TGK": "tg",
    "TTT": "tt",
    "SunD1": "sonne",
    "RR1c": "niederschlag",
    "FX1": "wind"
}


def log(message):
    print(message, flush=True)


def get_run_date():
    return datetime.now(timezone.utc).date()


def get_run_string(run_date):
    return f"{run_date.isoformat()}T{RUN_HOUR_UTC:02d}:00"


def load_station_data():
    if not os.path.exists(STATION_FILE):
        raise FileNotFoundError(STATION_FILE)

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
            f"Fehlende Spalten in stationsdaten.csv: {sorted(missing_columns)}"
        )

    stations["mosmix_code"] = stations["mosmix_code"].str.strip()

    if stations["mosmix_code"].duplicated().any():
        raise ValueError("Doppelte mosmix_code in stationsdaten.csv.")

    stations["latitude"] = pd.to_numeric(
        stations["latitude"], errors="raise"
    )
    stations["longitude"] = pd.to_numeric(
        stations["longitude"], errors="raise"
    )
    stations["stationshoehe"] = pd.to_numeric(
        stations["stationshoehe"], errors="coerce"
    )

    if stations.empty:
        raise ValueError("Keine Stationsdaten gefunden.")

    if not np.isfinite(
        stations[["latitude", "longitude"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Ungültige Stationskoordinaten.")

    return stations.reset_index(drop=True)


def fetch_station_batch(start_index, batch, run_string):
    latitudes = ",".join(
        f"{float(row.latitude):.5f}" for row in batch.itertuples()
    )
    longitudes = ",".join(
        f"{float(row.longitude):.5f}" for row in batch.itertuples()
    )

    params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "models": MODEL,
        "run": run_string,
        "timezone": "UTC",
        "forecast_days": FORECAST_DAYS,
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "hourly": "temperature_2m,precipitation,sunshine_duration",
        "daily": (
            "temperature_2m_max,temperature_2m_min,wind_gusts_10m_max"
        )
    }

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(
                API_URL, params=params, timeout=TIMEOUT
            )
            response.raise_for_status()
            data = response.json()

            if isinstance(data, dict) and data.get("error"):
                raise ValueError(
                    data.get("reason", "Open-Meteo API-Fehler")
                )

            if isinstance(data, dict):
                data = [data]

            if not isinstance(data, list) or len(data) != len(batch):
                raise ValueError(
                    f"Unerwartete API-Antwort: erwartet {len(batch)} "
                    f"Standorte, erhalten "
                    f"{len(data) if isinstance(data, list) else type(data).__name__}."
                )

            for location_index, location_data in enumerate(data):
                if not isinstance(location_data, dict):
                    raise ValueError(
                        f"Ungültige Antwort für Standort "
                        f"{start_index + location_index}."
                    )

                if "hourly" not in location_data or "daily" not in location_data:
                    raise ValueError(
                        f"API-Antwort für Standort "
                        f"{start_index + location_index} "
                        "enthält keine Stunden- oder Tageswerte."
                    )

                missing_hourly = {
                    "time", "temperature_2m",
                    "precipitation", "sunshine_duration"
                } - set(location_data["hourly"])

                if missing_hourly:
                    raise ValueError(
                        f"API-Antwort für Standort "
                        f"{start_index + location_index}: "
                        f"fehlende Stundenfelder {sorted(missing_hourly)}."
                    )

                missing_daily = {
                    "time", "temperature_2m_max",
                    "temperature_2m_min", "wind_gusts_10m_max"
                } - set(location_data["daily"])

                if missing_daily:
                    raise ValueError(
                        f"API-Antwort für Standort "
                        f"{start_index + location_index}: "
                        f"fehlende Tagesfelder {sorted(missing_daily)}."
                    )

            return start_index, data

        except (requests.RequestException, ValueError) as error:
            last_error = error

            if attempt < MAX_RETRIES:
                time.sleep(attempt * 3)

    raise RuntimeError(
        f"Abruf für Stationsblock ab Index {start_index} "
        f"nach {MAX_RETRIES} Versuchen fehlgeschlagen: {last_error}"
    )


def load_forecasts(stations, run_date):
    run_string = get_run_string(run_date)
    forecasts = [None] * len(stations)

    batches = [
        (start, stations.iloc[start:start + BATCH_SIZE])
        for start in range(0, len(stations), BATCH_SIZE)
    ]

    log(
        f"Lade ECMWF IFS ({MODEL}) für {len(stations)} Stationen in "
        f"{len(batches)} API-Anfragen, Modelllauf {run_string} UTC."
    )

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                fetch_station_batch, start, batch, run_string
            ): start
            for start, batch in batches
        }

        completed = 0

        for future in as_completed(futures):
            start_index, batch_data = future.result()

            for offset, location_data in enumerate(batch_data):
                forecasts[start_index + offset] = location_data

            completed += len(batch_data)
            log(f"[{completed}/{len(stations)}] Stationen geladen.")

    if any(item is None for item in forecasts):
        raise RuntimeError(
            "Nicht für alle Stationen wurden Prognosedaten geladen."
        )

    return forecasts


def validate_forecast_dates(forecasts):
    reference_dates = forecasts[0]["daily"]["time"]

    if not reference_dates:
        raise RuntimeError("Die API hat keine Prognosetage geliefert.")

    for index, forecast in enumerate(forecasts):
        dates = forecast["daily"]["time"]

        if dates != reference_dates:
            raise RuntimeError(
                f"Unterschiedlicher Prognosezeitraum bei Station "
                f"Index {index}: {dates} statt {reference_dates}."
            )

        hourly_times = forecast["hourly"]["time"]

        if not hourly_times:
            raise RuntimeError(
                f"Keine Stundenwerte für Station Index {index}."
            )

        for date_string in reference_dates:
            next_date = (
                datetime.strptime(date_string, "%Y-%m-%d").date()
                + timedelta(days=1)
            ).isoformat()

            start_time = f"{date_string}T00:00"
            end_time = f"{next_date}T00:00"

            count = sum(
                start_time < timestamp <= end_time
                for timestamp in hourly_times
            )

            if count != 24:
                raise RuntimeError(
                    f"Station Index {index}, {date_string}: "
                    f"{count} statt 24 Stundenwerte."
                )

    log(
        f"Prognosezeitraum geprüft: {len(reference_dates)} Tage "
        f"vom {reference_dates[0]} bis {reference_dates[-1]}."
    )

    return reference_dates


def get_daily_value(daily, parameter, date_string):
    dates = daily.get("time", [])

    try:
        index = dates.index(date_string)
    except ValueError:
        return np.nan

    values = daily.get(parameter)

    if values is None or index >= len(values) or values[index] is None:
        return np.nan

    return float(values[index])


def get_hourly_daily_sum(hourly, parameter, date_string, station_code):
    times = hourly.get("time", [])
    values = hourly.get(parameter, [])

    next_date = (
        datetime.strptime(date_string, "%Y-%m-%d").date()
        + timedelta(days=1)
    ).isoformat()

    start_time = f"{date_string}T00:00"
    end_time = f"{next_date}T00:00"

    selected = [
        value
        for timestamp, value in zip(times, values)
        if start_time < timestamp <= end_time
    ]

    if len(selected) != 24:
        raise ValueError(
            f"{parameter} für Station {station_code} am {date_string}: "
            f"{len(selected)} statt 24 Stundenwerte erhalten."
        )

    if any(
        value is None or not np.isfinite(float(value))
        for value in selected
    ):
        missing = sum(
            value is None or not np.isfinite(float(value))
            for value in selected
        )

        raise ValueError(
            f"{parameter} für Station {station_code} am {date_string}: "
            f"{missing} fehlende oder ungültige Stundenwerte."
        )

    return float(np.sum(np.asarray(selected, dtype=float)))


def get_daily_mean_temperature(hourly, date_string):
    times = hourly.get("time", [])
    values = hourly.get("temperature_2m", [])

    selected = [
        float(value)
        for timestamp, value in zip(times, values)
        if timestamp.startswith(date_string) and value is not None
    ]

    if len(selected) != 24:
        raise ValueError(
            f"Für {date_string} wurden {len(selected)} statt 24 "
            "stündlicher Temperaturwerte geliefert."
        )

    return float(np.mean(selected))


def calculate_station_values(stations, forecasts, forecast_date, day_offset):
    date_string = forecast_date.isoformat()
    results = []

    for index, station in stations.iterrows():
        data = forecasts[index]
        daily = data["daily"]
        hourly = data["hourly"]

        temperature_mean = get_daily_mean_temperature(
            hourly, date_string
        )

        temperature_max = get_daily_value(
            daily, "temperature_2m_max", date_string
        )

        temperature_min = get_daily_value(
            daily, "temperature_2m_min", date_string
        )

        precipitation = get_hourly_daily_sum(
            hourly, "precipitation",
            date_string, station["mosmix_code"]
        )

        max_gust = get_daily_value(
            daily, "wind_gusts_10m_max", date_string
        )

        sunshine = get_hourly_daily_sum(
            hourly, "sunshine_duration",
            date_string, station["mosmix_code"]
        ) / 3600.0

        values_by_parameter = {
            "TTT": temperature_mean,
            "TX": temperature_max,
            "TN": temperature_min,
            "TGK": (
                temperature_max - temperature_min
                if np.isfinite(temperature_max)
                and np.isfinite(temperature_min)
                else np.nan
            ),
            "RR1c": (
                round(precipitation, 1)
                if np.isfinite(precipitation)
                else np.nan
            ),
            "FX1": max_gust,
            "SunD1": (
                round(sunshine, 1)
                if np.isfinite(sunshine)
                else np.nan
            )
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
        OUTPUT_DIR, f"ifs_{run_date.strftime('%Y-%m')}.csv.gz"
    )

    if os.path.exists(output_file):
        existing_df = pd.read_csv(
            output_file, compression="gzip"
        )

        existing_df["run_date"] = existing_df["run_date"].astype(str)

        existing_df = existing_df[
            existing_df["run_date"] != run_date.isoformat()
        ]

        result_df = pd.concat(
            [existing_df, result_df], ignore_index=True
        )

    temp_output = output_file + ".tmp"

    try:
        result_df.to_csv(
            temp_output, index=False, compression="gzip"
        )
        os.replace(temp_output, output_file)
    finally:
        if os.path.exists(temp_output):
            os.remove(temp_output)

    return output_file, len(result_df)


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

    data["value"] = pd.to_numeric(
        data["value"], errors="coerce"
    )

    if parameter == "FX1":
        data["value"] = data["value"] * 3.6

    data["latitude"] = pd.to_numeric(
        data["latitude"], errors="coerce"
    )

    data["longitude"] = pd.to_numeric(
        data["longitude"], errors="coerce"
    )

    data = data.dropna(
        subset=["value", "latitude", "longitude"]
    )

    if data.empty:
        raise ValueError(
            f"Keine Stationswerte für {parameter} am {forecast_date}."
        )

    data = data.drop_duplicates(
        subset="station_id", keep="first"
    )

    geometry = gpd.points_from_xy(
        data["longitude"], data["latitude"]
    )

    return gpd.GeoDataFrame(
        data, geometry=geometry, crs="EPSG:4326"
    )


def interpolate(
    germany, gdf, parameter,
    resolution_x=400, resolution_y=500,
    neighbors=8, power=2.0
):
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

    station_coordinates = np.column_stack(
        (station_x, station_y)
    )

    station_values = valid[parameter].to_numpy(dtype=float)

    xmin, ymin, xmax, ymax = germany.total_bounds

    x_values = np.linspace(xmin, xmax, resolution_x)
    y_values = np.linspace(ymin, ymax, resolution_y)

    grid_x, grid_y = np.meshgrid(x_values, y_values)

    projected_x, projected_y = transformer.transform(
        grid_x, grid_y
    )

    grid_coordinates = np.column_stack(
        (projected_x.ravel(), projected_y.ravel())
    )

    tree = cKDTree(station_coordinates)
    k = min(neighbors, len(valid))

    distances, indices = tree.query(
        grid_coordinates, k=k
    )

    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    weights = 1.0 / np.maximum(distances, 0.001) ** power

    exact = distances[:, 0] < 0.001

    interpolated = (
        np.sum(weights * station_values[indices], axis=1)
        / np.sum(weights, axis=1)
    )

    interpolated[exact] = station_values[
        indices[exact, 0]
    ]

    interpolated = interpolated.reshape(grid_x.shape)

    geometry = unary_union(germany.geometry)

    inside = vectorized.contains(
        geometry, grid_x, grid_y
    )

    interpolated = np.ma.masked_where(
        ~inside, interpolated
    )

    return grid_x, grid_y, interpolated


def calculate_label_positions(
    ax, gdf, min_distance=24, iterations=7
):
    if gdf.empty:
        return {}

    xy = ax.transData.transform([
        (point.x, point.y) for point in gdf.geometry
    ])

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

    for state in sorted(
        gdf["bundesland"].dropna().unique()
    ):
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
        0, 0.995, "ECMWF-IFS-Prognose",
        transform=ax.transAxes, fontsize=11,
        fontweight="bold", va="top", color="#555555"
    )

    ax.text(
        0, 0.963, "Lauf",
        transform=ax.transAxes, fontsize=10.5,
        va="top", color="#777777"
    )

    ax.text(
        1, 0.963, f"{run_date} 00z",
        transform=ax.transAxes, fontsize=10.5,
        ha="right", va="top", color="#333333"
    )

    ax.text(
        0, 0.925, "Erstellt am",
        transform=ax.transAxes, fontsize=10.5,
        va="top", color="#777777"
    )

    ax.text(
        1, 0.925,
        created_at.strftime("%d.%m.%Y %H:%M:%S") + " Uhr",
        transform=ax.transAxes, fontsize=10.5,
        ha="right", va="top", color="#333333"
    )

    ax.plot(
        [0, 1], [0.875, 0.875],
        transform=ax.transAxes, color="#bdbdbd",
        linewidth=0.8, clip_on=False
    )

    columns = [
        (0.68, "MAX"),
        (0.84, "Ø"),
        (0.98, "MIN")
    ]

    ax.text(
        0, 0.845, "Bundesland",
        transform=ax.transAxes, fontsize=11,
        fontweight="bold", va="top", color="#333333"
    )

    for x, label in columns:
        ax.text(
            x, 0.845, label,
            transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", ha="center",
            va="top", color=accent
        )

    ax.plot(
        [0, 1], [0.805, 0.805],
        transform=ax.transAxes, color="#bdbdbd",
        linewidth=0.8, clip_on=False
    )

    y = 0.775

    for _, row in state_df.iterrows():
        ax.text(
            0, y, row["bundesland"],
            transform=ax.transAxes, fontsize=10.5,
            va="center", color="#333333"
        )

        for (x, _), value in zip(
            columns,
            [row["max"], row["mean"], row["min"]]
        ):
            ax.text(
                x, y, format_value(value),
                transform=ax.transAxes, fontsize=10.5,
                ha="center", va="center", color="#333333"
            )

        y -= 0.0415

    y -= 0.012

    ax.plot(
        [0, 1], [y + 0.021, y + 0.021],
        transform=ax.transAxes, color="#bdbdbd",
        linewidth=0.8, clip_on=False
    )

    ax.text(
        0, y, "Deutschland",
        transform=ax.transAxes, fontsize=11,
        fontweight="bold", va="center", color="#222222"
    )

    for (x, _), value in zip(
        columns,
        [
            germany_stats["max"],
            germany_stats["mean"],
            germany_stats["min"]
        ]
    ):
        ax.text(
            x, y, format_value(value),
            transform=ax.transAxes, fontsize=11,
            fontweight="bold", ha="center",
            va="center", color=accent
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
        transform=ax.transAxes, ha="center",
        va="center", fontsize=11,
        fontweight="bold", color="#333333"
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
        if number_of_days:
            ticks = list(
                range(
                    0, int(norm.vmax) + 1,
                    max(1, int(2 * number_of_days))
                )
            )
        else:
            ticks = list(range(0, 17, 2))
    elif parameter == "RR1c":
        step = 5 if norm.vmax <= 50 else 10
        ticks = list(range(0, int(norm.vmax) + 1, step))
    else:
        ticks = list(range(0, 141, 10))

    for value in ticks:
        x = (
            0.08
            + (value - norm.vmin)
            / (norm.vmax - norm.vmin) * 0.84
        )

        if 0.08 <= x <= 0.92:
            ax.plot(
                [x, x], [0.44, 0.48],
                transform=ax.transAxes,
                color="#555555", linewidth=0.6
            )

            ax.text(
                x, 0.34, str(value),
                transform=ax.transAxes,
                ha="center", va="center",
                fontsize=9.5, color="#333333"
            )


def plot_map(
    germany, gdf, parameter, forecast_date,
    run_date, created_at, output_file,
    number_of_days=None
):
    log(f"Erstelle {os.path.basename(output_file)} ...")

    value_column = "value"

    gdf = gdf.to_crs(germany.crs).copy()
    gdf[parameter] = pd.to_numeric(
        gdf[value_column], errors="coerce"
    )

    state_df, germany_stats = calculate_statistics(
        gdf, parameter
    )

    cmap = get_cmap(parameter)
    norm = get_norm(parameter, number_of_days)

    fig = plt.figure(figsize=(15, 14), facecolor="white")

    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[12, 1.25],
        width_ratios=[4.7, 2.25],
        hspace=0.06, wspace=0.005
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

    ax.set_xlabel(
        "Längengrad (°)", fontsize=11,
        color="#555555", labelpad=5
    )

    ax.set_ylabel(
        "Breitengrad (°)", fontsize=11,
        color="#555555", labelpad=5
    )

    ax.tick_params(
        axis="both", labelsize=10, colors="#555555"
    )

    interpolation = interpolate(
        germany, gdf, parameter
    )

    if interpolation is not None:
        grid_x, grid_y, values = interpolation

        ax.pcolormesh(
            grid_x, grid_y, values,
            cmap=cmap, norm=norm,
            shading="auto", alpha=0.96, zorder=2
        )

        germany.boundary.plot(
            ax=ax, color="#555555",
            linewidth=0.55, zorder=4
        )

    valid = gdf[gdf[parameter].notna()].copy()

    label_positions = calculate_label_positions(
        ax, valid
    )

    for index, row in valid.iterrows():
        if index in label_positions:
            text_x, text_y = label_positions[index]
        else:
            text_x, text_y = row.geometry.x, row.geometry.y

        rgba = cmap(norm(row[parameter]))

        luminance = (
            0.2126 * rgba[0]
            + 0.7152 * rgba[1]
            + 0.0722 * rgba[2]
        )

        text_color = (
            "#000000"
            if parameter == "SunD1" and luminance > 0.48
            else "#ffffff"
            if parameter == "SunD1"
            else "#000000"
        )

        ax.text(
            text_x, text_y, format_value(row[parameter]),
            fontsize=10, fontfamily="DejaVu Sans",
            fontweight="bold", ha="center",
            va="center", color=text_color, zorder=10
        )

    title = MAP_PARAMETERS[parameter][0]

    if number_of_days is None:
        map_title = (
            f"{title}\n"
            f"{pd.Timestamp(forecast_date).strftime('%d.%m.%Y')}"
        )
    else:
        map_title = (
            f"{title}\n bis "
            f"{pd.Timestamp(forecast_date).strftime('%d.%m.%Y')} "
            f"(Summe über {number_of_days} Tage)"
        )

    ax.set_title(
        map_title, fontsize=18,
        fontweight="bold", pad=4
    )

    draw_summary(
        summary_ax, state_df,
        germany_stats, created_at, run_date
    )

    draw_legend(
        legend_ax, parameter, number_of_days
    )

    fig.subplots_adjust(
        left=0.02, right=0.97,
        top=0.96, bottom=0.025
    )

    fig.savefig(
        output_file, dpi=65,
        facecolor="white", edgecolor="none",
        format="png"
    )

    plt.close(fig)

    log(f"Fertig: {output_file}")


def create_cumulative_geodata(daily_data, forecast_dates, parameter, day_number):
    combined = daily_data[forecast_dates[0]][parameter].copy()

    combined["value"] = pd.to_numeric(
        combined["value"], errors="coerce"
    )

    for forecast_date in forecast_dates[1:day_number]:
        current = daily_data[forecast_date][parameter]

        current_values = current.set_index(
            "station_id"
        )["value"]

        mapped_values = combined["station_id"].map(
            current_values
        )

        combined["value"] = (
            combined["value"] + mapped_values
        )

    return combined


def main():
    run_date = get_run_date()
    run_timestamp = datetime.now(timezone.utc).isoformat()

    log("Lade Stationsdaten ...")

    stations = load_station_data()

    log(f"{len(stations)} Stationen geladen.")

    forecasts = load_forecasts(
        stations, run_date
    )

    forecast_dates = validate_forecast_dates(
        forecasts
    )

    all_results = []

    for day_offset, date_string in enumerate(forecast_dates):
        forecast_date = datetime.strptime(
            date_string, "%Y-%m-%d"
        ).date()

        log(
            f"Berechne Vorhersage für "
            f"{forecast_date.isoformat()} "
            f"(Tag {day_offset + 1}/{len(forecast_dates)}) ..."
        )

        station_results = calculate_station_values(
            stations, forecasts,
            forecast_date, day_offset
        )

        region_results = calculate_region_averages(
            station_results
        )

        all_results.extend(station_results)
        all_results.extend(region_results)

    result_df = pd.DataFrame(all_results)

    result_df.insert(
        0, "run_date", run_date.isoformat()
    )

    result_df.insert(
        1, "run_timestamp", run_timestamp
    )

    result_df.insert(
        2, "issue_time", f"{RUN_HOUR_UTC:02d}:00 UTC"
    )

    output_file, record_count = save_archive(
        result_df, run_date
    )

    log("\nVorhersage erfolgreich gespeichert:")
    log(output_file)
    log(f"Datensätze: {record_count}")

    log("\nLade Deutschland-Geometrie ...")

    germany = load_germany()

    if not forecast_dates:
        raise RuntimeError(
            "Keine Prognosetage für die Karten gefunden."
        )

    os.makedirs(
        MAP_OUTPUT_DIR, exist_ok=True
    )

    station_rows = result_df[
        result_df["record_type"] == "station"
    ].copy()

    created_at = datetime.now()

    log(f"\nPrognoselauf: {run_date.isoformat()}")
    log(f"Prognosetage: {len(forecast_dates)}")
    log(
        f"Zeitraum: {forecast_dates[0]} bis "
        f"{forecast_dates[-1]}"
    )
    log(f"Kartenausgabe: {MAP_OUTPUT_DIR}")

    daily_data = {}

    for day_number, forecast_date in enumerate(
        forecast_dates, start=1
    ):
        log(
            f"\nPROGNOSETAG {day_number}: {forecast_date}"
        )

        daily_data[forecast_date] = {}

        for parameter in MAP_PARAMETERS:
            gdf = create_geodata(
                station_rows, forecast_date, parameter
            )

            daily_data[forecast_date][parameter] = gdf

            output_map = os.path.join(
                MAP_OUTPUT_DIR,
                f"{MAP_NAMES[parameter]}_tag{day_number}.png"
            )

            plot_map(
                germany, gdf, parameter,
                forecast_date,
                run_date.isoformat(),
                created_at,
                output_map
            )

    log("\nErstelle kumulierte Prognosekarten ...")

    for day_number in range(
        2, len(forecast_dates) + 1
    ):
        last_date = forecast_dates[day_number - 1]

        for parameter in ("SunD1", "RR1c"):
            combined = create_cumulative_geodata(
                daily_data,
                forecast_dates,
                parameter,
                day_number
            )

            output_map = os.path.join(
                MAP_OUTPUT_DIR,
                f"{MAP_NAMES[parameter]}_bis_tag{day_number}.png"
            )

            plot_map(
                germany,
                combined,
                parameter,
                last_date,
                run_date.isoformat(),
                created_at,
                output_map,
                number_of_days=day_number
            )

    log("\n" + "=" * 70)
    log("ECMWF-IFS-PROGNOSE UND KARTEN ERFOLGREICH ERSTELLT")
    log(f"Archiv: {output_file}")
    log(f"Karten: {MAP_OUTPUT_DIR}")
    log(f"Prognosetage: {len(forecast_dates)}")
    log(
        f"Tageskarten: {len(forecast_dates) * len(MAP_PARAMETERS)}"
    )
    log(
        f"Kumulierte Karten: "
        f"{max(0, len(forecast_dates) - 1) * 2}"
    )
    log("=" * 70)


if __name__ == "__main__":
    main()
