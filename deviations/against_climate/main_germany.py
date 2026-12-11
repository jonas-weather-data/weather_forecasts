
import math
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.ops import unary_union


# ============================================================
# PFADE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]

CLIMATE_FILE = BASE_DIR / "mittelwerte.csv"
GFS_ARCHIVE_DIR = REPO_ROOT / "gfs" / "code" / "gfs_archive"
SHAPEFILE = REPO_ROOT / "gfs" / "code" / "gadm41_DEU_1.json"

# Bewusst getrennt von gfs/code/gfs_maps.
OUTPUT_DIR = BASE_DIR / "gfs_maps"

PARAMETER = "TTT"
PARAMETER_NAME = "Tagesmitteltemperatur"
CLIMATE_PERIOD = "1991–2020"

DEVIATION_MIN = -15.0
DEVIATION_MAX = 15.0


# ============================================================
# FARBEN UND DARSTELLUNG
# ============================================================

DEVIATION_CMAP = LinearSegmentedColormap.from_list(
    "ttt_deviation",
    [
        "#313695",
        "#4575b4",
        "#74add1",
        "#abd9e9",
        "#e0f3f8",
        "#f7f7f7",
        "#fee090",
        "#fdae61",
        "#f46d43",
        "#d73027",
        "#a50026"
    ]
)

DEVIATION_NORM = Normalize(
    vmin=DEVIATION_MIN,
    vmax=DEVIATION_MAX,
    clip=True
)


# ============================================================
# HILFSFUNKTIONEN
# ============================================================


def log(message):
    print(message, flush=True)


def normalize_text(value):
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().split()).casefold()


def to_numeric(values):
    return pd.to_numeric(values, errors="coerce")


def format_value(value):
    if pd.isna(value):
        return "–"
    numeric_value = float(value)
    if numeric_value > 0:
        return f"+{numeric_value:.1f}".replace(".", ",")
    if numeric_value < 0:
        return f"−{abs(numeric_value):.1f}".replace(".", ",")
    return "0,0"


def format_timestamp(timestamp):
    return timestamp.strftime("%d.%m.%Y %H:%M:%S UTC")


# ============================================================
# KLIMANORMALEN LADEN
# ============================================================


def load_climate_normals():
    if not CLIMATE_FILE.exists():
        raise FileNotFoundError(
            f"Klimadatei fehlt: {CLIMATE_FILE}. "
            "mittelwerte.csv muss neben main_germany.py liegen."
        )

    log(f"Lade Klimanormalen: {CLIMATE_FILE}")

    climate = pd.read_csv(
        CLIMATE_FILE,
        sep=";",
        encoding="utf-8-sig",
        dtype={
            "station_id": "string",
            "bundesland_id": "string"
        },
        low_memory=False
    )
    climate.columns = climate.columns.str.strip()

    required_columns = {
        "record_type",
        "station_id",
        "bundesland"
    }
    missing_columns = required_columns - set(climate.columns)
    if missing_columns:
        raise ValueError(
            "Fehlende Spalten in mittelwerte.csv: "
            f"{sorted(missing_columns)}. Erwartet wird eine "
            "Semikolon-getrennte CSV-Datei."
        )

    climate["record_type"] = (
        climate["record_type"].astype("string").str.strip().str.lower()
    )
    climate["station_id"] = climate["station_id"].astype("string").str.strip()
    climate["bundesland"] = climate["bundesland"].astype("string").str.strip()

    station_normals = climate[
        (climate["record_type"] == "station")
        & climate["station_id"].notna()
    ].copy()
    state_normals = climate[
        climate["record_type"] == "bundesland"
    ].copy()
    germany_normals = climate[
        climate["record_type"] == "deutschland"
    ].copy()

    if station_normals.empty:
        raise ValueError("mittelwerte.csv enthält keine Stationszeilen.")
    if state_normals.empty:
        raise ValueError("mittelwerte.csv enthält keine Bundeslandzeilen.")
    if len(germany_normals) != 1:
        raise ValueError(
            "mittelwerte.csv muss genau eine Zeile mit record_type='deutschland' enthalten."
        )

    if station_normals["station_id"].duplicated().any():
        duplicates = station_normals.loc[
            station_normals["station_id"].duplicated(keep=False),
            "station_id"
        ].astype(str).unique()
        raise ValueError(
            "Doppelte station_id in den Klimanormalen: "
            f"{list(duplicates[:10])}"
        )

    state_normals = state_normals[
        state_normals["bundesland"].notna()
    ].copy()
    state_normals["_region_key"] = state_normals["bundesland"].map(normalize_text)

    if state_normals["_region_key"].duplicated().any():
        raise ValueError("Doppelte Bundeslandzeilen in mittelwerte.csv.")

    germany_normal = germany_normals.iloc[0]

    log(
        f"Klimanormalen geladen: {len(station_normals)} Stationen, "
        f"{len(state_normals)} Bundesländer und Deutschland."
    )

    return climate, station_normals, state_normals, germany_normal


# ============================================================
# AKTUELLSTES GFS-ARCHIV LADEN
# ============================================================


def find_latest_gfs_archive():
    if not GFS_ARCHIVE_DIR.exists():
        raise FileNotFoundError(
            f"GFS-Archivverzeichnis fehlt: {GFS_ARCHIVE_DIR}"
        )

    archive_files = sorted(
        GFS_ARCHIVE_DIR.glob("gfs_????-??.csv.gz"),
        key=lambda path: path.name
    )

    if not archive_files:
        raise FileNotFoundError(
            f"Keine GFS-Monatsarchive in {GFS_ARCHIVE_DIR} gefunden."
        )

    # Die Monatsdatei mit dem neuesten YYYY-MM enthält den jüngsten Lauf.
    archive_file = archive_files[-1]
    log(f"Lade GFS-Archiv: {archive_file}")

    archive = pd.read_csv(
        archive_file,
        compression="gzip",
        encoding="utf-8",
        dtype={
            "station_id": "string",
            "bundesland_id": "string"
        },
        low_memory=False
    )
    archive.columns = archive.columns.str.strip()

    required_columns = {
        "run_timestamp",
        "run_date",
        "issue_time",
        "forecast_date",
        "record_type",
        "parameter",
        "value",
        "station_id",
        "bundesland",
        "region",
        "latitude",
        "longitude"
    }
    missing_columns = required_columns - set(archive.columns)
    if missing_columns:
        raise ValueError(
            f"Fehlende Spalten im GFS-Archiv: {sorted(missing_columns)}"
        )

    archive["_run_timestamp"] = pd.to_datetime(
        archive["run_timestamp"],
        utc=True,
        errors="coerce"
    )
    latest_timestamp = archive["_run_timestamp"].max()
    if pd.isna(latest_timestamp):
        raise ValueError("Im GFS-Archiv steht kein gültiger run_timestamp.")

    latest_run = archive[
        archive["_run_timestamp"] == latest_timestamp
    ].copy()

    latest_run["record_type"] = (
        latest_run["record_type"].astype("string").str.strip().str.lower()
    )
    latest_run["parameter"] = (
        latest_run["parameter"].astype("string").str.strip()
    )
    latest_run["station_id"] = (
        latest_run["station_id"].astype("string").str.strip()
    )
    latest_run["forecast_date"] = pd.to_datetime(
        latest_run["forecast_date"],
        errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    latest_run["value"] = to_numeric(latest_run["value"])

    if "statistic" in latest_run.columns:
        latest_run["statistic"] = (
            latest_run["statistic"].astype("string").str.strip().str.lower()
        )

    station_rows = latest_run[
        (latest_run["record_type"] == "station")
        & (latest_run["parameter"] == PARAMETER)
    ].copy()

    if "statistic" in station_rows.columns:
        station_rows = station_rows[station_rows["statistic"] == "value"]

    station_rows = station_rows.dropna(
        subset=["forecast_date", "station_id"]
    )

    if station_rows.empty:
        raise ValueError(
            "Der neueste GFS-Lauf enthält keine Stationswerte für TTT."
        )

    duplicates = station_rows.duplicated(
        subset=["forecast_date", "station_id"],
        keep=False
    )
    if duplicates.any():
        examples = station_rows.loc[
            duplicates,
            ["forecast_date", "station_id"]
        ].head(10)
        raise ValueError(
            "Doppelte GFS-TTT-Stationswerte im neuesten Lauf:\n"
            f"{examples.to_string(index=False)}"
        )

    forecast_dates = sorted(
        pd.to_datetime(station_rows["forecast_date"]).dt.date.unique()
    )

    if not forecast_dates:
        raise ValueError("Der neueste GFS-Lauf enthält keine Prognosetage.")

    run_date_values = latest_run["run_date"].dropna().astype(str).unique()
    issue_time_values = latest_run["issue_time"].dropna().astype(str).unique()

    run_date = run_date_values[0] if len(run_date_values) else "unbekannt"
    issue_time = issue_time_values[0] if len(issue_time_values) else "unbekannt"

    log(f"GFS-Lauf: {format_timestamp(latest_timestamp)}")
    log(f"Modelllaufdatum: {run_date}; Ausgabezeit: {issue_time}")
    log(f"Prognosetage mit TTT-Werten: {len(forecast_dates)}")
    log(f"Stationswerte: {len(station_rows)}")

    return (
        latest_run,
        station_rows,
        forecast_dates,
        archive_file,
        latest_timestamp,
        run_date,
        issue_time
    )


# ============================================================
# TAGESABWEICHUNGEN BERECHNEN
# ============================================================


def get_normal_column(forecast_date):
    return f"TTT_{forecast_date.strftime('%d%m')}"


def calculate_station_deviations(
    station_rows,
    station_normals,
    forecast_date
):
    date_string = forecast_date.isoformat()
    normal_column = get_normal_column(forecast_date)

    if normal_column not in station_normals.columns:
        raise ValueError(
            f"Klimaspalte {normal_column} fehlt in mittelwerte.csv."
        )

    forecast_day = station_rows[
        station_rows["forecast_date"] == date_string
    ].copy()

    if forecast_day.empty:
        raise ValueError(
            f"Keine GFS-TTT-Stationswerte für {date_string} vorhanden."
        )

    normal_values = station_normals[
        ["station_id", normal_column]
    ].copy()
    normal_values[normal_column] = to_numeric(normal_values[normal_column])

    forecast_day["value"] = to_numeric(forecast_day["value"])

    result = forecast_day.merge(
        normal_values,
        on="station_id",
        how="left",
        validate="many_to_one"
    )
    result["normal_value"] = to_numeric(result[normal_column])
    result["deviation"] = result["value"] - result["normal_value"]

    valid_normals = int(result["normal_value"].notna().sum())
    if valid_normals == 0:
        raise ValueError(
            f"Für {date_string} konnte keine einzige Stationsnormale "
            "über station_id zugeordnet werden."
        )

    missing_normals = len(result) - valid_normals
    if missing_normals:
        log(
            f"Hinweis {date_string}: Für {missing_normals} von {len(result)} "
            "Stationen fehlt ein gültiger Klimawert."
        )

    result["latitude"] = to_numeric(result["latitude"])
    result["longitude"] = to_numeric(result["longitude"])
    result = result.dropna(subset=["latitude", "longitude"])

    return result


def calculate_regional_deviations(
    latest_run,
    state_normals,
    germany_normal,
    forecast_date
):
    date_string = forecast_date.isoformat()
    normal_column = get_normal_column(forecast_date)

    if normal_column not in state_normals.columns:
        raise ValueError(
            f"Klimaspalte {normal_column} fehlt in den Bundeslandzeilen."
        )
    if normal_column not in germany_normal.index:
        raise ValueError(
            f"Klimaspalte {normal_column} fehlt in der Deutschlandzeile."
        )

    day_rows = latest_run[
        (latest_run["forecast_date"] == date_string)
        & (latest_run["parameter"] == PARAMETER)
    ].copy()

    state_map = {
        row["_region_key"]: to_numeric(pd.Series([row[normal_column]])).iloc[0]
        for _, row in state_normals.iterrows()
    }
    state_names = {
        row["_region_key"]: str(row["bundesland"])
        for _, row in state_normals.iterrows()
    }

    result = {}
    forecast_states = day_rows[day_rows["record_type"] == "bundesland"]

    for _, row in forecast_states.iterrows():
        region_key = normalize_text(row["region"])
        if region_key not in state_map:
            continue

        forecast_value = to_numeric(pd.Series([row["value"]])).iloc[0]
        normal_value = state_map[region_key]
        if pd.notna(forecast_value) and pd.notna(normal_value):
            result[state_names[region_key]] = float(
                forecast_value - normal_value
            )

    germany_rows = day_rows[day_rows["record_type"] == "germany"]
    germany_deviation = np.nan

    if not germany_rows.empty:
        forecast_value = to_numeric(
            pd.Series([germany_rows.iloc[0]["value"]])
        ).iloc[0]
        normal_value = to_numeric(
            pd.Series([germany_normal[normal_column]])
        ).iloc[0]
        if pd.notna(forecast_value) and pd.notna(normal_value):
            germany_deviation = float(forecast_value - normal_value)

    return result, germany_deviation


# ============================================================
# GEODATEN UND INTERPOLATION
# ============================================================


def load_germany():
    if not SHAPEFILE.exists():
        raise FileNotFoundError(
            f"Deutschland-Geometrie fehlt: {SHAPEFILE}"
        )

    germany = gpd.read_file(SHAPEFILE)
    if germany.crs is None:
        raise ValueError("Deutschland-Geometrie besitzt kein CRS.")

    return germany


def create_geodata(data):
    columns = [
        "station_id",
        "name",
        "bundesland",
        "latitude",
        "longitude",
        "deviation"
    ]
    result = data[columns].copy()

    result["latitude"] = to_numeric(result["latitude"])
    result["longitude"] = to_numeric(result["longitude"])
    result["deviation"] = to_numeric(result["deviation"])
    result = result.dropna(subset=["latitude", "longitude"])
    result = result.drop_duplicates(subset="station_id", keep="first")

    geometry = gpd.points_from_xy(
        result["longitude"],
        result["latitude"]
    )

    return gpd.GeoDataFrame(
        result,
        geometry=geometry,
        crs="EPSG:4326"
    )


def interpolate(germany, gdf, resolution_x=400, resolution_y=500,
                neighbors=8, power=2.0):
    valid = gdf[gdf["deviation"].notna()].copy()
    if len(valid) < 3:
        return None

    transformer = Transformer.from_crs(
        gdf.crs,
        "EPSG:3035",
        always_xy=True
    )
    station_x, station_y = transformer.transform(
        valid.geometry.x.to_numpy(),
        valid.geometry.y.to_numpy()
    )
    station_coordinates = np.column_stack((station_x, station_y))
    station_values = valid["deviation"].to_numpy(dtype=float)

    xmin, ymin, xmax, ymax = germany.total_bounds
    x_values = np.linspace(xmin, xmax, resolution_x)
    y_values = np.linspace(ymin, ymax, resolution_y)
    grid_x, grid_y = np.meshgrid(x_values, y_values)

    projected_x, projected_y = transformer.transform(grid_x, grid_y)
    grid_coordinates = np.column_stack(
        (projected_x.ravel(), projected_y.ravel())
    )

    tree = cKDTree(station_coordinates)
    k = min(neighbors, len(valid))
    distances, indices = tree.query(grid_coordinates, k=k)

    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    weights = 1.0 / np.maximum(distances, 0.001) ** power
    exact = distances[:, 0] < 0.001

    interpolated = (
        np.sum(weights * station_values[indices], axis=1)
        / np.sum(weights, axis=1)
    )
    interpolated[exact] = station_values[indices[exact, 0]]
    interpolated = interpolated.reshape(grid_x.shape)

    geometry = unary_union(germany.geometry)
    inside = contains_xy(geometry, grid_x, grid_y)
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


# ============================================================
# STATISTIK UND KARTENLAYOUT
# ============================================================


def calculate_statistics(gdf, state_names, regional_means, germany_mean):
    rows = []

    for state in state_names:
        values = gdf.loc[
            gdf["bundesland"].astype("string").str.strip() == state,
            "deviation"
        ].dropna()

        mean_value = regional_means.get(state, np.nan)
        if pd.isna(mean_value) and not values.empty:
            mean_value = values.mean()

        rows.append({
            "bundesland": state,
            "max": values.max() if not values.empty else np.nan,
            "mean": mean_value,
            "min": values.min() if not values.empty else np.nan
        })

    all_values = gdf["deviation"].dropna()
    if pd.isna(germany_mean) and not all_values.empty:
        germany_mean = all_values.mean()

    germany_stats = {
        "max": all_values.max() if not all_values.empty else np.nan,
        "mean": germany_mean,
        "min": all_values.min() if not all_values.empty else np.nan
    }

    return pd.DataFrame(rows), germany_stats


def draw_summary(
    ax,
    state_df,
    germany_stats,
    run_timestamp,
    issue_time,
    created_at,
    period_label
):
    ax.axis("off")
    accent = "#a50026"

    ax.text(
        0, 0.995, "GFS-Klimavergleich",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        color="#555555"
    )
    ax.text(
        0, 0.963, "GFS-Lauf",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#777777"
    )
    ax.text(
        1, 0.963, format_timestamp(run_timestamp),
        transform=ax.transAxes,
        fontsize=9.5,
        ha="right",
        va="top",
        color="#333333"
    )
    ax.text(
        0, 0.925, "Ausgabezeit",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#777777"
    )
    ax.text(
        1, 0.925, issue_time,
        transform=ax.transAxes,
        fontsize=10.5,
        ha="right",
        va="top",
        color="#333333"
    )
    ax.text(
        0, 0.887, "Erstellt am",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#777777"
    )
    ax.text(
        1, 0.887, created_at.strftime("%d.%m.%Y %H:%M:%S Uhr"),
        transform=ax.transAxes,
        fontsize=9.5,
        ha="right",
        va="top",
        color="#333333"
    )
    ax.text(
        0, 0.849, "Klimanormal",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#777777"
    )
    ax.text(
        1, 0.849, CLIMATE_PERIOD,
        transform=ax.transAxes,
        fontsize=10.5,
        ha="right",
        va="top",
        color="#333333"
    )

    ax.plot(
        [0, 1], [0.810, 0.810],
        transform=ax.transAxes,
        color="#bdbdbd",
        linewidth=0.8,
        clip_on=False
    )

    columns = [(0.68, "MAX"), (0.84, "Ø"), (0.98, "MIN")]
    ax.text(
        0, 0.780, "Bundesland",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        color="#333333"
    )

    for x, label in columns:
        ax.text(
            x, 0.780, label,
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            ha="center",
            va="top",
            color=accent
        )

    ax.plot(
        [0, 1], [0.740, 0.740],
        transform=ax.transAxes,
        color="#bdbdbd",
        linewidth=0.8,
        clip_on=False
    )

    y = 0.713
    for _, row in state_df.iterrows():
        ax.text(
            0, y, row["bundesland"],
            transform=ax.transAxes,
            fontsize=10.2,
            va="center",
            color="#333333"
        )

        for (x, _), value in zip(
            columns,
            [row["max"], row["mean"], row["min"]]
        ):
            ax.text(
                x, y, format_value(value),
                transform=ax.transAxes,
                fontsize=10.2,
                ha="center",
                va="center",
                color="#333333"
            )

        y -= 0.035

    y -= 0.010
    ax.plot(
        [0, 1], [y + 0.018, y + 0.018],
        transform=ax.transAxes,
        color="#bdbdbd",
        linewidth=0.8,
        clip_on=False
    )

    ax.text(
        0, y, "Deutschland",
        transform=ax.transAxes,
        fontsize=10.8,
        fontweight="bold",
        va="center",
        color="#222222"
    )

    for (x, _), value in zip(
        columns,
        [germany_stats["max"], germany_stats["mean"], germany_stats["min"]]
    ):
        ax.text(
            x, y, format_value(value),
            transform=ax.transAxes,
            fontsize=10.8,
            fontweight="bold",
            ha="center",
            va="center",
            color=accent
        )

    ax.text(
        0, 0.015, period_label,
        transform=ax.transAxes,
        fontsize=8.5,
        va="bottom",
        color="#777777"
    )


def draw_legend(ax):
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.91,
        "Abweichung der Tagesmitteltemperatur in °C",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#333333"
    )

    gradient = [[DEVIATION_CMAP(i / 255) for i in range(256)]]
    ax.imshow(
        gradient,
        extent=[0.08, 0.92, 0.48, 0.72],
        aspect="auto",
        interpolation="nearest"
    )

    for value in [-15, -10, -5, 0, 5, 10, 15]:
        x = 0.08 + (
            (value - DEVIATION_MIN)
            / (DEVIATION_MAX - DEVIATION_MIN)
        ) * 0.84
        ax.plot(
            [x, x], [0.44, 0.48],
            transform=ax.transAxes,
            color="#555555",
            linewidth=0.6
        )
        ax.text(
            x, 0.34, f"{value:+d}" if value else "0",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            color="#333333"
        )

    ax.text(
        0.08, 0.13, "kälter als Klimamittel",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=9,
        color="#333333"
    )
    ax.text(
        0.92, 0.13, "wärmer als Klimamittel",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=9,
        color="#333333"
    )


def plot_map(
    germany,
    gdf,
    state_names,
    regional_means,
    germany_mean,
    run_timestamp,
    issue_time,
    created_at,
    forecast_date,
    output_file,
    cumulative_days=None
):
    map_gdf = gdf.to_crs(germany.crs).copy()
    state_df, germany_stats = calculate_statistics(
        map_gdf,
        state_names,
        regional_means,
        germany_mean
    )

    fig = plt.figure(figsize=(15, 14), facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[12, 1.25],
        width_ratios=[4.7, 2.25],
        hspace=0.06,
        wspace=0.005
    )

    map_ax = fig.add_subplot(grid[0, 0])
    summary_ax = fig.add_subplot(grid[0, 1])
    legend_ax = fig.add_subplot(grid[1, :])

    germany.plot(
        ax=map_ax,
        color="#e2e2e2",
        edgecolor="#555555",
        linewidth=0.55,
        zorder=1
    )

    xmin, ymin, xmax, ymax = germany.total_bounds
    padx = (xmax - xmin) * 0.025
    pady = (ymax - ymin) * 0.025
    map_ax.set_xlim(xmin - padx, xmax + padx)
    map_ax.set_ylim(ymin - pady, ymax + pady)
    map_ax.set_xlabel(
        "Längengrad (°)",
        fontsize=11,
        color="#555555",
        labelpad=5
    )
    map_ax.set_ylabel(
        "Breitengrad (°)",
        fontsize=11,
        color="#555555",
        labelpad=5
    )
    map_ax.tick_params(axis="both", labelsize=10, colors="#555555")

    interpolation = interpolate(germany, map_gdf)
    if interpolation is not None:
        grid_x, grid_y, values = interpolation
        map_ax.pcolormesh(
            grid_x,
            grid_y,
            values,
            cmap=DEVIATION_CMAP,
            norm=DEVIATION_NORM,
            shading="auto",
            alpha=0.96,
            zorder=2
        )

    germany.boundary.plot(
        ax=map_ax,
        color="#555555",
        linewidth=0.55,
        zorder=4
    )

    valid = map_gdf[map_gdf["deviation"].notna()].copy()
    label_positions = calculate_label_positions(map_ax, valid)

    for index, row in valid.iterrows():
        if index in label_positions:
            text_x, text_y = label_positions[index]
        else:
            text_x, text_y = row.geometry.x, row.geometry.y

        rgba = DEVIATION_CMAP(DEVIATION_NORM(row["deviation"]))
        luminance = (
            0.2126 * rgba[0]
            + 0.7152 * rgba[1]
            + 0.0722 * rgba[2]
        )
        text_color = "#000000" if luminance > 0.52 else "#ffffff"

        map_ax.text(
            text_x,
            text_y,
            format_value(row["deviation"]),
            fontsize=10,
            fontfamily="DejaVu Sans",
            fontweight="bold",
            ha="center",
            va="center",
            color=text_color,
            zorder=10
        )

    date_label = pd.Timestamp(forecast_date).strftime("%d.%m.%Y")
    if cumulative_days is None:
        map_title = (
            f"GFS: Abweichung der {PARAMETER_NAME}\n"
            f"{date_label}"
        )
        period_label = "Tagesabweichung"
    else:
        map_title = (
            f"GFS: Mittlere Abweichung der {PARAMETER_NAME}\n"
            f"bis {date_label} (Durchschnitt über {cumulative_days} Tage)"
        )
        period_label = (
            f"Laufender Durchschnitt der Tagesabweichungen über "
            f"{cumulative_days} Prognosetage"
        )

    map_ax.set_title(
        map_title,
        fontsize=18,
        fontweight="bold",
        pad=4
    )

    draw_summary(
        summary_ax,
        state_df,
        germany_stats,
        run_timestamp,
        issue_time,
        created_at,
        period_label
    )
    draw_legend(legend_ax)

    fig.subplots_adjust(
        left=0.02,
        right=0.97,
        top=0.96,
        bottom=0.025
    )
    fig.savefig(
        output_file,
        dpi=65,
        facecolor="white",
        edgecolor="none",
        format="png"
    )
    plt.close(fig)

    log(f"Fertig: {output_file}")


# ============================================================
# HAUPTPROGRAMM
# ============================================================


def main():
    log("")
    log("=" * 70)
    log("GFS-ABWEICHUNGSKARTEN GEGEN KLIMAMITTEL")
    log("=" * 70)

    (
        climate,
        station_normals,
        state_normals,
        germany_normal
    ) = load_climate_normals()

    (
        latest_run,
        station_rows,
        forecast_dates,
        archive_file,
        run_timestamp,
        run_date,
        issue_time
    ) = find_latest_gfs_archive()

    log("Lade Deutschland-Geometrie ...")
    germany = load_germany()

    state_names = sorted(
        state_normals["bundesland"].astype(str).str.strip().tolist()
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Veraltete TTT-Karten aus vorherigen Läufen entfernen.
    for old_map in OUTPUT_DIR.glob("ttt_abweichung_*.png"):
        old_map.unlink()

    station_ids = sorted(
        station_rows["station_id"].dropna().astype(str).unique().tolist()
    )
    station_meta = (
        station_rows.sort_values("forecast_date")
        .drop_duplicates(subset="station_id", keep="first")
        .copy()
    )
    station_meta = station_meta[
        ["station_id", "name", "bundesland", "latitude", "longitude"]
    ]
    station_meta["station_id"] = station_meta["station_id"].astype(str)
    station_meta = station_meta.set_index("station_id").reindex(station_ids)
    station_meta = station_meta.reset_index()

    cumulative_sum = pd.Series(0.0, index=station_ids, dtype=float)
    cumulative_count = pd.Series(0, index=station_ids, dtype="int64")

    regional_sum = {state: 0.0 for state in state_names}
    regional_count = {state: 0 for state in state_names}
    germany_sum = 0.0
    germany_count = 0

    created_at = datetime.now()
    map_count = 0

    log(f"GFS-Archiv: {archive_file}")
    log(f"Kartenausgabe: {OUTPUT_DIR}")

    for day_number, forecast_date in enumerate(forecast_dates, start=1):
        date_string = forecast_date.isoformat()
        log("")
        log(f"PROGNOSETAG {day_number}: {date_string}")

        daily_data = calculate_station_deviations(
            station_rows,
            station_normals,
            forecast_date
        )
        daily_gdf = create_geodata(daily_data)

        daily_station_values = (
            daily_data.set_index("station_id")["deviation"]
            .reindex(station_ids)
        )
        valid_daily = daily_station_values.notna()
        cumulative_sum.loc[valid_daily] += daily_station_values.loc[valid_daily]
        cumulative_count.loc[valid_daily] += 1

        daily_region_means, daily_germany_mean = calculate_regional_deviations(
            latest_run,
            state_normals,
            germany_normal,
            forecast_date
        )

        # Falls ein Regionaldatensatz fehlt, wird für die Statistik der
        # Mittelwert der zugehörigen Stationsabweichungen verwendet.
        for state in state_names:
            state_values = daily_gdf.loc[
                daily_gdf["bundesland"].astype("string").str.strip() == state,
                "deviation"
            ].dropna()
            region_value = daily_region_means.get(state, np.nan)
            if pd.isna(region_value) and not state_values.empty:
                region_value = float(state_values.mean())
            if pd.notna(region_value):
                regional_sum[state] += float(region_value)
                regional_count[state] += 1

        if pd.isna(daily_germany_mean):
            valid_values = daily_gdf["deviation"].dropna()
            if not valid_values.empty:
                daily_germany_mean = float(valid_values.mean())
        if pd.notna(daily_germany_mean):
            germany_sum += float(daily_germany_mean)
            germany_count += 1

        daily_map = OUTPUT_DIR / f"ttt_abweichung_tag{day_number:02d}.png"
        plot_map(
            germany,
            daily_gdf,
            state_names,
            daily_region_means,
            daily_germany_mean,
            run_timestamp,
            issue_time,
            created_at,
            forecast_date,
            daily_map
        )
        map_count += 1

        cumulative_data = station_meta.copy()
        cumulative_data["deviation"] = np.where(
            cumulative_count.to_numpy() > 0,
            cumulative_sum.to_numpy()
            / np.maximum(cumulative_count.to_numpy(), 1),
            np.nan
        )
        cumulative_gdf = create_geodata(cumulative_data)

        cumulative_region_means = {
            state: (
                regional_sum[state] / regional_count[state]
                if regional_count[state] > 0
                else np.nan
            )
            for state in state_names
        }
        cumulative_germany_mean = (
            germany_sum / germany_count
            if germany_count > 0
            else np.nan
        )

        cumulative_map = (
            OUTPUT_DIR / f"ttt_abweichung_bis_tag{day_number:02d}.png"
        )
        plot_map(
            germany,
            cumulative_gdf,
            state_names,
            cumulative_region_means,
            cumulative_germany_mean,
            run_timestamp,
            issue_time,
            created_at,
            forecast_date,
            cumulative_map,
            cumulative_days=day_number
        )
        map_count += 1

    daily_count = len(list(OUTPUT_DIR.glob("ttt_abweichung_tag*.png")))
    cumulative_count_files = len(
        list(OUTPUT_DIR.glob("ttt_abweichung_bis_tag*.png"))
    )

    if daily_count != len(forecast_dates):
        raise RuntimeError(
            f"Erwartet wurden {len(forecast_dates)} Tageskarten, "
            f"erzeugt wurden {daily_count}."
        )
    if cumulative_count_files != len(forecast_dates):
        raise RuntimeError(
            f"Erwartet wurden {len(forecast_dates)} kumulierte Karten, "
            f"erzeugt wurden {cumulative_count_files}."
        )

    log("")
    log("=" * 70)
    log("GFS-ABWEICHUNGSKARTEN ERFOLGREICH ERSTELLT")
    log(f"Modelllauf: {format_timestamp(run_timestamp)}")
    log(f"Prognosetage: {len(forecast_dates)}")
    log(f"Tageskarten: {daily_count}")
    log(f"Kumulierte Karten: {cumulative_count_files}")
    log(f"Karten insgesamt: {map_count}")
    log(f"Ausgabe: {OUTPUT_DIR}")
    log("=" * 70)


if __name__ == "__main__":
    main()
