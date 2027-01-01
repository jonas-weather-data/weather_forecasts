
import os
import math
import zipfile
from io import BytesIO
from datetime import timedelta
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import geopandas as gpd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from matplotlib.colors import (
    LinearSegmentedColormap,
    Normalize
)

from scipy.spatial import cKDTree
from pyproj import Transformer
from shapely.ops import unary_union
from shapely import vectorized


# ============================================================
# KONFIGURATION
# ============================================================

MOSMIX_URL = (
    "https://opendata.dwd.de/weather/local_forecasts/"
    "mos/MOSMIX_S/all_stations/kml/"
    "MOSMIX_S_LATEST_240.kmz"
)

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(BASE_DIR)))

STATION_FILE = os.path.join(REPO_DIR, "data", "reference", "germany", "stations.csv")

SHAPEFILE = os.path.join(REPO_DIR, "data", "reference", "germany", "gadm41_DEU_1.json")

OUTPUT_DIR = os.path.join(
    REPO_DIR,
    "models",
    "mosmix",
    "output",
    "germany",
    "period_statistics"
)

REQUEST_TIMEOUT = 180

MARKER_FILE = os.path.join(
    OUTPUT_DIR,
    ".last_successful_run"
)

LOCK_FILE = os.path.join(
    OUTPUT_DIR,
    ".running"
)

RESOLUTION_X = 400
RESOLUTION_Y = 500
NEIGHBORS = 8
POWER = 2.0

FORCE_RECREATE = True


# ============================================================
# MOSMIX-PARAMETER
# Entspricht der Konfiguration aus main_germany.py
# ============================================================

PARAMETERS = {

    "TX": {
        "name": "Höchsttemperatur (°C)",
        "unit": "",
        "aggregation": "max",
        "window_hours": 12,
        "conversion": "kelvin"
    },

    "TN": {
        "name": "Tiefsttemperatur (°C)",
        "unit": "",
        "aggregation": "min",
        "window_hours": 12,
        "conversion": "kelvin"
    },

    "TGK": {
        "name": "Tagesgang",
        "unit": "",
        "aggregation": "difference",
        "window_hours": 0,
        "conversion": "identity"
    },

    "TTT": {
        "name": "Tagesmitteltemperatur (°C)",
        "unit": "",
        "aggregation": "mean",
        "window_hours": 0,
        "conversion": "kelvin"
    },

    "SunD1": {
        "name": "Sonnenscheindauer (h)",
        "unit": "",
        "aggregation": "sum",
        "window_hours": 1,
        "conversion": "seconds_to_hours"
    },

    "RR1c": {
        "name": "Niederschlagsmenge (mm)",
        "unit": "",
        "aggregation": "sum",
        "window_hours": 1,
        "conversion": "identity"
    },

    "FX1": {
        "name": "Stärkste Windböe (km/h)",
        "unit": "",
        "aggregation": "max",
        "window_hours": 1,
        "conversion": "ms_to_kmh"
    }

}


# ============================================================
# STATISTIK-KENNZAHLEN
# ============================================================

METRICS = {

    "eistage": {
        "title": "Eistage",
        "description": "TX < 0 °C",
        "parameter": "TX",
        "type": "count",
        "threshold": lambda value: value < 0,
        "colors": [
            "#e8f1f8",
            "#9ecae1",
            "#4292c6",
            "#2171b5",
            "#084594",
            "#08306b"
        ]
    },

    "frosttage": {
        "title": "Frosttage",
        "description": "TN < 0 °C",
        "parameter": "TN",
        "type": "count",
        "threshold": lambda value: value < 0,
        "colors": [
            "#e8f1f8",
            "#9ecae1",
            "#4292c6",
            "#2171b5",
            "#084594",
            "#08306b"
        ]
    },

    "sommertage": {
        "title": "Sommertage",
        "description": "TX ≥ 25 °C",
        "parameter": "TX",
        "type": "count",
        "threshold": lambda value: value >= 25,
        "colors": [
            "#fff7bc",
            "#fec44f",
            "#fe9929",
            "#ec7014",
            "#cc4c02",
            "#8c2d04"
        ]
    },

    "hitzetage": {
        "title": "Hitzetage",
        "description": "TX ≥ 30 °C",
        "parameter": "TX",
        "type": "count",
        "threshold": lambda value: value >= 30,
        "colors": [
            "#fff7bc",
            "#fec44f",
            "#fe9929",
            "#ec7014",
            "#cc4c02",
            "#8c2d04"
        ]
    },

    "niederschlagstage": {
        "title": "Niederschlagstage",
        "description": "RR1c > 0 mm",
        "parameter": "RR1c",
        "type": "count",
        "threshold": lambda value: value > 0,
        "colors": [
            "#deebf7",
            "#9ecae1",
            "#4292c6",
            "#2171b5",
            "#084594",
            "#081d58"
        ]
    },

    "mittel_tx": {
        "title": "Mittlere Tageshöchsttemperatur",
        "description": "Durchschnitt TX",
        "parameter": "TX",
        "type": "mean"
    },

    "mittel_tn": {
        "title": "Mittlere Tagestiefsttemperatur",
        "description": "Durchschnitt TN",
        "parameter": "TN",
        "type": "mean"
    },

    "mittel_ttt": {
        "title": "Mittlere Tagesmitteltemperatur",
        "description": "Durchschnitt TTT",
        "parameter": "TTT",
        "type": "mean"
    }

}


# ============================================================
# FARBSCHEMATA AUS main_germany.py
# ============================================================

PLOT_STYLES = {

    "TX": {
        "vmin": -20,
        "vmax": 50,
        "colors": [
            (0.00, "#08306b"),
            (0.20, "#6baed6"),
            (0.35, "#31a354"),
            (0.50, "#ffff66"),
            (0.64, "#fdae61"),
            (0.71, "#e31a1c"),
            (0.79, "#99000d"),
            (0.86, "#6a3d9a"),
            (0.93, "#c51b8a"),
            (1.00, "#f768a1")
        ]
    },

    "TN": {
        "vmin": -30,
        "vmax": 30,
        "colors": [
            (0.00, "#6a00a8"),
            (0.17, "#084594"),
            (0.33, "#2171b5"),
            (0.50, "#9ecae1"),
            (0.58, "#238b45"),
            (0.67, "#ffff66"),
            (0.75, "#fd8d3c"),
            (0.83, "#e31a1c"),
            (0.92, "#99000d"),
            (1.00, "#67000d")
        ]
    },

    "TTT": {
        "vmin": -20,
        "vmax": 35,
        "colors": [
            (0.000, "#08306b"),
            (0.255, "#6baed6"),
            (0.405, "#31a354"),
            (0.520, "#ffff66"),
            (0.655, "#fdae61"),
            (0.735, "#e31a1c"),
            (0.815, "#99000d"),
            (0.880, "#6a3d9a"),
            (0.945, "#c51b8a"),
            (1.000, "#f768a1")
        ]
    }

}


# ============================================================
# XML-NAMESPACES
# ============================================================

NS = {
    "kml": "http://www.opengis.net/kml/2.2",
    "dwd": (
        "https://opendata.dwd.de/weather/lib/"
        "pointforecast_dwd_extension_V1_0.xsd"
    )
}


# ============================================================
# HTTP
# ============================================================

HTTP = requests.Session()

HTTP.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=4,
            connect=4,
            read=4,
            status=4,
            backoff_factor=2,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
        )
    ),
)

HTTP.headers.update({
    "User-Agent": "DWD-MOSMIX-Deutschlandkarte/1.0"
})


def get(url):

    response = HTTP.get(
        url,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    return response


# ============================================================
# LOGGING
# ============================================================

def log(message):

    print(
        message,
        flush=True
    )


# ============================================================
# STATIONSDATEN LADEN
# Entspricht load_station_data() aus main_germany.py
# ============================================================

def load_station_data():

    log("[1/6] Lade Stationsdaten ...")

    if not os.path.exists(STATION_FILE):

        raise FileNotFoundError(
            f"Datei nicht gefunden: {STATION_FILE}"
        )

    df = pd.read_csv(
        STATION_FILE,
        sep=",",
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    df.columns = [
        str(column).strip().lower()
        for column in df.columns
    ]

    required = {
        "mosmix_code",
        "mosmix_name",
        "station_id",
        "name",
        "bundesland",
        "latitude",
        "longitude",
        "stationshoehe"
    }

    missing = required - set(df.columns)

    if missing:

        raise ValueError(
            "Fehlende Spalten: "
            + ", ".join(sorted(missing))
        )

    df = df[
        [
            "mosmix_code",
            "mosmix_name",
            "station_id",
            "name",
            "bundesland",
            "latitude",
            "longitude",
            "stationshoehe"
        ]
    ].copy()

    for column in [
        "mosmix_code",
        "mosmix_name",
        "station_id",
        "name",
        "bundesland"
    ]:

        df[column] = df[column].str.strip()

    for column in [
        "latitude",
        "longitude",
        "stationshoehe"
    ]:

        df[column] = pd.to_numeric(
            df[column].str.replace(
                ",",
                ".",
                regex=False
            ),
            errors="coerce"
        )

    df = df[
        (df["mosmix_code"] != "")
        & (df["bundesland"] != "")
        & df["latitude"].notna()
        & df["longitude"].notna()
    ].copy()

    df = df.drop_duplicates(
        subset="mosmix_code",
        keep="first"
    )

    log(
        f"      {len(df)} Stationen geladen."
    )

    return df


# ============================================================
# MOSMIX-KMZ LADEN
# ============================================================

def download_mosmix():

    log("[2/6] Lade aktuelle MOSMIX-Datei ...")

    response = get(MOSMIX_URL)

    log(
        f"      Download: "
        f"{len(response.content) / 1024 / 1024:.1f} MB"
    )

    return response.content


# ============================================================
# ZAHLEN AUS MOSMIX PARSEN
# ============================================================

def parse_forecast_values(value_text):

    if not value_text:
        return []

    result = []

    for token in value_text.split():

        try:
            value = float(
                token.replace(",", ".")
            )

        except ValueError:
            result.append(None)
            continue

        if not math.isfinite(value) or value <= -900:
            result.append(None)
            continue

        result.append(value)

    return result


# ============================================================
# MOSMIX-ZEITSTEMPEL
# ============================================================

def parse_time_steps(root):

    time_steps = []

    for node in root.findall(
        ".//dwd:TimeStep",
        NS
    ):

        try:
            timestamp = pd.to_datetime(
                node.text.strip(),
                utc=True
            )

            time_steps.append(timestamp)

        except Exception:
            continue

    if not time_steps:

        raise RuntimeError(
            "Keine MOSMIX-Zeitstempel gefunden."
        )

    return time_steps


# ============================================================
# VERFÜGBARE PROGNOSETAGE
# Entspricht get_forecast_dates() aus main_germany.py
# ============================================================

def get_forecast_dates(kmz_bytes):

    with zipfile.ZipFile(
        BytesIO(kmz_bytes)
    ) as archive:

        kml_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".kml")
        ]

        if not kml_files:

            raise RuntimeError(
                "Keine KML-Datei in KMZ gefunden."
            )

        with archive.open(kml_files[0]) as stream:
            root = ET.parse(stream).getroot()

    time_steps = parse_time_steps(root)

    today = pd.Timestamp.now(
        tz="Europe/Berlin"
    ).date()

    last_day = today + timedelta(days=9)

    dates = sorted({
        timestamp.date()
        for timestamp in time_steps
        if today <= timestamp.date() <= last_day
    })

    if not dates:

        raise RuntimeError(
            "Keine zukünftigen Prognosetage gefunden."
        )

    return dates


# ============================================================
# MOSMIX-LAUFZEIT AUSLESEN
# ============================================================

def parse_issue_time(root):

    node = root.find(
        ".//dwd:ProductDefinition/dwd:IssueTime",
        NS
    )

    if node is None or not node.text:

        raise RuntimeError(
            "MOSMIX IssueTime nicht gefunden."
        )

    return pd.to_datetime(
        node.text.strip(),
        utc=True
    )


# ============================================================
# EINZELNE STATION AUSWERTEN
# Entspricht process_placemark() aus main_germany.py
# ============================================================

def process_placemark(
    placemark,
    time_steps,
    station_lookup,
    target_date
):

    name_node = placemark.find(
        "kml:name",
        NS
    )

    if name_node is None or not name_node.text:
        return None

    mosmix_code = name_node.text.strip()

    station_info = station_lookup.get(
        mosmix_code
    )

    if station_info is None:
        return None

    forecasts = {}

    for forecast in placemark.findall(
        ".//dwd:Forecast",
        NS
    ):

        element_name = forecast.get(
            "{"
            + NS["dwd"]
            + "}elementName"
        )

        if element_name not in PARAMETERS:
            continue

        value_node = forecast.find(
            "dwd:value",
            NS
        )

        if value_node is None:
            continue

        values = parse_forecast_values(
            value_node.text
        )

        if len(values) != len(time_steps):
            continue

        forecasts[element_name] = values

    # --------------------------------------------------------
    # TAGESGRENZEN – AUSSCHLIESSLICH UTC
    # --------------------------------------------------------

    day_start = pd.Timestamp(
        target_date,
        tz="UTC"
    )

    day_end = day_start + pd.Timedelta(days=1)

    # --------------------------------------------------------
    # GRUNDDATEN
    # --------------------------------------------------------

    result = {

        "mosmix_code": mosmix_code,

        "station_id": station_info["station_id"],

        "name": station_info["name"],

        "bundesland": station_info["bundesland"],

        "latitude": station_info["latitude"],

        "longitude": station_info["longitude"]

    }

    # --------------------------------------------------------
    # SIEBEN PARAMETER BERECHNEN
    # --------------------------------------------------------

    for parameter, config in PARAMETERS.items():

        values = forecasts.get(parameter)

        if values is None:

            result[parameter] = None
            continue

        selected = []

        window_hours = config["window_hours"]

        for timestamp, value in zip(
            time_steps,
            values
        ):

            if value is None:
                continue

            # TX UND TN:
            # 12-STUNDEN-INTERVALL 06:00 BIS 18:00 UTC

            if window_hours == 12:

                target_timestamp = (
                    day_start
                    + pd.Timedelta(hours=18)
                )

                if timestamp == target_timestamp:
                    selected.append(value)

            # TTT:
            # STUNDENWERTE VON 00:00 BIS EXKLUSIV 24:00

            elif window_hours == 0:

                if (
                    timestamp >= day_start
                    and timestamp < day_end
                ):

                    selected.append(value)

            # STUNDENINTERVALLE:
            # 01:00 BIS EINSCHLIESSLICH 24:00 UTC

            else:

                if (
                    timestamp > day_start
                    and timestamp <= day_end
                ):

                    selected.append(value)

        if not selected:

            result[parameter] = None
            continue

        # RR1c und SunD1:
        # Zurückliegende Tage müssen 24 Werte besitzen.
        # Für den aktuellen UTC-Tag gilt die bestehende
        # Sonderbehandlung aus main_germany.py.

        if window_hours == 1:

            if (
                len(selected) < 24
                and target_date != pd.Timestamp.now(
                    tz="UTC"
                ).date()
            ):

                result[parameter] = None
                continue

        # ----------------------------------------------------
        # EINHEITENUMRECHNUNG
        # ----------------------------------------------------

        conversion = config["conversion"]

        if conversion == "kelvin":

            selected = [
                value - 273.15
                for value in selected
            ]

        elif conversion == "seconds_to_hours":

            selected = [
                value / 3600.0
                for value in selected
            ]

        elif conversion == "ms_to_kmh":

            selected = [
                value * 3.6
                for value in selected
            ]

        # ----------------------------------------------------
        # TX UND TN:
        # 12-STUNDEN-EXTREM MIT TTT-STUNDENEXTREM
        # DES GESAMTEN KALENDERTAGES KOMBINIEREN
        # ----------------------------------------------------

        if parameter in ("TX", "TN"):

            ttt_values = forecasts.get("TTT")

            if ttt_values is None:

                result[parameter] = None
                continue

            ttt_selected = []

            for timestamp, value in zip(
                time_steps,
                ttt_values
            ):

                if (
                    value is not None
                    and timestamp >= day_start
                    and timestamp < day_end
                ):

                    ttt_selected.append(
                        value - 273.15
                    )

            if not ttt_selected:

                result[parameter] = None
                continue

            candidates = (
                selected + ttt_selected
            )

            if parameter == "TX":

                result[parameter] = max(
                    candidates
                )

            else:

                result[parameter] = min(
                    candidates
                )

            continue

        # ----------------------------------------------------
        # AGGREGATION ALLER ÜBRIGEN PARAMETER
        # ----------------------------------------------------

        aggregation = config["aggregation"]

        if aggregation == "max":
            final_value = max(selected)

        elif aggregation == "min":
            final_value = min(selected)

        elif aggregation == "mean":
            final_value = sum(selected) / len(selected)

        elif aggregation == "sum":
            final_value = sum(selected)

        else:
            final_value = None

        result[parameter] = final_value

    if result["TX"] is not None and result["TN"] is not None:
        result["TGK"] = result["TX"] - result["TN"]

    return result


# ============================================================
# ALLE MOSMIX-STATIONEN EINES TAGES VERARBEITEN
# Entspricht process_mosmix() aus main_germany.py
# ============================================================

def process_mosmix(
    kmz_bytes,
    station_data,
    target_date
):

    log("[3/6] Verarbeite MOSMIX-Prognosen ...")

    station_lookup = (
        station_data
        .set_index("mosmix_code")
        .to_dict("index")
    )

    with zipfile.ZipFile(
        BytesIO(kmz_bytes)
    ) as archive:

        kml_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".kml")
        ]

        if not kml_files:

            raise RuntimeError(
                "Keine KML-Datei in KMZ gefunden."
            )

        with archive.open(kml_files[0]) as stream:
            root = ET.parse(stream).getroot()

    issue_time = parse_issue_time(root)

    log(
        "      MOSMIX-Lauf: "
        + issue_time.strftime("%d.%m.%Y %Hz")
    )

    time_steps = parse_time_steps(root)

    log(
        f"      {len(time_steps)} Prognosezeitpunkte."
    )

    placemarks = root.findall(
        ".//kml:Placemark",
        NS
    )

    log(
        f"      {len(placemarks)} MOSMIX-Placemarks."
    )

    results = []

    for placemark in placemarks:

        result = process_placemark(
            placemark,
            time_steps,
            station_lookup,
            target_date
        )

        if result is not None:
            results.append(result)

    if not results:

        raise RuntimeError(
            "Keine Stationen konnten verarbeitet werden."
        )

    log(
        f"      {len(results)} Stationen verarbeitet."
    )

    for parameter in PARAMETERS:

        valid_count = sum(
            1
            for result in results
            if result[parameter] is not None
        )

        log(
            f"      {parameter}: "
            f"{valid_count} gültige Stationen"
        )

    results.sort(
        key=lambda x: x["station_id"]
    )

    return results, issue_time


# ============================================================
# GEODATEN ERSTELLEN
# Entspricht create_geodata() aus main_germany.py
# ============================================================

def create_geodata(results):

    rows = []

    for result in results:

        rows.append({

            "mosmix_code": result["mosmix_code"],

            "station_id": result["station_id"],

            "name": result["name"],

            "bundesland": result["bundesland"],

            "lat": result["latitude"],

            "lon": result["longitude"],

            **{
                parameter: result[parameter]
                for parameter in PARAMETERS
            }

        })

    df = pd.DataFrame(rows)

    geometry = gpd.points_from_xy(
        df["lon"],
        df["lat"]
    )

    return gpd.GeoDataFrame(
        df,
        geometry=geometry,
        crs="EPSG:4326"
    )


# ============================================================
# IDW-INTERPOLATION
# Entspricht interpolate() aus main_germany.py
# ============================================================

def interpolate(
    germany,
    gdf,
    parameter,
    norm,
    resolution_x=400,
    resolution_y=500,
    neighbors=8,
    power=2.0
):

    valid = gdf[
        gdf[parameter].notna()
    ].copy()

    if len(valid) < 3:
        return None

    source_crs = gdf.crs

    if source_crs is None:

        raise ValueError(
            "Stationsdaten besitzen kein Koordinatenreferenzsystem."
        )

    transformer = Transformer.from_crs(
        source_crs,
        "EPSG:3035",
        always_xy=True
    )

    station_x, station_y = transformer.transform(
        valid.geometry.x.to_numpy(),
        valid.geometry.y.to_numpy()
    )

    station_coordinates = np.column_stack((
        station_x,
        station_y
    ))

    station_values = valid[parameter].to_numpy(
        dtype=float
    )

    xmin, ymin, xmax, ymax = germany.total_bounds

    x_values = np.linspace(
        xmin,
        xmax,
        resolution_x
    )

    y_values = np.linspace(
        ymin,
        ymax,
        resolution_y
    )

    grid_x, grid_y = np.meshgrid(
        x_values,
        y_values
    )

    grid_x_projected, grid_y_projected = (
        transformer.transform(
            grid_x,
            grid_y
        )
    )

    grid_coordinates = np.column_stack((
        grid_x_projected.ravel(),
        grid_y_projected.ravel()
    ))

    tree = cKDTree(
        station_coordinates
    )

    k = min(
        neighbors,
        len(valid)
    )

    distances, indices = tree.query(
        grid_coordinates,
        k=k
    )

    if k == 1:

        distances = distances[:, None]
        indices = indices[:, None]

    weights = 1.0 / np.maximum(
        distances,
        0.001
    ) ** power

    exact = distances[:, 0] < 0.001

    interpolated = np.sum(
        weights * station_values[indices],
        axis=1
    ) / np.sum(
        weights,
        axis=1
    )

    interpolated[exact] = station_values[
        indices[exact, 0]
    ]

    interpolated = interpolated.reshape(
        grid_x.shape
    )

    germany_geometry = unary_union(
        germany.geometry
    )

    inside = vectorized.contains(
        germany_geometry,
        grid_x,
        grid_y
    )

    interpolated = np.ma.masked_where(
        ~inside,
        interpolated
    )

    return (
        grid_x,
        grid_y,
        interpolated
    )


# ============================================================
# BESCHRIFTUNGSPOSITIONEN
# Entspricht calculate_label_positions() aus main_germany.py
# ============================================================

def calculate_label_positions(
    ax,
    gdf,
    min_distance=25,
    iterations=8
):

    if gdf.empty:
        return {}

    xy = ax.transData.transform(
        gdf.geometry.apply(
            lambda p: (p.x, p.y)
        ).tolist()
    )

    positions = xy.copy()

    count = len(positions)

    for _ in range(iterations):

        moved = False

        for i in range(count):

            for j in range(i + 1, count):

                dx = (
                    positions[i][0]
                    - positions[j][0]
                )

                dy = (
                    positions[i][1]
                    - positions[j][1]
                )

                distance_sq = (
                    dx * dx + dy * dy
                )

                if distance_sq >= min_distance ** 2:
                    continue

                if distance_sq < 0.01:

                    dx = 1.0
                    dy = 0.0
                    distance_sq = 1.0

                distance = math.sqrt(distance_sq)

                push = (
                    min_distance - distance
                ) * 0.55

                nx = dx / distance
                ny = dy / distance

                positions[i][0] += nx * push
                positions[i][1] += ny * push

                positions[j][0] -= nx * push
                positions[j][1] -= ny * push

                moved = True

        if not moved:
            break

    inverse = ax.transData.inverted()

    return {
        index: inverse.transform(position)
        for index, position in zip(
            gdf.index,
            positions
        )
    }


# ============================================================
# LÄNGSTEN ZUSAMMENHÄNGENDEN ZEITRAUM FINDEN
# ============================================================

def get_longest_period(
    daily_data,
    parameter
):

    available_dates = []

    for target_date in sorted(daily_data):

        gdf = daily_data[target_date]["gdf"]

        if (
            parameter in gdf.columns
            and gdf[parameter].notna().any()
        ):

            available_dates.append(target_date)

    if not available_dates:
        return []

    periods = []
    current_period = [available_dates[0]]

    for target_date in available_dates[1:]:

        previous_date = current_period[-1]

        if target_date == previous_date + timedelta(days=1):

            current_period.append(target_date)

        else:

            periods.append(current_period)
            current_period = [target_date]

    periods.append(current_period)

    # Längster Zeitraum gewinnt.
    # Bei gleicher Länge gewinnt der zeitlich spätere Zeitraum.

    periods.sort(
        key=lambda period: (
            len(period),
            period[-1]
        ),
        reverse=True
    )

    return periods[0]


# ============================================================
# STATIONSWERTE FÜR EINEN ZEITRAUM BERECHNEN
# ============================================================

def calculate_period_values(
    daily_data,
    station_data,
    period,
    metric
):

    parameter = metric["parameter"]
    metric_type = metric["type"]

    if not period:

        raise RuntimeError(
            f"Kein Zeitraum für {metric['title']} vorhanden."
        )

    # Tagesdaten nach MOSMIX-Code indizieren.

    indexed_data = {}

    for target_date in period:

        gdf = daily_data[target_date]["gdf"]

        if parameter not in gdf.columns:

            indexed_data[target_date] = {}
            continue

        indexed_data[target_date] = (
            gdf.drop_duplicates(
                subset="mosmix_code",
                keep="first"
            )
            .set_index("mosmix_code")
        )

    rows = []

    for _, station in station_data.iterrows():

        station_code = station["mosmix_code"]

        daily_values = []
        complete = True

        for target_date in period:

            day_index = indexed_data[target_date]

            if station_code not in day_index.index:

                complete = False
                break

            value = day_index.at[
                station_code,
                parameter
            ]

            if pd.isna(value):

                complete = False
                break

            daily_values.append(
                float(value)
            )

        # Nur Stationen verwenden, die an jedem einzelnen
        # Tag des ausgewählten Zeitraums einen gültigen
        # Wert besitzen.

        if (
            not complete
            or len(daily_values) != len(period)
        ):
            continue

        if metric_type == "count":

            value = sum(
                1
                for daily_value in daily_values
                if metric["threshold"](daily_value)
            )

        elif metric_type == "mean":

            value = float(
                np.mean(daily_values)
            )

        else:

            raise ValueError(
                f"Unbekannter Kennzahltyp: {metric_type}"
            )

        rows.append({

            "mosmix_code": station_code,

            "station_id": station["station_id"],

            "name": station["name"],

            "bundesland": station["bundesland"],

            "lat": station["latitude"],

            "lon": station["longitude"],

            "value": value

        })

    if not rows:

        raise RuntimeError(
            f"Keine Station besitzt für {metric['title']} "
            f"vollständige Werte vom "
            f"{period[0]:%d.%m.%Y} bis "
            f"{period[-1]:%d.%m.%Y}."
        )

    df = pd.DataFrame(rows)

    geometry = gpd.points_from_xy(
        df["lon"],
        df["lat"]
    )

    return gpd.GeoDataFrame(
        df,
        geometry=geometry,
        crs="EPSG:4326"
    )


# ============================================================
# BUNDESLAND- UND DEUTSCHLAND-STATISTIK
# ============================================================

def calculate_statistics(
    gdf,
    station_data
):

    state_names = sorted(
        station_data["bundesland"]
        .dropna()
        .unique()
    )

    state_rows = []

    for state in state_names:

        values = gdf.loc[
            gdf["bundesland"] == state,
            "value"
        ].dropna()

        state_rows.append({

            "bundesland": state,

            "max": (
                values.max()
                if not values.empty
                else None
            ),

            "mean": (
                values.mean()
                if not values.empty
                else None
            ),

            "min": (
                values.min()
                if not values.empty
                else None
            )

        })

    values = gdf["value"].dropna()

    germany_stats = {

        "max": (
            values.max()
            if not values.empty
            else None
        ),

        "mean": (
            values.mean()
            if not values.empty
            else None
        ),

        "min": (
            values.min()
            if not values.empty
            else None
        )

    }

    return (
        pd.DataFrame(state_rows),
        germany_stats
    )


# ============================================================
# FARBEN UND NORMIERUNG
# ============================================================

def get_metric_style(
    metric,
    number_of_days
):

    if metric["type"] == "mean":

        parameter = metric["parameter"]

        style = PLOT_STYLES[parameter]

        cmap = LinearSegmentedColormap.from_list(
            parameter,
            style["colors"]
        )

        norm = Normalize(
            vmin=style["vmin"],
            vmax=style["vmax"],
            clip=True
        )

        return cmap, norm

    cmap = LinearSegmentedColormap.from_list(
        metric["title"],
        metric["colors"]
    )

    norm = Normalize(
        vmin=0,
        vmax=max(1, number_of_days),
        clip=True
    )

    return cmap, norm


# ============================================================
# WERTE FORMATIEREN
# ============================================================

def format_value(value, integer=False):

    if value is None or pd.isna(value):
        return "–"

    if integer:
        return str(int(value))

    return f"{value:.1f}".replace(".", ",")


# ============================================================
# BUNDESLAND- UND DEUTSCHLANDÜBERSICHT
# Angelehnt an draw_state_summary() aus main_germany.py
# ============================================================

def draw_state_summary(
    ax,
    state_df,
    germany_stats,
    metric,
    period,
    created_at,
    issue_time
):

    ax.axis("off")

    accent = "#a50026"

    ax.text(
        0.0,
        0.995,
        metric["title"],
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        color="#555555"
    )

    ax.text(
        0.0,
        0.963,
        "Zeitraum",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#777777"
    )

    ax.text(
        1.0,
        0.963,
        (
            f"{period[0]:%d.%m.%Y} – "
            f"{period[-1]:%d.%m.%Y}"
        ),
        transform=ax.transAxes,
        fontsize=10.5,
        ha="right",
        va="top",
        color="#333333"
    )

    ax.text(
        0.0,
        0.925,
        "MOSMIX-Lauf",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#777777"
    )

    ax.text(
        1.0,
        0.925,
        issue_time.strftime("%d.%m.%Y %Hz"),
        transform=ax.transAxes,
        fontsize=10.5,
        ha="right",
        va="top",
        color="#333333"
    )

    ax.text(
        0.0,
        0.887,
        "Erstellt am",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#777777"
    )

    ax.text(
        1.0,
        0.887,
        created_at.strftime("%d.%m.%Y %H:%M:%S") + " Uhr",
        transform=ax.transAxes,
        fontsize=10.5,
        ha="right",
        va="top",
        color="#333333"
    )

    ax.plot(
        [0.0, 1.0],
        [0.845, 0.845],
        transform=ax.transAxes,
        color="#bdbdbd",
        linewidth=0.8,
        clip_on=False
    )

    ax.text(
        0.0,
        0.815,
        "Bundesland",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        color="#333333"
    )

    columns = [
        (0.68, "MAX"),
        (0.84, "Ø"),
        (0.98, "MIN")
    ]

    for x, label in columns:

        ax.text(
            x,
            0.815,
            label,
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            ha="center",
            va="top",
            color=accent
        )

    ax.plot(
        [0.0, 1.0],
        [0.775, 0.775],
        transform=ax.transAxes,
        color="#bdbdbd",
        linewidth=0.8,
        clip_on=False
    )

    y = 0.748
    line_height = 0.0415

    for _, row in state_df.iterrows():

        ax.text(
            0.0,
            y,
            row["bundesland"],
            transform=ax.transAxes,
            fontsize=10.5,
            va="center",
            color="#333333"
        )

        values = [
            row["max"],
            row["mean"],
            row["min"]
        ]

        for (x, column_label), value in zip(
            columns,
            values
        ):

            ax.text(
                x,
                y,
                format_value(
                    value,
                    integer=(
                        metric["type"] == "count"
                        and column_label != "Ø"
                    )
                ),
                transform=ax.transAxes,
                fontsize=10.5,
                ha="center",
                va="center",
                color="#333333"
            )

        y -= line_height

    y -= 0.012

    ax.plot(
        [0.0, 1.0],
        [y + 0.021, y + 0.021],
        transform=ax.transAxes,
        color="#bdbdbd",
        linewidth=0.8,
        clip_on=False
    )

    ax.text(
        0.0,
        y,
        "Deutschland",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="center",
        color="#222222"
    )

    values = [
        germany_stats["max"],
        germany_stats["mean"],
        germany_stats["min"]
    ]

    for (x, column_label), value in zip(
        columns,
        values
    ):

        ax.text(
            x,
            y,
            format_value(
                value,
                integer=(
                    metric["type"] == "count"
                    and column_label != "Ø"
                )
            ),
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            ha="center",
            va="center",
            color=accent
        )


# ============================================================
# LEGENDE
# ============================================================

def draw_parameter_legend(
    ax,
    cmap,
    norm,
    metric,
    number_of_days
):

    ax.clear()

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    if metric["type"] == "count":

        title = (
            f"Anzahl der Tage ({number_of_days} Tage)"
        )

        ticks = list(
            range(number_of_days + 1)
        )

    else:

        parameter = metric["parameter"]

        if parameter == "TX":

            title = "Mittlere Tageshöchsttemperatur in °C"
            ticks = list(range(-20, 51, 5))

        elif parameter == "TN":

            title = "Mittlere Tagestiefsttemperatur in °C"
            ticks = list(range(-30, 31, 5))

        else:

            title = "Mittlere Tagesmitteltemperatur in °C"
            ticks = list(range(-20, 36, 5))

    ax.text(
        0.5,
        0.91,
        title,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#333333"
    )

    gradient_array = [
        [
            cmap(
                norm(
                    norm.vmin
                    + (
                        norm.vmax - norm.vmin
                    ) * i / 255
                )
            )
            for i in range(256)
        ]
    ]

    ax.imshow(
        gradient_array,
        extent=[0.08, 0.92, 0.48, 0.72],
        aspect="auto",
        interpolation="nearest"
    )

    for value in ticks:

        if value < norm.vmin or value > norm.vmax:
            continue

        if norm.vmax == norm.vmin:
            continue

        x = 0.08 + (
            (value - norm.vmin)
            / (norm.vmax - norm.vmin)
        ) * 0.84

        if x < 0.08 or x > 0.92:
            continue

        ax.plot(
            [x, x],
            [0.44, 0.48],
            transform=ax.transAxes,
            color="#555555",
            linewidth=0.6
        )

        ax.text(
            x,
            0.34,
            str(value),
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10.5,
            color="#333333"
        )


# ============================================================
# DEUTSCHLANDKARTE ERSTELLEN
# ============================================================

def plot_map(
    germany,
    gdf,
    state_df,
    germany_stats,
    metric,
    period,
    created_at,
    issue_time,
    output_file
):

    log(
        f"      Erstelle {output_file} ..."
    )

    number_of_days = len(period)

    cmap, norm = get_metric_style(
        metric,
        number_of_days
    )

    fig = plt.figure(
        figsize=(15, 14),
        facecolor="white"
    )

    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[12, 1.25],
        width_ratios=[4.7, 2.25],
        hspace=0.06,
        wspace=0.005
    )

    ax = fig.add_subplot(gs[0, 0])
    summary_ax = fig.add_subplot(gs[0, 1])
    legend_ax = fig.add_subplot(gs[1, :])

    # --------------------------------------------------------
    # DEUTSCHLAND – GRUNDFLÄCHE
    # --------------------------------------------------------

    germany.plot(
        ax=ax,
        color="#e2e2e2",
        edgecolor="#555555",
        linewidth=0.55,
        zorder=1
    )

    # --------------------------------------------------------
    # ACHSENBEREICH
    # --------------------------------------------------------

    xmin, ymin, xmax, ymax = germany.total_bounds

    padx = (xmax - xmin) * 0.025
    pady = (ymax - ymin) * 0.025

    ax.set_xlim(
        xmin - padx,
        xmax + padx
    )

    ax.set_ylim(
        ymin - pady,
        ymax + pady
    )

    ax.set_xlabel(
        "Längengrad (°)",
        fontsize=11,
        color="#555555",
        labelpad=5
    )

    ax.set_ylabel(
        "Breitengrad (°)",
        fontsize=11,
        color="#555555",
        labelpad=5
    )

    ax.tick_params(
        axis="both",
        labelsize=10,
        colors="#555555"
    )

    # --------------------------------------------------------
    # RÄUMLICHE IDW-INTERPOLATION
    # --------------------------------------------------------

    interpolation = interpolate(
        germany=germany,
        gdf=gdf,
        parameter="value",
        norm=norm,
        resolution_x=RESOLUTION_X,
        resolution_y=RESOLUTION_Y,
        neighbors=NEIGHBORS,
        power=POWER
    )

    if interpolation is not None:

        grid_x, grid_y, interpolated_values = interpolation

        ax.pcolormesh(
            grid_x,
            grid_y,
            interpolated_values,
            cmap=cmap,
            norm=norm,
            shading="auto",
            alpha=0.96,
            zorder=2
        )

        germany.boundary.plot(
            ax=ax,
            color="#555555",
            linewidth=0.55,
            zorder=4
        )

    # --------------------------------------------------------
    # STATIONEN
    # --------------------------------------------------------

    valid = gdf[
        gdf["value"].notna()
    ].copy()

    label_positions = calculate_label_positions(
        ax,
        valid,
        min_distance=24,
        iterations=7
    )

    # --------------------------------------------------------
    # BESCHRIFTUNGEN
    # --------------------------------------------------------

    for index, row in valid.iterrows():

        value = row["value"]

        if index in label_positions:

            text_x, text_y = label_positions[index]

        else:

            text_x = row.geometry.x
            text_y = row.geometry.y

        ax.text(
            text_x,
            text_y,
            format_value(
                value,
                integer=metric["type"] == "count"
            ),
            fontsize=10,
            fontfamily="DejaVu Sans",
            fontweight="bold",
            ha="center",
            va="center",
            color="#000000",
            zorder=10
        )

    # --------------------------------------------------------
    # TITEL
    # --------------------------------------------------------

    map_title = (
        metric["title"]
        + "\n"
        + metric["description"]
        + " – "
        + period[0].strftime("%d.%m.%Y")
        + " bis "
        + period[-1].strftime("%d.%m.%Y")
    )

    ax.set_title(
        map_title,
        fontsize=18,
        fontweight="bold",
        pad=4
    )

    # --------------------------------------------------------
    # RECHTE ÜBERSICHT
    # --------------------------------------------------------

    draw_state_summary(
        summary_ax,
        state_df,
        germany_stats,
        metric,
        period,
        created_at,
        issue_time
    )

    # --------------------------------------------------------
    # LEGENDE
    # --------------------------------------------------------

    draw_parameter_legend(
        legend_ax,
        cmap,
        norm,
        metric,
        number_of_days
    )

    # --------------------------------------------------------
    # SPEICHERN
    # --------------------------------------------------------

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

    if (
        not os.path.exists(output_file)
        or os.path.getsize(output_file) == 0
    ):

        raise RuntimeError(
            f"Karte wurde nicht korrekt gespeichert: {output_file}"
        )

    log(
        f"      Fertig: {output_file}"
    )


# ============================================================
# EINE STATISTIKKARTE ERSTELLEN
# ============================================================

def create_metric_map(
    key,
    metric,
    daily_data,
    station_data,
    germany,
    created_at
):

    parameter = metric["parameter"]

    log("")
    log("=" * 70)
    log(f"STATISTIK: {metric['title']}")
    log("=" * 70)

    period = get_longest_period(
        daily_data,
        parameter
    )

    if not period:

        raise RuntimeError(
            f"Keine verfügbaren Prognosetage für {parameter}."
        )

    log(
        f"Zeitraum: "
        f"{period[0]:%d.%m.%Y} bis "
        f"{period[-1]:%d.%m.%Y} "
        f"({len(period)} Tage)"
    )

    gdf = calculate_period_values(
        daily_data,
        station_data,
        period,
        metric
    )

    log(
        f"{len(gdf)} Stationen mit vollständigen "
        f"Werten im Zeitraum."
    )

    state_df, germany_stats = calculate_statistics(
        gdf,
        station_data
    )

    issue_time = daily_data[
        period[-1]
    ]["issue_time"]

    output_file = os.path.join(
        OUTPUT_DIR,
        f"{key}.png"
    )

    plot_map(
        germany=germany,
        gdf=gdf,
        state_df=state_df,
        germany_stats=germany_stats,
        metric=metric,
        period=period,
        created_at=created_at,
        issue_time=issue_time,
        output_file=output_file
    )


# ============================================================
# TAGESMARKER
# ============================================================

def already_completed_today():

    today = pd.Timestamp.now(
        tz="Europe/Berlin"
    ).strftime("%Y-%m-%d")

    if not os.path.exists(MARKER_FILE):
        return False

    with open(
        MARKER_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        previous_date = file.read().strip()

    return previous_date == today


def acquire_lock():

    try:

        descriptor = os.open(
            LOCK_FILE,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY
        )

        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(str(os.getpid()))

        return True

    except FileExistsError:

        return False


def release_lock():

    if os.path.exists(LOCK_FILE):
        os.remove(LOCK_FILE)


def write_success_marker():

    today = pd.Timestamp.now(
        tz="Europe/Berlin"
    ).strftime("%Y-%m-%d")

    with open(
        MARKER_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(today)


# ============================================================
# HAUPTPROGRAMM
# ============================================================

def main():

    log("")
    log("=" * 70)
    log("MOSMIX – DEUTSCHLAND PERIODENSTATISTIKEN")
    log("=" * 70)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    if already_completed_today() and not FORCE_RECREATE:

        log(
            "Die Statistikkarten wurden heute bereits "
            "erfolgreich erstellt."
        )

        return

    if FORCE_RECREATE:

        log(
            "Erzwungene Neuerstellung aktiviert. "
            "Der Tagesmarker wird ignoriert."
        )

    if not acquire_lock():

        log(
            "Ein anderer Lauf ist bereits aktiv. Abbruch."
        )

        return

    try:

        created_at = pd.Timestamp.now(
            tz="Europe/Berlin"
        ).to_pydatetime()

        # ----------------------------------------------------
        # 1. STATIONSDATEN
        # ----------------------------------------------------

        station_data = load_station_data()

        # ----------------------------------------------------
        # 2. MOSMIX DOWNLOAD
        # ----------------------------------------------------

        kmz_bytes = download_mosmix()

        # ----------------------------------------------------
        # 3. VERFÜGBARE PROGNOSETAGE
        # ----------------------------------------------------

        forecast_dates = get_forecast_dates(
            kmz_bytes
        )

        log("")
        log(
            f"{len(forecast_dates)} Prognosetage gefunden:"
        )

        for target_date in forecast_dates:

            log(
                target_date.strftime("%d.%m.%Y")
            )

        # ----------------------------------------------------
        # 4. DEUTSCHLAND-GEOMETRIE
        # ----------------------------------------------------

        log("[4/6] Lade Deutschland-Geometrie ...")

        if not os.path.exists(SHAPEFILE):

            raise FileNotFoundError(
                f"Geodatei nicht gefunden: {SHAPEFILE}"
            )

        germany = gpd.read_file(
            SHAPEFILE
        )

        if germany.empty:

            raise RuntimeError(
                "Deutschland-Geometrie ist leer."
            )

        if germany.crs is None:

            raise RuntimeError(
                "Deutschland-Geometrie besitzt kein CRS."
            )

        # ----------------------------------------------------
        # 5. ALLE PROGNOSETAGE VERARBEITEN
        # ----------------------------------------------------

        daily_data = {}

        for day_number, target_date in enumerate(
            forecast_dates,
            start=1
        ):

            log("")
            log("=" * 70)

            log(
                f"PROGNOSETAG {day_number}/{len(forecast_dates)}: "
                + target_date.strftime("%d.%m.%Y")
            )

            log("=" * 70)

            results, issue_time = process_mosmix(
                kmz_bytes,
                station_data,
                target_date
            )

            log("[4/6] Erstelle Geodaten ...")

            gdf = create_geodata(
                results
            )

            log(
                f"      {len(gdf)} Stationen verarbeitet."
            )

            if germany.crs is not None:

                gdf = gdf.set_crs(
                    germany.crs,
                    allow_override=True
                )

            daily_data[target_date] = {

                "gdf": gdf,

                "issue_time": issue_time

            }

        if not daily_data:

            raise RuntimeError(
                "Es konnten keine Tagesdaten verarbeitet werden."
            )

        # ----------------------------------------------------
        # 6. ACHT STATISTIKKARTEN ERSTELLEN
        # ----------------------------------------------------

        created_maps = []

        for key, metric in METRICS.items():

            create_metric_map(
                key=key,
                metric=metric,
                daily_data=daily_data,
                station_data=station_data,
                germany=germany,
                created_at=created_at
            )

            created_maps.append(key)

        if len(created_maps) != len(METRICS):

            raise RuntimeError(
                "Nicht alle acht Statistikkarten wurden erstellt."
            )

        # ----------------------------------------------------
        # TAGESMARKER ERST NACH ERFOLGREICHER ERSTELLUNG
        # ALLER ACHT KARTEN SCHREIBEN
        # ----------------------------------------------------

        write_success_marker()

        log("")
        log("=" * 70)
        log("ALLE STATISTIKKARTEN ERFOLGREICH ERSTELLT")
        log("=" * 70)

        for key in created_maps:

            log(
                os.path.join(
                    OUTPUT_DIR,
                    f"{key}.png"
                )
            )

        log(
            f"Ausgabeordner: {OUTPUT_DIR}"
        )

    finally:

        release_lock()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()
