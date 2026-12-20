
import os
import math

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from shapely.geometry import Point

import live_extrem_temps as live


# ============================================================
# KONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

REPO_DIR = os.path.dirname(os.path.dirname(BASE_DIR))

ARCHIVE_DIR = os.path.join(
    REPO_DIR,
    "models",
    "mosmix",
    "output",
    "germany",
    "forecast_values"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "output"
)

SHAPEFILE = os.path.join(REPO_DIR, "data", "reference", "germany", "gadm41_DEU_1.json")

ARCHIVE_PREFIX = "mosmix_forecast_archive"

PARAMETERS = {

    "TXK": {
        "forecast": "TX",
        "actual": "txk",
        "title": "Abweichung Höchsttemperatur (°C)",
        "filename": "txk",
        "unit": "°C",
        "limit": 5.0
    },

    "TNK": {
        "forecast": "TN",
        "actual": "tnk",
        "title": "Abweichung Tiefsttemperatur (°C)",
        "filename": "tnk",
        "unit": "°C",
        "limit": 5.0
    },

    "TGK": {
        "forecast": "TGK",
        "actual": "tgk",
        "title": "Abweichung Tagesgang (°C)",
        "filename": "tgk",
        "unit": "°C",
        "limit": 5.0
    },

    "TTT": {
        "forecast": "TTT",
        "actual": "TTT",
        "title": "Abweichung Tagesmitteltemperatur (°C)",
        "filename": "ttt",
        "unit": "°C",
        "limit": 5.0
    },

    "SunD1": {
        "forecast": "SunD1",
        "actual": "SunD1",
        "title": "Abweichung Sonnenscheindauer (h)",
        "filename": "sund1",
        "unit": "h",
        "limit": 6.0
    },

    "RR1c": {
        "forecast": "RR1c",
        "actual": "RR1c",
        "title": "Abweichung Niederschlagsmenge (mm)",
        "filename": "rr1c",
        "unit": "mm",
        "limit": 10.0
    },

    "FX1": {
        "forecast": "FX1",
        "actual": "FX1",
        "title": "Abweichung stärkste Windböe (km/h)",
        "filename": "fx1",
        "unit": "km/h",
        "limit": 30.0
    }

}


# ============================================================
# FARBEN
# ============================================================

DEVIATION_CMAP = LinearSegmentedColormap.from_list(
    "forecast_deviation",
    [
        "#174a8b",
        "#2875b9",
        "#65a5d8",
        "#b7d6e9",
        "#f4f4f4",
        "#f2b7ad",
        "#e77d70",
        "#cf493f",
        "#9e211f"
    ]
)


# ============================================================
# LOGGING
# ============================================================

def log(message):

    print(
        message,
        flush=True
    )


# ============================================================
# MOSMIX-ARCHIV LADEN
# ============================================================

def load_forecast_archive(target_date):

    month = pd.Timestamp(
        target_date
    ).strftime("%Y-%m")

    archive_file = os.path.join(
        ARCHIVE_DIR,
        f"{ARCHIVE_PREFIX}_{month}.csv.gz"
    )

    if not os.path.exists(archive_file):

        raise FileNotFoundError(
            f"MOSMIX-Archiv nicht gefunden: {archive_file}"
        )

    log(
        f"Lade MOSMIX-Archiv: {archive_file}"
    )

    df = pd.read_csv(
        archive_file,
        sep=",",
        dtype={
            "run_date": str,
            "forecast_date": str,
            "record_type": str,
            "statistic": str,
            "station_id": str,
            "parameter": str
        },
        compression="gzip",
        encoding="utf-8"
    )

    df["run_date"] = (
        df["run_date"]
        .astype(str)
        .str[:10]
    )

    df["forecast_date"] = (
        df["forecast_date"]
        .astype(str)
        .str[:10]
    )

    df["station_id"] = (
        df["station_id"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.zfill(5)
    )

    date_string = pd.Timestamp(
        target_date
    ).strftime("%Y-%m-%d")

    df = df[
        (df["run_date"] == date_string)
        & (df["forecast_date"] == date_string)
        & (df["record_type"] == "station")
        & (df["statistic"] == "station")
    ].copy()

    if df.empty:

        raise RuntimeError(
            "Keine MOSMIX-Stationsprognosen für "
            f"den {date_string} gefunden."
        )

    df["run_timestamp"] = pd.to_datetime(
        df["run_timestamp"],
        errors="coerce",
        utc=True
    )

    df = df.sort_values(
        ["run_timestamp", "issue_time"]
    )

    df = df.drop_duplicates(
        subset=["station_id", "parameter"],
        keep="first"
    )

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    log(
        f"{len(df)} MOSMIX-Prognosewerte geladen."
    )

    if not df.empty:

        first_run = df["issue_time"].iloc[0]

        log(
            f"Verwendeter MOSMIX-Lauf: {first_run}"
        )

    return df


# ============================================================
# DWD-MESSWERTE LADEN
# ============================================================

def load_actual_values(
    target_date,
    station_list
):

    log("Lade aktuelle DWD-Messwerte ...")

    station_list = station_list.copy()

    station_list["station_id"] = (
        station_list["station_id"]
        .astype(str)
        .str.strip()
        .str.zfill(5)
    )

    # --------------------------------------------------------
    # EXTREMTEMPERATUREN
    # --------------------------------------------------------

    files = live.get_now_files()

    station_meta = live.load_station_meta(
        files.keys()
    )

    extrema_results, extrema_data_until = live.process_all(
        files,
        target_date
    )

    extrema_values = pd.DataFrame(
        extrema_results
    )

    extrema_values["station_id"] = (
        extrema_values["station_id"]
        .astype(str)
        .str.strip()
        .str.zfill(5)
    )

    extrema_values["tgk"] = (
        extrema_values["txk"]
        - extrema_values["tnk"]
    )

    actual = station_list.merge(
        extrema_values[
            [
                "station_id",
                "txk",
                "tnk",
                "tgk"
            ]
        ],
        on="station_id",
        how="left"
    )

    data_until_by_parameter = {
        "TXK": extrema_data_until,
        "TNK": extrema_data_until,
        "TGK": extrema_data_until
    }

    # --------------------------------------------------------
    # WEITERE MESSPARAMETER
    # --------------------------------------------------------

    for parameter in (
        "TTT",
        "SunD1",
        "RR1c",
        "FX1"
    ):

        log("")
        log("-" * 60)

        log(
            f"Verarbeite DWD-Messparameter: {parameter}"
        )

        parameter_files = live.get_parameter_now_files(
            parameter,
            station_list["station_id"]
        )

        missing_meta = (
            set(station_list["station_id"])
            - set(station_meta)
        )

        if missing_meta:

            station_meta.update(
                live.load_station_meta(
                    missing_meta
                )
            )

        parameter_results, parameter_data_until = (
            live.process_parameter_all(
                parameter,
                parameter_files,
                target_date
            )
        )

        values = pd.DataFrame(
            parameter_results
        )

        if not values.empty:

            values["station_id"] = (
                values["station_id"]
                .astype(str)
                .str.strip()
                .str.zfill(5)
            )

            values = values[
                [
                    "station_id",
                    "value"
                ]
            ].rename(
                columns={
                    "value": parameter
                }
            )

            actual = actual.merge(
                values,
                on="station_id",
                how="left"
            )

        else:

            actual[parameter] = None

        data_until_by_parameter[parameter] = (
            parameter_data_until
        )

    # --------------------------------------------------------
    # KOORDINATEN UND GEOMETRIEN
    # --------------------------------------------------------

    actual["lat"] = actual["station_id"].map(
        lambda station_id: (
            station_meta.get(station_id, {}).get("lat")
        )
    )

    actual["lon"] = actual["station_id"].map(
        lambda station_id: (
            station_meta.get(station_id, {}).get("lon")
        )
    )

    actual = actual.dropna(
        subset=["lat", "lon"]
    ).copy()

    actual = gpd.GeoDataFrame(
        actual,
        geometry=gpd.points_from_xy(
            actual["lon"],
            actual["lat"]
        ),
        crs="EPSG:4326"
    )

    return (
        actual,
        data_until_by_parameter
    )


# ============================================================
# ABWEICHUNGEN BERECHNEN
# ============================================================

def create_deviation_data(
    actual,
    forecast,
    parameter
):

    config = PARAMETERS[parameter]

    forecast_values = forecast[
        forecast["parameter"] == config["forecast"]
    ][
        [
            "station_id",
            "value"
        ]
    ].copy()

    forecast_values = forecast_values.rename(
        columns={
            "value": "forecast"
        }
    )

    result = actual.merge(
        forecast_values,
        on="station_id",
        how="inner"
    )

    result["actual_value"] = pd.to_numeric(
        result[config["actual"]],
        errors="coerce"
    )

    result["forecast"] = pd.to_numeric(
        result["forecast"],
        errors="coerce"
    )

    result["deviation"] = (
        result["forecast"]
        - result["actual_value"]
    )

    result = result.dropna(
        subset=[
            "deviation",
            "geometry"
        ]
    ).copy()

    if result.empty:

        raise RuntimeError(
            f"Keine vergleichbaren Stationswerte für {parameter}. "
            "Prüfe die Stationszuordnung und die vorhandenen "
            "MOSMIX- und DWD-Werte."
        )

    return gpd.GeoDataFrame(
        result,
        geometry="geometry",
        crs="EPSG:4326"
    )


# ============================================================
# STATISTIKEN
# ============================================================

def calculate_state_deviations(gdf):

    rows = []

    for state in sorted(
        gdf["bundesland"].dropna().unique()
    ):

        values = gdf.loc[
            gdf["bundesland"] == state,
            "deviation"
        ].dropna()

        rows.append({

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

    return pd.DataFrame(rows)


def calculate_germany_deviations(gdf):

    values = gdf["deviation"].dropna()

    return {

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


# ============================================================
# ZAHLENFORMAT
# ============================================================

def format_deviation(value):

    if pd.isna(value):
        return "–"

    return (
        f"{value:+.1f}"
        .replace(".", ",")
    )


# ============================================================
# FARBESKALA
# ============================================================

def get_color_scale(
    gdf,
    parameter
):

    limit = PARAMETERS[parameter]["limit"]

    norm = TwoSlopeNorm(
        vmin=-limit,
        vcenter=0,
        vmax=limit
    )

    return (
        DEVIATION_CMAP,
        norm,
        limit
    )


# ============================================================
# STATISTIKTABELLE
# ============================================================

def draw_summary(
    ax,
    state_df,
    germany_values,
    parameter,
    created_at,
    data_until
):

    ax.clear()
    ax.axis("off")

    accent = "#333333"

    ax.text(
        0.0,
        0.98,
        "Abweichungen nach Bundesland",
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        color="#222222"
    )

    ax.text(
        0.0,
        0.925,
        "Prognose minus Messwert",
        transform=ax.transAxes,
        fontsize=10,
        va="top",
        color="#555555"
    )

    ax.plot(
        [0.0, 1.0],
        [0.875, 0.875],
        transform=ax.transAxes,
        color="#bdbdbd",
        linewidth=0.8,
        clip_on=False
    )

    columns = [
        (0.68, "MAX"),
        (0.84, "Ø"),
        (0.98, "MIN")
    ]

    ax.text(
        0.0,
        0.845,
        "Bundesland",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        color="#333333"
    )

    for x, label in columns:

        ax.text(
            x,
            0.845,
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
        [0.805, 0.805],
        transform=ax.transAxes,
        color="#bdbdbd",
        linewidth=0.8,
        clip_on=False
    )

    y = 0.775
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

        for (x, _), value in zip(
            columns,
            values
        ):

            ax.text(
                x,
                y,
                format_deviation(value),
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
        fontsize=10.5,
        fontweight="bold",
        va="center",
        color="#222222"
    )

    values = [
        germany_values["max"],
        germany_values["mean"],
        germany_values["min"]
    ]

    for (x, _), value in zip(
        columns,
        values
    ):

        ax.text(
            x,
            y,
            format_deviation(value),
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            ha="center",
            va="center",
            color=accent
        )

    unit = PARAMETERS[parameter]["unit"]

    ax.text(
        0.0,
        0.025,
        f"Einheit: {unit}",
        transform=ax.transAxes,
        fontsize=9,
        color="#666666"
    )

    if data_until is not None:

        ax.text(
            0.0,
            -0.015,
            "DWD-Daten bis: "
            + pd.Timestamp(data_until).strftime(
                "%d.%m.%Y %H:%M"
            )
            + " Uhr",
            transform=ax.transAxes,
            fontsize=8.5,
            color="#666666"
        )

    ax.text(
        0.0,
        -0.055,
        "Erstellt: "
        + created_at.strftime(
            "%d.%m.%Y %H:%M"
        )
        + " Uhr",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#666666"
    )


# ============================================================
# LEGENDE
# ============================================================

def draw_deviation_legend(
    ax,
    limit,
    unit
):

    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.91,
        f"Abweichung ({unit})",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#333333"
    )

    gradient = [
        [
            DEVIATION_CMAP(
                i / 255
            )
            for i in range(256)
        ]
    ]

    ax.imshow(
        gradient,
        extent=[
            0.08,
            0.92,
            0.48,
            0.72
        ],
        aspect="auto",
        interpolation="nearest"
    )

    for i in range(9):

        value = (
            -limit
            + (2 * limit * i / 8)
        )

        x = (
            0.08
            + (i / 8) * 0.84
        )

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
            format_deviation(value),
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            color="#333333"
        )

    ax.text(
        0.5,
        0.07,
        "Blau: Prognose niedriger  |  Rot: Prognose höher",
        transform=ax.transAxes,
        ha="center",
        fontsize=9.5,
        color="#555555"
    )


# ============================================================
# KARTE
# ============================================================

def plot_deviation_map(
    germany,
    gdf,
    state_df,
    germany_values,
    parameter,
    target_date,
    created_at,
    data_until,
    output_file
):

    log(
        f"Erstelle {output_file} ..."
    )

    cmap, norm, limit = get_color_scale(
        gdf,
        parameter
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

    germany.plot(
        ax=ax,
        color="#e2e2e2",
        edgecolor="#555555",
        linewidth=0.55,
        zorder=1
    )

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

    interpolation = live.interpolate(
        germany=germany,
        gdf=gdf,
        parameter="deviation",
        resolution_x=400,
        resolution_y=500,
        neighbors=8,
        power=2.0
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

    valid = gdf[
        gdf["deviation"].notna()
    ].copy()

    label_positions = live.calculate_label_positions(
        ax,
        valid,
        "deviation",
        min_distance=24,
        iterations=7
    )

    for index, row in valid.iterrows():

        if index in label_positions:

            text_x, text_y = label_positions[index]

        else:

            text_x = row.geometry.x
            text_y = row.geometry.y

        ax.text(
            text_x,
            text_y,
            format_deviation(row["deviation"]),
            fontsize=9.5,
            fontfamily="DejaVu Sans",
            fontweight="bold",
            ha="center",
            va="center",
            color="#000000",
            zorder=10
        )

    date_string = target_date.strftime(
        "%d.%m.%Y"
    )

    ax.set_title(
        f"{PARAMETERS[parameter]['title']}\n{date_string}",
        fontsize=18,
        fontweight="bold",
        pad=4
    )

    draw_summary(
        summary_ax,
        state_df,
        germany_values,
        parameter,
        created_at,
        data_until
    )

    draw_deviation_legend(
        legend_ax,
        limit,
        PARAMETERS[parameter]["unit"]
    )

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

    log(
        f"Fertig: {output_file}"
    )


# ============================================================
# HAUPTPROGRAMM
# ============================================================

def main():

    log("")
    log("=" * 70)
    log("DWD-MESSWERTE – MOSMIX-ABWEICHUNGEN")
    log("=" * 70)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    target_date = pd.Timestamp.now(
        tz="UTC"
    ).date()

    log(
        "Auswertungstag: "
        + target_date.strftime("%d.%m.%Y")
    )

    # --------------------------------------------------------
    # 1. STATIONSLISTE
    # --------------------------------------------------------

    station_list = live.load_station_list()

    # --------------------------------------------------------
    # 2. MOSMIX-PROGNOSE
    # --------------------------------------------------------

    forecast = load_forecast_archive(
        target_date
    )

    # --------------------------------------------------------
    # 3. DWD-MESSWERTE
    # --------------------------------------------------------

    actual, data_until_by_parameter = load_actual_values(
        target_date,
        station_list
    )

    # --------------------------------------------------------
    # 4. DEUTSCHLAND-GEOMETRIE
    # --------------------------------------------------------

    log(
        "Lade Deutschland-Geometrie ..."
    )

    germany = gpd.read_file(
        SHAPEFILE
    )

    # --------------------------------------------------------
    # 5. ZEITPUNKT
    # --------------------------------------------------------

    created_at = pd.Timestamp.now(
        tz="Europe/Berlin"
    ).to_pydatetime().replace(
        tzinfo=None
    )

    # --------------------------------------------------------
    # 6. ABWEICHUNGSKARTEN
    # --------------------------------------------------------

    for parameter in PARAMETERS:

        log("")
        log("=" * 70)

        log(
            f"Vergleiche Parameter: {parameter}"
        )

        log("=" * 70)

        deviation_gdf = create_deviation_data(
            actual,
            forecast,
            parameter
        )

        log(
            f"{len(deviation_gdf)} Stationen "
            "mit Messwert und Prognose."
        )

        state_df = calculate_state_deviations(
            deviation_gdf
        )

        germany_values = calculate_germany_deviations(
            deviation_gdf
        )

        output_file = os.path.join(
            OUTPUT_DIR,
            f"deviation_{PARAMETERS[parameter]['filename']}.png"
        )

        data_until = data_until_by_parameter.get(
            parameter
        )

        plot_deviation_map(
            germany=germany,
            gdf=deviation_gdf,
            state_df=state_df,
            germany_values=germany_values,
            parameter=parameter,
            target_date=target_date,
            created_at=created_at,
            data_until=data_until,
            output_file=output_file
        )

    # --------------------------------------------------------
    # FERTIG
    # --------------------------------------------------------

    log("")
    log("=" * 70)
    log("ALLE MOSMIX-ABWEICHUNGSKARTEN ERSTELLT")
    log("=" * 70)


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()
