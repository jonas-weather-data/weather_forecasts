import math
import re
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

print("Initialisiere GFS-Abweichungskarten ...", flush=True)
print("Lade Geo-, Plot- und Interpolationsbibliotheken ...", flush=True)

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.ops import unary_union

print("Bibliotheken geladen.", flush=True)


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

CLIMATE_PERIOD = "1991–2020"

# TTT, TX, TN und TGK werden als Temperaturabweichung dargestellt.
# RR1c und SunD1 werden als Anteil des Klimamittels in Prozent dargestellt.
PARAMETERS = {
    "TTT": {
        "name": "Tagesmitteltemperatur",
        "kind": "temperature",
        "prefix": "ttt"
    },
    "TX": {
        "name": "Tageshöchsttemperatur",
        "kind": "temperature",
        "prefix": "tx"
    },
    "TN": {
        "name": "Tagestiefsttemperatur",
        "kind": "temperature",
        "prefix": "tn"
    },
    "TGK": {
        "name": "Temperaturspanne",
        "kind": "temperature",
        "prefix": "tgk"
    },
    "RR1c": {
        "name": "Niederschlag",
        "kind": "precipitation",
        "prefix": "rr1c"
    },
    "SunD1": {
        "name": "Sonnenscheindauer",
        "kind": "sunshine",
        "prefix": "sund1"
    }
}

TEMPERATURE_DAILY_MIN = -15.0
TEMPERATURE_DAILY_MAX = 15.0
TEMPERATURE_CUMULATIVE_MIN = -12.0
TEMPERATURE_CUMULATIVE_MAX = 12.0

# Wiederverwendbare Berechnungen für alle Karten eines Modelllaufs.
INTERPOLATION_CACHE = OrderedDict()
LABEL_POSITION_CACHE = OrderedDict()
INTERPOLATION_CACHE_SIZE = 8
LABEL_POSITION_CACHE_SIZE = 8


# ============================================================
# FARBEN UND DARSTELLUNG
# ============================================================

TEMPERATURE_CMAP = LinearSegmentedColormap.from_list(
    "temperature_deviation",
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

PRECIPITATION_CMAP = LinearSegmentedColormap.from_list(
    "precipitation_percent",
    [
        "#85401f",
        "#b66b35",
        "#d9a36d",
        "#f5f1e7",
        "#9bc9df",
        "#438dbd",
        "#14558a"
    ]
)

SUNSHINE_CMAP = LinearSegmentedColormap.from_list(
    "sunshine_percent",
    [
        "#555555",
        "#858585",
        "#b9b9b9",
        "#f5f1e7",
        "#f5e5a1",
        "#f2c34d",
        "#e58a1f"
    ]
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


def normalize_station_ids(values):
    """Normalisiert DWD-Stationsnummern unabhängig von führenden Nullen."""
    result = pd.Series(values, dtype="string").str.strip()
    result = result.str.replace(r"\.0+$", "", regex=True)
    numeric = result.str.fullmatch(r"\d+", na=False)
    result.loc[numeric] = result.loc[numeric].str.zfill(5)
    return result


def select_run_statistics(latest_run):
    """Wählt je Parameter und Datensatztyp die tatsächliche Tagesstatistik.

    Das Archiv kann bei Tagesaggregaten (insbesondere SunD1) statt 'value'
    beispielsweise 'sum' oder 'total' führen. Ein hartes Filtern auf 'value'
    würde dann sämtliche Stations- und Regionalwerte verwerfen.
    """
    if "statistic" not in latest_run.columns:
        return latest_run

    preferred = (
        "value",
        "sum",
        "total",
        "daily_sum",
        "daily_total",
        "accumulation",
        "accumulated"
    )
    selected_groups = []

    for (parameter, record_type), group in latest_run.groupby(
        ["parameter", "record_type"],
        dropna=False,
        sort=False
    ):
        statistics = [
            str(value).strip().casefold()
            for value in group["statistic"].dropna().unique()
            if str(value).strip()
        ]
        available = set(statistics)

        if not available:
            selected_groups.append(group)
            log(
                f"Statistik {parameter}/{record_type}: keine Statistikkennung; "
                "Datensätze bleiben erhalten."
            )
            continue

        selected = next((name for name in preferred if name in available), None)
        if selected is None and len(available) == 1:
            selected = next(iter(available))
        if selected is None:
            raise ValueError(
                f"Mehrere nicht eindeutige Statistikkennungen für "
                f"{parameter}/{record_type}: {sorted(available)}. "
                "Die Daten werden nicht stillschweigend verworfen."
            )

        selected_group = group[
            group["statistic"].astype("string").str.strip().str.casefold() == selected
        ].copy()
        selected_groups.append(selected_group)
        log(
            f"Statistik ausgewählt {parameter}/{record_type}: {selected} "
            f"({len(selected_group)} Datensätze; vorhanden: {sorted(available)})."
        )

    if not selected_groups:
        return latest_run.iloc[0:0].copy()
    return pd.concat(selected_groups, ignore_index=True)


def format_value(value, parameter_config):
    if pd.isna(value):
        return "–"

    numeric_value = float(value)
    if parameter_config["kind"] != "temperature":
        return f"{numeric_value:,.0f} %".replace(",", ".")

    if numeric_value > 0:
        return f"+{numeric_value:.1f}".replace(".", ",")
    if numeric_value < 0:
        return f"−{abs(numeric_value):.1f}".replace(".", ",")
    return "0,0"


def format_timestamp(timestamp):
    return timestamp.strftime("%d.%m.%Y %H:%M:%S UTC")


def format_run_label(run_date, issue_time):
    run_date_value = pd.to_datetime(run_date, errors="coerce")
    if pd.isna(run_date_value):
        raise ValueError(f"Ungültiges GFS-Laufdatum: {run_date!r}")

    issue_text = str(issue_time).strip()
    hour_match = re.search(r"(?:^|[T\s])(\d{1,2})(?::\d{2})?", issue_text)
    if hour_match is None:
        compact = re.sub(r"\D", "", issue_text)
        if len(compact) == 2:
            hour_text = compact
        elif len(compact) == 10:
            hour_text = compact[8:10]
        else:
            raise ValueError(f"Ungültige GFS-Zyklusangabe für die Laufanzeige: {issue_time!r}")
    else:
        hour_text = hour_match.group(1)

    hour = int(hour_text)
    if not 0 <= hour <= 23:
        raise ValueError(f"Ungültige GFS-Laufstunde: {issue_time!r}")

    return f"{run_date_value.strftime('%d.%m.%Y')} {hour:02d}z"


def forecast_unit_factor(parameter, unit):
    """Liefert den Faktor zur Umrechnung in die Einheiten der Klimadatei."""
    if pd.isna(unit) or not str(unit).strip():
        raise ValueError(
            f"Für GFS-{parameter} fehlt die Einheit im GFS-Archiv. "
            "Einheitenlose Prozentvergleiche werden nicht berechnet."
        )

    normalized = (
        str(unit).strip().casefold()
        .replace("²", "2")
        .replace("−", "-")
        .replace("³", "3")
        .replace("^", "")
        .replace("{", "")
        .replace("}", "")
        .replace("**", "")
    )
    compact = re.sub(r"[\s_·]+", "", normalized)

    if parameter == "SunD1":
        if compact in {"s", "sec", "secs", "second", "seconds", "sek", "sekunde", "sekunden"}:
            return 1.0 / 3600.0
        if compact in {"min", "mins", "minute", "minutes", "minuten"}:
            return 1.0 / 60.0
        if compact in {"h", "hr", "hrs", "hour", "hours", "std", "stunde", "stunden"}:
            return 1.0
        raise ValueError(
            f"Nicht unterstützte Einheit {unit!r} für SunD1. "
            "Erwartet werden Sekunden, Minuten oder Stunden; "
            "das Klimamittel liegt in Stunden pro Tag vor."
        )

    if parameter == "RR1c":
        if compact in {
            "mm", "mm/day", "mm/d", "kg/m2", "kg/m^2", "kgm-2",
            "kgm^-2", "kgm**-2", "kg/m²", "kg/m2/day"
        }:
            # 1 kg/m² Wasser entspricht numerisch 1 mm Niederschlag.
            return 1.0
        if compact in {"m", "meter", "metre", "meter/day", "m/day"}:
            return 1000.0
        raise ValueError(
            f"Nicht unterstützte Einheit {unit!r} für RR1c. "
            "Erwartet werden mm, kg/m² oder m; "
            "das Klimamittel liegt in mm pro Tag vor."
        )

    raise ValueError(f"Keine Einheitenumrechnung für Parameter {parameter!r} definiert.")


def normalize_forecast_units(latest_run):
    """Bringt Prognosewerte auf Stunden bzw. mm passend zu mittelwerte.csv."""
    if "unit" not in latest_run.columns:
        raise ValueError(
            "Im GFS-Archiv fehlt die Spalte 'unit'. "
            "SunD1 und RR1c können damit nicht sicher mit den Klimamitteln verglichen werden."
        )

    latest_run = latest_run.copy()
    for parameter in ("SunD1", "RR1c"):
        parameter_mask = latest_run["parameter"] == parameter
        parameter_rows = latest_run.loc[parameter_mask]
        if parameter_rows.empty:
            continue

        conversions = {}
        for unit in parameter_rows["unit"].drop_duplicates().tolist():
            factor = forecast_unit_factor(parameter, unit)
            conversions[str(unit)] = factor
            unit_mask = parameter_mask & latest_run["unit"].astype("string").eq(str(unit)).fillna(False)
            latest_run.loc[unit_mask, "value"] = (
                to_numeric(latest_run.loc[unit_mask, "value"]) * factor
            )

        conversion_text = ", ".join(
            f"{unit!r} × {factor:g}" for unit, factor in conversions.items()
        )
        target_unit = "h" if parameter == "SunD1" else "mm"
        log(
            f"Einheitenumrechnung {parameter}: {conversion_text}; "
            f"Zieleinheit {target_unit}."
        )

    return latest_run


def log_climate_data_quality(station_normals):
    """Meldet auffällige Klimamittel, ohne Werte eigenmächtig zu verändern."""
    for parameter, warning_limit, unit_name in (
        ("SunD1", 12.0, "h/Tag"),
        ("RR1c", 10.0, "mm/Tag")
    ):
        columns = [
            column for column in station_normals.columns
            if column.startswith(f"{parameter}_")
        ]
        if not columns:
            log(f"Plausibilitätsprüfung {parameter}: keine Tagesmittelspalten gefunden.")
            continue

        numeric = station_normals[columns].apply(to_numeric)
        invalid_negative = int((numeric < 0).sum().sum())
        above_24 = int((numeric > 24).sum().sum()) if parameter == "SunD1" else 0
        suspicious_mask = numeric > warning_limit
        suspicious_count = int(suspicious_mask.sum().sum())

        valid_count = int(numeric.notna().sum().sum())
        log(
            f"Plausibilitätsprüfung {parameter}: {valid_count:,} gültige Stationsmittel, "
            f"{invalid_negative} negative Werte."
        )
        if above_24:
            log(
                f"FEHLERHINWEIS {parameter}: {above_24} Werte über 24 h/Tag. "
                "Diese Werte sind physikalisch unmöglich und müssen in mittelwerte.csv geprüft werden."
            )

        if suspicious_count:
            entries = []
            row_indices, column_indices = np.where(suspicious_mask.to_numpy())
            for row_index, column_index in zip(row_indices, column_indices):
                row = station_normals.iloc[row_index]
                column = columns[column_index]
                entries.append((
                    float(numeric.iloc[row_index, column_index]),
                    str(row["station_id"]),
                    str(row["name"]),
                    str(row["bundesland"]),
                    column
                ))

            entries.sort(reverse=True)
            log(
                f"Plausibilitätshinweis {parameter}: {suspicious_count} Stationsmittel "
                f"über {warning_limit:g} {unit_name}; diese Werte werden nicht automatisch verworfen."
            )
            for value, station_id, name, state, column in entries[:8]:
                log(
                    f"  {station_id} {name} ({state}), {column}: "
                    f"{value:g} {unit_name}"
                )


# ============================================================
# KLIMAMITTEL LADEN
# ============================================================


def load_climate_normals():
    if not CLIMATE_FILE.exists():
        raise FileNotFoundError(
            f"Klimadatei fehlt: {CLIMATE_FILE}. "
            "mittelwerte.csv muss neben main_germany.py liegen."
        )

    log(f"Lade Klimamittel: {CLIMATE_FILE}")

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
    climate["station_id"] = normalize_station_ids(climate["station_id"])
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
            "Doppelte station_id in den Klimamitteln: "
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
        f"Klimamittel geladen: {len(station_normals)} Stationen, "
        f"{len(state_normals)} Bundesländer und Deutschland."
    )
    log_climate_data_quality(station_normals)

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
            f"Kein GFS-Monatsarchiv in {GFS_ARCHIVE_DIR} gefunden."
        )
    archive_file = archive_files[-1]

    archive_size_mb = archive_file.stat().st_size / (1024 * 1024)
    log(
        f"Lese vorhandenes GFS-Monatsarchiv: {archive_file} "
        f"({archive_size_mb:.1f} MB komprimiert). "
        "Es werden ausschließlich der neueste Lauf und die benötigten "
        "Parameter ausgewertet."
    )

    required_columns = {
        "run_timestamp", "run_date", "issue_time", "forecast_date",
        "record_type", "parameter", "value", "unit", "station_id", "name",
        "bundesland", "region", "latitude", "longitude"
    }

    header = pd.read_csv(
        archive_file,
        compression="gzip",
        encoding="utf-8",
        nrows=0
    )
    available_columns = set(header.columns.str.strip())
    missing_columns = required_columns - available_columns
    if missing_columns:
        raise ValueError(
            f"Fehlende Spalten im GFS-Archiv: {sorted(missing_columns)}"
        )

    use_columns = sorted(
        required_columns | ({"statistic"} if "statistic" in available_columns else set())
    )
    parameter_codes = set(PARAMETERS)
    latest_timestamp_text = None
    latest_run_parts = []
    rows_read = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            archive_file,
            compression="gzip",
            encoding="utf-8",
            usecols=use_columns,
            dtype={"station_id": "string", "run_timestamp": "string"},
            chunksize=1_000_000,
            low_memory=False
        ),
        start=1
    ):
        rows_read += len(chunk)
        chunk.columns = chunk.columns.str.strip()
        chunk["run_timestamp"] = chunk["run_timestamp"].str.strip()
        chunk_maximum = chunk["run_timestamp"].max()

        if pd.notna(chunk_maximum):
            if latest_timestamp_text is None or chunk_maximum > latest_timestamp_text:
                latest_timestamp_text = chunk_maximum
                latest_run_parts = []

            if chunk_maximum == latest_timestamp_text:
                latest_rows = chunk[
                    (chunk["run_timestamp"] == latest_timestamp_text)
                    & chunk["parameter"].astype("string").str.strip().isin(parameter_codes)
                    & chunk["record_type"].astype("string").str.strip().str.lower().isin(
                        ["station", "bundesland", "germany", "deutschland"]
                    )
                ].copy()
                if not latest_rows.empty:
                    latest_run_parts.append(latest_rows)

        log(
            f"GFS-Archiv: {rows_read:,} Datensätze geprüft "
            f"(Block {chunk_number}); neuester Lauf: "
            f"{latest_timestamp_text if latest_timestamp_text is not None else 'noch nicht erkannt'}"
        )

    if latest_timestamp_text is None:
        raise ValueError("Im GFS-Archiv steht kein gültiger run_timestamp.")

    latest_timestamp = pd.to_datetime(
        latest_timestamp_text,
        utc=True,
        errors="coerce"
    )
    if pd.isna(latest_timestamp):
        raise ValueError("Der neueste run_timestamp im GFS-Archiv ist ungültig.")
    if not latest_run_parts:
        raise ValueError(
            "Der neueste GFS-Lauf enthält keine Datensätze für die benötigten Parameter."
        )

    latest_run = pd.concat(latest_run_parts, ignore_index=True)
    latest_run["record_type"] = (
        latest_run["record_type"].astype("string").str.strip().str.lower()
    )
    latest_run["parameter"] = (
        latest_run["parameter"].astype("string").str.strip()
    )
    latest_run["station_id"] = normalize_station_ids(latest_run["station_id"])
    latest_run["unit"] = latest_run["unit"].astype("string").str.strip()
    latest_run["forecast_date"] = pd.to_datetime(
        latest_run["forecast_date"],
        errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    latest_run["value"] = to_numeric(latest_run["value"])

    if "statistic" in latest_run.columns:
        latest_run["statistic"] = (
            latest_run["statistic"].astype("string").str.strip().str.casefold()
        )
        log("Statistikkennungen im neuesten GFS-Lauf:")
        statistic_counts = (
            latest_run.groupby(["parameter", "record_type", "statistic"], dropna=False)
            .size()
            .reset_index(name="anzahl")
        )
        for _, statistic_row in statistic_counts.iterrows():
            log(
                f"  {statistic_row['parameter']}/{statistic_row['record_type']}/"
                f"{statistic_row['statistic']}: {int(statistic_row['anzahl']):,}"
            )
        latest_run = select_run_statistics(latest_run)

    # SunD1 wird in der Quelldatei je nach Datenquelle in Sekunden,
    # Minuten oder Stunden geführt. Die Klimamittel stehen in Stunden.
    # RR1c in kg/m² ist numerisch identisch mit mm Niederschlag.
    latest_run = normalize_forecast_units(latest_run)

    station_rows_by_parameter = {}
    forecast_dates_by_parameter = {}

    for parameter in PARAMETERS:
        parameter_rows = latest_run[
            latest_run["parameter"] == parameter
        ].copy()

        station_rows = parameter_rows[
            parameter_rows["record_type"] == "station"
        ].copy()
        station_rows = station_rows.dropna(
            subset=["forecast_date", "station_id"]
        )

        if not station_rows.empty:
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
                    f"Doppelte GFS-{parameter}-Stationswerte im neuesten Lauf:\n"
                    f"{examples.to_string(index=False)}"
                )

        # Die Prognosetage werden aus sämtlichen GFS-Datensatztypen ermittelt.
        # Damit bleiben Tage vorhanden, an denen nur Bundesland-/Deutschland-
        # werte, aber keine gültigen Stationswerte geliefert werden.
        forecast_dates = sorted(
            pd.to_datetime(parameter_rows["forecast_date"], errors="coerce")
            .dropna().dt.date.unique()
        )
        station_rows_by_parameter[parameter] = station_rows
        forecast_dates_by_parameter[parameter] = forecast_dates

        log(
            f"{parameter}: {len(forecast_dates)} Prognosetage, "
            f"{len(station_rows)} Stationswerte, "
            f"{len(parameter_rows) - len(station_rows)} regionale Datensätze."
        )
        if station_rows.empty:
            log(
                f"Hinweis: Für {parameter} liegen im neuesten Lauf keine "
                "Stationswerte vor; die Karten werden aus regionalen Werten "
                "erstellt, sofern verfügbar."
            )

    if station_rows_by_parameter["TTT"].empty:
        raise ValueError(
            "Der neueste GFS-Lauf enthält keine Stationswerte für TTT."
        )

    run_date_values = latest_run["run_date"].dropna().astype(str).unique()
    issue_time_values = latest_run["issue_time"].dropna().astype(str).unique()
    run_date = run_date_values[0] if len(run_date_values) else "unbekannt"
    issue_time = issue_time_values[0] if len(issue_time_values) else "unbekannt"
    run_label = format_run_label(run_date, issue_time)

    log(f"GFS-Lauf: {run_label}")
    log(f"Archivzeitpunkt: {format_timestamp(latest_timestamp)}")
    log(f"Datensätze des neuesten Laufs: {len(latest_run)}")

    return (
        latest_run,
        station_rows_by_parameter,
        forecast_dates_by_parameter,
        archive_file,
        latest_timestamp,
        run_label
    )


# ============================================================
# TAGESABWEICHUNGEN BERECHNEN
# ============================================================


def get_normal_column(parameter, forecast_date):
    return f"{parameter}_{forecast_date.strftime('%d%m')}"


def calculate_metric(forecast_value, normal_value, parameter_config):
    if pd.isna(forecast_value) or pd.isna(normal_value):
        return np.nan

    if parameter_config["kind"] == "temperature":
        return float(forecast_value) - float(normal_value)

    # Prognosewerte sind vorher auf Stunden (SunD1) bzw. mm (RR1c)
    # umgerechnet worden. Der Prozentwert wird nicht begrenzt.
    if float(normal_value) <= 0 or float(forecast_value) < 0:
        return np.nan

    return float(forecast_value) / float(normal_value) * 100.0


def calculate_station_deviations(
    station_rows,
    station_normals,
    parameter,
    parameter_config,
    forecast_date
):
    date_string = forecast_date.isoformat()
    normal_column = get_normal_column(parameter, forecast_date)

    if normal_column not in station_normals.columns:
        raise ValueError(
            f"Klimaspalte {normal_column} fehlt in mittelwerte.csv."
        )

    forecast_day = station_rows[
        station_rows["forecast_date"] == date_string
    ].copy()

    if forecast_day.empty:
        log(
            f"Hinweis {date_string} ({parameter}): Keine Stationsprognosen; "
            "es werden die regionalen GFS-Werte verwendet."
        )
        empty = station_rows.iloc[0:0].copy()
        empty["normal_value"] = pd.Series(dtype=float)
        empty["deviation"] = pd.Series(dtype=float)
        return empty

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
    matched_normals = int(result["normal_value"].notna().sum())
    positive_normals = int((result["normal_value"] > 0).sum())
    log(
        f"{parameter} {date_string}: {len(result)} GFS-Stationswerte, "
        f"{matched_normals} passende Klimamittel, "
        f"{positive_normals} positive Klimamittel."
    )
    result["deviation"] = [
        calculate_metric(forecast_value, normal_value, parameter_config)
        for forecast_value, normal_value in zip(
            result["value"],
            result["normal_value"]
        )
    ]

    valid_values = int(result["deviation"].notna().sum())
    missing_values = len(result) - valid_values
    if missing_values:
        log(
            f"Hinweis {date_string} ({parameter}): Für {missing_values} von "
            f"{len(result)} Stationen ist kein gültiger Kartenwert vorhanden "
            "(fehlende Klimamittel oder bei Prozentwerten Klimamittel <= 0)."
        )
    if valid_values == 0:
        log(
            f"Hinweis {date_string} ({parameter}): Keine gültigen "
            "Stationsvergleiche; die Karte wird ersatzweise aus den "
            "Bundeslandwerten interpoliert, sofern diese vorliegen."
        )

    if parameter_config["kind"] != "temperature" and valid_values:
        largest = result.loc[result["deviation"].idxmax()]
        if float(largest["deviation"]) >= 1000.0:
            log(
                f"Hoher Prozentwert {parameter} {date_string}: "
                f"{largest['name']} ({largest['station_id']}), "
                f"Prognose {float(largest['value']):g}, "
                f"Klimamittel {float(largest['normal_value']):g}, "
                f"= {float(largest['deviation']):.0f} %."
            )

    result["latitude"] = to_numeric(result["latitude"])
    result["longitude"] = to_numeric(result["longitude"])
    result = result.dropna(subset=["latitude", "longitude"])

    return result


def calculate_regional_values(
    latest_run,
    state_normals,
    germany_normal,
    state_names,
    parameter,
    parameter_config,
    forecast_date,
    daily_station_data
):
    """Vergleicht GFS-Bundesland-/Deutschlandwerte mit den passenden Klimamitteln.

    Fehlen regionale GFS-Werte, wird ersatzweise aus Stationen aggregiert,
    für die Prognose und Klimamittel desselben Tages vorhanden sind.
    """
    date_string = forecast_date.isoformat()
    normal_column = get_normal_column(parameter, forecast_date)

    day_rows = latest_run[
        (latest_run["forecast_date"] == date_string)
        & (latest_run["parameter"] == parameter)
    ].copy()

    state_normal_map = {}
    for _, row in state_normals.iterrows():
        state_normal_map[normalize_text(row["bundesland"])] = to_numeric(
            pd.Series([row[normal_column]])
        ).iloc[0]

    forecast_state_map = {}
    forecast_states = day_rows[day_rows["record_type"] == "bundesland"]
    for _, row in forecast_states.iterrows():
        region_value = row.get("region")
        if pd.isna(region_value) or not str(region_value).strip():
            region_value = row.get("bundesland")
        region_key = normalize_text(region_value)
        if region_key:
            forecast_state_map[region_key] = to_numeric(
                pd.Series([row["value"]])
            ).iloc[0]

    def aggregate_station_values(station_data):
        valid = station_data.dropna(subset=["value", "normal_value"])
        if parameter_config["kind"] == "temperature":
            if valid.empty:
                return np.nan, np.nan
            return float(valid["value"].mean()), float(valid["normal_value"].mean())

        valid = valid[
            (valid["value"] >= 0)
            & (valid["normal_value"] >= 0)
        ]
        if valid.empty:
            return np.nan, np.nan
        return float(valid["value"].sum()), float(valid["normal_value"].sum())

    result = {}
    for state_name in state_names:
        region_key = normalize_text(state_name)
        forecast_value = forecast_state_map.get(region_key, np.nan)
        normal_value = state_normal_map.get(region_key, np.nan)

        # Regionale GFS-Prognose und regionales Klimamittel gehören zusammen.
        # Nur wenn eine Seite fehlt, wird auf denselben Stationssatz zurückgefallen.
        if pd.isna(forecast_value) or pd.isna(normal_value):
            state_stations = daily_station_data[
                daily_station_data["bundesland"].astype("string").str.strip()
                == state_name
            ]
            fallback_forecast, fallback_normal = aggregate_station_values(state_stations)
            if pd.notna(fallback_forecast) and pd.notna(fallback_normal):
                forecast_value = fallback_forecast
                normal_value = fallback_normal

        result[state_name] = {
            "forecast": forecast_value,
            "normal": normal_value,
            "metric": calculate_metric(
                forecast_value,
                normal_value,
                parameter_config
            )
        }

    germany_rows = day_rows[
        day_rows["record_type"].isin(["germany", "deutschland"])
    ]
    germany_forecast = (
        to_numeric(pd.Series([germany_rows.iloc[0]["value"]])).iloc[0]
        if not germany_rows.empty else np.nan
    )
    germany_climate = to_numeric(
        pd.Series([germany_normal[normal_column]])
    ).iloc[0]

    if pd.isna(germany_forecast) or pd.isna(germany_climate):
        fallback_forecast, fallback_normal = aggregate_station_values(daily_station_data)
        if pd.notna(fallback_forecast) and pd.notna(fallback_normal):
            germany_forecast = fallback_forecast
            germany_climate = fallback_normal

    germany_result = {
        "forecast": germany_forecast,
        "normal": germany_climate,
        "metric": calculate_metric(
            germany_forecast,
            germany_climate,
            parameter_config
        )
    }

    return result, germany_result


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


def prepare_interpolation_grid(germany, resolution_x=400, resolution_y=500):
    """Berechnet das geografische Raster und die Deutschland-Maske genau einmal."""
    xmin, ymin, xmax, ymax = germany.total_bounds
    x_values = np.linspace(xmin, xmax, resolution_x)
    y_values = np.linspace(ymin, ymax, resolution_y)
    grid_x, grid_y = np.meshgrid(x_values, y_values)

    transformer = Transformer.from_crs(
        germany.crs,
        "EPSG:3035",
        always_xy=True
    )
    projected_x, projected_y = transformer.transform(grid_x, grid_y)
    grid_coordinates = np.column_stack((projected_x.ravel(), projected_y.ravel()))

    geometry = unary_union(germany.geometry)
    inside = contains_xy(geometry, grid_x, grid_y).ravel()

    return {
        "grid_x": grid_x,
        "grid_y": grid_y,
        "grid_coordinates": grid_coordinates,
        "inside": inside,
        "transformer": transformer
    }


def interpolate(gdf, interpolation_grid, cache_key):
    valid = gdf[gdf["deviation"].notna()].copy()
    if valid.empty:
        return None

    # Stabile Reihenfolge: derselbe Stationssatz erzeugt denselben Cache-Schlüssel.
    valid["station_id"] = valid["station_id"].astype(str)
    valid = valid.sort_values("station_id", kind="mergesort")
    station_values = valid["deviation"].to_numpy(dtype=float)

    cached = INTERPOLATION_CACHE.get(cache_key)
    if cached is None:
        transformer = interpolation_grid["transformer"]
        station_x, station_y = transformer.transform(
            valid.geometry.x.to_numpy(),
            valid.geometry.y.to_numpy()
        )
        station_coordinates = np.column_stack((station_x, station_y))
        tree = cKDTree(station_coordinates)
        k = min(8, len(valid))
        distances, indices = tree.query(
            interpolation_grid["grid_coordinates"],
            k=k,
            workers=-1
        )

        if k == 1:
            distances = distances[:, None]
            indices = indices[:, None]

        weights = 1.0 / np.maximum(distances, 0.001) ** 2.0
        exact = distances[:, 0] < 0.001
        weight_sums = weights.sum(axis=1)

        cached = (
            indices.astype(np.int32, copy=False),
            weights.astype(np.float64, copy=False),
            weight_sums.astype(np.float64, copy=False),
            exact
        )
        INTERPOLATION_CACHE[cache_key] = cached
        while len(INTERPOLATION_CACHE) > INTERPOLATION_CACHE_SIZE:
            INTERPOLATION_CACHE.popitem(last=False)
        log(f"Interpolations-Nachbarn einmalig berechnet ({len(valid)} Stationen).")
    else:
        INTERPOLATION_CACHE.move_to_end(cache_key)

    indices, weights, weight_sums, exact = cached
    interpolated = np.einsum(
        "ij,ij->i",
        weights,
        station_values[indices],
        optimize=True
    ) / weight_sums
    interpolated[exact] = station_values[indices[exact, 0]]
    interpolated = interpolated.reshape(interpolation_grid["grid_x"].shape)
    mask = ~interpolation_grid["inside"].reshape(interpolated.shape)
    interpolated = np.ma.array(interpolated, mask=mask, copy=False)

    return (
        interpolation_grid["grid_x"],
        interpolation_grid["grid_y"],
        interpolated
    )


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


def get_cached_label_positions(ax, gdf):
    ordered = gdf.assign(
        _station_key=gdf["station_id"].astype(str)
    ).sort_values("_station_key", kind="mergesort")
    cache_key = tuple(ordered["_station_key"].tolist())
    cached = LABEL_POSITION_CACHE.get(cache_key)
    if cached is not None:
        LABEL_POSITION_CACHE.move_to_end(cache_key)
        return cached

    positions_by_index = calculate_label_positions(ax, ordered)
    positions_by_station = {
        str(row["station_id"]): tuple(positions_by_index[index])
        for index, row in ordered.iterrows()
        if index in positions_by_index
    }
    LABEL_POSITION_CACHE[cache_key] = positions_by_station
    while len(LABEL_POSITION_CACHE) > LABEL_POSITION_CACHE_SIZE:
        LABEL_POSITION_CACHE.popitem(last=False)
    log(f"Stationsbeschriftungen einmalig positioniert ({len(gdf)} Stationen).")
    return positions_by_station


# ============================================================
# STATISTIK UND KARTENLAYOUT
# ============================================================


def calculate_statistics(gdf, state_names, regional_means, germany_mean, parameter_config):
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
    run_label,
    created_at,
    period_label,
    parameter_config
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
        0, 0.963, "Lauf",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#777777"
    )
    ax.text(
        1, 0.963, run_label,
        transform=ax.transAxes,
        fontsize=9.5,
        ha="right",
        va="top",
        color="#333333"
    )
    ax.text(
        0, 0.925, "Erstellt am",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#777777"
    )
    ax.text(
        1, 0.925, created_at.strftime("%d.%m.%Y %H:%M:%S Uhr"),
        transform=ax.transAxes,
        fontsize=9.5,
        ha="right",
        va="top",
        color="#333333"
    )
    ax.text(
        0, 0.887, "Klimamittel",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#777777"
    )
    ax.text(
        1, 0.887, CLIMATE_PERIOD,
        transform=ax.transAxes,
        fontsize=10.5,
        ha="right",
        va="top",
        color="#333333"
    )

    ax.plot(
        [0, 1], [0.849, 0.849],
        transform=ax.transAxes,
        color="#bdbdbd",
        linewidth=0.8,
        clip_on=False
    )

    columns = [(0.68, "MAX"), (0.84, "Ø"), (0.98, "MIN")]
    ax.text(
        0, 0.819, "Bundesland",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        color="#333333"
    )

    for x, label in columns:
        ax.text(
            x, 0.819, label,
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            ha="center",
            va="top",
            color=accent
        )

    ax.plot(
        [0, 1], [0.779, 0.779],
        transform=ax.transAxes,
        color="#bdbdbd",
        linewidth=0.8,
        clip_on=False
    )

    y = 0.752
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
                x, y, format_value(value, parameter_config),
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
            x, y, format_value(value, parameter_config),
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


def percent_color_transform(values):
    """Logarithmische Farbtransformation mit 100 % als neutralem Mittelpunkt."""
    values = np.ma.asarray(values, dtype=float)
    return np.sign(values - 100.0) * np.log1p(np.abs(values - 100.0) / 100.0)


def get_percent_ticks(maximum):
    if maximum <= 200:
        return [
            float(tick)
            for tick in (0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200)
            if tick <= maximum
        ]

    # Oberhalb 200 % liegen die Ticks in gleichmäßigen Abständen auf der
    # logarithmisch transformierten Farbskala. So bleiben auch mehrere Tausend
    # Prozent lesbar, ohne die Werte abzuschneiden oder Ticks am Rand zu stapeln.
    transformed_maximum = math.log1p((maximum - 100.0) / 100.0)
    upper_ticks = [
        100.0 + 100.0 * math.expm1(transformed_maximum * fraction)
        for fraction in (0.2, 0.4, 0.6, 0.8, 1.0)
    ]
    return [0.0, 20.0, 40.0, 60.0, 80.0, 100.0] + upper_ticks

def get_scale(parameter_config, cumulative, percent_values=None):
    if parameter_config["kind"] == "temperature":
        if cumulative:
            minimum = TEMPERATURE_CUMULATIVE_MIN
            maximum = TEMPERATURE_CUMULATIVE_MAX
            ticks = [-12, -8, -4, 0, 4, 8, 12]
        else:
            minimum = TEMPERATURE_DAILY_MIN
            maximum = TEMPERATURE_DAILY_MAX
            ticks = [-15, -10, -5, 0, 5, 10, 15]
        norm = Normalize(vmin=minimum, vmax=maximum, clip=False)
    else:
        values = np.asarray(
            [] if percent_values is None else percent_values,
            dtype=float
        )
        values = values[np.isfinite(values)]
        maximum = max(200.0, float(values.max())) if values.size else 200.0
        minimum = 0.0
        ticks = get_percent_ticks(maximum)
        norm = TwoSlopeNorm(
            vmin=float(percent_color_transform(0.0)),
            vcenter=0.0,
            vmax=float(percent_color_transform(maximum))
        )

    # Prozentwerte werden weder bei der Berechnung noch bei der Farbzuordnung
    # begrenzt. Die logarithmische Farbtransformation hält 100 % in der Mitte
    # und lässt auch sehr große Abweichungen unterscheidbar.
    return norm, minimum, maximum, ticks

def get_colormap(parameter_config):
    if parameter_config["kind"] == "temperature":
        return TEMPERATURE_CMAP
    if parameter_config["kind"] == "precipitation":
        return PRECIPITATION_CMAP
    return SUNSHINE_CMAP


def draw_legend(ax, parameter_config, cumulative, percent_values=None):
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    norm, minimum, maximum, ticks = get_scale(
        parameter_config,
        cumulative,
        percent_values
    )
    cmap = get_colormap(parameter_config)

    if parameter_config["kind"] == "temperature":
        title = f"Abweichung der {parameter_config['name']} in °C"
        left_caption = "kälter / geringer als Klimamittel"
        right_caption = "wärmer / höher als Klimamittel"
    elif parameter_config["kind"] == "precipitation":
        title = "Niederschlag in % des Klimamittels"
        left_caption = "trockener als Klimamittel"
        right_caption = "nasser als Klimamittel"
    else:
        title = "Sonnenscheindauer in % des Klimamittels"
        left_caption = "weniger Sonnenschein"
        right_caption = "mehr Sonnenschein"

    ax.text(
        0.5, 0.91, title,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#333333"
    )

    gradient = [[cmap(i / 255) for i in range(256)]]
    ax.imshow(
        gradient,
        extent=[0.08, 0.92, 0.48, 0.72],
        aspect="auto",
        interpolation="nearest"
    )

    for value in ticks:
        if parameter_config["kind"] == "temperature":
            normalized_position = (value - minimum) / (maximum - minimum)
        else:
            normalized_position = float(norm(percent_color_transform(value)))
        x = 0.08 + normalized_position * 0.84
        ax.plot(
            [x, x], [0.44, 0.48],
            transform=ax.transAxes,
            color="#555555",
            linewidth=0.6
        )
        if parameter_config["kind"] == "temperature":
            label = f"{value:+d}" if value else "0"
        else:
            label = f"{value:,.0f} %".replace(",", ".")
        ax.text(
            x, 0.34, label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            color="#333333"
        )

    ax.text(
        0.08, 0.13, left_caption,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=9,
        color="#333333"
    )
    ax.text(
        0.92, 0.13, right_caption,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=9,
        color="#333333"
    )
    if parameter_config["kind"] != "temperature":
        ax.text(
            0.5, 0.015, "Logarithmische Farbabstufung um 100 %",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
            color="#777777"
        )


class MapRenderer:
    """Hält Karte, Deutschland-Geometrie und Stationslabels für alle PNGs offen."""

    def __init__(
        self,
        germany,
        state_names,
        station_meta,
        interpolation_grid,
        run_label,
        created_at
    ):
        self.germany = germany
        self.state_names = state_names
        self.interpolation_grid = interpolation_grid
        self.run_label = run_label
        self.created_at = created_at

        self.fig = plt.figure(figsize=(15, 14), facecolor="white")
        grid = self.fig.add_gridspec(
            2,
            2,
            height_ratios=[12, 1.25],
            width_ratios=[4.7, 2.25],
            hspace=0.06,
            wspace=0.005
        )
        self.map_ax = self.fig.add_subplot(grid[0, 0])
        self.summary_ax = self.fig.add_subplot(grid[0, 1])
        self.legend_ax = self.fig.add_subplot(grid[1, :])

        log("Zeichne Deutschland-Geometrie einmalig ...")
        germany.plot(
            ax=self.map_ax,
            color="#e2e2e2",
            edgecolor="#555555",
            linewidth=0.55,
            zorder=1
        )
        germany.boundary.plot(
            ax=self.map_ax,
            color="#555555",
            linewidth=0.55,
            zorder=4
        )

        xmin, ymin, xmax, ymax = germany.total_bounds
        padx = (xmax - xmin) * 0.025
        pady = (ymax - ymin) * 0.025
        self.map_ax.set_xlim(xmin - padx, xmax + padx)
        self.map_ax.set_ylim(ymin - pady, ymax + pady)
        self.map_ax.set_xlabel(
            "Längengrad (°)", fontsize=11, color="#555555", labelpad=5
        )
        self.map_ax.set_ylabel(
            "Breitengrad (°)", fontsize=11, color="#555555", labelpad=5
        )
        self.map_ax.tick_params(axis="both", labelsize=10, colors="#555555")

        self.fig.subplots_adjust(
            left=0.02, right=0.97, top=0.96, bottom=0.025
        )

        blank = np.ma.masked_all(
            (
                interpolation_grid["grid_y"].shape[0],
                interpolation_grid["grid_x"].shape[1]
            ),
            dtype=float
        )
        self.mesh = self.map_ax.pcolormesh(
            interpolation_grid["grid_x"],
            interpolation_grid["grid_y"],
            blank,
            cmap=TEMPERATURE_CMAP,
            norm=Normalize(vmin=TEMPERATURE_DAILY_MIN, vmax=TEMPERATURE_DAILY_MAX),
            shading="auto",
            alpha=0.96,
            zorder=2
        )

        # Ein gemeinsamer Stationssatz hält die Labels über alle Parameter stabil.
        label_data = station_meta.copy()
        label_data["deviation"] = 0.0
        label_gdf = create_geodata(label_data)
        if label_gdf.crs != germany.crs:
            label_gdf = label_gdf.to_crs(germany.crs)
        label_positions = calculate_label_positions(self.map_ax, label_gdf)

        self.label_artists = {}
        for index, row in label_gdf.iterrows():
            position = label_positions.get(index)
            if position is None:
                position = (row.geometry.x, row.geometry.y)
            artist = self.map_ax.text(
                position[0],
                position[1],
                "",
                fontsize=10,
                fontfamily="DejaVu Sans",
                fontweight="bold",
                ha="center",
                va="center",
                color="#000000",
                zorder=10,
                visible=False
            )
            self.label_artists[str(row["station_id"])] = artist

        self.title_artist = self.map_ax.set_title(
            "",
            fontsize=18,
            fontweight="bold",
            pad=4
        )
        self.no_data_artist = self.map_ax.text(
            0.5,
            0.5,
            "Keine gültigen Vergleichswerte verfügbar",
            transform=self.map_ax.transAxes,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="#555555",
            bbox={"facecolor": "white", "edgecolor": "#999999", "alpha": 0.9, "pad": 8},
            zorder=20,
            visible=False
        )
        log(
            f"Kartenfläche initialisiert; {len(self.label_artists)} "
            "Stationslabels vorbereitet."
        )

    def create_regional_interpolation_points(self, regional_means, germany_mean):
        """Erzeugt regionale oder notfalls einen nationalen Interpolationsstützpunkt."""
        columns = [
            "station_id", "name", "bundesland", "latitude", "longitude",
            "deviation", "geometry"
        ]
        name_columns = [
            column for column in (
                "NAME_1", "VARNAME_1", "NL_NAME_1", "name", "NAME_1_DE"
            )
            if column in self.germany.columns
        ]

        targets = {
            normalize_text(state): float(value)
            for state, value in regional_means.items()
            if pd.notna(value) and np.isfinite(float(value))
        }
        rows = []
        if name_columns:
            for _, state_row in self.germany.iterrows():
                aliases = set()
                for column in name_columns:
                    raw_name = state_row.get(column)
                    if pd.isna(raw_name):
                        continue
                    for alias in str(raw_name).replace("|", ";").split(";"):
                        aliases.add(normalize_text(alias))

                matching_state = next(
                    (state for state in targets if state in aliases),
                    None
                )
                if matching_state is None:
                    continue

                point = state_row.geometry.representative_point()
                rows.append({
                    "station_id": f"regional:{matching_state}",
                    "name": matching_state,
                    "bundesland": matching_state,
                    "latitude": point.y,
                    "longitude": point.x,
                    "deviation": targets[matching_state],
                    "geometry": point
                })

        # Auch bei null passenden Bundesländern bleibt die GeoDataFrame-Struktur
        # vollständig. Ein leerer DataFrame darf nicht ohne geometry-Spalte
        # an GeoPandas übergeben werden.
        fallback = gpd.GeoDataFrame(
            rows,
            columns=columns,
            geometry="geometry",
            crs=self.germany.crs
        )

        # Sind keine Bundeslandwerte verfügbar, kann ein gültiger Deutschlandwert
        # als einzelner Stützpunkt eine flächige, konstante Interpolation liefern.
        if fallback.empty and pd.notna(germany_mean) and np.isfinite(float(germany_mean)):
            country_geometry = unary_union(self.germany.geometry)
            point = country_geometry.representative_point()
            fallback = gpd.GeoDataFrame(
                [{
                    "station_id": "regional:deutschland",
                    "name": "Deutschland",
                    "bundesland": "Deutschland",
                    "latitude": point.y,
                    "longitude": point.x,
                    "deviation": float(germany_mean),
                    "geometry": point
                }],
                columns=columns,
                geometry="geometry",
                crs=self.germany.crs
            )
            log(
                "Keine verwendbaren Bundeslandwerte; verwende den "
                "Deutschlandwert als Interpolationsstützpunkt."
            )

        log(
            f"Regionale Ersatzinterpolation: {len(fallback)} "
            "Stützpunkte mit gültigen Werten."
        )
        return fallback

    def save(
        self,
        gdf,
        regional_means,
        germany_mean,
        forecast_date,
        output_file,
        parameter_config,
        cumulative_days=None
    ):
        map_started = time.perf_counter()
        cumulative = cumulative_days is not None
        self.no_data_artist.set_visible(False)
        log(f"Erstelle Karte: {output_file.name}")

        map_gdf = (
            gdf.copy()
            if gdf.crs == self.germany.crs
            else gdf.to_crs(self.germany.crs).copy()
        )
        state_df, germany_stats = calculate_statistics(
            map_gdf,
            self.state_names,
            regional_means,
            germany_mean,
            parameter_config
        )

        valid = map_gdf[map_gdf["deviation"].notna()].copy()
        interpolation_gdf = map_gdf
        current_values = {
            str(row["station_id"]): float(row["deviation"])
            for _, row in valid.iterrows()
        }

        if valid.empty:
            interpolation_gdf = self.create_regional_interpolation_points(
                regional_means,
                germany_mean
            )
            current_values = {}
            if interpolation_gdf.empty:
                log(
                    f"WARNUNG: Für {parameter_config['name']} am {forecast_date} "
                    "liegen weder gültige Stations- noch Regionalwerte vor. "
                    "Die Karte wird trotzdem mit einem eindeutigen Hinweis gespeichert."
                )
                self.no_data_artist.set_visible(True)
        elif len(valid) < 3:
            log(
                f"Hinweis: Für {parameter_config['name']} am {forecast_date} "
                f"stehen nur {len(valid)} gültige Stationswerte bereit; "
                "die Interpolation wird trotzdem durchgeführt."
            )

        interpolation_valid = interpolation_gdf[
            interpolation_gdf["deviation"].notna()
        ]
        interpolation_key = tuple(
            interpolation_valid["station_id"]
            .astype(str)
            .sort_values(kind="mergesort")
            .tolist()
        )
        interpolation = interpolate(
            interpolation_gdf,
            self.interpolation_grid,
            interpolation_key
        )
        if interpolation is None:
            values = np.ma.masked_all(
                self.interpolation_grid["grid_y"].shape,
                dtype=float
            )
            self.no_data_artist.set_visible(True)
        else:
            _, _, values = interpolation
        cmap = get_colormap(parameter_config)

        percent_values = None
        if parameter_config["kind"] != "temperature":
            scale_parts = [
                interpolation_valid["deviation"].to_numpy(dtype=float),
                np.asarray(
                    [value for value in regional_means.values() if pd.notna(value)],
                    dtype=float
                ),
                np.asarray(
                    [germany_mean] if pd.notna(germany_mean) else [],
                    dtype=float
                )
            ]
            percent_values = np.concatenate(scale_parts)

        norm, _, _, _ = get_scale(
            parameter_config,
            cumulative,
            percent_values
        )
        if parameter_config["kind"] == "temperature":
            color_values = values
        else:
            color_values = percent_color_transform(values)
        self.mesh.set_array(np.ma.asarray(color_values).ravel())
        self.mesh.set_cmap(cmap)
        self.mesh.set_norm(norm)

        for station_id, artist in self.label_artists.items():
            value = current_values.get(station_id)
            if value is None or not np.isfinite(value):
                artist.set_visible(False)
                continue

            artist.set_text(format_value(value, parameter_config))
            if parameter_config["kind"] == "sunshine":
                rgba = cmap(norm(percent_color_transform(value)))
                luminance = (
                    0.2126 * rgba[0]
                    + 0.7152 * rgba[1]
                    + 0.0722 * rgba[2]
                )
                artist.set_color("#ffffff" if luminance < 0.16 else "#000000")
            else:
                artist.set_color("#000000")
            artist.set_visible(True)

        date_label = pd.Timestamp(forecast_date).strftime("%d.%m.%Y")
        if parameter_config["kind"] == "temperature":
            if cumulative:
                map_title = (
                    f"GFS: Mittlere Abweichung der {parameter_config['name']}\n"
                    f"bis {date_label} (Durchschnitt über {cumulative_days} Tage)"
                )
                period_label = (
                    f"Laufender Durchschnitt der Tagesabweichungen über "
                    f"{cumulative_days} Prognosetage"
                )
            else:
                map_title = (
                    f"GFS: Abweichung der {parameter_config['name']}\n"
                    f"{date_label}"
                )
                period_label = "Tagesabweichung"
        else:
            if cumulative:
                map_title = (
                    f"GFS: {parameter_config['name']} in % des Klimamittels\n"
                    f"bis {date_label} (Summe über {cumulative_days} Tage)"
                )
                period_label = (
                    f"Summe der Prognosewerte im Verhältnis zur Klimasumme "
                    f"über {cumulative_days} Prognosetage"
                )
            else:
                map_title = (
                    f"GFS: {parameter_config['name']} in % des Klimamittels\n"
                    f"{date_label}"
                )
                period_label = "Tageswert im Verhältnis zum Klimamittel"

        self.title_artist.set_text(map_title)
        self.summary_ax.clear()
        draw_summary(
            self.summary_ax,
            state_df,
            germany_stats,
            self.run_label,
            self.created_at,
            period_label,
            parameter_config
        )
        draw_legend(
            self.legend_ax,
            parameter_config,
            cumulative,
            percent_values
        )
        self.fig.savefig(
            output_file,
            dpi=65,
            facecolor="white",
            edgecolor="none",
            format="png"
        )
        log(
            f"Fertig: {output_file.name} "
            f"({time.perf_counter() - map_started:.1f} s)"
        )
        return True

    def close(self):
        plt.close(self.fig)


# ============================================================
# HAUPTPROGRAMM
# ============================================================


def main():
    total_started = time.perf_counter()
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
        station_rows_by_parameter,
        forecast_dates_by_parameter,
        archive_file,
        latest_timestamp,
        run_label
    ) = find_latest_gfs_archive()

    log("Lade Deutschland-Geometrie ...")
    germany = load_germany()
    log("Bereite Interpolationsraster und Deutschland-Maske einmalig vor ...")
    grid_started = time.perf_counter()
    interpolation_grid = prepare_interpolation_grid(germany)
    log(
        f"Interpolationsraster bereit ({time.perf_counter() - grid_started:.1f} s)."
    )

    state_names = sorted(
        state_normals["bundesland"].astype(str).str.strip().tolist()
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for parameter_config in PARAMETERS.values():
        prefix = parameter_config["prefix"]
        for old_map in OUTPUT_DIR.glob(f"{prefix}_abweichung_*.png"):
            old_map.unlink()

    all_station_rows = [
        rows for rows in station_rows_by_parameter.values() if not rows.empty
    ]
    if not all_station_rows:
        raise ValueError("Der neueste GFS-Lauf enthält keine Stationswerte.")

    station_meta = (
        pd.concat(all_station_rows, ignore_index=True)
        .sort_values("forecast_date")
        .drop_duplicates(subset="station_id", keep="first")
    )
    station_meta = station_meta[
        ["station_id", "name", "bundesland", "latitude", "longitude"]
    ].copy()
    station_meta["station_id"] = station_meta["station_id"].astype(str)
    station_meta = station_meta.reset_index(drop=True)

    created_at = datetime.now()
    map_count = 0
    parameter_map_counts = {}

    log(f"GFS-Archiv: {archive_file}")
    log(f"Modelllauf: {run_label}")
    log(f"Archivzeitpunkt: {format_timestamp(latest_timestamp)}")
    log(f"Kartenausgabe: {OUTPUT_DIR}")
    renderer = MapRenderer(
        germany,
        state_names,
        station_meta,
        interpolation_grid,
        run_label,
        created_at
    )

    try:
        reference_dates = forecast_dates_by_parameter["TTT"]

        for parameter, parameter_config in PARAMETERS.items():
            station_rows = station_rows_by_parameter[parameter]
            available_dates = forecast_dates_by_parameter[parameter]
            forecast_dates = reference_dates
            if station_rows.empty:
                log(
                    f"Hinweis: {parameter} hat keine Stationswerte; "
                    "es werden für alle TTT-Prognosetage regionale Werte gesucht."
                )
            if available_dates != reference_dates:
                missing_dates = sorted(set(reference_dates) - set(available_dates))
                extra_dates = sorted(set(available_dates) - set(reference_dates))
                log(
                    f"Hinweis {parameter}: Abweichende Datumsabdeckung im Archiv. "
                    f"Fehlend: {missing_dates}; zusätzlich: {extra_dates}. "
                    "Es werden trotzdem alle TTT-Prognosetage als Karten ausgegeben."
                )

            log("")
            log("=" * 70)
            log(f"PARAMETER: {parameter} – {parameter_config['name']}")
            log("=" * 70)

            for forecast_date in forecast_dates:
                normal_column = get_normal_column(parameter, forecast_date)
                if normal_column not in station_normals.columns:
                    raise ValueError(
                        f"Klimaspalte {normal_column} fehlt in mittelwerte.csv."
                    )
                if normal_column not in state_normals.columns:
                    raise ValueError(
                        f"Klimaspalte {normal_column} fehlt in den Bundeslandzeilen."
                    )
                if normal_column not in germany_normal.index:
                    raise ValueError(
                        f"Klimaspalte {normal_column} fehlt in der Deutschlandzeile."
                    )

            parameter_station_ids = sorted(
                station_rows["station_id"].dropna().astype(str).unique().tolist()
            )
            parameter_station_meta = (
                station_meta.set_index("station_id")
                .reindex(parameter_station_ids)
                .reset_index()
            )

            if parameter_config["kind"] == "temperature":
                cumulative_sum = pd.Series(
                    0.0, index=parameter_station_ids, dtype=float
                )
                cumulative_count = pd.Series(
                    0, index=parameter_station_ids, dtype="int64"
                )
            else:
                cumulative_forecast = pd.Series(
                    0.0, index=parameter_station_ids, dtype=float
                )
                cumulative_normal = pd.Series(
                    0.0, index=parameter_station_ids, dtype=float
                )
                cumulative_count = pd.Series(
                    0, index=parameter_station_ids, dtype="int64"
                )

            regional_temperature_sum = {state: 0.0 for state in state_names}
            regional_temperature_count = {state: 0 for state in state_names}
            germany_temperature_sum = 0.0
            germany_temperature_count = 0

            regional_forecast_sum = {state: 0.0 for state in state_names}
            regional_normal_sum = {state: 0.0 for state in state_names}
            regional_period_count = {state: 0 for state in state_names}
            germany_forecast_sum = 0.0
            germany_normal_sum = 0.0
            germany_period_count = 0

            parameter_map_counts[parameter] = 0

            for day_number, forecast_date in enumerate(forecast_dates, start=1):
                date_string = forecast_date.isoformat()
                log("")
                log(
                    f"{parameter} – PROGNOSETAG {day_number}/{len(forecast_dates)}: "
                    f"{date_string}"
                )
                day_started = time.perf_counter()

                daily_data = calculate_station_deviations(
                    station_rows,
                    station_normals,
                    parameter,
                    parameter_config,
                    forecast_date
                )
                daily_gdf = create_geodata(daily_data)

                regional_daily, germany_daily = calculate_regional_values(
                    latest_run,
                    state_normals,
                    germany_normal,
                    state_names,
                    parameter,
                    parameter_config,
                    forecast_date,
                    daily_data
                )

                if parameter_config["kind"] == "temperature":
                    daily_values = (
                        daily_data.set_index("station_id")["deviation"]
                        .reindex(parameter_station_ids)
                    )
                    valid_daily = daily_values.notna()
                    cumulative_sum.loc[valid_daily] += daily_values.loc[valid_daily]
                    cumulative_count.loc[valid_daily] += 1

                    for state in state_names:
                        metric = regional_daily[state]["metric"]
                        if pd.notna(metric):
                            regional_temperature_sum[state] += float(metric)
                            regional_temperature_count[state] += 1

                    if pd.notna(germany_daily["metric"]):
                        germany_temperature_sum += float(germany_daily["metric"])
                        germany_temperature_count += 1
                else:
                    daily_indexed = daily_data.set_index("station_id")
                    daily_forecast = daily_indexed["value"].reindex(parameter_station_ids)
                    daily_normal = daily_indexed["normal_value"].reindex(parameter_station_ids)
                    valid_daily = (
                        daily_forecast.notna()
                        & daily_normal.notna()
                        & (daily_forecast >= 0)
                        & (daily_normal >= 0)
                    )
                    cumulative_forecast.loc[valid_daily] += daily_forecast.loc[valid_daily]
                    cumulative_normal.loc[valid_daily] += daily_normal.loc[valid_daily]
                    cumulative_count.loc[valid_daily] += 1

                    for state in state_names:
                        regional = regional_daily[state]
                        forecast_value = regional["forecast"]
                        normal_value = regional["normal"]
                        if (
                            pd.notna(forecast_value)
                            and pd.notna(normal_value)
                            and forecast_value >= 0
                            and normal_value >= 0
                        ):
                            regional_forecast_sum[state] += float(forecast_value)
                            regional_normal_sum[state] += float(normal_value)
                            regional_period_count[state] += 1

                    if (
                        pd.notna(germany_daily["forecast"])
                        and pd.notna(germany_daily["normal"])
                        and germany_daily["forecast"] >= 0
                        and germany_daily["normal"] >= 0
                    ):
                        germany_forecast_sum += float(germany_daily["forecast"])
                        germany_normal_sum += float(germany_daily["normal"])
                        germany_period_count += 1

                daily_region_means = {
                    state: regional_daily[state]["metric"]
                    for state in state_names
                }
                daily_germany_mean = germany_daily["metric"]

                daily_map = OUTPUT_DIR / (
                    f"{parameter_config['prefix']}_abweichung_tag{day_number:02d}.png"
                )
                daily_saved = renderer.save(
                    daily_gdf,
                    daily_region_means,
                    daily_germany_mean,
                    forecast_date,
                    daily_map,
                    parameter_config
                )
                if daily_saved:
                    map_count += 1
                    parameter_map_counts[parameter] += 1

                cumulative_data = parameter_station_meta.copy()
                if parameter_config["kind"] == "temperature":
                    cumulative_data["deviation"] = np.where(
                        cumulative_count.to_numpy() > 0,
                        cumulative_sum.to_numpy()
                        / np.maximum(cumulative_count.to_numpy(), 1),
                        np.nan
                    )
                    cumulative_region_means = {
                        state: (
                            regional_temperature_sum[state]
                            / regional_temperature_count[state]
                            if regional_temperature_count[state] > 0
                            else np.nan
                        )
                        for state in state_names
                    }
                    cumulative_germany_mean = (
                        germany_temperature_sum / germany_temperature_count
                        if germany_temperature_count > 0 else np.nan
                    )
                else:
                    # Stationswerte werden nur dann auf der kumulierten Karte
                    # gezeigt, wenn für jeden Tag Prognose und Klimamittel vorliegen.
                    complete_period = cumulative_count.to_numpy() == day_number
                    period_forecast = cumulative_forecast.to_numpy()
                    period_normal = cumulative_normal.to_numpy()
                    valid_period = complete_period & (period_normal > 0)

                    cumulative_data["deviation"] = np.where(
                        valid_period,
                        period_forecast / np.maximum(period_normal, 1e-12) * 100.0,
                        np.nan
                    )

                    # Die Bundesland-/Deutschlandkarten werden unabhängig von
                    # der Stationsvollständigkeit aus den regionalen Tageswerten
                    # aufgebaut. Das verhindert, dass eine fehlende Station an
                    # nur einem Tag sämtliche kumulierten Karten unterbindet.
                    cumulative_region_means = {
                        state: (
                            regional_forecast_sum[state]
                            / regional_normal_sum[state] * 100.0
                            if (
                                regional_period_count[state] == day_number
                                and regional_normal_sum[state] > 0
                            )
                            else np.nan
                        )
                        for state in state_names
                    }
                    cumulative_germany_mean = (
                        germany_forecast_sum / germany_normal_sum * 100.0
                        if (
                            germany_period_count == day_number
                            and germany_normal_sum > 0
                        )
                        else np.nan
                    )

                cumulative_gdf = create_geodata(cumulative_data)
                cumulative_map = OUTPUT_DIR / (
                    f"{parameter_config['prefix']}_abweichung_bis_tag{day_number:02d}.png"
                )
                cumulative_saved = renderer.save(
                    cumulative_gdf,
                    cumulative_region_means,
                    cumulative_germany_mean,
                    forecast_date,
                    cumulative_map,
                    parameter_config,
                    cumulative_days=day_number
                )
                if cumulative_saved:
                    map_count += 1
                    parameter_map_counts[parameter] += 1

                log(
                    f"{parameter} – Prognosetag {day_number}/{len(forecast_dates)} "
                    f"abgeschlossen ({time.perf_counter() - day_started:.1f} s)."
                )

        for parameter, parameter_config in PARAMETERS.items():
            prefix = parameter_config["prefix"]
            daily_count = len(list(OUTPUT_DIR.glob(f"{prefix}_abweichung_tag*.png")))
            cumulative_count_files = len(
                list(OUTPUT_DIR.glob(f"{prefix}_abweichung_bis_tag*.png"))
            )
            expected_count = len(reference_dates)
            if daily_count != expected_count or cumulative_count_files != expected_count:
                raise RuntimeError(
                    f"{parameter}: Erwartet wurden jeweils {expected_count} "
                    f"Tages- und kumulierte Karten; vorhanden sind "
                    f"{daily_count} Tageskarten und {cumulative_count_files} kumulierte Karten."
                )

    finally:
        renderer.close()

    log("")
    log("=" * 70)
    log("GFS-ABWEICHUNGSKARTEN ERFOLGREICH ERSTELLT")
    log(f"Modelllauf: {run_label}")
    for parameter, count in parameter_map_counts.items():
        log(f"{parameter}: {count} Karten")
    log(f"Karten insgesamt: {map_count}")
    log(f"Ausgabe: {OUTPUT_DIR}")
    log(f"Gesamtlaufzeit: {time.perf_counter() - total_started:.1f} s")
    log("=" * 70)


if __name__ == "__main__":
    main()
