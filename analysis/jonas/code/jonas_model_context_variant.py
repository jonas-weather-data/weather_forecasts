#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""JONAS-Kontextvariante: DWD ICON-DMO + MOSMIX-L.

Dieses Skript ist eine getrennte Shadow-Variante. Es veraendert weder
jonas_model.py noch produktive Modellimporte oder Workflows.

Ablauf:
1. Liest das bereits archivierte ICON-DMO/MOSMIX-L-Kombinationsarchiv.
2. Prueft Stations-/Zeitabdeckung, Parameterabdeckung, Wertebereiche und
   Datenqualitaet nach Quelle und Vorhersagehorizont.
3. Berechnet stations- und lokal-tagbezogene Wetterkontextmerkmale.
4. Leitet aus ICON-DMO zusaetzliche Tageswerte fuer TTT, FX1 und RR1c ab;
   TX/TN/TGK werden nur aus dem Stundenraster bis +78h gebildet. DMO wird
   nur bei identischem ICON-Modelllauf als Stationsalternative eingesetzt.
5. Fuegt die ICON-/MOSMIX-Kontextmerkmale den Stationsprognosen bei.
6. Schreibt alle Ergebnisse ausschliesslich nach
   analysis/jonas/output/context_variant/.

Wichtig:
- ICON-DMO und das bestehende ICON gehoeren zur selben Modellfamilie. Bei
  identischem Modelllauf wird die bisherige ICON-Gewichtung 50:50 zwischen
  beiden Stationsdarstellungen aufgeteilt; die ICON-Familie bekommt dadurch
  keine zusaetzliche Ensemble-Stimme. DMO besitzt noch keine eigene
  Fehlerhistorie und erhaelt keine separate Bias-Korrektur.
- MOSMIX-Kontextfelder werden als Merkmale mitgefuehrt, aber nicht mit
  willkuerlichen Temperaturkorrekturen versehen. Eine solche Korrektur
  waere erst nach einem zeitlich sauberen Backtest vertretbar.
- Es gibt keinerlei Netzwerkzugriffe und keinerlei Open-Meteo-Aufrufe.

Aufruf aus dem Repository:
    py analysis/jonas/code/jonas_model_context_variant.py

Netzwerkfreier Selbsttest:
    py analysis/jonas/code/jonas_model_context_variant.py --self-test

Benötigt dieselben Python-Pakete wie jonas_model.py (pandas/numpy sowie
 dessen bereits verwendete Plot-/Geo-Abhaengigkeiten beim Modulimport).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import math
import re
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(
    (parent for parent in (SCRIPT_DIR, *SCRIPT_DIR.parents)
     if (parent / "data" / "reference" / "germany" / "stations.csv").is_file()),
    SCRIPT_DIR,
)
JONAS_DIR = REPO_ROOT / "analysis" / "jonas"
CONTEXT_ARCHIVE_DIR = JONAS_DIR / "output" / "model_context_archive"
TERRAIN_FILE = REPO_ROOT / "data" / "reference" / "germany" / "station_terrain.csv"
OUTPUT_DIR = JONAS_DIR / "output" / "context_variant"
LOCAL_TZ = ZoneInfo("Europe/Berlin")

# Normalisierte Felder aus jonas_dwd_model_context_import.py.
# Die Wertebereiche sind absichtlich breit und dienen nur zum Abfangen
# offensichtlicher Einheiten-/Parsingfehler, nicht zur meteorologischen
# Bewertung extremer Wetterlagen.
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "temperature_2m_c": (-60.0, 60.0),
    "dew_point_2m_c": (-80.0, 50.0),
    "temperature_5cm_c": (-60.0, 60.0),
    "temperature_max_2m_last_12h_c": (-60.0, 60.0),
    "temperature_min_2m_last_12h_c": (-60.0, 60.0),
    "temperature_mean_2m_last_24h_c": (-60.0, 60.0),
    "temperature_min_5cm_last_12h_c": (-60.0, 60.0),
    "wind_direction_10m_deg": (0.0, 360.0),
    "wind_speed_10m_ms": (0.0, 80.0),
    "wind_gust_max_last_1h_ms": (0.0, 100.0),
    "wind_gust_max_last_3h_ms": (0.0, 100.0),
    "wind_gust_max_last_12h_ms": (0.0, 100.0),
    "cloud_cover_total_pct": (0.0, 100.0),
    "cloud_cover_effective_pct": (0.0, 100.0),
    "cloud_cover_below_500ft_pct": (0.0, 100.0),
    "cloud_cover_low_pct": (0.0, 100.0),
    "cloud_cover_mid_pct": (0.0, 100.0),
    "cloud_cover_high_pct": (0.0, 100.0),
    "cloud_cover_below_7km_pct": (0.0, 100.0),
    "pressure_msl_hpa": (850.0, 1100.0),
    "global_radiation_last_1h_kj_m2": (0.0, 5000.0),
    "shortwave_radiation_net_last_3h_kj_m2": (0.0, 20000.0),
    "longwave_radiation_net_last_3h_kj_m2": (-20000.0, 20000.0),
    "precipitation_last_1h_mm": (0.0, 300.0),
    "precipitation_last_3h_mm": (0.0, 500.0),
    "precipitation_last_6h_mm": (0.0, 700.0),
    "precipitation_last_12h_mm": (0.0, 1000.0),
    "precipitation_last_24h_mm": (0.0, 1500.0),
    "liquid_precipitation_last_1h_mm": (0.0, 300.0),
    "snow_water_equivalent_last_1h_mm": (0.0, 300.0),
    "snow_water_equivalent_last_3h_mm": (0.0, 500.0),
    "visibility_m": (0.0, 100000.0),
    "probability_visibility_below_1000m_pct": (0.0, 100.0),
    "sunshine_duration_last_1h_s": (0.0, 3600.0),
    "sunshine_duration_last_3h_s": (0.0, 10800.0),
    "relative_sunshine_duration_last_24h_pct": (0.0, 100.0),
    "probability_wind_gust_ge_25kn_last_12h_pct": (0.0, 100.0),
    "probability_wind_gust_ge_40kn_last_12h_pct": (0.0, 100.0),
    "probability_wind_gust_ge_55kn_last_12h_pct": (0.0, 100.0),
    "probability_wind_gust_ge_25kn_last_6h_pct": (0.0, 100.0),
    "probability_wind_gust_ge_40kn_last_6h_pct": (0.0, 100.0),
    "probability_wind_gust_ge_55kn_last_6h_pct": (0.0, 100.0),
    "probability_fog_last_1h_pct": (0.0, 100.0),
    "probability_fog_last_6h_pct": (0.0, 100.0),
    "probability_fog_last_12h_pct": (0.0, 100.0),
    "relative_humidity_2m_pct": (0.0, 100.0),
    "dew_point_depression_2m_c": (-20.0, 40.0),
    "wind_u_10m_ms": (-80.0, 80.0),
    "wind_v_10m_ms": (-80.0, 80.0),
    "absolute_temperature_error_estimate_2m_k": (0.0, 20.0),
}

AGGREGATIONS: dict[str, tuple[str, ...]] = {
    "temperature_2m_c": ("mean", "min", "max"),
    "dew_point_2m_c": ("mean", "min", "max"),
    "temperature_5cm_c": ("mean", "min", "max"),
    "temperature_max_2m_last_12h_c": ("mean", "min", "max"),
    "temperature_min_2m_last_12h_c": ("mean", "min", "max"),
    "temperature_mean_2m_last_24h_c": ("mean", "min", "max"),
    "temperature_min_5cm_last_12h_c": ("mean", "min", "max"),
    "wind_direction_10m_deg": ("first", "last"),
    "wind_speed_10m_ms": ("mean", "max"),
    "wind_u_10m_ms": ("mean",),
    "wind_v_10m_ms": ("mean",),
    "relative_humidity_2m_pct": ("mean", "min", "max"),
    "dew_point_depression_2m_c": ("mean", "min", "max"),
    "wind_gust_max_last_1h_ms": ("mean", "max"),
    "wind_gust_max_last_3h_ms": ("mean", "max"),
    "wind_gust_max_last_12h_ms": ("mean", "max"),
    "cloud_cover_total_pct": ("mean", "min", "max"),
    "cloud_cover_effective_pct": ("mean", "min", "max"),
    "cloud_cover_below_500ft_pct": ("mean", "min", "max"),
    "cloud_cover_low_pct": ("mean", "min", "max"),
    "cloud_cover_mid_pct": ("mean", "min", "max"),
    "cloud_cover_high_pct": ("mean", "min", "max"),
    "cloud_cover_below_7km_pct": ("mean", "min", "max"),
    "pressure_msl_hpa": ("mean", "min", "max", "first", "last"),
    "global_radiation_last_1h_kj_m2": ("mean", "max"),
    "shortwave_radiation_net_last_3h_kj_m2": ("mean", "max"),
    "longwave_radiation_net_last_3h_kj_m2": ("mean", "min", "max"),
    "precipitation_last_1h_mm": ("mean", "max"),
    "precipitation_last_3h_mm": ("mean", "max"),
    "precipitation_last_6h_mm": ("mean", "max"),
    "precipitation_last_12h_mm": ("mean", "max"),
    "precipitation_last_24h_mm": ("mean", "max"),
    "liquid_precipitation_last_1h_mm": ("mean", "max"),
    "snow_water_equivalent_last_1h_mm": ("mean", "max"),
    "snow_water_equivalent_last_3h_mm": ("mean", "max"),
    "visibility_m": ("mean", "min"),
    "probability_visibility_below_1000m_pct": ("mean", "max"),
    "sunshine_duration_last_1h_s": ("mean", "max"),
    "sunshine_duration_last_3h_s": ("mean", "max"),
    "relative_sunshine_duration_last_24h_pct": ("mean", "max"),
    "weather_significant_code": ("first", "last"),
    "weather_last_6h_code": ("first", "last"),
    "probability_wind_gust_ge_25kn_last_12h_pct": ("mean", "max"),
    "probability_wind_gust_ge_40kn_last_12h_pct": ("mean", "max"),
    "probability_wind_gust_ge_55kn_last_12h_pct": ("mean", "max"),
    "probability_wind_gust_ge_25kn_last_6h_pct": ("mean", "max"),
    "probability_wind_gust_ge_40kn_last_6h_pct": ("mean", "max"),
    "probability_wind_gust_ge_55kn_last_6h_pct": ("mean", "max"),
    "probability_fog_last_1h_pct": ("mean", "max"),
    "probability_fog_last_6h_pct": ("mean", "max"),
    "probability_fog_last_12h_pct": ("mean", "max"),
    "probability_precipitation_gt_0mm_last_12h_pct": ("mean", "max"),
    "probability_precipitation_gt_0_2mm_last_12h_pct": ("mean", "max"),
    "probability_precipitation_gt_1mm_last_12h_pct": ("mean", "max"),
    "probability_precipitation_gt_5mm_last_12h_pct": ("mean", "max"),
    "probability_precipitation_gt_0mm_last_6h_pct": ("mean", "max"),
    "probability_precipitation_gt_0_2mm_last_6h_pct": ("mean", "max"),
    "probability_precipitation_gt_5mm_last_6h_pct": ("mean", "max"),
    "probability_precipitation_gt_0mm_last_24h_pct": ("mean", "max"),
    "probability_precipitation_gt_0_2mm_last_24h_pct": ("mean", "max"),
    "probability_precipitation_gt_5mm_last_24h_pct": ("mean", "max"),
    "probability_precipitation_last_1h_pct": ("mean", "max"),
    "probability_precipitation_last_6h_pct": ("mean", "max"),
    "probability_precipitation_last_12h_pct": ("mean", "max"),
    "probability_precipitation_last_24h_pct": ("mean", "max"),
    "probability_liquid_precipitation_last_1h_pct": ("mean", "max"),
    "probability_solid_precipitation_last_1h_pct": ("mean", "max"),
    "probability_freezing_rain_last_1h_pct": ("mean", "max"),
    "probability_thunder_last_1h_pct": ("mean", "max"),
    "absolute_temperature_error_estimate_2m_k": ("mean", "max"),
}

PREFIXES = ("icon", "mosmix", "preferred")
LEAD_BINS = ((0, 48, "0-48h"), (48, 120, "48-120h"), (120, 168, "120-168h"), (168, 241, "168-240h"))
SECTORS_16 = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
              "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")


def log(message: str) -> None:
    print(message, flush=True)


def normalize_station_id(value: object) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        text = text.split(".", 1)[0].zfill(5)
    return text


def number_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def find_latest_context_archive() -> Path:
    if not CONTEXT_ARCHIVE_DIR.is_dir():
        raise FileNotFoundError(f"DWD-Kontextarchiv fehlt: {CONTEXT_ARCHIVE_DIR}")
    files = list(CONTEXT_ARCHIVE_DIR.glob("jonas_model_context_icon_*.csv.gz"))
    if not files:
        raise FileNotFoundError(
            f"Kein jonas_model_context_icon_*.csv.gz in {CONTEXT_ARCHIVE_DIR} gefunden."
        )
    # Dateiname enthält die DWD-Laufzeiten; mtime dient nur als Tie-Breaker.
    return max(files, key=lambda p: (p.stat().st_mtime_ns, p.name))


def read_context_archive(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        columns = next(reader, [])
    if not columns:
        raise RuntimeError(f"Kontextarchiv ist leer: {path}")

    metadata = {
        "station_id", "mosmix_code", "name", "bundesland", "latitude", "longitude",
        "stationshoehe", "valid_time_utc", "icon_issue_time_utc", "mosmix_issue_time_utc",
        "icon_lead_hours", "mosmix_lead_hours", "is_beyond_icon_horizon",
    }
    usecols = [
        col for col in columns
        if col in metadata
        or col.startswith("icon_")
        or col.startswith("mosmix_")
        or col.startswith("preferred_")
    ]
    df = pd.read_csv(
        path,
        compression="gzip",
        usecols=usecols,
        dtype={"station_id": "string"},
        low_memory=False,
        encoding="utf-8-sig",
    )
    df.columns = df.columns.astype(str).str.strip()
    required = {"station_id", "valid_time_utc", "icon_issue_time_utc", "mosmix_issue_time_utc"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Im Kontextarchiv fehlen Pflichtspalten: {sorted(missing)}")

    df["station_id"] = df["station_id"].map(normalize_station_id)
    df["valid_time_utc"] = pd.to_datetime(df["valid_time_utc"], utc=True, errors="coerce")
    df["icon_issue_time_utc"] = pd.to_datetime(df["icon_issue_time_utc"], utc=True, errors="coerce")
    df["mosmix_issue_time_utc"] = pd.to_datetime(df["mosmix_issue_time_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["valid_time_utc"]).copy()
    if df.empty:
        raise RuntimeError("Das Kontextarchiv enthält keine gültigen UTC-Zeitpunkte.")

    duplicate_count = int(df.duplicated(["station_id", "valid_time_utc"]).sum())
    if duplicate_count:
        raise RuntimeError(
            f"Kontextarchiv enthält {duplicate_count:,} doppelte Stations-/Zeitpunktzeilen. "
            "Bitte den Importer erneut ausführen, bevor die Daten verwendet werden."
        )
    return df


def get_value_range(field: str) -> tuple[float, float] | None:
    if field in PLAUSIBLE_RANGES:
        return PLAUSIBLE_RANGES[field]
    if field.endswith("_pct"):
        return 0.0, 100.0
    return None


def _lead_for_source(df: pd.DataFrame, source: str, column: str) -> pd.Series:
    if source == "ICON_DMO":
        return number_series(df, "icon_lead_hours")
    if source == "MOSMIX_L":
        return number_series(df, "mosmix_lead_hours")

    source_column = column + "_source"
    if source_column in df.columns:
        source_values = df[source_column].astype(str)
    else:
        # Diese drei bevorzugten Felder werden im Importer aus bereits
        # normalisierten Werten abgeleitet und haben deshalb kein _source-Feld.
        if "relative_humidity" in column:
            icon_available = number_series(df, "icon_relative_humidity_2m_pct").notna()
        elif "dew_point_depression" in column:
            icon_available = number_series(df, "icon_dew_point_depression_2m_c").notna()
        elif "wind_u" in column:
            icon_available = number_series(df, "icon_wind_u_10m_ms").notna()
        elif "wind_v" in column:
            icon_available = number_series(df, "icon_wind_v_10m_ms").notna()
        else:
            icon_available = number_series(df, "icon_temperature_2m_c").notna()
        source_values = pd.Series(np.where(icon_available, "ICON_DMO", "MOSMIX_L"), index=df.index)

    icon_lead = number_series(df, "icon_lead_hours")
    mosmix_lead = number_series(df, "mosmix_lead_hours")
    return pd.Series(
        np.where(source_values.eq("ICON_DMO"), icon_lead, mosmix_lead),
        index=df.index,
        dtype="float64",
    )


def make_quality_report(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Prueft alle Quellenfelder; Lead-Gruppen werden effizient pro Feld gebildet."""
    report_rows: list[dict[str, Any]] = []
    row_count = len(df)
    station_count = int(df["station_id"].nunique())
    time_count = int(df["valid_time_utc"].nunique())
    metadata_columns = {
        "icon_issue_time_utc", "mosmix_issue_time_utc",
        "icon_lead_hours", "mosmix_lead_hours",
    }

    targets: list[tuple[str, str, str]] = []
    for col in df.columns:
        if col in metadata_columns or col.endswith("_source"):
            continue
        if col.startswith("icon_raw_"):
            targets.append(("ICON_DMO", col, "raw"))
        elif col.startswith("mosmix_raw_"):
            targets.append(("MOSMIX_L", col, "raw"))
        elif col.startswith("icon_"):
            targets.append(("ICON_DMO", col, "normalized"))
        elif col.startswith("mosmix_"):
            targets.append(("MOSMIX_L", col, "normalized"))
        elif col.startswith("preferred_"):
            targets.append(("PREFERRED", col, "normalized"))

    # Die Lead-Zeitreihen werden nur einmal vorbereitet. Bei PREFERRED wird
    # die im Importer gespeicherte feldspezifische Quellenwahl berücksichtigt.
    icon_lead = number_series(df, "icon_lead_hours")
    mosmix_lead = number_series(df, "mosmix_lead_hours")
    lead_cache: dict[tuple[str, str], pd.Series] = {}

    def lead_for(source: str, column: str) -> pd.Series:
        key = (source, column)
        if key in lead_cache:
            return lead_cache[key]
        if source == "ICON_DMO":
            value = icon_lead
        elif source == "MOSMIX_L":
            value = mosmix_lead
        else:
            source_column = column + "_source"
            if source_column in df.columns:
                selected_icon = df[source_column].astype(str).eq("ICON_DMO")
            elif "relative_humidity" in column:
                selected_icon = number_series(df, "icon_relative_humidity_2m_pct").notna()
            elif "dew_point_depression" in column:
                selected_icon = number_series(df, "icon_dew_point_depression_2m_c").notna()
            elif "wind_u" in column:
                selected_icon = number_series(df, "icon_wind_u_10m_ms").notna()
            elif "wind_v" in column:
                selected_icon = number_series(df, "icon_wind_v_10m_ms").notna()
            else:
                field = column.removeprefix("preferred_")
                icon_column = "icon_" + field
                selected_icon = number_series(df, icon_column).notna() if icon_column in df else pd.Series(False, index=df.index)
            value = pd.Series(np.where(selected_icon, icon_lead, mosmix_lead), index=df.index, dtype="float64")
        lead_cache[key] = value
        return value

    horizon_masks: dict[str, tuple[float, float]] = {
        "0-48h": (0.0, 48.0),
        "48-120h": (48.0, 120.0),
        "120-168h": (120.0, 168.0),
        "168-240h": (168.0, 241.0),
    }

    for number, (source, column, kind) in enumerate(targets, start=1):
        values = number_series(df, column)
        field = (
            column.removeprefix("preferred_")
            if column.startswith("preferred_")
            else column.split("_", 1)[1]
        )
        limits = get_value_range(field) if kind == "normalized" else None
        lead_hours = lead_for(source, column)
        masks = [("gesamt", pd.Series(True, index=df.index))]
        masks.extend(
            (label, lead_hours.ge(lower) & lead_hours.lt(upper))
            for label, (lower, upper) in horizon_masks.items()
        )

        for lead_label, mask in masks:
            subset = values[mask].dropna()
            if subset.empty and lead_label != "gesamt":
                continue
            outliers = int((~subset.between(*limits)).sum()) if limits and not subset.empty else 0
            report_rows.append({
                "source": source,
                "field": column,
                "kind": kind,
                "lead_bucket": lead_label,
                "rows_total": int(mask.sum()),
                "values_valid": int(subset.size),
                "coverage_pct": round(100.0 * subset.size / max(int(mask.sum()), 1), 2),
                "minimum": float(subset.min()) if not subset.empty else np.nan,
                "p01": float(subset.quantile(0.01)) if not subset.empty else np.nan,
                "median": float(subset.median()) if not subset.empty else np.nan,
                "p99": float(subset.quantile(0.99)) if not subset.empty else np.nan,
                "maximum": float(subset.max()) if not subset.empty else np.nan,
                "out_of_range": outliers,
                "out_of_range_pct_valid": round(100.0 * outliers / max(subset.size, 1), 3),
                "range_min": limits[0] if limits else np.nan,
                "range_max": limits[1] if limits else np.nan,
            })
        if number % 30 == 0:
            log(f"Qualitaetspruefung: {number}/{len(targets)} Felder.")

    quality = pd.DataFrame(report_rows)
    if not quality.empty:
        quality = quality.sort_values(["source", "kind", "field", "lead_bucket"]).reset_index(drop=True)

    icon_stations = int(df.loc[number_series(df, "icon_temperature_2m_c").notna(), "station_id"].nunique()) if "icon_temperature_2m_c" in df else 0
    mosmix_stations = int(df.loc[number_series(df, "mosmix_temperature_2m_c").notna(), "station_id"].nunique()) if "mosmix_temperature_2m_c" in df else station_count
    preferred_temperature_coverage = float(number_series(df, "preferred_temperature_2m_c").notna().mean() * 100.0) if "preferred_temperature_2m_c" in df else 0.0
    all_rows_with_icon_lead = int(icon_lead.notna().sum())
    all_rows_with_mosmix_lead = int(mosmix_lead.notna().sum())
    overall = quality[quality["lead_bucket"] == "gesamt"] if not quality.empty else quality
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": row_count,
        "stations": station_count,
        "unique_valid_times": time_count,
        "first_valid_time_utc": df["valid_time_utc"].min().isoformat(),
        "last_valid_time_utc": df["valid_time_utc"].max().isoformat(),
        "icon_issue_times_utc": sorted(df["icon_issue_time_utc"].dropna().astype(str).unique().tolist()),
        "mosmix_issue_times_utc": sorted(df["mosmix_issue_time_utc"].dropna().astype(str).unique().tolist()),
        "icon_temperature_station_coverage": icon_stations,
        "mosmix_temperature_station_coverage": mosmix_stations,
        "preferred_temperature_row_coverage_pct": round(preferred_temperature_coverage, 2),
        "rows_with_icon_lead": all_rows_with_icon_lead,
        "rows_with_mosmix_lead": all_rows_with_mosmix_lead,
        "duplicate_station_time_rows": int(df.duplicated(["station_id", "valid_time_utc"]).sum()),
        "normalized_field_count": int((overall["kind"] == "normalized").sum()) if not overall.empty else 0,
        "raw_field_count": int((overall["kind"] == "raw").sum()) if not overall.empty else 0,
        "fields_with_out_of_range_values": int(((overall["kind"] == "normalized") & (overall["out_of_range"] > 0)).sum()) if not overall.empty else 0,
    }
    return quality, summary

def filter_implausible_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    result = df.copy()
    rejected: dict[str, int] = {}
    for prefix in PREFIXES:
        for field, (lower, upper) in PLAUSIBLE_RANGES.items():
            column = f"{prefix}_{field}"
            if column not in result.columns:
                continue
            values = number_series(result, column)
            invalid = values.notna() & ~values.between(lower, upper)
            count = int(invalid.sum())
            if count:
                result.loc[invalid, column] = np.nan
                rejected[column] = count
    return result, rejected


def local_forecast_dates(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    local = result["valid_time_utc"].dt.tz_convert(LOCAL_TZ)
    result["forecast_date"] = local.dt.strftime("%Y-%m-%d")
    result["local_hour"] = local.dt.hour
    return result


def _median_field_step_hours(group: pd.DataFrame, column: str) -> float:
    if column not in group.columns:
        return np.nan
    valid = number_series(group, column).notna()
    stamps = group.loc[valid, "valid_time_utc"].drop_duplicates().sort_values()
    if len(stamps) < 2:
        return np.nan
    deltas = stamps.diff().dropna().dt.total_seconds().div(3600.0)
    deltas = deltas[deltas.gt(0)]
    return float(deltas.median()) if not deltas.empty else np.nan


def _agg_value(group: pd.DataFrame, column: str, operation: str) -> float:
    if column not in group.columns:
        return np.nan
    series = number_series(group, column).dropna()
    if series.empty:
        return np.nan
    if operation == "mean":
        return float(series.mean())
    if operation == "min":
        return float(series.min())
    if operation == "max":
        return float(series.max())
    if operation == "sum":
        return float(series.sum())
    if operation == "first":
        return float(series.iloc[0])
    if operation == "last":
        return float(series.iloc[-1])
    raise ValueError(f"Unbekannte Aggregation: {operation}")


def compass_sector(direction_deg: float) -> str:
    index = int(((direction_deg % 360.0) + 11.25) // 22.5) % 16
    return SECTORS_16[index]


def load_terrain_lookup(path: Path) -> dict[str, dict[str, float]]:
    if not path.is_file():
        log(f"HINWEIS: Stations-Geländedatei nicht gefunden: {path}; Gelände-Felder bleiben leer.")
        return {}
    terrain = pd.read_csv(path, dtype={"station_id": "string"}, encoding="utf-8-sig", low_memory=False)
    terrain.columns = terrain.columns.astype(str).str.strip().str.lower()
    if "station_id" not in terrain.columns:
        log("WARNUNG: station_terrain.csv hat keine station_id-Spalte; Gelände-Felder bleiben leer.")
        return {}
    output: dict[str, dict[str, float]] = {}
    for _, row in terrain.iterrows():
        station_id = normalize_station_id(row.get("station_id"))
        if station_id:
            output[station_id] = {
                str(column): float(value)
                for column, value in row.items()
                if column != "station_id" and pd.notna(value)
                and isinstance(value, (int, float, np.integer, np.floating))
            }
    return output


def _daily_day_hours(day_text: str) -> float:
    day = date.fromisoformat(day_text)
    start = datetime.combine(day, time.min, tzinfo=LOCAL_TZ)
    end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=LOCAL_TZ)
    return (end.astimezone(timezone.utc) - start.astimezone(timezone.utc)).total_seconds() / 3600.0


def aggregate_daily_context(df: pd.DataFrame, terrain_lookup: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Aggregiert die 112k Stunden-/3h-Zeilen vektorisiert nach Station und lokalem Tag."""
    work = local_forecast_dates(df)
    keys = ["station_id", "forecast_date"]
    work = work.sort_values(keys + ["valid_time_utc"], kind="stable").reset_index(drop=True)

    # Alle numerischen Kontextfelder einmal konvertieren statt dies pro
    # Station/Tag/Spalte wiederholt in Python-Schleifen zu tun.
    numeric_columns = sorted({f"{prefix}_{field}" for prefix in PREFIXES for field in AGGREGATIONS if f"{prefix}_{field}" in work.columns})
    for column in numeric_columns:
        work[column] = pd.to_numeric(work[column], errors="coerce")

    grouped = work.groupby(keys, sort=True, observed=True)
    time_delta = grouped["valid_time_utc"].diff().dt.total_seconds().div(3600.0)
    work["_time_step_hours"] = time_delta.where(time_delta.gt(0))
    time_stats = work.groupby(keys, sort=True, observed=True).agg(
        context_timepoints=("valid_time_utc", "nunique"),
        context_median_step_hours=("_time_step_hours", "median"),
        icon_issue_time_utc=("icon_issue_time_utc", "first"),
        mosmix_issue_time_utc=("mosmix_issue_time_utc", "first"),
    )
    time_stats["context_day_hours"] = [
        _daily_day_hours(day_text) for day_text in time_stats.index.get_level_values("forecast_date")
    ]
    step = pd.to_numeric(time_stats["context_median_step_hours"], errors="coerce")
    expected = (time_stats["context_day_hours"] / step).round()
    expected = expected.where(step.gt(0), time_stats["context_timepoints"]).clip(lower=1)
    time_stats["context_expected_timepoints"] = expected.astype(int)
    time_stats["context_time_coverage_pct"] = (
        100.0 * time_stats["context_timepoints"] / time_stats["context_expected_timepoints"]
    ).clip(upper=100.0).round(2)

    # Eine einzige groupby-Aggregation berechnet die Feldstatistiken fuer alle
    # Quellen. Das ersetzt zuvor hunderttausende kleine Series-Operationen.
    agg_spec: dict[str, list[str]] = {}
    for prefix in PREFIXES:
        for field, operations in AGGREGATIONS.items():
            column = f"{prefix}_{field}"
            if column in work.columns:
                agg_spec[column] = list(operations)
    if agg_spec:
        field_stats = work.groupby(keys, sort=True, observed=True).agg(agg_spec)
        field_stats.columns = [f"{column}_{operation}" for column, operation in field_stats.columns]
        result = time_stats.join(field_stats, how="left")
    else:
        result = time_stats.copy()

    # Hilfsfunktionen fuer Feldkadenz und ausreichend vollstaendige Summen.
    def field_step_and_count(column: str) -> tuple[pd.Series, pd.Series, pd.Series]:
        valid = work.loc[work[column].notna(), keys + ["valid_time_utc"]].drop_duplicates(keys + ["valid_time_utc"])
        valid = valid.sort_values(keys + ["valid_time_utc"], kind="stable")
        delta = valid.groupby(keys, sort=True, observed=True)["valid_time_utc"].diff().dt.total_seconds().div(3600.0)
        valid = valid.assign(_delta=delta.where(delta.gt(0)))
        field_step = valid.groupby(keys, sort=True, observed=True)["_delta"].median().reindex(result.index)
        field_count = work.groupby(keys, sort=True, observed=True)[column].count().reindex(result.index, fill_value=0)
        field_sum = work.groupby(keys, sort=True, observed=True)[column].sum(min_count=1).reindex(result.index)
        return field_step, field_count, field_sum

    def add_interval_sum(prefix: str, output_stem: str, one_hour_field: str, three_hour_field: str) -> None:
        c1 = f"{prefix}_{one_hour_field}" if one_hour_field else ""
        c3 = f"{prefix}_{three_hour_field}" if three_hour_field else ""
        available1 = c1 and c1 in work.columns
        available3 = c3 and c3 in work.columns
        s1 = field_step_and_count(c1) if available1 else None
        s3 = field_step_and_count(c3) if available3 else None
        day_hours = result["context_day_hours"]
        values = pd.Series(np.nan, index=result.index, dtype="float64")
        intervals = pd.Series("", index=result.index, dtype="object")
        samples = pd.Series(0, index=result.index, dtype="int64")
        if s1 is not None:
            step1, count1, sum1 = s1
            expected1 = (day_hours / step1).round().where(step1.gt(0), 0).clip(lower=1)
            threshold1 = np.ceil(expected1 * 0.5)
            use1 = step1.le(1.5) & count1.ge(threshold1)
            values.loc[use1] = sum1.loc[use1]
            intervals.loc[use1] = "1h"
            samples.loc[use1] = count1.loc[use1].astype(int)
        if s3 is not None:
            step3, count3, sum3 = s3
            expected3 = (day_hours / step3).round().where(step3.gt(0), 0).clip(lower=1)
            threshold3 = np.ceil(expected3 * 0.5)
            use3 = values.isna() & step3.ge(1.5) & count3.ge(threshold3)
            values.loc[use3] = sum3.loc[use3]
            intervals.loc[use3] = "3h"
            samples.loc[use3] = count3.loc[use3].astype(int)
        result[f"{prefix}_{output_stem}_sum"] = values
        result[f"{prefix}_{output_stem}_interval"] = intervals
        result[f"{prefix}_{output_stem}_samples"] = samples

    for prefix in PREFIXES:
        add_interval_sum(prefix, "precipitation", "precipitation_last_1h_mm", "precipitation_last_3h_mm")
        add_interval_sum(prefix, "sunshine", "sunshine_duration_last_1h_s", "sunshine_duration_last_3h_s")
        add_interval_sum(prefix, "snow_swe", "snow_water_equivalent_last_1h_mm", "snow_water_equivalent_last_3h_mm")
        add_interval_sum(prefix, "liquid_precipitation", "liquid_precipitation_last_1h_mm", "")

        rad1 = f"{prefix}_global_radiation_last_1h_kj_m2"
        rad3 = f"{prefix}_shortwave_radiation_net_last_3h_kj_m2"
        # Die beiden Strahlungsfelder liegen auf unterschiedlichen Rastern.
        if rad1 in work.columns:
            step1, count1, sum1 = field_step_and_count(rad1)
        else:
            step1 = count1 = sum1 = None
        if rad3 in work.columns:
            step3, count3, sum3 = field_step_and_count(rad3)
        else:
            step3 = count3 = sum3 = None
        energy = pd.Series(np.nan, index=result.index, dtype="float64")
        energy_interval = pd.Series("", index=result.index, dtype="object")
        if step3 is not None:
            expected3 = (result["context_day_hours"] / step3).round().where(step3.gt(0), 0).clip(lower=1)
            use3 = step3.ge(1.5) & count3.ge(np.ceil(expected3 * 0.5))
            energy.loc[use3] = sum3.loc[use3]
            energy_interval.loc[use3] = "3h_RadS3"
        if step1 is not None:
            expected1 = (result["context_day_hours"] / step1).round().where(step1.gt(0), 0).clip(lower=1)
            use1 = energy.isna() & step1.le(1.5) & count1.ge(np.ceil(expected1 * 0.5))
            energy.loc[use1] = sum1.loc[use1]
            energy_interval.loc[use1] = "1h_Rad1h"
        result[f"{prefix}_radiation_energy_sum_kj_m2"] = energy
        result[f"{prefix}_radiation_energy_interval"] = energy_interval

    # Tageszeitliche Teilmengen werden ebenfalls mit groupby statt pro
    # Station/Tag einzeln aggregiert.
    night_mask = (work["local_hour"] >= 20) | (work["local_hour"] < 6)
    day_mask = (work["local_hour"] >= 7) & (work["local_hour"] < 19)
    for prefix in PREFIXES:
        cloud = f"{prefix}_cloud_cover_total_pct"
        wind = f"{prefix}_wind_speed_10m_ms"
        rh = f"{prefix}_relative_humidity_2m_pct"
        spread = f"{prefix}_dew_point_depression_2m_c"
        rad = f"{prefix}_global_radiation_last_1h_kj_m2"
        if cloud in work.columns:
            night_cloud = work.loc[night_mask, keys + [cloud]].groupby(keys, sort=True, observed=True)[cloud]
            result[f"{prefix}_night_cloud_mean_pct"] = night_cloud.mean()
            # Anteil klarer Nachtzeitpunkte unter den vorhandenen Wolkenwerten.
            clear = work.loc[night_mask & work[cloud].notna(), keys + [cloud]].assign(_clear=lambda x: x[cloud].le(30.0))
            result[f"{prefix}_night_clear_fraction"] = clear.groupby(keys, sort=True, observed=True)["_clear"].mean()
        if wind in work.columns:
            night_wind = work.loc[night_mask, keys + [wind]].groupby(keys, sort=True, observed=True)[wind]
            result[f"{prefix}_night_wind_mean_ms"] = night_wind.mean()
            calm = work.loc[night_mask & work[wind].notna(), keys + [wind]].assign(_calm=lambda x: x[wind].le(3.0))
            result[f"{prefix}_night_calm_fraction"] = calm.groupby(keys, sort=True, observed=True)["_calm"].mean()
        if rh in work.columns:
            result[f"{prefix}_night_rh_mean_pct"] = work.loc[night_mask, keys + [rh]].groupby(keys, sort=True, observed=True)[rh].mean()
        if spread in work.columns:
            result[f"{prefix}_night_dewpoint_spread_mean_c"] = work.loc[night_mask, keys + [spread]].groupby(keys, sort=True, observed=True)[spread].mean()
        if rad in work.columns:
            result[f"{prefix}_day_global_radiation_kj_m2"] = work.loc[day_mask, keys + [rad]].groupby(keys, sort=True, observed=True)[rad].sum(min_count=1)

    # Drucktendenz und abgeleitete Wind-/Geländemerkmale.
    for prefix in PREFIXES:
        first = result.get(f"{prefix}_pressure_msl_hpa_first")
        last = result.get(f"{prefix}_pressure_msl_hpa_last")
        result[f"{prefix}_pressure_tendency_hpa"] = (last - first) if first is not None and last is not None else np.nan

    u = pd.to_numeric(result.get("preferred_wind_u_10m_ms_mean", pd.Series(np.nan, index=result.index)), errors="coerce")
    v = pd.to_numeric(result.get("preferred_wind_v_10m_ms_mean", pd.Series(np.nan, index=result.index)), errors="coerce")
    vector_speed = np.hypot(u, v)
    valid_vector = vector_speed.ge(0.2) & u.notna() & v.notna()
    direction = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    result["preferred_wind_direction_vector_mean_deg"] = direction.where(valid_vector)
    result["preferred_wind_vector_mean_speed_ms"] = vector_speed.where(valid_vector)
    sectors = direction.map(lambda value: compass_sector(float(value)) if pd.notna(value) else "")
    result["terrain_upwind_sector"] = sectors.where(valid_vector, "")

    station_ids = result.index.get_level_values("station_id").astype(str)
    terrain_angles = []
    terrain_distances = []
    for station_id, sector, is_valid in zip(station_ids, sectors.to_numpy(), valid_vector.to_numpy()):
        terrain = terrain_lookup.get(station_id, {}) if is_valid else {}
        terrain_angles.append(terrain.get(f"{sector.lower()}_all_horizon_angle_deg", np.nan))
        terrain_distances.append(terrain.get(f"{sector.lower()}_all_horizon_distance_km", np.nan))
    result["terrain_upwind_horizon_angle_deg"] = terrain_angles
    result["terrain_upwind_horizon_distance_km"] = terrain_distances

    clear_fraction = pd.to_numeric(result.get("preferred_night_clear_fraction", pd.Series(np.nan, index=result.index)), errors="coerce")
    calm_fraction = pd.to_numeric(result.get("preferred_night_calm_fraction", pd.Series(np.nan, index=result.index)), errors="coerce")
    result["context_radiative_cooling_proxy_0_1"] = (clear_fraction.clip(0, 1) * calm_fraction.clip(0, 1)).where(clear_fraction.notna() & calm_fraction.notna())
    rh_mean = pd.to_numeric(result.get("preferred_relative_humidity_2m_pct_mean", pd.Series(np.nan, index=result.index)), errors="coerce")
    spread_mean = pd.to_numeric(result.get("preferred_dew_point_depression_2m_c_mean", pd.Series(np.nan, index=result.index)), errors="coerce")
    wind_mean = pd.to_numeric(result.get("preferred_wind_speed_10m_ms_mean", pd.Series(np.nan, index=result.index)), errors="coerce")
    moisture_factor = ((rh_mean - 80.0) / 20.0).clip(0, 1)
    spread_factor = ((2.5 - spread_mean) / 2.5).clip(0, 1)
    calm_factor = ((3.0 - wind_mean) / 3.0).clip(0, 1)
    result["context_fog_favourability_index_0_1"] = (moisture_factor * spread_factor * calm_factor).where(rh_mean.notna() & spread_mean.notna() & wind_mean.notna())

    result = result.reset_index()
    if result.empty:
        raise RuntimeError("Aus ICON/MOSMIX konnten keine Tages-Kontextmerkmale gebildet werden.")
    return result


def _valid_range_values(values: pd.Series, field: str) -> pd.Series:
    limits = PLAUSIBLE_RANGES.get(field)
    numeric = pd.to_numeric(values, errors="coerce")
    if limits:
        numeric = numeric.where(numeric.between(limits[0], limits[1]))
    return numeric


def build_icon_dmo_model_rows(df: pd.DataFrame, stations: pd.DataFrame, jonas_module: Any, now_utc: datetime) -> pd.DataFrame:
    """Leitet Tageswerte aus den direkten ICON-DMO-Stunden-/3h-Zeitreihen ab."""
    required = {"icon_temperature_2m_c", "icon_issue_time_utc"}
    if not required.issubset(df.columns):
        raise ValueError(f"ICON-DMO-Felder fehlen: {sorted(required - set(df.columns))}")

    work = df.copy()
    work = work[work["icon_issue_time_utc"].notna()].copy()
    work = work[work["icon_temperature_2m_c"].notna()].copy()
    work = local_forecast_dates(work)
    station_meta = stations.set_index("station_id")
    records: list[dict[str, Any]] = []

    for (station_id, forecast_date), group in work.groupby(["station_id", "forecast_date"], sort=True):
        if station_id not in station_meta.index:
            continue
        group = group.sort_values("valid_time_utc", kind="stable")
        issue_values = group["icon_issue_time_utc"].dropna().unique()
        if len(issue_values) != 1:
            # Ein Tagesdatensatz darf niemals mehrere ICON-Laeufe vermischen.
            continue
        issue_time = pd.Timestamp(issue_values[0]).to_pydatetime().astimezone(timezone.utc)
        temperatures = _valid_range_values(group["icon_temperature_2m_c"], "temperature_2m_c").dropna()
        timestamps = group.loc[temperatures.index, "valid_time_utc"].drop_duplicates().sort_values()
        if temperatures.empty or timestamps.empty:
            continue
        diffs = timestamps.diff().dropna().dt.total_seconds().div(3600.0)
        step = float(diffs[diffs.gt(0)].median()) if not diffs.empty else 3.0
        day_hours = _daily_day_hours(str(forecast_date))
        expected = max(1, int(round(day_hours / step))) if step > 0 else len(temperatures)
        if len(temperatures) < max(3, int(math.ceil(expected * 0.5))):
            continue

        day_values = {"TTT": float(temperatures.mean())}
        # Tagesmaxima/-minima aus 3h-Raster waeren systematisch zu flach.
        # TX/TN/TGK des Zusatzmodells werden deshalb nur bei Stundenwerten
        # bis zum ICON-DMO-78h-Horizont gebildet.
        if step <= 1.5:
            day_values.update({
                "TX": float(temperatures.max()),
                "TN": float(temperatures.min()),
                "TGK": float(max(0.0, temperatures.max() - temperatures.min())),
            })
        # FX1: DMO stellt den maximalen Boeenwert der letzten drei Stunden bereit.
        gust = _valid_range_values(
            number_series(group, "icon_wind_gust_max_last_3h_ms"),
            "wind_gust_max_last_3h_ms",
        ).dropna()
        if len(gust) >= max(2, int(math.ceil(expected * 0.25))):
            day_values["FX1"] = float(gust.max())

        # RR1c: bevorzugt echte 1h-Akkumulationen; RR3 nur als Ersatz, nie addiert.
        rr1 = _valid_range_values(
            number_series(group, "icon_precipitation_last_1h_mm"),
            "precipitation_last_1h_mm",
        ).dropna()
        rr3 = _valid_range_values(
            number_series(group, "icon_precipitation_last_3h_mm"),
            "precipitation_last_3h_mm",
        ).dropna()
        rr1_step = _median_field_step_hours(group, "icon_precipitation_last_1h_mm")
        rr3_step = _median_field_step_hours(group, "icon_precipitation_last_3h_mm")
        rr1_expected = max(1, int(round(day_hours / rr1_step))) if math.isfinite(rr1_step) and rr1_step > 0 else 0
        rr3_expected = max(1, int(round(day_hours / rr3_step))) if math.isfinite(rr3_step) and rr3_step > 0 else 0
        if math.isfinite(rr1_step) and rr1_step <= 1.5 and len(rr1) >= max(1, int(math.ceil(rr1_expected * 0.5))):
            day_values["RR1c"] = float(rr1.sum())
        elif math.isfinite(rr3_step) and rr3_step >= 1.5 and len(rr3) >= max(1, int(math.ceil(rr3_expected * 0.5))):
            day_values["RR1c"] = float(rr3.sum())

        lead_hours = jonas_module.lead_hours_to_target_midpoint(
            issue_time, date.fromisoformat(str(forecast_date))
        )
        if lead_hours < 0 or lead_hours > 180:
            continue

        station = station_meta.loc[station_id]
        for parameter, value in day_values.items():
            if not math.isfinite(value):
                continue
            records.append({
                "modell": "icon-dmo",
                "modellklasse": "global",
                "forecast_date": str(forecast_date),
                "station_id": str(station_id),
                "parameter": parameter,
                "value": float(value),
                "lead_hours": float(lead_hours),
                "lead_bucket": jonas_module.lead_bucket(float(lead_hours)),
                "modelllauf_utc": pd.Timestamp(issue_time),
                "run_timestamp": now_utc.isoformat(timespec="seconds"),
                "name": str(station["name"]),
                "bundesland": str(station["bundesland"]),
                "latitude": float(station["latitude"]),
                "longitude": float(station["longitude"]),
                "stationshoehe": float(station["stationshoehe"]) if pd.notna(station["stationshoehe"]) else np.nan,
            })

    return pd.DataFrame(records)


def import_jonas_module(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Bestehendes JONAS-Modul fehlt: {path}")
    module_name = "jonas_base_context_variant"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"JONAS-Modul konnte nicht geladen werden: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def match_icon_dmo_to_base_icon(
    base_forecasts: pd.DataFrame,
    icon_dmo_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Nutzt DMO nur als stationsbezogene ICON-Alternative desselben Modelllaufs.

    ICON-DMO ist kein unabhaengiges zusaetzliches Modell. Darum wird es nur
    fuer vorhandene ICON-Station/Tag/Parameter-Kombinationen und nur bei
    identischer Initialisierung in die JONAS-Variante aufgenommen.
    """
    if base_forecasts.empty or icon_dmo_rows.empty:
        return icon_dmo_rows.iloc[0:0].copy()

    keys = ["station_id", "forecast_date", "parameter", "modelllauf_utc"]
    base_icon = base_forecasts[base_forecasts["modell"].astype(str).str.lower().eq("icon")].copy()
    if base_icon.empty:
        return icon_dmo_rows.iloc[0:0].copy()

    for frame in (base_icon, icon_dmo_rows):
        frame["station_id"] = frame["station_id"].map(normalize_station_id)
        frame["forecast_date"] = frame["forecast_date"].astype(str)
        frame["modelllauf_utc"] = pd.to_datetime(frame["modelllauf_utc"], utc=True, errors="coerce")

    base_keys = base_icon[keys].dropna(subset=["modelllauf_utc"]).drop_duplicates()
    candidates = icon_dmo_rows.dropna(subset=["modelllauf_utc"]).copy()
    matched = candidates.merge(base_keys, on=keys, how="inner", validate="one_to_one")
    return matched.reset_index(drop=True)


def make_icon_family_balanced_skill_weights(original_function: Any) -> Any:
    """Teilt das bisherige ICON-Gesamtgewicht zwischen ICON und ICON-DMO.

    So erhaelt dieselbe Modellfamilie durch die zweite Datenbereitstellung
    keine zusaetzliche Stimme im Ensemble.
    """
    def wrapped(
        history: pd.DataFrame,
        parameter: str,
        bucket_by_model: dict[str, str],
        available_models: list[str],
        state: str,
        station_id: str,
        history_lookup: dict | None = None,
    ) -> dict[str, float]:
        has_dmo = "icon-dmo" in available_models
        base_models = [model for model in available_models if model != "icon-dmo"]
        base_buckets = {model: bucket_by_model.get(model, "") for model in base_models}
        weights = original_function(
            history, parameter, base_buckets, base_models, state, station_id, history_lookup
        )
        if has_dmo:
            icon_weight = float(weights.get("icon", 0.0))
            if icon_weight > 0.0:
                weights["icon"] = icon_weight * 0.5
                weights["icon-dmo"] = icon_weight * 0.5
        total = sum(max(0.0, float(value)) for value in weights.values())
        if total > 0.0:
            weights = {model: max(0.0, float(value)) / total for model, value in weights.items()}
        return weights

    return wrapped


def attach_same_cycle_baseline(variant: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Haengt die unveraenderte JONAS-Baseline desselben Laufs an.

    Dadurch ist der Vergleich unabhaengig davon, ob zuvor ein separater
    Produktionslauf innerhalb eines willkuerlichen Zeitfensters existierte.
    """
    keys = ["record_type", "forecast_date", "station_id", "region", "parameter"]
    required = set(keys + ["prognose_jonas"])
    missing = required - set(variant.columns)
    missing_baseline = required - set(baseline.columns)
    if missing or missing_baseline:
        raise ValueError(
            "Baseline-Zuordnung nicht moeglich; fehlende Spalten: "
            f"Variante={sorted(missing)}, Baseline={sorted(missing_baseline)}"
        )

    baseline_rows = baseline[keys + ["prognose_jonas"]].copy()
    baseline_rows = baseline_rows.rename(
        columns={"prognose_jonas": "prognose_baseline_same_cycle"}
    )
    if baseline_rows.duplicated(keys).any():
        raise ValueError("Die unveraenderte JONAS-Baseline enthaelt doppelte Schluessel.")

    result = variant.merge(
        baseline_rows, on=keys, how="left", validate="one_to_one", sort=False
    )
    matched = int(result["prognose_baseline_same_cycle"].notna().sum())
    if matched != len(result):
        raise RuntimeError(
            f"Same-Cycle-Baseline unvollstaendig: {matched:,}/{len(result):,} Zeilen."
        )
    return result


def calculate_context_variant(
    context_df: pd.DataFrame,
    daily_features: pd.DataFrame,
    now_utc: datetime,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Berechnet eine getrennte Variante mit DMO als ICON-Alternativquelle."""
    jonas_path = JONAS_DIR / "code" / "jonas_model.py"
    jm = import_jonas_module(jonas_path)

    today = now_utc.astimezone(LOCAL_TZ).date()
    log("Lade Stationsbasis fuer JONAS ...")
    stations = jm.load_stations()
    log("Lade historische DWD-Modellvergleiche ...")
    history = jm.load_historical_comparisons(today)
    log("Lade aktuelle Prognosen der elf bestehenden Modelle ...")
    base_forecasts = jm.load_current_model_forecasts(stations, today, now_utc)

    # Exakte Vergleichsbasis aus denselben Modellarchiven, derselben Historie
    # und demselben Laufzeitstempel berechnen. So ist kein separater vorheriger
    # JONAS-Produktionslauf als Baseline erforderlich.
    log("Berechne unveraenderte JONAS-Baseline fuer exakt denselben Modelllauf ...")
    baseline_result, _baseline_detail = jm.calculate_jonas_forecasts(
        base_forecasts, history, now_utc, stations
    )
    log(f"Same-Cycle-Baseline: {len(baseline_result):,} Stations- und Gebietsdatensaetze.")

    log("Leite zusaetzliche ICON-DMO-Tageswerte ab ...")
    icon_dmo_candidates = build_icon_dmo_model_rows(context_df, stations, jm, now_utc)
    log(f"ICON-DMO-Tageswerte: {len(icon_dmo_candidates):,} Kandidaten.")
    icon_dmo_rows = match_icon_dmo_to_base_icon(base_forecasts, icon_dmo_candidates)
    log(f"Davon laufidentisch mit bestehendem ICON: {len(icon_dmo_rows):,} Werte.")
    if len(icon_dmo_candidates) and not len(icon_dmo_rows):
        log(
            "HINWEIS: ICON-DMO liefert Tageswerte, aber keine passenden ICON- "
            "Modellwerte mit identischem Stations-/Tages-/Parameter-/Laufzeit-Schluessel. "
            "Die DMO-Werte bleiben im Tagesmerkmalsarchiv und werden nicht als "
            "separate Ensemble-Stimme verwendet."
        )
    if icon_dmo_rows.empty:
        combined_forecasts = base_forecasts
    else:
        combined_forecasts = pd.concat([base_forecasts, icon_dmo_rows], ignore_index=True, sort=False)

        # ICON-DMO nutzt dieselbe historische ICON-Bias-Korrektur. Es existiert
        # keine eigene DMO-Fehlerhistorie; eine Nullkorrektur wäre inkonsistent.
        original_bias_function = jm.estimate_model_bias
        def icon_dmo_bias_uses_icon_history(
            history: pd.DataFrame,
            model: str,
            parameter: str,
            bucket: str,
            state: str,
            station_id: str,
            history_lookup: dict | None = None,
        ) -> tuple[float, int, int]:
            mapped_model = "icon" if model == "icon-dmo" else model
            return original_bias_function(
                history, mapped_model, parameter, bucket, state, station_id, history_lookup
            )
        jm.estimate_model_bias = icon_dmo_bias_uses_icon_history

        # ICON-DMO und das bestehende ICON sind dieselbe Modellfamilie. Die
        # bisherige ICON-Stimmenstaerke wird deshalb 50:50 geteilt, nicht erhoeht.
        # Alle Aenderungen gelten nur fuer das dynamisch geladene Modul im RAM.
        jm.MODEL_ORDER = list(jm.MODEL_ORDER)
        if "icon-dmo" not in jm.MODEL_ORDER:
            insert_at = jm.MODEL_ORDER.index("icon") + 1 if "icon" in jm.MODEL_ORDER else len(jm.MODEL_ORDER)
            jm.MODEL_ORDER.insert(insert_at, "icon-dmo")
        jm.MODEL_CLASSES = dict(jm.MODEL_CLASSES)
        jm.MODEL_CLASSES["icon-dmo"] = jm.MODEL_CLASSES.get("icon", "global")
        jm.MODEL_LABELS = dict(jm.MODEL_LABELS)
        jm.MODEL_LABELS["icon-dmo"] = "ICON-DMO"
        jm.model_skill_weights = make_icon_family_balanced_skill_weights(jm.model_skill_weights)

    log("Berechne JONAS-Kontextvariante ...")
    result, _detail = jm.calculate_jonas_forecasts(
        combined_forecasts,
        history,
        now_utc,
        stations,
    )

    # Kontextdaten werden ausschliesslich Stationszeilen zugeordnet. Die
    # Deutschland-/Bundeslandaggregate bleiben die bereits berechneten JONAS-Werte.
    log("Fuege Stations-/Tagesmerkmale an die JONAS-Ergebnisse an ...")
    station_context = daily_features.copy()
    station_context["station_id"] = station_context["station_id"].astype(str)
    result["station_id"] = result["station_id"].fillna("").astype(str)
    station_rows = result["record_type"].eq("station")
    merge_columns = [
        col for col in station_context.columns
        if col not in {"icon_issue_time_utc", "mosmix_issue_time_utc"}
    ]
    merged_station = result.loc[station_rows].merge(
        station_context[merge_columns],
        on=["station_id", "forecast_date"],
        how="left",
        validate="many_to_one",
    )
    aggregate_rows = result.loc[~station_rows].copy()
    # Einheitliches Schema ohne erfundene Kontextwerte fuer Gebietsaggregate.
    feature_columns = [col for col in merge_columns if col not in {"station_id", "forecast_date"}]
    for column in feature_columns:
        if column not in aggregate_rows.columns:
            aggregate_rows[column] = np.nan
    output = pd.concat([merged_station, aggregate_rows], ignore_index=True, sort=False)
    output = attach_same_cycle_baseline(output, baseline_result)

    diagnostics = {
        "icon_dmo_candidate_rows": int(len(icon_dmo_candidates)),
        "icon_dmo_daily_model_rows": int(len(icon_dmo_rows)),
        "icon_dmo_stations": int(icon_dmo_rows["station_id"].nunique()) if not icon_dmo_rows.empty else 0,
        "icon_dmo_parameters": sorted(icon_dmo_rows["parameter"].unique().tolist()) if not icon_dmo_rows.empty else [],
        "jonas_variant_rows": int(len(output)),
        "same_cycle_baseline_rows": int(output["prognose_baseline_same_cycle"].notna().sum()),
        "same_cycle_baseline_coverage_pct": round(
            100.0 * output["prognose_baseline_same_cycle"].notna().mean(), 2
        ),
        "jonas_variant_stations": int(output.loc[output["record_type"] == "station", "station_id"].nunique()),
        "context_join_coverage_pct": round(
            100.0 * output.loc[output["record_type"] == "station", "context_timepoints"].notna().mean(), 2
        ) if "context_timepoints" in output else 0.0,
        "note": "ICON-DMO wird nur bei identischem ICON-Modelllauf als Alternative eingesetzt; das ICON-Familiengewicht wird 50:50 geteilt. MOSMIX-Merkmale werden beigefuegt, nicht heuristisch korrigiert.",
    }
    return output, diagnostics


def write_outputs(
    archive_path: Path,
    context_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    summary: dict[str, Any],
    rejected: dict[str, int],
    daily_features: pd.DataFrame,
    variant: pd.DataFrame,
    variant_diagnostics: dict[str, Any],
    now_utc: datetime,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")

    quality_path = OUTPUT_DIR / f"quality_by_field_{run_stamp}.csv"
    quality_df.to_csv(quality_path, index=False, sep=";", encoding="utf-8-sig", float_format="%.4f")

    daily_path = OUTPUT_DIR / f"daily_context_features_{run_stamp}.csv.gz"
    daily_features.to_csv(
        daily_path, index=False, sep=";", encoding="utf-8-sig",
        compression="gzip", float_format="%.4f", lineterminator="\n",
    )

    variant_path = OUTPUT_DIR / f"jonas_context_variant_{run_stamp}.csv.gz"
    variant.to_csv(
        variant_path, index=False, sep=";", encoding="utf-8-sig",
        compression="gzip", float_format="%.4f", lineterminator="\n",
    )

    latest_variant = OUTPUT_DIR / "jonas_context_variant_latest.csv.gz"
    temporary_latest = latest_variant.with_name(latest_variant.name + ".tmp")
    variant.to_csv(
        temporary_latest, index=False, sep=";", encoding="utf-8-sig",
        compression="gzip", float_format="%.4f", lineterminator="\n",
    )
    temporary_latest.replace(latest_variant)

    quality_json = {
        **summary,
        "source_archive": str(archive_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "created_utc": now_utc.isoformat(timespec="seconds"),
        "range_rejected_values": rejected,
        "quality_csv": quality_path.name,
        "daily_features_file": daily_path.name,
        "variant_file": variant_path.name,
        "variant_diagnostics": variant_diagnostics,
    }
    json_path = OUTPUT_DIR / f"quality_summary_{run_stamp}.json"
    json_path.write_text(json.dumps(quality_json, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    log(f"Qualitaetsbericht: {quality_path.relative_to(REPO_ROOT)}")
    log(f"Zusammenfassung:   {json_path.relative_to(REPO_ROOT)}")
    log(f"Tagesmerkmale:     {daily_path.relative_to(REPO_ROOT)}")
    log(f"JONAS-Variante:    {variant_path.relative_to(REPO_ROOT)}")
    log(f"Latest:            {latest_variant.relative_to(REPO_ROOT)}")


def run() -> None:
    now_utc = datetime.now(timezone.utc).replace(microsecond=0)
    archive_path = find_latest_context_archive()
    log(f"DWD-Kontextarchiv: {archive_path.relative_to(REPO_ROOT)}")

    context_df = read_context_archive(archive_path)
    log(
        f"Kontextdaten geladen: {len(context_df):,} Zeilen, "
        f"{context_df['station_id'].nunique()} Stationen, "
        f"{context_df['valid_time_utc'].nunique()} Zeitpunkte."
    )

    log("Pruefe Parameterabdeckung und Wertebereiche ...")
    quality_df, summary = make_quality_report(context_df)
    log(f"Qualitaetspruefung abgeschlossen: {len(quality_df):,} Feld-/Horizont-Zeilen.")
    filtered_context, rejected = filter_implausible_values(context_df)
    log(f"Wertebereichsfilter abgeschlossen: {sum(rejected.values()):,} Einzelwerte verworfen.")
    terrain_lookup = load_terrain_lookup(TERRAIN_FILE)
    log("Berechne Tagesmerkmale und Stations-Gelaendeeigenschaften ...")
    daily_features = aggregate_daily_context(filtered_context, terrain_lookup)
    log(f"Tages-Kontextmerkmale: {len(daily_features):,} Stations-/Tagesdatensaetze.")

    log("Lade bisherige JONAS-Modellbasis und berechne getrennte Kontextvariante ...")
    variant, variant_diagnostics = calculate_context_variant(
        filtered_context,
        daily_features,
        now_utc,
    )

    write_outputs(
        archive_path,
        context_df,
        quality_df,
        summary,
        rejected,
        daily_features,
        variant,
        variant_diagnostics,
        now_utc,
    )

    log("\n" + "=" * 72)
    log("JONAS-KONTEXTVARIANTE ERFOLGREICH ERSTELLT")
    log(f"ICON-DMO zusaetzliche Tageswerte: {variant_diagnostics['icon_dmo_daily_model_rows']:,}")
    log(f"ICON-DMO Stationen: {variant_diagnostics['icon_dmo_stations']}")
    log(f"ICON-DMO Parameter: {', '.join(variant_diagnostics['icon_dmo_parameters'])}")
    log(f"JONAS-Variante: {variant_diagnostics['jonas_variant_rows']:,} Zeilen")
    log("Bestehende JONAS-Prognose und produktive Datenimporte blieben unveraendert.")
    log("=" * 72)


def run_self_test() -> None:
    """Kleine Netzwerktests mit synthetischen Daten fuer zentrale Logik."""
    start = pd.Timestamp("2025-12-31T23:00:00Z")
    rows = []
    for station_id, offset in (("00123", 0.0), ("00456", 2.0)):
        for hour in range(24):
            temperature = 2.0 + offset + math.sin(hour / 24.0 * math.tau) * 5.0
            direction = 180.0
            speed = 2.0
            angle = math.radians(direction)
            u = -speed * math.sin(angle)
            v = -speed * math.cos(angle)
            row = {
                "station_id": station_id,
                "valid_time_utc": start + pd.Timedelta(hours=hour),
                "icon_issue_time_utc": start,
                "mosmix_issue_time_utc": start + pd.Timedelta(hours=3),
                "icon_temperature_2m_c": temperature,
                "mosmix_temperature_2m_c": temperature + 0.4,
                "preferred_temperature_2m_c": temperature,
                "icon_dew_point_2m_c": temperature - 2.0,
                "preferred_dew_point_2m_c": temperature - 2.0,
                "icon_wind_speed_10m_ms": speed,
                "preferred_wind_speed_10m_ms": speed,
                "icon_wind_direction_10m_deg": direction,
                "preferred_wind_direction_10m_deg": direction,
                "icon_cloud_cover_total_pct": 20.0,
                "preferred_cloud_cover_total_pct": 20.0,
                "icon_relative_humidity_2m_pct": 85.0,
                "preferred_relative_humidity_2m_pct": 85.0,
                "icon_dew_point_depression_2m_c": 2.0,
                "preferred_dew_point_depression_2m_c": 2.0,
                "icon_wind_u_10m_ms": u,
                "icon_wind_v_10m_ms": v,
                "preferred_wind_u_10m_ms": u,
                "preferred_wind_v_10m_ms": v,
                "icon_wind_gust_max_last_3h_ms": 4.0,
                "icon_precipitation_last_1h_mm": 0.0,
                "icon_precipitation_last_3h_mm": 0.0,
                "mosmix_relative_humidity_2m_pct": 85.0,
                "mosmix_dew_point_depression_2m_c": 2.0,
                "mosmix_wind_u_10m_ms": u,
                "mosmix_wind_v_10m_ms": v,
                "mosmix_wind_speed_10m_ms": speed,
                "mosmix_cloud_cover_total_pct": 20.0,
                "mosmix_wind_gust_max_last_3h_ms": 4.0,
                "mosmix_precipitation_last_1h_mm": 0.0,
                "preferred_temperature_5cm_c": temperature - 0.5,
                "preferred_pressure_msl_hpa": 1015.0,
                "preferred_global_radiation_last_1h_kj_m2": 500.0 if 7 <= hour <= 18 else 0.0,
                "preferred_sunshine_duration_last_1h_s": 1800.0 if 7 <= hour <= 18 else 0.0,
            }
            rows.append(row)
    test_df = pd.DataFrame(rows)
    test_df["valid_time_utc"] = pd.to_datetime(test_df["valid_time_utc"], utc=True)
    test_df["icon_issue_time_utc"] = pd.to_datetime(test_df["icon_issue_time_utc"], utc=True)
    test_df["mosmix_issue_time_utc"] = pd.to_datetime(test_df["mosmix_issue_time_utc"], utc=True)

    quality, summary = make_quality_report(test_df)
    assert summary["stations"] == 2
    assert not quality.empty
    filtered, rejected = filter_implausible_values(test_df)
    assert not rejected
    features = aggregate_daily_context(filtered, {})
    assert len(features) == 2
    assert features["preferred_temperature_2m_c_mean"].notna().all()
    assert features["preferred_wind_direction_vector_mean_deg"].between(0, 360).all()
    assert features["icon_precipitation_sum"].eq(0.0).all()
    assert features["icon_precipitation_interval"].eq("1h").all()

    class FakeJ:
        @staticmethod
        def lead_hours_to_target_midpoint(issue, target):
            return 12.0
        @staticmethod
        def lead_bucket(_hours):
            return "0-48h"

    stations = pd.DataFrame([
        {"station_id": "00123", "name": "Test 1", "bundesland": "Saarland", "latitude": 49.0, "longitude": 7.0, "stationshoehe": 250},
        {"station_id": "00456", "name": "Test 2", "bundesland": "Saarland", "latitude": 49.1, "longitude": 7.1, "stationshoehe": 300},
    ])
    model_rows = build_icon_dmo_model_rows(test_df, stations, FakeJ, datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert set(model_rows["parameter"]) >= {"TTT", "TX", "TN", "TGK", "FX1", "RR1c"}
    assert model_rows["modell"].eq("icon-dmo").all()
    assert len(model_rows["station_id"].unique()) == 2

    # Im 3h-Raster darf ICON-DMO keine Tagesmaxima/-minima ausgeben.
    three_hour = test_df[test_df["station_id"] == "00123"].iloc[::3].copy().reset_index(drop=True)
    three_hour["valid_time_utc"] = pd.date_range("2026-01-01T00:00:00Z", periods=len(three_hour), freq="3h")
    three_hour["icon_precipitation_last_1h_mm"] = 0.0
    three_hour["icon_precipitation_last_3h_mm"] = 1.0
    three_hour["icon_wind_gust_max_last_3h_ms"] = 5.0
    three_hour_model_rows = build_icon_dmo_model_rows(three_hour, stations.iloc[:1], FakeJ, datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert "TTT" in set(three_hour_model_rows["parameter"])
    assert "TX" not in set(three_hour_model_rows["parameter"])
    assert "TN" not in set(three_hour_model_rows["parameter"])
    rain_row = three_hour_model_rows[three_hour_model_rows["parameter"] == "RR1c"]
    assert not rain_row.empty and np.isclose(float(rain_row.iloc[0]["value"]), float(len(three_hour)))

    # ICON-DMO darf nur den exakt gleichen ICON-Lauf ersetzen, nicht einen anderen Lauf.
    base_icon = pd.DataFrame([{
        "modell": "icon", "station_id": "00123", "forecast_date": "2026-01-01",
        "parameter": "TTT", "modelllauf_utc": pd.Timestamp("2026-01-01T00:00:00Z"),
    }])
    dmo_candidates = pd.DataFrame([
        {"modell": "icon-dmo", "station_id": "00123", "forecast_date": "2026-01-01",
         "parameter": "TTT", "modelllauf_utc": pd.Timestamp("2026-01-01T00:00:00Z", tz="UTC"), "value": 4.0},
        {"modell": "icon-dmo", "station_id": "00123", "forecast_date": "2026-01-01",
         "parameter": "TX", "modelllauf_utc": pd.Timestamp("2026-01-01T06:00:00Z", tz="UTC"), "value": 7.0},
    ])
    matched_dmo = match_icon_dmo_to_base_icon(base_icon, dmo_candidates)
    assert len(matched_dmo) == 1 and matched_dmo.iloc[0]["parameter"] == "TTT"

    def fake_weights(_history, _parameter, _buckets, models, _state, _station, _lookup=None):
        return {model: weight for model, weight in {"icon": 0.4, "gfs": 0.4, "aifs": 0.2}.items() if model in models}
    balanced = make_icon_family_balanced_skill_weights(fake_weights)(
        pd.DataFrame(), "TTT", {"icon": "0-48h", "icon-dmo": "0-48h", "gfs": "0-48h", "aifs": "0-48h"},
        ["icon", "icon-dmo", "gfs", "aifs"], "Saarland", "00123", None,
    )
    assert np.isclose(balanced["icon"], 0.2) and np.isclose(balanced["icon-dmo"], 0.2)
    assert np.isclose(sum(balanced.values()), 1.0)

    # Bereichsfilter muss einzelne unplausible Werte entfernen, nicht die Zeile.
    bad = test_df.copy()
    bad.loc[0, "icon_wind_speed_10m_ms"] = 999.0
    filtered_bad, bad_counts = filter_implausible_values(bad)
    assert bad_counts["icon_wind_speed_10m_ms"] == 1
    assert pd.isna(filtered_bad.loc[0, "icon_wind_speed_10m_ms"])

    baseline_test = pd.DataFrame([
        {"record_type": "station", "forecast_date": "2026-01-01", "station_id": "00123",
         "region": "Saarland", "parameter": "TX", "prognose_jonas": 5.0}
    ])
    variant_test = baseline_test.copy()
    variant_test["prognose_jonas"] = 5.2
    attached = attach_same_cycle_baseline(variant_test, baseline_test)
    assert float(attached["prognose_baseline_same_cycle"].iloc[0]) == 5.0

    log("Selbsttest erfolgreich: Qualitaet, Tagesaggregation, 1h/3h-Raster, Terrain-Windsektor, DMO-Laufabgleich, Familiengewicht, Wertefilter und Same-Cycle-Baseline.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JONAS-Kontextvariante aus ICON-DMO und MOSMIX-L")
    parser.add_argument("--self-test", action="store_true", help="Netzwerkfreier Logiktest")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    run()


if __name__ == "__main__":
    main()
