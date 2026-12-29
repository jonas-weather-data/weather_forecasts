#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""JONAS: Verifikation und vorsichtige Merkmalsanalyse der DWD-Kontextdaten.

Liest ausschliesslich bereits archivierte Daten. Keine Netzwerkzugriffe und
keine Aenderungen an jonas_model.py, Modellimporten oder Workflows.

Quellen:
- analysis/jonas/output/context_variant/jonas_context_variant_*.csv.gz
- analysis/jonas/output/forecast_archive/jonas_forecast_archive_YYYY-MM.csv.gz
- analysis/dwd/model_comparison/output/dwd_modellvergleich_YYYY-MM.csv.gz

Die tatsaechlichen Tageswerte TX/TN/TTT kommen aus messwert_dwd des bestehenden
DWD-Modellvergleichs. Damit werden dieselben DWD-Tagesreferenzen genutzt, die
bereits zur Modellverifikation dienen; stundenweise Messwerte werden nicht mit
falschen Tagesgrenzen neu aggregiert.

Erzeugt unter analysis/jonas/output/context_verification/:
- verified_samples.csv.gz       prognostizierte Merkmale + DWD-Istwerte
- pending_samples.csv.gz        noch nicht verifizierbare Prognosen
- skill_by_horizon.csv          Baseline vs. Kontextvariante
- feature_correlations.csv      Zusammenhang der Kontextfelder mit Fehlern
- learning_candidates.json     zeitlich validierte Ridge-Korrekturen (falls
                                ausreichend unabhaengige Daten vorliegen)
- summary.json                  Gesamtstatus und Datenabdeckung

Aufruf:
    py analysis/jonas/code/jonas_context_verification_learning.py
    py analysis/jonas/code/jonas_context_verification_learning.py --self-test

Benötigt pandas und numpy (bereits von JONAS verwendet).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(
    (parent for parent in (SCRIPT_DIR, *SCRIPT_DIR.parents)
     if (parent / "data" / "reference" / "germany" / "stations.csv").is_file()),
    SCRIPT_DIR.parents[2] if len(SCRIPT_DIR.parents) > 2 else SCRIPT_DIR,
)
JONAS_DIR = REPO_ROOT / "analysis" / "jonas"
CONTEXT_DIR = JONAS_DIR / "output" / "context_variant"
BASELINE_DIR = JONAS_DIR / "output" / "forecast_archive"
COMPARISON_DIR = REPO_ROOT / "analysis" / "dwd" / "model_comparison" / "output"
OUTPUT_DIR = JONAS_DIR / "output" / "context_verification"

TARGET_PARAMETERS = ("TTT", "TX", "TN")
MAX_BASELINE_AGE_HOURS = 18.0
MIN_MODEL_ROWS = 1200
MIN_TARGET_DAYS = 12
MIN_CYCLES = 8
MIN_TRAIN_ROWS = 700
MIN_TEST_ROWS = 150
MAX_SELECTED_FEATURES = 8
RIDGE_ALPHA = 20.0
MIN_VALIDATION_IMPROVEMENT_C = 0.03
MIN_VALIDATION_IMPROVEMENT_PCT = 1.0

# Kleine, meteorologisch begruendete Merkmalsmenge. Keine Rohfelder oder
# Zielwerte werden als Praediktoren verwendet.
FEATURE_CANDIDATES = (
    "preferred_temperature_2m_c_mean",
    "preferred_dew_point_2m_c_mean",
    "preferred_relative_humidity_2m_pct_mean",
    "preferred_dew_point_depression_2m_c_mean",
    "preferred_wind_speed_10m_ms_mean",
    "preferred_wind_vector_mean_speed_ms",
    "preferred_wind_direction_vector_mean_deg",
    "preferred_cloud_cover_total_pct_mean",
    "preferred_cloud_cover_low_pct_mean",
    "preferred_cloud_cover_effective_pct_mean",
    "preferred_pressure_msl_hpa_mean",
    "preferred_pressure_tendency_hpa",
    "preferred_day_global_radiation_kj_m2",
    "preferred_radiation_energy_sum_kj_m2",
    "preferred_night_cloud_mean_pct",
    "preferred_night_clear_fraction",
    "preferred_night_wind_mean_ms",
    "preferred_night_calm_fraction",
    "preferred_night_rh_mean_pct",
    "preferred_night_dewpoint_spread_mean_c",
    "context_radiative_cooling_proxy_0_1",
    "context_fog_favourability_index_0_1",
    "terrain_upwind_horizon_angle_deg",
    "terrain_upwind_horizon_distance_km",
)

REQUIRED_VARIANT_COLUMNS = {
    "run_timestamp_utc", "forecast_date", "record_type", "station_id",
    "parameter", "prognose_jonas",
}
REQUIRED_BASE_COLUMNS = {
    "run_timestamp_utc", "forecast_date", "record_type", "station_id",
    "parameter", "prognose_jonas",
}
REQUIRED_OBS_COLUMNS = {
    "datum", "record_type", "station_id", "parameter", "messwert_dwd",
}


def log(message: str) -> None:
    print(message, flush=True)


def normalize_station_id(value: object) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        text = text.split(".", 1)[0].zfill(5)
    return text


def parse_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def read_header(path: Path, delimiter: str | None = None) -> list[str]:
    kwargs: dict[str, Any] = {"compression": "gzip", "nrows": 0, "encoding": "utf-8-sig"}
    if delimiter is None:
        kwargs.update({"sep": None, "engine": "python"})
    else:
        kwargs["sep"] = delimiter
    return [str(column).strip() for column in pd.read_csv(path, **kwargs).columns]


def read_selected(path: Path, required: set[str], preferred: tuple[str, ...] = (),
                  delimiter: str | None = None) -> pd.DataFrame:
    header = read_header(path, delimiter)
    missing = required - set(header)
    if missing:
        raise ValueError(f"{path.name}: Pflichtspalten fehlen: {sorted(missing)}")
    usecols = list(dict.fromkeys([*required, *(name for name in preferred if name in header)]))
    kwargs: dict[str, Any] = {
        "compression": "gzip", "usecols": usecols,
        "encoding": "utf-8-sig", "dtype": {"station_id": "string"},
    }
    if delimiter is None:
        kwargs.update({"sep": None, "engine": "python"})
    else:
        kwargs["sep"] = delimiter
        kwargs["low_memory"] = False
    frame = pd.read_csv(path, **kwargs)
    frame.columns = frame.columns.astype(str).str.strip()
    return frame


def find_context_files(context_dir: Path) -> list[Path]:
    if not context_dir.is_dir():
        raise FileNotFoundError(f"Kontextvarianten-Verzeichnis fehlt: {context_dir}")
    files = sorted(
        path for path in context_dir.glob("jonas_context_variant_*.csv.gz")
        if re.search(r"jonas_context_variant_\d{8}T\d{6}Z\.csv\.gz$", path.name)
    )
    if not files:
        raise FileNotFoundError(
            "Keine archivierten Kontextvarianten mit Zeitstempel gefunden. "
            "Zuerst jonas_model_context_variant.py erfolgreich ausfuehren."
        )
    return files


def load_context_forecasts(files: list[Path]) -> pd.DataFrame:
    preferred = (
        "run_timestamp_utc", "forecast_date", "record_type", "station_id",
        "parameter", "prognose_jonas", "prognose_baseline_same_cycle", "vorlauf_stunden",
        "modelllauf_utc_neuester", "context_timepoints", "context_time_coverage_pct",
        *FEATURE_CANDIDATES,
    )
    frames: list[pd.DataFrame] = []
    total = len(files)
    for number, path in enumerate(files, start=1):
        frame = read_selected(path, REQUIRED_VARIANT_COLUMNS, preferred, delimiter=";")
        frame["source_variant_file"] = path.name
        frames.append(frame)
        log(f"Kontextvarianten geladen: {number}/{total} – {path.name} ({len(frame):,} Zeilen)")

    forecasts = pd.concat(frames, ignore_index=True, sort=False)
    forecasts["record_type"] = forecasts["record_type"].astype(str).str.strip().str.lower()
    forecasts = forecasts[forecasts["record_type"].eq("station")].copy()
    forecasts["station_id"] = forecasts["station_id"].map(normalize_station_id)
    forecasts["parameter"] = forecasts["parameter"].astype(str).str.strip().str.upper()
    forecasts["forecast_date"] = pd.to_datetime(forecasts["forecast_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    forecasts["run_timestamp_utc"] = parse_utc(forecasts["run_timestamp_utc"])
    forecasts["prognose_kontext"] = pd.to_numeric(forecasts["prognose_jonas"], errors="coerce")
    if "prognose_baseline_same_cycle" in forecasts.columns:
        forecasts["prognose_baseline_same_cycle"] = pd.to_numeric(
            forecasts["prognose_baseline_same_cycle"], errors="coerce"
        )
    else:
        forecasts["prognose_baseline_same_cycle"] = np.nan
    forecasts["vorlauf_stunden"] = pd.to_numeric(forecasts.get("vorlauf_stunden"), errors="coerce")
    forecasts = forecasts[
        forecasts["station_id"].ne("")
        & forecasts["forecast_date"].notna()
        & forecasts["run_timestamp_utc"].notna()
        & forecasts["parameter"].isin(TARGET_PARAMETERS)
        & forecasts["prognose_kontext"].notna()
    ].copy()
    for feature in FEATURE_CANDIDATES:
        if feature in forecasts:
            forecasts[feature] = pd.to_numeric(forecasts[feature], errors="coerce")
    forecasts = forecasts.sort_values("run_timestamp_utc", kind="stable")
    forecasts = forecasts.drop_duplicates(
        ["run_timestamp_utc", "forecast_date", "station_id", "parameter"], keep="last"
    ).reset_index(drop=True)
    if forecasts.empty:
        raise RuntimeError("In den Kontextvarianten wurden keine gueltigen Stationsprognosen fuer TTT/TX/TN gefunden.")
    return forecasts


def load_dwd_truth(comparison_dir: Path, today: date, required_months: set[str]) -> pd.DataFrame:
    all_files = sorted(comparison_dir.glob("dwd_modellvergleich_*.csv.gz")) if comparison_dir.is_dir() else []
    files = [
        path for path in all_files
        if (match := re.search(r"(\d{4}-\d{2})", path.name))
        and match.group(1) in required_months
    ]
    if not all_files:
        raise FileNotFoundError(f"Keine DWD-Modellvergleichsarchive in {comparison_dir} gefunden.")
    if not files:
        log("HINWEIS: Fuer die Prognosemonate liegen noch keine DWD-Vergleichsarchive vor.")
        return pd.DataFrame(columns=["station_id", "forecast_date", "parameter", "observation_dwd", "observation_rows", "observation_spread"])

    frames: list[pd.DataFrame] = []
    for path in files:
        try:
            frame = read_selected(path, REQUIRED_OBS_COLUMNS, delimiter=None)
        except Exception as exc:
            log(f"WARNUNG: DWD-Vergleich {path.name} uebersprungen: {exc}")
            continue
        frame["record_type"] = frame["record_type"].astype(str).str.strip().str.lower()
        frame = frame[frame["record_type"].eq("station")].copy()
        frame["station_id"] = frame["station_id"].map(normalize_station_id)
        frame["parameter"] = frame["parameter"].astype(str).str.strip().str.upper()
        frame["forecast_date"] = pd.to_datetime(frame["datum"], errors="coerce").dt.strftime("%Y-%m-%d")
        frame["observation_dwd"] = pd.to_numeric(frame["messwert_dwd"], errors="coerce")
        frame = frame[
            frame["station_id"].ne("")
            & frame["forecast_date"].notna()
            & frame["parameter"].isin(TARGET_PARAMETERS)
            & frame["observation_dwd"].notna()
        ].copy()
        if not frame.empty:
            frames.append(frame[["station_id", "forecast_date", "parameter", "observation_dwd"]])
            log(f"DWD-Istwerte: {path.name} – {len(frame):,} Vergleichszeilen")

    if not frames:
        return pd.DataFrame(columns=["station_id", "forecast_date", "parameter", "observation_dwd", "observation_rows", "observation_spread"])

    truth = pd.concat(frames, ignore_index=True)
    # Ein DWD-Istwert wird im Modellvergleich mehrfach (je Modell) gefuehrt.
    # Median fasst diese identischen Referenzwerte zusammen und verhindert
    # eine kuenstliche Vervielfachung der Trainingsstichprobe.
    truth = truth.groupby(["station_id", "forecast_date", "parameter"], as_index=False).agg(
        observation_dwd=("observation_dwd", "median"),
        observation_rows=("observation_dwd", "size"),
        observation_spread=("observation_dwd", lambda values: float(values.max() - values.min())),
    )
    # Der laufende Tag ist kein abgeschlossener Verifikationstag.
    truth["_date"] = pd.to_datetime(truth["forecast_date"], errors="coerce").dt.date
    truth = truth[truth["_date"] < today].drop(columns="_date").copy()
    return truth


def load_baseline_archives(baseline_dir: Path, context_forecasts: pd.DataFrame) -> pd.DataFrame:
    if not baseline_dir.is_dir():
        log(f"HINWEIS: JONAS-Baselineverzeichnis fehlt: {baseline_dir}")
        return pd.DataFrame(columns=["station_id", "forecast_date", "parameter", "baseline_run_timestamp_utc", "prognose_baseline"])

    # Die bestehenden JONAS-Archive sind nach Ausfuehrungsmonat abgelegt.
    months = sorted(context_forecasts["run_timestamp_utc"].dt.strftime("%Y-%m").unique())
    files = [baseline_dir / f"jonas_forecast_archive_{month}.csv.gz" for month in months]
    frames: list[pd.DataFrame] = []
    baseline_required = set(REQUIRED_BASE_COLUMNS)
    for path in files:
        if not path.is_file():
            continue
        try:
            frame = read_selected(path, baseline_required, delimiter=";")
        except Exception as exc:
            log(f"WARNUNG: JONAS-Baseline {path.name} uebersprungen: {exc}")
            continue
        frame["record_type"] = frame["record_type"].astype(str).str.strip().str.lower()
        frame = frame[frame["record_type"].eq("station")].copy()
        frame["station_id"] = frame["station_id"].map(normalize_station_id)
        frame["parameter"] = frame["parameter"].astype(str).str.strip().str.upper()
        frame["forecast_date"] = pd.to_datetime(frame["forecast_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        frame["baseline_run_timestamp_utc"] = parse_utc(frame["run_timestamp_utc"])
        frame["prognose_baseline"] = pd.to_numeric(frame["prognose_jonas"], errors="coerce")
        frame = frame[
            frame["station_id"].ne("") & frame["forecast_date"].notna()
            & frame["baseline_run_timestamp_utc"].notna()
            & frame["parameter"].isin(TARGET_PARAMETERS)
            & frame["prognose_baseline"].notna()
        ]
        if not frame.empty:
            frames.append(frame[["station_id", "forecast_date", "parameter", "baseline_run_timestamp_utc", "prognose_baseline"]])
            log(f"JONAS-Baseline: {path.name} – {len(frame):,} Stationsprognosen")

    if not frames:
        log("HINWEIS: Keine passenden bestehenden JONAS-Baselinearchive verfuegbar.")
        return pd.DataFrame(columns=["station_id", "forecast_date", "parameter", "baseline_run_timestamp_utc", "prognose_baseline"])

    baseline = pd.concat(frames, ignore_index=True)
    return baseline.drop_duplicates(
        ["station_id", "forecast_date", "parameter", "baseline_run_timestamp_utc"], keep="last"
    ).sort_values("baseline_run_timestamp_utc", kind="stable").reset_index(drop=True)


def match_baseline(forecasts: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Ordnet jeder Kontextprognose den zeitlich juengsten JONAS-Lauf zu.

    forecasts kann bereits leere Platzhalterspalten fuer die Baseline enthalten
    (wie im Fallback-Pfad von run_analysis). Diese muessen vor merge_asof
    entfernt werden, sonst erzeugt pandas _x/_y-Suffixe und die erwarteten
    Baseline-Spalten sind anschliessend nicht mehr unter ihrem Originalnamen
    verfuegbar.
    """
    result = forecasts.copy()
    if baseline.empty:
        result["baseline_run_timestamp_utc"] = pd.NaT
        result["prognose_baseline"] = np.nan
        result["baseline_age_hours"] = np.nan
        return result

    join_keys = ["station_id", "forecast_date", "parameter"]
    required_right = join_keys + ["baseline_run_timestamp_utc", "prognose_baseline"]
    missing = set(required_right) - set(baseline.columns)
    if missing:
        raise ValueError(f"Baseline-Daten fehlen erforderliche Spalten: {sorted(missing)}")
    for key in join_keys:
        if key not in result.columns:
            raise ValueError(f"Kontextprognosen enthalten keinen Baseline-Schluessel: {key}")

    # Nur die fuer das Matching benoetigten Spalten rechts verwenden und
    # etwaige gleichnamige Platzhalter links entfernen.
    left = result.drop(
        columns=[name for name in ("baseline_run_timestamp_utc", "prognose_baseline", "baseline_age_hours") if name in result.columns]
    ).copy()
    right = baseline[required_right].copy()
    left["run_timestamp_utc"] = pd.to_datetime(left["run_timestamp_utc"], utc=True, errors="coerce")
    right["baseline_run_timestamp_utc"] = pd.to_datetime(
        right["baseline_run_timestamp_utc"], utc=True, errors="coerce"
    )
    left = left.dropna(subset=["run_timestamp_utc"])
    right = right.dropna(subset=["baseline_run_timestamp_utc", "prognose_baseline"])
    for key in join_keys:
        left[key] = left[key].astype(str)
        right[key] = right[key].astype(str)

    left = left.sort_values("run_timestamp_utc", kind="stable")
    right = right.sort_values("baseline_run_timestamp_utc", kind="stable")
    matched = pd.merge_asof(
        left,
        right,
        left_on="run_timestamp_utc",
        right_on="baseline_run_timestamp_utc",
        by=join_keys,
        direction="backward",
        tolerance=pd.Timedelta(hours=MAX_BASELINE_AGE_HOURS),
        allow_exact_matches=True,
    )
    matched["baseline_age_hours"] = (
        matched["run_timestamp_utc"] - matched["baseline_run_timestamp_utc"]
    ).dt.total_seconds() / 3600.0
    return matched.sort_values(
        ["run_timestamp_utc", "forecast_date", "station_id", "parameter"], kind="stable"
    ).reset_index(drop=True)


def add_lead_bucket(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "vorlauf_stunden" in result.columns:
        lead = pd.to_numeric(result["vorlauf_stunden"], errors="coerce")
    else:
        lead = pd.Series(np.nan, index=result.index, dtype="float64")
    # Fallback: Prognoseziel ist der lokale Tagesmittelpunkt (12:00 Europe/Berlin).
    missing = lead.isna()
    if missing.any():
        target_dates = pd.to_datetime(result.loc[missing, "forecast_date"], errors="coerce")
        # Berlin ist im Dezember UTC+1, in Sommermonaten UTC+2. Der UTC-Offset
        # wird deshalb aus einer timezone-aware lokalen Datumsmitte ermittelt.
        local_mid = target_dates.dt.tz_localize("Europe/Berlin") + pd.Timedelta(hours=12)
        issue = result.loc[missing, "run_timestamp_utc"]
        lead.loc[missing] = (local_mid.dt.tz_convert("UTC").reset_index(drop=True).values - issue.values) / np.timedelta64(1, "h")
    result["verification_lead_hours"] = lead
    bins = [-0.001, 48.0, 120.0, 168.0, 240.0, np.inf]
    labels = ["0-48h", "48-120h", "120-168h", "168-240h", ">240h"]
    result["lead_bucket"] = pd.cut(result["verification_lead_hours"], bins=bins, labels=labels, right=False).astype("string")
    return result


def make_skill_report(samples: pd.DataFrame) -> pd.DataFrame:
    columns = ["parameter", "lead_bucket", "samples", "run_cycles", "forecast_dates",
               "baseline_mae_c", "context_mae_c", "mae_change_c", "baseline_rmse_c",
               "context_rmse_c", "baseline_bias_c", "context_bias_c"]
    if samples.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    paired = samples.dropna(subset=["prognose_baseline", "prognose_kontext", "observation_dwd"]).copy()
    for (parameter, bucket), group in paired.groupby(["parameter", "lead_bucket"], dropna=False, sort=True):
        base_error = group["prognose_baseline"] - group["observation_dwd"]
        context_error = group["prognose_kontext"] - group["observation_dwd"]
        rows.append({
            "parameter": parameter,
            "lead_bucket": str(bucket),
            "samples": int(len(group)),
            "run_cycles": int(group["run_timestamp_utc"].nunique()),
            "forecast_dates": int(group["forecast_date"].nunique()),
            "baseline_mae_c": float(base_error.abs().mean()),
            "context_mae_c": float(context_error.abs().mean()),
            "mae_change_c": float(context_error.abs().mean() - base_error.abs().mean()),
            "baseline_rmse_c": float(np.sqrt(np.mean(np.square(base_error)))),
            "context_rmse_c": float(np.sqrt(np.mean(np.square(context_error)))),
            "baseline_bias_c": float(base_error.mean()),
            "context_bias_c": float(context_error.mean()),
        })
    return pd.DataFrame(rows, columns=columns)


def rank_correlation(x: pd.Series, y: pd.Series) -> float:
    valid = x.notna() & y.notna()
    if int(valid.sum()) < 20:
        return np.nan
    xr = x[valid].rank(method="average").to_numpy(dtype=float)
    yr = y[valid].rank(method="average").to_numpy(dtype=float)
    if np.std(xr) < 1e-12 or np.std(yr) < 1e-12:
        return np.nan
    return float(np.corrcoef(xr, yr)[0, 1])


def make_feature_report(samples: pd.DataFrame) -> pd.DataFrame:
    columns = ["parameter", "lead_bucket", "feature", "samples", "coverage_pct",
               "spearman_with_baseline_error", "spearman_with_context_error"]
    if samples.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for (parameter, bucket), group in samples.groupby(["parameter", "lead_bucket"], dropna=False, sort=True):
        for feature in FEATURE_CANDIDATES:
            if feature not in group:
                continue
            values = pd.to_numeric(group[feature], errors="coerce")
            base_error = group["observation_dwd"] - group["prognose_baseline"]
            context_error = group["observation_dwd"] - group["prognose_kontext"]
            paired_base = values.notna() & base_error.notna()
            paired_context = values.notna() & context_error.notna()
            count = int(paired_base.sum())
            if count < 20 and int(paired_context.sum()) < 20:
                continue
            rows.append({
                "parameter": parameter,
                "lead_bucket": str(bucket),
                "feature": feature,
                "samples": count,
                "coverage_pct": round(100.0 * count / max(len(group), 1), 2),
                "spearman_with_baseline_error": rank_correlation(values, base_error),
                "spearman_with_context_error": rank_correlation(values, context_error),
            })
    return pd.DataFrame(rows, columns=columns)


def fit_ridge(train: pd.DataFrame, test: pd.DataFrame, features: list[str], target: str) -> tuple[dict[str, Any] | None, dict[str, float]]:
    usable: list[str] = []
    medians: dict[str, float] = {}
    centers: dict[str, float] = {}
    scales: dict[str, float] = {}
    for feature in features:
        train_values = pd.to_numeric(train[feature], errors="coerce")
        coverage = float(train_values.notna().mean())
        if coverage < 0.80:
            continue
        median = float(train_values.median())
        filled = train_values.fillna(median).to_numpy(dtype=float)
        scale = float(np.nanmedian(np.abs(filled - np.nanmedian(filled))) * 1.4826)
        if not math.isfinite(scale) or scale < 1e-6:
            scale = float(np.std(filled))
        if not math.isfinite(scale) or scale < 1e-6:
            continue
        usable.append(feature)
        medians[feature] = median
        centers[feature] = median
        scales[feature] = scale

    if not usable:
        return None, {"mae_before": np.nan, "mae_after": np.nan}

    x_train = np.column_stack([
        (pd.to_numeric(train[feature], errors="coerce").fillna(medians[feature]).to_numpy(dtype=float) - centers[feature]) / scales[feature]
        for feature in usable
    ])
    x_test = np.column_stack([
        (pd.to_numeric(test[feature], errors="coerce").fillna(medians[feature]).to_numpy(dtype=float) - centers[feature]) / scales[feature]
        for feature in usable
    ])
    y_train = pd.to_numeric(train[target], errors="coerce").to_numpy(dtype=float)
    y_test = pd.to_numeric(test[target], errors="coerce").to_numpy(dtype=float)
    valid_train = np.isfinite(y_train) & np.isfinite(x_train).all(axis=1)
    valid_test = np.isfinite(y_test) & np.isfinite(x_test).all(axis=1)
    if int(valid_train.sum()) < MIN_TRAIN_ROWS or int(valid_test.sum()) < MIN_TEST_ROWS:
        return None, {"mae_before": np.nan, "mae_after": np.nan}

    x_fit = np.column_stack([np.ones(int(valid_train.sum())), x_train[valid_train]])
    y_fit = y_train[valid_train]
    penalty = np.eye(x_fit.shape[1], dtype=float) * RIDGE_ALPHA
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(x_fit.T @ x_fit + penalty, x_fit.T @ y_fit)

    x_eval = np.column_stack([np.ones(int(valid_test.sum())), x_test[valid_test]])
    predictions = x_eval @ coefficients
    y_eval = y_test[valid_test]
    mae_before = float(np.mean(np.abs(y_eval)))
    mae_after = float(np.mean(np.abs(y_eval - predictions)))

    model = {
        "features": usable,
        "intercept": float(coefficients[0]),
        "coefficients": {feature: float(value) for feature, value in zip(usable, coefficients[1:])},
        "imputation_medians": medians,
        "centers": centers,
        "scales": scales,
        "ridge_alpha": RIDGE_ALPHA,
        "train_rows": int(valid_train.sum()),
        "test_rows": int(valid_test.sum()),
    }
    return model, {"mae_before": mae_before, "mae_after": mae_after}


def build_learning_candidates(samples: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "insufficient_data",
        "minimums": {
            "rows_per_parameter_horizon": MIN_MODEL_ROWS,
            "distinct_target_days": MIN_TARGET_DAYS,
            "distinct_forecast_cycles": MIN_CYCLES,
            "training_rows": MIN_TRAIN_ROWS,
            "holdout_rows": MIN_TEST_ROWS,
        },
        "models": [],
        "note": "Kandidaten werden nur nach chronologischem Holdout-Test und messbarer Verbesserung ausgegeben; nichts wird automatisch in JONAS aktiviert.",
    }
    paired = samples.dropna(subset=["observation_dwd", "prognose_baseline"]).copy()
    if paired.empty:
        result["reason"] = "Noch keine verifizierten Prognosen mit passender bestehender JONAS-Baseline."
        return result

    for (parameter, bucket), group in paired.groupby(["parameter", "lead_bucket"], dropna=False, sort=True):
        group = group.dropna(subset=["forecast_date", "run_timestamp_utc"]).copy()
        target_days = sorted(group["forecast_date"].astype(str).unique())
        cycles = sorted(group["run_timestamp_utc"].dropna().unique())
        if len(group) < MIN_MODEL_ROWS or len(target_days) < MIN_TARGET_DAYS or len(cycles) < MIN_CYCLES:
            continue

        # Strikter zeitlicher Split nach Zieltag: Alle Stationen und Modelllaeufe
        # desselben Verifikationstags liegen gemeinsam im Train- oder Testteil.
        holdout_days = max(3, int(math.ceil(len(target_days) * 0.20)))
        holdout_days = min(holdout_days, len(target_days) - 5)
        test_days = set(target_days[-holdout_days:])
        train = group[~group["forecast_date"].astype(str).isin(test_days)].copy()
        test = group[group["forecast_date"].astype(str).isin(test_days)].copy()
        if train["run_timestamp_utc"].nunique() < MIN_CYCLES - 2:
            continue
        if len(train) < MIN_TRAIN_ROWS or len(test) < MIN_TEST_ROWS:
            continue

        target = "_baseline_residual"
        group[target] = group["observation_dwd"] - group["prognose_baseline"]
        train[target] = train["observation_dwd"] - train["prognose_baseline"]
        test[target] = test["observation_dwd"] - test["prognose_baseline"]

        # Feature-Auswahl ausschliesslich im Trainingszeitraum.
        ranked: list[tuple[float, str]] = []
        for feature in FEATURE_CANDIDATES:
            if feature not in train:
                continue
            values = pd.to_numeric(train[feature], errors="coerce")
            if values.notna().mean() < 0.80:
                continue
            correlation = rank_correlation(values, train[target])
            if math.isfinite(correlation):
                ranked.append((abs(correlation), feature))
        selected = [feature for _score, feature in sorted(ranked, reverse=True)[:MAX_SELECTED_FEATURES]]
        if len(selected) < 2:
            continue

        candidate, metrics = fit_ridge(train, test, selected, target)
        if candidate is None:
            continue
        improvement_c = metrics["mae_before"] - metrics["mae_after"]
        improvement_pct = 100.0 * improvement_c / max(metrics["mae_before"], 1e-9)
        validated = (
            improvement_c >= MIN_VALIDATION_IMPROVEMENT_C
            and improvement_pct >= MIN_VALIDATION_IMPROVEMENT_PCT
        )
        deployment_candidate = None
        if validated:
            # Erst nach bestandenem zeitlichen Holdout wird das finale
            # Kandidatenmodell auf allen verfuegbaren Verifikationsdaten neu fit gemacht.
            deployment_candidate, _full_metrics = fit_ridge(group, group, selected, target)
        record = {
            "parameter": parameter,
            "lead_bucket": str(bucket),
            "samples": int(len(group)),
            "train_target_days": sorted(train["forecast_date"].astype(str).unique()),
            "holdout_target_days": sorted(test["forecast_date"].astype(str).unique()),
            "train_run_cycles": int(train["run_timestamp_utc"].nunique()),
            "holdout_run_cycles": int(test["run_timestamp_utc"].nunique()),
            "holdout_baseline_mae_c": metrics["mae_before"],
            "holdout_corrected_mae_c": metrics["mae_after"],
            "holdout_improvement_c": improvement_c,
            "holdout_improvement_pct": improvement_pct,
            "validated": bool(validated),
            "candidate_model": deployment_candidate,
            "selected_features": selected,
        }
        result["models"].append(record)

    if result["models"]:
        result["status"] = "validated_candidates" if any(m["validated"] for m in result["models"]) else "no_improvement"
    else:
        result["reason"] = (
            "Die Mindestbasis fuer unabhaengige zeitliche Validierung ist noch nicht erreicht. "
            "Es wird bewusst keine Korrektur trainiert."
        )
    return result


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        frame.to_csv(
            temporary, index=False, sep=";", encoding="utf-8-sig",
            compression="gzip", float_format="%.5f", lineterminator="\n",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_analysis(repo_root: Path | None = None, now_utc: datetime | None = None) -> dict[str, Any]:
    root = (repo_root or REPO_ROOT).resolve()
    jonas_dir = root / "analysis" / "jonas"
    context_dir = jonas_dir / "output" / "context_variant"
    baseline_dir = jonas_dir / "output" / "forecast_archive"
    comparison_dir = root / "analysis" / "dwd" / "model_comparison" / "output"
    output_dir = jonas_dir / "output" / "context_verification"
    now_utc = now_utc or datetime.now(timezone.utc).replace(microsecond=0)
    today_local = now_utc.astimezone(__import__("zoneinfo").ZoneInfo("Europe/Berlin")).date()

    files = find_context_files(context_dir)
    log(f"Archivierte Kontextlaeufe: {len(files)}")
    forecasts = load_context_forecasts(files)
    log(f"Kontextprognosen: {len(forecasts):,} Stations-/Tag-/Parameterdatensaetze, {forecasts['station_id'].nunique()} Stationen.")

    # Primaer exakte Same-Cycle-Baseline aus der Kontextvariante verwenden.
    # Nur alte Kontextarchive ohne diese Spalte greifen ersatzweise auf ein
    # zeitlich passendes vorhandenes JONAS-Archiv zurueck.
    forecasts = forecasts.copy()
    forecasts["_verification_row_id"] = np.arange(len(forecasts), dtype=np.int64)
    forecasts["prognose_baseline"] = forecasts["prognose_baseline_same_cycle"]
    forecasts["baseline_run_timestamp_utc"] = forecasts["run_timestamp_utc"].where(
        forecasts["prognose_baseline"].notna()
    )
    same_cycle_matches = int(forecasts["prognose_baseline"].notna().sum())
    missing_baseline = forecasts["prognose_baseline"].isna()
    if missing_baseline.any():
        fallback_input = forecasts.loc[missing_baseline].copy()
        baseline = load_baseline_archives(baseline_dir, fallback_input)
        if not baseline.empty:
            fallback = match_baseline(fallback_input, baseline)
            fallback = fallback.set_index("_verification_row_id")
            fallback_values = fallback["prognose_baseline"]
            fallback_times = fallback["baseline_run_timestamp_utc"]
            mapped_values = forecasts["_verification_row_id"].map(fallback_values)
            mapped_times = forecasts["_verification_row_id"].map(fallback_times)
            forecasts["prognose_baseline"] = forecasts["prognose_baseline"].fillna(mapped_values)
            forecasts["baseline_run_timestamp_utc"] = forecasts["baseline_run_timestamp_utc"].fillna(mapped_times)
    forecasts = forecasts.drop(columns=["_verification_row_id"])
    baseline_matches = int(forecasts["prognose_baseline"].notna().sum())
    fallback_matches = baseline_matches - same_cycle_matches
    log(
        f"Baseline-Zuordnungen: {baseline_matches:,}/{len(forecasts):,} "
        f"(Same-Cycle {same_cycle_matches:,}; aeltere JONAS-Archive {fallback_matches:,})."
    )

    required_truth_months = set(pd.to_datetime(forecasts["forecast_date"], errors="coerce").dropna().dt.strftime("%Y-%m"))
    truth = load_dwd_truth(comparison_dir, today_local, required_truth_months)
    log(f"Abgeschlossene DWD-Istwertkombinationen: {len(truth):,}")
    samples = forecasts.merge(
        truth,
        on=["station_id", "forecast_date", "parameter"],
        how="left",
        validate="many_to_one",
    )
    samples = add_lead_bucket(samples)
    verified = samples[samples["observation_dwd"].notna()].copy()
    pending = samples[samples["observation_dwd"].isna()].copy()
    verified["baseline_error_c"] = verified["prognose_baseline"] - verified["observation_dwd"]
    verified["context_error_c"] = verified["prognose_kontext"] - verified["observation_dwd"]
    verified["baseline_abs_error_c"] = verified["baseline_error_c"].abs()
    verified["context_abs_error_c"] = verified["context_error_c"].abs()

    log(f"Verifizierbar: {len(verified):,}; noch offen: {len(pending):,}")
    skill = make_skill_report(verified)
    feature_report = make_feature_report(verified)
    learning = build_learning_candidates(verified)

    output_dir.mkdir(parents=True, exist_ok=True)
    verified_path = output_dir / "verified_samples.csv.gz"
    pending_path = output_dir / "pending_samples.csv.gz"
    skill_path = output_dir / "skill_by_horizon.csv"
    feature_path = output_dir / "feature_correlations.csv"
    learning_path = output_dir / "learning_candidates.json"
    summary_path = output_dir / "summary.json"

    write_frame(verified, verified_path)
    write_frame(pending, pending_path)
    skill.to_csv(skill_path, index=False, sep=";", encoding="utf-8-sig", float_format="%.5f")
    feature_report.to_csv(feature_path, index=False, sep=";", encoding="utf-8-sig", float_format="%.5f")
    learning_path.write_text(json.dumps(learning, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    summary = {
        "created_utc": now_utc.isoformat(timespec="seconds"),
        "context_variant_files": [path.name for path in files],
        "context_forecast_rows": int(len(forecasts)),
        "context_stations": int(forecasts["station_id"].nunique()),
        "baseline_matches": baseline_matches,
        "same_cycle_baseline_matches": same_cycle_matches,
        "fallback_baseline_matches": fallback_matches,
        "verified_rows": int(len(verified)),
        "verified_station_count": int(verified["station_id"].nunique()) if not verified.empty else 0,
        "verified_target_days": int(verified["forecast_date"].nunique()) if not verified.empty else 0,
        "verified_issue_cycles": int(verified["run_timestamp_utc"].nunique()) if not verified.empty else 0,
        "pending_rows": int(len(pending)),
        "pending_target_days": int(pending["forecast_date"].nunique()) if not pending.empty else 0,
        "feature_columns_available": [feature for feature in FEATURE_CANDIDATES if feature in forecasts],
        "training_status": learning["status"],
        "training_models": len(learning.get("models", [])),
        "output_files": {
            "verified_samples": verified_path.name,
            "pending_samples": pending_path.name,
            "skill_by_horizon": skill_path.name,
            "feature_correlations": feature_path.name,
            "learning_candidates": learning_path.name,
        },
        "important_note": (
            "Es werden nur nachtraeglich verifizierte Zieltage verwendet. "
            "Modelle werden nur bei ausreichender Zahl unabhaengiger Zieltage und "
            "einem chronologischen Holdout-Vorteil ausgegeben; automatische Aktivierung erfolgt nicht."
        ),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    log("\n" + "=" * 68)
    log("JONAS-KONTEXTVERIFIKATION ABGESCHLOSSEN")
    log(f"Prognosen gesamt:          {len(forecasts):,}")
    log(f"Davon bereits verifiziert: {len(verified):,}")
    log(f"Noch nicht verifiziert:    {len(pending):,}")
    log(f"Baseline-Zuordnungen:      {baseline_matches:,}")
    log(f"Lernstatus:                {learning['status']}")
    log(f"Ausgabe:                   {output_dir.relative_to(root)}")
    log("=" * 68)
    return summary


def run_self_test() -> None:
    """Netzwerkfreier Selbsttest fuer Matching, Messwertaggregation und Lernen."""
    import pandas.testing as pdt

    # Mehrfach gefuehrte Modellvergleichs-Istwerte werden je Station/Tag/Parameter
    # zu genau einer Referenz zusammengefasst.
    raw_truth = pd.DataFrame({
        "station_id": ["123", "00123", "123", "456"],
        "forecast_date": ["2026-01-01", "2026-01-01", "2026-01-01", "2026-01-01"],
        "parameter": ["TX", "TX", "TX", "TN"],
        "observation_dwd": [5.0, 5.0, 5.0, -2.0],
    })
    raw_truth["station_id"] = raw_truth["station_id"].map(normalize_station_id)
    agg = raw_truth.groupby(["station_id", "forecast_date", "parameter"], as_index=False).agg(
        value=("observation_dwd", "median"), count=("observation_dwd", "size")
    )
    assert len(agg) == 2
    assert float(agg.loc[agg["parameter"].eq("TX"), "value"].iloc[0]) == 5.0
    assert int(agg.loc[agg["parameter"].eq("TX"), "count"].iloc[0]) == 3

    base = pd.DataFrame({
        "station_id": ["00123", "00123"],
        "forecast_date": ["2026-01-02", "2026-01-02"],
        "parameter": ["TX", "TX"],
        "baseline_run_timestamp_utc": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T06:00:00Z"], utc=True),
        "prognose_baseline": [4.0, 5.0],
    })
    forecasts = pd.DataFrame({
        "station_id": ["00123"], "forecast_date": ["2026-01-02"], "parameter": ["TX"],
        "run_timestamp_utc": pd.to_datetime(["2026-01-01T08:00:00Z"], utc=True),
        "prognose_kontext": [5.2], "vorlauf_stunden": [36.0],
        # Diese beiden Platzhalterspalten sind im produktiven Fallback-Pfad
        # bereits vorhanden und hatten zuvor den KeyError ausgeloest.
        "baseline_run_timestamp_utc": pd.NaT,
        "prognose_baseline": np.nan,
    })
    matched = match_baseline(forecasts, base)
    assert float(matched["prognose_baseline"].iloc[0]) == 5.0
    assert float(matched["baseline_age_hours"].iloc[0]) == 2.0
    assert pd.Timestamp(matched["baseline_run_timestamp_utc"].iloc[0]) == pd.Timestamp("2026-01-01T06:00:00Z")
    assert add_lead_bucket(matched)["lead_bucket"].iloc[0] == "0-48h"

    same_cycle = forecasts.copy()
    same_cycle["prognose_baseline_same_cycle"] = 4.8
    same_cycle["prognose_baseline"] = same_cycle["prognose_baseline_same_cycle"]
    assert float(same_cycle["prognose_baseline"].iloc[0]) == 4.8

    # Synthetischer linearer Zusammenhang: Ridge muss auf Holdout besser sein.
    rng = np.random.default_rng(42)
    x = rng.normal(size=1600)
    y = 0.8 * x + rng.normal(0, 0.15, size=len(x))
    train = pd.DataFrame({"feature": x[:1200], "target": y[:1200]})
    test = pd.DataFrame({"feature": x[1200:], "target": y[1200:]})
    model, metrics = fit_ridge(train, test, ["feature"], "target")
    assert model is not None
    assert metrics["mae_after"] < metrics["mae_before"]

    log("Selbsttest erfolgreich: DWD-Referenzaggregation, zeitlich korrektes Baseline-Matching, Vorlaufgruppen und Ridge-Holdout.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JONAS-Kontextdaten verifizieren und Lernkandidaten testen.")
    parser.add_argument("--self-test", action="store_true", help="Netzwerkfreien Selbsttest ausfuehren.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
    else:
        run_analysis()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FEHLER: {exc}")
        raise
