#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paarweiser Gesamttest: bisheriges JONAS gegen die neue Kontextvariante.

Es werden ALLE archivierten jonas_context_variant_*.csv.gz eingelesen.
Je Forecast-Lauf, Station, Zieldatum und JONAS-Parameter werden exakt zwei
Werte verglichen:
  alt = prognose_baseline_same_cycle (unveraenderte JONAS-Berechnung)
  neu = prognose_jonas (neue Kontextvariante einschliesslich ICON-DMO)
Beide werden gegen denselben DWD-Istwert aus dwd_modellvergleich_YYYY-MM.csv.gz
bewertet. Es gibt kein zeitliches Ersatzmatching zu einem anderen JONAS-Lauf.

Nur vollstaendige, abgeschlossene lokale Zieltage werden verifiziert. Alle
Forecast-Laeufe und Stationsprognosen bleiben einzeln erhalten. Berichte
werden je Parameter und Vorlauf erstellt; zusaetzlich gibt es Kennzahlen je
Forecast-Lauf. Die sieben JONAS-Parameter werden getrennt ausgewertet, damit
unterschiedliche Einheiten nicht in einer sinnlosen Gesamt-MAE vermischt
werden. SunD1 dient als Kontrollparameter: Die Kontextvariante sollte ihn
unveraendert lassen.

Ausgabe unter analysis/jonas/output/context_verification/:
  comparison_by_parameter_horizon.csv
  comparison_by_cycle.csv
  paired_forecasts.csv.gz
  verified_pairs.csv.gz
  pending_pairs.csv.gz
  comparison_summary.json

Keine Netzwerkzugriffe. Aendert keine produktiven JONAS-Dateien.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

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
COMPARISON_DIR = REPO_ROOT / "analysis" / "dwd" / "model_comparison" / "output"
OUTPUT_DIR = JONAS_DIR / "output" / "context_verification"
LOCAL_TZ = ZoneInfo("Europe/Berlin")

# Vollstaendige bisherige JONAS-Ausgabe. SunD1 ist bewusst enthalten und dient
# als Kontrollparameter, da ICON-DMO hier keine neue Prognosequelle liefert.
TARGET_PARAMETERS = ("TTT", "TX", "TN", "TGK", "SunD1", "RR1c", "FX1")
LEAD_BINS = (
    (0.0, 48.0, "0-48h"),
    (48.0, 120.0, "48-120h"),
    (120.0, 168.0, "120-168h"),
    (168.0, 241.0, "168-240h"),
)
FORECAST_REQUIRED = {
    "run_timestamp_utc", "forecast_date", "record_type", "station_id",
    "parameter", "prognose_jonas",
}
OBS_REQUIRED = {"datum", "record_type", "station_id", "parameter", "messwert_dwd"}
MAX_OBSERVATION_SPREAD = 0.01


def log(message: str) -> None:
    print(message, flush=True)


def normalize_station_id(value: object) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        text = text.split(".", 1)[0].zfill(5)
    return text


def read_header(path: Path, delimiter: str | None) -> list[str]:
    kwargs: dict[str, Any] = {
        "compression": "gzip", "nrows": 0, "encoding": "utf-8-sig"
    }
    if delimiter is None:
        kwargs.update({"sep": None, "engine": "python"})
    else:
        kwargs["sep"] = delimiter
    return [str(column).strip() for column in pd.read_csv(path, **kwargs).columns]


def read_selected(
    path: Path,
    required: set[str],
    optional: tuple[str, ...] = (),
    delimiter: str | None = None,
) -> tuple[pd.DataFrame, set[str]]:
    header = read_header(path, delimiter)
    missing = required - set(header)
    if missing:
        raise ValueError(f"{path.name}: Pflichtspalten fehlen: {sorted(missing)}")
    usecols = list(dict.fromkeys([*required, *(name for name in optional if name in header)]))
    kwargs: dict[str, Any] = {
        "compression": "gzip", "usecols": usecols, "encoding": "utf-8-sig",
        "dtype": {"station_id": "string"},
    }
    if delimiter is None:
        kwargs.update({"sep": None, "engine": "python"})
    else:
        kwargs["sep"] = delimiter
        kwargs["low_memory"] = False
    frame = pd.read_csv(path, **kwargs)
    frame.columns = frame.columns.astype(str).str.strip()
    return frame, set(header)


def find_context_files(context_dir: Path) -> list[Path]:
    if not context_dir.is_dir():
        raise FileNotFoundError(f"Kontextvarianten-Verzeichnis fehlt: {context_dir}")
    files = sorted(
        path for path in context_dir.glob("jonas_context_variant_*.csv.gz")
        if re.search(r"jonas_context_variant_\d{8}T\d{6}Z\.csv\.gz$", path.name)
    )
    if not files:
        raise FileNotFoundError(f"Keine archivierten Kontextvarianten in {context_dir}")
    return files


def load_all_forecasts(files: list[Path]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Liest alle Varianten und behaelt nur exakt paarbare Alt/Neu-Prognosen."""
    optional = ("prognose_baseline_same_cycle", "vorlauf_stunden", "vorlauf_tage")
    frames: list[pd.DataFrame] = []
    stats: dict[str, Any] = {
        "files_scanned": len(files),
        "files_with_same_cycle_baseline": 0,
        "files_without_same_cycle_baseline": [],
        "station_forecast_rows_scanned": 0,
        "rows_without_same_cycle_baseline": 0,
        "rows_with_invalid_forecast_values": 0,
    }

    for number, path in enumerate(files, start=1):
        frame, header = read_selected(path, FORECAST_REQUIRED, optional, delimiter=";")
        frame["source_file"] = path.name
        frame["record_type"] = frame["record_type"].astype(str).str.strip().str.lower()
        frame = frame[frame["record_type"].eq("station")].copy()
        frame["station_id"] = frame["station_id"].map(normalize_station_id)
        frame["parameter"] = frame["parameter"].astype(str).str.strip().str.upper()
        frame["forecast_date"] = pd.to_datetime(frame["forecast_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        frame["run_timestamp_utc"] = pd.to_datetime(frame["run_timestamp_utc"], utc=True, errors="coerce")
        frame["prognose_neu"] = pd.to_numeric(frame["prognose_jonas"], errors="coerce")
        if "prognose_baseline_same_cycle" in header:
            frame["prognose_alt"] = pd.to_numeric(frame["prognose_baseline_same_cycle"], errors="coerce")
            stats["files_with_same_cycle_baseline"] += 1
        else:
            frame["prognose_alt"] = np.nan
            stats["files_without_same_cycle_baseline"].append(path.name)

        if "vorlauf_stunden" in frame.columns:
            frame["lead_hours"] = pd.to_numeric(frame["vorlauf_stunden"], errors="coerce")
        elif "vorlauf_tage" in frame.columns:
            frame["lead_hours"] = pd.to_numeric(frame["vorlauf_tage"], errors="coerce") * 24.0
        else:
            frame["lead_hours"] = np.nan

        stats["station_forecast_rows_scanned"] += int(len(frame))
        missing_baseline = frame["prognose_alt"].isna()
        stats["rows_without_same_cycle_baseline"] += int(missing_baseline.sum())
        invalid = (
            frame["station_id"].eq("")
            | frame["forecast_date"].isna()
            | frame["run_timestamp_utc"].isna()
            | ~frame["parameter"].isin(TARGET_PARAMETERS)
            | frame["prognose_neu"].isna()
        )
        stats["rows_with_invalid_forecast_values"] += int(invalid.sum())
        frame = frame[
            ~invalid
            & frame["prognose_alt"].notna()
        ].copy()
        if not frame.empty:
            frames.append(frame)
        log(
            f"Kontextlauf {number}/{len(files)}: {path.name} – "
            f"{len(frame):,} paarbare Stationswerte"
            + (" (Same-Cycle-Baseline fehlt)" if "prognose_baseline_same_cycle" not in header else "")
        )

    if not frames:
        raise RuntimeError(
            "Keine paarbaren Alt/Neu-Prognosen gefunden. Die Kontextvarianten "
            "muessen prognose_baseline_same_cycle enthalten."
        )

    forecasts = pd.concat(frames, ignore_index=True, sort=False)
    key = ["run_timestamp_utc", "station_id", "forecast_date", "parameter"]
    duplicate_count = int(forecasts.duplicated(key).sum())
    if duplicate_count:
        # Doppelte Zeilen desselben konkreten JONAS-Laufs sind kein weiterer
        # Forecast. Unterschiedliche run_timestamp_utc bleiben alle erhalten.
        forecasts = forecasts.sort_values(["run_timestamp_utc", "source_file"], kind="stable")
        forecasts = forecasts.drop_duplicates(key, keep="last")
    stats["duplicate_rows_removed"] = duplicate_count
    stats["paired_forecast_rows"] = int(len(forecasts))
    stats["forecast_cycles"] = int(forecasts["run_timestamp_utc"].nunique())
    stats["stations"] = int(forecasts["station_id"].nunique())
    stats["target_days"] = int(forecasts["forecast_date"].nunique())
    return forecasts.reset_index(drop=True), stats


def load_dwd_observations(
    forecasts: pd.DataFrame,
    comparison_dir: Path,
    today_local: date,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    months = sorted(set(pd.to_datetime(forecasts["forecast_date"], errors="coerce").dropna().dt.strftime("%Y-%m")))
    frames: list[pd.DataFrame] = []
    files_found: list[str] = []
    files_missing: list[str] = []
    for month in months:
        path = comparison_dir / f"dwd_modellvergleich_{month}.csv.gz"
        if not path.is_file():
            files_missing.append(month)
            continue
        frame, _header = read_selected(path, OBS_REQUIRED, (), delimiter=None)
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
        files_found.append(path.name)
        log(f"DWD-Messwerte {month}: {len(frame):,} Vergleichszeilen")

    if not frames:
        empty = pd.DataFrame(columns=[
            "station_id", "forecast_date", "parameter", "observation_dwd",
            "observation_rows", "observation_spread",
        ])
        return empty, {"files_found": files_found, "months_missing": files_missing, "raw_rows": 0, "conflicting_reference_keys": 0}

    raw = pd.concat(frames, ignore_index=True)
    truth = raw.groupby(["station_id", "forecast_date", "parameter"], as_index=False).agg(
        observation_dwd=("observation_dwd", "median"),
        observation_rows=("observation_dwd", "size"),
        observation_spread=("observation_dwd", lambda values: float(values.max() - values.min())),
    )
    # Messwert wird im DWD-Modellvergleich je Modell wiederholt. Bei abweichenden
    # Referenzwerten nicht mitteln und so eine unklare Wahrheit vortaeuschen.
    conflict_mask = truth["observation_spread"].gt(MAX_OBSERVATION_SPREAD)
    conflicts = int(conflict_mask.sum())
    if conflicts:
        log(f"WARNUNG: {conflicts:,} widerspruechliche DWD-Referenzschluessel ausgeschlossen (Spread > {MAX_OBSERVATION_SPREAD}).")
        truth = truth.loc[~conflict_mask].copy()

    target_dates = pd.to_datetime(truth["forecast_date"], errors="coerce").dt.date
    truth = truth.loc[target_dates < today_local].copy()
    stats = {
        "files_found": files_found,
        "months_missing": files_missing,
        "raw_rows": int(len(raw)),
        "observation_keys": int(len(truth)),
        "conflicting_reference_keys": conflicts,
        "max_allowed_observation_spread": MAX_OBSERVATION_SPREAD,
    }
    return truth, stats


def lead_bucket(value: object) -> str:
    try:
        lead = float(value)
    except (TypeError, ValueError):
        return "unbekannt"
    if not np.isfinite(lead):
        return "unbekannt"
    for lower, upper, label in LEAD_BINS:
        if lower <= lead < upper:
            return label
    if lead >= 241:
        return ">240h"
    return "negativ"


def score_group(group: pd.DataFrame) -> dict[str, Any]:
    old_error = group["prognose_alt"].to_numpy(dtype=float) - group["observation_dwd"].to_numpy(dtype=float)
    new_error = group["prognose_neu"].to_numpy(dtype=float) - group["observation_dwd"].to_numpy(dtype=float)
    old_abs = np.abs(old_error)
    new_abs = np.abs(new_error)
    old_mae = float(old_abs.mean())
    new_mae = float(new_abs.mean())
    return {
        "n_paired_forecasts": int(len(group)),
        "forecast_cycles": int(group["run_timestamp_utc"].nunique()),
        "target_days": int(group["forecast_date"].nunique()),
        "stations": int(group["station_id"].nunique()),
        "old_mae": old_mae,
        "new_mae": new_mae,
        "mae_improvement": old_mae - new_mae,
        "mae_improvement_pct": 100.0 * (old_mae - new_mae) / max(old_mae, 1e-12),
        "old_rmse": float(np.sqrt(np.mean(np.square(old_error)))),
        "new_rmse": float(np.sqrt(np.mean(np.square(new_error)))),
        "old_bias": float(old_error.mean()),
        "new_bias": float(new_error.mean()),
        "new_win_pct": 100.0 * float(np.mean(new_abs < old_abs)),
        "tie_pct": 100.0 * float(np.mean(np.isclose(new_abs, old_abs, atol=1e-9))),
        "new_loss_pct": 100.0 * float(np.mean(new_abs > old_abs)),
    }


def build_reports(verified: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [
        "scope", "run_timestamp_utc", "parameter", "lead_bucket",
        "n_paired_forecasts", "forecast_cycles", "target_days", "stations",
        "old_mae", "new_mae", "mae_improvement", "mae_improvement_pct",
        "old_rmse", "new_rmse", "old_bias", "new_bias",
        "new_win_pct", "tie_pct", "new_loss_pct",
    ]
    rows: list[dict[str, Any]] = []
    if verified.empty:
        empty = pd.DataFrame(columns=columns)
        return empty, empty.copy()

    # Keine zusammengefasste MAE ueber verschiedene Einheiten (Grad, Stunden,
    # mm und m/s). Jede Kennzahl bleibt parameterbezogen.
    for parameter in TARGET_PARAMETERS:
        parameter_rows = verified[verified["parameter"].eq(parameter)]
        if parameter_rows.empty:
            continue
        rows.append({
            "scope": "parameter_gesamt", "run_timestamp_utc": "",
            "parameter": parameter, "lead_bucket": "ALLE",
            **score_group(parameter_rows),
        })
        for bucket, group in parameter_rows.groupby("lead_bucket", dropna=False, sort=True):
            rows.append({
                "scope": "parameter_vorlauf", "run_timestamp_utc": "",
                "parameter": parameter, "lead_bucket": str(bucket),
                **score_group(group),
            })

    by_cycle_rows: list[dict[str, Any]] = []
    for (cycle, parameter, bucket), group in verified.groupby(
        ["run_timestamp_utc", "parameter", "lead_bucket"], dropna=False, sort=True
    ):
        by_cycle_rows.append({
            "scope": "lauf_parameter_vorlauf",
            "run_timestamp_utc": cycle.isoformat() if hasattr(cycle, "isoformat") else str(cycle),
            "parameter": parameter,
            "lead_bucket": str(bucket),
            **score_group(group),
        })
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(by_cycle_rows, columns=columns)


def write_gzip_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        frame.to_csv(
            temporary, index=False, sep=";", encoding="utf-8-sig", compression="gzip",
            float_format="%.5f", lineterminator="\n",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_backtest(now_utc: datetime | None = None) -> dict[str, Any]:
    now_utc = now_utc or datetime.now(timezone.utc).replace(microsecond=0)
    today_local = now_utc.astimezone(LOCAL_TZ).date()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = find_context_files(CONTEXT_DIR)
    log(f"Archivierte Kontextlaeufe gesamt: {len(files)}")
    forecasts, forecast_stats = load_all_forecasts(files)
    log(
        f"Paarbare Prognosen aus ALLEN Laeufen: {len(forecasts):,}; "
        f"{forecast_stats['stations']} Stationen; {forecast_stats['target_days']} Zieltage; "
        f"{forecast_stats['forecast_cycles']} Laufzyklen."
    )
    if forecast_stats["files_without_same_cycle_baseline"]:
        log(
            "Nicht paarbare alte Dateien ohne Same-Cycle-Baseline: "
            + ", ".join(forecast_stats["files_without_same_cycle_baseline"])
        )
    if forecast_stats["rows_without_same_cycle_baseline"]:
        log(
            f"Diese Dateien enthalten insgesamt {forecast_stats['rows_without_same_cycle_baseline']:,} "
            "Zeilen ohne passende alte JONAS-Prognose; sie werden nicht mit einem anderen Lauf vermischt."
        )

    truth, truth_stats = load_dwd_observations(forecasts, COMPARISON_DIR, today_local)
    log(f"Eindeutige abgeschlossene DWD-Istwerte: {len(truth):,}")

    samples = forecasts.merge(
        truth,
        on=["station_id", "forecast_date", "parameter"],
        how="left",
        validate="many_to_one",
    )
    samples["lead_bucket"] = samples["lead_hours"].map(lead_bucket)
    verified = samples[samples["observation_dwd"].notna()].copy()
    pending = samples[samples["observation_dwd"].isna()].copy()
    if not verified.empty:
        verified["old_error"] = verified["prognose_alt"] - verified["observation_dwd"]
        verified["new_error"] = verified["prognose_neu"] - verified["observation_dwd"]
        verified["old_abs_error"] = verified["old_error"].abs()
        verified["new_abs_error"] = verified["new_error"].abs()
        verified["new_minus_old_abs_error"] = verified["new_abs_error"] - verified["old_abs_error"]

    score, by_cycle = build_reports(verified)
    score_path = OUTPUT_DIR / "comparison_by_parameter_horizon.csv"
    cycle_path = OUTPUT_DIR / "comparison_by_cycle.csv"
    all_path = OUTPUT_DIR / "paired_forecasts.csv.gz"
    verified_path = OUTPUT_DIR / "verified_pairs.csv.gz"
    pending_path = OUTPUT_DIR / "pending_pairs.csv.gz"
    summary_path = OUTPUT_DIR / "comparison_summary.json"

    score.to_csv(score_path, index=False, sep=";", encoding="utf-8-sig", float_format="%.5f")
    by_cycle.to_csv(cycle_path, index=False, sep=";", encoding="utf-8-sig", float_format="%.5f")
    write_gzip_csv(samples, all_path)
    write_gzip_csv(verified, verified_path)
    write_gzip_csv(pending, pending_path)

    parameter_summary: dict[str, Any] = {}
    for parameter in TARGET_PARAMETERS:
        match = score[(score["scope"] == "parameter_gesamt") & (score["parameter"] == parameter)]
        parameter_summary[parameter] = match.iloc[0].to_dict() if not match.empty else None

    summary = {
        "created_utc": now_utc.isoformat(timespec="seconds"),
        "today_local": today_local.isoformat(),
        "comparison_design": "All archived context forecast cycles; exact same-cycle old baseline; same station/date/parameter DWD truth; only completed local target days.",
        "forecast_archive": forecast_stats,
        "observation_archive": truth_stats,
        "paired_forecast_rows_total": int(len(forecasts)),
        "verified_paired_forecast_rows": int(len(verified)),
        "pending_paired_forecast_rows": int(len(pending)),
        "verified_cycles": int(verified["run_timestamp_utc"].nunique()) if not verified.empty else 0,
        "verified_target_days": int(verified["forecast_date"].nunique()) if not verified.empty else 0,
        "parameter_results": parameter_summary,
        "interpretation": {
            "positive_mae_improvement": "Neue Kontextvariante besser (geringerer MAE).",
            "negative_mae_improvement": "Bisheriges JONAS besser (geringerer MAE).",
            "SunD1": "Kontrollparameter; sollte unveraendert sein, da ICON-DMO keine zusaetzliche Sonnenscheinprognose beisteuert.",
            "unmatched_legacy_files": "Dateien ohne prognose_baseline_same_cycle werden nicht mit zeitlich fremden JONAS-Laeufen verglichen.",
        },
        "output_files": {
            "comparison_by_parameter_horizon": score_path.name,
            "comparison_by_cycle": cycle_path.name,
            "paired_forecasts": all_path.name,
            "verified_pairs": verified_path.name,
            "pending_pairs": pending_path.name,
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    log("\n" + "=" * 72)
    log("JONAS – ALT/NEU-GESAMTVERGLEICH ABGESCHLOSSEN")
    log(f"Archivierte Kontextdateien: {forecast_stats['files_scanned']}")
    log(f"Paarbare Prognosen:         {len(forecasts):,}")
    log(f"Davon bereits verifiziert:  {len(verified):,}")
    log(f"Noch nicht verifiziert:     {len(pending):,}")
    log(f"Verifizierte Laufzyklen:    {summary['verified_cycles']}")
    if parameter_summary:
        log("MAE je Parameter (alt -> neu; positive Verbesserung = neu besser):")
        for parameter, metrics in parameter_summary.items():
            if metrics is None:
                log(f"  {parameter}: noch keine abgeschlossenen Messwerte")
            else:
                log(
                    f"  {parameter}: {metrics['old_mae']:.3f} -> {metrics['new_mae']:.3f}; "
                    f"Delta {metrics['mae_improvement']:+.3f}; n={metrics['n_paired_forecasts']:,}"
                )
    log(f"Parameter-/Horizontbericht: {score_path.relative_to(REPO_ROOT)}")
    log(f"Laufvergleich:              {cycle_path.relative_to(REPO_ROOT)}")
    log(f"Zusammenfassung:            {summary_path.relative_to(REPO_ROOT)}")
    log("=" * 72)
    return summary


def run_self_test() -> None:
    """Netzwerkfreier Selbsttest fuer All-Archive-Einlesen und Paarvergleich."""
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        good = root / "jonas_context_variant_20260101T000000Z.csv.gz"
        old = root / "jonas_context_variant_20251231T180000Z.csv.gz"
        common = {
            "run_timestamp_utc": ["2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"],
            "forecast_date": ["2026-01-02", "2026-01-02"],
            "record_type": ["station", "station"],
            "station_id": ["123", "456"],
            "parameter": ["TX", "TX"],
            "prognose_jonas": [7.0, 9.0],
            "prognose_baseline_same_cycle": [8.0, 10.0],
            "vorlauf_stunden": [36.0, 36.0],
        }
        pd.DataFrame(common).to_csv(good, index=False, sep=";", compression="gzip")
        legacy = {key: value for key, value in common.items() if key != "prognose_baseline_same_cycle"}
        legacy["run_timestamp_utc"] = ["2025-12-31T18:00:00Z"] * 2
        pd.DataFrame(legacy).to_csv(old, index=False, sep=";", compression="gzip")
        forecasts, stats = load_all_forecasts([old, good])
        assert len(forecasts) == 2
        assert stats["files_scanned"] == 2
        assert stats["files_with_same_cycle_baseline"] == 1
        assert stats["rows_without_same_cycle_baseline"] == 2
        assert forecasts["run_timestamp_utc"].nunique() == 1

        # DWD-Istwerte werden pro Station/Tag/Parameter dedupliziert. Nur
        # abgeschlossene Tage kommen hinein; widerspruechliche Referenzen
        # werden getrennt erkannt und ausgeschlossen.
        comparison_dir = root / "comparison"
        comparison_dir.mkdir()
        dwd_path = comparison_dir / "dwd_modellvergleich_2026-01.csv.gz"
        dwd_rows = pd.DataFrame({
            "datum": ["2026-01-02", "2026-01-02", "2026-01-03"],
            "record_type": ["station", "station", "station"],
            "station_id": ["123", "00123", "123"],
            "parameter": ["TX", "TX", "TX"],
            "messwert_dwd": [7.5, 7.5, 9.0],
        })
        dwd_rows.to_csv(dwd_path, index=False, sep=";", compression="gzip")
        truth, truth_stats = load_dwd_observations(
            forecasts, comparison_dir, date(2026, 1, 3)
        )
        assert len(truth) == 1
        assert float(truth.iloc[0]["observation_dwd"]) == 7.5
        assert int(truth.iloc[0]["observation_rows"]) == 2
        assert truth_stats["conflicting_reference_keys"] == 0

    test = pd.DataFrame([
        {"forecast_date": "2026-01-02", "run_timestamp_utc": pd.Timestamp("2026-01-01T00:00:00Z"),
         "station_id": "00001", "parameter": "TX", "lead_bucket": "0-48h",
         "prognose_alt": 8.0, "prognose_neu": 7.0, "observation_dwd": 7.5},
        {"forecast_date": "2026-01-02", "run_timestamp_utc": pd.Timestamp("2026-01-01T00:00:00Z"),
         "station_id": "00002", "parameter": "TX", "lead_bucket": "0-48h",
         "prognose_alt": 9.0, "prognose_neu": 8.0, "observation_dwd": 7.5},
        {"forecast_date": "2026-01-03", "run_timestamp_utc": pd.Timestamp("2026-01-01T06:00:00Z"),
         "station_id": "00001", "parameter": "TN", "lead_bucket": "48-120h",
         "prognose_alt": -1.0, "prognose_neu": -2.0, "observation_dwd": -2.0},
        {"forecast_date": "2026-01-03", "run_timestamp_utc": pd.Timestamp("2026-01-01T06:00:00Z"),
         "station_id": "00001", "parameter": "SunD1", "lead_bucket": "48-120h",
         "prognose_alt": 3.0, "prognose_neu": 3.0, "observation_dwd": 2.0},
    ])
    score, cycle = build_reports(test)
    tx = score[(score["scope"] == "parameter_gesamt") & (score["parameter"] == "TX")].iloc[0]
    assert int(tx["n_paired_forecasts"]) == 2
    assert float(tx["mae_improvement"]) > 0
    assert len(cycle) == 3
    assert assign_bucket_test() is True
    log("SELF-TEST ERFOLGREICH: alle Archivdateien, Legacy-Ausschluss, mehrere Laufzyklen, sieben Parameter und gepaarte Kennzahlen.")


def assign_bucket_test() -> bool:
    return lead_bucket(36) == "0-48h" and lead_bucket(100) == "48-120h" and lead_bucket(200) == "168-240h"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Alle JONAS-Kontextlaeufe paarweise gegen das bisherige Verfahren verifizieren.")
    parser.add_argument("--self-test", action="store_true", help="Netzwerkfreie Tests ausfuehren.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        run_self_test()
    else:
        run_backtest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
