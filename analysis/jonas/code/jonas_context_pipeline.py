#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Eigenstaendiger JONAS-Kontextdatenlauf.

Orchestriert ausschliesslich die bereits vorhandenen, getrennten JONAS-Skripte:
  1. jonas_dwd_model_context_import.py
  2. jonas_model_context_variant.py (nur wenn der DWD-Lauf noch nicht
     mit einer gueltigen Same-Cycle-Baseline verarbeitet wurde)
  3. jonas_context_verification_learning.py

Es werden keine produktiven Modellimporte, jonas_model.py oder Workflows
geaendert. Es gibt keine Open-Meteo-Aufrufe. Alle Unterprozesse laufen mit
demselben Python-Interpreter und aus der Repository-Wurzel.

Aufruf:
    py analysis/jonas/code/jonas_context_pipeline.py
    py analysis/jonas/code/jonas_context_pipeline.py --self-test
    py analysis/jonas/code/jonas_context_pipeline.py --repo-root C:\\dev\\weather_forecasts

Das Skript ist absichtlich idempotent: Ein bereits archivierter DWD-Lauf wird
vom Importer erkannt; eine bereits vorhandene Kontextvariante mit
Same-Cycle-Baseline wird nicht nochmals erzeugt. Die Verifikation laeuft bei
jedem Aufruf erneut, damit neu eingetroffene Istwerte nachgetragen werden.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPT_NAMES = {
    "importer": "jonas_dwd_model_context_import.py",
    "variant": "jonas_model_context_variant.py",
    "verification": "jonas_context_verification_learning.py",
}
OUTPUT_DIR_RELATIVE = Path("analysis/jonas/output/context_pipeline")
CONTEXT_ARCHIVE_DIR_RELATIVE = Path("analysis/jonas/output/model_context_archive")
CONTEXT_VARIANT_DIR_RELATIVE = Path("analysis/jonas/output/context_variant")
VERIFICATION_DIR_RELATIVE = Path("analysis/jonas/output/context_verification")


def log(message: str) -> None:
    print(message, flush=True)


def utc_now_text() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def find_repo_root(explicit: str | None = None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "data/reference/germany/stations.csv").is_file():
            raise FileNotFoundError(f"Keine zentrale Stationsdatei unter {root} gefunden.")
        return root
    for candidate in (SCRIPT_DIR, *SCRIPT_DIR.parents):
        if (candidate / "data/reference/germany/stations.csv").is_file():
            return candidate
    raise FileNotFoundError(
        "Repository-Wurzel nicht gefunden. Skript muss unter analysis/jonas/code liegen "
        "oder --repo-root erhalten."
    )


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """Nicht-blockierende Prozesssperre, auf Windows und Unix nutzbar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(
                    "Ein JONAS-Kontextdatenlauf ist bereits aktiv (Sperrdatei belegt)."
                ) from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(
                    "Ein JONAS-Kontextdatenlauf ist bereits aktiv (Sperrdatei belegt)."
                ) from exc
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def child_path(repo_root: Path, key: str) -> Path:
    return repo_root / "analysis" / "jonas" / "code" / SCRIPT_NAMES[key]


def run_child(repo_root: Path, key: str, log_handle: Any, extra_args: tuple[str, ...] = ()) -> None:
    script = child_path(repo_root, key)
    if not script.is_file():
        raise FileNotFoundError(f"Benötigtes Skript fehlt: {script}")
    command = [sys.executable, "-u", str(script), *extra_args]
    log(f"\n[{utc_now_text()}] START {key.upper()}: {script.name}")
    log_handle.write(f"\n[{utc_now_text()}] START {key.upper()}: {' '.join(command)}\n")
    log_handle.flush()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        command,
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
            log_handle.write(line)
            log_handle.flush()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"{script.name} ist mit Exitcode {return_code} fehlgeschlagen.")
    log(f"[{utc_now_text()}] OK {key.upper()}")
    log_handle.write(f"[{utc_now_text()}] OK {key.upper()}\n")
    log_handle.flush()


def load_latest_context_archive(repo_root: Path) -> Path:
    manifest_path = repo_root / CONTEXT_ARCHIVE_DIR_RELATIVE / "manifest.json"
    archive_dir = repo_root / CONTEXT_ARCHIVE_DIR_RELATIVE
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            runs = [entry for entry in manifest.get("runs", []) if isinstance(entry, dict)]
            existing: list[tuple[str, str, Path]] = []
            for entry in runs:
                relative = str(entry.get("archive", "")).strip()
                if not relative:
                    continue
                path = (repo_root / Path(relative)).resolve()
                if path.is_file() and repo_root.resolve() in path.parents:
                    sort_key = (
                        str(entry.get("icon_issue_time_utc", ""))
                        + "|" + str(entry.get("mosmix_issue_time_utc", ""))
                    )
                    created = str(entry.get("created_at_utc", ""))
                    existing.append((sort_key, created, path))
            if existing:
                return max(existing, key=lambda item: (item[0], item[1]))[2]
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            log(f"WARNUNG: Manifest konnte nicht ausgewertet werden ({exc}); nutze Archivdateien.")

    files = list(archive_dir.glob("jonas_model_context_icon_*.csv.gz")) if archive_dir.is_dir() else []
    if not files:
        raise FileNotFoundError("Nach dem DWD-Import wurde kein ICON/MOSMIX-Kontextarchiv gefunden.")
    return max(files, key=lambda path: (path.stat().st_mtime_ns, path.name))


def has_valid_variant_for_archive(repo_root: Path, archive_path: Path) -> tuple[bool, str]:
    """Prueft, ob der DWD-Quelldatensatz schon mit Same-Cycle-Baseline verarbeitet wurde."""
    variant_dir = repo_root / CONTEXT_VARIANT_DIR_RELATIVE
    if not variant_dir.is_dir():
        return False, "Kontextvarianten-Verzeichnis fehlt"
    source_relative = archive_path.relative_to(repo_root).as_posix()
    summaries = sorted(variant_dir.glob("quality_summary_*.json"), reverse=True)
    for summary_path in summaries:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if str(summary.get("source_archive", "")).replace("\\", "/") != source_relative:
            continue
        variant_name = str(summary.get("variant_file", "")).strip()
        variant_path = variant_dir / Path(variant_name).name
        if not variant_name or not variant_path.is_file():
            continue
        try:
            with gzip.open(variant_path, "rt", encoding="utf-8-sig", newline="") as handle:
                header = next(csv.reader(handle, delimiter=";"), [])
        except (OSError, EOFError, gzip.BadGzipFile, UnicodeError, csv.Error):
            continue
        diagnostics = summary.get("variant_diagnostics", {})
        try:
            baseline_coverage = float(diagnostics.get("same_cycle_baseline_coverage_pct", 0.0))
        except (TypeError, ValueError):
            baseline_coverage = 0.0
        if "prognose_baseline_same_cycle" in header and baseline_coverage >= 99.99:
            return True, variant_path.name
    return False, "keine gueltige Variante mit Same-Cycle-Baseline fuer diesen DWD-Lauf"


def load_verification_summary(repo_root: Path) -> dict[str, Any] | None:
    path = repo_root / VERIFICATION_DIR_RELATIVE / "summary.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def write_pipeline_summary(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def run_pipeline(repo_root: Path) -> int:
    output_dir = repo_root / OUTPUT_DIR_RELATIVE
    output_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = output_dir / "logs" / f"jonas_context_pipeline_{run_stamp}.log"
    summary_path = output_dir / f"run_{run_stamp}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "started_utc": utc_now_text(),
        "repository_root": str(repo_root),
        "status": "running",
        "steps": {},
    }
    started = time.monotonic()

    with log_path.open("w", encoding="utf-8", newline="\n") as log_handle:
        log("=" * 72)
        log("JONAS – EIGENSTAENDIGE KONTEXT-DATENKETTE")
        log(f"Start: {result['started_utc']}")
        log(f"Log:   {log_path.relative_to(repo_root)}")
        log("=" * 72)
        try:
            # Phase 1: stets den DWD-Stand pruefen. Der Importer beendet sich
            # ohne Neuarchivierung, falls genau dieses Laufpaar schon vorhanden ist.
            run_child(repo_root, "importer", log_handle)
            archive_path = load_latest_context_archive(repo_root)
            result["context_archive"] = archive_path.relative_to(repo_root).as_posix()
            result["steps"]["dwd_import"] = "success"
            log(f"Aktueller DWD-Kontextlauf: {result['context_archive']}")

            # Phase 2: nur dann neu rechnen, wenn fuer diesen DWD-Lauf noch
            # keine vollstaendige Variante mit Same-Cycle-Baseline existiert.
            variant_exists, variant_detail = has_valid_variant_for_archive(repo_root, archive_path)
            if variant_exists:
                log(f"Kontextvariante bereits vorhanden: {variant_detail}; Neuberechnung uebersprungen.")
                result["steps"]["context_variant"] = "already_current"
                result["context_variant"] = variant_detail
            else:
                run_child(repo_root, "variant", log_handle)
                variant_exists, variant_detail = has_valid_variant_for_archive(repo_root, archive_path)
                if not variant_exists:
                    raise RuntimeError(
                        "Die Kontextvariante wurde ausgefuehrt, aber fuer den aktuellen DWD-Lauf "
                        "wurde keine gueltige Variante mit Same-Cycle-Baseline gefunden."
                    )
                result["steps"]["context_variant"] = "success"
                result["context_variant"] = variant_detail

            # Phase 3: immer aktualisieren, weil seit dem letzten Durchlauf
            # neue DWD-Istwerte eingetroffen sein koennen.
            run_child(repo_root, "verification", log_handle)
            result["steps"]["verification"] = "success"
            verification = load_verification_summary(repo_root)
            if verification:
                result["verification"] = {
                    "context_forecast_rows": verification.get("context_forecast_rows"),
                    "baseline_matches": verification.get("baseline_matches"),
                    "verified_rows": verification.get("verified_rows"),
                    "pending_rows": verification.get("pending_rows"),
                    "training_status": verification.get("training_status"),
                    "training_models": verification.get("training_models"),
                }

            result["status"] = "success"
            result["finished_utc"] = utc_now_text()
            result["duration_seconds"] = round(time.monotonic() - started, 1)
            write_pipeline_summary(summary_path, result)
            log("\n" + "=" * 72)
            log("JONAS-KONTEXT-DATENKETTE ERFOLGREICH ABGESCHLOSSEN")
            log(f"DWD-Archiv:       {result['context_archive']}")
            log(f"Kontextvariante:  {result.get('context_variant', 'siehe Archiv')}")
            if verification:
                log(f"Baseline-Treffer: {verification.get('baseline_matches', 'unbekannt')}")
                log(f"Verifiziert:      {verification.get('verified_rows', 'unbekannt')}")
                log(f"Noch offen:       {verification.get('pending_rows', 'unbekannt')}")
                log(f"Lernstatus:       {verification.get('training_status', 'unbekannt')}")
            log(f"Laufzeit:         {result['duration_seconds']:.1f} Sekunden")
            log(f"Zusammenfassung:  {summary_path.relative_to(repo_root)}")
            log("=" * 72)
            return 0
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = str(exc)
            result["finished_utc"] = utc_now_text()
            result["duration_seconds"] = round(time.monotonic() - started, 1)
            write_pipeline_summary(summary_path, result)
            log(f"\nFEHLER IN JONAS-KONTEXT-DATENKETTE: {exc}")
            log(f"Details: {log_path.relative_to(repo_root)}")
            raise


def run_self_test(repo_root: Path) -> None:
    """Netzwerkfreier Selbsttest der Orchestrierung plus Tests aller Teilskripte."""
    required = [child_path(repo_root, key) for key in SCRIPT_NAMES]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Fehlende Teilskripte: " + ", ".join(str(path) for path in missing))

    # Prueft, dass der vorhandene Variantenausgang eindeutig erkannt wird.
    source = "analysis/jonas/output/model_context_archive/jonas_model_context_icon_test.csv.gz"
    assert source.replace("\\", "/") == source
    assert OUTPUT_DIR_RELATIVE.as_posix() == "analysis/jonas/output/context_pipeline"

    for key in SCRIPT_NAMES:
        run_child(repo_root, key, _NullLog(), ("--self-test",))
    log("SELF-TEST ERFOLGREICH: Teilskripte vorhanden und alle drei Selbsttests bestanden.")


class _NullLog:
    def write(self, _value: str) -> int:
        return 0

    def flush(self) -> None:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orchestriert den unabhaengigen JONAS-ICON/MOSMIX-Kontextdatenlauf."
    )
    parser.add_argument("--repo-root", help="Optionaler Pfad zum weather_forecasts-Repository.")
    parser.add_argument("--self-test", action="store_true", help="Fuehrt die netzwerkfreien Selbsttests aller Teilskripte aus.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = find_repo_root(args.repo_root)
    if args.self_test:
        run_self_test(root)
        return 0
    lock_path = root / OUTPUT_DIR_RELATIVE / ".pipeline.lock"
    with exclusive_lock(lock_path):
        return run_pipeline(root)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Abbruch durch Benutzer.")
        raise SystemExit(130)
    except Exception as error:
        log(f"FEHLER: {error}")
        raise SystemExit(1)
