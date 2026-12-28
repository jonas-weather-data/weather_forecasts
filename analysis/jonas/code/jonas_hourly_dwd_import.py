#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Importiert zusätzliche stündliche DWD-CDC-Beobachtungen für JONAS.

Der Import ist vollständig von den bestehenden Tages- und Modellimporten
getrennt. Er liest die konfigurierten stündlichen DWD-CDC-Datensätze (überwiegend
recent/-Archive; Solarstrahlung aus dem separaten solar/-row-Archiv) und schreibt
ausschließlich nach data/observations/dwd/hourly/.

- Stationsbasis: data/reference/germany/stations.csv (JONAS-Stationen)
- Erster Import: bis zu 500 Tage, soweit im jeweiligen DWD-Stationsarchiv verfügbar
- Folgeimporte: erneute Prüfung geänderter DWD-Dateien; 30 Tage Überlappung
  zur Übernahme nachträglicher Korrekturen
- DWD-Zeitstempel bleiben UTC und werden nicht in Ortszeit umgerechnet
- Alle Produktfelder bleiben mit ihren originalen DWD-Feldnamen erhalten
- Fehlende Werte (-999) werden leer gespeichert; Qualitätskennzeichen bleiben
  erhalten
- Die DWD-Produkte werden je Datensatz und Station getrennt archiviert

Benötigt: requests (bereits in requirements.txt vorhanden).
"""

from __future__ import annotations

import csv
import gzip
import html
import io
import json
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

import requests


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
STATION_FILE = REPO_ROOT / "data" / "reference" / "germany" / "stations.csv"
OUTPUT_DIR = REPO_ROOT / "data" / "observations" / "dwd" / "hourly"
MANIFEST_FILE = OUTPUT_DIR / "manifest.json"

DWD_HOURLY_BASE = (
    "https://opendata.dwd.de/climate_environment/CDC/"
    "observations_germany/climate/hourly/"
)

# Die meisten Stundenprodukte liegen unter <datensatz>/recent/ und verwenden
# ZIP-Dateien mit dem Suffix _akt.zip. Die stündliche Solarstrahlung ist eine
# dokumentierte Ausnahme: Sie liegt direkt unter solar/ und verwendet
# vollständige Stationsarchive mit dem Suffix _row.zip.
DATASET_CONFIG = {
    "air_temperature": {"directory": "air_temperature/recent", "suffix": "akt"},
    "cloudiness": {"directory": "cloudiness/recent", "suffix": "akt"},
    "cloud_type": {"directory": "cloud_type/recent", "suffix": "akt"},
    "dew_point": {"directory": "dew_point/recent", "suffix": "akt"},
    "extreme_wind": {"directory": "extreme_wind/recent", "suffix": "akt"},
    "moisture": {"directory": "moisture/recent", "suffix": "akt"},
    "precipitation": {"directory": "precipitation/recent", "suffix": "akt"},
    "pressure": {"directory": "pressure/recent", "suffix": "akt"},
    "soil_temperature": {"directory": "soil_temperature/recent", "suffix": "akt"},
    # Die row-Archive sind vollständige, qualitätsgeprüfte Stationszeitreihen.
    # Wegen ihrer Größe werden Änderungen höchstens wöchentlich heruntergeladen.
    "solar": {
        "directory": "solar",
        "suffix": "row",
        "minimum_refresh_hours": 168,
    },
    "sun": {"directory": "sun/recent", "suffix": "akt"},
    "visibility": {"directory": "visibility/recent", "suffix": "akt"},
    "weather_phenomena": {"directory": "weather_phenomena/recent", "suffix": "akt"},
    "wind": {"directory": "wind/recent", "suffix": "akt"},
    "wind_synop": {"directory": "wind_synop/recent", "suffix": "akt"},
}
DATASETS = tuple(DATASET_CONFIG)

INITIAL_HISTORY_DAYS = 500
REFRESH_OVERLAP_DAYS = 30
MAX_WORKERS = 8
REQUEST_TIMEOUT = (20, 120)
MAX_RETRIES = 3
USER_AGENT = "JONAS-DWD-Hourly-Observation-Archive/1.0"

STATION_FILE_REQUIRED = {
    "station_id", "name", "bundesland", "latitude", "longitude", "stationshoehe"
}

BASE_OUTPUT_COLUMNS = [
    "timestamp_utc",
    "station_id",
    "station_name",
    "bundesland",
    "station_latitude",
    "station_longitude",
    "station_altitude_m",
    "dataset",
    "quality_level",
    "source_updated",
    "source_filename",
]

ZIP_PATTERN = re.compile(
    r"^stundenwerte_.+_(\d{5})_(akt|row)\.zip$",
    re.IGNORECASE,
)
MODIFIED_PATTERN = re.compile(
    r"(\d{2}-[A-Za-z]{3}-\d{4}\s+\d{2}:\d{2}(?::\d{2})?)"
)
DATE_COLUMN_CANDIDATES = (
    "MESS_DATUM",
    "MESS_DATUM_BEGINN",
    "MESS_DATUM_ENDE",
    "MESS_DATUM_UTC",
    "MESSZEIT",
)
STATION_COLUMN_CANDIDATES = ("STATIONS_ID", "STATION_ID", "stations_id")
QUALITY_COLUMN_CANDIDATES = (
    "QUALITAETS_NIVEAU",
    "QUALITÄTS_NIVEAU",
    "QN_3",
    "QN_4",
    "QN_8",
    "QN_9",
)


class DirectoryIndexParser(HTMLParser):
    """Liest Apache-Index-Links und die dahinter stehenden Änderungszeiten.

    DWD nutzt hier einen Apache-Index mit <pre>/<a>-Links, keine HTML-Tabelle.
    Der Parser akzeptiert zusätzlich Tabellen-Markup, falls der Server das
    Layout künftig ändert.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.entries: list[dict[str, str]] = []
        self._anchor_href: str | None = None
        self._anchor_text: list[str] = []
        self._current_entry: dict[str, str] | None = None
        self._tail_text = ""

    def _finish_tail(self) -> None:
        if self._current_entry is not None and self._tail_text:
            match = MODIFIED_PATTERN.search(self._tail_text)
            if match:
                self._current_entry["modified"] = " ".join(match.group(1).split())
        self._tail_text = ""
        self._current_entry = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return

        # Vor dem nächsten Link die Metadaten des vorherigen Apache-Eintrags
        # abschließen, auch wenn der Index keine Zeilenumbrüche enthält.
        self._finish_tail()
        href = dict(attrs).get("href")
        if href and not href.startswith(("?", "#")):
            self._anchor_href = href
            self._anchor_text = []

    def handle_data(self, data: str) -> None:
        if self._anchor_href is not None:
            self._anchor_text.append(data)
            return

        if self._current_entry is None:
            return

        self._tail_text += data
        # Apache schreibt pro Link eine Zeile. Nach dem Zeilenende kann der
        # Eintrag abgeschlossen werden; der Zeitstempel steht hinter dem Link.
        if "\n" in self._tail_text or "\r" in self._tail_text:
            self._finish_tail()

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() != "a" or self._anchor_href is None:
            return

        href = self._anchor_href
        anchor_text = "".join(self._anchor_text).strip()
        self._anchor_href = None
        self._anchor_text = []

        filename = unquote(urlsplit(href).path.rstrip("/").rsplit("/", 1)[-1])
        if not filename or filename in {".", ".."}:
            return
        if not anchor_text:
            anchor_text = filename

        entry = {"filename": filename, "modified": ""}
        self.entries.append(entry)
        self._current_entry = entry
        self._tail_text = ""

    def close(self) -> None:
        super().close()
        self._finish_tail()


def log(message: str) -> None:
    print(message, flush=True)


def normalize_station_id(value: object) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    if not re.fullmatch(r"\d{1,5}", text):
        return ""
    return text.zfill(5)


def load_stations() -> dict[str, dict[str, str]]:
    if not STATION_FILE.is_file():
        raise FileNotFoundError(f"Zentrale JONAS-Stationsdatei fehlt: {STATION_FILE}")

    with STATION_FILE.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = {str(name).strip() for name in (reader.fieldnames or [])}
        missing = STATION_FILE_REQUIRED - columns
        if missing:
            raise ValueError(f"Stationsdatei: Spalten fehlen: {sorted(missing)}")

        stations: dict[str, dict[str, str]] = {}
        for raw in reader:
            row = {str(k).strip(): (v.strip() if isinstance(v, str) else v)
                   for k, v in raw.items() if k is not None}
            station_id = normalize_station_id(row.get("station_id"))
            if not station_id:
                continue
            if station_id in stations:
                raise ValueError(f"Doppelte Stations-ID in stations.csv: {station_id}")
            stations[station_id] = row

    if not stations:
        raise RuntimeError("Die zentrale Stationsdatei enthält keine gültigen Stationen.")

    log(f"JONAS-Stationsbasis: {len(stations)} Stationen geladen.")
    return stations


def request_bytes(url: str) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(
                url,
                timeout=REQUEST_TIMEOUT,
                headers={"User-Agent": USER_AGENT},
            )
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(attempt * 2)
    raise RuntimeError(f"Download fehlgeschlagen: {url}: {last_error}") from last_error


def get_dataset_index(dataset: str) -> dict[str, dict[str, str]]:
    config = DATASET_CONFIG[dataset]
    relative_directory = str(config["directory"]).strip("/")
    index_url = urljoin(DWD_HOURLY_BASE, f"{relative_directory}/")
    payload = request_bytes(index_url).decode("utf-8", errors="replace")
    parser = DirectoryIndexParser()
    parser.feed(payload)
    parser.close()

    expected_suffix = str(config["suffix"]).lower()
    result: dict[str, dict[str, str]] = {}
    for entry in parser.entries:
        filename = entry["filename"]
        match = ZIP_PATTERN.fullmatch(filename)
        if not match or match.group(2).lower() != expected_suffix:
            continue
        station_id = match.group(1)
        result[station_id] = {
            "filename": filename,
            "modified": entry.get("modified", ""),
            "url": urljoin(index_url, filename),
        }
    return result


def should_skip_source(
    dataset: str,
    source: dict[str, str],
    previous: object,
    archive_path: Path,
    now_utc: datetime,
) -> bool:
    if not archive_path.is_file() or not isinstance(previous, dict):
        return False

    previous_modified = str(previous.get("modified", ""))
    current_modified = source.get("modified", "")
    if current_modified and current_modified == previous_modified:
        return True

    minimum_hours = int(DATASET_CONFIG[dataset].get("minimum_refresh_hours", 0))
    if minimum_hours <= 0:
        return False

    downloaded_text = str(previous.get("last_downloaded_utc", "")).strip()
    if not downloaded_text:
        return False
    try:
        downloaded = datetime.fromisoformat(downloaded_text.replace("Z", "+00:00"))
    except ValueError:
        return False
    if downloaded.tzinfo is None:
        downloaded = downloaded.replace(tzinfo=timezone.utc)

    return now_utc - downloaded < timedelta(hours=minimum_hours)


def parse_dwd_timestamp(value: object) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None

    digits = re.sub(r"\D", "", text)
    formats = {
        8: "%Y%m%d",
        10: "%Y%m%d%H",
        12: "%Y%m%d%H%M",
        14: "%Y%m%d%H%M%S",
    }
    fmt = formats.get(len(digits))
    if not fmt:
        return None
    try:
        return datetime.strptime(digits, fmt).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def normalize_value(value: object) -> str:
    text = str(value or "").strip()
    if text in {"", "-999", "-999.0", "-999.00", "-9999", "-9999.0"}:
        return ""
    return text


def choose_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lookup = {name.strip().upper(): name for name in fieldnames}
    for candidate in candidates:
        if candidate.upper() in lookup:
            return lookup[candidate.upper()]
    return None


def find_product_text(archive: zipfile.ZipFile) -> tuple[str, str]:
    candidates = [
        name for name in archive.namelist()
        if name.lower().endswith(".txt")
        and Path(name).name.lower().startswith("produkt")
    ]
    if not candidates:
        raise ValueError("ZIP enthält keine Produkt-Textdatei mit Präfix 'produkt'.")

    for name in candidates:
        raw = archive.read(name)
        # Die CDC-Produktdateien verwenden im Regelfall UTF-8/ASCII.
        # latin-1 ist ein verlustfreier Fallback für die im Produkt vorkommenden
        # deutschen Sonderzeichen.
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")

        first_line = text.splitlines()[0] if text.splitlines() else ""
        if ";" in first_line and "MESS_DATUM" in first_line.upper():
            return name, text

    raise ValueError("Keine Produktdatei mit STATIONS_ID/MESS_DATUM-Kopfzeile gefunden.")


def parse_product_zip(
    payload: bytes,
    dataset: str,
    station_id: str,
    station: dict[str, str],
    source_updated: str,
    source_filename: str,
    earliest_timestamp: datetime,
    now_utc: datetime,
) -> tuple[list[dict[str, str]], list[str], str]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        product_name, text = find_product_text(archive)

    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    fieldnames = [str(name).replace("\ufeff", "").strip() for name in (reader.fieldnames or [])]
    if not fieldnames:
        raise ValueError(f"{source_filename}: Produktdatei {product_name} hat keine Kopfzeile.")

    date_column = choose_column(fieldnames, DATE_COLUMN_CANDIDATES)
    station_column = choose_column(fieldnames, STATION_COLUMN_CANDIDATES)
    if not date_column or not station_column:
        raise ValueError(
            f"{source_filename}: Stations- oder Zeitspalte nicht erkannt. "
            f"Kopfzeile: {fieldnames}"
        )

    quality_columns = [
        name for name in fieldnames
        if name.upper().startswith("QN_")
        or name.upper() in {"QUALITAETS_NIVEAU", "QUALITÄTS_NIVEAU"}
    ]
    excluded = {date_column, station_column, "eor", "EOR"}
    data_columns = [name for name in fieldnames if name not in excluded]
    # Die Zeitspalte wird in timestamp_utc normalisiert. Die Rohform bleibt
    # zusätzlich als source_timestamp erhalten, damit die CDC-Quelle auditierbar ist.
    if "source_timestamp" not in data_columns:
        data_columns.append("source_timestamp")

    rows: list[dict[str, str]] = []
    latest_observation = ""

    for raw_row in reader:
        raw = {
            str(key).replace("\ufeff", "").strip(): (
                value.strip() if isinstance(value, str) else value
            )
            for key, value in raw_row.items()
            if key is not None
        }

        row_station_id = normalize_station_id(raw.get(station_column))
        if row_station_id and row_station_id != station_id:
            continue

        timestamp = parse_dwd_timestamp(raw.get(date_column))
        if timestamp is None or timestamp < earliest_timestamp or timestamp > now_utc:
            continue

        timestamp_text = timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")
        latest_observation = max(latest_observation, timestamp_text)

        normalized_values: dict[str, str] = {}
        for field in data_columns:
            if field == "source_timestamp":
                normalized_values[field] = str(raw.get(date_column, "")).strip()
            elif field in raw:
                normalized_values[field] = normalize_value(raw.get(field))
            else:
                normalized_values[field] = ""

        # Keine reine Leerzeile speichern. Qualitätsinformationen allein sind
        # keine meteorologische Beobachtung.
        quality_set = set(quality_columns)
        if not any(value for key, value in normalized_values.items() if key not in quality_set and key != "source_timestamp"):
            continue

        quality_parts = [
            f"{key}={normalize_value(raw.get(key))}"
            for key in quality_columns
            if normalize_value(raw.get(key))
        ]

        output_row = {
            "timestamp_utc": timestamp_text,
            "station_id": station_id,
            "station_name": str(station.get("name", "")),
            "bundesland": str(station.get("bundesland", "")),
            "station_latitude": str(station.get("latitude", "")),
            "station_longitude": str(station.get("longitude", "")),
            "station_altitude_m": str(station.get("stationshoehe", "")),
            "dataset": dataset,
            "quality_level": "|".join(quality_parts),
            "source_updated": source_updated,
            "source_filename": source_filename,
        }
        output_row.update(normalized_values)
        rows.append(output_row)

    return rows, data_columns, latest_observation


def read_existing_station_archive(path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    if not path.is_file():
        return {}, []

    rows: dict[str, dict[str, str]] = {}
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        old_fields = list(reader.fieldnames or [])
        for row in reader:
            timestamp = str(row.get("timestamp_utc", "")).strip()
            if timestamp:
                rows[timestamp] = {key: (value or "") for key, value in row.items() if key}
    return rows, old_fields


def write_station_archive(path: Path, rows: dict[str, dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for timestamp in sorted(rows):
            writer.writerow(rows[timestamp])
    os.replace(temporary, path)


def process_source(
    dataset: str,
    station_id: str,
    source: dict[str, str],
    station: dict[str, str],
    existing_archive: bool,
    now_utc: datetime,
) -> dict[str, Any]:
    payload = request_bytes(source["url"])
    history_days = REFRESH_OVERLAP_DAYS if existing_archive else INITIAL_HISTORY_DAYS
    earliest_timestamp = now_utc - timedelta(days=history_days)
    rows, data_columns, latest_observation = parse_product_zip(
        payload=payload,
        dataset=dataset,
        station_id=station_id,
        station=station,
        source_updated=source.get("modified", ""),
        source_filename=source["filename"],
        earliest_timestamp=earliest_timestamp,
        now_utc=now_utc,
    )
    if not data_columns:
        raise ValueError(f"{source['filename']}: keine Datenfelder gefunden.")
    return {
        "dataset": dataset,
        "station_id": station_id,
        "source": source,
        "rows": rows,
        "latest_observation": latest_observation,
        "product_fields": data_columns,
    }


def merge_source_result(result: dict[str, Any]) -> tuple[Path, int]:
    dataset = result["dataset"]
    station_id = result["station_id"]
    output_path = OUTPUT_DIR / dataset / f"{station_id}.csv.gz"

    merged_rows, old_fields = read_existing_station_archive(output_path)
    for row in result["rows"]:
        timestamp = row["timestamp_utc"]
        # Vollständige Zeile der neueren CDC-Fassung ersetzt denselben
        # Stations-/Zeitpunkt-Datensatz; ältere Zeitpunkte bleiben erhalten.
        merged_rows[timestamp] = row

    new_fields = list(BASE_OUTPUT_COLUMNS) + list(result.get("product_fields", []))
    fieldnames = list(BASE_OUTPUT_COLUMNS)
    for name in old_fields + new_fields:
        if name and name not in fieldnames:
            fieldnames.append(name)

    # Auch ein erfolgreich geprüftes Produkt ohne Werte im Importfenster erhält
    # eine Headerdatei. Dadurch wird dieselbe unveränderte DWD-Datei nicht jede
    # Nacht erneut heruntergeladen.
    write_station_archive(output_path, merged_rows, fieldnames)
    return output_path, len(result["rows"])


def load_manifest() -> dict[str, Any]:
    if not MANIFEST_FILE.is_file():
        return {"version": 1, "sources": {}}
    try:
        with MANIFEST_FILE.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"JONAS-DWD-Manifest ist nicht lesbar: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("sources"), dict):
        raise ValueError("JONAS-DWD-Manifest besitzt ein ungültiges Format.")
    data.setdefault("version", 1)
    return data


def write_manifest(manifest: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temporary = MANIFEST_FILE.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, MANIFEST_FILE)


def main() -> int:
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    stations = load_stations()
    manifest = load_manifest()
    source_manifest: dict[str, Any] = manifest["sources"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"DWD-Stundenbeobachtungen: Start {now_utc:%Y-%m-%d %H:%M} UTC.")
    log(
        f"Erstimport bis {INITIAL_HISTORY_DAYS} Tage rückwärts; "
        f"Folgeimporte mit {REFRESH_OVERLAP_DAYS} Tagen Korrekturüberlappung."
    )

    scheduled: list[tuple[str, str, dict[str, str]]] = []
    dataset_errors: list[str] = []
    total_available = 0

    for dataset in DATASETS:
        try:
            index = get_dataset_index(dataset)
        except Exception as exc:
            message = f"{dataset}: Verzeichnis nicht abrufbar: {exc}"
            log(f"WARNUNG {message}")
            dataset_errors.append(message)
            continue

        matching = 0
        for station_id in sorted(stations):
            source = index.get(station_id)
            if not source:
                continue
            matching += 1
            total_available += 1
            manifest_key = f"{dataset}|{station_id}"
            previous = source_manifest.get(manifest_key, {})
            archive_path = OUTPUT_DIR / dataset / f"{station_id}.csv.gz"

            if should_skip_source(dataset, source, previous, archive_path, now_utc):
                continue
            scheduled.append((dataset, station_id, source))

        directory_label = str(DATASET_CONFIG[dataset]["directory"])
        log(
            f"{dataset}: {len(index)} DWD-Dateien im Verzeichnis, "
            f"davon {matching} passende JONAS-Stationen ({directory_label})."
        )

    if total_available == 0:
        raise RuntimeError(
            "In keinem der konfigurierten DWD-Stundenverzeichnisse wurden "
            "Dateien für die JONAS-Stationsliste gefunden."
        )

    log(f"Geänderte/neue Stationsdateien: {len(scheduled)}.")
    processed = 0
    imported_rows = 0
    failed_sources: list[str] = []

    # Begrenzte Parallelität: DWD wird nicht mit hunderten gleichzeitigen
    # Verbindungen belastet; jede Antwort wird nach Abschluss sofort verarbeitet.
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {}
        for dataset, station_id, source in scheduled:
            archive_path = OUTPUT_DIR / dataset / f"{station_id}.csv.gz"
            future = executor.submit(
                process_source,
                dataset,
                station_id,
                source,
                stations[station_id],
                archive_path.is_file(),
                now_utc,
            )
            future_map[future] = (dataset, station_id, source)

        for future in as_completed(future_map):
            dataset, station_id, source = future_map[future]
            key = f"{dataset}|{station_id}"
            try:
                result = future.result()
                output_path, row_count = merge_source_result(result)
                processed += 1
                imported_rows += row_count
                source_manifest[key] = {
                    "filename": source["filename"],
                    "modified": source.get("modified", ""),
                    "last_downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "latest_observation_utc": result["latest_observation"],
                    "rows_in_refresh": row_count,
                    "archive": str(output_path.relative_to(REPO_ROOT)).replace(os.sep, "/"),
                }
                log(
                    f"OK {dataset}/{station_id}: {row_count} Zeilen im Aktualisierungsfenster, "
                    f"letzter Messzeitpunkt {result['latest_observation'] or 'unbekannt'}."
                )
            except Exception as exc:
                message = f"{dataset}/{station_id} ({source['filename']}): {exc}"
                failed_sources.append(message)
                log(f"WARNUNG Import fehlgeschlagen: {message}")

    if scheduled or dataset_errors or failed_sources or not MANIFEST_FILE.is_file():
        manifest["last_run_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        manifest["station_file"] = "data/reference/germany/stations.csv"
        manifest["station_count"] = len(stations)
        manifest["datasets"] = list(DATASETS)
        manifest["sources"] = source_manifest
        manifest["last_run_summary"] = {
            "available_station_files": total_available,
            "scheduled_station_files": len(scheduled),
            "processed_station_files": processed,
            "failed_station_files": len(failed_sources),
            "rows_in_refresh_windows": imported_rows,
        }
        write_manifest(manifest)

    log("------------------------------------------------------------")
    log(f"DWD-Stundenimport abgeschlossen: {processed}/{len(scheduled)} Dateien verarbeitet.")
    log(f"Importierte/aktualisierte Messzeilen: {imported_rows}.")
    log(f"Fehlgeschlagene Dateien: {len(failed_sources)}.")
    log(f"Archiv: {OUTPUT_DIR.relative_to(REPO_ROOT)}")

    if processed == 0 and scheduled:
        log("FEHLER: Keine der geänderten DWD-Dateien konnte verarbeitet werden.")
        return 1

    if dataset_errors:
        log(f"Nicht erreichbare Datensatzverzeichnisse: {len(dataset_errors)} (werden erneut geprüft).")
    if failed_sources:
        log("Einzelne Quellen bleiben im Manifest unverändert und werden beim nächsten Lauf erneut versucht.")

    # Ein partieller DWD-Ausfall verhindert nicht, dass erfolgreich geladene
    # Quellen archiviert und veröffentlicht werden. Nicht erfolgreiche Quellen
    # werden absichtlich nicht als aktuell markiert und daher erneut versucht.
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Abbruch durch Benutzer.")
        raise SystemExit(130)
    except Exception as exc:
        log(f"FEHLER: {exc}")
        raise SystemExit(1)
