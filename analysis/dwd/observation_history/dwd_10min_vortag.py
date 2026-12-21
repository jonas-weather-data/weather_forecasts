#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Erweitert das DWD-Beobachtungsarchiv um die 10-Minuten-Werte des Vortages.

Die Auslese und Aggregation orientiert sich am vorhandenen DWD-Live-Skript:
- air_temperature: TT_10 -> Tagesmittel
- extreme_temperature: TX_10 / TN_10 -> Tageshöchst- und Tagestiefstwert
- solar: SD_10 -> Tagessumme in Stunden
- precipitation: RWS_10 -> Tagessumme in mm

Unterschied zum Live-Skript: Es wird aus recent/ statt now/ gelesen und
standardmäßig der abgeschlossene UTC-Vortag ausgewertet. Es werden keine
Karten erzeugt; die Tageswerte werden in data/observations/dwd/daily abgelegt.

Benötigt ausschließlich die Python-Standardbibliothek.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
import os
import re
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen


# ============================================================
# KONFIGURATION
# ============================================================

DWD_10MINUTES_BASE_URL = (
    "https://opendata.dwd.de/climate_environment/CDC/"
    "observations_germany/climate/10_minutes/"
)

MAX_WORKERS = 16
REQUEST_TIMEOUT = 120
MAX_RETRIES = 3
USER_AGENT = "DWD-Live-Daily-Archive/1.0"

# Gleiche Messgrößen und Aggregationsarten wie im vorhandenen Live-Skript.
PARAMETER_DATASETS = {
    "TTT": {
        "directory": "air_temperature",
        "pattern": re.compile(r"10minutenwerte_TU_(\d{5})_akt\.zip$", re.IGNORECASE),
        "field": "TT_10",
        "operation": "mean",
        "output_field": "temperatur_mittel_c",
        "decimals": 2,
        "minimum_values": 120,
    },
    "EXTREMA": {
        "directory": "extreme_temperature",
        "pattern": re.compile(r"10minutenwerte_extrema_temp_(\d{5})_akt\.zip$", re.IGNORECASE),
        "fields": {"temperatur_max_c": "TX_10", "temperatur_min_c": "TN_10"},
        "operation": "extrema",
        "decimals": 2,
        "minimum_values": 120,
    },
    "SunD1": {
        "directory": "solar",
        "pattern": re.compile(r"10minutenwerte_SOLAR_(\d{5})_akt\.zip$", re.IGNORECASE),
        "field": "SD_10",
        "operation": "sum",
        "output_field": "sonnenscheindauer_h",
        "decimals": 2,
        "minimum_values": 130,
    },
    "RR1c": {
        "directory": "precipitation",
        "pattern": re.compile(r"10minutenwerte_nieder_(\d{5})_akt\.zip$", re.IGNORECASE),
        "field": "RWS_10",
        "operation": "sum",
        "output_field": "niederschlag_mm",
        "decimals": 1,
        "minimum_values": 130,
    },
}

OUTPUT_COLUMNS = (
    "datum",
    "station_id",
    "name",
    "bundesland",
    "latitude",
    "longitude",
    "stationshoehe",
    "temperatur_mittel_c",
    "temperatur_max_c",
    "temperatur_min_c",
    "niederschlag_mm",
    "sonnenscheindauer_h",
    "qn_4",
)


# ============================================================
# VERZEICHNISLISTE UND HTTP
# ============================================================

class DirectoryLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value:
                self.links.append(value)
                break


def log(message: str) -> None:
    print(message, flush=True)


def request_bytes(url: str) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                return response.read()
        except HTTPError as exc:
            last_error = exc
            if exc.code == 404:
                raise
        except (URLError, TimeoutError, OSError) as exc:
            last_error = exc
        if attempt < MAX_RETRIES:
            time.sleep(attempt * 2)
    raise RuntimeError(f"Download fehlgeschlagen: {url}: {last_error}")


def get_recent_file_index(parameter: str) -> tuple[str, dict[str, str]]:
    config = PARAMETER_DATASETS[parameter]
    recent_url = urljoin(
        DWD_10MINUTES_BASE_URL,
        f"{config['directory']}/recent/",
    )
    html = request_bytes(recent_url).decode("utf-8", errors="replace")
    parser = DirectoryLinks()
    parser.feed(html)

    result: dict[str, str] = {}
    for link in parser.links:
        filename = link.rsplit("/", 1)[-1]
        match = config["pattern"].fullmatch(filename)
        if match:
            result[match.group(1)] = filename

    return recent_url, result


# ============================================================
# REPOSITORY UND STATIONEN
# ============================================================

def find_repo_root() -> Path:
    script_dir = Path(__file__).resolve().parent
    for candidate in (script_dir, *script_dir.parents):
        station_file = candidate / "data" / "reference" / "germany" / "stations.csv"
        if station_file.is_file():
            return candidate
    raise FileNotFoundError(
        "Repository nicht gefunden. Erwartet wird "
        "data/reference/germany/stations.csv innerhalb des Repositorys."
    )


def load_stations(path: Path) -> dict[str, dict[str, str]]:
    stations: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Keine Kopfzeile in {path}")
        reader.fieldnames = [
            str(name).strip().lstrip("\ufeff") for name in reader.fieldnames
        ]
        required = {
            "station_id", "name", "bundesland", "latitude", "longitude", "stationshoehe"
        }
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Fehlende Spalten in {path}: {', '.join(sorted(missing))}"
            )

        for row in reader:
            raw_id = str(row.get("station_id", "")).strip()
            if not re.fullmatch(r"\d{1,5}", raw_id):
                continue
            station_id = raw_id.zfill(5)
            stations[station_id] = {
                "station_id": station_id,
                "name": str(row.get("name", "")).strip(),
                "bundesland": str(row.get("bundesland", "")).strip(),
                "latitude": str(row.get("latitude", "")).strip(),
                "longitude": str(row.get("longitude", "")).strip(),
                "stationshoehe": str(row.get("stationshoehe", "")).strip(),
            }

    if not stations:
        raise RuntimeError(f"Keine gültigen Stationen in {path} gefunden.")
    return stations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Importiert die DWD-10-Minuten-Tageswerte des Vortages."
    )
    parser.add_argument(
        "--date",
        help="Messdatum im Format YYYY-MM-DD; Standard ist der UTC-Vortag.",
    )
    return parser.parse_args()


def get_target_date(value: str | None) -> date:
    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    if value:
        try:
            requested = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("--date muss das Format YYYY-MM-DD haben.") from exc
        if requested > yesterday:
            raise ValueError(
                f"{requested:%Y-%m-%d} ist noch kein abgeschlossener UTC-Vortag. "
                f"Zulässig ist höchstens {yesterday:%Y-%m-%d}."
            )
        return requested
    return yesterday


# ============================================================
# DWD-DATEN EINLESEN – AGGREGATION WIE IM LIVE-SKRIPT
# ============================================================

def parse_nullable_decimal(value: object) -> float | None:
    text = "" if value is None else str(value).strip().replace(",", ".")
    if not text:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number <= -999 or number >= 9990:
        return None
    return number


def read_product_text(archive_bytes: bytes, required_fields: set[str]) -> tuple[str, str]:
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        text_files = [
            item for item in archive.namelist()
            if item.lower().endswith(".txt")
            and not Path(item).name.lower().startswith("metadaten")
        ]
        for filename in text_files:
            text = archive.read(filename).decode("cp1252", errors="replace")
            reader = csv.DictReader(io.StringIO(text), delimiter=";")
            if not reader.fieldnames:
                continue
            headers = {
                str(name).strip().lstrip("\ufeff") for name in reader.fieldnames
            }
            if required_fields.issubset(headers):
                return filename, text
    raise ValueError(
        "Keine passende produkt_zehn_*.txt-Datei mit den erwarteten Spalten "
        f"gefunden: {', '.join(sorted(required_fields))}"
    )


def aggregate_station_day(
    archive_bytes: bytes,
    parameter: str,
    target_date: date,
) -> dict[str, float] | None:
    config = PARAMETER_DATASETS[parameter]
    if parameter == "EXTREMA":
        required = {"MESS_DATUM", "TX_10", "TN_10"}
    else:
        required = {"MESS_DATUM", str(config["field"])}

    filename, content = read_product_text(archive_bytes, required)
    reader = csv.DictReader(io.StringIO(content), delimiter=";")
    if not reader.fieldnames:
        raise ValueError(f"Ungültige CSV-Kopfzeile in {filename}")
    reader.fieldnames = [
        str(name).strip().lstrip("\ufeff") for name in reader.fieldnames
    ]

    target_string = target_date.strftime("%Y%m%d")
    observations: list[tuple[str, dict[str, float]]] = []

    for row in reader:
        raw_timestamp = str(row.get("MESS_DATUM", "")).strip()
        digits = re.sub(r"\D", "", raw_timestamp)
        if len(digits) < 8 or digits[:8] != target_string:
            continue

        if parameter == "EXTREMA":
            tx = parse_nullable_decimal(row.get("TX_10"))
            tn = parse_nullable_decimal(row.get("TN_10"))
            # Wie im Live-Skript: Ein 10-Minuten-Satz zählt nur, wenn beide
            # Extremwerte gültig sind.
            if tx is None or tn is None:
                raise ValueError(f"Messlücke bei TX_10/TN_10 um {raw_timestamp}")
            observations.append((digits, {"temperatur_max_c": tx, "temperatur_min_c": tn}))
        else:
            value = parse_nullable_decimal(row.get(str(config["field"])))
            if value is not None:
                observations.append((digits, {str(config["output_field"]): value}))

    if not observations:
        return None

    observations.sort(key=lambda item: item[0])
    minimum = int(config["minimum_values"])
    if len(observations) < minimum:
        raise ValueError(
            f"nur {len(observations)}/144 gültige Messzeitpunkte; "
            f"mindestens {minimum} erforderlich"
        )

    if parameter == "EXTREMA":
        # Dasselbe Prinzip wie im Live-Skript: höchste TX_10 und niedrigste TN_10.
        timestamps = [item[0] for item in observations]
        for previous, current in zip(timestamps, timestamps[1:]):
            previous_format = "%Y%m%d%H%M" if len(previous) >= 12 else "%Y%m%d%H"
            current_format = "%Y%m%d%H%M" if len(current) >= 12 else "%Y%m%d%H"
            previous_dt = datetime.strptime(previous[:12] if len(previous) >= 12 else previous[:10], previous_format)
            current_dt = datetime.strptime(current[:12] if len(current) >= 12 else current[:10], current_format)
            if current_dt - previous_dt != timedelta(minutes=10):
                raise ValueError("Messlücke im 10-Minuten-Raster")
        return {
            "temperatur_max_c": round(max(item[1]["temperatur_max_c"] for item in observations), 2),
            "temperatur_min_c": round(min(item[1]["temperatur_min_c"] for item in observations), 2),
        }

    output_field = str(config["output_field"])
    values = [item[1][output_field] for item in observations]
    if config["operation"] == "mean":
        aggregate = sum(values) / len(values)
    else:
        # SD_10 und RWS_10 sind Intervallsummen; analog zum Live-Skript
        # werden die gültigen 10-Minuten-Werte zum Tageswert addiert.
        aggregate = sum(values)
    return {output_field: round(aggregate, int(config["decimals"]))}


def read_station_product(
    station_id: str,
    filename: str,
    recent_url: str,
    parameter: str,
    target_date: date,
) -> tuple[str, dict[str, float] | None, str | None]:
    try:
        payload = request_bytes(urljoin(recent_url, filename))
        result = aggregate_station_day(payload, parameter, target_date)
        if result is None:
            return station_id, None, "keine Messwerte für den gewünschten Tag"
        return station_id, result, None
    except Exception as exc:
        return station_id, None, str(exc)


def collect_parameter(
    parameter: str,
    stations: dict[str, dict[str, str]],
    target_date: date,
) -> dict[str, dict[str, float]]:
    config = PARAMETER_DATASETS[parameter]
    recent_url, file_index = get_recent_file_index(parameter)
    available_ids = sorted(set(stations) & set(file_index))

    log(f"\n{parameter}: {config['directory']}/recent")
    log(f"  Stationsarchive: {len(available_ids)} von {len(stations)}")
    if not available_ids:
        raise RuntimeError(f"Keine recent-Archive für {parameter} und unsere Stationen gefunden.")

    results: dict[str, dict[str, float]] = {}
    errors: Counter[str] = Counter()
    error_examples: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                read_station_product,
                station_id,
                file_index[station_id],
                recent_url,
                parameter,
                target_date,
            ): station_id
            for station_id in available_ids
        }
        for future in as_completed(futures):
            station_id, values, error = future.result()
            if values is not None:
                results[station_id] = values
            elif error:
                errors[error] += 1
                if len(error_examples) < 5:
                    error_examples.append((station_id, error))

    log(f"  Vollständige Tageswerte: {len(results)} Stationen")
    if errors:
        log(f"  Nicht übernommen: {sum(errors.values())} Archive (kein Tageswert/ungültige Reihe).")
        for station_id, message in error_examples:
            log(f"    Beispiel {station_id}: {message}")

    if not results:
        raise RuntimeError(
            f"Für {parameter} konnten keine vollständigen Tageswerte für "
            f"{target_date:%Y-%m-%d} aus recent gelesen werden."
        )
    return results


# ============================================================
# MONATSARCHIV AKTUALISIEREN
# ============================================================

def read_existing_month(
    path: Path,
) -> tuple[list[str], dict[tuple[str, str], dict[str, str]]]:
    if not path.exists():
        return list(OUTPUT_COLUMNS), {}

    rows: dict[tuple[str, str], dict[str, str]] = {}
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        if not reader.fieldnames:
            raise ValueError(f"Keine CSV-Kopfzeile in {path}")
        fieldnames = [str(name).strip().lstrip("\ufeff") for name in reader.fieldnames]
        missing = set(OUTPUT_COLUMNS) - set(fieldnames)
        if missing:
            raise ValueError(
                "Vorhandene Monatsdatei hat ein unerwartetes Schema; "
                f"fehlend: {', '.join(sorted(missing))}. Datei bleibt unverändert."
            )
        for source_row in reader:
            row = {column: str(source_row.get(column, "") or "") for column in fieldnames}
            key = (row.get("datum", ""), row.get("station_id", ""))
            if all(key):
                rows[key] = row
    return fieldnames, rows


def write_month(
    path: Path,
    target_date: date,
    stations: dict[str, dict[str, str]],
    product_results: dict[str, dict[str, dict[str, float]]],
) -> tuple[int, int, dict[str, int]]:
    fieldnames, existing = read_existing_month(path)
    before = len(existing)
    updated_counts: dict[str, int] = {}
    touched: set[tuple[str, str]] = set()

    for parameter, station_results in product_results.items():
        changed = 0
        for station_id, measurements in station_results.items():
            station = stations.get(station_id)
            if station is None:
                continue
            key = (target_date.isoformat(), station_id)
            row = existing.get(key)
            if row is None:
                row = {column: "" for column in fieldnames}
                row.update(station)
                row["datum"] = target_date.isoformat()
                existing[key] = row
            for output_field, value in measurements.items():
                decimals = 1 if output_field == "niederschlag_mm" else 2
                row[output_field] = f"{value:.{decimals}f}"
            touched.add(key)
            changed += 1
        updated_counts[parameter] = changed

    if not touched:
        raise RuntimeError("Keine Stationswerte zum Speichern; Monatsdatei bleibt unverändert.")

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        with gzip.open(temp_path, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
                delimiter=";",
                lineterminator="\n",
                extrasaction="ignore",
            )
            writer.writeheader()
            for key in sorted(existing):
                writer.writerow(existing[key])
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return before, len(existing), updated_counts


# ============================================================
# HAUPTPROGRAMM
# ============================================================

def main() -> int:
    args = parse_args()
    try:
        repo_root = find_repo_root()
        stations = load_stations(
            repo_root / "data" / "reference" / "germany" / "stations.csv"
        )
        target_date = get_target_date(args.date)
        output_file = (
            repo_root / "data" / "observations" / "dwd" / "daily"
            / f"{target_date:%Y-%m}.csv.gz"
        )

        log("DWD-Live-Daten: Vortagsimport startet ...")
        log(f"Auswertungstag: {target_date:%d.%m.%Y} (UTC-Kalendertag)")
        log(f"Stationen aus stations.csv: {len(stations)}")
        log("Quellen: ausschließlich DWD recent/; now/ wird nicht verwendet.")
        log(f"Zielarchiv: {output_file.relative_to(repo_root)}")

        # Gleiche Reihenfolge und Messgrößen wie im Live-Skript, ergänzt um
        # TX_10/TN_10 aus dessen separatem extreme_temperature-Zweig.
        product_results: dict[str, dict[str, dict[str, float]]] = {}
        for parameter in ("TTT", "EXTREMA", "SunD1", "RR1c"):
            product_results[parameter] = collect_parameter(
                parameter, stations, target_date
            )

        before, after, counts = write_month(
            output_file, target_date, stations, product_results
        )

        log("\nImport abgeschlossen.")
        log(f"Tagesmitteltemperatur (TT_10): {counts['TTT']} Stationen")
        log(f"Tageshöchst-/Tiefsttemperatur (TX_10/TN_10): {counts['EXTREMA']} Stationen")
        log(f"Sonnenscheindauer (SD_10): {counts['SunD1']} Stationen")
        log(f"Niederschlag (RWS_10): {counts['RR1c']} Stationen")
        log(f"Datensätze vorher/nachher: {before:,} / {after:,}")
        log(f"Gespeichert: {output_file}")
        log("Nicht gelieferte Stationswerte und andere Tage bleiben unverändert.")
        return 0

    except Exception as exc:
        log(f"FEHLER: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
