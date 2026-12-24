#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Erstellt das DWD-Tageswertearchiv aus einer tagesweise gewählten DWD-Quelle.

Vor 11:00 MEZ bzw. 12:00 MESZ (10:00 UTC) werden ausschließlich die
10-Minuten-now-Produkte verwendet.

Ab 11:00 MEZ bzw. 12:00 MESZ wird geprüft, ob daily/kl/recent tatsächlich
Messwerte für den Vortag enthält. Sind solche Werte vorhanden, werden die
KL-Tageswerte und ergänzend die stündliche Windrichtung aus hourly/wind/recent
verwendet. Andernfalls erfolgt der vollständige Rückfall auf 10_minutes/*/now.

Pro Auswertungstag wird genau eine Tagesquelle gewählt. Werte aus now und
daily/recent werden niemals stationen- oder parameterweise vermischt.
Die Ausgabe bleibt kompatibel zum Monatsarchiv dwd_YYYY-MM.csv.gz.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
import os
import re
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests


# ============================================================================
# KONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[2]
STATION_LIST = REPO_ROOT / "data" / "reference" / "germany" / "stationen_extreme.csv"
OUTPUT_DIR = BASE_DIR / "output"
LEGACY_OUTPUT_FILE = OUTPUT_DIR / "dwd_tageswerte.csv"
ARCHIVE_PREFIX = "dwd_"

DWD_BASE_URL = (
    "https://opendata.dwd.de/climate_environment/CDC/"
    "observations_germany/climate/10_minutes/"
)

MAX_WORKERS = 16
REQUEST_TIMEOUT = (15, 120)
MAX_RETRIES = 3
USER_AGENT = "DWD-10-Minute-Now-Daily-Archive/1.0"

# Verwendete Felder sind anhand der DWD-Produktdefinitionen benannt.
# Die Dateien werden anhand ihrer Kopfzeile gelesen, nicht über feste Spaltennummern.
NOW_DATASETS = {
    "air_temperature": {
        "pattern": re.compile(r"10minutenwerte_TU_(\d{5})_now\.zip", re.IGNORECASE),
        "fields": ("PP_10", "TT_10", "TM5_10", "RF_10", "TD_10"),
        "minimum_values": 120,
    },
    "extreme_temperature": {
        "pattern": re.compile(r"10minutenwerte_extrema_temp_(\d{5})_now\.zip", re.IGNORECASE),
        "fields": ("TX_10", "TN_10"),
        "minimum_values": 120,
    },
    "solar": {
        "pattern": re.compile(r"10minutenwerte_SOLAR_(\d{5})_now\.zip", re.IGNORECASE),
        "fields": ("SD_10",),
        "minimum_values": 130,
    },
    "precipitation": {
        "pattern": re.compile(r"10minutenwerte_nieder_(\d{5})_now\.zip", re.IGNORECASE),
        "fields": ("RWS_10",),
        "minimum_values": 130,
    },
    "wind": {
        "pattern": re.compile(r"10minutenwerte_wind_(\d{5})_now\.zip", re.IGNORECASE),
        "fields": ("FF_10", "DD_10"),
        "minimum_values": 120,
    },
    "extreme_wind": {
        "pattern": re.compile(r"10minutenwerte_extrema_wind_(\d{5})_now\.zip", re.IGNORECASE),
        "fields": ("FX_10",),
        "minimum_values": 120,
    },
}

NUMERIC_FIELDS = (
    "FX", "FM", "RSK", "SDK", "SHK_TAG", "NM", "VPM", "PM",
    "TMK", "UPM", "TXK", "TNK", "TGK",
)
CATEGORICAL_FIELDS = ("RSKF", "QN_3", "QN_4")

OUTPUT_COLUMNS = [
    "datum", "record_type", "region", "station_id", "name", "bundesland",
    "anzahl_stationen", "QN_3", "FX_ms", "FM_ms", "QN_4", "RSK_mm",
    "RSKF_code", "SDK_h", "SHK_TAG_cm", "NM_achtel", "VPM_hPa", "PM_hPa",
    "TMK_C", "UPM_prozent", "TXK_C", "TNK_C", "TGK_C",
    "TRK_berechnet_C", "windrichtung_vorherrschend", "windrichtung_grad",
    "windrichtung_anzahl_stunden",
]

OUTPUT_FIELD_MAP = {
    "FX": "FX_ms",
    "FM": "FM_ms",
    "RSK": "RSK_mm",
    "RSKF": "RSKF_code",
    "SDK": "SDK_h",
    "SHK_TAG": "SHK_TAG_cm",
    "NM": "NM_achtel",
    "VPM": "VPM_hPa",
    "PM": "PM_hPa",
    "TMK": "TMK_C",
    "UPM": "UPM_prozent",
    "TXK": "TXK_C",
    "TNK": "TNK_C",
    "TGK": "TGK_C",
    "QN_3": "QN_3",
    "QN_4": "QN_4",
}

STATE_CODES = {
    "BW": "Baden-Württemberg", "BY": "Bayern", "BE": "Berlin",
    "BB": "Brandenburg", "HB": "Bremen", "HH": "Hamburg",
    "HE": "Hessen", "MV": "Mecklenburg-Vorpommern", "NI": "Niedersachsen",
    "NW": "Nordrhein-Westfalen", "RP": "Rheinland-Pfalz", "SL": "Saarland",
    "SN": "Sachsen", "ST": "Sachsen-Anhalt", "SH": "Schleswig-Holstein",
    "TH": "Thüringen",
}

COMPASS_16 = (
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
)


# ============================================================================
# HTTP, DATEIEN UND BASISFUNKTIONEN
# ============================================================================


def log(message: str) -> None:
    print(message, flush=True)


def download(url: str) -> bytes:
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
    raise RuntimeError(f"Download fehlgeschlagen: {url}: {last_error}")


def download_text(url: str) -> str:
    return download(url).decode("utf-8", errors="replace")


def get_file_index(directory: str, pattern: re.Pattern[str]) -> dict[str, str]:
    html = download_text(DWD_BASE_URL + directory + "/now/")
    links = re.findall(r"href=[\"']([^\"']+)[\"']", html, flags=re.IGNORECASE)
    result: dict[str, str] = {}
    for link in links:
        filename = os.path.basename(link)
        match = pattern.fullmatch(filename)
        if match:
            result[match.group(1)] = filename
    return result


def parse_number(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", ".")
    if not text:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number <= -999:
        return None
    return number


def parse_code(value: object) -> str | None:
    number = parse_number(value)
    if number is None:
        return None
    return str(int(number)) if number.is_integer() else str(number)


def parse_timestamp(value: object) -> datetime | None:
    text = str(value or "").strip()
    for fmt in ("%Y%m%d%H%M", "%Y%m%d%H"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return None


def normalize_station_id(value: object) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text.zfill(5) if re.fullmatch(r"\d{1,5}", text) else ""


def normalize_state(value: object) -> str:
    text = str(value or "").strip()
    return STATE_CODES.get(text.upper(), text)


def parse_product_zip(payload: bytes) -> list[dict[str, str]]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entry = next(
            (
                item for item in archive.infolist()
                if item.filename.lower().endswith(".txt")
                and os.path.basename(item.filename).lower().startswith("produkt_zehn_")
            ),
            None,
        )
        if entry is None:
            raise ValueError("Keine produkt_zehn_*.txt-Datei im ZIP-Archiv.")
        text = archive.read(entry).decode("cp1252", errors="replace")

    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    if not reader.fieldnames:
        raise ValueError("Leere oder ungültige Kopfzeile im DWD-10-Minuten-Archiv.")

    normalized_names = {
        str(name).strip().lstrip("\ufeff").upper(): name
        for name in reader.fieldnames
    }
    if "MESS_DATUM" not in normalized_names:
        raise ValueError("DWD-10-Minuten-Datei enthält keine Spalte MESS_DATUM.")

    rows: list[dict[str, str]] = []
    for raw in reader:
        row = {
            str(key).strip().lstrip("\ufeff").upper(): str(value or "").strip()
            for key, value in raw.items()
            if key is not None
        }
        if row:
            rows.append(row)
    return rows


def load_station_list() -> dict[str, dict[str, str]]:
    if not STATION_LIST.is_file():
        raise FileNotFoundError(f"Stationsliste nicht gefunden: {STATION_LIST}")

    stations: dict[str, dict[str, str]] = {}
    with STATION_LIST.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        if not reader.fieldnames:
            raise ValueError("stationen_extreme.csv besitzt keine Kopfzeile.")
        field_map = {str(name).strip().lower(): name for name in reader.fieldnames}
        required = {"station_id", "name", "bundesland"}
        missing = required - set(field_map)
        if missing:
            raise ValueError(
                "Fehlende Spalten in stationen_extreme.csv: "
                + ", ".join(sorted(missing))
            )

        for row in reader:
            station_id = normalize_station_id(row.get(field_map["station_id"]))
            name = str(row.get(field_map["name"], "") or "").strip()
            state = normalize_state(row.get(field_map["bundesland"]))
            if station_id and name and state:
                stations[station_id] = {
                    "station_id": station_id,
                    "name": name,
                    "bundesland": state,
                }

    if not stations:
        raise RuntimeError("In stationen_extreme.csv wurden keine Stationen gefunden.")
    log(f"Stationsliste: {len(stations)} Stationen")
    return stations


def index_now_products(stations: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    indices: dict[str, dict[str, str]] = {}
    for dataset, config in NOW_DATASETS.items():
        try:
            full_index = get_file_index(dataset, config["pattern"])
        except Exception as exc:
            log(f"WARNUNG: DWD-Verzeichnis 10_minutes/{dataset}/now nicht lesbar: {exc}")
            full_index = {}
        indices[dataset] = {
            station_id: full_index[station_id]
            for station_id in stations
            if station_id in full_index
        }
        log(
            f"10_minutes/{dataset}/now: {len(indices[dataset])} von "
            f"{len(stations)} Stationsarchiven"
        )

    if not indices.get("air_temperature") or not indices.get("extreme_temperature"):
        raise RuntimeError(
            "Die DWD-now-Verzeichnisse air_temperature und/oder extreme_temperature "
            "liefern keine Stationsarchive."
        )
    return indices


# ============================================================================
# 10-MINUTEN-AGGREGATION
# ============================================================================


def circular_mean(directions: list[float]) -> float | None:
    if not directions:
        return None
    radians = [math.radians(value % 360.0) for value in directions]
    sin_mean = sum(math.sin(value) for value in radians) / len(radians)
    cos_mean = sum(math.cos(value) for value in radians) / len(radians)
    if abs(sin_mean) < 1e-12 and abs(cos_mean) < 1e-12:
        return None
    return math.degrees(math.atan2(sin_mean, cos_mean)) % 360.0


def summarize_wind_directions(directions: list[float], timestamps: list[datetime]) -> dict[str, Any]:
    valid = [value % 360.0 for value in directions if math.isfinite(value) and 0 <= value <= 360]
    if not valid:
        return {
            "windrichtung_vorherrschend": None,
            "windrichtung_grad": None,
            "windrichtung_anzahl_stunden": None,
        }

    sectors = [int(((value + 11.25) % 360.0) // 22.5) for value in valid]
    counts = Counter(sectors)
    highest = max(counts.values())
    tied = [sector for sector, count in counts.items() if count == highest]
    mean_direction = circular_mean(valid)

    if mean_direction is not None and len(tied) > 1:
        def angular_distance(first: float, second: float) -> float:
            return abs((first - second + 180.0) % 360.0 - 180.0)
        prevailing = min(tied, key=lambda sector: angular_distance(sector * 22.5, mean_direction))
    else:
        prevailing = min(tied)

    # Die bestehende Ausgabespalte zählt Stunden. Aus 10-Minuten-Werten wird
    # deshalb die Zahl unterschiedlicher UTC-Stunden und nicht die Zahl der Zeilen.
    hour_count = len({stamp.replace(minute=0, second=0, microsecond=0) for stamp in timestamps})
    return {
        "windrichtung_vorherrschend": COMPASS_16[prevailing],
        "windrichtung_grad": mean_direction,
        "windrichtung_anzahl_stunden": hour_count,
    }


def read_station_dataset(
    station_id: str,
    dataset: str,
    filename: str,
    target_date: date,
) -> tuple[str, str, dict[str, Any] | None, str | None]:
    config = NOW_DATASETS[dataset]
    url = DWD_BASE_URL + dataset + "/now/" + filename
    try:
        rows = parse_product_zip(download(url))
        start = datetime.combine(target_date, datetime.min.time(), tzinfo=timezone.utc)
        end = start + timedelta(hours=23, minutes=50)
        selected: list[tuple[datetime, dict[str, str]]] = []

        for row in rows:
            stamp = parse_timestamp(row.get("MESS_DATUM"))
            if stamp is None or stamp < start or stamp > end:
                continue
            selected.append((stamp, row))

        if not selected:
            return station_id, dataset, None, "keine Messwerte für den gewünschten UTC-Tag"

        selected.sort(key=lambda item: item[0])
        required_count = int(config["minimum_values"])

        if dataset == "air_temperature":
            fields = {
                field: [parse_number(row.get(field)) for _, row in selected]
                for field in config["fields"]
            }
            result: dict[str, Any] = {}
            output_map = {
                "PP_10": ("PM", "mean"),
                "TT_10": ("TMK", "mean"),
                "TM5_10": ("TGK", "min"),
                "RF_10": ("UPM", "mean"),
            }
            for source, (target, operation) in output_map.items():
                values = [value for value in fields[source] if value is not None]
                if len(values) >= required_count:
                    result[target] = sum(values) / len(values) if operation == "mean" else min(values)

            humidity_values = fields["TD_10"]
            valid_dewpoints = [value for value in humidity_values if value is not None]
            if len(valid_dewpoints) >= required_count:
                # Dampfdruck aus dem DWD-Taupunkt nach Magnus; keine Schätzung
                # aus einer fremden Messgröße.
                vapor_pressures = [
                    6.112 * math.exp((17.62 * value) / (243.12 + value))
                    for value in valid_dewpoints
                    if abs(243.12 + value) > 1e-9
                ]
                if vapor_pressures:
                    result["VPM"] = sum(vapor_pressures) / len(vapor_pressures)

            qn_values = [parse_code(row.get("QN")) for _, row in selected]
            qn_values = [value for value in qn_values if value is not None]
            if qn_values:
                result["QN_4"] = Counter(qn_values).most_common(1)[0][0]

            if not any(key in result for key in ("TMK", "PM", "TGK", "UPM")):
                return station_id, dataset, None, "zu wenige gültige Temperatur-/Feuchtewerte"
            return station_id, dataset, result, None

        if dataset == "extreme_temperature":
            paired: list[tuple[datetime, float, float]] = []
            for stamp, row in selected:
                tx = parse_number(row.get("TX_10"))
                tn = parse_number(row.get("TN_10"))
                if tx is None or tn is None:
                    return station_id, dataset, None, f"Messlücke bei TX_10/TN_10 um {row.get('MESS_DATUM', '')}"
                paired.append((stamp, tx, tn))
            if len(paired) < required_count:
                return station_id, dataset, None, f"nur {len(paired)}/144 gültige Messzeitpunkte"
            for previous, current in zip(paired, paired[1:]):
                if current[0] - previous[0] != timedelta(minutes=10):
                    return station_id, dataset, None, "Messlücke im 10-Minuten-Raster"
            return station_id, dataset, {
                "TXK": max(item[1] for item in paired),
                "TNK": min(item[2] for item in paired),
            }, None

        if dataset == "solar":
            values = [parse_number(row.get("SD_10")) for _, row in selected]
            values = [value for value in values if value is not None]
            if len(values) < required_count:
                return station_id, dataset, None, f"nur {len(values)}/144 gültige Sonnenscheinwerte"
            # SD_10 wird wie im bisherigen Live-Skript zuerst auf ganze Minuten
            # gerundet und danach wieder in Stunden umgerechnet.
            sunshine_minutes = sum(int(round(value * 60.0)) for value in values)
            return station_id, dataset, {"SDK": sunshine_minutes / 60.0}, None

        if dataset == "precipitation":
            values = [parse_number(row.get("RWS_10")) for _, row in selected]
            values = [value for value in values if value is not None]
            if len(values) < required_count:
                return station_id, dataset, None, f"nur {len(values)}/144 gültige Niederschlagswerte"
            return station_id, dataset, {"RSK": sum(values)}, None

        if dataset == "wind":
            speeds = [parse_number(row.get("FF_10")) for _, row in selected]
            speed_values = [value for value in speeds if value is not None]
            direction_pairs = [
                (stamp, parse_number(row.get("DD_10")))
                for stamp, row in selected
            ]
            direction_pairs = [
                (stamp, value) for stamp, value in direction_pairs
                if value is not None and 0 <= value <= 360
            ]
            if len(speed_values) >= required_count:
                result = {"FM": sum(speed_values) / len(speed_values)}
            else:
                result = {}
            if len(direction_pairs) >= required_count:
                result["_wind_directions"] = [value for _, value in direction_pairs]
                result["_wind_timestamps"] = [stamp for stamp, _ in direction_pairs]
            qn_values = [parse_code(row.get("QN")) for _, row in selected]
            qn_values = [value for value in qn_values if value is not None]
            if qn_values:
                result["QN_3"] = Counter(qn_values).most_common(1)[0][0]
            if result:
                return station_id, dataset, result, None
            return station_id, dataset, None, f"nur {len(speed_values)}/144 gültige Windmesswerte"

        if dataset == "extreme_wind":
            values = [parse_number(row.get("FX_10")) for _, row in selected]
            values = [value for value in values if value is not None]
            if len(values) < required_count:
                return station_id, dataset, None, f"nur {len(values)}/144 gültige Böenwerte"
            return station_id, dataset, {"FX": max(values)}, None

        return station_id, dataset, None, "unbekannter DWD-Datensatz"

    except Exception as exc:
        return station_id, dataset, None, str(exc)


def process_daily_stations(
    stations: dict[str, dict[str, str]],
    file_indices: dict[str, dict[str, str]],
    target_date: date,
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    jobs: list[tuple[str, str, str]] = []
    for dataset, station_files in file_indices.items():
        for station_id, filename in station_files.items():
            jobs.append((station_id, dataset, filename))

    log(f"Lade DWD-10-Minuten-now-Tageswerte für {len(jobs)} Stations-/Produktarchive ...")
    station_data: dict[str, dict[str, Any]] = {}
    wind_data: dict[str, tuple[list[float], list[datetime]]] = {}
    errors: Counter[tuple[str, str]] = Counter()
    examples: list[tuple[str, str, str]] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(read_station_dataset, station_id, dataset, filename, target_date):
                (station_id, dataset)
            for station_id, dataset, filename in jobs
        }
        completed = 0
        for future in as_completed(futures):
            station_id, dataset = futures[future]
            completed += 1
            try:
                result_station, result_dataset, values, error = future.result()
            except Exception as exc:  # defensive: worker reports errors itself
                result_station, result_dataset, values, error = station_id, dataset, None, str(exc)

            if values is not None:
                record = station_data.setdefault(
                    result_station,
                    {
                        **stations[result_station],
                        "datum": target_date.isoformat(),
                        **{field: None for field in NUMERIC_FIELDS},
                        **{field: None for field in CATEGORICAL_FIELDS},
                    },
                )
                for key, value in values.items():
                    if key == "_wind_directions":
                        directions = list(value)
                        timestamps = list(values.get("_wind_timestamps", []))
                        wind_data[result_station] = (directions, timestamps)
                    elif key != "_wind_timestamps":
                        record[key] = value
            elif error:
                errors[(result_dataset, error)] += 1
                if len(examples) < 12:
                    examples.append((result_station, result_dataset, error))

            if completed % 100 == 0 or completed == len(futures):
                log(f"  10-Minuten-Archive verarbeitet: {completed}/{len(futures)}")

    if errors:
        log(f"Nicht übernommene Stations-/Produktarchive: {sum(errors.values())}")
        for station_id, dataset, message in examples:
            log(f"  Beispiel {station_id} ({dataset}): {message}")

    results: list[dict[str, Any]] = []
    for station_id, record in station_data.items():
        tx = record.get("TXK")
        tn = record.get("TNK")
        record["TRK_berechnet_C"] = tx - tn if tx is not None and tn is not None else None
        directions, timestamps = wind_data.get(station_id, ([], []))
        record.update(summarize_wind_directions(directions, timestamps))
        results.append(record)

    results.sort(key=lambda row: row["station_id"])
    temperature_count = sum(row.get("TMK") is not None for row in results)
    extrema_count = sum(row.get("TXK") is not None and row.get("TNK") is not None for row in results)
    if not results or temperature_count == 0 or extrema_count == 0:
        raise RuntimeError(
            f"Aus den DWD-10-Minuten-now-Archiven konnten für den "
            f"{target_date:%d.%m.%Y} keine verwertbaren Temperatur- und Extremwerte "
            "erzeugt werden. Das bestehende CSV-Archiv bleibt unverändert."
        )

    log(f"Tageswerte erfolgreich: {len(results)} Stationen")
    for field in NUMERIC_FIELDS:
        count = sum(record.get(field) is not None for record in results)
        if count:
            log(f"  {field}: {count} Stationen")
    return results, wind_data


# ============================================================================
# DWD DAILY/RECENT – VORTAGSPRÜFUNG UND STUNDEN-WINDRICHTUNG
# ============================================================================

DAILY_RECENT_URL = (
    "https://opendata.dwd.de/climate_environment/CDC/"
    "observations_germany/climate/daily/kl/recent/"
)
WIND_HOURLY_RECENT_URL = (
    "https://opendata.dwd.de/climate_environment/CDC/"
    "observations_germany/climate/hourly/wind/recent/"
)
DAILY_RECENT_PATTERN = re.compile(
    r"tageswerte_KL_(\d{5})_akt\.zip", re.IGNORECASE
)
WIND_HOURLY_RECENT_PATTERN = re.compile(
    r"stundenwerte_FF_(\d{5})_akt\.zip", re.IGNORECASE
)


def get_recent_file_index(
    directory_url: str,
    pattern: re.Pattern[str],
) -> dict[str, str]:
    """Liest die tatsächlich angebotenen Stationsarchive eines recent-Verzeichnisses."""
    html = download_text(directory_url)
    links = re.findall(r"href=[\"']([^\"']+)[\"']", html, flags=re.IGNORECASE)
    result: dict[str, str] = {}
    for link in links:
        filename = os.path.basename(link.split("?", 1)[0])
        match = pattern.fullmatch(filename)
        if match:
            result[match.group(1)] = filename
    return result


def parse_recent_product_zip(payload: bytes, filename_prefix: str) -> list[dict[str, str]]:
    """Liest die zum KL- bzw. Stundenprodukt gehörende Textdatei aus einem DWD-ZIP."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entry = next(
            (
                item for item in archive.infolist()
                if item.filename.lower().endswith(".txt")
                and os.path.basename(item.filename).lower().startswith(filename_prefix)
            ),
            None,
        )
        if entry is None:
            raise ValueError(
                f"Keine {filename_prefix}*.txt-Datei im DWD-ZIP-Archiv gefunden."
            )
        text = archive.read(entry).decode("cp1252", errors="replace")

    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    if not reader.fieldnames:
        raise ValueError("Leere oder ungültige Kopfzeile im DWD-recent-Archiv.")

    rows: list[dict[str, str]] = []
    for raw in reader:
        row = {
            str(key).strip().lstrip("\ufeff").upper(): str(value or "").strip()
            for key, value in raw.items()
            if key is not None
        }
        if row:
            rows.append(row)
    return rows


def read_daily_recent_station(
    station_id: str,
    station: dict[str, str],
    filename: str,
    target_date: date,
) -> tuple[str, dict[str, Any] | None, str | None]:
    """Liest ausschließlich den tatsächlichen Vortag aus einem KL-recent-Archiv."""
    try:
        rows = parse_recent_product_zip(
            download(DAILY_RECENT_URL + filename),
            "produkt_klima_tag_",
        )
        wanted_date = target_date.strftime("%Y%m%d")
        for row in rows:
            stamp = str(row.get("MESS_DATUM") or "").strip()
            if stamp[:8] != wanted_date:
                continue

            record: dict[str, Any] = {
                **station,
                "datum": target_date.isoformat(),
                **{field: None for field in NUMERIC_FIELDS},
                **{field: None for field in CATEGORICAL_FIELDS},
            }
            for field in NUMERIC_FIELDS:
                record[field] = parse_number(row.get(field))
            for field in CATEGORICAL_FIELDS:
                record[field] = parse_code(row.get(field))

            record["TRK_berechnet_C"] = (
                record["TXK"] - record["TNK"]
                if record.get("TXK") is not None and record.get("TNK") is not None
                else None
            )
            if not any(record.get(field) is not None for field in NUMERIC_FIELDS):
                return station_id, None, "Vortagszeile vorhanden, aber ohne gültige Messwerte"
            return station_id, record, None

        return station_id, None, "kein Datensatz für den Vortag im KL-recent-Archiv"
    except Exception as exc:
        return station_id, None, str(exc)


def read_hourly_recent_wind(
    station_id: str,
    filename: str,
    target_date: date,
) -> tuple[str, list[float], list[datetime], str | None]:
    """Liest die stündliche Windrichtung ergänzend zum KL-Tagesdatensatz."""
    try:
        rows = parse_recent_product_zip(
            download(WIND_HOURLY_RECENT_URL + filename),
            "produkt_ff_stunde_",
        )
        directions: list[float] = []
        timestamps: list[datetime] = []
        for row in rows:
            stamp = parse_timestamp(row.get("MESS_DATUM"))
            if stamp is None or stamp.date() != target_date:
                continue
            direction_text = next(
                (
                    row.get(field)
                    for field in ("DD", "D", "WINDRICHTUNG", "WIND_DIRECTION")
                    if row.get(field) not in (None, "")
                ),
                None,
            )
            direction = parse_number(direction_text)
            if direction is None or not 0 <= direction <= 360:
                continue
            directions.append(direction)
            timestamps.append(stamp)
        return station_id, directions, timestamps, None
    except Exception as exc:
        return station_id, [], [], str(exc)


def process_daily_recent_stations(
    stations: dict[str, dict[str, str]],
    target_date: date,
) -> list[dict[str, Any]]:
    """Nutzt KL-recent nur, wenn mindestens ein echter Vortagsmessdatensatz vorliegt.

    Es gibt bewusst keine prozentuale Abdeckungsschwelle. Wird der Vortag im
    daily/kl/recent gefunden, bleibt der gesamte Tageslauf bei dieser Quelle;
    fehlende Stationen werden nicht aus 10-Minuten-now ergänzt.
    """
    daily_index = get_recent_file_index(DAILY_RECENT_URL, DAILY_RECENT_PATTERN)
    station_files = {
        station_id: daily_index[station_id]
        for station_id in stations
        if station_id in daily_index
    }
    log(
        f"daily/kl/recent: {len(station_files)} Stationsarchive vorhanden; "
        f"Prüfe tatsächliche Datensätze für {target_date:%d.%m.%Y}."
    )
    if not station_files:
        return []

    station_data: dict[str, dict[str, Any]] = {}
    errors: Counter[str] = Counter()
    examples: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                read_daily_recent_station,
                station_id,
                stations[station_id],
                filename,
                target_date,
            ): station_id
            for station_id, filename in station_files.items()
        }
        completed = 0
        for future in as_completed(futures):
            station_id = futures[future]
            completed += 1
            try:
                result_station, record, error = future.result()
            except Exception as exc:
                result_station, record, error = station_id, None, str(exc)
            if record is not None:
                station_data[result_station] = record
            elif error:
                errors[error] += 1
                if len(examples) < 8:
                    examples.append((result_station, error))
            if completed % 100 == 0 or completed == len(futures):
                log(f"  daily/kl/recent geprüft: {completed}/{len(futures)}")

    if not station_data:
        log("daily/kl/recent enthält noch keine verwertbare Vortagszeile; wechsle vollständig auf now.")
        for station_id, message in examples:
            log(f"  Beispiel {station_id}: {message}")
        return []

    log(
        f"daily/kl/recent enthält Vortagswerte für {len(station_data)} Stationen; "
        "diese Tagesquelle wird vollständig verwendet."
    )

    try:
        wind_index = get_recent_file_index(
            WIND_HOURLY_RECENT_URL,
            WIND_HOURLY_RECENT_PATTERN,
        )
    except Exception as exc:
        log(f"HINWEIS: stündliche Windrichtung aus hourly/wind/recent nicht verfügbar: {exc}")
        wind_index = {}

    wind_files = {
        station_id: wind_index[station_id]
        for station_id in station_data
        if station_id in wind_index
    }
    if wind_files:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(read_hourly_recent_wind, station_id, filename, target_date): station_id
                for station_id, filename in wind_files.items()
            }
            completed = 0
            for future in as_completed(futures):
                station_id = futures[future]
                completed += 1
                try:
                    result_station, directions, timestamps, error = future.result()
                except Exception as exc:
                    result_station, directions, timestamps, error = station_id, [], [], str(exc)
                if directions:
                    station_data[result_station].update(
                        summarize_wind_directions(directions, timestamps)
                    )
                if error and completed <= 8:
                    log(f"HINWEIS hourly/wind/recent {station_id}: {error}")
                if completed % 100 == 0 or completed == len(futures):
                    log(f"  hourly/wind/recent geprüft: {completed}/{len(futures)}")

    for record in station_data.values():
        record.setdefault("windrichtung_vorherrschend", None)
        record.setdefault("windrichtung_grad", None)
        record.setdefault("windrichtung_anzahl_stunden", None)

    results = sorted(station_data.values(), key=lambda row: row["station_id"])
    log(f"Tageswerte aus daily/kl/recent erfolgreich: {len(results)} Stationen")
    return results


# ============================================================================
# STATIONEN-, BUNDESLAND- UND DEUTSCHLANDZEILEN
# ============================================================================


def station_output_row(station: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "datum": station["datum"],
        "record_type": "station",
        "region": station["bundesland"],
        "station_id": station["station_id"],
        "name": station["name"],
        "bundesland": station["bundesland"],
        "anzahl_stationen": 1,
    }
    for source_field, output_field in OUTPUT_FIELD_MAP.items():
        row[output_field] = station.get(source_field)
    row["TRK_berechnet_C"] = station.get("TRK_berechnet_C")
    row["windrichtung_vorherrschend"] = station.get("windrichtung_vorherrschend")
    row["windrichtung_grad"] = station.get("windrichtung_grad")
    row["windrichtung_anzahl_stunden"] = station.get("windrichtung_anzahl_stunden")
    return row


def mean_numeric(records: list[dict[str, Any]], field: str) -> float | None:
    values = [
        float(record[field])
        for record in records
        if record.get(field) not in (None, "")
        and parse_number(record.get(field)) is not None
    ]
    return sum(values) / len(values) if values else None


def most_common_value(records: list[dict[str, Any]], field: str) -> str | None:
    values = [str(record[field]) for record in records if record.get(field) not in (None, "")]
    if not values:
        return None
    counts = Counter(values)
    highest = max(counts.values())
    return sorted(value for value, count in counts.items() if count == highest)[0]


def aggregate_region(
    records: list[dict[str, Any]],
    target_date: date,
    record_type: str,
    region: str,
    bundesland: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "datum": target_date.isoformat(),
        "record_type": record_type,
        "region": region,
        "station_id": "",
        "name": "",
        "bundesland": bundesland,
        "anzahl_stationen": len(records),
    }

    for field in NUMERIC_FIELDS + ("TRK_berechnet_C",):
        output_field = OUTPUT_FIELD_MAP.get(field, field)
        row[output_field] = mean_numeric(records, field)

    for field, output_field in (("RSKF", "RSKF_code"), ("QN_3", "QN_3"), ("QN_4", "QN_4")):
        row[output_field] = most_common_value(records, field)

    all_directions = [
        float(record["windrichtung_grad"])
        for record in records
        if record.get("windrichtung_grad") not in (None, "")
    ]
    all_hour_counts = [
        int(record["windrichtung_anzahl_stunden"])
        for record in records
        if record.get("windrichtung_anzahl_stunden") not in (None, "")
    ]
    direction_summary = summarize_wind_directions(
        all_directions,
        [datetime.combine(target_date, datetime.min.time(), tzinfo=timezone.utc)] * len(all_directions),
    )
    row["windrichtung_vorherrschend"] = direction_summary["windrichtung_vorherrschend"]
    row["windrichtung_grad"] = direction_summary["windrichtung_grad"]
    row["windrichtung_anzahl_stunden"] = sum(all_hour_counts) if all_hour_counts else None
    return row


def build_output_rows(station_results: list[dict[str, Any]], target_date: date) -> list[dict[str, Any]]:
    output_rows = [station_output_row(station) for station in station_results]
    by_state: dict[str, list[dict[str, Any]]] = {}
    for station in station_results:
        by_state.setdefault(station["bundesland"], []).append(station)

    for state in sorted(by_state):
        output_rows.append(
            aggregate_region(by_state[state], target_date, "bundesland", state, state)
        )

    output_rows.append(
        aggregate_region(station_results, target_date, "deutschland", "Deutschland", "")
    )
    return output_rows


# ============================================================================
# MONATSARCHIV – ATOMAR UND OHNE VERLUST ANDERER TAGE SPEICHERN
# ============================================================================


def archive_file_for_date(target_date: date) -> Path:
    return OUTPUT_DIR / f"{ARCHIVE_PREFIX}{target_date:%Y-%m}.csv.gz"


def row_identity(row: dict[str, Any]) -> tuple[str, str, str]:
    record_type = str(row.get("record_type", ""))
    identity = str(row.get("station_id", "")) if record_type == "station" else str(row.get("region", ""))
    return str(row.get("datum", "")), record_type, identity


def read_csv_archive(path: Path, compressed: bool) -> tuple[list[str], list[dict[str, str]]]:
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def merge_rows_by_identity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        merged[row_identity(row)] = row
    return list(merged.values())


def write_gzip_archive_atomic(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = path.with_name(path.name + ".tmp")
    try:
        with gzip.open(temporary_file, "wt", encoding="utf-8-sig", newline="", compresslevel=9) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
                delimiter=";",
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_file, path)
    finally:
        if temporary_file.exists():
            temporary_file.unlink()


def migrate_legacy_archive() -> None:
    if not LEGACY_OUTPUT_FILE.is_file():
        return

    log(f"Migriere bisheriges CSV-Archiv: {LEGACY_OUTPUT_FILE.name}")
    legacy_columns, legacy_rows = read_csv_archive(LEGACY_OUTPUT_FILE, compressed=False)
    if not legacy_rows:
        LEGACY_OUTPUT_FILE.unlink()
        log("  Altes CSV-Archiv war leer und wurde entfernt.")
        return

    rows_by_month: dict[str, list[dict[str, Any]]] = {}
    invalid_rows = []
    for row in legacy_rows:
        datum = str(row.get("datum", ""))
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", datum):
            rows_by_month.setdefault(datum[:7], []).append(row)
        else:
            invalid_rows.append(row)
    if invalid_rows:
        raise RuntimeError(
            f"Das bisherige CSV-Archiv enthält {len(invalid_rows)} Zeilen ohne gültiges Datum. "
            "Die Quelldatei bleibt unverändert; Migration abgebrochen."
        )

    for month, month_rows in sorted(rows_by_month.items()):
        first_day = datetime.strptime(month + "-01", "%Y-%m-%d").date()
        path = archive_file_for_date(first_day)
        existing_columns: list[str] = []
        existing_rows: list[dict[str, Any]] = []
        if path.is_file():
            existing_columns, existing_rows = read_csv_archive(path, compressed=True)
        merged = merge_rows_by_identity(month_rows + existing_rows)
        columns = list(OUTPUT_COLUMNS)
        for column in legacy_columns + existing_columns:
            if column not in columns:
                columns.append(column)
        merged.sort(key=lambda row: (row.get("datum", ""), row.get("record_type", ""), row.get("bundesland", ""), row.get("station_id", "")))
        write_gzip_archive_atomic(path, merged, columns)
        log(f"  {path.name}: {len(merged)} Zeilen")

    LEGACY_OUTPUT_FILE.unlink()
    log("Altes CSV-Archiv erfolgreich migriert.")


def save_archive(new_rows: list[dict[str, Any]], target_date: date) -> tuple[int, int, int, Path]:
    if not new_rows:
        raise RuntimeError("Keine neuen Tageswerte; das bestehende Monatsarchiv bleibt unverändert.")

    migrate_legacy_archive()
    path = archive_file_for_date(target_date)
    existing_columns: list[str] = []
    existing_rows: list[dict[str, Any]] = []
    if path.is_file():
        existing_columns, existing_rows = read_csv_archive(path, compressed=True)

    date_string = target_date.isoformat()
    retained_rows = [row for row in existing_rows if str(row.get("datum", "")) != date_string]
    columns = list(OUTPUT_COLUMNS)
    for column in existing_columns:
        if column not in columns:
            columns.append(column)

    all_rows = merge_rows_by_identity(retained_rows + new_rows)
    all_rows.sort(
        key=lambda row: (
            row.get("datum", ""),
            {"station": 0, "bundesland": 1, "deutschland": 2}.get(row.get("record_type", ""), 9),
            row.get("bundesland", ""),
            row.get("station_id", ""),
        )
    )
    write_gzip_archive_atomic(path, all_rows, columns)
    return len(retained_rows), len(new_rows), len(all_rows), path


# ============================================================================
# DEUTSCHES KALENDERDATUM
# ============================================================================


def last_sunday(year: int, month: int) -> date:
    first_day_next_month = date(year + (month == 12), 1 if month == 12 else month + 1, 1)
    last_day = first_day_next_month - timedelta(days=1)
    return last_day - timedelta(days=(last_day.weekday() + 1) % 7)


def berlin_date(now_utc: datetime | None = None) -> date:
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)

    year = now_utc.year
    summer_start = datetime(year, 3, last_sunday(year, 3).day, 1, tzinfo=timezone.utc)
    summer_end = datetime(year, 10, last_sunday(year, 10).day, 1, tzinfo=timezone.utc)
    offset = 2 if summer_start <= now_utc < summer_end else 1
    return (now_utc + timedelta(hours=offset)).date()


# ============================================================================
# HAUPTPROGRAMM
# ============================================================================


def main() -> None:
    target_date = berlin_date() - timedelta(days=1)
    now_utc = datetime.now(timezone.utc)

    log("=" * 72)
    log("DWD-TAGESWERTE – VORTAG MIT TAGESQUELLEN-AUTOMATIK")
    log("=" * 72)
    log(f"Auswertungstag: {target_date:%d.%m.%Y}")
    log("Quellenregel: vor 11:00 MEZ/12:00 MESZ ausschließlich 10-Minuten-now.")
    log("Ab 11:00 MEZ/12:00 MESZ wird daily/kl/recent anhand tatsächlicher Vortagszeilen geprüft.")
    log("")

    stations = load_station_list()
    station_results: list[dict[str, Any]] = []
    source = "10_minutes/*/now"

    # 10:00 UTC entspricht ganzjährig 11:00 MEZ bzw. 12:00 MESZ.
    # Vor diesem Zeitpunkt wird daily/kl/recent grundsätzlich nicht abgefragt.
    if now_utc.hour >= 10:
        log("Prüfe daily/kl/recent auf tatsächliche Vortagsmesswerte ...")
        try:
            station_results = process_daily_recent_stations(stations, target_date)
        except Exception as exc:
            log(f"WARNUNG: daily/kl/recent konnte nicht vollständig geprüft werden: {exc}")
            station_results = []
        if station_results:
            source = "daily/kl/recent + hourly/wind/recent"

    if not station_results:
        log("Verwende vollständig 10_minutes/*/now; keine Vermischung der Tagesquellen.")
        log("Lese DWD-Verzeichnisse 10_minutes/*/now ...")
        file_indices = index_now_products(stations)
        station_results, _ = process_daily_stations(stations, file_indices, target_date)
        source = "10_minutes/*/now"

    output_rows = build_output_rows(station_results, target_date)
    existing_count, new_count, total_count, archive_path = save_archive(output_rows, target_date)

    log("")
    log("=" * 72)
    log("FERTIG")
    log(f"Tagesquelle:          {source}")
    log(f"Stationszeilen:       {len(station_results)}")
    log(f"Bundeslandzeilen:     {sum(row['record_type'] == 'bundesland' for row in output_rows)}")
    log(f"Deutschlandzeilen:    {sum(row['record_type'] == 'deutschland' for row in output_rows)}")
    log(f"Vorhandene andere Tage: {existing_count}")
    log(f"Neu geschriebene Zeilen für {target_date:%d.%m.%Y}: {new_count}")
    log(f"Zeilen im Monatsarchiv: {total_count}")
    log(f"Monatsarchiv: {archive_path}")
    log("=" * 72)


if __name__ == "__main__":
    main()
