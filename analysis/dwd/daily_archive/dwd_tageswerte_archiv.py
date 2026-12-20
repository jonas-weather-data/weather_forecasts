import csv
import io
import gzip
import math
import os
import re
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests


# ============================================================
# KONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[2]
STATION_LIST = REPO_ROOT / "data" / "reference" / "germany" / "stationen_extreme.csv"
OUTPUT_DIR = BASE_DIR / "output"
LEGACY_OUTPUT_FILE = OUTPUT_DIR / "dwd_tageswerte.csv"
ARCHIVE_PREFIX = "dwd_"

DWD_BASE_URL = (
    "https://opendata.dwd.de/climate_environment/CDC/"
    "observations_germany/climate/"
)

DAILY_URL = DWD_BASE_URL + "daily/kl/recent/"
WIND_HOURLY_URL = DWD_BASE_URL + "hourly/wind/recent/"

DAILY_FILE_RE = re.compile(
    r"tageswerte_KL_(\d{5})_akt\.zip",
    re.IGNORECASE,
)
WIND_FILE_RE = re.compile(
    r"stundenwerte_FF_(\d{5})_akt\.zip",
    re.IGNORECASE,
)

MAX_WORKERS = 16
REQUEST_TIMEOUT = (15, 120)
MAX_RETRIES = 3

# Die KL-Tageswerte aus recent enthalten diese Messgrößen.
# Die QN-Felder sind Qualitätsstufen und keine Messwerte, werden
# aber zur späteren Beurteilung ebenfalls archiviert.
NUMERIC_FIELDS = (
    "FX",
    "FM",
    "RSK",
    "SDK",
    "SHK_TAG",
    "NM",
    "VPM",
    "PM",
    "TMK",
    "UPM",
    "TXK",
    "TNK",
    "TGK",
)
CATEGORICAL_FIELDS = ("RSKF", "QN_3", "QN_4")

# 16er-Kompassrose, Sektorbreite 22,5 Grad.
COMPASS_16 = (
    "N", "NNE", "NE", "ENE",
    "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW",
    "W", "WNW", "NW", "NNW",
)

STATE_CODES = {
    "BW": "Baden-Württemberg",
    "BY": "Bayern",
    "BE": "Berlin",
    "BB": "Brandenburg",
    "HB": "Bremen",
    "HH": "Hamburg",
    "HE": "Hessen",
    "MV": "Mecklenburg-Vorpommern",
    "NI": "Niedersachsen",
    "NW": "Nordrhein-Westfalen",
    "RP": "Rheinland-Pfalz",
    "SL": "Saarland",
    "SN": "Sachsen",
    "ST": "Sachsen-Anhalt",
    "SH": "Schleswig-Holstein",
    "TH": "Thüringen",
}

# Einheiten der DWD-KL-Felder:
# FX / FM: m/s; RSK: mm; SDK: h; SHK_TAG: cm;
# NM: Achtel; VPM / PM: hPa; TMK / TXK / TNK / TGK: °C;
# RSKF ist ein DWD-Code für die Niederschlagsform.
OUTPUT_COLUMNS = [
    "datum",
    "record_type",
    "region",
    "station_id",
    "name",
    "bundesland",
    "anzahl_stationen",
    "QN_3",
    "FX_ms",
    "FM_ms",
    "QN_4",
    "RSK_mm",
    "RSKF_code",
    "SDK_h",
    "SHK_TAG_cm",
    "NM_achtel",
    "VPM_hPa",
    "PM_hPa",
    "TMK_C",
    "UPM_prozent",
    "TXK_C",
    "TNK_C",
    "TGK_C",
    "TRK_berechnet_C",
    "windrichtung_vorherrschend",
    "windrichtung_grad",
    "windrichtung_anzahl_stunden",
]

# Zuordnung DWD-Originalfeld -> CSV-Spaltenname.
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


# ============================================================
# HTTP UND LOGGING
# ============================================================

def log(message):
    print(message, flush=True)


def download(url):
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(
                url,
                timeout=REQUEST_TIMEOUT,
                headers={"User-Agent": "DWD-Daily-Station-Archive/1.0"},
            )
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(attempt * 2)

    raise RuntimeError(f"Download fehlgeschlagen: {url}: {last_error}")


def download_text(url):
    return download(url).decode("utf-8", errors="replace")


# ============================================================
# STATIONSLISTE
# ============================================================

def normalize_state(value):
    value = (value or "").strip()
    return STATE_CODES.get(value.upper(), value)


def load_station_list():
    if not STATION_LIST.exists():
        raise FileNotFoundError(
            f"Stationsliste nicht gefunden: {STATION_LIST}\n"
            "Erwartet wird stationen_extreme.csv mit station_id, name und bundesland."
        )

    stations = {}

    with STATION_LIST.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        if not reader.fieldnames:
            raise ValueError("stationen_extreme.csv besitzt keine Kopfzeile.")

        field_map = {
            str(column).strip().lower(): column
            for column in reader.fieldnames
        }
        required = {"station_id", "name", "bundesland"}
        missing = required - set(field_map)
        if missing:
            raise ValueError(
                "Fehlende Spalten in stationen_extreme.csv: "
                + ", ".join(sorted(missing))
            )

        for row in reader:
            station_id = str(row.get(field_map["station_id"], "")).strip()
            if not re.fullmatch(r"\d{1,5}", station_id):
                continue
            station_id = station_id.zfill(5)

            name = str(row.get(field_map["name"], "")).strip()
            bundesland = normalize_state(
                row.get(field_map["bundesland"], "")
            )
            if not name or not bundesland:
                continue

            stations[station_id] = {
                "station_id": station_id,
                "name": name,
                "bundesland": bundesland,
            }

    if not stations:
        raise RuntimeError("In stationen_extreme.csv wurden keine Stationen gefunden.")

    log(f"Stationsliste: {len(stations)} Stationen")
    return stations


# ============================================================
# DWD-DATEILISTEN
# ============================================================

def get_file_index(directory_url, filename_regex):
    html = download_text(directory_url)
    links = re.findall(
        r"""href=["\']([^"\']+)["\']""",
        html,
        flags=re.IGNORECASE,
    )

    index = {}
    for link in links:
        match = filename_regex.fullmatch(os.path.basename(link))
        if match:
            index[match.group(1)] = os.path.basename(link)

    return index

def get_daily_file_index():
    index = get_file_index(DAILY_URL, DAILY_FILE_RE)
    if not index:
        raise RuntimeError("Im DWD-Verzeichnis daily/kl/recent wurden keine ZIP-Dateien gefunden.")
    return index


def get_wind_file_index():
    try:
        return get_file_index(WIND_HOURLY_URL, WIND_FILE_RE)
    except Exception as exc:
        log(f"WARNUNG: Stündliche Winddaten nicht verfügbar: {exc}")
        return {}


# ============================================================
# DWD-TAGESWERTE KL
# ============================================================

def parse_number(value):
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


def parse_code(value):
    number = parse_number(value)
    if number is None:
        return None
    if number.is_integer():
        return str(int(number))
    return str(number)


def find_product_file(archive, prefix):
    return next(
        (
            item
            for item in archive.infolist()
            if item.filename.lower().endswith(".txt")
            and os.path.basename(item.filename).lower().startswith(prefix)
        ),
        None,
    )


def read_daily_station(station, filename, target_date):
    station_id = station["station_id"]
    url = DAILY_URL + filename
    content = download(url)

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        entry = find_product_file(archive, "produkt_klima_tag_")
        if entry is None:
            raise ValueError("Keine produkt_klima_tag_*.txt-Datei im ZIP-Archiv.")

        text = archive.read(entry).decode("latin-1", errors="replace")

    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    if not reader.fieldnames:
        raise ValueError("Leere oder ungültige Kopfzeile im Tageswerte-Archiv.")

    # BOM sowie Leerzeichen aus den Spaltennamen entfernen.
    reader.fieldnames = [
        str(name).strip().lstrip("\ufeff")
        for name in reader.fieldnames
    ]
    required = {"MESS_DATUM", *NUMERIC_FIELDS, *CATEGORICAL_FIELDS}
    missing = required - set(reader.fieldnames)
    if missing:
        raise ValueError(
            "Fehlende DWD-Spalten: " + ", ".join(sorted(missing))
        )

    target_string = target_date.strftime("%Y%m%d")
    daily_row = None

    for row in reader:
        row_date = str(row.get("MESS_DATUM", "")).strip()
        if row_date == target_string:
            daily_row = row

    if daily_row is None:
        return None

    result = dict(station)
    result["datum"] = target_date.isoformat()

    for field in NUMERIC_FIELDS:
        result[field] = parse_number(daily_row.get(field))

    for field in CATEGORICAL_FIELDS:
        result[field] = parse_code(daily_row.get(field))

    # Abgeleitete Temperaturspanne, ausdrücklich getrennt vom DWD-Feld TGK.
    # DWD-TGK ist das Tagesminimum der Lufttemperatur in 5 cm Höhe.
    if result["TXK"] is not None and result["TNK"] is not None:
        result["TRK_berechnet_C"] = result["TXK"] - result["TNK"]
    else:
        result["TRK_berechnet_C"] = None

    # Ein vorhandener Tagesdatensatz bleibt erhalten, auch wenn einzelne
    # Parameter fehlen. So entstehen keine künstlich vollständigen Reihen.
    return result


def process_daily_stations(stations, daily_index, target_date):
    available = {
        station_id: (stations[station_id], daily_index[station_id])
        for station_id in stations
        if station_id in daily_index
    }

    missing_files = sorted(set(stations) - set(available))
    if missing_files:
        log(
            f"WARNUNG: Für {len(missing_files)} Stations-IDs gibt es kein "
            "Tageswerte-ZIP im recent-Verzeichnis."
        )

    log(f"Lade Tageswerte für {len(available)} Stationen ...")

    results = []
    errors = []
    no_day = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                read_daily_station,
                station,
                filename,
                target_date,
            ): station_id
            for station_id, (station, filename) in available.items()
        }

        completed = 0
        for future in as_completed(futures):
            station_id = futures[future]
            completed += 1
            try:
                result = future.result()
                if result is None:
                    no_day.append(station_id)
                else:
                    results.append(result)
            except Exception as exc:
                errors.append((station_id, str(exc)))

            if completed % 50 == 0 or completed == len(futures):
                log(f"  Tagesarchive verarbeitet: {completed}/{len(futures)}")

    if no_day:
        log(
            f"WARNUNG: Für {len(no_day)} Stationen liegt im ZIP noch kein "
            f"Datensatz für {target_date:%d.%m.%Y} vor."
        )
    for station_id, message in errors:
        log(f"WARNUNG Tageswerte Station {station_id}: {message}")

    results.sort(key=lambda item: item["station_id"])
    log(f"Tageswerte erfolgreich: {len(results)} Stationen")

    if not results:
        raise RuntimeError(
            f"Für den {target_date:%d.%m.%Y} konnten keine Stations-Tageswerte gelesen werden. "
            "Das bestehende CSV-Archiv bleibt unverändert."
        )

    return results


# ============================================================
# STÜNDLICHE WINDRICHTUNG
# ============================================================

def direction_column(fieldnames):
    normalized = {
        str(name).strip().upper().lstrip("\ufeff"): name
        for name in fieldnames
    }
    for candidate in ("D", "DD", "WINDRICHTUNG", "WIND_DIRECTION"):
        if candidate in normalized:
            return normalized[candidate]
    return None


def date_column(fieldnames):
    normalized = {
        str(name).strip().upper().lstrip("\ufeff"): name
        for name in fieldnames
    }
    return normalized.get("MESS_DATUM")


def read_wind_station(station_id, filename, target_date):
    content = download(WIND_HOURLY_URL + filename)

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        entry = find_product_file(archive, "produkt_ff_stunde_")
        if entry is None:
            raise ValueError("Keine produkt_ff_stunde_*.txt-Datei im ZIP-Archiv.")
        text = archive.read(entry).decode("latin-1", errors="replace")

    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    if not reader.fieldnames:
        raise ValueError("Leere Kopfzeile in den stündlichen Winddaten.")

    reader.fieldnames = [
        str(name).strip().lstrip("\ufeff")
        for name in reader.fieldnames
    ]
    date_field = date_column(reader.fieldnames)
    direction_field = direction_column(reader.fieldnames)

    if date_field is None or direction_field is None:
        raise ValueError(
            "Keine passende Zeit- oder Windrichtungsspalte gefunden; "
            f"Spalten: {reader.fieldnames}"
        )

    target_prefix = target_date.strftime("%Y%m%d")
    directions = []

    for row in reader:
        timestamp = str(row.get(date_field, "")).strip()
        if not timestamp.startswith(target_prefix):
            continue

        value = parse_number(row.get(direction_field))
        if value is None or value < 0 or value > 360:
            continue

        directions.append(value % 360.0)

    return directions


def sector_index(direction):
    return int(math.floor((direction + 11.25) / 22.5)) % 16


def circular_mean(directions):
    if not directions:
        return None

    sin_sum = sum(math.sin(math.radians(value)) for value in directions)
    cos_sum = sum(math.cos(math.radians(value)) for value in directions)

    if abs(sin_sum) < 1e-12 and abs(cos_sum) < 1e-12:
        return None

    return math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0


def summarize_wind_directions(directions):
    if not directions:
        return {
            "windrichtung_vorherrschend": None,
            "windrichtung_grad": None,
            "windrichtung_anzahl_stunden": 0,
        }

    sectors = [sector_index(value) for value in directions]
    counts = Counter(sectors)
    max_count = max(counts.values())
    tied = [sector for sector, count in counts.items() if count == max_count]

    mean_direction = circular_mean(directions)
    if mean_direction is not None and len(tied) > 1:
        # Bei Gleichstand den häufigsten Sektor wählen, der dem
        # kreisförmigen Mittel am nächsten liegt.
        def angular_distance(first, second):
            return abs((first - second + 180.0) % 360.0 - 180.0)

        prevailing_index = min(
            tied,
            key=lambda sector: angular_distance(sector * 22.5, mean_direction),
        )
    else:
        prevailing_index = min(tied)

    return {
        "windrichtung_vorherrschend": COMPASS_16[prevailing_index],
        "windrichtung_grad": mean_direction,
        "windrichtung_anzahl_stunden": len(directions),
    }


def process_wind_directions(station_ids, wind_index, target_date):
    station_wind = {}
    if not wind_index:
        log("Windrichtung: keine Dateiliste verfügbar; Windfelder bleiben leer.")
        return station_wind

    available = {
        station_id: wind_index[station_id]
        for station_id in station_ids
        if station_id in wind_index
    }
    log(
        f"Lade stündliche Windrichtungen für {len(available)} von "
        f"{len(station_ids)} Stationen ..."
    )

    errors = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                read_wind_station,
                station_id,
                filename,
                target_date,
            ): station_id
            for station_id, filename in available.items()
        }

        completed = 0
        for future in as_completed(futures):
            station_id = futures[future]
            completed += 1
            try:
                values = future.result()
                if values:
                    station_wind[station_id] = values
            except Exception as exc:
                errors.append((station_id, str(exc)))

            if completed % 50 == 0 or completed == len(futures):
                log(f"  Windarchive verarbeitet: {completed}/{len(futures)}")

    for station_id, message in errors:
        log(f"WARNUNG Winddaten Station {station_id}: {message}")

    log(
        f"Windrichtung erfolgreich: {len(station_wind)} Stationen mit "
        "mindestens einem gültigen Stundenwert."
    )
    return station_wind


# ============================================================
# STATIONEN-, BUNDESLAND- UND DEUTSCHLANDZEILEN
# ============================================================

def station_output_row(station, wind_directions):
    row = {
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

    row.update(summarize_wind_directions(wind_directions))
    row["TRK_berechnet_C"] = station.get("TRK_berechnet_C")
    return row


def mean_numeric(records, field):
    values = [
        float(record[field])
        for record in records
        if record.get(field) is not None
        and math.isfinite(float(record[field]))
    ]
    if not values:
        return None
    return sum(values) / len(values)


def most_common_value(records, field):
    values = [str(record[field]) for record in records if record.get(field) not in (None, "")]
    if not values:
        return None
    counts = Counter(values)
    highest = max(counts.values())
    return sorted(value for value, count in counts.items() if count == highest)[0]


def aggregate_region(records, wind_values, target_date, record_type, region, bundesland):
    row = {
        "datum": target_date.isoformat(),
        "record_type": record_type,
        "region": region,
        "station_id": "",
        "name": "",
        "bundesland": bundesland,
        "anzahl_stationen": len(records),
    }

    numeric_source_fields = NUMERIC_FIELDS + ("TRK_berechnet_C",)
    for source_field in numeric_source_fields:
        output_field = OUTPUT_FIELD_MAP.get(source_field, source_field)
        if source_field == "TRK_berechnet_C":
            output_field = "TRK_berechnet_C"
        row[output_field] = mean_numeric(records, source_field)

    # Kategorien und Qualitätsstufen sind keine metrischen Messwerte.
    # Für diese Spalten wird der häufigste Code ausgegeben.
    row["RSKF_code"] = most_common_value(records, "RSKF")
    row["QN_3"] = most_common_value(records, "QN_3")
    row["QN_4"] = most_common_value(records, "QN_4")

    row.update(summarize_wind_directions(wind_values))
    return row


def build_output_rows(station_results, station_wind, target_date):
    output_rows = []
    station_rows = []

    for station in station_results:
        station_id = station["station_id"]
        wind_values = station_wind.get(station_id, [])
        row = station_output_row(station, wind_values)
        output_rows.append(row)
        station_rows.append(station)

    by_state = {}
    for station in station_rows:
        by_state.setdefault(station["bundesland"], []).append(station)

    for bundesland in sorted(by_state):
        records = by_state[bundesland]
        wind_values = [
            value
            for record in records
            for value in station_wind.get(record["station_id"], [])
        ]
        output_rows.append(
            aggregate_region(
                records,
                wind_values,
                target_date,
                "bundesland",
                bundesland,
                bundesland,
            )
        )

    all_wind_values = [
        value
        for station in station_rows
        for value in station_wind.get(station["station_id"], [])
    ]
    output_rows.append(
        aggregate_region(
            station_rows,
            all_wind_values,
            target_date,
            "deutschland",
            "Deutschland",
            "",
        )
    )

    return output_rows


# ============================================================
# MONATLICHES, GZIP-KOMPRIMIERTES CSV-ARCHIV
# ============================================================

def archive_file_for_date(target_date):
    """Liefert den monatlichen Archivpfad für das angegebene Datum."""
    return OUTPUT_DIR / f"{ARCHIVE_PREFIX}{target_date:%Y-%m}.csv.gz"


def row_identity(row):
    """Eindeutiger Schlüssel: Datum + Stations-/Regionaldatensatz."""
    record_type = str(row.get("record_type", ""))
    if record_type == "station":
        identity = str(row.get("station_id", ""))
    else:
        identity = str(row.get("region", ""))
    return (
        str(row.get("datum", "")),
        record_type,
        identity,
    )


def read_csv_archive(path, compressed):
    """Liest ein bestehendes CSV- oder CSV.GZ-Archiv ein."""
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        fieldnames = reader.fieldnames or []
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def merge_rows_by_identity(rows):
    """Entfernt Dubletten; der jeweils zuletzt gelesene Datensatz gewinnt."""
    merged = {}
    for row in rows:
        merged[row_identity(row)] = row
    return list(merged.values())


def write_gzip_archive_atomic(path, rows, fieldnames):
    """Schreibt eine gzip-CSV temporär und ersetzt das Ziel anschließend atomar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = path.with_name(path.name + ".tmp")

    try:
        with gzip.open(
            temporary_file,
            "wt",
            encoding="utf-8-sig",
            newline="",
            compresslevel=9,
        ) as handle:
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


def migrate_legacy_archive():
    """Überführt das bisherige Gesamt-CSV einmalig in monatliche CSV.GZ-Dateien.

    Die alte Datei wird erst gelöscht, wenn sämtliche Monatsarchive erfolgreich
    geschrieben wurden. Bei einem Fehler bleibt die Quelldatei vollständig erhalten.
    Bereits vorhandene Monatsarchive haben bei identischen Schlüsseln Vorrang.
    """
    if not LEGACY_OUTPUT_FILE.exists():
        return

    log(f"Migriere bisheriges CSV-Archiv: {LEGACY_OUTPUT_FILE.name}")
    legacy_columns, legacy_rows = read_csv_archive(
        LEGACY_OUTPUT_FILE,
        compressed=False,
    )

    if not legacy_rows:
        LEGACY_OUTPUT_FILE.unlink()
        log("  Altes CSV-Archiv war leer und wurde entfernt.")
        return

    rows_by_month = {}
    invalid_rows = []
    for row in legacy_rows:
        datum = str(row.get("datum", ""))
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", datum):
            rows_by_month.setdefault(datum[:7], []).append(row)
        else:
            invalid_rows.append(row)

    if invalid_rows:
        raise RuntimeError(
            f"Das bisherige CSV-Archiv enthält {len(invalid_rows)} Zeilen ohne "
            "gültiges Datum. Die Quelldatei bleibt unverändert; Migration abgebrochen."
        )

    migrated_rows = 0
    for month in sorted(rows_by_month):
        month_date = datetime.strptime(month + "-01", "%Y-%m-%d").date()
        archive_path = archive_file_for_date(month_date)

        existing_columns = []
        existing_rows = []
        if archive_path.exists():
            existing_columns, existing_rows = read_csv_archive(
                archive_path,
                compressed=True,
            )

        # Alte Daten zuerst, vorhandenes Monatsarchiv danach:
        # Bei identischen Schlüsseln bleibt der bereits vorhandene GZ-Datensatz.
        merged_rows = merge_rows_by_identity(
            rows_by_month[month] + existing_rows
        )

        fieldnames = list(OUTPUT_COLUMNS)
        for column in legacy_columns + existing_columns:
            if column not in fieldnames:
                fieldnames.append(column)

        merged_rows.sort(
            key=lambda row: (
                row.get("datum", ""),
                {"station": 0, "bundesland": 1, "deutschland": 2}.get(
                    row.get("record_type", ""), 9
                ),
                row.get("bundesland", ""),
                row.get("station_id", ""),
            )
        )
        write_gzip_archive_atomic(archive_path, merged_rows, fieldnames)
        migrated_rows += len(rows_by_month[month])
        log(f"  {archive_path.name}: {len(merged_rows)} Zeilen")

    # Quelldatei erst nach erfolgreicher Erstellung aller Monatsarchive löschen.
    LEGACY_OUTPUT_FILE.unlink()
    log(
        f"Altes CSV-Archiv erfolgreich migriert: {migrated_rows} Zeilen "
        f"in {len(rows_by_month)} Monatsarchiven."
    )


def save_archive(new_rows, target_date):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Bereits vorhandene unkomprimierte Gesamtdatei aus der ersten Skriptversion
    # wird beim ersten Lauf verlustfrei in Monatsarchive überführt.
    migrate_legacy_archive()

    date_string = target_date.isoformat()
    archive_path = archive_file_for_date(target_date)

    new_keys = [row_identity(row) for row in new_rows]
    if len(new_keys) != len(set(new_keys)):
        raise RuntimeError(
            "Doppelte Stations- oder Regionalzeilen für den Auswertungstag; "
            "das bestehende Monatsarchiv bleibt unverändert."
        )

    existing_columns = []
    existing_rows = []
    if archive_path.exists():
        existing_columns, existing_rows = read_csv_archive(
            archive_path,
            compressed=True,
        )

    # Nur den erneut ausgewerteten Tag ersetzen. Alle übrigen Tage des Monats
    # bleiben unverändert erhalten.
    retained_rows = [
        row for row in existing_rows
        if str(row.get("datum", "")) != date_string
    ]

    fieldnames = list(OUTPUT_COLUMNS)
    for column in existing_columns:
        if column not in fieldnames:
            fieldnames.append(column)

    all_rows = merge_rows_by_identity(retained_rows + new_rows)
    all_rows.sort(
        key=lambda row: (
            row.get("datum", ""),
            {"station": 0, "bundesland": 1, "deutschland": 2}.get(
                row.get("record_type", ""), 9
            ),
            row.get("bundesland", ""),
            row.get("station_id", ""),
        )
    )

    write_gzip_archive_atomic(archive_path, all_rows, fieldnames)

    return len(retained_rows), len(new_rows), len(all_rows), archive_path


# ============================================================
# DEUTSCHES KALENDERDATUM OHNE EXTERNE ZEITZONENDATENBANK
# ============================================================

def last_sunday(year, month):
    """Liefert den letzten Sonntag eines Monats."""
    if month == 12:
        first_day_next_month = date(year + 1, 1, 1)
    else:
        first_day_next_month = date(year, month + 1, 1)

    last_day = first_day_next_month - timedelta(days=1)
    return last_day - timedelta(days=(last_day.weekday() + 1) % 7)


def berlin_date(now_utc=None):
    """Ermittelt das aktuelle Datum in Deutschland ohne tzdata/ZoneInfo.

    In Deutschland beginnt die Sommerzeit am letzten Sonntag im März
    um 01:00 UTC und endet am letzten Sonntag im Oktober um 01:00 UTC.
    Damit funktioniert die Datumsbestimmung auch auf Windows-GitHub-Runnern,
    auf denen keine IANA-Zeitzonendatenbank installiert ist.
    """
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)

    year = now_utc.year
    summer_time_start = datetime(
        year,
        3,
        last_sunday(year, 3).day,
        1,
        0,
        tzinfo=timezone.utc,
    )
    summer_time_end = datetime(
        year,
        10,
        last_sunday(year, 10).day,
        1,
        0,
        tzinfo=timezone.utc,
    )

    utc_offset = 2 if summer_time_start <= now_utc < summer_time_end else 1
    return (now_utc + timedelta(hours=utc_offset)).date()


# ============================================================
# HAUPTPROGRAMM
# ============================================================

def main():
    target_date = berlin_date() - timedelta(days=1)

    log("=" * 72)
    log("DWD-TAGESWERTE – VORTAG / STATIONS- UND REGIONALARCHIV")
    log("=" * 72)
    log(f"Auswertungstag: {target_date:%d.%m.%Y}")
    log("")

    stations = load_station_list()

    log("Lese DWD-Verzeichnis daily/kl/recent ...")
    daily_index = get_daily_file_index()
    log(f"DWD-Tageswerte-ZIP-Dateien im Verzeichnis: {len(daily_index)}")

    station_results = process_daily_stations(
        stations,
        daily_index,
        target_date,
    )

    log("")
    log("Lese DWD-Verzeichnis hourly/wind/recent ...")
    wind_index = get_wind_file_index()
    log(f"DWD-Stundenwind-ZIP-Dateien im Verzeichnis: {len(wind_index)}")

    station_wind = process_wind_directions(
        [station["station_id"] for station in station_results],
        wind_index,
        target_date,
    )

    output_rows = build_output_rows(
        station_results,
        station_wind,
        target_date,
    )

    existing_count, new_count, total_count, archive_path = save_archive(
        output_rows,
        target_date,
    )

    log("")
    log("=" * 72)
    log("FERTIG")
    log(f"Stationszeilen:       {len(station_results)}")
    log(f"Bundeslandzeilen:     {sum(1 for row in output_rows if row['record_type'] == 'bundesland')}")
    log(f"Deutschlandzeilen:    {sum(1 for row in output_rows if row['record_type'] == 'deutschland')}")
    log(f"Windrichtung:         {len(station_wind)} Stationen")
    log(f"Vorhandene Zeilen:    {existing_count} (andere Tage bleiben erhalten)")
    log(f"Neu geschriebene Zeilen für {date_string_for_log(target_date)}: {new_count}")
    log(f"Zeilen im Archiv:     {total_count}")
    log(f"Monatsarchiv:         {archive_path}")
    log("=" * 72)


def date_string_for_log(value):
    return value.strftime("%d.%m.%Y")


if __name__ == "__main__":
    main()
