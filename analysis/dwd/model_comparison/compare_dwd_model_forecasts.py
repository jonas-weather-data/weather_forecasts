import csv
import gzip
import math
import os
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


# ============================================================
# KONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
REPOSITORY_FILE_INDEX = None

DWD_ARCHIVE_DIR = REPO_ROOT / "analysis" / "dwd" / "daily_archive" / "output"
OUTPUT_DIR = SCRIPT_DIR / "output"
OUTPUT_PREFIX = "dwd_modellvergleich_"

# Maximale rückwärtige Suche nach Modellläufen. Damit werden auch längere
# Vorhersagehorizonte (z. B. GFS) sowie Monatswechsel abgedeckt.
MAX_FORECAST_LEAD_DAYS = 20

# Modellname, erwarteter Archivordner relativ zum Repository,
# Dateinamenspräfix. Die Dateinamen haben das Schema PREFIXYYYY-MM.csv.gz.
MODEL_ARCHIVES = {
    "aifs": {
        "directory": Path("models/aifs/code/aifs_archive"),
        "prefixes": ("aifs_",),
    },
    "aladin": {
        "directory": Path("models/aladin/code/aladin_archive"),
        "prefixes": ("aladin_",),
    },
    "dmi-harmonie": {
        "directory": Path("models/dmi-harmonie/code/dmi_archive"),
        "prefixes": ("dmi_",),
    },
    "gem": {
        "directory": Path("models/gem/code/gem_archive"),
        "prefixes": ("gem_",),
    },
    "gfs": {
        "directory": Path("models/gfs/code/gfs_archive"),
        "prefixes": ("gfs_",),
    },
    "icon": {
        "directory": Path("models/icon/code/icon_archive"),
        "prefixes": ("icon_",),
    },
    "icon-d2": {
        "directory": Path("models/icon-d2/code/icon_d2_archive"),
        "prefixes": ("icon_d2_",),
    },
    "icon-eu": {
        "directory": Path("models/icon-eu/code/icon_eu_archive"),
        "prefixes": ("icon_",),
    },
    "ifs": {
        "directory": Path("models/ifs/code/ifs_archive"),
        "prefixes": ("ifs_",),
    },
    "ukmo": {
        "directory": Path("models/ukmo/code/ukmo_archive"),
        "prefixes": ("ukmo_",),
    },
    "mosmix": {
        "directory": Path("models/mosmix/output/germany/forecast_values"),
        "prefixes": ("mosmix_forecast_archive_",),
    },
}

# Modellklassen für getrennte und faire Auswertungen.
# MOSMIX wird bewusst separat geführt: Es ist ein stationsbezogenes,
# statistisch nachbearbeitetes Prognoseprodukt und kein unverändertes NWP-Gitter.
MODEL_CLASSES = {
    "aifs": "global",
    "aladin": "regional",
    "dmi-harmonie": "regional",
    "gem": "global",
    "gfs": "global",
    "icon": "global",
    "icon-d2": "regional",
    "icon-eu": "regional",
    "ifs": "global",
    "ukmo": "global",
    "mosmix": "mosmix",
}

# Vorhandene Stations-/Gitterpunkt-Zuordnungen. Nur Dateien mit tatsächlich
# gespeicherten Gitterkoordinaten bzw. Abständen liefern eine belastbare Distanz.
# Fehlende Dateien oder fehlende Koordinaten werden ausdrücklich als unbekannt
# behandelt und nicht aus der Modellauflösung geschätzt.
GRID_METADATA_FILES = {
    "aladin": Path("data/reference/station_grids/aladin.csv"),
    "dmi-harmonie": Path("data/reference/station_grids/dmi-harmonie.csv"),
    "gem": Path("data/reference/station_grids/gem.csv"),
    "icon": Path("data/reference/station_grids/icon.csv"),
    "icon-d2": Path("data/reference/station_grids/icon-d2.csv"),
    "icon-eu": Path("data/reference/station_grids/icon-eu.csv"),
    "ukmo": Path("data/reference/station_grids/ukmo.csv"),
}

# Modellparameter -> DWD-Spalte, die denselben bzw. den möglichst
# vergleichbaren Tageswert enthält. TGK_C (DWD-Bodentemperatur) wird
# ausdrücklich NICHT als Temperaturspanne verwendet.
PARAMETERS = {
    "TTT": {"dwd_field": "TMK_C", "unit": "°C", "name": "Tagesmitteltemperatur"},
    "TX": {"dwd_field": "TXK_C", "unit": "°C", "name": "Tageshöchsttemperatur"},
    "TN": {"dwd_field": "TNK_C", "unit": "°C", "name": "Tagestiefsttemperatur"},
    "TGK": {"dwd_field": "TRK_berechnet_C", "unit": "K", "name": "Tägliche Temperaturspanne"},
    "SunD1": {"dwd_field": "SDK_h", "unit": "h", "name": "Sonnenscheindauer"},
    "RR1c": {"dwd_field": "RSK_mm", "unit": "mm", "name": "Niederschlag"},
    "FX1": {"dwd_field": "FX_ms", "unit": "m/s", "name": "Maximale Windgeschwindigkeit / Böe"},
}

PARAMETER_LOOKUP = {
    key.casefold(): key for key in PARAMETERS
}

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

STATE_ALIASES = {
    "baden-wuerttemberg": "Baden-Württemberg",
    "thueringen": "Thüringen",
    "deutschland": "Deutschland",
    "germany": "Deutschland",
}

OUTPUT_COLUMNS = [
    "datum",
    "modell",
    "modellklasse",
    "modelllauf_datum",
    "modelllauf_zeitpunkt",
    "modelllauf_timestamp",
    "modelllauf_utc",
    "vorlauf_kalendertage",
    "vorlauf_stunden_bis_tagesmitte",
    "vorlauf_tage_bis_tagesmitte",
    "record_type",
    "region",
    "station_id",
    "name",
    "bundesland",
    "parameter",
    "parameter_name",
    "einheit",
    "messwert_dwd",
    "prognose_modell",
    "abweichung_modell_minus_dwd",
    "absoluter_fehler",
    "dwd_anzahl_stationen",
    "modell_anzahl_stationen",
    "vergleichsbasis",
    "vergleichsstationen_anzahl",
    "modellpunkt_typ",
    "modellpunkt_id",
    "modellpunkt_latitude",
    "modellpunkt_longitude",
    "modellpunkt_abstand_km",
    "modellpunkt_abstand_km_mittel",
    "modellpunkt_abstand_km_max",
    "modellpunkt_abstand_anzahl",
    "modellgitter_typ",
    "messwert_zeitfenster_hinweis",
    "modell_zeitfenster_hinweis",
]


# ============================================================
# DATUM / ZEIT
# ============================================================

def last_sunday(year, month):
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    last_day = next_month - timedelta(days=1)
    return last_day - timedelta(days=(last_day.weekday() + 1) % 7)


def berlin_date(now_utc=None):
    """Deutsches Kalenderdatum ohne externe tzdata-Abhängigkeit."""
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)

    year = now_utc.year
    summer_start = datetime(
        year, 3, last_sunday(year, 3).day, 1, 0, tzinfo=timezone.utc
    )
    summer_end = datetime(
        year, 10, last_sunday(year, 10).day, 1, 0, tzinfo=timezone.utc
    )
    offset = 2 if summer_start <= now_utc < summer_end else 1
    return (now_utc + timedelta(hours=offset)).date()


def parse_date(value):
    value = str(value or "").strip()
    if not value:
        return None
    match = re.match(r"^(\d{4}-\d{2}-\d{2})", value)
    if match:
        try:
            return date.fromisoformat(match.group(1))
        except ValueError:
            return None
    for fmt in ("%Y%m%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            pass
    return None


def parse_issue_datetime_utc(run_date, issue_time):
    """Liest den tatsächlichen Initialisierungszeitpunkt aus run_date + issue_time.

    run_timestamp ist in den Modellarchiven in der Regel der Zeitpunkt der
    Archivierung und ausdrücklich NICHT der Modellinitialisierung.
    """
    if run_date is None:
        return None

    text = str(issue_time or "").strip()
    if not text:
        return None

    # Einige Archive speichern issue_time bereits als vollständigen Zeitstempel.
    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        else:
            parsed = parsed.astimezone(timezone.utc)
        return parsed
    except ValueError:
        pass

    # Sonstige Archive verwenden z. B. "00:00 UTC", "12:00 UTC" oder "06:00".
    match = re.search(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)", text)
    if not match:
        return None

    hour = int(match.group(1))
    minute = int(match.group(2))
    second = int(match.group(3) or 0)
    if hour > 23 or minute > 59 or second > 59:
        return None

    return datetime(
        run_date.year, run_date.month, run_date.day,
        hour, minute, second, tzinfo=timezone.utc
    )


def calculate_exact_lead_hours(run_date, issue_time, target_date):
    """Vorlauf bis zur Mitte des UTC-Prognosetages (12 UTC).

    Tageswerte sind 24-Stunden-Aggregate. Die Tagesmitte ist deshalb ein
    einheitlicher Referenzzeitpunkt für den zeitlichen Vorlauf. Die genaue
    DWD-/Modell-Bezugsperiode kann je Parameter weiterhin abweichen und wird
    separat gekennzeichnet.
    """
    initialization = parse_issue_datetime_utc(run_date, issue_time)
    if initialization is None:
        return None, ""

    valid_midpoint = datetime(
        target_date.year, target_date.month, target_date.day,
        12, 0, 0, tzinfo=timezone.utc
    )
    hours = (valid_midpoint - initialization).total_seconds() / 3600.0
    return hours, initialization.isoformat(timespec="seconds")


def haversine_distance_km(lat1, lon1, lat2, lon2):
    """Berechnet die Großkreisentfernung zwischen Stations- und Gitterpunkt."""
    try:
        values = [float(lat1), float(lon1), float(lat2), float(lon2)]
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(abs(value) < float("inf") for value in values):
        return None

    lat1, lon1, lat2, lon2 = map(math.radians, values)
    dlat = lat2 - lat1
    dlon = (lon2 - lon1 + math.pi) % (2 * math.pi) - math.pi
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return 2.0 * 6371.0088 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def read_delimited_dicts(path):
    """Liest eine einfache CSV-Datei mit automatisch erkanntem Trennzeichen."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.readline()
        if not sample:
            return []
        delimiter = max((";", ",", "\t", "|"), key=sample.count)
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        rows = []
        for raw in reader:
            rows.append({
                str(key).strip(): (value.strip() if isinstance(value, str) else value)
                for key, value in raw.items()
                if key is not None
            })
        return rows


def load_model_grid_metadata():
    """Lädt vorhandene Gitterpunktabstände; fehlende Angaben bleiben unbekannt."""
    metadata = defaultdict(dict)

    for model_name, relative_path in GRID_METADATA_FILES.items():
        path = REPO_ROOT / relative_path
        if not path.is_file():
            log(f"HINWEIS {model_name}: keine Stations-Gitterdatei; Gitterabstand bleibt unbekannt.")
            continue

        try:
            rows = read_delimited_dicts(path)
        except (OSError, UnicodeError, csv.Error) as exc:
            log(f"WARNUNG {model_name}: Gitterdatei {path.name} nicht lesbar: {exc}")
            continue

        if not rows:
            log(f"WARNUNG {model_name}: Gitterdatei {path.name} ist leer.")
            continue

        loaded = 0
        mosmix_to_station = {}
        if any(not normalize_station_id(row.get("station_id")) for row in rows):
            station_file = REPO_ROOT / "data" / "reference" / "germany" / "stations.csv"
            if station_file.is_file():
                try:
                    station_rows = read_delimited_dicts(station_file)
                    for station_row in station_rows:
                        code = str(station_row.get("mosmix_code") or "").strip()
                        station_id = normalize_station_id(station_row.get("station_id"))
                        if code and station_id:
                            mosmix_to_station[code] = station_id
                except (OSError, UnicodeError, csv.Error) as exc:
                    log(f"HINWEIS {model_name}: stationsdaten.csv für Gitterzuordnung nicht lesbar: {exc}")

        for row in rows:
            station_id = normalize_station_id(row.get("station_id"))
            if not station_id:
                code = str(row.get("mosmix_code") or "").strip()
                station_id = mosmix_to_station.get(code, "")
            if not station_id:
                continue

            grid_lat = parse_number(row.get("grid_latitude"))
            grid_lon = parse_number(row.get("grid_longitude"))
            station_lat = parse_number(row.get("latitude"))
            station_lon = parse_number(row.get("longitude"))
            distance = parse_number(row.get("distance_km"))

            if distance is None and None not in (grid_lat, grid_lon, station_lat, station_lon):
                distance = haversine_distance_km(
                    station_lat, station_lon, grid_lat, grid_lon
                )

            index_value = (
                row.get("grid_index")
                or row.get("aladin_grid_index")
                or row.get("dmi_grid_index")
                or row.get("gem_grid_index")
                or row.get("ukmo_grid_index")
            )
            grid_type = str(row.get("grid_type") or "").strip()

            metadata[model_name][station_id] = {
                "point_type": (
                    "natives Modellgitter mit Koordinaten"
                    if grid_lat is not None and grid_lon is not None
                    else "natives Modellgitter; Koordinaten nicht archiviert"
                ),
                "point_id": str(index_value).strip() if index_value not in (None, "") else "",
                "latitude": grid_lat,
                "longitude": grid_lon,
                "distance_km": distance,
                "grid_type": grid_type,
            }
            loaded += 1

        log(f"{model_name}: Gitterzuordnung für {loaded} Stationen aus {path.name} geladen.")

    return metadata


def model_class(model_name):
    return MODEL_CLASSES.get(model_name, "unbekannt")


def default_model_point_metadata(model_name):
    if model_name == "mosmix":
        point_type = "stationsbezogenes MOSMIX-Prognoseprodukt"
        grid_type = "kein direkt vergleichbares NWP-Gitter"
    elif model_name in {"aifs", "gfs", "ifs"}:
        point_type = (
            "Stationskoordinate an API übergeben; tatsächlich ausgewählte "
            "Gitterzelle nicht im Archiv dokumentiert"
        )
        grid_type = "native Gitterzelle unbekannt"
    else:
        point_type = "Modellpunkt nicht im Archiv dokumentiert"
        grid_type = ""

    return {
        "point_type": point_type,
        "point_id": "",
        "latitude": None,
        "longitude": None,
        "distance_km": None,
        "grid_type": grid_type,
    }


def months_between(start_date, end_date):
    months = []
    current = date(start_date.year, start_date.month, 1)
    last = date(end_date.year, end_date.month, 1)
    while current <= last:
        months.append(current.strftime("%Y-%m"))
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)
    return months


# ============================================================
# ALLGEMEINE HILFSFUNKTIONEN
# ============================================================

def log(message):
    print(message, flush=True)


def parse_number(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null", "na", "n/a"}:
        return None
    # Die DWD- und Modellarchive verwenden Dezimalpunkte. Komma wird nur
    # dann als Dezimalzeichen interpretiert, wenn kein Punkt vorhanden ist.
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    try:
        number = float(text)
    except (TypeError, ValueError, OverflowError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    if number <= -999:
        return None
    return number


def normalize_station_id(value):
    text = str(value or "").strip()
    if not text:
        return ""
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    if not re.fullmatch(r"\d{1,5}", text):
        return ""
    return text.zfill(5)


def normalize_state(value):
    text = str(value or "").strip()
    if not text:
        return ""
    if text.upper() in STATE_CODES:
        return STATE_CODES[text.upper()]
    key = text.casefold()
    if key in STATE_ALIASES:
        return STATE_ALIASES[key]
    return text


def normalize_record_type(value):
    key = str(value or "").strip().casefold()
    if key in {"station", "stations", "stationen"}:
        return "station"
    if key in {"bundesland", "state", "region", "states"}:
        return "bundesland"
    if key in {"deutschland", "germany", "national", "country"}:
        return "deutschland"
    return ""


def normalize_parameter(value):
    return PARAMETER_LOOKUP.get(str(value or "").strip().casefold(), "")


def normalize_model_unit(parameter, value, unit):
    """Konvertiert bekannte abweichende Einheiten in die DWD-Vergleichseinheit."""
    unit_text = str(unit or "").strip().casefold().replace(" ", "")

    if parameter == "FX1":
        if unit_text in {"km/h", "kmh", "kmh-1", "km·h-1", "kmh⁻¹"}:
            return value / 3.6
        if unit_text in {"kt", "knot", "knots"}:
            return value * 0.5144444444
    elif parameter == "SunD1":
        if unit_text in {"s", "sec", "seconds"}:
            return value / 3600.0
        if unit_text in {"min", "minutes"}:
            return value / 60.0
    elif parameter == "RR1c":
        if unit_text in {"m", "meter", "metre"}:
            return value * 1000.0
    elif parameter in {"TTT", "TX", "TN"}:
        if unit_text in {"k", "kelvin"}:
            return value - 273.15

    return value


def read_gzip_csv(path):
    """Liest gzip-komprimierte CSV-Dateien mit Komma oder Semikolon."""
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        sample = handle.readline()
        if not sample:
            return [], []
        delimiter = max((",", ";", "\t", "|"), key=sample.count)
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        fieldnames = [str(name).strip() for name in (reader.fieldnames or [])]
        rows = []
        for raw_row in reader:
            row = {}
            for key, value in raw_row.items():
                if key is not None:
                    row[str(key).strip()] = value.strip() if isinstance(value, str) else value
            rows.append(row)
    return fieldnames, rows


def monthly_archive_path(model_name, config, month):
    global REPOSITORY_FILE_INDEX

    filename_candidates = [f"{prefix}{month}.csv.gz" for prefix in config["prefixes"]]
    expected_dir = REPO_ROOT / config["directory"]

    for filename in filename_candidates:
        candidate = expected_dir / filename
        if candidate.is_file():
            return candidate

    # Fallback nur einmalig indexieren, statt für jedes Modell und jeden
    # fehlenden Monat erneut das gesamte Repository rekursiv zu durchsuchen.
    if REPOSITORY_FILE_INDEX is None:
        REPOSITORY_FILE_INDEX = defaultdict(list)
        for path in REPO_ROOT.rglob("*.csv.gz"):
            if ".git" in path.parts or ".venv" in path.parts:
                continue
            REPOSITORY_FILE_INDEX[path.name].append(path)

    for filename in filename_candidates:
        matches = sorted(REPOSITORY_FILE_INDEX.get(filename, []))
        if matches:
            if len(matches) > 1:
                log(
                    f"WARNUNG {model_name} {month}: Mehrere Dateien namens "
                    f"{filename}; verwende {matches[0].relative_to(REPO_ROOT)}"
                )
            return matches[0]
    return None


# ============================================================
# DWD-MESSWERTE
# ============================================================

def dwd_archive_path(target_date):
    return DWD_ARCHIVE_DIR / f"dwd_{target_date:%Y-%m}.csv.gz"


def dwd_identity(row):
    record_type = normalize_record_type(row.get("record_type"))
    if record_type == "station":
        return record_type, normalize_station_id(row.get("station_id"))
    if record_type == "bundesland":
        return record_type, normalize_state(row.get("region") or row.get("bundesland"))
    if record_type == "deutschland":
        return record_type, "Deutschland"
    return "", ""


def load_dwd_observations(target_date):
    path = dwd_archive_path(target_date)
    if not path.is_file():
        raise FileNotFoundError(
            f"DWD-Monatsarchiv nicht gefunden: {path}\n"
            "Zuerst muss das DWD-Tageswertearchiv für den Vortag erfolgreich gelaufen sein."
        )

    fieldnames, rows = read_gzip_csv(path)
    required = {"datum", "record_type"}
    missing = required - set(fieldnames)
    if missing:
        raise ValueError(
            f"DWD-Archiv {path.name}: erforderliche Spalten fehlen: {sorted(missing)}"
        )

    observations = {}
    station_counts = defaultdict(set)

    for row in rows:
        if parse_date(row.get("datum")) != target_date:
            continue

        record_type, identity = dwd_identity(row)
        if not record_type or not identity:
            continue

        state = normalize_state(row.get("bundesland") or row.get("region"))
        for parameter, config in PARAMETERS.items():
            value = parse_number(row.get(config["dwd_field"]))
            if value is None:
                continue

            key = (record_type, identity, parameter)
            observations[key] = {
                "value": value,
                "region": normalize_state(row.get("region") or row.get("bundesland")),
                "station_id": normalize_station_id(row.get("station_id")),
                "name": str(row.get("name") or "").strip(),
                "bundesland": normalize_state(row.get("bundesland")),
                "anzahl_stationen": parse_number(row.get("anzahl_stationen")),
            }

            # Die DWD-Archivspalte anzahl_stationen zählt alle Stationen,
            # auch wenn für einzelne Parameter Fehlwerte vorliegen. Für den
            # Vergleich wird deshalb zusätzlich die tatsächliche Zahl der
            # Stationen mit gültigem Wert je Parameter ermittelt.
            if record_type == "station":
                station_id = normalize_station_id(row.get("station_id"))
                station_counts[(parameter, state)].add(station_id)
                station_counts[(parameter, "Deutschland")].add(station_id)

    for (record_type, identity, parameter), observation in observations.items():
        if record_type == "station":
            observation["anzahl_stationen"] = 1
        elif record_type == "bundesland":
            observation["anzahl_stationen"] = len(
                station_counts.get((parameter, identity), set())
            )
        elif record_type == "deutschland":
            observation["anzahl_stationen"] = len(
                station_counts.get((parameter, "Deutschland"), set())
            )

    if not observations:
        raise RuntimeError(
            f"Im DWD-Archiv {path.name} wurden keine vergleichbaren Messwerte "
            f"für den {target_date:%d.%m.%Y} gefunden."
        )

    log(f"DWD-Messwerte: {len(observations)} gültige Vergleichswerte für {target_date:%d.%m.%Y}")
    return observations


# ============================================================
# MODELLARCHIVE
# ============================================================

def load_model_rows(model_name, config, target_date):
    first_run_date = target_date - timedelta(days=MAX_FORECAST_LEAD_DAYS)
    months = months_between(first_run_date, target_date)
    all_rows = []
    found_files = []

    for month in months:
        path = monthly_archive_path(model_name, config, month)
        if path is None:
            continue

        try:
            fieldnames, rows = read_gzip_csv(path)
        except (OSError, EOFError, gzip.BadGzipFile, UnicodeError, csv.Error) as exc:
            log(f"WARNUNG {model_name}: Archiv {path} kann nicht gelesen werden: {exc}")
            continue

        required = {"forecast_date", "parameter", "value"}
        missing = required - set(fieldnames)
        if missing:
            log(
                f"WARNUNG {model_name}: {path.name} übersprungen; "
                f"Spalten fehlen: {sorted(missing)}"
            )
            continue

        found_files.append(path)
        for row in rows:
            if parse_date(row.get("forecast_date")) != target_date:
                continue

            run_date = parse_date(row.get("run_date"))
            if run_date is None:
                run_date = parse_date(row.get("run_timestamp"))
            if run_date is None:
                continue
            lead_days = (target_date - run_date).days
            if lead_days < 0 or lead_days > MAX_FORECAST_LEAD_DAYS:
                continue

            parameter = normalize_parameter(row.get("parameter"))
            if not parameter:
                continue

            value = parse_number(row.get("value"))
            if value is None:
                continue

            record_type = normalize_record_type(row.get("record_type"))
            if not record_type:
                continue

            if record_type == "station":
                identity = normalize_station_id(row.get("station_id"))
                if not identity:
                    continue
                region = normalize_state(row.get("bundesland") or row.get("region"))
            elif record_type == "bundesland":
                identity = normalize_state(row.get("region") or row.get("bundesland"))
                region = identity
                if not identity:
                    continue
            else:
                identity = "Deutschland"
                region = "Deutschland"

            value = normalize_model_unit(parameter, value, row.get("unit"))
            issue_time = str(row.get("issue_time") or "").strip()
            run_timestamp = str(row.get("run_timestamp") or "").strip()
            run_identity = "|".join(
                part for part in (issue_time, run_timestamp) if part
            ) or run_date.isoformat()
            lead_hours, initialization_utc = calculate_exact_lead_hours(
                run_date, issue_time, target_date
            )

            all_rows.append({
                "modell": model_name,
                "run_date": run_date,
                "issue_time": issue_time,
                "run_timestamp": run_timestamp,
                "run_identity": run_identity,
                "lead_days": lead_days,
                "lead_hours": lead_hours,
                "initialization_utc": initialization_utc,
                "model_class": model_class(model_name),
                "record_type": record_type,
                "identity": identity,
                "region": region,
                "station_id": normalize_station_id(row.get("station_id")),
                "name": str(row.get("name") or "").strip(),
                "bundesland": normalize_state(row.get("bundesland") or region),
                "parameter": parameter,
                "value": value,
                "model_station_count": parse_number(row.get("anzahl_stationen")),
            })

    if found_files:
        log(
            f"{model_name}: {len(found_files)} Monatsarchive gelesen, "
            f"{len(all_rows)} passende Prognosewerte für {target_date:%d.%m.%Y}"
        )
    else:
        log(f"{model_name}: keine passenden Monatsarchive im Suchzeitraum gefunden.")

    return all_rows


# ============================================================
# VERGLEICH
# ============================================================

def make_comparison_rows(
    model_name,
    model_rows,
    observations,
    target_date,
    grid_metadata=None,
):
    """Erzeugt Stationsvergleiche und daraus stationsgleiche Regionalmittel.

    Die Modell- und DWD-Mittelwerte je Bundesland/Deutschland werden nur aus
    denselben gültigen Stationen berechnet. Bereits voraggregierte Archivwerte
    dienen nur als Fallback, falls für einen Lauf/Parameter keine Stationswerte
    verfügbar sind.
    """
    rows = []
    grid_metadata = grid_metadata or {}
    station_metadata = grid_metadata.get(model_name, {})
    grouped_station_rows = defaultdict(lambda: {"all": [], "states": defaultdict(list)})
    seen = set()

    def append_unique(output_row):
        unique_key = (
            output_row["modell"],
            output_row["modelllauf_datum"],
            output_row["modelllauf_zeitpunkt"],
            output_row["modelllauf_timestamp"],
            output_row["record_type"],
            output_row["station_id"] or output_row["region"],
            output_row["parameter"],
        )
        if unique_key in seen:
            return False
        seen.add(unique_key)
        rows.append(output_row)
        return True

    def base_output_row(forecast, record_type, region, station_id, name,
                        dwd_value, model_value, dwd_count, model_count,
                        comparison_basis, point_info=None, distance_summary=None):
        error = model_value - dwd_value
        point_info = point_info or default_model_point_metadata(model_name)
        distance_summary = distance_summary or {}
        return {
            "datum": target_date.isoformat(),
            "modell": model_name,
            "modellklasse": forecast.get("model_class") or model_class(model_name),
            "modelllauf_datum": forecast["run_date"].isoformat(),
            "modelllauf_zeitpunkt": forecast.get("issue_time", ""),
            "modelllauf_timestamp": forecast.get("run_timestamp", ""),
            "modelllauf_utc": forecast.get("initialization_utc", ""),
            "vorlauf_kalendertage": forecast["lead_days"],
            "vorlauf_stunden_bis_tagesmitte": (
                round(forecast["lead_hours"], 2)
                if forecast.get("lead_hours") is not None else ""
            ),
            "vorlauf_tage_bis_tagesmitte": (
                round(forecast["lead_hours"] / 24.0, 4)
                if forecast.get("lead_hours") is not None else ""
            ),
            "record_type": record_type,
            "region": region,
            "station_id": station_id,
            "name": name,
            "bundesland": region if record_type == "station" else (
                region if record_type == "bundesland" else "Deutschland"
            ),
            "parameter": forecast["parameter"],
            "parameter_name": PARAMETERS[forecast["parameter"]]["name"],
            "einheit": PARAMETERS[forecast["parameter"]]["unit"],
            "messwert_dwd": round(dwd_value, 4),
            "prognose_modell": round(model_value, 4),
            "abweichung_modell_minus_dwd": round(error, 4),
            "absoluter_fehler": round(abs(error), 4),
            "dwd_anzahl_stationen": (
                int(dwd_count) if dwd_count is not None else ""
            ),
            "modell_anzahl_stationen": (
                int(model_count) if model_count is not None else ""
            ),
            "vergleichsbasis": comparison_basis,
            "vergleichsstationen_anzahl": (
                int(dwd_count) if dwd_count is not None else ""
            ),
            "modellpunkt_typ": point_info.get("point_type", ""),
            "modellpunkt_id": point_info.get("point_id", ""),
            "modellpunkt_latitude": (
                round(point_info["latitude"], 6)
                if point_info.get("latitude") is not None else ""
            ),
            "modellpunkt_longitude": (
                round(point_info["longitude"], 6)
                if point_info.get("longitude") is not None else ""
            ),
            "modellpunkt_abstand_km": (
                round(point_info["distance_km"], 3)
                if point_info.get("distance_km") is not None else ""
            ),
            "modellpunkt_abstand_km_mittel": distance_summary.get("mean", ""),
            "modellpunkt_abstand_km_max": distance_summary.get("max", ""),
            "modellpunkt_abstand_anzahl": distance_summary.get("count", ""),
            "modellgitter_typ": point_info.get("grid_type", ""),
            "messwert_zeitfenster_hinweis": (
                "DWD-KL-Tageswert; Bezugszeitraum kann je Parameter und Station variieren."
            ),
            "modell_zeitfenster_hinweis": (
                "Modell-Tageswert; Vorlaufstunden beziehen sich auf 12 UTC "
                "als Mitte des Prognosetages."
            ),
        }

    # 1. Einzelstationsvergleiche: Nur Stationen mit tatsächlich vorhandenem
    # DWD-Messwert und Modellwert werden berücksichtigt.
    for forecast in model_rows:
        if forecast["record_type"] != "station":
            continue

        station_id = forecast["station_id"]
        observation_key = ("station", station_id, forecast["parameter"])
        observation = observations.get(observation_key)
        if observation is None:
            continue

        point_info = station_metadata.get(station_id)
        if point_info is None:
            point_info = default_model_point_metadata(model_name)

        output_row = base_output_row(
            forecast=forecast,
            record_type="station",
            region=forecast["bundesland"],
            station_id=station_id,
            name=observation["name"] or forecast["name"],
            dwd_value=observation["value"],
            model_value=forecast["value"],
            dwd_count=1,
            model_count=1,
            comparison_basis="direkter Stationsvergleich",
            point_info=point_info,
        )
        if append_unique(output_row):
            run_parameter_key = (
                forecast["run_date"].isoformat(),
                forecast["run_identity"],
                forecast["parameter"],
            )
            item = {
                "forecast": forecast,
                "station_id": station_id,
                "bundesland": observation["bundesland"] or forecast["bundesland"],
                "dwd_value": observation["value"],
                "model_value": forecast["value"],
                "distance_km": point_info.get("distance_km"),
                "grid_type": point_info.get("grid_type", ""),
            }
            grouped_station_rows[run_parameter_key]["all"].append(item)
            grouped_station_rows[run_parameter_key]["states"][item["bundesland"]].append(item)

    # 2. Bundesland- und Deutschlandmittel aus exakt denselben Stationen
    # bilden, die auch im jeweiligen Modell-DWD-Stationsvergleich vorkommen.
    created_aggregates = set()

    def aggregate_entries(entries):
        count = len(entries)
        if not count:
            return None
        dwd_mean = sum(item["dwd_value"] for item in entries) / count
        model_mean = sum(item["model_value"] for item in entries) / count
        distances = [
            item["distance_km"] for item in entries
            if item["distance_km"] is not None
        ]
        grid_types = sorted({item["grid_type"] for item in entries if item["grid_type"]})
        return {
            "count": count,
            "dwd_mean": dwd_mean,
            "model_mean": model_mean,
            "distance_mean": (
                round(sum(distances) / len(distances), 3) if distances else ""
            ),
            "distance_max": round(max(distances), 3) if distances else "",
            "distance_count": len(distances),
            "grid_type": " | ".join(grid_types),
        }

    for run_parameter_key, group in grouped_station_rows.items():
        all_entries = group["all"]
        if not all_entries:
            continue
        representative = all_entries[0]["forecast"]

        for state, entries in group["states"].items():
            aggregate = aggregate_entries(entries)
            if aggregate is None:
                continue
            region_forecast = dict(representative)
            region_forecast["record_type"] = "bundesland"
            region_forecast["identity"] = state
            region_forecast["region"] = state
            region_forecast["bundesland"] = state
            region_forecast["station_id"] = ""
            point_info = {
                "point_type": "stationsgleiche Regionalmittel aus Modellgitterpunkten",
                "point_id": "",
                "latitude": None,
                "longitude": None,
                "distance_km": None,
                "grid_type": aggregate["grid_type"],
            }
            row = base_output_row(
                forecast=region_forecast,
                record_type="bundesland",
                region=state,
                station_id="",
                name="",
                dwd_value=aggregate["dwd_mean"],
                model_value=aggregate["model_mean"],
                dwd_count=aggregate["count"],
                model_count=aggregate["count"],
                comparison_basis="gemeinsame DWD-/Modellstationen",
                point_info=point_info,
                distance_summary={
                    "mean": aggregate["distance_mean"],
                    "max": aggregate["distance_max"],
                    "count": aggregate["distance_count"],
                },
            )
            append_unique(row)
            created_aggregates.add((run_parameter_key, "bundesland", state))

        germany_aggregate = aggregate_entries(all_entries)
        if germany_aggregate is not None:
            germany_forecast = dict(representative)
            germany_forecast["record_type"] = "deutschland"
            germany_forecast["identity"] = "Deutschland"
            germany_forecast["region"] = "Deutschland"
            germany_forecast["bundesland"] = "Deutschland"
            germany_forecast["station_id"] = ""
            point_info = {
                "point_type": "stationsgleicher Deutschlandmittelwert aus Modellgitterpunkten",
                "point_id": "",
                "latitude": None,
                "longitude": None,
                "distance_km": None,
                "grid_type": germany_aggregate["grid_type"],
            }
            row = base_output_row(
                forecast=germany_forecast,
                record_type="deutschland",
                region="Deutschland",
                station_id="",
                name="",
                dwd_value=germany_aggregate["dwd_mean"],
                model_value=germany_aggregate["model_mean"],
                dwd_count=germany_aggregate["count"],
                model_count=germany_aggregate["count"],
                comparison_basis="gemeinsame DWD-/Modellstationen",
                point_info=point_info,
                distance_summary={
                    "mean": germany_aggregate["distance_mean"],
                    "max": germany_aggregate["distance_max"],
                    "count": germany_aggregate["distance_count"],
                },
            )
            append_unique(row)
            created_aggregates.add((run_parameter_key, "deutschland", "Deutschland"))

    # 3. Fallback für Modellarchive, die nur voraggregierte Bundesland- oder
    # Deutschlandwerte enthalten. Diese Zeilen werden als nicht stationsgleich
    # gekennzeichnet und sind damit im späteren Ranking erkennbar.
    for forecast in model_rows:
        if forecast["record_type"] == "station":
            continue

        run_parameter_key = (
            forecast["run_date"].isoformat(),
            forecast["run_identity"],
            forecast["parameter"],
        )
        record_type = forecast["record_type"]
        identity = forecast["identity"]
        if (run_parameter_key, record_type, identity) in created_aggregates:
            continue

        observation = observations.get((record_type, identity, forecast["parameter"]))
        if observation is None:
            continue

        model_count = forecast["model_station_count"]
        dwd_count = observation["anzahl_stationen"]
        point_info = default_model_point_metadata(model_name)
        output_row = base_output_row(
            forecast=forecast,
            record_type=record_type,
            region=forecast["region"],
            station_id="",
            name="",
            dwd_value=observation["value"],
            model_value=forecast["value"],
            dwd_count=dwd_count,
            model_count=model_count,
            comparison_basis="voraggregierte Werte; Stationsbasis nicht prüfbar",
            point_info=point_info,
        )
        append_unique(output_row)
        created_aggregates.add((run_parameter_key, record_type, identity))

    return rows


# ============================================================
# MONATLICHES VERGLEICHSARCHIV
# ============================================================

def output_archive_path(target_date):
    return OUTPUT_DIR / f"{OUTPUT_PREFIX}{target_date:%Y-%m}.csv.gz"


def comparison_identity(row):
    return (
        row.get("datum", ""),
        row.get("modell", ""),
        row.get("modelllauf_datum", ""),
        row.get("modelllauf_zeitpunkt", ""),
        row.get("modelllauf_timestamp", ""),
        row.get("record_type", ""),
        row.get("station_id", "") or row.get("region", ""),
        row.get("parameter", ""),
    )


def save_comparison_archive(new_rows, target_date):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = output_archive_path(target_date)
    existing_rows = []
    existing_columns = []

    if path.is_file():
        existing_columns, existing_rows = read_gzip_csv(path)

    # Beim erneuten Lauf nur den Zieltag ersetzen; andere Tage des Monats bleiben.
    retained_rows = [
        row for row in existing_rows
        if parse_date(row.get("datum")) != target_date
    ]

    merged = {}
    for row in retained_rows + new_rows:
        merged[comparison_identity(row)] = row

    rows = list(merged.values())
    rows.sort(
        key=lambda row: (
            row.get("datum", ""),
            row.get("modell", ""),
            float(row.get("vorlauf_stunden_bis_tagesmitte") or 0),
            int(row.get("vorlauf_kalendertage") or 0),
            row.get("record_type", ""),
            row.get("bundesland", ""),
            row.get("station_id", ""),
            row.get("parameter", ""),
        )
    )

    fieldnames = list(OUTPUT_COLUMNS)
    for column in existing_columns:
        if column not in fieldnames:
            fieldnames.append(column)

    temporary = path.with_name(path.name + ".tmp")
    try:
        with gzip.open(
            temporary,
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
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()

    return path, len(retained_rows), len(new_rows), len(rows)


# ============================================================
# HAUPTPROGRAMM
# ============================================================

def main():
    target_date = berlin_date() - timedelta(days=1)
    first_run_date = target_date - timedelta(days=MAX_FORECAST_LEAD_DAYS)

    log("=" * 78)
    log("DWD-MODELLVERGLEICH – VORTAG / ALLE MODELLVORLÄUFE")
    log("Modellklassen: regional / global / mosmix; Regionalmittel aus gemeinsamer Stationsbasis")
    log("Exakter Vorlauf: Stunden bis 12 UTC (Tagesmitte); run_timestamp bleibt Archivzeitstempel.")
    log("=" * 78)
    log(f"Mess-/Prognosetag:       {target_date:%d.%m.%Y}")
    log(f"Modellläufe ab:         {first_run_date:%d.%m.%Y}")
    log(f"Maximaler Vorlauf:      {MAX_FORECAST_LEAD_DAYS} Kalendertage")
    log("")

    observations = load_dwd_observations(target_date)
    grid_metadata = load_model_grid_metadata()
    all_comparisons = []
    model_summaries = Counter()
    missing_models = []

    for model_name, config in MODEL_ARCHIVES.items():
        model_rows = load_model_rows(model_name, config, target_date)
        if not model_rows:
            missing_models.append(
                f"{model_name}: keine Prognosewerte für {target_date:%d.%m.%Y} "
                f"im Suchzeitraum von {MAX_FORECAST_LEAD_DAYS} Tagen"
            )
            continue

        comparisons = make_comparison_rows(
            model_name,
            model_rows,
            observations,
            target_date,
            grid_metadata=grid_metadata,
        )
        if not comparisons:
            missing_models.append(
                f"{model_name}: Prognosen vorhanden, aber keine passenden Vergleiche "
                "mit den DWD-Messwerten"
            )
            continue

        all_comparisons.extend(comparisons)
        model_summaries[model_name] = len(comparisons)
        log(f"  {model_name}: {len(comparisons)} passende Vergleiche")

    if missing_models:
        details = "\n  - ".join(missing_models)
        raise RuntimeError(
            "DWD-Modellvergleich abgebrochen: Nicht alle elf erwarteten Modelle "
            "liefern Vergleichswerte. Das bestehende Vergleichsarchiv wurde "
            "nicht verändert. Fehlende Modelle:\n  - " + details
        )

    if not all_comparisons:
        raise RuntimeError(
            "Es konnten keine Modellprognosen mit DWD-Messwerten verknüpft werden. "
            "Prüfe DWD-Archiv, Modellarchivpfade, forecast_date und Stations-IDs. "
            "Ein vorhandenes Vergleichsarchiv wurde nicht verändert."
        )

    path, retained_count, new_count, total_count = save_comparison_archive(
        all_comparisons,
        target_date,
    )

    # Zusammenfassung nach Modell und Vorlauf zur direkten Kontrolle.
    lead_counts = Counter(
        (row["modell"], row["vorlauf_kalendertage"])
        for row in all_comparisons
    )
    exact_lead_counts = Counter(
        row["modell"] for row in all_comparisons
        if row.get("vorlauf_stunden_bis_tagesmitte") not in (None, "")
    )

    log("")
    log("ERGEBNIS")
    log("-" * 78)
    for model_name in MODEL_ARCHIVES:
        count = model_summaries.get(model_name, 0)
        if count:
            leads = sorted(
                lead for model, lead in lead_counts if model == model_name
            )
            log(
                f"{model_name:14s} ({model_class(model_name):8s}): "
                f"{count:7d} Vergleiche; Vorlauf {min(leads)} bis {max(leads)} "
                f"Kalendertage; exakte Stundenwerte: {exact_lead_counts.get(model_name, 0)}"
            )
    log("")
    log(f"DWD-Messwerte:             {len(observations)}")
    log(f"Neue Vergleichszeilen:     {new_count}")
    log(f"Vorhandene andere Tage:    {retained_count}")
    log(f"Zeilen im Monatsarchiv:    {total_count}")
    log(f"Vergleichsarchiv:          {path}")
    log("=" * 78)


if __name__ == "__main__":
    main()
