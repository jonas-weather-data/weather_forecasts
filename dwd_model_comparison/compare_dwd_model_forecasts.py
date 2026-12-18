import csv
import gzip
import os
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


# ============================================================
# KONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
REPOSITORY_FILE_INDEX = None

DWD_ARCHIVE_DIR = REPO_ROOT / "dwd_daily_archive" / "output"
OUTPUT_DIR = SCRIPT_DIR / "output"
OUTPUT_PREFIX = "dwd_modellvergleich_"

# Maximale rückwärtige Suche nach Modellläufen. Damit werden auch längere
# Vorhersagehorizonte (z. B. GFS) sowie Monatswechsel abgedeckt.
MAX_FORECAST_LEAD_DAYS = 20

# Modellname, erwarteter Archivordner relativ zum Repository,
# Dateinamenspräfix. Die Dateinamen haben das Schema PREFIXYYYY-MM.csv.gz.
MODEL_ARCHIVES = {
    "aifs": {
        "directory": Path("aifs/code/aifs_archive"),
        "prefixes": ("aifs_",),
    },
    "aladin": {
        "directory": Path("aladin/code/aladin_archive"),
        "prefixes": ("aladin_",),
    },
    "dmi-harmonie": {
        "directory": Path("dmi-harmonie/code/dmi_harmonie_archive"),
        "prefixes": ("dmi_harmonie_", "dmi-harmonie_"),
    },
    "gem": {
        "directory": Path("gem/code/gem_archive"),
        "prefixes": ("gem_",),
    },
    "gfs": {
        "directory": Path("gfs/code/gfs_archive"),
        "prefixes": ("gfs_",),
    },
    "icon": {
        "directory": Path("icon/code/icon_archive"),
        "prefixes": ("icon_",),
    },
    "icon-d2": {
        "directory": Path("icon-d2/code/icon_d2_archive"),
        "prefixes": ("icon_d2_",),
    },
    "icon-eu": {
        "directory": Path("icon-eu/code/icon_eu_archive"),
        "prefixes": ("icon_eu_",),
    },
    "ifs": {
        "directory": Path("ifs/code/ifs_archive"),
        "prefixes": ("ifs_",),
    },
    "ukmo": {
        "directory": Path("ukmo/code/ukmo_archive"),
        "prefixes": ("ukmo_",),
    },
    "mosmix": {
        "directory": Path("mosmix/output/germany/forecast_values"),
        "prefixes": ("mosmix_forecast_archive_",),
    },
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
    "modelllauf_datum",
    "modelllauf_zeitpunkt",
    "modelllauf_timestamp",
    "vorlauf_kalendertage",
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

            all_rows.append({
                "modell": model_name,
                "run_date": run_date,
                "issue_time": issue_time,
                "run_timestamp": run_timestamp,
                "run_identity": run_identity,
                "lead_days": lead_days,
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

def build_model_station_counts(model_rows):
    counts = defaultdict(set)
    for row in model_rows:
        if row["record_type"] != "station":
            continue
        run_key = (
            row["run_date"].isoformat(),
            row["run_identity"],
            row["parameter"],
        )
        counts[(run_key, row["bundesland"])].add(row["station_id"])
        counts[(run_key, "Deutschland")].add(row["station_id"])
    return {key: len(value) for key, value in counts.items()}


def make_comparison_rows(model_name, model_rows, observations, target_date):
    rows = []
    station_counts = build_model_station_counts(model_rows)
    seen = set()

    for forecast in model_rows:
        observation_key = (
            forecast["record_type"],
            forecast["identity"],
            forecast["parameter"],
        )
        observation = observations.get(observation_key)
        if observation is None:
            continue

        dwd_value = observation["value"]
        forecast_value = forecast["value"]
        error = forecast_value - dwd_value

        run_key = (
            forecast["run_date"].isoformat(),
            forecast["run_identity"],
            forecast["parameter"],
        )

        if forecast["record_type"] == "station":
            model_count = 1
        else:
            model_count = forecast["model_station_count"]
            if model_count is None:
                model_count = station_counts.get(
                    (run_key, forecast["identity"]),
                    station_counts.get((run_key, forecast["region"]), 0),
                )

        dwd_count = observation["anzahl_stationen"]
        if dwd_count is None and forecast["record_type"] == "station":
            dwd_count = 1

        output_row = {
            "datum": target_date.isoformat(),
            "modell": model_name,
            "modelllauf_datum": forecast["run_date"].isoformat(),
            "modelllauf_zeitpunkt": forecast["issue_time"],
            "modelllauf_timestamp": forecast["run_timestamp"],
            "vorlauf_kalendertage": forecast["lead_days"],
            "record_type": forecast["record_type"],
            "region": forecast["region"],
            "station_id": forecast["station_id"],
            "name": observation["name"] or forecast["name"],
            "bundesland": observation["bundesland"] or forecast["bundesland"],
            "parameter": forecast["parameter"],
            "parameter_name": PARAMETERS[forecast["parameter"]]["name"],
            "einheit": PARAMETERS[forecast["parameter"]]["unit"],
            "messwert_dwd": round(dwd_value, 4),
            "prognose_modell": round(forecast_value, 4),
            "abweichung_modell_minus_dwd": round(error, 4),
            "absoluter_fehler": round(abs(error), 4),
            "dwd_anzahl_stationen": (
                int(dwd_count) if dwd_count is not None else ""
            ),
            "modell_anzahl_stationen": (
                int(model_count) if model_count is not None else ""
            ),
            "messwert_zeitfenster_hinweis": (
                "DWD-KL-Tageswert; Bezugszeitraum kann je Parameter und Station variieren."
            ),
            "modell_zeitfenster_hinweis": (
                "UTC laut GFS-Archivskript."
                if model_name == "gfs"
                else "Zeitfenster im Modellarchiv nicht separat dokumentiert."
            ),
        }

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
            continue
        seen.add(unique_key)
        rows.append(output_row)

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
    log("=" * 78)
    log(f"Mess-/Prognosetag:       {target_date:%d.%m.%Y}")
    log(f"Modellläufe ab:         {first_run_date:%d.%m.%Y}")
    log(f"Maximaler Vorlauf:      {MAX_FORECAST_LEAD_DAYS} Kalendertage")
    log("")

    observations = load_dwd_observations(target_date)
    all_comparisons = []
    model_summaries = Counter()

    for model_name, config in MODEL_ARCHIVES.items():
        model_rows = load_model_rows(model_name, config, target_date)
        if not model_rows:
            continue

        comparisons = make_comparison_rows(
            model_name,
            model_rows,
            observations,
            target_date,
        )
        all_comparisons.extend(comparisons)
        model_summaries[model_name] = len(comparisons)
        log(f"  {model_name}: {len(comparisons)} passende Vergleiche")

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
                f"{model_name:14s}: {count:7d} Vergleiche; "
                f"Vorlauf {min(leads)} bis {max(leads)} Tage"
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
