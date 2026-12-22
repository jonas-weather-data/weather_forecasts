
import os
import math
import zipfile
from io import BytesIO
from datetime import timedelta
import gzip

from xml.etree import ElementTree as ET

import pandas as pd
import requests


# ============================================================
# KONFIGURATION
# ============================================================

MOSMIX_URL = (
    "https://opendata.dwd.de/weather/local_forecasts/"
    "mos/MOSMIX_L/all_stations/kml/"
    "MOSMIX_L_LATEST.kmz"
)

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(BASE_DIR)))

STATION_FILE = os.path.join(REPO_DIR, "data", "reference", "germany", "stations.csv")

OUTPUT_DIR = os.path.join(
    REPO_DIR,
    "models",
    "mosmix",
    "output",
    "germany",
    "forecast_values"
)

OUTPUT_PREFIX = "mosmix_forecast_archive"

LOCK_FILE = os.path.join(
    OUTPUT_DIR,
    ".running"
)

REQUEST_TIMEOUT = 180


def get_archive_file(run_date):

    month = pd.Timestamp(run_date).strftime("%Y-%m")

    return os.path.join(
        OUTPUT_DIR,
        f"{OUTPUT_PREFIX}_{month}.csv.gz"
    )


# ============================================================
# MOSMIX-PARAMETER
# Entspricht der Konfiguration aus main_germany.py
# ============================================================

PARAMETERS = {

    "TX": {
        "name": "Höchsttemperatur",
        "unit": "°C",
        "aggregation": "max",
        "window_hours": 12,
        "conversion": "kelvin"
    },

    "TN": {
        "name": "Tiefsttemperatur",
        "unit": "°C",
        "aggregation": "min",
        "window_hours": 12,
        "conversion": "kelvin"
    },

    "TGK": {
        "name": "Tagesgang",
        "unit": "°C",
        "aggregation": "difference",
        "window_hours": 0,
        "conversion": "identity"
    },

    "TTT": {
        "name": "Tagesmitteltemperatur",
        "unit": "°C",
        "aggregation": "mean",
        "window_hours": 0,
        "conversion": "kelvin"
    },

    "SunD": {
        "name": "Sonnenscheindauer des Vortages",
        "unit": "h",
        "aggregation": "value",
        "window_hours": 0,
        "conversion": "seconds_to_hours"
    },

    "SunD1": {
        "name": "Tages-Sonnenscheindauer aus stündlichen Werten",
        "unit": "h",
        "aggregation": "sum",
        "window_hours": 1,
        "conversion": "seconds_to_hours"
    },

    "RR1c": {
        "name": "Niederschlagsmenge",
        "unit": "mm",
        "aggregation": "sum",
        "window_hours": 1,
        "conversion": "identity"
    },

    "FX1": {
        "name": "Stärkste Windböe",
        "unit": "km/h",
        "aggregation": "max",
        "window_hours": 1,
        "conversion": "ms_to_kmh"
    }

}


# ============================================================
# XML-NAMESPACES
# ============================================================

NS = {
    "kml": "http://www.opengis.net/kml/2.2",
    "dwd": (
        "https://opendata.dwd.de/weather/lib/"
        "pointforecast_dwd_extension_V1_0.xsd"
    )
}


# ============================================================
# HTTP
# ============================================================

HTTP = requests.Session()

HTTP.headers.update({
    "User-Agent": "DWD-MOSMIX-Prognosearchiv/1.0"
})


def get(url):

    response = HTTP.get(
        url,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    return response


# ============================================================
# LOGGING
# ============================================================

def log(message):

    print(
        message,
        flush=True
    )


# ============================================================
# STATIONSDATEN LADEN
# ============================================================

def load_station_data():

    log("[1/5] Lade Stationsdaten ...")

    if not os.path.exists(STATION_FILE):

        raise FileNotFoundError(
            f"Datei nicht gefunden: {STATION_FILE}"
        )

    df = pd.read_csv(
        STATION_FILE,
        sep=",",
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    df.columns = [
        str(column).strip().lower()
        for column in df.columns
    ]

    required = {
        "mosmix_code",
        "mosmix_name",
        "station_id",
        "name",
        "bundesland",
        "latitude",
        "longitude",
        "stationshoehe"
    }

    missing = required - set(df.columns)

    if missing:

        raise ValueError(
            "Fehlende Spalten: "
            + ", ".join(sorted(missing))
        )

    df = df[
        [
            "mosmix_code",
            "mosmix_name",
            "station_id",
            "name",
            "bundesland",
            "latitude",
            "longitude",
            "stationshoehe"
        ]
    ].copy()

    for column in [
        "mosmix_code",
        "mosmix_name",
        "station_id",
        "name",
        "bundesland"
    ]:

        df[column] = df[column].str.strip()

    for column in [
        "latitude",
        "longitude",
        "stationshoehe"
    ]:

        df[column] = pd.to_numeric(
            df[column].str.replace(
                ",",
                ".",
                regex=False
            ),
            errors="coerce"
        )

    df = df[
        (df["mosmix_code"] != "")
        & (df["bundesland"] != "")
        & df["latitude"].notna()
        & df["longitude"].notna()
    ].copy()

    df = df.drop_duplicates(
        subset="mosmix_code",
        keep="first"
    )

    log(
        f"      {len(df)} Stationen geladen."
    )

    return df


# ============================================================
# MOSMIX-KMZ LADEN
# ============================================================

def download_mosmix():

    log("[2/5] Lade aktuelle MOSMIX-L-Datei ...")

    response = get(MOSMIX_URL)

    log(
        f"      Download: "
        f"{len(response.content) / 1024 / 1024:.1f} MB"
    )

    content = response.content

    if not zipfile.is_zipfile(BytesIO(content)):
        raise RuntimeError(
            "Die heruntergeladene MOSMIX-L-Datei ist kein gültiges KMZ."
        )

    return content


# ============================================================
# ZAHLEN AUS MOSMIX PARSEN
# ============================================================

def parse_forecast_values(value_text):

    if not value_text:
        return []

    result = []

    for token in value_text.split():

        try:
            value = float(
                token.replace(",", ".")
            )

        except ValueError:
            result.append(None)
            continue

        if not math.isfinite(value) or value <= -900:

            result.append(None)
            continue

        result.append(value)

    return result


# ============================================================
# MOSMIX-ZEITSTEMPEL
# ============================================================

def parse_time_steps(root):

    time_steps = []

    for node in root.findall(
        ".//dwd:TimeStep",
        NS
    ):

        try:

            timestamp = pd.to_datetime(
                node.text.strip(),
                utc=True
            )

            time_steps.append(timestamp)

        except Exception:
            continue

    if not time_steps:

        raise RuntimeError(
            "Keine MOSMIX-Zeitstempel gefunden."
        )

    time_steps = pd.DatetimeIndex(time_steps)

    if not time_steps.is_monotonic_increasing:
        raise RuntimeError(
            "MOSMIX-Zeitstempel sind nicht chronologisch sortiert."
        )

    if time_steps.has_duplicates:
        raise RuntimeError(
            "Doppelte MOSMIX-Zeitstempel gefunden."
        )

    return time_steps


def parse_issue_time(root):

    node = root.find(
        ".//dwd:ProductDefinition/dwd:IssueTime",
        NS
    )

    if node is None or not node.text:

        raise RuntimeError(
            "MOSMIX IssueTime nicht gefunden."
        )

    return pd.to_datetime(
        node.text.strip(),
        utc=True
    )


# ============================================================
# VERFÜGBARE PROGNOSETAGE
# ============================================================

def get_forecast_dates(time_steps):

    today = pd.Timestamp.now(
        tz="Europe/Berlin"
    ).date()

    last_day = today + timedelta(days=9)

    dates = sorted({
        timestamp.date()
        for timestamp in time_steps
        if today <= timestamp.date() <= last_day
    })

    if not dates:

        raise RuntimeError(
            "Keine zukünftigen Prognosetage gefunden."
        )

    return dates


# ============================================================
# MOSMIX-DATEN EINMALIG EINLESEN
# ============================================================

def load_mosmix_data(
    kmz_bytes,
    station_data
):

    log("[3/5] Verarbeite MOSMIX-L-Daten ...")

    with zipfile.ZipFile(
        BytesIO(kmz_bytes)
    ) as archive:

        kml_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".kml")
        ]

        if not kml_files:

            raise RuntimeError(
                "Keine KML-Datei in KMZ gefunden."
            )

        with archive.open(kml_files[0]) as stream:
            root = ET.parse(stream).getroot()

    issue_time = parse_issue_time(root)

    time_steps = parse_time_steps(root)

    log(
        "      MOSMIX-L-Lauf: "
        + issue_time.strftime("%d.%m.%Y %Hz")
    )

    log(
        f"      {len(time_steps)} Prognosezeitpunkte."
    )

    placemarks = root.findall(
        ".//kml:Placemark",
        NS
    )

    log(
        f"      {len(placemarks)} MOSMIX-Placemarks."
    )

    station_lookup = {
        mosmix_code: {
            "mosmix_code": mosmix_code,
            **station_info
        }
        for mosmix_code, station_info in (
            station_data
            .set_index("mosmix_code")
            .to_dict("index")
            .items()
        )
    }

    forecasts_by_station = {}

    for placemark in placemarks:

        name_node = placemark.find(
            "kml:name",
            NS
        )

        if name_node is None or not name_node.text:
            continue

        mosmix_code = name_node.text.strip()

        if mosmix_code not in station_lookup:
            continue

        forecasts = {}

        for forecast in placemark.findall(
            ".//dwd:Forecast",
            NS
        ):

            element_name = forecast.get(
                "{" + NS["dwd"] + "}elementName"
            )

            if element_name not in PARAMETERS:
                continue

            value_node = forecast.find(
                "dwd:value",
                NS
            )

            if value_node is None:
                continue

            values = parse_forecast_values(
                value_node.text
            )

            if len(values) != len(time_steps):
                continue

            forecasts[element_name] = values

        forecasts_by_station[mosmix_code] = {
            "station": station_lookup[mosmix_code],
            "forecasts": forecasts
        }

    log(
        f"      {len(forecasts_by_station)} "
        "zugeordnete Stationen."
    )

    return (
        time_steps,
        issue_time,
        forecasts_by_station
    )


# ============================================================
# EINHEITENUMRECHNUNG
# ============================================================

def convert_values(
    values,
    conversion
):

    if conversion == "kelvin":

        return [
            value - 273.15
            for value in values
        ]

    if conversion == "seconds_to_hours":

        return [
            value / 3600.0
            for value in values
        ]

    if conversion == "ms_to_kmh":

        return [
            value * 3.6
            for value in values
        ]

    return values


# ============================================================
# EINZELNE STATION UND EINEN TAG AUSWERTEN
# ============================================================

def process_station_day(
    station_info,
    forecasts,
    time_steps,
    target_date
):

    day_start = pd.Timestamp(
        target_date,
        tz="UTC"
    )

    day_end = day_start + pd.Timedelta(days=1)

    result = {
        "mosmix_code": station_info["mosmix_code"],
        "mosmix_name": station_info["mosmix_name"],
        "station_id": station_info["station_id"],
        "name": station_info["name"],
        "bundesland": station_info["bundesland"],
        "latitude": station_info["latitude"],
        "longitude": station_info["longitude"],
        "stationshoehe": station_info["stationshoehe"]
    }

    for parameter, config in PARAMETERS.items():

        values = forecasts.get(parameter)

        if values is None:

            result[parameter] = None
            continue

        selected = []

        window_hours = config["window_hours"]

        for timestamp, value in zip(
            time_steps,
            values
        ):

            if value is None:
                continue

            # SunD: Tageswert um 06 UTC am Folgetag.
            # Der Wert wird dem vorhergehenden UTC-Kalendertag zugeordnet.

            if parameter == "SunD":

                sun_timestamp = (
                    day_end
                    + pd.Timedelta(hours=6)
                )

                if timestamp == sun_timestamp:
                    selected.append(value)

            # TX und TN:
            # 12-Stunden-Intervall 06:00 bis 18:00 UTC

            elif window_hours == 12:

                target_timestamp = (
                    day_start
                    + pd.Timedelta(hours=18)
                )

                if timestamp == target_timestamp:
                    selected.append(value)

            # TTT:
            # Alle verfügbaren Stunden-/Prognosewerte
            # von 00:00 bis exklusiv 24:00 UTC.

            elif window_hours == 0:

                if (
                    timestamp >= day_start
                    and timestamp < day_end
                ):

                    selected.append(value)

            # Stundenintervalle:
            # 01:00 bis einschließlich 24:00 UTC.
            # SunD1 wird dadurch aus den 24 Stundenwerten
            # des betreffenden UTC-Kalendertages gebildet.

            else:

                if (
                    timestamp > day_start
                    and timestamp <= day_end
                ):

                    selected.append(value)

        if not selected:

            result[parameter] = None
            continue

        # RR1c und SunD1:
        # Für vollständige vergangene Prognosetage müssen
        # 24 Stundenwerte vorhanden sein.
        # Der aktuelle UTC-Tag darf unvollständig sein.

        if parameter in ("RR1c", "SunD1"):

            if (
                len(selected) < 24
                and target_date != pd.Timestamp.now(
                    tz="UTC"
                ).date()
            ):

                result[parameter] = None
                continue

        selected = convert_values(
            selected,
            config["conversion"]
        )

        # TX und TN:
        # 12-Stunden-Extrem mit TTT-Stundenextrem
        # des gesamten Kalendertages kombinieren.

        if parameter in ("TX", "TN"):

            ttt_values = forecasts.get("TTT")

            if ttt_values is None:

                result[parameter] = None
                continue

            ttt_selected = []

            for timestamp, value in zip(
                time_steps,
                ttt_values
            ):

                if (
                    value is not None
                    and timestamp >= day_start
                    and timestamp < day_end
                ):

                    ttt_selected.append(
                        value - 273.15
                    )

            if not ttt_selected:

                result[parameter] = None
                continue

            candidates = (
                selected + ttt_selected
            )

            if parameter == "TX":

                result[parameter] = max(
                    candidates
                )

            else:

                result[parameter] = min(
                    candidates
                )

            continue

        aggregation = config["aggregation"]

        if aggregation == "max":

            final_value = max(selected)

        elif aggregation == "min":

            final_value = min(selected)

        elif aggregation == "mean":

            final_value = sum(selected) / len(selected)

        elif aggregation == "sum":

            final_value = sum(selected)

        elif aggregation == "value":

            final_value = selected[0]

        else:

            final_value = None

        result[parameter] = final_value

    # Tagesgang aus Höchst- und Tiefsttemperatur berechnen.

    if (
        result["TX"] is not None
        and result["TN"] is not None
    ):

        result["TGK"] = (
            result["TX"] - result["TN"]
        )

    return result


# ============================================================
# CSV-ZEILEN FÜR STATIONSWERTE
# ============================================================

def create_station_rows(
    results,
    target_date,
    run_date,
    created_at,
    issue_time
):

    rows = []

    for result in results:

        for parameter, config in PARAMETERS.items():

            rows.append({

                "run_date": run_date,

                "run_timestamp": created_at,

                "issue_time": issue_time,

                "forecast_date": target_date,

                "record_type": "station",

                "statistic": "station",

                "region": result["bundesland"],

                "mosmix_code": result["mosmix_code"],

                "mosmix_name": result["mosmix_name"],

                "station_id": result["station_id"],

                "name": result["name"],

                "bundesland": result["bundesland"],

                "latitude": result["latitude"],

                "longitude": result["longitude"],

                "stationshoehe": result["stationshoehe"],

                "parameter": parameter,

                "parameter_name": config["name"],

                "unit": config["unit"],

                "value": result[parameter]

            })

    return rows


# ============================================================
# BUNDESLAND- UND DEUTSCHLANDWERTE
# ============================================================

def create_aggregate_rows(
    results,
    station_data,
    target_date,
    run_date,
    created_at,
    issue_time
):

    rows = []

    df = pd.DataFrame(results)

    state_names = sorted(
        station_data["bundesland"]
        .dropna()
        .unique()
    )

    regions = [
        (
            "bundesland",
            state,
            df.loc[
                df["bundesland"] == state
            ]
        )
        for state in state_names
    ]

    regions.append((
        "deutschland",
        "Deutschland",
        df
    ))

    for record_type, region, region_df in regions:

        for parameter, config in PARAMETERS.items():

            values = pd.to_numeric(
                region_df[parameter],
                errors="coerce"
            ).dropna()

            statistics = {

                "max": (
                    values.max()
                    if not values.empty
                    else None
                ),

                "mean": (
                    values.mean()
                    if not values.empty
                    else None
                ),

                "min": (
                    values.min()
                    if not values.empty
                    else None
                )

            }

            for statistic, value in statistics.items():

                rows.append({

                    "run_date": run_date,

                    "run_timestamp": created_at,

                    "issue_time": issue_time,

                    "forecast_date": target_date,

                    "record_type": record_type,

                    "statistic": statistic,

                    "region": region,

                    "mosmix_code": "",

                    "mosmix_name": "",

                    "station_id": "",

                    "name": "",

                    "bundesland": (
                        region
                        if record_type == "bundesland"
                        else ""
                    ),

                    "latitude": None,

                    "longitude": None,

                    "stationshoehe": None,

                    "parameter": parameter,

                    "parameter_name": config["name"],

                    "unit": config["unit"],

                    "value": value

                })

    return rows


# ============================================================
# BEREITS ARCHIVIERTEN MOSMIX-LAUF PRÜFEN
# ============================================================

def archived_run_status(
    issue_time,
    run_date
):

    output_file = get_archive_file(run_date)

    if not os.path.exists(output_file):
        return False, False

    target_issue_time = pd.Timestamp(
        issue_time
    ).isoformat()

    issue_found = False
    sund1_found = False

    for chunk in pd.read_csv(
        output_file,
        usecols=[
            "issue_time",
            "parameter",
            "value"
        ],
        dtype=str,
        encoding="utf-8",
        compression="gzip",
        chunksize=500_000
    ):

        matching = chunk.loc[
            chunk["issue_time"].eq(target_issue_time)
        ]

        if matching.empty:
            continue

        issue_found = True

        sund1_rows = matching.loc[
            matching["parameter"]
            .fillna("")
            .str.strip()
            .str.casefold()
            .eq("sund1")
        ]

        if not sund1_rows.empty:

            valid_values = (
                sund1_rows["value"]
                .fillna("")
                .astype(str)
                .str.strip()
            )

            if valid_values.ne("").any():

                sund1_found = True
                break

    return issue_found, sund1_found


# ============================================================
# SPERRE
# ============================================================

def acquire_lock():

    try:

        descriptor = os.open(
            LOCK_FILE,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY
        )

        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(str(os.getpid()))

        return True

    except FileExistsError:

        return False


def release_lock():

    if os.path.exists(LOCK_FILE):
        os.remove(LOCK_FILE)


# ============================================================
# CSV SCHREIBEN
# ============================================================

def save_archive(
    rows,
    run_date
):

    if not rows:

        raise RuntimeError(
            "Es wurden keine CSV-Datensätze erzeugt."
        )

    new_data = pd.DataFrame(rows)

    output_file = get_archive_file(run_date)

    file_exists = os.path.exists(output_file)

    # GZIP erlaubt das Anhängen weiterer komprimierter
    # Datenblöcke. Die Datei bleibt eine reguläre CSV.gz
    # und kann vollständig mit pandas eingelesen werden.

    with gzip.open(
        output_file,
        mode="at",
        encoding="utf-8",
        newline=""
    ) as file:

        new_data.to_csv(
            file,
            index=False,
            sep=",",
            header=not file_exists,
            na_rep=""
        )

    log(
        f"      {len(new_data)} neue Datensätze gespeichert."
    )

    log(
        f"      Archivdatei: {output_file}"
    )

    log(
        f"      Dateigröße: "
        f"{os.path.getsize(output_file) / 1024 / 1024:.2f} MB"
    )


# ============================================================
# HAUPTPROGRAMM
# ============================================================

def main():

    log("")
    log("=" * 70)
    log("MOSMIX-L – PROGNOSEARCHIV DEUTSCHLAND")
    log("=" * 70)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    if not acquire_lock():

        log(
            "Ein anderer Lauf ist bereits aktiv. Abbruch."
        )

        return

    try:

        created_at = pd.Timestamp.now(
            tz="Europe/Berlin"
        ).isoformat()

        run_date = pd.Timestamp.now(
            tz="Europe/Berlin"
        ).strftime("%Y-%m-%d")

        # ----------------------------------------------------
        # 1. STATIONSDATEN
        # ----------------------------------------------------

        station_data = load_station_data()

        # ----------------------------------------------------
        # 2. MOSMIX DOWNLOAD
        # ----------------------------------------------------

        kmz_bytes = download_mosmix()

        # ----------------------------------------------------
        # 3. MOSMIX-DATEN EINLESEN
        # ----------------------------------------------------

        (
            time_steps,
            issue_time,
            forecasts_by_station
        ) = load_mosmix_data(
            kmz_bytes,
            station_data
        )

        run_archived, sund1_archived = archived_run_status(
            issue_time,
            run_date
        )

        if run_archived and sund1_archived:

            log(
                "Dieser MOSMIX-L-Lauf wurde bereits vollständig "
                "inklusive SunD1 archiviert. Abbruch."
            )

            return

        backfill_only_sund1 = run_archived

        if backfill_only_sund1:

            log(
                "MOSMIX-L-Lauf existiert bereits. "
                "Ergänze ausschließlich die bisher fehlenden "
                "stündlich summierten SunD1-Werte."
            )

        forecast_dates = get_forecast_dates(
            time_steps
        )

        log("")

        log(
            f"{len(forecast_dates)} Prognosetage gefunden:"
        )

        for target_date in forecast_dates:

            log(
                target_date.strftime("%d.%m.%Y")
            )

        # ----------------------------------------------------
        # 4. ALLE PROGNOSETAGE AUSWERTEN
        # ----------------------------------------------------

        all_rows = []

        for day_number, target_date in enumerate(
            forecast_dates,
            start=1
        ):

            log("")
            log("=" * 70)

            log(
                f"PROGNOSETAG {day_number}/{len(forecast_dates)}: "
                + target_date.strftime("%d.%m.%Y")
            )

            log("=" * 70)

            results = []

            for mosmix_code, station_data_entry in (
                forecasts_by_station.items()
            ):

                result = process_station_day(
                    station_info=station_data_entry["station"],
                    forecasts=station_data_entry["forecasts"],
                    time_steps=time_steps,
                    target_date=target_date
                )

                results.append(result)

            log(
                f"      {len(results)} Stationen ausgewertet."
            )

            for parameter in PARAMETERS:

                valid_count = sum(
                    1
                    for result in results
                    if result[parameter] is not None
                )

                log(
                    f"      {parameter}: "
                    f"{valid_count} gültige Stationen"
                )

            # Stationswerte

            all_rows.extend(
                create_station_rows(
                    results=results,
                    target_date=target_date,
                    run_date=run_date,
                    created_at=created_at,
                    issue_time=issue_time.isoformat()
                )
            )

            # Bundesland- und Deutschlandwerte

            all_rows.extend(
                create_aggregate_rows(
                    results=results,
                    station_data=station_data,
                    target_date=target_date,
                    run_date=run_date,
                    created_at=created_at,
                    issue_time=issue_time.isoformat()
                )
            )

        if not all_rows:

            raise RuntimeError(
                "Es wurden keine Prognosedaten erzeugt."
            )

        # Bei einem bereits archivierten Lauf nur SunD1 ergänzen.
        # Alle bisherigen Modellparameter bleiben unangetastet.

        if backfill_only_sund1:

            all_rows = [
                row
                for row in all_rows
                if row["parameter"] == "SunD1"
            ]

            valid_sund1 = sum(
                1
                for row in all_rows
                if row["record_type"] == "station"
                and row["value"] is not None
            )

            if valid_sund1 == 0:

                raise RuntimeError(
                    "Der vorhandene MOSMIX-L-Lauf konnte nicht um "
                    "gültige SunD1-Werte ergänzt werden."
                )

        # ----------------------------------------------------
        # 5. CSV ARCHIVIEREN
        # ----------------------------------------------------

        log("")
        log("[5/5] Schreibe Prognosearchiv ...")

        save_archive(
            all_rows,
            run_date
        )

        valid_sund1 = sum(
            1
            for row in all_rows
            if row["record_type"] == "station"
            and row["parameter"] == "SunD1"
            and row["value"] is not None
        )

        log(
            f"      Gültige stündlich summierte SunD1-Stationswerte: "
            f"{valid_sund1:,}"
        )

        log("")
        log("=" * 70)
        log("MOSMIX-L-PROGNOSEARCHIV ERFOLGREICH AKTUALISIERT")
        log("=" * 70)

        log(
            f"Prognoselauf: {issue_time.strftime('%d.%m.%Y %Hz')}"
        )

        log(
            f"Prognosetage: {len(forecast_dates)}"
        )

        log(
            f"Neue Datensätze: {len(all_rows)}"
        )

        log(
            f"Ausgabedatei: {get_archive_file(run_date)}"
        )

    finally:

        release_lock()


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()
