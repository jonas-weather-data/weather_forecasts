#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Importiert ICON-DMO und MOSMIX-L unabhängig für JONAS.

Quellen
------
- DWD ICON global DMO: zwei KMZ-Dateien je Lauf (stündlich bis +78 h,
  danach dreistündlich bis +168 h).
- DWD MOSMIX-L: eine KMZ-Datei mit den Stationsprognosen bis +240 h.

Die Dateien werden anhand von DWD-Stations-ID bzw. MOSMIX-Code den 448
JONAS-Stationen zugeordnet. Beide Quellen bleiben im Ergebnis getrennt
sichtbar; zusätzliche "preferred_*"-Spalten wählen ICON-DMO, sofern an
Station und gültigem UTC-Zeitpunkt vorhanden, sonst MOSMIX-L. So liefert
MOSMIX automatisch auch die Zeitverlängerung hinter dem ICON-Horizont.

Es werden keine bestehenden Modellimporte, produktiven Workflows oder
Open-Meteo-Endpunkte verwendet oder verändert.

Aufruf aus dem Repository:
    py analysis/jonas/code/jonas_dwd_model_context_import.py

Parser-/Logiktest ohne Netzwerk:
    py analysis/jonas/code/jonas_dwd_model_context_import.py --self-test

Benötigt nur requests (bereits in requirements.txt vorhanden) und Python-
Standardbibliothek.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin, urlsplit
import xml.etree.ElementTree as ET

import requests


# ---------------------------------------------------------------------------
# DWD-Endpunkte und Importkonfiguration
# ---------------------------------------------------------------------------

DWD_ICON_INDEX_URL = (
    "https://opendata.dwd.de/weather/local_forecasts/"
    "dmo/icon/all_stations/kmz/"
)
DWD_MOSMIX_L_URL = (
    "https://opendata.dwd.de/weather/local_forecasts/"
    "mos/MOSMIX_L/all_stations/kml/MOSMIX_L_LATEST.kmz"
)

ICON_FILENAME_RE = re.compile(
    r"^ptp_gdmog_(?P<lead>078_1|168_3)_(?P<stamp>\d{6})\.kmz$",
    re.IGNORECASE,
)

USER_AGENT = "JONAS-DWD-Model-Context/1.0"
REQUEST_TIMEOUT = (20, 180)
REQUEST_ATTEMPTS = 3

# MOSMIX-L enthält je nach Station und Lauf unterschiedlich viele Parameter.
# Deshalb werden beim Import ALLE im KMZ enthaltenen MOSMIX-Elemente der
# JONAS-Stationen archiviert. Bekannte meteorologische Felder werden zusätzlich
# in kanonische Einheiten überführt; unbekannte/neue DWD-Felder bleiben als
# mosmix_raw_<code> erhalten und gehen nicht verloren.

# Rohcode -> (einheitliches Feld, Umrechnung)
# DMO-Rad1h/RadS3 kommen in J/cm²; MOSMIX in kJ/m².
ICON_MAP: dict[str, tuple[str, str]] = {
    "ttt": ("temperature_2m_c", "kelvin_to_celsius"),
    "td": ("dew_point_2m_c", "kelvin_to_celsius"),
    "tx": ("temperature_max_2m_last_12h_c", "kelvin_to_celsius"),
    "tn": ("temperature_min_2m_last_12h_c", "kelvin_to_celsius"),
    "t5cm": ("temperature_5cm_c", "kelvin_to_celsius"),
    "dd": ("wind_direction_10m_deg", "identity"),
    "ff": ("wind_speed_10m_ms", "identity"),
    "fx3": ("wind_gust_max_last_3h_ms", "identity"),
    "n": ("cloud_cover_total_pct", "identity"),
    "neff": ("cloud_cover_effective_pct", "identity"),
    "nl": ("cloud_cover_low_pct", "identity"),
    "nm": ("cloud_cover_mid_pct", "identity"),
    "nh": ("cloud_cover_high_pct", "identity"),
    "pppp": ("pressure_msl_hpa", "pascal_to_hpa"),
    "rad1h": ("global_radiation_last_1h_kj_m2", "joule_cm2_to_kj_m2"),
    "rads3": ("shortwave_radiation_net_last_3h_kj_m2", "joule_cm2_to_kj_m2"),
    "radl3": ("longwave_radiation_net_last_3h_kj_m2", "identity"),
    "rr1": ("precipitation_last_1h_mm", "identity"),
    "rr3": ("precipitation_last_3h_mm", "identity"),
    "rrs1c": ("snow_water_equivalent_last_1h_mm", "identity"),
    "rrs3c": ("snow_water_equivalent_last_3h_mm", "identity"),
    "ww": ("weather_significant_code", "identity"),
    "w1w2": ("weather_last_6h_code", "identity"),
}

MOSMIX_MAP: dict[str, tuple[str, str]] = {
    "ttt": ("temperature_2m_c", "kelvin_to_celsius"),
    "td": ("dew_point_2m_c", "kelvin_to_celsius"),
    "tx": ("temperature_max_2m_last_12h_c", "kelvin_to_celsius"),
    "tn": ("temperature_min_2m_last_12h_c", "kelvin_to_celsius"),
    "tm": ("temperature_mean_2m_last_24h_c", "kelvin_to_celsius"),
    "t5cm": ("temperature_5cm_c", "kelvin_to_celsius"),
    "tg": ("temperature_min_5cm_last_12h_c", "kelvin_to_celsius"),
    "dd": ("wind_direction_10m_deg", "identity"),
    "ff": ("wind_speed_10m_ms", "identity"),
    "fx1": ("wind_gust_max_last_1h_ms", "identity"),
    "fx3": ("wind_gust_max_last_3h_ms", "identity"),
    "ffxh": ("wind_gust_max_last_12h_ms", "identity"),
    "n": ("cloud_cover_total_pct", "identity"),
    "neff": ("cloud_cover_effective_pct", "identity"),
    "n05": ("cloud_cover_below_500ft_pct", "identity"),
    "ni": ("cloud_cover_low_pct", "identity"),
    "nm": ("cloud_cover_mid_pct", "identity"),
    "nh": ("cloud_cover_high_pct", "identity"),
    "nlm": ("cloud_cover_below_7km_pct", "identity"),
    "pppp": ("pressure_msl_hpa", "pascal_to_hpa"),
    "rad1h": ("global_radiation_last_1h_kj_m2", "identity"),
    "rads3": ("shortwave_radiation_net_last_3h_kj_m2", "identity"),
    "radl3": ("longwave_radiation_net_last_3h_kj_m2", "identity"),
    "rr1c": ("precipitation_last_1h_mm", "identity"),
    "rr3c": ("precipitation_last_3h_mm", "identity"),
    "rr6c": ("precipitation_last_6h_mm", "identity"),
    "rrhc": ("precipitation_last_12h_mm", "identity"),
    "rrdc": ("precipitation_last_24h_mm", "identity"),
    "rrl1c": ("liquid_precipitation_last_1h_mm", "identity"),
    "rrs1c": ("snow_water_equivalent_last_1h_mm", "identity"),
    "rrs3c": ("snow_water_equivalent_last_3h_mm", "identity"),
    "vv": ("visibility_m", "identity"),
    "vv10": ("probability_visibility_below_1000m_pct", "identity"),
    "sund1": ("sunshine_duration_last_1h_s", "identity"),
    "sund3": ("sunshine_duration_last_3h_s", "identity"),
    "rsund": ("relative_sunshine_duration_last_24h_pct", "identity"),
    "ww": ("weather_significant_code", "identity"),
    "w1w2": ("weather_last_6h_code", "identity"),
    "fxh25": ("probability_wind_gust_ge_25kn_last_12h_pct", "identity"),
    "fxh40": ("probability_wind_gust_ge_40kn_last_12h_pct", "identity"),
    "fxh55": ("probability_wind_gust_ge_55kn_last_12h_pct", "identity"),
    "fx625": ("probability_wind_gust_ge_25kn_last_6h_pct", "identity"),
    "fx640": ("probability_wind_gust_ge_40kn_last_6h_pct", "identity"),
    "fx655": ("probability_wind_gust_ge_55kn_last_6h_pct", "identity"),
    "wwm": ("probability_fog_last_1h_pct", "identity"),
    "wwm6": ("probability_fog_last_6h_pct", "identity"),
    "wwmh": ("probability_fog_last_12h_pct", "identity"),
    "rh00": ("probability_precipitation_gt_0mm_last_12h_pct", "identity"),
    "rh02": ("probability_precipitation_gt_0_2mm_last_12h_pct", "identity"),
    "rh10": ("probability_precipitation_gt_1mm_last_12h_pct", "identity"),
    "rh50": ("probability_precipitation_gt_5mm_last_12h_pct", "identity"),
    "r600": ("probability_precipitation_gt_0mm_last_6h_pct", "identity"),
    "r602": ("probability_precipitation_gt_0_2mm_last_6h_pct", "identity"),
    "r650": ("probability_precipitation_gt_5mm_last_6h_pct", "identity"),
    "rd00": ("probability_precipitation_gt_0mm_last_24h_pct", "identity"),
    "rd02": ("probability_precipitation_gt_0_2mm_last_24h_pct", "identity"),
    "rd50": ("probability_precipitation_gt_5mm_last_24h_pct", "identity"),
    "wwp": ("probability_precipitation_last_1h_pct", "identity"),
    "wwp6": ("probability_precipitation_last_6h_pct", "identity"),
    "wwph": ("probability_precipitation_last_12h_pct", "identity"),
    "wwpd": ("probability_precipitation_last_24h_pct", "identity"),
    "wwl": ("probability_liquid_precipitation_last_1h_pct", "identity"),
    "wws": ("probability_solid_precipitation_last_1h_pct", "identity"),
    "wwf": ("probability_freezing_rain_last_1h_pct", "identity"),
    "wwt": ("probability_thunder_last_1h_pct", "identity"),
    "e_ttt": ("absolute_temperature_error_estimate_2m_k", "identity"),
}

ICON_CODES = set(ICON_MAP)
FEATURE_FIELDS = sorted(
    {field for field, _conversion in ICON_MAP.values()}
    | {field for field, _conversion in MOSMIX_MAP.values()}
)


# ---------------------------------------------------------------------------
# Datenstrukturen und allgemeine Hilfsfunktionen
# ---------------------------------------------------------------------------

@dataclass
class Station:
    station_id: str
    mosmix_code: str
    name: str
    bundesland: str
    latitude: float
    longitude: float
    stationshoehe: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "station_id": self.station_id,
            "mosmix_code": self.mosmix_code,
            "name": self.name,
            "bundesland": self.bundesland,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "stationshoehe": self.stationshoehe,
        }


@dataclass
class SourceRun:
    source: str
    issue_time: datetime
    time_steps: list[datetime]
    # station_id -> raw element code -> aligned values for time_steps
    station_values: dict[str, dict[str, list[float | None]]]
    field_codes: set[str]
    malformed_series: int = 0


class HrefParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value:
                self.hrefs.append(value)
                break


def log(message: str) -> None:
    print(message, flush=True)


def local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].split(":")[-1]


def normalize_station_id(value: object) -> str:
    text = str(value or "").strip()
    if text.isdigit():
        return text.zfill(5)
    return text.upper()


def parse_number(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text in {"-", "--", "NA", "N/A"}:
        return None
    try:
        number = float(text.replace(",", "."))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= -900:
        return None
    return number


def parse_value_series(value_text: str | None) -> list[float | None]:
    if not value_text:
        return []
    return [parse_number(token) for token in value_text.split()]


def parse_utc_datetime(value: str | None) -> datetime:
    if not value or not value.strip():
        raise ValueError("Leerer UTC-Zeitstempel in DWD-KML.")
    text = value.strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def format_utc(value: datetime | None) -> str:
    if value is None:
        return ""
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def find_repo_root(explicit: str | None = None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "data" / "reference" / "germany" / "stations.csv").is_file():
            raise FileNotFoundError(
                f"Unter --repo-root wurde keine Stationsdatei gefunden: {root / 'data/reference/germany/stations.csv'}"
            )
        return root

    for parent in Path(__file__).resolve().parents:
        if (parent / "data" / "reference" / "germany" / "stations.csv").is_file():
            return parent
    raise FileNotFoundError(
        "Repository-Wurzel nicht gefunden. Das Skript muss unter "
        "analysis/jonas/code liegen oder --repo-root erhalten."
    )


def load_stations(path: Path) -> dict[str, Station]:
    if not path.is_file():
        raise FileNotFoundError(f"Stationsdatei fehlt: {path}")

    stations: dict[str, Station] = {}
    mosmix_to_station: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "station_id", "mosmix_code", "name", "bundesland",
            "latitude", "longitude", "stationshoehe",
        }
        columns = {str(column).strip() for column in (reader.fieldnames or [])}
        missing = required - columns
        if missing:
            raise ValueError(f"In stations.csv fehlen Spalten: {sorted(missing)}")

        for raw in reader:
            station_id = normalize_station_id(raw.get("station_id"))
            mosmix_code = str(raw.get("mosmix_code") or "").strip()
            if not station_id or not mosmix_code:
                continue
            if station_id in stations:
                raise ValueError(f"Doppelte DWD-Stations-ID in stations.csv: {station_id}")
            code_key = mosmix_code.casefold()
            if code_key in mosmix_to_station:
                raise ValueError(f"Doppelter MOSMIX-Code in stations.csv: {mosmix_code}")
            try:
                latitude = float(str(raw.get("latitude", "")).replace(",", "."))
                longitude = float(str(raw.get("longitude", "")).replace(",", "."))
            except ValueError as exc:
                raise ValueError(f"Ungültige Koordinaten für Station {station_id}.") from exc
            height = parse_number(raw.get("stationshoehe"))
            stations[station_id] = Station(
                station_id=station_id,
                mosmix_code=mosmix_code,
                name=str(raw.get("name") or "").strip(),
                bundesland=str(raw.get("bundesland") or "").strip(),
                latitude=latitude,
                longitude=longitude,
                stationshoehe=height,
            )
            mosmix_to_station.add(code_key)

    if not stations:
        raise RuntimeError("Die zentrale Stationsdatei enthält keine verwendbaren Stationen.")
    return stations


def create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "application/vnd.google-earth.kmz,application/vnd.google-earth.kml+xml,application/xml,text/html,*/*",
    })
    return session


def download_bytes(session: requests.Session, url: str, description: str) -> tuple[bytes, dict[str, str]]:
    last_error: Exception | None = None
    for attempt in range(1, REQUEST_ATTEMPTS + 1):
        try:
            response = session.get(url, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            payload = response.content
            if not payload:
                raise RuntimeError(f"DWD lieferte eine leere Datei für {description}.")
            log(f"{description}: {len(payload) / 1024 / 1024:.1f} MB geladen.")
            return payload, dict(response.headers)
        except (requests.RequestException, RuntimeError) as exc:
            last_error = exc
            if attempt < REQUEST_ATTEMPTS:
                wait_seconds = attempt * 3
                log(f"WARNUNG: {description} fehlgeschlagen ({exc}); neuer Versuch in {wait_seconds}s.")
                time.sleep(wait_seconds)
    raise RuntimeError(f"DWD-Download fehlgeschlagen ({description}): {last_error}") from last_error


def download_text(session: requests.Session, url: str, description: str) -> str:
    payload, _headers = download_bytes(session, url, description)
    for encoding in ("utf-8", "latin-1"):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"DWD-Verzeichnis konnte nicht dekodiert werden: {description}")


# ---------------------------------------------------------------------------
# Ermittlung eines zusammengehörenden ICON-DMO-Laufpaares
# ---------------------------------------------------------------------------

def date_from_dmo_stamp(stamp: str, now_utc: datetime) -> datetime:
    """Rekonstruiert DDHHMM aus dem DMO-Dateinamen einschließlich Monatswechsel."""
    if not re.fullmatch(r"\d{6}", stamp):
        raise ValueError(f"Ungültiger DMO-Laufstempel: {stamp}")
    day = int(stamp[0:2])
    hour = int(stamp[2:4])
    minute = int(stamp[4:6])
    if not 1 <= day <= 31 or hour > 23 or minute > 59:
        raise ValueError(f"Ungültiger DMO-Laufstempel: {stamp}")

    latest_allowed = now_utc.astimezone(timezone.utc) + timedelta(days=1)
    year, month = latest_allowed.year, latest_allowed.month
    for _ in range(4):
        try:
            candidate = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
        except ValueError:
            candidate = None
        if candidate is not None and candidate <= latest_allowed:
            return candidate
        if month == 1:
            year, month = year - 1, 12
        else:
            month -= 1
    raise ValueError(f"DMO-Laufstempel kann keinem plausiblen Datum zugeordnet werden: {stamp}")


def list_dmo_file_names(index_html: str) -> list[str]:
    parser = HrefParser()
    parser.feed(index_html)
    names = []
    for href in parser.hrefs:
        name = Path(urlsplit(href).path).name
        if ICON_FILENAME_RE.fullmatch(name):
            names.append(name)
    return sorted(set(names))


def select_latest_dmo_pair(file_names: Iterable[str], now_utc: datetime) -> tuple[str, str, datetime]:
    short: dict[str, tuple[datetime, str]] = {}
    long: dict[str, tuple[datetime, str]] = {}

    for name in file_names:
        match = ICON_FILENAME_RE.fullmatch(name)
        if not match:
            continue
        stamp = match.group("stamp")
        run_time = date_from_dmo_stamp(stamp, now_utc)
        if match.group("lead") == "078_1":
            short[stamp] = (run_time, name)
        else:
            long[stamp] = (run_time, name)

    common = set(short) & set(long)
    if not common:
        raise RuntimeError(
            "Im DWD-ICON-DMO-Verzeichnis wurde kein vollständiges Laufpaar gefunden. "
            f"Stündliche Dateien: {sorted(short.values())}; dreistündliche Dateien: {sorted(long.values())}"
        )
    stamp = max(common, key=lambda item: short[item][0])
    return short[stamp][1], long[stamp][1], short[stamp][0]


# ---------------------------------------------------------------------------
# KML/KMZ-Parser für MOSMIX-L und ICON-DMO
# ---------------------------------------------------------------------------

def find_kml_name(archive: zipfile.ZipFile) -> str:
    candidates = [name for name in archive.namelist() if name.lower().endswith(".kml")]
    if not candidates:
        raise RuntimeError("Die heruntergeladene KMZ-Datei enthält keine KML-Datei.")
    # DWD liefert in diesen Produkten regulär genau eine KML-Datei.
    return candidates[0]


def find_text_in_element(element: ET.Element, wanted_local_name: str) -> str | None:
    for child in element.iter():
        if local_name(child.tag).casefold() == wanted_local_name.casefold() and child.text:
            return child.text.strip()
    return None


def get_element_attribute(element: ET.Element, wanted_local_name: str) -> str | None:
    for key, value in element.attrib.items():
        if local_name(key).casefold() == wanted_local_name.casefold():
            return value
    return None


def parse_kmz_run(
    payload: bytes,
    source_name: str,
    external_to_station: dict[str, str],
    allowed_codes: set[str] | None,
) -> SourceRun:
    """Liest nur die Zielstationen und ausgewählten Elementreihen aus einem KMZ."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"{source_name}: DWD-Datei ist kein gültiges KMZ-Archiv.") from exc

    issue_time: datetime | None = None
    time_steps: list[datetime] = []
    station_values: dict[str, dict[str, list[float | None]]] = {}
    field_codes: set[str] = set()
    malformed_series = 0
    placemark_count = 0

    with archive:
        kml_name = find_kml_name(archive)
        with archive.open(kml_name, "r") as stream:
            try:
                for _event, element in ET.iterparse(stream, events=("end",)):
                    tag = local_name(element.tag).casefold()

                    if tag == "issuetime" and element.text:
                        issue_time = parse_utc_datetime(element.text)

                    elif tag == "timestep" and element.text:
                        time_steps.append(parse_utc_datetime(element.text))

                    elif tag == "placemark":
                        placemark_count += 1
                        external_id = find_text_in_element(element, "name")
                        external_key = (external_id or "").strip().casefold()
                        station_id = external_to_station.get(external_key)

                        if station_id and issue_time and time_steps:
                            forecasts: dict[str, list[float | None]] = {}
                            for forecast in element.iter():
                                if local_name(forecast.tag).casefold() != "forecast":
                                    continue
                                code = get_element_attribute(forecast, "elementName")
                                if not code:
                                    continue
                                code = code.strip().casefold()
                                if allowed_codes is not None and code not in allowed_codes:
                                    continue
                                value_text = find_text_in_element(forecast, "value")
                                values = parse_value_series(value_text)
                                if len(values) != len(time_steps):
                                    malformed_series += 1
                                    continue
                                forecasts[code] = values
                                field_codes.add(code)

                            if forecasts:
                                if station_id in station_values:
                                    # Eine Station darf im KMZ nur einmal vorkommen.
                                    # Bei einer doppelten Placemarkerkennung wird abgebrochen,
                                    # damit keine Quelle unbemerkt überschrieben wird.
                                    raise RuntimeError(
                                        f"{source_name}: Station {station_id} kommt mehrfach im KMZ vor."
                                    )
                                station_values[station_id] = forecasts
                        element.clear()

            except ET.ParseError as exc:
                raise RuntimeError(f"{source_name}: KML/XML ist beschädigt: {exc}") from exc

    if issue_time is None:
        raise RuntimeError(f"{source_name}: IssueTime wurde in der KML-Datei nicht gefunden.")
    if not time_steps:
        raise RuntimeError(f"{source_name}: Keine DWD-TimeStep-Zeitreihe gefunden.")
    if len(time_steps) != len(set(time_steps)):
        raise RuntimeError(f"{source_name}: Doppelte Prognosezeitpunkte in der DWD-KML-Datei.")
    if time_steps != sorted(time_steps):
        raise RuntimeError(f"{source_name}: Prognosezeitpunkte sind nicht chronologisch sortiert.")
    if not station_values:
        raise RuntimeError(
            f"{source_name}: Keine der {len(external_to_station)} JONAS-Stationen wurde in der Datei gefunden."
        )

    return SourceRun(
        source=source_name,
        issue_time=issue_time,
        time_steps=time_steps,
        station_values=station_values,
        field_codes=field_codes,
        malformed_series=malformed_series,
    )


def merge_icon_runs(short_run: SourceRun, long_run: SourceRun) -> SourceRun:
    """Fügt ICON +78h stündlich und +168h dreistündlich verlustfrei zusammen."""
    if short_run.issue_time != long_run.issue_time:
        raise RuntimeError(
            "Die beiden ICON-DMO-Dateien gehören nicht zum selben Modelllauf: "
            f"{format_utc(short_run.issue_time)} != {format_utc(long_run.issue_time)}"
        )

    merged_times = sorted(set(short_run.time_steps) | set(long_run.time_steps))
    time_index = {timestamp: index for index, timestamp in enumerate(merged_times)}
    merged_station_values: dict[str, dict[str, list[float | None]]] = {}
    all_codes = set(short_run.field_codes) | set(long_run.field_codes)

    # Erst die lange Datei, dann die kurze Datei: Bei überlappenden Zeitpunkten
    # hat der höher aufgelöste kurze Lauf Vorrang, sofern er einen Wert enthält.
    for run in (long_run, short_run):
        for station_id, fields in run.station_values.items():
            target_fields = merged_station_values.setdefault(station_id, {})
            for code, values in fields.items():
                target = target_fields.setdefault(code, [None] * len(merged_times))
                for source_index, value in enumerate(values):
                    target_index = time_index[run.time_steps[source_index]]
                    if value is not None or target[target_index] is None:
                        target[target_index] = value

    if short_run.time_steps and long_run.time_steps:
        gap = (long_run.time_steps[0] - short_run.time_steps[-1]).total_seconds() / 3600.0
        if gap > 3.01:
            log(
                "WARNUNG: Zwischen den ICON-DMO-Dateien liegt eine Zeitlücke von "
                f"{gap:.1f} Stunden (kurz endet {format_utc(short_run.time_steps[-1])}, "
                f"lang beginnt {format_utc(long_run.time_steps[0])})."
            )

    return SourceRun(
        source="icon_dmo",
        issue_time=short_run.issue_time,
        time_steps=merged_times,
        station_values=merged_station_values,
        field_codes=all_codes,
        malformed_series=short_run.malformed_series + long_run.malformed_series,
    )


# ---------------------------------------------------------------------------
# Normalisierung und kombinierter JONAS-Datensatz
# ---------------------------------------------------------------------------

def convert_value(value: float | None, conversion: str) -> float | None:
    if value is None:
        return None
    if conversion == "kelvin_to_celsius":
        return value - 273.15
    if conversion == "pascal_to_hpa":
        return value / 100.0
    if conversion == "joule_cm2_to_kj_m2":
        return value * 10.0
    return value


def relative_humidity_pct(temperature_c: float | None, dew_point_c: float | None) -> float | None:
    if temperature_c is None or dew_point_c is None:
        return None
    # Magnus-Formel über Wasser; Begrenzung auf den physikalisch sinnvollen Bereich.
    a, b = 17.625, 243.04
    try:
        value = 100.0 * math.exp(
            (a * dew_point_c) / (b + dew_point_c)
            - (a * temperature_c) / (b + temperature_c)
        )
    except (OverflowError, ZeroDivisionError):
        return None
    return max(0.0, min(100.0, value))


def dew_point_depression_c(temperature_c: float | None, dew_point_c: float | None) -> float | None:
    if temperature_c is None or dew_point_c is None:
        return None
    return temperature_c - dew_point_c


def wind_components_ms(speed_ms: float | None, direction_deg: float | None) -> tuple[float | None, float | None]:
    if speed_ms is None or direction_deg is None:
        return None, None
    # Meteorologische Windrichtung: Richtung, AUS der der Wind kommt.
    angle = math.radians(direction_deg % 360.0)
    u = -speed_ms * math.sin(angle)
    v = -speed_ms * math.cos(angle)
    return u, v


def normalize_fields(
    raw_values: dict[str, float | None],
    mapping: dict[str, tuple[str, str]],
) -> dict[str, float | None]:
    normalized: dict[str, float | None] = {}
    for code, (field, conversion) in mapping.items():
        if code in raw_values:
            normalized[field] = convert_value(raw_values[code], conversion)
    return normalized


def value_at(
    source: SourceRun,
    station_id: str,
    code: str,
    time_index: int | None,
) -> float | None:
    if time_index is None:
        return None
    station = source.station_values.get(station_id)
    if not station:
        return None
    values = station.get(code)
    if values is None or time_index >= len(values):
        return None
    return values[time_index]


def build_output_fieldnames(icon_codes: set[str], mosmix_codes: set[str]) -> list[str]:
    fields = [
        "station_id", "mosmix_code", "name", "bundesland", "latitude", "longitude",
        "stationshoehe", "valid_time_utc", "icon_issue_time_utc", "mosmix_issue_time_utc",
        "icon_lead_hours", "mosmix_lead_hours", "is_beyond_icon_horizon",
    ]
    fields.extend(f"icon_raw_{code}" for code in sorted(icon_codes))
    fields.extend(f"mosmix_raw_{code}" for code in sorted(mosmix_codes))

    for prefix in ("icon", "mosmix", "preferred"):
        fields.extend(f"{prefix}_{field}" for field in FEATURE_FIELDS)

    fields.extend(f"preferred_{field}_source" for field in FEATURE_FIELDS)
    fields.extend([
        "icon_relative_humidity_2m_pct", "mosmix_relative_humidity_2m_pct",
        "preferred_relative_humidity_2m_pct",
        "icon_dew_point_depression_2m_c", "mosmix_dew_point_depression_2m_c",
        "preferred_dew_point_depression_2m_c",
        "icon_wind_u_10m_ms", "icon_wind_v_10m_ms",
        "mosmix_wind_u_10m_ms", "mosmix_wind_v_10m_ms",
        "preferred_wind_u_10m_ms", "preferred_wind_v_10m_ms",
    ])
    return fields


def create_combined_archive(
    output_path: Path,
    stations: dict[str, Station],
    icon_run: SourceRun,
    mosmix_run: SourceRun,
) -> tuple[int, dict[str, int], list[str], list[str]]:
    icon_codes = set(icon_run.field_codes)
    mosmix_codes = set(mosmix_run.field_codes)
    fieldnames = build_output_fieldnames(icon_codes, mosmix_codes)

    icon_time_index = {timestamp: index for index, timestamp in enumerate(icon_run.time_steps)}
    mosmix_time_index = {timestamp: index for index, timestamp in enumerate(mosmix_run.time_steps)}

    icon_covered = set(icon_run.station_values)
    mosmix_covered = set(mosmix_run.station_values)
    station_ids = sorted(icon_covered | mosmix_covered)
    if not station_ids:
        raise RuntimeError("ICON-DMO und MOSMIX-L enthalten keine JONAS-Stationen.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=output_path.name + ".", suffix=".tmp", dir=str(output_path.parent)
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    row_count = 0

    try:
        with temporary_path.open("wb") as raw_handle:
            with gzip.GzipFile(fileobj=raw_handle, mode="wb", compresslevel=6, mtime=0) as compressed:
                text_handle = io.TextIOWrapper(compressed, encoding="utf-8", newline="")
                writer = csv.DictWriter(
                    text_handle,
                    fieldnames=fieldnames,
                    extrasaction="raise",
                    lineterminator="\n",
                )
                writer.writeheader()

                for station_id in station_ids:
                    station = stations[station_id]
                    icon_times = icon_run.time_steps if station_id in icon_covered else []
                    mosmix_times = mosmix_run.time_steps if station_id in mosmix_covered else []
                    valid_times = sorted(set(icon_times) | set(mosmix_times))

                    icon_fields = icon_run.station_values.get(station_id, {})
                    mosmix_fields = mosmix_run.station_values.get(station_id, {})

                    for valid_time in valid_times:
                        icon_index = icon_time_index.get(valid_time) if icon_fields else None
                        mosmix_index = mosmix_time_index.get(valid_time) if mosmix_fields else None

                        icon_raw = {
                            code: value_at(icon_run, station_id, code, icon_index)
                            for code in icon_codes
                        }
                        mosmix_raw = {
                            code: value_at(mosmix_run, station_id, code, mosmix_index)
                            for code in mosmix_codes
                        }
                        icon_normalized = normalize_fields(icon_raw, ICON_MAP)
                        mosmix_normalized = normalize_fields(mosmix_raw, MOSMIX_MAP)

                        preferred: dict[str, float | None] = {}
                        preferred_sources: dict[str, str] = {}
                        for field in FEATURE_FIELDS:
                            icon_value = icon_normalized.get(field)
                            mosmix_value = mosmix_normalized.get(field)
                            if icon_value is not None:
                                preferred[field] = icon_value
                                preferred_sources[field] = "ICON_DMO"
                            elif mosmix_value is not None:
                                preferred[field] = mosmix_value
                                preferred_sources[field] = "MOSMIX_L"
                            else:
                                preferred[field] = None
                                preferred_sources[field] = ""

                        icon_rh = relative_humidity_pct(
                            icon_normalized.get("temperature_2m_c"),
                            icon_normalized.get("dew_point_2m_c"),
                        )
                        mosmix_rh = relative_humidity_pct(
                            mosmix_normalized.get("temperature_2m_c"),
                            mosmix_normalized.get("dew_point_2m_c"),
                        )
                        preferred_rh = relative_humidity_pct(
                            preferred.get("temperature_2m_c"),
                            preferred.get("dew_point_2m_c"),
                        )
                        icon_dew_point_depression = dew_point_depression_c(
                            icon_normalized.get("temperature_2m_c"),
                            icon_normalized.get("dew_point_2m_c"),
                        )
                        mosmix_dew_point_depression = dew_point_depression_c(
                            mosmix_normalized.get("temperature_2m_c"),
                            mosmix_normalized.get("dew_point_2m_c"),
                        )
                        preferred_dew_point_depression = dew_point_depression_c(
                            preferred.get("temperature_2m_c"),
                            preferred.get("dew_point_2m_c"),
                        )

                        icon_wind_u, icon_wind_v = wind_components_ms(
                            icon_normalized.get("wind_speed_10m_ms"),
                            icon_normalized.get("wind_direction_10m_deg"),
                        )
                        mosmix_wind_u, mosmix_wind_v = wind_components_ms(
                            mosmix_normalized.get("wind_speed_10m_ms"),
                            mosmix_normalized.get("wind_direction_10m_deg"),
                        )
                        preferred_wind_u, preferred_wind_v = wind_components_ms(
                            preferred.get("wind_speed_10m_ms"),
                            preferred.get("wind_direction_10m_deg"),
                        )

                        row: dict[str, Any] = {
                            **station.as_dict(),
                            "valid_time_utc": format_utc(valid_time),
                            "icon_issue_time_utc": format_utc(icon_run.issue_time),
                            "mosmix_issue_time_utc": format_utc(mosmix_run.issue_time),
                            "icon_lead_hours": (
                                round((valid_time - icon_run.issue_time).total_seconds() / 3600.0, 3)
                                if icon_index is not None else ""
                            ),
                            "mosmix_lead_hours": (
                                round((valid_time - mosmix_run.issue_time).total_seconds() / 3600.0, 3)
                                if mosmix_index is not None else ""
                            ),
                            "is_beyond_icon_horizon": valid_time > icon_run.time_steps[-1],
                            "icon_relative_humidity_2m_pct": icon_rh,
                            "mosmix_relative_humidity_2m_pct": mosmix_rh,
                            "preferred_relative_humidity_2m_pct": preferred_rh,
                            "icon_dew_point_depression_2m_c": icon_dew_point_depression,
                            "mosmix_dew_point_depression_2m_c": mosmix_dew_point_depression,
                            "preferred_dew_point_depression_2m_c": preferred_dew_point_depression,
                            "icon_wind_u_10m_ms": icon_wind_u,
                            "icon_wind_v_10m_ms": icon_wind_v,
                            "mosmix_wind_u_10m_ms": mosmix_wind_u,
                            "mosmix_wind_v_10m_ms": mosmix_wind_v,
                            "preferred_wind_u_10m_ms": preferred_wind_u,
                            "preferred_wind_v_10m_ms": preferred_wind_v,
                        }

                        for code, value in icon_raw.items():
                            row[f"icon_raw_{code}"] = value
                        for code, value in mosmix_raw.items():
                            row[f"mosmix_raw_{code}"] = value
                        for field, value in icon_normalized.items():
                            row[f"icon_{field}"] = value
                        for field, value in mosmix_normalized.items():
                            row[f"mosmix_{field}"] = value
                        for field, value in preferred.items():
                            row[f"preferred_{field}"] = value
                            row[f"preferred_{field}_source"] = preferred_sources[field]

                        writer.writerow(row)
                        row_count += 1

                text_handle.flush()
                text_handle.detach()

        if row_count == 0:
            raise RuntimeError("Der kombinierte ICON/MOSMIX-Datensatz enthält keine Zeilen.")
        os.replace(temporary_path, output_path)

    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    coverage = {
        "icon_stations": len(icon_covered),
        "mosmix_stations": len(mosmix_covered),
        "both_sources": len(icon_covered & mosmix_covered),
        "icon_only": len(icon_covered - mosmix_covered),
        "mosmix_only": len(mosmix_covered - icon_covered),
        "neither_source": len(set(stations) - (icon_covered | mosmix_covered)),
        "total_configured_stations": len(stations),
    }
    return row_count, coverage, sorted(icon_codes), sorted(mosmix_codes)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "runs": []}
    try:
        with path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Manifest ist nicht lesbar: {path}: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("runs"), list):
        raise RuntimeError(f"Manifest besitzt ein ungültiges Format: {path}")
    manifest.setdefault("schema_version", 1)
    return manifest


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def run_import(repo_root: Path) -> int:
    station_file = repo_root / "data" / "reference" / "germany" / "stations.csv"
    output_dir = repo_root / "analysis" / "jonas" / "output" / "model_context_archive"
    manifest_path = output_dir / "manifest.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    stations = load_stations(station_file)
    log(f"JONAS-Stationen geladen: {len(stations)}")

    # DMO uses the DWD forecast-point identifier (WMO/DWD catalogue ID),
    # which is stored in stations.csv as mosmix_code. station_id is the
    # separate domestic climate-observation ID and must NOT be used here.
    # Example: Baden-Baden-Geroldsau has station_id=00257 but forecast ID=Q411.
    mosmix_lookup = {
        station.mosmix_code.casefold(): station_id
        for station_id, station in stations.items()
    }
    dmo_lookup = dict(mosmix_lookup)

    session = create_session()
    now_utc = datetime.now(timezone.utc)

    log("Lese DWD-Verzeichnis für ICON-DMO-Laufpaar ...")
    index_html = download_text(session, DWD_ICON_INDEX_URL, "DWD ICON-DMO-Verzeichnis")
    names = list_dmo_file_names(index_html)
    short_name, long_name, dmo_stamp_time = select_latest_dmo_pair(names, now_utc)
    log(f"ICON-DMO-Lauf ausgewählt: {format_utc(dmo_stamp_time)}")

    short_url = urljoin(DWD_ICON_INDEX_URL, short_name)
    long_url = urljoin(DWD_ICON_INDEX_URL, long_name)
    short_payload, _short_headers = download_bytes(session, short_url, f"ICON-DMO stündlich {short_name}")
    short_run = parse_kmz_run(short_payload, "ICON-DMO 078h", dmo_lookup, ICON_CODES)
    del short_payload
    long_payload, _long_headers = download_bytes(session, long_url, f"ICON-DMO dreistündlich {long_name}")
    long_run = parse_kmz_run(long_payload, "ICON-DMO 168h", dmo_lookup, ICON_CODES)
    del long_payload
    icon_run = merge_icon_runs(short_run, long_run)

    log(
        f"ICON-DMO verarbeitet: {len(icon_run.station_values)}/{len(stations)} Stationen, "
        f"{len(icon_run.time_steps)} Zeitpunkte, {len(icon_run.field_codes)} Parameter."
    )
    if icon_run.malformed_series:
        log(f"WARNUNG: {icon_run.malformed_series} ICON-Parameterreihen mit falscher Länge übersprungen.")

    mosmix_payload, mosmix_headers = download_bytes(
        session, DWD_MOSMIX_L_URL, "DWD MOSMIX-L"
    )
    mosmix_run = parse_kmz_run(
        mosmix_payload, "MOSMIX-L", mosmix_lookup, None
    )
    del mosmix_payload

    log(
        f"MOSMIX-L verarbeitet: {len(mosmix_run.station_values)}/{len(stations)} Stationen, "
        f"{len(mosmix_run.time_steps)} Zeitpunkte, {len(mosmix_run.field_codes)} Parameter."
    )
    if mosmix_run.malformed_series:
        log(f"WARNUNG: {mosmix_run.malformed_series} MOSMIX-Parameterreihen mit falscher Länge übersprungen.")

    dmo_age_hours = (now_utc - icon_run.issue_time).total_seconds() / 3600.0
    mosmix_age_hours = (now_utc - mosmix_run.issue_time).total_seconds() / 3600.0
    if dmo_age_hours < -1 or dmo_age_hours > 18:
        log(f"WARNUNG: Der ausgewählte ICON-DMO-Lauf ist {dmo_age_hours:.1f} Stunden alt.")
    if mosmix_age_hours < -1 or mosmix_age_hours > 12:
        log(f"WARNUNG: Der ausgewählte MOSMIX-L-Lauf ist {mosmix_age_hours:.1f} Stunden alt.")

    if abs((mosmix_run.issue_time - icon_run.issue_time).total_seconds()) > 6 * 3600:
        log(
            "WARNUNG: ICON- und MOSMIX-Laufzeit liegen ungewöhnlich weit auseinander: "
            f"ICON {format_utc(icon_run.issue_time)}, MOSMIX {format_utc(mosmix_run.issue_time)}."
        )

    if not mosmix_run.time_steps or not icon_run.time_steps:
        raise RuntimeError("Mindestens eine DWD-Prognosequelle enthält keine Zeitpunkte.")
    if mosmix_run.time_steps[-1] <= icon_run.time_steps[-1]:
        log(
            "WARNUNG: MOSMIX-L reicht in diesem Lauf zeitlich nicht über ICON hinaus "
            f"(ICON bis {format_utc(icon_run.time_steps[-1])}, "
            f"MOSMIX bis {format_utc(mosmix_run.time_steps[-1])})."
        )

    run_key = f"{format_utc(icon_run.issue_time)}|{format_utc(mosmix_run.issue_time)}"
    output_name = (
        "jonas_model_context_"
        f"icon_{icon_run.issue_time:%Y%m%dT%H%MZ}_"
        f"mosmix_{mosmix_run.issue_time:%Y%m%dT%H%MZ}.csv.gz"
    )
    output_path = output_dir / output_name

    manifest = read_manifest(manifest_path)
    previous_record = next(
        (
            entry for entry in reversed(manifest["runs"])
            if isinstance(entry, dict) and entry.get("run_key") == run_key
        ),
        None,
    )
    mapping_version = 2
    if (
        output_path.is_file()
        and isinstance(previous_record, dict)
        and previous_record.get("icon_station_mapping_version") == mapping_version
    ):
        log(f"Dieser ICON/MOSMIX-Lauf ist mit aktueller Stationszuordnung bereits archiviert: {output_path.relative_to(repo_root)}")
        return 0

    if output_path.is_file() or previous_record is not None:
        log("Vorhandenes Archiv stammt von einer älteren Stationszuordnung und wird neu aufgebaut.")

    log("Verbinde ICON und MOSMIX stationen- und zeitpunktgenau ...")
    row_count, coverage, icon_codes, mosmix_codes = create_combined_archive(
        output_path=output_path,
        stations=stations,
        icon_run=icon_run,
        mosmix_run=mosmix_run,
    )

    record = {
        "run_key": run_key,
        "created_at_utc": format_utc(datetime.now(timezone.utc)),
        "icon_issue_time_utc": format_utc(icon_run.issue_time),
        "mosmix_issue_time_utc": format_utc(mosmix_run.issue_time),
        "icon_files": [short_name, long_name],
        "mosmix_file": DWD_MOSMIX_L_URL,
        "mosmix_last_modified": mosmix_headers.get("Last-Modified", ""),
        "archive": output_path.relative_to(repo_root).as_posix(),
        "archive_size_bytes": output_path.stat().st_size,
        "archive_sha256": sha256_file(output_path),
        "rows": row_count,
        "coverage": coverage,
        "icon_station_mapping_version": mapping_version,
        "icon_station_mapping": "MOSMIX forecast-point ID from stations.csv (mosmix_code)",
        "icon_time_steps": len(icon_run.time_steps),
        "mosmix_time_steps": len(mosmix_run.time_steps),
        "icon_parameters": icon_codes,
        "mosmix_parameters": mosmix_codes,
        "mosmix_parameters_without_normalized_mapping": sorted(set(mosmix_codes) - set(MOSMIX_MAP)),
        "mosmix_capture_mode": "all elementName fields found in the KMZ for configured JONAS stations",
        "normalized_parameter_mapping": {
            "icon": {
                code: {"field": field, "conversion": conversion}
                for code, (field, conversion) in sorted(ICON_MAP.items())
            },
            "mosmix": {
                code: {"field": field, "conversion": conversion}
                for code, (field, conversion) in sorted(MOSMIX_MAP.items())
            },
        },
        "preferred_source_rule": (
            "ICON_DMO value when present for station and valid_time; otherwise MOSMIX_L. "
            "MOSMIX_L therefore supplies missing ICON values and the forecast extension beyond ICON."
        ),
    }
    manifest["schema_version"] = 1
    manifest["station_file"] = "data/reference/germany/stations.csv"
    manifest["output_directory"] = "analysis/jonas/output/model_context_archive"
    # Für denselben Modelllauf alte Manifest-Einträge ersetzen, nicht duplizieren.
    manifest["runs"] = [
        entry for entry in manifest["runs"]
        if not (isinstance(entry, dict) and entry.get("run_key") == run_key)
    ]
    manifest["runs"].append(record)
    manifest["updated_at_utc"] = format_utc(datetime.now(timezone.utc))
    write_json_atomic(manifest_path, manifest)

    log("")
    log("=" * 72)
    log("JONAS DWD-MODELLKONTEXT ERFOLGREICH ARCHIVIERT")
    log("=" * 72)
    log(f"ICON-DMO-Lauf:       {format_utc(icon_run.issue_time)}")
    log(f"MOSMIX-L-Lauf:       {format_utc(mosmix_run.issue_time)}")
    log(f"Datensätze:          {row_count:,}")
    log(f"ICON-Stationen:      {coverage['icon_stations']}/{len(stations)}")
    log(f"MOSMIX-Stationen:    {coverage['mosmix_stations']}/{len(stations)}")
    log(f"Beide Quellen:       {coverage['both_sources']}")
    log(f"Ohne Quelle:         {coverage['neither_source']}")
    log(f"Parameter ICON:      {len(icon_codes)}")
    log(f"Parameter MOSMIX:    {len(mosmix_codes)}")
    log(f"Archiv:              {output_path.relative_to(repo_root)}")
    log(f"Archivgröße:         {output_path.stat().st_size / 1024 / 1024:.2f} MB")
    log(f"Manifest:            {manifest_path.relative_to(repo_root)}")

    if coverage["icon_stations"] < len(stations) * 0.75:
        log("WARNUNG: ICON-DMO-Abdeckung liegt unter 75 % der JONAS-Stationen.")
    if coverage["mosmix_stations"] < len(stations) * 0.75:
        log("WARNUNG: MOSMIX-L-Abdeckung liegt unter 75 % der JONAS-Stationen.")
    return 0


# ---------------------------------------------------------------------------
# Netzwerkfreier Selbsttest mit synthetischen DWD-KMZ-Dateien
# ---------------------------------------------------------------------------

def make_test_kmz(
    issue_time: datetime,
    time_steps: list[datetime],
    station_id: str,
    forecasts: dict[str, list[float | None]],
) -> bytes:
    dwd_ns = "https://opendata.dwd.de/weather/lib/pointforecast_dwd_extension_V1_0.xsd"
    kml_ns = "http://www.opengis.net/kml/2.2"
    root = ET.Element(f"{{{kml_ns}}}kml")
    document = ET.SubElement(root, f"{{{kml_ns}}}Document")
    product = ET.SubElement(document, f"{{{dwd_ns}}}ProductDefinition")
    ET.SubElement(product, f"{{{dwd_ns}}}IssueTime").text = format_utc(issue_time)
    time_container = ET.SubElement(product, f"{{{dwd_ns}}}ForecastTimeSteps")
    for timestamp in time_steps:
        ET.SubElement(time_container, f"{{{dwd_ns}}}TimeStep").text = format_utc(timestamp)
    placemark = ET.SubElement(document, f"{{{kml_ns}}}Placemark")
    ET.SubElement(placemark, f"{{{kml_ns}}}name").text = station_id
    for code, values in forecasts.items():
        node = ET.SubElement(placemark, f"{{{dwd_ns}}}Forecast")
        node.set(f"{{{dwd_ns}}}elementName", code)
        value_node = ET.SubElement(node, f"{{{dwd_ns}}}value")
        value_node.text = " ".join("-" if value is None else str(value) for value in values)
    xml_payload = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("test.kml", xml_payload)
    return buffer.getvalue()


def run_self_test() -> int:
    issue = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    t0 = issue + timedelta(hours=4)
    t1 = issue + timedelta(hours=5)
    t2 = issue + timedelta(hours=8)
    # +240 h nach MOSMIX-IssueTime (+3 h nach ICON-IssueTime).
    t3 = issue + timedelta(hours=243)
    station_id = "00257"
    mosmix_code = "Q411"
    dmo_lookup = {mosmix_code.casefold(): station_id}

    short_kmz = make_test_kmz(
        issue,
        [t0, t1],
        mosmix_code,
        {
            "ttt": [273.15, 274.15],
            "dd": [180, 190],
            "ff": [2.0, 3.0],
            "rad1h": [0.0, 0.2],
            "pppp": [101325, 101300],
        },
    )
    long_kmz = make_test_kmz(
        issue,
        [t1, t2],
        mosmix_code,
        {"ttt": [274.25, 275.15], "td": [270.15, 271.15], "rr3": [0.5, 1.0], "rads3": [0.1, 0.3]},
    )
    mosmix_kmz = make_test_kmz(
        issue + timedelta(hours=3),
        [t0, t1, t2, t3],
        "Q411",
        {
            "TTT": [272.15, 273.15, 274.15, 275.15],
            "Td": [269.15, 270.15, 271.15, 272.15],
            "PPPP": [101325, 101300, 101250, 101200],
            "Rad1h": [0.0, 1.0, 2.0, 3.0],
            # Unmapped source elements must still be retained in the raw archive.
            "FutureElement": [1.0, 2.0, 3.0, 4.0],
        },
    )

    short_run = parse_kmz_run(short_kmz, "SELFTEST ICON short", dmo_lookup, ICON_CODES)
    long_run = parse_kmz_run(long_kmz, "SELFTEST ICON long", dmo_lookup, ICON_CODES)
    mosmix_run = parse_kmz_run(mosmix_kmz, "SELFTEST MOSMIX", {"q411": station_id}, None)
    icon_run = merge_icon_runs(short_run, long_run)

    assert len(icon_run.time_steps) == 3
    assert icon_run.time_steps[0] == t0
    assert icon_run.time_steps[-1] == t2
    assert icon_run.station_values[station_id]["ttt"][1] == 274.15  # short run wins overlap
    assert icon_run.station_values[station_id]["rr3"][2] == 1.0

    icon_norm = normalize_fields(
        {code: values[1] for code, values in icon_run.station_values[station_id].items()},
        ICON_MAP,
    )
    mosmix_norm = normalize_fields(
        {code: values[1] for code, values in mosmix_run.station_values[station_id].items()},
        MOSMIX_MAP,
    )
    assert round(icon_norm["temperature_2m_c"], 2) == 1.0
    assert round(icon_norm["pressure_msl_hpa"], 2) == 1013.0
    assert round(mosmix_norm["temperature_2m_c"], 2) == 0.0
    assert round(mosmix_norm["pressure_msl_hpa"], 2) == 1013.0
    assert round(mosmix_norm["global_radiation_last_1h_kj_m2"], 2) == 1.0
    assert "futureelement" in mosmix_run.station_values[station_id]

    rh = relative_humidity_pct(10.0, 5.0)
    u, v = wind_components_ms(10.0, 0.0)
    assert rh is not None and 0.0 < rh < 100.0
    assert abs(u) < 1e-9 and round(v or 0.0, 6) == -10.0

    # DMO-Dateistempel: Monatswechsel und Paarung beider Auflösungen.
    names = [
        "ptp_gdmog_078_1_281200.kmz",
        "ptp_gdmog_168_3_281200.kmz",
        "ptp_gdmog_078_1_271200.kmz",
    ]
    short_name, long_name, run_time = select_latest_dmo_pair(
        names, datetime(2026, 12, 28, 18, 0, tzinfo=timezone.utc)
    )
    assert short_name.endswith("281200.kmz") and long_name.endswith("281200.kmz")
    assert run_time == datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)

    # End-to-end CSV-Schreibtest einschließlich MOSMIX-Verlängerung bis +240 h.
    test_station = Station(station_id, mosmix_code, "Teststation", "Saarland", 49.0, 6.0, 300.0)
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "combined.csv.gz"
        count, coverage, icon_codes, mosmix_codes = create_combined_archive(
            path, {station_id: test_station}, icon_run, mosmix_run
        )
        assert path.is_file() and count == 4
        assert coverage["both_sources"] == 1
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 4
        assert rows[0]["preferred_temperature_2m_c_source"] == "ICON_DMO"
        assert rows[-2]["preferred_temperature_2m_c_source"] == "ICON_DMO"
        assert rows[-1]["preferred_temperature_2m_c_source"] == "MOSMIX_L"
        assert float(rows[-1]["mosmix_lead_hours"]) == 240.0
        assert rows[-1]["is_beyond_icon_horizon"] == "True"
        assert rows[-1]["mosmix_raw_futureelement"] == "4.0"
        assert round(float(rows[-1]["preferred_dew_point_depression_2m_c"]), 2) == 3.0

    log("SELF-TEST ERFOLGREICH: KML/KMZ, Laufpaar, Zeitachsen, Einheiten, MOSMIX-Erweiterung bis +240 h und CSV-Archiv.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Eigenständiger JONAS-Import für DWD ICON-DMO und MOSMIX-L.")
    parser.add_argument("--repo-root", help="Optionaler Pfad zum weather_forecasts-Repository.")
    parser.add_argument("--self-test", action="store_true", help="Führt Netzwerk-freie Parser- und Archivtests aus.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()
    repo_root = find_repo_root(args.repo_root)
    return run_import(repo_root)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Abbruch durch Benutzer.")
        raise SystemExit(130)
    except Exception as error:
        log(f"FEHLER: {error}")
        raise SystemExit(1)
