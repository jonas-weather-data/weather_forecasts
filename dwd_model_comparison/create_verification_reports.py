import csv
import gzip
import math
import os
import re
from contextlib import contextmanager
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.backends.backend_pdf import PdfPages


# ============================================================
# KONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
COMPARISON_DIR = SCRIPT_DIR / "output"
REPORT_DIR = COMPARISON_DIR / "reports"
COMPARISON_PREFIX = "dwd_modellvergleich_"
ROLLING_DAYS = 30

# Alle Modelle aus compare_dwd_model_forecasts.py in stabiler Reihenfolge.
MODEL_ORDER = [
    "aifs",
    "aladin",
    "dmi-harmonie",
    "gem",
    "gfs",
    "icon",
    "icon-d2",
    "icon-eu",
    "ifs",
    "mosmix",
    "ukmo",
]

MODEL_LABELS = {
    "aifs": "AIFS",
    "aladin": "ALADIN",
    "dmi-harmonie": "DMI-HARMONIE",
    "gem": "GEM",
    "gfs": "GFS",
    "icon": "ICON",
    "icon-d2": "ICON-D2",
    "icon-eu": "ICON-EU",
    "ifs": "IFS",
    "mosmix": "MOSMIX",
    "ukmo": "UKMO",
}

PARAMETERS = {
    "TTT": {
        "filename": "temperaturmittel",
        "title": "Tagesmitteltemperatur",
        "unit": "°C",
    },
    "TX": {
        "filename": "hoechsttemperatur",
        "title": "Tageshöchsttemperatur",
        "unit": "°C",
    },
    "TN": {
        "filename": "tiefsttemperatur",
        "title": "Tagestiefsttemperatur",
        "unit": "°C",
    },
    "TGK": {
        "filename": "temperaturspanne",
        "title": "Tägliche Temperaturspanne",
        "unit": "K",
    },
    "SunD1": {
        "filename": "sonnenschein",
        "title": "Sonnenscheindauer",
        "unit": "h",
    },
    "RR1c": {
        "filename": "niederschlag",
        "title": "Niederschlag",
        "unit": "mm",
    },
    "FX1": {
        "filename": "windboeen",
        "title": "Maximale Windgeschwindigkeit / Böe",
        "unit": "m/s",
    },
}

STATE_ORDER = [
    "Baden-Württemberg",
    "Bayern",
    "Berlin",
    "Brandenburg",
    "Bremen",
    "Hamburg",
    "Hessen",
    "Mecklenburg-Vorpommern",
    "Niedersachsen",
    "Nordrhein-Westfalen",
    "Rheinland-Pfalz",
    "Saarland",
    "Sachsen",
    "Sachsen-Anhalt",
    "Schleswig-Holstein",
    "Thüringen",
]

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

REQUIRED_COLUMNS = {
    "datum",
    "modell",
    "modelllauf_datum",
    "modelllauf_zeitpunkt",
    "modelllauf_timestamp",
    "vorlauf_kalendertage",
    "record_type",
    "region",
    "station_id",
    "bundesland",
    "parameter",
    "messwert_dwd",
    "prognose_modell",
    "abweichung_modell_minus_dwd",
}

# A3 quer: ausreichend Platz für elf Modelle und bis zu 21 Vorlauftage.
FIGURE_SIZE = (16.54, 11.69)


# ============================================================
# DATUM / ZEIT – OHNE TZDATA-ABHÄNGIGKEIT
# ============================================================

def last_sunday(year, month):
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    last_day = next_month - timedelta(days=1)
    return last_day - timedelta(days=(last_day.weekday() + 1) % 7)


def berlin_date(now_utc=None):
    """Deutsches Kalenderdatum ohne externe Zeitzonendatenbank."""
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
    text = str(value or "").strip()
    if not text:
        return None
    match = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
    if match:
        try:
            return date.fromisoformat(match.group(1))
        except ValueError:
            return None
    for fmt in ("%Y%m%d", "%d.%m.%Y"):
        try:
            return datetime.strptime(text, fmt).date()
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
# HILFSFUNKTIONEN
# ============================================================

def log(message):
    print(message, flush=True)


def parse_number(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null", "na", "n/a"}:
        return None
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    try:
        number = float(text)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number <= -999:
        return None
    return number


def normalize_state(value):
    text = str(value or "").strip()
    if not text:
        return ""
    if text.upper() in STATE_CODES:
        return STATE_CODES[text.upper()]
    return STATE_ALIASES.get(text.casefold(), text)


def normalize_record_type(value):
    text = str(value or "").strip().casefold()
    if text in {"station", "stations", "stationen"}:
        return "station"
    if text in {"bundesland", "state", "region", "states"}:
        return "bundesland"
    if text in {"deutschland", "germany", "national", "country"}:
        return "deutschland"
    return ""


def normalize_model(value):
    return str(value or "").strip().casefold()


def normalize_parameter(value):
    text = str(value or "").strip()
    for key in PARAMETERS:
        if key.casefold() == text.casefold():
            return key
    return ""


@contextmanager
def open_gzip_csv(path):
    """Öffnet ein komprimiertes CSV-Archiv zum zeilenweisen Lesen."""
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        sample = handle.readline()
        if not sample:
            yield [], iter(())
            return

        delimiter = max((",", ";", "\t", "|"), key=sample.count)
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=delimiter)
        fieldnames = [str(name).strip() for name in (reader.fieldnames or [])]

        def normalized_rows():
            for raw in reader:
                row = {}
                for key, value in raw.items():
                    if key is not None:
                        row[str(key).strip()] = (
                            value.strip() if isinstance(value, str) else value
                        )
                yield row

        yield fieldnames, normalized_rows()


def comparison_archive_path(month):
    return COMPARISON_DIR / f"{COMPARISON_PREFIX}{month}.csv.gz"


# ============================================================
# METRIKEN SAMMELN
# ============================================================

class MetricAccumulator:
    def __init__(self):
        self.sum_abs = 0.0
        self.sum_sq = 0.0
        self.sum_error = 0.0
        self.count = 0
        self.dates = set()
        self.runs = set()
        self.stations = set()
        self.dwd_station_sum = 0.0
        self.model_station_sum = 0.0
        self.dwd_station_count_rows = 0
        self.model_station_count_rows = 0

    def add(self, error, row_date, run_key, station_id="",
            dwd_station_count=None, model_station_count=None):
        self.sum_abs += abs(error)
        self.sum_sq += error * error
        self.sum_error += error
        self.count += 1
        self.dates.add(row_date)
        self.runs.add(run_key)
        if station_id:
            self.stations.add(station_id)
        if dwd_station_count is not None:
            self.dwd_station_sum += dwd_station_count
            self.dwd_station_count_rows += 1
        if model_station_count is not None:
            self.model_station_sum += model_station_count
            self.model_station_count_rows += 1

    @property
    def mae(self):
        return self.sum_abs / self.count if self.count else None

    @property
    def rmse(self):
        return math.sqrt(self.sum_sq / self.count) if self.count else None

    @property
    def bias(self):
        return self.sum_error / self.count if self.count else None


# Key: (data level, scope, parameter, model, lead_days)

def new_accumulator_store():
    return defaultdict(MetricAccumulator)


def read_comparison_rows(target_date, window_start):
    required_months = months_between(window_start, target_date)
    available_target_archive = False
    rows_read = 0
    daily_acc = new_accumulator_store()
    rolling_acc = new_accumulator_store()
    daily_dates = set()
    rolling_dates = set()

    for month in required_months:
        path = comparison_archive_path(month)
        if not path.is_file():
            log(f"WARNUNG: Vergleichsarchiv fehlt: {path}")
            continue

        try:
            with open_gzip_csv(path) as (fieldnames, rows):
                missing = REQUIRED_COLUMNS - set(fieldnames)
                if missing:
                    log(f"WARNUNG: {path.name} übersprungen; Spalten fehlen: {sorted(missing)}")
                    continue

                if month == target_date.strftime("%Y-%m"):
                    available_target_archive = True

                for row in rows:
                    row_date = parse_date(row.get("datum"))
                    if row_date is None or row_date < window_start or row_date > target_date:
                        continue

                    model = normalize_model(row.get("modell"))
                    parameter = normalize_parameter(row.get("parameter"))
                    record_type = normalize_record_type(row.get("record_type"))
                    lead_value = parse_number(row.get("vorlauf_kalendertage"))
                    error = parse_number(row.get("abweichung_modell_minus_dwd"))

                    if error is None:
                        measured = parse_number(row.get("messwert_dwd"))
                        forecast = parse_number(row.get("prognose_modell"))
                        if measured is None or forecast is None:
                            continue
                        error = forecast - measured

                    if not model or not parameter or lead_value is None or record_type not in {
                        "station", "bundesland", "deutschland"
                    }:
                        continue

                    lead_days = int(round(lead_value))
                    if lead_days < 0:
                        continue

                    run_date = str(row.get("modelllauf_datum") or "").strip()
                    run_time = str(row.get("modelllauf_zeitpunkt") or "").strip()
                    run_timestamp = str(row.get("modelllauf_timestamp") or "").strip()
                    run_key = run_timestamp or f"{run_date}|{run_time}" or f"{row_date.isoformat()}|unbekannt"

                    station_id = str(row.get("station_id") or "").strip()
                    state = normalize_state(row.get("bundesland") or row.get("region"))
                    region = normalize_state(row.get("region") or row.get("bundesland"))

                    if record_type == "station":
                        # Stationswerte bilden die räumliche Fehlerverteilung ab.
                        if not state:
                            continue
                        scopes = [("Deutschland", "station"), (state, "station")]
                    elif record_type == "bundesland":
                        scope = region or state
                        if scope not in STATE_ORDER:
                            continue
                        scopes = [(scope, "regional")]
                    else:
                        scopes = [("Deutschland", "regional")]

                    is_daily = row_date == target_date
                    is_rolling = window_start <= row_date <= target_date
                    if is_daily:
                        daily_dates.add(row_date)
                    if is_rolling:
                        rolling_dates.add(row_date)

                    dwd_station_count = parse_number(row.get("dwd_anzahl_stationen"))
                    model_station_count = parse_number(row.get("modell_anzahl_stationen"))

                    for scope, level in scopes:
                        key = (level, scope, parameter, model, lead_days)
                        if is_rolling:
                            rolling_acc[key].add(
                                error, row_date.isoformat(), run_key, station_id,
                                dwd_station_count, model_station_count
                            )
                        if is_daily:
                            daily_acc[key].add(
                                error, row_date.isoformat(), run_key, station_id,
                                dwd_station_count, model_station_count
                            )

                    rows_read += 1
        except (OSError, EOFError, gzip.BadGzipFile, UnicodeError, csv.Error) as exc:
            log(f"WARNUNG: Vergleichsarchiv {path.name} kann nicht vollständig gelesen werden: {exc}")
            continue

    target_month = target_date.strftime("%Y-%m")
    target_path = comparison_archive_path(target_month)
    if not target_path.is_file():
        raise FileNotFoundError(
            f"Vergleichsarchiv für den Zieltag fehlt: {target_path}. "
            "Zuerst muss compare_dwd_model_forecasts.py erfolgreich laufen."
        )
    if not available_target_archive:
        raise RuntimeError(
            f"Das Vergleichsarchiv {target_path.name} konnte nicht gültig gelesen werden."
        )
    if not daily_acc:
        raise RuntimeError(
            f"Keine auswertbaren Vergleichsdaten für den Zieltag {target_date:%d.%m.%Y}."
        )

    log(f"Eingelesene Vergleichszeilen im Zeitfenster: {rows_read:,}")
    log(f"Tageswerte vorhanden: {len(daily_acc):,} Kennzahlgruppen")
    log(
        f"Rollierendes Fenster: {len(rolling_dates)} von {ROLLING_DAYS} möglichen Tagen "
        f"({window_start:%d.%m.%Y} bis {target_date:%d.%m.%Y})"
    )

    return daily_acc, rolling_acc, daily_dates, rolling_dates


# ============================================================
# SKALEN / DARSTELLUNG
# ============================================================

def model_list_for(accumulators):
    extras = sorted({key[3] for key in accumulators} - set(MODEL_ORDER))
    return MODEL_ORDER + extras


def lead_list_for(accumulators, parameter):
    leads = sorted({key[4] for key in accumulators if key[2] == parameter})
    return leads


def percentile(values, fraction):
    clean = [value for value in values if value is not None and math.isfinite(value)]
    if not clean:
        return None
    return float(np.percentile(np.asarray(clean, dtype=float), fraction))


def metric_scales(accumulators, parameter):
    scales = {}
    for level in ("station", "regional"):
        maes = []
        biases = []
        for key, acc in accumulators.items():
            if key[0] != level or key[2] != parameter or not acc.count:
                continue
            if acc.mae is not None:
                maes.append(acc.mae)
            if acc.bias is not None:
                biases.append(abs(acc.bias))

        mae_max = percentile(maes, 95) or 1.0
        bias_max = percentile(biases, 95) or 1.0
        # Verhindert eine nahezu unsichtbare Farbskala bei sehr kleinen Fehlern.
        scales[(level, "mae")] = max(mae_max, 0.05)
        scales[(level, "bias")] = max(bias_max, 0.05)
    return scales


def draw_heatmap(ax, accumulators, level, scope, parameter, models, leads,
                 metric_name, vmax, panel_title, unit):
    matrix = np.full((len(models), len(leads)), np.nan, dtype=float)
    lookup = {name: index for index, name in enumerate(models)}
    lead_lookup = {lead: index for index, lead in enumerate(leads)}

    # Direkter Zugriff statt jedes Mal alle Modell-/Parametergruppen zu
    # durchlaufen. Das ist bei 30 Tagen und vielen Stationswerten erheblich
    # schneller, insbesondere beim Rendern der 17 Seiten je PDF.
    for model, row_index in lookup.items():
        for lead, col_index in lead_lookup.items():
            acc = accumulators.get((level, scope, parameter, model, lead))
            if acc is None or not acc.count:
                continue
            value = acc.mae if metric_name == "mae" else acc.bias
            if value is not None:
                matrix[row_index, col_index] = value
    
    masked = np.ma.masked_invalid(matrix)
    if metric_name == "mae":
        cmap = plt.get_cmap("RdYlGn_r").copy()
        cmap.set_bad("#e5e5e5")
        norm = Normalize(vmin=0.0, vmax=max(vmax, 0.05))
        image = ax.imshow(masked, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
    else:
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#e5e5e5")
        limit = max(vmax, 0.05)
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
        image = ax.imshow(masked, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)

    ax.set_title(panel_title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xticks(np.arange(len(leads)))
    ax.set_xticklabels([str(lead) for lead in leads], fontsize=7)
    ax.set_xlabel("Prognosevorlauf in Kalendertagen", fontsize=8, labelpad=5)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([MODEL_LABELS.get(model, model.upper()) for model in models], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_xticks(np.arange(-0.5, len(leads), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlim(-0.5, len(leads) - 0.5)
    ax.set_ylim(len(models) - 0.5, -0.5)

    # Exakte Kennzahlen und Fallzahlen werden zusätzlich in einer
    # komprimierten Kennzahlen-CSV gespeichert. Die Heatmaps bleiben dadurch
    # auch bei 21 Vorlaufspalten gut lesbar und schnell erzeugbar.

    cbar = ax.figure.colorbar(image, ax=ax, fraction=0.035, pad=0.015)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label(unit, fontsize=7)


def draw_report_page(pdf, accumulators, parameter, scope, page_title,
                     period_label, date_range_label, models, leads, scales,
                     station_days, regional_days):
    fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE)
    fig.subplots_adjust(
        left=0.105,
        right=0.965,
        top=0.885,
        bottom=0.105,
        wspace=0.23,
        hspace=0.32,
    )

    parameter_info = PARAMETERS[parameter]
    fig.suptitle(
        f"{parameter_info['title']} – {page_title}",
        fontsize=19,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.925,
        f"{period_label} | {date_range_label} | Einheit: {parameter_info['unit']}",
        ha="center",
        fontsize=10,
    )

    draw_heatmap(
        axes[0, 0], accumulators, "station", scope, parameter,
        models, leads, "mae", scales[("station", "mae")],
        "Einzelstationen – mittlerer absoluter Fehler (MAE)",
        parameter_info["unit"],
    )
    draw_heatmap(
        axes[0, 1], accumulators, "station", scope, parameter,
        models, leads, "bias", scales[("station", "bias")],
        "Einzelstationen – mittlere Abweichung (Bias)",
        parameter_info["unit"],
    )
    draw_heatmap(
        axes[1, 0], accumulators, "regional", scope, parameter,
        models, leads, "mae", scales[("regional", "mae")],
        "Regionalmittel – mittlerer absoluter Fehler (MAE)",
        parameter_info["unit"],
    )
    draw_heatmap(
        axes[1, 1], accumulators, "regional", scope, parameter,
        models, leads, "bias", scales[("regional", "bias")],
        "Regionalmittel – mittlere Abweichung (Bias)",
        parameter_info["unit"],
    )

    fig.text(
        0.5,
        0.045,
        "Bias = Modellprognose minus DWD-Messwert; positiv = Überschätzung, negativ = Unterschätzung. "
        "Einzelstationen: alle gültigen Stationspaare im Gebiet. "
        "Regionalmittel: direkter Vergleich des Bundesland-/Deutschlandmittels. "
        "Exakte Werte und Stichprobenzahlen stehen in kennzahlen.csv.gz. "
        "Vorlauf = Kalendertage zwischen Modelllaufdatum und Prognosetag.",
        ha="center",
        va="center",
        fontsize=7,
        wrap=True,
    )

    # Die Figurengröße und Ränder sind bereits festgelegt; bbox_inches="tight"
    # würde das Speichern jeder der 238 Berichtseiten unnötig verlangsamen.
    pdf.savefig(fig)
    plt.close(fig)


def write_parameter_pdf(output_path, accumulators, parameter, period_label,
                        date_range_label, available_days):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    models = model_list_for(accumulators)
    leads = lead_list_for(accumulators, parameter)
    if not leads:
        leads = [0]

    scales = metric_scales(accumulators, parameter)
    temp_path = output_path.with_name(output_path.name + ".tmp")

    try:
        with PdfPages(temp_path) as pdf:
            pages = [("Deutschland", "Deutschland")]
            pages.extend((state, state) for state in STATE_ORDER)

            for scope, title in pages:
                draw_report_page(
                    pdf=pdf,
                    accumulators=accumulators,
                    parameter=parameter,
                    scope=scope,
                    page_title=title,
                    period_label=period_label,
                    date_range_label=(
                        f"{date_range_label}; {available_days} Tage mit Vergleichsdaten"
                    ),
                    models=models,
                    leads=leads,
                    scales=scales,
                    station_days=available_days,
                    regional_days=available_days,
                )
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_metrics_csv(output_path, accumulators, period_name, target_date, start_date):
    """Speichert die exakten Kennzahlen und Stichprobenzahlen zur Grafik."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    fields = [
        "auswertung",
        "zieltag",
        "zeitraum_beginn",
        "zeitraum_ende",
        "ebene",
        "gebiet",
        "parameter",
        "modell",
        "vorlauf_kalendertage",
        "mae",
        "rmse",
        "bias",
        "anzahl_vergleiche",
        "anzahl_tage",
        "anzahl_modelllaeufe",
        "anzahl_eindeutige_station_ids",
        "mittlere_dwd_anzahl_stationen",
        "mittlere_modell_anzahl_stationen",
    ]

    try:
        with gzip.open(temporary, "wt", encoding="utf-8-sig", newline="", compresslevel=9) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fields, delimiter=";", lineterminator="\n"
            )
            writer.writeheader()

            for key in sorted(
                accumulators,
                key=lambda item: (item[2], item[1], item[0], item[3], item[4]),
            ):
                level, scope, parameter, model, lead = key
                acc = accumulators[key]
                if not acc.count:
                    continue
                writer.writerow({
                    "auswertung": period_name,
                    "zieltag": target_date.isoformat(),
                    "zeitraum_beginn": start_date.isoformat(),
                    "zeitraum_ende": target_date.isoformat(),
                    "ebene": "einzelstationen" if level == "station" else "regionalmittel",
                    "gebiet": scope,
                    "parameter": parameter,
                    "modell": model,
                    "vorlauf_kalendertage": lead,
                    "mae": f"{acc.mae:.6f}",
                    "rmse": f"{acc.rmse:.6f}",
                    "bias": f"{acc.bias:.6f}",
                    "anzahl_vergleiche": acc.count,
                    "anzahl_tage": len(acc.dates),
                    "anzahl_modelllaeufe": len(acc.runs),
                    "anzahl_eindeutige_station_ids": len(acc.stations),
                    "mittlere_dwd_anzahl_stationen": (
                        f"{acc.dwd_station_sum / acc.dwd_station_count_rows:.2f}"
                        if acc.dwd_station_count_rows else ""
                    ),
                    "mittlere_modell_anzahl_stationen": (
                        f"{acc.model_station_sum / acc.model_station_count_rows:.2f}"
                        if acc.model_station_count_rows else ""
                    ),
                })
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def create_report_set(accumulators, period_name, target_date, start_date, available_dates):
    period_dir = REPORT_DIR / period_name / target_date.isoformat()
    period_dir.mkdir(parents=True, exist_ok=True)

    if period_name == "daily":
        period_label = "Tagesauswertung"
        date_range_label = target_date.strftime("%d.%m.%Y")
    else:
        period_label = f"Rollierende {ROLLING_DAYS}-Tage-Auswertung"
        date_range_label = (
            f"{start_date:%d.%m.%Y} bis {target_date:%d.%m.%Y}"
        )

    created = []
    metrics_path = period_dir / "kennzahlen.csv.gz"
    write_metrics_csv(metrics_path, accumulators, period_name, target_date, start_date)
    log(f"  Kennzahlen gespeichert: {metrics_path.relative_to(REPO_ROOT)}")

    for parameter, config in PARAMETERS.items():
        output_path = period_dir / f"{config['filename']}.pdf"
        write_parameter_pdf(
            output_path=output_path,
            accumulators=accumulators,
            parameter=parameter,
            period_label=period_label,
            date_range_label=date_range_label,
            available_days=len(available_dates),
        )
        created.append(output_path)
        log(f"  PDF erstellt: {output_path.relative_to(REPO_ROOT)}")

    return created, metrics_path


# ============================================================
# HAUPTPROGRAMM
# ============================================================

def main():
    target_date = berlin_date() - timedelta(days=1)
    rolling_start = target_date - timedelta(days=ROLLING_DAYS - 1)

    log("=" * 78)
    log("DWD-MODELLVERIFIKATION – PDF-BERICHTE")
    log("=" * 78)
    log(f"Zieltag:                 {target_date:%d.%m.%Y}")
    log(f"Rollierender Zeitraum:   {rolling_start:%d.%m.%Y} bis {target_date:%d.%m.%Y}")
    log("")

    daily_acc, rolling_acc, daily_dates, rolling_dates = read_comparison_rows(
        target_date,
        rolling_start,
    )

    log("Erstelle Tagesberichte ...")
    daily_files, daily_metrics = create_report_set(
        daily_acc,
        "daily",
        target_date,
        target_date,
        daily_dates,
    )

    log("")
    log("Erstelle rollierende 30-Tage-Berichte ...")
    rolling_files, rolling_metrics = create_report_set(
        rolling_acc,
        "rolling_30_days",
        target_date,
        rolling_start,
        rolling_dates,
    )

    log("")
    log("ERGEBNIS")
    log("-" * 78)
    log(f"Tages-PDFs:              {len(daily_files)}")
    log(f"30-Tage-PDFs:            {len(rolling_files)}")
    log("Kennzahlen-CSV:          2 Dateien (Tages- und 30-Tage-Auswertung)")
    log(f"PDF-Seiten insgesamt:    {(len(daily_files) + len(rolling_files)) * 17}")
    log(f"Tagesausgabe:            {REPORT_DIR / 'daily' / target_date.isoformat()}")
    log(f"30-Tage-Ausgabe:         {REPORT_DIR / 'rolling_30_days' / target_date.isoformat()}")
    log("=" * 78)


if __name__ == "__main__":
    main()
