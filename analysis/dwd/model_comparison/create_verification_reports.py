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
REPO_ROOT = SCRIPT_DIR.parents[2]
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
# LESBARE BERICHTE
# ============================================================

LEAD_GROUPS = [
    ("Kurzfristig", 0, 2),
    ("Mittelfristig", 3, 5),
    ("Erweitert", 6, 8),
    ("Langfristig", 9, None),
]

MODEL_COLORS = {
    model: plt.get_cmap("tab20")(index)
    for index, model in enumerate(MODEL_ORDER)
}


def model_list_for(accumulators):
    extras = sorted({key[3] for key in accumulators} - set(MODEL_ORDER))
    return MODEL_ORDER + extras


def lead_list_for(accumulators, parameter):
    return sorted({key[4] for key in accumulators if key[2] == parameter})


def percentile(values, fraction):
    clean = [value for value in values if value is not None and math.isfinite(value)]
    if not clean:
        return None
    return float(np.percentile(np.asarray(clean, dtype=float), fraction))


def metric_scales(accumulators, parameter):
    """Einheitliche Farbskalen je Parameter, damit Länder vergleichbar bleiben."""
    maes = []
    biases = []
    for key, acc in accumulators.items():
        if key[2] != parameter or not acc.count:
            continue
        if acc.mae is not None:
            maes.append(acc.mae)
        if acc.bias is not None:
            biases.append(abs(acc.bias))

    return {
        "mae": max(percentile(maes, 95) or 1.0, 0.05),
        "bias": max(percentile(biases, 95) or 1.0, 0.05),
    }


def group_model_metrics(accumulators, level, scope, parameter, low, high=None):
    """Fasst alle Vorlauf-Tage einer Gruppe nach Modell zusammen."""
    combined = {}
    for key, acc in accumulators.items():
        key_level, key_scope, key_parameter, model, lead = key
        if key_level != level or key_scope != scope or key_parameter != parameter:
            continue
        if lead < low or (high is not None and lead > high) or not acc.count:
            continue

        item = combined.setdefault(model, {
            "sum_abs": 0.0,
            "sum_sq": 0.0,
            "sum_error": 0.0,
            "count": 0,
            "stations": set(),
            "runs": set(),
            "dates": set(),
        })
        item["sum_abs"] += acc.sum_abs
        item["sum_sq"] += acc.sum_sq
        item["sum_error"] += acc.sum_error
        item["count"] += acc.count
        item["stations"].update(acc.stations)
        item["runs"].update(acc.runs)
        item["dates"].update(acc.dates)

    results = []
    for model, item in combined.items():
        count = item["count"]
        if not count:
            continue
        results.append({
            "model": model,
            "mae": item["sum_abs"] / count,
            "rmse": math.sqrt(item["sum_sq"] / count),
            "bias": item["sum_error"] / count,
            "count": count,
            "stations": len(item["stations"]),
            "runs": len(item["runs"]),
            "dates": len(item["dates"]),
        })

    return sorted(results, key=lambda row: (row["mae"], -row["count"], row["model"]))


def format_value(value, digits=1, signed=False):
    if value is None or not math.isfinite(value):
        return "–"
    if signed:
        return f"{value:+.{digits}f}".replace(".", ",")
    return f"{value:.{digits}f}".replace(".", ",")


def format_count(value):
    return f"{value:,}".replace(",", ".")


def page_header(fig, title, period_label, date_range_label, parameter_info):
    fig.text(0.045, 0.965, title, ha="left", va="top", fontsize=20,
             fontweight="bold", color="#17324d")
    fig.text(
        0.045, 0.925,
        f"{parameter_info['title']}  |  {period_label}  |  {date_range_label}  |  Einheit: {parameter_info['unit']}",
        ha="left", va="top", fontsize=10, color="#43566a",
    )
    fig.add_artist(plt.Line2D([0.045, 0.955], [0.905, 0.905],
                              transform=fig.transFigure, color="#9cb2c5", linewidth=1.0))


def draw_ranking_card(ax, title, rows, unit, top_n=3, subtitle=""):
    ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                               facecolor="#f4f7fa", edgecolor="#b8c8d6",
                               linewidth=0.9, clip_on=False))
    ax.text(0.04, 0.91, title, transform=ax.transAxes, ha="left", va="top",
            fontsize=10, fontweight="bold", color="#17324d")
    if subtitle:
        ax.text(0.04, 0.77, subtitle, transform=ax.transAxes, ha="left", va="top",
                fontsize=7.2, color="#536779")
        start_y = 0.62
    else:
        start_y = 0.76

    if not rows:
        ax.text(0.05, 0.48, "Keine Vergleichsdaten", transform=ax.transAxes,
                ha="left", va="center", fontsize=8, color="#657789")
        return

    displayed = rows[:top_n]
    row_gap = 0.19 if top_n == 3 else 0.15
    for index, row in enumerate(displayed):
        y = start_y - index * row_gap
        model_label = MODEL_LABELS.get(row["model"], row["model"].upper())
        ax.text(0.05, y, f"{index + 1}.", transform=ax.transAxes,
                ha="left", va="center", fontsize=8, fontweight="bold",
                color="#2b5b82")
        ax.text(0.17, y, model_label, transform=ax.transAxes,
                ha="left", va="center", fontsize=8.2, fontweight="medium",
                color="#172b3a")
        ax.text(0.96, y, f"{format_value(row['mae'], digits=2)} {unit}",
                transform=ax.transAxes, ha="right", va="center",
                fontsize=8.2, fontweight="bold", color="#172b3a")
        ax.text(0.17, y - 0.075,
                f"Abweichung: {format_value(row['bias'], digits=2, signed=True)} {unit}  |  {format_count(row['count'])} Vergleiche",
                transform=ax.transAxes, ha="left", va="center",
                fontsize=6.5, color="#5b6d7d")


def draw_heatmap(ax, accumulators, level, scope, parameter, models, leads,
                 metric_name, vmax, panel_title, unit):
    matrix = np.full((len(models), len(leads)), np.nan, dtype=float)
    model_lookup = {name: index for index, name in enumerate(models)}
    lead_lookup = {lead: index for index, lead in enumerate(leads)}

    for key, acc in accumulators.items():
        key_level, key_scope, key_parameter, model, lead = key
        if (key_level != level or key_scope != scope or key_parameter != parameter
                or model not in model_lookup or lead not in lead_lookup or not acc.count):
            continue
        value = acc.mae if metric_name == "mae" else acc.bias
        if value is not None:
            matrix[model_lookup[model], lead_lookup[lead]] = value

    masked = np.ma.masked_invalid(matrix)
    if metric_name == "mae":
        cmap = plt.get_cmap("RdYlGn_r").copy()
        cmap.set_bad("#e9edf1")
        norm = Normalize(vmin=0.0, vmax=max(vmax, 0.05))
        cbar_label = f"Durchschnittlicher Prognosefehler [{unit}]\n(kleiner = besser)"
    else:
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#e9edf1")
        limit = max(vmax, 0.05)
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
        cbar_label = f"Systematische Abweichung [{unit}]\n(+ = Modell zu hoch, − = zu niedrig)"

    image = ax.imshow(masked, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
    ax.set_title(panel_title, fontsize=11, fontweight="bold", pad=9, color="#17324d")
    ax.set_xticks(np.arange(len(leads)))
    ax.set_xticklabels([str(lead) for lead in leads], fontsize=7)
    ax.set_xlabel("Prognosevorlauf in Kalendertagen", fontsize=8, labelpad=5)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([MODEL_LABELS.get(model, model.upper()) for model in models], fontsize=7.4)
    ax.tick_params(axis="both", length=0)
    ax.set_xlim(-0.5, len(leads) - 0.5)
    ax.set_ylim(len(models) - 0.5, -0.5)

    # Zellgrenzen als Linien statt zusätzlicher Minor-Ticks zeichnen.
    # Das spart bei 18-seitigen Berichten viele Matplotlib-Tick-Objekte.
    ax.vlines(np.arange(-0.5, len(leads), 1), -0.5, len(models) - 0.5,
              color="white", linewidth=0.7)
    ax.hlines(np.arange(-0.5, len(models), 1), -0.5, len(leads) - 0.5,
              color="white", linewidth=0.7)

    # Zahlen direkt in den Feldern machen die Heatmap ohne CSV lesbar.
    font_size = 5.8 if len(leads) > 15 else 7.0
    for row_index in range(len(models)):
        for col_index in range(len(leads)):
            value = matrix[row_index, col_index]
            if not np.isfinite(value):
                continue
            label = format_value(value, signed=(metric_name == "bias"))
            rgba = cmap(norm(value))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            color = "white" if luminance < 0.48 else "#172b3a"
            ax.text(col_index, row_index, label, ha="center", va="center",
                    fontsize=font_size, color=color, fontweight="medium")

    cbar = ax.figure.colorbar(image, ax=ax, fraction=0.035, pad=0.015)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label(cbar_label, fontsize=7)


def draw_state_bias_table(ax, accumulators, state, parameter, models, bias_limit, unit):
    """Kompakte, farbcodierte Bias-Tabelle: Modelle x vier Vorlaufgruppen."""
    ax.set_axis_off()
    ax.set_title("Systematische Abweichung der Einzelstationen", loc="left",
                 fontsize=9.5, fontweight="bold", color="#17324d", pad=5)
    grouped = {}
    for group_name, low, high in LEAD_GROUPS:
        rows = group_model_metrics(accumulators, "station", state, parameter, low, high)
        grouped[group_name] = {row["model"]: row["bias"] for row in rows}

    headers = [
        (f"{name}\n{low}–{high} Tage" if high is not None else f"{name}\nab {low} Tagen")
        for name, low, high in LEAD_GROUPS
    ]
    cell_text = []
    for model in models:
        values = [grouped[name].get(model) for name, _, _ in LEAD_GROUPS]
        cell_text.append([
            format_value(value, digits=2, signed=True) if value is not None else "–"
            for value in values
        ])

    table = ax.table(
        cellText=cell_text,
        rowLabels=[MODEL_LABELS.get(model, model.upper()) for model in models],
        colLabels=headers,
        cellLoc="center", rowLoc="center", bbox=[0.13, 0.0, 0.86, 0.84],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6.7)
    cmap = plt.get_cmap("RdBu_r")
    norm = TwoSlopeNorm(vmin=-max(bias_limit, 0.05), vcenter=0.0,
                        vmax=max(bias_limit, 0.05))
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#ffffff")
        if row == 0 or col == -1:
            cell.set_facecolor("#e9f0f5")
            cell.set_text_props(weight="bold", color="#17324d")
        else:
            model = models[row - 1]
            group_index = col
            value = grouped[LEAD_GROUPS[group_index][0]].get(model)
            if value is None:
                cell.set_facecolor("#edf0f2")
                cell.set_text_props(color="#66798a")
            else:
                rgba = cmap(norm(value))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                cell.set_facecolor(rgba)
                cell.set_text_props(color="white" if luminance < 0.48 else "#172b3a")

    ax.text(0.13, 0.89, f"Plus = Modell im Mittel zu hoch; Minus = zu niedrig. Einheit: {unit}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.6, color="#536779")


def draw_state_regional_table(ax, accumulators, state, parameter, unit):
    """Rangfolge für den direkten Vergleich des Bundeslandmittels."""
    ax.set_axis_off()
    ax.set_title("Direkter Vergleich des Bundeslandmittels", loc="left",
                 fontsize=9.5, fontweight="bold", color="#17324d", pad=5)
    rows = []
    for group_name, low, high in LEAD_GROUPS:
        ranked = group_model_metrics(accumulators, "regional", state,
                                     parameter, low, high)
        if ranked:
            best = ranked[0]
            rows.append([
                group_name,
                MODEL_LABELS.get(best["model"], best["model"].upper()),
                f"{format_value(best['mae'], digits=2)} {unit}",
                format_value(best["bias"], digits=2, signed=True),
            ])
        else:
            rows.append([group_name, "–", "–", "–"])

    table = ax.table(
        cellText=rows,
        colLabels=["Vorlauf", "Bestes Modell", "Ø Fehler", "Abweichung"],
        cellLoc="left", colLoc="left", bbox=[0, 0.05, 1, 0.79],
        colWidths=[0.26, 0.27, 0.23, 0.22],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d7e0e8")
        if row == 0:
            cell.set_facecolor("#e9f0f5")
            cell.set_text_props(weight="bold", color="#17324d")
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#f6f8fa")


def draw_germany_overview(pdf, accumulators, parameter, period_label,
                          date_range_label, available_days, models, unit):
    fig = plt.figure(figsize=FIGURE_SIZE, facecolor="white")
    page_header(fig, "Deutschland – verständliche Ergebnisübersicht",
                period_label, date_range_label, PARAMETERS[parameter])

    fig.text(0.045, 0.885, "Welche Modelle lagen im jeweiligen Prognosezeitraum am nächsten an den Messwerten?",
             fontsize=10, fontweight="bold", color="#263f54", ha="left")

    # Vier Ranglisten nach verständlichen Vorlaufgruppen.
    card_left = 0.045
    card_gap = 0.012
    card_width = (0.91 - 3 * card_gap) / 4
    for index, (group_name, low, high) in enumerate(LEAD_GROUPS):
        title = (
            f"{group_name} ({low}–{high} Tage)"
            if high is not None else f"{group_name} (ab {low} Tagen)"
        )
        rows = group_model_metrics(accumulators, "station", "Deutschland",
                                   parameter, low, high)
        ax = fig.add_axes([card_left + index * (card_width + card_gap), 0.625,
                           card_width, 0.235])
        draw_ranking_card(ax, title, rows, unit, top_n=3,
                          subtitle="Beste drei Modelle nach durchschnittlichem Prognosefehler")

    # Rangfolge aller Modelle für den kurzfristigen Bereich.
    short_rows = group_model_metrics(accumulators, "station", "Deutschland",
                                     parameter, 0, 2)
    chart_ax = fig.add_axes([0.07, 0.13, 0.43, 0.42])
    if short_rows:
        ordered = list(reversed(short_rows))
        labels = [MODEL_LABELS.get(row["model"], row["model"].upper()) for row in ordered]
        values = [row["mae"] for row in ordered]
        colors = [MODEL_COLORS.get(row["model"], "#7b91a5") for row in ordered]
        bars = chart_ax.barh(np.arange(len(ordered)), values, color=colors,
                             edgecolor="white", linewidth=0.6)
        chart_ax.set_yticks(np.arange(len(ordered)))
        chart_ax.set_yticklabels(labels, fontsize=8)
        chart_ax.set_xlabel(f"Durchschnittlicher Prognosefehler [{unit}]", fontsize=8)
        chart_ax.set_title("Alle Modelle – kurzfristige Prognosen (0–2 Tage)",
                           fontsize=11, fontweight="bold", color="#17324d", pad=10)
        chart_ax.grid(axis="x", color="#dce4eb", linewidth=0.7)
        chart_ax.set_axisbelow(True)
        chart_ax.spines[["top", "right", "left"]].set_visible(False)
        chart_ax.tick_params(axis="y", length=0)
        max_value = max(values) if values else 1.0
        chart_ax.set_xlim(0, max_value * 1.18 if max_value else 1.0)
        for bar, value in zip(bars, values):
            chart_ax.text(value + max_value * 0.015, bar.get_y() + bar.get_height() / 2,
                          format_value(value, digits=2), va="center", ha="left", fontsize=7.5)
    else:
        chart_ax.text(0.5, 0.5, "Keine kurzfristigen Vergleichsdaten vorhanden",
                      ha="center", va="center", transform=chart_ax.transAxes)
        chart_ax.set_axis_off()

    # Direkter Vergleich des Deutschlandmittels: bestes Modell je Vorlaufgruppe.
    regional_ax = fig.add_axes([0.545, 0.43, 0.405, 0.12])
    regional_ax.set_axis_off()
    regional_ax.text(0.0, 1.08, "Direkter Vergleich des Deutschlandmittels",
                     transform=regional_ax.transAxes, fontsize=10.5,
                     fontweight="bold", color="#17324d", va="bottom")
    regional_rows = []
    for group_name, low, high in LEAD_GROUPS:
        rows = group_model_metrics(accumulators, "regional", "Deutschland",
                                   parameter, low, high)
        if rows:
            regional_rows.append((group_name, rows[0]))
        else:
            regional_rows.append((group_name, None))

    table_data = []
    for group_name, row in regional_rows:
        if row:
            table_data.append([
                group_name,
                MODEL_LABELS.get(row["model"], row["model"].upper()),
                f"{format_value(row['mae'], digits=2)} {unit}",
                format_count(row["count"]),
            ])
        else:
            table_data.append([group_name, "–", "–", "0"])
    table = regional_ax.table(
        cellText=table_data,
        colLabels=["Vorlauf", "Bestes Modell", "Ø Fehler", "Vergleiche"],
        cellLoc="left", colLoc="left", bbox=[0, 0, 1, 0.86],
        colWidths=[0.24, 0.27, 0.25, 0.18],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d7e0e8")
        if row == 0:
            cell.set_facecolor("#e9f0f5")
            cell.set_text_props(weight="bold", color="#17324d")
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#f6f8fa")

    # Einfache Erklärung statt nicht erläutertem Fachjargon.
    info_ax = fig.add_axes([0.545, 0.13, 0.405, 0.245])
    info_ax.set_axis_off()
    info_ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=info_ax.transAxes,
                                    facecolor="#f2f6f9", edgecolor="#b8c8d6",
                                    linewidth=0.9))
    info_ax.text(0.04, 0.88, "So lesen Sie den Bericht", transform=info_ax.transAxes,
                 fontsize=10.5, fontweight="bold", color="#17324d", va="top")
    info_ax.text(
        0.04, 0.70,
        "DURCHSCHNITTLICHER PROGNOSEFEHLER (STATISTISCH: MAE)\n"
        "Wie weit lag die Vorhersage im Mittel vom Messwert entfernt? Je kleiner, desto besser.\n\n"
        "SYSTEMATISCHE ABWEICHUNG\n"
        "Vorhersage minus Messwert. Plus: Modell lag zu hoch (z. B. zu warm). Minus: Modell lag zu niedrig.\n\n"
        "WICHTIG\n"
        "Die Zahl der Vergleiche steht jeweils dabei. Modelle können unterschiedlich viele Stationen abdecken.",
        transform=info_ax.transAxes, fontsize=8.2, color="#30495d",
        ha="left", va="top", linespacing=1.35,
    )

    fig.text(0.045, 0.055,
             f"Ausgewertete Tage: {available_days}. Ranglisten beruhen auf Einzelstationsvergleichen; "
             "der direkte Deutschlandmittelvergleich wird separat gezeigt.",
             fontsize=7.2, color="#536779", ha="left")
    pdf.savefig(fig)
    plt.close(fig)


def draw_germany_detail(pdf, accumulators, parameter, period_label,
                        date_range_label, models, leads, scales):
    fig = plt.figure(figsize=FIGURE_SIZE, facecolor="white")
    page_header(fig, "Deutschland – alle Prognosevorläufe",
                period_label, date_range_label, PARAMETERS[parameter])

    fig.text(0.045, 0.875,
             "Die Farben zeigen, wie stark die Modelle von den DWD-Messungen abwichen. "
             "Die Zahlen stehen direkt in den Feldern.",
             fontsize=9, color="#43566a", ha="left")

    left_ax = fig.add_axes([0.065, 0.20, 0.405, 0.62])
    right_ax = fig.add_axes([0.545, 0.20, 0.405, 0.62])
    draw_heatmap(left_ax, accumulators, "station", "Deutschland", parameter,
                 models, leads, "mae", scales["mae"],
                 "Durchschnittlicher Prognosefehler – Einzelstationen",
                 PARAMETERS[parameter]["unit"])
    draw_heatmap(right_ax, accumulators, "station", "Deutschland", parameter,
                 models, leads, "bias", scales["bias"],
                 "Systematische Abweichung – Einzelstationen",
                 PARAMETERS[parameter]["unit"])

    fig.text(0.065, 0.105,
             "Links: Der durchschnittliche Abstand zwischen Vorhersage und Messung. "
             "Rechts: Die Richtung des Fehlers (positiv = zu hoch, negativ = zu niedrig).",
             fontsize=8, color="#43566a", ha="left")
    fig.text(0.065, 0.075,
             "Direkte Vergleiche des Deutschlandmittels finden Sie auf der Übersichtsseite dieses Berichts.",
             fontsize=7.5, color="#607487", ha="left")
    pdf.savefig(fig)
    plt.close(fig)


def state_summary(accumulators, level, scope, parameter):
    station_ids = set()
    comparisons = 0
    runs = set()
    for key, acc in accumulators.items():
        if key[0] == level and key[1] == scope and key[2] == parameter:
            station_ids.update(acc.stations)
            comparisons += acc.count
            runs.update(acc.runs)
    return len(station_ids), comparisons, len(runs)


def draw_state_page(pdf, accumulators, parameter, state, period_label,
                    date_range_label, models, leads, scales):
    fig = plt.figure(figsize=FIGURE_SIZE, facecolor="white")
    page_header(fig, state, period_label, date_range_label, PARAMETERS[parameter])

    station_count, comparison_count, run_count = state_summary(
        accumulators, "station", state, parameter
    )
    fig.text(0.045, 0.875,
             f"Stationsvergleich: {format_count(station_count)} DWD-Stationen  |  "
             f"{format_count(comparison_count)} Stationsvergleiche  |  "
             f"{format_count(run_count)} unterschiedliche Modellläufe",
             fontsize=9, color="#43566a", ha="left")

    has_station_data = any(
        key[0] == "station" and key[1] == state and key[2] == parameter
        for key in accumulators
    )
    if has_station_data:
        heatmap_ax = fig.add_axes([0.075, 0.385, 0.84, 0.43])
        draw_heatmap(heatmap_ax, accumulators, "station", state, parameter,
                     models, leads, "mae", scales["mae"],
                     "Durchschnittlicher Prognosefehler je Modell und Vorlauf",
                     PARAMETERS[parameter]["unit"])
    else:
        fig.text(0.49, 0.62, "Für Einzelstationen liegen keine Vergleichsdaten vor.",
                 ha="center", va="center", fontsize=12, color="#66798a")

    draw_state_bias_table(
        fig.add_axes([0.045, 0.075, 0.52, 0.25]),
        accumulators, state, parameter, models, scales["bias"],
        PARAMETERS[parameter]["unit"],
    )
    draw_state_regional_table(
        fig.add_axes([0.61, 0.075, 0.34, 0.25]),
        accumulators, state, parameter, PARAMETERS[parameter]["unit"],
    )

    fig.text(0.045, 0.045,
             "Oben: durchschnittlicher Fehler der einzelnen DWD-Stationen. Unten links: systematische Abweichung "
             "nach Vorlaufgruppen. Unten rechts: direkter Vergleich des Bundeslandmittels.",
             fontsize=7.1, color="#536779", ha="left")
    pdf.savefig(fig)
    plt.close(fig)


def draw_heatmap_placeholder(pdf, parameter, period_label, date_range_label, scope):
    fig = plt.figure(figsize=FIGURE_SIZE, facecolor="white")
    page_header(fig, scope, period_label, date_range_label, PARAMETERS[parameter])
    fig.text(0.5, 0.53, "Für diesen Bereich liegen keine auswertbaren Vergleichsdaten vor.",
             ha="center", va="center", fontsize=15, color="#66798a")
    fig.text(0.5, 0.47, "Es wurden keine Werte durch Nullwerte ersetzt.",
             ha="center", va="center", fontsize=10, color="#66798a")
    pdf.savefig(fig)
    plt.close(fig)


def write_parameter_pdf(output_path, accumulators, parameter, period_label,
                        date_range_label, available_days):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Pro PDF ausschließlich die Kennzahlengruppen des betreffenden Parameters
    # verwenden. Das vermeidet wiederholte Vollscans aller sieben Parameter auf
    # jeder der 18 Berichtsseiten.
    parameter_accumulators = {
        key: acc for key, acc in accumulators.items() if key[2] == parameter
    }
    models = model_list_for(parameter_accumulators)
    leads = lead_list_for(parameter_accumulators, parameter)
    scales = metric_scales(parameter_accumulators, parameter)
    temp_path = output_path.with_name(output_path.name + ".tmp")

    try:
        with PdfPages(temp_path) as pdf:
            # Seite 1: verständliche Zusammenfassung mit Ranglisten.
            draw_germany_overview(
                pdf, parameter_accumulators, parameter, period_label, date_range_label,
                available_days, models, PARAMETERS[parameter]["unit"],
            )

            # Seite 2: vollständiger Verlauf aller Modellvorläufe für Deutschland.
            if any(key[0] == "station" and key[1] == "Deutschland"
                   for key in parameter_accumulators):
                draw_germany_detail(
                    pdf, parameter_accumulators, parameter, period_label,
                    date_range_label, models, leads, scales,
                )
            else:
                draw_heatmap_placeholder(
                    pdf, parameter, period_label, date_range_label, "Deutschland"
                )

            # Seiten 3–18: ein gut lesbarer Bericht je Bundesland.
            available_scopes = {
                (key[0], key[1]) for key in parameter_accumulators
            }
            for state in STATE_ORDER:
                has_station_data = ("station", state) in available_scopes
                has_regional_data = ("regional", state) in available_scopes
                if has_station_data or has_regional_data:
                    draw_state_page(
                        pdf, parameter_accumulators, parameter, state, period_label,
                        date_range_label, models, leads, scales,
                    )
                else:
                    draw_heatmap_placeholder(
                        pdf, parameter, period_label, date_range_label, state
                    )
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_metrics_csv(output_path, accumulators, period_name, target_date, start_date):
    """Speichert exakte Kennzahlen und Stichprobenzahlen zur Grafik."""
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
        "bias",
        "rmse",
        "durchschnittlicher_prognosefehler",
        "systematische_abweichung",
        "einheit",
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
                    "bias": f"{acc.bias:.6f}",
                    "rmse": f"{acc.rmse:.6f}",
                    "durchschnittlicher_prognosefehler": f"{acc.mae:.6f}",
                    "systematische_abweichung": f"{acc.bias:.6f}",
                    "einheit": PARAMETERS[parameter]["unit"],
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
        date_range_label = f"{start_date:%d.%m.%Y} bis {target_date:%d.%m.%Y}"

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
    log("DWD-MODELLVERIFIKATION – VERSTÄNDLICHE PDF-BERICHTE")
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
        daily_acc, "daily", target_date, target_date, daily_dates
    )

    log("")
    log("Erstelle rollierende 30-Tage-Berichte ...")
    rolling_files, rolling_metrics = create_report_set(
        rolling_acc, "rolling_30_days", target_date, rolling_start, rolling_dates
    )

    log("")
    log("ERGEBNIS")
    log("-" * 78)
    log(f"Tages-PDFs:              {len(daily_files)}")
    log(f"30-Tage-PDFs:            {len(rolling_files)}")
    log("Kennzahlen-CSV:          2 Dateien (Tages- und 30-Tage-Auswertung)")
    log(f"PDF-Seiten insgesamt:    {(len(daily_files) + len(rolling_files)) * 18}")
    log(f"Tagesausgabe:            {REPORT_DIR / 'daily' / target_date.isoformat()}")
    log(f"30-Tage-Ausgabe:         {REPORT_DIR / 'rolling_30_days' / target_date.isoformat()}")
    log("=" * 78)


if __name__ == "__main__":
    main()
