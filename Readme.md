# WEATHER\_FORECASTS – Projektübersicht und Verfahren

## 1\. Verzeichnisübersicht

|Bereich|Verzeichnis / Datei|Inhalt|
|-|-|-|
|Wettermodelle|[`models/`](models/)|Prognoseabruf, Verarbeitung, Modellarchive und modellspezifische Ausgaben|
|Analysen|[`analysis/`](analysis/)|Modellvergleich, Verifikation, Klimaabweichungen, DWD-Auswertungen und JONAS|
|Referenzdaten|[`data/reference/`](data/reference/)|Zentrale Stationslisten, Klimamittel, Geodaten und Modellgitter|
|Downloader|[`src/downloaders/`](src/downloaders/)|Eigenständige Datenabrufe|
|Gemeinsame Ausgaben|[`output/`](output/)|Modellübergreifende Karten und Auswertungen|
|Dashboard|[`apps/dwd\_dashboard/`](apps/dwd_dashboard/)|`current/` = produktive Version, `next/` = Weiterentwicklung|
|Automatisierung|[`.github/workflows/`](.github/workflows/)|GitHub Actions für Abrufe, Auswertungen und Veröffentlichungen|
|Architektur|[`ARCHITECTURE.md`](ARCHITECTURE.md)|Kurzer Überblick über die Repository-Struktur|
|Referenzdaten-Dokumentation|[`data/reference/README.md`](data/reference/README.md)|Bedeutung und Verwendung der zentralen Referenzdateien|

### Wettermodelle

Unter `models/` befinden sich die elf Modellfamilien:

* AIFS
* ALADIN
* DMI-HARMONIE
* GEM
* GFS
* ICON Global
* ICON-D2
* ICON-EU
* IFS
* MOSMIX
* UKMO

Jedes Modell besitzt seine eigene Verarbeitung. Gemeinsame Auswertungen greifen auf die vereinheitlichten Daten und Archive zu.

\---

## 2\. Datenbasis und Stationszuordnung

**Zentrale Stationsidentität**

Die maßgebliche Stationskennung ist ausschließlich die fünfstellige DWD-`station\_id`.

Die `mosmix\_code` ist ein veränderliches Merkmal und darf nicht als dauerhafter Verknüpfungsschlüssel verwendet werden. Stationsnummern werden bei der Verarbeitung auf fünf Stellen normalisiert, damit führende Nullen erhalten bleiben.

Die zentrale deutsche Stationsliste liegt unter:

`data/reference/germany/stations.csv`

Produktspezifische Stationsauswahlen können zusätzlich vorhanden sein, beispielsweise für Extremtemperaturen oder Sonnenschein. Sie ersetzen nicht die zentrale Stationsidentität.

**Modellgitter**

Unter `data/reference/station\_grids/` liegen die vorberechneten Zuordnungen zwischen DWD-Stationen und den nativen Modellgittern.

Die Zuordnungen werden einmalig erstellt und anschließend wiederverwendet. Sie werden bei einem normalen Prognoselauf ausdrücklich nicht neu berechnet.

Die Zuordnung erfolgt über `station\_id`, nicht über den MOSMIX-Code.

**Geodaten**

`data/reference/germany/gadm41\_DEU\_1.json` enthält die gemeinsame Deutschlandgeometrie mit den Bundesländergrenzen. Sie wird für räumliche Auswertungen und Karten verwendet.

\---

## 3\. Wettermodell-Prognosen

Jede Modellfamilie besitzt eine eigene Datenbeschaffung und Verarbeitung, weil sich Datenquellen, Raster, Prognoseintervalle und Variablen zwischen den Modellen unterscheiden.

Ziel ist eine einheitliche Ausgabe auf Stations-, Bundesland- und Deutschlandebene.

### Einheitliche Wetterparameter

|Kürzel|Bedeutung|
|-|-|
|TTT|Tagesmitteltemperatur|
|TX|Tageshöchsttemperatur|
|TN|Tagestiefsttemperatur|
|TGK|Temperaturspanne|
|SunD1|Sonnenscheindauer|
|RR1c|Niederschlag|
|FX1|Maximale Windböe|

### Prognosearchive

Die Modellwerte werden langfristig archiviert, damit historische Prognoseläufe später noch mit den tatsächlich eingetretenen Wetterbedingungen verglichen werden können.

Die Archive liegen modellbezogen unter:

`models/<modell>/code/`

Die gemeinsame Datenstruktur enthält insbesondere:

* `run\_timestamp`: Zeitpunkt des verfügbaren Modelllaufs
* `run\_date` und `issue\_time`: Datum und Ausgabezeit des Laufs
* `forecast\_date`: Datum der prognostizierten Wetterwerte
* `record\_type`: Station, Bundesland oder Deutschland
* `parameter`, `value` und `unit`: Messgröße, Wert und Einheit
* `station\_id`: stabile Stationskennung
* Stations- und Regionsinformationen einschließlich Koordinaten

Die Monatsarchive werden als komprimierte CSV-Dateien (`.csv.gz`) gespeichert.

Wichtig: Ein neuer Modelllauf darf ältere Prognoseläufe nicht überschreiben. Gerade diese Historie ist die Grundlage für die spätere Qualitätsbewertung.

\---

## 4\. DWD-Beobachtungsdaten und Verifikation

Die DWD-Messwerte bilden die Referenz für die nachträgliche Überprüfung der Prognosequalität.

Dabei werden die archivierten Prognosewerte mit den tatsächlich gemessenen Werten derselben Station und desselben Prognosetages verglichen.

Die Verifikation soll insbesondere beantworten:

* Wie genau prognostiziert jedes Modell TX und TN?
* Wie verändert sich die Prognosequalität mit zunehmender Vorhersageweite?
* Welche Modelle sind für welche Parameter besonders zuverlässig?
* Gibt es systematische Über- oder Unterschätzungen?
* Wie unterscheidet sich die Modellgüte regional?

Die Verknüpfung erfolgt über Stationskennung, Parameter und Prognosetag. Nur tatsächlich vergleichbare Prognose- und Messwerte dürfen in die Auswertung eingehen.

Die konkreten Fehlerkennzahlen, Gültigkeitsregeln und Sonderfälle werden anhand der jeweiligen Verifikationsimplementierung dokumentiert.

Wichtig ist außerdem die Anzahl der verfügbaren Vergleichsfälle: Ergebnisse mit wenigen historischen Prognosetagen sind noch nicht statistisch belastbar.

\---

## 5\. Klimamittel und Klimaabweichungen

Die Klimareferenz basiert auf dem Zeitraum **1991–2020**.

Sie umfasst Stationsmittelwerte, die 16 Bundesländer und das Deutschlandmittel.

Zentrale Dateien:

* `data/reference/climate/mittelwerte.csv`
* `data/reference/climate/mittelwerte\_stationen.csv`

Die stationsbezogenen Mittelwerte berücksichtigen die verfügbare Datenvollständigkeit. Nach der festgelegten Datenregel wird 1991–2020 verwendet, sofern der Zeitraum vollständig ist; andernfalls 2001–2020.

### Gemeinsame Berechnung der Klimaabweichungen

Die gemeinsame Implementierung liegt in:

[`analysis/climate\_deviations/engine.py`](analysis/climate_deviations/engine.py)

Das Skript wird mit einem Modellparameter gestartet und verwendet die jeweilige Modellkonfiguration. Der gemeinsame Berechnungskern umfasst aktuell zehn Modellkonfigurationen; MOSMIX wird separat behandelt.

**Auswahl des Modelllaufs**

Aus dem Monatsarchiv wird anhand des neuesten `run\_timestamp` der aktuellste verfügbare Modelllauf ausgewählt. Die großen Archive werden blockweise eingelesen, damit nicht unnötig sämtliche historischen Datensätze gleichzeitig im Speicher liegen.

Falls ein Archiv unterschiedliche Statistikkennungen enthält, wird eine passende Tagesstatistik ausgewählt. Dabei werden unter anderem `value`, `sum`, `total` und entsprechende Tagesakkumulationen berücksichtigt.

**Berechnung der Abweichungen**

Temperaturparameter TTT, TX, TN und TGK:

`Abweichung = Modellprognose − Klimamittel`

Das Ergebnis wird in °C dargestellt.

Niederschlag RR1c und Sonnenschein SunD1:

`Anteil am Klimamittel = Modellprognose / Klimamittel × 100`

Das Ergebnis ist ein Prozentanteil des Klimamittels, keine absolute Abweichung. Ein Wert von 100 % bedeutet genau das Klimamittel, 150 % bedeutet 50 % darüber.

Vor dem Vergleich werden die Einheiten vereinheitlicht. Insbesondere wird SunD1 in Stunden umgerechnet; RR1c in kg/m² ist numerisch gleichwertig zu Millimetern Niederschlag.

**Regionale Werte**

Die Bundesland- und Deutschlandwerte werden aus den jeweils verfügbaren Stationswerten berechnet. Temperaturwerte werden über die Stationen gemittelt. Bei Niederschlag und Sonnenschein werden Prognose- und Klimamengen zunächst summiert und anschließend ins Verhältnis gesetzt.

**Karteninterpolation**

Die Stationsabweichungen werden mit einer IDW-Interpolation räumlich dargestellt:

* 400 × 500 Rasterpunkte
* maximal acht nächste Stationen
* inverse quadratische Distanzgewichtung (`1 / Abstand²`)
* Projektion in EPSG:3035 für die Entfernungsberechnung
* Begrenzung auf die Deutschlandgeometrie

Die Nachbarschaften und Gewichte werden zwischengespeichert und für weitere Karten desselben Stationssatzes wiederverwendet.

Die Ergebnisse liegen modellbezogen unter:

`output/maps/climate\_deviations/<modell>/`

Fehlende Klimawerte werden nicht als gültige Abweichungen behandelt. Falls keine Stationswerte verfügbar sind, können vorhandene Regionalwerte als Ersatz für die räumliche Darstellung verwendet werden.

\---

## 6\. DWD-Live-Auswertungen

Die Live-Auswertungen liegen unter:

`analysis/live/`

Sie greifen auf die aktuellen DWD-Now-Daten zu und erzeugen Karten für ausgewählte Messgrößen.

Beispiele:

* Extremtemperaturen
* aktuelle Temperaturverhältnisse
* Sonnenschein
* Niederschlag

Bei den Zehn-Minuten-Daten werden die Werte abhängig von der Messgröße unterschiedlich aggregiert:

* Temperatur: Mittelwert
* Sonnenschein: Summe
* Niederschlag: Summe
* Windböen: Maximum

Diese Unterschiede sind wichtig: Eine einheitliche Aggregation aller Parameter wäre fachlich falsch.

Die verwendeten Stationsauswahlen und Deutschlandgeometrien kommen aus den zentralen Referenzdaten.

\---

## 7\. JONAS – das eigenständige Prognosemodell

JONAS soll langfristig eine eigene Prognose aus den maximal den elf verfügbaren Wettermodellen erzeugen (aus weniger, falls manche sich nicht als nützlich genug erweisen).

Die Grundlage sind:

1. die historischen Prognosearchive aller Modelle,
2. die dazugehörigen DWD-Beobachtungen,
3. die nach Parameter und Vorhersageweite ermittelte Modellgüte.

Ziel ist keine einfache Mittelwertbildung. Vielmehr soll berücksichtigt werden, welche Modelle für welchen Parameter, welche Vorhersageweite und gegebenenfalls welche Region besonders zuverlässig sind.

### Prognose und Unsicherheit

JONAS soll neben dem zentralen Prognosewert auch einen möglichst präzisen wahrscheinlichsten Prognosebereich ausgeben.

Dabei müssen zwei Dinge getrennt bleiben:

* die zentrale JONAS-Prognose,
* der wahrscheinlichste Bereich, in dem sich die Prognosen konzentrieren.

Die gesamte Modellspanne ist zusätzlich nützlich, darf aber nicht mit dem wahrscheinlichsten Bereich verwechselt werden.

Die bisherige Berechnung des wahrscheinlichsten Bereichs aus den Meteogrammen soll zunächst erhalten bleiben. Ihre genaue mathematische Vorgehensweise wird anhand des bestehenden Quellcodes dokumentiert und nicht durch eine neue Schätzung ersetzt.

### Vorgesehene Darstellung

Die erste übersichtliche Ausgabe soll bewusst auf Tageswerte beschränkt bleiben:

* Datum
* TX: wahrscheinlichster Bereich und zentrale JONAS-Prognose
* TN: wahrscheinlichster Bereich und zentrale JONAS-Prognose

Die elf Einzelmodelle sollen in einer ergänzenden Detailansicht vergleichbar bleiben.

Stündliche Werte gehören nicht in diese Haupttabelle. Sie würden die Übersicht unnötig verlängern.

Zusätzlich sind regionale und deutschlandweite Auswertungen sowie eine Darstellung der Prognoseunsicherheit vorgesehen.

Die genaue Gewichtungslogik, die Modellgruppen und die Berechnung des wahrscheinlichsten Bereichs werden entsprechend dem aktuellen JONAS-Code festgehalten.

\---

## 8\. Automatisierung und Ablaufsteuerung

Alle automatisierten Abläufe werden über:

[`.github/workflows/`](.github/workflows/)

gesteuert.

Die Modell- und Analyseworkflows werden über externe Auslösung mittels `repository\_dispatch` sowie bei Bedarf manuell mittels `workflow\_dispatch` gestartet. GitHub-Workflows erhalten keine automatischen `schedule`-Trigger.

Wichtige Ablaufregeln:

* Die regulären Modellprognosen laufen vor den Klimaabweichungen.
* Klimaabweichungen werden erst nach Abschluss der zugehörigen Prognoseworkflows gestartet.
* IFS wird im Gesamtablauf zuletzt berücksichtigt.
* Einmalig erzeugte Stations-Gitterzuordnungen werden nicht bei jedem Prognoselauf neu erstellt.
* Live-Auswertungen und Archivpflege bleiben von der regulären Modellreihenfolge getrennt.

Die Workflows sollen reproduzierbar, möglichst kurz und ohne unnötige vollständige Datenneuberechnungen laufen.

\---

## 9\. Dashboard

Das DWD-Dashboard liegt unter:

`apps/dwd\_dashboard/`

Es gibt zwei Entwicklungsstände:

* `current/`: produktiver Stand
* `next/`: Weiterentwicklung

Die beiden Versionen bleiben getrennt, damit Änderungen an der nächsten Version nicht unbeabsichtigt den produktiven Stand beeinflussen.

Next ist aktuell noch nicht lauffähig und womöglich entfällt dieser Dashboard-Bereich komplett und wird anderweitig abgedeckt/implementiert.

\---

## 10\. Grundsätze für die Weiterentwicklung

1. **Eine zentrale Datenquelle:** Stations-, Klima-, Geometrie- und Gitterdaten werden nicht unnötig in einzelnen Modellen dupliziert.
2. **Stabile Identität:** Verknüpfungen deutscher Wetterstationen erfolgen über `station\_id`.
3. **Historie erhalten:** Prognosearchive dürfen nicht durch neue Modellläufe überschrieben werden.
4. **Keine unnötige Neuberechnung:** Einmalige Referenzdaten und Zuordnungen werden wiederverwendet.
5. **Vergleichbarkeit sicherstellen:** Modelle werden nur bei identischem Parameter, Station und Prognosetag miteinander verglichen.
6. **Unsicherheit sichtbar machen:** Eine zentrale Prognose allein reicht nicht aus; der wahrscheinlichste Bereich und die Modellstreuung müssen nachvollziehbar bleiben.
7. **Verifikation vor Optimierung:** Verbesserungen am JONAS-Modell müssen anhand historischer DWD-Messwerte überprüft werden.
8. **Bestehende Verfahren dokumentieren:** Vor Änderungen an Berechnungen müssen die tatsächlich implementierten Formeln und Sonderregeln nachvollzogen werden.

