# MOSMIX-Meteogramme

Die MOSMIX-Meteogramme stellen die Wetterentwicklung einer Station
übersichtlich und mit zusätzlichen Vorhersageinformationen dar. Neben
den klassischen Messgrößen werden Wetterzustände, Wahrscheinlichkeiten
und mögliche Wettergefahren ausgewertet.

## Neuerungen und Verbesserungen

### Zusätzliche Vorhersageinformationen

-   **Relative Sonnenscheindauer (SSD):** Zusätzlich zur absoluten
    Sonnenscheindauer wird der prozentuale Anteil der möglichen
    Sonnenscheindauer für den jeweiligen 24-Stunden-Zeitraum
    berücksichtigt. Dadurch lässt sich besser einschätzen, wie sonnig
    ein Tag voraussichtlich wird.
-   **Niederschlagswahrscheinlichkeit (RR):** Neben der erwarteten
    Niederschlagsmenge wird die Niederschlagswahrscheinlichkeit für den
    jeweiligen 24-Stunden-Zeitraum dargestellt. Regenmenge und
    Eintrittswahrscheinlichkeit lassen sich damit getrennt beurteilen.
-   **Gewitterwahrscheinlichkeit:** Die stündliche
    Gewitterwahrscheinlichkeit wird zur Erkennung und Darstellung von
    Gewitterereignissen herangezogen.
-   **Wahrscheinlichkeit für gefrierenden Niederschlag:** Die
    MOSMIX-Wahrscheinlichkeit ergänzt die Auswertung der Wettercodes.
-   **Weitere Wetterinformationen:** Bewölkung, Sichtweite und bodennahe
    Temperatur werden zusätzlich ausgewertet. Das unterstützt
    insbesondere die Erkennung von Nebel und gefrierendem Niederschlag.

### Wetterverlauf und Niederschlagsdarstellung

-   Drei Wettersymbole pro lokalem Tag (04:00, 12:00 und 20:00 Uhr)
    zeigen den erwarteten Wettercharakter im Tagesverlauf.
-   Tag- und Nachtsymbole werden unterschieden.
-   Regen, Schnee, Schneeregen und gefrierender Niederschlag erhalten
    unterschiedliche Darstellungen.
-   Die Niederschlagsphasen werden farblich getrennt. Dadurch ist neben
    der erwarteten Menge auch die Niederschlagsart besser erkennbar.
-   Wettersymbole und Warnpiktogramme werden als Vektorgrafiken
    eingebettet.

### Wettergefahren und Warnhinweise

Sieben Gefahrenarten werden anhand der MOSMIX-Vorhersagen ausgewertet:

-   Hitze
-   Frost
-   Wind
-   Starkregen
-   Schnee
-   Glätte beziehungsweise gefrierender Niederschlag
-   Gewitter

Für Hitze, Frost, Wind, Starkregen, Schnee und Glätte gibt es drei
Warnstufen: **Markant**, **Heftig** und **Extrem**. Die Grenzwerte sind
nachfolgend aufgeführt. Ein Grenzwert muss jeweils strikt überschritten
beziehungsweise unterschritten werden.

#### Hitze, Frost, Wind und Schnee

  -----------------------------------------------------------------------------
  Wettergefahr und                  Markant            Heftig            Extrem
  Messgröße                                                   
  ----------------------- ----------------- ----------------- -----------------
  Hitze --                       über 32 °C        über 35 °C        über 38 °C
  Tageshöchsttemperatur                                       

  Frost --                     unter −10 °C      unter −15 °C      unter −20 °C
  Tagestiefsttemperatur                                       

  Wind -- Böenspitzen          über 80 km/h     über 100 km/h     über 120 km/h

  Schnee -- Niederschlag         über 10 mm        über 20 mm        über 30 mm
  als Wasseräquivalent                                        
  -----------------------------------------------------------------------------

Die Schneemengen beziehen sich auf das Wasseräquivalent des als Schnee
klassifizierten Niederschlags, nicht auf die Neuschneehöhe in
Zentimetern.

#### Starkregen

Für Starkregen werden unterschiedliche Niederschlagszeiträume
betrachtet:

  Zeitraum          Markant       Heftig        Extrem
  ------------ ------------ ------------ -------------
  1 Stunde       über 15 mm   über 30 mm    über 40 mm
  6 Stunden      über 20 mm   über 35 mm    über 60 mm
  24 Stunden     über 30 mm   über 50 mm    über 75 mm
  48 Stunden     über 40 mm   über 60 mm    über 90 mm
  72 Stunden     über 60 mm   über 90 mm   über 120 mm

Die 6-, 48- und 72-Stunden-Werte werden nur anhand vollständiger
rollierender Zeitfenster ausgewertet.

#### Glätte und gefrierender Niederschlag

Für Glätte werden Niederschlagsart beziehungsweise Wahrscheinlichkeit
für gefrierenden Niederschlag **und** bodennahe Temperatur gemeinsam
berücksichtigt. Die Temperatur muss höchstens **+0,5 °C** betragen.

  -----------------------------------------------------------------------
  Warnstufe                           Auslösekriterium bei höchstens +0,5
                                      °C
  ----------------------------------- -----------------------------------
  **Markant**                         MOSMIX-Wettercode 56, 57, 66 oder
                                      67 **oder** mindestens 30 %
                                      Wahrscheinlichkeit für gefrierenden
                                      Niederschlag

  **Heftig**                          MOSMIX-Wettercode 57 oder 67
                                      **oder** mindestens 50 %
                                      Wahrscheinlichkeit für gefrierenden
                                      Niederschlag

  **Extrem**                          Wettercode 57 oder 67 mit
                                      mindestens 2,5 mm
                                      Flüssigniederschlag innerhalb von 6
                                      Stunden **oder** mindestens 70 %
                                      Wahrscheinlichkeit für gefrierenden
                                      Niederschlag mit mindestens 1,0 mm
                                      Flüssigniederschlag innerhalb von 6
                                      Stunden
  -----------------------------------------------------------------------

Auch für die Stufe „Extrem" muss die Temperaturbedingung von höchstens
+0,5 °C erfüllt sein. Für die zusätzliche Flüssigmenge werden nur
Zeitintervalle berücksichtigt, in denen gefrierender Niederschlag
signalisiert wird. Als bodennaher Temperaturwert wird bevorzugt die
Temperatur in 5 cm Höhe verwendet; falls sie fehlt, dient die
Lufttemperatur als Ersatz.

#### Gewitter

Gewitterereignisse werden ab einer vorhergesagten
Gewitterwahrscheinlichkeit von **20 %** angezeigt. Ein explizites
Gewittersignal in der Wettervorhersage wird ebenfalls berücksichtigt.
Bei einem zusammenhängenden Ereignis wird die höchste verfügbare
Wahrscheinlichkeit herangezogen.

### Darstellung und Zusammenfassung der Warnereignisse

-   Zeitlich zusammenhängende oder nahe beieinanderliegende Warnsignale
    werden zu Ereignissen zusammengefasst.
-   Innerhalb eines Ereignisses wird die jeweils höchste erreichte
    Warnstufe dargestellt.
-   Der Warnbereich passt sich der Zahl der tatsächlich vorhandenen
    Ereignisse an; nicht benötigte Zeilen entfallen.
-   Wenn im Prognosezeitraum keine entsprechenden Gefahren erkannt
    werden, wird dies ausdrücklich angezeigt.

## Technische und gestalterische Verbesserungen

-   **SVG statt Rastergrafik:** Die Meteogramme werden als skalierbare
    Vektorgrafiken ausgegeben. Das Ausgabeformat bleibt unverändert bei
    **1046 × 714 Pixeln**. Texte, Linien und Symbole bleiben auch beim
    Vergrößern scharf.
-   **Verbesserte Fehlerbehandlung:** Fehler einzelner Stationen werden
    protokolliert, ohne die Verarbeitung der übrigen Stationen
    abzubrechen. Treten Fehler auf, wird der Gesamtlauf am Ende dennoch
    als fehlgeschlagen gekennzeichnet.

## Hinweise zur Interpretation

Die dargestellten Wettergefahren sind **automatisch aus den verfügbaren
MOSMIX-Vorhersagedaten abgeleitete Hinweise**. Sie sind keine amtlichen
DWD-Warnungen und können von späteren Vorhersagen oder tatsächlichen
Entwicklungen abweichen.

Die Warnstufen ergeben sich aus den oben aufgeführten Schwellenwerten.
Bei Hitze, Frost, Wind und Niederschlagsmengen muss der jeweilige
Grenzwert strikt über- beziehungsweise unterschritten werden. Bei Glätte
müssen zusätzlich die Temperatur- und Niederschlagsbedingungen erfüllt
sein.

Die Anzeige von Wahrscheinlichkeiten beschreibt die vom Modell
berechnete Eintrittswahrscheinlichkeit. Sie ist von der vorhergesagten
Niederschlagsmenge beziehungsweise Sonnenscheindauer zu unterscheiden.
