# Zentrale Referenzdaten

Deutsche Stationsidentität ist ausschließlich die fünfstellige DWD-`station_id`. `mosmix_code` ist ein veränderliches Stationsmerkmal und darf nicht als Join-Schlüssel dienen.

- `germany/stations.csv`: einzige deutsche Stationsliste.
- `station_grids/*.csv`: einmalig erzeugte Modellgitter; Join über `station_id`.
- `germany/gadm41_DEU_1.json`: gemeinsame Deutschlandgeometrie.
- `climate/mittelwerte.csv`: Klimanormalwerte für alle Modelle.
- `climate/mittelwerte_stationen.csv`: stationsbezogene MOSMIX-Meteogrammnormalwerte.
