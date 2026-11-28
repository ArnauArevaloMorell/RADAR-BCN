# Open data used by RADAR-BCN

Made by `python open_data.py`. Only per-barri aggregates are stored here: no addresses, coordinates, names or free
text. Raw downloads stay in `data/open_raw/` (not in git).

| File | Source | Licence |
|---|---|---|
| `iris_barri_day.csv.gz` | Ajuntament de Barcelona, Open Data BCN: *Incidències, queixes, suggeriments, consultes i agraïments* (IRIS), dataset `iris` | CC BY 4.0 |
| `hut_barri.csv` | Ajuntament de Barcelona, Open Data BCN: *Habitatges d'ús turístic*, dataset `habitatges-us-turistic` | CC BY 4.0 |
| `tourism_zones_barri.csv` | Ajuntament de Barcelona, Open Data BCN: `intensitat-activitat-turistica`, `afectacions-turistiques`, `densitat-huts`, `mapa-peuat` (share of each barri's area in each zone class) | CC BY 4.0 |
| `airbnb_barri.csv`, `airbnb_reviews_barri_month.csv` | Inside Airbnb, Barcelona (insideairbnb.com): listings snapshot and reviews | as stated on insideairbnb.com (CC BY 4.0 at the time of writing: check) |
| `open_data_report.txt` | what `open_data.py` found in each file (columns, match rates) | – |

Attribution: "Contains data from Open Data BCN (Ajuntament de Barcelona), CC BY 4.0" and "Data from Inside Airbnb".
