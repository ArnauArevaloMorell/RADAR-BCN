# Open data used by RADAR-BCN

Made by `python open_data.py`. Only per-barri aggregates are stored here: no addresses, coordinates, names or free
text. Raw downloads stay in `data/open_raw/` (not in git).

| File | Source | Licence |
|---|---|---|
| `iris_barri_day.csv.gz` | Ajuntament de Barcelona, Open Data BCN: *Incidències, queixes, suggeriments, consultes i agraïments* (IRIS), dataset `iris` | CC BY 4.0 |
| `hut_barri.csv` | Ajuntament de Barcelona, Open Data BCN: *Habitatges d'ús turístic*, dataset `habitatges-us-turistic` | CC BY 4.0 |
| `tourism_zones_barri.csv` | Ajuntament de Barcelona, Open Data BCN: `afectacions-turistiques` (2019 tourism intensity, 2019 HUT-related incidents), `intensitat-activitat-turistica` (2019 accommodation), `mapa-peuat`, `afectacions-turistiques-a-espais-verds` (2021). Long format per barri: share of its area in each class, area-weighted mean of numeric scores, coverage, or point counts | CC BY 4.0 |
| `poi_barri.csv` | Ajuntament de Barcelona, Open Data BCN: cultural interest points (`punts-informacio-turistica`), points per barri and category | CC BY 4.0 |
| `airbnb_barri.csv`, `airbnb_reviews_barri_month.csv` | Inside Airbnb, Barcelona (insideairbnb.com): listings snapshot and reviews | as stated on insideairbnb.com (CC BY 4.0 at the time of writing: check) |
| `open_data_report.txt` | what `open_data.py` found in each file (columns, match rates) | – |

Attribution: "Contains data from Open Data BCN (Ajuntament de Barcelona), CC BY 4.0" and "Data from Inside Airbnb".
