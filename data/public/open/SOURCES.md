# Open data used by RADAR-BCN

Made by `python -m data_prep.open_data`. Only per-barri aggregates are stored here: no addresses, coordinates, names or free
text. Raw downloads stay in `data/open_raw/` (not in git).

| File | Source | Licence |
|---|---|---|
| `iris_barri_day.csv.gz` | Ajuntament de Barcelona, Open Data BCN: *Incidències, queixes, suggeriments, consultes i agraïments* (IRIS), dataset `iris`; requests per barri, day, type and area | CC BY 4.0 |
| `open_data_report.txt` | what `data_prep/open_data.py` found in each IRIS file (columns, match rates) | – |

Attribution: "Contains data from Open Data BCN (Ajuntament de Barcelona), CC BY 4.0".
