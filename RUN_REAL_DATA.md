# Run on the real Telefónica data: which visitors count?

Goal: settle Pol's open question with the real data. His first run found Easter and summer **below** ordinary days
for the city, which points at Regional day visitors (mostly commuters) swamping the measure. `run_decision.py`
runs the critical-periods analysis under the four visitor definitions and applies criteria that were fixed in
`decision_criteria.json` on 28/11/2026, **before** any real run.

Everything runs on your laptop. Nothing confidential leaves it, and nothing in `data/telefonica/` or `outputs/real/`
can be committed (`.gitignore` and `test_confidentiality.py`).

## 0 · Get the current code (history was rewritten on 28/11)

`main` is now the only branch. If you cloned before 28/11, start clean:

```
git fetch origin
git checkout main
git reset --hard origin/main
```

(or delete the folder and clone again). Do **not** push an old branch: it would bring back removed files.

## 1 · Python packages (once)

```
pip install pandas numpy scipy scikit-learn matplotlib geopandas shapely pyogrio pytest
```

## 2 · Put the data in place

| File | Where it comes from |
|---|---|
| `data/telefonica/output_limite_legal_turismo_v2.zip` | the tourism zip from the team Drive, copied as is |
| `data/telefonica/mobility_monthly_od_codemap.csv` | written in Iteration 2 by `aggregate_mobility.py`. Whoever ran it has it; otherwise: `python aggregate_mobility.py PATH_TO_MOBILITY --out data/telefonica/mobility_monthly_od.csv` (a few minutes) |

Check:

```
python run_decision.py --check
```

It prints what is missing and the command that makes it. It reads file names only.

## 3 · Optional: confirm the code works on your machine (~2 min)

```
python -m pytest -q
```

## 4 · The run

```
python run_decision.py
```

About four times the time of one `run_periods.py` run. If it stops half way, `python run_decision.py --reuse`
keeps the finished definitions.

## 5 · Read the result

Open `outputs/real/decision/DECISION_SHEET.md`. It has:

- **Decision**: the first definition, in the fixed order `no_regional → overnight → international → all`, that passes all three criteria, or "none".
- **C1 tourist peaks**: are Easter and summer above ordinary days for the city (2023–2024)?
- **C2 events**: does Primavera Sound show up in el Besòs i el Maresme, and the Festa de Gràcia in la Vila de Gràcia (top 5 of 73)?
- **C3 data**: how many barri-days survive suppression of cells under 15 (smaller groups such as international-only lose more).
- **Who is in the city**: the Regional share in each window, which tests Pol's explanation.
- **2025 signal check**, reported for every definition and **not used to choose**.

The sheet holds percentages, ranks and hit counts only. It is still derived from confidential data: share it
within the team as agreed (risk R10).

## 6 · After the decision

1. Record the chosen definition (or "none") and the date in the Follow-up Register.
2. Set `"visitors"` in `periods_config.json` to it, so every later run uses the same definition.
3. If the decision is "none", the sheet goes to the mentor as is: it shows exactly where each definition fails.

Do not edit `decision_criteria.json` after reading a real result. If the team agrees a change, record it in the
Follow-up Register first; the sheet flags a criteria file that differs from the committed one.
