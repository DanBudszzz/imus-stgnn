# Data

| Folder | What it is | Real? |
|---|---|---|
| `chicago/daily_counts.csv.gz` | Theft, burglary, robbery and motor vehicle theft reports per community area per day, 2018 to 2025 | Yes |
| `chicago/areas.geojson` | The 77 community areas, simplified | Yes |
| `imus/barangays.geojson` | The 97 barangays of Imus, with PSGC codes | Yes |
| `imus/SYNTHETIC_incidents.csv` | 32,422 generated incident rows, 2022 to 2025 | **No** |
| `*/result.json` | Saved forecasts, so the dashboard opens already trained | Model output |

`python scripts/prepare_data.py` rebuilds all four from their sources. Chicago revises old records, so a
fresh download can differ slightly from the copy here.

## Sources

- **Chicago incidents:** [Crimes, 2001 to Present](https://data.cityofchicago.org/d/ijzp-q8t2), Chicago Police
  Department, City of Chicago Data Portal. Downloaded December 2026 as daily totals per area; no incident-level rows
  were downloaded. Records with no community area are left out (125 daily rows). The city states that it does not
  guarantee the data's accuracy, completeness or timeliness.
- **Chicago areas:** [community area boundaries](https://data.cityofchicago.org/d/igwz-8jzy), same portal.
- **Imus barangays:** [faeldon/philippines-json-maps](https://github.com/faeldon/philippines-json-maps) (MIT), release
  1.1.1, PSGC 2026 Q3.

## The synthetic Imus records

No barangay-level crime records for Imus were found in public sources, so the demo needs stand-ins. They come from
`backend/stgnn/simulate.py`: random base levels, a mild yearly cycle, week-to-week memory, and some spread to
neighbouring barangays. The random numbers have no link to any real barangay. **Do not cite, map or publish them as
findings about Imus.**

Because spread between neighbours was built into these records, a graph model has an advantage on them by design. Their
accuracy scores show that the pipeline works, and nothing about how it would do on real Imus records.

## Using authorized Imus records

Open **Add data** in the dashboard and choose the records CSV and `imus/barangays.geojson`. Use `psgc` as the unique code
and `name` as the name to show. Records need a date, plus either a barangay (name or PSGC code) or a latitude and
longitude. Columns you do not choose are never read into the dataset. `storage/` is git-ignored; keep it that way.
