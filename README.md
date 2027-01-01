# French electricity demand forecast

[![CI](https://github.com/aarjunvarma/french-electricity-demand-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/aarjunvarma/french-electricity-demand-forecast/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Forecasts France's national electricity demand for the next 24 hours from public RTE data, and serves the forecast in a web app.

**[Open the live app](https://french-demand-forecast.streamlit.app)**

![The app: measured demand and the next 24 hours](docs/app.jpg)

## Results

Tested on 8,739 hours of 2026 that were not used for training or for choosing settings.

| Forecast | Mean absolute error (MW) | Mean absolute percentage error |
|---|---:|---:|
| Baseline: same hour one week earlier | 3,395 | 6.41% |
| **This model** | **1,462** | **2.73%** |
| RTE day-ahead forecast (benchmark) | 1,311 | 2.59% |

The model cuts the baseline's error by more than half. RTE's own forecast is still better.

## Daily scoreboard: this model against RTE

Each evening a [scheduled job](.github/workflows/scoreboard.yml) forecasts the next day and saves it, with RTE's day-ahead forecast, on the [`scoreboard-data`](https://github.com/aarjunvarma/french-electricity-demand-forecast/tree/scoreboard-data) branch. The commit time shows it was made before the day began. Once the day's demand is published, the forecast with the lower mean absolute percentage error wins. Days with no forecast are shown as missed.

The evening forecast uses a second model, because the last hours of the day are not measured yet. It sees demand up to 19:00 Paris time the day before, and is trained the same way. Backtest on 363 days of 2026, which were not used for training:

| | This model | RTE |
|---|---:|---:|
| Average daily error | 2.90% | 2.59% |
| Days closer to actual demand (1 tie) | 200 | 162 |

RTE is more accurate on average, while this model is closer on more days: its bad days are worse. RTE may also make its forecast earlier in the day, with older data, so the day count flatters this model.

Scores use the demand published when the day is first complete. GitHub switches off scheduled jobs in a public repository after 60 days without activity.

## Pipeline

```mermaid
flowchart LR
    A[ODRE open data<br/>eCO2mix] --> B[(PostgreSQL<br/>hourly view)]
    B --> C[Calendar and<br/>lag features]
    C --> D[Gradient boosting<br/>scikit-learn]
    D --> E[Saved model]
    E --> F[Streamlit app]
    A -. live readings .-> F
```

## Method

- **Horizon:** every forecast uses only demand measured at least 24 hours before the target hour. A test enforces this.
- **Features:** Paris hour, weekday, day of year, French public holidays, demand 24, 48 and 168 hours earlier, and rolling means.
- **Split by time:** train to June 2025, choose settings on July to December 2025, retrain on both, test once on 2026.
- **Data problems handled:** older files have 30-minute readings and recent ones 15-minute readings; the source repeats 8 timestamps at the spring clock change; 4 hours are missing, one at each autumn clock change.
- **Fallback:** if the live data site is unavailable, the app uses a saved snapshot and says so.

## Project structure

```
demand_forecast/   features, training, live data and the scoreboard
app.py             Streamlit app
sql/               schema and analysis queries
scripts/           data download
tests/             feature and app tests
model/             trained model, metrics and snapshot
```

## Quickstart

Needs Python 3.13. The trained model is included, so the app runs without a database.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or with Docker:

```bash
docker build -t demand-forecast .
docker run -p 8501:8501 demand-forecast
```

## Retrain from scratch

Needs Docker Desktop. The download script is PowerShell.

```powershell
.\scripts\get_data.ps1
docker compose up -d
docker compose exec db psql -U postgres -d power -v ON_ERROR_STOP=1 -f /sql/schema.sql
python -m demand_forecast.train
```

The questions in `sql/queries.sql` run the same way, with `-f /sql/queries.sql`.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
python -m unittest -v
```

## Limitations and next steps

- No weather inputs, although temperature drives French demand. This is the next improvement.
- RTE publishes its day-ahead forecast on its own schedule, so that comparison is not exactly like for like.
- Recent RTE readings are provisional and can be corrected later.
- The model is not retrained automatically.

## Data and credits

Data: [eCO2mix](https://odre.opendatasoft.com/) by RTE, from the ODRE open data site, under the [Licence Ouverte v2.0 (Etalab)](https://www.etalab.gouv.fr/wp-content/uploads/2017/04/ETALAB-Licence-Ouverte-v2.0.pdf). `model/snapshot.csv` is a 30-day extract of it. The MIT licence covers the code only.
