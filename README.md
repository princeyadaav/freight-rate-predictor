# Maritime Freight AI

Freight-rate forecasting and charter decision support for dry-bulk routes serving India's East Coast. The project combines monthly freight forecasts with market-timing signals, vessel/port screening, and estimated charter-cost comparisons. It is decision support, not a charter execution system or a guarantee of savings.

## What is in this repository

```text
api.py                         Flask JSON API and built-frontend server
train_models.py                Production model training and validation entry point
src/
  data_loader.py               Workbook loading and normalization
  forecasting.py               Legacy recursive forecast (comparison/regression tests)
  direct_forecast.py            Production per-route, per-horizon residual models
  market_signal.py              Transparent FIX NOW / WAIT / MONITOR rule
  vessel_port.py                Vessel-class/port constraint screening
  optimizer.py                  Freight, tariff estimate, and charter comparisons
  recommendation_engine.py     Consolidated recommendation
frontend/                       Active React + Vite web application
tests/test_pipeline.py          Pipeline, production model, and API validation tests
data/                            Source Excel workbooks
models/direct/                   Production models and walk-forward metrics
```

The active client is `frontend/`. It calls the Flask API; forecast and business logic remain in Python. Root-level `main.jsx`, `MaritimeAI.jsx`, `index.html`, and `package.json` are a separate older mock-data prototype and are not used by `frontend/`. They are intentionally retained.

There is no `app.py` or Streamlit dashboard in the current project. `frontend/README.md` contains the web-client-specific run instructions.

## Requirements and setup

The verified environment was Python 3.13.5, Node.js 25.4.0, and npm 11.7.0. The Python dependencies are pinned in `requirements.txt`; the active frontend lockfile is `frontend/package-lock.json`. Other runtime versions were not tested in this audit.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests/ -v
```

The shipped `models/direct/` directory should contain 48 model files (8 routes × 6 horizons) plus `metrics.pkl`. The tests verify artifact loading. To rebuild the models using the supplied workbooks:

```bash
python train_models.py
```

This trains the direct production models and recomputes their walk-forward metrics. Training may take several minutes. Other supported modes are:

```bash
python train_models.py --bakeoff
python train_models.py --business
python train_models.py --legacy-experiment
```

Run the API and frontend in separate terminals for development:

```bash
python api.py
```

```bash
cd frontend
npm ci
npm run dev
```

Open the Vite URL (normally `http://localhost:5173`). The Vite proxy forwards `/api/*` to `http://127.0.0.1:5000`. If port 5000 is already occupied, use matching alternate ports:

```bash
PORT=5001 python api.py
```

```bash
cd frontend
API_PROXY_TARGET=http://127.0.0.1:5001 npm run dev
```

The Flask process also serves the built frontend. To build and run the combined app:

```bash
cd frontend && npm ci && npm run build
cd ..
python api.py
```

Then open `http://localhost:5000`. A container image can be built and run with:

```bash
docker build -t maritime-freight-ai .
docker run --rm -p 5000:5000 maritime-freight-ai
```

The Dockerfile is configured for this flow, but the image could not be built in this environment because the Docker daemon was not running.

## Forecasting and validation

The production implementation is `src/direct_forecast.py`: it trains a `GradientBoostingRegressor` for every route and horizon 1–6. Each model predicts the difference between the future freight rate and the latest known rate. The six horizons are predicted independently; the earlier recursive implementation in `src/forecasting.py` is retained for comparison and is not the production forecasting path.

Features include route-rate lags and rolling statistics, momentum and volatility, seasonality, lagged BDI/bunker/Capesize/fleet series, crude context, route distance, and bunker burn. External market drivers are lagged to avoid using same-month information that would not be known at prediction time.

Validation uses chronological walk-forward predictions and compares the model with naive persistence. For horizon `h`, the training sample only includes outcomes available by that simulated forecast origin. Metrics are stored in `models/direct/metrics.pkl`; the tests guard the temporal cutoff and verify that all saved models load.

### Verified model performance

After retraining with the corrected horizon cutoff, the saved walk-forward metrics contain **1,176 out-of-sample predictions** (147 per route). Mean route-level model-only MAPE is **3.70%**, compared with **3.76%** for naive persistence: a **1.63% relative improvement** in the mean route-level MAPE (0.06 percentage points). The model-only MAPE is lower than naive on all 8 routes. These metrics were regenerated from the supplied workbooks with the pinned Python dependencies; `python train_models.py` recomputes them.

> **Do not treat a lower MAPE as proof that the FIX NOW / WAIT business rule saves money.** Its historical decision sample is small. Dollar figures in the UI are forecast-based estimates, not guaranteed or validated savings.

The latest `python train_models.py --business` run did **not** show savings versus always chartering at today's spot rate: the reported result was about **-0.28% per voyage on each route**. This rule-level result is based on a small, noisy set of timing decisions and is not a validated financial outcome.

## API

All endpoints are `GET` routes under `/api/`:

| Endpoint | Purpose |
|---|---|
| `/api/health` | API status and presence of all expected model files |
| `/api/meta` | Route, vessel-class, port, and company dropdown data |
| `/api/forecast` | Recent route history and 1–6 month forecast |
| `/api/signal` | Timing signal for one route |
| `/api/all-signals` | Timing signals for all routes |
| `/api/vessel-port` | Vessel/port compatibility check |
| `/api/port-vessel-matrix` | All vessel-class checks for a port |
| `/api/cost` | Forecast spot freight vs. time-charter estimate |
| `/api/recommend-vessel` | Vessel-class screening for a route |
| `/api/voyage-plan` | Forecast monthly freight plan with an assumed COA discount |
| `/api/global-market` | Recent BDI, Capesize, and bunker series |
| `/api/executive-recommendation` | Forecast, signal, vessel/contract comparisons, risk notes, and SHAP drivers |
| `/api/scenario` | What-If scenario summary |

Query ranges and exact response fields are enforced in `api.py`; forecast horizons and voyage counts are each limited to 1–6, and cargo quantities must be finite and positive. Invalid values return a JSON error response with HTTP 400. Missing models return HTTP 503; unexpected server errors return JSON with HTTP 500. `/api/health` verifies that the expected model files are present; run the tests to verify they deserialize in the current Python environment.

## Cost scope and assumptions

- Spot comparison = sum of forecast freight rate × cargo quantity.
- Time-charter comparison = selected realized USD/day rate × route transit days (plus the configured buffer).
- Multi-voyage planning applies a configurable 4% COA volume-discount assumption by default; it is not estimated from the workbooks.
- `total_logistics_cost()` adds its tariff estimate to a freight charge. Percentage tariff entries are applied to that freight charge and flat Rs./MT values use the fixed `INR_PER_USD` assumption. This is not a full customs assessment or total landed cost.
- The cost comparisons exclude bunker fuel, port dues, taxes (except the tariff estimate in `total_logistics_cost()`), and other voyage expenses. Port dues are listed by GRT, but vessel GRT and port-stay duration are not supplied as model inputs. Vessel-class recommendation cost values are therefore not vessel-specific.

The UI labels these amounts as estimates and shows the exclusions. Do not present modelled differences as guaranteed savings.

## Data and limitations

- `data/SIH_Data_F.xlsx` supplies route freight history, port constraints, fleet/time-charter rates, tariff reference rows, and crude/bunker context.
- `data/Global_Freight.xlsx` supplies daily market series, market-cycle labels, and company profiles.
- There are 8 routes: `RT-AF-01`, `RT-AF-02`, `RT-AU-01`, `RT-AU-02`, `RT-ID-01`, `RT-ID-02`, `RT-RU-01`, and `RT-US-01`.
- Vessel dimensions are class-level reference values, not verified dimensions for an individual ship. Compatibility is a screening check.
- Port congestion is a heuristic based on static berth, discharge-rate, and tidal-range data; it is not live congestion or waiting-time information.
- The supplied workbooks do not provide live FX, AIS positions, weather/cyclone or geopolitical disruption data, real-time port congestion, or several commodity/import-demand indicators. The project does not fabricate these inputs.
- Historical signals and forecasts describe the supplied data; they are not current market feeds unless the source workbooks have been refreshed.

## Frontend sections

The `frontend/` application includes Dashboard, Forecast, Recommendation, Vessel & Port, Cost, Voyage Planner, Market, Route Suggestions, Cargo Categories, Ship Suggestions, and a What-If scenario panel. Each data-backed section has loading and error UI; its API calls are defined in `frontend/src/api.js`.

Build the frontend independently with:

```bash
cd frontend
npm ci
npm run build
```

The generated assets are written to `frontend/dist/`; `api.py` serves those assets when the build exists.
