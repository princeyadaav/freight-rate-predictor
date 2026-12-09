# Model Workflow

## 1. Model inventory

| Purpose | Model or component | Status | Where it is used |
|---|---|---|---|
| Production freight forecast | `sklearn.ensemble.GradientBoostingRegressor` | Shipped | `src/direct_forecast.py` |
| Alternative algorithm comparison | `HistGradientBoostingRegressor` | Bake-off only | `src/direct_forecast.py` |
| Alternative algorithm comparison | `xgboost.XGBRegressor` | Bake-off only | `src/direct_forecast.py` |
| Alternative algorithm comparison | `lightgbm.LGBMRegressor` | Bake-off only | `src/direct_forecast.py` |
| Alternative algorithm comparison | `catboost.CatBoostRegressor` | Bake-off only | `src/direct_forecast.py` |
| Legacy recursive forecast | `GradientBoostingRegressor` | Reference only | `src/forecasting.py` |

The API's production forecast path uses only `GradientBoostingRegressor` from the direct residual architecture.

## 2. Production model count

There are 8 routes and 6 forecast horizons:

```text
8 routes x 6 horizons = 48 trained models
```

Each model has a fixed route and horizon. Examples:

```text
model_RT-AU-01_h1.pkl  # RT-AU-01, one month ahead
model_RT-AU-01_h6.pkl  # RT-AU-01, six months ahead
```

The route IDs are:

```text
RT-AF-01  RT-AF-02
RT-AU-01  RT-AU-02
RT-ID-01  RT-ID-02
RT-RU-01  RT-US-01
```

## 3. Training workflow

```mermaid
flowchart TD
    A[SIH_Data_F.xlsx] --> C[load_all()]
    B[Global_Freight.xlsx] --> C
    C --> D[build_route_feature_table()]
    D --> E[Lagged features]
    D --> F[Momentum and volatility]
    D --> G[Lagged market drivers]
    D --> H[Seasonality and route attributes]
    E --> I[build_direct_feature_table()]
    F --> I
    G --> I
    H --> I
    I --> J[Residual target: actual future rate - current rate]
    J --> K[GradientBoostingRegressor]
    K --> L[One model per route and horizon]
    L --> M[models/direct/model_ROUTE_hH.pkl]
    K --> N[Walk-forward validation]
    N --> O[models/direct/metrics.pkl]
```

The command that starts training is:

```bash
python train_models.py
```

The implementation entry point is `train_all_direct_models()` in `src/direct_forecast.py`.

For each route and horizon, the model learns:

```text
residual = future_freight_rate - current_freight_rate
```

This is different from directly learning the future freight-rate level.

## 4. Feature workflow

The feature table is created by `build_route_feature_table()` in `src/forecasting.py` and extended by `build_direct_feature_table()` in `src/direct_forecast.py`.

Main feature groups:

- Freight-rate lags: 1, 2, 3, 6, and 12 months
- Rolling averages and volatility
- Recent and medium-term momentum
- Baltic Dry Index
- Bunker fuel price
- Capesize benchmark
- Active fleet ratio
- Brent and India crude context
- Freight versus BDI and Capesize relative-value measures
- Fleet-demand imbalance
- Month seasonality
- Route distance and bunker burn
- Lagged market-era indicators

The external market variables are lagged by one month to prevent look-ahead leakage.

## 5. Validation workflow

```mermaid
flowchart LR
    A[Historical feature table] --> B[Chronological walk-forward split]
    B --> C[Train using data available at that origin]
    C --> D[Predict future residual]
    D --> E[Add prediction to naive current-rate forecast]
    E --> F[Compare with actual rate]
    F --> G[Calculate MAPE and directional accuracy]
    F --> H[Compare against naive persistence baseline]
```

Validation is performed by `direct_backtest()`.

The production model is considered useful only when its out-of-sample MAPE is better than the naive persistence baseline:

```text
naive forecast = current known rate
```

Validation metrics are saved in:

```text
models/direct/metrics.pkl
```

These historical errors are also used to calculate forecast confidence intervals and the probability that rates increase.

## 6. Runtime prediction workflow

```mermaid
sequenceDiagram
    participant App as api.py / frontend
    participant Engine as recommendation_engine.py
    participant Forecast as direct_forecast.py
    participant Files as models/direct/
    participant Signal as market_signal.py

    App->>Engine: get_executive_recommendation(route, cargo, voyages)
    Engine->>Forecast: forecast_direct_route(route, months_ahead=6)
    Forecast->>Files: Load model_ROUTE_h1.pkl through model_ROUTE_h6.pkl
    Files-->>Forecast: Six route-specific horizon models
    Forecast->>Forecast: Predict residual for each horizon
    Forecast->>Forecast: Add residual to current rate
    Forecast->>Forecast: Build confidence intervals and increase probabilities
    Forecast-->>Engine: Forecast DataFrame
    Engine->>Signal: get_market_signal(route)
    Signal-->>Engine: BUY, WAIT, or HOLD / MONITOR
    Engine-->>App: Executive recommendation
```

The runtime function is `forecast_direct_route()` in `src/direct_forecast.py`.

Important: runtime prediction does not retrain models. It loads the saved `.pkl` files.

## 7. Optional bake-off workflow

Run:

```bash
python train_models.py --bakeoff
```

This compares five algorithms on `RT-AU-01` using a faster single-split evaluation:

```text
1. GradientBoostingRegressor
2. HistGradientBoostingRegressor
3. XGBRegressor
4. LGBMRegressor
5. CatBoostRegressor
```

The bake-off is for algorithm screening. It does not replace the shipped production model unless the candidate is selected, fully walk-forward validated, and retrained for all routes and horizons.

## 8. Legacy workflow

`src/forecasting.py` contains the previous recursive architecture:

```text
One model per route
  -> forecast one month
  -> feed prediction back as the next input
  -> repeat for later months
```

This architecture is retained for comparison and regression tests. The dashboard uses the direct per-horizon architecture from `src/direct_forecast.py` instead.

## 9. Model lifecycle summary

```text
1. Load Excel data
2. Build leakage-safe features
3. Build future residual targets
4. Train 48 GradientBoostingRegressor models
5. Run walk-forward validation
6. Save 48 model files and metrics.pkl
7. Dashboard loads the required route/horizon models
8. Forecast future freight rates
9. Generate market signal and business recommendation
```

Useful commands:

```bash
python train_models.py
python train_models.py --bakeoff
python train_models.py --business
python -m pytest tests/ -v
python api.py
cd frontend && npm run dev
```
