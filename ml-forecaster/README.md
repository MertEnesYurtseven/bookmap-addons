# ML Price Efficiency Forecaster

The most sophisticated machine learning pipeline in this collection — a **two-layer architecture** that predicts future price directional consistency (efficiency) from raw order book event streams.

## forecast.py — Two-Layer ML Pipeline

### Architecture

```
Order Book Events (6 types)
        │
        ▼
┌───────────────────────────────────────┐
│  LAYER 1: DecayStateModel (x2)        │
│  ┌─────────────────────────────────┐  │
│  │ Influence Vector (18-D)         │  │
│  │ 6 event types × 3 decay rates   │  │
│  │ (β = 2.0, 1.0, 0.2)            │  │
│  │                                 │  │
│  │ Time-sampled state pairs        │  │
│  │ X = state(t), Y = state(t + h)  │  │
│  │                                 │  │
│  │ MultiOutputRegressor(Ridge)     │  │
│  │ Learns linear transition matrix │  │
│  └─────────────────────────────────┘  │
│  Horizons: 1s, 10s                    │
└───────────────────────────────────────┘
        │
        │ Extracted coefficients (1098-D)
        ▼
┌───────────────────────────────────────┐
│  LAYER 2: PriceEfficiencyForecaster   │
│  ┌─────────────────────────────────┐  │
│  │ StandardScaler                  │  │
│  │      ↓                          │  │
│  │ PCA (n_components=16)           │  │
│  │      ↓                          │  │
│  │ RandomForestRegressor           │  │
│  │ (50 trees, max_depth=10)        │  │
│  │                                 │  │
│  │ Target: Price Efficiency        │  │
│  │ = ΔPrice / Σ|price_moves|      │  │
│  └─────────────────────────────────┘  │
└───────────────────────────────────────┘
        │
        ▼
  Efficiency Forecast Indicator
```

### How it works

**Layer 1 — DecayStateModel**: Maintains an 18-dimensional influence vector where each component is the exponentially weighted sum of past events at a specific decay rate. The model samples this vector at 0.1s intervals, creates training pairs shifted by the prediction horizon (1s, 10s), and learns a linear transition matrix via `MultiOutputRegressor(Ridge)`. This is conceptually similar to learning a Hawkes process kernel but with supervised regression instead of MLE.

**Layer 2 — Price Efficiency Forecaster**: 
- Collects all Layer 1 coefficients (flattened to 1098-D) as features
- Accumulates a rolling training dataset labeled by **price efficiency** — the ratio of net price change to total absolute moves over the forecast horizon. This measures directional consistency (efficiency = 1 means monotonic movement)
- Applies `StandardScaler → PCA(16) → RandomForestRegressor(50 estimators)`
- Predicts future price efficiency and plots as a bottom-panel indicator

### Key Insight

The price efficiency target is novel. Instead of predicting price direction or magnitude directly, it predicts **directional consistency** — whether price moves will be "efficient" (trending) or "choppy" (reversing). An efficiency score near +1 indicates strong trending, near 0 indicates noise.

### Parameters

```python
# Layer 1
ROLLING_WINDOW_SECONDS = 60
BETA_DECAYS = [2.0, 1.0, 0.2]    # 0.5s, 1s, 5s mean lifetimes
PREDICTION_HORIZONS = [1.0, 10.0]

# Layer 2
FORECASTER_WINDOW_SECONDS = 480    # 8 min training history
FORECASTER_PREDICTION_HORIZON = 5.0
PCA_COMPONENTS = 16
```

### Dependencies
`bookmap`, `numpy`, `sklearn` (Ridge, MultiOutputRegressor, RandomForestRegressor, PCA, StandardScaler, Pipeline)

### Usage

Load `forecast.py` in Bookmap. The Efficiency Forecast indicator appears as a bottom panel. Values above 0 suggest trending conditions; near 0 suggests mean-reverting/choppy conditions. The model requires several minutes of data before producing predictions (both layers must fit).
