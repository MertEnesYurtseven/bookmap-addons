# Marked Hawkes Signal Engine

A sophisticated trading signal system built on marked multivariate Hawkes processes using `tick.hawkes.HawkesConditionalLaw` for non-parametric kernel estimation.

## rhmMarked — Non-Linear Interaction Signal Model

The largest and most architecturally complex addon in this collection (585 lines).

### Core Pipeline

1. **Event Capture**: Tracks only the top 10 LOB levels to filter noise, uses `on_depth` diff detection for limit add/cancel events
2. **Kernel Estimation**: Re-fits `HawkesConditionalLaw` every 0.2s on a 30s rolling window, using `incremental_fit` with Gaussian quadrature for non-parametric kernel recovery
3. **4-Metric Derivation**:
   - **Momentum**: (MB→MB - MS→MS) / (MB→MB + MS→MS) from adjacency matrix
   - **Limit Momentum**: Composite of Limit Support + Path of Least Resistance
   - **Baseline Momentum**: Bias ratio from baseline intensities (MB vs MS)
   - **Baseline Limit Momentum**: Bias ratio from baseline for limit order components
4. **SMA Smoothing**: All 4 metrics are smoothed via 10-sample moving average
5. **Non-Linear Interaction Model** (`get_interaction_signal`):
   - Separately processes taker (market order) and maker (limit order) pairs
   - For each pair: applies exponent rules based on whether baseline and excitation agree or diverge
   - Bullish confirmation: `(1 + b)^(1 + e)` — amplifies
   - Bearish absorption: `-abs(b-1)^(-e)` — suppresses
   - Final signal = taker_interaction + maker_interaction

### Trading Logic
- **Entries**: Signal polarity + SMA crossover confirmation (long when mid > SMA, short when mid < SMA)
- **Exits**: SMA crossover stop (flatten long if mid crosses below SMA, flatten short if above)
- Order size: 10 units, taker fee: 0.04%

### Key Parameters
```python
FITTING_WINDOW_SECONDS = 30
REFIT_INTERVAL_SECONDS = 0.2
BOOK_LEVELS_TO_WATCH = 10
N_QUAD = 10              # Gaussian quadrature nodes
MAX_SUPPORT = 10.0       # Maximum kernel lag (seconds)
```

---

## rhmMarkedRegression — ML-Hawkes Hybrid

Extends `rhmMarked` by adding a supervised regression layer on top of the Hawkes-derived features.

### What it adds
1. **Feature Buffer**: Collects the 4 SMA-smoothed Hawkes metrics every 0.1s along with the current mid-price
2. **Temporal Alignment**: After `FORECAST_HORIZON_SECONDS` elapses for each sample, computes the actual price change and stores (features, target) pairs
3. **Regression Training**: Fits `LinearRegression` (or `RandomForestRegressor`) on the labeled dataset to predict future price change from Hawkes features
4. **Forecast Indicator**: Plots predicted future price as a line on the primary chart

### Key Parameters
```python
REGRESSION_WINDOW_SECONDS = 900    # 15 minutes of training data
FORECAST_HORIZON_SECONDS = 0.1     # Predict 100ms ahead
TRAINING_SAMPLE_INTERVAL = 0.1     # Sample every 100ms
```

---

## Dependencies
- `bookmap`
- `tick.hawkes.HawkesConditionalLaw`
- `numpy`, `scipy`
- `sklearn` (LinearRegression, RandomForest — `rhmMarkedRegression` only)

## Usage

Load `rhmMarked.py` for the non-linear interaction signal model with trading. Load `rhmMarkedRegression.py` for the ML-extended version with price prediction.
