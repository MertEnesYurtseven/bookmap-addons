# Flow Prediction Addons

Intensity-based order flow prediction using Hawkes processes.

## bb.py — Intensity Imbalance via HawkesSumExpKern

Predicts future event counts by numerically integrating the estimated Hawkes intensity function.

### Pipeline
1. **Volume-Weighted Tick Conversion**: Converts raw events to intensity-compatible timestamps by spreading each event's volume into `sqrt(size)` micro-ticks. Large orders become bursts of closely-spaced events
2. **HawkesSumExpKern Fit**: Uses `tick.hawkes.HawkesSumExpKern` with 4 decay rates `[10.0, 1.0, 0.2, 0.1]` for multi-timescale dynamics. Fits in a background thread
3. **Intensity Integration**: After fitting, calls `estimated_intensity()` to get discretized intensity history, then numerically integrates (Riemann sum) over the future prediction window to compute expected future event counts
4. **Intensity Imbalance**: Classifies events as bullish (MB, LAB, LCA) or bearish (MS, LAS, LCB) and computes `(bull - bear) / total` expected future events
5. **Performance Tracking**: Compares direction predictions against actual price changes

### Key Parameters
```python
HAWKES_DECAYS = [10.0, 1.0, 0.2, 0.1]  # Multi-scale
PREDICTION_HORIZON_SECONDS = 2.0
FITTING_WINDOW_SECONDS = 30
```

---

## mleind.py — Conditional Intensity + Breach Projection

Combines HawkesConditionalLaw fitting with real-time intensity computation for order book pressure analysis.

### Pipeline
1. **MLE Fitting**: Fits `HawkesConditionalLaw` with non-parametric kernel estimation on 240s rolling window every 1.0s
2. **Conditional Intensity**: Computes instantaneous lambda(t) for each event type by evaluating `get_kernel_values()` for every past event within `MAX_SUPPORT` (30s)
3. **Pressure Calculation**: 
   - Bull pressure = max(MB - LAS, 0) + LCA (buys minus ask resistance + cancelled asks)
   - Bear pressure = max(MS - LAB, 0) + LCB (sells minus bid support + cancelled bids)
4. **Breached Level Counting**: Simulates how many LOB levels would be consumed by the current pressure rate
5. **Signal**: `(ask_breach - bid_breach) / BOOK_LEVELS_TO_WATCH`
6. Also plots 5 microstructure metrics from the adjacency matrix

### Key Parameters
```python
FITTING_WINDOW_SECONDS = 240    # Long window for stable kernels
MAX_SUPPORT = 30.0              # Maximum kernel lag
BOOK_LEVELS_TO_WATCH = 10
SIGNAL_SMOOTHING_PERIOD = 10    # SMA samples
```

---

## Dependencies
- `bookmap`
- `tick.hawkes` (HawkesSumExpKern, HawkesConditionalLaw)
- `numpy`

## Usage

**bb.py**: Fast intensity-based prediction with 2s horizon. Best for short-term directional signals.

**mleind.py**: Computationally heavier but provides richer output — conditional intensity, breached level projection, and microstructure metrics. Requires a 240s warmup.
