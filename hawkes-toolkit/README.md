# Hawkes Toolkit

Two complementary approaches to multivariate Hawkes process estimation for real-time order flow analysis.

## hawkesmetric2 — Learned Decay + 32-State Rule Engine

Fits a multivariate Hawkes model where **decay rates are learned per event type** via grid search with Ridge regression, rather than being pre-specified. Features a 32-state rule-based trading engine.

### How it works
1. Captures 6 event types (market buy/sell, limit add/cancel bid/ask) from LOB diffs + trades
2. Maintains a maintained LOB copy via `_apply_market_order`
3. **Decay learning**: For each event type, performs grid search over `[0.1, 0.5, 1.0, 5.0, 10.0]` decays on a temporal train/validation split, selecting the decay that maximizes Ridge R²
4. Fits final Ridge models using source-specific per-event-type decays on 10ms aggregated log-transformed volumes
5. Derives 5 normalized microstructure metrics from coefficient ratios: Momentum, Reactivity, Limit Support, Path of Least Resistance, Spoofing Imbalance
6. Discretizes metrics into +1/-1 states and looks up trading decision in a 32-rule dictionary (16 bullish + 16 bearish momentum regimes)
7. Tracks live performance score (running accuracy of directional predictions)

### Key Parameters
```python
ROLLING_WINDOW_SECONDS = 120    # 2-minute fitting window
MODEL_AGGREGATION_FREQ = '10ms' # Aggregation granularity
```

### Dependencies
`bookmap`, `numpy`, `pandas`, `scipy`, `sklearn`

---

## hawkesmetric3 — Numba-Accelerated MLE

Full Maximum Likelihood Estimation of a **marked** multivariate Hawkes process, implemented from scratch with a Numba-JIT O(N) algorithm.

### How it works
1. **Efficient O(N) MLE**: Uses recursive sums (`g`, `G`, `H`) to compute log-likelihood and its analytical gradient in a single pass through events
2. **Numba JIT**: The entire objective+gradient function is `@nb.njit` compiled for performance
3. **L-BFGS-B optimization**: Warm-starting from previous parameters, uses bounded `scipy.optimize.minimize`
4. **Mark-aware**: Uses `log1p(size)` as marks, making the Hawkes process sensitive to order size
5. Extracts 5 microstructure metrics from the fitted alpha matrix (influence of source → target)
6. Generates a Vote signal based on metric polarity

### Key Parameters
```python
ROLLING_WINDOW_SECONDS = 60     # Fitting window
REFIT_INTERVAL_SECONDS = 0.5    # Model refresh rate
```

### Dependencies
`bookmap`, `numpy`, `numba`, `scipy.optimize`

---

## Usage

1. Open Bookmap
2. Load `hawkesmetric2.py` or `hawkesmetric3.py` as a Python addon
3. Adjust `ROLLING_WINDOW_SECONDS` and `REFIT_INTERVAL_SECONDS` for your instrument
4. For `hawkesmetric2.py`, the first fit takes longer due to grid search (6 types × 5 decays × Ridge fit)

## Architecture Pattern

```
LOB updates + Trades → Event Queue → Model Fit (threaded) → Coefficient Matrix
                                                            ↓
                                                  Metric Derivation
                                                            ↓
                                                  Signal Generation
                                                            ↓
                                                  Bookmap Indicators
```
