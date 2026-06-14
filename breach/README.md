# Order Book Breach Probability

Real-time estimation of the probability that future order flow will breach the current order book depth, using marked Hawkes processes and Monte Carlo simulation.

## breach.py — Single-Variate Marked Hawkes MLE

Estimates breach probability using a single-variate marked Hawkes model per side (buys and sells independently).

### Pipeline
1. **Depth Adjustment**: Calculates effective depth = raw depth - cancellations + reposts (rolling means)
2. **Marked Hawkes MLE**: Fits mu, alpha, beta per side using `scipy.optimize.minimize(L-BFGS-B)` with a custom marked log-likelihood that incorporates event sizes into both the intensity and the integral term
3. **Branching Process Simulation**: Uses a closed-form branching approximation — computes expected descendants from past events via Poisson sampling, then applies a branching multiplier to estimate cascading effects
4. **Breach Probability**: Runs 500 simulations, counts fraction where simulated volume exceeds adjusted depth

### Key Parameters
```python
SIMULATION_COUNT = 500
PREDICTION_HORIZON_S = 0.5
HAWKES_PARAM_WINDOW_S = 10.0
```

---

## breachmulti.py — Multivariate Marked Hawkes MLE + Ogata Thinning

A more sophisticated version with proper multivariate specification and joint buy/sell simulation.

### What makes it different

1. **Multivariate MLE**: Fits 8 parameters simultaneously (2 mu, 4 alpha for cross-excitation, 2 beta). The log-likelihood properly handles cross-type influence in both the intensity calculation and integral term
2. **Multiple restarts**: Tries 3 initial guesses and selects the one with lowest negative log-likelihood
3. **Ogata's Thinning Algorithm**: Joint simulation of buy and sell events using the standard thinning method:
   - Maintains recursive intensity components R_buy, R_sell
   - Uses a majorizing total intensity (constant between events)
   - Accepts/rejects events based on the ratio of current to majorizing intensity
   - Events update both sides' R components (cross-excitation)
4. **EWMA Depth**: Uses exponentially weighted moving average instead of simple mean

### Key Parameters
```python
HAWKES_PARAM_WINDOW_S = 60.0    # Longer estimation window
PREDICTION_HORIZON_S = 10.0     # Much longer prediction horizon
SIMULATION_COUNT = 500
EWMA_ALPHA = 0.2               # Depth smoothing factor
```

---

## Which to use?

- **breach.py**: Faster fitting (single-variate), shorter horizon (0.5s). Good for high-frequency, near-term breach estimation
- **breachmulti.py**: More accurate (multivariate cross-excitation), longer horizon (10s). Better for position-level risk assessment

## Dependencies
- `bookmap`, `numpy`, `scipy`
- `pandas` (breachmulti.py only, for EWMA)

## Usage

Load either file in Bookmap. Bid and Ask breach probabilities are plotted as bottom-panel indicators. The model begins estimation after accumulating `HAWKES_PARAM_WINDOW_S` seconds of data.
