# Decay State Model

A novel alternative to Hawkes process fitting: learns linear transition matrices for decayed influence vectors using supervised regression.

## Concept

Traditional Hawkes estimation fits a parametric intensity model via MLE or gradient descent. The **DecayStateModel** takes a different approach:

1. Maintain a multi-scale influence vector (event types × decay rates)
2. Sample the vector's state at regular intervals
3. Learn a **linear transition** from state(t) → state(t + horizon) using Ridge regression

The resulting weight matrix is analogous to a Hawkes alpha matrix but is learned via supervised learning on observed state transitions rather than likelihood maximization.

## Files

### ss.py — Short Horizon (0.2s)

Uses a single decay rate (β = 1.0) and predicts 0.2s ahead. The fast horizon captures immediate microstructure dynamics.

```python
BETA_DECAYS = np.array([1.0])
PREDICTION_HORIZONS = [0.2]
```

### ss2.py — Medium Horizon (5.0s)

Same architecture with a slower decay (β = 0.1) and longer prediction horizon (5.0s). Better suited for swing-level dynamics.

```python
BETA_DECAYS = np.array([0.1])
PREDICTION_HORIZONS = [5.0]
```

## Architecture

```
Influence Vector (N_EVENT_TYPES × N_DECAYS dimensions)
    │
    ├─ Updated in real-time via _update_influence_vector()
    │   Exponential decay between events, additive impulse on event
    │
    ├─ Historical vectors stored for fitting
    │   Sampled at SAMPLE_INTERVAL (0.1s)
    │   X = vector(t), Y = vector(t + horizon)
    │
    ├─ MultiOutputRegressor(Ridge) learns X → Y
    │
    └─ Weight matrix extracted as pseudo-alpha
        │
        ├─ 5 microstructure metrics derived
        └─ 32-state rule engine → trade signal + performance tracking
```

## Key Parameters

```python
SAMPLE_INTERVAL = 0.1           # State sampling frequency
ROLLING_WINDOW_SECONDS = 120    # Training data window
REFIT_INTERVAL_SECONDS = 0.5    # Model refit rate
```

## Dependencies
`bookmap`, `numpy`, `sklearn` (Ridge, MultiOutputRegressor)

## Comparison to Hawkes

| Aspect | Hawkes MLE | DecayStateModel |
|--------|-----------|-----------------|
| Learning | Likelihood maximization | Supervised regression |
| Output | Parametric (mu, alpha, beta) | Linear transition matrix |
| Speed | Slower (iterative optimization) | Faster (Ridge closed-form) |
| Interpretability | Direct causal interpretation | Implicit via weight matrix |
| Uncertainty | Fisher information available | R² score |

## Usage

Load `ss.py` or `ss2.py` in Bookmap. The addon plots 5 microstructure metrics (Momentum, Reactivity, Limit Support, PLR, Spoofing Imbalance) plus a Vote signal on the primary chart. Performance score tracks prediction accuracy.
