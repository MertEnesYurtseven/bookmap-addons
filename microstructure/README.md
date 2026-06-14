# Microstructure Suite

A comprehensive 11-metric dashboard for limit order book microstructure analysis, featuring a novel hydrodynamic pressure model.

## suite.py — 11-Metric Microstructure Dashboard

### Metrics

| # | Metric | What it measures | Interpretation |
|---|--------|-----------------|---------------|
| 1 | **Replenishment Rate** | Limit add volume / trade volume | Liquidity resilience |
| 2 | **Hollow Ratio** | Exponential vs Gaussian weighted liquidity | Spoof detection (thin near BBO vs deep farther out) |
| 3 | **OB Slope** | Best bid volume / sum of next 5 levels | Book steepness / elasticity |
| 4 | **Cancellation Ratio** | Cancels / (adds + cancels) | Fake quotient / quote stuffing |
| 5 | **OFI** | Cumulative order flow imbalance | Net buying pressure from LOB |
| 6 | **Sweep-to-Fill** | Avg price levels swept per aggressor ID | Aggression depth / iceberg hunting |
| 7 | **Trade Variance** | Variance of trade sizes in window | Whale detection |
| 8 | **VPIN** | Volume-synchronized probability of informed trading | Flow toxicity |
| 9 | **Vacuum Effect** | OFI < 0 AND low replenishment | True breakout signal |
| 10 | **Elasticity Recoil** | Vacuum effect without price movement | Trap / fakeout detection |
| 11 | **Hydro Pressure** | ODE accumulation (see below) | Integrated directional pressure |

### HydroDynamicModel

The centerpiece of this addon — a first-order ODE that accumulates market pressure:

```
dP/dt = α · BuyVol/(1 + γ · AskResistance) - β · SellVol/(1 + γ · BidSupport) - λ · P
```

Where:
- **Inhibition terms** (γ): Larger opposing liquidity dampens the pressure effect
- **Dynamic decay** (λ): Higher trade frequency → lower decay → momentum preservation
- **Euler integration**: Pressure updates at each 0.1s interval

### Utility Functions
- `calc_weighted_liquidity`: Exponentially weighted depth (captures near-BBO friction)
- `calc_gaussian_liquidity`: Gaussian weighted depth (captures deeper structure)

### Key Parameters

```python
ROLLING_WINDOW_SECONDS = 60
UPDATE_INTERVAL_SECONDS = 0.1
VPIN_BUCKET_VOLUME = 1000
```

### Dependencies
`bookmap`, `numpy`

### Usage

Load `suite.py` in Bookmap. All 11 metrics appear as bottom-panel indicators. The Hydro Pressure heatmap gives a single integrated view of directional pressure. Parameters can be tuned for different instruments:
- Crypto: increase `VPIN_BUCKET_VOLUME`, reduce `ROLLING_WINDOW_SECONDS`
- Futures: defaults work well for ES/NQ
