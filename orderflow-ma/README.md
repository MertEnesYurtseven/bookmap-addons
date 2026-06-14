# Order Flow Adaptive MA (OFAMA)

An adaptive exponential moving average where the alpha (smoothing factor) and the price target are dynamically driven by order flow pressure and limit order book density.

## How it works

### Dynamic Alpha (Market Pressure)

Alpha scales from `BASE_ALPHA (0.01)` to `MAX_ALPHA (0.50)` based on the cube of market pressure percentile:

```
alpha = BASE_ALPHA + (MAX_ALPHA - BASE_ALPHA) × percentile³
```

- When price is above the MA (bullish): pressure = sell volume (counter-trend selling)
- When price is below the MA (bearish): pressure = buy volume (counter-trend buying)
- High pressure → high alpha → MA responds quickly
- Low pressure → low alpha → MA smooths

The cubic exponent makes the reactivity strongly non-linear — only extreme order flow events significantly accelerate the MA.

### Dynamic Target (Limit Density)

The MA's target price blends two components:

```
target = mid_price × (1 - β) + centroid × β
```

Where β is the cube of limit density percentile:
- **Centroid**: Volume-weighted average price of the relevant LOB side (bids when bullish, asks when bearish) between MA and current price
- **Limit density**: Average volume per sqrt(n)-sized bin within the price range
- High density → high β → MA is pulled toward the centroid (where liquidity sits)
- Low density → low β → MA stays near mid-price

### Warmup

Uses a blended initialization where the first 120 seconds interpolate between a simple SMA and the custom adaptive MA.

### Indicators

| Indicator | Panel | Description |
|-----------|-------|-------------|
| OFAMA | Primary | The adaptive moving average line |
| Limit Strength % | Bottom | The β value (centroid influence) |
| Market Pressure % | Bottom | The reactive pressure (alpha component) |

## Key Parameters

```python
BASE_ALPHA = 0.01      # Minimum MA responsiveness
MAX_ALPHA = 0.50       # Maximum MA responsiveness  
WARMUP_SECONDS = 120   # Initial simple MA blending period
HISTORY_LEN = 3000     # Percentile buffer size
```

## Dependencies
`bookmap`, standard library only (`math`, `collections`, `bisect`, `threading`)

## Usage

Load `orderflowma.py` in Bookmap. The OFAMA line appears on the primary chart. Crosses between price and OFAMA can be used as entry/exit signals. The two bottom-panel indicators show the alpha and beta components driving the MA.
