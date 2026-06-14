import sys
# === USER CONFIGURATION ===
# Replace with your actual path found in Step 1 of Bookmap Python API setup
sys.path.append('/home/mert/Desktop/DRW/venv/lib/python3.10/site-packages') 

import bookmap as bm
import time
import math
import threading
import numpy as np
from collections import deque
from typing import Any, Dict, List, Optional

# =============================================================================
# GLOBAL SETTINGS
# =============================================================================
ROLLING_WINDOW_SECONDS = 60
UPDATE_INTERVAL_SECONDS = 0.1  # Fast updates for smooth plotting
VPIN_BUCKET_VOLUME = 1000      # Volume bucket size for VPIN calculation

# Metric Definitions for Plotting
METRICS = [
    {"name": "Replenishment Rate", "color": (0, 255, 0), "style": "LINE"},      # Liquidity Resilience
    {"name": "Hollow Ratio", "color": (255, 0, 255), "style": "LINE"},          # Spoof Detection
    {"name": "OB Slope", "color": (255, 165, 0), "style": "LINE"},              # Elasticity
    {"name": "Cancellation Ratio", "color": (255, 0, 0), "style": "LINE"},      # Fake Quotient
    {"name": "OFI", "color": (0, 255, 255), "style": "line"},                   # Order Flow Imbalance
    {"name": "Sweep-to-Fill", "color": (255, 255, 0), "style": "LINE"},         # Aggression Depth
    {"name": "Trade Variance", "color": (128, 0, 128), "style": "LINE"},        # Whale Detector
    {"name": "VPIN", "color": (255, 105, 180), "style": "LINE"},                # Toxicity
    {"name": "Vacuum Effect", "color": (100, 149, 237), "style": "LINE"},       # True Breakout
    {"name": "Elasticity Recoil", "color": (255, 69, 0), "style": "LINE"},      # Trap Detection
    {"name": "Hydro Pressure", "color": (255, 255, 255), "style": "HEATMAP"}    # INTEGRATED SIGNAL
]

# =============================================================================
# MATHEMATICAL UTILITIES
# =============================================================================
def calc_weighted_liquidity(book_side: Dict[int, int], best_price: int, decay_lambda: float) -> float:
    """Calculates Exponentially Weighted Liquidity (Friction)."""
    total = 0.0
    # Sort: Ascending for Asks, Descending for Bids (distance is absolute)
    sorted_prices = sorted(book_side.keys(), key=lambda x: abs(x - best_price))
    
    for i, price in enumerate(sorted_prices):
        if i > 10: break # Optimization: Only look at top 10 levels
        qty = book_side[price]
        total += qty * math.exp(-decay_lambda * i)
    return total

def calc_gaussian_liquidity(book_side: Dict[int, int], best_price: int, mu: int, sigma: float) -> float:
    """Calculates Gaussian Weighted Liquidity (Structure)."""
    total = 0.0
    sorted_prices = sorted(book_side.keys(), key=lambda x: abs(x - best_price))
    
    for i, price in enumerate(sorted_prices):
        if i > 20: break 
        qty = book_side[price]
        weight = math.exp(-((i - mu)**2) / (2 * sigma**2))
        total += qty * weight
    return total

# =============================================================================
# CORE LOGIC CLASSES
# =============================================================================

class HydroDynamicModel:
    """
    Implements the differential equation for Market Pressure accumulation.
    dP/dt = alpha * (Buy / (1 + gamma*AskRes)) - beta * (Sell / (1 + gamma*BidRes)) - lambda * P
    """
    def __init__(self, alpha=1.0, beta=1.0, gamma=0.001, base_decay=0.1):
        self.pressure = 0.0
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma # Inhibition coefficient (scales with liquidity size)
        self.base_decay = base_decay
        self.last_update_time = time.time()

    def update(self, buy_vol, sell_vol, ask_resistance, bid_support, trade_freq):
        now = time.time()
        dt = now - self.last_update_time
        if dt <= 0: return self.pressure
        self.last_update_time = now

        # Dynamic Decay based on Frequency (High freq = Momentum = Low Decay)
        # Assuming max_freq approx 100 trades/sec
        dynamic_decay = self.base_decay * (1.0 - min(1.0, trade_freq / 100.0))

        # Inhibition Terms
        # We normalize resistance to avoid division by huge numbers
        inhibited_buy = self.alpha * (buy_vol / (1.0 + self.gamma * ask_resistance))
        inhibited_sell = self.beta * (sell_vol / (1.0 + self.gamma * bid_support))

        # Euler Integration
        delta_p = (inhibited_buy - inhibited_sell - (dynamic_decay * self.pressure)) * dt
        self.pressure += delta_p
        
        return self.pressure

class InstrumentState:
    def __init__(self, alias, pips):
        self.alias = alias
        self.pips = pips
        self.lock = threading.Lock()
        
        # Data Containers
        self.bids = bm.create_order_book()["bids"] # Helper dict
        self.asks = bm.create_order_book()["asks"]
        self.best_bid = 0
        self.best_ask = 0
        
        # Event History for Rolling Metrics
        self.limit_adds = deque()    # (time, size, is_bid)
        self.limit_cancels = deque() # (time, size, is_bid)
        self.trades = deque()        # (time, size, is_buy, price, aggressor_id)
        
        # VPIN Specifics
        self.volume_bucket_current = 0
        self.buy_vol_in_bucket = 0
        self.sell_vol_in_bucket = 0
        self.vpin_history = deque(maxlen=50) # Store last 50 bucket VPINs
        
        # OFI State
        self.prev_bid_p = 0
        self.prev_bid_q = 0
        self.prev_ask_p = 0
        self.prev_ask_q = 0
        self.cumulative_ofi = 0.0

        # Hydro Model
        self.hydro_model = HydroDynamicModel()
        
        # IDs
        self.indicator_ids = {}

    def clean_history(self, current_time):
        cutoff = current_time - ROLLING_WINDOW_SECONDS
        while self.limit_adds and self.limit_adds[0][0] < cutoff: self.limit_adds.popleft()
        while self.limit_cancels and self.limit_cancels[0][0] < cutoff: self.limit_cancels.popleft()
        while self.trades and self.trades[0][0] < cutoff: self.trades.popleft()

# =============================================================================
# BOOKMAP HANDLERS
# =============================================================================

instruments: Dict[str, InstrumentState] = {}

def handle_subscribe_instrument(addon, alias, full_name, is_crypto, pips, size_mult, inst_mult, supported):
    state = InstrumentState(alias, pips)
    instruments[alias] = state
    
    # Register Indicators
    req_id = 100
    for m in METRICS:
        # Registering "Modifiable" allows us to update the value frequently
        bm.register_indicator(addon, alias, req_id, m["name"], "BOTTOM", m["color"]) 
        # Store mapping to retrieve ID later
        state.indicator_ids[m["name"]] = req_id 
        req_id += 1
        
    bm.subscribe_to_depth(addon, alias, 1)
    bm.subscribe_to_trades(addon, alias, 2)
    print(f"[{alias}] Initialized Order Flow Suite.")

def handle_indicator_response(addon, req_id, indicator_id):
    # Map the returned indicator_id to our local name storage
    for alias, state in instruments.items():
        for name, stored_req_id in state.indicator_ids.items():
            if stored_req_id == req_id:
                state.indicator_ids[name] = indicator_id # Replace ReqID with ActualID
                return

def on_depth(addon, alias, is_bid, price, size):
    if alias not in instruments: return
    state = instruments[alias]
    
    with state.lock:
        now = time.time()
        book = state.bids if is_bid else state.asks
        prev_size = book.get(price, 0)
        diff = size - prev_size
        
        # Update Internal Book
        if size == 0:
            if price in book: del book[price]
        else:
            book[price] = size
            
        # Update BBO (Simple linear scan usually fine for top of book, or cache it)
        # Ideally Bookmap provides BBO, but we maintain state for calculations
        if is_bid:
            state.best_bid = max(state.bids.keys()) if state.bids else 0
        else:
            state.best_ask = min(state.asks.keys()) if state.asks else float('inf')

        # 1. Track Adds/Cancels
        if diff > 0:
            state.limit_adds.append((now, diff, is_bid))
        elif diff < 0:
            state.limit_cancels.append((now, abs(diff), is_bid))

        # 2. OFI Calculation (Tick-by-Tick)
        # OFI = q(Bid >= PrevBid) - q(Ask <= PrevAsk) logic
        # We accumulate this delta into a running total
        # (Simplified logic for brevity, strict Cont implementation requires strict BBO tracking)
        is_best = (price == state.best_bid) if is_bid else (price == state.best_ask)
        if is_best:
            ofi_delta = diff if is_bid else -diff
            state.cumulative_ofi += ofi_delta

def on_trade(addon, alias, price, size, is_otc, is_bid_agg, is_exec_start, is_exec_end, agg_id, pass_id):
    if alias not in instruments: return
    state = instruments[alias]
    
    with state.lock:
        now = time.time()
        state.trades.append((now, size, is_bid_agg, price, agg_id))
        
        # VPIN Bucket Logic
        state.volume_bucket_current += size
        if is_bid_agg: state.buy_vol_in_bucket += size
        else: state.sell_vol_in_bucket += size
        
        if state.volume_bucket_current >= VPIN_BUCKET_VOLUME:
            imbalance = abs(state.buy_vol_in_bucket - state.sell_vol_in_bucket)
            vpin = imbalance / state.volume_bucket_current
            state.vpin_history.append(vpin)
            # Reset
            state.volume_bucket_current = 0
            state.buy_vol_in_bucket = 0
            state.sell_vol_in_bucket = 0

def on_interval(addon, alias):
    """ Main Metric Calculation Loop """
    if alias not in instruments: return
    state = instruments[alias]
    
    with state.lock:
        now = time.time()
        state.clean_history(now)
        
        # --- PREPARE DATA ---
        trade_vol = sum(t[1] for t in state.trades)
        if trade_vol == 0: return # Skip if no activity to avoid div/0
        
        limit_add_vol = sum(x[1] for x in state.limit_adds)
        limit_cancel_vol = sum(x[1] for x in state.limit_cancels)
        
        # --- CALCULATE METRICS ---
        
        # 1. Replenishment Rate (Adds / Trades)
        replenishment = limit_add_vol / trade_vol if trade_vol > 0 else 0
        
        # 2. Cancellation Ratio
        cancel_ratio = limit_cancel_vol / (limit_add_vol + limit_cancel_vol) if (limit_add_vol + limit_cancel_vol) > 0 else 0
        
        # 3. Hollow Ratio & 4. Slope (Snapshot based)
        # Focus on Bid side if price dropping (support), Ask if rising. We average both for general state.
        fric_bid = calc_weighted_liquidity(state.bids, state.best_bid, 0.5)
        struct_bid = calc_gaussian_liquidity(state.bids, state.best_bid, mu=10, sigma=3.0)
        hollow_ratio = fric_bid / struct_bid if struct_bid > 1e-9 else 0
        
        best_bid_vol = state.bids.get(state.best_bid, 0)
        depth_sum = sum([state.bids.get(state.best_bid - i*state.pips, 0) for i in range(1, 6)])
        ob_slope = best_bid_vol / depth_sum if depth_sum > 0 else 0

        # 5. OFI (Smoothed Velocity)
        # We output the rate of change of OFI, not just absolute, to show pressure
        ofi_val = state.cumulative_ofi 
        
        # 6. Sweep-to-Fill
        # Group trades by Aggressor ID in the window
        sweeps = {}
        for t in state.trades:
            agg_id = t[4]
            price = t[3]
            if agg_id not in sweeps: sweeps[agg_id] = set()
            sweeps[agg_id].add(price)
        avg_levels_swept = np.mean([len(levels) for levels in sweeps.values()]) if sweeps else 0
        
        # 7. Trade Variance
        trade_sizes = [t[1] for t in state.trades]
        trade_var = np.var(trade_sizes) if len(trade_sizes) > 1 else 0
        
        # 8. VPIN (Smoothed)
        avg_vpin = np.mean(state.vpin_history) if state.vpin_history else 0
        
        # 9. Vacuum Effect (Correlation of Price vs Liquidity)
        # Simplified: Is best bid dropping while trades are selling?
        vacuum = 1.0 if (state.cumulative_ofi < 0 and replenishment < 0.2) else 0.0

        # 10. Elasticity Recoil
        # Simplified: If Vacuum is high but Price didn't move much -> Recoil
        recoil = 1.0 if (vacuum > 0 and ofi_val > -100) else 0.0

        # 11. HYDRO-DYNAMIC PRESSURE
        # Inputs
        m_buy = sum(t[1] for t in state.trades if t[2]) / UPDATE_INTERVAL_SECONDS
        m_sell = sum(t[1] for t in state.trades if not t[2]) / UPDATE_INTERVAL_SECONDS
        l_ask = fric_bid # Using friction as resistance
        l_bid = calc_weighted_liquidity(state.asks, state.best_ask, 0.5) 
        freq = len(state.trades) / ROLLING_WINDOW_SECONDS
        
        hydro_pressure = state.hydro_model.update(m_buy, m_sell, l_ask, l_bid, freq)

        # --- PLOT UPDATES ---
        # Helper to safely add point
        def plot(name, val):
            if name in state.indicator_ids:
                # Ensure val is float and not NaN/Inf
                if np.isfinite(val):
                    bm.add_point(addon, alias, state.indicator_ids[name], float(val))

        plot("Replenishment Rate", replenishment)
        plot("Hollow Ratio", hollow_ratio)
        plot("OB Slope", ob_slope)
        plot("Cancellation Ratio", cancel_ratio)
        plot("OFI", ofi_val)
        plot("Sweep-to-Fill", avg_levels_swept)
        plot("Trade Variance", trade_var)
        plot("VPIN", avg_vpin)
        plot("Vacuum Effect", vacuum)
        plot("Elasticity Recoil", recoil)
        plot("Hydro Pressure", hydro_pressure)

# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    addon = bm.create_addon()
    bm.add_depth_handler(addon, on_depth)
    bm.add_trades_handler(addon, on_trade)
    bm.add_on_interval_handler(addon, on_interval)
    bm.add_indicator_response_handler(addon, handle_indicator_response)
    bm.start_addon(addon, handle_subscribe_instrument, lambda a, alias: instruments.pop(alias, None))
    bm.wait_until_addon_is_turned_off(addon)