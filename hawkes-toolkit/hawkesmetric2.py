import sys
# Make sure to replace the path below with the one you found in step 1!
# This forces the script to look for libraries in your virtual environment.
sys.path.append('/home/mert/Desktop/DRW/venv/lib/python3.10/site-packages')
import bookmap as bm
import time
import copy
from typing import Any, Dict, List, Tuple
from collections import deque
import threading
import numpy as np
import pandas as pd
from scipy.stats import lognorm

# =============================================================================
# GLOBAL SETTINGS & CONSTANTS
# =============================================================================
ROLLING_WINDOW_SECONDS = 120  # <<< NEW: Time-based window
REFIT_INTERVAL_SECONDS = 0.5
MODEL_AGGREGATION_FREQ = '10ms' 
EVENT_TYPES = ['MARKET_BUY', 'MARKET_SELL', 'LIMIT_ADD_BID', 'LIMIT_ADD_ASK', 'LIMIT_CANCEL_BID', 'LIMIT_CANCEL_ASK']
N_EVENT_TYPES = len(EVENT_TYPES)
NUM_LEVELS_TO_SCAN = 5

METRICS_TO_PLOT = [
    {"name": "Momentum", "pair_A": ('MARKET_BUY', 'MARKET_BUY'), "pair_B": ('MARKET_SELL', 'MARKET_SELL'), "color": (0, 255, 255)},
    {"name": "Reactivity", "pair_A": ('MARKET_BUY', 'MARKET_SELL'), "pair_B": ('MARKET_SELL', 'MARKET_BUY'), "color": (255, 165, 0)},
    {"name": "Limit Support", "pair_A": ('MARKET_BUY', 'LIMIT_ADD_BID'), "pair_B": ('MARKET_SELL', 'LIMIT_ADD_ASK'), "color": (173, 255, 47)},
    {"name": "Path of Least Resistance", "pair_A": ('MARKET_BUY', 'LIMIT_CANCEL_ASK'), "pair_B": ('MARKET_SELL', 'LIMIT_CANCEL_BID'), "color": (255, 105, 180)},
    {"name": "Spoofing Imbalance", "pair_A": ('LIMIT_CANCEL_ASK', 'MARKET_BUY'), "pair_B": ('LIMIT_CANCEL_BID', 'MARKET_SELL'), "color": (148, 0, 211)},
    {"name": "Performance Score", "color": (255, 255, 255)} 
]

# =============================================================================
# RULE DEFINITIONS
# These dictionaries map the 32 states to trading decisions.
# They are defined once as constants for efficiency.
# Key: (Reactivity, Limit Support, Path of Least Resistance, Spoofing)
# Value: (Direction, Size)
# =============================================================================

# Rules for when Momentum (M) is POSITIVE (+).
# The 'direction' often opposes the positive momentum, signaling a reversal.
BULLISH_MOMENTUM_RULES = {
    # R,  LS, PLR, S
    (+1, +1, +1, +1): (1, 1.0),   # Rule 1: "Perfect" Bull Trend
    (+1, +1, +1, -1): (1, 0.8),   # Rule 2: Confident Bull Trend
    (+1, +1, -1, +1): (1, 0.5),   # Rule 3: Grinding Bull Trend
    (+1, +1, -1, -1): (1, 0.4),   # Rule 4: Determined Buyers vs. Nervous Bidders
    (+1, -1, +1, +1): (1, 0.6),   # Rule 5: Hollow Bull Trend (risky)
    (+1, -1, +1, -1): (-1, 0.3),  # Rule 6: Aggressive Breakout (potential trap)
    (+1, -1, -1, +1): (-1, 0.7),  # Rule 7: Exhaustive Bullish Push (reversal signal)
    (+1, -1, -1, -1): (-1, 0.8),  # Rule 8: Fragile Trend at Risk of Collapse
    (-1, +1, +1, +1): (1, 0.7),   # Rule 9: "Iceberg" Bull Trend (absorption warning)
    (-1, +1, +1, -1): (0, 0.0),   # Rule 10: Absorptive Trend (exit longs)
    (-1, +1, -1, +1): (-1, 0.9),  # Rule 11: Topping Formation (strong reversal)
    (-1, +1, -1, -1): (-1, 1.0),  # Rule 12: "Smart Money" Reversal (high conviction short)
    (-1, -1, +1, +1): (-1, 0.8),  # Rule 13: Manipulated Exhaustion Rally (trap)
    (-1, -1, +1, -1): (-1, 0.9),  # Rule 14: The "Exit Pump" (trap)
    (-1, -1, -1, +1): (-1, 1.0),  # Rule 15: The Bull Trap Springs (high conviction short)
    (-1, -1, -1, -1): (-1, 1.0),  # Rule 16: Imminent Trend Reversal (high conviction short)
}

# Rules for when Momentum (M) is NEGATIVE (-).
# The 'direction' often opposes the negative momentum, signaling a reversal.
BEARISH_MOMENTUM_RULES = {
    # R,  LS, PLR, S
    (-1, -1, -1, -1): (-1, 1.0),  # Rule 17: "Perfect" Bear Trend
    (-1, -1, -1, +1): (-1, 0.8),  # Rule 18: Confident Bear Trend
    (-1, -1, +1, -1): (-1, 0.5),  # Rule 19: Grinding Bear Trend
    (-1, -1, +1, +1): (-1, 0.4),  # Rule 20: Determined Sellers vs. Nervous Ask-sitters
    (-1, +1, -1, -1): (-1, 0.6),  # Rule 21: Hollow Bear Trend (risky)
    (-1, +1, -1, +1): (1, 0.3),   # Rule 22: Aggressive Breakdown (potential trap)
    (-1, +1, +1, -1): (1, 0.7),   # Rule 23: Exhaustive Bearish Push (reversal signal)
    (-1, +1, +1, +1): (1, 0.8),   # Rule 24: Fragile Trend at Risk of Reversal
    (+1, -1, -1, -1): (-1, 0.7),  # Rule 25: "Iceberg" Bear Trend (absorption warning)
    (+1, -1, -1, +1): (0, 0.0),   # Rule 26: Absorptive Trend (exit shorts)
    (+1, -1, +1, -1): (1, 0.9),   # Rule 27: Bottoming Formation (strong reversal)
    (+1, -1, +1, +1): (1, 1.0),   # Rule 28: "Smart Money" Reversal (high conviction long)
    (+1, +1, -1, -1): (1, 0.8),   # Rule 29: Manipulated Capitulation (trap)
    (+1, +1, -1, +1): (1, 0.9),   # Rule 30: The "Entry Dip" (trap)
    (+1, +1, +1, -1): (1, 1.0),   # Rule 31: The Bear Trap Springs (high conviction long)
    (+1, +1, +1, +1): (1, 1.0),   # Rule 32: Imminent Trend Reversal (high conviction long)
}


def get_trade_signal(
    vals
) -> Tuple[int, float]:
    """
    Determines trade direction and size based on 32 predefined market states.

    Args:
        vals (list): A list of the five metric values in order:
                     [Momentum, Reactivity, Limit Support,
                      Path of Least Resistance, Spoofing Imbalance]

    Returns:
        A tuple containing:
        - direction (int): 1 for long, -1 for short, 0 for do not trade.
        - size (float): A value from 0.0 to 1.0 indicating trade conviction.
    """
    # Step 1: Discretize the float inputs into +1 (positive) or -1 (negative) states.
    m_state = 1 if vals[0] >= 0 else -1
    r_state = 1 if vals[1] >= 0 else -1
    ls_state = 1 if vals[2] >= 0 else -1
    plr_state = 1 if vals[3] >= 0 else -1
    s_state = 1 if vals[4] >= 0 else -1

    # Step 2: Create a key from the non-momentum states.
    rule_key = (r_state, ls_state, plr_state, s_state)

    # Step 3: Select the appropriate rule book based on momentum and find the decision.
    if m_state == 1:
        direction, size = BULLISH_MOMENTUM_RULES.get(rule_key, (0, 0.0))
    else: # m_state == -1
        direction, size = BEARISH_MOMENTUM_RULES.get(rule_key, (0, 0.0))
        
    return direction, size

# =============================================================================
# 1. MULTIVARIATE HAWKES MODEL
# =============================================================================
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# =============================================================================
# 1. MULTIVARIATE HAWKES MODEL (Refactored for Learned Decay)
# =============================================================================
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

class MultivariateHawkesModel:
    def __init__(self):
        self.coeffs: Dict[str, np.ndarray] = {et: None for et in EVENT_TYPES}
        self.is_fitted = False
        self.feature_columns = []
        self.best_decays: Dict[str, float] = {et: 0.1 for et in EVENT_TYPES} # Store best decay per event type

    # =========================================================================
    # *** MODIFICATION 1: Update function to accept a dictionary of decays ***
    # =========================================================================
    def _create_decay_features(self, df: pd.DataFrame, decays: Dict[str, float]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generates features based on an explicit, source-specific exponential decay.
        """
        # We work with log-transformed volumes
        y_df = np.log1p(df.groupby([pd.Grouper(key='timestamp', freq=MODEL_AGGREGATION_FREQ), 'event_type'])['size'].sum()).unstack(fill_value=0)
        y_df = y_df.reindex(columns=EVENT_TYPES, fill_value=0)

        X_df = pd.DataFrame(index=y_df.index)

        for et in EVENT_TYPES:
            # Look up the specific decay for the current SOURCE event type
            decay = decays[et]
            freq_str = MODEL_AGGREGATION_FREQ.lower()
            if freq_str.endswith('ms'):
                dt = float(freq_str[:-2]) / 1000.0  # ms to seconds
           
            # This implements the decaying sum efficiently
            decaying_sum = np.zeros(len(y_df))
            series = y_df[et].values
            for i in range(1, len(series)):
                decay = decays[et]
                decay_factor = np.exp(-decay * dt)
                decaying_sum[i] = series[i-1] + decay_factor * decaying_sum[i-1]
            X_df[f'hawkes_{et}'] = decaying_sum

        X_df.insert(0, 'const', 1.0)
        return X_df, y_df

    def _find_best_decay_parameter(self, df: pd.DataFrame, event_type: str) -> float:
        """
        Performs a grid search to find the best decay parameter for a single event type.
        (CORRECTED to prevent data leakage)
        """
        decay_grid = [0.1, 0.5, 1.0, 5.0, 10.0]
        best_score = -np.inf
        best_decay = 0.1

        # A simple average decay is used here for the validation features
        # since we only care about finding the best decay for the target.
        avg_decay = np.mean(decay_grid)
        temp_decays = {et: avg_decay for et in EVENT_TYPES}

        for decay in decay_grid:
            temp_decays[event_type] = decay # Test one decay at a time

            # STEP 1: Create features on the ENTIRE dataset first to get the full time series.
            X_df_full, y_df_full = self._create_decay_features(df, temp_decays)
            
            # If not enough aggregated data points, we can't split and validate.
            if len(X_df_full) < 10:
                continue

            # STEP 2: Now, split the AGGREGATED data based on its position. This ensures a clean time break.
            split_point = int(len(X_df_full) * 0.8)
            
            X_train = X_df_full.iloc[:split_point]
            X_val = X_df_full.iloc[split_point:]
            
            # Select the target column and split it accordingly.
            y_train = y_df_full[event_type].iloc[:split_point].values
            y_val = y_df_full[event_type].iloc[split_point:].values
            
            if len(X_train) == 0 or len(X_val) == 0: continue

            model = Ridge(alpha=0.1)
            model.fit(X_train.values, y_train)
            score = model.score(X_val.values, y_val)

            if score > best_score:
                best_score = score
                best_decay = decay
        
        print(f"[MODEL] Best decay for {event_type}: {best_decay:.2f} (R^2: {best_score:.3f})")
        return best_decay

    def fit(self, historical_events: deque):
        if len(historical_events) < 500:
            return

        print(f"[MODEL] Starting fit with {len(historical_events)} events...")
        df = pd.DataFrame(list(historical_events))
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')

        # First, find the best decay parameter for each event type
        for event_type in EVENT_TYPES:
            self.best_decays[event_type] = self._find_best_decay_parameter(df, event_type)
        
        # =============================================================================
        # *** MODIFICATION 2: Use the full dictionary of decays, not the average ***
        # =============================================================================
        print(f"[MODEL] Using source-specific decays for final model: {self.best_decays}")

        # Create the final feature matrix using the dictionary of best decays
        X_df, y_df = self._create_decay_features(df, self.best_decays)
        
        self.feature_columns = X_df.columns.tolist()
        
        # Finally, train the model for each event type on the full dataset
        for event_type in EVENT_TYPES:
            y_vector = y_df[event_type].values
            model = Ridge(alpha=0.1)
            model.fit(X_df.values, y_vector)
            self.coeffs[event_type] = model.coef_

        self.is_fitted = True
        print("[MODEL] Fitting complete.")
        
# =============================================================================
# HELPER FUNCTION (RETAINED)
# =============================================================================
def _apply_market_order(book_side: Dict[int, int], volume: float, is_buy: bool) -> None:
    if not book_side or volume < 1e-9:
        return
    prices = sorted(book_side.keys(), reverse=not is_buy)
    for price in prices:
        if volume < 1e-9: break
        available_size = book_side.get(price, 0)
        size_to_take = min(volume, available_size)
        book_side[price] -= size_to_take
        volume -= size_to_take
        if book_side[price] < 1e-9:
            del book_side[price]

# =============================================================================
# BOOKMAP ADDON IMPLEMENTATION
# =============================================================================
instruments_data: Dict[str, Dict[str, Any]] = {}

def handle_subscribe_instrument(addon: Any, alias: str, full_name: str, is_crypto: bool, pips: float, size_multiplier: float, instrument_multiplier: float, supported_features: Dict[str, Any]) -> None:
    print(f"[INFO][{alias}] Subscribed to Hawkes-Based Market Metrics.")
    d = {
        "alias": alias, "pips": pips, 
        "order_book": bm.create_order_book(),
        "data_lock": threading.Lock(), 
        "historical_events": deque(maxlen=200000), # Maxlen is a safeguard for memory
        "last_refit_time": 0.0, 
        "model": MultivariateHawkesModel(),
        "indicator_ids": {}, 
        "indicator_req_ids": {},
        "performance_score": 0.0,
        "performance_counter": 1,
        "last_mid_price": 0.0
    }
    instruments_data[alias] = d
    bm.subscribe_to_depth(addon, alias, 101)
    bm.subscribe_to_trades(addon, alias, 102)

    req_id_counter = 201
    for metric in METRICS_TO_PLOT:
        name = metric["name"]
        color_rgb = metric["color"]
        bm.register_indicator(addon, alias, req_id_counter, name, "BOTTOM", color_rgb)
        d["indicator_req_ids"][req_id_counter] = name
        req_id_counter += 1
    bm.register_indicator(addon, alias, req_id_counter, 'Vote', "PRIMARY", (255,255,255))
    d["indicator_req_ids"][req_id_counter] = 'Vote'

def handle_unsubscribe_instrument(addon: Any, alias: str) -> None:
    if alias in instruments_data: del instruments_data[alias]

def handle_indicator_response(addon: Any, req_id: int, indicator_id: int) -> None:
    for alias, d in instruments_data.items():
        if req_id in d["indicator_req_ids"]:
            name = d["indicator_req_ids"][req_id]
            d["indicator_ids"][name] = indicator_id
            print(f"[{alias}] Registered indicator '{name}' with ID {indicator_id}")
            break

def on_depth(addon: Any, alias: str, is_bid: bool, price: int, size: int) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    with d["data_lock"]:
        book_side = d["order_book"]["bids" if is_bid else "asks"]
        predicted_size = book_side.get(price, 0)
        diff = size - predicted_size
        now = time.time()
        if diff > 1e-9:
            event_type = 'LIMIT_ADD_BID' if is_bid else 'LIMIT_ADD_ASK'
            event = {'timestamp': now, 'event_type': event_type, 'price': price, 'size': diff}
            d["historical_events"].append(event)
        elif diff < -1e-9:
            event_type = 'LIMIT_CANCEL_BID' if is_bid else 'LIMIT_CANCEL_ASK'
            event = {'timestamp': now, 'event_type': event_type, 'price': price, 'size': abs(diff)}
            d["historical_events"].append(event)
        bm.on_depth(d["order_book"], is_bid, price, size)

def on_trade(addon: Any, alias: str, price: int, size: int, is_otc: bool, is_bid_aggressor: bool, is_execution_start: bool, is_execution_end: bool, aggressor_order_id: Any, passive_order_id: Any) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    with d["data_lock"]:
        now = time.time()
        event_type = 'MARKET_BUY' if is_bid_aggressor else 'MARKET_SELL'
        event = {'timestamp': now, 'event_type': event_type, 'price': price, 'size': size}
        d["historical_events"].append(event)
        book_side_to_hit = d["order_book"]["asks" if is_bid_aggressor else "bids"]
        _apply_market_order(book_side_to_hit, size, is_bid_aggressor)

def on_interval(addon: Any, alias: str) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    order_book = d["order_book"]
    if not order_book: return

    bbo = bm.get_bbo(order_book)
    if not bbo or not bbo[0] or not bbo[1]: return
    
    mid_ticks = (bbo[0][0] + bbo[1][0]) / 2.0
    now = time.time()
    
    if now - d["last_refit_time"] > REFIT_INTERVAL_SECONDS:
        # --- MODIFICATION START: FILTER FOR TIME-BASED WINDOW ---
        cutoff_timestamp = now - ROLLING_WINDOW_SECONDS
        
        # This is a read operation, so we can do it outside the main lock to be faster
        # A full copy is made before iterating to avoid issues if the deque is modified by another thread
        events_copy = list(d["historical_events"])
        events_in_window = [event for event in events_copy if event['timestamp'] > cutoff_timestamp]
        
        if len(events_in_window) > 100:
            threading.Thread(target=d["model"].fit, args=(deque(events_in_window),)).start()
        # --- MODIFICATION END ---
            
        d["last_refit_time"] = now

    if d["model"].is_fitted and d["model"].feature_columns:
        model = d["model"]
        def get_coeff(source_event, target_event):
            try:
                feature_name = f'hawkes_{source_event}'
                feature_idx = model.feature_columns.index(feature_name)
                return model.coeffs[target_event][feature_idx]
            except (ValueError, KeyError, IndexError): return 0.0
        
        vals = []
        
        s=0
        for metric in METRICS_TO_PLOT[:-1]:
            name = metric["name"]
            if name in d["indicator_ids"]:
                pair_A, pair_B = metric["pair_A"], metric["pair_B"]
                coeff_A = get_coeff(pair_A[0], pair_A[1])
                coeff_B = get_coeff(pair_B[0], pair_B[1])
                denominator = coeff_A + coeff_B
                metric_value = 0.0
                if abs(denominator) > 1e-9:
                    metric_value = (coeff_A - coeff_B) / denominator
                vals.append(metric_value)
                s+= 1 if metric_value>0 else -1
                bm.add_point(addon, alias, d["indicator_ids"][name], metric_value)

        bm.add_point(addon, alias, d["indicator_ids"]['Vote'], mid_ticks+s*5)
        direction, size = get_trade_signal(vals)
        # --- START of ADDED PERFORMANCE LOGIC ---
        if d["last_mid_price"] > 0: # Ensure we have a previous price
            price_change = mid_ticks - d["last_mid_price"]
            
            # Update score only if there was a price change (tick movement)
            if price_change != 0:
                d["performance_counter"] += 1
                
                # If prediction direction matches price movement, add size to score.
                # If it mismatches, subtract size.
                # np.sign returns +1 for positive, -1 for negative.
                # This single line handles all cases (long/up, short/down, long/down, short/up).
                if direction != 0:
                        d["performance_score"] += size * direction * np.sign(price_change)

        # Update the last mid price for the next interval
        d["last_mid_price"] = mid_ticks

        # Plot the performance score
        if "Performance Score" in d["indicator_ids"]:
            performance_value = d["performance_score"] / d["performance_counter"] if d["performance_counter"] > 0 else 0
            bm.add_point(addon, alias, d["indicator_ids"]["Performance Score"], performance_value)


# =============================================================================
# BOOKMAP LAUNCH
# =============================================================================
if __name__ == "__main__":
    addon = bm.create_addon()
    bm.add_depth_handler(addon, on_depth)
    bm.add_trades_handler(addon, on_trade)
    bm.add_on_interval_handler(addon, on_interval)
    bm.add_indicator_response_handler(addon, handle_indicator_response)
    bm.start_addon(addon, handle_subscribe_instrument, handle_unsubscribe_instrument)
    bm.wait_until_addon_is_turned_off(addon)