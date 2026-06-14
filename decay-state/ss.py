import sys
# Make sure to replace the path below with the one you found in step 1!
# This forces the script to look for libraries in your virtual environment.
sys.path.append('/home/mert/Desktop/DRW/venv/lib/python3.10/site-packages')
import bookmap as bm
import time
from typing import Any, Dict, List
from collections import deque
import threading
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor

# =============================================================================
# GLOBAL SETTINGS & CONSTANTS
# =============================================================================
ROLLING_WINDOW_SECONDS = 120
REFIT_INTERVAL_SECONDS = 0.5 # Increased to allow more time for multiple models to fit
EVENT_TYPES = ['MARKET_BUY', 'MARKET_SELL', 'LIMIT_ADD_BID', 'LIMIT_ADD_ASK', 'LIMIT_CANCEL_BID', 'LIMIT_CANCEL_ASK']
N_EVENT_TYPES = len(EVENT_TYPES)

# Decay rates (betas), corresponding to mean lifetimes of: 10.0s
BETA_DECAYS = np.array([1.0])
N_DECAYS = len(BETA_DECAYS)
N_FEATURES = N_EVENT_TYPES * N_DECAYS

# New settings for the regression models
SAMPLE_INTERVAL = 0.1  # Sample the state every 0.1 seconds
PREDICTION_HORIZONS = [0.2] # Single 10s horizon

METRICS_TO_PLOT = [
    {"name": "Momentum", "pair_A": ('MARKET_BUY', 'MARKET_BUY'), "pair_B": ('MARKET_SELL', 'MARKET_SELL'), "color": (0, 255, 255)},
    {"name": "Reactivity", "pair_A": ('MARKET_BUY', 'MARKET_SELL'), "pair_B": ('MARKET_SELL', 'MARKET_BUY'), "color": (255, 165, 0)},
    {"name": "Limit Support", "pair_A": ('MARKET_BUY', 'LIMIT_ADD_BID'), "pair_B": ('MARKET_SELL', 'LIMIT_ADD_ASK'), "color": (173, 255, 47)},
    {"name": "Path of Least Resistance", "pair_A": ('MARKET_BUY', 'LIMIT_CANCEL_ASK'), "pair_B": ('MARKET_SELL', 'LIMIT_CANCEL_BID'), "color": (255, 105, 180)},
    {"name": "Spoofing Imbalance", "pair_A": ('LIMIT_CANCEL_ASK', 'MARKET_BUY'), "pair_B": ('LIMIT_CANCEL_BID', 'MARKET_SELL'), "color": (148, 0, 211)},
    {"name": "Performance Score", "color": (255, 255, 255)} 
]

from typing import Tuple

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
        momentum (float): The Momentum metric value.
        reactivity (float): The Reactivity metric value.
        limit_support (float): The Limit Support metric value.
        path_of_least_resistance (float): The Path of Least Resistance metric value.
        spoofing_imbalance (float): The Spoofing Imbalance metric value.

    Returns:
        A tuple containing:
        - direction (int): 1 for long, -1 for short, 0 for do not trade.
        - size (float): A value from 0.0 to 1.0 indicating trade conviction.
    """
    # Step 1: Discretize the float inputs into +1 (positive) or -1 (negative) states.
    m_state = 1 if vals[0] >= 0 else -1
    r_state = 1 if vals[1]  >= 0 else -1
    ls_state = 1 if vals[2]  >= 0 else -1
    plr_state = 1 if vals[3]  >= 0 else -1
    s_state = 1 if vals[4]  >= 0 else -1

    # Step 2: Create a key from the non-momentum states.
    rule_key = (r_state, ls_state, plr_state, s_state)

    # Step 3: Select the appropriate rule book based on momentum and find the decision.
    if m_state == 1:
        direction, size = BULLISH_MOMENTUM_RULES.get(rule_key, (0, 0.0))
    else: # m_state == -1
        direction, size = BEARISH_MOMENTUM_RULES.get(rule_key, (0, 0.0))
        
    return direction, size

# =============================================================================
# HELPER FUNCTION (ADDED FROM HAWKES FOR ORDER BOOK UPDATE)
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
# 🚀 NEW: MULTI-HORIZON DECAY-STATE REGRESSION MODEL (ADAPTED FOR SINGLE DECAY/HORIZON)
# =============================================================================

class DecayStateModel:
    """
    Predicts the future state of the decay influence vector for a specific time horizon.
    """
    def __init__(self, event_types: List[str], decay_rates: np.ndarray, prediction_horizon_seconds: float):
        self.prediction_horizon = prediction_horizon_seconds
        self.event_types = event_types
        self.n_dims = len(event_types)
        self.event_type_map = {name: i for i, name in enumerate(event_types)}
        
        self.decay_rates = decay_rates
        self.n_decays = len(decay_rates)
        self.betas_tiled = np.tile(self.decay_rates, self.n_dims)
        
        self.model = MultiOutputRegressor(Ridge(alpha=1.0))
        self.is_fitted = False
        self.fitting = False
        self.last_score = 0.0 # To store the R² score
        print(f"[MODEL] Initialized DecayStateModel for {self.prediction_horizon}s horizon.")

    def _generate_training_data(self, historical_events: deque) -> tuple:
        """
        Generates training data (X, y) where y is the state `prediction_horizon` seconds after X.
        """
        if len(historical_events) < 10:
            return None, None

        dtype = [('timestamp', 'f8'), ('type_idx', 'i4'), ('size', 'f8')]
        events_arr = np.array(
            [(ev['timestamp'], self.event_type_map[ev['event_type']], np.log1p(ev['size'])) for ev in historical_events],
            dtype=dtype
        )
        events_arr = np.sort(events_arr, order='timestamp')

        start_time = events_arr['timestamp'][0]
        end_time = events_arr['timestamp'][-1]

        sample_times = np.arange(start_time, end_time, SAMPLE_INTERVAL)
        if len(sample_times) < 2:
            return None, None

        sampled_vectors = []
        influence_vector = np.zeros(N_FEATURES)
        last_time = start_time

        for t_sample in sample_times:
            events_to_process = events_arr[(events_arr['timestamp'] > last_time) & (events_arr['timestamp'] <= t_sample)]
            t_current = last_time
            for event in events_to_process:
                delta_t = event['timestamp'] - t_current
                influence_vector *= np.exp(-self.betas_tiled * delta_t)

                idx = event['type_idx']
                influence_vector[idx] += event['size']
                t_current = event['timestamp']
            
            delta_t_final = t_sample - t_current
            influence_vector *= np.exp(-self.betas_tiled * delta_t_final)
            
            sampled_vectors.append(influence_vector.copy())
            last_time = t_sample
        
        sampled_vectors = np.array(sampled_vectors)
        
        # Calculate how many steps to shift y relative to X
        steps = int(round(self.prediction_horizon / SAMPLE_INTERVAL))
        if steps == 0: steps = 1

        if len(sampled_vectors) <= steps:
            return None, None

        # X is the sequence of vectors, y is the sequence shifted by 'steps'
        X = sampled_vectors[:-steps]
        y = sampled_vectors[steps:]
        
        return X, y

    def fit(self, historical_events: deque):
        if self.fitting:
            return
        self.fitting = True
        try:
            # print(f"[MODEL-{self.prediction_horizon}s] Generating training data from {len(historical_events)} events...")
            X, y = self._generate_training_data(historical_events)

            if X is None or X.shape[0] < 50: # Need a reasonable number of samples
                print(f"[MODEL-{self.prediction_horizon}s] Not enough valid time samples to train ({X.shape[0] if X is not None else 0}).")
                return

            print(f"[MODEL-{self.prediction_horizon}s] Fitting Regression model on {X.shape[0]} samples...")
            self.model.fit(X, y)
            self.is_fitted = True
            
            self.last_score = self.model.score(X, y)
            print(f"[MODEL-{self.prediction_horizon}s] Fitting successful. R² score: {self.last_score:.4f}")

        except Exception as e:
            self.is_fitted = False
            print(f"[MODEL-ERROR-{self.prediction_horizon}s] An error occurred during fitting: {e}")
        finally:
            self.fitting = False

# =============================================================================
# BOOKMAP ADDON IMPLEMENTATION (Handlers and main loop)
# =============================================================================
instruments_data: Dict[str, Dict[str, Any]] = {}

def _update_influence_vector(d: Dict[str, Any], event_type_str: str, size: float, timestamp: float):
    # This only needs to be calculated once per event, for the "live" vector
    delta_t = timestamp - d["last_update_time"]
    if delta_t > 0:
        decay_factors = np.exp(-BETA_DECAYS * delta_t) # Use base decays
        # Apply the same decay factor to each group
        for i in range(N_EVENT_TYPES):
            start = i * N_DECAYS
            end = start + N_DECAYS
            d["influence_vector"][start:end] *= decay_factors

    log_size = np.log1p(size)
    event_type_idx = d["event_type_map"][event_type_str]
    start_idx = event_type_idx * N_DECAYS
    end_idx = start_idx + N_DECAYS
    d["influence_vector"][start_idx:end_idx] += log_size
    
    d["last_update_time"] = timestamp


def handle_subscribe_instrument(addon: Any, alias: str, full_name: str, is_crypto: bool, pips: float, size_multiplier: float, instrument_multiplier: float, supported_features: Dict[str, Any]) -> None:
    print(f"[INFO][{alias}] Subscribed to Multi-Horizon Decay-State Model.")
    
    # Create the dictionary of models, one for each prediction horizon
    models = {
        h: DecayStateModel(event_types=EVENT_TYPES, decay_rates=BETA_DECAYS, prediction_horizon_seconds=h)
        for h in PREDICTION_HORIZONS
    }

    d = {
        "alias": alias, "pips": pips, 
        "order_book": bm.create_order_book(),
        "data_lock": threading.Lock(), 
        "historical_events": deque(maxlen=200000),
        "last_refit_time": 0.0, 
        "models": models,
        "indicator_ids": {}, 
        "indicator_req_ids": {},
        "influence_vector": np.zeros(N_FEATURES),
        "last_update_time": time.time(),
        "performance_score": 0.0,
        "performance_counter": 1,
        "last_mid_price": 0.0,
        "event_type_map": {name: i for i, name in enumerate(EVENT_TYPES)},
    }
    instruments_data[alias] = d
    
    # Subscriptions
    bm.subscribe_to_depth(addon, alias, 101)
    bm.subscribe_to_trades(addon, alias, 102)

    # Register indicators for metrics like in Hawkes
    req_id_counter = 201
    for metric in METRICS_TO_PLOT:
        name = metric["name"]
        color_rgb = metric["color"]
        bm.register_indicator(addon, alias, req_id_counter, name, "BOTTOM", color_rgb)
        d["indicator_req_ids"][req_id_counter] = name
        req_id_counter += 1
    name = 'vote'
    color_rgb = (255,255,255)
    bm.register_indicator(addon, alias, req_id_counter, name, "PRIMARY", color_rgb)
    d["indicator_req_ids"][req_id_counter] = name

# Unchanged handlers
def handle_unsubscribe_instrument(addon: Any, alias: str) -> None:
    if alias in instruments_data:
        del instruments_data[alias]
        print(f"[INFO][{alias}] Unsubscribed and cleaned up data.")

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
        
        event_type = None
        event_size = 0.0
        if diff > 1e-9:
            event_type = 'LIMIT_ADD_BID' if is_bid else 'LIMIT_ADD_ASK'
            event_size = diff
        elif diff < -1e-9:
            event_type = 'LIMIT_CANCEL_BID' if is_bid else 'LIMIT_CANCEL_ASK'
            event_size = abs(diff)

        if event_type:
            event = {'timestamp': now, 'event_type': event_type, 'price': price, 'size': event_size}
            d["historical_events"].append(event)
            _update_influence_vector(d, event_type, event_size, now)
        bm.on_depth(d["order_book"], is_bid, price, size)

def on_trade(addon: Any, alias: str, price: int, size: int, is_otc: bool, is_bid_aggressor: bool, is_execution_start: bool, is_execution_end: bool, aggressor_order_id: Any, passive_order_id: Any) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    with d["data_lock"]:
        now = time.time()
        event_type = 'MARKET_BUY' if is_bid_aggressor else 'MARKET_SELL'
        event = {'timestamp': now, 'event_type': event_type, 'price': price, 'size': size}
        d["historical_events"].append(event)
        _update_influence_vector(d, event_type, size, now)
        book_side_to_hit = d["order_book"]["asks" if is_bid_aggressor else "bids"]
        _apply_market_order(book_side_to_hit, size, is_bid_aggressor)


def on_interval(addon: Any, alias: str) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    if not d["order_book"]: return

    bbo = bm.get_bbo(d["order_book"])
    if not bbo or not bbo[0] or not bbo[1]: return
    
    mid_ticks = (bbo[0][0] + bbo[1][0]) / 2.0
    now = time.time()
    
    # === Refitting Logic ===
    if now - d["last_refit_time"] > REFIT_INTERVAL_SECONDS:
        with d["data_lock"]:
            cutoff_timestamp = now - ROLLING_WINDOW_SECONDS
            events_copy = list(d["historical_events"])
            events_in_window = [event for event in events_copy if event['timestamp'] >= cutoff_timestamp]
        
        if len(events_in_window) > 500: # Need a good amount of data
            # Start a fitting thread for each model
            for horizon, model in d["models"].items():
                threading.Thread(target=model.fit, args=(deque(events_in_window),)).start()
        else:
            print(f"[INFO] Skipping refit, only {len(events_in_window)} events in the last {ROLLING_WINDOW_SECONDS}s.")
            
        d["last_refit_time"] = now

    # === Plotting Logic for metrics using fitted coefficients ===
    for horizon, model in d["models"].items():
        if model.is_fitted:
            # Extract the weight matrix (pseudo-alpha)
            W = np.array([est.coef_ for est in model.model.estimators_])
            
            # Define get_coeff similar to Hawkes
            def get_coeff(source_event, target_event):
                try:
                    u_idx = model.event_type_map[target_event]
                    v_idx = model.event_type_map[source_event]
                    return W[u_idx, v_idx]
                except (KeyError, IndexError):
                    return 0.0
            
            vals = []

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
                   
                    bm.add_point(addon, alias, d["indicator_ids"][name], max(min(metric_value,2),-2))
            direction, size = get_trade_signal(vals)
            bm.add_point(addon, alias, d["indicator_ids"]['vote'], mid_ticks + (1 if direction>0 else -1)*size*10)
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
                performance_value = d["performance_score"] / d["performance_counter"]
                bm.add_point(addon, alias, d["indicator_ids"]["Performance Score"], performance_value)
            # --- END of ADDED PERFORMANCE LOGIC ---


# =============================================================================
# BOOKMAP LAUNCH (UNCHANGED)
# =============================================================================
if __name__ == "__main__":
    addon = bm.create_addon()
    bm.add_depth_handler(addon, on_depth)
    bm.add_trades_handler(addon, on_trade)
    bm.add_on_interval_handler(addon, on_interval)
    bm.add_indicator_response_handler(addon, handle_indicator_response)
    bm.start_addon(addon, handle_subscribe_instrument, handle_unsubscribe_instrument)
    bm.wait_until_addon_is_turned_off(addon)