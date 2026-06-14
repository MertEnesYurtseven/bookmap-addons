import sys
import time
import threading
from typing import Any, Dict, List, Tuple, Optional
from collections import deque
import numpy as np

# Step 1: Update this path to your virtual environment's site-packages directory
# Ensure 'tick' library is installed here.
sys.path.append('/home/mert/Desktop/h2/tick_env/lib/python3.8/site-packages')

import bookmap as bm
from tick.hawkes import HawkesConditionalLaw

# =============================================================================
# GLOBAL SETTINGS & CONSTANTS
# =============================================================================
# --- Modeling Parameters ---
FITTING_WINDOW_SECONDS = 240
REFIT_INTERVAL_SECONDS = 1.0  # Increased slightly to allow metrics to stabilize
EVENT_TYPES = ['MARKET_BUY', 'MARKET_SELL', 'LIMIT_ADD_BID', 'LIMIT_ADD_ASK', 'LIMIT_CANCEL_BID', 'LIMIT_CANCEL_ASK']
N_EVENT_TYPES = len(EVENT_TYPES)

# --- Signal / Trading Parameters ---
BOOK_LEVELS_TO_WATCH = 10
SIGNAL_SMOOTHING_PERIOD = 10
ORDER_SIZE = 10
TAKER_FEE_RATE = 0.0004
SIGNAL_THRESHOLD = 0.1

# --- Hawkes Hyperparameters ---
DELTA_LAG = 0.005
MIN_LAG = 0.01
MAX_LAG = 30.0
N_QUAD = 15
MAX_SUPPORT = 30.0
MIN_SUPPORT = 0.005
CLAW_METHOD = 'log'
QUAD_METHOD = 'gauss'

# --- Metrics Definition ---
# These define which causal relationships (Source -> Target) we compare.
METRICS_TO_PLOT = [
    {
        "name": "Momentum",
        "pair_A": ('MARKET_BUY', 'MARKET_BUY'),       # Does Buying cause more Buying?
        "pair_B": ('MARKET_SELL', 'MARKET_SELL'),     # Does Selling cause more Selling?
        "color": (0, 255, 255)  # Cyan
    },
    {
        "name": "Reactivity",
        "pair_A": ('MARKET_BUY', 'MARKET_SELL'),      # Does Buying trigger Selling? (Mean reversion)
        "pair_B": ('MARKET_SELL', 'MARKET_BUY'),      # Does Selling trigger Buying?
        "color": (255, 165, 0)  # Orange
    },
    {
        "name": "Limit Support",
        "pair_A": ('MARKET_BUY', 'LIMIT_ADD_BID'),    # Do Buys attract Bid Support?
        "pair_B": ('MARKET_SELL', 'LIMIT_ADD_ASK'),   # Do Sells attract Ask Resistance?
        "color": (173, 255, 47)  # GreenYellow
    },
    {
        "name": "Path of Least Resistance",
        "pair_A": ('MARKET_BUY', 'LIMIT_CANCEL_ASK'), # Do Buys scare away Sellers?
        "pair_B": ('MARKET_SELL', 'LIMIT_CANCEL_BID'), # Do Sells scare away Buyers?
        "color": (255, 105, 180)  # HotPink
    },
    {
        "name": "Spoofing Imbalance",
        "pair_A": ('LIMIT_CANCEL_ASK', 'MARKET_BUY'), # Do Cancelled Asks bait Buys?
        "pair_B": ('LIMIT_CANCEL_BID', 'MARKET_SELL'), # Do Cancelled Bids bait Sells?
        "color": (148, 0, 211)  # DarkViolet
    }
]

# =============================================================================
# DATA PREPARATION & MODELING
# =============================================================================

def _apply_market_order(book_side: Dict[int, int], volume: float, is_buy: bool) -> None:
    if not book_side or volume < 1e-9: return
    prices = sorted(book_side.keys(), reverse=not is_buy)
    for price in prices:
        if volume < 1e-9: break
        available_size = book_side.get(price, 0)
        size_to_take = min(volume, available_size)
        book_side[price] -= size_to_take
        volume -= size_to_take
        if book_side[price] < 1e-9:
            del book_side[price]

def _prepare_marked_events(historical_events: deque, event_map: Dict[str, int], start_time: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Converts deque events into tick-library compatible arrays."""
    events_by_type = [[] for _ in range(N_EVENT_TYPES)]
    marks_by_type = [[] for _ in range(N_EVENT_TYPES)]
    
    sorted_events = sorted(list(historical_events), key=lambda x: x['timestamp'])
    
    for event in sorted_events:
        type_idx = event_map[event['event_type']]
        relative_timestamp = event['timestamp'] - start_time
        mark = np.float64(event['size'])
        events_by_type[type_idx].append(relative_timestamp)
        marks_by_type[type_idx].append(mark)
    
    marked_events = []
    for i in range(N_EVENT_TYPES):
        if events_by_type[i]:
            marked_events.append((np.array(events_by_type[i]), np.array(marks_by_type[i])))
        else:
            marked_events.append((np.array([]), np.array([])))
    
    return marked_events

def _fit_hawkes_model(d: Dict[str, Any]):
    """Background thread function to fit the HawkesConditionalLaw."""
    try:
        with d["data_lock"]:
            events_copy = d["historical_events"].copy()

        if len(events_copy) < 50: # Need sufficient events
            d["fitting_in_progress"] = False
            return

        start_time = events_copy[0]['timestamp']
        T = events_copy[-1]['timestamp'] - start_time
        
        marked_events = _prepare_marked_events(events_copy, d["event_type_map"], start_time)
        
        # Ensure we have activity
        active_components = sum(1 for times, _ in marked_events if len(times) > 0)
        if active_components < 2:
            d["fitting_in_progress"] = False
            return 

        hawkes_learner = HawkesConditionalLaw(
            delta_lag=DELTA_LAG, min_lag=MIN_LAG, max_lag=MAX_LAG,
            n_quad=N_QUAD, max_support=MAX_SUPPORT, min_support=MIN_SUPPORT,
            quad_method=QUAD_METHOD, claw_method=CLAW_METHOD, n_threads=-1
        )
        
        hawkes_learner.incremental_fit(marked_events, T=T, compute=True)
        
        # kernel_norms is the Adjacency Matrix (Shape: N x N)
        # adjacency[i, j] = Influence of Source j on Target i
        kernel_norms = hawkes_learner.get_kernel_norms()
        baseline = hawkes_learner.baseline
        
        with d["data_lock"]:
            d["adjacency"] = kernel_norms.copy()
            d["baselines"] = baseline.copy()
            d["is_fitted"] = True
            d["hawkes_learner"] = hawkes_learner
            # print(f"[FITTED] Adjacency Norm: {np.linalg.norm(kernel_norms):.2f}", flush=True)

    except Exception as e:
        print(f"[HAWKES-ERROR] {e}")
        with d["data_lock"]:
            d["is_fitted"] = False
    finally:
        d["fitting_in_progress"] = False

def _calculate_conditional_intensity(current_time: float, historical_events: deque, event_map: Dict[str, int], hawkes_learner: HawkesConditionalLaw) -> np.ndarray:
    """Calculates instantaneous lambda(t) for pressure calculation."""
    intensities = hawkes_learner.baseline.copy()
    n_event_types = len(intensities)
    max_support = hawkes_learner.max_support

    for event in historical_events:
        lag = current_time - event['timestamp']
        if 0 < lag < max_support:
            source_idx = event_map[event['event_type']]
            mark = event['size']
            
            # Efficiently compute influence on all targets
            # We construct a 1-element array for the single lag
            lag_array = np.array([lag])
            
            for target_idx in range(n_event_types):
                kernel_val = hawkes_learner.get_kernel_values(target_idx, source_idx, lag_array)[0]
                intensities[target_idx] += mark * kernel_val
    return np.maximum(0, intensities)

def _calculate_breached_levels(book_side: Dict[int, int], is_ask_side: bool, pressure_rate: float, levels_to_check: int) -> int:
    if not book_side or pressure_rate < 1e-9: return 0
    prices = sorted(book_side.keys(), reverse=not is_ask_side)
    breached = 0
    cumulative_depth = 0.0
    for i in range(min(levels_to_check, len(prices))):
        cumulative_depth += book_side.get(prices[i], 0)
        if pressure_rate > cumulative_depth:
            breached += 1
        else:
            break
    return breached

# =============================================================================
# BOOKMAP ADDON HANDLERS
# =============================================================================
instruments_data: Dict[str, Dict[str, Any]] = {}

def handle_subscribe_instrument(addon: Any, alias: str, full_name: str, is_crypto: bool, pips: float, size_multiplier: float, instrument_multiplier: float, supported_features: Dict[str, Any]) -> None:
    print(f"🚀 [{alias}] Subscribed to Hybrid Hawkes Model.")
    d = {
        "alias": alias, "pips": pips, "size_multiplier": size_multiplier,
        "order_book": bm.create_order_book(),
        "data_lock": threading.Lock(),
        "historical_events": deque(),
        "last_refit_time": 0.0, "fitting_in_progress": False,
        "event_type_map": {name: i for i, name in enumerate(EVENT_TYPES)},
        "is_fitted": False,
        "adjacency": np.zeros((N_EVENT_TYPES, N_EVENT_TYPES)),
        "baselines": np.zeros(N_EVENT_TYPES),
        "last_mid_price": 0,
        "indicator_ids": {}, "indicator_req_ids": {},
        "final_signal_history": deque(maxlen=SIGNAL_SMOOTHING_PERIOD),
        # Metric tracking
        "latest_metrics": {}
    }
    instruments_data[alias] = d
    
    bm.subscribe_to_depth(addon, alias, 101)
    bm.subscribe_to_trades(addon, alias, 102)

    # --- Register Indicators ---
    req_id = 200
    
    # 1. Main Signal Projection (Original Script)
    bm.register_indicator(addon, alias, req_id, 'Signal Projection', "PRIMARY", (255, 255, 0))
    d["indicator_req_ids"][req_id] = 'Signal Projection'
    req_id += 1
    
    # 2. Vote Indicator (From Second Script - The Dots)
    bm.register_indicator(addon, alias, req_id, 'Vote', "PRIMARY", (255, 255, 255))
    d["indicator_req_ids"][req_id] = 'Vote'
    req_id += 1
    
    # 3. Microstructure Metrics (Bottom Panel)
    for metric in METRICS_TO_PLOT:
        bm.register_indicator(addon, alias, req_id, metric["name"], "BOTTOM", metric["color"])
        d["indicator_req_ids"][req_id] = metric["name"]
        req_id += 1

def handle_unsubscribe_instrument(addon: Any, alias: str) -> None:
    if alias in instruments_data: del instruments_data[alias]

def handle_indicator_response(addon: Any, req_id: int, indicator_id: int) -> None:
    for d in instruments_data.values():
        if req_id in d["indicator_req_ids"]:
            name = d["indicator_req_ids"][req_id]
            d["indicator_ids"][name] = indicator_id
            print(f"[{d['alias']}] Registered '{name}' ID: {indicator_id}")

def on_depth(addon: Any, alias: str, is_bid: bool, price: int, size: int) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    with d["data_lock"]:
        book_side = d["order_book"]["bids" if is_bid else "asks"]
        # Simplified event detection logic
        current_size = book_side.get(price, 0)
        diff = size - current_size
        
        # Check if price is within relevant levels to reduce noise
        is_relevant = False
        try:
            sorted_prices = sorted(book_side.keys(), reverse=is_bid)
            if not sorted_prices: is_relevant = True
            elif is_bid and price >= sorted_prices[min(len(sorted_prices)-1, BOOK_LEVELS_TO_WATCH)]: is_relevant = True
            elif not is_bid and price <= sorted_prices[min(len(sorted_prices)-1, BOOK_LEVELS_TO_WATCH)]: is_relevant = True
        except: is_relevant = True

        if is_relevant and abs(diff) > 1e-9:
            evt_type = None
            if diff > 0: evt_type = 'LIMIT_ADD_BID' if is_bid else 'LIMIT_ADD_ASK'
            else: evt_type = 'LIMIT_CANCEL_BID' if is_bid else 'LIMIT_CANCEL_ASK'
            
            d["historical_events"].append({
                'timestamp': time.time(), 'event_type': evt_type, 'size': abs(diff)
            })

        bm.on_depth(d["order_book"], is_bid, price, size)

def on_trade(addon: Any, alias: str, price: int, size: int, is_otc: bool, is_bid_aggressor: bool, is_execution_start: bool, is_execution_end: bool, aggressor_order_id: Any, passive_order_id: Any) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    with d["data_lock"]:
        evt = 'MARKET_BUY' if is_bid_aggressor else 'MARKET_SELL'
        d["historical_events"].append({'timestamp': time.time(), 'event_type': evt, 'size': size})
        # Note: We do not maintain a separate simulated book here, we trust BM's book updates

def on_interval(addon: Any, alias: str) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    now = time.time()

    # --- 1. Maintenance & Fitting ---
    with d["data_lock"]:
        # Prune old events
        cutoff = now - FITTING_WINDOW_SECONDS
        while d["historical_events"] and d["historical_events"][0]['timestamp'] < cutoff:
            d["historical_events"].popleft()
    
    if not d["fitting_in_progress"] and now - d["last_refit_time"] > REFIT_INTERVAL_SECONDS:
        d["fitting_in_progress"] = True
        d["last_refit_time"] = now
        threading.Thread(target=_fit_hawkes_model, args=(d,)).start()

    # --- 2. Calculations ---
    if d.get("is_fitted") and d.get("hawkes_learner"):
        bbo = bm.get_bbo(d["order_book"])
        if not bbo or not bbo[0] or not bbo[1]: return
        mid_ticks = (bbo[0][0] + bbo[1][0]) / 2.0

        with d["data_lock"]:
            events_copy = d["historical_events"].copy()
            learner = d["hawkes_learner"]
            mapping = d["event_type_map"]
            book_copy = d["order_book"].copy()
            # Adjacency: Row=Target, Col=Source
            adjacency = d["adjacency"] 

        # --- A. Original Signal (Projected Price) ---
        intensities = _calculate_conditional_intensity(now, events_copy, mapping, learner)
        rates = {name: intensities[idx] for name, idx in mapping.items()}
        
        bull_press = max(rates['MARKET_BUY'] - rates['LIMIT_ADD_ASK'], 0) + rates['LIMIT_CANCEL_ASK']
        bear_press = max(rates['MARKET_SELL'] - rates['LIMIT_ADD_BID'], 0) + rates['LIMIT_CANCEL_BID']
        
        ask_breach = _calculate_breached_levels(book_copy.get('asks',{}), True, bull_press, BOOK_LEVELS_TO_WATCH)
        bid_breach = _calculate_breached_levels(book_copy.get('bids',{}), False, bear_press, BOOK_LEVELS_TO_WATCH)
        
        signal_val = float(ask_breach - bid_breach) / BOOK_LEVELS_TO_WATCH
        d["final_signal_history"].append(signal_val)
        smoothed_signal = np.mean(list(d["final_signal_history"]))

        # --- B. New Metrics from Coefficients ---
        # Helper to get influence of Source -> Target
        def get_influence(source_name, target_name):
            s_idx = mapping[source_name]
            t_idx = mapping[target_name]
            # Adjacency matrix in tick: [target, source]
            return adjacency[t_idx, s_idx]

        metrics_vals = {}
        for metric in METRICS_TO_PLOT:
            name = metric["name"]
            
            # Tuple structure: (Source, Target)
            pair_A = metric["pair_A"] 
            pair_B = metric["pair_B"]
            
            val_A = get_influence(pair_A[0], pair_A[1])
            val_B = get_influence(pair_B[0], pair_B[1])
            
            # Normalized Ratio: (A - B) / (A + B)
            denom = val_A + val_B
            metric_val = (val_A - val_B) / denom if abs(denom) > 1e-6 else 0.0
            metrics_vals[name] = metric_val
            
            if name in d["indicator_ids"]:
                bm.add_point(addon, alias, d["indicator_ids"][name], metric_val)

 
# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    addon = bm.create_addon()
    bm.add_depth_handler(addon, on_depth)
    bm.add_trades_handler(addon, on_trade)
    bm.add_on_interval_handler(addon, on_interval)
    bm.add_indicator_response_handler(addon, handle_indicator_response)
    bm.start_addon(addon, handle_subscribe_instrument, handle_unsubscribe_instrument)
    bm.wait_until_addon_is_turned_off(addon)