import sys
# Step 1: Update the path to your tick virtual environment
sys.path.append('/home/mert/Desktop/h2/tick_env/lib/python3.8/site-packages')

import time
import threading
from typing import Any, Dict, List, Tuple
from collections import deque
import numpy as np

import bookmap as bm
from tick.hawkes import HawkesSumExpKern

# =============================================================================
# GLOBAL SETTINGS & CONSTANTS
# =============================================================================
# The model will be fitted on events from the last 30 seconds
FITTING_WINDOW_SECONDS = 30
# Refit the model every 0.5 seconds to update the parameters
REFIT_INTERVAL_SECONDS = 0.5
EVENT_TYPES = ['MARKET_BUY', 'MARKET_SELL', 'LIMIT_ADD_BID', 'LIMIT_ADD_ASK', 'LIMIT_CANCEL_BID', 'LIMIT_CANCEL_ASK']
N_EVENT_TYPES = len(EVENT_TYPES)
# This is the smallest volume unit we care about. 
VOLUME_BASE_UNIT = 1.0
# Multiple decay rates (betas) for the sum of exponential kernels.
HAWKES_DECAYS = np.array([10.0, 1.0, 0.2, 0.1])
PREDICTION_HORIZON_SECONDS = 2.0
# =============================================================================
# HELPER FUNCTIONS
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

def _prepare_tick_events(historical_events: deque, event_map: Dict[str, int], start_time: float) -> List[np.ndarray]:
    """Converts the event deque into volume-weighted timestamps for tick."""
    events_by_type = [[] for _ in range(N_EVENT_TYPES)]
    sorted_events = sorted(list(historical_events), key=lambda x: x['timestamp'])

    TINY_TIMESTEP = 1e-9 

    for event in sorted_events:
        type_idx = event_map[event['event_type']]
        relative_timestamp = event['timestamp'] - start_time
        
        num_ticks = max(1, round(np.sqrt(event['size']) / VOLUME_BASE_UNIT))
        
        if num_ticks == 1:
            events_by_type[type_idx].append(relative_timestamp)
        else:
            spread_timestamps = [relative_timestamp + i * TINY_TIMESTEP for i in range(num_ticks)]
            events_by_type[type_idx].extend(spread_timestamps)
        
    return [np.sort(np.array(timestamps)) for timestamps in events_by_type]

def _fit_hawkes_model(d: Dict[str, Any]):
    """The target function for the fitting thread."""
    try:
        with d["data_lock"]:
            # Create a deep copy to work on without blocking
            events_copy = d["historical_events"].copy()

        if not events_copy:
            print("[HAWKES] No events in window to fit.")
            return

        start_time = events_copy[0]['timestamp']
        print(f"[HAWKES] Preparing to fit on {len(events_copy)} events...")
        
        tick_events = _prepare_tick_events(events_copy, d["event_type_map"], start_time)
        
        d["hawkes_learner"].fit(tick_events)
        
        with d["data_lock"]:
            d["adjacency"] = d["hawkes_learner"].adjacency.copy()
            d["baselines"] = d["hawkes_learner"].baseline.copy()
            d["is_fitted"] = True
            print(f"[HAWKES] Fitting successful. Baselines: {np.mean(d['baselines']):.2f}, Adjacency Norm: {np.linalg.norm(d['adjacency']):.2f}")

    except Exception as e:
        with d["data_lock"]:
            d["is_fitted"] = False
        print(f"[HAWKES-ERROR] An error occurred during fitting: {e}")
    finally:
        d["fitting_in_progress"] = False

# =============================================================================
# BOOKMAP ADDON IMPLEMENTATION
# =============================================================================
instruments_data: Dict[str, Dict[str, Any]] = {}

def handle_subscribe_instrument(addon: Any, alias: str, full_name: str, is_crypto: bool, pips: float, size_multiplier: float, instrument_multiplier: float, supported_features: Dict[str, Any]) -> None:
    print(f"🚀 [{alias}] Subscribed to Hawkes Process Model.")
    
    d = {
        "alias": alias,
        "order_book": bm.create_order_book(),
        "data_lock": threading.Lock(),
        "historical_events": deque(),
        "last_refit_time": 0.0,
        "fitting_in_progress": False,
        "event_type_map": {name: i for i, name in enumerate(EVENT_TYPES)},
        "hawkes_learner": HawkesSumExpKern(decays=HAWKES_DECAYS, penalty='l2', C=1e4, solver='agd', verbose=False),
        "is_fitted": False,
        "adjacency": np.zeros((N_EVENT_TYPES, N_EVENT_TYPES, len(HAWKES_DECAYS))),
        "baselines": np.zeros(N_EVENT_TYPES),
        "indicator_ids": {}, "indicator_req_ids": {},
        "performance_score": 0.0, "performance_counter": 1,
        "last_mid_price": 0.0,
    }
    instruments_data[alias] = d
    
    bm.subscribe_to_depth(addon, alias, 101)
    bm.subscribe_to_trades(addon, alias, 102)

    req_id_counter = 201
    
    bm.register_indicator(addon, alias, req_id_counter, 'Vote', "PRIMARY", (255, 0, 0))
    d["indicator_req_ids"][req_id_counter] = 'Vote'
    req_id_counter += 1
    # MODIFICATION: Renamed indicator for clarity
    bm.register_indicator(addon, alias, req_id_counter, 'Intensity Imbalance', "BOTTOM", (0, 255, 0))
    d["indicator_req_ids"][req_id_counter] = 'Intensity Imbalance'
    req_id_counter += 1
    bm.register_indicator(addon, alias, req_id_counter, 'Performance Score', "BOTTOM", (0, 0, 255))
    d["indicator_req_ids"][req_id_counter] = 'Performance Score'

def handle_unsubscribe_instrument(addon: Any, alias: str) -> None:
    if alias in instruments_data:
        del instruments_data[alias]
        print(f"[{alias}] Unsubscribed and cleaned up data.")

def handle_indicator_response(addon: Any, req_id: int, indicator_id: int) -> None:
    for d in instruments_data.values():
        if req_id in d["indicator_req_ids"]:
            name = d["indicator_req_ids"][req_id]
            d["indicator_ids"][name] = indicator_id
            print(f"[{d['alias']}] Registered indicator '{name}' with ID {indicator_id}")
            break

def on_depth(addon: Any, alias: str, is_bid: bool, price: int, size: int) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    with d["data_lock"]:
        book_side = d["order_book"]["bids" if is_bid else "asks"]
        diff = size - book_side.get(price, 0)
        
        event_type, event_size = None, 0.0
        if diff > 1e-9:
            event_type, event_size = ('LIMIT_ADD_BID' if is_bid else 'LIMIT_ADD_ASK'), diff
        elif diff < -1e-9:
            event_type, event_size = ('LIMIT_CANCEL_BID' if is_bid else 'LIMIT_CANCEL_ASK'), abs(diff)

        if event_type:
            d["historical_events"].append({'timestamp': time.time(), 'event_type': event_type, 'size': event_size})
        
        bm.on_depth(d["order_book"], is_bid, price, size)

def on_trade(addon: Any, alias: str, price: int, size: int, is_otc: bool, is_bid_aggressor: bool, is_execution_start: bool, is_execution_end: bool, aggressor_order_id: Any, passive_order_id: Any) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    with d["data_lock"]:
        event_type = 'MARKET_BUY' if is_bid_aggressor else 'MARKET_SELL'
        d["historical_events"].append({'timestamp': time.time(), 'event_type': event_type, 'size': size})
        _apply_market_order(d["order_book"]["asks" if is_bid_aggressor else "bids"], size, is_bid_aggressor)

def on_interval(addon: Any, alias: str) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    now = time.time()

    bbo = bm.get_bbo(d["order_book"])
    if not bbo or not bbo[0] or not bbo[1]: return
    mid_ticks = (bbo[0][0] + bbo[1][0]) / 2.0
    
    # === Event History Management (outside lock for initial check) ===
    if d["historical_events"]:
        with d["data_lock"]:
            cutoff = now - FITTING_WINDOW_SECONDS
            while d["historical_events"] and d["historical_events"][0]['timestamp'] < cutoff:
                d["historical_events"].popleft()
    
    # === Refitting Logic ===
    if not d["fitting_in_progress"] and now - d["last_refit_time"] > REFIT_INTERVAL_SECONDS:
        d["fitting_in_progress"] = True
        d["last_refit_time"] = now
        threading.Thread(target=_fit_hawkes_model, args=(d,)).start()

    # === Prediction and Plotting Logic ===
    if d["is_fitted"]:
        intensity_imbalance = 0.0
        direction = 0

        with d["data_lock"]:
            if not d["historical_events"]: return

            # --- PREDICTION & AGGREGATION LOGIC ---
            start_time = d["historical_events"][0]['timestamp']
            tick_events = _prepare_tick_events(d["historical_events"], d["event_type_map"], start_time)
            
            # 1. Define the time window for prediction: from now to 'horizon' seconds in the future.
            current_time_relative = now - start_time
            future_time_relative = current_time_relative + PREDICTION_HORIZON_SECONDS
            intensity_step = 0.1 # This is our dt for integration

            # 2. Get the discretized intensity history up to the future time point.
            tracked_intensity, intensity_times = d["hawkes_learner"].estimated_intensity(
                tick_events, 
                intensity_track_step=intensity_step, 
                end_time=future_time_relative
            )

            if not tracked_intensity or not intensity_times.any():
                return # Not enough data to estimate

            # 3. Numerically integrate the intensity over the future window to get expected event counts.
            # This is done by finding where our future window starts in the returned data...
            start_index = np.searchsorted(intensity_times, current_time_relative)
            
            # ...and then summing the future intensity values (Riemann sum).
            expected_future_events = np.zeros(N_EVENT_TYPES)
            for i in range(N_EVENT_TYPES):
                if i < len(tracked_intensity) and len(tracked_intensity[i]) > start_index:
                    future_intensities = tracked_intensity[i][start_index:]
                    # Integral approximation: sum(value * dt)
                    expected_future_events[i] = np.sum(future_intensities) * intensity_step
            
            # 4. Calculate the imbalance based on the expected number of future bullish vs. bearish events.
            event_map = d["event_type_map"]
            buy_indices = [event_map['MARKET_BUY'], event_map['LIMIT_ADD_BID'], event_map['LIMIT_CANCEL_ASK']]
            sell_indices = [event_map['MARKET_SELL'], event_map['LIMIT_ADD_ASK'], event_map['LIMIT_CANCEL_BID']]
            
            bull_expected_events = sum(expected_future_events[i] for i in buy_indices)
            bear_expected_events = sum(expected_future_events[i] for i in sell_indices)
            total_expected_events = np.sum(expected_future_events)
            
            if total_expected_events > 1e-9:
                intensity_imbalance = (bull_expected_events - bear_expected_events) / total_expected_events
        
        # --- Plotting and Performance (outside lock) ---
        direction = np.sign(intensity_imbalance)
        if 'Intensity Imbalance' in d["indicator_ids"]:
            bm.add_point(addon, alias, d["indicator_ids"]["Intensity Imbalance"], intensity_imbalance)
    
        if 'Vote' in d["indicator_ids"]:
            bm.add_point(addon, alias, d["indicator_ids"]['Vote'], mid_ticks + intensity_imbalance*10)

        # --- Performance Logic ---
        if d["last_mid_price"] > 0:
            price_change = mid_ticks - d["last_mid_price"]
            if price_change != 0 and direction != 0:
                d["performance_counter"] += 1
                d["performance_score"] += 1 if direction * np.sign(price_change) > 0 else -1

        d["last_mid_price"] = mid_ticks
        if "Performance Score" in d["indicator_ids"]:
            performance_value = d["performance_score"] / d["performance_counter"] if d["performance_counter"] > 1 else 0.0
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