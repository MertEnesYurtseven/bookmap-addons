import sys
import time
import threading
from typing import Any, Dict, List, Tuple, Optional
from collections import deque
import numpy as np

# Step 1: Update this path to your virtual environment's site-packages directory
sys.path.append('/home/mert/Desktop/h2/tick_env/lib/python3.8/site-packages')

import bookmap as bm
from tick.hawkes import HawkesConditionalLaw

# =============================================================================
# GLOBAL SETTINGS & CONSTANTS
# =============================================================================
FITTING_WINDOW_SECONDS = 30
REFIT_INTERVAL_SECONDS = 0.2
EVENT_TYPES = ['MARKET_BUY', 'MARKET_SELL', 'LIMIT_ADD_BID', 'LIMIT_ADD_ASK', 'LIMIT_CANCEL_BID', 'LIMIT_CANCEL_ASK']

N_EVENT_TYPES = len(EVENT_TYPES)
VOLUME_BASE_UNIT = 1.0
BOOK_LEVELS_TO_WATCH = 10



sma_seconds = 10
# HawkesConditionalLaw parameters
DELTA_LAG = 0.01
MIN_LAG = 0.01
MAX_LAG = 10.0
N_QUAD = 10
MAX_SUPPORT = 10.0
MIN_SUPPORT = 0.01
CLAW_METHOD = 'log'
QUAD_METHOD = 'gauss'

# --- Metrics derived from the Hawkes matrix ---
METRICS_TO_PLOT = [
    {"name": "Momentum", "pair_A": ('MARKET_BUY', 'MARKET_BUY'), "pair_B": ('MARKET_SELL', 'MARKET_SELL'), "color": (0, 255, 255)},
    {"name": "Limit Momentum", "color": (255, 0, 255)},
    {"name": "Baseline Momentum", "color": (255, 255, 0)},
    {"name": "Baseline Limit Momentum", "color": (255, 255, 255)}
    

]

ORDER_SIZE = 10
TAKER_FEE_RATE = 0.0004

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
    """Converts the event deque into marked events for HawkesConditionalLaw."""
    print(f"[DEBUG] Preparing marked events from {len(historical_events)} historical events")
    
    # Group events by type with their timestamps and marks
    events_by_type = [[] for _ in range(N_EVENT_TYPES)]
    marks_by_type = [[] for _ in range(N_EVENT_TYPES)]
    
    sorted_events = sorted(list(historical_events), key=lambda x: x['timestamp'])
    
    event_count_by_type = {event_type: 0 for event_type in EVENT_TYPES}
    
    for event in sorted_events:
        type_idx = event_map[event['event_type']]
        relative_timestamp = event['timestamp'] - start_time
        
        # Use normalized volume as mark
        mark = np.float64(event['size'])
        
        events_by_type[type_idx].append(relative_timestamp)
        marks_by_type[type_idx].append(mark)
        event_count_by_type[event['event_type']] += 1
    
    print(f"[DEBUG] Event counts by type: {event_count_by_type}")
    
    # Create marked events in the format expected by HawkesConditionalLaw
    marked_events = []
    for i in range(N_EVENT_TYPES):
        if events_by_type[i]:
            marked_events.append((
                np.array(events_by_type[i]),
                np.array(marks_by_type[i])
            ))
            print(f"[DEBUG] Component {i} ({EVENT_TYPES[i]}): {len(events_by_type[i])} events")
        else:
            # For components with no events, create empty arrays
            marked_events.append((np.array([]), np.array([])))
            print(f"[DEBUG] Component {i} ({EVENT_TYPES[i]}): 0 events")
    
    return marked_events

def _fit_hawkes_model(d: Dict[str, Any]):
    """The target function for the fitting thread using HawkesConditionalLaw."""
    try:
        with d["data_lock"]:
            events_copy = d["historical_events"].copy()

        if len(events_copy) < 10:
            print("[HAWKES] Not enough events in window to fit. Skipping.")
            d["fitting_in_progress"] = False
            return

        start_time = events_copy[0]['timestamp']
        T = events_copy[-1]['timestamp'] - start_time
        
        marked_events = _prepare_marked_events(events_copy, d["event_type_map"], start_time)
        
        active_components = sum(1 for times, _ in marked_events if len(times) > 0)
        if active_components < N_EVENT_TYPES:
            print(f"[HAWKES-WARN] Only {active_components}/{N_EVENT_TYPES} event types present. Skipping fit.")
            d["fitting_in_progress"] = False
            return 

        print(f"[HAWKES] Preparing to fit on {len(events_copy)} events over {T:.2f}s...")
        
        # --- NEW: Re-initialize the learner for a clean fit ---
        hawkes_learner = HawkesConditionalLaw(
            delta_lag=DELTA_LAG, min_lag=MIN_LAG, max_lag=MAX_LAG,
            n_quad=N_QUAD, max_support=MAX_SUPPORT, min_support=MIN_SUPPORT,
            quad_method=QUAD_METHOD, claw_method=CLAW_METHOD, n_threads=-1
        )
        
        # --- NEW: Use incremental_fit with the direct list of components ---
        # It takes the realization directly, not wrapped in another list.
        # compute=True ensures it solves for the kernels immediately.
        hawkes_learner.incremental_fit(marked_events, T=T, compute=True)
        
        # Get the results
        kernel_norms = hawkes_learner.get_kernel_norms()
        baseline = hawkes_learner.baseline
        
        with d["data_lock"]:
            d["adjacency"] = kernel_norms.copy()
            d["baselines"] = baseline.copy()

            d["is_fitted"] = True
            print(f"[HAWKES] Fitting successful. Adjacency matrix is {d['adjacency'].shape}")

    except Exception as e:
        with d["data_lock"]:
            d["is_fitted"] = False
        print(f"[HAWKES-ERROR] An error occurred during fitting: {e}")
        import traceback
        traceback.print_exc()
    finally:
        d["fitting_in_progress"] = False

# =============================================================================
# BOOKMAP ADDON IMPLEMENTATION (Rest of the code remains the same)
# =============================================================================
instruments_data: Dict[str, Dict[str, Any]] = {}

def send_market_order(addon: Any, alias: str, is_buy: bool, size: int):
    order_params = bm.OrderSendParameters(alias, is_buy, abs(size))
    bm.send_order(addon, order_params)
    side = "BUY" if is_buy else "SELL"
    print(f"[TRADE][{alias}] Market order: {side} {size}", flush=True)

def flatten_position(addon: Any, alias: str, current_price: float, data: Dict[str, Any]):
    pos = data["position"]
    if pos == 0:
        return

    avg_entry = data.get("avg_entry", current_price)

    if pos > 0: # Long position
        gross_profit = (current_price - avg_entry) * pos
    else: # Short position
        gross_profit = (avg_entry - current_price) * abs(pos)

    closing_trade_value = abs(pos) * current_price
    commission = closing_trade_value * TAKER_FEE_RATE

    net_profit = gross_profit - commission
    data["balance"] += net_profit
    
    print(f"[DEBUG][{alias}] Flatten pos {pos} at {current_price:.4f}, GrossP={gross_profit:.4f}, Fee={commission:.4f}, NetP={net_profit:.4f}, newBal={data['balance']:.2f}")

    if pos > 0:
        send_market_order(addon, alias, is_buy=False, size=pos*data['size_multiplier'])
    else:
        send_market_order(addon, alias, is_buy=True, size=abs(pos)*data['size_multiplier'])
        
    data["position"] = 0
    data["avg_entry"] = None

def enter_position(addon: Any, alias: str, is_long: bool, current_price: float, data: Dict[str, Any]):
    pos = data["position"]

    if (pos > 0 and not is_long) or (pos < 0 and is_long):
        flatten_position(addon, alias, current_price, data)

    if data["position"] == 0:
        data["avg_entry"] = current_price

    size = ORDER_SIZE
    
    trade_value = size * current_price
    commission = trade_value * TAKER_FEE_RATE
    
    data["balance"] -= commission
    data["position"] += (1 if is_long else -1) * size
    
    send_market_order(addon, alias, is_buy=is_long, size=size*data['size_multiplier'])
    print(f"[DEBUG][{alias}] Enter {'LONG' if is_long else 'SHORT'}, Fee={commission:.4f} => pos={data['position']} avgEntry={data['avg_entry']:.4f} bal={data['balance']:.2f}")


def handle_subscribe_instrument(addon: Any, alias: str, full_name: str, is_crypto: bool, pips: float, size_multiplier: float, instrument_multiplier: float, supported_features: Dict[str, Any]) -> None:
    print(f"🚀 [{alias}] Subscribed to Hawkes Conditional Law Model.")
    
    # Initialize HawkesConditionalLaw learner
    hawkes_learner = HawkesConditionalLaw(
        delta_lag=DELTA_LAG,
        min_lag=MIN_LAG,
        max_lag=MAX_LAG,
        n_quad=N_QUAD,
        max_support=MAX_SUPPORT,
        min_support=MIN_SUPPORT,
        quad_method=QUAD_METHOD,
        claw_method=CLAW_METHOD,
        n_threads=1
    )
    
    d = {
        "alias": alias,
        "pips": pips,
        "size_multiplier": size_multiplier,
        "order_book": bm.create_order_book(),
        "data_lock": threading.Lock(),
        "historical_events": deque(),
        "last_refit_time": 0.0,
        "fitting_in_progress": False,
        "event_type_map": {name: i for i, name in enumerate(EVENT_TYPES)},
        
        "hawkes_learner": hawkes_learner,
        "is_fitted": False,
        "adjacency": np.zeros((N_EVENT_TYPES, N_EVENT_TYPES)),
        "baselines": np.zeros(N_EVENT_TYPES),
        "position": 0,
        "avg_entry": None,
        "balance": 0.0,
        "indicator_ids": {}, "indicator_req_ids": {},
        "performance_score": 0.0, "performance_counter": 1,
        "last_mid_price": 0.0, 
        "momentum_history": deque(maxlen=10),
        "limit_momentum_history": deque(maxlen=10),
        "baseline_limit_momentum_history": deque(maxlen=10),
        "baseline_momentum_history": deque(maxlen=10),
        "sma_price": deque(maxlen=int(sma_seconds*10)),
        'last_sma': 0.0
    }
    instruments_data[alias] = d
    
    bm.subscribe_to_depth(addon, alias, 101)
    bm.subscribe_to_trades(addon, alias, 102)

    req_id_counter = 201
    
    # Register the primary trading signal indicator
    bm.register_indicator(addon, alias, req_id_counter, 'vote', "BOTTOM", (255, 255, 255))
    d["indicator_req_ids"][req_id_counter] = 'vote'
    req_id_counter += 1
    bm.register_indicator(addon, alias, req_id_counter, 'sma', "PRIMARY", (0, 0, 0))
    d["indicator_req_ids"][req_id_counter] = 'sma'
    req_id_counter += 1

    for metric in METRICS_TO_PLOT:
        name = metric["name"]
        color_rgb = metric["color"]
        bm.register_indicator(addon, alias, req_id_counter, name, "BOTTOM", color_rgb)
        d["indicator_req_ids"][req_id_counter] = name
        req_id_counter += 1
        
    bm.register_indicator(addon, alias, req_id_counter, 'Position', "BOTTOM", (0, 255, 0))
    d["indicator_req_ids"][req_id_counter] = 'Position'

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

        is_within_levels = False
        try:
            if is_bid:
                bid_prices = sorted(d["order_book"]["bids"].keys(), reverse=True)
                if len(bid_prices) < BOOK_LEVELS_TO_WATCH:
                    is_within_levels = True
                else:
                    price_boundary = bid_prices[BOOK_LEVELS_TO_WATCH - 1]
                    if price >= price_boundary:
                        is_within_levels = True
            else: # is_ask
                ask_prices = sorted(d["order_book"]["asks"].keys())
                if len(ask_prices) < BOOK_LEVELS_TO_WATCH:
                    is_within_levels = True
                else:
                    price_boundary = ask_prices[BOOK_LEVELS_TO_WATCH - 1]
                    if price <= price_boundary:
                        is_within_levels = True
        except IndexError:
            is_within_levels = False
        
        if is_within_levels:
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
    d['sma_price'].append(mid_ticks)
    bid_info, ask_info = bbo
    best_bid = bid_info[0]
    best_ask = ask_info[0]
    
    with d["data_lock"]:
        cutoff = now - FITTING_WINDOW_SECONDS
        while d["historical_events"] and d["historical_events"][0]['timestamp'] < cutoff:
            d["historical_events"].popleft()
    
    # === Refitting Logic ===
    if not d["fitting_in_progress"] and now - d["last_refit_time"] > REFIT_INTERVAL_SECONDS:
        d["fitting_in_progress"] = True
        d["last_refit_time"] = now
        threading.Thread(target=_fit_hawkes_model, args=(d,)).start()

    # === Plotting & Signal Logic ===
    if d["is_fitted"]:
        adjacency_matrix = d["adjacency"]
        event_map = d["event_type_map"]

        print(f"[DEBUG] Using adjacency matrix of shape: {adjacency_matrix.shape}")

        # Helper to get coefficients from the Hawkes matrix
        def get_coeff(source_event, target_event):
            try:
                source_idx = event_map[source_event]
                target_idx = event_map[target_event]
                return adjacency_matrix[target_idx, source_idx]
            except KeyError:
                return 0.0

        # Calculate all individual metric components
        mom_coeff_A = get_coeff('MARKET_BUY', 'MARKET_BUY')
        mom_coeff_B = get_coeff('MARKET_SELL', 'MARKET_SELL')
        mom_denom = mom_coeff_A + mom_coeff_B
        momentum_value = (mom_coeff_A - mom_coeff_B) / mom_denom if abs(mom_denom) > 1e-9 else 0.0

        ls_coeff_A = get_coeff('MARKET_BUY', 'LIMIT_ADD_BID')
        ls_coeff_B = get_coeff('MARKET_SELL', 'LIMIT_ADD_ASK')
        ls_denom = ls_coeff_A + ls_coeff_B
        limit_support_value = (ls_coeff_A - ls_coeff_B) / ls_denom if abs(ls_denom) > 1e-9 else 0.0

        plr_coeff_A = get_coeff('MARKET_BUY', 'LIMIT_CANCEL_ASK')
        plr_coeff_B = get_coeff('MARKET_SELL', 'LIMIT_CANCEL_BID')
        plr_denom = plr_coeff_A + plr_coeff_B
        plr_value = (plr_coeff_A - plr_coeff_B) / plr_denom if abs(plr_denom) > 1e-9 else 0.0
        
        buy_absorb_coeff = get_coeff('MARKET_BUY', 'LIMIT_ADD_ASK')
        buy_continue_coeff = get_coeff('MARKET_BUY', 'LIMIT_CANCEL_ASK')
        buy_denom = buy_absorb_coeff + buy_continue_coeff
        buy_absorption = (buy_absorb_coeff - buy_continue_coeff) / buy_denom if abs(buy_denom) > 1e-9 else 0.0

        sell_absorb_coeff = get_coeff('MARKET_SELL', 'LIMIT_ADD_BID')
        sell_continue_coeff = get_coeff('MARKET_SELL', 'LIMIT_CANCEL_BID')
        sell_denom = sell_absorb_coeff + sell_continue_coeff
        sell_absorption = (sell_absorb_coeff - sell_continue_coeff) / sell_denom if abs(sell_denom) > 1e-9 else 0.0
        
        openness_numerator = -buy_absorption + sell_absorption
        openness_denominator = abs(buy_absorption) + abs(sell_absorption)
        openness_value = openness_numerator / openness_denominator if abs(openness_denominator) > 1e-9 else 0.0
        
        # Calculate the new composite "Limit Momentum" indicator
        limit_momentum_value = (limit_support_value + plr_value )/2  #3.0+ openness_value

        d["momentum_history"].append(max(min(momentum_value, 1), -1))
        d["limit_momentum_history"].append(max(min(limit_momentum_value, 1), -1))
        
        try:
            d["baseline_momentum_history"].append(max(min((d['baselines'][0]-d['baselines'][1])/sum(d['baselines'][:2]), 1), -1))
        except:
            d["baseline_momentum_history"].append(0)

        try:
            d["baseline_limit_momentum_history"].append(max(min((d['baselines'][2]-d['baselines'][3]-d['baselines'][4]+d['baselines'][5])/sum(d['baselines'][2:]), 1), -1))
        except:
            d["baseline_limit_momentum_history"].append(0)
        # 2. Calculate the Simple Moving Average (SMA)
        # np.mean works correctly even if the deque isn't full yet
        sma_momentum = np.mean(d["momentum_history"]) if d["momentum_history"] else 0.0
        sma_limit_momentum = np.mean(d["limit_momentum_history"]) if d["limit_momentum_history"] else 0.0
        baseline_momentum_sma = np.mean(d["baseline_momentum_history"]) if d["baseline_momentum_history"] else 0.0
        baseline_limit_momentum_sma = np.mean(d["baseline_limit_momentum_history"]) if d["baseline_limit_momentum_history"] else 0.0
        sma_price = np.mean(d['sma_price'])
        # Plot the final indicators
        if "Momentum" in d["indicator_ids"]:
            bm.add_point(addon, alias, d["indicator_ids"]["Momentum"], max(min(sma_momentum , 2), -2))
        
        if "Limit Momentum" in d["indicator_ids"]:
            bm.add_point(addon, alias, d["indicator_ids"]["Limit Momentum"], max(min(sma_limit_momentum, 2), -2))

        if "Baseline Momentum" in d["indicator_ids"]:
            bm.add_point(addon, alias, d["indicator_ids"]["Baseline Momentum"], max(min(baseline_momentum_sma, 2), -2))
        if "Baseline Limit Momentum" in d["indicator_ids"]:
            bm.add_point(addon, alias, d["indicator_ids"]["Baseline Limit Momentum"], max(min(baseline_limit_momentum_sma, 2), -2))
        if "sma" in d["indicator_ids"]:
            bm.add_point(addon, alias, d["indicator_ids"]["sma"], sma_price)
        import math

        def get_interaction_signal(
            taker_baseline: float, 
            taker_excitation: float, 
            maker_baseline: float, 
            maker_excitation: float
        ) -> float:
            """
            Calculates a final signal based on a non-linear interaction model.

            This function processes two pairs of signals (taker and maker) through a
            set of rules that amplify confirming signals and suppress diverging ones,
            then sums the results.

            Args:
                taker_baseline: The underlying baseline for market order flow [-1, 1].
                taker_excitation: The self-excitation momentum for market orders [-1, 1].
                maker_baseline: The underlying baseline for limit order book changes [-1, 1].
                maker_excitation: The response of the limit order book to market flow [-1, 1].

            Returns:
                The final combined signal.
            """

            def _calculate_result(b: float, e: float) -> float:
                """Helper function to apply the interaction rules to one pair."""
                
                # Handle the zero baseline case to avoid math domain errors
                if -1e-9 < b < 1e-9:
                    return 0.0

                # Case 1: Bullish Confirmation (b > 0, e > 0)
                # Amplifies the positive baseline.
                if b > 0 and e > 0:
                    return (1 + b)**(1 + e)

                # Case 2: Bullish Exhaustion (b > 0, e < 0)
                # Suppresses the positive baseline.
                if b > 0 and e <= 0:
                    return (1 + b)**e
                
                # --- Handle Negative Baselines using the corrected method ---
                # Base value for negative calculations: abs(b - 1)
                neg_base = abs(b - 1)

                # Case 3: Bearish Confirmation (b < 0, e < 0)
                # Amplifies the negative baseline (makes it more negative).
                if b < 0 and e < 0:
                    exponent = -1 - e
                    return -(neg_base**exponent)

                # Case 4: Bearish Absorption (b < 0, e > 0)
                # Suppresses the negative baseline (pulls it toward zero).
                if b < 0 and e >= 0:
                    exponent = -e
                    return -(neg_base**exponent)
                    
                return 0.0 # Should not be reached, but as a fallback.

            # Calculate the result for each pair of signals
            market_interaction_result = _calculate_result(taker_baseline, taker_excitation)
            limit_interaction_result = _calculate_result(maker_baseline, maker_excitation)
            
            # The final signal is the sum of the two interaction results
            final_signal = market_interaction_result + limit_interaction_result #+ correction
            
            return final_signal
        final_signal = get_interaction_signal(baseline_momentum_sma,sma_momentum,baseline_limit_momentum_sma,sma_limit_momentum) 
        direction, size = np.sign(final_signal), abs(final_signal)

        if 'vote' in d["indicator_ids"]:
            bm.add_point(addon, alias, d["indicator_ids"]['vote'], final_signal)#mid_ticks + direction * size * 10

        ba = best_ask * d["pips"]
        bb = best_bid * d["pips"]
        
        # === TRADING LOGIC ===
        pos = d["position"]
        
        # 1. HANDLE EXITS FIRST (SMA Crossover Stop)
        # If we are long and the price has crossed below the SMA, get out.
        if pos > 0 and mid_ticks < sma_price:
            print(f"[EXIT-LONG] Mid price ({mid_ticks:.2f}) crossed below SMA ({sma_price:.2f}). Flattening.")
            flatten_position(addon, alias, bb, d)
            
        # If we are short and the price has crossed above the SMA, get out.
        elif pos < 0 and mid_ticks > sma_price:
            print(f"[EXIT-SHORT] Mid price ({mid_ticks:.2f}) crossed above SMA ({sma_price:.2f}). Flattening.")
            flatten_position(addon, alias, ba, d)

        # 2. HANDLE ENTRIES SECOND (Signal + SMA Filter)
        # Note: We re-check the position status in case it was just flattened.
        current_pos = d["position"] # Get the potentially updated position

        # Entry condition for a new LONG position
        if final_signal > 0 and mid_ticks > sma_price:
            # If we are currently short, the first entry call will flatten it.
            # Subsequent calls will accumulate the long position.
            if current_pos <= 0:
                flatten_position(addon, alias, ba, d) # Ensure we are flat before entering long
            enter_position(addon, alias, True, ba, d)

        # Entry condition for a new SHORT position
        elif final_signal < 0 and mid_ticks < sma_price:
            # If we are currently long, the first entry call will flatten it.
            # Subsequent calls will accumulate the short position.
            if current_pos >= 0:
                flatten_position(addon, alias, bb, d) # Ensure we are flat before entering short
            enter_position(addon, alias, False, bb, d)

        # Update balance and last known values
        balance = d['balance']
        d['last_sma'] = sma_price
        d['last_mid_price'] = mid_ticks
        if "Profit" in d["indicator_ids"]:
            bm.add_point(addon, alias, d["indicator_ids"]["Position"], pos)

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