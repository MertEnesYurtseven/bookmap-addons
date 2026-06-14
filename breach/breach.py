import bookmap as bm
import time
import copy
from typing import Any, Dict, List
import collections
import numpy as np
import random
from scipy.optimize import minimize

# =============================================================================
# GLOBAL SETTINGS & CONSTANTS (USER UPDATED)
# =============================================================================
LEVELS_TO_ANALYZE = 1
DEPTH_WINDOW_S = 0.1
FLOW_WINDOW_S = 0.5
HAWKES_PARAM_WINDOW_S = 10.0
SIMULATION_COUNT = 500
PREDICTION_HORIZON_S = 0.5

ESTIMATION_INTERVAL_S = 0.5

# =============================================================================
# DATA STRUCTURES & SETUP
# =============================================================================
instruments_data: Dict[str, Dict[str, Any]] = {}
# EFFICIENT HAWKES LOG-LIKELIHOOD FUNCTION
# =============================================================================
def log_likelihood(params: list, timestamps: np.ndarray, sizes: np.ndarray) -> float:
    """Calculates the negative log-likelihood for a marked exponential Hawkes process."""
    mu, alpha, beta = params
    n = len(timestamps)
    T = timestamps[-1] - timestamps[0]
    
    if mu <= 0 or alpha < 0 or beta <= 0: return np.inf

    inter_event_times = np.diff(timestamps, prepend=timestamps[0])
    A = np.zeros(n)
    for i in range(1, n):
        # CORE FIX: Incorporate the size of the *previous* event into the intensity calculation.
        A[i] = (A[i-1] + alpha * sizes[i-1]) * np.exp(-beta * inter_event_times[i])

    intensities = mu + A
    if np.any(intensities <= 0): return np.inf
        
    sum_log_intensities = np.sum(np.log(intensities))
    
    # The integral term must also account for the influence of sizes.
    integral_term = mu * T + (alpha / beta) * np.sum(sizes * (1 - np.exp(-beta * (timestamps[-1] - timestamps))))
    
    return -(sum_log_intensities - integral_term)

# =============================================================================
# REALISTIC SIMULATION ENGINE
# =============================================================================
def simulate_breach_scenario(mu, alpha, beta, horizon, past_events, historical_sizes):
    total_volume = 0
    now = time.time()
    if not historical_sizes: historical_sizes = [1]
    mean_size = np.mean(historical_sizes)
    
    branching_ratio = (alpha * mean_size) / beta if beta > 0 else float('inf')
    if branching_ratio >= 1.0: return float('inf')
    multiplier = branching_ratio / (1 - branching_ratio) if branching_ratio > 0 else 0
    
    initial_intensity_from_past = 0
    for t_event, size in past_events:
        initial_intensity_from_past += (alpha * size) * np.exp(-beta * (now - t_event))
    
    expected_descendants = initial_intensity_from_past / beta if beta > 0 else 0
    if expected_descendants > 0:
        num_aftershocks = np.random.poisson(expected_descendants)
        if num_aftershocks > 0:
            aftershock_sizes = random.choices(historical_sizes, k=num_aftershocks)
            total_volume += np.sum(aftershock_sizes)
            descendant_volume = np.sum(aftershock_sizes) * multiplier
            if descendant_volume > 0:
                total_volume += np.random.poisson(descendant_volume)

    if mu > 0:
        num_immigrants = np.random.poisson(mu * horizon)
        if num_immigrants > 0:
            immigrant_sizes = random.choices(historical_sizes, k=num_immigrants)
            total_volume += np.sum(immigrant_sizes)
            descendant_volume = np.sum(immigrant_sizes) * multiplier
            if descendant_volume > 0:
                total_volume += np.random.poisson(descendant_volume)
    return total_volume

def handle_subscribe_instrument(
    addon: Any,
    alias: str,
    full_name: str,
    is_crypto: bool,
    pips: float,
    size_multiplier: float,
    instrument_multiplier: float,
    supported_features: Dict[str, Any]
) -> None:
    print(f"[INFO][{alias}] Subscribed. Initializing Breach Probability model with real-time estimation.")
    d = {
        "alias": alias, "order_book": bm.create_order_book(), "prev_orderbook": bm.create_order_book(),
        "indicator_ids": {}, "req_id_map": {}, "start_time": time.time(),
        "depth_hist_bid": collections.deque(maxlen=int(DEPTH_WINDOW_S * 10)),
        "depth_hist_ask": collections.deque(maxlen=int(DEPTH_WINDOW_S * 10)),
        "repost_hist_bid": collections.deque(maxlen=int(FLOW_WINDOW_S * 10)),
        "repost_hist_ask": collections.deque(maxlen=int(FLOW_WINDOW_S * 10)),
        "cancel_hist_bid": collections.deque(maxlen=int(FLOW_WINDOW_S * 10)),
        "cancel_hist_ask": collections.deque(maxlen=int(FLOW_WINDOW_S * 10)),
        "market_buys_log": collections.deque(), "market_sells_log": collections.deque(),
        "last_estimation_time": 0,
        "hawkes_params": {
            'buy': {'mu': 0.1, 'alpha': 0.1, 'beta': 1.0},
            'sell': {'mu': 0.1, 'alpha': 0.1, 'beta': 1.0}
        }
    }
    instruments_data[alias] = d
    
    bm.register_indicator(addon, alias, req_id=7001, indicator_name="Bid Breach Probability", color=(255, 40, 40), graph_type="BOTTOM")
    time.sleep(0.02)
    bm.register_indicator(addon, alias, req_id=7002, indicator_name="Ask Breach Probability", color=(30, 255, 30), graph_type="BOTTOM")
    d["req_id_map"].update({7001: "prob_bid", 7002: "prob_ask"})

    bm.subscribe_to_depth(addon, alias, req_id=101)
    bm.subscribe_to_trades(addon, alias, req_id=102)


# ... (handle_unsubscribe_instrument, handle_indicator_response, on_depth remain the same) ...
def handle_unsubscribe_instrument(addon: Any, alias: str) -> None:
    if alias in instruments_data: del instruments_data[alias]
def handle_indicator_response(addon: Any, req_id: int, indicator_id: int) -> None:
    for alias, d in instruments_data.items():
        if req_id in d["req_id_map"]:
            d["indicator_ids"][d["req_id_map"][req_id]] = indicator_id
            break
def on_depth(addon: Any, alias: str, is_bid: bool, price_level: int, size_level: int) -> None:
    if alias in instruments_data:
        bm.on_depth(instruments_data[alias]["order_book"], is_bid, price_level, size_level)
# =============================================================================
def on_trade(
    addon: Any, alias: str, price_level: int, size_level: int, is_otc: bool, is_bid: bool,
    is_execution_start: bool, is_execution_end: bool, aggressor_order_id: Any, passive_order_id: Any
) -> None:
    if alias in instruments_data:
        if is_bid:
            instruments_data[alias]["market_buys_log"].append((time.time(), size_level))
        else:
            instruments_data[alias]["market_sells_log"].append((time.time(), size_level))




# =============================================================================
# INTERVAL HANDLER
# =============================================================================
def on_interval(addon: Any, alias: str) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    now = time.time()
    order_book = d["order_book"]

    # --- PART A: Calculate Adjusted Depth ---
    prev_bids, curr_bids = d["prev_orderbook"].get("bids", {}), order_book.get("bids", {})
    prev_asks, curr_asks = d["prev_orderbook"].get("asks", {}), order_book.get("asks", {})
    repost_bid, cancel_bid, repost_ask, cancel_ask = 0.0, 0.0, 0.0, 0.0
    
    all_bid_levels = set(prev_bids.keys()).union(curr_bids.keys())
    for level in sorted(list(all_bid_levels), reverse=True)[:LEVELS_TO_ANALYZE]:
        diff = curr_bids.get(level, 0) - prev_bids.get(level, 0)
        if diff > 0: repost_bid += diff
        elif diff < 0: cancel_bid += -diff
    all_ask_levels = set(prev_asks.keys()).union(curr_asks.keys())
    for level in sorted(list(all_ask_levels))[:LEVELS_TO_ANALYZE]:
        diff = curr_asks.get(level, 0) - prev_asks.get(level, 0)
        if diff > 0: repost_ask += diff
        elif diff < 0: cancel_ask += -diff

    d["depth_hist_bid"].append(sum(v for k, v in list(sorted(curr_bids.items(), reverse=True))[:LEVELS_TO_ANALYZE]))
    d["depth_hist_ask"].append(sum(v for k, v in list(sorted(curr_asks.items()))[:LEVELS_TO_ANALYZE]))
    d["repost_hist_bid"].append(repost_bid); d["repost_hist_ask"].append(repost_ask)
    d["cancel_hist_bid"].append(cancel_bid); d["cancel_hist_ask"].append(cancel_ask)

    if now - d["start_time"] < HAWKES_PARAM_WINDOW_S: # Wait for full data window
        d["prev_orderbook"] = copy.deepcopy(order_book)
        return
        
    adj_bid_depth = max(0, np.mean(d["depth_hist_bid"]) - np.mean(d["cancel_hist_bid"]) + np.mean(d["repost_hist_bid"]))
    adj_ask_depth = max(0, np.mean(d["depth_hist_ask"]) - np.mean(d["cancel_hist_ask"]) + np.mean(d["repost_hist_ask"]))

    # --- PART B: Re-estimate Hawkes Parameters periodically ---
    cutoff = now - HAWKES_PARAM_WINDOW_S
    while d["market_buys_log"] and d["market_buys_log"][0][0] < cutoff: d["market_buys_log"].popleft()
    while d["market_sells_log"] and d["market_sells_log"][0][0] < cutoff: d["market_sells_log"].popleft()

    if now - d["last_estimation_time"] > ESTIMATION_INTERVAL_S:
        d["last_estimation_time"] = now
        for side in ['buy', 'sell']:
            log = d[f"market_{side}s_log"]
            if len(log) > 10: 
                # CORE FIX: Extract both timestamps and sizes for the marked estimation.
                timestamps = np.array([ts for ts, size in log])
                sizes = np.array([size for ts, size in log]) 
                
                try:
                    res = minimize(
                        log_likelihood,
                        x0=[0.1, 0.1, 1.0], 
                        # CORE FIX: Pass both timestamps and sizes to the optimizer.
                        args=(timestamps, sizes,), 
                        method='L-BFGS-B',
                        bounds=[(1e-8, None), (1e-8, None), (1e-8, None)]
                    )
                    if res.success:
                        mu, alpha, beta = res.x
                        d["hawkes_params"][side] = {'mu': mu, 'alpha': alpha, 'beta': beta}
                except Exception as e:
                    # In a real scenario, you might want to log the error: print(f"Estimation failed for {side}: {e}")
                    pass 

    # --- PART C: Run Monte Carlo Simulation ---
    params_buy = d["hawkes_params"]['buy']
    params_sell = d["hawkes_params"]['sell']
    historical_buy_sizes = [size for ts, size in d["market_buys_log"]]
    historical_sell_sizes = [size for ts, size in d["market_sells_log"]]
    
    sim_volumes_sell = [simulate_breach_scenario(params_sell['mu'], params_sell['alpha'], params_sell['beta'], PREDICTION_HORIZON_S, d["market_sells_log"], historical_sell_sizes) for _ in range(SIMULATION_COUNT)]
    sim_volumes_buy = [simulate_breach_scenario(params_buy['mu'], params_buy['alpha'], params_buy['beta'], PREDICTION_HORIZON_S, d["market_buys_log"], historical_buy_sizes) for _ in range(SIMULATION_COUNT)]

    # --- PART D: Calculate and Plot Breach Probability ---
    breach_count_bid = sum(1 for vol in sim_volumes_sell if vol > adj_bid_depth)
    prob_breach_bid = breach_count_bid / SIMULATION_COUNT
    
    breach_count_ask = sum(1 for vol in sim_volumes_buy if vol > adj_ask_depth)
    prob_breach_ask = breach_count_ask / SIMULATION_COUNT

    if d["indicator_ids"]:
        bm.add_point(addon, alias, d["indicator_ids"]["prob_bid"], (prob_breach_ask-prob_breach_bid))
        bm.add_point(addon, alias, d["indicator_ids"]["prob_ask"], 0 * 100)

    d["prev_orderbook"] = copy.deepcopy(order_book)

# =============================================================================
# BOOKMAP LAUNCH
# =============================================================================
if __name__ == "__main__":
    addon = bm.create_addon()
    bm.add_indicator_response_handler(addon, handle_indicator_response)
    bm.add_depth_handler(addon, on_depth)
    bm.add_trades_handler(addon, on_trade)
    bm.add_on_interval_handler(addon, on_interval)
    bm.start_addon(addon, handle_subscribe_instrument, handle_unsubscribe_instrument)
    bm.wait_until_addon_is_turned_off(addon)