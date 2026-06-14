import bookmap as bm
import time
import copy
from typing import Any, Dict, List
import collections
import numpy as np
import random
from scipy.optimize import minimize
import pandas as pd

# =============================================================================
# GLOBAL SETTINGS & CONSTANTS (USER UPDATED)
# =============================================================================
LEVELS_TO_ANALYZE = 1
DEPTH_WINDOW_S = 0.1
FLOW_WINDOW_S = 0.5
HAWKES_PARAM_WINDOW_S = 60.0
SIMULATION_COUNT = 500
PREDICTION_HORIZON_S = 10.0
ESTIMATION_INTERVAL_S = 5
EWMA_ALPHA = 0.2  # Alpha for exponentially weighted moving average
IMBALANCE_SCALE = 0.0  # Scale for imbalance adjustment

# =============================================================================
# DATA STRUCTURES & SETUP
# =============================================================================
instruments_data: Dict[str, Dict[str, Any]] = {}

# =============================================================================
# EFFICIENT MULTIVARIATE HAWKES LOG-LIKELIHOOD FUNCTION
# =============================================================================
# =============================================================================
# EFFICIENT MULTIVARIATE HAWKES LOG-LIKELIHOOD FUNCTION
# =============================================================================
def log_likelihood_multivariate(params: list, events: np.ndarray) -> float:
    """
    Calculates the negative log-likelihood for a 2D marked exponential Hawkes process.
    'events' is a NumPy array of shape (n, 3) with columns: [timestamp, size, type],
    where type 0 is buy and type 1 is sell.
    """
    mu_buy, mu_sell, alpha_bb, alpha_sb, alpha_bs, alpha_ss, beta_buy, beta_sell = params
    n = len(events)
    
    timestamps, sizes, types = events[:, 0], events[:, 1], events[:, 2]
    T = timestamps[-1] - timestamps[0]

    # Parameter validation
    if any(p <= 1e-9 for p in [mu_buy, mu_sell, beta_buy, beta_sell]) or any(p < 0 for p in [alpha_bb, alpha_sb, alpha_bs, alpha_ss]):
        return np.inf

    R_buy = np.zeros(n)
    R_sell = np.zeros(n)
    inter_event_times = np.diff(timestamps, prepend=timestamps[0])

    # === THIS IS THE CORRECTED SECTION ===
    for i in range(1, n):
        prev_type = int(types[i-1])
        prev_size = sizes[i-1]
        
        # 1. First, apply exponential decay to the previous intensity's memory component
        decay_buy = np.exp(-beta_buy * inter_event_times[i])
        decay_sell = np.exp(-beta_sell * inter_event_times[i])
        
        R_buy[i] = R_buy[i-1] * decay_buy
        R_sell[i] = R_sell[i-1] * decay_sell
        
        # 2. Then, add the influence of the most recent event (event i-1)
        if prev_type == 0:  # Previous event was a buy
            R_buy[i] += alpha_bb * prev_size
            R_sell[i] += alpha_sb * prev_size
        else:  # Previous event was a sell
            R_buy[i] += alpha_bs * prev_size
            R_sell[i] += alpha_ss * prev_size
    # === END OF CORRECTION ===
            
    intensities_buy = mu_buy + R_buy
    intensities_sell = mu_sell + R_sell
    
    # Ensure intensity is positive before taking the log
    actual_intensities = np.where(types == 0, intensities_buy, intensities_sell)
    if np.any(actual_intensities <= 0):
        return np.inf
        
    sum_log_intensities = np.sum(np.log(actual_intensities))
    
    # Calculate the integral of the intensity function
    T_end = timestamps[-1]
    time_to_end = T_end - timestamps
    buy_events_mask = (types == 0)
    sell_events_mask = (types == 1)
    
    integral_buy = mu_buy * T \
        + (alpha_bb / beta_buy) * np.sum(sizes[buy_events_mask] * (1 - np.exp(-beta_buy * time_to_end[buy_events_mask]))) \
        + (alpha_bs / beta_buy) * np.sum(sizes[sell_events_mask] * (1 - np.exp(-beta_buy * time_to_end[sell_events_mask])))
    
    integral_sell = mu_sell * T \
        + (alpha_ss / beta_sell) * np.sum(sizes[sell_events_mask] * (1 - np.exp(-beta_sell * time_to_end[sell_events_mask]))) \
        + (alpha_sb / beta_sell) * np.sum(sizes[buy_events_mask] * (1 - np.exp(-beta_sell * time_to_end[buy_events_mask])))
    
    # Return the negative log-likelihood
    return -(sum_log_intensities - (integral_buy + integral_sell))

# =============================================================================
# JOINT HAWKES SIMULATION FOR BOTH SIDES
# =============================================================================
def simulate_hawkes_joint(params, horizon, past_buys, past_sells, historical_sizes):
    mu_buy, mu_sell, alpha_bb, alpha_sb, alpha_bs, alpha_ss, beta_buy, beta_sell = params
    now = time.time()
    
    # Initial R_buy and R_sell from past events
    R_buy = 0.0
    for t_event, size in past_buys:
        R_buy += alpha_bb * size * np.exp(-beta_buy * (now - t_event))
    for t_event, size in past_sells:
        R_buy += alpha_bs * size * np.exp(-beta_buy * (now - t_event))
    
    R_sell = 0.0
    for t_event, size in past_buys:
        R_sell += alpha_sb * size * np.exp(-beta_sell * (now - t_event))
    for t_event, size in past_sells:
        R_sell += alpha_ss * size * np.exp(-beta_sell * (now - t_event))
    
    intensity_buy = mu_buy + R_buy
    intensity_sell = mu_sell + R_sell
    intensity_total = intensity_buy + intensity_sell
    
    t = 0.0
    buy_vol = 0.0
    sell_vol = 0.0
    
    while t < horizon:
        if intensity_total <= 0:
            break
        wait_time = np.random.exponential(1 / intensity_total)
        t += wait_time
        if t >= horizon:
            break
        
        # Decay R over wait_time
        decay_buy = np.exp(-beta_buy * wait_time)
        decay_sell = np.exp(-beta_sell * wait_time)
        R_buy *= decay_buy
        R_sell *= decay_sell
        
        # Current intensities
        current_intensity_buy = mu_buy + R_buy
        current_intensity_sell = mu_sell + R_sell
        current_intensity_total = current_intensity_buy + current_intensity_sell
        
        if np.random.uniform() < current_intensity_total / intensity_total:
            # Accept event
            p_buy = current_intensity_buy / current_intensity_total
            if np.random.uniform() < p_buy:
                # Buy event
                size = random.choice(historical_sizes['buy'] or [1])
                buy_vol += size
                # Update R
                R_buy += alpha_bb * size
                R_sell += alpha_sb * size
            else:
                # Sell event
                size = random.choice(historical_sizes['sell'] or [1])
                sell_vol += size
                # Update R
                R_buy += alpha_bs * size
                R_sell += alpha_ss * size
        
        # Update majorant
        intensity_total = current_intensity_total
    
    return buy_vol, sell_vol

# =============================================================================
# BOOKMAP HANDLERS
# =============================================================================
def handle_subscribe_instrument(
    addon: Any, alias: str, full_name: str, is_crypto: bool, pips: float,
    size_multiplier: float, instrument_multiplier: float, supported_features: Dict[str, Any]
) -> None:
    print(f"[INFO][{alias}] Subscribed. Initializing Multivariate Breach Probability model.")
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
        "hawkes_params": { # mu_buy, mu_sell, alpha_bb, alpha_sb, alpha_bs, alpha_ss, beta_buy, beta_sell
            'values': [0.1, 0.1, 0.1, 0.05, 0.05, 0.1, 1.0, 1.0]
        }
    }
    instruments_data[alias] = d
    
    bm.register_indicator(addon, alias, req_id=7001, indicator_name="Bid Breach Probability", color=(255, 40, 40), graph_type="BOTTOM")
    time.sleep(0.02)
    bm.register_indicator(addon, alias, req_id=7002, indicator_name="Ask Breach Probability", color=(30, 255, 30), graph_type="BOTTOM")
    d["req_id_map"].update({7001: "prob_bid", 7002: "prob_ask"})

    bm.subscribe_to_depth(addon, alias, req_id=101)
    bm.subscribe_to_trades(addon, alias, req_id=102)

def handle_unsubscribe_instrument(addon: Any, alias: str) -> None:
    if alias in instruments_data: del instruments_data[alias]

def handle_indicator_response(addon: Any, req_id: int, indicator_id: int) -> None:
    for alias, d in instruments_data.items():
        if req_id in d["req_id_map"]:
            indicator_name = d["req_id_map"][req_id]

            d["indicator_ids"][d["req_id_map"][req_id]] = indicator_id
            print(f"[DEBUG][{alias}] Successfully registered Indicator ID {indicator_id} for '{indicator_name}'")
            break

def on_depth(addon: Any, alias: str, is_bid: bool, price_level: int, size_level: int) -> None:
    if alias in instruments_data:
        bm.on_depth(instruments_data[alias]["order_book"], is_bid, price_level, size_level)

def on_trade(
    addon: Any, alias: str, price_level: int, size_level: int, is_otc: bool, is_bid: bool,
    is_execution_start: bool, is_execution_end: bool, aggressor_order_id: Any, passive_order_id: Any
) -> None:
    if alias in instruments_data:
        if is_bid: instruments_data[alias]["market_buys_log"].append((time.time(), size_level))
        else: instruments_data[alias]["market_sells_log"].append((time.time(), size_level))

# =============================================================================
# INTERVAL HANDLER
# =============================================================================
def on_interval(addon: Any, alias: str) -> None:
    print('e')
    if alias not in instruments_data: return
    d = instruments_data[alias]
    now = time.time()
    print(f"[{alias}] on_interval function triggered!")
    
    # --- PART A: Calculate Adjusted Depth with EWMA ---
    prev_bids = d["prev_orderbook"].get("bids", {})
    curr_bids = d["order_book"].get("bids", {})
    repost_bid, cancel_bid = 0.0, 0.0
    for level in sorted(list(set(prev_bids.keys()).union(curr_bids.keys())), reverse=True)[:LEVELS_TO_ANALYZE]:
        diff = curr_bids.get(level, 0) - prev_bids.get(level, 0)
        if diff > 0: repost_bid += diff
        elif diff < 0: cancel_bid += -diff

    prev_asks = d["prev_orderbook"].get("asks", {})
    curr_asks = d["order_book"].get("asks", {})
    repost_ask, cancel_ask = 0.0, 0.0
    for level in sorted(list(set(prev_asks.keys()).union(curr_asks.keys())))[:LEVELS_TO_ANALYZE]:
        diff = curr_asks.get(level, 0) - prev_asks.get(level, 0)
        if diff > 0: repost_ask += diff
        elif diff < 0: cancel_ask += -diff

    d["depth_hist_bid"].append(sum(v for _, v in list(sorted(curr_bids.items(), reverse=True))[:LEVELS_TO_ANALYZE]))
    d["depth_hist_ask"].append(sum(v for _, v in list(sorted(curr_asks.items()))[:LEVELS_TO_ANALYZE]))
    d["repost_hist_bid"].append(repost_bid); d["repost_hist_ask"].append(repost_ask)
    d["cancel_hist_bid"].append(cancel_bid); d["cancel_hist_ask"].append(cancel_ask)

    if now - d["start_time"] < HAWKES_PARAM_WINDOW_S:
        d["prev_orderbook"] = copy.deepcopy(d["order_book"])
        return
        
    # Use EWMA
    depth_bid_series = pd.Series(d["depth_hist_bid"])
    repost_bid_series = pd.Series(d["repost_hist_bid"])
    cancel_bid_series = pd.Series(d["cancel_hist_bid"])
    adj_bid_depth = max(0, depth_bid_series.ewm(alpha=EWMA_ALPHA).mean().iloc[-1] - 
                          cancel_bid_series.ewm(alpha=EWMA_ALPHA).mean().iloc[-1] + 
                          repost_bid_series.ewm(alpha=EWMA_ALPHA).mean().iloc[-1])
    
    depth_ask_series = pd.Series(d["depth_hist_ask"])
    repost_ask_series = pd.Series(d["repost_hist_ask"])
    cancel_ask_series = pd.Series(d["cancel_hist_ask"])
    adj_ask_depth = max(0, depth_ask_series.ewm(alpha=EWMA_ALPHA).mean().iloc[-1] - 
                          cancel_ask_series.ewm(alpha=EWMA_ALPHA).mean().iloc[-1] + 
                          repost_ask_series.ewm(alpha=EWMA_ALPHA).mean().iloc[-1])

    # Compute order book imbalance
    total_depth = adj_bid_depth + adj_ask_depth
    if total_depth > 0:
        imbalance = (adj_bid_depth - adj_ask_depth) / total_depth
    else:
        imbalance = 0.0

    # --- PART B: Re-estimate Multivariate Hawkes Parameters ---
    cutoff = now - HAWKES_PARAM_WINDOW_S
    while d["market_buys_log"] and d["market_buys_log"][0][0] < cutoff: d["market_buys_log"].popleft()
    while d["market_sells_log"] and d["market_sells_log"][0][0] < cutoff: d["market_sells_log"].popleft()

    if now - d["last_estimation_time"] > ESTIMATION_INTERVAL_S:
        d["last_estimation_time"] = now
        
        buys = [(ts, size, 0) for ts, size in d["market_buys_log"]]
        sells = [(ts, size, 1) for ts, size in d["market_sells_log"]]
        all_events = sorted(buys + sells, key=lambda x: x[0])

        if len(all_events) > 20:
            try:
                events_array = np.array(all_events)
                initial_guesses = [
                    d["hawkes_params"]['values'],
                    [0.01, 0.01, 0.01, 0.005, 0.005, 0.01, 2.0, 2.0],
                    [1.0, 1.0, 0.5, 0.25, 0.25, 0.5, 0.5, 0.5]
                ]
                bounds = [(0.01, 10)] * 2 + [(1e-7, 1)] * 4 + [(0.1, 10)] * 2
                best_ll = np.inf
                best_params = None
                for ig in initial_guesses:
                    res = minimize(
                        log_likelihood_multivariate,
                        x0=ig,
                        args=(events_array,),
                        method='L-BFGS-B',
                        bounds=bounds
                    )
                    if res.success and res.fun < best_ll:
                        best_ll = res.fun
                        best_params = res.x
                if best_params is not None:
                    d["hawkes_params"]['values'] = best_params
                    print(f"[DEBUG][{alias}] Updated Hawkes params: {best_params}")
            except Exception as e:
                print(f"[ERROR][{alias}] Parameter estimation failed: {e}")

    # --- PART C: Prepare Historical Sizes ---
    historical_sizes = {'buy': [s for _, s in d["market_buys_log"]] or [1], 'sell': [s for _, s in d["market_sells_log"]] or [1]}

    # --- PART D: Run Monte Carlo Simulation ---
    params = d["hawkes_params"]['values']
    past_buys_list = list(d["market_buys_log"])
    past_sells_list = list(d["market_sells_log"])
    
    sim_buy_volumes = []
    sim_sell_volumes = []
    for _ in range(SIMULATION_COUNT):
        buy_vol, sell_vol = simulate_hawkes_joint(params, PREDICTION_HORIZON_S, past_buys_list, past_sells_list, historical_sizes)
        sim_buy_volumes.append(buy_vol)
        sim_sell_volumes.append(sell_vol)
    
    sim_buy_volumes = np.array(sim_buy_volumes)
    sim_sell_volumes = np.array(sim_sell_volumes)
    
    print(f"[DEBUG][{alias}] Mean sim buy vol: {np.mean(sim_buy_volumes)}, Mean sim sell vol: {np.mean(sim_sell_volumes)}")
    print(f"[DEBUG][{alias}] Adj bid depth: {adj_bid_depth}, Adj ask depth: {adj_ask_depth}")

    # --- PART E: Calculate and Plot Breach Probability with Imbalance Adjustment ---
    prob_breach_bid = np.sum(sim_sell_volumes > adj_bid_depth) / SIMULATION_COUNT
    prob_breach_ask = np.sum(sim_buy_volumes > adj_ask_depth) / SIMULATION_COUNT


    avg_sim_buy = np.mean(sim_buy_volumes)
    avg_sim_sell = np.mean(sim_sell_volumes)
    num_buys = len(d["market_buys_log"])
    num_sells = len(d["market_sells_log"])
    
    print(f"[{alias}] | Events: {num_buys} buys, {num_sells} sells | "
          f"Depth: Bid={adj_bid_depth:.2f}, Ask={adj_ask_depth:.2f} | "
          f"Sim Vol: Buy={avg_sim_buy:.2f}, Sell={avg_sim_sell:.2f} | "
          f"==> Prob: BreachBid={prob_breach_bid:.2%}, BreachAsk={prob_breach_ask:.2%}")
    # ============================

    
    # Adjust with imbalance
    # prob_breach_bid *= (1 - IMBALANCE_SCALE * imbalance)
    # prob_breach_ask *= (1 + IMBALANCE_SCALE * imbalance)

    # Clamp to [0,1]
    prob_breach_bid = min(max(prob_breach_bid, 0), 1)
    prob_breach_ask = min(max(prob_breach_ask, 0), 1)

    if "prob_bid" in d["indicator_ids"]:
        bm.add_point(addon, alias, d["indicator_ids"]["prob_bid"], prob_breach_bid * 100)
    if "prob_ask" in d["indicator_ids"]:
        bm.add_point(addon, alias, d["indicator_ids"]["prob_ask"], prob_breach_ask * 100)

    d["prev_orderbook"] = copy.deepcopy(d["order_book"])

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