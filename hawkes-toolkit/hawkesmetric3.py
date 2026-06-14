import sys
# Make sure to replace the path below with the one you found in step 1!
# This forces the script to look for libraries in your virtual environment.
sys.path.append('/home/mert/Desktop/DRW/venv/lib/python3.10/site-packages')
import bookmap as bm
import time
from typing import Any, Dict
from collections import deque
import threading
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import numba as nb

# =============================================================================
# GLOBAL SETTINGS & CONSTANTS
# =============================================================================
ROLLING_WINDOW_SECONDS = 60
REFIT_INTERVAL_SECONDS = 0.5  # Increased to 2s as per your trial; adjust as needed
EVENT_TYPES = ['MARKET_BUY', 'MARKET_SELL', 'LIMIT_ADD_BID', 'LIMIT_ADD_ASK', 'LIMIT_CANCEL_BID', 'LIMIT_CANCEL_ASK']
N_EVENT_TYPES = len(EVENT_TYPES)

METRICS_TO_PLOT = [
    {"name": "Momentum", "pair_A": ('MARKET_BUY', 'MARKET_BUY'), "pair_B": ('MARKET_SELL', 'MARKET_SELL'), "color": (0, 255, 255)},
    {"name": "Reactivity", "pair_A": ('MARKET_BUY', 'MARKET_SELL'), "pair_B": ('MARKET_SELL', 'MARKET_BUY'), "color": (255, 165, 0)},
    {"name": "Limit Support", "pair_A": ('MARKET_BUY', 'LIMIT_ADD_BID'), "pair_B": ('MARKET_SELL', 'LIMIT_ADD_ASK'), "color": (173, 255, 47)},
    {"name": "Path of Least Resistance", "pair_A": ('MARKET_BUY', 'LIMIT_CANCEL_ASK'), "pair_B": ('MARKET_SELL', 'LIMIT_CANCEL_BID'), "color": (255, 105, 180)},
    {"name": "Spoofing Imbalance", "pair_A": ('LIMIT_CANCEL_ASK', 'MARKET_BUY'), "pair_B": ('LIMIT_CANCEL_BID', 'MARKET_SELL'), "color": (148, 0, 211)}
]


@nb.njit
def hawkes_objective_fast(params, all_timestamps, all_types, all_marks, T_max, n_dims):
    """
    Computes the negative log-likelihood and its gradient for a marked multivariate
    Hawkes process with exponential decay using an efficient O(N) algorithm.
    """
    mu = params[0:n_dims]
    alpha = params[n_dims : n_dims + n_dims**2].reshape((n_dims, n_dims))
    beta = params[n_dims + n_dims**2:]

    log_lik = 0.0
    grad = np.zeros_like(params)

    # g will store the recursive sum for the intensity
    g = np.zeros(n_dims, dtype=np.float64)
    # G and H will store recursive sums for the gradient components
    G = np.zeros((n_dims, n_dims), dtype=np.float64) # For d(loglik)/d(alpha)
    H = np.zeros((n_dims, n_dims), dtype=np.float64) # For d(loglik)/d(beta)

    last_t = 0.0
    
    # === Sum of log-intensities part ===
    for i in range(len(all_timestamps)):
        t = all_timestamps[i]
        u = all_types[i]
        mark = all_marks[i]
        
        # Decay the recursive terms forward to the current time t
        delta_t = t - last_t
        if delta_t > 0:
            exp_decay = np.exp(-beta * delta_t)
            g *= exp_decay
            G *= exp_decay.reshape(-1, 1)
            H = H * exp_decay + G * (-delta_t * exp_decay)

        # Intensity lambda_u(t) and its gradient
        # Add a small epsilon for numerical stability
        intensity = mu[u] + np.dot(alpha[u, :], g)
        intensity = max(intensity, 1e-9)
        
        log_lik += np.log(intensity)

        # --- Gradient Calculation ---
        inv_intensity = 1.0 / intensity
        
        # Grad w.r.t mu
        grad[u] += inv_intensity
        
        # Grad w.r.t alpha
        grad_alpha_offset = n_dims + u * n_dims
        for v in range(n_dims):
            grad[grad_alpha_offset + v] += inv_intensity * g[v]
        
        # Grad w.r.t beta
        grad_beta_offset = n_dims + n_dims**2
        for v in range(n_dims):
            grad[grad_beta_offset + v] += inv_intensity * alpha[u, v] * H[v, v]

        # Update recursive terms after the current event
        g[u] += mark * beta[u]
        G[u, u] += mark * beta[u]
        H[u, u] += mark

        last_t = t

    # === Integral part ===
    integral_sum = np.sum(mu) * T_max
    grad[0:n_dims] -= T_max
    
    # Calculate total influence of each event type
    A = np.zeros(n_dims, dtype=np.float64)
    B = np.zeros(n_dims, dtype=np.float64) # For gradient w.r.t beta
    
    for i in range(len(all_timestamps)):
        u = all_types[i]
        mark = all_marks[i]
        time_to_end = T_max - all_timestamps[i]
        
        exp_val = np.exp(-beta[u] * time_to_end)
        
        A[u] += mark * (1.0 - exp_val)
        B[u] += mark * time_to_end * exp_val

    for v in range(n_dims):
        total_alpha_col = np.sum(alpha[:, v])
        integral_sum += total_alpha_col * A[v]
        
        # Grad w.r.t alpha
        grad[n_dims + v : n_dims + n_dims**2 : n_dims] -= A[v]
        
        # Grad w.r.t beta
        grad[n_dims + n_dims**2 + v] -= total_alpha_col * B[v]
        
    log_lik -= integral_sum

    # Return negative log-likelihood and its negative gradient for minimization
    return -log_lik, -grad

# =============================================================================
# 🚀 NEW: MARKED MULTIVARIATE HAWKES PROCESS (MLE IMPLEMENTATION)
# =============================================================================
class MarkedHawkesMLE:
    """
    A from-scratch implementation of a Marked Multivariate Hawkes Process
    fitted using Maximum Likelihood Estimation (MLE) with an efficient O(N) algorithm.
    """
    def __init__(self, event_types: list):
        self.event_types = event_types
        self.n_dims = len(event_types)
        self.event_type_map = {name: i for i, name in enumerate(event_types)}

        self.mu_ = None
        self.alpha_ = None
        self.beta_ = None
        self.is_fitted = False
        self.fitting = False
        print("[MODEL] Initialized MarkedHawkesMLE (Fast O(N) Version).")

    def _format_data(self, historical_events: deque) -> tuple:
        """Converts deque into sorted numpy arrays without using pandas."""
        if not historical_events:
            return None, None, None, 0.0

        # Extract data directly
        timestamps = [ev['timestamp'] for ev in historical_events]
        types_str = [ev['event_type'] for ev in historical_events]
        # Log-transform marks for stability
        marks = [np.log1p(ev['size']) for ev in historical_events]#np.log1p()

        # Convert types to integer indices
        types = [self.event_type_map[ts] for ts in types_str]
        
        # Sort all events by timestamp
        sorted_indices = np.argsort(timestamps)
        all_timestamps = np.array(timestamps, dtype=np.float64)[sorted_indices]
        all_types = np.array(types, dtype=np.int64)[sorted_indices]
        all_marks = np.array(marks, dtype=np.float64)[sorted_indices]

        # Normalize timestamps to start from 0
        start_time = all_timestamps[0]
        all_timestamps -= start_time
        T_max = all_timestamps[-1]
        
        return all_timestamps, all_types, all_marks, T_max

    def fit(self, historical_events: deque):
        if self.fitting:
            # print("[MODEL] Already fitting, skipping this refit.")
            return

        self.fitting = True
        try:
            if len(historical_events) < 100:
                print("[MODEL] Not enough events to fit MLE model.")
                return

            # print(f"[MODEL] Starting MLE fit with {len(historical_events)} events...")
            all_timestamps, all_types, all_marks, T_max = self._format_data(historical_events)
            
            if T_max <= 1e-6: # More robust check for zero duration
                print(f"[MODEL-ERROR] Invalid time duration (T_max is ~0). Skipping fit.")
                return

            # Initial guess
            n_events_per_type = np.bincount(all_types, minlength=self.n_dims)
            initial_mu = np.maximum(n_events_per_type / T_max * 0.5, 1e-4)
            initial_alpha = np.full((self.n_dims, self.n_dims), 0.05 / self.n_dims)
            initial_beta = np.full(self.n_dims, 1.5) # Start with a reasonable decay (e.g., 5 implies a ~0.2s influence)
            
            x0 = np.concatenate([initial_mu, initial_alpha.flatten(), initial_beta])

            if self.is_fitted and self.mu_ is not None:
                # print("[MODEL] Using warm start from previous parameters.")
                x0 = np.concatenate([self.mu_, self.alpha_.flatten(), self.beta_])
            
            mu_alpha_bounds = [(1e-12, None)] * (self.n_dims + self.n_dims**2)
            # Constrain beta to be between a very slow (0.1) and a reasonably fast (10.0) decay
            beta_bounds = [(0.1, 10.0)] * self.n_dims 
            bounds = mu_alpha_bounds + beta_bounds

            # print("[MODEL] Starting numerical optimization (L-BFGS-B)...")
            res = minimize(
                fun=hawkes_objective_fast, # <<< USING THE NEW FAST FUNCTION
                x0=x0,
                args=(all_timestamps, all_types, all_marks, T_max, self.n_dims),
                method='L-BFGS-B',
                bounds=bounds,
                jac=True,
                options={'disp': False, 'maxiter': 1000} # Can often use fewer iterations now
            )
            
            if res.success:
                optimal_params = res.x
                self.mu_ = optimal_params[0:self.n_dims]
                self.alpha_ = optimal_params[self.n_dims : self.n_dims + self.n_dims**2].reshape((self.n_dims, self.n_dims))
                self.beta_ = optimal_params[self.n_dims + self.n_dims**2:]
                self.is_fitted = True
                # print(f"[MODEL] MLE Fitting successful. NLL: {res.fun:.2f}, Iterations: {res.nit}")
            else:
                self.is_fitted = False
                print(f"[MODEL-ERROR] MLE Fitting failed! Message: {res.message}")
        finally:
            self.fitting = False    
        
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
        "historical_events": deque(maxlen=200000),
        "last_refit_time": 0.0, 
        "model": MarkedHawkesMLE(event_types=EVENT_TYPES), # <<< UPDATED MODEL INITIALIZATION
        "indicator_ids": {}, 
        "indicator_req_ids": {}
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
    if not d["order_book"]: return

    bbo = bm.get_bbo(d["order_book"])
    if not bbo or not bbo[0] or not bbo[1]: return
    
    mid_ticks = (bbo[0][0] + bbo[1][0]) / 2.0
    now = time.time()
    
    if now - d["last_refit_time"] > REFIT_INTERVAL_SECONDS:
        cutoff_timestamp = now - ROLLING_WINDOW_SECONDS
        events_copy = list(d["historical_events"])
        events_in_window = [event for event in events_copy if event['timestamp'] > cutoff_timestamp]
        
        if len(events_in_window) > 100:
            threading.Thread(target=d["model"].fit, args=(deque(events_in_window),)).start()
            
        d["last_refit_time"] = now

    if d["model"].is_fitted: # <<< SIMPLIFIED CHECK
        model = d["model"]
        
        # <<< UPDATED FUNCTION TO GET COEFFICIENTS FROM THE ALPHA MATRIX
        def get_coeff(source_event, target_event):
            try:
                u_idx = model.event_type_map[target_event]
                v_idx = model.event_type_map[source_event]
                return model.alpha_[u_idx, v_idx]
            except (KeyError, IndexError):
                return 0.0
        
        vals = {}
        s=0
        for metric in METRICS_TO_PLOT:
            name = metric["name"]
            if name in d["indicator_ids"]:
                pair_A, pair_B = metric["pair_A"], metric["pair_B"]
                coeff_A = get_coeff(pair_A[0], pair_A[1])
                coeff_B = get_coeff(pair_B[0], pair_B[1])
                denominator = coeff_A + coeff_B
                metric_value = 0.0
                if abs(denominator) > 1e-9:
                    metric_value = (coeff_A - coeff_B) / denominator
                vals[name] = metric_value
                s+= 1 if metric_value > 0 else -1
                bm.add_point(addon, alias, d["indicator_ids"][name], metric_value)

        bm.add_point(addon, alias, d["indicator_ids"]['Vote'], mid_ticks+s)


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