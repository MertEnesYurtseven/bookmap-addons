import sys
import math
import time
import threading
import traceback
from collections import deque
from bisect import bisect_left

# =============================================================================
# SETUP
# =============================================================================
# Update this path if needed
sys.path.append('/home/mert/Desktop/h2/tick_env/lib/python3.8/site-packages')

try:
    import bookmap as bm
    print("✅ Bookmap API loaded.", flush=True)
except ImportError as e:
    print(f"❌ CRITICAL: {e}", flush=True)

# =============================================================================
# CONSTANTS
# =============================================================================
UPDATE_INTERVAL = 0.1
BASE_ALPHA = 0.01
MAX_ALPHA = 0.50
WARMUP_SECONDS = 120
HISTORY_LEN = 3000

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_percentile_rank(buffer: deque, value: float) -> float:
    try:
        if not buffer: return 0.5
        # If value is 0 and buffer is mostly 0s, strictly returning 0 is correct math,
        # but bad for visualization. However, we stick to math:
        # If no volume, no reaction.
        
        data = sorted(buffer)
        idx = bisect_left(data, value)
        rank = idx / len(data)
        return rank
    except:
        return 0.0

def calculate_centroid(book_side: dict, price_start: float, price_end: float, pips: float) -> tuple:
    try:
        # Determine range
        low_p = min(price_start, price_end)
        high_p = max(price_start, price_end)
        
        # FIX: If range is too tight (MA == Price), expand to include at least one tick
        # This allows picking up the immediate L1 wall.
        if (high_p - low_p) < pips:
            low_p -= pips
            high_p += pips

        # Filter relevant levels (Inclusive to catch the wall at the exact price)
        relevant = {p: v for p, v in book_side.items() if low_p <= p <= high_p}
        
        if not relevant:
            # Fallback: if book is empty, return price_end (Current Price) so target = Price
            return (price_end, 0.0)

        total_vol = sum(relevant.values())
        if total_vol == 0: return (price_end, 0.0)

        weighted_sum = sum(p * v for p, v in relevant.items())
        centroid = weighted_sum / total_vol
        
        # Binning
        price_range = high_p - low_p
        ticks = price_range / pips if pips > 0 else 1
        num_bins = int(math.sqrt(max(1, ticks)))
        avg_vol = total_vol / max(1, num_bins)
        
        return centroid, avg_vol
    except Exception as e:
        # traceback.print_exc()
        return (price_end, 0.0)

# =============================================================================
# STATE MANAGEMENT
# =============================================================================

class IndicatorState:
    def __init__(self):
        self.ma = None
        self.simple_ma_sum = 0.0
        self.simple_ma_count = 0
        self.start_time = time.time()
        
        self.interval_buy_vol = 0.0
        self.interval_sell_vol = 0.0
        
        # Seed history with small values so we don't start with a hard 0 baseline
        self.market_impact_history = deque([1.0, 10.0, 50.0], maxlen=HISTORY_LEN) 
        self.limit_density_history = deque([1.0, 10.0, 50.0], maxlen=HISTORY_LEN)
        
        self.last_update_time = 0.0

state_map = {} 
instruments_data = {}

# =============================================================================
# BOOKMAP HANDLERS
# =============================================================================

def handle_subscribe_instrument(addon, alias, full_name, is_crypto, pips, size_multiplier, instrument_multiplier, supported_features):
    print(f"[{alias}] Initializing OFAMA...", flush=True)
    instruments_data[alias] = {
        "pips": pips if pips > 0 else 1.0, # Guard against 0 pips
        "order_book": bm.create_order_book(),
        "lock": threading.Lock(),
        "req_id_map": { 100: "OFAMA", 101: "LIMIT_P", 102: "MARKET_P" },
        "confirmed_ids": {}
    }
    state_map[alias] = IndicatorState()
    
    bm.register_indicator(addon, alias, 100, "OFAMA", "PRIMARY", (255, 255, 0))
    bm.register_indicator(addon, alias, 101, "Limit Strength %", "BOTTOM", (0, 255, 0))
    bm.register_indicator(addon, alias, 102, "Market Pressure %", "BOTTOM", (255, 0, 0))
    
    bm.subscribe_to_depth(addon, alias, 1)
    bm.subscribe_to_trades(addon, alias, 2)

def handle_indicator_response(addon, req_id, indicator_id):
    for alias, data in instruments_data.items():
        if req_id in data["req_id_map"]:
            name = data["req_id_map"][req_id]
            data["confirmed_ids"][name] = indicator_id
            print(f"[{alias}] Indicator '{name}' active (ID: {indicator_id})", flush=True)

def handle_unsubscribe_instrument(addon, alias):
    if alias in instruments_data: del instruments_data[alias]
    if alias in state_map: del state_map[alias]

def on_depth(addon, alias, is_bid, price, size):
    if alias not in instruments_data: return
    try:
        with instruments_data[alias]["lock"]:
            bm.on_depth(instruments_data[alias]["order_book"], is_bid, price, size)
    except: pass

def on_trade(addon, alias, price, size, is_otc, is_bid_aggressor, is_execution_start, is_execution_end, aggressor_order_id, passive_order_id):
    if alias not in state_map: return
    try:
        # Capture volume
        if is_bid_aggressor: state_map[alias].interval_buy_vol += size
        else: state_map[alias].interval_sell_vol += size
    except: pass

def on_interval(addon, alias):
    try:
        if alias not in instruments_data or alias not in state_map: return
        
        st = state_map[alias]
        data = instruments_data[alias]
        
        ts = time.time()
        if ts - st.last_update_time < UPDATE_INTERVAL: return
        st.last_update_time = ts
        
        with data["lock"]:
            bbo = bm.get_bbo(data["order_book"])
            if not bbo or not bbo[0] or not bbo[1]: return 
            
            best_bid, best_ask = bbo[0][0], bbo[1][0]
            mid_price = (best_bid + best_ask) / 2.0
            
            # --- INITIALIZATION ---
            if st.ma is None or st.ma == 0.0:
                st.ma = mid_price
                st.simple_ma_sum = mid_price
                st.simple_ma_count = 1
            else:
                st.simple_ma_sum += mid_price
                st.simple_ma_count += 1
                
            is_long = mid_price >= st.ma
            
            # --- MARKET PRESSURE (ALPHA) ---
            pressure_vol = st.interval_sell_vol if is_long else st.interval_buy_vol
            st.market_impact_history.append(pressure_vol)
            p_pressure = get_percentile_rank(st.market_impact_history, pressure_vol)
            
            # Apply Reactivity
            reactive_pressure = p_pressure ** 3
            alpha = BASE_ALPHA + (MAX_ALPHA - BASE_ALPHA) * reactive_pressure
            
            # --- LIMIT CENTROID (BETA) ---
            book_side = data["order_book"].get("bids" if is_long else "asks", {})
            pips = data["pips"]
            
            centroid_price, avg_bin_vol = calculate_centroid(book_side, st.ma, mid_price, pips)
            
            st.limit_density_history.append(avg_bin_vol)
            p_limit = get_percentile_rank(st.limit_density_history, avg_bin_vol)
            
            # Apply Reactivity
            beta = p_limit ** 3
            
            # --- MA CALCULATION ---
            target_price = (mid_price * (1 - beta)) + (centroid_price * beta)
            custom_ma_next = (st.ma * (1 - alpha)) + (target_price * alpha)
            
            # Warmup
            elapsed = ts - st.start_time
            if elapsed < WARMUP_SECONDS and st.simple_ma_count > 0:
                ratio = elapsed / WARMUP_SECONDS
                simple = st.simple_ma_sum / st.simple_ma_count
                st.ma = (ratio * custom_ma_next) + ((1 - ratio) * simple)
            else:
                st.ma = custom_ma_next
            
            # --- PLOTTING ---
            ids = data["confirmed_ids"]
            if "OFAMA" in ids:
                bm.add_point(addon, alias, ids["OFAMA"], st.ma)
            if "LIMIT_P" in ids:
                bm.add_point(addon, alias, ids["LIMIT_P"], beta)
            if "MARKET_P" in ids:
                bm.add_point(addon, alias, ids["MARKET_P"], reactive_pressure)
            
            # Reset Volumes
            st.interval_buy_vol = 0.0
            st.interval_sell_vol = 0.0

    except Exception:
        # Traceback only if something catastrophic happens
        traceback.print_exc()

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