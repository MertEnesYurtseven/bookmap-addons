import sys
# Make sure to replace the path below with the one you found in step 1!
# This forces the script to look for libraries in your virtual environment.
sys.path.append('/home/mert/Desktop/DRW/venv/lib/python3.10/site-packages')
import bookmap as bm
import time
from typing import Any, Dict, List, Tuple
from collections import deque
import threading
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
# = an============================================================================
# GLOBAL SETTINGS & CONSTANTS
# =============================================================================
ROLLING_WINDOW_SECONDS = 60
REFIT_INTERVAL_SECONDS = 0.5 
EVENT_TYPES = ['MARKET_BUY', 'MARKET_SELL', 'LIMIT_ADD_BID', 'LIMIT_ADD_ASK', 'LIMIT_CANCEL_BID', 'LIMIT_CANCEL_ASK']
N_EVENT_TYPES = len(EVENT_TYPES)

# Decay rates (betas), corresponding to mean lifetimes of:  0.5s, 1.0s, 5.0s
BETA_DECAYS = np.array([ 2.0, 1.0, 0.2])
N_DECAYS = len(BETA_DECAYS)
N_FEATURES = N_EVENT_TYPES * N_DECAYS

# Settings for the regression models (Layer 1)
SAMPLE_INTERVAL = 0.1  # Sample the state every 0.1 seconds
PREDICTION_HORIZONS = [1.0, 10.0] # The 4 prediction intervals in seconds

# 🚀 NEW: Settings for the Price Efficiency Forecaster (Layer 2)
FORECASTER_WINDOW_SECONDS = 480
FORECASTER_SAMPLE_INTERVAL = 0.5
FORECASTER_REFIT_INTERVAL = 2.0
FORECASTER_PREDICTION_HORIZON = 5.0
FORECASTER_N_FEATURES = (N_FEATURES * N_FEATURES) * len(PREDICTION_HORIZONS)


# =============================================================================
#  LAYER 1: MULTI-HORIZON DECAY-STATE REGRESSION MODEL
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

                start_idx = event['type_idx'] * self.n_decays
                end_idx = start_idx + self.n_decays
                influence_vector[start_idx:end_idx] += event['size']
                t_current = event['timestamp']
            
            delta_t_final = t_sample - t_current
            influence_vector *= np.exp(-self.betas_tiled * delta_t_final)
            
            sampled_vectors.append(influence_vector.copy())
            last_time = t_sample
        
        sampled_vectors = np.array(sampled_vectors)
        
        steps = int(round(self.prediction_horizon / SAMPLE_INTERVAL))
        if steps == 0: steps = 1

        if len(sampled_vectors) <= steps:
            return None, None

        X = sampled_vectors[:-steps]
        y = sampled_vectors[steps:]
        
        return X, y

    def fit(self, historical_events: deque):
        if self.fitting:
            return
        self.fitting = True
        try:
            X, y = self._generate_training_data(historical_events)

            if X is None or X.shape[0] < 50:
                return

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
# 🚀 NEW: PRICE EFFICIENCY FORECASTER (LAYER 2)
# =============================================================================

def _calculate_price_efficiency(start_time: float, end_time: float, price_history: deque) -> float:
    """Calculates price efficiency: change / sum_of_absolute_moves."""
    relevant_prices = [p for t, p in price_history if start_time <= t < end_time]
    if not relevant_prices:
        return 0.0

    start_price = relevant_prices[0]
    end_price = relevant_prices[-1]
    
    price_moves = np.diff(relevant_prices)
    sum_abs_moves = np.sum(np.abs(price_moves))

    if sum_abs_moves < 1e-9: # Avoid division by zero if price hasn't moved
        return 0.0

    return (end_price - start_price) / sum_abs_moves

class PriceEfficiencyForecaster:
    def __init__(self):
        # 1. Create a processing pipeline. This ensures that the data is first
        #    scaled (critical for PCA) and then reduced to 16 components.
        self.pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=16))
        ])

        # 2. The regressor model that will be trained on the PCA-transformed data.
        self.model = RandomForestRegressor(
            n_estimators=50, 
            max_depth=10, 
            random_state=42, 
            n_jobs=-1 # Use all available CPU cores
        )
        
        # 3. Data storage and state management attributes.
        # Use a deque to automatically manage the rolling window of historical data.
        self.historical_data = deque(maxlen=int(FORECASTER_WINDOW_SECONDS / FORECASTER_SAMPLE_INTERVAL) + 5)
        self.is_fitted = False
        self.fitting = False
        self.last_prediction = 0.0
        self.lock = threading.Lock() # Ensures thread safety for fitting and prediction
        
        print(f"[FORECASTER] Initialized with StandardScaler -> PCA(n_components=16) -> RandomForest.")

    def add_data_point(self, timestamp: float, features: np.ndarray):
        """
        Adds a new feature set (raw coefficients) to the historical data buffer.
        """
        # The features are stored in their original high-dimensional form.
        # The pipeline will handle transformation during the fitting process.
        self.historical_data.append((timestamp, features))

    def fit(self, price_history: deque):
        """
        Fits the entire pipeline and the regressor model on the historical data.
        This method is designed to be run in a separate thread.
        """
        if self.fitting or len(self.historical_data) < 50: # Require a minimum number of samples to train
            return

        # Acquire lock to prevent race conditions with prediction or data addition
        with self.lock:
            self.fitting = True
            try:
                now = time.time()
                X_train, y_train = [], []
                
                # Create training labels (y) by calculating future price efficiency for past data points
                for timestamp, features in self.historical_data:
                    target_end_time = timestamp + FORECASTER_PREDICTION_HORIZON
                    if target_end_time < now:
                        target = _calculate_price_efficiency(timestamp, target_end_time, price_history)
                        X_train.append(features)
                        y_train.append(target)
                
                if len(X_train) < 50:
                    print(f"[FORECASTER] Not enough labeled samples to train ({len(X_train)}).")
                    self.fitting = False
                    return

                X = np.array(X_train)
                y = np.array(y_train)
                
                # Fit the pipeline on the raw training data and transform it.
                # `fit_transform` learns the scaling and PCA parameters and then applies them.
                print(f"[FORECASTER] Fitting pipeline and transforming {X.shape[0]} samples...")
                X_transformed = self.pipeline.fit_transform(X)
                
                # The number of components will be 16, as specified in the constructor.
                print(f"[FORECASTER] PCA reduced features from {X.shape[1]} to {X_transformed.shape[1]}.")
                
                # Now, fit the RandomForest model on the transformed data.
                print(f"[FORECASTER] Fitting RandomForestRegressor...")
                self.model.fit(X_transformed, y)
                self.is_fitted = True
                print(f"[FORECASTER] Fitting successful.")

            except Exception as e:
                print(f"[FORECASTER-ERROR] An error occurred during fitting: {e}")
                self.is_fitted = False
            finally:
                # Always release the fitting flag
                self.fitting = False
    
    def predict(self, current_features: np.ndarray) -> float:
        """
        Predicts future price efficiency using the fitted pipeline and model.
        """
        with self.lock:
            if not self.is_fitted:
                return 0.0
            
            try:
                # Use the FITTED pipeline to transform the new data.
                # IMPORTANT: Use .transform(), NOT .fit_transform(), to apply the already learned parameters.
                features_transformed = self.pipeline.transform(current_features.reshape(1, -1))
                
                prediction = self.model.predict(features_transformed)[0]
                self.last_prediction = prediction
                return prediction
            except Exception as e:
                print(f"[FORECASTER-ERROR] An error occurred during prediction: {e}")
                return 0.0
# =============================================================================
# BOOKMAP ADDON IMPLEMENTATION (Handlers and main loop)
# =============================================================================
instruments_data: Dict[str, Dict[str, Any]] = {}

def _update_influence_vector(d: Dict[str, Any], event_type_str: str, size: float, timestamp: float):
    # This only needs to be calculated once per event, for the "live" vector
    delta_t = timestamp - d["last_update_time"]
    if delta_t > 0:
        decay_factors = np.exp(-BETA_DECAYS * delta_t) # Use base decays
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
        "event_type_map": {name: i for i, name in enumerate(EVENT_TYPES)},
        
        # 🚀 NEW: Data structures for the Layer 2 Forecaster
        "forecaster": PriceEfficiencyForecaster(),
        "price_history": deque(maxlen=int(FORECASTER_WINDOW_SECONDS * 1.5)), # Store (ts, price)
        "last_forecaster_sample_time": 0.0,
        "last_forecaster_refit_time": 0.0,
    }
    instruments_data[alias] = d
    
    bm.subscribe_to_depth(addon, alias, 101)
    bm.subscribe_to_trades(addon, alias, 102)

    req_id_counter = 200
    
    # 🚀 NEW: Register indicator for the forecaster
    req_id_counter += 1
    name = f"Efficiency Forecast ({FORECASTER_PREDICTION_HORIZON}s)"
    bm.register_indicator(addon, alias, req_id_counter, name, "BOTTOM", (0, 255, 0)) # Green
    d["indicator_req_ids"][req_id_counter] = name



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

def on_trade(addon: Any, alias: str, price: int, size: int, is_otc: bool, is_bid_aggressor: bool, is_execution_start: bool, is_execution_end: bool, aggressor_order_id: Any, passive_order_id: Any) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    with d["data_lock"]:
        now = time.time()
        event_type = 'MARKET_BUY' if is_bid_aggressor else 'MARKET_SELL'
        event = {'timestamp': now, 'event_type': event_type, 'price': price, 'size': size}
        d["historical_events"].append(event)
        _update_influence_vector(d, event_type, size, now)
        # 🚀 NEW: Record price for efficiency calculation
        d["price_history"].append((now, price))


def on_interval(addon: Any, alias: str) -> None:
    if alias not in instruments_data: return
    d = instruments_data[alias]
    now = time.time()
    
    # === Layer 1: Refitting Logic ===
    if now - d["last_refit_time"] > REFIT_INTERVAL_SECONDS:
        with d["data_lock"]:
            cutoff_timestamp = now - ROLLING_WINDOW_SECONDS
            events_copy = list(d["historical_events"])
            events_in_window = [event for event in events_copy if event['timestamp'] >= cutoff_timestamp]
        
        if len(events_in_window) > 500:
            for horizon, model in d["models"].items():
                threading.Thread(target=model.fit, args=(deque(events_in_window),)).start()
        d["last_refit_time"] = now

    # === Layer 1: Prediction and Plotting Logic ===
    with d["data_lock"]:
        current_vector = d["influence_vector"].copy()
        delta_t = now - d["last_update_time"]
        if delta_t > 0:
            betas_tiled = np.tile(BETA_DECAYS, N_EVENT_TYPES)
            current_vector *= np.exp(-betas_tiled * delta_t)

    # ==========================================================
    # 🚀 NEW: Layer 2 Forecaster Logic 
    # ==========================================================
    
    # --- Collect latest coefficients as features ---
    all_coeffs = []
    with d["data_lock"]: # Lock not strictly needed here but good practice
        for h in PREDICTION_HORIZONS:
            model = d["models"][h]
            if model.is_fitted:
                # The coefficients from Ridge are in model.estimators_[i].coef_
                # MultiOutputRegressor wraps this, we get it from the internal model
                coeffs = np.array([est.coef_ for est in model.model.estimators_]).flatten()
                all_coeffs.append(coeffs)
            else:
                # If a model isn't fitted, append zeros as a placeholder
                all_coeffs.append(np.zeros(N_FEATURES))
    latest_features = np.concatenate(all_coeffs)

    # --- Sample data for training once per interval ---
    if now - d["last_forecaster_sample_time"] > FORECASTER_SAMPLE_INTERVAL:
        d["forecaster"].add_data_point(now, latest_features)
        d["last_forecaster_sample_time"] = now

    # --- Refit the forecaster periodically ---
    if now - d["last_forecaster_refit_time"] > FORECASTER_REFIT_INTERVAL:
        with d["data_lock"]:
            price_history_copy = d["price_history"].copy()
        
        # Run fit in a separate thread to not block the main loop
        threading.Thread(target=d["forecaster"].fit, args=(price_history_copy,)).start()
        d["last_forecaster_refit_time"] = now
    
    # --- Predict and plot the efficiency forecast ---
    predicted_efficiency = d["forecaster"].predict(latest_features)
    forecast_indicator_name = f"Efficiency Forecast ({FORECASTER_PREDICTION_HORIZON}s)"
    if forecast_indicator_name in d["indicator_ids"]:
        bm.add_point(addon, alias, d["indicator_ids"][forecast_indicator_name], predicted_efficiency)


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