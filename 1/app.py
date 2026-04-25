import json
import sqlite3
import numpy as np
import pandas as pd
import pickle
import math
import requests
import datetime
from flask import Flask, render_template, request, jsonify, session
from werkzeug.security import generate_password_hash, check_password_hash
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__,
            template_folder=os.path.join(BASE_DIR, 'templates'),
            static_folder=os.path.join(BASE_DIR, 'static'))
app.secret_key = 'super_secret_climate_key_replace_me'
DB_PATH    = os.path.join(BASE_DIR, "users.db")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ================= DATABASE INIT =================
def init_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS users(username TEXT UNIQUE, password TEXT)")
    conn.commit()
    conn.close()

init_db()

# ================= LOAD MODELS =================
model_path_rf  = os.path.join(MODELS_DIR, "random_forest_model.pkl")
model_path_xgb = os.path.join(MODELS_DIR, "xgboost_model.pkl")
model_path_lr  = os.path.join(MODELS_DIR, "logistic_regression_model.pkl")  # backward-compat fallback
scaler_path    = os.path.join(MODELS_DIR, "robust_scaler.pkl")
meta_path      = os.path.join(MODELS_DIR, "climate_ml_meta.json")

try:
    with open(meta_path) as f:
        ML_META = json.load(f)

    # Schema lock: read feature column order from meta
    FEATURE_COLS = ML_META['feature_cols']
    N_FEATURES   = ML_META.get('n_features', len(FEATURE_COLS))
    RF_WEIGHT    = ML_META.get('rf_weight',  0.55)
    XGB_WEIGHT   = ML_META.get('xgb_weight', 0.45)

    ensemble_model = pickle.load(open(model_path_rf, "rb"))

    # Load XGBoost if retrained; otherwise fall back to old LR model
    if os.path.exists(model_path_xgb):
        secondary_model = pickle.load(open(model_path_xgb, "rb"))
        SECONDARY_NAME  = "XGBoost"
    elif os.path.exists(model_path_lr):
        secondary_model = pickle.load(open(model_path_lr, "rb"))
        SECONDARY_NAME  = "Linear Regression"
    else:
        secondary_model = None
        SECONDARY_NAME  = "None"

    scaler   = pickle.load(open(scaler_path, "rb"))
    ML_READY = True
    print(f"[OK] ML models loaded: RF + {SECONDARY_NAME} | {N_FEATURES} features | blend {RF_WEIGHT}/{XGB_WEIGHT}")

except Exception as e:
    print(f"Server Startup Warning: ML Models not fully loaded. {e}")
    ML_READY        = False
    ML_META         = {}
    FEATURE_COLS    = []
    N_FEATURES      = 0
    RF_WEIGHT       = XGB_WEIGHT = 0.5
    SECONDARY_NAME  = "Unknown"
    ensemble_model  = secondary_model = scaler = None

# ================= HELPERS =================
def get_climate_zone(lat):
    a = abs(lat)
    if a <= 23.5:   return 0   # Tropical
    elif a <= 35.0: return 1   # Subtropical / Arid
    elif a <= 50.0: return 2   # Temperate
    elif a <= 60.0: return 3   # Continental
    elif a <= 70.0: return 4   # Subarctic
    else:           return 5   # Polar

# ================= REAL-TIME TELEMETRY =================
DAILY_VARS = (
    "temperature_2m_mean,relative_humidity_2m_mean,wind_speed_10m_max,"
    "precipitation_sum,cloudcover_mean,shortwave_radiation_sum"
)

def fetch_recent_telemetry(lat, lng):
    """
    Fetches the last 7 days of real-world telemetry including precipitation,
    cloud cover, and solar radiation to feed the autoregressive feature vector.
    """
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lng}"
        f"&past_days=7&forecast_days=1"
        f"&daily={DAILY_VARS}"
        f"&timezone=auto"
    )
    try:
        r = requests.get(url, timeout=8)
        r.raise_for_status()
        data      = r.json()
        daily     = data['daily']
        elevation = data.get('elevation', 0)

        def safe_mean(key, fallback):
            # Handle API renaming cloudcover_mean → cloud_cover_mean
            vals = daily.get(key) or daily.get(key.replace('cloudcover', 'cloud_cover'))
            if vals:
                clean = [v for v in vals[:-1] if v is not None]
                return float(np.nanmean(clean)) if clean else fallback
            return fallback

        recent_temp     = safe_mean('temperature_2m_mean',       15.0)
        recent_humidity = safe_mean('relative_humidity_2m_mean', 50.0)
        recent_wind     = safe_mean('wind_speed_10m_max',        10.0)
        recent_pressure = 1013.25 * ((1 - 2.25577e-5 * elevation) ** 5.25588)
        recent_precip   = safe_mean('precipitation_sum',          2.0)
        recent_cloud    = safe_mean('cloudcover_mean',           50.0)
        recent_solar    = safe_mean('shortwave_radiation_sum',   15.0)

        temp_series  = daily.get('temperature_2m_mean', [])
        current_temp = (
            float(temp_series[-1]) if temp_series and temp_series[-1] is not None
            else recent_temp
        )

        return {
            'elevation':           elevation,
            'recent_temp':         recent_temp,
            'recent_humidity':     recent_humidity,
            'recent_wind':         recent_wind,
            'recent_pressure':     recent_pressure,
            'recent_precip':       recent_precip,
            'recent_cloud':        recent_cloud,
            'recent_solar':        recent_solar,
            'actual_current_temp': current_temp,
        }

    except Exception as e:
        print(f"Telemetry API fallback: {e}")
        return {
            'elevation': 0, 'recent_temp': 15.0, 'recent_humidity': 50.0,
            'recent_wind': 10.0, 'recent_pressure': 1013.0,
            'recent_precip': 2.0, 'recent_cloud': 50.0, 'recent_solar': 15.0,
            'actual_current_temp': 15.0,
        }

# ================= FEATURE VECTOR BUILDER =================
def build_feature_vector(lat, lng, year, month, day, telemetry):
    """
    Builds the inference feature vector in the EXACT order of FEATURE_COLS
    read from climate_ml_meta.json. Raises RuntimeError on any mismatch,
    preventing silent wrong predictions.
    """
    target_date = datetime.date(year, month, day)
    doy         = target_date.timetuple().tm_yday

    feature_map = {
        'lat':             lat,
        'lng':             lng,
        'elevation':       telemetry['elevation'],
        'sin_day':         math.sin(2 * math.pi * doy   / 365.25),
        'cos_day':         math.cos(2 * math.pi * doy   / 365.25),
        'sin_month':       math.sin(2 * math.pi * month / 12.0),
        'cos_month':       math.cos(2 * math.pi * month / 12.0),
        'year_norm':       (year - 2000) / 50.0,
        'lat_cos':         math.cos(math.radians(lat)),
        'climate_zone':    get_climate_zone(lat),
        'recent_temp':     telemetry['recent_temp'],
        'recent_humidity': telemetry['recent_humidity'],
        'recent_wind':     telemetry['recent_wind'],
        'recent_pressure': telemetry['recent_pressure'],
        'recent_precip':   telemetry['recent_precip'],
        'recent_cloud':    telemetry['recent_cloud'],
        'recent_solar':    telemetry['recent_solar'],
    }

    # Build vector in canonical column order (schema lock)
    try:
        vec = np.array([[feature_map[col] for col in FEATURE_COLS]])
    except KeyError as e:
        raise RuntimeError(
            f"Feature schema mismatch: column {e} expected by model was not found in "
            f"live feature_map. Re-run retrain_models.py to realign schemas."
        )

    # Dimension guard against scaler mismatch
    expected_n = scaler.n_features_in_
    if vec.shape[1] != expected_n:
        raise RuntimeError(
            f"Dimension mismatch: live vector has {vec.shape[1]} features but scaler "
            f"expects {expected_n}. Re-run retrain_models.py."
        )

    return scaler.transform(vec)

# ================= DB HELPERS =================
def get_db_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

# ================= ROUTES =================
@app.route("/")
def index():
    return render_template("index.html", logged_in='user' in session)

# ================= AUTH =================
@app.route("/api/register", methods=["POST"])
def register():
    data     = request.get_json()
    username = data.get('username')
    password = data.get('password')
    if not username or not password:
        return jsonify({'error': 'Missing credentials'}), 400

    hashed_pw = generate_password_hash(password)
    conn = get_db_connection()
    c    = conn.cursor()
    try:
        c.execute("INSERT INTO users VALUES (?, ?)", (username, hashed_pw))
        conn.commit()
        return jsonify({'message': 'Account created successfully!'}), 201
    except sqlite3.IntegrityError:
        return jsonify({'error': 'Username already exists.'}), 409
    finally:
        conn.close()

@app.route("/api/login", methods=["POST"])
def login():
    data     = request.get_json()
    username = data.get('username')
    password = data.get('password')
    conn = get_db_connection()
    c    = conn.cursor()
    c.execute("SELECT password FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()

    if row:
        stored   = row['password']
        is_valid = False
        if stored.startswith('scrypt:') or stored.startswith('pbkdf2:'):
            is_valid = check_password_hash(stored, password)
        else:
            is_valid = (stored == password)   # legacy plaintext compat
        if is_valid:
            session['user'] = username
            return jsonify({'message': 'Logged in successfully'})

    return jsonify({'error': 'Invalid credentials'}), 401

@app.route("/api/logout", methods=["POST"])
def logout():
    session.pop('user', None)
    return jsonify({'message': 'Logged out successfully'})

@app.route("/api/check_auth")
def check_auth():
    if 'user' in session:
        return jsonify({'logged_in': True, 'user': session['user']})
    return jsonify({'logged_in': False})

# ================= PREDICTION =================
@app.route("/api/predict", methods=["POST"])
def predict():
    if 'user' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    if not ML_READY:
        return jsonify({'error': 'ML infrastructure offline. Run retrain_models.py first.'}), 500

    data = request.get_json()
    try:
        lat   = float(data.get('latitude',  0))
        lng   = float(data.get('longitude', 0))
        year  = int(data.get('year'))
        month = int(data.get('month'))
        day   = int(data.get('day'))
    except (TypeError, ValueError):
        return jsonify({'error': 'Invalid location or date parameters.'}), 400

    if not (1 <= month <= 12) or not (1 <= day <= 31):
        return jsonify({'error': 'Invalid date bounds.'}), 400

    # 1. Fetch 7-day real-time telemetry anchor
    telemetry = fetch_recent_telemetry(lat, lng)

    # 2. Generate 7-day forecast curve
    base_date      = datetime.date(year, month, day)
    target_dates   = []
    rf_forecast    = []
    xgb_forecast   = []
    blend_forecast = []

    for i in range(7):
        curr = base_date + datetime.timedelta(days=i)
        target_dates.append(curr.strftime("%b %d, %Y"))

        try:
            vec = build_feature_vector(lat, lng, curr.year, curr.month, curr.day, telemetry)
        except RuntimeError as e:
            return jsonify({'error': str(e)}), 500

        rf_p  = float(ensemble_model.predict(vec)[0])
        xgb_p = float(secondary_model.predict(vec)[0]) if secondary_model else rf_p
        blend = RF_WEIGHT * rf_p + XGB_WEIGHT * xgb_p

        rf_forecast.append(round(rf_p,    2))
        xgb_forecast.append(round(xgb_p,  2))
        blend_forecast.append(round(blend, 2))

    # 3. RF variance margin (tree ensemble std dev on day 0)
    try:
        input_vec  = build_feature_vector(lat, lng, year, month, day, telemetry)
        tree_preds = np.array([tree.predict(input_vec)[0] for tree in ensemble_model.estimators_])
        confidence_margin = float(np.std(tree_preds))
    except Exception:
        confidence_margin = float(ML_META.get('average_margin', 0.0))

    pred_temp = blend_forecast[0]

    return jsonify({
        'predicted_temp':           round(pred_temp, 2),
        'margin_error':             round(confidence_margin, 2),
        'target_dates':             target_dates,
        'hybrid_forecast':          blend_forecast,   # blended (primary)
        'rf_baseline':              rf_forecast,       # RF only
        'xgb_forecast':             xgb_forecast,      # XGB only
        'actual_current_temp':      round(telemetry['actual_current_temp'], 2),
        'recent_baseline_temp':     round(telemetry['recent_temp'],     2),
        'recent_baseline_humidity': round(telemetry['recent_humidity'], 2),
        'recent_precipitation':     round(telemetry['recent_precip'],   2),
        'recent_cloud_cover':       round(telemetry['recent_cloud'],    1),
        'recent_solar_radiation':   round(telemetry['recent_solar'],    2),
        'model_type':              f'RF+XGB Blend ({RF_WEIGHT}/{XGB_WEIGHT})',
        'rf_weight':                RF_WEIGHT,
        'xgb_weight':               XGB_WEIGHT,
        'metrics': {
            'mae':      round(ML_META.get('mae_blend',   ML_META.get('mae_baseline', 0)), 4),
            'mae_rf':   round(ML_META.get('mae_rf',  0), 4),
            'mae_xgb':  round(ML_META.get('mae_xgb', 0), 4),
            'r2_blend': round(ML_META.get('r2_blend', 0), 4),
            'cv_mae':   round(ML_META.get('cv_mae_rf', 0), 4),
        }
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
