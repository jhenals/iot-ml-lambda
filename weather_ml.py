import joblib
import numpy as np
import os

# Load model once when the file is first imported
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'trail_vibe_model_v2.pkl')
model_data = joblib.load(MODEL_PATH)

# ==========================================
# Feature Engineering Functions
# ==========================================

def _apparent_temperature(T, RH):
    """Steadman (1984) physiological feels-like index."""
    e = (RH / 100.0) * 6.105 * np.exp((25.22 * T - 5.31) / (T + 273.16))
    return T + (0.33 * e) - 4.00

def _dew_point(T, RH):
    """Magnus/Tetens (1930) absolute moisture content."""
    a, b = 17.27, 237.7
    alpha = (a * T) / (b + T) + np.log(np.clip(RH / 100.0, 1e-6, 1.0))
    return (b * alpha) / (a - alpha)

def _discomfort_index(T, RH):
    """Thom (1959) — combined heat-humidity discomfort."""
    return T - 0.55 * (1 - RH / 100.0) * (T - 14.5)

# ==========================================
# Inference Function
# ==========================================

def run_cloud_ml_model(event):
    """
    Performs inference using engineered features.
    Returns the decoded prediction string and a confidence score (0–1).
    """
    T  = float(event.get('temperature', 0))
    RH = float(event.get('humidity', 0))
    P  = float(event.get('pressure', 0))

    # Engineer features (order must match training: [T, RH, P, AT, DP, DI])
    AT = _apparent_temperature(T, RH)
    DP = _dew_point(T, RH)
    DI = _discomfort_index(T, RH)
    X  = np.array([[T, RH, P, AT, DP, DI]])

    # Extract model and label names from the loaded dictionary
    rf_model   = model_data["model"]
    vibe_names = model_data["vibe_names"]

    # Predict class index and confidence
    pred_idx     = rf_model.predict(X)[0]
    probabilities = rf_model.predict_proba(X)[0]
    confidence   = round(float(probabilities[pred_idx]), 2)

    prediction_str = vibe_names[pred_idx]

    return prediction_str, confidence