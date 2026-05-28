import joblib
import pandas as pd
import os

# Load model once when the file is first imported
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'weather_vibe_model.pkl')
model = joblib.load(MODEL_PATH)
TARGET_COLS = ['Frosty', 'Crisp, Clear', 'Moody', 'Brisk, Overcast', 'Serene, Mild', 'Sun-Drenched']

def run_cloud_ml_model(event):
    """
    Performs inference. 
    Returns the decoded prediction string and a confidence score.
    """
    # Create DataFrame from input
    input_data = pd.DataFrame([{
        'temperature_2m (°C)': float(event.get('temperature', 0)),
        'relative_humidity_2m (%)': float(event.get('humidity', 0)),
        'surface_pressure (hPa)': float(event.get('pressure', 0))
    }])
    
    # Run prediction
    prediction_array = model.predict(input_data)[0]

    # Calculate Confidence
    try:
        probas = model.predict_proba(input_data)
        active_probs = []
        for i, is_active in enumerate(prediction_array):
            if is_active == 1:
                # Handle different scikit-learn return shapes
                prob = probas[i][0][1] if isinstance(probas, list) else probas[0][i]
                active_probs.append(prob)
        confidence = round(sum(active_probs) / len(active_probs), 2) if active_probs else 0.0
    except Exception:
        confidence = 0.0
    
    # Decode vector to label
    active_tags = [TARGET_COLS[i] for i, is_active in enumerate(prediction_array) if is_active == 1]
    prediction_str = ", ".join(active_tags) if active_tags else "Unknown"
    
    return prediction_str, confidence