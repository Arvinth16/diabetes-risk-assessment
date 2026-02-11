"""
Diabetes Risk Assessment — Flask Web Application
Provides a web interface for users to input health metrics and receive
diabetes risk predictions from the trained ANN model.

Author: Arvinth Srinivasasekar
"""

import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from sklearn.impute import KNNImputer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'model', 'best_ann_model.keras')
DATA_PATH = os.path.join(BASE_DIR, '..', 'data', 'finalmod.csv')

FEATURE_COLUMNS = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Urine'
]
ZERO_IMPUTE_COLS = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'Urine']

# ---------------------------------------------------------------------------
# Initialise preprocessing pipeline (fit on training data)
# ---------------------------------------------------------------------------
def init_pipeline():
    """Fit scaler and poly transformer on training data so inference is consistent."""
    data = pd.read_csv(DATA_PATH)
    data[ZERO_IMPUTE_COLS] = data[ZERO_IMPUTE_COLS].replace(0, np.nan)

    imputer = KNNImputer(n_neighbors=5)
    data_imputed = imputer.fit_transform(data)
    data = pd.DataFrame(data_imputed, columns=data.columns)

    X = data.drop(columns='Outcome')

    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    X_poly = poly.fit_transform(X)

    scaler = MinMaxScaler()
    scaler.fit(X_poly)

    return imputer, poly, scaler


# Load model and preprocessing objects at startup
model = load_model(MODEL_PATH)
imputer, poly, scaler = init_pipeline()

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)


@app.route('/')
def home():
    """Render the input form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Process form data, run through the model, and return the prediction."""
    try:
        # Collect form data
        input_data = [float(request.form[col]) for col in FEATURE_COLUMNS]
        input_df = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)

        # Replace biologically impossible zeros with NaN
        input_df[ZERO_IMPUTE_COLS] = input_df[ZERO_IMPUTE_COLS].replace(0, np.nan)

        # Impute, engineer features, scale
        input_imputed = imputer.transform(input_df)
        input_poly = poly.transform(input_imputed)
        input_scaled = scaler.transform(input_poly)

        # Predict
        prediction = model.predict(input_scaled, verbose=0)[0][0]
        prediction_percentage = round(float(prediction) * 100, 2)

        # Determine risk level
        if prediction_percentage < 30:
            risk_level = 'Low'
            risk_color = '#10b981'
        elif prediction_percentage < 60:
            risk_level = 'Moderate'
            risk_color = '#f59e0b'
        else:
            risk_level = 'High'
            risk_color = '#ef4444'

        return render_template(
            'result.html',
            prediction=prediction_percentage,
            risk_level=risk_level,
            risk_color=risk_color
        )

    except Exception as e:
        return render_template('result.html', error=str(e))


if __name__ == '__main__':
    print("🏥 Diabetes Risk Assessment running at http://localhost:5000")
    app.run(debug=True)
