from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

MODEL_FILE = "accident_model.pkl"
SCALER_FILE = "scaler.pkl"

# -------------------------
# TRAIN MODEL (same logic)
# -------------------------
def train_and_save_model():
    np.random.seed(42)
    data_size = 3000

    data = pd.DataFrame({
        'speed_limit': np.random.randint(20, 120, data_size),
        'number_of_vehicles': np.random.randint(1, 6, data_size),
        'weather_condition': np.random.randint(0, 3, data_size),
        'road_condition': np.random.randint(0, 2, data_size),
        'light_condition': np.random.randint(0, 2, data_size),
        'severity': np.random.randint(0, 3, data_size)
    })

    X = data.drop("severity", axis=1)
    y = data["severity"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier()
    model.fit(X_train_scaled, y_train)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)

if not os.path.exists(MODEL_FILE):
    train_and_save_model()

model = joblib.load(MODEL_FILE)
scaler = joblib.load(SCALER_FILE)

severity_dict = {
    0: "Minor Accident",
    1: "Serious Accident",
    2: "Fatal Accident"
}

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    speed = int(request.form['speed'])
    vehicles = int(request.form['vehicles'])
    weather = int(request.form['weather'])
    road = int(request.form['road'])
    light = int(request.form['light'])

    vehicle_type = int(request.form['vehicle_type'])
    age_group = int(request.form['age_group'])
    experience = int(request.form['experience'])
    traffic = int(request.form['traffic'])
    alcohol = int(request.form['alcohol'])
    mobile = int(request.form['mobile'])
    safety_gear = int(request.form['safety_gear'])

    # ML Prediction (core features only)
    features = np.array([[speed, vehicles, weather, road, light]])
    features = scaler.transform(features)

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    confidence = round(max(probability) * 100, 2)
    result = severity_dict[prediction]

    # Advanced Risk Engine (custom logic)
    risk_score = (
        (speed / 120) * 20 +
        (vehicles / 5) * 8 +
        (weather * 6) +
        (road * 8) +
        (light * 8) +
        (vehicle_type * 6) +
        (age_group * 6) +
        ((5 - experience) * 5) +
        (traffic * 8) +
        (alcohol * 10) +
        (mobile * 7) +
        ((1 - safety_gear) * 8)
    )

    risk_score = round(min(risk_score, 100), 2)

    if risk_score < 35:
        risk_level = "Low Risk"
        color = "green"
    elif risk_score < 70:
        risk_level = "Moderate Risk"
        color = "orange"
    else:
        risk_level = "High Risk"
        color = "red"

    # Personalized Advice
    advice = []

    if alcohol == 1:
        advice.append("Avoid driving under alcohol influence.")
    if mobile == 1:
        advice.append("Do not use mobile while driving.")
    if safety_gear == 0:
        advice.append("Always wear seatbelt or helmet.")
    if experience < 2:
        advice.append("Gain more supervised driving experience.")
    if traffic == 2:
        advice.append("Heavy traffic detected. Maintain safe distance.")

    if not advice:
        advice.append("Drive responsibly and follow traffic rules.")

    return render_template("index.html",
                           prediction_text=result,
                           confidence=confidence,
                           risk_score=risk_score,
                           risk_level=risk_level,
                           color=color,
                           advice=advice)

if __name__ == "__main__":
    app.run(debug=True)