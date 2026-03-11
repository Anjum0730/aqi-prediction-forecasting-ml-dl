import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

st.set_page_config(page_title="AQI Prediction System", layout="centered")

st.title("🌍 AQI Prediction & Forecasting System")

# Load models
rf_model = joblib.load("random_forest_aqi.pkl")
lstm_model = load_model("lstm_aqi_model.keras")
lstm_scaler = joblib.load("lstm_scaler.pkl")

# AQI Category Function
def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good 😊", "Air quality is satisfactory."
    elif aqi <= 100:
        return "Moderate 😐", "Acceptable air quality."
    elif aqi <= 200:
        return "Unhealthy for Sensitive Groups 😷", \
               "Sensitive groups may experience health effects."
    elif aqi <= 300:
        return "Unhealthy ⚠️", \
               "Everyone may begin to experience health effects."
    elif aqi <= 400:
        return "Very Unhealthy 🚨", \
               "Health alert: serious health effects possible."
    else:
        return "Hazardous ☠️", \
               "Emergency conditions! Avoid outdoor exposure."

# Create Tabs
tab1, tab2 = st.tabs(["Pollutant-Based AQI (Random Forest)", 
                      "AQI Forecast (LSTM)"])


# TAB 1 – RANDOM FOREST

with tab1:
    st.header("AQI Prediction using Pollutants (Random Forest)")

    pm25 = st.number_input("PM2.5", min_value=0.0)
    pm10 = st.number_input("PM10", min_value=0.0)
    no2 = st.number_input("NO2", min_value=0.0)
    so2 = st.number_input("SO2", min_value=0.0)
    co = st.number_input("CO", min_value=0.0)
    o3 = st.number_input("O3", min_value=0.0)

    if st.button("Predict AQI (Random Forest)"):

        features = np.array([[pm25, pm10, no2, so2, co, o3]])
        prediction = float(rf_model.predict(features)[0])

        st.success(f"Predicted AQI: {round(prediction, 2)}")

        category, message = get_aqi_category(prediction)
        st.subheader(f"AQI Category: {category}")
        st.warning(message)


# TAB 2 – LSTM FORECASTING
with tab2:
    st.header("Next AQI Forecast using LSTM (Time Series)")

    st.write("Enter previous 3 AQI values")

    aqi1 = st.number_input("AQI - Day 1")
    aqi2 = st.number_input("AQI - Day 2")
    aqi3 = st.number_input("AQI - Day 3")

    if st.button("Predict Next AQI (LSTM)"):

        input_data = np.array([[aqi1],
                               [aqi2],
                               [aqi3]])

        scaled_data = lstm_scaler.transform(input_data)
        scaled_data = scaled_data.reshape(1, 3, 1)

        scaled_prediction = lstm_model.predict(scaled_data)
        prediction = lstm_scaler.inverse_transform(scaled_prediction)[0][0]

        st.success(f"Forecasted Next AQI: {round(prediction, 2)}")

        category, message = get_aqi_category(prediction)
        st.subheader(f"AQI Category: {category}")
        st.warning(message)
