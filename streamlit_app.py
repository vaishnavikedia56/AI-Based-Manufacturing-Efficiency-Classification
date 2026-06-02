import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("manufacturing_model.pkl")

st.set_page_config(
    page_title="Manufacturing Efficiency Dashboard",
    layout="wide"
)

st.title("🏭 AI-Based Manufacturing Efficiency Classification")

st.write(
    "Predict manufacturing efficiency using sensor, production and 6G network data."
)

# Inputs
machine_id = st.number_input("Machine ID", value=1)
operation_mode = st.number_input("Operation Mode", value=0)

temperature = st.number_input("Temperature (°C)", value=50.0)
vibration = st.number_input("Vibration (Hz)", value=20.0)
power = st.number_input("Power Consumption (kW)", value=30.0)

network_latency = st.number_input("Network Latency (ms)", value=10.0)
packet_loss = st.number_input("Packet Loss (%)", value=1.0)

defect_rate = st.number_input(
    "Quality Control Defect Rate (%)",
    value=2.0
)

production_speed = st.number_input(
    "Production Speed (units/hr)",
    value=100.0
)

maintenance_score = st.number_input(
    "Predictive Maintenance Score",
    value=80.0
)

error_rate = st.number_input(
    "Error Rate (%)",
    value=1.0
)

hour = st.number_input("Hour", value=12)
day = st.number_input("Day", value=15)
month = st.number_input("Month", value=6)

if st.button("Predict Efficiency"):

    input_data = pd.DataFrame([[
        machine_id,
        operation_mode,
        temperature,
        vibration,
        power,
        network_latency,
        packet_loss,
        defect_rate,
        production_speed,
        maintenance_score,
        error_rate,
        hour,
        day,
        month
    ]], columns=[
        'Machine_ID',
        'Operation_Mode',
        'Temperature_C',
        'Vibration_Hz',
        'Power_Consumption_kW',
        'Network_Latency_ms',
        'Packet_Loss_%',
        'Quality_Control_Defect_Rate_%',
        'Production_Speed_units_per_hr',
        'Predictive_Maintenance_Score',
        'Error_Rate_%',
        'Hour',
        'Day',
        'Month'
    ])

    prediction = model.predict(input_data)[0]

    confidence = model.predict_proba(input_data).max()

    labels = {
        0: "High",
        1: "Low",
        2: "Medium"
    }

    st.success(
        f"Efficiency Status: {labels[prediction]}"
    )

    st.info(
        f"Confidence Score: {confidence:.2%}"
    )