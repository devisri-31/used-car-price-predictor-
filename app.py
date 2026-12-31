import os
from datetime import datetime
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗", layout="centered")
st.title("Used Car Price Predictor (NeoStark Task 8)")
st.write("Enter the car details below to estimate its selling price in INR.")

MODEL_PATH = "used_car_price_pipeline.joblib"


@st.cache_resource
def load_model(path: str):
    if not os.path.exists(path):
        return None
    return joblib.load(path)


pipe = load_model(MODEL_PATH)
if pipe is None:
    st.error(
        f"Model file `{MODEL_PATH}` not found in the app directory. "
        "Place `used_car_price_pipeline.joblib` next to `app.py`."
    )
    st.stop()

with st.form("car_price_form"):
    col1, col2 = st.columns(2)

    with col1:
        brand = st.selectbox(
            "Brand",
            [
                "Maruti", "Hyundai", "Volkswagen", "Skoda", "Tata",
                "Mahindra", "Honda", "Toyota", "Renault", "Kia",
                "MG", "Ford",
            ],
        )
        model_name = st.text_input("Model", value="Baleno")
        manufacturing_year = st.number_input(
            "Manufacturing Year", min_value=1995, max_value=datetime.now().year, value=2020, step=1
        )
        kilometers_driven = st.number_input(
            "Kilometers Driven", min_value=0, max_value=2000000, value=35000, step=1000
        )
        fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
        transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
        owner_type = st.selectbox(
            "Owner Type",
            ["First Owner", "Second Owner", "Third Owner", "Fourth & Above"],
        )

    with col2:
        seller_type = st.selectbox("Seller Type", ["Individual", "Dealer", "Trustmark Dealer"])
        city = st.selectbox(
            "City",
            [
                "Chennai", "Bengaluru", "Mumbai", "Delhi", "Hyderabad",
                "Pune", "Kolkata", "Jaipur", "Kochi", "Ahmedabad",
            ],
        )
        mileage_kmpl = st.number_input("Mileage (kmpl)", min_value=0.0, max_value=60.0, value=18.0, step=0.1)
        engine_cc = st.number_input("Engine (CC)", min_value=500.0, max_value=5000.0, value=1200.0, step=50.0)
        max_power_bhp = st.number_input("Max Power (BHP)", min_value=20.0, max_value=500.0, value=85.0, step=0.5)
        seats = st.selectbox("Seats", [4, 5, 6, 7, 8], index=1)

    submitted = st.form_submit_button("Predict Price")

if submitted:
    car_age = datetime.now().year - int(manufacturing_year)
    input_df = pd.DataFrame([{
        "brand": brand,
        "model": model_name.strip(),
        "kilometers_driven": float(kilometers_driven),
        "fuel_type": fuel_type,
        "transmission": transmission,
        "owner_type": owner_type,
        "seller_type": seller_type,
        "city": city,
        "mileage_kmpl": float(mileage_kmpl),
        "engine_cc": float(engine_cc),
        "max_power_bhp": float(max_power_bhp),
        "seats": int(seats),
        "car_age": int(car_age),
    }])

    try:
        prediction = float(pipe.predict(input_df)[0])
        st.success(f"Estimated Selling Price: ₹ {prediction:,.2f}")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
