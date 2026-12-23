from datetime import datetime
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗", layout="centered")
st.title("🚗 Used Car Price Predictor")
st.write("Enter car details below to estimate the resale price in INR.")

@st.cache_resource
def load_pipeline():
    return joblib.load("used_car_price_pipeline.joblib")

try:
    pipeline = load_pipeline()
except Exception as e:
    st.error(f"Failed to load model pipeline: {e}")
    st.stop()

BRAND_MODELS = {
    "Maruti": ["Wagon R", "Baleno", "Ertiga", "Swift"],
    "Hyundai": ["i20", "Creta", "Venue", "Verna"],
    "Tata": ["Nexon", "Punch", "Harrier", "Altroz"],
    "Volkswagen": ["Vento", "Polo", "Virtus"],
    "Skoda": ["Kushaq", "Slavia", "Octavia"],
    "Honda": ["City", "Amaze"],
    "Toyota": ["Innova", "Fortuner", "Glanza"],
}

col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox("Brand", sorted(BRAND_MODELS.keys()))
    model_name = st.selectbox("Model", BRAND_MODELS[brand])
    manufacturing_year = st.number_input(
        "Manufacturing Year", min_value=1995, max_value=datetime.now().year, value=2020, step=1
    )
    kilometers_driven = st.number_input(
        "Kilometers Driven", min_value=0, max_value=500000, value=35000, step=1000
    )
    fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "Electric", "Hybrid"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

with col2:
    owner_type = st.selectbox(
        "Owner Type", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]
    )
    seller_type = st.selectbox("Seller Type", ["Individual", "Dealer", "Trustmark Dealer"])
    city = st.selectbox(
        "City", ["Chennai", "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Jaipur", "Kochi"]
    )
    mileage_kmpl = st.number_input(
        "Mileage (kmpl)", min_value=5.0, max_value=45.0, value=18.0, step=0.1
    )
    engine_cc = st.number_input(
        "Engine (cc)", min_value=600.0, max_value=5000.0, value=1200.0, step=50.0
    )
    max_power_bhp = st.number_input(
        "Max Power (bhp)", min_value=30.0, max_value=600.0, value=85.0, step=1.0
    )
    seats = st.selectbox("Seats", [2, 4, 5, 6, 7, 8])

if st.button("Predict Selling Price", type="primary"):
    if kilometers_driven < 0 or mileage_kmpl <= 0 or engine_cc <= 0 or max_power_bhp <= 0:
        st.warning("Please enter valid positive values for mileage, engine CC, and power.")
        st.stop()

    car_age = max(0, datetime.now().year - int(manufacturing_year))
    input_df = pd.DataFrame([{
        "brand": brand,
        "model": model_name,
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
        "car_age": float(car_age),
    }])

    try:
        prediction = float(pipeline.predict(input_df)[0])
        prediction = max(0.0, prediction)
        st.success(f"Estimated Resale Price: ₹ {prediction:,.0f}")
        st.caption(f"Derived Car Age: {car_age} years")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
      
