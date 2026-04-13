import streamlit as st 
import pandas as pd
import pickle
import os

# ---------------- LOAD FILES ----------------
@st.cache_resource
def load_artifacts():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    with open(os.path.join(BASE_DIR, "xgboost_demand_model.pkl"), "rb") as f:
        model = pickle.load(f)

    with open(os.path.join(BASE_DIR, "label_encoders.pkl"), "rb") as f:
        encoders = pickle.load(f)

    return model, encoders

model, label_encoders = load_artifacts()

# ---------------- UI ----------------
st.title("Demand Forecasting App")

st.divider()
st.header("Input Features")

price = st.number_input("Price", min_value=0.0, value=50.0)
discount = st.number_input("Discount (%)", min_value=0.0, max_value=100.0, value=10.0)
inventory_level = st.number_input("Inventory Level", min_value=0, value=100)

# FIXED: use original categories
promotion = st.selectbox("Promotion", label_encoders["Promotion"].classes_.tolist())

competitor_pricing = st.number_input("Competitor Pricing", min_value=0.0, value=50.0)
category = st.selectbox("Category", label_encoders["Category"].classes_.tolist())

# ---------------- DATAFRAME ----------------
input_data = pd.DataFrame({
    'Price': [price],
    'Discount': [discount],
    'Inventory_Level': [inventory_level],
    'Promotion': [promotion],
    'Competitor_Pricing': [competitor_pricing],
    'Category': [category]
})

# ---------------- ENCODING ----------------
for col, encoder in label_encoders.items():
    if col in input_data.columns:
        input_data[col] = encoder.transform(input_data[col])

# ---------------- FIX FEATURE ORDER ----------------
input_data = input_data[model.get_booster().feature_names]

# ---------------- PREDICTION ----------------
st.divider()

if st.button("Predict Demand"):
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Demand: {int(prediction)}")