import streamlit as st
import pandas as pd
import joblib

# Load the model and columns
model = joblib.load('house_model.pkl')
model_columns = joblib.load('model_columns.pkl')

st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏠 House Price Prediction Tool")
st.write("This app uses a Random Forest Model to estimate house prices in King County.")

# Create 2 columns for inputs
col1, col2 = st.columns(2)

with col1:
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=8, value=2)
    sqft_living = st.number_input("Living Area (sqft)", value=2000)
    grade = st.slider("House Grade", 1, 13, 7)

with col2:
    floors = st.number_input("Floors", min_value=1, max_value=3, value=1)
    waterfront = st.selectbox("Waterfront View?", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
    condition = st.slider("Condition (1-5)", 1, 5, 3)
    age = st.number_input("Age of House", value=20)

# Prediction Button
if st.button("Calculate Estimated Price"):
    # We create a dictionary with ALL 18 features required by the model
    # For features not in the UI, we use "safe" averages
    input_data = {col: 0 for col in model_columns} # Fill all with 0 first
    
    # Update with User Inputs
    input_data.update({
        'bedrooms': bedrooms, 'bathrooms': bathrooms, 'sqft_living': sqft_living/13540, # scaled
        'floors': floors, 'waterfront': waterfront, 'condition': condition, 
        'grade': grade, 'age': age, 'lat': 47.56, 'long': -122.21 # Use average lat/long
    })
    
    # Convert to DataFrame
    df = pd.DataFrame([input_data])[model_columns]
    
    # Predict
    prediction = model.predict(df)
    
    st.success(f"### Estimated Price: ${prediction[0]:,.2f}")
    st.balloons()