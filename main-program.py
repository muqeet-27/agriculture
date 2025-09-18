import streamlit as st
import pickle
import joblib
import numpy as np
import pandas as pd
import os

# ----------------------------
# Load all models
# ----------------------------
@st.cache_resource
def load_models():
    try:
        # Crop recommendation
        with open('models/crop_recommendation_model.pkl', 'rb') as f:
            rec_model = pickle.load(f)
        with open('models/crop_recommendation_scaler.pkl', 'rb') as f:
            rec_scaler = pickle.load(f)

        # Crop production
        with open('models/crop_production_model.pkl', 'rb') as f:
            prod_model = pickle.load(f)
        with open('models/production_encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        with open('models/feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)

        # Fertilizer
        with open('models/fertilizer_model.pkl', 'rb') as f:
            fert_model = pickle.load(f)
        with open('models/fertilizer_scaler.pkl', 'rb') as f:
            fert_scaler = pickle.load(f)
        with open('models/fertilizer_encoders.pkl', 'rb') as f:
            fert_encoders = pickle.load(f)
        with open('models/fertilizer_features.pkl', 'rb') as f:
            fert_features = pickle.load(f)

        # Pesticide
        pest_model = joblib.load('models/pest_pesticide_model.pkl')
        pest_vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        pest_mlb = joblib.load('models/label_binarizer.pkl')

        return (
            rec_model, rec_scaler,
            prod_model, encoders, feature_names,
            fert_model, fert_scaler, fert_encoders, fert_features,
            pest_model, pest_vectorizer, pest_mlb
        )
    except FileNotFoundError:
        st.error("⚠️ Model files not found. Please train models first before running the system.")
        return None

# ----------------------------
# Prediction Functions
# ----------------------------
def predict_crop(N, P, K, temperature, humidity, ph, rainfall):
    model, scaler, _, _, feature_names, *_ = load_models()
    input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                              columns=feature_names['recommendation'])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    return prediction[0]

def predict_production(state, district, year, season, crop, area):
    _, _, model, encoders, feature_names, *_ = load_models()

    input_data = pd.DataFrame([[ 
        encoders['state'].transform([state.strip()])[0],
        encoders['district'].transform([district.strip()])[0],
        year,
        encoders['season'].transform([season.strip()])[0],
        encoders['crop'].transform([crop.strip()])[0],
        area
    ]], columns=feature_names['production'])

    prediction = model.predict(input_data)
    return prediction[0]

def predict_fertilizer(temperature, humidity, moisture, soil_type, crop_type, N, K, P):
    *_, fert_model, fert_scaler, fert_encoders, fert_features, pest_model, pest_vectorizer, pest_mlb = load_models()

    soil_enc = fert_encoders['soil'].transform([soil_type])[0]
    crop_enc = fert_encoders['crop'].transform([crop_type])[0]

    input_data = pd.DataFrame([[temperature, humidity, moisture, soil_enc, crop_enc, N, K, P]],
                              columns=fert_features)

    input_scaled = fert_scaler.transform(input_data)
    pred = fert_model.predict(input_scaled)
    fert_name = fert_encoders['fertilizer'].inverse_transform(pred)[0]
    return fert_name

def predict_pesticide(pest_name, threshold=0.3):
    *_, pest_model, pest_vectorizer, pest_mlb = load_models()
    pest_name_clean = pest_name.strip().title()
    pest_vec = pest_vectorizer.transform([pest_name_clean])
    probs = pest_model.predict_proba(pest_vec)
    pred_labels = (probs[0] >= threshold).astype(int)
    pred_labels = np.array([pred_labels])
    pesticides = pest_mlb.inverse_transform(pred_labels)
    return pesticides[0] if pesticides else []

# ----------------------------
# Streamlit UI
# ----------------------------
def main():
    st.title("🌾 Crop Management System")
    st.sidebar.title("Navigation")
    choice = st.sidebar.radio("Select Option:", 
                              ["All Recommendations", "Pesticide Recommendation"])

    if choice == "All Recommendations":
        st.header("📋 Enter Crop & Soil Information")

        col1, col2 = st.columns(2)
        with col1:
            N = st.number_input("Nitrogen content (0-140)", 0.0, 140.0, 50.0)
            P = st.number_input("Phosphorous content (5-145)", 5.0, 145.0, 50.0)
            K = st.number_input("Potassium content (5-205)", 5.0, 205.0, 50.0)
            temperature = st.number_input("Temperature (°C)", 8.8, 43.7, 25.0)
        with col2:
            humidity = st.number_input("Humidity (%)", 14.3, 99.9, 60.0)
            ph = st.number_input("Soil pH", 3.5, 9.9, 6.5)
            rainfall = st.number_input("Rainfall (mm)", 20.2, 298.5, 100.0)

        st.subheader("🌱 Production Inputs")
        state = st.text_input("State")
        district = st.text_input("District")
        year = st.number_input("Crop Year", min_value=2000, max_value=2100, step=1, value=2025)

        _, _, _, encoders, _, *_ = load_models()
        seasons = sorted([s.strip() for s in encoders['season'].classes_])
        season = st.selectbox("Season", seasons)

        crop = st.text_input("Crop Name")
        area = st.number_input("Area (hectares)", 0.1, 10000.0, 1.0)

        st.subheader("💧 Fertilizer Inputs")
        moisture = st.number_input("Soil Moisture (%)", 0.0, 100.0, 20.0)
        soil_type = st.text_input("Soil Type (e.g., Sandy, Loamy, Black, Red, Clayey)")
        crop_type = st.text_input("Crop Type (e.g., Maize, Wheat, Cotton)")

        if st.button("🔍 Get Recommendations"):
            try:
                crop_result = predict_crop(N, P, K, temperature, humidity, ph, rainfall)
                prod_result = predict_production(state, district, year, season, crop, area)
                fert_result = predict_fertilizer(temperature, humidity, moisture, soil_type, crop_type, N, K, P)

                st.success(f"🌱 Best recommended Crop for your land: **{crop_result}**")
                st.success(f"📊 Predicted Production of {crop}: **{prod_result:.2f} units**")
                st.success(f"💡 Recommended Fertilizer: **{fert_result}**")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

    elif choice == "Pesticide Recommendation":
        st.header("🧪 Pesticide Recommendation")
        pest_name = st.text_input("Enter Pest Name")

        if st.button("🔍 Get Pesticide Recommendation"):
            try:
                result = predict_pesticide(pest_name)
                if result:
                    st.success(f"✅ Recommended Pesticides for '{pest_name}': {', '.join(result)}")
                else:
                    st.warning(f"⚠️ No recommendation found for '{pest_name}'.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()
