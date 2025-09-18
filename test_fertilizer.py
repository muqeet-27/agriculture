import pickle
import pandas as pd

# === Load models and encoders ===
with open('models/fertilizer_model.pkl', 'rb') as f:
    fert_model = pickle.load(f)
with open('models/fertilizer_scaler.pkl', 'rb') as f:
    fert_scaler = pickle.load(f)
with open('models/fertilizer_encoders.pkl', 'rb') as f:
    fert_encoders = pickle.load(f)
with open('models/fertilizer_features.pkl', 'rb') as f:
    fert_features = pickle.load(f)

# Function to test fertilizer prediction
def test_fertilizer_prediction(temperature, humidity, moisture, soil_type, crop_type, nitrogen, potassium, phosphorous):
    try:
        # Encode categorical features
        soil_enc = fert_encoders['soil'].transform([soil_type])[0]
        crop_enc = fert_encoders['crop'].transform([crop_type])[0]

        # Prepare input in correct feature order
        input_data = pd.DataFrame([[
            temperature, humidity, moisture, soil_enc, crop_enc, nitrogen, potassium, phosphorous
        ]], columns=fert_features)

        # Scale input
        input_scaled = fert_scaler.transform(input_data)

        # Predict
        pred = fert_model.predict(input_scaled)

        # Decode fertilizer label
        fert_name = fert_encoders['fertilizer'].inverse_transform(pred)[0]
        return fert_name

    except Exception as e:
        return f"Error making fertilizer recommendation: {str(e)}"

if __name__ == "__main__":
    print("\n=== Fertilizer Recommendation System ===")

    try:
        temperature = float(input("Enter temperature in Celsius: "))
        humidity = float(input("Enter humidity in %: "))
        moisture = float(input("Enter soil moisture (%): "))
        soil_type = input("Enter soil type (e.g., Sandy, Loamy, Black, Red, Clayey): ").strip()
        crop_type = input("Enter crop type (e.g., Maize, Wheat, Cotton, etc.): ").strip()
        nitrogen = float(input("Enter Nitrogen content in soil: "))
        potassium = float(input("Enter Potassium content in soil: "))
        phosphorous = float(input("Enter Phosphorous content in soil: "))

        result = test_fertilizer_prediction(
            temperature, humidity, moisture, soil_type, crop_type, nitrogen, potassium, phosphorous
        )
        print(f"\n✅ Recommended Fertilizer: {result}")

    except ValueError:
        print("\n❌ Invalid input. Please enter numeric values where required.")
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
