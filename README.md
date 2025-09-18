# 🌱 Crop Recommendation & Yield Prediction System

## Abstract
This project presents an intelligent system for crop recommendation and yield prediction using machine learning. By analyzing soil nutrients (N, P, K), weather conditions (temperature, humidity, pH, rainfall), and location data, the system helps farmers select the most suitable crop and estimate expected yield. The goal is to empower farmers and agro-consultants with actionable insights for better planning and resource management.

## Features
- **Crop Recommendation:** Suggests the best crop to grow based on soil and weather parameters.
- **Yield Prediction:** Estimates crop yield using historical data, area, season, district, and state.
- **Fertilizer Recommendation:** Recommends optimal fertilizers for given soil and crop conditions.
- **Pesticide Recommendation:** Provides multi-label pesticide suggestions for pest management.
- **Unified CLI:** Easy-to-use command-line interface for all recommendations.

## How It Works
1. **Input:** Users provide soil characteristics, weather data, and location details.
2. **Processing:** Machine learning models analyze the input and generate recommendations.
3. **Output:** The system displays recommended crops, expected yield, suitable fertilizers, and pesticides.

## Data
- Two datasets are used: one for crop suitability and one for yield prediction.
- Data includes soil nutrients, weather, crop types, location, and historical yields.
- See the included `.csv` files and the PPTX presentation for details and data dictionary.

## Technologies Used
- Python
- scikit-learn
- pandas, numpy
- joblib, pickle

## Usage
1. **Clone the repository**
2. **Train models:**  
   Run `train_models.py`, `train_fertilizer_model.py`, and `train_pesticide_model.py` to generate model files.
3. **Run CLI:**  
   Execute `test_models_main.py` and follow the prompts for recommendations.

## Project Structure
- `train_models.py` – Crop and yield model training
- `train_fertilizer_model.py` – Fertilizer model training
- `train_pesticide_model.py` – Pesticide model training
- `test_models_main.py` – Unified CLI for all recommendations
- `models/` – Saved model and encoder files
- `Crop_recommendation.csv`, `crop_production.csv` – Datasets

 

## Future Work
- Add a graphical user interface (GUI)
- Integrate real-time weather data
- Expand support for more crops, fertilizers, and pesticides

 
